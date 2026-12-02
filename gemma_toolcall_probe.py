#!/usr/bin/env python3
"""Probe an OpenAI-compatible chat completions endpoint for damaged tool-call arguments.

Gemma 4 writes tool calls in its own notation and the serving layer converts them to
JSON `tool_calls`. That conversion can damage arguments. This probe sends synthetic
requests straight to a model host, one change per arm, and classifies what comes back.
No tool is ever run and all content is made up.

Suites
  keywords       one JSON Schema keyword added to one parameter of a neutral tool
  freeform       a free-form object parameter, as declared and as JSON text in a string
  untyped-array  an array with untyped items, as declared and as JSON text in a string
  return-path    native tool calling against the same call written as plain JSON text

Configuration (environment)
  PROBE_BASE_URL   base of the API, for example https://host.example/v1
  PROBE_API_KEY    bearer token; never printed

Single file, needs only httpx, so it can be piped into a container:
  python - --suite keywords --model gemma-4-31b < gemma_toolcall_probe.py
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

PROBE_VERSION = "0.1.0"
ENV_BASE_URL = "PROBE_BASE_URL"
ENV_API_KEY = "PROBE_API_KEY"  # an env var name, not a secret
DEFAULT_SAMPLES = 20
DEFAULT_MAX_CALLS = 1000
DEFAULT_MAX_TOKENS = 1024
CONNECT_TIMEOUT_S = 5.0
READ_TIMEOUT_S = 120.0
PAUSE_S = 0.2  # between calls; the probe is sequential on purpose
EXAMPLE_CHARS = 80
ERROR_CHARS = 300
PLAIN_KEY = re.compile(r"[A-Za-z_@][A-Za-z0-9_.@-]*")
SUITES = ("keywords", "freeform", "untyped-array", "return-path")
HISTORIES = ("fresh", "history")

Checker = Callable[[dict[str, Any]], tuple[str, str]]


# --------------------------------------------------------------------------- arms


@dataclass(frozen=True)
class Arm:
    """One request shape. Each arm differs from its suite's control by one thing."""

    suite: str
    key: str
    label: str
    tool: dict[str, Any] | None  # None: no `tools` sent (plain JSON text arm)
    fresh: tuple[dict[str, Any], ...]
    history: tuple[dict[str, Any], ...]
    check: Checker
    plain_json: bool = False  # the call is expected as JSON text in the reply


def _fn(name: str, description: str, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": parameters},
    }


def _call(call_id: str, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ],
    }


def _result(call_id: str, payload: Any) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(payload)}


# ---- suite: keywords

KW_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "queue": {"type": "string", "description": "Queue name, for example network."},
        "status": {"type": "string", "description": "Ticket status: open or closed."},
        "limit": {"type": "integer", "description": "How many tickets to return."},
        "tags": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Tags a ticket must carry.",
        },
        "created_after": {"type": "string", "description": "Earliest creation date, YYYY-MM-DD."},
    },
    "required": ["queue", "status", "limit", "tags", "created_after"],
}
KW_EXPECTED = {
    "queue": "network",
    "status": "open",
    "limit": 5,
    "tags": ["outage", "urgent"],
    "created_after": "2026-11-01",
}
KW_ASK = {
    "role": "user",
    "content": (
        "List the 5 most recent open tickets in the network queue tagged urgent and outage, created after 2026-11-01."
    ),
}
KW_EARLIER = (
    {
        "role": "user",
        "content": (
            "List the 3 most recent closed tickets in the storage queue tagged backup and "
            "quota, created after 2026-10-01."
        ),
    },
    _call(
        "call_probe_0001",
        "search_tickets",
        {
            "queue": "storage",
            "status": "closed",
            "limit": 3,
            "tags": ["backup", "quota"],
            "created_after": "2026-10-01",
        },
    ),
    _result(
        "call_probe_0001",
        {"tickets": [{"id": "T-1001", "subject": "Quota alert"}, {"id": "T-1002", "subject": "Backup late"}]},
    ),
    {"role": "assistant", "content": "Two tickets matched: T-1001 (Quota alert) and T-1002 (Backup late)."},
)

# (key, label, parameter path, schema fields merged into that parameter)
KW_CHANGES: tuple[tuple[str, str, tuple[str, ...], dict[str, Any]], ...] = (
    ("control", "no keyword (control)", (), {}),
    ("minLength", "minLength: 1 on queue", ("queue",), {"minLength": 1}),
    ("maxLength", "maxLength: 50 on queue", ("queue",), {"maxLength": 50}),
    ("pattern", "pattern ^[a-z-]+$ on queue", ("queue",), {"pattern": "^[a-z-]+$"}),
    ("minItems", "minItems: 1 on tags", ("tags",), {"minItems": 1}),
    ("maxItems", "maxItems: 10 on tags", ("tags",), {"maxItems": 10}),
    ("items-minLength", "minLength: 1 on items of tags", ("tags", "items"), {"minLength": 1}),
    ("uniqueItems", "uniqueItems: true on tags", ("tags",), {"uniqueItems": True}),
    ("minimum", "minimum: 1 on limit", ("limit",), {"minimum": 1}),
    ("maximum", "maximum: 100 on limit", ("limit",), {"maximum": 100}),
    ("exclusiveMinimum", "exclusiveMinimum: 0 on limit", ("limit",), {"exclusiveMinimum": 0}),
    ("default", "default: 10 on limit", ("limit",), {"default": 10}),
    ("format", "format: date on created_after", ("created_after",), {"format": "date"}),
    (
        "date-pattern",
        "date pattern on created_after",
        ("created_after",),
        {"pattern": r"^\d{4}-\d{2}-\d{2}$"},
    ),
    ("enum", "enum [open, closed] on status", ("status",), {"enum": ["open", "closed"]}),
)


def _kw_tool(path: tuple[str, ...], extra: Mapping[str, Any]) -> dict[str, Any]:
    params = copy.deepcopy(KW_PARAMS)
    if path:
        node = params["properties"][path[0]]
        for step in path[1:]:
            node = node[step]
        node.update(extra)
    return _fn("search_tickets", "Search the ticket system.", params)


def _kw_anyof_tool() -> dict[str, Any]:
    params = copy.deepcopy(KW_PARAMS)
    params["properties"]["status"] = {
        "anyOf": [{"type": "string"}, {"type": "null"}],
        "description": "Ticket status: open or closed.",
    }
    return _fn("search_tickets", "Search the ticket system.", params)


def check_keywords(args: dict[str, Any]) -> tuple[str, str]:
    """Correct only when all five arguments are right."""
    wrong = []
    for name, expected in KW_EXPECTED.items():
        got = args.get(name)
        if name == "tags":
            ok = isinstance(got, list) and sorted(map(str, got)) == expected
        else:
            ok = got == expected
        if not ok:
            wrong.append((name, got))
    if not wrong:
        return "ok", ""
    name, got = wrong[0]
    if got in ([], {}, "", None):
        return f"empty:{name}", json.dumps(got)
    return f"wrong:{name}", json.dumps(got)


def keyword_arms() -> list[Arm]:
    arms = [
        Arm("keywords", key, label, _kw_tool(path, extra), (KW_ASK,), (*KW_EARLIER, KW_ASK), check_keywords)
        for key, label, path, extra in KW_CHANGES
    ]
    arms.append(
        Arm(
            "keywords",
            "anyOf-null",
            "anyOf string or null on status",
            _kw_anyof_tool(),
            (KW_ASK,),
            (*KW_EARLIER, KW_ASK),
            check_keywords,
        )
    )
    return arms


# ---- suite: freeform

FF_DESCRIPTION = (
    "Search tickets with an Elasticsearch query. The creation date field is `created`. "
    "`query` is one Elasticsearch query clause. `sort` is a list of objects such as "
    '[{"created": {"order": "desc"}}]. `size` and `from` sit beside `query`, not inside it.'
)
FF_ASK = {
    "role": "user",
    "content": "Find tickets created between 2026-11-01 and 2026-11-07, newest first, at most 5.",
}
FF_EARLIER_ARGS = {
    "search_params": {
        "query": {"range": {"created": {"gte": "2026-10-01", "lte": "2026-10-07"}}},
        "sort": [{"created": {"order": "desc"}}],
        "size": 3,
    }
}
FF_EARLIER_ASK = {
    "role": "user",
    "content": "Find tickets created between 2026-10-01 and 2026-10-07, newest first, at most 3.",
}
FF_EARLIER_TAIL = (
    _result("call_probe_0001", {"total": 1, "tickets": [{"id": "T-2001", "created": "2026-10-03"}]}),
    {"role": "assistant", "content": "One ticket matched: T-2001, created 2026-10-03."},
)
JSON_TEXT_HINT = " Write this value as JSON text."


def _ff_tool(as_text: bool) -> dict[str, Any]:
    if as_text:
        query: dict[str, Any] = {"type": "string", "description": "The query clause." + JSON_TEXT_HINT}
        sort: dict[str, Any] = {"type": "string", "description": "Sort order." + JSON_TEXT_HINT}
    else:
        query = {"type": "object", "additionalProperties": True, "description": "The query clause."}
        sort = {
            "type": "array",
            "items": {"type": "object", "additionalProperties": True},
            "description": "Sort order.",
        }
    params = {
        "type": "object",
        "properties": {
            "search_params": {
                "type": "object",
                "properties": {
                    "query": query,
                    "sort": sort,
                    "size": {"type": "integer", "description": "How many tickets to return."},
                    "from": {"type": "integer", "description": "Offset of the first ticket."},
                },
                "required": ["query"],
            }
        },
        "required": ["search_params"],
    }
    return _fn("search_tickets", FF_DESCRIPTION, params)


def _ff_history(as_text: bool) -> tuple[dict[str, Any], ...]:
    args = copy.deepcopy(FF_EARLIER_ARGS)
    if as_text:  # the earlier call must match the parameter the model is now asked to fill
        sp = args["search_params"]
        sp["query"] = json.dumps(sp["query"])
        sp["sort"] = json.dumps(sp["sort"])
    return (FF_EARLIER_ASK, _call("call_probe_0001", "search_tickets", args), *FF_EARLIER_TAIL, FF_ASK)


def bad_keys(value: Any) -> list[str]:
    """Every key, at any depth, that is not a plain name."""
    found: list[str] = []
    if isinstance(value, dict):
        for key, inner in value.items():
            if not isinstance(key, str) or not PLAIN_KEY.fullmatch(key):
                found.append(str(key))
            found.extend(bad_keys(inner))
    elif isinstance(value, list):
        for inner in value:
            found.extend(bad_keys(inner))
    return found


def has_created_range(value: Any) -> bool:
    if isinstance(value, dict):
        rng = value.get("range")
        if isinstance(rng, dict) and isinstance(rng.get("created"), dict) and rng["created"]:
            return True
        return any(has_created_range(v) for v in value.values())
    if isinstance(value, list):
        return any(has_created_range(v) for v in value)
    return False


def _decode(value: Any, name: str) -> tuple[Any, tuple[str, str] | None]:
    """Strict json.loads for a JSON-text value. No loosening: the probe measures the raw reply."""
    if not isinstance(value, str):
        return value, (f"not_text:{name}", json.dumps(value))
    try:
        return json.loads(value), None
    except json.JSONDecodeError:
        return None, (f"not_json:{name}", value)


def make_freeform_check(as_text: bool) -> Checker:
    def check(args: dict[str, Any]) -> tuple[str, str]:
        sp = args.get("search_params")
        if isinstance(sp, str):
            return "collapsed_to_text", sp
        if not isinstance(sp, dict):
            return "wrong:search_params", json.dumps(sp)
        query, sort = sp.get("query"), sp.get("sort")
        if as_text:
            query, fault = _decode(query, "query")
            if fault:
                return fault
            if sort is not None:
                sort, fault = _decode(sort, "sort")
                if fault:
                    return fault
        if bad := bad_keys(sp) + (bad_keys(query) + bad_keys(sort) if as_text else []):
            return "corrupted_key", json.dumps(bad[0])
        if isinstance(query, str):
            return "collapsed_to_text", query
        if not query:
            return "empty:query", json.dumps(query)
        if any(k in query for k in ("size", "sort", "from")):
            return "siblings_inside_query", json.dumps(query)
        if not has_created_range(query):
            return "wrong:query", json.dumps(query)
        if sort is not None and not (isinstance(sort, list) and all(isinstance(s, dict) for s in sort)):
            return "wrong:sort", json.dumps(sort)
        return "ok", ""

    return check


def freeform_arms() -> list[Arm]:
    return [
        Arm(
            "freeform",
            "open-object",
            "query and sort as free-form objects",
            _ff_tool(False),
            (FF_ASK,),
            _ff_history(False),
            make_freeform_check(False),
        ),
        Arm(
            "freeform",
            "json-text",
            "query and sort as strings holding JSON text",
            _ff_tool(True),
            (FF_ASK,),
            _ff_history(True),
            make_freeform_check(True),
        ),
    ]


# ---- suite: untyped-array

UA_DESCRIPTION = (
    "Query inventory records. `conditions` is a list of [attribute, operator, value] triples, "
    'for example [["number", "in", [101, 102]]].'
)
UA_ASK = {
    "role": "user",
    "content": "Look up devices 48213, 48214 and 48377 and return their name and location.",
}


def _ua_tool(as_text: bool) -> dict[str, Any]:
    if as_text:
        conditions: dict[str, Any] = {"type": "string", "description": "The conditions." + JSON_TEXT_HINT}
    else:
        conditions = {"type": "array", "items": {}, "description": "The conditions."}
    params = {
        "type": "object",
        "properties": {
            "class_name": {"type": "string", "description": "Record class, for example Device."},
            "conditions": conditions,
            "attributes": {"type": "array", "items": {"type": "string"}, "description": "Fields to return."},
            "limit": {"type": "integer", "description": "Maximum records."},
        },
        "required": ["class_name", "conditions"],
    }
    return _fn("where_query", UA_DESCRIPTION, params)


def make_untyped_check(as_text: bool) -> Checker:
    def check(args: dict[str, Any]) -> tuple[str, str]:
        conditions = args.get("conditions")
        if as_text:
            conditions, fault = _decode(conditions, "conditions")
            if fault:
                return fault
        if not isinstance(conditions, list) or not conditions:
            return "empty:conditions", json.dumps(conditions)
        for cond in conditions:
            triple = isinstance(cond, list) and len(cond) == 3
            if not (triple and isinstance(cond[0], str) and isinstance(cond[1], str)):
                return "wrong:conditions", json.dumps(conditions)
        return "ok", ""

    return check


def untyped_array_arms() -> list[Arm]:
    return [
        Arm(
            "untyped-array",
            "declared",
            "conditions as an array with untyped items",
            _ua_tool(False),
            (UA_ASK,),
            (UA_ASK,),
            make_untyped_check(False),
        ),
        Arm(
            "untyped-array",
            "json-text",
            "conditions as a string holding JSON text",
            _ua_tool(True),
            (UA_ASK,),
            (UA_ASK,),
            make_untyped_check(True),
        ),
    ]


# ---- suite: return-path


def return_path_arms() -> list[Arm]:
    tool = _ff_tool(False)
    system = {
        "role": "system",
        "content": (
            "You have one tool, defined below as JSON. Reply with the call you would make as a "
            'single JSON object of the form {"name": "<tool name>", "arguments": {...}}. '
            "Reply with that JSON object only: no other text and no code fence.\n\n"
            + json.dumps(tool["function"], indent=2)
        ),
    }
    check = make_freeform_check(False)
    return [
        Arm(
            "return-path",
            "native",
            "native tool calling",
            tool,
            (FF_ASK,),
            _ff_history(False),
            check,
        ),
        Arm(
            "return-path",
            "plain-json",
            "no tools; the call written as JSON text",
            None,
            (system, FF_ASK),
            (system, FF_ASK),
            check,
            plain_json=True,
        ),
    ]


def all_arms() -> list[Arm]:
    return keyword_arms() + freeform_arms() + untyped_array_arms() + return_path_arms()


# --------------------------------------------------------------------------- one call


@dataclass
class CallResult:
    suite: str
    arm: str
    history: str
    sample: int
    ref: str
    status: int | None = None
    ms: int = 0
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    verdict: str = "error"  # ok, or a failure kind
    example: str = ""
    error: str = ""
    request_ids: dict[str, str] = field(default_factory=dict)


REQUEST_ID_HEADERS = ("x-request-id", "request-id", "x-amzn-requestid", "apim-request-id", "cf-ray")


def build_payload(
    arm: Arm, history: str, model: str, ref: str, stream: bool, max_tokens: int, extra: Mapping[str, Any]
) -> dict[str, Any]:
    messages = copy.deepcopy(list(arm.history if history == "history" else arm.fresh))
    # A unique reference on the last user message: gateways that cache identical requests
    # would otherwise replay one answer, and N repeats would be one sample.
    messages[-1]["content"] += f" (ref {ref})"
    payload: dict[str, Any] = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if arm.tool is not None:
        payload["tools"] = [arm.tool]
    if stream:
        payload["stream"] = True
    payload.update(extra)
    return payload


def _strip_fence(text: str) -> str:
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    return match.group(1) if match else text


def _read_stream(resp: httpx.Response) -> tuple[str, list[dict[str, str]], str | None, int | None]:
    content, calls, finish, prompt_tokens = "", {}, None, None
    for line in resp.iter_lines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(chunk.get("usage"), dict):
            prompt_tokens = chunk["usage"].get("prompt_tokens", prompt_tokens)
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            content += delta.get("content") or ""
            for tc in delta.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                slot["name"] += fn.get("name") or ""
                slot["arguments"] += fn.get("arguments") or ""
            finish = choice.get("finish_reason") or finish
    return content, [calls[i] for i in sorted(calls)], finish, prompt_tokens


def _read_body(body: Any) -> tuple[str, list[dict[str, str]], str | None, int | None]:
    choice = (body.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    calls = [
        {
            "name": (tc.get("function") or {}).get("name") or "",
            "arguments": (tc.get("function") or {}).get("arguments") or "",
        }
        for tc in message.get("tool_calls") or []
    ]
    usage = body.get("usage") or {}
    return message.get("content") or "", calls, choice.get("finish_reason"), usage.get("prompt_tokens")


def classify(arm: Arm, content: str, calls: Sequence[Mapping[str, str]]) -> tuple[str, str]:
    """Turn a reply into (verdict, example). `ok` or a failure kind."""
    if arm.plain_json:
        try:
            call = json.loads(_strip_fence(content))
        except json.JSONDecodeError:
            return ("empty_reply", "") if not content.strip() else ("not_json:reply", content)
        args = call.get("arguments") if isinstance(call, dict) else None
        if not isinstance(args, dict):
            return "wrong:reply", content
        return arm.check(args)
    if not calls:
        return ("empty_reply", "") if not content.strip() else ("no_tool_call", content)
    raw = calls[0]["arguments"]
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return "not_json:arguments", raw
    if not isinstance(args, dict):
        return "wrong:arguments", json.dumps(args)
    return arm.check(args)


def run_call(
    client: httpx.Client,
    url: str,
    arm: Arm,
    history: str,
    sample: int,
    model: str,
    stream: bool,
    max_tokens: int,
    extra: Mapping[str, Any],
) -> CallResult:
    ref = uuid.uuid4().hex[:8]
    result = CallResult(arm.suite, arm.key, history, sample, ref)
    payload = build_payload(arm, history, model, ref, stream, max_tokens, extra)
    started = time.monotonic()
    try:
        if stream:
            with client.stream("POST", url, json=payload) as resp:
                result.status = resp.status_code
                result.request_ids = {h: resp.headers[h] for h in REQUEST_ID_HEADERS if h in resp.headers}
                if resp.status_code != 200:
                    resp.read()
                    result.verdict = f"http_{resp.status_code}"
                    result.error = resp.text[:ERROR_CHARS]
                    return result
                content, calls, finish, tokens = _read_stream(resp)
        else:
            resp = client.post(url, json=payload)
            result.status = resp.status_code
            result.request_ids = {h: resp.headers[h] for h in REQUEST_ID_HEADERS if h in resp.headers}
            if resp.status_code != 200:
                result.verdict = f"http_{resp.status_code}"
                result.error = resp.text[:ERROR_CHARS]
                return result
            content, calls, finish, tokens = _read_body(resp.json())
    except (httpx.HTTPError, ValueError) as exc:
        result.verdict = "transport_error"
        result.error = f"{type(exc).__name__}: {exc}"[:ERROR_CHARS]
        return result
    finally:
        result.ms = int((time.monotonic() - started) * 1000)
    result.finish_reason, result.prompt_tokens = finish, tokens
    verdict, example = classify(arm, content, calls)
    if verdict != "ok" and finish == "length":
        verdict = "hit_output_limit"
    result.verdict, result.example = verdict, example[:EXAMPLE_CHARS]
    return result


# --------------------------------------------------------------------------- report


def render_report(results: Sequence[CallResult], arms: Sequence[Arm]) -> str:
    labels = {(a.suite, a.key): a.label for a in arms}
    groups: dict[tuple[str, str, str], list[CallResult]] = {}
    for r in results:
        groups.setdefault((r.suite, r.arm, r.history), []).append(r)
    lines: list[str] = []
    last_suite = None
    for (suite, arm, history), rows in groups.items():
        if suite != last_suite:
            lines += ["", f"== {suite}"]
            last_suite = suite
        ok = sum(1 for r in rows if r.verdict == "ok")
        pct = round(100 * ok / len(rows))
        tokens = sorted({r.prompt_tokens for r in rows if r.prompt_tokens is not None})
        tok = f"{tokens[0]}-{tokens[-1]}" if tokens else "n/a"
        lines.append(f"{labels[(suite, arm)]:<46} {history:<8} {ok:>3}/{len(rows):<3} ({pct:>3}%)  prompt_tokens {tok}")
        kinds = Counter(r.verdict for r in rows if r.verdict != "ok")
        for kind, count in kinds.most_common():
            sample = next((r.example or r.error for r in rows if r.verdict == kind and (r.example or r.error)), "")
            lines.append(f"    {count:>3} x {kind:<24} {sample!r}" if sample else f"    {count:>3} x {kind}")
    return "\n".join(lines).lstrip("\n")


# --------------------------------------------------------------------------- cli


class UsageError(Exception):
    pass


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="model id as the endpoint names it")
    p.add_argument("--suite", default="all", help=f"comma list of {', '.join(SUITES)}, or all")
    p.add_argument("--arms", default="", help="comma list of arm keys to keep (default: every arm)")
    p.add_argument("--history", default="both", choices=("fresh", "history", "both"))
    p.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="calls per arm")
    p.add_argument("--stream", action="store_true", help="request a streamed reply")
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument(
        "--param", action="append", default=[], metavar="KEY=JSON", help="extra body field, e.g. temperature=0"
    )
    p.add_argument("--extra-body", default="", metavar="JSON", help="object merged into every request body")
    p.add_argument("--header", action="append", default=[], metavar="NAME=VALUE", help="extra request header")
    p.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS, help="refuse a larger plan")
    p.add_argument("--json", dest="json_out", default="", metavar="FILE", help="write every call record here")
    p.add_argument("--dry-run", action="store_true", help="print the plan; make no calls")
    return p.parse_args(argv)


def build_extra(args: argparse.Namespace) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if args.extra_body:
        try:
            body = json.loads(args.extra_body)
        except json.JSONDecodeError as exc:
            raise UsageError(f"--extra-body is not JSON: {exc}") from exc
        if not isinstance(body, dict):
            raise UsageError("--extra-body must be a JSON object")
        extra.update(body)
    for item in args.param:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise UsageError(f"--param needs KEY=JSON, got {item!r}")
        try:
            extra[key] = json.loads(raw)
        except json.JSONDecodeError:
            extra[key] = raw
    return extra


def build_plan(args: argparse.Namespace) -> list[tuple[Arm, str]]:
    wanted = SUITES if args.suite == "all" else tuple(s.strip() for s in args.suite.split(","))
    if unknown := [s for s in wanted if s not in SUITES]:
        raise UsageError(f"unknown suite: {', '.join(unknown)}")
    keep = {a.strip() for a in args.arms.split(",") if a.strip()}
    arms = [a for a in all_arms() if a.suite in wanted and (not keep or a.key in keep)]
    if not arms:
        raise UsageError("no arms selected")
    histories = HISTORIES if args.history == "both" else (args.history,)
    plan = []
    for arm in arms:
        for history in histories:
            if history == "history" and arm.history == arm.fresh:
                continue  # this arm has no history variant
            plan.append((arm, history))
    if args.samples < 1:
        raise UsageError("--samples must be at least 1")
    if len(plan) * args.samples > args.max_calls:
        raise UsageError(
            f"plan is {len(plan) * args.samples} calls, over --max-calls {args.max_calls}; "
            "narrow --suite/--arms/--history or raise --max-calls"
        )
    return plan


def main(argv: Sequence[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        plan = build_plan(args)
        extra = build_extra(args)
        headers = {}
        for item in args.header:
            name, sep, value = item.partition("=")
            if not sep or not name:
                raise UsageError(f"--header needs NAME=VALUE, got {item!r}")
            headers[name] = value
        total = len(plan) * args.samples
        if args.dry_run:
            print(f"gemma-toolcall-probe {PROBE_VERSION} dry run: {total} calls, model {args.model}")
            for arm, history in plan:
                print(f"  {arm.suite:<14} {arm.key:<18} {history:<8} x{args.samples}")
            return 0
        base, key = os.environ.get(ENV_BASE_URL, "").rstrip("/"), os.environ.get(ENV_API_KEY, "")
        if not base:
            raise UsageError(f"set {ENV_BASE_URL}")
    except UsageError as exc:
        print(f"usage error: {exc}", file=sys.stderr)
        return 2
    if key:
        headers["Authorization"] = f"Bearer {key}"
    timeout = httpx.Timeout(READ_TIMEOUT_S, connect=CONNECT_TIMEOUT_S)
    results: list[CallResult] = []
    arms = [arm for arm, _ in plan]
    with httpx.Client(headers=headers, timeout=timeout, transport=transport) as client:
        done = 0
        for arm, history in plan:
            for sample in range(args.samples):
                results.append(
                    run_call(
                        client,
                        f"{base}/chat/completions",
                        arm,
                        history,
                        sample,
                        args.model,
                        args.stream,
                        args.max_tokens,
                        extra,
                    )
                )
                done += 1
                print(f"\r{done}/{total}", end="", file=sys.stderr, flush=True)
                if transport is None:
                    time.sleep(PAUSE_S)
    print(file=sys.stderr)
    mode = "stream" if args.stream else "nonstream"
    print(f"gemma-toolcall-probe {PROBE_VERSION} model={args.model} mode={mode} samples={args.samples} calls={total}")
    print(render_report(results, arms))
    if args.json_out:
        record = {
            "probe_version": PROBE_VERSION,
            "model": args.model,
            "mode": mode,
            "samples": args.samples,
            "extra_body_keys": sorted(extra),
            "calls": [asdict(r) for r in results],
        }
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=2)
    return 0  # model and transport failures are findings, not probe errors


if __name__ == "__main__":
    sys.exit(main())
