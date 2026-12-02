"""Offline tests: no network. Replies are served by httpx.MockTransport."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gemma_toolcall_probe as probe

GOOD_KW = {
    "queue": "network",
    "status": "open",
    "limit": 5,
    "tags": ["urgent", "outage"],
    "created_after": "2026-11-01",
}
GOOD_QUERY = {"range": {"created": {"gte": "2026-11-01", "lte": "2026-11-07"}}}
GOOD_SORT = [{"created": {"order": "desc"}}]


def arm(suite: str, key: str) -> probe.Arm:
    return next(a for a in probe.all_arms() if a.suite == suite and a.key == key)


def tool_reply(arguments: object, finish: str = "tool_calls") -> dict:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {
        "choices": [
            {
                "finish_reason": finish,
                "message": {
                    "content": "",
                    "tool_calls": [{"function": {"name": "search_tickets", "arguments": raw}}],
                },
            }
        ],
        "usage": {"prompt_tokens": 321},
    }


# ---- checkers


def test_keywords_all_five_right_is_ok() -> None:
    assert probe.check_keywords(GOOD_KW) == ("ok", "")


@pytest.mark.parametrize(
    ("change", "verdict"),
    [
        ({"queue": ":"}, "wrong:queue"),
        ({"queue": "-------network-------"}, "wrong:queue"),
        ({"tags": []}, "empty:tags"),
        ({"tags": [")->urgent", "outage"]}, "wrong:tags"),
        ({"limit": "5"}, "wrong:limit"),
    ],
)
def test_keywords_flags_the_damaged_parameter(change: dict, verdict: str) -> None:
    assert probe.check_keywords({**GOOD_KW, **change})[0] == verdict


def test_freeform_object_ok_and_damage_forms() -> None:
    check = probe.make_freeform_check(False)
    assert check({"search_params": {"query": GOOD_QUERY, "sort": GOOD_SORT, "size": 5}})[0] == "ok"
    stray = {"search_params": {"query": {",range": {",created": {",gte": "2026-11-01"}}}}}
    assert check(stray) == ("corrupted_key", '",range"')
    assert check({"search_params": {"query": {}, "sort": []}})[0] == "empty:query"
    assert check({"search_params": "{query:{range:{}},size:2}} and more"})[0] == "collapsed_to_text"
    nested = {"search_params": {"query": {**GOOD_QUERY, "size": 5}}}
    assert check(nested)[0] == "siblings_inside_query"
    assert check({"search_params": {"query": GOOD_QUERY, "sort": {"created": "desc"}}})[0] == "wrong:sort"


def test_freeform_json_text_is_parsed_strictly() -> None:
    check = probe.make_freeform_check(True)
    good = {"search_params": {"query": json.dumps(GOOD_QUERY), "sort": json.dumps(GOOD_SORT)}}
    assert check(good)[0] == "ok"
    loose = {"search_params": {"query": "range: { created: { gte: 2026-11-01 } }"}}
    assert check(loose)[0] == "not_json:query"
    trailing = {"search_params": {"query": json.dumps(GOOD_QUERY) + "},size:5,source:["}}
    assert check(trailing)[0] == "not_json:query"
    assert check({"search_params": {"query": GOOD_QUERY}})[0] == "not_text:query"


def test_untyped_array_checks_triples() -> None:
    declared = probe.make_untyped_check(False)
    assert declared({"conditions": [["number", "in", [48213, 48214]]]})[0] == "ok"
    assert declared({"conditions": [[True, True, True]]})[0] == "wrong:conditions"
    assert declared({"conditions": [[None, None, None]]})[0] == "wrong:conditions"
    assert declared({"conditions": []})[0] == "empty:conditions"
    as_text = probe.make_untyped_check(True)
    assert as_text({"conditions": '[["number", "in", [48213]]]'})[0] == "ok"


def test_bad_keys_allows_dots_and_at() -> None:
    assert probe.bad_keys({"a.b": {"@timestamp": 1, "ok-key": [{"x": 1}]}}) == []
    assert probe.bad_keys({'"mode"': 1, "theme softmax": 2, "": 3}) == ['"mode"', "theme softmax", ""]


# ---- classify


def test_classify_native_paths() -> None:
    a = arm("keywords", "control")
    assert probe.classify(a, "", [{"name": "search_tickets", "arguments": json.dumps(GOOD_KW)}])[0] == "ok"
    assert probe.classify(a, "Here are the tickets", [])[0] == "no_tool_call"
    assert probe.classify(a, "  ", [])[0] == "empty_reply"
    assert probe.classify(a, "", [{"name": "x", "arguments": "{broken"}])[0] == "not_json:arguments"


def test_classify_plain_json_accepts_a_fence_and_rejects_prose() -> None:
    a = arm("return-path", "plain-json")
    call = {"name": "search_tickets", "arguments": {"search_params": {"query": GOOD_QUERY}}}
    assert probe.classify(a, json.dumps(call), [])[0] == "ok"
    assert probe.classify(a, "```json\n" + json.dumps(call) + "\n```", [])[0] == "ok"
    assert probe.classify(a, "Sure! " + json.dumps(call), [])[0] == "not_json:reply"
    assert probe.classify(a, "", [])[0] == "empty_reply"


# ---- payload and plan


def test_payload_carries_a_unique_ref_tools_and_extra_body() -> None:
    a = arm("keywords", "minLength")
    one = probe.build_payload(a, "history", "m", "aaaa1111", False, 512, {"user": "probe"})
    two = probe.build_payload(a, "history", "m", "bbbb2222", False, 512, {})
    assert one["messages"][-1]["content"].endswith("(ref aaaa1111)")
    assert one["messages"][-1]["content"] != two["messages"][-1]["content"]
    assert one["tools"][0]["function"]["parameters"]["properties"]["queue"]["minLength"] == 1
    assert one["user"] == "probe" and "stream" not in one
    assert [m["role"] for m in one["messages"]] == ["user", "assistant", "tool", "assistant", "user"]
    assert "(ref" not in a.history[-1]["content"]  # the arm itself is not mutated


def test_plain_json_arm_sends_no_tools() -> None:
    payload = probe.build_payload(arm("return-path", "plain-json"), "fresh", "m", "r", False, 512, {})
    assert "tools" not in payload and payload["messages"][0]["role"] == "system"


def test_json_text_history_matches_the_string_parameter() -> None:
    earlier = arm("freeform", "json-text").history[1]["tool_calls"][0]["function"]["arguments"]
    assert isinstance(json.loads(earlier)["search_params"]["query"], str)


def test_only_the_changed_parameter_differs_from_control() -> None:
    control = arm("keywords", "control").tool
    changed = arm("keywords", "maxItems").tool
    assert changed["function"]["parameters"]["properties"]["tags"].pop("maxItems") == 10
    assert changed == control


def test_plan_guard_and_usage_errors() -> None:
    assert probe.main(["--model", "m", "--suite", "nope", "--dry-run"]) == 2
    assert probe.main(["--model", "m", "--max-calls", "10", "--dry-run"]) == 2
    assert probe.main(["--model", "m", "--suite", "freeform", "--dry-run"]) == 0


# ---- end to end against a mock host


def test_run_counts_keyword_damage_and_never_prints_the_key(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        assert request.headers["authorization"] == "Bearer sk-secret-value"
        queue = body["tools"][0]["function"]["parameters"]["properties"]["queue"]
        if "minLength" in queue:
            return httpx.Response(200, json=tool_reply({**GOOD_KW, "queue": ":"}))
        return httpx.Response(200, json=tool_reply(GOOD_KW))

    monkeypatch.setenv(probe.ENV_BASE_URL, "https://host.invalid/v1/")
    monkeypatch.setenv(probe.ENV_API_KEY, "sk-secret-value")
    out = tmp_path / "run.json"
    code = probe.main(
        [
            "--model",
            "gemma-test",
            "--suite",
            "keywords",
            "--arms",
            "control,minLength",
            "--history",
            "fresh",
            "--samples",
            "3",
            "--json",
            str(out),
        ],
        transport=httpx.MockTransport(handler),
    )
    text = capsys.readouterr()
    assert code == 0 and len(seen) == 6
    assert len({b["messages"][-1]["content"] for b in seen}) == 6  # every call is unique
    assert "no keyword (control)" in text.out and "3/3" in text.out
    assert "0/3" in text.out and "wrong:queue" in text.out
    assert "sk-secret-value" not in text.out + text.err + out.read_text()
    record = json.loads(out.read_text())
    assert [c["verdict"] for c in record["calls"]] == ["ok"] * 3 + ["wrong:queue"] * 3
    assert record["calls"][0]["prompt_tokens"] == 321


def test_http_error_stream_and_output_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(probe.ENV_BASE_URL, "https://host.invalid/v1")
    client_args = ("https://host.invalid/v1/chat/completions",)

    rejected = httpx.MockTransport(lambda r: httpx.Response(400, text="rejected by the target"))
    with httpx.Client(transport=rejected) as client:
        r = probe.run_call(client, *client_args, arm("keywords", "uniqueItems"), "fresh", 0, "m", False, 512, {})
    assert r.verdict == "http_400" and "rejected" in r.error

    cut = httpx.MockTransport(lambda r: httpx.Response(200, json=tool_reply('{"search_params":"{query', "length")))
    with httpx.Client(transport=cut) as client:
        r = probe.run_call(client, *client_args, arm("freeform", "open-object"), "fresh", 0, "m", False, 512, {})
    assert r.verdict == "hit_output_limit" and r.finish_reason == "length"

    args = json.dumps(GOOD_KW)
    chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [{"index": 0, "function": {"name": "search_tickets", "arguments": args[:20]}}]
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": args[20:]}}]},
                    "finish_reason": "tool_calls",
                }
            ]
        },
    ]
    sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    streamed = httpx.MockTransport(lambda r: httpx.Response(200, text=sse))
    with httpx.Client(transport=streamed) as client:
        r = probe.run_call(client, *client_args, arm("keywords", "control"), "fresh", 0, "m", True, 512, {})
    assert r.verdict == "ok" and r.finish_reason == "tool_calls"
