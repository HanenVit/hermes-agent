"""Only official Codex OAuth attempts native compaction independent of model name.

Both the destination capability (``resolve_native_compaction_capabilities``) and the
per-request gate (``native_compaction_context_management``) must agree, and the request
gate must exclude relays even when a trusted proxy advertises native compaction.
"""

from types import SimpleNamespace

import pytest

from agent.compaction.modes.native import (
    native_compaction_context_management,
    resolve_native_compaction_capabilities,
)

_CODEX = "https://chatgpt.com/backend-api/codex"


@pytest.mark.parametrize("model,provider,base_url,eligible", [
    ("future-model", "openai-codex", _CODEX, True),
    ("future-model", "openai", _CODEX, False),
    ("future-model", "openai-codex", "https://relay.example/v1", False),
    ("future-model", "openai-api", "https://api.openai.com/v1", False),
    ("gpt-5.2", "openai-codex", _CODEX, True),
    ("gpt-5.2", "openai-api", "https://api.openai.com/v1", False),
    ("gpt-6.1-sol", "openai-codex", _CODEX, True),
    ("gpt-6-luna", "openai-codex", _CODEX, True),
    (None, "openai-codex", _CODEX, False),
    ("  ", "openai-codex", _CODEX, False),
    ("gpt-6-astra", "openai-codex", _CODEX, True),
    ("gpt-6.2-astra", "openai-codex", _CODEX, True),
    ("gpt-6.2-astra", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.2-astra", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.2-astra-900k", "openai-codex", _CODEX, True),
    ("gpt-6.2-sol", "openai-codex", _CODEX, True),
    ("gpt-6.2-sol", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.2-sol", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.2-sol-900k", "openai-codex", _CODEX, True),
    ("gpt-6.3-astra", "openai-codex", _CODEX, True),
    ("gpt-6.3-astra", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.3-astra", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.3-astra-900k", "openai-codex", _CODEX, True),
    ("gpt-6.3-astra-900k", "openai", "https://api.openai.com/v1", False),
    ("gpt-6.3-astra-900k", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6.3-astra-900k", "openai", _CODEX, False),
    ("openai/gpt-6.3-astra", "openai-codex", _CODEX, True),
    ("GPT-6-ASTRA", "openai-codex", "https://chatgpt.com:443/backend-api/codex/", True),
    ("gpt-6-astra-900k", "openai-codex", _CODEX, True),
    ("gpt-6-astra-900k", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6-astra-900k", "openai", "https://api.openai.com/v1", False),
    ("gpt-6-astra", "openai", "https://api.openai.com/v1", False),
    ("gpt-6-astra", "openai", _CODEX, False),
    ("gpt-6-astra", "openai-codex", "https://relay.example/v1", False),
    ("gpt-6-astra", "openai-codex", "https://chatgpt.com.example/backend-api/codex", False),
    ("gpt-6-astra", "openai-codex", "http://chatgpt.com/backend-api/codex", False),
    ("gpt-6-astra", "openai-codex", None, False),
    ("gpt-5.6", "openai", "https://api.openai.com/v1", True),
    ("gpt-5.6", "openai-codex", _CODEX, True),
    ("gpt-5.6", "openai-codex", "https://relay.example/v1", False),
])
def test_codex_capability_and_request_gate_agree(model, provider, base_url, eligible):
    is_codex = provider == "openai-codex"
    resolved = resolve_native_compaction_capabilities(
        model=model, provider=provider, base_url=base_url, is_codex_backend=is_codex,
    )
    assert resolved["native_compaction"] is eligible
    agent = SimpleNamespace(
        model=model, provider=provider, base_url=base_url,
        codex_responses_native_compaction=True, compression_enabled=True,
        capabilities={"openai_native_compaction": True},
    )
    # A stale positive capability after a route switch must not override the current URL.
    for runtime in (None, resolved, {"native_compaction": True}):
        agent.runtime_capabilities = runtime
        payload = native_compaction_context_management(agent, is_codex_backend=is_codex)
        assert (payload is not None) is eligible


def _native_codex_agent(model, tmp_path, monkeypatch, *, mode=None):
    from run_agent import AIAgent

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    setting = "" if mode is None else f"  codex_responses_native: {mode}\n"
    (tmp_path / "config.yaml").write_text(
        f"compression:\n{setting}  codex_responses_compact_threshold: 2048\n", encoding="utf-8",
    )
    return AIAgent(
        model=model, provider="openai-codex", api_mode="codex_responses",
        base_url=_CODEX, api_key="test-key", quiet_mode=True, skip_context_files=True,
        skip_memory=True, enabled_toolsets=[],
    )


def _checkpoint_history(model):
    return [
        {"role": "user", "content": "start"},
        {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "continue"},
        {"role": "assistant", "content": "OK", "codex_reasoning_items": [{
            "type": "compaction", "encrypted_content": "sealed",
            "_issuer_kind": "codex_backend", "_issuer_model": model,
        }]},
    ]


@pytest.mark.parametrize("model", ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra"])
def test_large_context_picker_replays_checkpoint_only_with_native_compaction(model, tmp_path, monkeypatch):
    agent = _native_codex_agent(f"{model}-900k", tmp_path, monkeypatch)
    history = [*_checkpoint_history(model), {"role": "user", "content": "next"}]

    def request():
        kwargs = agent._build_api_kwargs(history, tools_for_api=[])
        return agent._get_transport().preflight_kwargs(kwargs, sanitize_harmony_tokens=True)

    wire = request()
    assert wire["model"] == model
    assert wire["context_management"] == [{"type": "compaction", "compact_threshold": 2048}]
    assert wire["input"][0] == {"type": "compaction", "encrypted_content": "sealed"}
    old_reply = [{"type": "output_text", "text": "old reply"}]
    assert not any(item.get("content") == old_reply for item in wire["input"])

    monkeypatch.setattr(agent, "codex_responses_native_compaction", False)
    local = request()
    assert "context_management" not in local
    assert not any(item.get("type") == "compaction" for item in local["input"])
    assert any(item.get("content") == old_reply for item in local["input"])


@pytest.mark.parametrize("mode", [None, "true"])
def test_new_codex_model_retries_without_native_compaction_on_rejection(tmp_path, monkeypatch, mode):
    agent = _native_codex_agent("future-model", tmp_path, monkeypatch, mode=mode)
    requests = []

    class UnsupportedParameter(Exception):
        status_code = 400

    def respond(kwargs):
        requests.append(kwargs)
        if "context_management" in kwargs:
            raise UnsupportedParameter("Unknown parameter: 'context_management'")
        return SimpleNamespace(
            output=[], output_text="OK", status="completed", model=agent.model,
            usage=SimpleNamespace(input_tokens=5, output_tokens=1, total_tokens=6),
        )

    monkeypatch.setattr(agent, "_interruptible_api_call", respond)
    result = agent.run_conversation("Say OK", conversation_history=_checkpoint_history(agent.model))

    assert result["final_response"] == "OK"
    first, retry = requests
    assert first["context_management"] == [{"type": "compaction", "compact_threshold": 2048}]
    assert first["input"][0]["type"] == "compaction"
    assert "context_management" not in retry
    assert not any(item.get("type") == "compaction" for item in retry["input"])
    assert any(item.get("content") == [{"type": "output_text", "text": "old reply"}] for item in retry["input"])
    assert agent.compression_enabled
    assert native_compaction_context_management(agent, is_codex_backend=True) is None
    # A provider's rejection is not a profile opt-out and must not follow a model switch.
    agent.switch_model("gpt-6.3-astra-900k", "openai-codex", api_key="test-key", base_url=_CODEX,
                       api_mode="codex_responses")
    assert native_compaction_context_management(agent, is_codex_backend=True)


@pytest.mark.parametrize("mode", ["auto", "false", '"off"', '"false"', "true", "unknown"])
def test_policy_tracks_the_current_destination_not_the_starting_provider(tmp_path, monkeypatch, mode):
    agent = _native_codex_agent("gpt-5.6", tmp_path, monkeypatch, mode=mode)
    agent.capabilities = {"openai_native_compaction": True}
    for provider, url, expected in [
        ("openai-codex", _CODEX, mode in {"auto", "true"}),
        ("openai", "https://api.openai.com/v1", mode == "true"),
        ("openai-codex", "https://relay.example/v1", False),
        ("openai-codex", _CODEX, mode in {"auto", "true"}),
    ]:
        agent.provider, agent.base_url = provider, url
        native = native_compaction_context_management(agent, is_codex_backend=provider == "openai-codex")
        assert (native is not None) is expected


@pytest.mark.parametrize("platform", ["cli", "desktop", "tui"])
def test_old_false_is_preserved_and_offered_auto_once_per_profile(tmp_path, monkeypatch, platform):
    from agent.status_output import deliver_kept_startup_notices
    from hermes_cli import config

    agent = _native_codex_agent("gpt-6.3-astra-900k", tmp_path, monkeypatch, mode="false")
    messages = []
    agent.notice_callback = lambda notice: messages.append(notice.text)
    agent.status_callback = lambda kind, text: messages.append(text)
    agent.platform = "cron"
    deliver_kept_startup_notices(agent)
    agent.platform = "cli"
    agent._oneshot_session = True
    deliver_kept_startup_notices(agent)
    assert not messages
    agent._oneshot_session = False
    agent.platform = platform
    deliver_kept_startup_notices(agent)
    deliver_kept_startup_notices(agent)
    offers = [text for text in messages if "hermes config set compression.codex_responses_native auto" in text]
    assert len(offers) == 1
    assert ("gateway host" in offers[0]) is (platform != "cli")
    assert config.read_user_config_raw()["compression"]["codex_responses_native"] is False
    assert native_compaction_context_management(agent, is_codex_backend=True) is None


def test_installer_and_cli_preserve_the_three_native_modes(tmp_path, monkeypatch):
    from hermes_cli import config

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert config.seed_config_file(config.get_config_path())
    key = "codex_responses_native"
    assert config.load_config()["compression"][key] == "auto"
    for value, expected in [("false", False), ("true", True), ("auto", "auto")]:
        config.set_config_value(f"compression.{key}", value)
        assert config.load_config()["compression"][key] == expected


@pytest.mark.parametrize("parameter", [False, True])
@pytest.mark.parametrize("next_input", ["oversize", "fits", "other_history", "middleware", "output_cap"])
def test_next_input_after_failed_checkpoint_recovery(tmp_path, monkeypatch, parameter, next_input):
    import json

    import httpx

    from agent.chat_completion_helpers import estimate_request_context_tokens
    from hermes_cli import middleware
    from tests.agent.test_run_agent_codex_responses import _codex_message_response

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch, mode="true")
    agent.max_tokens = 40_000
    history = _checkpoint_history(agent.model)
    history[1]["content"] = "independent " * 79_000
    failed_turn = []

    def reject(client, request, **kwargs):
        body = json.loads(request.content)
        failed_turn.append(body)
        if len(failed_turn) == 1:
            code, msg = "invalid_encrypted_content", "The encrypted content could not be verified."
            if parameter:
                code, msg = "invalid_request_error", "Unknown parameter: 'context_management'"
        else:
            code, msg = "context_length_exceeded", "maximum context length exceeded"
        return httpx.Response(400, request=request, json={"error": {"code": code, "message": msg}})

    monkeypatch.setattr(httpx.Client, "send", reject)
    failed = agent.run_conversation("FIRST_TASK", conversation_history=history)
    assert failed["failure_reason"] == "context_overflow"
    assert failed_turn[0]["input"][0]["type"] == "compaction"
    assert len(failed_turn) <= 2  # a local refusal may already have withheld the retry
    if len(failed_turn) == 2:
        size = estimate_request_context_tokens(failed_turn[1])
        assert size < agent.context_compressor.context_length < size + agent.max_tokens

    # A separate user turn, not another attempt of the previous one.
    prior = failed["messages"]
    if next_input == "other_history":
        prior = [{"role": "user", "content": "different"}, history[1]]
    if next_input in ("fits", "middleware", "output_cap"):
        agent.max_tokens = 8_000
    if next_input in ("middleware", "output_cap"):
        apply = middleware.apply_llm_request_middleware

        def enlarge(*args, **kwargs):
            result = apply(*args, **kwargs)
            result.payload["extra_body"] = (
                {"instructions": "large " * 30_000} if next_input == "middleware" else {"max_output_tokens": 40_000}
            )
            return result

        monkeypatch.setattr(middleware, "apply_llm_request_middleware", enlarge)
    sent = []
    monkeypatch.setattr(agent, "_interruptible_api_call", lambda body: sent.append(body) or _codex_message_response("ok"))
    result = agent.run_conversation("NEXT_TASK", conversation_history=prior)
    if next_input in ("fits", "other_history"):
        assert len(sent) == 1 and result["final_response"] == "ok"
    else:
        assert len(sent) == 0
        assert result["failure_reason"] == "context_overflow"
        assert not result.get("compression_exhausted")
        assert result["api_calls"] == 0
        for text in ("FIRST_TASK", "NEXT_TASK"):
            # Alternation repair can merge consecutive user rows.
            assert sum(str(row.get("content")).count(text) for row in result["messages"] if row["role"] == "user") == 1


@pytest.mark.parametrize("parameter,case", [
    (False, "compact"), (True, "compact"), (False, "disabled"), (True, "oversize_input"),
    (True, "still_too_large"), (False, "no_progress"), (False, "timeout"), (True, "tool"),
    (False, "oversize_tail"),
])
def test_next_input_waits_for_restored_history_compaction(tmp_path, monkeypatch, parameter, case):
    import json

    import httpx

    from agent.chat_completion_helpers import estimate_request_context_tokens
    from tests.agent.test_run_agent_codex_responses import _patch_agent_bootstrap

    with_tool = case in ("tool", "oversize_tail")
    if with_tool:
        _patch_agent_bootstrap(monkeypatch)
    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch, mode="true")
    agent.max_tokens = 40_000
    history = _checkpoint_history(agent.model)
    history[2:2] = [row for i in range(39) for row in (
        {"role": "user", "content": f"old question {i}"},
        {"role": "assistant", "content": "independent " * 2000},
    )]
    requests, summaries, calls = [], [], []
    task = "NEXT_TASK: проверь отчёт. Не публикуй."
    if case == "oversize_input":
        task += " oversized" * 120_000
    if with_tool:
        from agent.prompt_builder import steer_user_row
        from tests.agent.test_compressor_unread_delegation_results import _result_row

        output = "TOOL_RESULT" + (" finding." * 45_000 if case == "oversize_tail" else "")

        def execute(assistant, messages, task_id, *args):
            for call in assistant.tool_calls:
                calls.append(call.id)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
            messages.extend([steer_user_row("CORRECTION: только локально"), _result_row(5, 2000)])

        monkeypatch.setattr(agent, "_execute_tool_calls", execute)

    def send(client, request, **kwargs):
        body = json.loads(request.content)
        requests.append(body)
        if with_tool and len(requests) == 1:
            item = {"type": "function_call", "name": "terminal", "id": "fc_A", "call_id": "call_A",
                    "arguments": '{"command":"pwd"}', "status": "completed"}
            return success(request, item, [])
        if len(requests) == 1 + with_tool:
            code, msg = "invalid_encrypted_content", "The encrypted content could not be verified."
            if parameter:
                code, msg = "invalid_request_error", "Unknown parameter: 'context_management'"
            return httpx.Response(400, request=request, json={"error": {"code": code, "message": msg}})
        if task not in str(body["input"]):
            return httpx.Response(400, request=request, json={"error": {
                "code": "context_length_exceeded", "message": "maximum context length exceeded",
            }})
        item = {"type": "message", "role": "assistant", "id": "msg_ok", "status": "completed",
                "content": [{"type": "output_text", "text": "DONE", "annotations": []}]}
        return success(request, item, [{"type": "response.output_text.delta", "item_id": "msg_ok",
                                        "delta": "DONE", "output_index": 0, "content_index": 0}])

    def success(request, item, events):
        response = {"id": "resp_ok", "object": "response", "created_at": 1, "status": "completed",
                    "model": agent.model, "output": [item]}
        events += [
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": response},
        ]
        return httpx.Response(200, request=request, headers={"Content-Type": "text/event-stream"},
                              content="".join(f"data: {json.dumps(event)}\n\n" for event in events))

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(agent.context_compressor, "_generate_summary",
                        lambda *a, **kw: summaries.append(1) or "BRIEF_HISTORY")
    agent.max_compression_attempts = 0
    failed = agent.run_conversation("FIRST_TASK", conversation_history=history)
    assert requests[0]["input"][0]["type"] == "compaction"
    assert failed["failure_reason"] == "context_overflow"
    assert not summaries
    before = len(requests)
    agent.max_compression_attempts = 3
    agent.compression_enabled = case != "disabled"
    attempts = []
    compress = agent._compress_context

    def count_pass(messages, system_message, **kwargs):
        attempts.append([m.get("content") for m in messages])
        if case in ("no_progress", "timeout"):
            return messages, system_message
        return compress(messages, system_message, **kwargs)

    monkeypatch.setattr(agent, "_compress_context", count_pass)
    if case == "timeout":
        monkeypatch.setattr("agent.compaction.conversation_compression.context_compression_timed_out", lambda _: True)
    if case == "still_too_large":
        agent.max_tokens = agent.context_compressor.context_length - 500
    if case == "oversize_tail":
        agent.max_tokens = 190_000
        assert any(row.get("content") == output for row in failed["messages"])
    result = agent.run_conversation(task, conversation_history=failed["messages"])
    if case not in ("compact", "tool"):
        assert len(requests) == before
        if case == "oversize_tail":
            assert any(row.get("content") == output for row in result["messages"])
        assert result["failure_reason"] == "context_overflow" and not result.get("compression_exhausted")
        assert result["api_calls"] == 0 and "/compress" in result["final_response"]
        assert sum(str(m.get("content")).count(task) for m in result["messages"]) == 1
        assert len(attempts) == int(case in ("no_progress", "timeout", "still_too_large"))
        return
    assert result["final_response"] == "DONE"
    assert len(attempts) == len(summaries) == len(requests) - before == result["api_calls"] == 1
    assert "old question 10" in attempts[0]
    assert all(marker not in str(attempts[0]) for marker in (task, "FIRST_TASK", "CORRECTION", "REPORT-5"))
    body = requests[before]
    assert estimate_request_context_tokens(body) + agent.max_tokens <= agent.context_compressor.context_length
    if case == "tool":
        assert calls == ["call_A"]
        assert [m["type"] for m in body["input"] if m.get("call_id") == "call_A"] == [
            "function_call", "function_call_output",
        ]
        for marker in ("TOOL_RESULT", "CORRECTION: только локально", "REPORT-5"):
            assert str(body["input"]).count(marker) == 1
    for marker in ("FIRST_TASK", task, "BRIEF_HISTORY"):
        assert str(body["input"]).count(marker) == 1
    latest = next(row for row in reversed(body["input"]) if row.get("role") == "user")
    assert task in str(latest) and "old question" not in str(latest)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_unconfirmed_first_input_still_defers_to_real_usage(tmp_path, monkeypatch, checkpoint):
    from tests.agent.test_run_agent_codex_responses import _codex_message_response

    agent = _native_codex_agent("gpt-6.3-astra", tmp_path, monkeypatch, mode="true")
    agent.max_tokens = 40_000
    history = _checkpoint_history(agent.model)
    history[1]["content"] = "independent " * 79_000
    if not checkpoint:
        history[-1].pop("codex_reasoning_items")
    sent = []
    monkeypatch.setattr(agent, "_interruptible_api_call", lambda body: sent.append(body) or _codex_message_response("ok"))
    result = agent.run_conversation("FIRST_TASK", conversation_history=history)
    assert result["final_response"] == "ok"
    assert len(sent) == 1
    assert (sent[0]["input"][0]["type"] == "compaction") is checkpoint
    assert ("independent " in str(sent[0]["input"])) is not checkpoint
