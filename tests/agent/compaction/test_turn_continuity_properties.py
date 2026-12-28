"""End-to-end properties for two compaction continuity promises (zero mocks).

Each case drives the shipped ``ContextCompressor.compress`` over a growing transcript. The only stand-in is
the summary model: ``_call_summary_llm`` answers with a fixed text (or raises, for a provider outage), so no
network call is made.

1. Every skill a compaction prunes from the middle is named by exactly one ``[SKILL_PRUNED: name]`` marker,
   however many times it was loaded there, with the summary model up or down (deterministic fallback).
2. When a mid-tool steer carries the active turn, the turn's opening ask and every steer of it stay
   actionable: each is a user row's own words (as the model reads them) after the summary, once, oldest
   first, with tool pairs whole and no summary row next to a same-role row.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from agent.compaction.modes.prepared import SAVED_SUMMARY_KEY, PreparedCompaction, maybe_prepare, release_for_agent
from agent.compaction.stubs import _skill_pruned_marker
from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER, MODEL_ONLY_DISPLAY_METADATA_KEY, TODO_INJECTION_HEADER
from agent.compaction.context_compressor import ContextCompressor
from agent.model_metadata import estimate_messages_tokens_rough
from agent.prompt_builder import steer_user_row
from session_rules.turns import _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER, COMPRESSED_SUMMARY_METADATA_KEY

Row = dict[str, Any]

_SYSTEM = "You are a coding agent. Use tools to inspect and change the repository."
_LARGE_CHARS = 14_000
_SETTINGS = settings(max_examples=12, deadline=None,
                     suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])


class _ScriptedCompressor(ContextCompressor):
    """The shipped compressor; its one summary-model call returns ``reply`` or, when ``down``, raises."""

    reply: str = "## Goal\nContinue the user's current task."
    down: bool = False
    calls: list[str]

    def _call_summary_llm(self, messages, prompt_started_at, data_use=frozenset()):
        self.calls.append(self.reply)
        if self.down:
            raise RuntimeError("summary provider unavailable (scripted outage)")
        return self.reply


def _compressor(context_length: int, *, down: bool = False, reply: str | None = None) -> _ScriptedCompressor:
    comp = _ScriptedCompressor(model="test-model", config_context_length=context_length, quiet_mode=True)
    comp.calls = []
    comp.down = down
    if reply is not None:
        comp.reply = reply
    return comp


class _Ids:
    def __init__(self) -> None:
        self.n = 0

    def round(self, *calls: tuple[str, dict[str, Any]]) -> list[Row]:
        """One parallel tool round: the assistant tool-call row, then one large result per call."""
        tool_calls, results = [], []
        for name, args in calls:
            self.n += 1
            cid = f"call_{self.n}"
            tool_calls.append({"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}})
            head = f"# Skill: {args['name']}\n" if name == "skill_view" else f"{name} {cid}:\n"
            line = f"{cid} line of output for {name}\n"
            results.append({"role": "tool", "tool_call_id": cid,
                            "content": (head + line * (_LARGE_CHARS // len(line) + 1))[:_LARGE_CHARS]})
        return [{"role": "assistant", "content": "", "tool_calls": tool_calls}, *results]

    def terminal(self, count: int = 1) -> list[Row]:
        return self.round(*[("terminal", {"command": f"make step{self.n + i}"}) for i in range(count)])


def _text(row: Mapping[str, Any]) -> str:
    content = row.get("content")
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


def _is_summary(row: Mapping[str, Any]) -> bool:
    return bool(row.get(COMPRESSED_SUMMARY_METADATA_KEY))


def _carried_text(row: Mapping[str, Any]) -> str:
    """A row's own words as the model reads them (its ``api_content`` sidecar when set): for a row holding the
    summary, only the text outside it."""
    sidecar = row.get("api_content")
    text = sidecar if isinstance(sidecar, str) and sidecar else _text(row)
    if not _is_summary(row):
        return text
    before = text.split(_MERGED_SUMMARY_DELIMITER, 1)[0] if _MERGED_SUMMARY_DELIMITER in text else ""
    after = text.rpartition(_SUMMARY_END_MARKER)[2]
    return before + "\n" + after


def _check_tool_pairs(rows: Sequence[Mapping[str, Any]]) -> None:
    i = 0
    while i < len(rows):
        assert rows[i].get("role") != "tool", f"orphan tool row at {i}"
        ids = [tc["id"] for tc in rows[i].get("tool_calls") or []]
        j = i + 1
        while ids and j < len(rows) and rows[j].get("role") == "tool":
            j += 1
        assert sorted(str(r.get("tool_call_id")) for r in rows[i + 1:j]) == sorted(ids), f"round at {i} split"
        i = j


def _check_alternation(rows: Sequence[Mapping[str, Any]]) -> None:
    """No two adjacent assistant text replies, and no standalone summary row beside a same-role visible row."""
    visible = [(i, row["role"]) for i, row in enumerate(rows)
               if row.get("role") not in ("tool", "system") and not (row["role"] == "assistant" and row.get("tool_calls"))]
    for (i, a), (j, b) in itertools.pairwise(visible):
        assert not (a == b == "assistant"), f"adjacent assistant replies at {i} and {j}"
        standalone = [k for k in (i, j) if _is_summary(rows[k]) and _text(rows[k]).rstrip().endswith(_SUMMARY_END_MARKER)]
        assert not (a == b and standalone), f"standalone summary row beside a same-role row at {i}, {j}"


# ---- 1. one marker per pruned skill ------------------------------------------------------------


@_SETTINGS
@given(loads=st.integers(min_value=1, max_value=4), down=st.booleans(), echoes=st.integers(min_value=0, max_value=3),
       context_length=st.sampled_from((32_000, 48_000)))
def test_a_skill_loaded_k_times_in_the_middle_is_marked_once(loads: int, down: bool, echoes: int,
                                                              context_length: int) -> None:
    """``loads`` skill_view loads of one skill sit in the compacted middle. The summary model is down
    (deterministic fallback: one Completed-Actions stub per load) or echoes the marker ``echoes`` times."""
    skill = "git-workflow"
    ids = _Ids()
    rows: list[Row] = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": "hello"},
                       {"role": "assistant", "content": "Hi."}, {"role": "user", "content": "load the skills"}]
    for _ in range(loads):
        rows += ids.round(("skill_view", {"name": skill}), ("terminal", {"command": "ls"}))
    rows.append({"role": "assistant", "content": "Loaded."})
    for t in range(8):
        rows += [{"role": "user", "content": f"turn {t}: fix the flaky deploy test"}, *ids.terminal(2),
                 {"role": "assistant", "content": f"Done with turn {t}."}]
    reply = "## Goal\nContinue.\n" + "\n".join([_skill_pruned_marker(skill)] * echoes)
    comp = _compressor(context_length, down=down, reply=reply)

    out = comp.compress(rows, force=True)

    assert any(_is_summary(row) for row in out), "nothing was compacted"
    still_loaded = any(tc["function"]["name"] == "skill_view" for row in out for tc in row.get("tool_calls") or [])
    assert not still_loaded, "the skill loads were kept, so nothing was pruned"
    marker = _skill_pruned_marker(skill)
    assert sum(_text(row).count(marker) for row in out) == 1, [_text(r).count(marker) for r in out]
    assert comp._last_summary_fallback_used is down


# ---- 2. the opening ask survives a later steer -------------------------------------------------


@_SETTINGS
@example(context_length=32_000, steer_rounds=[0], later_rounds=8, down=False, prior_turn=False)
@given(context_length=st.sampled_from((32_000, 48_000)),
       steer_rounds=st.lists(st.integers(min_value=0, max_value=4), min_size=1, max_size=3, unique=True).map(sorted),
       later_rounds=st.integers(min_value=6, max_value=10), down=st.booleans(), prior_turn=st.booleans())
def test_the_opening_ask_and_every_steer_stay_actionable_in_order(context_length: int, steer_rounds: list[int],
                                                                    later_rounds: int, down: bool,
                                                                    prior_turn: bool) -> None:
    """One active turn: the ask, tool rounds, a mid-tool steer after each round in ``steer_rounds`` (the first one
    a correction of the ask), more rounds. The transcript is compacted whenever it crosses the threshold, as the
    turn loop would. After every pass the ask and each steer sent so far are a user row's own words after the
    summary exactly once, in the order the user sent them: a restated ask never comes back without the
    steers that corrected it."""
    ask = "fix the flaky deploy test and push"
    steers = ["do not push, keep it local", "also check the logs", "and run lint"][:len(steer_rounds)]
    ids = _Ids()
    comp = _compressor(context_length, down=down)
    rows: list[Row] = [{"role": "system", "content": _SYSTEM}]
    if prior_turn:
        rows += [{"role": "user", "content": "read the readme"}, *ids.terminal(), {"role": "assistant", "content": "Read."}]
    rows.append({"role": "user", "content": ask})
    sent = [ask]
    passes = 0
    for r in range(steer_rounds[-1] + 1 + later_rounds):
        rows += ids.terminal(3)
        if r in steer_rounds:
            steer = steers[steer_rounds.index(r)]
            rows.append(steer_user_row(steer))
            sent.append(steer)
        if estimate_messages_tokens_rough(rows) < comp.threshold_tokens:
            continue
        rows = comp.compress(rows, force=True)
        passes += 1
        _check_tool_pairs(rows)
        _check_alternation(rows)
        newest = max((i for i, row in enumerate(rows) if _is_summary(row)), default=None)
        assert newest is not None, "a compaction pass left no summary"
        carried = "\n".join(_carried_text(row) for row in rows[newest:] if row.get("role") == "user")
        counts = [carried.count(words) for words in sent]
        assert counts == [1] * len(sent), f"after pass {passes}: {list(zip(sent, counts))}"
        assert sorted(sent, key=carried.index) == sent, f"after pass {passes}: restated out of order"
        summary_lines = (rows[newest].get("api_content") or _text(rows[newest])).splitlines()
        for steer in sent[1:]:
            assert f"> {steer}" not in summary_lines
    assert passes, "the turn never crossed the threshold"


# ---- 3. what the walk-back crosses, and what counts as already present --------------------------


def _steered_turn(ask: str, steer: str, *, interim: Row | None = None, nudge: Row | None = None,
                  rounds: int = 8) -> list[Row]:
    """An earlier finished turn, then the active one: the ask, a round, an optional interim reply and another
    round, the steer, enough rounds to force a compaction, and optionally a stop gate's held reply and runtime
    nudge with two more rounds (so the nudge, not the steer, is the newest user-role row in the kept tail)."""
    ids = _Ids()
    rows: list[Row] = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": "read the readme"},
                       *ids.terminal(), {"role": "assistant", "content": "Read."}, {"role": "user", "content": ask},
                       *ids.terminal(3)]
    if interim is not None:
        rows += [interim, *ids.terminal(3)]
    rows.append(steer_user_row(steer))
    for _ in range(rounds):
        rows += ids.terminal(3)
    if nudge is not None:
        # A stop gate held the reply back and nudged the model on: the turn goes on for a couple of rounds.
        rows += [{"role": "assistant", "content": "All done.", "finish_reason": "verification_required"}, nudge,
                 *ids.terminal(), *ids.terminal()]
    return rows


def test_completed_steer_is_quoted_once_when_newer_turns_take_the_snapshot() -> None:
    rows = _steered_turn("ASK", "NO TAGS\npassword=synthetic-example-value", rounds=0)
    rows[-1]["display_metadata"] = {"voice_live_transcript": "User: keep local\nAssistant: noted"}
    rows.append({"role": "assistant", "content": "Done."})
    for i in range(12):
        rows.extend([{"role": "user", "content": f"Explain step {i}"},
                     {"role": "assistant", "content": "Details. " * 900}])
    out = _compressor(32_000).compress(rows, force=True)
    summary = next(_text(row) for row in out if _is_summary(row))
    assert "Continue the user's current task." in summary and "> ASK" in summary
    assert "Explain step 11" in _after_summary(out)
    assert "> NO TAGS" in summary and "> User: keep local" in summary
    assert "Assistant: noted" not in summary and "synthetic-example-value" not in summary
    assert "OUT-OF-BAND" not in summary
    assert sum((row.get("api_content") or _text(row)).count("NO TAGS") for row in out) == 1


def _restore_prepared(agent: SimpleNamespace) -> _ScriptedCompressor:
    """Cross the real agent boundary with only the durable store replaced by a JSON round trip."""
    store: dict[str, Any] = {}

    def write(op, label, value):
        if op == "patch_session_model_config":
            store.update(json.loads(json.dumps(value)))
        return True

    first = agent.context_compressor
    first._durable_write = write
    release_for_agent(agent)
    saved = store[SAVED_SUMMARY_KEY]
    assert set(saved) == {"version", "session_id", "compress_start", "compress_end", "identities", "summary", "body", "telemetry"}
    assert saved["body"] == "## Goal\nPrepared note."
    assert saved["summary"] == first._with_summary_prefix(saved["body"])
    second = _compressor(32_000)
    second._session_id = first._session_id
    second._durable_write = write
    second._durable_read = lambda *args: (True, store.get(args[-1]))
    second.prepared_compaction = PreparedCompaction()
    second.prepared_compaction.restore(second)
    assert second.prepared_compaction._entry.restored
    return second


@pytest.mark.parametrize("mode", ["inline", "prepared", "restored"])
@pytest.mark.parametrize("inside,state", [
    *itertools.product((0, 1, 2), ("open", "closed", "finish", "rewind")), (1, "replace"),
])
def test_replay_coverage_across_summary_cuts(inside: int, mode: str, state: str) -> None:
    closed = state in {"closed", "finish"}
    initially_closed = state in {"closed", "rewind"}
    comp = _compressor(32_000, reply="## Goal\nNeutral note.")
    rows = comp.compress(_steered_turn("ASK_ORIGINAL", "NO_TAGS", rounds=15), force=True)
    ids = _Ids()
    ids.n = 100
    rows += [*ids.terminal(3), steer_user_row("SECOND")]
    for _ in range((4, 16 if initially_closed else 12, 22)[inside]):
        rows += ids.terminal(3)
    final = {"role": "assistant", "content": "Final reply."}
    if initially_closed:
        rows.append(final)
    cut = comp._plan_compaction_window(rows)[3]
    assert cut == (58, 63, 84 if initially_closed else 100)[inside]
    assert sum(row.get("display_kind") == "steer" for row in rows[:cut]) == inside
    if mode != "inline":
        comp.reply = "## Goal\nPrepared note."
        comp._session_id = "split-turn"
        comp.update_from_response({"prompt_tokens": comp.threshold_tokens - 1, "completion_tokens": 1})
        comp.prepared_compaction = PreparedCompaction()
        agent = SimpleNamespace(context_compressor=comp, compression_enabled=True, api_mode="chat_completions")
        thread = maybe_prepare(agent, rows, origin="turn-end" if initially_closed else "tool-batch")
        assert thread is not None
        thread.join(12)
        entry = comp.prepared_compaction._entry
        assert not thread.is_alive() and entry is not None and entry.compress_end == cut
        if state == "finish":
            rows.append(final)
            assert maybe_prepare(agent, rows, origin="turn-end") is None and comp.prepared_compaction._entry is entry
        elif state == "rewind":
            assert rows.pop() == final
        assert comp.calls == ["## Goal\nNeutral note.", "## Goal\nPrepared note."]
        if mode == "restored":
            comp = _restore_prepared(agent)
        if state == "finish":
            rows.append({"role": "user", "content": "NEXT_QUERY"})
        comp.reply = "## Goal\nInline note."
    elif state == "finish":
        rows.append(final)
    elif state == "rewind":
        assert rows.pop() == final
    if state == "replace":
        # Still open, same prefix, different replay sources: the new request no longer carries the old ask.
        rows[cut] = {"role": "user", "content": "NEXT_QUERY"}
    out = comp.compress(rows, force=True)
    body = "\n".join(row.get("api_content") or _text(row) for row in out)
    if mode != "inline":
        assert comp.prepared_compaction.spliced_attempt_id and "Prepared note." in body and "Inline note." not in body
        assert len(comp.calls) == (0 if mode == "restored" else 2)
    else:
        assert len(comp.calls) == 2
    if state == "replace":
        assert [body.count(word) for word in ("ASK_ORIGINAL", "NO_TAGS", "SECOND", "NEXT_QUERY")] == [1, 1, 0, 1]
        assert _after_summary(out).count("NEXT_QUERY") == 1
        return
    requests = ("ASK_ORIGINAL", "NO_TAGS", "SECOND")
    assert [body.count(word) for word in (*requests, "Final reply.")] == [1, 1, 1, int(closed)]
    if not closed:
        assert [_after_summary(out).count(word) for word in requests] == [1, 1, 1]


@pytest.mark.parametrize("path", ["inline", "prepared", "finish", "rewind", "open"])
def test_recompressed_steers_follow_the_live_tail(path: str) -> None:
    comp = _compressor(32_000, reply="## Goal\nNeutral note.")
    rows = comp.compress(_steered_turn("ASK_ORIGINAL", "NO_TAGS", rounds=15), force=True)
    ids = _Ids()
    ids.n = 100
    rows += [*ids.terminal(3), steer_user_row("SECOND")]
    # A longer tool batch puts both corrections inside the prepared cut even before a reply.
    for _ in range(22 if path in {"open", "finish"} else 4):
        rows += ids.terminal(3)
    final = {"role": "assistant", "content": "Final reply."}
    if path not in {"open", "finish"}:
        rows.append(final)
        for i in range(3):
            rows.extend([{"role": "user", "content": f"Step {i} "},
                         {"role": "assistant", "content": "Details. " * 900}])
    if path != "inline":
        comp.reply = "## Goal\nPrepared note."
        comp._session_id = "steered-turn"
        comp.update_from_response({"prompt_tokens": comp.threshold_tokens - 1, "completion_tokens": 1})
        comp.prepared_compaction = PreparedCompaction()
        agent = SimpleNamespace(context_compressor=comp, compression_enabled=True, api_mode="chat_completions")
        thread = maybe_prepare(agent, rows, origin="tool-batch" if final not in rows else "turn-end")
        assert thread is not None
        thread.join(12)
        entry = comp.prepared_compaction._entry
        assert not thread.is_alive() and entry is not None
        assert any("SECOND" in _text(row) for row in rows[:entry.compress_end])
        if final in rows:
            assert final in rows[entry.compress_end:]
            assert "> NO_TAGS" in entry.body.splitlines()
        if path == "finish":
            rows.append(final)
        elif path == "rewind":
            del rows[rows.index(final):]
        comp.reply = "## Goal\nInline note."
    out = comp.compress(rows, force=True)
    body = "\n".join(row.get("api_content") or _text(row) for row in out)
    if path != "inline":
        assert comp.calls == ["## Goal\nNeutral note.", "## Goal\nPrepared note."]
        assert comp.prepared_compaction.spliced_attempt_id
        assert "Prepared note." in body and "Inline note." not in body
        assert ("> NO_TAGS" in comp._previous_summary.splitlines()) == (final in rows)
    if final not in rows:
        active = _after_summary(out)
        assert [active.count(word) for word in ("ASK_ORIGINAL", "NO_TAGS", "SECOND")] == [1] * 3
        assert body.count("ASK_ORIGINAL") == body.count("NO_TAGS") == body.count("SECOND") == 1
        return
    summary = next(i for i, row in enumerate(out) if _is_summary(row))
    assert any(_text(row) == "Final reply." for row in out[summary + 1:])
    assert [body.count(word) for word in ("ASK_ORIGINAL", "NO_TAGS", "SECOND", "Final reply.")] == [1] * 4
    assert "> NO_TAGS" in body.splitlines()
    assert "> [STILL IN PROGRESS" not in body and "> [OUT-OF-BAND" not in body


def _after_summary(rows: list[Row]) -> str:
    newest = max(i for i, row in enumerate(rows) if _is_summary(row))
    return "\n".join(_carried_text(row) for row in rows[newest:] if row.get("role") == "user")


_INTERIM_REPLIES = {
    "length continuation": {"role": "assistant", "content": "Partial answer, continuing", "finish_reason": "length",
                            "_length_continuation_fragment": True},
    "codex incomplete": {"role": "assistant", "content": "Working on it", "finish_reason": "incomplete"},
    "late lsp note": {"role": "assistant", "content": "Edited the file", "finish_reason": "verification_required"},
    "kanban stop gate": {"role": "assistant", "content": "Card still open", "finish_reason": "kanban_terminal_required"},
}


@pytest.mark.parametrize("kind", sorted(_INTERIM_REPLIES))
def test_an_interim_reply_does_not_end_the_walk_back(kind: str) -> None:
    ask, steer = "fix the flaky deploy test and push", "do not push, keep it local"
    out = _compressor(32_000).compress(_steered_turn(ask, steer, interim=dict(_INTERIM_REPLIES[kind])), force=True)
    carried = _after_summary(out)
    assert (carried.count(ask), carried.count(steer)) == (1, 1), carried[-800:]
    assert carried.index(ask) < carried.index(steer)


@pytest.mark.parametrize("flag", ["_verification_stop_synthetic", "_pre_verify_synthetic"])
def test_a_runtime_nudge_after_the_steer_is_never_the_ask(flag: str) -> None:
    """A stop-gate nudge kept after the summary is runtime scaffolding: it neither stands in for the user's
    request (so the compacted steer is still restated with the ask it corrects) nor becomes the ask (so the
    nudge text is never restated as one)."""
    ask, steer, nudge_text = "fix the flaky deploy test and push", "do not push, keep it local", "Please run tests."
    nudge = {"role": "user", "content": nudge_text, flag: True}
    out = _compressor(32_000).compress(_steered_turn(ask, steer, nudge=nudge), force=True)
    carried = _after_summary(out)
    assert (carried.count(ask), carried.count(steer)) == (1, 1), carried[-800:]
    restated = [_carried_text(r) for r in out if _INFLIGHT_TASK_REPLAY_HEADER in _carried_text(r)]
    assert not any(nudge_text in text.rpartition(_INFLIGHT_TASK_REPLAY_HEADER)[2] for text in restated)


@pytest.mark.parametrize("ask,steer", [("go", "use gofmt first"), ("user", "the user wants tabs"),
                                       ("check the logs", "check the logs again after the fix")])
def test_an_ask_quoted_inside_a_steer_still_counts_as_missing(ask: str, steer: str) -> None:
    """Presence is decided on whole requests: words of the ask inside a kept steer (or inside the steer
    marker's own wording) do not make the ask present."""
    out = _compressor(32_000).compress(_steered_turn(ask, steer), force=True)
    newest = max(i for i, row in enumerate(out) if _is_summary(row))
    requests = [ContextCompressor._turn_request_text(row) for row in out[newest:] if row.get("role") == "user"]
    from agent.compaction.assembly import _request_units
    units = [unit for text in requests for unit in _request_units(text)]
    assert units.count(ask) == 1, units


def test_a_task_list_snapshot_after_the_summary_takes_the_restatement() -> None:
    """A task-list snapshot left by an earlier pass sits right after an assistant-role summary: it carries the
    restated ask (and stops being a snapshot-only row a refresh would delete), and no display read shows it."""
    ask, steer = "fix the flaky deploy test and push", "do not push, keep it local"
    comp = _compressor(32_000)
    ids = _Ids()
    summary = comp._with_summary_prefix("## Goal\nContinue.")
    todo = {"role": "user", "content": f"{TODO_INJECTION_HEADER}\n- [ ] fix the test", "_todo_snapshot_synthetic": True}
    messages = [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": ask}, *ids.terminal(),
                steer_user_row(steer), *ids.terminal()]
    compressed = [messages[0], {"role": "user", "content": "read the readme"},
                  {"role": "assistant", "content": summary, COMPRESSED_SUMMARY_METADATA_KEY: True}, todo,
                  *messages[2:]]
    turn = comp._find_inflight_turn_requests(messages, comp._find_inflight_user_task(messages))
    out = comp._restate_inflight_turn_requests(compressed, turn)
    assert out[3] is todo and "_todo_snapshot_synthetic" not in todo
    assert todo["content"].startswith(_INFLIGHT_TASK_REPLAY_HEADER + "\n" + ask)
    assert todo["display_metadata"][MODEL_ONLY_DISPLAY_METADATA_KEY] is True
    _check_alternation(out)
    _check_tool_pairs(out[1:])


def test_a_second_pass_keeps_an_ask_the_summary_was_merged_into() -> None:
    """The first pass merged the summary into the row holding the ask (its own words, no frame). The next pass
    still finds that ask behind the carrier and restates it with the kept steer."""
    ask, steer = "fix the flaky deploy test and push", "do not push, keep it local"
    comp = _compressor(32_000)
    ids = _Ids()
    summary = comp._with_summary_prefix("## Goal\nContinue.")
    from session_rules.turns import _MERGED_PRIOR_CONTEXT_HEADER
    carrier = {"role": "user", COMPRESSED_SUMMARY_METADATA_KEY: True,
               "content": f"{_MERGED_PRIOR_CONTEXT_HEADER}\n{ask}{_MERGED_SUMMARY_DELIMITER}{summary}"}
    messages = [{"role": "system", "content": _SYSTEM}, carrier, *ids.terminal(3), *ids.terminal(3),
                steer_user_row(steer)]
    for _ in range(8):
        messages += ids.terminal(3)
    out = comp.compress(messages, force=True)
    carried = _after_summary(out)
    assert (carried.count(ask), carried.count(steer)) == (1, 1), carried[-800:]
    assert carried.index(ask) < carried.index(steer)
