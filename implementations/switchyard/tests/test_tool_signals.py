"""Tests for the tool-signal extractor (port of tool_signals.rs behavior)."""

import pytest

from switchyard.tool_signals import (
    CRITICAL,
    HARD,
    SOFT,
    ToolSemantic,
    ToolSignals,
    build_signal,
    classify_text,
    classify_tool_call,
    extract_tool_signals,
)


# ─── classify_text: severity table ────────────────────────────────────────────


@pytest.mark.parametrize(
    "text,severity,patterns",
    [
        ("the build finished successfully", 0.0, []),
        ("Traceback (most recent call last):", HARD, ["traceback"]),
        ("Out of memory", CRITICAL, ["oom"]),
        ("MemoryError", CRITICAL, ["oom"]),
        ("cannot allocate memory", CRITICAL, ["oom"]),
        ("connection refused", HARD, ["connection_refused"]),
        ("ConnectionRefusedError", HARD, ["connection_refused"]),
        ("ECONNREFUSED", HARD, ["connection_refused"]),
        ("ModuleNotFoundError: No module named 'foo'", HARD, ["import_error"]),
        ("ImportError: cannot import name", HARD, ["import_error"]),
        ("no module named numpy", HARD, ["import_error"]),
        ("command not found", HARD, ["cmd_not_found"]),
        ("AssertionError", HARD, ["assertion"]),
        ("ValueError: bad value", HARD, ["value_error"]),
        ("SyntaxError: invalid syntax", HARD, ["syntax_error"]),
        ("the request timed out", HARD, ["timeout"]),
        ("FileNotFoundError: [Errno 2]", HARD, ["no_such_file"]),
        ("no such file or directory", HARD, ["no_such_file"]),
        ("returned non-zero", SOFT, ["exit_nonzero"]),
    ],
)
def test_classify_text(text, severity, patterns):
    got_severity, got_patterns = classify_text(text)
    assert got_severity == pytest.approx(severity, abs=1e-9)
    for pattern in patterns:
        assert pattern in got_patterns


def test_classify_text_combines_the_max_severity():
    # exit code 1 (soft) plus a traceback (hard) -> hard.
    severity, patterns = classify_text("Traceback (most recent call last): exit code 1")
    assert severity == HARD
    assert "traceback" in patterns


@pytest.mark.parametrize(
    "payload,expected",
    [
        ('{"exit_code": 0}', 0.0),
        ('{"exit_code": 1}', SOFT),
        ('{"exit_code": 2}', SOFT),
        ('{"success": false}', HARD),
        ('{"error": "something broke"}', HARD),
        ('{"error": ""}', 0.0),
        ('{"output": {"success": false}, "exit_code": 0}', 0.0),
        ("exit code 0", 0.0),
        ("exited with code 1", SOFT),
        ("exit status 2", SOFT),
    ],
)
def test_classify_text_structured_failures(payload, expected):
    severity, _ = classify_text(payload)
    assert severity == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    "text",
    [
        "error: could not compile",
        "error: compilation failed",
        "error[E0432]: unresolved import",
    ],
)
def test_compile_error_is_hard(text):
    severity, patterns = classify_text(text)
    assert severity == HARD
    assert "compile_error" in patterns


def test_runtime_exception_requires_a_stack_frame():
    severity, patterns = classify_text("TypeError: undefined is not a function\n    at foo")
    assert severity == HARD
    assert "runtime_exception" in patterns


def test_runtime_panic_requires_a_goroutine_or_signal():
    severity, patterns = classify_text(
        "panic: runtime error: index out of range\n\ngoroutine 1 [running]:"
    )
    assert severity == HARD
    assert "runtime_panic" in patterns


def test_patch_failure_is_hard():
    severity, patterns = classify_text("error: patch failed: file")
    assert severity == HARD
    assert "patch_error" in patterns


def test_command_not_found_requires_a_shell_separator():
    assert classify_text("sh: 1: pytest: not found")[0] == HARD
    # mid-sentence "not found" is not a command failure
    assert classify_text("the symbol was not found in any module")[0] == 0.0
    assert classify_text("we looked and it was not found")[0] == 0.0


def test_missing_file_patterns():
    assert classify_text("file does not exist")[0] == HARD
    assert classify_text("the package does not exist in the repo")[0] == 0.0


# ─── classify_tool_call ───────────────────────────────────────────────────────


def test_builtin_tool_names_classify_by_name():
    assert classify_tool_call("write") is ToolSemantic.Write
    assert classify_tool_call("Edit") is ToolSemantic.Edit
    assert classify_tool_call("read") is ToolSemantic.Observe
    assert classify_tool_call("todo_write") is ToolSemantic.Plan


def test_editor_view_is_observation_not_edit():
    assert classify_tool_call("str_replace_based_edit_tool", "view") is ToolSemantic.Observe
    assert classify_tool_call("str_replace_based_edit_tool", "replace") is ToolSemantic.Edit


@pytest.mark.parametrize(
    "command,semantic",
    [
        ("cat foo.py", ToolSemantic.Observe),
        ("grep -r foo .", ToolSemantic.Observe),
        ("ls -la", ToolSemantic.Observe),
        ("git status", ToolSemantic.Observe),
        ("git apply x.patch", ToolSemantic.Edit),
        ("git restore .", ToolSemantic.Edit),
        ("mkdir build", ToolSemantic.Write),
        ("cp a b", ToolSemantic.Write),
        ("touch x.py", ToolSemantic.Write),
        ("echo hi > f.txt", ToolSemantic.Write),
        ("sed -i s/a/b/ f.txt", ToolSemantic.Edit),
        ("mv a b", ToolSemantic.Edit),
        ("rm f.txt", ToolSemantic.Edit),
        ("python -c \"open('x','w').write('a')\"", ToolSemantic.Write),
        ("node -e \"fs.writeFileSync('x', '')\"", ToolSemantic.Write),
        ("echo hello", ToolSemantic.Unknown),
    ],
)
def test_bash_command_classification(command, semantic):
    assert classify_tool_call("bash", command) is semantic


def test_unknown_tool_without_command_is_unknown():
    assert classify_tool_call("bash") is ToolSemantic.Unknown


# ─── build_signal: windowed aggregation ───────────────────────────────────────


def test_recent_window_counts_only_last_default_window_tool_calls():
    # 5 writes + 1 edit at the end -> the default window (3) sees 1 edit + 2 writes.
    tool_calls = [ToolSemantic.Write] * 5 + [ToolSemantic.Edit]
    signal = build_signal([], tool_calls, turn_depth=6, recent_window=3)
    assert signal.write_count == 5
    assert signal.edit_count == 1
    assert signal.recent_write_count == 2
    assert signal.recent_edit_count == 1


def test_no_error_streak_counts_clean_results_from_the_end():
    texts = [("ok", False), ("Traceback (most recent call last):", False), ("ok", False)]
    signal = build_signal(texts, [], turn_depth=3, recent_window=3)
    assert signal.no_error_streak == 1


def test_repeated_failure_ignores_paths_and_numbers():
    a = ("Traceback (most recent call last):\n  File \"/src/a.py\", line 12", False)
    b = ("Traceback (most recent call last):\n  File \"/src/a.py\", line 12", False)
    signal = build_signal([a, b], [], turn_depth=2, recent_window=3)
    assert signal.repeated_failure is True
    assert signal.severity == HARD


def test_different_failures_are_not_repeated():
    a = ("Traceback (most recent call last):", False)
    b = ("connection refused", False)
    signal = build_signal([a, b], [], turn_depth=2, recent_window=3)
    assert signal.repeated_failure is False


# ─── extract_tool_signals: simplified end-to-end ──────────────────────────────


def _tool_call(name, arguments="{}", id_="1"):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": arguments}}


def test_extract_escalates_on_hard_error_tool_result():
    messages = [
        {"role": "user", "content": "fix it"},
        {"role": "assistant", "tool_calls": [_tool_call("bash", '{"command": "pytest"}')]},
        {
            "role": "tool",
            "tool_call_id": "1",
            "content": "Traceback (most recent call last):\n  File \"test.py\"",
        },
    ]
    signal = extract_tool_signals(messages)
    assert signal.severity == HARD
    assert signal.tool_result_count == 1
    assert signal.assistant_turn_count == 1
    assert signal.turn_depth == 3


def test_extract_ignores_read_tool_contents():
    # A read tool returning "file does not exist" must not count as an error.
    messages = [
        {"role": "user", "content": "look"},
        {"role": "assistant", "tool_calls": [_tool_call("read", '{"path": "x"}')]},
        {"role": "tool", "tool_call_id": "1", "content": "file does not exist"},
    ]
    signal = extract_tool_signals(messages)
    assert signal.severity == 0.0


def test_extract_counts_production_activity():
    messages = [
        {"role": "assistant", "tool_calls": [_tool_call("write")]},
        {"role": "tool", "tool_call_id": "1", "content": "ok"},
    ]
    signal = extract_tool_signals(messages)
    assert signal.recent_write_count == 1
