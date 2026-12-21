"""Tool-result context signals (error severity + production activity).

Faithful Python port of ``crates/libsy/src/algorithms/util/tool_signals.rs``
from NVIDIA-NeMo/Switchyard at commit ``91549522e52d991d1a3cf3bc89d41a10f8a89ff1``.

Faithfully reproduced, deterministic pieces:

* ``classify_text`` — error-pattern severity table (tool_signals.rs line 1564);
* ``classify_tool_call`` — built-in tool-name / shell-command classification
  (tool_signals.rs line 535, plus the write/edit/read command helpers);
* windowed aggregation ``build_signal`` (tool_signals.rs line 1442).

Fidelity boundary: the full shell *lexer* (shlex-based retrieval detection,
launcher unwrapping, code-mode JavaScript patch detection, MCP namespace
resolution, per-wire-format message normalization) is **not** replicated. The
simplified ``extract_tool_signals`` walks an OpenAI-chat-shaped message list.
See README.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from enum import Enum
from typing import List, Optional, Tuple

# ─── severity constants (tool_signals.rs:32-34) ───────────────────────────────
SOFT: float = 0.3
HARD: float = 0.7
CRITICAL: float = 1.0

# ─── error pattern table (tool_signals.rs:39-93) ──────────────────────────────
# (name, severity, lower-cased substrings — any hit fires the pattern)
ERROR_PATTERNS = [
    ("oom", CRITICAL, ["out of memory", "memoryerror", "cannot allocate memory"]),
    (
        "connection_refused",
        HARD,
        ["connection refused", "connectionrefusederror", "econnrefused"],
    ),
    ("traceback", HARD, ["traceback (most recent call last)"]),
    ("import_error", HARD, ["modulenotfounderror:", "importerror:", "no module named "]),
    ("cmd_not_found", HARD, ["command not found", "/usr/bin/env: "]),
    ("assertion", HARD, ["assertionerror"]),
    ("value_error", HARD, ["valueerror:"]),
    ("syntax_error", HARD, ["syntaxerror:"]),
    (
        "timeout",
        HARD,
        ["timed out", "timeouterror", "timeout expired", "deadline exceeded"],
    ),
    (
        "no_such_file",
        HARD,
        ["filenotfounderror:", "no such file or directory", "file does not exist"],
    ),
    ("exit_nonzero", SOFT, ["returned non-zero"]),
]

NONZERO_EXIT_PHRASES = ["exit code", "exit status", "exited with code", "exited with status"]

# ─── tool-name vocabulary (tool_signals.rs:102-224) ───────────────────────────
EDIT_TOOL_NAMES = [
    "edit", "multiedit", "notebookedit", "str_replace", "str_replace_based_edit_tool",
    "apply_patch", "text_editor", "patch",
]
EDITOR_TOOL_NAMES = ["str_replace_based_edit_tool", "text_editor"]
WRITE_TOOL_NAMES = ["write", "create_file", "new_file", "write_file"]

BASH_WRITE_PATTERNS = [
    "cat >", "cat >>", "echo >", "echo >>", "tee ", "printf >", "printf >>",
    "> /", ">> /", "<< 'eof'", "<<eof", "<<'eof'", "<< eof",
]
PYTHON_WRITE_PATTERNS = ["write_text(", "writelines(", ".write("]
JAVASCRIPT_WRITE_PATTERNS = ["writefilesync(", "writefile(", "appendfilesync(", "appendfile("]
BASH_EDIT_PATTERNS = [
    "sed -i", "sed --in-place", "awk -i inplace", "awk 'inplace=1'",
    "perl -i", "perl -p -i", "perl -pi",
]
BASH_READ_PATTERNS = [
    "cat /", "cat ./", "cat ../", "grep ", "ls ", "ls -", "find ", "head ",
    "tail ", "wc ", "diff ", "which ", "ps ", "df ", "du ", "stat ", "file ",
    "less ", "more ",
]
BASH_READ_COMMANDS = [
    "cat", "rg", "nl", "jq", "pwd", "tree", "sed", "grep", "ls", "find", "head",
    "tail", "wc", "diff", "which", "ps", "df", "du", "stat", "file", "less",
    "more", "readlink", "realpath", "basename", "dirname", "printenv",
]
GIT_READ_SUBCOMMANDS = [
    "status", "diff", "log", "show", "show-ref", "rev-parse", "ls-files",
    "ls-remote", "ls-tree", "grep", "blame", "merge-base", "check-ignore", "tag",
]

READ_TOOL_NAMES = ["read", "view", "read_file", "search_files", "glob", "grep", "find", "ls"]
PLAN_TOOL_NAMES = ["todowrite", "todo_write", "todo", "update_plan", "todo_list"]
BASH_TOOL_NAMES = [
    "bash", "shell_command", "shell", "local_shell_call", "terminal",
    "exec_command", "exec", "powershell",
]

# ─── test-result phrases (tool_signals.rs:228-250) ────────────────────────────
TEST_PASS_PHRASES = [
    " passed", "passed in", "tests passed", "all tests passed", "test ok",
    "test result: ok", "passed.\n", "tests pass", "\nok ", "✓ ",
]
TEST_FAILURE_LITERAL = ["✗ ", "fatal:", "assertionerror", "error:"]
NUMERIC_FAILURE_KEYWORDS = ["failed", "failure", "failures", "errors", "error"]

DEFAULT_RECENT_WINDOW: int = 3


class ToolSemantic(Enum):
    """Domain-neutral meaning of an observed tool call (tool_signals.rs:433-440)."""

    Write = "write"
    Edit = "edit"
    Observe = "observe"
    Plan = "plan"
    New = "new"
    Unknown = "unknown"


@dataclass
class ToolSignals:
    """Tool-execution signals (tool_signals.rs:346-400)."""

    severity: float = 0.0
    repeated_failure: bool = False
    no_error_streak: int = 0
    edit_count: int = 0
    write_count: int = 0
    read_count: int = 0
    todowrite_count: int = 0
    recent_edit_count: int = 0
    recent_write_count: int = 0
    recent_read_count: int = 0
    recent_todowrite_count: int = 0
    new_count: int = 0
    recent_new_count: int = 0
    pure_bash_streak: int = 0
    tests_passed: bool = False
    turn_depth: int = 0
    tool_result_count: int = 0
    assistant_turn_count: int = 0
    compacted: bool = False

    def with_compaction(self, compaction_override: bool) -> "ToolSignals":
        """Apply the ``compaction_override`` gate (stage.rs:920)."""
        return replace(self, compacted=bool(self.compacted and compaction_override))


# ─── error classification (tool_signals.rs:1564-1605) ─────────────────────────


def _parse_first_json(text: str):
    """Parse the first JSON value of ``text`` (or ``{}`` when absent)."""
    text = text.strip()
    if not text:
        return {}
    try:
        value, _ = json.JSONDecoder().raw_decode(text)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def classify_text(text: str) -> Tuple[float, List[str]]:
    """Match text against the error table; return ``(max_severity, patterns)``."""
    lower = text.lower()
    patterns: List[str] = []
    severity = 0.0
    for name, sev, substrings in ERROR_PATTERNS:
        if any(sub in lower for sub in substrings):
            patterns.append(name)
            severity = max(severity, sev)

    result = _parse_first_json(text)
    exit_code = result.get("exit_code")
    nonzero_exit = isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0
    success = result.get("success")
    error = result.get("error")
    tool_error = success is False or (
        isinstance(error, str) and error.strip() != ""
    )
    if (nonzero_exit or has_nonzero_exit_status(lower)) and "exit_nonzero" not in patterns:
        patterns.append("exit_nonzero")
        severity = max(severity, SOFT)
    for name, matched in [
        ("tool_error", tool_error),
        ("compile_error", has_compiler_diagnostic(lower)),
        ("runtime_exception", has_runtime_exception(lower)),
        ("runtime_panic", has_runtime_panic(lower)),
        ("patch_error", has_patch_failure(lower)),
        ("cmd_not_found", ends_with_not_found(lower)),
    ]:
        if matched and name not in patterns:
            patterns.append(name)
            severity = max(severity, HARD)
    return severity, patterns


def has_nonzero_exit_status(lower: str) -> bool:
    return any(_phrase_followed_by_nonzero_integer(lower, p) for p in NONZERO_EXIT_PHRASES)


def _phrase_followed_by_nonzero_integer(lower: str, phrase: str) -> bool:
    cursor = 0
    while True:
        rel = lower.find(phrase, cursor)
        if rel == -1:
            return False
        value_start = rel + len(phrase)
        rest = lower[value_start:].lstrip(" \t\n\r:='\"`")
        digits = ""
        i = 0
        while i < len(rest) and rest[i].isdigit():
            digits += rest[i]
            i += 1
        if digits and any(d != "0" for d in digits):
            return True
        cursor = value_start


def has_compiler_diagnostic(lower: str) -> bool:
    for raw in lower.splitlines():
        line = raw.lstrip()
        if line in ("compilation failed", "error: compilation failed", "error: could not compile"):
            return True
        if line.startswith("error: could not compile "):
            return True
        if line.startswith("error[e"):
            rest = line[len("error[e"):]
            if "]:" in rest:
                code = rest.split("]:", 1)[0]
                if code and all(c.isdigit() for c in code):
                    return True
    return False


def has_runtime_exception(lower: str) -> bool:
    prefixes = (
        "typeerror:", "referenceerror:", "rangeerror:", "runtimeerror:",
        "keyerror:", "attributeerror:",
    )
    has_exception_line = any(
        line.lstrip().startswith(p) for line in lower.splitlines() for p in prefixes
    )
    return has_exception_line and ("\n    at " in lower or "\n  at " in lower)


def has_runtime_panic(lower: str) -> bool:
    has_panic = any(
        line.lstrip().startswith("panic: runtime error:") for line in lower.splitlines()
    )
    return has_panic and ("\ngoroutine " in lower or "[signal sig" in lower)


def has_patch_failure(lower: str) -> bool:
    for raw in lower.splitlines():
        line = raw.lstrip()
        if (
            line.startswith("error: patch failed:")
            or line.startswith("patch failed:")
            or ": patch does not apply" in line
            or line.startswith("invalid context")
        ):
            return True
    return False


def ends_with_not_found(lower: str) -> bool:
    return any(line.rstrip().endswith(": not found") for line in lower.splitlines())


# ─── failure fingerprinting (tool_signals.rs:1609-1669) ───────────────────────


def failure_fingerprint(text: str, is_error: bool) -> Optional[str]:
    severity, patterns = classify_text(text)
    if severity < HARD and not is_error:
        return None
    lower = text.lower()
    diagnostic = next(
        (line for line in lower.splitlines() if is_failure_diagnostic(line)),
        next((line for line in lower.splitlines() if line.strip()), ""),
    )
    normalized = normalize_failure_text(diagnostic)
    return "{}|{}".format(",".join(patterns), normalized)


def is_failure_diagnostic(line: str) -> bool:
    line = line.strip()
    markers = (
        "error", "exception", "panic", "failed", "timed out", "timeout",
        "connection refused", "cannot allocate memory", "out of memory", "not found",
    )
    return any(m in line for m in markers)


def normalize_failure_text(text: str) -> str:
    normalized = []
    for word in text.split():
        if word.startswith("/") or "/src/" in word or "/tmp/" in word:
            normalized.append("<path>")
            continue
        out = []
        in_digits = False
        for ch in word:
            if ch.isascii() and ch.isdigit():
                if not in_digits:
                    out.append("#")
                    in_digits = True
            else:
                out.append(ch)
                in_digits = False
        normalized.append("".join(out))
    return " ".join(normalized)[:240]


# ─── tool-call classification (tool_signals.rs:535-590) ───────────────────────


def classify_tool_call(name: str, command=None) -> ToolSemantic:
    """Classify a tool call by its name and optional shell command.

    ``command`` is the raw ``command`` / ``cmd`` / ``input`` argument: a string
    or a list of argv strings.
    """
    lower = name.lower()
    if lower in WRITE_TOOL_NAMES:
        return ToolSemantic.Write
    if lower in EDITOR_TOOL_NAMES:
        if isinstance(command, str) and command.strip().lower() == "view":
            return ToolSemantic.Observe
    if lower in EDIT_TOOL_NAMES:
        return ToolSemantic.Edit
    if lower in READ_TOOL_NAMES:
        return ToolSemantic.Observe
    if lower in PLAN_TOOL_NAMES:
        return ToolSemantic.Plan
    if lower in BASH_TOOL_NAMES:
        cmd = command_text(command)
        if cmd is not None:
            if any(p in cmd for p in BASH_WRITE_PATTERNS) or shell_command_is_write(cmd):
                return ToolSemantic.Write
            if "python" in cmd and any(p in cmd for p in PYTHON_WRITE_PATTERNS):
                return ToolSemantic.Write
            if shell_invokes_program(cmd, "node") and any(
                p in cmd for p in JAVASCRIPT_WRITE_PATTERNS
            ):
                return ToolSemantic.Write
            if (
                any(p in cmd for p in BASH_EDIT_PATTERNS)
                or shell_command_is_edit(cmd)
                or command_invokes_patch(cmd)
            ):
                return ToolSemantic.Edit
            if any(p in cmd for p in BASH_READ_PATTERNS) or shell_command_is_read(cmd):
                return ToolSemantic.Observe
    return ToolSemantic.Unknown


def command_text(command) -> Optional[str]:
    """A command field as lowercase text (string or argv array)."""
    if isinstance(command, str):
        return command.lower()
    if isinstance(command, (list, tuple)):
        joined = " ".join(str(p) for p in command)
        return joined.lower() if joined else None
    return None


# ─── shell helpers (tool_signals.rs:880-1159) ─────────────────────────────────


def shell_segments(command: str) -> List[str]:
    """Split at unquoted `\\n ; | &`. Not a full shell parser."""
    segments: List[str] = []
    start = 0
    quote = None
    escaped = False
    for i, c in enumerate(command):
        if escaped:
            escaped = False
            continue
        if c == "\\" and quote != "'":
            escaped = True
            continue
        if quote is not None:
            if c == quote:
                quote = None
            continue
        if c in ("'", '"'):
            quote = c
        elif c in "\n;|&":
            segment = command[start:i].strip()
            if segment:
                segments.append(segment)
            start = i + 1
    tail = command[start:].strip()
    if tail:
        segments.append(tail)
    return segments


def shell_words(segment: str) -> List[str]:
    words = segment.split()
    i = 0
    if words and words[0] == "env":
        i = 1
        while i < len(words) and words[i].startswith("-"):
            i += 1
    while i < len(words) and ("=" in words[i] and not words[i].startswith("=")):
        i += 1
    return words[i:]


def program_name(word: str) -> str:
    return word.replace("\\", "/").rsplit("/", 1)[-1]


def shell_invokes_program(command: str, expected: str) -> bool:
    for segment in shell_segments(command):
        words = shell_words(segment)
        if words and program_name(words[0]) == expected:
            return True
    return False


def shell_command_is_write(command: str) -> bool:
    for segment in shell_segments(command):
        words = shell_words(segment)
        if not words:
            continue
        program = program_name(words[0])
        rest = words[1:]
        if program in ("cp", "mkdir", "touch", "install"):
            return True
        redirects_output = any(w in (">", ">>") for w in rest)
        if redirects_output and (program in ("echo", "printf", "git") or program in BASH_READ_COMMANDS):
            return True
    return False


def shell_command_is_edit(command: str) -> bool:
    def has_arg(words, arg):
        return arg in words

    for segment in shell_segments(command):
        words = shell_words(segment)
        if not words:
            continue
        program = program_name(words[0])
        rest = words[1:]
        if program in ("mv", "rm"):
            return True
        if program == "perl":
            if any(
                any(flag == "i" for flag in opt.lstrip("-"))
                for opt in rest
                if opt.startswith("-")
            ):
                return True
            continue
        if program == "git":
            if rest and rest[0] in ("apply", "am", "restore"):
                return True
            continue
        if program == "gofmt":
            if has_arg(rest, "-w"):
                return True
            continue
        if program == "cargo":
            if rest and rest[0] == "fmt" and not has_arg(rest, "--check"):
                return True
            continue
        if program == "ruff":
            subcommand = rest[0] if rest else None
            if (subcommand == "format" and not has_arg(rest, "--check")) or (
                subcommand == "check" and has_arg(rest, "--fix")
            ):
                return True
            continue
        if program == "prettier":
            if has_arg(rest, "--write"):
                return True
            continue
        if program == "black":
            if not has_arg(rest, "--check"):
                return True
            continue
        # fall-through: prettier / ruff invoked via a different program name
        if any(program_name(w) == "prettier" for w in words) and has_arg(rest, "--write"):
            return True
        if any(program_name(w) == "ruff" for w in words) and (
            (has_arg(words, "format") and not has_arg(words, "--check"))
            or (has_arg(words, "check") and has_arg(words, "--fix"))
        ):
            return True
    return False


def shell_command_is_read(command: str) -> bool:
    for segment in shell_segments(command):
        if segment == "env":
            return True
        words = shell_words(segment)
        if not words:
            continue
        program = program_name(words[0])
        rest = words[1:]
        if program in BASH_READ_COMMANDS:
            return True
        if program == "command" and rest[:1] == ["-v"]:
            return True
        if program == "type":
            return True
        if program != "git":
            continue
        sub = rest[0] if rest else None
        if sub == "branch":
            return len(rest) == 1 or rest[1].startswith("-")
        if sub == "remote":
            return len(rest) == 1 or rest[1].startswith("-") or rest[1] == "get-url"
        if sub == "config":
            return len(rest) > 1 and rest[1] in ("--get", "--get-all", "--list", "-l")
        if sub in GIT_READ_SUBCOMMANDS:
            return True
    return False


def command_invokes_patch(command: str) -> bool:
    """Reduced port: ``patch`` / ``apply_patch`` as the first word of a segment.

    The upstream version unwraps launchers, shell ``-c`` scripts and arguments
    (tool_signals.rs:1002-1065); that recursion is outside this port's boundary.
    """
    for segment in shell_segments(command):
        words = shell_words(segment)
        if words and program_name(words[0]) in ("patch", "apply_patch"):
            return True
    return False


# ─── aggregation (tool_signals.rs:1442-1557) ──────────────────────────────────


def compute_no_error_streak(tool_texts: List[Tuple[str, bool]]) -> int:
    streak = 0
    for text, is_error in reversed(tool_texts):
        sev, _ = classify_text(text)
        if is_error or sev > 0.0:
            break
        streak += 1
    return streak


def has_nonzero_failure_count(lower: str) -> bool:
    for kw in NUMERIC_FAILURE_KEYWORDS:
        cursor = 0
        while True:
            rel = lower.find(kw, cursor)
            if rel == -1:
                break
            kw_start = rel
            kw_end = rel + len(kw)
            boundary_after = kw_end >= len(lower) or not lower[kw_end].isalnum()
            if boundary_after:
                prefix = lower[:kw_start].rstrip()
                digits_rev = []
                for ch in reversed(prefix):
                    if ch.isdigit():
                        digits_rev.append(ch)
                    else:
                        break
                if digits_rev and any(d != "0" for d in digits_rev):
                    return True
            cursor = kw_end
    return False


def detect_tests_passed(tool_texts: List[Tuple[str, bool]], recent_window: int) -> bool:
    start = max(0, len(tool_texts) - max(recent_window, 1))
    recent = tool_texts[start:]
    latest_failure = None
    for idx in range(len(recent) - 1, -1, -1):
        text, is_error = recent[idx]
        if is_error or classify_text(text)[0] > 0.0:
            latest_failure = idx
            break
    after = recent[latest_failure + 1:] if latest_failure is not None else recent
    for text, _ in after:
        lower = text.lower()
        if (
            any(p in lower for p in TEST_PASS_PHRASES)
            and not any(p in lower for p in TEST_FAILURE_LITERAL)
            and not has_nonzero_failure_count(lower)
        ):
            return True
    return False


def build_signal(
    tool_texts: List[Tuple[str, bool]],
    tool_calls: List[ToolSemantic],
    turn_depth: int,
    recent_window: int,
) -> ToolSignals:
    sev_start = max(0, len(tool_texts) - max(recent_window, 1))
    severity = 0.0
    fingerprints: List[str] = []
    repeated_failure = False
    for text, is_error in tool_texts[sev_start:]:
        sev, _ = classify_text(text)
        if is_error:
            sev = max(sev, HARD)
        severity = max(severity, sev)
        fp = failure_fingerprint(text, is_error)
        if fp is not None:
            if fp in fingerprints:
                repeated_failure = True
            fingerprints.append(fp)

    recent_start = max(0, len(tool_calls) - recent_window)
    write_count = edit_count = read_count = todowrite_count = 0
    recent_write_count = recent_edit_count = recent_read_count = recent_todowrite_count = 0
    new_count = recent_new_count = 0
    pure_bash_streak = 0
    streak_open = True
    for i in range(len(tool_calls) - 1, -1, -1):
        cat = tool_calls[i]
        if streak_open:
            if cat is ToolSemantic.Unknown:
                pure_bash_streak += 1
            else:
                streak_open = False
        if cat is ToolSemantic.Write:
            write_count += 1
            if i >= recent_start:
                recent_write_count += 1
        elif cat is ToolSemantic.Edit:
            edit_count += 1
            if i >= recent_start:
                recent_edit_count += 1
        elif cat is ToolSemantic.Observe:
            read_count += 1
            if i >= recent_start:
                recent_read_count += 1
        elif cat is ToolSemantic.Plan:
            todowrite_count += 1
            if i >= recent_start:
                recent_todowrite_count += 1
        elif cat is ToolSemantic.New:
            new_count += 1
            if i >= recent_start:
                recent_new_count += 1

    return ToolSignals(
        severity=severity,
        repeated_failure=repeated_failure,
        no_error_streak=compute_no_error_streak(tool_texts),
        edit_count=edit_count,
        write_count=write_count,
        read_count=read_count,
        todowrite_count=todowrite_count,
        recent_edit_count=recent_edit_count,
        recent_write_count=recent_write_count,
        recent_read_count=recent_read_count,
        recent_todowrite_count=recent_todowrite_count,
        new_count=new_count,
        recent_new_count=recent_new_count,
        pure_bash_streak=pure_bash_streak,
        tests_passed=detect_tests_passed(tool_texts, recent_window),
        turn_depth=turn_depth,
    )


# ─── simplified extraction (documented boundary) ──────────────────────────────


def is_retrieval_tool(name: str, command=None) -> bool:
    """Built-in retrieval tools whose successful output is not execution status."""
    lower = name.lower()
    if lower in READ_TOOL_NAMES:
        return True
    if lower in EDITOR_TOOL_NAMES:
        return isinstance(command, str) and command.strip().lower() == "view"
    return False


def is_missing_file(text: str) -> bool:
    lower = text.lower()
    return "no such file or directory" in lower or "file does not exist" in lower


def command_of(arguments) -> Optional[str]:
    if isinstance(arguments, dict):
        for key in ("command", "cmd", "input"):
            if key in arguments and isinstance(arguments[key], (str, list, tuple)):
                return arguments[key]
    return None


def extract_tool_signals(
    messages,
    recent_window: int = DEFAULT_RECENT_WINDOW,
    compacted: bool = False,
) -> ToolSignals:
    """Extract signals from an OpenAI-chat-shaped ``messages`` list.

    A message is a ``dict``; tool calls live under an assistant message's
    ``tool_calls`` (each ``{"function": {"name", "arguments"}}``) and results
    under a ``tool`` message (``content`` text, optional ``is_error``). This is
    the only wire shape the simplified extractor supports; Anthropic / Responses
    / shell-lexer normalization are fidelity boundaries (see README.md).
    """
    tool_calls: List[ToolSemantic] = []
    tool_texts: List[Tuple[str, bool]] = []
    retrieval_ids = set()
    assistant_turn_count = 0
    tool_result_count = 0

    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role == "assistant":
            assistant_turn_count += 1
            for tc in msg.get("tool_calls", []) or []:
                fn = (tc or {}).get("function", {}) or {}
                name = fn.get("name", "") or ""
                raw_args = fn.get("arguments") or "{}"
                if isinstance(raw_args, str):
                    try:
                        arguments = json.loads(raw_args) if raw_args.strip() else {}
                    except ValueError:
                        arguments = {}
                else:
                    arguments = raw_args or {}
                command = command_of(arguments)
                if is_retrieval_tool(name, command):
                    retrieval_ids.add(tc.get("id"))
                tool_calls.append(classify_tool_call(name, command))
        elif role == "tool":
            tool_result_count += 1
            content = msg.get("content", "")
            if isinstance(content, list):
                parts = []
                for blk in content:
                    if isinstance(blk, dict) and isinstance(blk.get("text"), str):
                        parts.append(blk["text"])
                    elif isinstance(blk, str):
                        parts.append(blk)
                text = "\n".join(parts)
            elif isinstance(content, str):
                text = content
            else:
                text = ""
            is_error = bool(msg.get("is_error", False))
            call_id = msg.get("tool_call_id")
            if call_id in retrieval_ids:
                # Built-in retrieval contents are not execution status; only a
                # non-missing-file explicit failure counts.
                if is_missing_file(text) or (not is_error):
                    if text.strip():
                        tool_texts.append(("", False))
                    continue
            if text or is_error:
                tool_texts.append((text, is_error))

    signal = build_signal(tool_texts, tool_calls, len(messages or []), recent_window)
    signal.compacted = compacted
    signal.tool_result_count = tool_result_count
    signal.assistant_turn_count = assistant_turn_count
    return signal


__all__ = [
    "SOFT", "HARD", "CRITICAL", "ERROR_PATTERNS", "DEFAULT_RECENT_WINDOW",
    "ToolSemantic", "ToolSignals", "classify_text", "classify_tool_call",
    "extract_tool_signals", "build_signal", "is_missing_file", "is_retrieval_tool",
]