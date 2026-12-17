"""Deterministic filesystem and verification tools for Repo Onboarder agents."""

import ast
import functools
import io
import os
import re
import tokenize
from collections.abc import MutableMapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from google.adk.tools import ToolContext

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        "dist",
        "build",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".idea",
        ".vscode",
    }
)

BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".pyc",
        ".pyo",
        ".pyd",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".bin",
        ".o",
        ".a",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".webp",
        ".ico",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".whl",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".mp3",
        ".mp4",
        ".wav",
        ".sqlite",
        ".sqlite3",
        ".db",
    }
)

PROSE_DOC_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".markdown",
        ".rst",
        ".txt",
        ".adoc",
    }
)

NON_CODE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".lock",
        ".toml",
        ".json",
        ".jsonc",
        ".yaml",
        ".yml",
        ".ini",
        ".cfg",
        ".conf",
        ".xml",
        ".csv",
        ".tsv",
        ".svg",
        ".css",
        ".scss",
        ".sass",
        ".less",
        ".map",
    }
)

NON_CODE_FILENAMES: frozenset[str] = frozenset(
    {
        "poetry.lock",
        "uv.lock",
        "pipfile.lock",
        "cargo.lock",
        "gemfile.lock",
        "yarn.lock",
        "composer.lock",
        "package-lock.json",
        "npm-shrinkwrap.json",
        "pnpm-lock.yaml",
        "bun.lock",
        "bun.lockb",
        "go.sum",
        "license",
        "copying",
        "notice",
        "patents",
        "authors",
        "contributors",
        "codeowners",
        "owners",
        ".gitignore",
        ".gitattributes",
        ".gitmodules",
        ".dockerignore",
        ".editorconfig",
        ".npmignore",
        ".eslintignore",
        ".prettierignore",
        ".env",
        ".env.example",
        ".env.sample",
        ".env.template",
    }
)

_TEST_DIR_NAMES: frozenset[str] = frozenset(
    {
        "test",
        "tests",
        "__tests__",
        "spec",
        "specs",
    }
)

_COMMON_SHELL_COMMANDS: frozenset[str] = frozenset(
    {
        "python",
        "python3",
        "pip",
        "pip3",
        "pytest",
        "git",
        "bash",
        "sh",
        "zsh",
        "uv",
        "poetry",
        "npm",
        "npx",
        "node",
        "cargo",
        "go",
    }
)

MAX_TREE_LINES = 200
MAX_READ_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_SEARCH_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_LINE_CHARS = 1000
MAX_SNIPPET_CHARS = 50_000

_IDENT_RE = re.compile(r"[A-Za-z_]\w*")
_OUTER_MD_FENCE_RE = re.compile(r"^(`{3,})\s*(?:markdown|md)\s*$", re.IGNORECASE)
_CLOSING_FENCE_RE = re.compile(r"^(`{3,})\s*$")


def _get_session_state(tool_context: Any | None) -> MutableMapping[str, Any] | None:
    """Return the mutable ADK session state mapping from tool_context if present."""
    if tool_context is None:
        return None
    state = getattr(tool_context, "state", None)
    if state is not None and hasattr(state, "__getitem__") and hasattr(state, "__setitem__"):
        return state
    return None


def _resolve_authorized_root(repo_path: str, tool_context: Any | None = None) -> Path:
    """Resolve repository root while enforcing strict session-bound containment.

    When called within an ADK session where state['repo_path'] is configured, any attempt
    to override repo_path to a different directory is rejected as a security violation.
    """
    state = _get_session_state(tool_context)
    session_repo = str(state.get("repo_path") or "").strip() if state is not None else ""

    if session_repo:
        auth_root = Path(session_repo).resolve()
        if not auth_root.exists() or not auth_root.is_dir():
            raise ValueError(
                f"Configured session repository root does not exist or is not a directory: {session_repo}"
            )
        if repo_path and str(repo_path).strip():
            req_root = Path(str(repo_path).strip()).resolve()
            if req_root != auth_root:
                raise ValueError(
                    f"Security violation: repo_path '{repo_path}' does not match authorized "
                    f"session repository root '{auth_root}'."
                )
        return auth_root

    if not repo_path or not str(repo_path).strip():
        raise ValueError("repo_path must not be empty.")
    root = Path(str(repo_path).strip()).resolve()
    if not root.exists():
        raise ValueError(f"Repository path does not exist: {repo_path}")
    if not root.is_dir():
        raise ValueError(f"Repository path is not a directory: {repo_path}")
    return root


def _is_safe_repo_entry(entry: Path, root: Path) -> bool:
    """Return False if entry is a broken/cyclic symlink or resolves outside root."""
    try:
        if entry.is_symlink():
            resolved = entry.resolve(strict=True)
            return resolved.is_relative_to(root)
        return True
    except (OSError, RuntimeError):
        return False


def _resolve_safe_path(
    repo_path: str,
    relative_path: str,
    *,
    tool_context: Any | None = None,
) -> tuple[Path, Path]:
    """Resolve repo_path and relative_path while preventing path or symlink traversal outside root."""
    root = _resolve_authorized_root(repo_path, tool_context)

    if relative_path is None:
        raise ValueError("relative_path must not be empty.")
    cleaned_rel = str(relative_path).strip().strip("`").strip()
    if not cleaned_rel:
        raise ValueError("relative_path must not be empty.")

    raw_rel = Path(cleaned_rel)
    try:
        if raw_rel.is_absolute():
            target = raw_rel.resolve()
        else:
            target = (root / raw_rel).resolve()
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Invalid or cyclic symlink path '{relative_path}': {exc}") from exc

    if not target.is_relative_to(root):
        raise ValueError(
            f"Security violation: path '{relative_path}' escapes repository root '{root}'."
        )

    # Handle LLM-extracted tree paths prefixed with the repository root folder name
    # (works even when a subpackage shares the repository root's name, e.g. fastapi/fastapi/).
    if not raw_rel.is_absolute() and not target.exists() and raw_rel.parts:
        allowed_prefixes = {root.name}
        state = _get_session_state(tool_context)
        if state is not None:
            repo_name = str(state.get("repo_name") or "").strip()
            if repo_name:
                allowed_prefixes.add(repo_name)

        if raw_rel.parts[0] in allowed_prefixes:
            stripped_rel = Path(*raw_rel.parts[1:]) if len(raw_rel.parts) > 1 else Path(".")
            alt_target = (root / stripped_rel).resolve()
            if alt_target.is_relative_to(root) and alt_target.exists():
                target = alt_target

    return root, target


def _strip_outer_markdown_fence(content: str) -> str:
    """Strip an outer ```markdown ... ``` code fence if the entire document was wrapped in one."""
    if not content:
        return content

    lines = content.splitlines()
    first_idx = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    last_idx = next((i for i in range(len(lines) - 1, -1, -1) if lines[i].strip()), None)
    if first_idx is None or last_idx is None or last_idx <= first_idx:
        return content

    open_match = _OUTER_MD_FENCE_RE.match(lines[first_idx].strip())
    close_match = _CLOSING_FENCE_RE.match(lines[last_idx].strip())
    if open_match and close_match and len(close_match.group(1)) >= len(open_match.group(1)):
        inner = "\n".join(lines[first_idx + 1 : last_idx])
        return inner + ("\n" if content.endswith("\n") else "")
    return content


def _sync_audit_ledger(state: MutableMapping[str, Any]) -> tuple[str, dict[str, bool], dict[str, bool]]:
    """Ensure the verification ledger matches the active onboarding_draft snapshot."""
    current_draft = str(state.get("onboarding_draft") or "")
    if state.get("_audit_draft_snapshot") != current_draft:
        state["_audit_draft_snapshot"] = current_draft
        state["_audit_paths"] = {}
        state["_audit_symbols"] = {}
        state["_audit_saved"] = False
    paths = dict(state.get("_audit_paths") or {})
    symbols = dict(state.get("_audit_symbols") or {})
    return current_draft, paths, symbols


def _is_code_identifier_or_dotted(value: str) -> bool:
    """Return True if value is a valid identifier or dotted identifier chain."""
    parts = value.split(".")
    return bool(parts) and all(part.isidentifier() for part in parts)


def _validate_audit_before_approval(state: MutableMapping[str, Any]) -> str | None:
    """Verify deterministically that the active onboarding_draft passed tool verification.

    Returns:
        None if verification requirements are satisfied, otherwise an actionable error reason.
    """
    if "onboarding_draft" not in state:
        return None

    current_draft, paths, symbols = _sync_audit_ledger(state)
    if not current_draft.strip():
        return "onboarding_draft in session state is empty; nothing to approve or save."

    if not paths:
        return (
            "Deterministic verification required: call verify_path_exists (and search_symbol "
            "for mentioned code symbols) on the current draft before saving or exiting."
        )

    output_name = ""
    raw_output = str(state.get("output_path") or "").strip()
    if raw_output:
        output_name = Path(raw_output).name

    exempt_generated_paths = {".env", ".venv", ".venv/", "ONBOARDING.md"}
    if output_name:
        exempt_generated_paths.add(output_name)

    failed_paths = [
        p
        for p, ok in paths.items()
        if not ok and p.strip("./") not in exempt_generated_paths and p not in exempt_generated_paths
    ]
    failed_symbols = [
        s
        for s, ok in symbols.items()
        if not ok and _is_code_identifier_or_dotted(s) and s not in _COMMON_SHELL_COMMANDS
    ]

    if failed_paths or failed_symbols:
        details: list[str] = []
        if failed_paths:
            details.append(f"unverified paths={failed_paths}")
        if failed_symbols:
            details.append(f"unverified symbols={failed_symbols}")
        return (
            "Deterministic audit gate blocked approval because items checked on the current "
            f"draft do not exist: {', '.join(details)}. Return feedback to DocWriter instead."
        )

    return None


def list_repo_tree(
    repo_path: str = "",
    max_depth: int = 3,
    *,
    tool_context: "ToolContext | None" = None,
) -> dict[str, Any]:
    """List the repository directory structure as an ASCII tree.

    Ignores common build, cache, VCS, and virtual environment directories, skips unsafe
    external/broken symlinks, and caps the output to at most 200 lines.

    Args:
        repo_path: Path to the local repository root directory.
        max_depth: Maximum directory nesting depth to traverse (default 3).

    Returns:
        Dictionary with 'status', 'tree', 'line_count', and 'truncated', or an error message.
    """
    try:
        if max_depth < 1:
            return {"status": "error", "message": "max_depth must be at least 1."}

        root = _resolve_authorized_root(repo_path, tool_context)
        state = _get_session_state(tool_context)
        display_root = (
            str(state.get("repo_name") or "").strip() if state is not None else ""
        ) or root.name

        lines: list[str] = [f"{display_root}/"]
        truncated = False

        def _walk(current_dir: Path, prefix: str, depth: int) -> None:
            nonlocal truncated
            if truncated or depth > max_depth:
                return

            try:
                entries = list(current_dir.iterdir())
            except OSError:
                return

            filtered: list[tuple[Path, bool]] = []
            for entry in entries:
                if not _is_safe_repo_entry(entry, root):
                    continue
                try:
                    is_dir = entry.is_dir()
                except OSError:
                    continue
                if is_dir and entry.name in IGNORED_DIRS:
                    continue
                filtered.append((entry, is_dir))

            # Sort directories first, then files alphabetically
            filtered.sort(key=lambda item: (not item[1], item[0].name.lower()))

            for idx, (entry, is_dir) in enumerate(filtered):
                if len(lines) >= MAX_TREE_LINES - 1:
                    truncated = True
                    return

                is_last = idx == len(filtered) - 1
                connector = "└── " if is_last else "├── "
                display_name = f"{entry.name}/" if is_dir else entry.name
                lines.append(f"{prefix}{connector}{display_name}")

                if is_dir and not entry.is_symlink() and depth < max_depth:
                    child_prefix = f"{prefix}{'    ' if is_last else '│   '}"
                    _walk(entry, child_prefix, depth + 1)
                    if truncated:
                        return

        _walk(root, "", 1)
        if truncated:
            lines.append(f"... (truncated at {MAX_TREE_LINES} lines)")

        return {
            "status": "ok",
            "repo_path": str(root),
            "tree": "\n".join(lines),
            "line_count": len(lines),
            "truncated": truncated,
        }
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}
    except Exception as exc:
        return {"status": "error", "message": f"Failed to list repository tree: {exc}"}


def _is_binary_bytes(sample: bytes) -> bool:
    """Return True if byte sample contains a null byte."""
    return b"\x00" in sample


def _is_binary_file(file_path: Path) -> bool:
    """Heuristically check if a file is binary by extension or null bytes."""
    if file_path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with file_path.open("rb") as fh:
            sample = fh.read(8192)
        return _is_binary_bytes(sample)
    except OSError:
        return True


def read_file_snippet(
    repo_path: str = "",
    relative_path: str = "",
    start_line: int = 1,
    max_lines: int = 300,
    *,
    tool_context: "ToolContext | None" = None,
) -> dict[str, Any]:
    """Read a bounded, line-numbered snippet from a text file inside the repository.

    Enforces strict path containment, binary-file rejection, file-size limits, and per-line
    character bounds to protect memory and LLM context windows.

    Args:
        repo_path: Path to the local repository root directory.
        relative_path: File path relative to repo_path.
        start_line: 1-based line number to start reading from (default 1).
        max_lines: Maximum number of lines to return (default 150).

    Returns:
        Dictionary with 'status', 'path', 'content', 'start_line', 'end_line',
        'total_lines', and 'truncated', or an error message.
    """
    try:
        if max_lines < 1:
            return {"status": "error", "message": "max_lines must be at least 1."}
        if start_line < 1:
            start_line = 1

        root, target = _resolve_safe_path(repo_path, relative_path, tool_context=tool_context)

        if not target.exists():
            return {"status": "error", "message": f"File does not exist: {relative_path}"}
        if not target.is_file():
            return {"status": "error", "message": f"Path is not a file: {relative_path}"}

        file_size = target.stat().st_size
        if file_size > MAX_READ_FILE_BYTES:
            return {
                "status": "error",
                "message": (
                    f"File '{relative_path}' is too large ({file_size} bytes > "
                    f"{MAX_READ_FILE_BYTES} bytes limit)."
                ),
            }

        raw_bytes = target.read_bytes()
        if target.suffix.lower() in BINARY_EXTENSIONS or _is_binary_bytes(raw_bytes[:8192]):
            return {"status": "error", "message": f"Cannot read binary file: {relative_path}"}

        text = raw_bytes.decode("utf-8", errors="replace")
        all_lines = text.splitlines()
        total_lines = len(all_lines)

        if total_lines == 0:
            return {
                "status": "ok",
                "path": target.relative_to(root).as_posix(),
                "start_line": 0,
                "end_line": 0,
                "total_lines": 0,
                "truncated": False,
                "content": "",
            }

        start_idx = start_line - 1
        end_idx = start_idx + max_lines
        snippet_lines = all_lines[start_idx:end_idx]
        truncated = end_idx < total_lines

        if not snippet_lines:
            return {
                "status": "ok",
                "path": target.relative_to(root).as_posix(),
                "start_line": min(start_line, total_lines),
                "end_line": total_lines,
                "total_lines": total_lines,
                "truncated": False,
                "content": "",
            }

        numbered_lines: list[str] = []
        char_budget = 0
        for line_num, line in enumerate(snippet_lines, start=start_line):
            if len(line) > MAX_LINE_CHARS:
                line = line[:MAX_LINE_CHARS] + " ... [line truncated]"
                truncated = True
            formatted = f"{line_num}: {line}"
            if numbered_lines and char_budget + len(formatted) + 1 > MAX_SNIPPET_CHARS:
                truncated = True
                break
            numbered_lines.append(formatted)
            char_budget += len(formatted) + 1

        end_line = start_line + len(numbered_lines) - 1

        return {
            "status": "ok",
            "path": target.relative_to(root).as_posix(),
            "start_line": start_line,
            "end_line": end_line,
            "total_lines": total_lines,
            "truncated": truncated,
            "content": "\n".join(numbered_lines),
        }
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}
    except Exception as exc:
        return {"status": "error", "message": f"Failed to read file snippet: {exc}"}


def verify_path_exists(
    repo_path: str = "",
    relative_path: str = "",
    *,
    tool_context: "ToolContext | None" = None,
) -> dict[str, Any]:
    """Verify whether a file or directory path exists inside the repository.

    Args:
        repo_path: Path to the local repository root directory.
        relative_path: Relative file or directory path to check.

    Returns:
        Dictionary with 'status', 'exists', 'is_file', and 'is_dir', or an error message.
    """
    state = _get_session_state(tool_context)
    cleaned_key = str(relative_path or "").strip().strip("`").strip()

    try:
        root, target = _resolve_safe_path(repo_path, relative_path, tool_context=tool_context)
        exists = target.exists()
        rel_posix = target.relative_to(root).as_posix()
        result: dict[str, Any] = {
            "status": "ok",
            "path": rel_posix,
            "exists": exists,
            "is_file": target.is_file() if exists else False,
            "is_dir": target.is_dir() if exists else False,
        }
        if state is not None and "onboarding_draft" in state and cleaned_key:
            _, paths, _ = _sync_audit_ledger(state)
            paths[cleaned_key] = exists
            paths[rel_posix] = exists
            state["_audit_paths"] = paths
        return result
    except ValueError as exc:
        if state is not None and "onboarding_draft" in state and cleaned_key:
            _, paths, _ = _sync_audit_ledger(state)
            paths[cleaned_key] = False
            state["_audit_paths"] = paths
        return {
            "status": "error",
            "message": str(exc),
            "exists": False,
            "is_file": False,
            "is_dir": False,
        }
    except Exception as exc:
        return {
            "status": "error",
            "message": f"Failed to verify path: {exc}",
            "exists": False,
            "is_file": False,
            "is_dir": False,
        }


@dataclass(frozen=True)
class _IndexedSourceFile:
    """Cached parse of a non-binary, non-prose source file for fast symbol verification."""

    lines: tuple[str, ...]
    is_python: bool
    # Python NAME tokens / code identifiers -> sorted 1-based line numbers
    token_lines: dict[str, tuple[int, ...]]
    # Bare symbol definitions (functions, classes, methods, assignments) -> sorted 1-based line numbers
    symbol_defs: dict[str, tuple[int, ...]]
    # Qualified AST definitions (e.g. 'ClassName.method_name') -> 1-based line number
    qualified_defs: dict[str, int]
    # 1-based line numbers that are executable/code lines (excluding pure comment lines)
    code_line_numbers: frozenset[int]


def _extract_python_index(
    lines: tuple[str, ...], text: str
) -> tuple[
    dict[str, tuple[int, ...]],
    dict[str, tuple[int, ...]],
    dict[str, int],
    frozenset[int],
]:
    """Index Python NAME tokens (ignoring comments/docstrings/strings) and AST definitions."""
    token_map: dict[str, list[int]] = {}
    code_lines: set[int] = set()

    try:
        reader = io.StringIO(text).readline
        for tok in tokenize.generate_tokens(reader):
            if tok.type in (
                tokenize.COMMENT,
                tokenize.STRING,
                tokenize.NL,
                tokenize.NEWLINE,
                tokenize.INDENT,
                tokenize.DEDENT,
                tokenize.ENCODING,
                tokenize.ENDMARKER,
            ):
                continue
            line_no = tok.start[0]
            code_lines.add(line_no)
            if tok.type == tokenize.NAME:
                bucket = token_map.setdefault(tok.string, [])
                if not bucket or bucket[-1] != line_no:
                    bucket.append(line_no)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # Fallback to non-comment lines if Python file has an unclosed block or syntax error
        token_map.clear()
        code_lines.clear()
        for idx, line in enumerate(lines, start=1):
            stripped = line.lstrip()
            if not stripped or stripped.startswith("#"):
                continue
            code_lines.add(idx)
            cleaned_line = _strip_strings_and_line_comment(line)
            for ident in set(_IDENT_RE.findall(cleaned_line)):
                token_map.setdefault(ident, []).append(idx)

    symbol_defs_map: dict[str, list[int]] = {}
    qualified_defs: dict[str, int] = {}
    try:
        tree = ast.parse(text)

        def _record_def(name: str, lineno: int) -> None:
            bucket = symbol_defs_map.setdefault(name, [])
            if lineno not in bucket:
                bucket.append(lineno)

        def _record_target(target: ast.expr, lineno: int, prefix: str) -> None:
            if isinstance(target, ast.Name):
                _record_def(target.id, lineno)
                if prefix:
                    qualified_defs.setdefault(f"{prefix}.{target.id}", lineno)
            elif isinstance(target, (ast.Tuple, ast.List)):
                for elt in target.elts:
                    _record_target(elt, lineno, prefix)

        def _visit_scope(body: list[ast.stmt], prefix: str) -> None:
            for node in body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    _record_def(node.name, node.lineno)
                    qual = f"{prefix}.{node.name}" if prefix else node.name
                    if prefix:
                        qualified_defs.setdefault(qual, node.lineno)
                    if isinstance(node, ast.ClassDef):
                        _visit_scope(node.body, qual)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        _record_target(target, node.lineno, prefix)
                elif isinstance(node, ast.AnnAssign):
                    _record_target(node.target, node.lineno, prefix)
                elif isinstance(node, (ast.If, ast.Try, ast.With, ast.AsyncWith)):
                    for child_attr in ("body", "orelse", "finalbody"):
                        child_body = getattr(node, child_attr, None)
                        if isinstance(child_body, list):
                            _visit_scope(child_body, prefix)
                    if isinstance(node, ast.Try):
                        for handler in node.handlers:
                            _visit_scope(handler.body, prefix)

        _visit_scope(tree.body, "")
    except SyntaxError:
        pass

    frozen_tokens = {k: tuple(v) for k, v in token_map.items()}
    frozen_defs = {k: tuple(sorted(v)) for k, v in symbol_defs_map.items()}
    return frozen_tokens, frozen_defs, qualified_defs, frozenset(code_lines)


def _strip_strings_and_line_comment(line: str) -> str:
    """Replace balanced single/double-quoted literals and trailing // comments with spaces."""
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            break
        if ch in ('"', "'"):
            # Avoid treating Rust lifetime annotations (e.g. &'a or <'a>) as string delimiters
            if ch == "'" and i > 0 and (line[i - 1].isalnum() or line[i - 1] in ("&", "<")):
                out.append(ch)
                i += 1
                continue
            j = i + 1
            closed = False
            while j < n:
                if line[j] == "\\":
                    j += 2
                    continue
                if line[j] == ch:
                    closed = True
                    break
                j += 1
            if closed:
                out.append(" ")
                i = j + 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_generic_code_index(
    lines: tuple[str, ...],
) -> tuple[dict[str, tuple[int, ...]], frozenset[int]]:
    """Index identifiers on non-comment lines (excluding string literals) for non-Python code."""
    token_map: dict[str, list[int]] = {}
    code_lines: set[int] = set()
    in_block_comment = False

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue

        code_segment = line
        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
                code_segment = line.split("*/", 1)[1]
                stripped = code_segment.strip()
                if not stripped or stripped.startswith("//"):
                    continue
            else:
                continue

        if stripped.startswith("/*"):
            if "*/" not in stripped[2:]:
                in_block_comment = True
                continue
            code_segment = code_segment.split("*/", 1)[1]
            stripped = code_segment.strip()
            if not stripped or stripped.startswith("//"):
                continue

        if stripped.startswith(("//", "#")):
            continue

        cleaned_segment = _strip_strings_and_line_comment(code_segment)
        if not cleaned_segment.strip():
            continue

        code_lines.add(idx)
        for ident in set(_IDENT_RE.findall(cleaned_segment)):
            token_map.setdefault(ident, []).append(idx)

    frozen_tokens = {k: tuple(v) for k, v in token_map.items()}
    return frozen_tokens, frozenset(code_lines)


@functools.lru_cache(maxsize=4096)
def _index_source_file(file_path_str: str, mtime_ns: int, size: int) -> _IndexedSourceFile | None:
    """Read, binary-check, and index a source file once per (path, mtime_ns, size)."""
    del mtime_ns, size  # Used strictly as cache-invalidation keys
    path = Path(file_path_str)
    try:
        raw_bytes = path.read_bytes()
    except OSError:
        return None

    if _is_binary_bytes(raw_bytes[:8192]):
        return None

    text = raw_bytes.decode("utf-8", errors="replace")
    lines = tuple(text.splitlines())

    if path.suffix.lower() == ".py":
        token_lines, symbol_defs, qualified_defs, code_lines = _extract_python_index(lines, text)
        return _IndexedSourceFile(
            lines=lines,
            is_python=True,
            token_lines=token_lines,
            symbol_defs=symbol_defs,
            qualified_defs=qualified_defs,
            code_line_numbers=code_lines,
        )

    token_lines, code_lines = _extract_generic_code_index(lines)
    return _IndexedSourceFile(
        lines=lines,
        is_python=False,
        token_lines=token_lines,
        symbol_defs={},
        qualified_defs={},
        code_line_numbers=code_lines,
    )


def _build_word_pattern(term: str) -> re.Pattern[str]:
    """Build a word-boundary regex for term."""
    escaped = re.escape(term)
    left_boundary = r"\b" if (term[0].isalnum() or term[0] == "_") else r"(?<!\w)"
    right_boundary = r"\b" if (term[-1].isalnum() or term[-1] == "_") else r"(?!\w)"
    return re.compile(f"{left_boundary}{escaped}{right_boundary}")


def _find_matches_in_indexed_file(
    indexed: _IndexedSourceFile,
    file_stem: str,
    cleaned_symbol: str,
    full_pattern: re.Pattern[str],
) -> list[int]:
    """Return 1-based matching line numbers for cleaned_symbol inside an indexed source file."""
    is_simple_ident = cleaned_symbol.isidentifier()
    if is_simple_ident:
        return list(indexed.token_lines.get(cleaned_symbol, ()))

    # Handle qualified dotted identifiers like ClassName.method_name or module.func_name
    if "." in cleaned_symbol and _is_code_identifier_or_dotted(cleaned_symbol):
        matched_lines: list[int] = []
        if cleaned_symbol in indexed.qualified_defs:
            matched_lines.append(indexed.qualified_defs[cleaned_symbol])

        parts = cleaned_symbol.split(".")
        owner, member = parts[0], parts[-1]

        # Direct dotted expression on a code line (e.g. self.foo or module.func)
        if owner in indexed.token_lines and member in indexed.token_lines:
            for line_no in indexed.token_lines[member]:
                if line_no in indexed.code_line_numbers and full_pattern.search(
                    indexed.lines[line_no - 1]
                ):
                    if line_no not in matched_lines:
                        matched_lines.append(line_no)

        # Module.symbol match (e.g. engine.calculate_checksum -> engine.py)
        if len(parts) == 2 and owner == file_stem and member in indexed.token_lines:
            for line_no in indexed.token_lines[member]:
                if line_no not in matched_lines:
                    matched_lines.append(line_no)

        # Non-Python Class.method fallback where both Class and method exist in the same code file
        if (
            not indexed.is_python
            and not matched_lines
            and owner in indexed.token_lines
            and member in indexed.token_lines
        ):
            matched_lines.extend(indexed.token_lines[member])

        return sorted(matched_lines)

    # Non-identifier punctuation symbols: match only on executable/non-comment lines
    return [
        line_no
        for line_no in sorted(indexed.code_line_numbers)
        if full_pattern.search(indexed.lines[line_no - 1])
    ]


def _is_test_source_path(rel_posix: str) -> bool:
    """Return True if rel_posix resides under a test directory or uses a standard test filename."""
    rel_path = Path(rel_posix)
    if any(part.lower() in _TEST_DIR_NAMES for part in rel_path.parts[:-1]):
        return True
    lower_name = rel_path.name.lower()
    return (
        lower_name == "conftest.py"
        or lower_name.startswith("test_")
        or lower_name.endswith(
            (
                "_test.py",
                "_test.go",
                "_test.rs",
                ".test.js",
                ".test.jsx",
                ".test.ts",
                ".test.tsx",
                ".spec.js",
                ".spec.jsx",
                ".spec.ts",
                ".spec.tsx",
            )
        )
    )


def _is_definition_line(
    indexed: _IndexedSourceFile,
    line_no: int,
    cleaned_symbol: str,
) -> bool:
    """Return True if line_no declares or defines cleaned_symbol rather than referencing it."""
    target_ident = cleaned_symbol.split(".")[-1]
    if indexed.is_python:
        if cleaned_symbol in indexed.qualified_defs and indexed.qualified_defs[cleaned_symbol] == line_no:
            return True
        if line_no in indexed.symbol_defs.get(target_ident, ()):
            return True

    if not target_ident.isidentifier():
        return False

    raw_line = indexed.lines[line_no - 1].strip()
    escaped = re.escape(target_ident)
    def_re = re.compile(
        rf"^(?:(?:export|default|pub(?:\([^)]*\))?|public|private|protected|internal|static|final|abstract|async|inline|const|let|var)\s+)*"
        rf"(?:(?:function|fn|func|def|class|struct|enum|interface|trait|type|const|let|var)\s+)?"
        rf"{escaped}\b\s*(?:\(|<|=|:|\{{)"
    )
    if def_re.match(raw_line):
        has_decl_kw = bool(
            re.match(
                r"^(?:export|default|pub|public|private|protected|internal|static|final|abstract|async|function|fn|func|def|class|struct|enum|interface|trait|type|const|let|var)\b",
                raw_line,
            )
        )
        is_assign_or_typed = bool(re.match(rf"^{escaped}\b\s*(?:=(?!=)|:(?!:))", raw_line))
        if has_decl_kw or is_assign_or_typed:
            return True
    return False


def search_symbol(
    repo_path: str = "",
    symbol_name: str = "",
    max_matches: int = 10,
    *,
    tool_context: "ToolContext | None" = None,
) -> dict[str, Any]:
    """Search repository source code files for a function, class, method, or variable name.

    Skips binary files, prose documentation (.md, .rst, .txt), lock/config/data files,
    comments/docstrings/strings, and ignored directories, while prioritizing actual symbol
    definitions over call sites and test files.

    Args:
        repo_path: Path to the local repository root directory.
        symbol_name: Identifier name (e.g., 'calculate_checksum' or 'DataProcessor.transform_payload').
        max_matches: Maximum number of matching locations to return (default 10).

    Returns:
        Dictionary with 'status', 'found', and 'matches' (list of {'file', 'line', 'snippet'}).
    """
    state = _get_session_state(tool_context)
    try:
        if not symbol_name or not str(symbol_name).strip():
            return {
                "status": "error",
                "message": "symbol_name must not be empty.",
                "found": False,
                "matches": [],
            }
        if max_matches < 1:
            return {
                "status": "error",
                "message": "max_matches must be at least 1.",
                "found": False,
                "matches": [],
            }

        root = _resolve_authorized_root(repo_path, tool_context)

        cleaned = str(symbol_name).strip().strip("`").strip()
        if cleaned.endswith("()") and len(cleaned) > 2:
            cleaned = cleaned[:-2].strip()

        if not cleaned:
            return {
                "status": "error",
                "message": "symbol_name must contain a valid identifier.",
                "found": False,
                "matches": [],
            }

        excluded_output: Path | None = None
        if state is not None and state.get("output_path"):
            excluded_output = Path(str(state["output_path"])).resolve()

        full_pattern = _build_word_pattern(cleaned)
        ranked_candidates: list[tuple[tuple[int, int, int, str, int], dict[str, Any]]] = []

        for current_root, dirs, files in os.walk(root):
            # Prune ignored and unsafe/symlinked directories in-place
            dirs[:] = sorted(
                d
                for d in dirs
                if d not in IGNORED_DIRS
                and not (Path(current_root) / d).is_symlink()
                and _is_safe_repo_entry(Path(current_root) / d, root)
            )

            for filename in sorted(files):
                if filename.lower() in NON_CODE_FILENAMES:
                    continue

                file_path = Path(current_root) / filename
                if file_path.is_symlink() or not _is_safe_repo_entry(file_path, root):
                    continue

                suffix = file_path.suffix.lower()
                if (
                    suffix in BINARY_EXTENSIONS
                    or suffix in PROSE_DOC_EXTENSIONS
                    or suffix in NON_CODE_EXTENSIONS
                ):
                    continue

                if excluded_output is not None:
                    try:
                        if file_path.resolve() == excluded_output:
                            continue
                    except OSError:
                        continue

                try:
                    st = file_path.stat()
                except OSError:
                    continue

                if st.st_size > MAX_SEARCH_FILE_BYTES:
                    continue

                indexed = _index_source_file(str(file_path), st.st_mtime_ns, st.st_size)
                if indexed is None:
                    continue

                hit_lines = _find_matches_in_indexed_file(
                    indexed=indexed,
                    file_stem=file_path.stem,
                    cleaned_symbol=cleaned,
                    full_pattern=full_pattern,
                )
                if not hit_lines:
                    continue

                rel_posix = file_path.relative_to(root).as_posix()
                is_test = _is_test_source_path(rel_posix)

                # Within a file, surface definition lines ahead of plain references
                ordered_lines = sorted(
                    hit_lines,
                    key=lambda ln: (0 if _is_definition_line(indexed, ln, cleaned) else 1, ln),
                )
                for file_rank_idx, line_num in enumerate(ordered_lines):
                    is_def = _is_definition_line(indexed, line_num, cleaned)
                    rank_key = (
                        0 if is_def else 1,
                        1 if is_test else 0,
                        0 if file_rank_idx < 2 else file_rank_idx,
                        rel_posix,
                        line_num,
                    )
                    ranked_candidates.append(
                        (
                            rank_key,
                            {
                                "file": rel_posix,
                                "line": line_num,
                                "snippet": indexed.lines[line_num - 1].strip()[:200],
                            },
                        )
                    )

        ranked_candidates.sort(key=lambda item: item[0])
        matches = [entry for _, entry in ranked_candidates[:max_matches]]
        found = len(matches) > 0
        if state is not None and "onboarding_draft" in state:
            _, _, symbols = _sync_audit_ledger(state)
            symbols[cleaned] = found
            state["_audit_symbols"] = symbols

        return {
            "status": "ok",
            "found": found,
            "matches": matches,
        }
    except ValueError as exc:
        return {
            "status": "error",
            "message": str(exc),
            "found": False,
            "matches": [],
        }
    except Exception as exc:
        return {
            "status": "error",
            "message": f"Failed to search symbol: {exc}",
            "found": False,
            "matches": [],
        }


def save_markdown(
    output_path: str = "",
    content: str = "",
    *,
    tool_context: "ToolContext | None" = None,
) -> dict[str, Any]:
    """Write the verified Markdown onboarding guide to disk as UTF-8.

    When invoked inside an ADK pipeline session, enforces strict output_path containment
    against state['output_path'], requires deterministic verification checks to have passed,
    and writes the authoritative state['onboarding_draft'] directly (preventing post-check
    mutation or arbitrary file overwrite).

    Args:
        output_path: Destination file path where the Markdown document will be saved.
        content: Markdown text content to write (optional in session mode; state draft is used).

    Returns:
        Dictionary with 'status' and 'saved_path', or an error message.
    """
    try:
        state = _get_session_state(tool_context)
        session_output = str(state.get("output_path") or "").strip() if state is not None else ""

        if session_output:
            authorized_target = Path(session_output).resolve()
            if output_path and str(output_path).strip():
                requested_target = Path(str(output_path).strip()).resolve()
                if requested_target != authorized_target:
                    return {
                        "status": "error",
                        "message": (
                            f"Security violation: output_path '{output_path}' does not match "
                            f"authorized output_path '{authorized_target}'."
                        ),
                    }
            target = authorized_target
        else:
            if not output_path or not str(output_path).strip():
                return {"status": "error", "message": "output_path must not be empty."}
            target = Path(str(output_path).strip()).resolve()

        if state is not None and "onboarding_draft" in state:
            audit_error = _validate_audit_before_approval(state)
            if audit_error is not None:
                return {"status": "error", "message": audit_error}
            body_to_write = _strip_outer_markdown_fence(str(state["onboarding_draft"]))
        else:
            body_to_write = _strip_outer_markdown_fence(content)

        if not body_to_write or not body_to_write.strip():
            return {"status": "error", "message": "Markdown content must not be empty."}

        if target.exists() and target.is_dir():
            return {
                "status": "error",
                "message": f"output_path points to an existing directory: {target}",
            }

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body_to_write, encoding="utf-8")

        if state is not None:
            state["_audit_saved"] = True
            state["_saved_output_path"] = str(target)

        return {
            "status": "ok",
            "saved_path": str(target),
        }
    except Exception as exc:
        return {"status": "error", "message": f"Failed to save markdown to '{output_path}': {exc}"}


def exit_loop(tool_context: "ToolContext", summary: str) -> dict[str, Any]:
    """Signal approval and terminate the ReviewLoop once all facts are verified and saved.

    Args:
        tool_context: Google ADK tool execution context injected automatically.
        summary: Brief summary confirming verification passed and the file was saved.

    Returns:
        Dictionary confirming approval status and summary, or an error if audit checks failed.
    """
    try:
        state = _get_session_state(tool_context)
        if state is not None and "onboarding_draft" in state:
            audit_error = _validate_audit_before_approval(state)
            if audit_error is not None:
                return {"status": "error", "message": audit_error}
            if not state.get("_audit_saved"):
                return {
                    "status": "error",
                    "message": (
                        "Cannot exit review loop before calling save_markdown successfully "
                        "on the current verified draft."
                    ),
                }

        tool_context.actions.escalate = True
        return {"status": "approved", "summary": summary}
    except Exception as exc:
        return {"status": "error", "message": f"Failed to escalate loop termination: {exc}"}
