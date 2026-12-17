"""CLI entry point for Repo Onboarder."""

import argparse
import asyncio
import contextlib
import inspect
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from config import validate_config

APP_NAME = "repo_onboarder"
USER_ID = "cli_user"


def configure_runtime_logging(verbose: bool = False) -> None:
    """Configure warning filters and third-party logger verbosity for CLI execution."""
    import litellm

    if verbose:
        logging.getLogger("LiteLLM").setLevel(logging.INFO)
        logging.getLogger("httpx").setLevel(logging.INFO)
        logging.getLogger("google_adk").setLevel(logging.INFO)
        return

    warnings.filterwarnings(
        "ignore",
        category=DeprecationWarning,
        module=r"^(google\.adk|litellm)(\.|$)",
    )
    litellm.suppress_debug_info = True
    logging.getLogger("LiteLLM").setLevel(logging.ERROR)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("google_adk").setLevel(logging.ERROR)


def is_github_url(value: str) -> bool:
    """Return True if value is an HTTP(S) GitHub URL."""
    if not isinstance(value, str):
        return False
    cleaned = value.strip().lower()
    return cleaned.startswith(("https://github.com/", "http://github.com/"))


def normalize_github_clone_url(raw_url: str) -> tuple[str, str]:
    """Validate a GitHub repository URL, upgrade HTTP to HTTPS, and extract the repo name.

    Args:
        raw_url: Raw GitHub repository URL string.

    Returns:
        Tuple of (https_clone_url, canonical_repo_name).

    Raises:
        ValueError: If raw_url is missing owner/repo or points to a browser sub-page.
    """
    cleaned = raw_url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or parsed.netloc.lower() != "github.com":
        raise ValueError(f"Unsupported GitHub URL '{raw_url}'.")

    segments = [seg for seg in parsed.path.split("/") if seg]
    if len(segments) < 2:
        raise ValueError(
            f"Invalid GitHub repository URL '{raw_url}': expected 'https://github.com/<owner>/<repo>'."
        )
    if len(segments) > 2:
        suggested = f"https://github.com/{segments[0]}/{segments[1]}"
        raise ValueError(
            f"GitHub URL '{raw_url}' points to a repository sub-page rather than the repository root. "
            f"Use '{suggested}' instead."
        )

    owner, repo_segment = segments[0], segments[1]
    repo_name = repo_segment[:-4] if repo_segment.endswith(".git") and len(repo_segment) > 4 else repo_segment
    if not owner or not repo_name or any(ch.isspace() for ch in f"{owner}{repo_segment}"):
        raise ValueError(f"Invalid GitHub repository URL '{raw_url}'.")

    https_url = f"https://github.com/{owner}/{repo_segment}"
    return https_url, repo_name


def extract_repo_metadata(target: str, resolved_repo_dir: Path) -> tuple[str, str]:
    """Return (canonical_repo_name, github_https_url_or_empty) for target."""
    if is_github_url(target):
        https_url, repo_name = normalize_github_clone_url(target)
        canonical_url = https_url[:-4] if https_url.endswith(".git") else https_url
        return repo_name, canonical_url
    return resolved_repo_dir.resolve().name, ""


def validate_output_path(output_path: Path) -> None:
    """Pre-flight check that output_path is not a directory and its parent can be created/written.

    Raises:
        ValueError: If output_path is an existing directory or resides under an unwritable/non-dir parent.
    """
    if output_path.exists() and output_path.is_dir():
        raise ValueError(
            f"--output path points to an existing directory rather than a file: {output_path}"
        )

    ancestor = output_path.parent
    while not ancestor.exists():
        if ancestor.parent == ancestor:
            break
        ancestor = ancestor.parent

    if ancestor.exists() and not ancestor.is_dir():
        raise ValueError(
            f"Cannot create output directory because parent path is not a directory: {ancestor}"
        )
    if ancestor.exists() and not os.access(ancestor, os.W_OK):
        raise ValueError(f"Output directory is not writable: {ancestor}")


@contextlib.contextmanager
def resolve_repo_path(target: str) -> Iterator[str]:
    """Yield a local directory path for target, shallow-cloning temporarily if target is a GitHub URL.

    Local directories are validated and yielded directly without any modification or cleanup.
    Remote GitHub URLs are upgraded to HTTPS and shallow-cloned into an isolated temporary
    directory (with Git LFS smudge and symlinks disabled) that is removed when the context exits.
    """
    if not is_github_url(target):
        local_dir = Path(target).expanduser()
        if not local_dir.exists() or not local_dir.is_dir():
            print(
                f"Error: Local repository path does not exist or is not a directory: {target}",
                file=sys.stderr,
            )
            sys.exit(1)
        yield str(local_dir.resolve())
        return

    try:
        https_url, _ = normalize_github_clone_url(target)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if shutil.which("git") is None:
        print(
            "Error: 'git' executable was not found in PATH. Please install Git to clone GitHub URLs.",
            file=sys.stderr,
        )
        sys.exit(1)

    with tempfile.TemporaryDirectory(prefix="repo_onboarder_") as tmpdir:
        clone_env = {
            **os.environ,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_LFS_SKIP_SMUDGE": "1",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "core.symlinks",
            "GIT_CONFIG_VALUE_0": "false",
        }
        try:
            result = subprocess.run(
                ["git", "clone", "--depth", "1", https_url, tmpdir],
                timeout=60,
                env=clone_env,
                capture_output=True,
                text=True,
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(
                f"Error: Timed out after 60 seconds while cloning '{https_url}'. "
                "Only public GitHub repositories are supported; please verify your network "
                "connection and repository URL.",
                file=sys.stderr,
            )
            sys.exit(1)

        if result.returncode != 0:
            git_stderr = (result.stderr or result.stdout or "").strip()
            details = f"\nGit details: {git_stderr}" if git_stderr else ""
            print(
                f"Error: Unable to clone '{https_url}'. "
                "Only public GitHub repositories are supported; please verify that the repository "
                f"is public, the URL is valid, and your network connection is active.{details}",
                file=sys.stderr,
            )
            sys.exit(1)

        print(f"[Git] Cloned {https_url} into temporary directory: {tmpdir}")
        yield tmpdir


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="repo-onboarder",
        description=(
            "Analyze a local code repository or public GitHub URL with a Google ADK "
            "multi-agent pipeline and generate a deterministically verified ONBOARDING.md guide."
        ),
    )
    parser.add_argument(
        "repo_path",
        type=str,
        help=(
            "Local repository directory path OR public GitHub repository URL "
            "(e.g., https://github.com/owner/repo)."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default="ONBOARDING.md",
        help="Destination path for the generated Markdown guide (default: ONBOARDING.md).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=3,
        help="Maximum iterations for the DocWriter/FactChecker review loop (default: 3).",
    )
    parser.add_argument(
        "--save-unverified-draft",
        action="store_true",
        default=False,
        help=(
            "If the review loop exhausts --max-iterations without full verification, "
            "save the last draft to '<output>.unverified.md' with a warning banner."
        ),
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=False,
        help="Enable verbose library logs, agent commentary, and full error tracebacks.",
    )
    return parser.parse_args(argv)


def _format_tool_args(args: dict[str, Any] | None) -> str:
    """Format tool call arguments concisely for terminal logging."""
    if not args:
        return ""
    parts: list[str] = []
    for key, val in args.items():
        if isinstance(val, str) and len(val) > 80:
            parts.append(f"{key}=<{len(val)} chars>")
        else:
            parts.append(f"{key}={val!r}")
    return ", ".join(parts)


def _format_tool_response(resp: Any) -> str:
    """Format a concise one-line summary of a tool's return value."""
    if not isinstance(resp, dict):
        return str(resp)
    summary_items: list[str] = []
    for key in ("status", "exists", "is_file", "is_dir", "found", "truncated", "saved_path", "message"):
        if key in resp:
            val = resp[key]
            if isinstance(val, str) and len(val) > 90:
                val = val[:87] + "..."
            summary_items.append(f"{key}={val!r}")
    if "matches" in resp and isinstance(resp["matches"], list):
        summary_items.append(f"matches={len(resp['matches'])}")
    return ", ".join(summary_items) if summary_items else str(resp)


def _extract_event_text(event: Any) -> str:
    """Extract concatenated non-thought text parts from an ADK event if present."""
    content = getattr(event, "content", None)
    parts = getattr(content, "parts", None) if content is not None else None
    if not parts:
        return ""
    texts: list[str] = []
    for part in parts:
        if getattr(part, "thought", False):
            continue
        txt = getattr(part, "text", None)
        if isinstance(txt, str) and txt.strip():
            texts.append(txt.strip())
    return "\n".join(texts)


async def run_pipeline(
    repo_dir: Path,
    output_file: Path,
    max_iterations: int,
    *,
    repo_name: str | None = None,
    repo_url: str = "",
    verbose: bool = False,
    save_unverified_draft: bool = False,
) -> bool:
    """Execute the Google ADK RootPipeline on repo_dir and write verified docs to output_file.

    Args:
        repo_dir: Resolved path to the target repository directory.
        output_file: Resolved path where ONBOARDING.md should be saved.
        max_iterations: Maximum review loop iterations.
        repo_name: Canonical display name for the repository (avoids temporary clone folder names).
        repo_url: Canonical GitHub URL if cloned remotely, otherwise empty string.
        verbose: Whether to print full agent text outputs during execution.
        save_unverified_draft: Whether to write '<output>.unverified.md' if verification fails.

    Returns:
        True if FactChecker both saved to output_file and approved via exit_loop, False otherwise.
    """
    validate_config(require_models=True)
    validate_output_path(output_file)

    from google.adk.agents.run_config import RunConfig, StreamingMode
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types

    from agents import build_root_pipeline
    from tools import _strip_outer_markdown_fence

    resolved_repo = repo_dir.resolve()
    resolved_output = output_file.resolve()
    canonical_name = (repo_name or "").strip() or resolved_repo.name

    root_pipeline = build_root_pipeline(max_iterations=max_iterations)
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        state={
            "repo_path": str(resolved_repo),
            "repo_name": canonical_name,
            "repo_url": repo_url,
            "output_path": str(resolved_output),
        },
    )

    runner = Runner(
        app_name=APP_NAME,
        agent=root_pipeline,
        session_service=session_service,
    )

    source_line = f"Source GitHub URL: {repo_url}\n" if repo_url else ""
    prompt = (
        f"Execute your assigned stage for repository '{canonical_name}' at `repo_path`: {resolved_repo}\n"
        f"{source_line}"
        f"Target `output_path` (for FactChecker stage only): {resolved_output}\n"
        "Perform only your own agent role as specified in your system instruction."
    )
    user_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=prompt)],
    )

    print("=" * 72)
    print("Repo Onboarder - Multi-Agent Pipeline")
    print(f"  Repository Name   : {canonical_name}")
    if repo_url:
        print(f"  Source GitHub URL : {repo_url}")
    print(f"  Target Directory  : {resolved_repo}")
    print(f"  Output File       : {resolved_output}")
    print(f"  Max Review Loops  : {max_iterations}")
    print("=" * 72)

    active_agent: str | None = None
    review_iteration = 0
    saved_via_tool = False
    approved_via_loop = False
    last_checker_feedback = ""
    last_writer_draft = ""

    run_kwargs: dict[str, Any] = {
        "user_id": USER_ID,
        "session_id": session.id,
        "new_message": user_message,
    }
    if "run_config" in inspect.signature(runner.run_async).parameters:
        run_kwargs["run_config"] = RunConfig(streaming_mode=StreamingMode.SSE)

    async for event in runner.run_async(**run_kwargs):
        author = getattr(event, "author", None)
        is_partial = bool(getattr(event, "partial", False))
        if author and author != "user" and author != active_agent:
            active_agent = author
            if author == "DocWriter":
                review_iteration += 1
                # Reset per-iteration flags so an earlier partial save never latches across loops
                saved_via_tool = False
                approved_via_loop = False
                print(f"\n[Agent] {author} (Review Iteration {review_iteration}/{max_iterations})")
            else:
                print(f"\n[Agent] {author}")

        if is_partial:
            continue

        for call in event.get_function_calls():
            formatted_args = _format_tool_args(call.args)
            print(f"  -> Tool Call   : {call.name}({formatted_args})")

        for response in event.get_function_responses():
            raw_resp = response.response
            print(f"     Tool Result : {response.name} -> {_format_tool_response(raw_resp)}")
            resp_dict = raw_resp if isinstance(raw_resp, dict) else {}

            if response.name == "save_markdown" and resp_dict.get("status") == "ok":
                saved_path_raw = str(resp_dict.get("saved_path") or "").strip()
                if saved_path_raw and Path(saved_path_raw).resolve() == resolved_output:
                    saved_via_tool = True
            if response.name == "exit_loop" and resp_dict.get("status") == "approved":
                approved_via_loop = True

        has_tool_calls = bool(event.get_function_calls())
        event_text = _extract_event_text(event)
        if event_text and not has_tool_calls:
            if author == "DocWriter":
                last_writer_draft = event_text
            if author == "FactChecker":
                last_checker_feedback = event_text
                if not approved_via_loop:
                    print(f"  [FactChecker Feedback]\n{_indent_lines(event_text, '    ')}")
                elif verbose:
                    print(f"  [FactChecker Summary]\n{_indent_lines(event_text, '    ')}")
            elif verbose and author and author != "user":
                preview = event_text if len(event_text) <= 600 else event_text[:600] + "\n... [truncated]"
                print(f"  [{author} Output]\n{_indent_lines(preview, '    ')}")

        if getattr(event, "error_message", None):
            print(f"  [Agent Error] {event.error_message}", file=sys.stderr)

    print("\n" + "=" * 72)
    file_exists = (
        resolved_output.exists()
        and resolved_output.is_file()
        and resolved_output.stat().st_size > 0
    )
    if saved_via_tool and approved_via_loop and file_exists:
        print(f"[SUCCESS] Onboarding guide (approved & verified) saved to: {resolved_output}")
        print("=" * 72)
        return True

    # Pull final state for actionable failure reporting and optional unverified fallback draft
    final_session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session.id,
    )
    final_state = dict(final_session.state) if final_session is not None else {}
    feedback_text = (
        str(final_state.get("fact_check_feedback") or "").strip() or last_checker_feedback
    )

    print(
        f"[INCOMPLETE] Onboarding guide was NOT approved and saved to: {resolved_output}\n"
        "The review loop ended before FactChecker verified all paths/symbols and exited cleanly.",
        file=sys.stderr,
    )
    if feedback_text:
        print(
            f"\nLast FactChecker findings:\n{_indent_lines(feedback_text, '  ')}",
            file=sys.stderr,
        )

    raw_draft = str(final_state.get("onboarding_draft") or "").strip() or last_writer_draft
    draft_text = _strip_outer_markdown_fence(raw_draft).strip()
    if draft_text:
        if save_unverified_draft:
            fallback_path = resolved_output.with_name(f"{resolved_output.stem}.unverified.md")
            banner = (
                "> [!WARNING]\n"
                "> **UNVERIFIED DRAFT**: Automatic fact-checking did not converge within "
                f"{max_iterations} iteration(s). Verify file paths and symbols manually.\n\n"
            )
            fallback_path.parent.mkdir(parents=True, exist_ok=True)
            fallback_path.write_text(banner + draft_text + "\n", encoding="utf-8")
            print(f"\nSaved unverified fallback draft to: {fallback_path}", file=sys.stderr)
        else:
            print(
                "\nTip: Re-run with a higher --max-iterations value or pass "
                "--save-unverified-draft to keep the last draft for manual inspection.",
                file=sys.stderr,
            )

    print("=" * 72)
    return False


def _indent_lines(text: str, prefix: str) -> str:
    """Indent non-empty lines of text with prefix."""
    return "\n".join(f"{prefix}{line}" if line else "" for line in text.splitlines())


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)

    if args.max_iterations < 1:
        print("Error: --max-iterations must be at least 1.", file=sys.stderr)
        return 2

    # Resolve --output relative to the user's current working directory before entering repo context
    resolved_output_path = Path(args.output).expanduser().resolve()

    try:
        validate_output_path(resolved_output_path)
        validate_config()
        configure_runtime_logging(verbose=args.verbose)

        with resolve_repo_path(args.repo_path) as resolved_repo_str:
            resolved_repo_path = Path(resolved_repo_str)
            repo_name, repo_url = extract_repo_metadata(args.repo_path, resolved_repo_path)

            pipeline_kwargs: dict[str, Any] = {
                "repo_dir": resolved_repo_path,
                "output_file": resolved_output_path,
                "max_iterations": args.max_iterations,
            }
            sig_params = inspect.signature(run_pipeline).parameters
            if "repo_name" in sig_params:
                pipeline_kwargs["repo_name"] = repo_name
            if "repo_url" in sig_params:
                pipeline_kwargs["repo_url"] = repo_url
            if "verbose" in sig_params:
                pipeline_kwargs["verbose"] = args.verbose
            if "save_unverified_draft" in sig_params:
                pipeline_kwargs["save_unverified_draft"] = args.save_unverified_draft

            saved = asyncio.run(run_pipeline(**pipeline_kwargs))
            return 0 if saved else 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"\nPipeline execution failed: {exc}", file=sys.stderr)
        if args.verbose:
            traceback.print_exc(file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
