"""Offline unit tests for GitHub URL cloning, local directory safety, and CLI path resolution."""

import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
import main


def test_is_github_url_identifies_github_urls_and_rejects_local_paths() -> None:
    assert main.is_github_url("https://github.com/user/repo") is True
    assert main.is_github_url("https://github.com/user/repo.git") is True
    assert main.is_github_url("http://github.com/user/repo") is True
    assert main.is_github_url("  https://github.com/owner/project  ") is True

    # Local paths (Unix, relative, Windows) and non-GitHub URLs must be rejected
    assert main.is_github_url(".") is False
    assert main.is_github_url("./my-repo") is False
    assert main.is_github_url("/tmp/repo") is False
    assert main.is_github_url(r"C:\repo") is False
    assert main.is_github_url(r"C:\Users\dev\project") is False
    assert main.is_github_url("github.com/user/repo") is False
    assert main.is_github_url("https://gitlab.com/user/repo") is False


def test_resolve_repo_path_local_directory_is_never_deleted(tmp_path: Path) -> None:
    local_repo = tmp_path / "my_local_repo"
    local_repo.mkdir()
    marker_file = local_repo / "important.py"
    marker_file.write_text("VALUE = 42\n", encoding="utf-8")

    with main.resolve_repo_path(str(local_repo)) as resolved:
        assert resolved == str(local_repo.resolve())
        assert Path(resolved).is_dir()

    # Local directory and contents must remain untouched after context exit
    assert local_repo.exists()
    assert marker_file.exists()
    assert marker_file.read_text(encoding="utf-8") == "VALUE = 42\n"

    # Even if an exception occurs inside the block, local directory must NOT be deleted
    with pytest.raises(RuntimeError, match="simulated pipeline failure"):
        with main.resolve_repo_path(str(local_repo)):
            raise RuntimeError("simulated pipeline failure")

    assert local_repo.exists()
    assert marker_file.exists()


def test_resolve_repo_path_missing_local_directory_exits_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing_dir = tmp_path / "nonexistent_repo"
    with pytest.raises(SystemExit) as exc_info:
        with main.resolve_repo_path(str(missing_dir)):
            pass

    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    assert "does not exist" in captured.err


def test_resolve_repo_path_github_url_clones_and_cleans_up_tempdir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://github.com/owner/repo.git"
    recorded_calls: list[dict] = []

    monkeypatch.setattr(main.shutil, "which", lambda cmd: "/usr/bin/git" if cmd == "git" else None)

    def fake_subprocess_run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        recorded_calls.append({"cmd": cmd, "kwargs": kwargs})
        clone_target = Path(cmd[-1])
        # Simulate git clone populating files inside the temporary directory
        (clone_target / "README.md").write_text("# Cloned Repo\n", encoding="utf-8")
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(main.subprocess, "run", fake_subprocess_run)

    yielded_dir: Path | None = None
    with main.resolve_repo_path(url) as tmp_repo_str:
        yielded_dir = Path(tmp_repo_str)
        assert yielded_dir.exists()
        assert yielded_dir.name.startswith("repo_onboarder_")
        assert (yielded_dir / "README.md").is_file()

    # Verify git clone invocation flags and non-interactive environment
    assert len(recorded_calls) == 1
    call = recorded_calls[0]
    assert call["cmd"][:5] == ["git", "clone", "--depth", "1", url]
    assert call["kwargs"]["timeout"] == 60
    assert call["kwargs"]["capture_output"] is True
    assert call["kwargs"]["text"] is True
    assert call["kwargs"]["env"]["GIT_TERMINAL_PROMPT"] == "0"

    # Temporary directory must be completely removed after context exit
    assert yielded_dir is not None
    assert not yielded_dir.exists()


def test_resolve_repo_path_failed_clone_exits_and_leaves_no_temp_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = "https://github.com/owner/private-or-missing"
    captured_tmpdirs: list[Path] = []

    monkeypatch.setattr(main.shutil, "which", lambda cmd: "/usr/bin/git")

    def failing_subprocess_run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        clone_target = Path(cmd[-1])
        captured_tmpdirs.append(clone_target)
        (clone_target / "partial.tmp").write_text("partial", encoding="utf-8")
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=128,
            stdout="",
            stderr="fatal: could not read Username for 'https://github.com': terminal prompts disabled",
        )

    monkeypatch.setattr(main.subprocess, "run", failing_subprocess_run)

    with pytest.raises(SystemExit) as exc_info:
        with main.resolve_repo_path(url):
            pass

    assert exc_info.value.code != 0
    err_output = capsys.readouterr().err
    assert "public" in err_output.lower()
    assert len(captured_tmpdirs) == 1
    assert not captured_tmpdirs[0].exists()


def test_resolve_repo_path_timeout_cleans_up_temp_files(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = "https://github.com/owner/slow-repo"
    captured_tmpdirs: list[Path] = []

    monkeypatch.setattr(main.shutil, "which", lambda cmd: "/usr/bin/git")

    def timeout_subprocess_run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        clone_target = Path(cmd[-1])
        captured_tmpdirs.append(clone_target)
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=60)

    monkeypatch.setattr(main.subprocess, "run", timeout_subprocess_run)

    with pytest.raises(SystemExit) as exc_info:
        with main.resolve_repo_path(url):
            pass

    assert exc_info.value.code != 0
    assert "Timed out" in capsys.readouterr().err
    assert len(captured_tmpdirs) == 1
    assert not captured_tmpdirs[0].exists()


def test_main_resolves_output_path_to_cwd_not_temp_clone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LEHMUS_API_KEY", "offline-test-key")
    monkeypatch.setattr(config, "LEHMUS_API_KEY", "offline-test-key")
    monkeypatch.setattr(main.shutil, "which", lambda cmd: "/usr/bin/git")
    monkeypatch.setattr(
        main.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr=""),
    )

    observed: dict[str, Path] = {}

    async def fake_run_pipeline(repo_dir: Path, output_file: Path, max_iterations: int) -> bool:
        observed["repo_dir"] = repo_dir
        observed["output_file"] = output_file
        return True

    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)

    exit_code = main.main(["https://github.com/owner/repo", "--output", "ONBOARDING.md"])

    assert exit_code == 0
    assert observed["output_file"] == (tmp_path / "ONBOARDING.md").resolve()
    assert observed["output_file"].parent != observed["repo_dir"]
    assert not observed["repo_dir"].exists()


def test_resolve_repo_path_upgrades_http_to_https_and_hardens_git_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[dict] = []
    monkeypatch.setattr(main.shutil, "which", lambda cmd: "/usr/bin/git")

    def fake_run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        recorded.append({"cmd": cmd, "kwargs": kwargs})
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    monkeypatch.setattr(main.subprocess, "run", fake_run)

    with main.resolve_repo_path("http://github.com/owner/repo"):
        pass

    assert len(recorded) == 1
    assert recorded[0]["cmd"][4] == "https://github.com/owner/repo"
    env = recorded[0]["kwargs"]["env"]
    assert env["GIT_LFS_SKIP_SMUDGE"] == "1"
    assert env["GIT_CONFIG_KEY_0"] == "core.symlinks"
    assert env["GIT_CONFIG_VALUE_0"] == "false"


def test_resolve_repo_path_rejects_github_subpage_url_without_cloning(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    called = False

    def should_not_run(*args, **kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(main.subprocess, "run", should_not_run)

    with pytest.raises(SystemExit) as exc_info:
        with main.resolve_repo_path("https://github.com/owner/repo/tree/main/src"):
            pass

    assert exc_info.value.code == 1
    assert called is False
    assert "sub-page" in capsys.readouterr().err


def test_main_handles_missing_api_key_and_directory_output_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    # Missing API key returns exit code 1 cleanly without uncaught ValueError traceback
    monkeypatch.delenv("LEHMUS_API_KEY", raising=False)
    monkeypatch.setattr(config, "LEHMUS_API_KEY", None)
    rc_missing_key = main.main([str(repo), "--output", str(tmp_path / "ONBOARDING.md")])
    assert rc_missing_key == 1
    assert "LEHMUS_API_KEY" in capsys.readouterr().err

    # --output pointing to an existing directory fails fast before running pipeline
    monkeypatch.setenv("LEHMUS_API_KEY", "test-key")
    existing_dir = tmp_path / "docs_dir"
    existing_dir.mkdir()
    rc_dir_out = main.main([str(repo), "--output", str(existing_dir)])
    assert rc_dir_out == 1
    assert "existing directory" in capsys.readouterr().err


def test_run_pipeline_requires_both_verified_target_save_and_loop_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import asyncio
    from types import SimpleNamespace

    import google.adk.runners

    monkeypatch.setenv("LEHMUS_API_KEY", "test-key")
    monkeypatch.setenv("LEHMUS_MODEL_MAPPER", "test-mapper")
    monkeypatch.setenv("LEHMUS_MODEL_ANALYZER", "test-analyzer")
    monkeypatch.setenv("LEHMUS_MODEL_WRITER", "test-writer")
    monkeypatch.setenv("LEHMUS_MODEL_CHECKER", "test-checker")
    repo = tmp_path / "repo"
    repo.mkdir()
    out_file = tmp_path / "ONBOARDING.md"
    out_file.write_text("# Partial unapproved write\n", encoding="utf-8")

    # Simulate Iteration 1 saving WITHOUT exit_loop, followed by Iteration 2 failing
    fake_events = [
        SimpleNamespace(
            author="DocWriter",
            get_function_calls=lambda: [],
            get_function_responses=lambda: [],
            content=SimpleNamespace(
                parts=[SimpleNamespace(text="# Unverified Draft Body\n")]
            ),
            error_message=None,
        ),
        SimpleNamespace(
            author="FactChecker",
            get_function_calls=lambda: [],
            get_function_responses=lambda: [
                SimpleNamespace(
                    name="save_markdown",
                    response={"status": "ok", "saved_path": str(out_file)},
                )
            ],
            content=None,
            error_message=None,
        ),
        SimpleNamespace(
            author="DocWriter",
            get_function_calls=lambda: [],
            get_function_responses=lambda: [],
            content=SimpleNamespace(
                parts=[SimpleNamespace(text="# Unverified Draft Body\n")]
            ),
            error_message=None,
        ),
        SimpleNamespace(
            author="FactChecker",
            get_function_calls=lambda: [],
            get_function_responses=lambda: [],
            content=SimpleNamespace(
                parts=[SimpleNamespace(text="- Missing symbol: `hallucinated_fn`")]
            ),
            error_message=None,
        ),
    ]

    class FakeRunner:
        def __init__(self, **kwargs):
            self.session_service = kwargs["session_service"]

        async def run_async(self, *, user_id: str, session_id: str, new_message, **kwargs):
            sess = await self.session_service.get_session(
                app_name=main.APP_NAME, user_id=user_id, session_id=session_id
            )
            sess.state["onboarding_draft"] = "# Unverified Draft Body\n"
            sess.state["fact_check_feedback"] = "- Missing symbol: `hallucinated_fn`"
            for ev in fake_events:
                yield ev

    monkeypatch.setattr(google.adk.runners, "Runner", FakeRunner)

    succeeded = asyncio.run(
        main.run_pipeline(
            repo_dir=repo,
            output_file=out_file,
            max_iterations=2,
            save_unverified_draft=True,
        )
    )
    assert succeeded is False
    err = capsys.readouterr().err
    assert "hallucinated_fn" in err
    fallback_file = tmp_path / "ONBOARDING.unverified.md"
    assert fallback_file.is_file()
    assert "UNVERIFIED DRAFT" in fallback_file.read_text(encoding="utf-8")
