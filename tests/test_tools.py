"""Offline unit tests for Repo Onboarder tools, configuration, and agent wiring."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Ensure project root is importable regardless of pytest working directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from agents import build_root_pipeline
from tools import (
    exit_loop,
    list_repo_tree,
    read_file_snippet,
    save_markdown,
    search_symbol,
    verify_path_exists,
)


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    """Create a realistic temporary repository fixture with ignored and binary files."""
    repo = tmp_path / "sample_project"
    repo.mkdir()

    # Ignored directories that must be filtered out
    git_dir = repo / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text("[core]\nrepositoryformatversion = 0\n", encoding="utf-8")
    (git_dir / "hidden_sym.py").write_text("def secret_git_func():\n    pass\n", encoding="utf-8")

    pycache_dir = repo / "__pycache__"
    pycache_dir.mkdir()
    (pycache_dir / "module.cpython-312.pyc").write_bytes(b"\x00\x01\x02def cached_func(): pass")

    venv_dir = repo / ".venv"
    venv_dir.mkdir()
    (venv_dir / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")

    # Valid source directories and files
    src_dir = repo / "src"
    src_dir.mkdir()
    (src_dir / "engine.py").write_text(
        "\n".join(
            [
                '"""Core computation engine."""',
                "",
                "MAX_RETRIES = 5",
                "",
                "class DataProcessor:",
                "    def transform_payload(self, items: list[str]) -> list[str]:",
                "        return [item.strip() for item in items]",
                "",
                "def calculate_checksum(payload: str) -> int:",
                "    return sum(ord(ch) for ch in payload)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    lines_25 = "\n".join(f"line_{i} = {i}" for i in range(1, 26)) + "\n"
    (repo / "constants.py").write_text(lines_25, encoding="utf-8")
    (repo / "README.md").write_text("# Sample Project\n", encoding="utf-8")

    # Binary file inside valid tree that search_symbol must skip safely
    (src_dir / "blob.bin").write_bytes(b"\x00\xff\xfe\x00calculate_checksum\x00")

    return repo


# ---------------------------------------------------------------------------
# 1. list_repo_tree tests
# ---------------------------------------------------------------------------


def test_list_repo_tree_filters_git_and_pycache(sample_repo: Path) -> None:
    result = list_repo_tree(str(sample_repo), max_depth=3)

    assert result["status"] == "ok"
    tree = result["tree"]
    assert "src/" in tree
    assert "engine.py" in tree
    assert "README.md" in tree
    assert ".git" not in tree
    assert "__pycache__" not in tree
    assert ".venv" not in tree
    assert result["truncated"] is False


def test_list_repo_tree_caps_output_lines(tmp_path: Path) -> None:
    big_repo = tmp_path / "big_repo"
    big_repo.mkdir()
    for idx in range(250):
        (big_repo / f"file_{idx:03d}.py").write_text("x = 1\n", encoding="utf-8")

    result = list_repo_tree(str(big_repo), max_depth=2)

    assert result["status"] == "ok"
    assert result["truncated"] is True
    assert result["line_count"] <= 200
    assert len(result["tree"].splitlines()) <= 200


def test_list_repo_tree_handles_missing_directory(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    result = list_repo_tree(str(missing))
    assert result["status"] == "error"
    assert "message" in result


# ---------------------------------------------------------------------------
# 2. read_file_snippet tests
# ---------------------------------------------------------------------------


def test_read_file_snippet_blocks_path_traversal(sample_repo: Path) -> None:
    outside_secret = sample_repo.parent / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET_TOKEN", encoding="utf-8")

    result = read_file_snippet(str(sample_repo), "../outside_secret.txt")

    assert result["status"] == "error"
    assert "escapes repository root" in result["message"] or "Security" in result["message"]
    assert "TOP_SECRET_TOKEN" not in str(result)


def test_read_file_snippet_enforces_max_lines_and_line_numbers(sample_repo: Path) -> None:
    result = read_file_snippet(
        str(sample_repo),
        "constants.py",
        start_line=5,
        max_lines=7,
    )

    assert result["status"] == "ok"
    assert result["total_lines"] == 25
    assert result["truncated"] is True
    assert result["start_line"] == 5
    assert result["end_line"] == 11

    returned_lines = result["content"].splitlines()
    assert len(returned_lines) == 7
    assert returned_lines[0] == "5: line_5 = 5"
    assert returned_lines[-1] == "11: line_11 = 11"


def test_read_file_snippet_full_file_not_truncated(sample_repo: Path) -> None:
    result = read_file_snippet(str(sample_repo), "README.md", start_line=1, max_lines=50)

    assert result["status"] == "ok"
    assert result["truncated"] is False
    assert result["total_lines"] == 1
    assert "1: # Sample Project" in result["content"]


# ---------------------------------------------------------------------------
# 3. verify_path_exists tests
# ---------------------------------------------------------------------------


def test_verify_path_exists_distinguishes_existing_and_missing(sample_repo: Path) -> None:
    existing_file = verify_path_exists(str(sample_repo), "src/engine.py")
    assert existing_file["status"] == "ok"
    assert existing_file["exists"] is True
    assert existing_file["is_file"] is True
    assert existing_file["is_dir"] is False

    existing_dir = verify_path_exists(str(sample_repo), "src")
    assert existing_dir["status"] == "ok"
    assert existing_dir["exists"] is True
    assert existing_dir["is_file"] is False
    assert existing_dir["is_dir"] is True

    missing_file = verify_path_exists(str(sample_repo), "src/nonexistent.py")
    assert missing_file["status"] == "ok"
    assert missing_file["exists"] is False
    assert missing_file["is_file"] is False
    assert missing_file["is_dir"] is False


def test_verify_path_exists_blocks_path_traversal(sample_repo: Path) -> None:
    escaped = verify_path_exists(str(sample_repo), "../../etc/passwd")
    assert escaped["status"] == "error"
    assert escaped["exists"] is False


# ---------------------------------------------------------------------------
# 4. search_symbol tests
# ---------------------------------------------------------------------------


def test_search_symbol_finds_existing_function_and_skips_binaries(sample_repo: Path) -> None:
    found_fn = search_symbol(str(sample_repo), "calculate_checksum")
    assert found_fn["status"] == "ok"
    assert found_fn["found"] is True
    assert len(found_fn["matches"]) == 1
    assert found_fn["matches"][0]["file"] == "src/engine.py"
    assert found_fn["matches"][0]["line"] == 9
    assert "def calculate_checksum" in found_fn["matches"][0]["snippet"]

    found_cls = search_symbol(str(sample_repo), "DataProcessor")
    assert found_cls["status"] == "ok"
    assert found_cls["found"] is True
    assert found_cls["matches"][0]["file"] == "src/engine.py"


def test_search_symbol_returns_false_for_nonexistent_or_ignored_symbol(sample_repo: Path) -> None:
    missing = search_symbol(str(sample_repo), "nonexistent_function_xyz")
    assert missing["status"] == "ok"
    assert missing["found"] is False
    assert missing["matches"] == []

    # Partial substring must NOT match due to \b word boundaries
    partial = search_symbol(str(sample_repo), "calculate_check")
    assert partial["status"] == "ok"
    assert partial["found"] is False

    # Symbol inside .git must be ignored
    ignored_git_sym = search_symbol(str(sample_repo), "secret_git_func")
    assert ignored_git_sym["status"] == "ok"
    assert ignored_git_sym["found"] is False


# ---------------------------------------------------------------------------
# 5. save_markdown & exit_loop tests
# ---------------------------------------------------------------------------


def test_save_markdown_writes_utf8_content(tmp_path: Path) -> None:
    target_md = tmp_path / "nested" / "docs" / "ONBOARDING.md"
    markdown_body = "# Onboarding Guide\n\n- Verified symbol: `calculate_checksum`\n- Oulu / Lehmus AI — ✓\n"

    result = save_markdown(str(target_md), markdown_body)

    assert result["status"] == "ok"
    assert Path(result["saved_path"]) == target_md.resolve()
    assert target_md.exists()
    assert target_md.read_text(encoding="utf-8") == markdown_body


def test_exit_loop_sets_escalate_flag() -> None:
    dummy_context = SimpleNamespace(actions=SimpleNamespace(escalate=False))
    result = exit_loop(dummy_context, "All 8 paths and 12 symbols verified.")  # type: ignore[arg-type]

    assert result == {
        "status": "approved",
        "summary": "All 8 paths and 12 symbols verified.",
    }
    assert dummy_context.actions.escalate is True


# ---------------------------------------------------------------------------
# 6. Offline config & multi-agent pipeline structure tests
# ---------------------------------------------------------------------------


def test_config_validation_and_pipeline_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LEHMUS_API_KEY", raising=False)
    monkeypatch.setattr(config, "LEHMUS_API_KEY", None)
    with pytest.raises(ValueError, match="LEHMUS_API_KEY"):
        config.get_model("offline-test-model")

    monkeypatch.setenv("LEHMUS_API_KEY", "test-offline-key")
    monkeypatch.setenv("LEHMUS_MODEL_MAPPER", "test-mapper-model")
    monkeypatch.setenv("LEHMUS_MODEL_ANALYZER", "test-analyzer-model")
    monkeypatch.setenv("LEHMUS_MODEL_WRITER", "test-writer-model")
    monkeypatch.setenv("LEHMUS_MODEL_CHECKER", "test-checker-model")

    pipeline = build_root_pipeline(max_iterations=4)
    assert pipeline.name == "RootPipeline"
    assert [agent.name for agent in pipeline.sub_agents] == [
        "RepoMapper",
        "CodeAnalyzer",
        "ReviewLoop",
    ]
    review_loop = pipeline.sub_agents[2]
    assert review_loop.max_iterations == 4
    assert [agent.name for agent in review_loop.sub_agents] == [
        "DocWriter",
        "FactChecker",
    ]


# ---------------------------------------------------------------------------
# 7. Security sandboxing, deterministic audit gate, & edge-case regressions
# ---------------------------------------------------------------------------


def _make_ctx(state: dict) -> SimpleNamespace:
    return SimpleNamespace(state=state, actions=SimpleNamespace(escalate=False))


def test_session_bound_repo_path_blocks_cross_directory_escape(
    sample_repo: Path, tmp_path: Path
) -> None:
    secret_dir = tmp_path / "secret_dir"
    secret_dir.mkdir()
    (secret_dir / "id_rsa").write_text("PRIVATE_KEY_DATA", encoding="utf-8")

    ctx = _make_ctx({"repo_path": str(sample_repo)})

    # Prompt-injected attempt to point repo_path at another host directory must fail
    for res in (
        list_repo_tree(str(secret_dir), tool_context=ctx),  # type: ignore[arg-type]
        read_file_snippet(str(secret_dir), "id_rsa", tool_context=ctx),  # type: ignore[arg-type]
        verify_path_exists(str(secret_dir), "id_rsa", tool_context=ctx),  # type: ignore[arg-type]
        search_symbol(str(secret_dir), "PRIVATE_KEY_DATA", tool_context=ctx),  # type: ignore[arg-type]
    ):
        assert res["status"] == "error"
        assert "Security violation" in res["message"]
        assert "PRIVATE_KEY_DATA" not in str(res)

    # Omitting repo_path in session mode uses authorized session repo_path
    ok_res = verify_path_exists("", "src/engine.py", tool_context=ctx)  # type: ignore[arg-type]
    assert ok_res["status"] == "ok"
    assert ok_res["exists"] is True


def test_save_markdown_and_exit_loop_enforce_output_lock_audit_gate_and_fence_stripping(
    sample_repo: Path, tmp_path: Path
) -> None:
    authorized_out = tmp_path / "out" / "ONBOARDING.md"
    evil_out = tmp_path / "evil" / "bashrc"
    draft_v1 = "```markdown\n# Guide\n\nSee `src/missing.py` and `fake_fn`.\n```\n"

    ctx = _make_ctx(
        {
            "repo_path": str(sample_repo),
            "output_path": str(authorized_out),
            "onboarding_draft": draft_v1,
        }
    )

    # 1. Arbitrary output_path override is blocked
    hijack = save_markdown(str(evil_out), "pwned", tool_context=ctx)  # type: ignore[arg-type]
    assert hijack["status"] == "error"
    assert "Security violation" in hijack["message"]
    assert not evil_out.exists()

    # 2. Cannot save or exit loop before running verification tools
    premature_save = save_markdown(str(authorized_out), tool_context=ctx)  # type: ignore[arg-type]
    assert premature_save["status"] == "error"
    assert "verification required" in premature_save["message"].lower()

    premature_exit = exit_loop(ctx, "rubber stamp")  # type: ignore[arg-type]
    assert premature_exit["status"] == "error"
    assert ctx.actions.escalate is False

    # 3. Failed verification blocks save_markdown and exit_loop deterministically
    verify_path_exists("", "src/missing.py", tool_context=ctx)  # type: ignore[arg-type]
    search_symbol("", "fake_fn", tool_context=ctx)  # type: ignore[arg-type]

    blocked_save = save_markdown(str(authorized_out), tool_context=ctx)  # type: ignore[arg-type]
    assert blocked_save["status"] == "error"
    assert "blocked approval" in blocked_save["message"]
    assert not authorized_out.exists()

    # 4. Next iteration updates onboarding_draft -> resets ledger, passes checks, strips outer fence
    ctx.state["onboarding_draft"] = (
        "```markdown\n# Sample Project\n\n```python\nx = 1\n```\n\nUses `src/engine.py`.\n```\n"
    )
    assert verify_path_exists("", "src/engine.py", tool_context=ctx)["exists"] is True  # type: ignore[arg-type]
    assert search_symbol("", "DataProcessor.transform_payload", tool_context=ctx)["found"] is True  # type: ignore[arg-type]

    # exit_loop still blocked until save_markdown runs on the current draft
    exit_before_save = exit_loop(ctx, "almost")  # type: ignore[arg-type]
    assert exit_before_save["status"] == "error"
    assert ctx.actions.escalate is False

    # Authoritative state draft is written even if LLM passes mutated content argument
    saved = save_markdown(str(authorized_out), "MUTATED_BY_LLM", tool_context=ctx)  # type: ignore[arg-type]
    assert saved["status"] == "ok"
    written = authorized_out.read_text(encoding="utf-8")
    assert written.startswith("# Sample Project\n")
    assert "```python\nx = 1\n```" in written
    assert "MUTATED_BY_LLM" not in written

    approved = exit_loop(ctx, "Verified all paths and symbols.")  # type: ignore[arg-type]
    assert approved["status"] == "approved"
    assert ctx.actions.escalate is True


def test_search_symbol_supports_qualified_names_and_ignores_prose_comments_and_docstrings(
    sample_repo: Path,
) -> None:
    (sample_repo / "README.md").write_text(
        "# Docs\nMentions `prose_only_identifier`.\n", encoding="utf-8"
    )
    (sample_repo / "ONBOARDING.md").write_text(
        "Old run mentioning `stale_onboarding_symbol`.\n", encoding="utf-8"
    )
    (sample_repo / "src" / "commented.py").write_text(
        '"""Docstring mentioning docstring_only_symbol."""\n'
        "# Comment mentioning comment_only_symbol\n"
        "REAL_CONST = 99\n",
        encoding="utf-8",
    )

    # Qualified class.method and module.function must resolve
    cls_method = search_symbol(str(sample_repo), "DataProcessor.transform_payload")
    assert cls_method["found"] is True
    assert cls_method["matches"][0]["file"] == "src/engine.py"

    mod_func = search_symbol(str(sample_repo), "engine.calculate_checksum")
    assert mod_func["found"] is True
    assert mod_func["matches"][0]["file"] == "src/engine.py"

    # Prose, stale ONBOARDING.md, comments, and docstrings must NOT falsely verify
    for ghost in (
        "prose_only_identifier",
        "stale_onboarding_symbol",
        "docstring_only_symbol",
        "comment_only_symbol",
    ):
        res = search_symbol(str(sample_repo), ghost)
        assert res["found"] is False, f"Expected {ghost} not to match as code symbol"

    assert search_symbol(str(sample_repo), "REAL_CONST")["found"] is True


def test_search_symbol_uses_source_index_cache_and_invalidates_on_edit(
    sample_repo: Path,
) -> None:
    from tools import _index_source_file

    _index_source_file.cache_clear()
    assert search_symbol(str(sample_repo), "calculate_checksum")["found"] is True
    misses_after_first = _index_source_file.cache_info().misses
    assert misses_after_first >= 1

    # Second search hits cached file parse with zero additional misses
    assert search_symbol(str(sample_repo), "DataProcessor")["found"] is True
    info = _index_source_file.cache_info()
    assert info.misses == misses_after_first
    assert info.hits >= 1

    # Modifying the file updates size/mtime and invalidates the cached entry automatically
    engine_file = sample_repo / "src" / "engine.py"
    engine_file.write_text(
        engine_file.read_text(encoding="utf-8") + "\ndef newly_added_symbol() -> int:\n    return 7\n",
        encoding="utf-8",
    )
    assert search_symbol(str(sample_repo), "newly_added_symbol")["found"] is True


def test_same_name_package_prefix_and_canonical_repo_name_override(tmp_path: Path) -> None:
    repo = tmp_path / "fastapi"
    repo.mkdir()
    (repo / "fastapi").mkdir()
    (repo / "fastapi" / "app.py").write_text("app = 1\n", encoding="utf-8")
    (repo / "README.md").write_text("# FastAPI\n", encoding="utf-8")

    # Root-level file prefixed with repo name resolves even when subpackage shares repo name
    root_readme = verify_path_exists(str(repo), "fastapi/README.md")
    assert root_readme["status"] == "ok"
    assert root_readme["exists"] is True
    assert root_readme["path"] == "README.md"

    # Subpackage file still resolves directly
    pkg_app = verify_path_exists(str(repo), "fastapi/app.py")
    assert pkg_app["exists"] is True
    assert pkg_app["path"] == "fastapi/app.py"

    # Temporary clone folder displays canonical repo_name in tree
    tmp_clone = tmp_path / "repo_onboarder_9x8y7z"
    tmp_clone.mkdir()
    (tmp_clone / "README.md").write_text("# Cloned\n", encoding="utf-8")
    ctx = _make_ctx({"repo_path": str(tmp_clone), "repo_name": "my-awesome-repo"})

    tree_res = list_repo_tree("", tool_context=ctx)  # type: ignore[arg-type]
    assert tree_res["status"] == "ok"
    assert tree_res["tree"].splitlines()[0] == "my-awesome-repo/"
    assert "repo_onboarder_" not in tree_res["tree"]


def test_symlinks_outside_root_or_cyclic_are_safely_excluded(sample_repo: Path) -> None:
    (sample_repo / "ext_etc").symlink_to("/etc")
    (sample_repo / "self_loop").symlink_to(sample_repo / "self_loop")

    tree = list_repo_tree(str(sample_repo))
    assert tree["status"] == "ok"
    assert "ext_etc" not in tree["tree"]
    assert "self_loop" not in tree["tree"]

    verify_ext = verify_path_exists(str(sample_repo), "ext_etc")
    assert verify_ext["status"] == "error"
    assert verify_ext["exists"] is False

    verify_loop = verify_path_exists(str(sample_repo), "self_loop")
    assert verify_loop["status"] == "error"
    assert verify_loop["exists"] is False


def test_read_file_snippet_bounds_binaries_long_lines_and_empty_files(sample_repo: Path) -> None:
    # Binary rejection
    bin_res = read_file_snippet(str(sample_repo), "src/blob.bin")
    assert bin_res["status"] == "error"
    assert "binary" in bin_res["message"].lower()

    # Long single-line minified file truncation
    (sample_repo / "minified.js").write_text("var a=" + ("x" * 5000) + ";\n", encoding="utf-8")
    long_res = read_file_snippet(str(sample_repo), "minified.js")
    assert long_res["status"] == "ok"
    assert long_res["truncated"] is True
    assert "[line truncated]" in long_res["content"]
    assert len(long_res["content"]) < 1500

    # Empty file and out-of-range start_line metadata
    (sample_repo / "empty.py").write_text("", encoding="utf-8")
    empty_res = read_file_snippet(str(sample_repo), "empty.py")
    assert empty_res["start_line"] == 0
    assert empty_res["end_line"] == 0
    assert empty_res["total_lines"] == 0

    oob_res = read_file_snippet(str(sample_repo), "README.md", start_line=50, max_lines=10)
    assert oob_res["end_line"] == 1
    assert oob_res["content"] == ""


def test_config_dynamic_env_url_validation_and_model_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Clearing env var alone fails validation (no stale import-time resurrection)
    monkeypatch.setenv("LEHMUS_API_KEY", "")
    with pytest.raises(ValueError, match="LEHMUS_API_KEY"):
        config.validate_config()

    monkeypatch.setenv("LEHMUS_API_KEY", "valid-key")
    monkeypatch.setenv("LEHMUS_API_BASE", "[Lehmus](https://api.lehmus-ai.oulu.fi/v1/responses)")
    key, base = config.validate_config()
    assert key == "valid-key"
    assert base == "https://api.lehmus-ai.oulu.fi/v1"

    monkeypatch.setenv("LEHMUS_API_BASE", "not-a-valid-url")
    with pytest.raises(ValueError, match="LEHMUS_API_BASE"):
        config.validate_config()

    monkeypatch.setenv("LEHMUS_API_BASE", "https://api.lehmus-ai.oulu.fi/v1")
    monkeypatch.setenv("LEHMUS_MODEL_MAPPER", "custom-mapper-v1")
    monkeypatch.setenv("LEHMUS_MODEL_ANALYZER", "custom-analyzer-v1")
    monkeypatch.setenv("LEHMUS_MODEL_WRITER", "custom-writer-model-v2")
    monkeypatch.setenv("LEHMUS_MODEL_CHECKER", "custom-checker-v1")

    pipeline = build_root_pipeline(max_iterations=2)
    writer_agent = pipeline.sub_agents[2].sub_agents[0]
    assert writer_agent.model.model == "openai/custom-writer-model-v2"

    # Placeholder or missing model ID must raise ValueError
    monkeypatch.setenv("LEHMUS_MODEL_CHECKER", "your_checker_model_id_here")
    with pytest.raises(ValueError, match="LEHMUS_MODEL_CHECKER"):
        config.validate_config(require_models=True)


# ---------------------------------------------------------------------------
# 8. Symbol search ranking, lockfile exclusion, and string-literal regressions
# ---------------------------------------------------------------------------


def test_search_symbol_skips_lockfiles_and_ranks_definition_first(tmp_path: Path) -> None:
    """Regression for Textualize/rich-cli: poetry.lock '\"main\"' entries crowded out def main."""
    repo = tmp_path / "rich-cli"
    (repo / "src" / "rich_cli").mkdir(parents=True)
    (repo / "tests").mkdir()

    # Root-level lockfile with many quoted "main" occurrences (scanned first by os.walk)
    lock_lines = [f'[[package]]\nname = "pkg{i}"\ngroups = ["main"]\ncategory = "main"\n' for i in range(30)]
    (repo / "poetry.lock").write_text("\n".join(lock_lines), encoding="utf-8")
    (repo / "pyproject.toml").write_text(
        '[tool.poetry.scripts]\nrich = "rich_cli.__main__:main"\n', encoding="utf-8"
    )
    (repo / "package.json").write_text('{"main": "index.js"}\n', encoding="utf-8")

    # Alphabetically earlier test file with many references to main
    (repo / "tests" / "test_cli.py").write_text(
        "from rich_cli.__main__ import main\n\n"
        + "\n".join(f"def test_{i}():\n    main()\n" for i in range(15)),
        encoding="utf-8",
    )

    (repo / "src" / "rich_cli" / "__main__.py").write_text(
        "import click\n\n"
        "@click.command()\n"
        "def main(resource: str) -> None:\n"
        "    print(resource)\n\n"
        'if __name__ == \"__main__\":\n'
        "    main()\n",
        encoding="utf-8",
    )

    result = search_symbol(str(repo), "main")
    assert result["status"] == "ok"
    assert result["found"] is True

    files = {m["file"] for m in result["matches"]}
    assert "poetry.lock" not in files
    assert "pyproject.toml" not in files
    assert "package.json" not in files

    first = result["matches"][0]
    assert first["file"] == "src/rich_cli/__main__.py"
    assert first["line"] == 4
    assert "def main" in first["snippet"]


def test_search_symbol_does_not_verify_symbols_only_in_lockfiles_or_config(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    (repo / "app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "poetry.lock").write_text('name = "requests_toolbelt"\n', encoding="utf-8")
    (repo / "config.yaml").write_text("handler: yaml_only_handler\n", encoding="utf-8")

    assert search_symbol(str(repo), "requests_toolbelt")["found"] is False
    assert search_symbol(str(repo), "yaml_only_handler")["found"] is False
    assert search_symbol(str(repo), "VALUE")["found"] is True


def test_search_symbol_ignores_string_literals_in_non_python_code(tmp_path: Path) -> None:
    repo = tmp_path / "jsproj"
    repo.mkdir()
    (repo / "index.js").write_text(
        'console.log("ghost_string_symbol");\n'
        "const msg = 'another_ghost';  // trailing_comment_ghost\n"
        "function realHandler() { return 1; }\n",
        encoding="utf-8",
    )

    for ghost in ("ghost_string_symbol", "another_ghost", "trailing_comment_ghost"):
        assert search_symbol(str(repo), ghost)["found"] is False, ghost

    real = search_symbol(str(repo), "realHandler")
    assert real["found"] is True
    assert real["matches"][0]["line"] == 3


def test_search_symbol_prefers_source_definition_over_test_definition(tmp_path: Path) -> None:
    repo = tmp_path / "proj"
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_a.py").write_text("def helper():\n    return 0\n", encoding="utf-8")
    (repo / "zz_module.py").write_text("def helper():\n    return 1\n", encoding="utf-8")

    result = search_symbol(str(repo), "helper")
    assert result["matches"][0]["file"] == "zz_module.py"
