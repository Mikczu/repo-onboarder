# Repo Onboarder

**Repo Onboarder** is an agentic Python CLI tool built with **Google Agent Development Kit (Google ADK)** and **LiteLLM** (targeting the University of Oulu's OpenAI-compatible **Lehmus AI** endpoint).

It analyzes either a **local code repository** or a **public GitHub repository URL** and produces a practical `ONBOARDING.md` developer guide. Every repository file path and code symbol mentioned in the generated guide is deterministically verified against the filesystem and source code before the document is approved and saved.

---

## Multi-Agent Architecture

Repo Onboarder implements a **Sequential Pipeline + Evaluator-Optimizer Loop** orchestration pattern (`SequentialAgent` + `LoopAgent` + four specialized `LlmAgent`s):

```text
RootPipeline (SequentialAgent)
├── 1. RepoMapper (LlmAgent)        ──► state["repo_map"]
│      Tools: list_repo_tree, read_file_snippet
│      Model: configured via LEHMUS_MODEL_MAPPER
│
├── 2. CodeAnalyzer (LlmAgent)      ──► state["code_analysis"]
│      Tools: read_file_snippet
│      Model: configured via LEHMUS_MODEL_ANALYZER
│
└── 3. ReviewLoop (LoopAgent, max_iterations=3)
       ├── DocWriter (LlmAgent)     ──► state["onboarding_draft"]
       │   Tools: none (pure synthesis & revision from state)
       │   Model: configured via LEHMUS_MODEL_WRITER
       │
       └── FactChecker (LlmAgent)   ──► state["fact_check_feedback"]
           Tools: verify_path_exists, search_symbol, save_markdown, exit_loop
           Model: configured via LEHMUS_MODEL_CHECKER
```

### How Verification Works
1. **`RepoMapper`** inspects the repository directory tree (`list_repo_tree`), reads project metadata files (`README.md`, `pyproject.toml`, `requirements.txt`, `package.json`), summarizes the stack, and selects 5–10 high-priority source files.
2. **`CodeAnalyzer`** reads those source files (`read_file_snippet`) and documents architecture, entry points, data flow, and observed classes/functions.
3. **`DocWriter`** drafts `ONBOARDING.md` with six required sections (*Project Overview*, *Tech Stack*, *Directory Structure*, *Architecture & Key Components*, *Setup & Running*, *Known Limitations / Notes*), incorporating `{fact_check_feedback?}` on subsequent loop iterations.
4. **`FactChecker`** extracts mentioned file paths and code symbols from `{onboarding_draft}` and checks them deterministically with `verify_path_exists` and `search_symbol`:
   - If **any** path or symbol does not exist, it withholds saving and returns an actionable error list for `DocWriter` to fix in the next iteration.
   - Once **all** checked paths and symbols exist, it writes the file to disk via `save_markdown` and terminates the loop via `exit_loop` (`tool_context.actions.escalate = True`).

---

## Project Structure

```text
repo-onboarder/
├── .env.example          # Environment variable template (never hardcode API keys)
├── .gitignore            # Excludes .env, __pycache__/, .venv/, *.pyc, ONBOARDING.md
├── requirements.txt      # Python dependencies
├── README.md             # Setup and usage instructions
├── config.py             # Lehmus AI configuration and model IDs
├── tools.py              # Deterministic filesystem & verification tool functions
├── agents.py             # 4 LlmAgents + ReviewLoop (LoopAgent) + RootPipeline (SequentialAgent)
├── main.py               # Async CLI entry point (local path or GitHub URL + ADK Runner)
└── tests/
    ├── test_main.py      # Offline unit tests for GitHub URL cloning & directory safety
    └── test_tools.py     # Offline unit tests for deterministic tools and pipeline wiring
```

---

## Setup

1. **Create and activate a virtual environment:**

   ```bash
   cd repo-onboarder
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Lehmus AI credentials:**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set your University of Oulu Lehmus AI API key and stage model IDs:

   ```env
   LEHMUS_API_KEY=your_api_key_here
   LEHMUS_API_BASE=https://api.lehmus-ai.oulu.fi/v1

   LEHMUS_MODEL_MAPPER=your_mapper_model_id_here
   LEHMUS_MODEL_ANALYZER=your_analyzer_model_id_here
   LEHMUS_MODEL_WRITER=your_writer_model_id_here
   LEHMUS_MODEL_CHECKER=your_checker_model_id_here
   ```

---

## Usage

Analyze a local directory or a public GitHub repository and generate a verified `ONBOARDING.md`:

```bash
# Local repository
python main.py /path/to/local/repo --output ONBOARDING.md

# Public GitHub repository (cloned temporarily, cleaned up automatically)
python main.py https://github.com/owner/repo --output ONBOARDING.md
```

### CLI Options

```bash
python main.py --help
```

- `repo_path` *(required)*: Path to a local repository directory **or** a public GitHub URL (`https://github.com/owner/repo` or `https://github.com/owner/repo.git`). Local directories are never modified or deleted; remote URLs are upgraded to HTTPS, shallow-cloned (`--depth 1`) into a temporary directory with symlinks and Git LFS smudge disabled, and cleaned up automatically.
- `--output PATH` *(optional, default: `ONBOARDING.md`)*: Output path for the verified Markdown guide (resolved relative to your current working directory).
- `--max-iterations N` *(optional, default: `3`)*: Maximum `DocWriter` ↔ `FactChecker` review iterations.
- `--save-unverified-draft` *(optional)*: Save `<output>.unverified.md` with a warning banner if the review loop exhausts `--max-iterations` without full verification.
- `--verbose`, `-v` *(optional)*: Show agent outputs, library logs, and full tracebacks on error.

Example saving into a custom path with up to 4 verification iterations:

```bash
python main.py . --output ./ONBOARDING.md --max-iterations 4
```

---

## Running Tests

Unit tests in `tests/` run completely offline without an API key or network access:

```bash
pytest -v
```
