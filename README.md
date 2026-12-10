# Strategic Workspace Intelligence (SWI) — v1.0

Local-first, language-independent, evidence-backed workspace intelligence platform combining deterministic multi-language analysis, cross-folder architecture & lifecycle reconstruction, safe workspace organization, version-aware snapshot management, and optional Gemini explanations.

---

## Core Capabilities

- **Multi-Language Deterministic Extraction**:
  - **Python** (`ast`): modules, classes, functions, imports, decorators, Flask/FastAPI routes, SQLAlchemy/SQLModel entities, raw SQLite/DB table usage, entry points (`__main__`, `module_init`), external HTTP clients, and tests.
  - **JS / JSX / TS / TSX / Java / C / C++** (`tree-sitter`): symbols, modules, React components/hooks, Express/Spring routes, HTTP calls, and standalone C/Java entry points (`main`, `wmain`, `WinMain`, Java `public static void main`).
  - **Documents, SQL & Configs**: HTML (`BeautifulSoup` + embedded `<script>` JS extraction + forms/event handlers), CSS, Markdown, Plain Text, PDF (`pypdf`), DOCX (`python-docx`), SQL DDL/DML, JSON, TOML, YAML, XML, Dockerfiles, and `requirements.txt`.
- **Cross-File Dependency Linker & Knowledge Graph**:
  - Resolves Python imports (including PEP 420 namespace packages), relative JS/TS imports, asset/document references, frontend-to-backend HTTP/form calls, response payload consumption, database interactions, external HTTP calls, and test coverage into an embedded SQLite + `networkx` graph (`swi.db` in WAL mode) with FTS5 + 256-dim local vector hybrid retrieval.
- **Strategist Deterministic Inspect Mode & Explain Mode**:
  - Dedicated deterministic investigation intents (`project_lifecycle`, `frontend_backend`, `api_to_db`, `tests`, `doc_consistency`, `organization`, `architecture`, `general`) strictly distinguishing **Verified**, **Inferred**, and **Unknown** claims with exact file paths and line ranges.
  - **Optional Gemini Explain Mode**: Explicit user-triggered `Simple` and `Technical` explanations with citation preservation, follow-up questions, `gemini-3.5-flash-lite` default (`gemini-3.8-flash` configurable), and strict isolation from deterministic snapshots.
- **Workspace Organization Intelligence (Phases 1 & 2)**:
  - Strictly read-only structural/logical analysis: feature-level cross-layer grouping, framework convention profiles (Flask, FastAPI, Django, React, Vite, Next.js, Express, Docker, Pytest/Jest), mixed-responsibility detection, unused-symbol analysis, architectural boundary checks, compiled artifact pairing (`inferred`), and multi-project root detection.
  - Safe execution subsystem (only on explicit approval): hash/collision preflight validation, custom destination AST/import reference recomputation, sequential recovery journal, SHA-256 backups, post-move import/reference/pytest verification, and full rollback.
- **Universal Version-Aware Re-Indexing**:
  - Tracks path-independent versions across schema, scanner, per-language extractors, transitive sub-extractors (e.g., JS/TS -> HTML), linker, framework detector, and organization analyzer.
  - Selectively re-extracts stale languages or conservatively upgrades legacy unversioned snapshots inside validated candidate snapshots while preserving historical snapshots cleanly.

---

## Quick Start

```powershell
# 1. Create virtual environment and install SWI with dev/test extras
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]

# 2. (Optional) Configure external provider credentials
copy .env.example .env

# 3. Start the web UI and FastAPI server (default http://127.0.0.1:8420)
python -m swi.cli serve
```

### CLI Commands

```powershell
# Analyze or incrementally re-index a local directory
python -m swi.cli analyze /path/to/project
python -m swi.cli analyze /path/to/project --force

# Inspect or safely upgrade legacy/stale persisted snapshots across workspaces
python -m swi.cli upgrade --check
python -m swi.cli upgrade --path /path/to/project

# Ask The Strategist deterministically (or with configured LLM provider)
python -m swi.cli ask /path/to/project "Explain how this entire project works from startup to final result."
```

---

## Primary & Optional LLM Providers

SWI's scanner, extractors, linker, Strategist Inspect Mode, and Organization analyzer operate fully locally without external API credentials.

- **Google Gemini (Primary Optional Reasoning / Explain Mode)**:
  - `qa_synthesis` / `semantic_enrichment` default to `gemini-3.8-flash`; `explain_report` defaults to `gemini-3.5-flash-lite`.
  - Set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) via environment variables, `.env` / `~/.swi/.env`, or runtime **Providers & Privacy** settings (never persisted to SQLite).
  - Gemini failures surface explicitly without silent fallback to another model.
- **Alternative Providers & Embeddings**:
  - Selectable `ollama` (local `http://127.0.0.1:11434`), `openai`, `anthropic`, and `openai_compatible` endpoints.
  - Embeddings default to local 256-dim deterministic vector hashing (`none`) and can be switched independently to `gemini` or `ollama`.

---

## Architecture, Integration & Limitations

- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for SQLite schema, snapshot lifecycle, version-aware invalidation, Organization Intelligence safety boundaries, and known limitations.
- See [docs/UI_DESIGN_SYSTEM.md](docs/UI_DESIGN_SYSTEM.md) for the modular static frontend (`swi/web/`) and Conscious integration handoff design.

## Tests

```powershell
pytest -v
```
