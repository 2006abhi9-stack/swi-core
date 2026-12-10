# SWI v1.0 Architecture & Integration Overview

## 1. Local-First Single-Process Architecture
To provide **local-first workspace analysis** with zero required external infrastructure, SWI runs as a single Python 3.11+ FastAPI process (`swi/api/app.py`) backed by an embedded SQLite WAL knowledge store (`swi.db`) and a zero-build vanilla ES-module frontend (`swi/web/`).

## 2. Hybrid SQLite Knowledge Store (`swi/knowledge/`)
SWI unifies four persistence & retrieval layers in SQLite:
- **Relational**: `workspaces`, `snapshots` (including `analysis_versions_json`), `files` (including per-file `extractor_version`), `symbols`, `logical_modules`, `claims`, `analysis_jobs`, `llm_usage_logs`, `qa_history`, `qa_explanations`, `snapshot_diffs`, `organization_assessments`, `organization_plans`, and `organization_journals`.
- **Lexical Search**: SQLite FTS5 virtual tables (`symbols_fts`, `chunks_fts`) ranked with BM25.
- **Semantic Vector Search**: Pluggable `EmbeddingProvider` / `ProviderRouter.embed_texts` defaulting to deterministic 256-dim local subtoken/n-gram embeddings stored in `chunks.embedding_blob` and ranked via NumPy cosine similarity, with optional separate `gemini` or `ollama` embedding backends.
- **Graph Traversal**: Directed edges tagged cleanly by extraction stage vs. `_swi_stage="linker"` (`imports_file`, `references_file_resolved`, `calls_symbol`, `routes_to`, `mounts_router`, `frontend_calls_api_route`, `consumes_api_response`, `uses_model`, `interacts_with_table`, `accesses_sql_table_symbol`, `calls_external_api`, `foreign_key`, `tests`, `documents`), loaded into `networkx.MultiDiGraph` for path tracing and clustering.

## 3. Epistemic Classification & Investigation Modes
- Every stored claim, edge, finding, and report section maintains strict epistemic provenance:
  - `verified`: Established deterministically from AST, Tree-sitter, config, or SQL DDL parsing and verified symbol/import/route resolution.
  - `inferred`: Heuristic cross-file links (API endpoint matching, doc-to-code mentions, sibling binary-source basename matching) or optional LLM synthesis.
  - `unknown`: Unresolved dynamic paths, unsupported binaries, skipped files, or unconfigured LLM synthesis.
  - `outdated`: Previously valid conclusions or legacy snapshots whose upstream files, dependencies, or analyzer versions changed.
- **Strategist Investigation Intents** (`swi/strategist/`): `project_lifecycle`, `frontend_backend`, `api_to_db`, `tests`, `doc_consistency`, `organization`, `architecture`, and `general`.
- **Optional Gemini Explain Mode** (`swi/strategist/explainer.py`): Generates `Simple` or `Technical` explanations and follow-up clarifications strictly grounded in existing investigation evidence and citations without mutating deterministic graphs or snapshots.

## 4. Extensible Multi-Language Extraction (`swi/extractors/`)
All parsers implement `BaseExtractor.extract(ScannedFile) -> ExtractionResult` and declare explicit parser versions and transitive sub-extractor dependencies:
- **Python**: Python `ast` with regex syntax-error fallback (`python_extractor.py`).
- **JS / JSX / TS / TSX / Java / C / C++**: Offline compiled `tree-sitter` grammars with independent per-language version tracking (`treesitter_code.py`).
- **HTML / CSS / SQL / Documents / Configs**: `HtmlExtractor` (declaring transitive JS/TS fragment dependency), `CssExtractor`, `SqlExtractor`, `MarkdownExtractor`, `PlainTextExtractor`, `PdfExtractor`, `DocxExtractor`, and `ConfigExtractor`.

## 5. Universal Version-Aware Snapshots & Safe Invalidation (`swi/analysis/versioning.py`)
SWI separates content changes from analyzer capability changes:
1. Every published snapshot stores path-independent `analysis_versions` (`analysis_schema_version`, `scanner_version`, `linker_version`, `framework_detector_version`, `organization_analyzer_version`, per-language `extractors`, and SHA-256 `fingerprint`) alongside per-file `extractor_version`.
2. Re-analysis inspects `WorkspaceScanner.compute_diff` **and** `plan_snapshot_invalidation()`:
   - Matching versions & hashes reuse cached per-file extractions (`changed: False`).
   - Updated extractor versions selectively re-extract only affected languages (+ transitive consumers like HTML for JS/TS) and rebuild downstream links/modules/claims.
   - Updated linker, framework, or structural versions reuse cached extractions while rebuilding downstream outputs.
   - Legacy unversioned snapshots or schema/scanner changes trigger conservative full re-indexing.
3. All re-indexing executes in a `'candidate'` snapshot, runs referential integrity checks, marks failed candidates `'failed'` while keeping `active_snapshot_id` intact, and atomically publishes without deleting historical snapshots.
4. Universal recovery endpoints (`POST /api/workspaces/upgrade-stale`, `POST /api/workspaces/{workspace_id}/rebuild`, CLI `swi upgrade`) upgrade legacy persisted workspaces uniformly.

## 6. Workspace Organization Intelligence (`swi/organization/`)
- **Read-Only Analysis (`analyzer.py`, `intelligence.py`, `frameworks.py`)**: Never modifies workspace paths; reconstructs cross-layer feature groups, technical responsibility groups, framework convention protections, mixed responsibilities, unused symbols, architectural boundary checks, duplicate SHA-256 clusters, compiled artifacts, standalone C/Java entry points, and inspectable move proposals.
- **Approval-Gated Execution (`planner.py`)**: Enforces explicit `approved=True`, validates SHA-256 hashes, collisions, and permissions in preflight, applies sequentially journaled moves + custom-destination AST/reference updates (`non_atomic_notice` surfaced honestly), verifies post-move imports/hashes/tests, and supports full rollback from saved backups.

## 7. Known Limitations
- **Cross-file dynamic constructs**: Dynamically built URLs, reflection, dependency-injection containers, and runtime `importlib`/eval paths cannot be statically resolved with certainty and remain surfaced as heuristic/unknown rather than guessed.
- **Filesystem non-atomicity & build provenance**: Multi-file move plans execute sequentially under SHA-256 backup + recovery journal guarantees (host OS filesystems do not provide multi-file kernel transactions). Compiled artifact associations (`Main.c <-> Main.exe`) are `inferred` basename/directory matches unless verified by build manifests.
- **Runtime API keys & optional binaries**: UI-entered runtime API keys are held in memory (`RuntimeKeyStore`) and cleared on process restart unless configured via environment variables / `.env`. Image-only scanned PDFs emit extraction warnings without OCR.
- **UI verification scope**: Automated DOM tests validate rendering under a Node ES-module DOM test harness and API integration tests rather than a bundled Chromium browser inside pytest.
