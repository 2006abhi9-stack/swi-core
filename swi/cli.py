"""CLI entry point for launching SWI server or analyzing a workspace from terminal."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from swi.api.app import create_app
from swi.config import RuntimeKeyStore, SWISettings
from swi.knowledge.store import KnowledgeStore
from swi.providers.router import ProviderRouter
from swi.analysis.pipeline import WorkspacePipeline
from swi.strategist.engine import StrategistEngine


def main() -> None:
    parser = argparse.ArgumentParser(prog="swi", description="Strategic Workspace Intelligence (SWI)")
    sub = parser.add_subparsers(dest="command")

    serve_p = sub.add_parser("serve", help="Start the local SWI web server & UI")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8420)

    analyze_p = sub.add_parser("analyze", help="Analyze a local project directory")
    analyze_p.add_argument("path", help="Local workspace path")
    analyze_p.add_argument("--force", action="store_true")

    upgrade_p = sub.add_parser("upgrade", help="Inspect or upgrade legacy/stale persisted workspace snapshots")
    upgrade_p.add_argument("--path", default="", help="Optional single workspace path; omit to check/upgrade all registered workspaces")
    upgrade_p.add_argument("--check", action="store_true", help="Report staleness status without creating new snapshots")

    ask_p = sub.add_parser("ask", help="Ask The Strategist a question about an analyzed directory")
    ask_p.add_argument("path", help="Local workspace path")
    ask_p.add_argument("question", help="Question to investigate")

    args = parser.parse_args()
    settings = SWISettings()

    if args.command in (None, "serve"):
        host = getattr(args, "host", settings.host)
        port = getattr(args, "port", settings.port)
        app = create_app(settings)
        uvicorn.run(app, host=host, port=port, log_level="info")
    elif args.command == "analyze":
        store = KnowledgeStore(settings.resolved_db_path())
        ws = store.register_workspace(Path(args.path))
        router = ProviderRouter(settings.providers, settings.privacy, RuntimeKeyStore(), store)
        pipeline = WorkspacePipeline(settings, store, router)
        res = pipeline.analyze_workspace(ws["workspace_id"], force_full=args.force)
        print(json.dumps(res, indent=2))
    elif args.command == "upgrade":
        store = KnowledgeStore(settings.resolved_db_path())
        router = ProviderRouter(settings.providers, settings.privacy, RuntimeKeyStore(), store)
        pipeline = WorkspacePipeline(settings, store, router)
        target_wid = None
        if args.path:
            ws = store.register_workspace(Path(args.path))
            target_wid = ws["workspace_id"]
        if args.check:
            targets = [store.get_workspace(target_wid)] if target_wid else store.list_workspaces()
            status_list = [
                {
                    "workspace_id": w["workspace_id"],
                    "root_path": w["root_path"],
                    "staleness": pipeline.check_workspace_staleness(w["workspace_id"]),
                }
                for w in targets
                if w
            ]
            print(json.dumps({"workspaces": status_list}, indent=2))
        else:
            res = pipeline.upgrade_stale_workspaces(workspace_id=target_wid, run_semantic_enrichment=False)
            print(json.dumps(res, indent=2))
    elif args.command == "ask":
        store = KnowledgeStore(settings.resolved_db_path())
        ws = store.register_workspace(Path(args.path))
        router = ProviderRouter(settings.providers, settings.privacy, RuntimeKeyStore(), store)
        strategist = StrategistEngine(settings, store, router)
        ans = strategist.ask(ws["workspace_id"], args.question)
        print(ans.answer_markdown)


if __name__ == "__main__":
    main()
