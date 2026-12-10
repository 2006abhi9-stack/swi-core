"""Extensible framework convention profiles for Workspace Organization Intelligence.

Framework profiles only activate when upstream dependency or AST import evidence
detects that framework. Profiles never assume a framework from a bare filename alone
and never mutate workspace files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Callable

from swi.models import EvidenceRef
from swi.organization.models import FrameworkInsight, StructuralFinding


@dataclass
class FrameworkEvaluationResult:
    """Aggregated conventions, layer hints, and protected patterns across active frameworks."""

    insights: list[FrameworkInsight] = field(default_factory=list)
    preserved_files: dict[str, str] = field(default_factory=dict)
    preserved_dirs: dict[str, str] = field(default_factory=dict)
    role_hints: dict[str, str] = field(default_factory=dict)
    layer_hints: dict[str, tuple[str, str, float, str]] = field(default_factory=dict)
    registered_symbols: set[tuple[str, str]] = field(default_factory=set)
    registered_decorator_tokens: set[str] = field(
        default_factory=lambda: {
            "route",
            "api_route",
            "get",
            "post",
            "put",
            "delete",
            "patch",
            "options",
            "head",
            "on_event",
            "asynccontextmanager",
            "before_request",
            "after_request",
            "before_first_request",
            "errorhandler",
            "fixture",
            "mark.",
            "receiver",
            "admin.register",
            "shared_task",
            "task",
            "command",
            "callback",
            "validator",
            "field_validator",
            "model_validator",
            "root_validator",
            "property",
            "staticmethod",
            "classmethod",
            "abstractmethod",
        }
    )
    server_rendered_edges_allowed: set[tuple[str, str]] = field(default_factory=set)
    convention_findings: list[StructuralFinding] = field(default_factory=list)


@dataclass(frozen=True)
class FrameworkProfile:
    """Pluggable framework convention rule profile."""

    name: str
    framework_keys: tuple[str, ...]
    category: str
    evaluate: Callable[[dict[str, Any], FrameworkEvaluationResult], FrameworkInsight | None]


_PROFILE_REGISTRY: list[FrameworkProfile] = []


def register_framework_profile(profile: FrameworkProfile) -> FrameworkProfile:
    """Register an extensible framework convention profile without editing core analyzer code."""
    _PROFILE_REGISTRY.append(profile)
    return profile


def _dir_of(rel_path: str) -> str:
    p = PurePosixPath(rel_path).parent.as_posix()
    return "." if p in ("", ".") else p


def _first_ev(fp: str, syms_by_file: dict[str, list[dict[str, Any]]], snippet: str) -> EvidenceRef:
    fsyms = syms_by_file.get(fp, [])
    if fsyms:
        s0 = fsyms[0]
        return EvidenceRef(
            file_path=fp,
            line_start=int(s0.get("line_start") or 1),
            line_end=int(s0.get("line_end") or s0.get("line_start") or 1),
            symbol_name=s0.get("name"),
            snippet=snippet,
        )
    return EvidenceRef(file_path=fp, line_start=1, line_end=1, snippet=snippet)


def _match_segments(rel_path: str, tokens: tuple[str, ...]) -> bool:
    parts = [p.lower() for p in PurePosixPath(rel_path).parts[:-1]]
    return any(tok in parts for tok in tokens)


def _eval_flask(ctx: dict[str, Any], res: FrameworkEvaluationResult) -> FrameworkInsight | None:
    fw = ctx["active_frameworks"].get("flask")
    if not fw:
        return None
    files = ctx["files"]
    syms_by_file = ctx["syms_by_file"]
    matched: dict[str, list[str]] = {"entrypoints": [], "templates": [], "static": [], "routes": []}
    conventions: list[str] = []

    for f in files:
        fp = f["rel_path"]
        low = fp.lower()
        meta = f.get("metadata") or {}
        fsyms = syms_by_file.get(fp, [])
        parts_lower = [p.lower() for p in PurePosixPath(fp).parts[:-1]]

        if meta.get("app_instances") and any(a.get("framework") == "flask" for a in meta.get("app_instances", [])):
            matched["entrypoints"].append(fp)
            res.layer_hints[fp] = ("api", "framework_profile", 0.94, "Flask application factory / route entrypoint")
        if any(s.get("kind") == "api_route" for s in fsyms) and f["language"] == "python":
            matched["routes"].append(fp)
            res.layer_hints.setdefault(fp, ("api", "framework_profile", 0.92, "Flask route/blueprint definitions"))
        if "templates" in parts_lower and (f["language"] == "html" or fp.endswith((".html", ".jinja", ".jinja2"))):
            matched["templates"].append(fp)
            d = _dir_of(fp)
            res.preserved_dirs[d] = "Flask Jinja template convention (`templates/`)"
            res.preserved_files[fp] = "Flask template inside `templates/` convention"
            res.role_hints[fp] = "frontend"
            res.layer_hints[fp] = ("presentation", "framework_profile", 0.92, "Flask HTML template convention")
        if "static" in parts_lower:
            matched["static"].append(fp)
            d = _dir_of(fp)
            res.preserved_dirs[d] = "Flask static web assets convention (`static/`)"
            res.preserved_files[fp] = "Flask static asset/script inside `static/`"
            res.layer_hints.setdefault(fp, ("presentation", "framework_profile", 0.9, "Flask static client files"))

    # Allow backend Flask routes/controllers referencing Flask templates inside `templates/`
    for ref in ctx["file_refs_out_items"]:
        src = ref.get("source") or ((ref.get("edge") or {}).get("evidence") or {}).get("file_path", "")
        tgt = ref.get("target", "")
        if src in matched["routes"] and tgt in matched["templates"]:
            res.server_rendered_edges_allowed.add((src, tgt))

    if matched["entrypoints"] or matched["routes"]:
        conventions.append(f"Flask entrypoints/blueprints ({len(matched['entrypoints'])} app, {len(matched['routes'])} route module(s))")
    if matched["templates"]:
        conventions.append(f"Flask `templates/` HTML convention ({len(matched['templates'])} file(s) preserved)")
    if matched["static"]:
        conventions.append(f"Flask `static/` client bundle/asset convention ({len(matched['static'])} file(s) preserved)")

    return FrameworkInsight(
        framework_id="fw_flask",
        name=fw["name"],
        category=fw.get("category", "Backend"),
        confidence=float(fw.get("confidence", 0.95)),
        evidence=[EvidenceRef(**ev) for ev in (fw.get("evidence") or [])[:6]],
        conventions_recognized=conventions or ["Flask Python web application"],
        convention_matched_files={k: v for k, v in matched.items() if v},
        usage_notes=fw.get("usage_notes", ""),
    )


def _eval_fastapi(ctx: dict[str, Any], res: FrameworkEvaluationResult) -> FrameworkInsight | None:
    fw = ctx["active_frameworks"].get("fastapi")
    if not fw:
        return None
    files = ctx["files"]
    syms_by_file = ctx["syms_by_file"]
    matched: dict[str, list[str]] = {"routers": [], "schemas": [], "services": [], "dependencies": [], "entrypoints": []}
    conventions: list[str] = []

    for f in files:
        if f["language"] != "python":
            continue
        fp = f["rel_path"]
        meta = f.get("metadata") or {}
        fsyms = syms_by_file.get(fp, [])
        stem = PurePosixPath(fp).stem.lower()

        if any(a.get("framework") == "fastapi" for a in meta.get("app_instances", [])):
            matched["entrypoints"].append(fp)
            res.layer_hints[fp] = ("api", "framework_profile", 0.95, "FastAPI application entry module")
        if meta.get("router_prefixes") or _match_segments(fp, ("routers", "routes", "api", "endpoints")) or any(
            s.get("kind") == "api_route" for s in fsyms
        ):
            matched["routers"].append(fp)
            d = _dir_of(fp)
            if _match_segments(fp, ("routers", "routes", "endpoints")):
                res.preserved_dirs[d] = "FastAPI modular `routers/` directory convention"
            res.layer_hints.setdefault(fp, ("api", "framework_profile", 0.93, "FastAPI router / API endpoint layer"))
        if _match_segments(fp, ("schemas",)) or stem == "schemas" or any(
            "basemodel" in " ".join(s.get("metadata", {}).get("bases", [])).lower() for s in fsyms
        ):
            matched["schemas"].append(fp)
            if _match_segments(fp, ("schemas",)):
                res.preserved_dirs[_dir_of(fp)] = "FastAPI Pydantic `schemas/` directory convention"
            res.layer_hints.setdefault(fp, ("api", "framework_profile", 0.88, "FastAPI Pydantic schema contract"))
        if _match_segments(fp, ("services",)) or stem.endswith("_service") or stem == "services":
            matched["services"].append(fp)
            if _match_segments(fp, ("services",)):
                res.preserved_dirs[_dir_of(fp)] = "FastAPI domain `services/` directory convention"
            res.layer_hints.setdefault(fp, ("service_domain", "framework_profile", 0.9, "FastAPI business service layer"))
        if stem in ("dependencies", "deps") or _match_segments(fp, ("dependencies", "deps")):
            matched["dependencies"].append(fp)
            res.layer_hints.setdefault(fp, ("infrastructure", "framework_profile", 0.88, "FastAPI dependency-injection providers"))

    if matched["entrypoints"] or matched["routers"]:
        conventions.append(f"FastAPI routers & app instances ({len(matched['routers'])} router/endpoint module(s))")
    if matched["schemas"]:
        conventions.append(f"FastAPI Pydantic schemas ({len(matched['schemas'])} module(s))")
    if matched["services"]:
        conventions.append(f"FastAPI domain services ({len(matched['services'])} module(s))")
    if matched["dependencies"]:
        conventions.append(f"FastAPI dependency providers ({len(matched['dependencies'])} module(s))")

    return FrameworkInsight(
        framework_id="fw_fastapi",
        name=fw["name"],
        category=fw.get("category", "Backend"),
        confidence=float(fw.get("confidence", 0.95)),
        evidence=[EvidenceRef(**ev) for ev in (fw.get("evidence") or [])[:6]],
        conventions_recognized=conventions or ["FastAPI Python web API"],
        convention_matched_files={k: v for k, v in matched.items() if v},
        usage_notes=fw.get("usage_notes", ""),
    )


def _eval_django(ctx: dict[str, Any], res: FrameworkEvaluationResult) -> FrameworkInsight | None:
    fw = ctx["active_frameworks"].get("django")
    if not fw:
        return None
    files = ctx["files"]
    syms_by_file = ctx["syms_by_file"]
    matched: dict[str, list[str]] = {"apps": [], "models": [], "views": [], "urls": [], "admin": [], "migrations": [], "settings": []}
    app_dirs: set[str] = set()

    # Identify Django app directories from actual `models.py` / `views.py` / `urls.py` / `apps.py` + django imports
    by_dir_files: dict[str, set[str]] = {}
    for f in files:
        if f["language"] == "python":
            by_dir_files.setdefault(_dir_of(f["rel_path"]), set()).add(PurePosixPath(f["rel_path"]).name.lower())

    for d, fnames in by_dir_files.items():
        if d != "." and len(fnames & {"models.py", "views.py", "urls.py", "admin.py", "apps.py", "serializers.py"}) >= 2:
            app_dirs.add(d)
            res.preserved_dirs[d] = "Django application package (`models.py`/`views.py`/`urls.py`/`admin.py`)"

    for f in files:
        if f["language"] != "python":
            continue
        fp = f["rel_path"]
        d = _dir_of(fp)
        fname = PurePosixPath(fp).name.lower()
        parts_lower = [p.lower() for p in PurePosixPath(fp).parts[:-1]]
        fsyms = syms_by_file.get(fp, [])

        if d in app_dirs:
            matched["apps"].append(fp)
            res.preserved_files[fp] = f"Django app module inside `{d}/`"
        if "migrations" in parts_lower:
            matched["migrations"].append(fp)
            res.preserved_dirs[d] = "Django `migrations/` directory convention"
            res.preserved_files[fp] = "Django database migration file"
            res.role_hints[fp] = "database"
            res.layer_hints[fp] = ("persistence", "framework_profile", 0.94, "Django schema migration")
            res.registered_symbols.add((fp, "Migration"))
            for s in fsyms:
                res.registered_symbols.add((fp, s["name"]))
        elif fname == "models.py" or any("models.model" in " ".join(s.get("metadata", {}).get("bases", [])).lower() for s in fsyms):
            matched["models"].append(fp)
            res.role_hints[fp] = "database"
            res.layer_hints[fp] = ("persistence", "framework_profile", 0.95, "Django ORM models")
            for s in fsyms:
                if s.get("kind") == "class":
                    res.registered_symbols.add((fp, s["name"]))
        elif fname == "views.py" or fname == "viewsets.py":
            matched["views"].append(fp)
            res.layer_hints[fp] = ("api", "framework_profile", 0.93, "Django views / request handlers")
            for s in fsyms:
                if not s["name"].startswith("_"):
                    res.registered_symbols.add((fp, s["name"]))
        elif fname == "urls.py":
            matched["urls"].append(fp)
            res.preserved_files[fp] = "Django URL routing module (`urlpatterns`)"
            res.layer_hints[fp] = ("api", "framework_profile", 0.95, "Django URL dispatcher (`urls.py`)")
            res.registered_symbols.add((fp, "urlpatterns"))
            res.registered_symbols.add((fp, "app_name"))
        elif fname == "admin.py":
            matched["admin"].append(fp)
            res.layer_hints[fp] = ("api", "framework_profile", 0.9, "Django admin registration module")
        elif fname in ("settings.py", "wsgi.py", "asgi.py", "manage.py"):
            matched["settings"].append(fp)
            res.preserved_files[fp] = f"Django core project configuration/entrypoint (`{fname}`)"
            res.layer_hints[fp] = ("infrastructure", "framework_profile", 0.95, "Django project entrypoint / settings")
            if fname == "manage.py":
                res.registered_symbols.add((fp, "main"))

    # Also protect Django template dirs when inside Django project
    for f in files:
        if f["language"] == "html" and _match_segments(f["rel_path"], ("templates",)):
            res.preserved_dirs[_dir_of(f["rel_path"])] = "Django `templates/` convention"
            res.preserved_files[f["rel_path"]] = "Django template inside `templates/`"
            res.role_hints[f["rel_path"]] = "frontend"

    conventions = []
    if app_dirs:
        conventions.append(f"Django modular app layout preserved ({', '.join(sorted(app_dirs)[:4])})")
    if matched["urls"] or matched["views"]:
        conventions.append(f"Django `urls.py` -> `views.py` dispatch ({len(matched['urls'])} urlconf, {len(matched['views'])} view module(s))")
    if matched["migrations"]:
        conventions.append(f"Django `migrations/` schema history ({len(matched['migrations'])} file(s))")

    return FrameworkInsight(
        framework_id="fw_django",
        name=fw["name"],
        category=fw.get("category", "Backend / Full-Stack"),
        confidence=float(fw.get("confidence", 0.95)),
        evidence=[EvidenceRef(**ev) for ev in (fw.get("evidence") or [])[:6]],
        conventions_recognized=conventions or ["Django Python web framework"],
        convention_matched_files={k: v for k, v in matched.items() if v},
        usage_notes=fw.get("usage_notes", ""),
    )


def _eval_react(ctx: dict[str, Any], res: FrameworkEvaluationResult) -> FrameworkInsight | None:
    fw = ctx["active_frameworks"].get("react")
    if not fw:
        return None
    files = ctx["files"]
    syms_by_file = ctx["syms_by_file"]
    matched: dict[str, list[str]] = {"components": [], "hooks": [], "pages": []}

    for f in files:
        if f["language"] not in ("javascript", "typescript", "jsx", "tsx"):
            continue
        fp = f["rel_path"]
        fsyms = syms_by_file.get(fp, [])
        stem = PurePosixPath(fp).stem
        if any(s.get("kind") == "react_component" for s in fsyms) or _match_segments(fp, ("components",)):
            matched["components"].append(fp)
            res.layer_hints.setdefault(fp, ("presentation", "framework_profile", 0.94, "React UI components"))
            if _match_segments(fp, ("components",)):
                res.preserved_dirs[_dir_of(fp)] = "React `components/` directory convention"
        if stem.startswith("use") and len(stem) > 3 and stem[3].isupper() or _match_segments(fp, ("hooks",)):
            matched["hooks"].append(fp)
            res.role_hints[fp] = "frontend"
            res.layer_hints.setdefault(fp, ("presentation", "framework_profile", 0.92, "React custom hook module"))
            if _match_segments(fp, ("hooks",)):
                res.preserved_dirs[_dir_of(fp)] = "React `hooks/` directory convention"
        elif _match_segments(fp, ("pages", "views", "screens")):
            matched["pages"].append(fp)
            res.role_hints[fp] = "frontend"
            res.layer_hints.setdefault(fp, ("presentation", "framework_profile", 0.9, "React page/screen component"))

    conventions = []
    if matched["components"]:
        conventions.append(f"React UI components ({len(matched['components'])} module(s))")
    if matched["hooks"]:
        conventions.append(f"React custom hooks (`use*` / `hooks/` — {len(matched['hooks'])} module(s))")
    if matched["pages"]:
        conventions.append(f"React route/page views ({len(matched['pages'])} module(s))")

    return FrameworkInsight(
        framework_id="fw_react",
        name=fw["name"],
        category=fw.get("category", "Frontend"),
        confidence=float(fw.get("confidence", 0.95)),
        evidence=[EvidenceRef(**ev) for ev in (fw.get("evidence") or [])[:6]],
        conventions_recognized=conventions or ["React component-based UI"],
        convention_matched_files={k: v for k, v in matched.items() if v},
        usage_notes=fw.get("usage_notes", ""),
    )


def _eval_vite(ctx: dict[str, Any], res: FrameworkEvaluationResult) -> FrameworkInsight | None:
    fw = ctx["active_frameworks"].get("vite")
    if not fw:
        return None
    files = ctx["files"]
    matched: dict[str, list[str]] = {"config": [], "entries": [], "public": []}

    for f in files:
        fp = f["rel_path"]
        low = fp.lower()
        if PurePosixPath(low).name in ("vite.config.js", "vite.config.ts", "vite.config.mjs"):
            matched["config"].append(fp)
            res.preserved_files[fp] = "Vite bundler configuration"
            res.layer_hints[fp] = ("infrastructure", "framework_profile", 0.95, "Vite build configuration")
        elif low == "index.html":
            matched["entries"].append(fp)
            res.preserved_files[fp] = "Vite root HTML entry (`index.html` at repository root)"
            res.layer_hints[fp] = ("presentation", "framework_profile", 0.94, "Vite HTML root entry point")
        elif low in ("src/main.tsx", "src/main.ts", "src/main.jsx", "src/main.js"):
            matched["entries"].append(fp)
            res.preserved_files[fp] = "Vite frontend entry script (`src/main.*`)"
            res.layer_hints[fp] = ("presentation", "framework_profile", 0.94, "Vite JavaScript/TypeScript entry")
        elif _match_segments(fp, ("public",)):
            matched["public"].append(fp)
            res.preserved_dirs[_dir_of(fp)] = "Vite `public/` passthrough static assets convention"
            res.preserved_files[fp] = "Vite public static asset"

    conventions = []
    if matched["entries"]:
        conventions.append(f"Vite root `index.html` + `src/main.*` entrypoints ({len(matched['entries'])} file(s))")
    if matched["config"]:
        conventions.append("Vite root config (`vite.config.*`) preserved")
    if matched["public"]:
        conventions.append(f"Vite `public/` static assets preserved ({len(matched['public'])} file(s))")

    return FrameworkInsight(
        framework_id="fw_vite",
        name=fw["name"],
        category=fw.get("category", "Build / Frontend"),
        confidence=float(fw.get("confidence", 0.95)),
        evidence=[EvidenceRef(**ev) for ev in (fw.get("evidence") or [])[:6]],
        conventions_recognized=conventions or ["Vite frontend build layout"],
        convention_matched_files={k: v for k, v in matched.items() if v},
        usage_notes=fw.get("usage_notes", ""),
    )


def _eval_nextjs(ctx: dict[str, Any], res: FrameworkEvaluationResult) -> FrameworkInsight | None:
    fw = ctx["active_frameworks"].get("next.js")
    if not fw:
        return None
    files = ctx["files"]
    matched: dict[str, list[str]] = {"app_router": [], "pages_router": [], "api_routes": [], "config": []}
    next_reserved_exports = {
        "default",
        "metadata",
        "generateMetadata",
        "generateStaticParams",
        "getServerSideProps",
        "getStaticProps",
        "getStaticPaths",
        "GET",
        "POST",
        "PUT",
        "PATCH",
        "DELETE",
        "OPTIONS",
        "HEAD",
    }

    for f in files:
        fp = f["rel_path"]
        parts = [p.lower() for p in PurePosixPath(fp).parts]
        fname_stem = PurePosixPath(fp).stem.lower()
        if parts[0].startswith("next.config."):
            matched["config"].append(fp)
            res.preserved_files[fp] = "Next.js root configuration"
            res.layer_hints[fp] = ("infrastructure", "framework_profile", 0.95, "Next.js config")
        elif "app" in parts and f["language"] in ("javascript", "typescript", "jsx", "tsx"):
            if fname_stem in ("page", "layout", "loading", "error", "not-found", "template", "route"):
                matched["app_router"].append(fp)
                res.preserved_dirs[_dir_of(fp)] = "Next.js App Router file-system routing directory (`app/`)"
                res.preserved_files[fp] = f"Next.js App Router special file (`{PurePosixPath(fp).name}`)"
                layer = "api" if fname_stem == "route" else "presentation"
                res.role_hints[fp] = "backend_api" if fname_stem == "route" else "frontend"
                res.layer_hints[fp] = (layer, "framework_profile", 0.95, f"Next.js App Router `{fname_stem}` convention")
                for sym_n in next_reserved_exports:
                    res.registered_symbols.add((fp, sym_n))
        elif "pages" in parts and f["language"] in ("javascript", "typescript", "jsx", "tsx"):
            is_api = "api" in parts
            (matched["api_routes"] if is_api else matched["pages_router"]).append(fp)
            res.preserved_dirs[_dir_of(fp)] = "Next.js Pages Router directory (`pages/`)"
            res.preserved_files[fp] = "Next.js Pages Router file-system route"
            res.role_hints[fp] = "backend_api" if is_api else "frontend"
            res.layer_hints[fp] = ("api" if is_api else "presentation", "framework_profile", 0.94, "Next.js Pages Router route")
            for sym_n in next_reserved_exports:
                res.registered_symbols.add((fp, sym_n))

    conventions = []
    if matched["app_router"]:
        conventions.append(f"Next.js App Router special files (`page`/`layout`/`route` — {len(matched['app_router'])} file(s))")
    if matched["pages_router"] or matched["api_routes"]:
        conventions.append(
            f"Next.js Pages Router (`{len(matched['pages_router'])}` pages, `{len(matched['api_routes'])}` API routes)"
        )

    return FrameworkInsight(
        framework_id="fw_nextjs",
        name=fw["name"],
        category=fw.get("category", "Full-Stack / Frontend"),
        confidence=float(fw.get("confidence", 0.95)),
        evidence=[EvidenceRef(**ev) for ev in (fw.get("evidence") or [])[:6]],
        conventions_recognized=conventions or ["Next.js file-system routing conventions"],
        convention_matched_files={k: v for k, v in matched.items() if v},
        usage_notes=fw.get("usage_notes", ""),
    )


def _eval_express(ctx: dict[str, Any], res: FrameworkEvaluationResult) -> FrameworkInsight | None:
    fw = ctx["active_frameworks"].get("express")
    if not fw:
        return None
    files = ctx["files"]
    syms_by_file = ctx["syms_by_file"]
    matched: dict[str, list[str]] = {"routes": [], "controllers": [], "middleware": [], "services": []}

    for f in files:
        if f["language"] not in ("javascript", "typescript"):
            continue
        fp = f["rel_path"]
        fsyms = syms_by_file.get(fp, [])
        if any(s.get("kind") == "api_route" for s in fsyms) or _match_segments(fp, ("routes", "routers")):
            matched["routes"].append(fp)
            res.role_hints.setdefault(fp, "backend_api")
            res.layer_hints.setdefault(fp, ("api", "framework_profile", 0.94, "Express router / endpoint registration"))
            if _match_segments(fp, ("routes", "routers")):
                res.preserved_dirs[_dir_of(fp)] = "Express `routes/` directory convention"
        elif _match_segments(fp, ("controllers",)) or "controller" in PurePosixPath(fp).stem.lower():
            matched["controllers"].append(fp)
            res.role_hints.setdefault(fp, "backend_api")
            res.layer_hints.setdefault(fp, ("api", "framework_profile", 0.9, "Express request controller"))
            if _match_segments(fp, ("controllers",)):
                res.preserved_dirs[_dir_of(fp)] = "Express `controllers/` directory convention"
        elif _match_segments(fp, ("middleware", "middlewares")) or "middleware" in PurePosixPath(fp).stem.lower():
            matched["middleware"].append(fp)
            res.role_hints.setdefault(fp, "backend_api")
            res.layer_hints.setdefault(fp, ("api", "framework_profile", 0.9, "Express request/auth middleware"))
            if _match_segments(fp, ("middleware", "middlewares")):
                res.preserved_dirs[_dir_of(fp)] = "Express `middleware/` directory convention"
        elif _match_segments(fp, ("services",)):
            matched["services"].append(fp)
            res.layer_hints.setdefault(fp, ("service_domain", "framework_profile", 0.9, "Express domain service"))

    conventions = [
        f"Express `{k}/` modules ({len(v)} file(s))"
        for k, v in matched.items()
        if v
    ]
    return FrameworkInsight(
        framework_id="fw_express",
        name=fw["name"],
        category=fw.get("category", "Backend"),
        confidence=float(fw.get("confidence", 0.95)),
        evidence=[EvidenceRef(**ev) for ev in (fw.get("evidence") or [])[:6]],
        conventions_recognized=conventions or ["Express.js Node API convention"],
        convention_matched_files={k: v for k, v in matched.items() if v},
        usage_notes=fw.get("usage_notes", ""),
    )


def _eval_docker_and_tests(ctx: dict[str, Any], res: FrameworkEvaluationResult) -> FrameworkInsight | None:
    fw_doc = ctx["active_frameworks"].get("docker")
    fw_pytest = ctx["active_frameworks"].get("pytest")
    fw_jest = ctx["active_frameworks"].get("jest / vitest")
    for fw in (fw_doc, fw_pytest, fw_jest):
        if not fw:
            continue
        name = fw["name"]
        matched: dict[str, list[str]] = {}
        conventions: list[str] = []
        if name == "Docker":
            dfiles = [
                f["rel_path"]
                for f in ctx["files"]
                if f["language"] == "docker" or "docker-compose" in f["rel_path"].lower()
            ]
            matched["container_defs"] = dfiles
            for fp in dfiles:
                res.preserved_files[fp] = "Docker container definition"
                res.layer_hints[fp] = ("infrastructure", "configured", 0.96, "Container build definition")
            conventions.append(f"Docker container manifests anchored ({len(dfiles)} file(s))")
        else:
            tfiles = [
                f["rel_path"]
                for f in ctx["files"]
                if ctx["file_roles"].get(f["rel_path"]) == "tests" or PurePosixPath(f["rel_path"]).name == "conftest.py"
            ]
            matched["test_files"] = tfiles
            for fp in tfiles:
                if PurePosixPath(fp).name == "conftest.py":
                    res.preserved_files[fp] = "Pytest `conftest.py` fixture convention"
                    for s in ctx["syms_by_file"].get(fp, []):
                        res.registered_symbols.add((fp, s["name"]))
                res.layer_hints[fp] = ("tests", "framework_profile", 0.94, f"{name} test suite module")
            conventions.append(f"{name} test discovery & fixture conventions ({len(tfiles)} file(s))")

        res.insights.append(
            FrameworkInsight(
                framework_id=f"fw_{name.lower().replace(' ', '_').replace('/', '_')}",
                name=name,
                category=fw.get("category", "Tooling"),
                confidence=float(fw.get("confidence", 0.9)),
                evidence=[EvidenceRef(**ev) for ev in (fw.get("evidence") or [])[:5]],
                conventions_recognized=conventions,
                convention_matched_files=matched,
                usage_notes=fw.get("usage_notes", ""),
            )
        )
    return None


for _prof in (
    FrameworkProfile("Flask", ("flask",), "Backend", _eval_flask),
    FrameworkProfile("FastAPI", ("fastapi",), "Backend", _eval_fastapi),
    FrameworkProfile("Django", ("django",), "Backend / Full-Stack", _eval_django),
    FrameworkProfile("React", ("react",), "Frontend", _eval_react),
    FrameworkProfile("Vite", ("vite",), "Build / Frontend", _eval_vite),
    FrameworkProfile("Next.js", ("next.js",), "Full-Stack / Frontend", _eval_nextjs),
    FrameworkProfile("Express", ("express",), "Backend", _eval_express),
    FrameworkProfile("Docker & Tests", ("docker", "pytest", "jest / vitest"), "Infrastructure / Testing", _eval_docker_and_tests),
):
    register_framework_profile(_prof)


def evaluate_framework_profiles(
    *,
    detected_frameworks: list[dict[str, Any]],
    files: list[dict[str, Any]],
    syms_by_file: dict[str, list[dict[str, Any]]],
    file_roles: dict[str, str],
    file_refs_out_items: list[dict[str, Any]],
) -> FrameworkEvaluationResult:
    """Evaluate all registered framework profiles matching verified workspace evidence."""
    active_map: dict[str, dict[str, Any]] = {}
    for fw in detected_frameworks:
        key = str(fw.get("name") or "").strip().lower()
        if key:
            active_map[key] = fw

    ctx = {
        "active_frameworks": active_map,
        "files": files,
        "syms_by_file": syms_by_file,
        "file_roles": file_roles,
        "file_refs_out_items": file_refs_out_items,
    }
    res = FrameworkEvaluationResult()
    for profile in _PROFILE_REGISTRY:
        if any(k in active_map for k in profile.framework_keys):
            insight = profile.evaluate(ctx, res)
            if insight is not None:
                res.insights.append(insight)

    return res
