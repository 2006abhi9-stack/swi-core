"""Evidence-based framework, database, and technology detector."""

from __future__ import annotations

from swi.models import EvidenceRef, ExtractionResult, FrameworkEvidence, ScannedFile


def detect_frameworks_and_tech(
    scanned_files: list[ScannedFile],
    extractions: list[ExtractionResult],
) -> list[FrameworkEvidence]:
    """Detect frameworks and databases strictly from observed project evidence."""
    by_path = {f.rel_path: f for f in scanned_files}
    dep_evidence: dict[str, list[EvidenceRef]] = {}
    import_evidence: dict[str, list[EvidenceRef]] = {}

    route_count = 0
    react_component_count = 0
    orm_model_count = 0
    sql_table_count = 0
    docker_files: list[str] = []

    for ext in extractions:
        sf = by_path.get(ext.file_path)
        sha = sf.sha256 if sf else None
        for dep in ext.metadata.get("dependencies", []):
            key = str(dep).lower()
            dep_evidence.setdefault(key, []).append(
                EvidenceRef(file_path=ext.file_path, line_start=1, line_end=1, source_hash=sha, snippet=f"dependency: {dep}")
            )
        for imp in ext.imports:
            mod = str(imp.get("module", "")).lower()
            line = int(imp.get("line", 1) or 1)
            import_evidence.setdefault(mod, []).append(
                EvidenceRef(file_path=ext.file_path, line_start=line, line_end=line, source_hash=sha, snippet=f"import {imp.get('module')}")
            )
        for sym in ext.symbols:
            if sym.kind == "api_route":
                route_count += 1
            elif sym.kind == "react_component":
                react_component_count += 1
            elif sym.kind == "db_model":
                orm_model_count += 1
            elif sym.kind == "sql_table":
                sql_table_count += 1
        if ext.language == "docker" or "docker-compose" in ext.file_path.lower():
            docker_files.append(ext.file_path)

    def find_ev(keywords: tuple[str, ...], *, strict: bool = False) -> list[EvidenceRef]:
        ev: list[EvidenceRef] = []
        for k, refs in dep_evidence.items():
            if strict:
                if any(
                    k == kw
                    or k.startswith(kw + "/")
                    or k.startswith(kw + "-")
                    or (kw.startswith("@") and k.startswith(kw))
                    for kw in keywords
                ):
                    ev.extend(refs)
            elif any(kw == k or kw in k for kw in keywords):
                ev.extend(refs)
        for mod, refs in import_evidence.items():
            if strict:
                if any(
                    mod == kw
                    or mod.startswith(kw + ".")
                    or mod.startswith(kw + "/")
                    or (kw.startswith("@") and mod.startswith(kw))
                    for kw in keywords
                ):
                    ev.extend(refs)
            elif any(mod == kw or mod.startswith(kw + ".") or mod.startswith(kw + "/") or kw in mod for kw in keywords):
                ev.extend(refs)
        return ev[:8]

    detected: list[FrameworkEvidence] = []

    checks: list[tuple[str, str, tuple[str, ...], str, bool]] = [
        ("React", "Frontend", ("react", "react-dom"), f"{react_component_count} React components extracted", True),
        ("Next.js", "Full-Stack / Frontend", ("next", "@next/"), "Next.js framework imports or dependencies observed", True),
        ("Vite", "Build / Frontend", ("vite", "@vitejs/"), "Vite bundler dependencies or imports observed", True),
        ("FastAPI", "Backend", ("fastapi",), f"{route_count} API routes detected across project", False),
        ("Flask", "Backend", ("flask",), f"{route_count} route handlers detected", False),
        ("Django", "Backend / Full-Stack", ("django", "djangorestframework"), "Django framework dependencies or imports observed", True),
        ("Express", "Backend", ("express",), "Express.js dependencies or imports observed", True),
        ("Spring Boot", "Backend", ("spring-boot", "org.springframework.boot", "org.springframework.web"), f"{route_count} annotated endpoints extracted", False),
        ("Node.js", "Backend / Runtime", ("express", "fastify", "koa", "node:"), "Node.js runtime or server imports observed", False),
        ("SQLAlchemy", "ORM / Data", ("sqlalchemy", "flask-sqlalchemy"), f"{orm_model_count} ORM model classes extracted", False),
        ("PostgreSQL", "Database", ("psycopg", "psycopg2", "asyncpg", "pg", "postgresql"), "PostgreSQL driver or connection configuration observed", True),
        ("MySQL", "Database", ("mysql", "pymysql", "mysqlclient", "mysql2"), "MySQL driver or configuration observed", False),
        ("SQLite", "Database", ("sqlite3", "aiosqlite", "better-sqlite3"), "SQLite driver or embedded database usage observed", False),
        ("Pytest", "Testing", ("pytest",), "Pytest dependency or imports observed", True),
        ("Jest / Vitest", "Testing", ("jest", "vitest", "@testing-library"), "JS/TS test framework dependencies or imports observed", True),
    ]

    for name, category, keywords, usage, strict in checks:
        ev = find_ev(keywords, strict=strict)
        if name == "Node.js" and not ev:
            for ext in extractions:
                if ext.file_path.endswith("package.json"):
                    ev.append(EvidenceRef(file_path=ext.file_path, line_start=1, line_end=1, snippet="package.json manifest"))
        if name == "SQLite" and not ev:
            for ext in extractions:
                for ch in ext.chunks:
                    if "sqlite" in ch.content.lower():
                        ev.append(EvidenceRef(file_path=ext.file_path, line_start=ch.line_start, line_end=ch.line_end, snippet="sqlite reference"))
                        break
        if name == "Pytest" and not ev:
            for ext in extractions:
                if any(
                    "pytest" in str(d).lower()
                    for s in ext.symbols
                    for d in s.decorators
                ):
                    first_f = next(
                        s for s in ext.symbols if any("pytest" in str(d).lower() for d in s.decorators)
                    )
                    ev.append(EvidenceRef(file_path=ext.file_path, line_start=first_f.line_start, line_end=first_f.line_end, symbol_name=first_f.name, snippet=f"decorator: {', '.join(first_f.decorators)}"))
                    break
        if name == "Jest / Vitest" and not ev:
            for ext in extractions:
                if any(s.kind == "test_case" and s.language in ("javascript", "typescript", "jsx", "tsx") for s in ext.symbols):
                    first_t = next(s for s in ext.symbols if s.kind == "test_case")
                    ev.append(EvidenceRef(file_path=ext.file_path, line_start=first_t.line_start, line_end=first_t.line_end, symbol_name=first_t.name, snippet=first_t.signature))
                    break
        if ev:
            detected.append(
                FrameworkEvidence(
                    name=name,
                    category=category,
                    confidence=1.0,
                    status="verified",
                    evidence=ev,
                    usage_notes=usage,
                )
            )

    if docker_files:
        detected.append(
            FrameworkEvidence(
                name="Docker",
                category="Infrastructure",
                confidence=1.0,
                status="verified",
                evidence=[EvidenceRef(file_path=p, line_start=1, line_end=1, snippet=p) for p in docker_files[:5]],
                usage_notes=f"{len(docker_files)} container definition file(s)",
            )
        )

    if route_count > 0:
        route_ev: list[EvidenceRef] = []
        for ext in extractions:
            for sym in ext.symbols:
                if sym.kind == "api_route":
                    route_ev.append(
                        EvidenceRef(
                            file_path=ext.file_path,
                            line_start=sym.line_start,
                            line_end=sym.line_end,
                            symbol_name=sym.name,
                            snippet=sym.signature,
                        )
                    )
                    if len(route_ev) >= 6:
                        break
        detected.append(
            FrameworkEvidence(
                name="REST APIs",
                category="Architecture",
                confidence=1.0,
                status="verified",
                evidence=route_ev,
                usage_notes=f"{route_count} HTTP route endpoints extracted",
            )
        )

    if sql_table_count > 0 and not any(d.category == "Database" for d in detected):
        sql_ev = [
            EvidenceRef(file_path=ext.file_path, line_start=s.line_start, line_end=s.line_end, symbol_name=s.name, snippet=s.signature)
            for ext in extractions
            for s in ext.symbols
            if s.kind == "sql_table"
        ][:5]
        detected.append(
            FrameworkEvidence(
                name="SQL Schema",
                category="Database",
                confidence=1.0,
                status="verified",
                evidence=sql_ev,
                usage_notes=f"{sql_table_count} SQL table/view definitions extracted",
            )
        )

    return detected
