"""Tests for Layer 1 Workspace Connector, privacy boundaries, and Layer 2 multi-format extractors."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from pypdf import PdfWriter

from swi.config import PrivacyBoundaryConfig
from swi.connector.scanner import WorkspaceScanner, read_file_line_range
from swi.extractors.frameworks import detect_frameworks_and_tech
from swi.extractors.registry import create_default_registry


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_scanner_excludes_secrets_ignored_and_reports_unsupported(tmp_path: Path) -> None:
    _write(tmp_path / ".env", "DB_PASSWORD=supersecret\nAPI_KEY=12345\n")
    _write(tmp_path / ".env.example", "DB_PASSWORD=\n")
    _write(tmp_path / "certs" / "private.pem", "-----BEGIN PRIVATE KEY-----")
    _write(tmp_path / "node_modules" / "pkg" / "index.js", "export const x = 1;")
    _write(tmp_path / ".git" / "config", "[core]")
    _write(tmp_path / "src" / "main.py", "def hello():\n    return 'world'\n")
    (tmp_path / "assets").mkdir(parents=True, exist_ok=True)
    (tmp_path / "assets" / "diagram.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    scanner = WorkspaceScanner(PrivacyBoundaryConfig())
    files, _ = scanner.scan(tmp_path)
    by_path = {f.rel_path: f for f in files}

    assert by_path[".env"].status == "excluded_secret"
    assert by_path[".env"].sha256 is None
    assert by_path["certs/private.pem"].status == "excluded_secret"
    assert by_path[".env.example"].status == "supported"
    assert by_path["src/main.py"].status == "supported"
    assert by_path["assets/diagram.png"].status == "unsupported"
    assert not any("node_modules" in p or ".git/" in p for p in by_path)

    try:
        read_file_line_range(tmp_path, ".env", 1, 10, PrivacyBoundaryConfig())
        raise AssertionError("Expected PermissionError for reading .env")
    except PermissionError:
        pass


def test_multi_language_and_document_extractors(tmp_path: Path) -> None:
    _write(
        tmp_path / "app.py",
        'from fastapi import FastAPI\nfrom sqlalchemy import Column, Integer\n'
        'app = FastAPI()\nclass User(Base):\n    __tablename__ = "users"\n    id = Column(Integer, primary_key=True)\n'
        '@app.get("/users")\ndef list_users():\n    return []\n',
    )
    _write(
        tmp_path / "ui.tsx",
        'import React from "react";\nexport function LoginForm() {\n  fetch("/users");\n  return <form><button>Go</button></form>;\n}\n',
    )
    _write(
        tmp_path / "UserCtrl.java",
        'package com.demo;\nimport org.springframework.web.bind.annotation.*;\n'
        '@RestController @RequestMapping("/java")\npublic class UserCtrl {\n'
        '  @GetMapping("/ping")\n  public String ping() { return helper(); }\n  private String helper() { return "ok"; }\n}\n',
    )
    _write(
        tmp_path / "engine.cpp",
        '#include "engine.hpp"\nclass CoreEngine { public: void run() { step(); } };\nint step() { return 1; }\n',
    )
    _write(
        tmp_path / "schema.sql",
        "CREATE TABLE users (id INTEGER PRIMARY KEY, org_id INTEGER REFERENCES orgs(id));\n",
    )
    _write(tmp_path / "README.md", "# Project Guide\nSee [API](app.py) and `list_users`.\n")
    _write(tmp_path / "index.html", "<html><head><title>App</title></head><body><h1>Dashboard</h1><script src='ui.tsx'></script></body></html>")
    _write(tmp_path / "styles.css", ":root { --accent: #0f5cc0; }\n.card { color: var(--accent); }\n")
    _write(tmp_path / "package.json", '{"name": "demo-ui", "dependencies": {"react": "^18.2.0"}}')
    _write(tmp_path / "requirements.txt", "fastapi==0.115.0\nsqlalchemy>=2.0\n")
    _write(tmp_path / "Dockerfile", "FROM python:3.11-slim\nEXPOSE 8000\n")

    # Real DOCX file
    doc = Document()
    doc.add_heading("Architecture Notes", level=1)
    doc.add_paragraph("Users authenticate through list_users and UserCtrl.")
    doc.save(str(tmp_path / "design.docx"))

    # Real PDF file (valid blank/metadata PDF page)
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with (tmp_path / "spec.pdf").open("wb") as pf:
        writer.write(pf)

    scanner = WorkspaceScanner(PrivacyBoundaryConfig())
    scanned, _ = scanner.scan(tmp_path)
    registry = create_default_registry()
    extractions = [registry.extract(sf) for sf in scanned if sf.status == "supported"]
    ext_map = {e.file_path: e for e in extractions}

    assert any(s.kind == "api_route" and "/users" in s.name for s in ext_map["app.py"].symbols)
    assert any(s.kind == "db_model" and s.name == "User" for s in ext_map["app.py"].symbols)
    assert any(s.kind == "react_component" and s.name == "LoginForm" for s in ext_map["ui.tsx"].symbols)
    assert any(s.kind == "api_route" and "/java/ping" in s.name for s in ext_map["UserCtrl.java"].symbols)
    assert any(s.kind == "function" and s.name == "step" for s in ext_map["engine.cpp"].symbols)
    assert any(s.kind == "sql_table" and s.name == "users" for s in ext_map["schema.sql"].symbols)
    assert any(s.kind == "doc_section" and s.name == "Architecture Notes" for s in ext_map["design.docx"].symbols)
    assert ext_map["spec.pdf"].metadata.get("page_count") == 1
    assert any(s.name == "--accent" for s in ext_map["styles.css"].symbols)
    assert any(s.name == "Dashboard" for s in ext_map["index.html"].symbols)

    frameworks = {fw.name: fw for fw in detect_frameworks_and_tech(scanned, extractions)}
    assert {"React", "FastAPI", "SQLAlchemy", "Spring Boot", "Docker", "REST APIs"}.issubset(frameworks.keys())
