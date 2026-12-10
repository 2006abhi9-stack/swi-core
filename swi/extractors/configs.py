"""Configuration & project manifest extractors (JSON, TOML, YAML, XML, Docker, requirements)."""

from __future__ import annotations

import json
import re
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

from swi.extractors.base import BaseExtractor
from swi.models import ExtractedSymbol, ExtractionResult, ScannedFile

REQ_PKG_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")
DOCKER_FROM_RE = re.compile(r"^\s*FROM\s+([^\s]+)", re.IGNORECASE)
DOCKER_EXPOSE_RE = re.compile(r"^\s*EXPOSE\s+(.+)$", re.IGNORECASE)
DOCKER_CMD_RE = re.compile(r"^\s*(CMD|ENTRYPOINT)\s+(.+)$", re.IGNORECASE)
DOCKER_COPY_RE = re.compile(r"^\s*(?:COPY|ADD)\s+(.+)$", re.IGNORECASE)
DOCKER_WORKDIR_RE = re.compile(r"^\s*WORKDIR\s+([^\s]+)", re.IGNORECASE)
PATH_TOKEN_RE = re.compile(r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+|[A-Za-z0-9_.-]+\.(?:py|js|ts|tsx|jsx|json|yaml|yml|sh|sql|html)")
YAML_KEY_RE = re.compile(r"^(\s*)([A-Za-z0-9_.-]+)\s*:\s*(.*)$")


class ConfigExtractor(BaseExtractor):
    supported_languages = (
        "json",
        "toml",
        "yaml",
        "xml",
        "ini",
        "properties",
        "docker",
        "requirements",
        "makefile",
        "gradle",
        "env_template",
    )
    extractor_name = "config_manifest"
    extractor_version = "1.0.0"

    def extract(self, scanned_file: ScannedFile) -> ExtractionResult:
        lines = self.read_text(scanned_file.abs_path)
        raw = "\n".join(lines)
        lang = scanned_file.language
        filename = Path(scanned_file.rel_path).name.lower()
        symbols: list[ExtractedSymbol] = []
        warnings: list[str] = []
        metadata: dict = {"dependencies": [], "path_refs": []}
        purpose = f"Configuration file ({lang})"

        if lang == "json":
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    if filename == "package.json":
                        purpose = f"Node/JS project manifest ({data.get('name', 'unnamed')})"
                        deps = {
                            **data.get("dependencies", {}),
                            **data.get("devDependencies", {}),
                        }
                        metadata["dependencies"] = sorted(deps.keys())
                        metadata["scripts"] = data.get("scripts", {})
                        entry_main = data.get("main") or data.get("module")
                        if isinstance(entry_main, str) and entry_main.strip():
                            metadata["entry_point"] = entry_main.strip()
                            metadata["path_refs"].append({"ref": entry_main.strip(), "kind": "package_entry", "line": 1})
                        if isinstance(metadata["scripts"], dict):
                            for sname, scmd in metadata["scripts"].items():
                                for pm in PATH_TOKEN_RE.findall(str(scmd)):
                                    metadata["path_refs"].append({"ref": pm, "kind": f"script:{sname}", "line": 1})
                        for dep, ver in deps.items():
                            symbols.append(
                                ExtractedSymbol(
                                    symbol_id=self.make_symbol_id(scanned_file.rel_path, "dependency", dep, 1),
                                    name=dep,
                                    qualified_name=dep,
                                    kind="dependency",
                                    language="json",
                                    file_path=scanned_file.rel_path,
                                    line_start=1,
                                    line_end=max(1, len(lines)),
                                    signature=f"{dep}: {ver}",
                                    extraction_method="config_parser",
                                )
                            )
                    else:
                        for key in list(data.keys())[:40]:
                            symbols.append(
                                ExtractedSymbol(
                                    symbol_id=self.make_symbol_id(scanned_file.rel_path, "config_key", str(key), 1),
                                    name=str(key),
                                    qualified_name=str(key),
                                    kind="config_key",
                                    language="json",
                                    file_path=scanned_file.rel_path,
                                    line_start=1,
                                    line_end=max(1, len(lines)),
                                    signature=str(key),
                                    extraction_method="config_parser",
                                )
                            )
            except json.JSONDecodeError as exc:
                warnings.append(f"Invalid JSON syntax: {exc}")

        elif lang == "toml":
            try:
                data = tomllib.loads(raw)
                if filename == "pyproject.toml":
                    proj = data.get("project", {})
                    purpose = f"Python project manifest ({proj.get('name', 'unnamed')})"
                    deps = list(proj.get("dependencies", []))
                    for opt_deps in proj.get("optional-dependencies", {}).values():
                        deps.extend(opt_deps)
                    poetry_deps = list(data.get("tool", {}).get("poetry", {}).get("dependencies", {}).keys())
                    pkg_names: list[str] = []
                    for dep_str in deps:
                        m = re.match(r"^\s*([A-Za-z0-9_.-]+)", str(dep_str))
                        if m:
                            pkg_names.append(m.group(1))
                    pkg_names.extend([p for p in poetry_deps if p.lower() != "python"])
                    metadata["dependencies"] = sorted(set(pkg_names))
                    scripts = dict(proj.get("scripts", {})) if isinstance(proj.get("scripts"), dict) else {}
                    poetry_scripts = data.get("tool", {}).get("poetry", {}).get("scripts", {})
                    if isinstance(poetry_scripts, dict):
                        scripts.update(poetry_scripts)
                    if scripts:
                        metadata["scripts"] = scripts
                    for dep in metadata["dependencies"]:
                        symbols.append(
                            ExtractedSymbol(
                                symbol_id=self.make_symbol_id(scanned_file.rel_path, "dependency", dep, 1),
                                name=dep,
                                qualified_name=dep,
                                kind="dependency",
                                language="toml",
                                file_path=scanned_file.rel_path,
                                line_start=1,
                                line_end=max(1, len(lines)),
                                signature=dep,
                                extraction_method="config_parser",
                            )
                        )
                else:
                    for key in list(data.keys())[:40]:
                        symbols.append(
                            ExtractedSymbol(
                                symbol_id=self.make_symbol_id(scanned_file.rel_path, "config_key", str(key), 1),
                                name=str(key),
                                qualified_name=str(key),
                                kind="config_key",
                                language="toml",
                                file_path=scanned_file.rel_path,
                                line_start=1,
                                line_end=max(1, len(lines)),
                                signature=str(key),
                                extraction_method="config_parser",
                            )
                        )
            except Exception as exc:
                warnings.append(f"TOML parse error: {exc}")

        elif lang == "requirements":
            purpose = "Python package requirements"
            deps: list[str] = []
            for lineno, line in enumerate(lines, start=1):
                clean = line.strip()
                if not clean or clean.startswith("#") or clean.startswith("-"):
                    continue
                m = REQ_PKG_RE.match(clean)
                if m:
                    pkg = m.group(1)
                    deps.append(pkg)
                    symbols.append(
                        ExtractedSymbol(
                            symbol_id=self.make_symbol_id(scanned_file.rel_path, "dependency", pkg, lineno),
                            name=pkg,
                            qualified_name=pkg,
                            kind="dependency",
                            language="requirements",
                            file_path=scanned_file.rel_path,
                            line_start=lineno,
                            line_end=lineno,
                            signature=clean,
                            extraction_method="config_parser",
                        )
                    )
            metadata["dependencies"] = sorted(set(deps))

        elif lang == "docker":
            purpose = "Container build specification (Dockerfile)"
            images: list[str] = []
            ports: list[str] = []
            entrypoint_cmds: list[dict[str, Any]] = []
            for lineno, line in enumerate(lines, start=1):
                fm = DOCKER_FROM_RE.match(line)
                if fm:
                    img = fm.group(1)
                    images.append(img)
                    symbols.append(
                        ExtractedSymbol(
                            symbol_id=self.make_symbol_id(scanned_file.rel_path, "docker_base", img, lineno),
                            name=img,
                            qualified_name=f"FROM {img}",
                            kind="config_key",
                            language="docker",
                            file_path=scanned_file.rel_path,
                            line_start=lineno,
                            line_end=lineno,
                            signature=line.strip(),
                            extraction_method="config_parser",
                        )
                    )
                em = DOCKER_EXPOSE_RE.match(line)
                if em:
                    ports.append(em.group(1).strip())
                cm = DOCKER_CMD_RE.match(line)
                if cm:
                    cmd_kind = cm.group(1).upper()
                    cmd_val = cm.group(2).strip()
                    entrypoint_cmds.append({"directive": cmd_kind, "command": cmd_val, "line": lineno})
                    for pm in PATH_TOKEN_RE.findall(cmd_val):
                        metadata["path_refs"].append({"ref": pm, "kind": f"docker_{cmd_kind.lower()}", "line": lineno})
                    symbols.append(
                        ExtractedSymbol(
                            symbol_id=self.make_symbol_id(scanned_file.rel_path, "config_key", f"{cmd_kind}@{lineno}", lineno),
                            name=cmd_kind,
                            qualified_name=f"{cmd_kind} {cmd_val[:80]}",
                            kind="config_key",
                            language="docker",
                            file_path=scanned_file.rel_path,
                            line_start=lineno,
                            line_end=lineno,
                            signature=line.strip(),
                            extraction_method="config_parser",
                        )
                    )
                cpm = DOCKER_COPY_RE.match(line)
                if cpm:
                    tokens = [t.strip("\"'") for t in cpm.group(1).split() if not t.startswith("--")]
                    if len(tokens) >= 2:
                        for src_tok in tokens[:-1]:
                            metadata["path_refs"].append({"ref": src_tok, "kind": "docker_copy", "line": lineno})
                wdm = DOCKER_WORKDIR_RE.match(line)
                if wdm:
                    metadata["path_refs"].append({"ref": wdm.group(1).strip(), "kind": "docker_workdir", "line": lineno})
            metadata["base_images"] = images
            metadata["exposed_ports"] = ports
            if entrypoint_cmds:
                metadata["entrypoint_cmds"] = entrypoint_cmds

        elif lang == "xml":
            try:
                root = ET.fromstring(raw)
                tag = root.tag.split("}")[-1]
                purpose = f"XML configuration ({tag})"
                if filename == "pom.xml":
                    purpose = "Maven Java project descriptor (pom.xml)"
                    deps: list[str] = []
                    for dep_el in root.iter():
                        if dep_el.tag.endswith("artifactId") and dep_el.text:
                            deps.append(dep_el.text.strip())
                    metadata["dependencies"] = sorted(set(deps))
                    for dep in metadata["dependencies"][:80]:
                        symbols.append(
                            ExtractedSymbol(
                                symbol_id=self.make_symbol_id(scanned_file.rel_path, "dependency", dep, 1),
                                name=dep,
                                qualified_name=dep,
                                kind="dependency",
                                language="xml",
                                file_path=scanned_file.rel_path,
                                line_start=1,
                                line_end=max(1, len(lines)),
                                signature=dep,
                                extraction_method="config_parser",
                            )
                        )
            except ET.ParseError as exc:
                warnings.append(f"XML parse error: {exc}")

        elif lang == "yaml":
            top_keys: list[str] = []
            in_services = False
            services: list[str] = []
            for lineno, line in enumerate(lines, start=1):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                m = YAML_KEY_RE.match(line)
                if not m:
                    continue
                indent, key, val = len(m.group(1)), m.group(2), m.group(3).strip()
                if indent == 0:
                    top_keys.append(key)
                    in_services = key == "services"
                    symbols.append(
                        ExtractedSymbol(
                            symbol_id=self.make_symbol_id(scanned_file.rel_path, "config_key", key, lineno),
                            name=key,
                            qualified_name=key,
                            kind="config_key",
                            language="yaml",
                            file_path=scanned_file.rel_path,
                            line_start=lineno,
                            line_end=lineno,
                            signature=f"{key}: {val}" if val else key,
                            extraction_method="config_parser",
                        )
                    )
                elif in_services and indent == 2:
                    services.append(key)
                    symbols.append(
                        ExtractedSymbol(
                            symbol_id=self.make_symbol_id(scanned_file.rel_path, "service", key, lineno),
                            name=key,
                            qualified_name=f"services.{key}",
                            kind="config_key",
                            language="yaml",
                            file_path=scanned_file.rel_path,
                            line_start=lineno,
                            line_end=lineno,
                            signature=f"service {key}",
                            extraction_method="config_parser",
                        )
                    )
            if "docker-compose" in filename or "compose" in filename:
                purpose = f"Docker Compose orchestration ({', '.join(services) or 'services'})"
            metadata["services"] = services
            metadata["top_keys"] = top_keys
            for lineno, line in enumerate(lines, start=1):
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                for pm in PATH_TOKEN_RE.findall(line):
                    if "/" in pm or pm.endswith((".py", ".js", ".ts", ".yaml", ".yml", ".json", ".sql")):
                        metadata["path_refs"].append({"ref": pm, "kind": "yaml_ref", "line": lineno})

        else:
            for lineno, line in enumerate(lines[:100], start=1):
                if "=" in line and not line.lstrip().startswith(("#", ";")):
                    k = line.split("=", 1)[0].strip()
                    if k:
                        symbols.append(
                            ExtractedSymbol(
                                symbol_id=self.make_symbol_id(scanned_file.rel_path, "config_key", k, lineno),
                                name=k,
                                qualified_name=k,
                                kind="config_key",
                                language=lang,
                                file_path=scanned_file.rel_path,
                                line_start=lineno,
                                line_end=lineno,
                                signature=k,
                                extraction_method="config_parser",
                            )
                        )

        return ExtractionResult(
            file_path=scanned_file.rel_path,
            language=lang,
            purpose_hint=purpose,
            extraction_method="config_parser",
            symbols=symbols,
            chunks=self.chunk_lines(scanned_file.rel_path, lines),
            warnings=warnings,
            metadata=metadata,
        )
