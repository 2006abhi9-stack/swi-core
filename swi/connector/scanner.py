"""Layer 1: Local Workspace Connector — streaming scan, privacy filtering, and change detection."""

from __future__ import annotations

import fnmatch
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

from swi.config import PrivacyBoundaryConfig
from swi.models import ScannedFile, WorkspaceScanDiff

EXTENSION_MAP: dict[str, tuple[str, str]] = {
    # Programming languages
    ".py": ("code", "python"),
    ".pyw": ("code", "python"),
    ".js": ("code", "javascript"),
    ".mjs": ("code", "javascript"),
    ".cjs": ("code", "javascript"),
    ".jsx": ("code", "jsx"),
    ".ts": ("code", "typescript"),
    ".mts": ("code", "typescript"),
    ".cts": ("code", "typescript"),
    ".tsx": ("code", "tsx"),
    ".c": ("code", "c"),
    ".h": ("code", "c"),
    ".cpp": ("code", "cpp"),
    ".cc": ("code", "cpp"),
    ".cxx": ("code", "cpp"),
    ".hpp": ("code", "cpp"),
    ".hh": ("code", "cpp"),
    ".hxx": ("code", "cpp"),
    ".java": ("code", "java"),
    ".sql": ("code", "sql"),
    # Documents & web styles/markup
    ".md": ("document", "markdown"),
    ".markdown": ("document", "markdown"),
    ".txt": ("document", "text"),
    ".rst": ("document", "text"),
    ".html": ("document", "html"),
    ".htm": ("document", "html"),
    ".css": ("style", "css"),
    ".scss": ("style", "css"),
    ".pdf": ("document", "pdf"),
    ".docx": ("document", "docx"),
    # Configuration & project files
    ".json": ("config", "json"),
    ".yaml": ("config", "yaml"),
    ".yml": ("config", "yaml"),
    ".toml": ("config", "toml"),
    ".ini": ("config", "ini"),
    ".cfg": ("config", "ini"),
    ".xml": ("config", "xml"),
    ".properties": ("config", "properties"),
}

SPECIAL_FILENAME_MAP: dict[str, tuple[str, str]] = {
    "dockerfile": ("config", "docker"),
    "containerfile": ("config", "docker"),
    "requirements.txt": ("config", "requirements"),
    "requirements-dev.txt": ("config", "requirements"),
    "pipfile": ("config", "toml"),
    "makefile": ("config", "makefile"),
    "pom.xml": ("config", "xml"),
    "build.gradle": ("config", "gradle"),
    ".env.example": ("config", "env_template"),
    ".env.template": ("config", "env_template"),
    ".env.sample": ("config", "env_template"),
}

BINARY_DOC_LANGUAGES = {"pdf", "docx"}
COMPILED_ARTIFACT_EXTENSIONS = {".exe", ".class", ".o", ".obj", ".pyc", ".dll", ".so", ".dylib"}


def _sha256_streaming(path: Path, chunk_size: int = 65_536) -> tuple[str, int, bool]:
    """Compute SHA-256 and approximate line count without loading the file into memory."""
    digest = hashlib.sha256()
    line_count = 0
    is_binary_sniff = False
    first_chunk = True
    last_byte = b""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            if first_chunk:
                if b"\x00" in chunk[:4096]:
                    is_binary_sniff = True
                first_chunk = False
            digest.update(chunk)
            line_count += chunk.count(b"\n")
            last_byte = chunk[-1:]
    if line_count > 0 or (not is_binary_sniff and last_byte):
        if last_byte and last_byte != b"\n":
            line_count += 1
    return digest.hexdigest(), line_count, is_binary_sniff


def _load_gitignore_patterns(root: Path) -> list[str]:
    gitignore = root / ".gitignore"
    if not gitignore.is_file():
        return []
    patterns: list[str] = []
    try:
        with gitignore.open("r", encoding="utf-8", errors="ignore") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or line.startswith("!"):
                    continue
                patterns.append(line.rstrip("/"))
    except OSError:
        return []
    return patterns


def read_file_line_range(
    workspace_root: Path,
    rel_path: str,
    line_start: int = 1,
    line_end: int | None = None,
    privacy: PrivacyBoundaryConfig | None = None,
) -> tuple[str, int, int]:
    """Safely read a bounded line range from a permitted workspace file."""
    cfg = privacy or PrivacyBoundaryConfig()
    root = workspace_root.resolve()
    candidate = (root / rel_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Path escapes workspace boundary: {rel_path}") from exc

    scanner = WorkspaceScanner(cfg)
    if scanner.is_secret_path(rel_path):
        raise PermissionError(f"Access denied by privacy boundary (secret file): {rel_path}")
    if not candidate.is_file():
        raise FileNotFoundError(f"File not found: {rel_path}")
    if candidate.stat().st_size > cfg.max_text_file_bytes:
        raise ValueError(f"File exceeds max_text_file_bytes: {rel_path}")

    start = max(1, line_start)
    end = line_end if line_end is not None else start + 250
    collected: list[str] = []
    actual_end = start - 1
    with candidate.open("r", encoding="utf-8", errors="replace") as handle:
        for idx, line in enumerate(handle, start=1):
            if idx < start:
                continue
            if idx > end:
                break
            collected.append(line.rstrip("\r\n"))
            actual_end = idx
    return "\n".join(collected), start, max(start, actual_end)


@dataclass
class WorkspaceScanner:
    """Walks a local directory safely, respecting exclusion rules and streaming hashing."""

    privacy: PrivacyBoundaryConfig

    def is_secret_path(self, rel_posix: str) -> bool:
        name = PurePosixPath(rel_posix).name
        lower_name = name.lower()
        if lower_name in {n.lower() for n in self.privacy.allowed_env_templates}:
            return False
        if lower_name in {n.lower() for n in self.privacy.secret_exact_names}:
            return True
        for pattern in self.privacy.secret_globs:
            if fnmatch.fnmatch(lower_name, pattern.lower()) or fnmatch.fnmatch(rel_posix.lower(), pattern.lower()):
                return True
        return False

    def _matches_ignore_pattern(self, rel_posix: str, is_dir: bool, patterns: Iterable[str]) -> bool:
        parts = PurePosixPath(rel_posix).parts
        name = parts[-1] if parts else rel_posix
        for pat in patterns:
            clean = pat.lstrip("/")
            if not clean:
                continue
            if fnmatch.fnmatch(name, clean) or fnmatch.fnmatch(rel_posix, clean):
                return True
            if "/" not in clean and any(fnmatch.fnmatch(part, clean) for part in parts):
                return True
            if is_dir and rel_posix.startswith(clean + "/"):
                return True
        return False

    def classify_file(self, filename: str) -> tuple[str, str, bool]:
        lower_name = filename.lower()
        if lower_name in SPECIAL_FILENAME_MAP:
            kind, lang = SPECIAL_FILENAME_MAP[lower_name]
            return kind, lang, True
        if lower_name.startswith("dockerfile."):
            return "config", "docker", True
        ext = Path(filename).suffix.lower()
        if ext in EXTENSION_MAP:
            kind, lang = EXTENSION_MAP[ext]
            return kind, lang, True
        if ext in COMPILED_ARTIFACT_EXTENSIONS:
            return "compiled_artifact", "binary", False
        return "unknown", "unknown", False

    def scan(self, workspace_root: Path) -> tuple[list[ScannedFile], list[str]]:
        """Scan workspace recursively. Returns (scanned_files, scan_warnings)."""
        root = Path(workspace_root).resolve()
        if not root.exists() or not root.is_dir():
            raise FileNotFoundError(f"Workspace folder does not exist or is not a directory: {workspace_root}")

        ignored_dir_set = {d.lower() for d in self.privacy.ignored_dirs}
        gitignore_patterns = _load_gitignore_patterns(root)
        custom_globs = list(self.privacy.custom_exclude_globs)
        all_ignore_patterns = gitignore_patterns + custom_globs

        results: list[ScannedFile] = []
        warnings: list[str] = []

        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            current = Path(dirpath)
            rel_dir = current.relative_to(root).as_posix()
            if rel_dir == ".":
                rel_dir = ""

            kept_dirs: list[str] = []
            for dname in sorted(dirnames):
                rel_sub = f"{rel_dir}/{dname}" if rel_dir else dname
                if dname.lower() in ignored_dir_set:
                    continue
                if self._matches_ignore_pattern(rel_sub, is_dir=True, patterns=all_ignore_patterns):
                    continue
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                rel_posix = f"{rel_dir}/{fname}" if rel_dir else fname
                abs_file = current / fname
                ext = Path(fname).suffix.lower()
                file_kind, language, is_supported = self.classify_file(fname)

                try:
                    st = abs_file.stat()
                except OSError as exc:
                    results.append(
                        ScannedFile(
                            rel_path=rel_posix,
                            abs_path=str(abs_file),
                            extension=ext,
                            file_kind=file_kind,
                            language=language,
                            status="read_error",
                            reason=f"Stat failed: {exc}",
                        )
                    )
                    warnings.append(f"Could not stat {rel_posix}: {exc}")
                    continue

                if self.is_secret_path(rel_posix):
                    results.append(
                        ScannedFile(
                            rel_path=rel_posix,
                            abs_path=str(abs_file),
                            extension=ext,
                            file_kind="secret",
                            language="excluded",
                            status="excluded_secret",
                            reason="Excluded by secret/credential privacy policy",
                            size_bytes=st.st_size,
                            mtime_ns=st.st_mtime_ns,
                            sha256=None,
                        )
                    )
                    continue

                if self._matches_ignore_pattern(rel_posix, is_dir=False, patterns=all_ignore_patterns):
                    results.append(
                        ScannedFile(
                            rel_path=rel_posix,
                            abs_path=str(abs_file),
                            extension=ext,
                            file_kind=file_kind,
                            language=language,
                            status="excluded_ignored",
                            reason="Excluded by .gitignore or custom exclude rules",
                            size_bytes=st.st_size,
                            mtime_ns=st.st_mtime_ns,
                            sha256=None,
                        )
                    )
                    continue

                if not is_supported:
                    results.append(
                        ScannedFile(
                            rel_path=rel_posix,
                            abs_path=str(abs_file),
                            extension=ext,
                            file_kind=file_kind if file_kind == "compiled_artifact" else "unknown",
                            language=language if file_kind == "compiled_artifact" else "unknown",
                            status="unsupported",
                            reason=(
                                f"Compiled binary/artifact extension '{ext}' (static source analysis unsupported)"
                                if file_kind == "compiled_artifact"
                                else f"Unsupported file extension '{ext or fname}'"
                            ),
                            size_bytes=st.st_size,
                            mtime_ns=st.st_mtime_ns,
                            sha256=None,
                        )
                    )
                    continue

                max_bytes = (
                    self.privacy.max_binary_doc_bytes
                    if language in BINARY_DOC_LANGUAGES
                    else self.privacy.max_text_file_bytes
                )
                if st.st_size > max_bytes:
                    results.append(
                        ScannedFile(
                            rel_path=rel_posix,
                            abs_path=str(abs_file),
                            extension=ext,
                            file_kind=file_kind,
                            language=language,
                            status="skipped_too_large",
                            reason=f"Size {st.st_size} exceeds limit ({max_bytes} bytes)",
                            size_bytes=st.st_size,
                            mtime_ns=st.st_mtime_ns,
                            sha256=None,
                        )
                    )
                    warnings.append(f"Skipped large file {rel_posix} ({st.st_size} bytes)")
                    continue

                try:
                    sha, lines, has_nul = _sha256_streaming(abs_file)
                except OSError as exc:
                    results.append(
                        ScannedFile(
                            rel_path=rel_posix,
                            abs_path=str(abs_file),
                            extension=ext,
                            file_kind=file_kind,
                            language=language,
                            status="read_error",
                            reason=f"Read error: {exc}",
                            size_bytes=st.st_size,
                            mtime_ns=st.st_mtime_ns,
                        )
                    )
                    warnings.append(f"Failed reading {rel_posix}: {exc}")
                    continue

                if has_nul and language not in BINARY_DOC_LANGUAGES:
                    results.append(
                        ScannedFile(
                            rel_path=rel_posix,
                            abs_path=str(abs_file),
                            extension=ext,
                            file_kind="binary",
                            language="unknown",
                            status="unsupported",
                            reason="Binary NUL bytes detected in text-like extension",
                            size_bytes=st.st_size,
                            mtime_ns=st.st_mtime_ns,
                            sha256=sha,
                        )
                    )
                    continue

                results.append(
                    ScannedFile(
                        rel_path=rel_posix,
                        abs_path=str(abs_file),
                        extension=ext,
                        file_kind=file_kind,
                        language=language,
                        status="supported",
                        reason="Indexed",
                        size_bytes=st.st_size,
                        mtime_ns=st.st_mtime_ns,
                        sha256=sha,
                        line_count=0 if language in BINARY_DOC_LANGUAGES else lines,
                    )
                )

        return results, warnings

    @staticmethod
    def compute_diff(
        current_files: list[ScannedFile],
        previous_hashes: dict[str, tuple[str | None, str]],
    ) -> WorkspaceScanDiff:
        """Compare scanned files against {rel_path: (sha256, status)} from prior snapshot."""
        current_map = {f.rel_path: f for f in current_files}
        diff = WorkspaceScanDiff()

        for path, item in current_map.items():
            if path not in previous_hashes:
                diff.added.append(path)
            else:
                prev_hash, prev_status = previous_hashes[path]
                if item.sha256 != prev_hash or item.status != prev_status:
                    diff.modified.append(path)
                else:
                    diff.unchanged.append(path)

        for prev_path in sorted(previous_hashes.keys()):
            if prev_path not in current_map:
                diff.deleted.append(prev_path)

        return diff
