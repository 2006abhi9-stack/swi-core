"""Optional Gemini Explanation Mode for existing SWI Strategist investigations.

Strict separation guarantees:
- Read-only with respect to workspace files, published snapshots, knowledge graphs, and original QA reports.
- Never modifies or replaces deterministic findings; stores commentary separately in `qa_explanations`.
- Sends only the selected investigation report, verified/inferred/unknown claims, and bounded excerpts of cited files.
- Never silently falls back to deterministic prose or another LLM provider when Explain Mode fails.
"""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path
from typing import Any

from swi.config import SWISettings
from swi.connector.scanner import read_file_line_range
from swi.knowledge.store import KnowledgeStore
from swi.models import (
    ExplanationAction,
    ExplanationCitation,
    ExplanationStyle,
    QaExplanationRecord,
    utc_now_iso,
)
from swi.providers.adapters import validate_structured_json
from swi.providers.base import ProviderError
from swi.providers.router import ProviderRouter


EXPLAIN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "explanation_markdown": {"type": "string"},
        "analogy_or_example": {"type": "string"},
        "verified_points": {"type": "array", "items": {"type": "string"}},
        "inferred_points": {"type": "array", "items": {"type": "string"}},
        "unknown_points": {"type": "array", "items": {"type": "string"}},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "line_start": {"type": "integer"},
                    "line_end": {"type": "integer"},
                    "note": {"type": "string"},
                },
                "required": ["file_path"],
            },
        },
    },
    "required": [
        "explanation_markdown",
        "verified_points",
        "inferred_points",
        "unknown_points",
        "citations",
    ],
}

_BACKTICK_FILE_RE = re.compile(r"`([A-Za-z0-9_./\\-]+\.[A-Za-z0-9]{1,8})(?::L(\d+)(?:-L?(\d+))?)?`")
_KEY_PARAM_RE = re.compile(r"([?&]key=)[^&\s]+", re.IGNORECASE)


def _sanitize_error_text(msg: str) -> str:
    cleaned = _KEY_PARAM_RE.sub(r"\1[REDACTED]", msg.strip())
    return cleaned[:600]


def _normalize_rel_path(path_str: str) -> str:
    return path_str.strip().replace("\\", "/").lstrip("./")


def _extract_report_sections(answer_markdown: str, target_section: str) -> str:
    """Return bounded section slice when user asks about a specific report section."""
    if not target_section.strip():
        return answer_markdown[:6000]
    lines = answer_markdown.splitlines()
    captured: list[str] = []
    collecting = False
    needle = target_section.strip().lower()
    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("#"):
            heading_txt = stripped.lstrip("#").strip().lower()
            if needle in heading_txt:
                collecting = True
                captured.append(ln)
                continue
            if collecting:
                break
        elif collecting:
            captured.append(ln)
    if captured:
        return "\n".join(captured)[:3500]
    return answer_markdown[:6000]


class StrategistExplainer:
    """Generates user-triggered Gemini explanations strictly grounded in saved SWI investigation reports."""

    def __init__(self, settings: SWISettings, store: KnowledgeStore, router: ProviderRouter) -> None:
        self.settings = settings
        self.store = store
        self.router = router

    def explain(
        self,
        workspace_id: str,
        qa_id: int,
        *,
        action: ExplanationAction = "explain_result",
        style: ExplanationStyle = "simple",
        section_title: str = "",
        target_term: str = "",
        follow_up_question: str = "",
        parent_explanation_id: str | None = None,
    ) -> QaExplanationRecord:
        ws = self.store.get_workspace(workspace_id)
        if not ws:
            raise ValueError(f"Unknown workspace_id: {workspace_id}")

        qa_entry = self.store.get_qa_entry(qa_id)
        if not qa_entry or qa_entry.get("workspace_id") != workspace_id:
            raise ValueError(f"Unknown investigation record qa_id={qa_id} for workspace `{workspace_id}`.")

        answer = qa_entry["answer"]
        snapshot_id = qa_entry.get("snapshot_id") or answer.get("snapshot_id")
        root = Path(ws["root_path"])

        if action == "follow_up" and not follow_up_question.strip():
            raise ValueError("Follow-up clarification requires a non-empty `follow_up_question`.")
        if action in ("explain_term", "explain_function") and not (target_term.strip() or follow_up_question.strip()):
            raise ValueError(f"Action `{action}` requires a non-empty `target_term`.")
        if action == "explain_section" and not section_title.strip():
            raise ValueError("Action `explain_section` requires a `section_title`.")

        spec = self.router.config.resolve_task("explain_report")
        avail, avail_reason = self.router.is_available("explain_report")
        expl_id = f"exp_{uuid.uuid4().hex[:12]}"
        base_citations = self._collect_original_citations(answer)

        if not avail:
            err_msg = _sanitize_error_text(avail_reason)
            if self.store:
                self.store.log_llm_usage(
                    workspace_id=workspace_id,
                    task_type="explain_report",
                    provider=spec.provider or "none",
                    model=spec.model or "",
                    prompt_tokens=0,
                    completion_tokens=0,
                    latency_ms=0,
                    success=False,
                    error_message=err_msg,
                )
            record = QaExplanationRecord(
                explanation_id=expl_id,
                qa_id=qa_id,
                workspace_id=workspace_id,
                snapshot_id=snapshot_id,
                parent_explanation_id=parent_explanation_id,
                action=action,
                style=style,
                section_title=section_title.strip(),
                target_term=target_term.strip(),
                follow_up_question=follow_up_question.strip(),
                status="error",
                provider_used=spec.provider or "none",
                model_used=spec.model or "",
                citations=base_citations,
                error_message=err_msg,
            )
            self.store.save_qa_explanation(record.model_dump())
            return record

        prior_history = (
            self._collect_prior_thread(workspace_id, qa_id, parent_explanation_id)
            if action == "follow_up"
            else []
        )
        excerpts = self._collect_scoped_excerpts(
            root=root,
            snapshot_id=snapshot_id,
            answer=answer,
            target_term=target_term.strip(),
            follow_up_question=follow_up_question.strip(),
        )
        system_prompt = self._build_system_prompt(action=action, style=style)
        user_prompt = self._build_user_prompt(
            answer=answer,
            action=action,
            style=style,
            section_title=section_title.strip(),
            target_term=target_term.strip(),
            follow_up_question=follow_up_question.strip(),
            excerpts=excerpts,
            prior_history=prior_history,
        )

        t0 = time.perf_counter()
        try:
            resp = self.router.complete(
                workspace_id=workspace_id,
                task="explain_report",
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                response_json_schema=EXPLAIN_JSON_SCHEMA,
            )
            if resp is None:
                raise ProviderError("Explain Mode provider returned no response.")
            parsed = validate_structured_json(resp.parsed_json, EXPLAIN_JSON_SCHEMA)
            exp_md = str(parsed.get("explanation_markdown") or "").strip()
            if not exp_md:
                raise ProviderError("Gemini returned an empty `explanation_markdown` field.")

            analogy = str(parsed.get("analogy_or_example") or "").strip()
            verified_pts = [str(x).strip() for x in (parsed.get("verified_points") or []) if str(x).strip()]
            inferred_pts = [str(x).strip() for x in (parsed.get("inferred_points") or []) if str(x).strip()]
            unknown_pts = [str(x).strip() for x in (parsed.get("unknown_points") or []) if str(x).strip()]

            # Grounding & citation preservation checks against snapshot & original report
            merged_citations, unsupported = self._verify_and_merge_citations(
                snapshot_id=snapshot_id,
                base_citations=base_citations,
                raw_model_citations=parsed.get("citations") or [],
                text_blocks=[exp_md, *verified_pts],
            )
            if unsupported:
                for u in unsupported:
                    if u not in unknown_pts:
                        unknown_pts.append(u)

            record = QaExplanationRecord(
                explanation_id=expl_id,
                qa_id=qa_id,
                workspace_id=workspace_id,
                snapshot_id=snapshot_id,
                parent_explanation_id=parent_explanation_id,
                action=action,
                style=style,
                section_title=section_title.strip(),
                target_term=target_term.strip(),
                follow_up_question=follow_up_question.strip(),
                status="completed",
                provider_used=resp.provider,
                model_used=resp.model,
                explanation_markdown=exp_md,
                analogy_or_example=analogy,
                verified_points=verified_pts,
                inferred_points=inferred_pts,
                unknown_points=unknown_pts,
                citations=merged_citations,
                unsupported_claims_detected=unsupported,
                token_usage={
                    "prompt_tokens": int(resp.prompt_tokens),
                    "completion_tokens": int(resp.completion_tokens),
                    "thought_tokens": int(resp.thought_tokens),
                    "total_tokens": int(resp.prompt_tokens + resp.completion_tokens + resp.thought_tokens),
                },
                latency_ms=int(resp.latency_ms or (time.perf_counter() - t0) * 1000),
                error_message="",
            )
            self.store.save_qa_explanation(record.model_dump())
            return record
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            err_msg = _sanitize_error_text(str(exc))
            record = QaExplanationRecord(
                explanation_id=expl_id,
                qa_id=qa_id,
                workspace_id=workspace_id,
                snapshot_id=snapshot_id,
                parent_explanation_id=parent_explanation_id,
                action=action,
                style=style,
                section_title=section_title.strip(),
                target_term=target_term.strip(),
                follow_up_question=follow_up_question.strip(),
                status="error",
                provider_used=spec.provider or "gemini",
                model_used=spec.model or "",
                citations=base_citations,
                latency_ms=elapsed_ms,
                error_message=err_msg,
            )
            self.store.save_qa_explanation(record.model_dump())
            return record

    def _collect_original_citations(self, answer: dict[str, Any]) -> list[ExplanationCitation]:
        out: list[ExplanationCitation] = []
        seen: set[tuple[Any, ...]] = set()
        for ev in answer.get("evidence") or []:
            fp = _normalize_rel_path(str(ev.get("file_path") or ""))
            if not fp:
                continue
            ls = ev.get("line_start")
            le = ev.get("line_end")
            key = (fp, ls, le, ev.get("section"))
            if key in seen:
                continue
            seen.add(key)
            out.append(
                ExplanationCitation(
                    file_path=fp,
                    line_start=int(ls) if isinstance(ls, int) else None,
                    line_end=int(le) if isinstance(le, int) else None,
                    symbol_name=ev.get("symbol_name"),
                    page=ev.get("page"),
                    section=ev.get("section"),
                    note=str(ev.get("snippet") or "")[:140],
                    origin="original_report",
                    verified_in_snapshot=True,
                )
            )
        return out

    def _collect_prior_thread(
        self,
        workspace_id: str,
        qa_id: int,
        parent_explanation_id: str | None,
    ) -> list[dict[str, Any]]:
        all_exps = [
            e
            for e in self.store.list_qa_explanations(workspace_id, qa_id, limit=20)
            if e.get("status") == "completed"
        ]
        if parent_explanation_id:
            parent_item = next((e for e in all_exps if e.get("explanation_id") == parent_explanation_id), None)
            if parent_item:
                others = [e for e in all_exps if e.get("explanation_id") != parent_explanation_id][-2:]
                return [*others, parent_item]
        return all_exps[-3:]

    def _collect_scoped_excerpts(
        self,
        *,
        root: Path,
        snapshot_id: int | None,
        answer: dict[str, Any],
        target_term: str,
        follow_up_question: str,
    ) -> list[str]:
        """Collect ONLY bounded snippets of cited files/symbols needed for this explanation."""
        excerpts: list[str] = []
        seen_slices: set[tuple[str, int, int]] = set()
        focus_tokens = {
            tok
            for tok in re.findall(r"[A-Za-z0-9_./-]{3,}", f"{target_term} {follow_up_question}".lower())
        }

        # Rank citations matching target term / follow-up first, keeping strict cap
        ev_items = list(answer.get("evidence") or [])
        if focus_tokens:
            ev_items.sort(
                key=lambda ev: sum(
                    1
                    for t in focus_tokens
                    if t in f"{ev.get('file_path', '')} {ev.get('symbol_name', '')} {ev.get('snippet', '')}".lower()
                ),
                reverse=True,
            )

        snapshot_file_status: dict[str, str] = {}
        if snapshot_id is not None:
            snapshot_file_status = {f["rel_path"]: f["status"] for f in self.store.get_files(snapshot_id)}

        for ev in ev_items[:8]:
            fp = _normalize_rel_path(str(ev.get("file_path") or ""))
            if not fp:
                continue
            status = snapshot_file_status.get(fp, "supported")
            if status in ("excluded_secret", "excluded_ignored", "unsupported", "skipped_too_large"):
                continue
            ls = max(1, int(ev.get("line_start") or 1) - 2)
            le = min(ls + 34, int(ev.get("line_end") or ls) + 6)
            if (fp, ls, le) in seen_slices:
                continue
            seen_slices.add((fp, ls, le))
            try:
                content, a_s, a_e = read_file_line_range(root, fp, ls, le, self.settings.privacy)
                if content:
                    excerpts.append(f"### `{fp}:L{a_s}-L{a_e}`\n```\n{content[:1200]}\n```")
            except Exception:
                continue

        # Add at most 2 symbol-matched slices if term isn't already covered in evidence slices
        if snapshot_id is not None and len(excerpts) < 8 and focus_tokens:
            for sym in self.store.get_symbols(snapshot_id):
                hay = f"{sym['name']} {sym['qualified_name']} {sym['file_path']}".lower()
                if any(tok in hay for tok in focus_tokens):
                    fp = _normalize_rel_path(sym["file_path"])
                    if snapshot_file_status.get(fp) != "supported":
                        continue
                    ls = max(1, int(sym["line_start"]) - 1)
                    le = min(ls + 24, int(sym["line_end"]) + 3)
                    if (fp, ls, le) in seen_slices:
                        continue
                    seen_slices.add((fp, ls, le))
                    try:
                        content, a_s, a_e = read_file_line_range(root, fp, ls, le, self.settings.privacy)
                        if content:
                            excerpts.append(f"### `{fp}:L{a_s}-L{a_e}` ({sym['qualified_name']})\n```\n{content[:1000]}\n```")
                    except Exception:
                        continue
                    if len(excerpts) >= 8:
                        break
        return excerpts

    @staticmethod
    def _build_system_prompt(*, action: ExplanationAction, style: ExplanationStyle) -> str:
        if style == "simple":
            style_rule = (
                "BEGINNER-FRIENDLY SIMPLE MODE:\n"
                "- Explain the findings in plain, everyday language for someone who does not know programming.\n"
                "- DO NOT mention raw file paths (like `chronon.html` or `backend/main.py`), function or variable names "
                "(like `executeCommand` or `fetch`), HTTP verbs/URLs (`POST /api/...`), or unexplained technical acronyms "
                "(API, DOM, AST, JSON, HTTP, SQL, LLM, CORS, Flask) inside `explanation_markdown` or `analogy_or_example`.\n"
                "- Whenever you refer to a technical concept (like a server, database, or web request), briefly explain what it means "
                "in plain words the first time you mention it.\n"
                "- Connect the pieces into an easy-to-follow story focused on what the user sees and what the system does.\n"
                "- Always provide an everyday real-world analogy or concrete example in `analogy_or_example` clearly labeled as an analogy.\n"
                "- Keep exact technical file paths and line citations strictly inside `citations` and short factual `verified_points` so evidence remains verifiable without cluttering the simple narrative."
            )
        else:
            style_rule = (
                "DEVELOPER TECHNICAL MODE:\n"
                "- Write for a software developer: use precise engineering terminology, reference exact handlers, functions, modules, "
                "HTTP routes, protocols, payload keys, and `file:line` citations directly inside `explanation_markdown`.\n"
                "- Highlight static-vs-runtime boundaries, call chains, and edge cases.\n"
                "- Use `analogy_or_example` for a concise concrete trace or code-level walk-through when helpful."
            )
        action_rules = {
            "explain_result": "Explain the overall deterministic investigation report clearly and accurately.",
            "explain_section": "Focus on explaining the requested section of the deterministic report, what it means, and how its items connect.",
            "explain_term": "Explain the requested technical term in simple/appropriate words and relate it specifically to how this report uses it (or state if absent).",
            "why_verified": "Explain why SWI marked specific relationships as Verified versus Inferred or Unknown, citing the direct static code/DOM/config proof.",
            "explain_function": "Explain what the requested function/symbol does strictly from the provided investigation facts and source slice; state missing info if not evidenced.",
            "simple_analogy": "Provide a clear real-world analogy mapping how the components in this report interact, while strictly separating metaphor from verified source facts.",
            "step_by_step_flow": "Walk through the execution flow step by step from start to response, separating verified steps from inferred/unverified steps.",
            "follow_up": "Answer the user's follow-up clarification question using ONLY this report's evidence, source slices, and prior explanation context.",
        }
        return (
            "You are Explain Mode (Google Gemini) in Strategic Workspace Intelligence (SWI).\n"
            "CRITICAL GROUNDING RULES:\n"
            "1. SWI's deterministic investigation report is the source of structural truth. Do NOT rewrite, contradict, or invent connections missing from the report.\n"
            "2. NEVER fabricate files, symbols, endpoints, database queries, or control flow. If evidence is insufficient to answer a follow-up or detail, state that gap explicitly under `unknown_points` and say you cannot confirm it from the available evidence.\n"
            "3. Strictly separate `verified_points` (directly observed in the report/evidence), `inferred_points` (interpretations or analogies), and `unknown_points` (gaps, limitations, unsupported files, unverified claims).\n"
            "4. Preserve exact citations (`file_path`, `line_start`, `line_end`) inside `citations` from the report/excerpts.\n"
            f"5. Audience Style ({style}): {style_rule}\n"
            f"6. Task ({action}): {action_rules[action]}\n"
            "Return valid JSON matching the required schema."
        )

    @staticmethod
    def _build_user_prompt(
        *,
        answer: dict[str, Any],
        action: ExplanationAction,
        style: ExplanationStyle,
        section_title: str,
        target_term: str,
        follow_up_question: str,
        excerpts: list[str],
        prior_history: list[dict[str, Any]],
    ) -> str:
        verified = answer.get("verified_facts") or []
        inferred = answer.get("inferred_conclusions") or []
        unknowns = answer.get("unknowns") or []
        report_slice = _extract_report_sections(str(answer.get("answer_markdown") or ""), section_title)

        blocks: list[str] = [
            f"## Original Investigation Context\n"
            f"- Original Question: {answer.get('question', '')}\n"
            f"- Intent: {answer.get('intent', '')}\n"
            f"- Explanation Action: {action} (style={style})",
        ]
        if section_title:
            blocks.append(f"- Requested Section: {section_title}")
        if target_term:
            blocks.append(f"- Requested Term / Function: {target_term}")
        if follow_up_question:
            blocks.append(f"- Follow-Up Question: {follow_up_question}")

        blocks.append("## Deterministic Report Content\n" + (report_slice or "(Empty report)"))
        blocks.append(
            "## Deterministic Verified Facts\n"
            + ("\n".join(f"- {v.get('statement', '')}" for v in verified[:20]) or "- None")
        )
        blocks.append(
            "## Deterministic Inferred Conclusions\n"
            + ("\n".join(f"- [{c.get('status', 'inferred')}] {c.get('statement', '')}" for c in inferred[:16]) or "- None")
        )
        blocks.append(
            "## Deterministic Unknowns & Limitations\n"
            + ("\n".join(f"- {u}" for u in unknowns[:16]) or "- None")
        )
        ev_lines = [
            f"- {ev.get('file_path', '')}:L{ev.get('line_start') or '?'}"
            + (f" ({ev.get('symbol_name')})" if ev.get("symbol_name") else "")
            for ev in (answer.get("evidence") or [])[:12]
        ]
        blocks.append("## Existing Citations\n" + ("\n".join(ev_lines) or "- None"))
        blocks.append("## Relevant Cited Source Excerpts\n" + ("\n\n".join(excerpts) or "(No source excerpts available for this query)"))

        if prior_history:
            prev_lines = []
            for p in prior_history[-3:]:
                q_lbl = p.get("follow_up_question") or p.get("target_term") or p.get("section_title") or p.get("action")
                prev_lines.append(f"- [{p.get('action')}/{p.get('style')}] ({q_lbl}): {str(p.get('explanation_markdown') or '')[:550]}")
            blocks.append("## Prior Explanation Context (for follow-up continuity)\n" + "\n".join(prev_lines))

        return "\n\n".join(blocks)

    def _verify_and_merge_citations(
        self,
        *,
        snapshot_id: int | None,
        base_citations: list[ExplanationCitation],
        raw_model_citations: list[Any],
        text_blocks: list[str],
    ) -> tuple[list[ExplanationCitation], list[str]]:
        """Preserve original report citations and audit Gemini-referenced file paths/lines."""
        snapshot_files: dict[str, dict[str, Any]] = {}
        if snapshot_id is not None:
            snapshot_files = {_normalize_rel_path(f["rel_path"]): f for f in self.store.get_files(snapshot_id)}
        base_paths = {c.file_path for c in base_citations}

        merged: list[ExplanationCitation] = list(base_citations)
        seen: set[tuple[str, int | None, int | None, str]] = {
            (c.file_path, c.line_start, c.line_end, c.origin) for c in base_citations
        }
        unsupported: list[str] = []

        def _is_valid_path_and_line(fp: str, ls: int | None) -> tuple[bool, str]:
            norm = _normalize_rel_path(fp)
            if not norm:
                return False, "Empty file_path citation."
            if norm not in snapshot_files and norm not in base_paths:
                return False, f"Gemini cited `{norm}`, which does not appear in the snapshot or original report."
            fmeta = snapshot_files.get(norm)
            if fmeta and fmeta.get("status") == "excluded_secret":
                return False, f"Gemini cited excluded secret path `{norm}`."
            if fmeta and isinstance(ls, int) and fmeta.get("line_count", 0) > 0:
                if ls < 1 or ls > int(fmeta["line_count"]) + 5:
                    return False, f"Gemini cited `{norm}:L{ls}`, beyond indexed file length ({fmeta['line_count']} lines)."
            return True, ""

        for raw in raw_model_citations:
            if not isinstance(raw, dict):
                continue
            fp = _normalize_rel_path(str(raw.get("file_path") or ""))
            if not fp:
                continue
            raw_ls = raw.get("line_start")
            raw_le = raw.get("line_end")
            ls = int(raw_ls) if isinstance(raw_ls, int) else None
            le = int(raw_le) if isinstance(raw_le, int) else None
            note = str(raw.get("note") or "")[:160]
            ok, reason = _is_valid_path_and_line(fp, ls)
            if not ok and reason not in unsupported:
                unsupported.append(reason)
            key = (fp, ls, le, "gemini_referenced")
            if key not in seen:
                seen.add(key)
                merged.append(
                    ExplanationCitation(
                        file_path=fp,
                        line_start=ls,
                        line_end=le,
                        note=note,
                        origin="gemini_referenced",
                        verified_in_snapshot=ok,
                    )
                )

        # Also check inline backtick file citations in verified/explanatory prose
        for blk in text_blocks:
            for m in _BACKTICK_FILE_RE.finditer(blk):
                fp = _normalize_rel_path(m.group(1))
                # Ignore dot-method/attribute expressions like app.py vs req.body or config.json
                if "/" not in fp and fp not in snapshot_files and fp not in base_paths:
                    # Only flag likely file references ending with common code/doc extensions
                    if not fp.endswith((".py", ".js", ".ts", ".jsx", ".tsx", ".html", ".css", ".sql", ".md", ".json", ".yaml", ".yml", ".c", ".java")):
                        continue
                ls = int(m.group(2)) if m.group(2) else None
                ok, reason = _is_valid_path_and_line(fp, ls)
                if not ok and reason not in unsupported:
                    unsupported.append(reason)

        return merged, unsupported
