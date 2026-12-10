/**
 * SWI Workspace Overview, File Explorer & Evidence Source Inspector
 */

import { clearAndSet, el, statusBadge } from '../shared/dom.js';
import { swiApi } from '../services/swi-api.js';

export function renderOverviewKpis(kpiContainer, overview) {
  if (!kpiContainer) return;
  if (!overview || !overview.snapshot) {
    clearAndSet(kpiContainer, [
      el('div', 'swi-kpi-pill', 'Add or select a workspace folder to begin'),
    ]);
    return;
  }

  const snap = overview.snapshot;
  const counts = overview.claims_counts || {};
  const usage = overview.usage || {};
  const summary = snap.summary || {};
  const indexedCount = summary.file_statuses?.supported ?? summary.supported_count;

  const items = [
    { label: 'Verified Claims', value: String(counts.verified ?? 0), tone: 'ok' },
    { label: 'Inferred', value: String(counts.inferred ?? 0), tone: 'info' },
    { label: 'Unknown / Gaps', value: String(counts.unknown ?? 0), tone: 'warn' },
    { label: 'Files Indexed', value: String(indexedCount ?? '—'), tone: 'neutral' },
    { label: 'Snapshot', value: `V${snap.version_number}`, tone: 'info' },
    { label: 'LLM Tokens', value: String(usage.total_tokens ?? 0), tone: 'neutral' },
  ];

  const cards = items.map((item) => {
    const box = el('div', `swi-kpi-card swi-kpi-${item.tone}`);
    box.append(
      el('span', 'swi-kpi-label', item.label),
      el('strong', 'swi-kpi-value cs-mono', item.value),
    );
    return box;
  });

  clearAndSet(kpiContainer, cards);
}

export function renderFileExplorer(els, files, onInspectFile) {
  const q = els.fileFilterInput.value.trim().toLowerCase();
  const filtered = files.filter((f) => {
    if (!q) return true;
    return (
      f.rel_path.toLowerCase().includes(q) ||
      f.language.toLowerCase().includes(q) ||
      f.status.toLowerCase().includes(q)
    );
  });

  els.fileCountsLabel.textContent = `${filtered.length} / ${files.length}`;
  const nodes = filtered.map((f) => {
    const li = el('li');
    const btn = el('button', 'file-item-btn');
    btn.type = 'button';
    const pathSpan = el('span', 'file-path-text cs-mono', f.rel_path);
    const metaBadge = f.status === 'supported'
      ? el('span', 'badge badge-neutral', `${f.language}${f.symbols?.length ? ` · ${f.symbols.length}` : ''}`)
      : statusBadge(f.status);
    btn.append(pathSpan, metaBadge);
    btn.addEventListener('click', () => onInspectFile(f));
    li.append(btn);
    return li;
  });
  clearAndSet(els.fileTreeList, nodes);
}

export async function inspectWorkspaceFile(els, workspaceId, fileObj, lineStart = 1, lineEnd = 180) {
  if (!workspaceId || !fileObj) return;
  els.evTitle.textContent = fileObj.rel_path;
  els.evBadge.textContent = `${fileObj.language} · ${fileObj.status}`;

  const symBadges = (fileObj.symbols || []).slice(0, 12).map((s) =>
    el('span', 'badge badge-neutral cs-mono', `${s.kind}: ${s.name} (L${s.line_start})`)
  );
  clearAndSet(els.evMeta, symBadges);

  if (fileObj.status !== 'supported') {
    els.evCode.textContent = `Content not loaded: ${fileObj.reason || fileObj.status}`;
    return;
  }

  if (fileObj.language === 'pdf' || fileObj.language === 'docx') {
    const searchRes = await swiApi.searchWorkspace(workspaceId, fileObj.rel_path);
    const matching = (searchRes.chunks || []).filter((c) => c.file_path === fileObj.rel_path);
    els.evCode.textContent = matching.length
      ? matching.map((c) => `--- ${c.section || 'Section'} ---\n${c.content}`).join('\n\n')
      : 'Binary document indexed (no text preview chunks available).';
    return;
  }

  try {
    const res = await swiApi.getFileContent(workspaceId, fileObj.rel_path, lineStart, lineEnd);
    els.evBadge.textContent = `L${res.line_start}–L${res.line_end}`;
    els.evCode.textContent = res.content || '(Empty file)';
  } catch (err) {
    els.evCode.textContent = `Cannot view file: ${err.message}`;
  }
}
