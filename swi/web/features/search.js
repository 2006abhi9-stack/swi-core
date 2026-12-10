/**
 * SWI Hybrid Lexical (FTS5) + Vector Search Feature Renderer
 */

import { clearAndSet, el } from '../shared/dom.js';

export function renderSearchResults(container, data, onInspectEvidence) {
  if (!container) return;
  const blocks = [];

  if (data.embedding_error) {
    const errCard = el('div', 'section-card');
    errCard.append(
      el('p', 'badge badge-outdated swi-inline-alert', `⚠ Embedding Error (lexical results shown): ${data.embedding_error}`),
    );
    blocks.push(errCard);
  }

  const symCard = el('section', 'section-card');
  symCard.append(el('h2', 'cs-display-title', `Matching Symbols (${(data.symbols || []).length})`));
  if (!(data.symbols || []).length) {
    symCard.append(el('p', 'muted', 'No symbol matches found for this query.'));
  }
  for (const s of data.symbols || []) {
    const row = el('div', 'card-header-row swi-result-row');
    const btn = el('button', 'evidence-btn', `${s.file_path}:L${s.line_start}`);
    btn.type = 'button';
    btn.addEventListener('click', () => onInspectEvidence(s));
    row.append(
      el('span', 'cs-mono small', `${s.kind} ${s.qualified_name} — ${s.signature}`),
      btn,
    );
    symCard.append(row);
  }
  blocks.push(symCard);

  const chunkCard = el('section', 'section-card');
  chunkCard.append(el('h2', 'cs-display-title', `Hybrid Text + Vector Chunks (${(data.chunks || []).length})`));
  if (!(data.chunks || []).length) {
    chunkCard.append(el('p', 'muted', 'No matching chunks found for this query.'));
  }
  for (const c of data.chunks || []) {
    const box = el('div', 'panel-card');
    const head = el('div', 'card-header-row');
    const btn = el(
      'button',
      'evidence-btn',
      `${c.file_path}${c.line_start ? `:L${c.line_start}` : c.page ? ` p.${c.page}` : ''}`,
    );
    btn.type = 'button';
    btn.addEventListener('click', () => onInspectEvidence(c));
    head.append(el('span', 'badge badge-neutral cs-mono', `${c.match_mode} (${c.score})`), btn);
    box.append(head, el('pre', 'swi-chunk-pre cs-mono', (c.content || '').slice(0, 380)));
    chunkCard.append(box);
  }
  blocks.push(chunkCard);

  clearAndSet(container, blocks);
}
