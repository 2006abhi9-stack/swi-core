/**
 * SWI Architecture, Logical Modules & Structural Map Feature Renderer
 */

import { clearAndSet, el, statusBadge } from '../shared/dom.js';

export function renderArchitecture(container, data, onInspectEvidence) {
  if (!container) return;
  const cards = [];
  const summary = data.snapshot?.summary || {};

  // 1. Frameworks & Technologies
  const fwCard = el('section', 'section-card');
  fwCard.append(el('h2', 'cs-display-title', 'Detected Technologies & Evidence'));
  const fwList = summary.frameworks || [];
  if (fwList.length) {
    const grid = el('div', 'grid-2');
    for (const fw of fwList) {
      const box = el('div', 'panel-card');
      const head = el('div', 'card-header-row');
      head.append(el('strong', '', `${fw.name} (${fw.category})`), statusBadge(fw.status));
      box.append(head, el('p', 'muted', fw.usage_notes));
      const evRow = el('div', 'evidence-chips');
      for (const ev of (fw.evidence || []).slice(0, 3)) {
        const b = el('button', 'evidence-btn', `${ev.file_path}${ev.line_start ? `:L${ev.line_start}` : ''}`);
        b.type = 'button';
        b.addEventListener('click', () => onInspectEvidence(ev));
        evRow.append(b);
      }
      box.append(evRow);
      grid.append(box);
    }
    fwCard.append(grid);
  } else {
    fwCard.append(el('p', 'muted', 'No specific external frameworks detected from config or imports.'));
  }
  cards.push(fwCard);

  // 2. Logical Modules vs Physical Directories
  const modCard = el('section', 'section-card');
  modCard.append(
    el('h2', 'cs-display-title', 'Reconstructed Logical Modules (Independent of Folder Layout)'),
    el('p', 'muted cs-mono', `Physical directories (${(data.physical_dirs || []).length}): ${(data.physical_dirs || []).join(', ') || '—'}`),
  );
  const modGrid = el('div', 'grid-2');
  for (const mod of data.logical_modules || []) {
    const box = el('div', 'panel-card');
    const head = el('div', 'card-header-row');
    head.append(el('strong', '', mod.name), statusBadge(mod.status));
    box.append(
      head,
      el('p', 'small', mod.responsibility),
      el('p', 'muted cs-mono', `Files: ${(mod.files || []).join(', ')}`),
      el('p', 'muted', `Depends on modules: ${(mod.dependency_modules || []).join(', ') || 'None'}`),
    );
    modGrid.append(box);
  }
  modCard.append(modGrid);
  cards.push(modCard);

  // 3. API Routes, DB Models/Tables, React Components
  const compCard = el('section', 'section-card');
  compCard.append(el('h2', 'cs-display-title', 'Extracted API Routes, Database Entities & UI Components'));
  const tbl = el('table');
  const thead = el('thead');
  const hrow = el('tr');
  for (const col of ['Kind', 'Name / Signature', 'Location']) {
    const th = el('th', '', col);
    th.scope = 'col';
    hrow.append(th);
  }
  thead.append(hrow);
  const tbody = el('tbody');
  const keyEntities = [
    ...(data.api_routes || []),
    ...(data.db_entities || []),
    ...(data.react_components || []),
  ].slice(0, 60);
  for (const sym of keyEntities) {
    const tr = el('tr');
    const locBtn = el('button', 'evidence-btn', `${sym.file_path}:L${sym.line_start}`);
    locBtn.type = 'button';
    locBtn.addEventListener('click', () => onInspectEvidence(sym));
    const tdLoc = el('td');
    tdLoc.append(locBtn);
    tr.append(
      el('td', 'cs-mono', sym.kind),
      el('td', 'cs-mono', sym.signature || sym.qualified_name),
      tdLoc,
    );
    tbody.append(tr);
  }
  if (!keyEntities.length) {
    const tr = el('tr');
    const td = el('td', 'muted', 'No API routes, DB entities, or UI components extracted yet.');
    td.colSpan = 3;
    tr.append(td);
    tbody.append(tr);
  }
  tbl.append(thead, tbody);
  compCard.append(tbl);
  cards.push(compCard);

  // 4. Dependency Edges & Claims
  const claimsCard = el('section', 'section-card');
  claimsCard.append(
    el('h2', 'cs-display-title', `Knowledge Claims (${(data.claims || []).length}) & Cross-File Edges (${(data.dependency_edges || []).length})`),
  );
  for (const cl of (data.claims || []).slice(0, 20)) {
    const row = el('div', 'panel-card');
    const head = el('div', 'card-header-row');
    head.append(el('strong', '', cl.title), statusBadge(cl.status));
    row.append(head, el('p', 'small', cl.statement), el('span', 'muted cs-mono', `Source: ${cl.source}`));
    claimsCard.append(row);
  }
  cards.push(claimsCard);

  clearAndSet(container, cards);
}
