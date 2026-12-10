/**
 * SWI Versioned Snapshots & Knowledge Difference Reports Feature Renderer
 */

import { clearAndSet, el, statusBadge } from '../shared/dom.js';

function formatSnapshotVersions(snap) {
  const av = snap.analysis_versions || snap.summary?.analysis_versions || {};
  if (!av || !av.analysis_schema_version) {
    return 'legacy (unversioned)';
  }
  const fp = av.fingerprint ? `#${av.fingerprint} · ` : '';
  const extCount = av.extractors ? Object.keys(av.extractors).length : 0;
  return `${fp}schema ${av.analysis_schema_version} · scan ${av.scanner_version} · link ${av.linker_version} · ${extCount} ext`;
}

export function renderSnapshotsAndDiffs(container, data, onUpgradeWorkspace = null) {
  if (!container) return;
  const cards = [];

  if (data.snapshot_staleness?.is_stale) {
    const warnCard = el('section', 'section-card');
    const warnHead = el('div', 'card-header-row');
    warnHead.append(
      el('h3', 'cs-display-title', 'Analysis Version Update Available'),
      statusBadge('outdated'),
    );
    warnCard.append(warnHead);
    const reasonText = (data.snapshot_staleness.reasons || []).join(' ') || 'Active snapshot was produced by older analysis components.';
    warnCard.append(el('p', 'small', reasonText));
    if (typeof onUpgradeWorkspace === 'function') {
      const btn = el('button', 'btn primary', 'Re-Index Stale Snapshot');
      btn.type = 'button';
      btn.addEventListener('click', () => onUpgradeWorkspace());
      warnCard.append(btn);
    }
    cards.push(warnCard);
  }

  const snapCard = el('section', 'section-card');
  snapCard.append(el('h2', 'cs-display-title', 'Versioned Knowledge Snapshots'));
  const tbl = el('table');
  const thead = el('thead');
  const hr = el('tr');
  for (const c of ['Version', 'State', 'Parent', 'Analysis Version', 'Published At', 'Validation']) {
    const th = el('th', '', c);
    th.scope = 'col';
    hr.append(th);
  }
  thead.append(hr);

  const tbody = el('tbody');
  for (const s of data.snapshots || []) {
    const tr = el('tr');
    const isStale = Boolean(s.staleness?.is_stale);
    const valBadge = statusBadge(
      !s.validation?.passed ? 'outdated' : (isStale ? 'outdated' : 'verified'),
      !s.validation?.passed ? 'Invalid' : (s.staleness?.is_legacy ? 'Legacy' : (isStale ? 'Outdated' : 'Current')),
    );
    const tdVal = el('td');
    tdVal.append(valBadge);
    tr.append(
      el('td', 'cs-mono', `V${s.version_number} (#${s.snapshot_id})`),
      el('td', '', s.lifecycle_state),
      el('td', 'cs-mono', s.parent_snapshot_id ? `#${s.parent_snapshot_id}` : '—'),
      el('td', 'cs-mono small', formatSnapshotVersions(s)),
      el('td', 'cs-mono', s.published_at || s.created_at),
      tdVal,
    );
    tbody.append(tr);
  }
  if (!(data.snapshots || []).length) {
    const tr = el('tr');
    const td = el('td', 'muted', 'No snapshots created yet.');
    td.colSpan = 6;
    tr.append(td);
    tbody.append(tr);
  }
  tbl.append(thead, tbody);
  snapCard.append(tbl);
  cards.push(snapCard);

  const diffCard = el('section', 'section-card');
  diffCard.append(el('h2', 'cs-display-title', 'Knowledge Difference Reports'));
  if (!(data.diffs || []).length) {
    diffCard.append(
      el('p', 'muted', 'Modify a file in the workspace and click "Re-scan & Diff" to generate a Knowledge Difference Report.'),
    );
  } else {
    for (const d of data.diffs) {
      const det = el('details');
      det.open = true;
      det.append(
        el('summary', 'cs-mono', `Snapshot #${d.from_snapshot_id ?? '?'} → #${d.to_snapshot_id} (${d.created_at})`),
        el(
          'p',
          'small',
          `Files added: ${d.files_added.join(', ') || 'none'} | Modified: ${d.files_modified.join(', ') || 'none'} | Deleted: ${d.files_deleted.join(', ') || 'none'}`,
        ),
        el(
          'p',
          'small cs-mono',
          `Components added: ${d.components_added.length}, modified: ${d.components_modified.length}, removed: ${d.components_removed.length}`,
        ),
        el(
          'p',
          'small cs-mono',
          `Relationships added: ${d.relationships_added.length}, removed: ${d.relationships_removed.length}`,
        ),
        el(
          'p',
          'small',
          `Affected downstream dependencies: ${d.affected_dependencies.map((x) => `${x.dependent_file} ← ${x.changed_dependency}`).join('; ') || 'none'}`,
        ),
        el(
          'p',
          'small',
          `Outdated documentation: ${d.outdated_documentation.map((x) => x.doc_file).join(', ') || 'none'}`,
        ),
        el(
          'p',
          'small',
          `Invalidated conclusions: ${d.invalidated_conclusions.map((x) => x.title).join('; ') || 'none'}`,
        ),
        el('p', 'muted', `Uncertainties: ${(d.uncertainties || []).join(' ') || 'None'}`),
      );
      diffCard.append(det);
    }
  }
  cards.push(diffCard);

  clearAndSet(container, cards);
}
