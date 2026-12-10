/**
 * SWI Privacy Exclusions, Unsupported Files & Warnings Feature Renderer
 */

import { clearAndSet, el, statusBadge } from '../shared/dom.js';

export function renderDiagnostics(container, files, overview) {
  if (!container) return;
  const nodes = [];
  const excluded = files.filter((f) => f.status === 'excluded_secret' || f.status === 'excluded_ignored');
  const unsupported = files.filter(
    (f) => f.status === 'unsupported' || f.status === 'skipped_too_large' || f.status === 'read_error',
  );
  const jobWarnings = (overview?.jobs || []).flatMap((j) => j.warnings || []);
  const fileWarnings = files.flatMap((f) => (f.warnings || []).map((w) => `${f.rel_path}: ${w}`));
  const allWarnings = [...new Set([...jobWarnings, ...fileWarnings])];

  const privCard = el('section', 'section-card');
  privCard.append(el('h2', 'cs-display-title', `Privacy-Excluded Files (${excluded.length})`));
  if (excluded.length) {
    const ul = el('ul', 'compact-list');
    for (const f of excluded) {
      const li = el('li', 'swi-diag-row');
      li.append(statusBadge(f.status), el('span', 'cs-mono small', ` ${f.rel_path} — ${f.reason}`));
      ul.append(li);
    }
    privCard.append(ul);
  } else {
    privCard.append(el('p', 'muted', 'No secret or ignored files encountered in scanned directory.'));
  }
  nodes.push(privCard);

  const unsupCard = el('section', 'section-card');
  unsupCard.append(el('h2', 'cs-display-title', `Unsupported / Skipped Files (${unsupported.length})`));
  if (unsupported.length) {
    const ul = el('ul', 'compact-list');
    for (const f of unsupported) {
      const li = el('li', 'swi-diag-row');
      li.append(statusBadge(f.status), el('span', 'cs-mono small', ` ${f.rel_path} — ${f.reason}`));
      ul.append(li);
    }
    unsupCard.append(ul);
  } else {
    unsupCard.append(el('p', 'muted', 'All discovered files were supported and within size boundaries.'));
  }
  nodes.push(unsupCard);

  const warnCard = el('section', 'section-card');
  warnCard.append(el('h2', 'cs-display-title', `Processing Warnings & Errors (${allWarnings.length})`));
  if (allWarnings.length) {
    const ul = el('ul', 'compact-list');
    for (const w of allWarnings) ul.append(el('li', 'cs-mono small', w));
    warnCard.append(ul);
  } else {
    warnCard.append(el('p', 'muted', 'No parser warnings or errors recorded.'));
  }
  nodes.push(warnCard);

  clearAndSet(container, nodes);
}
