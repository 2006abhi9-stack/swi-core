/**
 * SWI Workspace Organization Intelligence Feature Renderer
 * Provides all 10 interactive views in the Conscious design system:
 * 1. Organization Overview, 2. Structural Findings, 3. Logical Component Groups,
 * 4. Current Folder Tree, 5. Proposed Folder Tree, 6. File Movement Plan,
 * 7. Dependency Impact Analysis, 8. Review and Approval,
 * 9. Execution Progress, 10. Organization Results and Rollback.
 */

import { clearAndSet, el, statusBadge } from '../shared/dom.js';

const ORG_VIEWS = [
  { id: 'overview', label: '1. Overview' },
  { id: 'findings', label: '2. Findings' },
  { id: 'groups', label: '3. Logical Groups' },
  { id: 'current-tree', label: '4. Current Tree' },
  { id: 'proposed-tree', label: '5. Proposed Tree' },
  { id: 'moves', label: '6. Movement Plan' },
  { id: 'dependencies', label: '7. Dependencies' },
  { id: 'approval', label: '8. Review & Approve' },
  { id: 'progress', label: '9. Execution Progress' },
  { id: 'results', label: '10. Results & Rollback' },
];

const SEVERITY_BADGE = {
  critical: 'badge-error',
  high: 'badge-warn',
  medium: 'badge-inferred',
  low: 'badge-neutral',
  informational: 'badge-verified',
};

const RISK_BADGE = {
  blocked: 'badge-error',
  high: 'badge-warn',
  medium: 'badge-inferred',
  low: 'badge-verified',
};

function makeResponsiveTable(captionText, captionId, columns, rows) {
  const wrap = el('div', 'org-table-wrap cs-scroller');
  wrap.tabIndex = 0;
  wrap.setAttribute('role', 'region');
  wrap.setAttribute('aria-labelledby', captionId);

  const tbl = el('table', 'org-table');
  columns.forEach((col, i) => {
    tbl.style.setProperty(`--label-${i + 1}`, `"${String(col).replaceAll('"', '\\"')}"`);
  });

  const cap = el('caption', 'org-table-caption', captionText);
  cap.id = captionId;

  const thead = el('thead');
  const hrow = el('tr');
  for (const col of columns) {
    const th = el('th', '', col);
    th.scope = 'col';
    hrow.append(th);
  }
  thead.append(hrow);

  const tbody = el('tbody');
  if (!rows.length) {
    const tr = el('tr');
    const td = el('td', 'muted', 'No items recorded.');
    td.colSpan = columns.length;
    tr.append(td);
    tbody.append(tr);
  } else {
    for (const r of rows) {
      tbody.append(r);
    }
  }

  tbl.append(cap, thead, tbody);
  wrap.append(tbl);
  return wrap;
}

function renderTreeNode(node, isProposed, onInspectPath) {
  if (!node) return el('p', 'muted', 'No folder tree available.');
  if (node.kind === 'file') {
    const li = el('li', 'org-tree-file');
    const btn = el('button', 'file-item-btn');
    btn.type = 'button';
    const label = el('span', 'file-path-text cs-mono', node.name);
    const meta = el('span', 'org-tree-meta');
    if (node.role) meta.append(el('span', 'badge badge-neutral', node.role));
    if (isProposed && node.moved_from) {
      meta.append(el('span', 'badge badge-inferred cs-mono', `<- ${node.moved_from}`));
    }
    btn.append(label, meta);
    btn.addEventListener('click', () => onInspectPath(isProposed && node.moved_from ? node.moved_from : node.path));
    li.append(btn);
    return li;
  }

  const det = el('details', 'org-tree-dir');
  det.open = true;
  const sum = el('summary', 'org-tree-summary cs-mono');
  const title = el('span', '', node.path === '.' ? './ (workspace root)' : `${node.name}/`);
  const badge = node.is_empty
    ? el('span', 'badge badge-warn', 'empty')
    : el('span', 'badge badge-neutral cs-mono', `${node.file_count} file(s)`);
  sum.append(title, badge);
  det.append(sum);

  const ul = el('ul', 'org-tree-list');
  for (const ch of node.children || []) {
    if (ch.kind === 'dir') {
      const li = el('li', 'org-tree-branch');
      li.append(renderTreeNode(ch, isProposed, onInspectPath));
      ul.append(li);
    } else {
      ul.append(renderTreeNode(ch, isProposed, onInspectPath));
    }
  }
  det.append(ul);
  return det;
}

export function renderOrganizationPanel(container, orgState, handlers) {
  if (!container) return;

  const {
    workspaceId,
    data,
    activeView = 'overview',
    findingFilter = 'all',
    useLlm = false,
    includeRefUpdates = true,
    runTestsAfter = false,
    draftDecisions = {},
    isBusy = false,
    busyLabel = '',
  } = orgState;

  if (!workspaceId) {
    clearAndSet(container, [
      el('p', 'empty-state', 'Select and scan a workspace folder first to analyze workspace organization.'),
    ]);
    return;
  }

  const assessment = data?.assessment || null;
  const plan = data?.plan || null;
  const journals = data?.journals || [];
  const latestJournalEntry = journals[0] || null;
  const latestJournal = latestJournalEntry?.journal || null;
  const latestReport = latestJournalEntry?.report || null;
  const interrupted = data?.interrupted_journals || [];

  const nodes = [];

  // 1) Top Action Header & Explicit Execution-State Banner
  const headerCard = el('section', 'section-card org-header-card');
  const headerTop = el('div', 'card-header-row');
  const titleWrap = el('div', 'org-title-group');
  titleWrap.append(
    el('h2', 'cs-display-title', 'Workspace Organization Intelligence'),
    el('p', 'muted small', 'Read-only structural analysis vs. explicitly approved & journaled file organization.'),
  );

  const statusCluster = el('div', 'org-status-cluster');
  if (latestJournal?.status === 'interrupted') {
    statusCluster.append(el('span', 'badge badge-error', 'Interrupted Operation · Recovery Needed'));
  } else if (latestJournal?.status === 'failed_validation') {
    statusCluster.append(el('span', 'badge badge-error', 'Validation Failed · Rollback Available'));
  } else if (assessment?.executed || latestJournal?.status === 'completed') {
    statusCluster.append(el('span', 'badge badge-verified', 'Executed · Changes Applied'));
  } else if (plan?.preflight_passed) {
    statusCluster.append(el('span', 'badge badge-inferred', 'Plan Validated · Not Yet Executed'));
  } else if (assessment) {
    statusCluster.append(el('span', 'badge badge-inferred', 'Read-Only Assessment · No Files Modified'));
  } else {
    statusCluster.append(el('span', 'badge badge-neutral', 'Not Analyzed Yet'));
  }
  headerTop.append(titleWrap, statusCluster);

  const controlsRow = el('div', 'org-controls-row');
  const btnAnalyze = el('button', 'btn primary', isBusy ? (busyLabel || 'Working...') : 'Analyze Organization (Read-Only)');
  btnAnalyze.type = 'button';
  btnAnalyze.disabled = isBusy;
  btnAnalyze.addEventListener('click', () => handlers.onAnalyze());

  const llmWrap = el('label', 'org-inline-check');
  llmWrap.htmlFor = 'org-use-llm-check';
  const llmCheck = document.createElement('input');
  llmCheck.type = 'checkbox';
  llmCheck.id = 'org-use-llm-check';
  llmCheck.checked = Boolean(useLlm);
  llmCheck.addEventListener('change', () => handlers.onToggleOption({ useLlm: llmCheck.checked }));
  llmWrap.append(llmCheck, el('span', 'small', 'Optional LLM hints for uncertain files'));

  controlsRow.append(btnAnalyze, llmWrap);

  if (assessment) {
    const btnAcceptMoves = el('button', 'btn subtle-sky', 'Accept Recommended Moves');
    btnAcceptMoves.type = 'button';
    btnAcceptMoves.disabled = isBusy;
    btnAcceptMoves.addEventListener('click', () => handlers.onAcceptRecommended());

    const btnKeepStructure = el('button', 'btn', 'Keep Existing Structure (Reject All)');
    btnKeepStructure.type = 'button';
    btnKeepStructure.disabled = isBusy;
    btnKeepStructure.addEventListener('click', () => handlers.onKeepExisting());

    controlsRow.append(btnAcceptMoves, btnKeepStructure);
  }
  headerCard.append(headerTop, controlsRow);

  if (interrupted.length) {
    const recAlert = el('div', 'panel-card org-recovery-banner');
    const j0 = interrupted[0];
    recAlert.append(
      el('strong', '', `Interrupted operation detected (${j0.journal_id})`),
      el('p', 'small muted', 'A previous organization execution did not finish cleanly. Recover or roll back before running another change.'),
    );
    const btnRecover = el('button', 'btn primary', 'Roll Back Interrupted Journal');
    btnRecover.type = 'button';
    btnRecover.disabled = isBusy;
    btnRecover.addEventListener('click', () => handlers.onRequestRollback(j0.journal_id));
    recAlert.append(btnRecover);
    headerCard.append(recAlert);
  }

  nodes.push(headerCard);

  if (!assessment) {
    nodes.push(
      el(
        'p',
        'empty-state',
        'Click "Analyze Organization (Read-Only)" above to inspect folder structure, logical components, dependency risks, duplicates, and safe relocation options without changing any files.',
      ),
    );
    clearAndSet(container, nodes);
    return;
  }

  // 2) Single-Row Scrollable Accessible Sub-Tablist across all 10 Views
  const nav = el('nav', 'org-subnav');
  nav.setAttribute('aria-label', 'Workspace Organization Views');
  const subTablist = el('div', 'tablist org-subtablist');
  subTablist.setAttribute('role', 'tablist');
  subTablist.setAttribute('aria-label', 'Organization Sections');

  const subTabs = [];
  for (const v of ORG_VIEWS) {
    const btn = el('button', 'org-subtab-btn', v.label);
    btn.type = 'button';
    btn.id = `org-tab-${v.id}`;
    btn.setAttribute('role', 'tab');
    const selected = activeView === v.id;
    btn.setAttribute('aria-selected', String(selected));
    btn.tabIndex = selected ? 0 : -1;
    btn.dataset.orgView = v.id;
    btn.addEventListener('click', () => handlers.onSelectView(v.id));
    btn.addEventListener('keydown', (event) => {
      const idx = subTabs.indexOf(btn);
      let next = null;
      if (event.key === 'ArrowRight') next = subTabs[(idx + 1) % subTabs.length];
      else if (event.key === 'ArrowLeft') next = subTabs[(idx - 1 + subTabs.length) % subTabs.length];
      else if (event.key === 'Home') next = subTabs[0];
      else if (event.key === 'End') next = subTabs[subTabs.length - 1];
      if (next) {
        event.preventDefault();
        handlers.onSelectView(next.dataset.orgView, true);
      }
    });
    subTabs.push(btn);
    subTablist.append(btn);
  }
  nav.append(subTablist);
  nodes.push(nav);

  // 3) Render Active Sub-View Panel
  const viewPanel = el('div', 'org-view-panel');
  viewPanel.setAttribute('role', 'tabpanel');
  viewPanel.setAttribute('aria-labelledby', `org-tab-${activeView}`);
  viewPanel.tabIndex = 0;

  if (activeView === 'overview') {
    viewPanel.append(...renderOverviewView(assessment, handlers));
  } else if (activeView === 'findings') {
    viewPanel.append(...renderFindingsView(assessment, findingFilter, handlers));
  } else if (activeView === 'groups') {
    viewPanel.append(...renderGroupsView(assessment, handlers.onInspectPath));
  } else if (activeView === 'current-tree') {
    const card = el('section', 'section-card');
    card.append(
      el('h3', 'cs-display-title', '4. Current Physical Folder Tree'),
      el('p', 'muted small', 'Actual directory layout currently on disk (read-only view). Click any file to inspect its lines.'),
      renderTreeNode(assessment.current_tree, false, handlers.onInspectPath),
    );
    viewPanel.append(card);
  } else if (activeView === 'proposed-tree') {
    const card = el('section', 'section-card');
    const head = el('div', 'card-header-row');
    head.append(
      el('h3', 'cs-display-title', '5. Proposed Target Folder Tree'),
      el('span', 'badge badge-inferred', assessment.executed ? 'Executed State' : 'Preview Only — Not Executed'),
    );
    card.append(
      head,
      el('p', 'muted small', 'Reflects current recommendations plus your accepted, modified, or rejected choices.'),
      renderTreeNode(assessment.proposed_tree, true, handlers.onInspectPath),
    );
    viewPanel.append(card);
  } else if (activeView === 'moves') {
    viewPanel.append(...renderMovesView(assessment, draftDecisions, isBusy, handlers));
  } else if (activeView === 'dependencies') {
    viewPanel.append(...renderDependenciesView(assessment, handlers.onInspectPath));
  } else if (activeView === 'approval') {
    viewPanel.append(...renderApprovalView(assessment, plan, includeRefUpdates, runTestsAfter, isBusy, handlers));
  } else if (activeView === 'progress') {
    viewPanel.append(...renderProgressView(latestJournal, isBusy, handlers));
  } else if (activeView === 'results') {
    viewPanel.append(...renderResultsView(latestJournal, latestReport, isBusy, handlers));
  }

  nodes.push(viewPanel);
  clearAndSet(container, nodes);
}

function renderOverviewView(assessment, handlers) {
  const sev = assessment.severity_counts || {};
  const sb = assessment.score_breakdown || { score: 0, explanation: '', criteria: [] };
  const moveProposals = (assessment.proposals || []).filter((p) => p.action === 'move');

  const summaryCard = el('section', 'section-card');
  const head = el('div', 'card-header-row');
  head.append(
    el('h3', 'cs-display-title', '1. Organization Overview'),
    el('span', 'badge badge-neutral cs-mono', `Layout: ${assessment.layout_style}`),
  );

  const arch = assessment.architecture_analysis || {};
  const evSum = assessment.evidence_summary || {};
  const unusedStaticCount = (assessment.unused_symbols || []).filter((u) => u.status !== 'unknown').length;
  const kpiGrid = el('div', 'swi-kpi-grid');
  const kpis = [
    { label: 'Health Index (Optional)', value: `${sb.score}/100`, tone: sb.score >= 85 ? 'ok' : sb.score >= 60 ? 'info' : 'warn' },
    { label: 'Critical / High', value: `${sev.critical || 0} / ${sev.high || 0}`, tone: (sev.critical || sev.high) ? 'warn' : 'ok' },
    { label: 'Logical Features', value: String((assessment.feature_groups || []).length), tone: 'info' },
    { label: 'Frameworks', value: String((assessment.framework_insights || []).length), tone: 'info' },
    { label: 'Architecture', value: String(arch.architecture_style || 'ambiguous'), tone: (arch.violations || []).length ? 'warn' : 'ok' },
    { label: 'Unused Symbols', value: String(unusedStaticCount), tone: unusedStaticCount ? 'warn' : 'ok' },
    { label: 'Proposed Moves', value: String(moveProposals.length), tone: 'info' },
    { label: 'Duplicates (SHA-256)', value: String((assessment.duplicate_clusters || []).length), tone: (assessment.duplicate_clusters || []).length ? 'warn' : 'ok' },
    { label: 'Empty Dirs / Files', value: `${(assessment.empty_dirs || []).length} / ${(assessment.empty_files || []).length}`, tone: 'neutral' },
    { label: 'Uncertain Files', value: String((assessment.uncertain_files || []).length), tone: 'neutral' },
  ];
  for (const item of kpis) {
    const box = el('div', `swi-kpi-card swi-kpi-${item.tone}`);
    box.append(el('span', 'swi-kpi-label', item.label), el('strong', 'swi-kpi-value cs-mono', item.value));
    kpiGrid.append(box);
  }
  summaryCard.append(head, el('p', 'small', assessment.messiness_summary), kpiGrid);

  // Explainable Health Index Criteria Table
  const scoreCard = el('section', 'section-card');
  scoreCard.append(
    el('h3', 'cs-display-title', 'Explainable Health Criteria (Non-Subjective)'),
    el('p', 'muted small', sb.explanation),
  );
  const rows = (sb.criteria || []).map((c) => {
    const tr = el('tr');
    const th = el('th', 'cs-mono', c.severity);
    th.scope = 'row';
    tr.append(
      th,
      el('td', 'cs-mono', String(c.count)),
      el('td', 'cs-mono', `-${c.weight_per_finding} (cap ${c.cap})`),
      el('td', 'cs-mono', `-${c.deduction}`),
    );
    return tr;
  });
  scoreCard.append(makeResponsiveTable('Organization health score criteria breakdown', 'org-score-cap', ['Severity', 'Count', 'Weight & Cap', 'Deduction'], rows));

  // Quick highlights for duplicates & unused candidates (never auto-deleted)
  const dupCard = el('section', 'section-card');
  dupCard.append(el('h3', 'cs-display-title', 'Duplicates, Unused Candidates & Protected Anchors'));
  if ((assessment.duplicate_clusters || []).length) {
    const ul = el('ul', 'compact-list');
    for (const d of assessment.duplicate_clusters) {
      ul.append(el('li', 'cs-mono small', `[SHA-256 ${d.sha256.slice(0, 12)} · ${d.size_bytes}B] ${d.files.join(' == ')}`));
    }
    dupCard.append(ul);
  } else {
    dupCard.append(el('p', 'muted small', 'No identical duplicate files (SHA-256) found.'));
  }
  if ((assessment.potential_code_duplications || []).length) {
    for (const pd of assessment.potential_code_duplications) {
      dupCard.append(el('p', 'small', `Potential code similarity (${Math.round(pd.similarity * 100)}%): ${pd.file_a} <-> ${pd.file_b}`));
    }
  }
  dupCard.append(
    el('p', 'muted small', `Unused review candidates (never auto-deleted): ${(assessment.unused_candidates || []).join(', ') || 'None'}`),
    el('p', 'muted small', `Protected / anchor files: ${(assessment.protected_files || []).join(', ') || 'None'}`),
  );

  const nextRow = el('div', 'org-controls-row');
  const goFindings = el('button', 'btn', 'Inspect Findings');
  goFindings.type = 'button';
  goFindings.addEventListener('click', () => handlers.onSelectView('findings'));
  const goGroups = el('button', 'btn', 'Logical Features & Frameworks');
  goGroups.type = 'button';
  goGroups.addEventListener('click', () => handlers.onSelectView('groups'));
  const goDeps = el('button', 'btn', 'Architecture & Unused Symbols');
  goDeps.type = 'button';
  goDeps.addEventListener('click', () => handlers.onSelectView('dependencies'));
  const goMoves = el('button', 'btn primary', 'Review Movement Plan');
  goMoves.type = 'button';
  goMoves.addEventListener('click', () => handlers.onSelectView('moves'));
  nextRow.append(goFindings, goGroups, goDeps, goMoves);
  dupCard.append(nextRow);

  // Phase 2 Insights Card: Recognized Frameworks & Epistemic Evidence Summary
  const p2Card = el('section', 'section-card');
  p2Card.append(
    el('h3', 'cs-display-title', 'Framework Conventions & Evidence Summary'),
    el(
      'p',
      'small cs-mono muted',
      `Epistemic breakdown: ${evSum.verified_findings || 0} verified · ${evSum.inferred_findings || 0} inferred · ` +
        `${evSum.heuristic_findings || 0} heuristic · ${evSum.unresolved_dynamic_findings || 0} unresolved dynamic`,
    ),
  );
  if ((assessment.framework_insights || []).length) {
    const fwGrid = el('div', 'grid-2');
    for (const fw of assessment.framework_insights) {
      const box = el('div', 'panel-card');
      const fhead = el('div', 'card-header-row');
      fhead.append(
        el('strong', '', `${fw.name} (${fw.category})`),
        el('span', 'badge badge-verified cs-mono', `conf ${Math.round((fw.confidence || 0) * 100)}%`),
      );
      box.append(fhead);
      const ul = el('ul', 'compact-list');
      for (const conv of fw.conventions_recognized || []) {
        ul.append(el('li', 'small', conv));
      }
      box.append(ul);
      fwGrid.append(box);
    }
    p2Card.append(fwGrid);
  } else {
    p2Card.append(el('p', 'muted small', 'No framework-specific conventions required preservation beyond core layout checks.'));
  }

  return [summaryCard, scoreCard, dupCard, p2Card];
}

function renderFindingsView(assessment, findingFilter, handlers) {
  const card = el('section', 'section-card');
  const head = el('div', 'card-header-row');
  head.append(el('h3', 'cs-display-title', `2. Structural, Logical, Dependency & Duplicate Findings (${(assessment.findings || []).length})`));

  const filterRow = el('div', 'starter-prompts');
  for (const sev of ['all', 'critical', 'high', 'medium', 'low', 'informational']) {
    const cnt = sev === 'all' ? (assessment.findings || []).length : (assessment.severity_counts?.[sev] || 0);
    const chip = el('button', `chip${findingFilter === sev ? ' org-chip-active' : ''}`, `${sev} (${cnt})`);
    chip.type = 'button';
    chip.setAttribute('aria-pressed', String(findingFilter === sev));
    chip.addEventListener('click', () => handlers.onToggleOption({ findingFilter: sev }));
    filterRow.append(chip);
  }
  card.append(head, filterRow);

  const visible = (assessment.findings || []).filter((f) => findingFilter === 'all' || f.severity === findingFilter);
  if (!visible.length) {
    card.append(el('p', 'empty-state', 'No findings match the selected severity filter.'));
    return [card];
  }

  for (const fn of visible) {
    const box = el('div', 'panel-card');
    const rowHead = el('div', 'card-header-row');
    const badges = el('div', 'swi-hero-badges');
    badges.append(
      el('span', `badge ${SEVERITY_BADGE[fn.severity] || 'badge-neutral'}`, fn.severity.toUpperCase()),
      el('span', 'badge badge-neutral', fn.category),
      statusBadge(fn.epistemic_status || 'verified'),
      el('span', 'badge badge-neutral cs-mono', `conf ${Math.round(fn.confidence * 100)}%`),
    );
    if (fn.detection_method && fn.detection_method !== 'deterministic') {
      badges.append(el('span', 'badge badge-neutral cs-mono', fn.detection_method));
    }
    rowHead.append(el('strong', '', fn.title), badges);
    box.append(
      rowHead,
      el('p', 'small', fn.reason),
      el('p', 'muted small', `Consequences: ${fn.consequences}`),
      el('p', 'small', `Recommended: ${fn.recommendation}`),
    );
    if ((fn.symbol_names || []).length) {
      box.append(el('p', 'muted cs-mono small', `Symbols: ${fn.symbol_names.slice(0, 8).join(', ')}`));
    }
    if ((fn.evidence || []).length || (fn.affected_files || []).length) {
      const evRow = el('div', 'evidence-chips');
      const seenPaths = new Set();
      for (const ev of (fn.evidence || []).slice(0, 6)) {
        const key = `${ev.file_path}:${ev.line_start}`;
        seenPaths.add(ev.file_path);
        const label = ev.line_start ? `${ev.file_path}:L${ev.line_start}${ev.line_end && ev.line_end !== ev.line_start ? '-' + ev.line_end : ''}` : ev.file_path;
        const b = el('button', 'evidence-btn', label);
        b.type = 'button';
        b.title = ev.snippet || key;
        b.addEventListener('click', () => handlers.onInspectPath(ev.file_path, ev.line_start || 1, ev.line_end || 0));
        evRow.append(b);
      }
      for (const fp of (fn.affected_files || []).slice(0, 6)) {
        if (seenPaths.has(fp)) continue;
        const b = el('button', 'evidence-btn', fp);
        b.type = 'button';
        b.addEventListener('click', () => handlers.onInspectPath(fp, 1, 0));
        evRow.append(b);
      }
      box.append(evRow);
    }
    card.append(box);
  }
  return [card];
}

function renderGroupsView(assessment, onInspectPath) {
  const nodes = [];

  // 3A) Cross-layer Feature Groups
  const featCard = el('section', 'section-card');
  featCard.append(
    el('h3', 'cs-display-title', `3. Logical Features & Technical Groups (${(assessment.feature_groups || []).length} feature(s))`),
    el(
      'p',
      'muted small',
      'Feature-oriented grouping correlates frontend UI, backend routes, domain logic, database schemas, tests, and docs through dependency edges and shared domain stems.',
    ),
  );
  if ((assessment.feature_groups || []).length) {
    const fgrid = el('div', 'grid-2');
    for (const fg of assessment.feature_groups) {
      const box = el('div', 'panel-card');
      const head = el('div', 'card-header-row');
      head.append(
        el('strong', '', fg.name),
        el('div', 'swi-hero-badges', statusBadge(fg.epistemic_status || 'inferred'), el('span', 'badge badge-neutral cs-mono', `conf ${Math.round((fg.confidence || 0) * 100)}%`)),
      );
      box.append(
        head,
        el('p', 'small', fg.description || fg.rationale || ''),
        el(
          'p',
          'muted cs-mono small',
          `Layers: ${(fg.layers || []).join(', ') || 'mixed'}${fg.target_dir_hint ? ` · Target hint: ${fg.target_dir_hint}` : ''}`,
        ),
      );
      if ((fg.ambiguous_files || []).length) {
        box.append(el('p', 'small cs-mono', `Multi-feature bridge / ambiguous: ${fg.ambiguous_files.join(', ')}`));
      }
      const chips = el('div', 'evidence-chips');
      const evByPath = new Map((fg.evidence || []).map((ev) => [ev.file_path, ev]));
      for (const fp of fg.files || []) {
        const ev = evByPath.get(fp);
        const b = el('button', 'evidence-btn', ev && ev.line_start > 1 ? `${fp}:L${ev.line_start}` : fp);
        b.type = 'button';
        b.addEventListener('click', () => onInspectPath(fp, ev?.line_start || 1, ev?.line_end || 0));
        chips.append(b);
      }
      box.append(chips);
      fgrid.append(box);
    }
    featCard.append(fgrid);
  } else {
    featCard.append(el('p', 'muted small', 'No multi-file cross-layer feature clusters detected above the structural/domain confidence threshold.'));
  }
  nodes.push(featCard);

  // 3B) Framework Convention Insights
  if ((assessment.framework_insights || []).length) {
    const fwCard = el('section', 'section-card');
    fwCard.append(
      el('h3', 'cs-display-title', `Framework Convention Recognition (${assessment.framework_insights.length})`),
      el('p', 'muted small', 'Recognized solely from verified imports/dependencies; conventional framework folders stay protected from false alarms.'),
    );
    const fwGrid = el('div', 'grid-2');
    for (const fw of assessment.framework_insights) {
      const box = el('div', 'panel-card');
      const head = el('div', 'card-header-row');
      head.append(el('strong', '', fw.name), el('span', 'badge badge-verified', fw.category));
      box.append(head);
      const ul = el('ul', 'compact-list');
      for (const c of fw.conventions_recognized || []) {
        ul.append(el('li', 'small', c));
      }
      box.append(ul);
      const chips = el('div', 'evidence-chips');
      for (const ev of (fw.evidence || []).slice(0, 4)) {
        const b = el('button', 'evidence-btn', `${ev.file_path}:L${ev.line_start || 1}`);
        b.type = 'button';
        b.addEventListener('click', () => onInspectPath(ev.file_path, ev.line_start || 1, ev.line_end || 0));
        chips.append(b);
      }
      if (chips.children.length) box.append(chips);
      fwGrid.append(box);
    }
    fwCard.append(fwGrid);
    nodes.push(fwCard);
  }

  // 3C) Technical Role Groups (preserved)
  const card = el('section', 'section-card');
  card.append(
    el('h3', 'cs-display-title', 'Technical Responsibility Groups'),
    el('p', 'muted small', 'Reconstructed from AST symbols, imports, API routes, FE->BE links, DB tables, tests, docs, and asset references. Uncertain files are kept ungrouped.'),
  );
  const grid = el('div', 'grid-2');
  for (const grp of assessment.logical_groups || []) {
    const box = el('div', 'panel-card');
    const head = el('div', 'card-header-row');
    head.append(
      el('strong', '', grp.name),
      el('span', `badge ${grp.role === 'uncertain' ? 'badge-warn' : 'badge-verified'}`, grp.role),
    );
    box.append(
      head,
      el('p', 'small', grp.rationale),
      el('p', 'muted cs-mono small', `Target folder hint: ${grp.target_dir_hint} · Confidence: ${Math.round(grp.confidence * 100)}%`),
    );
    const chips = el('div', 'evidence-chips');
    for (const fp of grp.files || []) {
      const b = el('button', 'evidence-btn', fp);
      b.type = 'button';
      b.addEventListener('click', () => onInspectPath(fp, 1, 0));
      chips.append(b);
    }
    box.append(chips);
    grid.append(box);
  }
  card.append(grid);

  if ((assessment.llm_refinements || []).length) {
    const llmBox = el('div', 'panel-card');
    const head = el('div', 'card-header-row');
    head.append(el('strong', '', 'Optional LLM Ambiguity Hints'), statusBadge('inferred'));
    llmBox.append(head);
    for (const h of assessment.llm_refinements) {
      llmBox.append(el('p', 'small cs-mono', `[${h.provider}/${h.model}] ${h.notes}`));
    }
    card.append(llmBox);
  }
  nodes.push(card);
  return nodes;
}

function renderMovesView(assessment, draftDecisions, isBusy, handlers) {
  const card = el('section', 'section-card');
  const head = el('div', 'card-header-row');
  head.append(
    el('h3', 'cs-display-title', '6. Interactive File Movement Plan'),
    el('span', 'badge badge-neutral cs-mono', `${(assessment.proposals || []).filter((p) => p.action === 'move').length} proposed move(s)`),
  );
  card.append(head, el('p', 'muted small', 'Accept, reject, or specify a custom destination per file before building the preflight execution plan.'));

  const rows = [];
  for (const prop of assessment.proposals || []) {
    const draft = draftDecisions[prop.move_id] || {
      decision: prop.decision,
      custom_destination: prop.custom_destination || '',
    };
    const tr = el('tr');

    const thSrc = el('th', 'cs-mono');
    thSrc.scope = 'row';
    const srcBtn = el('button', 'evidence-btn', prop.source_path);
    srcBtn.type = 'button';
    srcBtn.addEventListener('click', () => handlers.onInspectPath(prop.source_path));
    thSrc.append(srcBtn);

    const tdDest = el('td');
    const destInput = document.createElement('input');
    destInput.type = 'text';
    destInput.className = 'org-dest-input cs-mono';
    destInput.value = draft.custom_destination || prop.proposed_path;
    destInput.setAttribute('aria-label', `Target path for ${prop.source_path}`);
    destInput.disabled = prop.risk === 'blocked';
    destInput.addEventListener('change', () => {
      const nextVal = destInput.value.trim();
      handlers.onDraftDecision(prop.move_id, {
        decision: nextVal && nextVal !== prop.proposed_path ? 'modified' : 'accepted',
        custom_destination: nextVal,
      });
    });
    tdDest.append(destInput, el('div', 'muted small', prop.reason));

    const tdRole = el('td');
    tdRole.append(
      el('div', 'cs-mono small', prop.logical_component),
      el('div', 'muted small', `refs: ${(prop.references_to_update || []).length}`),
    );

    const tdRisk = el('td');
    tdRisk.append(
      el('span', `badge ${RISK_BADGE[prop.risk] || 'badge-neutral'}`, prop.risk.toUpperCase()),
      el('div', 'muted cs-mono small', `${Math.round(prop.confidence * 100)}%`),
    );

    const tdDec = el('td');
    const sel = document.createElement('select');
    sel.setAttribute('aria-label', `Decision for ${prop.source_path}`);
    sel.disabled = prop.risk === 'blocked';
    for (const optVal of ['pending', 'accepted', 'rejected', 'modified']) {
      const opt = el('option', '', optVal);
      opt.value = optVal;
      if (draft.decision === optVal) opt.selected = true;
      sel.append(opt);
    }
    sel.addEventListener('change', () => {
      handlers.onDraftDecision(prop.move_id, {
        decision: sel.value,
        custom_destination: sel.value === 'modified' ? destInput.value.trim() : '',
      });
    });
    tdDec.append(sel);

    tr.append(thSrc, tdDest, tdRole, tdRisk, tdDec);
    rows.push(tr);
  }

  card.append(
    makeResponsiveTable(
      'Proposed file movements and per-item approval controls',
      'org-moves-cap',
      ['Source File', 'Proposed / Custom Destination & Reason', 'Group & Refs', 'Risk', 'Decision'],
      rows,
    ),
  );

  const actions = el('div', 'org-controls-row');
  const btnSave = el('button', 'btn primary', isBusy ? 'Saving...' : 'Save Decisions & Run Preflight Check');
  btnSave.type = 'button';
  btnSave.disabled = isBusy;
  btnSave.addEventListener('click', () => handlers.onSaveAndBuildPlan());
  actions.append(btnSave);
  card.append(actions);

  return [card];
}

function renderDependenciesView(assessment, onInspectPath) {
  const di = assessment.dependency_impacts || {};
  const card = el('section', 'section-card');
  card.append(el('h3', 'cs-display-title', '7. Dependency Impact Analysis'));

  const grid = el('div', 'grid-2');
  const blocks = [
    {
      title: `Circular Dependencies (${(di.circular_dependencies || []).length})`,
      items: (di.circular_dependencies || []).map((c) => c.join(' -> ') + ' -> ' + c[0]),
    },
    {
      title: `Relative Imports (${(di.relative_imports || []).length})`,
      items: (di.relative_imports || []).map((r) => `${r.source}:L${r.line} -> ${r.target}`),
    },
    {
      title: `Dynamic Imports (${(di.dynamic_imports || []).length})`,
      items: (di.dynamic_imports || []).map((d) => `${d.file}:L${d.line} [${d.call}] -> ${d.target}`),
    },
    {
      title: `Config, Docker & Runtime Asset Refs (${(di.config_build_refs || []).length + (di.runtime_asset_refs || []).length})`,
      items: [
        ...(di.config_build_refs || []).map((c) => `${c.source_file}:L${c.line} (${c.kind}) -> ${c.raw_ref}`),
        ...(di.runtime_asset_refs || []).map((a) => `${a.file || a.source}:L${a.line || 1} -> ${a.path || a.raw_ref || a.target}`),
      ],
    },
  ];
  for (const b of blocks) {
    const box = el('div', 'panel-card');
    box.append(el('strong', '', b.title));
    if (b.items.length) {
      const ul = el('ul', 'compact-list');
      for (const line of b.items.slice(0, 12)) {
        ul.append(el('li', 'cs-mono small', line));
      }
      box.append(ul);
    } else {
      box.append(el('p', 'muted small', 'None detected.'));
    }
    grid.append(box);
  }
  card.append(grid);

  const refRows = [];
  for (const prop of assessment.proposals || []) {
    for (const u of prop.references_to_update || []) {
      const tr = el('tr');
      const thFile = el('th', 'cs-mono');
      thFile.scope = 'row';
      const btn = el('button', 'evidence-btn', `${u.source_file}:L${u.line_start}`);
      btn.type = 'button';
      btn.addEventListener('click', () => onInspectPath(u.source_file, u.line_start, u.line_start));
      thFile.append(btn);
      tr.append(
        thFile,
        el('td', 'cs-mono', `${prop.source_path} -> ${prop.proposed_path}`),
        el('td', 'cs-mono', u.old_ref),
        el('td', 'cs-mono', u.new_ref),
        el('td', '', el('span', `badge ${u.auto_applicable ? 'badge-verified' : 'badge-warn'}`, u.auto_applicable ? u.update_kind : 'manual review')),
      );
      refRows.push(tr);
    }
  }
  card.append(
    makeResponsiveTable(
      'Concrete reference updates required if corresponding files move',
      'org-refs-cap',
      ['Referencing File', 'Affected Move', 'Current Reference', 'Updated Reference', 'Handling'],
      refRows,
    ),
  );

  // Architectural Boundaries & Violations
  const arch = assessment.architecture_analysis || {};
  const archCard = el('section', 'section-card');
  const aHead = el('div', 'card-header-row');
  aHead.append(
    el('h3', 'cs-display-title', `Architectural Boundaries & Violations (${(arch.violations || []).length})`),
    el(
      'div',
      'swi-hero-badges',
      el('span', 'badge badge-neutral cs-mono', `Style: ${arch.architecture_style || 'ambiguous'}`),
      el('span', 'badge badge-neutral cs-mono', `conf ${Math.round((arch.confidence || 0) * 100)}%`),
    ),
  );
  archCard.append(aHead, el('p', 'muted small', arch.notes || 'Layer assignments inferred deterministically; uncertain files remain labeled ambiguous.'));

  const violRows = (arch.violations || []).map((v) => {
    const tr = el('tr');
    const thV = el('th', 'cs-mono', `${v.violation_type} (${v.severity})`);
    thV.scope = 'row';
    const srcCell = el('td');
    if (v.source_file) {
      const se = v.source_evidence || {};
      const sbBtn = el('button', 'evidence-btn', `${v.source_file}:L${se.line_start || 1}`);
      sbBtn.type = 'button';
      sbBtn.addEventListener('click', () => onInspectPath(v.source_file, se.line_start || 1, se.line_end || 0));
      srcCell.append(sbBtn);
    } else {
      srcCell.textContent = v.source_feature || v.source_layer || '—';
    }
    const tgtCell = el('td', 'cs-mono', v.target_file || v.target_feature || v.target_layer || '—');
    const statusCell = el('td', '', statusBadge(v.epistemic_status || 'inferred'));
    const recCell = el('td', 'small', `${v.reason} — ${v.recommendation}`);
    tr.append(thV, srcCell, tgtCell, statusCell, recCell);
    return tr;
  });
  archCard.append(
    makeResponsiveTable(
      'Detected architectural boundary violations and circular component dependencies',
      'org-arch-cap',
      ['Violation', 'Source', 'Target', 'Evidence Status', 'Details & Recommendation'],
      violRows,
    ),
  );

  // Unused Symbols (Advisory Only)
  const deadCard = el('section', 'section-card');
  const syms = assessment.unused_symbols || [];
  deadCard.append(
    el('h3', 'cs-display-title', `Unused Symbol Candidates — Advisory Only (${syms.length})`),
    el(
      'p',
      'muted small',
      'Public exports (`__all__`, ESM `export`), decorators (`@app.get`, `@router.*`, `@pytest.fixture`), entrypoints, and override hooks are excluded. Dynamic reflection/string references stay `unknown`. SWI never deletes code automatically.',
    ),
  );
  const symRows = syms.slice(0, 60).map((u) => {
    const tr = el('tr');
    const thSym = el('th', 'cs-mono', `${u.qualified_name} (${u.kind})`);
    thSym.scope = 'row';
    const locCell = el('td');
    const locBtn = el('button', 'evidence-btn', `${u.file_path}:L${u.line_start}-${u.line_end}`);
    locBtn.type = 'button';
    locBtn.addEventListener('click', () => onInspectPath(u.file_path, u.line_start, u.line_end));
    locCell.append(locBtn);
    const stBadge = el(
      'span',
      `badge ${u.status === 'verified_unused' ? 'badge-warn' : u.status === 'probable_unused' ? 'badge-inferred' : 'badge-neutral'}`,
      u.status,
    );
    tr.append(
      thSym,
      locCell,
      el('td', '', stBadge),
      el('td', 'cs-mono', `${Math.round((u.confidence || 0) * 100)}%`),
      el('td', 'small', u.reason),
    );
    return tr;
  });
  deadCard.append(
    makeResponsiveTable(
      'Unused symbol candidates verified via AST and cross-file references',
      'org-unused-sym-cap',
      ['Symbol', 'Location', 'Status', 'Conf', 'Explanation'],
      symRows,
    ),
  );

  return [card, archCard, deadCard];
}

function renderApprovalView(assessment, plan, includeRefUpdates, runTestsAfter, isBusy, handlers) {
  const card = el('section', 'section-card');
  const head = el('div', 'card-header-row');
  head.append(
    el('h3', 'cs-display-title', '8. Review and Explicit Approval'),
    el('span', `badge ${plan?.preflight_passed ? 'badge-verified' : 'badge-warn'}`, plan ? (plan.preflight_passed ? 'Preflight Passed' : 'Preflight Blocked') : 'Plan Not Built'),
  );
  card.append(head);

  const optsRow = el('div', 'org-controls-row');
  const refWrap = el('label', 'org-inline-check');
  refWrap.htmlFor = 'org-include-refs-check';
  const refCb = document.createElement('input');
  refCb.type = 'checkbox';
  refCb.id = 'org-include-refs-check';
  refCb.checked = includeRefUpdates;
  refCb.addEventListener('change', () => handlers.onToggleOption({ includeRefUpdates: refCb.checked }));
  refWrap.append(refCb, el('span', 'small', 'Apply verified relative import & HTML/CSS/MD reference updates'));

  const testWrap = el('label', 'org-inline-check');
  testWrap.htmlFor = 'org-run-tests-check';
  const testCb = document.createElement('input');
  testCb.type = 'checkbox';
  testCb.id = 'org-run-tests-check';
  testCb.checked = runTestsAfter;
  testCb.addEventListener('change', () => handlers.onToggleOption({ runTestsAfter: testCb.checked }));
  testWrap.append(testCb, el('span', 'small', 'Run workspace pytest verification after execution'));

  const btnPreflight = el('button', 'btn', 'Build & Validate Preflight Plan');
  btnPreflight.type = 'button';
  btnPreflight.disabled = isBusy;
  btnPreflight.addEventListener('click', () => handlers.onBuildPlan());

  optsRow.append(refWrap, testWrap, btnPreflight);
  card.append(optsRow);

  if (!plan) {
    card.append(el('p', 'empty-state', 'Select moves in View 6 (Movement Plan) and click "Build & Validate Preflight Plan" to verify hashes, collisions, and permissions before approval.'));
    return [card];
  }

  for (const [label, arr] of [
    ['Path Collisions', plan.collisions || []],
    ['Permission Issues', plan.permission_issues || []],
    ['Files Changed Since Analysis', plan.changed_since_analysis || []],
    ['Blocked / Unselected Items', plan.blocked_items || []],
  ]) {
    if (arr.length) {
      const warnBox = el('div', 'panel-card');
      warnBox.append(el('strong', 'badge badge-error', label));
      const ul = el('ul', 'compact-list');
      for (const msg of arr) ul.append(el('li', 'cs-mono small', msg));
      warnBox.append(ul);
      card.append(warnBox);
    }
  }

  const manifestRows = (plan.items || []).map((it) => {
    const tr = el('tr');
    const th = el('th', 'cs-mono', it.source_path);
    th.scope = 'row';
    tr.append(
      th,
      el('td', 'cs-mono', it.destination_path),
      el('td', 'cs-mono', (it.source_sha256 || '').slice(0, 14) || '—'),
      el('td', 'cs-mono', String((it.reference_updates || []).length)),
      el('td', '', el('span', `badge ${RISK_BADGE[it.risk] || 'badge-neutral'}`, it.risk)),
    );
    return tr;
  });
  card.append(
    el('p', 'muted cs-mono small', `Plan ${plan.plan_id} · Snapshot V${plan.snapshot_id} · ${plan.items?.length || 0} approved move(s)`),
    makeResponsiveTable('Preflight execution manifest with source SHA-256 verification', 'org-manifest-cap', ['Source Path', 'Destination Path', 'Source SHA-256', 'Ref Updates', 'Risk'], manifestRows),
  );

  const execRow = el('div', 'org-controls-row');
  const btnApprove = el('button', 'btn primary', 'Review Final Plan & Approve Execution...');
  btnApprove.type = 'button';
  btnApprove.disabled = isBusy || !plan.preflight_passed;
  btnApprove.addEventListener('click', () => handlers.onRequestExecute(plan));
  execRow.append(btnApprove);
  card.append(execRow);
  return [card];
}

function renderProgressView(journal, isBusy, handlers) {
  const card = el('section', 'section-card');
  card.append(el('h3', 'cs-display-title', '9. Execution Progress & Recovery Journal'));
  if (!journal) {
    card.append(el('p', 'empty-state', 'No organization execution journal exists yet for this workspace.'));
    return [card];
  }
  const ops = journal.operations || [];
  const doneCount = ops.filter((o) => o.status === 'completed' || o.status === 'rolled_back').length;
  const pct = ops.length ? Math.round((doneCount / ops.length) * 100) : 0;

  const progRow = el('div', 'progress-row');
  const bar = document.createElement('progress');
  bar.max = 100;
  bar.value = pct;
  bar.setAttribute('aria-label', 'Organization execution journal progress');
  progRow.append(bar, el('span', 'cs-mono small', `${doneCount}/${ops.length} ops · status: ${journal.status}`));

  const opRows = ops.map((op) => {
    const tr = el('tr');
    const th = el('th', 'cs-mono', op.op_id);
    th.scope = 'row';
    tr.append(
      th,
      el('td', 'cs-mono', op.kind),
      el('td', 'cs-mono', `${op.source_path}${op.destination_path && op.destination_path !== op.source_path ? ` -> ${op.destination_path}` : ''}`),
      el('td', 'cs-mono', (op.post_sha256 || op.pre_sha256 || '').slice(0, 14) || '—'),
      el('td', '', statusBadge(op.status === 'completed' ? 'verified' : op.status === 'failed' ? 'read_error' : 'inferred')),
    );
    return tr;
  });
  card.append(
    progRow,
    el('p', 'muted small', journal.non_atomic_notice || ''),
    makeResponsiveTable('Sequential operation recovery journal', 'org-journal-cap', ['Op ID', 'Kind', 'Path(s)', 'SHA-256', 'Status'], opRows),
  );
  if (journal.rollback_available && journal.status !== 'rolled_back') {
    const btnRb = el('button', 'btn subtle-sky', 'Roll Back Journal Operations...');
    btnRb.type = 'button';
    btnRb.disabled = isBusy;
    btnRb.addEventListener('click', () => handlers.onRequestRollback(journal.journal_id));
    card.append(btnRb);
  }
  return [card];
}

function renderResultsView(journal, report, isBusy, handlers) {
  const card = el('section', 'section-card');
  const head = el('div', 'card-header-row');
  head.append(
    el('h3', 'cs-display-title', '10. Organization Results, Verification & Rollback'),
    report ? statusBadge(report.status === 'completed' ? 'verified' : report.status === 'rolled_back' ? 'inferred' : 'read_error') : el('span', 'badge badge-neutral', 'None'),
  );
  card.append(head);
  if (!report) {
    card.append(el('p', 'empty-state', 'Execute an approved organization plan to inspect verification results and rollback availability.'));
    return [card];
  }

  const ver = report.verification;
  if (ver) {
    const kpiGrid = el('div', 'swi-kpi-grid');
    for (const [lbl, ok] of [
      ['Files Exist', ver.files_exist_ok],
      ['SHA-256 Preserved', ver.sha256_preserved_ok],
      ['Imports Verified', ver.imports_verified_ok],
      ['API Routes Intact', ver.api_routes_ok],
      ['Assets & Configs', ver.assets_configs_ok],
      [`Tests (${ver.tests_run_status})`, ver.tests_run_status !== 'failed'],
    ]) {
      const box = el('div', `swi-kpi-card swi-kpi-${ok ? 'ok' : 'warn'}`);
      box.append(el('span', 'swi-kpi-label', lbl), el('strong', 'swi-kpi-value cs-mono', ok ? 'PASS' : 'CHECK'));
      kpiGrid.append(box);
    }
    card.append(kpiGrid);
    if ((ver.issues || []).length) {
      const warnBox = el('div', 'panel-card');
      warnBox.append(el('strong', 'badge badge-error', 'Verification Issues Detected — Review or Roll Back'));
      const ul = el('ul', 'compact-list');
      for (const iss of ver.issues) ul.append(el('li', 'small cs-mono', iss));
      warnBox.append(ul);
      card.append(warnBox);
    }
    if (ver.tests_output) {
      card.append(el('pre', 'swi-chunk-pre', ver.tests_output));
    }
  }

  const movedRows = (report.files_moved || []).map((m) => {
    const tr = el('tr');
    const th = el('th', 'cs-mono', m.from);
    th.scope = 'row';
    tr.append(th, el('td', 'cs-mono', m.to), el('td', 'cs-mono', (m.sha256 || '').slice(0, 14)));
    return tr;
  });
  card.append(makeResponsiveTable('Files relocated in operation', 'org-res-moved-cap', ['Original Path', 'Current Path', 'SHA-256'], movedRows));

  const refRows = (report.references_updated || []).map((r) => {
    const tr = el('tr');
    const th = el('th', 'cs-mono', `${r.file}:L${r.line}`);
    th.scope = 'row';
    tr.append(th, el('td', 'cs-mono', r.old_ref), el('td', 'cs-mono', r.new_ref), el('td', 'cs-mono', r.kind));
    return tr;
  });
  card.append(makeResponsiveTable('References updated during organization', 'org-res-refs-cap', ['File & Line', 'Old Reference', 'New Reference', 'Kind'], refRows));

  if ((report.warnings || []).length) {
    const ul = el('ul', 'compact-list');
    for (const w of report.warnings) ul.append(el('li', 'muted small cs-mono', w));
    card.append(ul);
  }

  if (report.rollback_available && report.status !== 'rolled_back') {
    const rbRow = el('div', 'org-controls-row');
    const btnRollback = el('button', 'btn danger', 'Roll Back Organization Changes...');
    btnRollback.type = 'button';
    btnRollback.disabled = isBusy;
    btnRollback.addEventListener('click', () => handlers.onRequestRollback(report.journal_id));
    rbRow.append(btnRollback);
    card.append(rbRow);
  }
  return [card];
}
