/**
 * SWI Web Application Coordinator
 * Orchestrates shared Conscious visual modules (SpaceBackdrop, CeraStage, CeraControlDrawer)
 * with decoupled SWI feature renderers and backend API services.
 */

import { clearAndSet, createStore, el } from './shared/dom.js';
import { createSpaceBackdrop } from './shared/space-canvas.js';
import { createCeraStage } from './shared/cera-stage.js';
import { createCeraControlDrawer } from './shared/cera-control-drawer.js';
import { swiApi } from './services/swi-api.js';
import {
  inspectWorkspaceFile,
  renderFileExplorer,
  renderOverviewKpis,
} from './features/explorer.js';
import { renderQaAnswers } from './features/strategist.js';
import { renderArchitecture } from './features/architecture.js';
import { renderSearchResults } from './features/search.js';
import { renderSnapshotsAndDiffs } from './features/snapshots.js';
import { renderOrganizationPanel } from './features/organization.js';
import { renderDiagnostics } from './features/diagnostics.js';
import { loadDirectoryListing, syncProviderSettingsForm } from './features/dialogs.js';

const state = {
  workspaces: [],
  activeWorkspaceId: '',
  files: [],
  overview: null,
  architecture: null,
  snapshotsData: null,
  qaItems: [],
  browseCurrentPath: '',
  browseParentPath: null,
  org: {
    data: null,
    activeView: 'overview',
    findingFilter: 'all',
    useLlm: false,
    includeRefUpdates: true,
    runTestsAfter: false,
    draftDecisions: {},
    isBusy: false,
    busyLabel: '',
    pendingConfirm: null,
  },
};

const MODE_LABELS = {
  standby: 'Standby',
  focused: 'Focus',
  analyzing: 'Analyze',
  sleep: 'Sleep',
};

const companionStore = createStore({
  mode: 'standby',
  finish: 'obsidian',
  trackCursor: true,
  motion: 'normal',
  paused: false,
  controlsOpen: false,
  compactHero: false,
});

const els = {
  announcer: document.getElementById('live-announcer'),
  spaceBackdrop: document.getElementById('space-backdrop'),
  heroBand: document.getElementById('presence-hero-band'),
  ceraStageMount: document.getElementById('cera-stage-mount'),
  ceraDrawer: document.getElementById('cera-control-drawer'),
  ceraDrawerBackdrop: document.getElementById('cera-drawer-backdrop'),
  btnHeaderMore: document.getElementById('btn-header-more'),
  headerMoreMenu: document.getElementById('header-more-menu'),
  btnToggleMotion: document.getElementById('btn-toggle-ambient-motion'),
  btnMenuMotion: document.getElementById('btn-menu-motion'),
  btnToggleCera: document.getElementById('btn-toggle-cera-controls'),
  btnHeroOpenDrawer: document.getElementById('btn-hero-open-drawer'),
  btnToggleHeroCompact: document.getElementById('btn-toggle-hero-compact'),
  btnHeroCollapse: document.getElementById('btn-hero-collapse'),
  kpiGrid: document.getElementById('overview-kpi-grid'),
  wsSelect: document.getElementById('workspace-select'),
  btnOpenWsDialog: document.getElementById('btn-open-workspace-dialog'),
  btnReanalyze: document.getElementById('btn-reanalyze'),
  btnForceAnalyze: document.getElementById('btn-force-analyze'),
  btnOpenSettings: document.getElementById('btn-open-settings'),
  wsStatusPill: document.getElementById('workspace-status-pill'),
  snapPill: document.getElementById('snapshot-version-pill'),
  providerPill: document.getElementById('provider-mode-pill'),
  usagePill: document.getElementById('usage-pill'),
  progressBar: document.getElementById('analysis-progress-bar'),
  progressLabel: document.getElementById('analysis-progress-label'),
  jobsList: document.getElementById('jobs-list'),
  fileCountsLabel: document.getElementById('file-counts-label'),
  fileFilterInput: document.getElementById('file-filter-input'),
  fileTreeList: document.getElementById('file-tree-list'),
  tablist: document.getElementById('main-tablist'),
  qaForm: document.getElementById('qa-form'),
  qaInput: document.getElementById('qa-input'),
  qaSubmitBtn: document.getElementById('qa-submit-btn'),
  qaResults: document.getElementById('qa-results'),
  archContent: document.getElementById('architecture-content'),
  searchForm: document.getElementById('search-form'),
  searchInput: document.getElementById('knowledge-search-input'),
  searchResults: document.getElementById('search-results'),
  snapshotsContent: document.getElementById('snapshots-content'),
  orgContent: document.getElementById('organization-content'),
  orgConfirmDialog: document.getElementById('org-confirm-dialog'),
  orgConfirmTitle: document.getElementById('org-confirm-title'),
  orgConfirmSummary: document.getElementById('org-confirm-summary'),
  orgConfirmNotice: document.getElementById('org-confirm-notice'),
  btnOrgConfirmProceed: document.getElementById('btn-org-confirm-proceed'),
  diagnosticsContent: document.getElementById('diagnostics-content'),
  evTitle: document.getElementById('evidence-viewer-title'),
  evBadge: document.getElementById('evidence-location-badge'),
  evMeta: document.getElementById('evidence-symbol-summary'),
  evCode: document.getElementById('evidence-code-block'),
  wsDialog: document.getElementById('workspace-dialog'),
  wsForm: document.getElementById('register-workspace-form'),
  wsPathInput: document.getElementById('ws-path-input'),
  wsNameInput: document.getElementById('ws-name-input'),
  btnBrowseUp: document.getElementById('btn-browse-up'),
  btnBrowseRefresh: document.getElementById('btn-browse-refresh'),
  btnCancelWsDialog: document.getElementById('btn-cancel-ws-dialog'),
  browserCurrentPath: document.getElementById('browser-current-path'),
  dirBrowserList: document.getElementById('dir-browser-list'),
  settingsDialog: document.getElementById('settings-dialog'),
  settingsForm: document.getElementById('settings-form'),
  btnCancelSettings: document.getElementById('btn-cancel-settings'),
  providerDefaultSelect: document.getElementById('provider-default-select'),
  qaModelInput: document.getElementById('qa-model-input'),
  enrichModelInput: document.getElementById('enrich-model-input'),
  explainProviderSelect: document.getElementById('explain-provider-select'),
  explainModelInput: document.getElementById('explain-model-input'),
  geminiThinkingSelect: document.getElementById('gemini-thinking-select'),
  embeddingProviderSelect: document.getElementById('embedding-provider-select'),
  embeddingModelInput: document.getElementById('embedding-model-input'),
  apiKeyProviderSelect: document.getElementById('api-key-provider-select'),
  apiKeyValueInput: document.getElementById('api-key-value-input'),
  keyStatusSummary: document.getElementById('key-status-summary'),
  privacyExternalCheck: document.getElementById('privacy-external-check'),
  privacyMaxCharsInput: document.getElementById('privacy-max-chars-input'),
};

function announce(msg) {
  if (els.announcer) els.announcer.textContent = msg;
}

// ------------------------------------------------------------------
// Accessible Header Overflow Menu (Popover API + Keyboard Support)
// ------------------------------------------------------------------
function closeHeaderMenu() {
  if (els.headerMoreMenu?.matches(':popover-open')) {
    els.headerMoreMenu.hidePopover?.();
  }
}

function initHeaderMenu() {
  const trigger = els.btnHeaderMore;
  const menu = els.headerMoreMenu;
  if (!trigger || !menu) return;

  const group = menu.querySelector('[focusgroup]');
  if (group && !('focusGroup' in HTMLElement.prototype)) {
    group.setAttribute('role', 'menu');
    group.querySelectorAll('button:not([role])').forEach((item) => {
      item.setAttribute('role', 'menuitem');
    });
    group.addEventListener(
      'keydown',
      (event) => {
        if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
        const items = [...group.querySelectorAll('button')].filter((b) => !b.disabled);
        const cur = items.indexOf(document.activeElement);
        if (cur < 0 && items.length) {
          event.preventDefault();
          items[0].focus({ preventScroll: true });
          return;
        }
        const next =
          event.key === 'Home'
            ? 0
            : event.key === 'End'
              ? items.length - 1
              : (cur + (event.key === 'ArrowUp' ? -1 : 1) + items.length) % items.length;
        event.preventDefault();
        items[next]?.focus({ preventScroll: true });
      },
      true,
    );
  }

  let openedByKeyboard = false;
  trigger.addEventListener('keydown', (event) => {
    if (event.key === 'ArrowDown') {
      event.preventDefault();
      openedByKeyboard = true;
      if (!menu.matches(':popover-open')) menu.showPopover?.();
      menu.querySelector('button:not(:disabled)')?.focus({ preventScroll: true });
    } else if (event.key === 'Enter' || event.key === ' ') {
      openedByKeyboard = true;
    }
  });
  trigger.addEventListener('pointerdown', () => {
    openedByKeyboard = false;
  });

  menu.addEventListener('toggle', (event) => {
    const isOpen = event.newState === 'open';
    trigger.setAttribute('aria-expanded', String(isOpen));
    if (isOpen) {
      if (!CSS.supports('position-area', 'block-end')) {
        const rect = trigger.getBoundingClientRect();
        const menuW = Math.max(220, menu.offsetWidth || 220);
        const left = Math.max(8, Math.min(rect.right - menuW, window.innerWidth - menuW - 8));
        menu.style.left = `${left}px`;
        menu.style.top = `${rect.bottom + 6}px`;
      }
      if (openedByKeyboard) {
        menu.querySelector('button:not(:disabled)')?.focus({ preventScroll: true });
      }
    }
  });
}

// ------------------------------------------------------------------
// Shared Conscious Companion & Backdrop Integration
// ------------------------------------------------------------------
const backdrop = createSpaceBackdrop(els.spaceBackdrop);
let drawer = null;
const cera = createCeraStage(els.ceraStageMount, {
  onToggleControls: () => drawer?.toggle(),
  onWakeAgent: () => {
    if (companionStore.get().mode === 'sleep') {
      companionStore.set({ mode: 'standby' });
    }
  },
});

drawer = createCeraControlDrawer(els.ceraDrawer, {
  onOpenChange: (open) => {
    companionStore.set({ controlsOpen: open });
    els.btnToggleCera?.setAttribute('aria-expanded', String(open));
    els.btnHeroOpenDrawer?.setAttribute('aria-expanded', String(open));
    if (els.ceraDrawerBackdrop) els.ceraDrawerBackdrop.hidden = !open;
  },
  onSelectMode: (requested) => {
    const cur = companionStore.get().mode;
    const next = cur === 'sleep' && requested === 'sleep' ? 'standby' : requested;
    companionStore.set({ mode: next });
    if (next === 'analyzing' && state.activeWorkspaceId) {
      void runAnalysis(false);
    }
  },
  onSelectFinish: (finish) => companionStore.set({ finish }),
  onToggleCursor: () => companionStore.set((s) => ({ trackCursor: !s.trackCursor })),
  onSelectMotion: (motion) => companionStore.set({ motion, paused: motion === 'reduced' }),
  onReset: () =>
    companionStore.set({
      mode: 'standby',
      finish: 'obsidian',
      trackCursor: true,
      motion: 'normal',
      paused: false,
    }),
  onRunRescan: () => {
    if (state.activeWorkspaceId) void runAnalysis(false);
  },
  onOpenStrategist: () => {
    selectTabById('tab-strategist', true);
    els.qaInput?.focus();
    drawer.close();
  },
  onOpenSettings: async () => {
    drawer.close();
    await syncProviderSettingsForm(els);
    els.settingsDialog.showModal();
  },
});

companionStore.subscribe((cs) => {
  backdrop.update({ mode: cs.mode, motion: cs.motion, paused: cs.paused });
  cera.setState({
    mode: cs.mode,
    finish: cs.finish,
    trackCursor: cs.trackCursor,
    motion: cs.motion,
    paused: cs.paused,
    controlsOpen: cs.controlsOpen,
  });
  drawer.update({
    mode: cs.mode,
    finish: cs.finish,
    trackCursor: cs.trackCursor,
    motion: cs.motion,
    paused: cs.paused,
    workspaceReady: Boolean(state.activeWorkspaceId),
    hostSummary: state.activeWorkspaceId
      ? `SWI Local Engine · ${state.workspaces.find((w) => w.workspace_id === state.activeWorkspaceId)?.name || 'Workspace active'}`
      : 'SWI Local Engine · Standalone ready',
  });
  const pauseLabel = cs.paused ? 'Resume Motion' : 'Pause Motion';
  if (els.btnToggleMotion) {
    els.btnToggleMotion.textContent = pauseLabel;
    els.btnToggleMotion.setAttribute('aria-label', cs.paused ? 'Resume ambient motion' : 'Pause ambient background motion');
  }
  if (els.btnMenuMotion) {
    els.btnMenuMotion.textContent = cs.paused ? 'Resume Ambient Motion' : 'Pause Ambient Motion';
  }
  if (els.btnHeroOpenDrawer) {
    els.btnHeroOpenDrawer.textContent = `Cera Mode: ${MODE_LABELS[cs.mode] || 'Standby'}`;
  }
  if (els.heroBand) {
    els.heroBand.classList.toggle('is-compact', cs.compactHero);
  }
  if (els.btnToggleHeroCompact) {
    els.btnToggleHeroCompact.setAttribute('aria-expanded', String(!cs.compactHero));
    els.btnToggleHeroCompact.textContent = cs.compactHero ? 'Expand Companion Hero' : 'Collapse Companion Hero';
  }
  if (els.btnHeroCollapse) {
    els.btnHeroCollapse.setAttribute('aria-expanded', String(!cs.compactHero));
    els.btnHeroCollapse.textContent = cs.compactHero ? 'Show Cera' : 'Compact';
  }
});

// ------------------------------------------------------------------
// Accessible Tablist (Single-Row Roving Tabindex)
// ------------------------------------------------------------------
let tabsList = [];
let tabPanels = [];

function selectTab(targetTab, moveFocus = false) {
  if (!targetTab) return;
  for (const t of tabsList) {
    const active = t === targetTab;
    t.setAttribute('aria-selected', String(active));
    t.tabIndex = active ? 0 : -1;
  }
  for (const p of tabPanels) {
    p.hidden = p.id !== targetTab.dataset.panel;
  }
  targetTab.scrollIntoView({ block: 'nearest', inline: 'nearest' });
  if (moveFocus) targetTab.focus();
}

function selectTabById(tabId, focusPanelInput = false) {
  const target = tabsList.find((t) => t.id === tabId);
  if (target) selectTab(target, !focusPanelInput);
}

function initTabs() {
  tabsList = [...els.tablist.querySelectorAll('[role="tab"]')];
  tabPanels = [...document.querySelectorAll('[role="tabpanel"]')];

  for (const tab of tabsList) {
    tab.addEventListener('click', () => selectTab(tab, false));
    tab.addEventListener('keydown', (event) => {
      const idx = tabsList.indexOf(tab);
      let next = null;
      if (event.key === 'ArrowRight') next = tabsList[(idx + 1) % tabsList.length];
      else if (event.key === 'ArrowLeft') next = tabsList[(idx - 1 + tabsList.length) % tabsList.length];
      else if (event.key === 'Home') next = tabsList[0];
      else if (event.key === 'End') next = tabsList[tabsList.length - 1];
      if (next) {
        event.preventDefault();
        selectTab(next, true);
      }
    });
  }
}

// ------------------------------------------------------------------
// Workspace Orchestration
// ------------------------------------------------------------------
async function inspectEvidenceRef(ev) {
  if (!state.activeWorkspaceId || !ev?.file_path) return;
  const f = state.files.find((x) => x.rel_path === ev.file_path) || {
    rel_path: ev.file_path,
    language: ev.file_path.split('.').pop() || 'text',
    status: 'supported',
    symbols: [],
  };
  const ls = Math.max(1, (ev.line_start || 1) - 5);
  const le = Math.max(ls + 40, (ev.line_end || ls) + 10);
  await inspectWorkspaceFile(els, state.activeWorkspaceId, f, ls, le);
  announce(`Loaded evidence from ${ev.file_path}`);
}

async function refreshOverview() {
  if (!state.activeWorkspaceId) return;
  const data = await swiApi.getOverview(state.activeWorkspaceId);
  state.overview = data;

  const ws = data.workspace;
  const snap = data.snapshot;
  els.wsStatusPill.textContent = `Status: ${ws.status}`;
  els.wsStatusPill.className = `badge ${ws.status === 'ready' ? 'badge-verified' : ws.status === 'error' ? 'badge-error' : 'badge-inferred'}`;
  const staleSuffix = data.snapshot_staleness?.is_stale ? ' · Stale' : '';
  els.snapPill.textContent = snap ? `Snapshot V${snap.version_number} (${snap.lifecycle_state})${staleSuffix}` : 'Snapshot: None';
  els.usagePill.textContent = `Tokens: ${data.usage?.total_tokens ?? 0}`;

  renderOverviewKpis(els.kpiGrid, data);

  const jobs = data.jobs || [];
  if (jobs.length) {
    const latest = jobs[0];
    els.progressBar.value = latest.progress_pct ?? 0;
    els.progressLabel.textContent = `${latest.stage} · ${latest.status} (${latest.processed_items}/${latest.total_items})`;
  } else {
    els.progressBar.value = 0;
    els.progressLabel.textContent = 'No jobs run';
  }

  const jobNodes = jobs.slice(0, 4).map((j) =>
    el('li', 'muted cs-mono', `[${j.status}] ${j.stage}: ${j.current_item || ''}`),
  );
  clearAndSet(els.jobsList, jobNodes);
  renderDiagnostics(els.diagnosticsContent, state.files, state.overview);
}

async function refreshFiles() {
  if (!state.activeWorkspaceId) return;
  try {
    const data = await swiApi.getFiles(state.activeWorkspaceId);
    state.files = data.files || [];
  } catch {
    state.files = [];
  }
  renderFileExplorer(els, state.files, (f) => inspectWorkspaceFile(els, state.activeWorkspaceId, f));
  renderDiagnostics(els.diagnosticsContent, state.files, state.overview);
}

async function refreshArchitecture() {
  if (!state.activeWorkspaceId) return;
  try {
    const data = await swiApi.getArchitecture(state.activeWorkspaceId);
    state.architecture = data;
    renderArchitecture(els.archContent, data, inspectEvidenceRef);
  } catch {
    clearAndSet(els.archContent, [el('p', 'empty-state', 'Run analysis to reconstruct workspace architecture.')]);
  }
}

async function refreshSnapshots() {
  if (!state.activeWorkspaceId) return;
  const data = await swiApi.getSnapshots(state.activeWorkspaceId);
  state.snapshotsData = data;
  renderSnapshotsAndDiffs(els.snapshotsContent, data, () => runAnalysis(false));
}

function getOrgHandlers() {
  return {
    onInspectPath: (fp, lineStart = 1, lineEnd = 0) => {
      const ls = Math.max(1, Number(lineStart) || 1);
      const le = Number(lineEnd) || (ls > 1 ? ls + 40 : 180);
      return inspectEvidenceRef({ file_path: fp, line_start: ls, line_end: le });
    },
    onSelectView: (viewId, focusTab = false) => {
      state.org.activeView = viewId;
      renderOrganizationUi();
      const tbtn = document.getElementById(`org-tab-${viewId}`);
      if (tbtn) {
        tbtn.scrollIntoView({ block: 'nearest', inline: 'nearest' });
        if (focusTab) tbtn.focus();
      }
    },
    onToggleOption: (patch) => {
      Object.assign(state.org, patch);
      renderOrganizationUi();
    },
    onDraftDecision: (moveId, draft) => {
      state.org.draftDecisions[moveId] = draft;
    },
    onAnalyze: async () => {
      if (!state.activeWorkspaceId) return;
      state.org.isBusy = true;
      state.org.busyLabel = 'Analyzing structure (read-only)...';
      renderOrganizationUi();
      try {
        await swiApi.analyzeOrganization(state.activeWorkspaceId, state.org.useLlm);
        state.org.draftDecisions = {};
        await refreshOrganization();
        cera.pulse();
        announce('Read-only workspace organization analysis completed.');
      } catch (err) {
        announce(`Organization analysis failed: ${err.message}`);
      } finally {
        state.org.isBusy = false;
        state.org.busyLabel = '';
        renderOrganizationUi();
      }
    },
    onAcceptRecommended: async () => {
      const assessment = state.org.data?.assessment;
      if (!assessment) return;
      const updates = (assessment.proposals || [])
        .filter((p) => p.action === 'move' && p.risk !== 'blocked' && !p.blocked_reason)
        .map((p) => ({ move_id: p.move_id, decision: 'accepted' }));
      await applyOrganizationDecisions(updates, false);
    },
    onKeepExisting: async () => {
      await applyOrganizationDecisions([], true);
    },
    onSaveAndBuildPlan: async () => {
      const assessment = state.org.data?.assessment;
      if (!assessment) return;
      const updates = Object.entries(state.org.draftDecisions).map(([moveId, d]) => ({
        move_id: moveId,
        decision: d.decision,
        custom_destination: d.custom_destination || null,
      }));
      await applyOrganizationDecisions(updates, false);
      await buildOrganizationPlan();
      state.org.activeView = 'approval';
      renderOrganizationUi();
    },
    onBuildPlan: async () => {
      await buildOrganizationPlan();
    },
    onRequestExecute: (plan) => {
      state.org.pendingConfirm = { kind: 'execute', planId: plan.plan_id };
      if (els.orgConfirmTitle) els.orgConfirmTitle.textContent = 'Approve & Execute Workspace Organization';
      if (els.orgConfirmSummary) {
        els.orgConfirmSummary.textContent =
          `Approve plan ${plan.plan_id} (${plan.items?.length || 0} file move(s), ` +
          `${plan.manifest?.total_ref_updates || 0} verified reference update(s)) on Snapshot V${plan.snapshot_id}?`;
      }
      if (els.orgConfirmNotice) {
        els.orgConfirmNotice.textContent =
          'Operations execute sequentially using a recovery journal with pre-move SHA-256 verification and file backups. Rollback remains available after completion.';
      }
      if (els.btnOrgConfirmProceed) els.btnOrgConfirmProceed.textContent = 'Approve & Execute Moves';
      els.orgConfirmDialog?.showModal();
    },
    onRequestRollback: (journalId) => {
      state.org.pendingConfirm = { kind: 'rollback', journalId };
      if (els.orgConfirmTitle) els.orgConfirmTitle.textContent = 'Confirm Organization Rollback';
      if (els.orgConfirmSummary) {
        els.orgConfirmSummary.textContent = `Revert completed operations recorded in journal ${journalId} and restore file contents and paths?`;
      }
      if (els.orgConfirmNotice) {
        els.orgConfirmNotice.textContent =
          'Completed file moves and backup-saved reference updates will be restored in reverse order and re-verified with SHA-256.';
      }
      if (els.btnOrgConfirmProceed) els.btnOrgConfirmProceed.textContent = 'Confirm Rollback';
      els.orgConfirmDialog?.showModal();
    },
  };
}

function renderOrganizationUi() {
  renderOrganizationPanel(
    els.orgContent,
    {
      workspaceId: state.activeWorkspaceId,
      ...state.org,
    },
    getOrgHandlers(),
  );
}

async function applyOrganizationDecisions(updates, keepExistingStructure) {
  const assessment = state.org.data?.assessment;
  if (!state.activeWorkspaceId || !assessment) return;
  state.org.isBusy = true;
  state.org.busyLabel = 'Saving choices...';
  renderOrganizationUi();
  try {
    await swiApi.updateOrganizationProposals(state.activeWorkspaceId, assessment.assessment_id, {
      updates,
      keep_existing_structure: keepExistingStructure,
    });
    state.org.draftDecisions = {};
    await refreshOrganization();
    announce('Organization proposal decisions updated.');
  } catch (err) {
    announce(`Could not update proposal decisions: ${err.message}`);
  } finally {
    state.org.isBusy = false;
    state.org.busyLabel = '';
    renderOrganizationUi();
  }
}

async function buildOrganizationPlan() {
  const assessment = state.org.data?.assessment;
  if (!state.activeWorkspaceId || !assessment) return;
  state.org.isBusy = true;
  state.org.busyLabel = 'Validating preflight manifest...';
  renderOrganizationUi();
  try {
    await swiApi.createOrganizationPlan(state.activeWorkspaceId, {
      assessment_id: assessment.assessment_id,
      include_ref_updates: state.org.includeRefUpdates,
    });
    await refreshOrganization();
    announce('Preflight execution plan built.');
  } catch (err) {
    announce(`Preflight plan failed: ${err.message}`);
  } finally {
    state.org.isBusy = false;
    state.org.busyLabel = '';
    renderOrganizationUi();
  }
}

async function refreshOrganization() {
  if (!state.activeWorkspaceId) {
    state.org.data = null;
    renderOrganizationUi();
    return;
  }
  try {
    state.org.data = await swiApi.getOrganization(state.activeWorkspaceId);
  } catch {
    state.org.data = null;
  }
  renderOrganizationUi();
}

async function refreshQaHistory() {
  if (!state.activeWorkspaceId) return;
  const hist = await swiApi.getQaHistory(state.activeWorkspaceId);
  state.qaItems = hist.map((h) => {
    const prev = state.qaItems.find((item) => item.id === h.id);
    const exps = h.explanations || [];
    const latestExp = exps.length ? exps[exps.length - 1] : null;
    return {
      id: h.id,
      snapshot_id: h.snapshot_id,
      answer: h.answer,
      explanations: exps,
      explainLoading: Boolean(prev?.explainLoading),
      explainStyle: prev?.explainStyle || latestExp?.style || 'simple',
      explainFeedback: prev?.explainFeedback || '',
      explainFeedbackError: Boolean(prev?.explainFeedbackError),
    };
  });
  renderQaAnswers(els.qaResults, state.qaItems, inspectEvidenceRef, { onExplain: handleExplainQa });
}

async function handleExplainQa(qaId, payload) {
  if (!state.activeWorkspaceId || qaId === null || qaId === undefined) return;
  const entry = state.qaItems.find((item) => item.id === qaId);
  const reqStyle = payload.style || entry?.explainStyle || 'simple';
  const styleTitle = reqStyle === 'technical' ? 'Technical' : 'Simple';
  if (entry) {
    entry.explainLoading = true;
    entry.explainStyle = reqStyle;
    entry.explainFeedback = '';
    entry.explainFeedbackError = false;
    entry.explainStatusText = `Generating ${styleTitle} explanation with Google Gemini...`;
    renderQaAnswers(els.qaResults, state.qaItems, inspectEvidenceRef, { onExplain: handleExplainQa });
  }
  const prevMode = companionStore.get().mode;
  if (prevMode !== 'sleep') companionStore.set({ mode: 'analyzing' });

  try {
    const rec = await swiApi.explainQaAnswer(state.activeWorkspaceId, qaId, { ...payload, style: reqStyle });
    if (entry) {
      entry.explanations = [...(entry.explanations || []), rec];
      entry.explainStyle = rec.style || reqStyle;
      if (rec.status === 'error') {
        entry.explainFeedback = `Gemini ${styleTitle} explanation failed: ${rec.error_message || 'Provider unavailable.'}`;
        entry.explainFeedbackError = true;
      } else {
        const usedStyle = rec.style === 'technical' ? 'Technical' : 'Simple';
        entry.explainFeedback = `${usedStyle} explanation ready (${rec.model_used}, ${rec.latency_ms ?? 0}ms).`;
        entry.explainFeedbackError = false;
      }
    }
    await refreshOverview();
    cera.pulse();
    announce(rec.status === 'error' ? `Gemini Explain error: ${rec.error_message}` : `Gemini ${styleTitle} explanation completed.`);
  } catch (err) {
    if (entry) {
      entry.explanations = [
        ...(entry.explanations || []),
        {
          explanation_id: `err_${Date.now()}`,
          qa_id: qaId,
          status: 'error',
          provider_used: 'gemini',
          model_used: els.explainModelInput?.value || 'gemini-3.5-flash-lite',
          action: payload.action || 'explain_result',
          style: reqStyle,
          error_message: err.message,
        },
      ];
      entry.explainFeedback = `Gemini ${styleTitle} request failed: ${err.message}`;
      entry.explainFeedbackError = true;
    }
    announce(`Gemini Explain request failed: ${err.message}`);
  } finally {
    if (entry) entry.explainLoading = false;
    renderQaAnswers(els.qaResults, state.qaItems, inspectEvidenceRef, { onExplain: handleExplainQa });
    if (companionStore.get().mode === 'analyzing') {
      companionStore.set({ mode: prevMode === 'analyzing' ? 'standby' : prevMode });
    }
  }
}

async function selectWorkspace(workspaceId) {
  state.activeWorkspaceId = workspaceId;
  const enabled = Boolean(workspaceId);
  els.btnReanalyze.disabled = !enabled;
  els.btnForceAnalyze.disabled = !enabled;

  if (!workspaceId) {
    renderOverviewKpis(els.kpiGrid, null);
    companionStore.set({});
    return;
  }

  await Promise.all([
    refreshOverview(),
    refreshFiles(),
    refreshArchitecture(),
    refreshSnapshots(),
    refreshQaHistory(),
    refreshOrganization(),
  ]);
  companionStore.set({});
  announce('Workspace data loaded.');
}

async function loadWorkspaces(selectId = null) {
  const list = await swiApi.listWorkspaces();
  state.workspaces = list;
  const opts = [el('option', '', list.length ? 'Select a workspace...' : 'No workspaces registered')];
  opts[0].value = '';
  for (const ws of list) {
    const opt = el('option', '', `${ws.name} (${ws.root_path})`);
    opt.value = ws.workspace_id;
    opts.push(opt);
  }
  clearAndSet(els.wsSelect, opts);

  const chosen = selectId || state.activeWorkspaceId || (list[0]?.workspace_id ?? '');
  if (chosen && list.some((w) => w.workspace_id === chosen)) {
    els.wsSelect.value = chosen;
    await selectWorkspace(chosen);
  }
}

async function runAnalysis(forceFull = false) {
  if (!state.activeWorkspaceId) return;
  els.btnReanalyze.disabled = true;
  els.btnForceAnalyze.disabled = true;
  els.progressLabel.textContent = forceFull ? 'Running full rebuild...' : 'Scanning for changes...';
  const prevMode = companionStore.get().mode;
  if (prevMode !== 'sleep') companionStore.set({ mode: 'analyzing' });

  try {
    const res = await swiApi.analyzeWorkspace(state.activeWorkspaceId, {
      force_full: forceFull,
      background_enrichment: true,
    });
    await selectWorkspace(state.activeWorkspaceId);
    cera.pulse();
    announce(res.changed ? `Snapshot V${res.version_number} published.` : 'No workspace file changes detected.');
  } finally {
    els.btnReanalyze.disabled = false;
    els.btnForceAnalyze.disabled = false;
    if (companionStore.get().mode === 'analyzing') {
      companionStore.set({ mode: prevMode === 'analyzing' ? 'standby' : prevMode });
    }
  }
}

async function handleAskSubmit(event) {
  event.preventDefault();
  const question = els.qaInput.value.trim();
  if (!question || !state.activeWorkspaceId) return;

  els.qaSubmitBtn.disabled = true;
  els.qaSubmitBtn.textContent = 'Investigating...';
  const prevMode = companionStore.get().mode;
  if (prevMode !== 'sleep') companionStore.set({ mode: 'analyzing' });

  try {
    const ans = await swiApi.askStrategist(state.activeWorkspaceId, question, 'inspect');
    state.qaItems.unshift({
      id: ans.qa_id ?? null,
      snapshot_id: ans.snapshot_id ?? null,
      answer: ans,
      explanations: [],
      explainLoading: false,
      explainStyle: 'simple',
    });
    renderQaAnswers(els.qaResults, state.qaItems, inspectEvidenceRef, { onExplain: handleExplainQa });
    els.qaInput.value = '';
    await refreshOverview();
    cera.pulse();
    announce('Inspect investigation complete (deterministic SWI).');
  } catch (err) {
    announce(`Investigation error: ${err.message}`);
  } finally {
    els.qaSubmitBtn.disabled = false;
    els.qaSubmitBtn.textContent = 'Investigate';
    if (companionStore.get().mode === 'analyzing') {
      companionStore.set({ mode: prevMode === 'analyzing' ? 'standby' : prevMode });
    }
  }
}

async function handleSearchSubmit(event) {
  event.preventDefault();
  const q = els.searchInput.value.trim();
  if (!q || !state.activeWorkspaceId) return;
  const data = await swiApi.searchWorkspace(state.activeWorkspaceId, q);
  renderSearchResults(els.searchResults, data, inspectEvidenceRef);
}

function toggleMotion() {
  companionStore.set((s) => ({
    paused: !s.paused,
    motion: !s.paused ? 'reduced' : 'normal',
  }));
}

function toggleHeroCompact() {
  companionStore.set((s) => ({ compactHero: !s.compactHero }));
}

function wireEvents() {
  els.wsSelect.addEventListener('change', (e) => selectWorkspace(e.target.value));
  els.fileFilterInput.addEventListener('input', () =>
    renderFileExplorer(els, state.files, (f) => inspectWorkspaceFile(els, state.activeWorkspaceId, f)),
  );
  els.btnReanalyze.addEventListener('click', () => runAnalysis(false));
  els.btnForceAnalyze.addEventListener('click', () => {
    closeHeaderMenu();
    void runAnalysis(true);
  });

  els.btnToggleMotion?.addEventListener('click', toggleMotion);
  els.btnMenuMotion?.addEventListener('click', () => {
    toggleMotion();
    closeHeaderMenu();
  });
  els.btnToggleCera?.addEventListener('click', () => {
    closeHeaderMenu();
    drawer.toggle();
  });
  els.btnHeroOpenDrawer?.addEventListener('click', () => drawer.toggle());
  els.ceraDrawerBackdrop?.addEventListener('click', () => drawer.close());
  els.btnToggleHeroCompact?.addEventListener('click', () => {
    toggleHeroCompact();
    closeHeaderMenu();
  });
  els.btnHeroCollapse?.addEventListener('click', toggleHeroCompact);

  // IME-safe Enter-to-submit for Strategist textarea
  let lastCompositionEndAt = null;
  els.qaInput.addEventListener('compositionend', (event) => {
    lastCompositionEndAt = event.timeStamp;
  });
  els.qaInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      if (event.isComposing || event.keyCode === 229) return;
      if (lastCompositionEndAt !== null && Math.abs(event.timeStamp - lastCompositionEndAt) < 50) return;
      els.qaForm.requestSubmit();
    }
  });
  els.qaForm.addEventListener('submit', handleAskSubmit);
  els.searchForm.addEventListener('submit', handleSearchSubmit);

  for (const chip of document.querySelectorAll('.starter-prompts .chip')) {
    chip.addEventListener('click', () => {
      els.qaInput.value = chip.dataset.question || '';
      els.qaInput.focus();
    });
  }

  // Workspace Folder Dialog
  els.btnOpenWsDialog.addEventListener('click', async () => {
    els.wsDialog.showModal();
    await loadDirectoryListing(els, state, els.wsPathInput.value.trim());
  });
  els.btnCancelWsDialog.addEventListener('click', () => els.wsDialog.close());
  els.btnBrowseUp.addEventListener('click', () => loadDirectoryListing(els, state, state.browseParentPath || ''));
  els.btnBrowseRefresh.addEventListener('click', () => loadDirectoryListing(els, state, els.wsPathInput.value.trim()));
  els.wsForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const path = els.wsPathInput.value.trim();
    if (!path) return;
    const name = els.wsNameInput.value.trim() || null;
    try {
      const res = await swiApi.registerWorkspace({
        path,
        name,
        analyze_now: true,
        background_enrichment: true,
      });
      els.wsDialog.close();
      await loadWorkspaces(res.workspace.workspace_id);
      cera.pulse();
      announce(`Workspace ${res.workspace.name} added and analyzed.`);
    } catch (err) {
      announce(`Error adding workspace: ${err.message}`);
      alert(`Could not analyze folder: ${err.message}`);
    }
  });

  // Provider Settings Dialog
  els.btnOpenSettings.addEventListener('click', async () => {
    await syncProviderSettingsForm(els);
    els.settingsDialog.showModal();
  });
  els.btnCancelSettings.addEventListener('click', () => els.settingsDialog.close());
  els.orgConfirmDialog?.addEventListener('close', async () => {
    const choice = els.orgConfirmDialog.returnValue;
    els.orgConfirmDialog.returnValue = '';
    const pending = state.org.pendingConfirm;
    state.org.pendingConfirm = null;
    if (choice !== 'confirm' || !pending || !state.activeWorkspaceId) return;

    state.org.isBusy = true;
    state.org.busyLabel = pending.kind === 'rollback' ? 'Rolling back journal...' : 'Executing approved plan...';
    state.org.activeView = pending.kind === 'rollback' ? 'results' : 'progress';
    renderOrganizationUi();
    try {
      if (pending.kind === 'execute') {
        await swiApi.executeOrganizationPlan(state.activeWorkspaceId, {
          plan_id: pending.planId,
          approved: true,
          run_tests: state.org.runTestsAfter,
        });
        state.org.activeView = 'results';
        announce('Workspace organization executed and verified.');
      } else if (pending.kind === 'rollback') {
        await swiApi.rollbackOrganizationJournal(state.activeWorkspaceId, pending.journalId);
        state.org.activeView = 'results';
        announce('Workspace organization rollback completed.');
      }
      await Promise.all([
        refreshOverview(),
        refreshFiles(),
        refreshArchitecture(),
        refreshSnapshots(),
        refreshOrganization(),
      ]);
      cera.pulse();
    } catch (err) {
      announce(`Organization action error: ${err.message}`);
    } finally {
      state.org.isBusy = false;
      state.org.busyLabel = '';
      renderOrganizationUi();
    }
  });
  els.settingsForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    const prov = els.providerDefaultSelect.value;
    const embProv = els.embeddingProviderSelect ? els.embeddingProviderSelect.value : 'none';
    const payload = {
      default_provider: prov,
      gemini_thinking_level: els.geminiThinkingSelect ? els.geminiThinkingSelect.value : 'low',
      allow_external_llm_transmission: els.privacyExternalCheck.checked,
      max_llm_context_chars: Number(els.privacyMaxCharsInput.value) || 24000,
      tasks: {
        qa_synthesis: { provider: '', model: els.qaModelInput.value.trim(), temperature: 0.1, max_tokens: 1600 },
        semantic_enrichment: { provider: '', model: els.enrichModelInput.value.trim(), temperature: 0.1, max_tokens: 1600 },
        explain_report: {
          provider: els.explainProviderSelect ? els.explainProviderSelect.value : 'gemini',
          model: els.explainModelInput ? (els.explainModelInput.value.trim() || 'gemini-3.5-flash-lite') : 'gemini-3.5-flash-lite',
          temperature: 0.1,
          max_tokens: 2048,
        },
        embeddings: {
          provider: embProv,
          model: els.embeddingModelInput ? els.embeddingModelInput.value.trim() : '',
          temperature: 0.0,
          max_tokens: 1600,
        },
      },
    };
    const keyVal = els.apiKeyValueInput.value.trim();
    if (keyVal) {
      payload.api_keys = { [els.apiKeyProviderSelect.value]: keyVal };
      els.apiKeyValueInput.value = '';
    }
    await swiApi.updateProviderSettings(payload);
    await syncProviderSettingsForm(els);
    els.settingsDialog.close();
    cera.pulse();
    announce('Provider and privacy settings updated.');
  });
}

async function boot() {
  initTabs();
  initHeaderMenu();
  wireEvents();
  await Promise.all([syncProviderSettingsForm(els), loadWorkspaces()]);
}

boot();
