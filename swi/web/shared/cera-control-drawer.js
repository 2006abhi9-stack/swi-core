/**
 * Reusable Conscious-Style Cera Control Centre Overlay Drawer
 * Mirrors CeraControlCentre.tsx: Agent Modes, Armor Finish, Cursor Awareness,
 * Reduced Motion, and Host Quick Actions without coupling to SWI API internals.
 */

import { el } from './dom.js';

const MODES = [
  { id: 'standby', label: 'Standby' },
  { id: 'focused', label: 'Focus' },
  { id: 'analyzing', label: 'Analyze' },
  { id: 'sleep', label: 'Sleep' },
];

const FINISHES = [
  { id: 'obsidian', label: 'Obsidian' },
  { id: 'cobalt', label: 'Cobalt' },
  { id: 'alloy', label: 'Alloy' },
];

const MOTION_OPTS = [
  { id: 'normal', label: 'Normal' },
  { id: 'reduced', label: 'Reduced' },
];

export function createCeraControlDrawer(drawerEl, handlers = {}) {
  if (!drawerEl) return { open: () => {}, close: () => {}, isOpen: () => false, render: () => {} };

  let current = {
    open: false,
    mode: 'standby',
    finish: 'obsidian',
    trackCursor: true,
    motion: 'normal',
    paused: false,
    hostSummary: 'SWI Local Engine · Ready',
    workspaceReady: false,
  };

  function syncVisibility() {
    drawerEl.hidden = !current.open;
    if (current.open) {
      render();
      drawerEl.querySelector('.cera-drawer-close')?.focus();
    }
    handlers.onOpenChange?.(current.open);
  }

  function render() {
    const header = el('div', 'cera-drawer-header');
    const titleBox = el('div', 'cera-drawer-titlebox');
    titleBox.append(
      el('h2', 'cs-display-title', 'Cera Control Centre'),
      el('p', 'cera-drawer-subtitle', current.hostSummary),
    );
    const headerBtns = el('div', 'cera-drawer-actions-top');
    const resetBtn = el('button', 'cs-btn-inline', 'Reset');
    resetBtn.type = 'button';
    resetBtn.addEventListener('click', () => handlers.onReset?.());
    const closeBtn = el('button', 'cs-btn-inline cera-drawer-close', 'Close');
    closeBtn.type = 'button';
    closeBtn.setAttribute('aria-label', 'Close Cera Control Centre');
    closeBtn.addEventListener('click', () => {
      current.open = false;
      syncVisibility();
    });
    headerBtns.append(resetBtn, closeBtn);
    header.append(titleBox, headerBtns);

    // 1. Agent Modes
    const modeSec = el('section', 'cera-drawer-sec');
    modeSec.append(el('span', 'cs-eyebrow', 'Agent Mode'));
    const modeGroup = el('div', 'cs-segmented');
    modeGroup.setAttribute('role', 'group');
    modeGroup.setAttribute('aria-label', 'Cera Agent Mode');
    for (const m of MODES) {
      const btn = el('button', '', m.label);
      btn.type = 'button';
      btn.setAttribute('aria-pressed', String(current.mode === m.id));
      btn.addEventListener('click', () => handlers.onSelectMode?.(m.id));
      modeGroup.append(btn);
    }
    const modeText = {
      standby: 'Standby · Cera monitors workspace intelligence & cursor gaze.',
      focused: 'Focus · Ambient particle motion dampened for deep reading.',
      analyzing: 'Analyze · Optical scan active while indexing or reasoning.',
      sleep: 'Sleep · Ambient motion and gaze paused · State preserved.',
    }[current.mode] || '';
    modeSec.append(modeGroup, el('p', 'cera-drawer-help', modeText));

    // 2. Chassis Finish
    const finishSec = el('section', 'cera-drawer-sec');
    finishSec.append(el('span', 'cs-eyebrow', 'Chassis Finish'));
    const finishGroup = el('div', 'cs-segmented');
    finishGroup.setAttribute('role', 'group');
    finishGroup.setAttribute('aria-label', 'Cera Armor Finish');
    for (const f of FINISHES) {
      const btn = el('button', '', f.label);
      btn.type = 'button';
      btn.setAttribute('aria-pressed', String(current.finish === f.id));
      btn.addEventListener('click', () => handlers.onSelectFinish?.(f.id));
      finishGroup.append(btn);
    }
    finishSec.append(finishGroup);

    // 3. Cursor Awareness & Motion
    const motionSec = el('section', 'cera-drawer-sec');
    motionSec.append(el('span', 'cs-eyebrow', 'Awareness & Motion'));
    const grid2 = el('div', 'cera-drawer-grid2');

    const eyeCol = el('div', 'cera-drawer-col');
    eyeCol.append(el('span', 'cera-drawer-label', 'Cursor Eye Tracking'));
    const eyeBtn = el('button', 'btn', current.trackCursor ? 'Eye Gaze: On' : 'Eye Gaze: Off');
    eyeBtn.type = 'button';
    eyeBtn.setAttribute('aria-pressed', String(current.trackCursor));
    eyeBtn.addEventListener('click', () => handlers.onToggleCursor?.());
    eyeCol.append(eyeBtn);

    const motCol = el('div', 'cera-drawer-col');
    motCol.append(el('span', 'cera-drawer-label', 'Motion Preference'));
    const motGroup = el('div', 'cs-segmented');
    motGroup.setAttribute('role', 'group');
    motGroup.setAttribute('aria-label', 'Motion preference');
    for (const opt of MOTION_OPTS) {
      const btn = el('button', '', opt.label);
      btn.type = 'button';
      btn.setAttribute('aria-pressed', String(current.motion === opt.id));
      btn.addEventListener('click', () => handlers.onSelectMotion?.(opt.id));
      motGroup.append(btn);
    }
    motCol.append(motGroup);
    grid2.append(eyeCol, motCol);
    motionSec.append(grid2);

    // 4. Host Actions
    const actSec = el('section', 'cera-drawer-sec');
    actSec.append(el('span', 'cs-eyebrow', 'SWI Companion Actions'));
    const actCol = el('div', 'cera-drawer-actions-col');
    const scanBtn = el('button', 'btn primary', 'Run Workspace Re-scan & Diff');
    scanBtn.type = 'button';
    scanBtn.disabled = !current.workspaceReady;
    scanBtn.addEventListener('click', () => handlers.onRunRescan?.());

    const askBtn = el('button', 'btn subtle-sky', 'Open Strategist Q&A');
    askBtn.type = 'button';
    askBtn.addEventListener('click', () => handlers.onOpenStrategist?.());

    const cfgBtn = el('button', 'btn', 'Gemini Providers & Privacy');
    cfgBtn.type = 'button';
    cfgBtn.addEventListener('click', () => handlers.onOpenSettings?.());

    actCol.append(scanBtn, askBtn, cfgBtn);
    actSec.append(actCol);

    drawerEl.replaceChildren(header, modeSec, finishSec, motionSec, actSec);
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && current.open) {
      current.open = false;
      syncVisibility();
    }
  });

  return {
    open() {
      current.open = true;
      syncVisibility();
    },
    close() {
      current.open = false;
      syncVisibility();
    },
    toggle() {
      current.open = !current.open;
      syncVisibility();
    },
    isOpen: () => current.open,
    update(patch) {
      current = { ...current, ...patch };
      if (current.open) render();
    },
  };
}
