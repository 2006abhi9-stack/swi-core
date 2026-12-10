/**
 * Shared DOM & Lightweight Reactive State Utilities
 * Zero innerHTML helpers — safe against XSS and cleanly decoupled from domain logic.
 */

export function el(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  for (const child of children) {
    if (child === undefined || child === null) continue;
    const isDomNode =
      (typeof Node !== 'undefined' && child instanceof Node) ||
      (typeof child === 'object' && typeof child.nodeType === 'number');
    if (isDomNode) {
      node.appendChild(child);
    } else {
      node.appendChild(document.createTextNode(String(child)));
    }
  }
  return node;
}

export function clearAndSet(parent, nodes = []) {
  if (!parent) return;
  parent.replaceChildren(...nodes);
}

export function statusBadge(status, labelOverride = null) {
  const s = (status || 'unknown').toLowerCase();
  const labels = {
    verified: '✓ Verified',
    inferred: '≈ Inferred',
    heuristic: '~ Heuristic',
    unresolved_dynamic: '? Dynamic / Unresolved',
    unknown: '? Unknown',
    outdated: '⚠ Outdated',
    supported: 'Indexed',
    unsupported: 'Unsupported',
    excluded_secret: 'Secret Excluded',
    excluded_ignored: 'Ignored',
    skipped_too_large: 'Too Large',
    read_error: 'Read Error',
  };
  const clsMap = {
    verified: 'badge-verified',
    supported: 'badge-verified',
    inferred: 'badge-inferred',
    heuristic: 'badge-neutral',
    unresolved_dynamic: 'badge-unknown',
    unknown: 'badge-unknown',
    unsupported: 'badge-warn',
    skipped_too_large: 'badge-warn',
    outdated: 'badge-outdated',
    excluded_secret: 'badge-error',
    read_error: 'badge-error',
    excluded_ignored: 'badge-neutral',
  };
  return el('span', `badge ${clsMap[s] || 'badge-neutral'}`, labelOverride || labels[s] || s);
}

/**
 * Create a tiny observable state container for cross-component sync (Conscious/SWI shared).
 */
export function createStore(initialState) {
  let state = { ...initialState };
  const listeners = new Set();
  return {
    get: () => state,
    set: (patch) => {
      const nextPatch = typeof patch === 'function' ? patch(state) : patch;
      state = { ...state, ...nextPatch };
      for (const fn of listeners) fn(state);
    },
    subscribe: (fn) => {
      listeners.add(fn);
      fn(state);
      return () => listeners.delete(fn);
    },
  };
}
