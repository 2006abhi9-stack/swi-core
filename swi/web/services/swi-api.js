/**
 * SWI Backend HTTP Client
 * Centralizes all FastAPI communication and keeps backend URLs/contracts decoupled from UI components.
 */

export async function apiFetch(url, options = {}, timeoutMs = 45000) {
  const signal = AbortSignal.timeout(timeoutMs);
  const resp = await fetch(url, { ...options, signal });
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const errBody = await resp.json();
      msg = errBody.detail || msg;
    } catch {
      /* ignore non-JSON body */
    }
    throw new Error(msg);
  }
  return resp.json();
}

export const swiApi = {
  listWorkspaces: () => apiFetch('/api/workspaces'),
  registerWorkspace: (payload) =>
    apiFetch('/api/workspaces', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  analyzeWorkspace: (workspaceId, payload) =>
    apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getOverview: (workspaceId) => apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/overview`),
  getFiles: (workspaceId) => apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/files`),
  getFileContent: (workspaceId, path, lineStart, lineEnd) => {
    const params = new URLSearchParams({
      path,
      line_start: String(lineStart),
      line_end: String(lineEnd),
    });
    return apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/files/content?${params}`);
  },
  getArchitecture: (workspaceId) => apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/architecture`),
  searchWorkspace: (workspaceId, q) =>
    apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/search?${new URLSearchParams({ q })}`),
  askStrategist: (workspaceId, question, mode = 'inspect') =>
    apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, mode }),
    }),
  getQaHistory: (workspaceId) => apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/qa-history`),
  explainQaAnswer: (workspaceId, qaId, payload) =>
    apiFetch(
      `/api/workspaces/${encodeURIComponent(workspaceId)}/qa/${encodeURIComponent(qaId)}/explain`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      90000,
    ),
  getQaExplanations: (workspaceId, qaId) =>
    apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/qa/${encodeURIComponent(qaId)}/explanations`),
  getSnapshots: (workspaceId) => apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/snapshots`),
  upgradeStaleWorkspaces: (workspaceId = null) =>
    apiFetch('/api/workspaces/upgrade-stale', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ workspace_id: workspaceId, run_semantic_enrichment: false }),
    }),
  getOrganization: (workspaceId) => apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/organization`),
  analyzeOrganization: (workspaceId, useLlm = false) =>
    apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/organization/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ use_llm: Boolean(useLlm) }),
    }),
  updateOrganizationProposals: (workspaceId, assessmentId, payload) =>
    apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/organization/proposals/${encodeURIComponent(assessmentId)}`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  createOrganizationPlan: (workspaceId, payload) =>
    apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/organization/plans`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  executeOrganizationPlan: (workspaceId, payload) =>
    apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/organization/execute`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  rollbackOrganizationJournal: (workspaceId, journalId) =>
    apiFetch(`/api/workspaces/${encodeURIComponent(workspaceId)}/organization/rollback`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ journal_id: journalId }),
    }),
  browseDirectory: (path = '') => apiFetch(`/api/fs/browse?${new URLSearchParams({ path })}`),
  getProviderSettings: () => apiFetch('/api/settings/providers'),
  updateProviderSettings: (payload) =>
    apiFetch('/api/settings/providers', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
};
