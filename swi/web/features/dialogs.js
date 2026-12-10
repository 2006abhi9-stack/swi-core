/**
 * SWI Local Workspace Browser Dialog & Provider/Privacy Settings Dialog
 */

import { clearAndSet, el } from '../shared/dom.js';
import { swiApi } from '../services/swi-api.js';

export async function loadDirectoryListing(els, state, path = '') {
  const data = await swiApi.browseDirectory(path);
  state.browseCurrentPath = data.current_path;
  state.browseParentPath = data.parent_path;
  els.browserCurrentPath.textContent = data.current_path || 'Drives';
  if (data.current_path) els.wsPathInput.value = data.current_path;
  els.btnBrowseUp.disabled = !data.parent_path;

  const items = data.directories.map((d) => {
    const li = el('li');
    const btn = el('button', 'dir-item-btn', `📁 ${d.name}`);
    btn.type = 'button';
    btn.addEventListener('click', () => loadDirectoryListing(els, state, d.path));
    li.append(btn);
    return li;
  });
  clearAndSet(els.dirBrowserList, items);
}

export async function syncProviderSettingsForm(els) {
  const cfg = await swiApi.getProviderSettings();
  const activeProv = cfg.default_provider || 'gemini';
  els.providerDefaultSelect.value = activeProv;
  els.qaModelInput.value = cfg.tasks?.qa_synthesis?.model || '';
  els.enrichModelInput.value = cfg.tasks?.semantic_enrichment?.model || '';
  if (els.explainProviderSelect) {
    els.explainProviderSelect.value = cfg.tasks?.explain_report?.provider || 'gemini';
  }
  if (els.explainModelInput) {
    els.explainModelInput.value = cfg.tasks?.explain_report?.model || 'gemini-3.5-flash-lite';
  }
  if (els.geminiThinkingSelect) {
    els.geminiThinkingSelect.value = cfg.gemini_thinking_level || 'low';
  }
  if (els.embeddingProviderSelect) {
    els.embeddingProviderSelect.value = cfg.tasks?.embeddings?.provider || 'none';
  }
  if (els.embeddingModelInput) {
    els.embeddingModelInput.value = cfg.tasks?.embeddings?.model || '';
  }
  els.privacyExternalCheck.checked = Boolean(cfg.privacy?.allow_external_llm_transmission);
  els.privacyMaxCharsInput.value = String(cfg.privacy?.max_llm_context_chars ?? 24000);

  const keyEntries = Object.entries(cfg.keys || {})
    .map(([p, info]) => `${p}: ${info.configured ? `configured (${info.masked}, ${info.source})` : 'unset'}`)
    .join(' · ');
  els.keyStatusSummary.textContent = `Key status: ${keyEntries}`;

  const resolvedQaModel = cfg.resolved_tasks?.qa_synthesis?.model || cfg.tasks?.qa_synthesis?.model || '';
  if (activeProv === 'none') {
    els.providerPill.textContent = 'Provider: Deterministic';
    els.providerPill.className = 'badge badge-neutral';
  } else if (activeProv === 'gemini') {
    const keyReady = cfg.keys?.gemini?.configured ? 'key ready' : 'key unset';
    els.providerPill.textContent = `Gemini (${resolvedQaModel || 'gemini-3.8-flash'}) · ${keyReady}`;
    els.providerPill.className = `badge ${cfg.keys?.gemini?.configured ? 'badge-verified' : 'badge-warn'}`;
  } else {
    els.providerPill.textContent = `Provider: ${activeProv}${resolvedQaModel ? ` (${resolvedQaModel})` : ''}`;
    els.providerPill.className = 'badge badge-inferred';
  }
  return cfg;
}
