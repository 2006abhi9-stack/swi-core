/**
 * SWI Strategist Q&A + Optional Gemini Explain Mode Feature Renderer
 */

import { clearAndSet, el } from '../shared/dom.js';
import { renderInlineMarkdown, renderSafeMarkdown } from '../shared/markdown.js';

function extractSectionHeadings(answerMd, ans) {
  const headings = [];
  const seen = new Set();
  for (const line of String(answerMd || '').split(/\r?\n/)) {
    const m = line.trim().match(/^#{2,4}\s+(.+)$/);
    if (m) {
      const h = m[1].trim();
      if (h && !seen.has(h)) {
        seen.add(h);
        headings.push(h);
      }
    }
  }
  if (!headings.length) {
    if (ans.verified_facts?.length) headings.push('Verified Facts');
    if (ans.inferred_conclusions?.length) headings.push('Inferred Relationships');
    if (ans.unknowns?.length) headings.push('Unknowns & Limitations');
  }
  return headings;
}

function collectTermSuggestions(ans) {
  const terms = [];
  const seen = new Set();
  const push = (t) => {
    const clean = String(t || '').trim();
    if (clean && !seen.has(clean) && terms.length < 24) {
      seen.add(clean);
      terms.push(clean);
    }
  };
  for (const ev of ans.evidence || []) {
    if (ev.symbol_name) push(ev.symbol_name);
    if (ev.section) push(ev.section);
  }
  for (const m of String(ans.answer_markdown || '').matchAll(/`([A-Za-z_][A-Za-z0-9_./:-]{2,40})`/g)) {
    push(m[1]);
  }
  return terms;
}

const ACTION_LABELS = {
  explain_result: 'Result Explanation',
  explain_section: 'Section Explanation',
  explain_term: 'Term Explanation',
  why_verified: 'Verification Rationale',
  explain_function: 'Function Breakdown',
  simple_analogy: 'Practical Analogy',
  step_by_step_flow: 'Step-by-Step Flow',
  follow_up: 'Follow-Up Clarification',
};

function renderExplanationCard(exp, onInspectEvidence) {
  const box = el('div', `swi-explain-card ${exp.status === 'error' ? 'swi-explain-error' : ''}`);

  const topRow = el('div', 'swi-explain-card-head');
  const titleWrap = el('div', 'swi-explain-badges');
  const provLabel = exp.provider_used ? exp.provider_used.toUpperCase() : 'GEMINI';
  const modelLabel = exp.model_used || 'gemini-3.5-flash-lite';
  const actionLabel = ACTION_LABELS[exp.action] || exp.action || 'Explanation';
  titleWrap.append(
    el('span', `badge ${exp.status === 'error' ? 'badge-outdated' : 'badge-verified'} cs-mono`, `${provLabel} · ${modelLabel}`),
    el('span', 'badge badge-inferred', `${exp.style === 'technical' ? 'Technical' : 'Simple'} · ${actionLabel}`),
  );
  if (exp.status === 'completed') {
    const tokTotal = exp.token_usage?.total_tokens ?? ((exp.token_usage?.prompt_tokens || 0) + (exp.token_usage?.completion_tokens || 0));
    titleWrap.append(
      el('span', 'badge badge-neutral cs-mono', `${exp.latency_ms ?? 0}ms · ${tokTotal} tok`),
    );
  }
  topRow.append(titleWrap);
  box.append(topRow);

  if (exp.section_title) {
    box.append(el('p', 'small muted', `Focused section: ${exp.section_title}`));
  }
  if (exp.target_term) {
    box.append(el('p', 'small muted', `Focused term / symbol: ${exp.target_term}`));
  }
  if (exp.follow_up_question) {
    box.append(el('p', 'small swi-followup-q', `Follow-up: ${exp.follow_up_question}`));
  }

  if (exp.status === 'error') {
    box.append(
      el('p', 'badge badge-outdated swi-inline-alert', `⚠ Gemini Explain Error: ${exp.error_message || 'Provider unavailable.'}`),
      el('p', 'small muted', 'Original deterministic Inspect Mode report above remains completely unchanged.'),
    );
    return box;
  }

  const md = el('div', 'swi-md-body swi-explain-body');
  md.append(renderSafeMarkdown(exp.explanation_markdown, { onInspectEvidence }));
  box.append(md);

  if (exp.analogy_or_example) {
    const analogy = el('div', 'swi-analogy-box');
    analogy.append(el('strong', 'small', 'Illustrative Example / Analogy (Commentary): '));
    const txtSpan = el('span', 'small');
    renderInlineMarkdown(txtSpan, exp.analogy_or_example, { onInspectEvidence });
    analogy.append(txtSpan);
    box.append(analogy);
  }

  if (Array.isArray(exp.unsupported_claims_detected) && exp.unsupported_claims_detected.length > 0) {
    const warn = el('div', 'swi-unsupported-box');
    warn.append(el('strong', 'small', `⚠ Grounding Check Flagged ${exp.unsupported_claims_detected.length} Unverified Citation(s):`));
    const wList = el('ul', 'compact-list small');
    for (const u of exp.unsupported_claims_detected) {
      wList.append(el('li', '', u));
    }
    warn.append(wList);
    box.append(warn);
  }

  const renderGroup = (heading, items, badgeClass, tagText) => {
    if (!Array.isArray(items) || !items.length) return;
    const det = el('details', 'swi-explain-group');
    det.open = true;
    det.append(el('summary', 'small', `${heading} (${items.length})`));
    const ul = el('ul', 'compact-list');
    for (const item of items) {
      const li = el('li', 'swi-fact-item');
      li.append(el('span', `badge ${badgeClass} swi-mini-tag`, tagText), ' ');
      const span = el('span');
      renderInlineMarkdown(span, item, { onInspectEvidence });
      li.append(span);
      ul.append(li);
    }
    det.append(ul);
    box.append(det);
  };

  renderGroup('Grounded in Original SWI Evidence', exp.verified_points, 'badge-verified', 'VERIFIED');
  renderGroup('Explanatory Interpretations', exp.inferred_points, 'badge-inferred', 'INFERRED');
  renderGroup('Unknowns & Evidence Gaps', exp.unknown_points, 'badge-neutral', 'UNKNOWN');

  if (Array.isArray(exp.citations) && exp.citations.length > 0) {
    const citWrap = el('div', 'swi-explain-citations');
    citWrap.append(el('p', 'small muted', 'Preserved Citations (Original SWI vs. Gemini Referenced):'));
    const chips = el('div', 'evidence-chips');
    for (const c of exp.citations) {
      const loc = `${c.file_path}${c.line_start ? `:L${c.line_start}` : c.page ? ` p.${c.page}` : ''}`;
      const prefix = c.origin === 'gemini_referenced' ? '[Gemini]' : '[Original]';
      const warnSuffix = c.verified_in_snapshot === false ? ' [Unverified]' : '';
      const btn = el('button', `evidence-btn ${c.verified_in_snapshot === false ? 'evidence-btn-warn' : ''}`, `${prefix} ${loc}${warnSuffix}`);
      btn.type = 'button';
      if (c.verified_in_snapshot === false) {
        btn.title = 'Not found in current snapshot — click cautiously';
      } else {
        btn.addEventListener('click', () => onInspectEvidence(c));
      }
      chips.append(btn);
    }
    citWrap.append(chips);
    box.append(citWrap);
  }

  return box;
}

export function renderQaAnswers(container, qaEntries, onInspectEvidence, handlers = {}) {
  if (!container) return;
  if (!qaEntries.length) {
    clearAndSet(container, [
      el('p', 'empty-state', 'Ask a question above to run Inspect Mode (deterministic SWI) using verified workspace knowledge.'),
    ]);
    return;
  }

  const cards = qaEntries.map((rawEntry, idx) => {
    const entry = rawEntry?.answer ? rawEntry : { id: rawEntry?.qa_id ?? null, answer: rawEntry, explanations: [] };
    const ans = entry.answer || {};
    const qaId = entry.id ?? ans.qa_id ?? null;
    const qaKey = String(qaId ?? `tmp_${idx}`);
    const card = el('article', 'answer-card');

    // --------------------------------------------------------------
    // 1) Immutable Deterministic Inspect Mode Report
    // --------------------------------------------------------------
    const inspectBlock = el('div', 'swi-inspect-block');
    const head = el('div', 'card-header-row');
    const title = el('strong', 'swi-qa-question', ans.question || '');
    const modeLabel = ans.mode === 'inspect' || ans.provider_used === 'deterministic'
      ? `Inspect · ${ans.provider_used || 'deterministic'}`
      : `${ans.provider_used}${ans.model_used ? `/${ans.model_used}` : ''}`;
    const meta = el('span', 'badge badge-neutral cs-mono', `${ans.intent || 'general'} · ${modeLabel}`);
    head.append(title, meta);
    inspectBlock.append(head);

    if (ans.provider_error) {
      inspectBlock.append(el('p', 'badge badge-outdated swi-inline-alert', `⚠ Provider Error: ${ans.provider_error}`));
    }

    const mdBody = el('div', 'swi-md-body');
    mdBody.append(renderSafeMarkdown(ans.answer_markdown || '', { onInspectEvidence }));
    inspectBlock.append(mdBody);

    if (Array.isArray(ans.tool_calls_made) && ans.tool_calls_made.length > 0) {
      const details = el('details');
      const summary = el('summary', 'small muted', `SWI Tool Calls (${ans.tool_calls_made.length})`);
      const list = el('ul', 'compact-list small muted');
      for (const tc of ans.tool_calls_made) {
        const name = tc?.name || 'tool';
        const argsObj = tc?.arguments || tc?.args;
        const args = argsObj ? JSON.stringify(argsObj) : '{}';
        list.append(el('li', 'cs-mono', `${name}(${args})`));
      }
      details.append(summary, list);
      inspectBlock.append(details);
    }

    if (ans.verified_facts?.length) {
      const det = el('details');
      det.open = true;
      det.append(el('summary', '', `Verified Facts (${ans.verified_facts.length})`));
      const ul = el('ul', 'compact-list');
      for (const vf of ans.verified_facts) {
        const li = el('li', 'swi-fact-item');
        renderInlineMarkdown(li, vf.statement, { onInspectEvidence });
        ul.append(li);
      }
      det.append(ul);
      inspectBlock.append(det);
    }

    if (ans.inferred_conclusions?.length) {
      const det = el('details');
      det.append(el('summary', '', `Inferred Conclusions (${ans.inferred_conclusions.length})`));
      const ul = el('ul', 'compact-list');
      for (const ic of ans.inferred_conclusions) {
        const li = el('li', 'swi-fact-item');
        renderInlineMarkdown(li, `[${ic.status || 'inferred'}] ${ic.statement}`, { onInspectEvidence });
        ul.append(li);
      }
      det.append(ul);
      inspectBlock.append(det);
    }

    if (ans.unknowns?.length) {
      const det = el('details');
      det.append(el('summary', '', `Unknowns & Gaps (${ans.unknowns.length})`));
      const ul = el('ul', 'compact-list');
      for (const u of ans.unknowns) {
        const li = el('li', 'swi-fact-item');
        renderInlineMarkdown(li, u, { onInspectEvidence });
        ul.append(li);
      }
      det.append(ul);
      inspectBlock.append(det);
    }

    if (ans.evidence?.length) {
      const evWrap = el('div', 'evidence-chips');
      for (const ev of ans.evidence) {
        const label = `${ev.file_path}${ev.line_start ? `:L${ev.line_start}` : ev.page ? ` p.${ev.page}` : ''}`;
        const btn = el('button', 'evidence-btn', label);
        btn.type = 'button';
        btn.addEventListener('click', () => onInspectEvidence(ev));
        evWrap.append(btn);
      }
      inspectBlock.append(evWrap);
    }

    card.append(inspectBlock);

    // --------------------------------------------------------------
    // 2) Separate Optional Explain Mode — Google Gemini Section
    // --------------------------------------------------------------
    if (qaId !== null && typeof handlers.onExplain === 'function') {
      const explainSection = el('section', 'swi-explain-panel');
      explainSection.setAttribute('aria-label', 'Optional Explain Mode with Google Gemini');

      const exHead = el('div', 'swi-explain-header');
      const exTitleCol = el('div', 'swi-explain-title-col');
      exTitleCol.append(
        el('strong', 'small', 'Explain Mode · Google Gemini'),
        el('span', 'muted small', 'Optional external explanation · Sends only this report & cited excerpts'),
      );

      const exControls = el('div', 'swi-explain-primary-controls');
      const activeStyle = entry.explainStyle || 'simple';
      const styleFieldset = el('fieldset', 'swi-style-fieldset');
      const legend = el('legend', 'visually-hidden', 'Explanation style');
      styleFieldset.append(legend);

      const rSimple = document.createElement('input');
      rSimple.type = 'radio';
      rSimple.id = `style-simple-${qaKey}`;
      rSimple.name = `explain_style_${qaKey}`;
      rSimple.value = 'simple';
      rSimple.checked = activeStyle !== 'technical';
      rSimple.disabled = Boolean(entry.explainLoading);
      const lSimple = el('label', 'swi-style-opt', 'Simple');
      lSimple.htmlFor = rSimple.id;

      const rTech = document.createElement('input');
      rTech.type = 'radio';
      rTech.id = `style-tech-${qaKey}`;
      rTech.name = `explain_style_${qaKey}`;
      rTech.value = 'technical';
      rTech.checked = activeStyle === 'technical';
      rTech.disabled = Boolean(entry.explainLoading);
      const lTech = el('label', 'swi-style-opt', 'Technical');
      lTech.htmlFor = rTech.id;

      const styleMismatchBanner = el('p', 'swi-style-pending-hint small muted', '');
      const syncMismatchBanner = () => {
        const latestShown = (entry.explanations || [])[(entry.explanations || []).length - 1];
        const chosen = rTech.checked ? 'technical' : 'simple';
        if (latestShown && latestShown.style && latestShown.style !== chosen && !entry.explainLoading) {
          const shownLabel = latestShown.style === 'technical' ? 'Technical' : 'Simple';
          const chosenLabel = chosen === 'technical' ? 'Technical' : 'Simple';
          styleMismatchBanner.textContent =
            `Selected style: ${chosenLabel}. Currently showing ${shownLabel} result below — click "Explain with Gemini" to generate a ${chosenLabel} explanation.`;
          styleMismatchBanner.hidden = false;
        } else {
          styleMismatchBanner.textContent = '';
          styleMismatchBanner.hidden = true;
        }
      };
      rSimple.addEventListener('change', () => {
        if (rSimple.checked) {
          entry.explainStyle = 'simple';
          syncMismatchBanner();
        }
      });
      rTech.addEventListener('change', () => {
        if (rTech.checked) {
          entry.explainStyle = 'technical';
          syncMismatchBanner();
        }
      });

      styleFieldset.append(rSimple, lSimple, rTech, lTech);

      const getStyle = () => (rTech.checked ? 'technical' : 'simple');
      const latestCompleted = [...(entry.explanations || [])].reverse().find((x) => x.status === 'completed');

      const btnExplain = el('button', 'btn primary', entry.explainLoading ? 'Explaining...' : 'Explain with Gemini');
      btnExplain.type = 'button';
      btnExplain.disabled = Boolean(entry.explainLoading);
      btnExplain.addEventListener('click', () => {
        const chosenStyle = getStyle();
        entry.explainStyle = chosenStyle;
        handlers.onExplain(qaId, {
          action: 'explain_result',
          style: chosenStyle,
        });
      });

      exControls.append(styleFieldset, btnExplain);
      exHead.append(exTitleCol, exControls);
      explainSection.append(exHead);
      syncMismatchBanner();
      explainSection.append(styleMismatchBanner);

      // Targeted Interactive Actions inside clean progressive disclosure
      const toolsDet = el('details', 'swi-explain-tools');
      toolsDet.append(el('summary', 'small muted', 'Targeted Gemini explanations (section, term, function, analogy, flow)'));

      const quickRow = el('div', 'swi-explain-quick-row');
      for (const [actId, actLabel] of [
        ['why_verified', 'Why is this verified?'],
        ['simple_analogy', 'Give me a simple analogy'],
        ['step_by_step_flow', 'Explain execution flow step by step'],
      ]) {
        const b = el('button', 'btn hero-mini-btn', actLabel);
        b.type = 'button';
        b.disabled = Boolean(entry.explainLoading);
        b.addEventListener('click', () => {
          handlers.onExplain(qaId, {
            action: actId,
            style: getStyle(),
          });
        });
        quickRow.append(b);
      }
      toolsDet.append(quickRow);

      // Section picker row
      const headings = extractSectionHeadings(ans.answer_markdown, ans);
      if (headings.length) {
        const secRow = el('div', 'swi-explain-tool-row');
        const secLabel = el('label', 'small muted', 'Section');
        secLabel.htmlFor = `sec-select-${qaKey}`;
        const secSelect = document.createElement('select');
        secSelect.id = `sec-select-${qaKey}`;
        secSelect.name = 'section_title';
        secSelect.disabled = Boolean(entry.explainLoading);
        for (const h of headings) {
          const opt = document.createElement('option');
          opt.value = h;
          opt.textContent = h;
          secSelect.append(opt);
        }
        const btnSec = el('button', 'btn', 'Explain This Section');
        btnSec.type = 'button';
        btnSec.disabled = Boolean(entry.explainLoading);
        btnSec.addEventListener('click', () => {
          handlers.onExplain(qaId, {
            action: 'explain_section',
            style: getStyle(),
            section_title: secSelect.value,
          });
        });
        secRow.append(secLabel, secSelect, btnSec);
        toolsDet.append(secRow);
      }

      // Term / Function picker row
      const termRow = el('div', 'swi-explain-tool-row');
      const termLabel = el('label', 'small muted', 'Term / Symbol');
      termLabel.htmlFor = `term-input-${qaKey}`;
      const termList = document.createElement('datalist');
      termList.id = `swi-terms-${qaKey}`;
      for (const t of collectTermSuggestions(ans)) {
        const opt = document.createElement('option');
        opt.value = t;
        termList.append(opt);
      }
      const termInput = document.createElement('input');
      termInput.type = 'text';
      termInput.id = `term-input-${qaKey}`;
      termInput.name = 'target_term';
      termInput.setAttribute('list', termList.id);
      termInput.setAttribute('autocorrect', 'off');
      termInput.setAttribute('autocapitalize', 'none');
      termInput.setAttribute('spellcheck', 'false');
      termInput.placeholder = 'e.g. Flask route, calculate_address, CORS...';
      termInput.disabled = Boolean(entry.explainLoading);

      const btnTerm = el('button', 'btn', 'Explain This Term');
      btnTerm.type = 'button';
      btnTerm.disabled = Boolean(entry.explainLoading);
      btnTerm.addEventListener('click', () => {
        const val = termInput.value.trim();
        if (!val) {
          termInput.focus();
          return;
        }
        handlers.onExplain(qaId, {
          action: 'explain_term',
          style: getStyle(),
          target_term: val,
        });
      });

      const btnFn = el('button', 'btn', 'What Does This Function Do?');
      btnFn.type = 'button';
      btnFn.disabled = Boolean(entry.explainLoading);
      btnFn.addEventListener('click', () => {
        const val = termInput.value.trim();
        if (!val) {
          termInput.focus();
          return;
        }
        handlers.onExplain(qaId, {
          action: 'explain_function',
          style: getStyle(),
          target_term: val,
        });
      });

      termRow.append(termLabel, termInput, termList, btnTerm, btnFn);
      toolsDet.append(termRow);
      explainSection.append(toolsDet);

      if (entry.explainLoading) {
        const loading = el(
          'p',
          'swi-explain-loading small',
          entry.explainStatusText || `Contacting Google Gemini (${activeStyle === 'technical' ? 'Technical' : 'Simple'} style)...`,
        );
        loading.setAttribute('role', 'status');
        loading.setAttribute('aria-live', 'polite');
        explainSection.append(loading);
      } else if (entry.explainFeedback) {
        const fb = el('p', `small swi-explain-feedback ${entry.explainFeedbackError ? 'swi-feedback-error' : 'muted'}`, entry.explainFeedback);
        fb.setAttribute('role', 'status');
        fb.setAttribute('aria-live', 'polite');
        explainSection.append(fb);
      }

      if (Array.isArray(entry.explanations) && entry.explanations.length > 0) {
        const thread = el('div', 'swi-explain-thread');
        const ordered = [...entry.explanations].reverse();
        const latestExp = ordered[0];
        const latestCard = renderExplanationCard(latestExp, onInspectEvidence);
        latestCard.classList.add('swi-explain-card-latest');
        thread.append(latestCard);

        if (ordered.length > 1) {
          const olderDet = el('details', 'swi-older-explanations');
          olderDet.append(el('summary', 'small muted', `Earlier explanations (${ordered.length - 1}) — click to compare`));
          const olderWrap = el('div', 'swi-older-explanations-list');
          for (const olderExp of ordered.slice(1)) {
            olderWrap.append(renderExplanationCard(olderExp, onInspectEvidence));
          }
          olderDet.append(olderWrap);
          thread.append(olderDet);
        }
        explainSection.append(thread);
      }

      // Follow-up clarification form reusing the same investigation context without rescanning
      const followForm = document.createElement('form');
      followForm.className = 'swi-followup-form';
      const fLabel = el('label', 'small muted', 'Follow-up clarification (grounded in this report, without re-scanning workspace)');
      fLabel.htmlFor = `followup-input-${qaKey}`;
      const fRow = el('div', 'swi-explain-tool-row');
      const fInput = document.createElement('input');
      fInput.type = 'text';
      fInput.id = `followup-input-${qaKey}`;
      fInput.name = 'follow_up_question';
      fInput.required = true;
      fInput.placeholder = 'Ask a follow-up about this report...';
      fInput.disabled = Boolean(entry.explainLoading);
      fInput.addEventListener('keydown', (ev) => {
        if (ev.key === 'Enter' && (ev.isComposing || ev.keyCode === 229)) {
          ev.preventDefault();
        }
      });
      const fBtn = el('button', 'btn', 'Ask Follow-Up');
      fBtn.type = 'submit';
      fBtn.disabled = Boolean(entry.explainLoading);

      followForm.addEventListener('submit', (ev) => {
        ev.preventDefault();
        const fq = fInput.value.trim();
        if (!fq) return;
        handlers.onExplain(qaId, {
          action: 'follow_up',
          style: getStyle(),
          follow_up_question: fq,
          parent_explanation_id: latestCompleted?.explanation_id || null,
        });
        fInput.value = '';
      });
      fRow.append(fInput, fBtn);
      followForm.append(fLabel, fRow);
      explainSection.append(followForm);

      card.append(explainSection);
    }

    return card;
  });

  clearAndSet(container, cards);
}
