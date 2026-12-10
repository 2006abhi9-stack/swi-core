/**
 * Safe Zero-innerHTML Markdown-to-DOM Renderer
 * Builds semantic DOM nodes directly via document.createElement + textContent.
 * Untrusted HTML tags (<script>, <img>, on* handlers) render strictly as inert text.
 * Unsafe link protocols (javascript:, data:, vbscript:) are blocked.
 */

const FILE_LINE_RE = /^([A-Za-z0-9_.\-\\/]+\.[A-Za-z0-9]{1,10}):L(\d+)(?:-L?(\d+))?$/;

function isSafeHref(rawHref) {
  if (!rawHref) return false;
  const trimmed = rawHref.trim();
  if (trimmed.startsWith('#')) return true;
  if (/^https?:\/\//i.test(trimmed)) {
    try {
      const u = new URL(trimmed);
      return u.protocol === 'http:' || u.protocol === 'https:';
    } catch {
      return false;
    }
  }
  return false;
}

function makeInlineCodeNode(codeText, onInspectEvidence) {
  if (typeof onInspectEvidence === 'function') {
    const m = FILE_LINE_RE.exec(codeText.trim());
    if (m) {
      const filePath = m[1].replace(/\\/g, '/');
      const lineStart = Number.parseInt(m[2], 10);
      const lineEnd = m[3] ? Number.parseInt(m[3], 10) : lineStart;
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'evidence-btn md-inline-cite';
      btn.textContent = codeText;
      btn.title = `Inspect ${filePath} lines ${lineStart}–${lineEnd}`;
      btn.addEventListener('click', () =>
        onInspectEvidence({ file_path: filePath, line_start: lineStart, line_end: lineEnd }),
      );
      return btn;
    }
  }
  const codeEl = document.createElement('code');
  codeEl.className = 'md-inline-code';
  codeEl.textContent = codeText;
  return codeEl;
}

/**
 * Parse inline Markdown safely without mutating identifiers like snake_case symbols.
 */
export function renderInlineMarkdown(parent, text, options = {}) {
  return renderInlineNodes(parent, text, options.onInspectEvidence || null, 0);
}

function renderInlineNodes(parent, text, onInspectEvidence, depth = 0) {
  if (!text) return;
  if (depth > 4) {
    parent.append(document.createTextNode(text));
    return;
  }

  let i = 0;
  let plainBuf = '';

  const flushPlain = () => {
    if (plainBuf) {
      parent.append(document.createTextNode(plainBuf));
      plainBuf = '';
    }
  };

  while (i < text.length) {
    // Escaped character
    if (text[i] === '\\' && i + 1 < text.length && /[\\`*_{}[\]()#+\-.!|>]/.test(text[i + 1])) {
      plainBuf += text[i + 1];
      i += 2;
      continue;
    }

    // Inline code span (`...` or ``...``)
    if (text[i] === '`') {
      let tickCount = 0;
      while (i + tickCount < text.length && text[i + tickCount] === '`') tickCount += 1;
      const closer = '`'.repeat(tickCount);
      const closeIdx = text.indexOf(closer, i + tickCount);
      if (closeIdx !== -1 && (text[closeIdx + tickCount] !== '`' || tickCount > 1)) {
        const inner = text.slice(i + tickCount, closeIdx);
        flushPlain();
        parent.append(makeInlineCodeNode(inner.trim(), onInspectEvidence));
        i = closeIdx + tickCount;
        continue;
      }
      plainBuf += closer;
      i += tickCount;
      continue;
    }

    // Link [label](url)
    if (text[i] === '[') {
      const closeBracket = text.indexOf(']', i + 1);
      if (closeBracket !== -1 && text[closeBracket + 1] === '(') {
        const closeParen = text.indexOf(')', closeBracket + 2);
        if (closeParen !== -1) {
          const label = text.slice(i + 1, closeBracket);
          const rawUrl = text.slice(closeBracket + 2, closeParen).trim();
          flushPlain();
          if (isSafeHref(rawUrl)) {
            const a = document.createElement('a');
            a.href = rawUrl;
            a.className = 'md-link';
            if (!rawUrl.startsWith('#')) {
              a.target = '_blank';
              a.rel = 'noopener noreferrer';
            }
            renderInlineNodes(a, label, onInspectEvidence, depth + 1);
            parent.append(a);
          } else {
            // Blocked unsafe protocol (e.g. javascript:, data:)
            parent.append(document.createTextNode(label));
          }
          i = closeParen + 1;
          continue;
        }
      }
    }

    // Strong (**...**)
    if (text.startsWith('**', i)) {
      const closeIdx = text.indexOf('**', i + 2);
      if (closeIdx > i + 2 && text[i + 2] !== ' ') {
        flushPlain();
        const strong = document.createElement('strong');
        renderInlineNodes(strong, text.slice(i + 2, closeIdx), onInspectEvidence, depth + 1);
        parent.append(strong);
        i = closeIdx + 2;
        continue;
      }
    }

    // Word-boundary Bold (__...__) so __init__ or snake_case never triggers bold accidentally
    if (text.startsWith('__', i) && (i === 0 || !/[A-Za-z0-9_]/.test(text[i - 1]))) {
      const closeIdx = text.indexOf('__', i + 2);
      if (
        closeIdx > i + 2 &&
        text[i + 2] !== '_' &&
        (closeIdx + 2 >= text.length || !/[A-Za-z0-9_]/.test(text[closeIdx + 2]))
      ) {
        flushPlain();
        const strong = document.createElement('strong');
        renderInlineNodes(strong, text.slice(i + 2, closeIdx), onInspectEvidence, depth + 1);
        parent.append(strong);
        i = closeIdx + 2;
        continue;
      }
    }

    // Italic (*...*) avoiding bullet or multiplication spacing edge cases
    if (text[i] === '*' && text[i + 1] !== '*' && text[i + 1] !== ' ' && i + 1 < text.length) {
      const closeIdx = text.indexOf('*', i + 1);
      if (closeIdx > i + 1 && text[closeIdx - 1] !== ' ' && text[closeIdx + 1] !== '*') {
        flushPlain();
        const em = document.createElement('em');
        renderInlineNodes(em, text.slice(i + 1, closeIdx), onInspectEvidence, depth + 1);
        parent.append(em);
        i = closeIdx + 1;
        continue;
      }
    }

    plainBuf += text[i];
    i += 1;
  }

  flushPlain();
}

function splitTableRow(line) {
  let trimmed = line.trim();
  if (trimmed.startsWith('|')) trimmed = trimmed.slice(1);
  if (trimmed.endsWith('|')) trimmed = trimmed.slice(0, -1);
  return trimmed.split('|').map((cell) => cell.trim());
}

function isTableSeparator(line) {
  const trimmed = line.trim();
  if (!trimmed.includes('-')) return false;
  const cells = splitTableRow(trimmed);
  return cells.length >= 1 && cells.every((c) => /^:?-{3,}:?$/.test(c));
}

function appendParagraphLines(container, lines, onInspectEvidence) {
  if (!lines.length) return;
  const p = document.createElement('p');
  p.className = 'md-p';
  for (let idx = 0; idx < lines.length; idx += 1) {
    const line = lines[idx];
    const hardBreak = line.endsWith('  ');
    renderInlineNodes(p, hardBreak ? line.slice(0, -2) : line, onInspectEvidence);
    if (idx < lines.length - 1) {
      p.append(hardBreak ? document.createElement('br') : document.createTextNode(' '));
    }
  }
  container.append(p);
}

/**
 * Render Markdown text into a DocumentFragment containing strictly safe DOM nodes.
 */
export function renderSafeMarkdown(markdownText, options = {}) {
  const frag = document.createDocumentFragment();
  if (!markdownText || typeof markdownText !== 'string') return frag;

  const onInspectEvidence = options.onInspectEvidence || null;
  const lines = markdownText.replace(/\r\n?/g, '\n').split('\n');
  let i = 0;

  while (i < lines.length) {
    const rawLine = lines[i];
    const trimmed = rawLine.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    // 1. Fenced code block (``` or ~~~), resilient even when unclosed
    const fenceMatch = /^(`{3,}|~{3,})(.*)$/.exec(trimmed);
    if (fenceMatch) {
      const fence = fenceMatch[1];
      const lang = fenceMatch[2].trim();
      const codeLines = [];
      i += 1;
      while (i < lines.length) {
        if (lines[i].trim().startsWith(fence[0].repeat(fence.length))) {
          i += 1;
          break;
        }
        codeLines.push(lines[i]);
        i += 1;
      }
      const wrap = document.createElement('div');
      wrap.className = 'md-code-wrap';
      if (lang) {
        const langBadge = document.createElement('span');
        langBadge.className = 'md-code-lang cs-mono';
        langBadge.textContent = lang;
        wrap.append(langBadge);
      }
      const pre = document.createElement('pre');
      pre.className = 'md-code-block cs-scroller';
      pre.tabIndex = 0;
      const code = document.createElement('code');
      code.textContent = codeLines.join('\n');
      pre.append(code);
      wrap.append(pre);
      frag.append(wrap);
      continue;
    }

    // 2. ATX Heading
    const headingMatch = /^(#{1,6})\s+(.+?)\s*#*\s*$/.exec(trimmed);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const tag = level <= 2 ? 'h3' : level === 3 ? 'h4' : 'h5';
      const h = document.createElement(tag);
      h.className = `md-heading md-h${level}`;
      renderInlineNodes(h, headingMatch[2], onInspectEvidence);
      frag.append(h);
      i += 1;
      continue;
    }

    // 3. Horizontal Rule
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      const hr = document.createElement('hr');
      hr.className = 'md-hr';
      frag.append(hr);
      i += 1;
      continue;
    }

    // 4. Table (requires header row containing '|' + valid separator row)
    if (rawLine.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = splitTableRow(rawLine);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      const scroller = document.createElement('div');
      scroller.className = 'md-table-scroll cs-scroller';
      const table = document.createElement('table');
      table.className = 'md-table';
      const thead = document.createElement('thead');
      const hrow = document.createElement('tr');
      for (const hText of headers) {
        const th = document.createElement('th');
        th.scope = 'col';
        renderInlineNodes(th, hText, onInspectEvidence);
        hrow.append(th);
      }
      thead.append(hrow);
      const tbody = document.createElement('tbody');
      for (const rowCells of rows) {
        const tr = document.createElement('tr');
        for (let c = 0; c < headers.length; c += 1) {
          const td = document.createElement('td');
          renderInlineNodes(td, rowCells[c] || '', onInspectEvidence);
          tr.append(td);
        }
        tbody.append(tr);
      }
      table.append(thead, tbody);
      scroller.append(table);
      frag.append(scroller);
      continue;
    }

    // 5. Blockquote
    if (/^>\s?/.test(trimmed)) {
      const quoteLines = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ''));
        i += 1;
      }
      const bq = document.createElement('blockquote');
      bq.className = 'md-blockquote';
      appendParagraphLines(bq, quoteLines, onInspectEvidence);
      frag.append(bq);
      continue;
    }

    // 6. Bullet or Ordered List
    const ulStart = /^[-*+]\s+(.*)$/.exec(trimmed);
    const olStart = /^\d+[.)]\s+(.*)$/.exec(trimmed);
    if (ulStart || olStart) {
      const isOrdered = Boolean(olStart);
      const listEl = document.createElement(isOrdered ? 'ol' : 'ul');
      listEl.className = isOrdered ? 'md-ol' : 'md-ul';
      const itemPattern = isOrdered ? /^\s*\d+[.)]\s+(.*)$/ : /^\s*[-*+]\s+(.*)$/;
      while (i < lines.length) {
        const lineMatch = itemPattern.exec(lines[i]);
        if (!lineMatch) break;
        const li = document.createElement('li');
        let itemText = lineMatch[1];
        i += 1;
        // Consume wrapped indented continuation lines cleanly
        while (
          i < lines.length &&
          lines[i].trim() !== '' &&
          !/^\s*([-*+]\s+|\d+[.)]\s+|#{1,6}\s+|```|~~~|>)/.test(lines[i])
        ) {
          itemText += ' ' + lines[i].trim();
          i += 1;
        }
        renderInlineNodes(li, itemText, onInspectEvidence);
        listEl.append(li);
      }
      frag.append(listEl);
      continue;
    }

    // 7. Paragraph (stops before any block start)
    const paraLines = [];
    while (i < lines.length) {
      const cur = lines[i];
      const curTrim = cur.trim();
      if (!curTrim) break;
      if (
        paraLines.length > 0 &&
        (/^(#{1,6}\s+|```|~~~|>\s?|[-*+]\s+|\d+[.)]\s+|(-{3,}|\*{3,}|_{3,})$)/.test(curTrim) ||
          (cur.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])))
      ) {
        break;
      }
      paraLines.push(curTrim);
      i += 1;
    }
    appendParagraphLines(frag, paraLines, onInspectEvidence);
  }

  return frag;
}
