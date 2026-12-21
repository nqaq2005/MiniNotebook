/**
 * markdown-fallback.js - Zero-dependency Markdown parser & XSS-safe HTML renderer for air-gapped offline mode
 */

function _escHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, ch => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[ch]));
}

function _isSafeUrl(rawUrl) {
  const u = String(rawUrl || '').trim();
  if (!u) return false;
  if (u.startsWith('#')) return true;
  if (u.startsWith('/') && !u.startsWith('//') && !u.startsWith('/\\')) return true;
  return /^https?:\/\//i.test(u);
}

function _formatInlineStyles(s) {
  let res = String(s ?? '').replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  res = res.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
  return res;
}

function _replaceMarkdownLinks(text, linkSpans) {
  let out = '';
  let i = 0;
  const n = text.length;
  while (i < n) {
    const ch = text[i];
    if (ch !== '[') {
      const next = text.indexOf('[', i);
      if (next === -1) { out += text.slice(i); break; }
      out += text.slice(i, next);
      i = next;
      continue;
    }
    // Scan linearly to matching ']' without allowing nested '[' to reset O(n^2)
    let j = i + 1;
    let valid = false;
    while (j < n && text[j] !== '\n') {
      if (text[j] === '[') { valid = false; break; }
      if (text[j] === ']') { valid = j > i + 1 && text[j + 1] === '('; break; }
      j++;
    }
    if (!valid) {
      out += text.slice(i, j > i + 1 && text[j] === '[' ? j : i + 1);
      i = j > i + 1 && text[j] === '[' ? j : i + 1;
      continue;
    }
    const urlStart = j + 2;
    let k = urlStart;
    while (k < n && text[k] !== ')' && text[k] !== '\n' && !/\s/.test(text[k])) k++;
    if (k === urlStart || k >= n || text[k] !== ')') {
      out += text.slice(i, j + 1);
      i = j + 1;
      continue;
    }
    const label = text.slice(i + 1, j);
    const url = text.slice(urlStart, k);
    if (!_isSafeUrl(url)) {
      out += label;
    } else {
      const idx = linkSpans.length;
      linkSpans.push(`<a href="${url}" target="_blank" rel="noopener noreferrer">${_formatInlineStyles(label)}</a>`);
      out += `\u0000LINK${idx}\u0000`;
    }
    i = k + 1;
  }
  return out;
}

function _formatInline(text) {
  const escaped = _escHtml(text);
  const codeSpans = [];
  const linkSpans = [];
  let out = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = codeSpans.length;
    codeSpans.push(`<code>${code}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });
  out = _replaceMarkdownLinks(out, linkSpans);
  out = _formatInlineStyles(out);
  out = out.replace(/\u0000LINK(\d+)\u0000/g, (_, idx) => linkSpans[Number(idx)] || '');
  out = out.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSpans[Number(idx)] || '');
  return out;
}

export function fallbackMarkdownToHtml(markdownText) {
  const src = String(markdownText ?? '').replace(/\r\n?/g, '\n');
  if (!src.trim()) return '';

  const lines = src.split('\n');
  const html = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Fenced code blocks (3+ backticks)
    const fence = line.match(/^(`{3,})([A-Za-z0-9_+-]*)\s*$/);
    if (fence) {
      const fenceTicks = fence[1];
      const closeRe = new RegExp(`^\`{${fenceTicks.length},}\\s*$`);
      const codeLines = [];
      i++;
      while (i < lines.length && !closeRe.test(lines[i])) {
        codeLines.push(_escHtml(lines[i]));
        i++;
      }
      if (i < lines.length) i++;
      html.push(`<pre><code>${codeLines.join('\n')}</code></pre>`);
      continue;
    }

    // Blank line
    if (!line.trim()) {
      i++;
      continue;
    }

    // Horizontal rule
    if (/^\s*(?:---|\*\*\*|___)\s*$/.test(line)) {
      html.push('<hr />');
      i++;
      continue;
    }

    // ATX Headings (# .. ######)
    const hMatch = line.match(/^(#{1,6})\s+(.+)$/);
    if (hMatch) {
      const lvl = hMatch[1].length;
      html.push(`<h${lvl}>${_formatInline(hMatch[2].trim())}</h${lvl}>`);
      i++;
      continue;
    }

    // Blockquote
    if (/^\s*>\s?/.test(line)) {
      const qLines = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        qLines.push(_formatInline(lines[i].replace(/^\s*>\s?/, '')));
        i++;
      }
      html.push(`<blockquote><p>${qLines.join('<br />')}</p></blockquote>`);
      continue;
    }

    // GFM Pipe Table
    if (line.includes('|') && i + 1 < lines.length && /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(lines[i + 1])) {
      const parseRow = r => r.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(c => _formatInline(c.trim()));
      const headers = parseRow(line);
      i += 2;
      const bodyRows = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim()) {
        bodyRows.push(parseRow(lines[i]));
        i++;
      }
      const thead = `<thead><tr>${headers.map(h => `<th>${h}</th>`).join('')}</tr></thead>`;
      const tbody = bodyRows.length
        ? `<tbody>${bodyRows.map(r => `<tr>${headers.map((_, idx) => `<td>${r[idx] ?? ''}</td>`).join('')}</tr>`).join('')}</tbody>`
        : '';
      html.push(`<table>${thead}${tbody}</table>`);
      continue;
    }

    // Unordered or ordered lists
    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(`<li>${_formatInline(lines[i].replace(/^\s*[-*+]\s+/, ''))}</li>`);
        i++;
      }
      html.push(`<ul>${items.join('')}</ul>`);
      continue;
    }
    if (/^\s*\d+[.)]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
        items.push(`<li>${_formatInline(lines[i].replace(/^\s*\d+[.)]\s+/, ''))}</li>`);
        i++;
      }
      html.push(`<ol>${items.join('')}</ol>`);
      continue;
    }

    // Paragraph
    const pLines = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^`{3,}[A-Za-z0-9_+-]*\s*$/.test(lines[i]) &&
      !/^#{1,6}\s+/.test(lines[i]) &&
      !/^\s*>\s?/.test(lines[i]) &&
      !/^\s*[-*+]\s+/.test(lines[i]) &&
      !/^\s*\d+[.)]\s+/.test(lines[i])
    ) {
      pLines.push(_formatInline(lines[i]));
      i++;
    }
    if (!pLines.length) {
      pLines.push(_formatInline(lines[i]));
      i++;
    }
    html.push(`<p>${pLines.join(' ')}</p>`);
  }

  return html.join('\n');
}

export function renderSafeMarkdown(text, extraAllowedAttrs = []) {
  const src = String(text ?? '');
  if (typeof window !== 'undefined' && window.marked && window.DOMPurify) {
    if (typeof window.DOMPurify.addHook === 'function' && !window.DOMPurify._mininotebookRelHooked) {
      window.DOMPurify.addHook('afterSanitizeAttributes', node => {
        if (!node || String(node.tagName || '').toUpperCase() !== 'A') return;
        const href = String(node.getAttribute?.('href') || '').trim();
        if (href.startsWith('//') || href.startsWith('/\\')) {
          node.removeAttribute('href');
        }
        if (node.hasAttribute?.('target')) {
          node.setAttribute('rel', 'noopener noreferrer');
        }
      });
      window.DOMPurify._mininotebookRelHooked = true;
    }
    const html = window.marked.parse(src);
    return extraAllowedAttrs.length
      ? window.DOMPurify.sanitize(html, { ADD_ATTR: extraAllowedAttrs })
      : window.DOMPurify.sanitize(html);
  }
  return fallbackMarkdownToHtml(src);
}

if (typeof window !== 'undefined') {
  Object.assign(window, { fallbackMarkdownToHtml, renderSafeMarkdown });
}
