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
  if (u.startsWith('#') || u.startsWith('/')) return true;
  return /^https?:\/\//i.test(u);
}

function _formatInline(text) {
  const escaped = _escHtml(text);
  const codeSpans = [];
  let out = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
    const idx = codeSpans.length;
    codeSpans.push(`<code>${code}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });
  out = out.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
    if (!_isSafeUrl(url)) return label;
    return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });
  out = out.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  out = out.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, '$1<em>$2</em>');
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
