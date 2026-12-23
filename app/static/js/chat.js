/**
 * chat.js - Multi-turn question submission, streaming answer processing, citation chips, and markdown rendering
 */
import { Api } from './api.js';
import { t } from './i18n.js';
import { renderSafeMarkdown } from './markdown-fallback.js';
import { escapeAttr, escapeHtml, fmtMs, getActiveLlmConfig } from './ui.js';

const MAX_HISTORY_TURNS = 6;
let _conversationGeneration = 0;

function _historyStorageKey(notebookId) {
  return `mininotebook_chat_history:${notebookId || window.globalState?.currentNotebookId || 'default'}`;
}

export function updateChatContextBadge() {
  const badge = document.getElementById('chat-context-badge');
  if (!badge) return;
  const turns = Math.floor((window.globalState?.chatHistory?.length || 0) / 2);
  if (turns <= 0) {
    badge.classList.add('hidden');
    return;
  }
  const isEn = window.currentLanguage === 'en';
  badge.textContent = isEn ? `Context: ${turns}t` : `Ngữ cảnh: ${turns} lượt`;
  badge.classList.remove('hidden');
}

export function loadChatHistoryForNotebook(notebookId) {
  let hist = [];
  try {
    const raw = sessionStorage.getItem(_historyStorageKey(notebookId));
    const parsed = raw ? JSON.parse(raw) : [];
    if (Array.isArray(parsed)) hist = parsed.slice(-MAX_HISTORY_TURNS);
  } catch (e) {}
  if (window.globalState) window.globalState.chatHistory = hist;
  updateChatContextBadge();
}

function _saveChatTurn(question, answerText, notebookId = null, turnGen = null) {
  if (!question || !answerText) return;
  if (turnGen !== null && turnGen !== _conversationGeneration) return;
  const targetId = notebookId || window.globalState?.currentNotebookId || 'default';
  const curId = window.globalState?.currentNotebookId || 'default';
  const key = _historyStorageKey(targetId);
  let hist = [];
  if (targetId === curId && Array.isArray(window.globalState?.chatHistory)) {
    hist = [...window.globalState.chatHistory];
  } else {
    try {
      const raw = sessionStorage.getItem(key);
      const parsed = raw ? JSON.parse(raw) : [];
      if (Array.isArray(parsed)) hist = parsed;
    } catch (e) {}
  }
  const compactAns = answerText.trim().slice(0, 1200);
  hist.push({ role: 'user', content: question }, { role: 'assistant', content: compactAns });
  const trimmed = hist.slice(-MAX_HISTORY_TURNS);
  try { sessionStorage.setItem(key, JSON.stringify(trimmed)); } catch (e) {}
  if (targetId === curId) {
    if (window.globalState) window.globalState.chatHistory = trimmed;
    updateChatContextBadge();
  }
}

export function renderMarkdown(text) {
  return renderSafeMarkdown(text);
}

function setAskButtonMode(streaming) {
  const btn = document.getElementById('btn-ask');
  if (!btn) return;
  btn.disabled = false;
  btn.dataset.mode = streaming ? 'stop' : 'send';
  btn.title = streaming ? t('Dừng') : t('Gửi');
  btn.innerHTML = streaming
    ? '<svg class="w-3.5 h-3.5" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>'
    : '<svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2.4" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M5 12h14M12 5l7 7-7 7"/></svg>';
}

const _NON_CITE_PREFIXES = new Set([
  'note', 'notes', 'warning', 'caution', 'tip', 'example', 'examples',
  'figure', 'fig', 'table', 'tab', 'section', 'sec', 'appendix',
  'source', 'sources', 'todo', 'tbd', 'ref', 'refs', 'equation', 'eq',
  'lưu ý', 'ghi chú', 'ví dụ', 'hình', 'bảng', 'chú thích'
]);

function _extractBalancedBrackets(text) {
  const spans = [];
  let depth = 0, start = -1;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (ch === '\n') { depth = 0; start = -1; continue; }
    if (ch === '[') { if (depth === 0) start = i; depth++; }
    else if (ch === ']' && depth > 0) {
      depth--;
      if (depth === 0 && start >= 0) {
        spans.push({ start, end: i + 1, inner: text.slice(start + 1, i) });
        start = -1;
      }
    }
  }
  return spans;
}

function _buildCitationFragment(text, papers) {
  const spans = _extractBalancedBrackets(text);
  if (!spans.length) return null;
  const frag = document.createDocumentFragment();
  let cursor = 0, replaced = false;

  for (const sp of spans) {
    const segs = sp.inner.split(';').map(s => s.trim()).filter(Boolean);
    const parsed = [];
    for (const seg of segs) {
      const colonIdx = seg.indexOf(':');
      if (colonIdx <= 0) continue;
      const pid = seg.slice(0, colonIdx).trim();
      const sec = seg.slice(colonIdx + 1).trim();
      if (!pid || !sec || _NON_CITE_PREFIXES.has(pid.toLowerCase())) continue;
      parsed.push({ pid, sec });
    }
    if (!parsed.length) continue;

    if (sp.start > cursor) frag.appendChild(document.createTextNode(text.slice(cursor, sp.start)));
    parsed.forEach(({ pid, sec }) => {
      const cleanPid = pid.replace(/v\d+$/i, '');
      const idx = papers.findIndex(p => p.paper_id === pid || p.paper_id === cleanPid);
      const chip = document.createElement('span');
      chip.className = 'cite-chip cursor-pointer';
      chip.setAttribute('data-paper-id', idx >= 0 ? papers[idx].paper_id : pid);
      chip.setAttribute('title', `${pid} • ${sec}`);
      chip.textContent = idx >= 0 ? String(idx + 1) : pid;
      frag.appendChild(chip);
    });
    cursor = sp.end;
    replaced = true;
  }
  if (!replaced) return null;
  if (cursor < text.length) frag.appendChild(document.createTextNode(text.slice(cursor)));
  return frag;
}

export function formatInlineCitations(htmlStr) {
  const papers = window.globalState?.papers || [];
  const tpl = document.createElement('div');
  tpl.innerHTML = String(htmlStr ?? '');
  const walker = document.createTreeWalker(tpl, NodeFilter.SHOW_TEXT);
  const textNodes = [];
  for (let n; (n = walker.nextNode()); ) {
    if (n.parentElement && n.parentElement.closest('code, pre, a, script, style, .cite-chip')) continue;
    if (n.nodeValue && n.nodeValue.includes('[') && n.nodeValue.includes(':')) textNodes.push(n);
  }
  for (const node of textNodes) {
    const frag = _buildCitationFragment(node.nodeValue, papers);
    if (frag && node.parentNode) node.parentNode.replaceChild(frag, node);
  }

  // Second pass: handle citations spanning inline Markdown tags (e.g., [2305.14314: <strong>Methods</strong>, p.4])
  if (typeof tpl.querySelectorAll !== 'function' || typeof document.createRange !== 'function') {
    return tpl.innerHTML;
  }
  const blocks = tpl.querySelectorAll('p, li, td, th, blockquote, dd, h1, h2, h3, h4, h5, h6');
  for (const blk of blocks) {
    const w = document.createTreeWalker(blk, NodeFilter.SHOW_TEXT);
    const segments = [];
    let full = '';
    for (let tn; (tn = w.nextNode()); ) {
      if (tn.parentElement && tn.parentElement.closest('code, pre, a, script, style, .cite-chip')) continue;
      const val = tn.nodeValue || '';
      if (!val) continue;
      segments.push({ node: tn, start: full.length, end: full.length + val.length });
      full += val;
    }
    if (!full.includes('[') || !full.includes(':')) continue;
    const matches = _extractBalancedBrackets(full).filter(
      m => Boolean(_buildCitationFragment(full.slice(m.start, m.end), papers))
    );
    if (!matches.length) continue;
    const findLoc = (pos, isEnd = false) => {
      for (const seg of segments) {
        if (isEnd ? pos <= seg.end : pos < seg.end) {
          return { node: seg.node, offset: Math.max(0, Math.min(seg.node.nodeValue.length, pos - seg.start)) };
        }
      }
      const last = segments[segments.length - 1];
      return last ? { node: last.node, offset: last.node.nodeValue.length } : null;
    };
    for (let k = matches.length - 1; k >= 0; k--) {
      const m = matches[k];
      const startLoc = findLoc(m.start, false);
      const endLoc = findLoc(m.end, true);
      const frag = _buildCitationFragment(full.slice(m.start, m.end), papers);
      if (!startLoc || !endLoc || !frag || typeof document.createRange !== 'function') continue;
      try {
        const range = document.createRange();
        range.setStart(startLoc.node, startLoc.offset);
        range.setEnd(endLoc.node, endLoc.offset);
        range.deleteContents();
        range.insertNode(frag);
      } catch (e) {}
    }
  }
  return tpl.innerHTML;
}

export function renderAnswerHtml(text) {
  const cleanHtml = renderSafeMarkdown(text, ['data-paper-id']);
  return formatInlineCitations(cleanHtml);
}

export function clearConversation(opts = {}) {
  _conversationGeneration++;
  const r = document.getElementById('qa-results'); if (r) r.innerHTML = '';
  document.getElementById('notebook-overview')?.classList.remove('hidden');
  if (!opts?.keepStorage) {
    if (window.globalState) window.globalState.chatHistory = [];
    try { sessionStorage.removeItem(_historyStorageKey()); } catch (e) {}
    updateChatContextBadge();
  }
}

export async function submitQuestion(e) {
  if (e) e.preventDefault();
  if (window.activeController) { window.activeController.abort(); return; }
  const input = document.getElementById('question-input');
  const question = input.value.trim();
  if (!question) return;
  input.value = '';

  const lrMode = document.getElementById('cfg-lightrag-mode')?.value || 'hybrid';
  const llmCfg = typeof getActiveLlmConfig === 'function' ? getActiveLlmConfig() : {
    llm_provider: document.getElementById('cfg-provider')?.value,
    llm_model: document.getElementById('cfg-model')?.value,
    llm_base_url: '',
    reasoning_effort: document.getElementById('cfg-reasoning')?.value,
    api_key: document.getElementById('cfg-api-key')?.value
  };
  const historySnapshot = (window.globalState?.chatHistory || []).slice(-MAX_HISTORY_TURNS);
  const payload = {
    question,
    language: window.currentLanguage || 'vi',
    search_mode: lrMode,
    lightrag_mode: lrMode,
    history: historySnapshot,
    ...llmCfg
  };

  const originNotebookId = window.globalState?.currentNotebookId || 'default';
  const turnGen = _conversationGeneration;
  document.getElementById('notebook-overview')?.classList.add('hidden');
  const view = createStreamingCard(question, originNotebookId, turnGen);
  window.activeController = new AbortController();
  setAskButtonMode(true);

  try {
    const res = await Api.askStream(payload, window.activeController.signal);
    if (!res.ok || !res.body) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader(), decoder = new TextDecoder();
    let buffer = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      for (let nl; (nl = buffer.indexOf('\n')) >= 0; ) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (line) view.handle(JSON.parse(line));
      }
    }
    if (buffer.trim()) view.handle(JSON.parse(buffer.trim()));
  } catch (err) {
    if (err.name === 'AbortError') view.stopped();
    else view.handle({ type: 'error', message: err.message });
  } finally {
    try {
      view.finish();
    } finally {
      window.activeController = null;
      setAskButtonMode(false);
    }
  }
}

function createStreamingCard(question, originNotebookId = null, turnGen = null) {
  const card = Object.assign(document.createElement('div'), { className: 'flex flex-col gap-4' });
  card.innerHTML = `
    <div class="user-bubble">${escapeHtml(question)}</div>
    <div class="flex gap-3">
      <div class="w-7 h-7 rounded-full shrink-0 mt-0.5" style="background: conic-gradient(from 210deg, #4285f4, #9b72cb, #d96570, #4285f4);"></div>
      <div class="min-w-0 flex-1 space-y-3">
        <div class="flex items-center gap-2"><span data-role="badge" class="chip !py-0.5">${t('Đang tìm trong nguồn…')}</span></div>
        <details data-role="thinking-wrap" class="hidden rounded-2xl px-4 py-2.5 surface">
          <summary class="text-xs font-medium t-accent cursor-pointer select-none"><span data-role="thinking-label">${t('Đang suy luận…')}</span></summary>
          <div data-role="thinking" class="mt-2 text-xs t-muted leading-relaxed whitespace-pre-wrap max-h-64 overflow-y-auto font-mono"></div>
        </details>
        <div data-role="notice" class="hidden text-xs rounded-xl px-3.5 py-2"></div>
        <div data-role="answer" class="markdown-body text-[14.5px]">
          <div class="flex items-center gap-2 text-xs t-muted">
            <span class="w-3.5 h-3.5 border-2 rounded-full animate-spin" style="border-color: var(--accent); border-top-color: transparent"></span>
            <span data-role="status">${t('Đang truy xuất nguồn (LightRAG + Reranker)…')}</span>
          </div>
        </div>
        <div data-role="actions" class="hidden flex items-center gap-2 pt-1"></div>
        <details data-role="sources-wrap" class="w-full hidden">
          <summary data-role="sources-label" class="text-xs font-medium t-accent cursor-pointer select-none"></summary>
          <div data-role="sources" class="mt-3 grid grid-cols-1 gap-2.5"></div>
        </details>
        <div data-role="timings" class="text-[11px] font-mono t-faint"></div>
      </div>
    </div>`;
  document.getElementById('qa-results').appendChild(card);
  card.scrollIntoView({ behavior: 'smooth', block: 'end' });
  card.addEventListener('click', e => {
    const pid = e.target.closest('[data-paper-id]')?.getAttribute('data-paper-id');
    if (pid && typeof inspectSourcePaper === 'function') inspectSourcePaper(pid);
  });

  const $ = role => card.querySelector(`[data-role="${role}"]`);
  const scrollArea = document.getElementById('chat-scroll-area');
  let answerText = '', thinkingText = '', renderPending = false, lastRenderTime = 0, renderTimer = null;
  let gotFirstToken = false, hadError = false, tFirst = null;
  const tStart = performance.now();

  const nearBottom = () => scrollArea ? (scrollArea.scrollHeight - scrollArea.scrollTop - scrollArea.clientHeight < 160) : false;
  const setBadge = (text, color) => { const b = $('badge'); b.textContent = text; b.style.color = color || ''; };
  const showNotice = (text, colorVar) => {
    const n = $('notice');
    n.textContent = text;
    n.className = 'text-xs rounded-xl px-3.5 py-2';
    n.style.cssText = `background: color-mix(in srgb, ${colorVar} 14%, transparent); color: ${colorVar};`;
  };
  const markFirstToken = () => {
    if (gotFirstToken) return;
    gotFirstToken = true; tFirst = performance.now();
    setBadge(t('Đang tạo câu trả lời…'), 'var(--accent)');
  };

  function scheduleRender(immediate = false) {
    if (renderPending && !immediate) return;
    const delay = immediate ? 0 : Math.max(0, 75 - (performance.now() - lastRenderTime));
    clearTimeout(renderTimer);
    renderPending = true;
    renderTimer = setTimeout(() => requestAnimationFrame(() => {
      renderPending = false; lastRenderTime = performance.now();
      const stick = nearBottom();
      $('answer').innerHTML = renderAnswerHtml(answerText) +
        '<span class="inline-block w-1.5 h-4 align-middle animate-pulse ml-0.5" style="background: var(--accent)"></span>';
      if (thinkingText) $('thinking').textContent = thinkingText;
      if (stick && scrollArea) scrollArea.scrollTop = scrollArea.scrollHeight;
    }), delay);
  }

  function renderSources(citations) {
    $('sources-wrap').classList.remove('hidden');
    const c = citations.length;
    $('sources-label').textContent = window.currentLanguage === 'en' ? `View ${c} source ${c === 1 ? 'excerpt' : 'excerpts'}` : `Xem ${c} đoạn trích nguồn`;
    $('sources').innerHTML = citations.map((x, i) => {
      const scoreText = Number.isFinite(Number(x.rerank_score)) ? String(Number(x.rerank_score)) : '0';
      return `
      <div data-paper-id="${escapeAttr(x.paper_id)}" class="surface p-3.5 space-y-1.5 cursor-pointer transition hover:opacity-90" style="border:1px solid var(--border)">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <span class="text-xs font-medium t-accent font-mono">#${i + 1} ${escapeHtml(x.citation_tag)}</span>
          <span class="text-[11px] t-faint font-mono">score: ${scoreText}</span>
        </div>
        <div class="text-xs font-medium t-strong">${escapeHtml(x.paper_title)}</div>
        <div class="text-xs t-muted leading-relaxed line-clamp-3">${escapeHtml(x.content)}</div>
      </div>`;
    }).join('');
  }

  function renderActions() {
    if (!answerText || hadError) return;
    const actions = $('actions');
    actions.classList.remove('hidden');
    actions.innerHTML = `
      <button data-act="save" class="btn-outline !py-1.5 !text-xs flex items-center gap-1.5">
        <svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z"/></svg>
        ${t('Chèn vào Markdown')}
      </button>
      <button data-act="copy" class="btn-outline !py-1.5 !text-xs">${t('Sao chép')}</button>`;
    actions.querySelector('[data-act="save"]').onclick = ev => {
      if (typeof window.insertChatAnswerToMarkdown === 'function') {
        window.insertChatAnswerToMarkdown(question, answerText);
        ev.currentTarget.textContent = t('✓ Đã chèn');
      }
    };
    actions.querySelector('[data-act="copy"]').onclick = async ev => { try { await navigator.clipboard.writeText(answerText); ev.currentTarget.textContent = t('✓ Đã chép'); } catch (e) {} };
  }

  return {
    handle(ev) {
      if (ev.type === 'status') { const s = $('status'); if (s) s.textContent = ev.message; }
      else if (ev.type === 'sources') {
        renderSources(ev.citations || []);
        setBadge(t('Đang chờ token đầu tiên…'), 'var(--accent)');
        $('timings').textContent = `retrieval ${fmtMs(ev.retrieval_ms)}`;
      } else if (ev.type === 'thinking') {
        markFirstToken(); thinkingText += ev.text;
        $('thinking-wrap').classList.remove('hidden');
        const cnt = thinkingText.length.toLocaleString();
        $('thinking-label').textContent = window.currentLanguage === 'en' ? `Reasoning… (${cnt} chars)` : `Đang suy luận… (${cnt} ký tự)`;
        if (!answerText) $('answer').innerHTML = `<div class="text-xs t-faint">${t('Mô hình đang suy luận — câu trả lời sẽ hiện ở đây…')}</div>`;
        scheduleRender();
      } else if (ev.type === 'token') { markFirstToken(); answerText += ev.text; scheduleRender(); }
      else if (ev.type === 'fallback') {
        if (ev.text) hadError = false; // Keep Copy/Insert active on valid extractive fallback (Bug 33)
        answerText = ev.text || '';
        showNotice(ev.message, 'var(--warn)');
        scheduleRender();
      } else if (ev.type === 'done') {
        if (ev.answer) answerText = ev.answer;
        const tm = ev.timings || {};
        if (!hadError && !ev.is_partial) {
          setBadge(ev.is_grounded ? t('✓ Trích dẫn đã xác minh') : t('Đoạn trích nguồn'), ev.is_grounded ? 'var(--ok)' : 'var(--warn)');
        } else if (ev.is_partial) {
          setBadge(t('Câu trả lời bị ngắt quãng'), 'var(--warn)');
        }
        $('timings').textContent = `retrieval ${fmtMs(tm.retrieval_ms)} • first token ${fmtMs(tm.ttft_ms)} • generation ${fmtMs(tm.llm_ms)} • total ${fmtMs(tm.total_ms)}`;
      } else if (ev.type === 'error') {
        hadError = true;
        showNotice(`${t('Lỗi')}: ${ev.message}`, 'var(--danger)');
        setBadge(t('Lỗi'), 'var(--danger)');
      }
    },
    stopped() {
      setBadge(t('Đã dừng'), 'var(--muted)');
      const elapsed = Math.round(performance.now() - tStart);
      $('timings').textContent = `${t('đã dừng sau')} ${fmtMs(elapsed)}` + (tFirst ? ` • first token ${fmtMs(Math.round(tFirst - tStart))}` : '');
    },
    finish() {
      clearTimeout(renderTimer); renderTimer = null; renderPending = false; // Prevent stale cursor after done (Bug 33)
      $('answer').innerHTML = answerText ? renderAnswerHtml(answerText) : `<div class="text-xs t-faint">${t('Chưa có câu trả lời.')}</div>`;
      if (thinkingText) {
        const cnt = thinkingText.length.toLocaleString();
        $('thinking').textContent = thinkingText;
        $('thinking-label').textContent = window.currentLanguage === 'en' ? `Reasoning process (${cnt} chars)` : `Quá trình suy luận (${cnt} ký tự)`;
      }
      renderActions();
      if (answerText && !hadError) _saveChatTurn(question, answerText, originNotebookId, turnGen);
    }
  };
}

Object.assign(window, {
  renderMarkdown, renderAnswerHtml, setAskButtonMode, formatInlineCitations,
  clearConversation, submitQuestion, createStreamingCard,
  loadChatHistoryForNotebook, updateChatContextBadge
});
