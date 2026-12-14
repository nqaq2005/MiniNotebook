/**
 * markdown-editor.js - Markdown workspace logic, Split/Overlay layout modes, auto-save, and per-notebook notes
 */
import { renderMarkdown } from './chat.js';
import { t } from './i18n.js';
import { escapeHtml } from './ui.js';

const _mdGet = (k, legacy, fb) => { try { return localStorage.getItem(k) || localStorage.getItem(legacy) || fb; } catch (e) { return fb; } };
const _mdSet = (k, v) => { try { localStorage.setItem(k, v); return true; } catch (e) { return false; } };
const _$ = id => document.getElementById(id);

function _mdContentKey(nbId) {
  const id = nbId || window.globalState?.currentNotebookId || 'default';
  return `mininotebook_markdown_content:${id}`;
}
function _mdTitleKey(nbId) {
  const id = nbId || window.globalState?.currentNotebookId || 'default';
  return `mininotebook_markdown_title:${id}`;
}

export function loadMarkdownForNotebook(nbId) {
  const textarea = _$('md-textarea');
  const titleInput = _$('md-doc-title');
  if (!textarea) return;
  const id = nbId || window.globalState?.currentNotebookId || 'default';
  let saved = null;
  try {
    saved = localStorage.getItem(_mdContentKey(id));
    if (saved === null && id === 'default') {
      saved = localStorage.getItem('mininotebook_markdown_content') ?? localStorage.getItem('scholar_markdown_content');
    }
  } catch (e) {}
  textarea.value = saved !== null ? saved : (
    '# Ghi chú nghiên cứu\n\n' +
    'Chào mừng bạn đến với khu vực **soạn thảo Markdown**!\n\n' +
    '- Bạn có thể tự do ghi lại ý tưởng, phân tích tài liệu và cấu trúc bài báo.\n' +
    '- Bấm nút **"Chèn vào Markdown"** dưới câu trả lời của AI bên cạnh để tự động thêm vào đây.\n' +
    '- Có thể đặt ghi chú cạnh khung chat hoặc phủ toàn bộ khung chat bằng hai nút ở thanh tiêu đề.\n\n---\n'
  );
  let savedTitle = '';
  try {
    savedTitle = localStorage.getItem(_mdTitleKey(id)) || (id === 'default' ? (localStorage.getItem('mininotebook_markdown_title') || localStorage.getItem('scholar_markdown_title') || '') : '');
  } catch (e) {}
  if (titleInput) titleInput.value = savedTitle || 'Ghi chú nghiên cứu.md';
  updateMarkdownStats();
  updateMarkdownPreview();
}

let mdEditorMode = _mdGet('mininotebook_md_mode', 'scholar_md_mode', 'edit');
let mdLayoutMode = _mdGet('mininotebook_md_layout_mode', 'scholar_md_layout_mode', 'split');
let mdSaveTimer = null;
let _pendingSaveKey = null;
let _pendingSaveText = null;
let mdPanelPlaceholder = null;
let _copyResetTimer = null;
let _copySavedIndicatorHtml = null;

export function flushPendingMarkdownSave() {
  if (mdSaveTimer !== null) {
    clearTimeout(mdSaveTimer);
    mdSaveTimer = null;
  }
  if (_pendingSaveKey && _pendingSaveText !== null) {
    if (!_mdSet(_pendingSaveKey, _pendingSaveText)) {
      return false;
    }
    _pendingSaveKey = null;
    _pendingSaveText = null;
  }
  return true;
}

export function initMarkdownEditor() {
  const textarea = _$('md-textarea');
  if (!textarea) return;

  loadMarkdownForNotebook(window.globalState?.currentNotebookId || 'default');

  setEditorViewMode(mdEditorMode);
  setMarkdownLayoutMode(mdLayoutMode);
  updateMarkdownStats();
  updateMarkdownPreview();

  textarea.addEventListener('keydown', (e) => {
    const mod = e.ctrlKey || e.metaKey;
    const key = (e.key || '').toLowerCase();
    if (e.key === 'Tab') {
      e.preventDefault();
      const s = textarea.selectionStart;
      textarea.value = textarea.value.slice(0, s) + '  ' + textarea.value.slice(textarea.selectionEnd);
      textarea.selectionStart = textarea.selectionEnd = s + 2;
      handleMarkdownInput();
    } else if (mod && key === 'b') {
      e.preventDefault();
      insertMd('**', '**', 'chữ in đậm');
    } else if (mod && !e.shiftKey && key === 'i') {
      e.preventDefault(); e.stopPropagation();
      if (typeof toggleSettingsModal === 'function') toggleSettingsModal();
    } else if (mod && !e.shiftKey && key === 'm') {
      e.preventDefault(); e.stopPropagation();
      toggleMarkdownPanel();
    } else if (mod && e.shiftKey && key === 's') {
      e.preventDefault(); e.stopPropagation();
      if (typeof toggleSourcesSidebar === 'function') toggleSourcesSidebar();
    }
  });
  initMarkdownLayoutTracking();
}

function handleMarkdownInput() {
  const textarea = _$('md-textarea');
  if (!textarea) return;
  const text = textarea.value;
  const targetKey = _mdContentKey();
  const ind = _$('md-save-indicator');
  if (ind) ind.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-amber-400"></span> ${t('Đang lưu...')}`;
  clearTimeout(mdSaveTimer);
  _pendingSaveKey = targetKey;
  _pendingSaveText = text;
  mdSaveTimer = setTimeout(() => {
    mdSaveTimer = null;
    if (_mdSet(targetKey, text)) {
      if (_pendingSaveKey === targetKey && _pendingSaveText === text) {
        _pendingSaveKey = null;
        _pendingSaveText = null;
      }
      if (ind) ind.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-emerald-400"></span> ${t('Đã lưu')}`;
    } else {
      if (ind) ind.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-red-400"></span> ${t('Chưa lưu (bộ nhớ đầy)')}`;
    }
  }, 300);
  updateMarkdownStats();
  if (mdEditorMode === 'split' || mdEditorMode === 'preview') updateMarkdownPreview();
}

function updateMarkdownStats() {
  const textarea = _$('md-textarea');
  if (!textarea) return;
  const text = textarea.value.trim();
  const words = text ? text.split(/\s+/).filter(Boolean).length : 0;
  const lines = text ? text.split('\n').length : 1;
  const set = (id, val) => { const el = _$(id); if (el) el.textContent = val; };
  set('md-stat-words', `${words} ${t('từ')}`);
  set('md-stat-chars', `${text.length} ${t('ký tự')}`);
  set('md-stat-lines', `${lines} ${t('dòng')}`);
}

function updateMarkdownPreview() {
  const preview = _$('md-preview-pane'), textarea = _$('md-textarea');
  if (!preview || !textarea) return;
  const raw = textarea.value;
  if (!raw.trim()) {
    preview.innerHTML = `<div class="text-xs t-faint italic p-4 text-center">${t('Nội dung xem trước sẽ hiển thị ở đây...')}</div>`;
    return;
  }
  try { preview.innerHTML = renderMarkdown(raw); }
  catch (err) { preview.innerHTML = '<div class="text-xs text-red-400 p-2">Lỗi render: ' + escapeHtml(err.message) + '</div>'; }
}

function setEditorViewMode(mode) {
  mdEditorMode = mode;
  _mdSet('mininotebook_md_mode', mode);
  const ed = _$('md-editor-pane'), pr = _$('md-preview-pane');
  const showEd = mode !== 'preview', showPr = mode === 'preview' || mode === 'split';
  if (ed) { ed.classList.toggle('hidden', !showEd); if (showEd) ed.style.width = mode === 'split' ? '50%' : '100%'; }
  if (pr) { pr.classList.toggle('hidden', !showPr); if (showPr) pr.style.width = mode === 'split' ? '50%' : '100%'; }
  [['edit', 'btn-md-mode-edit'], ['split', 'btn-md-mode-split'], ['preview', 'btn-md-mode-preview']].forEach(([m, id]) => {
    const b = _$(id); if (b) b.classList.toggle('active', mode === m || (m === 'edit' && !showPr));
  });
  if (showPr) updateMarkdownPreview();
}

function setMarkdownLayoutMode(mode) {
  if (!_$('markdown-panel')) return;
  mdLayoutMode = mode === 'overlay' ? 'overlay' : 'split';
  _mdSet('mininotebook_md_layout_mode', mdLayoutMode);
  [['split', 'btn-md-layout-split'], ['overlay', 'btn-md-layout-overlay']].forEach(([m, id]) => {
    const btn = _$(id);
    if (!btn) return;
    const active = mdLayoutMode === m;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
  syncMarkdownPanelLayout();
}

function _restoreMarkdownPanel(panel, chatMain) {
  if (mdPanelPlaceholder && mdPanelPlaceholder.parentNode) {
    mdPanelPlaceholder.parentNode.replaceChild(panel, mdPanelPlaceholder);
    mdPanelPlaceholder = null;
  } else if (chatMain && panel.parentElement === chatMain && chatMain.parentElement) {
    chatMain.parentElement.insertBefore(panel, chatMain.nextSibling);
  }
}

function syncMarkdownPanelLayout() {
  const panel = _$('markdown-panel'), chatMain = _$('chat-main-panel');
  if (!panel || !chatMain) return;
  const isHidden = getComputedStyle(panel).display === 'none' || panel.classList.contains('markdown-hidden');
  if (mdLayoutMode !== 'overlay' || isHidden) {
    panel.classList.remove('md-overlay-mode');
    _restoreMarkdownPanel(panel, chatMain);
    return;
  }
  if (panel.parentElement !== chatMain) {
    if (!mdPanelPlaceholder && panel.parentNode) {
      mdPanelPlaceholder = document.createComment('markdown-panel-original-slot');
      panel.parentNode.insertBefore(mdPanelPlaceholder, panel);
    }
    chatMain.appendChild(panel);
  }
  panel.classList.add('md-overlay-mode');
}

function saveMarkdownDocTitle(val) {
  _mdSet(_mdTitleKey(), (val || '').trim() || 'Ghi chú nghiên cứu.md');
}

function insertMd(prefix, suffix, defaultText) {
  const ta = _$('md-textarea');
  if (!ta) return;
  const s = ta.selectionStart, e = ta.selectionEnd;
  const wrap = ta.value.slice(s, e) || defaultText || '';
  ta.value = ta.value.slice(0, s) + prefix + wrap + suffix + ta.value.slice(e);
  ta.focus();
  ta.selectionStart = s + prefix.length;
  ta.selectionEnd = s + prefix.length + wrap.length;
  handleMarkdownInput();
}

function insertTableTemplate() {
  insertMd('', '', '\n| Tiêu đề 1 | Tiêu đề 2 | Tiêu đề 3 |\n|:----------|:---------:|----------:|\n| Dữ liệu A | Dữ liệu B | Dữ liệu C |\n| Dữ liệu 1 | Dữ liệu 2 | Dữ liệu 3 |\n\n');
}

function insertChatAnswerToMarkdown(question, answerText) {
  const ta = _$('md-textarea');
  if (!ta) return;
  openMarkdownPanel();
  const divider = ta.value.trim().length > 0 ? '\n\n---\n\n' : '';
  ta.value += `${divider}### ${question}\n\n${answerText.trim()}\n`;
  handleMarkdownInput();
  ta.scrollTop = ta.scrollHeight;
}

function openMarkdownPanel() {
  const panel = _$('markdown-panel');
  if (!panel) return;
  panel.classList.remove('markdown-hidden', 'hidden');
  panel.classList.add('flex');
  requestAnimationFrame(syncMarkdownPanelLayout);
}

export function toggleMarkdownPanel() {
  const panel = _$('markdown-panel');
  if (!panel) return;
  if (getComputedStyle(panel).display === 'none') {
    openMarkdownPanel();
  } else {
    panel.classList.remove('md-overlay-mode', 'flex');
    _restoreMarkdownPanel(panel, _$('chat-main-panel'));
    panel.classList.add('markdown-hidden', 'hidden');
  }
}

function copyMarkdownContent() {
  const ta = _$('md-textarea');
  if (!ta) return;
  navigator.clipboard.writeText(ta.value).then(() => {
    const ind = _$('md-save-indicator');
    if (!ind) return;
    if (!_copyResetTimer) _copySavedIndicatorHtml = ind.innerHTML;
    else clearTimeout(_copyResetTimer);
    ind.innerHTML = `<span class="text-sky-400 font-semibold">${t('✓ Đã chép Markdown')}</span>`;
    _copyResetTimer = setTimeout(() => {
      if (_copySavedIndicatorHtml !== null) ind.innerHTML = _copySavedIndicatorHtml;
      _copySavedIndicatorHtml = null;
      _copyResetTimer = null;
    }, 1800);
  });
}

function downloadMarkdownFile() {
  const ta = _$('md-textarea'), titleInput = _$('md-doc-title');
  if (!ta) return;
  let filename = (titleInput ? titleInput.value.trim() : '') || 'Ghi chú nghiên cứu.md';
  if (!filename.endsWith('.md')) filename += '.md';
  const url = URL.createObjectURL(new Blob([ta.value], { type: 'text/markdown;charset=utf-8;' }));
  const link = Object.assign(document.createElement('a'), { href: url, download: filename });
  document.body.appendChild(link); link.click(); link.remove();
  URL.revokeObjectURL(url);
}

function clearMarkdownContent() {
  if (!confirm(t('Bạn có chắc muốn xóa toàn bộ nội dung trong bản ghi chú này?'))) return;
  const ta = _$('md-textarea');
  if (ta) { ta.value = ''; handleMarkdownInput(); ta.focus(); }
}

function initMarkdownLayoutTracking() {
  const chatMain = _$('chat-main-panel');
  if (chatMain && 'ResizeObserver' in window) new ResizeObserver(syncMarkdownPanelLayout).observe(chatMain);
  window.addEventListener('resize', () => requestAnimationFrame(syncMarkdownPanelLayout));
}

Object.assign(window, {
  initMarkdownEditor, loadMarkdownForNotebook, flushPendingMarkdownSave, handleMarkdownInput, updateMarkdownStats, updateMarkdownPreview,
  setEditorViewMode, setMarkdownLayoutMode, syncMarkdownPanelLayout, saveMarkdownDocTitle,
  insertMd, insertTableTemplate, insertChatAnswerToMarkdown, openMarkdownPanel,
  toggleMarkdownPanel, toggleStudio: toggleMarkdownPanel, copyMarkdownContent,
  downloadMarkdownFile, clearMarkdownContent, initMarkdownLayoutTracking
});
