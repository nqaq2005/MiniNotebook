/**
 * main.js - ES Module entrypoint, bootstrap, metrics loading, notebook hydration, and initialization
 */
import './state.js';
import { Api } from './api.js';
import { initI18nObserver, setLanguage, t } from './i18n.js';
import { applyTheme } from './theme.js';
import './markdown-fallback.js';
import {
  initCustomSelects,
  initDropZone,
  initSourceTooltips,
  onProviderChange,
  openSettingsModal,
  renderSettingsControls,
  saveNotebookTitle,
  switchIngestTab,
  updateLlmStatusBadge
} from './ui.js';
import { formatNotebookDisplayTitle, renderNotebookSelector } from './notebooks.js';
import { renderSourcesList } from './sources.js';
import { clearConversation, loadChatHistoryForNotebook } from './chat.js';
import { initMarkdownEditor, loadMarkdownForNotebook } from './markdown-editor.js';

let _statsRequestGen = 0;

export async function loadStats() {
  if (window.location.protocol === 'file:') {
    alert('⚠️ Chú ý: Bạn đang mở trang web trực tiếp từ ổ đĩa (địa chỉ file://).\nTrình duyệt sẽ chặn kết nối tới server và không thể tải bài báo hay ingest được.\n\n👉 Vui lòng mở trình duyệt và gõ địa chỉ: http://localhost:8000');
    return;
  }
  const reqGen = ++_statsRequestGen;
  const requestedNotebookId = window.globalState.currentNotebookId || 'default';
  let data;
  try {
    data = await Api.getStats();
  } catch (err) {
    if (reqGen !== _statsRequestGen || window.globalState.currentNotebookId !== requestedNotebookId) return;
    console.error('Không thể kết nối đến server /api/stats:', err);
    if (err && err.status === 404 && window.globalState.currentNotebookId !== 'default') {
      window.globalState.currentNotebookId = 'default';
      window.globalState.papers = [];
      try { localStorage.setItem('mininotebook_active_notebook', 'default'); } catch (e) {}
      clearConversation({ keepStorage: true });
      renderSourcesList();
      loadMarkdownForNotebook('default');
      loadChatHistoryForNotebook('default');
      return await loadStats();
    }
    if (err && err.status === 401 && typeof openSettingsModal === 'function') {
      openSettingsModal();
    }
    return;
  }
  if (reqGen !== _statsRequestGen || window.globalState.currentNotebookId !== requestedNotebookId) return;
  window.globalState.papers = data.papers || [];
  if (Array.isArray(data.notebooks)) {
    renderNotebookSelector(data.notebooks);
  }
  if (data.notebook?.title) {
    const ovTitle = document.getElementById('overview-title');
    if (ovTitle) {
      const activeNbId = data.notebook.notebook_id || requestedNotebookId;
      ovTitle.dataset.notebookId = activeNbId;
      ovTitle.dataset.rawTitle = data.notebook.title;
      ovTitle.textContent = formatNotebookDisplayTitle(activeNbId, data.notebook.title);
    }
  }

  const n = data.metrics.ingested_papers;
  const statPapers = document.getElementById('stat-papers');
  const statPapersBottom = document.getElementById('stat-papers-bottom');
  const inputSourceBadge = document.getElementById('input-source-badge');
  const overviewSub = document.getElementById('overview-sub');
  const statChunks = document.getElementById('stat-chunks');

  const sourceLabel = t('nguồn');
  const chunkLabel = t('phân đoạn');

  if (statPapers) statPapers.textContent = n;
  if (statPapersBottom) statPapersBottom.textContent = n;
  if (inputSourceBadge) inputSourceBadge.textContent = `${n} ${sourceLabel}`;
  if (overviewSub) overviewSub.textContent = `${n} ${sourceLabel} • ${data.metrics.indexed_chunks} ${chunkLabel}`;
  if (statChunks) statChunks.textContent = data.metrics.indexed_chunks;

  window.globalState.ragEngine = 'lightrag';
  window.globalState.serverConfig = data.config || {};

  // Only hydrate settings inputs on initial page load so ingest/upload/delete do not overwrite user edits (Bug 28)
  if (!window._configInitialized) {
    window._configInitialized = true;
    const cfgProvider = document.getElementById('cfg-provider');
    const cfgModel = document.getElementById('cfg-model');
    const cfgBaseUrl = document.getElementById('cfg-base-url');
    const cfgReasoning = document.getElementById('cfg-reasoning');
    const cfgLightragMode = document.getElementById('cfg-lightrag-mode');

    const lsGet = k => { try { return localStorage.getItem(k); } catch (e) { return null; } };
    const savedProv = lsGet('mininotebook_llm_provider');
    const savedModel = lsGet('mininotebook_llm_model');
    const savedBaseUrl = lsGet('mininotebook_llm_base_url');
    const savedReason = lsGet('mininotebook_reasoning');
    const savedMode = lsGet('mininotebook_lightrag_mode');

    if (cfgProvider) cfgProvider.value = savedProv || data.config.llm_provider || 'gemini';
    if (cfgModel) cfgModel.value = savedModel || data.config.llm_model || 'gemini-2.5-flash';
    if (cfgBaseUrl) cfgBaseUrl.value = savedBaseUrl !== null ? savedBaseUrl : (data.config.llm_base_url || '');
    if (cfgReasoning) cfgReasoning.value = savedReason || data.config.llm_reasoning_effort || 'off';
    if (cfgLightragMode) cfgLightragMode.value = savedMode || data.config.lightrag_query_mode || 'hybrid';

    setLanguage(lsGet('mininotebook_lang') || lsGet('scholar_lang') || data.config.llm_language || 'vi');
    onProviderChange(true);
  }

  renderSettingsControls();
  updateLlmStatusBadge();

  const sugBox = document.getElementById('suggestions-box');
  if (sugBox) {
    sugBox.innerHTML = '';
    (data.suggestions || []).forEach(s => {
      const btn = document.createElement('button');
      btn.className = 'text-xs px-4 py-2.5 rounded-2xl text-left transition max-w-full';
      btn.style.cssText = 'background: var(--surface); color: var(--text); border: 1px solid var(--border);';
      btn.onmouseenter = () => { btn.style.background = 'var(--surface-hover)'; };
      btn.onmouseleave = () => { btn.style.background = 'var(--surface)'; };
      btn.textContent = s.label;
      btn.onclick = () => {
        const input = document.getElementById('question-input');
        if (input) {
          input.value = s.question;
          input.focus();
        }
      };
      sugBox.appendChild(btn);
    });
  }

  renderSourcesList();
}

window.loadStats = loadStats;

if (typeof document !== 'undefined') {
  document.addEventListener('DOMContentLoaded', () => {
    const savedTitle = (function () {
      try { return localStorage.getItem('mininotebook_title') || localStorage.getItem('scholar_title'); } catch (e) { return null; }
    })();
    saveNotebookTitle(savedTitle || 'Sổ tay nghiên cứu');
    document.title = 'MiniNotebook';
    applyTheme(document.documentElement.getAttribute('data-theme') || 'dark');
    switchIngestTab('arxiv');
    initDropZone();
    initCustomSelects();
    setLanguage(window.currentLanguage);
    initMarkdownEditor();
    loadChatHistoryForNotebook(window.globalState.currentNotebookId || 'default');
    initI18nObserver();
    initSourceTooltips();
    loadStats();
  });
}
