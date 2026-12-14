/**
 * ui.js - Modal dialogs, drawer, tabs, custom select dropdowns, tooltips, and UI helpers
 */
import { isDark } from './theme.js';

const _el = id => document.getElementById(id);

export function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
}
export function escapeAttr(s) {
  return String(s ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
}
export function fmtMs(ms) { return ms < 1000 ? `${Math.round(ms)}ms` : `${(ms / 1000).toFixed(1)}s`; }

/* ================= PANELS / MODALS ================= */
function openAddSourceModal() {
  _el('ingest-msg')?.classList.add('hidden');
  _el('modal-add-source')?.classList.remove('hidden');
  setTimeout(() => { const q = _el('arxiv-query'); if (q && window.currentIngestTab === 'arxiv') q.focus(); }, 50);
}
function closeAddSourceModal() { _el('modal-add-source')?.classList.add('hidden'); }
let _authTokenDirty = false;
let _llmSettingsDirty = false;
function markLlmSettingsDirty() { _llmSettingsDirty = true; }
function saveApiAuthToken(val) {
  _authTokenDirty = true;
  try { localStorage.setItem('mininotebook_api_auth_token', (val || '').trim()); } catch (e) {}
}
function openSettingsModal() {
  const tokEl = _el('cfg-api-auth-token');
  if (tokEl) { try { tokEl.value = localStorage.getItem('mininotebook_api_auth_token') || ''; } catch (e) {} }
  ['cfg-model', 'cfg-base-url', 'cfg-api-key'].forEach(id => {
    const el = _el(id);
    if (el && !el._dirtyBound) {
      el._dirtyBound = true;
      el.addEventListener('input', () => { _llmSettingsDirty = true; });
    }
  });
  _el('modal-settings')?.classList.remove('hidden');
  onProviderChange(true); // Preserve configured model name (Bug 1)
  renderSettingsControls();
}
function closeSettingsModal() {
  _el('modal-settings')?.classList.add('hidden');
  if (window._configInitialized || _llmSettingsDirty) {
    saveLlmSettingsToStorage();
    _llmSettingsDirty = false;
  }
  updateLlmStatusBadge();
  if (_authTokenDirty) {
    _authTokenDirty = false;
    if (typeof loadStats === 'function') loadStats();
  }
}
function toggleSettingsModal() {
  const m = _el('modal-settings');
  if (m) m.classList.contains('hidden') ? openSettingsModal() : closeSettingsModal();
}
function closeSourceDrawer() { _el('source-drawer')?.classList.add('hidden'); }
function openDrawer(badge, html) {
  if (_el('drawer-badge')) _el('drawer-badge').textContent = badge;
  if (_el('drawer-body')) _el('drawer-body').innerHTML = html;
  _el('source-drawer')?.classList.remove('hidden');
}

function saveNotebookTitle(v) {
  const title = (v || '').trim() || 'Sổ tay nghiên cứu';
  try { localStorage.setItem('mininotebook_title', title); } catch (e) {}
  if (_el('overview-title')) _el('overview-title').textContent = title;
  document.title = 'MiniNotebook';
}

function toggleSourcesSidebar() {
  const sidebar = _el('sources-sidebar');
  if (!sidebar) return;
  const hidden = sidebar.classList.toggle('hidden');
  _el('btn-open-sources')?.classList.toggle('hidden', !hidden);
}

/* ================= INGEST TABS ================= */
function styleIngestTabs(tab) {
  _el('btn-ingest-arxiv')?.classList.toggle('active', tab === 'arxiv');
  _el('btn-ingest-pdf')?.classList.toggle('active', tab === 'pdf');
}
function switchIngestTab(tab) {
  window.currentIngestTab = tab;
  _el('panel-ingest-arxiv')?.classList.toggle('hidden', tab !== 'arxiv');
  _el('panel-ingest-pdf')?.classList.toggle('hidden', tab !== 'pdf');
  styleIngestTabs(tab);
}

/* ================= KEYBOARD SHORTCUTS ================= */
window.addEventListener('keydown', (e) => {
  const mod = e.ctrlKey || e.metaKey;
  const key = (e.key || '').toLowerCase();
  if (mod && !e.shiftKey && !e.altKey && key === 'm') {
    e.preventDefault();
    if (typeof toggleMarkdownPanel === 'function') toggleMarkdownPanel();
  } else if (mod && e.shiftKey && !e.altKey && key === 's') {
    e.preventDefault();
    toggleSourcesSidebar();
  } else if (mod && !e.shiftKey && !e.altKey && key === 'i') {
    e.preventDefault();
    toggleSettingsModal();
  } else if (e.key === 'Escape' || e.key === 'Esc') {
    if (document.querySelector('.cs.open')) {
      document.querySelectorAll('.cs.open').forEach(x => x.classList.remove('open'));
      return;
    }
    closeAddSourceModal(); closeSettingsModal(); closeSourceDrawer();
  }
});

/* ================= SETTINGS CONTROLS ================= */
const _PROVIDER_DEFAULTS = {
  gemini: ['Google Gemini Native API', 'gemini-2.5-flash'],
  openai: ['https://api.openai.com/v1', 'gpt-4o-mini'],
  deepseek: ['https://api.deepseek.com/v1', 'deepseek-chat'],
  groq: ['https://api.groq.com/openai/v1', 'llama-3.3-70b-versatile'],
  openrouter: ['https://openrouter.ai/api/v1', 'deepseek/deepseek-r1'],
  ollama: ['http://localhost:11434/v1', 'qwen2.5:7b']
};

function saveLlmSettingsToStorage() {
  try {
    const prov = _el('cfg-provider')?.value;
    const model = _el('cfg-model')?.value;
    const baseUrlEl = _el('cfg-base-url');
    const lrMode = _el('cfg-lightrag-mode')?.value;
    const reason = _el('cfg-reasoning')?.value;
    if (prov) localStorage.setItem('mininotebook_llm_provider', prov);
    if (model !== undefined) localStorage.setItem('mininotebook_llm_model', model.trim());
    if (baseUrlEl && !baseUrlEl.disabled) localStorage.setItem('mininotebook_llm_base_url', baseUrlEl.value.trim());
    else if (prov && prov !== 'custom' && prov !== 'ollama') localStorage.setItem('mininotebook_llm_base_url', '');
    if (lrMode) localStorage.setItem('mininotebook_lightrag_mode', lrMode);
    if (reason) localStorage.setItem('mininotebook_reasoning', reason);
  } catch (e) {}
}

function getActiveLlmConfig() {
  const provider = _el('cfg-provider')?.value || 'gemini';
  const model = (_el('cfg-model')?.value || '').trim();
  const baseUrlEl = _el('cfg-base-url');
  const allowCustomUrl = provider === 'custom' || provider === 'ollama';
  const rawUrl = allowCustomUrl && baseUrlEl ? baseUrlEl.value.trim() : '';
  const serverCfg = window.globalState?.serverConfig || {};
  // Send "" for standard cloud providers so backend won't inherit stale .env LLM_BASE_URL;
  // for ollama with blank input, pass null if server is already configured as ollama (e.g. Docker http://ollama:11434/v1)
  let baseUrl = rawUrl;
  if (!allowCustomUrl) {
    baseUrl = '';
  } else if (provider === 'ollama' && !rawUrl && serverCfg.llm_provider === 'ollama' && serverCfg.llm_base_url) {
    baseUrl = null;
  }
  const reasoning = _el('cfg-reasoning')?.value || 'off';
  const apiKey = (_el('cfg-api-key')?.value || '').trim();
  return {
    llm_provider: provider,
    llm_model: model || null,
    llm_base_url: baseUrl,
    reasoning_effort: reasoning,
    api_key: apiKey || null
  };
}

const _PROVIDER_LABELS = {
  gemini: 'Gemini',
  openai: 'OpenAI',
  deepseek: 'DeepSeek',
  groq: 'Groq',
  openrouter: 'OpenRouter',
  ollama: 'Ollama',
  together: 'Together',
  mistral: 'Mistral',
  custom: 'Custom API'
};

function updateLlmStatusBadge() {
  const badge = _el('llm-status-badge'), dot = _el('llm-dot');
  if (!badge || !dot) return;
  const serverCfg = window.globalState?.serverConfig || {};
  const hasInputs = Boolean(_el('cfg-provider'));
  const activeCfg = hasInputs ? getActiveLlmConfig() : {};
  const prov = hasInputs ? activeCfg.llm_provider : (serverCfg.llm_provider || 'gemini');
  const model = (hasInputs ? (activeCfg.llm_model || '') : (serverCfg.llm_model || '')).trim();
  const baseUrl = hasInputs
    ? (activeCfg.llm_base_url === null ? (serverCfg.llm_base_url || '') : (activeCfg.llm_base_url || ''))
    : (serverCfg.llm_base_url || '').trim();
  const apiKey = (hasInputs ? (activeCfg.api_key || '') : '').trim();
  const clientConfigured = Boolean(
    prov === 'ollama' ||
    (prov === 'custom' && baseUrl) ||
    apiKey ||
    (serverCfg.llm_configured && prov === (serverCfg.llm_provider || 'gemini') && prov !== 'custom') ||
    (serverCfg.llm_configured && prov === 'custom' && serverCfg.llm_provider === 'custom' && baseUrl)
  );
  const provLabel = _PROVIDER_LABELS[prov] || prov;
  const chip = badge.closest('button, .chip');
  if (clientConfigured) {
    dot.style.background = 'var(--ok)';
    dot.style.boxShadow = '0 0 8px var(--ok)';
    const modelShort = (model || (prov === serverCfg.llm_provider ? serverCfg.llm_model : '') || '').replace(/^hf\.co\/unsloth\//i, '').replace(/^hf\.co\//i, '');
    badge.textContent = modelShort ? `${provLabel} • ${modelShort}` : provLabel;
    if (chip) chip.setAttribute('data-tooltip', `${provLabel}${model ? ` (${model})` : ''}${baseUrl ? ` • ${baseUrl}` : ''}`);
  } else {
    dot.style.background = 'var(--warn)';
    dot.style.boxShadow = 'none';
    badge.textContent = 'Extractive Mode';
    if (chip) chip.setAttribute('data-tooltip', 'Extractive Mode (chưa cấu hình LLM)');
  }
}

function onProviderChange(preserveModel = false) {
  const provEl = _el('cfg-provider');
  if (!provEl) return;
  if (!preserveModel) _llmSettingsDirty = true;
  const provider = provEl.value, allowCustomUrl = provider === 'custom' || provider === 'ollama', isEn = window.currentLanguage === 'en';
  const baseUrlInput = _el('cfg-base-url'), modelInput = _el('cfg-model');
  const [defUrl, defModel] = _PROVIDER_DEFAULTS[provider] || ['Official API', ''];
  if (baseUrlInput) {
    baseUrlInput.disabled = !allowCustomUrl;
    if (!allowCustomUrl && !preserveModel) baseUrlInput.value = ''; // Prevent stale custom URL leak (Bug 1)
    if (provider === 'custom') {
      baseUrlInput.placeholder = isEn ? 'e.g. https://...trycloudflare.com/v1 or http://localhost:8000/v1' : 'VD: https://...trycloudflare.com/v1 hoặc http://localhost:8000/v1';
    } else if (provider === 'ollama') {
      baseUrlInput.placeholder = isEn ? 'Default (http://localhost:11434/v1) — Docker: http://ollama:11434/v1' : 'Mặc định (http://localhost:11434/v1) — Docker: http://ollama:11434/v1';
    } else {
      baseUrlInput.placeholder = `${isEn ? 'Default' : 'Mặc định'} (${defUrl})`;
    }
  }
  if (!preserveModel && provider !== 'custom' && defModel && modelInput) modelInput.value = defModel;
  if (!preserveModel) saveLlmSettingsToStorage();
  updateLlmStatusBadge();
}

function _setCfg(id, v) { _llmSettingsDirty = true; const el = _el(id); if (el) el.value = v; saveLlmSettingsToStorage(); renderSettingsControls(); }
const setLightragMode = v => _setCfg('cfg-lightrag-mode', v);
const setReasoning = v => _setCfg('cfg-reasoning', v);

function renderSettingsControls() {
  if (typeof syncCustomSelects === 'function') syncCustomSelects();
  const cur = {
    lightragMode: _el('cfg-lightrag-mode')?.value || 'hybrid',
    reason: _el('cfg-reasoning')?.value || 'off',
    langopt: _el('cfg-language')?.value || window.currentLanguage || 'vi',
    themeopt: isDark() ? 'dark' : 'light'
  };
  [['[data-lightrag-mode]', 'lightragMode'], ['[data-reason]', 'reason'],
   ['[data-langopt]', 'langopt'], ['[data-themeopt]', 'themeopt']].forEach(([sel, key]) => {
    document.querySelectorAll(sel).forEach(el => el.classList.toggle('active', el.dataset[key] === cur[key]));
  });
}

function toggleApiKey() { const i = _el('cfg-api-key'); if (i) i.type = i.type === 'password' ? 'text' : 'password'; }
function pickPreset(btn) {
  document.querySelectorAll('.topic-chip').forEach(b => b.classList.toggle('active', b === btn));
  const q = _el('arxiv-query'); if (q && btn) { q.value = btn.dataset.q; q.focus(); }
}
function stepPapers(d) {
  const i = _el('arxiv-max');
  if (i) i.value = Math.max(1, Math.min(8, (parseInt(i.value || '2', 10) || 2) + d));
}
function updateFileName() {
  const f = _el('pdf-file')?.files?.[0], tag = _el('pdf-file-name');
  if (!tag) return;
  if (f) { tag.textContent = '📄 ' + f.name; tag.classList.remove('hidden'); }
  else tag.classList.add('hidden');
}

function initDropZone() {
  const zone = _el('drop-zone');
  if (!zone) return;
  ['dragenter', 'dragover'].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.add('dragover'); }));
  ['dragleave', 'drop'].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.remove('dragover'); }));
  zone.addEventListener('drop', e => {
    const f = e.dataTransfer.files?.[0];
    if (!f || !f.name.toLowerCase().endsWith('.pdf')) return;
    const dt = new DataTransfer(); dt.items.add(f);
    const fi = _el('pdf-file'); if (fi) { fi.files = dt.files; updateFileName(); }
  });
}

/* ================= CUSTOM SELECT ================= */
function initCustomSelects() {
  document.querySelectorAll('select.field-lg').forEach(sel => {
    if (sel._cs) return;
    const wrap = Object.assign(document.createElement('div'), { className: 'cs' });
    sel.parentNode.insertBefore(wrap, sel); wrap.appendChild(sel); sel.style.display = 'none';
    const btn = Object.assign(document.createElement('button'), {
      type: 'button', className: 'cs-btn',
      innerHTML: '<span class="cs-label truncate"></span><svg class="cs-chev" viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M5.23 7.21a.75.75 0 011.06.02L10 11.168l3.71-3.938a.75.75 0 111.08 1.04l-4.25 4.5a.75.75 0 01-1.08 0l-4.25-4.5a.75.75 0 01.02-1.06z" clip-rule="evenodd"/></svg>'
    });
    const menu = Object.assign(document.createElement('div'), { className: 'cs-menu' });
    wrap.append(btn, menu);
    Array.from(sel.options).forEach(o => {
      const b = Object.assign(document.createElement('button'), { type: 'button', className: 'cs-opt', textContent: o.textContent });
      b.dataset.value = o.value;
      b.onclick = () => { sel.value = o.value; wrap.classList.remove('open'); sel.dispatchEvent(new Event('change')); syncCustomSelects(); };
      menu.appendChild(b);
    });
    btn.onclick = (e) => {
      e.stopPropagation();
      document.querySelectorAll('.cs.open').forEach(x => { if (x !== wrap) x.classList.remove('open'); });
      wrap.classList.toggle('open');
    };
    sel._cs = wrap;
  });
  syncCustomSelects();
}

function syncCustomSelects() {
  document.querySelectorAll('select.field-lg').forEach(sel => {
    const wrap = sel._cs; if (!wrap) return;
    const cur = sel.options[sel.selectedIndex], label = wrap.querySelector('.cs-label');
    if (label) label.textContent = cur ? cur.textContent : '';
    wrap.querySelectorAll('.cs-opt').forEach(o => o.classList.toggle('selected', o.dataset.value === sel.value));
  });
}
document.addEventListener('click', () => document.querySelectorAll('.cs.open').forEach(x => x.classList.remove('open')));

/* ================= TOOLTIPS ================= */
function initSourceTooltips() {
  let tooltip = document.querySelector('.app-tooltip');
  if (!tooltip) {
    tooltip = Object.assign(document.createElement('div'), { className: 'app-tooltip' });
    tooltip.setAttribute('role', 'tooltip');
    document.body.appendChild(tooltip);
  }
  let activeTarget = null, showTimer = null;

  const collectTitles = root => {
    const nodes = [...(root instanceof Element && root.matches('[title]') ? [root] : []), ...(root?.querySelectorAll?.('[title]') || [])];
    nodes.forEach(el => {
      const title = el.getAttribute('title');
      if (title) { el.setAttribute('data-tooltip', title); el.removeAttribute('title'); } // Always overwrite (Bug 34)
    });
  };
  collectTitles(document);
  new MutationObserver(recs => recs.forEach(r => {
    r.addedNodes.forEach(n => { if (n.nodeType === 1) collectTitles(n); });
    if (r.type === 'attributes' && r.target instanceof Element) collectTitles(r.target);
  })).observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ['title'] });

  const positionTooltip = ev => {
    if (!activeTarget) return;
    const rect = activeTarget.getBoundingClientRect();
    const x = ev && Number.isFinite(ev.clientX) ? ev.clientX : rect.left + rect.width / 2;
    const y = ev && Number.isFinite(ev.clientY) ? ev.clientY : rect.top;
    tooltip.style.left = tooltip.style.top = '0px';
    const tr = tooltip.getBoundingClientRect(), m = 10;
    let left = x + 12; if (left + tr.width > innerWidth - m) left = x - tr.width - 12;
    let top = y - tr.height - 12; if (top < m) top = y + 18;
    tooltip.style.left = `${Math.max(m, Math.min(left, innerWidth - tr.width - m))}px`;
    tooltip.style.top = `${Math.max(m, Math.min(top, innerHeight - tr.height - m))}px`;
  };
  const hideTooltip = () => { clearTimeout(showTimer); showTimer = activeTarget = null; tooltip.classList.remove('is-visible'); };
  const scheduleTooltip = (target, ev) => {
    const label = target?.getAttribute('data-tooltip'); if (!label) return;
    clearTimeout(showTimer); activeTarget = target; tooltip.textContent = label;
    showTimer = setTimeout(() => { if (activeTarget?.isConnected) { tooltip.classList.add('is-visible'); positionTooltip(ev); } }, 550);
  };
  const hit = e => (e.target instanceof Element ? e.target.closest('[data-tooltip]') : null);
  document.addEventListener('pointerover', e => { const t = hit(e); if (t && t !== activeTarget) scheduleTooltip(t, e); });
  document.addEventListener('pointermove', e => { if (activeTarget && tooltip.classList.contains('is-visible')) positionTooltip(e); });
  document.addEventListener('pointerout', e => { const t = hit(e); if (t && t === activeTarget && !(e.relatedTarget && t.contains(e.relatedTarget))) hideTooltip(); });
  document.addEventListener('focusin', e => { const t = hit(e); if (t) scheduleTooltip(t, null); });
  document.addEventListener('focusout', e => { if (hit(e) === activeTarget) hideTooltip(); });
  window.addEventListener('scroll', hideTooltip, true);
  window.addEventListener('blur', hideTooltip);
}

export {
  openAddSourceModal, closeAddSourceModal, openSettingsModal, closeSettingsModal,
  toggleSettingsModal, closeSourceDrawer, openDrawer, saveNotebookTitle,
  toggleSourcesSidebar, styleIngestTabs, switchIngestTab, onProviderChange,
  renderSettingsControls, saveLlmSettingsToStorage, getActiveLlmConfig, markLlmSettingsDirty,
  updateLlmStatusBadge, setLightragMode, setReasoning, toggleApiKey,
  saveApiAuthToken, pickPreset, stepPapers, updateFileName, initDropZone,
  initCustomSelects, syncCustomSelects, initSourceTooltips
};

Object.assign(window, {
  escapeHtml, escapeAttr, fmtMs, openAddSourceModal, closeAddSourceModal, openSettingsModal,
  closeSettingsModal, toggleSettingsModal, closeSourceDrawer, openDrawer, saveNotebookTitle,
  toggleSourcesSidebar, styleIngestTabs, switchIngestTab, onProviderChange, renderSettingsControls,
  saveLlmSettingsToStorage, getActiveLlmConfig, markLlmSettingsDirty, updateLlmStatusBadge,
  setLightragMode, setReasoning, toggleApiKey, saveApiAuthToken, pickPreset, stepPapers,
  updateFileName, initDropZone, initCustomSelects, syncCustomSelects, initSourceTooltips
});
