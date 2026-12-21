/**
 * notebooks.js - Multi-notebook switcher, creation, renaming, deletion, and per-notebook workspace switching
 */
import { Api } from './api.js';
import { t } from './i18n.js';
import { escapeAttr, escapeHtml } from './ui.js';

export function formatNotebookDisplayTitle(notebookId, rawTitle) {
  const id = notebookId || 'default';
  const title = rawTitle || 'Sổ tay nghiên cứu';
  return (id === 'default' && title === 'Sổ tay nghiên cứu') ? t('Sổ tay nghiên cứu') : title;
}

export function renderNotebookSelector(notebooks = []) {
  window.globalState.notebooks = notebooks;
  const curId = window.globalState.currentNotebookId || 'default';
  const active = notebooks.find(n => n.notebook_id === curId) || notebooks[0];
  const labelEl = document.getElementById('notebook-current-label');
  if (labelEl) {
    const activeId = active ? active.notebook_id : curId;
    const rawTitle = active ? active.title : 'Sổ tay nghiên cứu';
    labelEl.dataset.notebookId = activeId;
    labelEl.dataset.rawTitle = rawTitle;
    labelEl.textContent = formatNotebookDisplayTitle(activeId, rawTitle);
  }

  const menu = document.getElementById('notebook-menu-list');
  if (!menu) return;
  const unit = t('nguồn');
  menu.innerHTML = notebooks.map(nb => {
    const selected = nb.notebook_id === curId;
    const delBtn = nb.is_default
      ? ''
      : `<button type="button" data-nb-del="${escapeAttr(nb.notebook_id)}" class="icon-btn sm hover:!text-[color:var(--danger)]" title="${escapeAttr(t('Xóa sổ tay'))}">✕</button>`;
    const displayTitle = formatNotebookDisplayTitle(nb.notebook_id, nb.title);
    const paperCount = Number.isFinite(Number(nb.ingested_papers)) ? Number(nb.ingested_papers) : 0;
    return `
      <div class="cs-opt ${selected ? 'selected' : ''}">
        <button type="button" data-nb-select="${escapeAttr(nb.notebook_id)}" class="min-w-0 flex-1 pr-2 text-left cursor-pointer">
          <div data-no-i18n="true" data-notebook-id="${escapeAttr(nb.notebook_id)}" data-raw-title="${escapeAttr(nb.title)}" class="truncate text-xs font-medium">${escapeHtml(displayTitle)}</div>
          <div class="text-[10px] t-faint font-mono">${paperCount} ${unit}</div>
        </button>
        <div class="flex items-center gap-0.5 shrink-0">
          <button type="button" data-nb-rename="${escapeAttr(nb.notebook_id)}" class="icon-btn sm" title="${escapeAttr(t('Đổi tên sổ tay'))}">✎</button>
          ${delBtn}
        </div>
      </div>`;
  }).join('');

  menu.querySelectorAll('[data-nb-select]').forEach(row => {
    row.addEventListener('click', () => {
      closeNotebookMenu();
      selectNotebook(row.dataset.nbSelect);
    });
  });
  menu.querySelectorAll('[data-nb-rename]').forEach(btn => {
    btn.addEventListener('click', ev => {
      ev.stopPropagation();
      closeNotebookMenu();
      promptRenameNotebook(btn.dataset.nbRename);
    });
  });
  menu.querySelectorAll('[data-nb-del]').forEach(btn => {
    btn.addEventListener('click', ev => {
      ev.stopPropagation();
      closeNotebookMenu();
      confirmDeleteNotebook(btn.dataset.nbDel);
    });
  });
}

export function toggleNotebookMenu(ev) {
  if (ev) ev.stopPropagation();
  const wrap = document.getElementById('notebook-switcher');
  if (wrap) wrap.classList.toggle('open');
}

export function closeNotebookMenu() {
  document.getElementById('notebook-switcher')?.classList.remove('open');
}

export async function selectNotebook(notebookId) {
  const nextId = notebookId || 'default';
  if (nextId === window.globalState.currentNotebookId) return;
  if (typeof window.flushPendingMarkdownSave === 'function' && window.flushPendingMarkdownSave() === false) {
    alert(t('Không thể lưu ghi chú hiện tại (bộ nhớ trình duyệt đầy). Vui lòng sao chép ghi chú trước khi chuyển sổ tay.'));
    return;
  }
  window.globalState.currentNotebookId = nextId;
  window.globalState.papers = [];
  if (typeof window.renderSourcesList === 'function') {
    window.renderSourcesList();
  }
  try { localStorage.setItem('mininotebook_active_notebook', nextId); } catch (e) {}

  if (typeof window.clearConversation === 'function') {
    window.clearConversation({ keepStorage: true });
  }
  if (typeof window.loadChatHistoryForNotebook === 'function') {
    window.loadChatHistoryForNotebook(nextId);
  }
  if (typeof window.loadMarkdownForNotebook === 'function') {
    window.loadMarkdownForNotebook(nextId);
  }
  if (typeof window.loadStats === 'function') {
    await window.loadStats();
  }
}

export async function promptCreateNotebook() {
  closeNotebookMenu();
  const isEn = window.currentLanguage === 'en';
  const title = window.prompt(isEn ? 'New notebook name:' : 'Tên sổ tay mới:');
  if (!title || !title.trim()) return;
  try {
    const created = await Api.createNotebook(title.trim());
    await selectNotebook(created.notebook_id);
  } catch (err) {
    alert(`${t('Lỗi')}: ${err.message}`);
  }
}

export async function promptRenameNotebook(notebookId) {
  const nb = (window.globalState.notebooks || []).find(n => n.notebook_id === notebookId);
  const isEn = window.currentLanguage === 'en';
  const nextTitle = window.prompt(isEn ? 'Rename notebook:' : 'Đổi tên sổ tay:', nb?.title || '');
  if (!nextTitle || !nextTitle.trim()) return;
  try {
    await Api.renameNotebook(notebookId, nextTitle.trim());
    if (typeof window.loadStats === 'function') await window.loadStats();
  } catch (err) {
    alert(`${t('Lỗi')}: ${err.message}`);
  }
}

export async function confirmDeleteNotebook(notebookId) {
  if (notebookId === 'default') return;
  if (
    window.globalState?.currentNotebookId === notebookId &&
    typeof window.flushPendingMarkdownSave === 'function' &&
    window.flushPendingMarkdownSave() === false
  ) {
    alert(t('Không thể lưu ghi chú hiện tại (bộ nhớ trình duyệt đầy). Vui lòng sao chép ghi chú trước khi xóa sổ tay.'));
    return;
  }
  const isEn = window.currentLanguage === 'en';
  const msg = isEn
    ? `Delete notebook "${notebookId}" and all its indexed papers?`
    : `Xóa sổ tay "${notebookId}" và toàn bộ bài báo bên trong?`;
  if (!window.confirm(msg)) return;
  try {
    await Api.deleteNotebook(notebookId);
    if (window.globalState.currentNotebookId === notebookId) {
      await selectNotebook('default');
    } else if (typeof window.loadStats === 'function') {
      await window.loadStats();
    }
  } catch (err) {
    alert(`${t('Lỗi')}: ${err.message}`);
  }
}

document.addEventListener('click', closeNotebookMenu);

Object.assign(window, {
  formatNotebookDisplayTitle, renderNotebookSelector, toggleNotebookMenu, closeNotebookMenu,
  selectNotebook, promptCreateNotebook, promptRenameNotebook, confirmDeleteNotebook
});
