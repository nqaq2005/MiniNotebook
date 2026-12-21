/**
 * sources.js - Sources list rendering, ArXiv ingest, PDF upload, inspection drawer, and deletion
 */
import { Api } from './api.js';
import { t } from './i18n.js';
import { closeAddSourceModal, escapeAttr, escapeHtml, getActiveLlmConfig, openAddSourceModal, openDrawer } from './ui.js';

function _setIngestStatus(msg, text, color = '') {
  msg.className = 'mt-4 text-xs font-mono rounded-xl px-4 py-3 surface' + (color ? '' : ' t-muted');
  msg.style.color = color;
  msg.textContent = text;
}

function _formatFetchError(err) {
  if (err.message !== 'Failed to fetch') return err.message;
  return window.location.protocol === 'file:'
    ? 'Trang web đang mở qua file://. Vui lòng mở trình duyệt tại: http://localhost:8000'
    : t('Không thể kết nối đến server. Vui lòng kiểm tra terminal chạy server!');
}

export function renderSourcesList() {
  const container = document.getElementById('sources-list-container');
  if (!container) return;
  const kw = (document.getElementById('paper-filter').value || '').toLowerCase();
  const papers = window.globalState?.papers || [];
  const filtered = papers.filter(p =>
    !kw || p.title.toLowerCase().includes(kw) || p.paper_id.toLowerCase().includes(kw) || p.authors.join(' ').toLowerCase().includes(kw)
  );

  if (!filtered.length) {
    const emptyMsg = papers.length ? t('Không có nguồn nào khớp bộ lọc.') : t('Các nguồn đã lưu sẽ hiển thị ở đây.<br>Thêm bài báo để bắt đầu.');
    const addFirst = papers.length ? '' : `<button type="button" data-action="add-first-source" class="text-xs t-accent hover:underline">${t('+ Thêm nguồn đầu tiên')}</button>`;
    container.innerHTML = `<div class="p-8 text-center space-y-3"><div class="text-3xl">📄</div><div class="text-xs t-muted leading-relaxed">${emptyMsg}</div>${addFirst}</div>`;
    container.querySelector('[data-action="add-first-source"]')?.addEventListener('click', () => openAddSourceModal());
    return;
  }

  const curNb = window.globalState?.currentNotebookId || 'default';
  const chunkUnit = t('đoạn'), delLabel = t('Xóa nguồn');
  container.innerHTML = filtered.map(p => {
    const chunkCount = Number.isFinite(Number(p.chunk_count)) ? Number(p.chunk_count) : 0;
    return `
    <div data-src-inspect="${escapeAttr(p.paper_id)}" class="src-row">
      <div class="src-icon"><svg class="w-4 h-4" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M14 3H7a2 2 0 00-2 2v14a2 2 0 002 2h10a2 2 0 002-2V8l-5-5zM14 3v5h5"/></svg></div>
      <div class="min-w-0 flex-1">
        <div class="src-title-tooltip text-[13px] t-strong leading-snug line-clamp-2" data-tooltip="${escapeAttr(p.title)}" tabindex="0">${escapeHtml(p.title)}</div>
        <div class="text-[11px] t-faint font-mono mt-0.5 truncate">${escapeHtml(p.paper_id)} • ${chunkCount} ${chunkUnit}</div>
      </div>
      <button type="button" data-src-delete="${escapeAttr(p.paper_id)}" data-src-nb="${escapeAttr(curNb)}" aria-label="${escapeAttr(delLabel)}" data-tooltip="${escapeAttr(delLabel)}" class="src-del icon-btn sm shrink-0 hover:!text-[color:var(--danger)]">✕</button>
    </div>`;
  }).join('');

  container.querySelectorAll('[data-src-inspect]').forEach(row => row.addEventListener('click', () => inspectSourcePaper(row.dataset.srcInspect)));
  container.querySelectorAll('[data-src-delete]').forEach(btn => btn.addEventListener('click', ev => { ev.stopPropagation(); deletePaper(btn.dataset.srcDelete, btn.dataset.srcNb); }));
}

export function inspectSourcePaper(paperId) {
  const p = (window.globalState?.papers || []).find(x => x.paper_id === paperId);
  if (!p) {
    openDrawer(`${t('Hướng dẫn nguồn')} • ${paperId}`, `<div class="surface p-4 text-xs t-muted leading-relaxed">${t('Nguồn này không còn trong thư viện (có thể đã bị xóa).')}</div>`);
    return;
  }
  const isArxiv = /^(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?\/\d{7})$/i.test(p.paper_id);
  const encId = encodeURIComponent(p.paper_id);
  const linksHtml = isArxiv
    ? `<div class="flex gap-2 pt-1"><a href="https://arxiv.org/abs/${escapeAttr(encId)}" target="_blank" rel="noopener noreferrer" class="btn-outline !py-1.5 !text-xs">ArXiv ↗</a><a href="https://arxiv.org/html/${escapeAttr(encId)}" target="_blank" rel="noopener noreferrer" class="btn-outline !py-1.5 !text-xs">HTML ↗</a><a href="https://arxiv.org/pdf/${escapeAttr(encId)}.pdf" target="_blank" rel="noopener noreferrer" class="btn-outline !py-1.5 !text-xs">PDF ↗</a></div>` : '';
  const citationCount = Number.isFinite(Number(p.citation_count)) ? Number(p.citation_count) : 0;
  const chunkCount = Number.isFinite(Number(p.chunk_count)) ? Number(p.chunk_count) : 0;
  const sectionsHtml = (p.sections || []).map(s => `<span class="chip font-mono !text-[11px] mr-1.5 mb-1.5">${escapeHtml(s)}</span>`).join('');
  openDrawer(`${t('Hướng dẫn nguồn')} • ${p.paper_id}`, `
    <div class="space-y-3">
      <h3 class="text-base font-medium t-strong leading-snug">${escapeHtml(p.title)}</h3>
      <div class="t-muted">${escapeHtml((p.authors || []).join(', ') || t('Không rõ tác giả'))}</div>
      <div class="flex flex-wrap gap-x-3 gap-y-1 text-[11px] font-mono t-faint">
        <span>${t('Xuất bản:')} ${escapeHtml(p.published_date || '')}</span><span>•</span>
        <span>${t('Trích dẫn:')} ${citationCount}</span><span>•</span>
        <span>${t('Chunks:')} ${chunkCount}</span>
      </div>${linksHtml}
    </div>
    ${p.abstract ? `<div class="surface p-4 space-y-1.5"><div class="text-[11px] font-semibold uppercase tracking-wider t-muted">${t('Tóm tắt')}</div><p class="t-strong leading-relaxed" style="color: var(--text)">${escapeHtml(p.abstract)}</p></div>` : ''}
    <div class="space-y-2"><div class="text-[11px] font-semibold uppercase tracking-wider t-muted">${t('Cấu trúc tài liệu')} (${(p.sections || []).length} ${t('mục')})</div><div>${sectionsHtml}</div></div>`);
}

export async function ingestFromArxiv() {
  const query = document.getElementById('arxiv-query').value.trim();
  const maxPapers = parseInt(document.getElementById('arxiv-max').value || '2', 10);
  const msg = document.getElementById('ingest-msg'), btn = document.getElementById('btn-do-ingest');
  if (!query) return;
  const isEn = window.currentLanguage === 'en';
  btn.disabled = true; btn.textContent = t('Đang tải & phân tích PDF...');
  _setIngestStatus(msg, isEn ? `Searching for '${query}' on ArXiv (HTML-first) & OpenAlex...` : `Đang tìm '${query}' trên ArXiv (ưu tiên HTML) & OpenAlex...`);

  const llmCfg = typeof getActiveLlmConfig === 'function' ? getActiveLlmConfig() : {};
  try {
    const data = await Api.ingestArxivAsync(query, maxPapers, job => {
      if (job.status === 'queued' || job.status === 'running') {
        const sec = Math.round(job.elapsed_seconds || 0);
        _setIngestStatus(msg, isEn
          ? `Indexing '${query}' in background... (${sec}s)`
          : `Đang tải & lập chỉ mục '${query}' chạy nền... (${sec}s)`);
      }
    }, llmCfg);
    if (!data.papers_ingested) {
      const err0 = data.failed?.[0] ? `${data.failed[0].paper_id}: ${data.failed[0].error}` : '';
      _setIngestStatus(msg, isEn
        ? (err0 ? `Failed to ingest papers (${err0})` : 'No papers found or ArXiv/OpenAlex rate-limited this IP. Try an ArXiv ID (e.g. 2305.14314) or upload a PDF.')
        : (err0 ? `Không thể nạp bài báo (${err0})` : 'Không tìm thấy bài báo hoặc IP đang bị ArXiv/OpenAlex giới hạn. Thử nhập ArXiv ID (vd: 2305.14314) hoặc tải PDF lên.'),
        'var(--danger)');
      return;
    }
    const warn = data.failed?.length ? (isEn ? ` (${data.failed.length} failed)` : ` (${data.failed.length} bài lỗi)`) : '';
    const statusMsg = data.chunks_indexed === 0
      ? (isEn ? `✓ ${data.papers_ingested} paper(s) already in library (skipped duplicate)${warn}` : `✓ ${data.papers_ingested} bài đã có sẵn trong thư viện (bỏ qua nạp trùng)${warn}`)
      : (isEn ? `✓ Added ${data.papers_ingested} papers (${data.chunks_indexed} chunks)${warn}` : `✓ Đã thêm ${data.papers_ingested} bài (${data.chunks_indexed} phân đoạn)${warn}`);
    _setIngestStatus(msg, statusMsg, 'var(--ok)');
    await window.loadStats();
    setTimeout(closeAddSourceModal, 900);
  } catch (err) {
    _setIngestStatus(msg, `${t('Lỗi')}: ${_formatFetchError(err)}`, 'var(--danger)');
  } finally {
    btn.disabled = false; btn.textContent = t('Tải & lập chỉ mục');
  }
}

export async function uploadLocalPdf() {
  const fileInput = document.getElementById('pdf-file'), titleInput = document.getElementById('pdf-title');
  const msg = document.getElementById('ingest-msg'), btn = document.getElementById('btn-do-upload');
  if (!fileInput.files.length) return;
  const isEn = window.currentLanguage === 'en';
  const formData = new FormData();
  formData.append('file', fileInput.files[0]);
  if (titleInput.value.trim()) formData.append('title', titleInput.value.trim());
  const llmCfg = typeof getActiveLlmConfig === 'function' ? getActiveLlmConfig() : {};
  Object.entries(llmCfg).forEach(([k, v]) => {
    if (v !== null && v !== undefined) formData.append(k, String(v));
  });

  btn.disabled = true; btn.textContent = t('Đang phân tích PDF...');
  _setIngestStatus(msg, t('Đang phân tích bố cục PDF & lập chỉ mục...'));
  try {
    const data = await Api.uploadPdfAsync(formData, job => {
      if (job.status === 'queued' || job.status === 'running') {
        const sec = Math.round(job.elapsed_seconds || 0);
        _setIngestStatus(msg, isEn
          ? `Parsing PDF & indexing in background... (${sec}s)`
          : `Đang phân tích PDF & lập chỉ mục chạy nền... (${sec}s)`);
      }
    });
    const statusMsg = (data.skipped || data.chunks_indexed === 0)
      ? (isEn ? `✓ Already indexed '${data.title}' (skipped duplicate)` : `✓ Nguồn '${data.title}' đã có sẵn trong thư viện (bỏ qua nạp trùng)`)
      : (isEn ? `✓ Added '${data.title}' (${data.chunks_indexed} chunks)` : `✓ Đã thêm '${data.title}' (${data.chunks_indexed} phân đoạn)`);
    _setIngestStatus(msg, statusMsg, 'var(--ok)');
    fileInput.value = ''; titleInput.value = '';
    await window.loadStats();
    setTimeout(closeAddSourceModal, 900);
  } catch (err) {
    _setIngestStatus(msg, `${t('Lỗi')}: ${_formatFetchError(err)}`, 'var(--danger)');
  } finally {
    btn.disabled = false; btn.textContent = t('Phân tích PDF & lập chỉ mục');
  }
}

export async function deletePaper(paperId, notebookId = null) {
  const targetNb = notebookId || window.globalState?.currentNotebookId || 'default';
  const promptMsg = window.currentLanguage === 'en'
    ? `Delete source "${paperId}" and its indexed chunks?`
    : `Bạn có chắc muốn xóa nguồn "${paperId}" và toàn bộ dữ liệu đã lập chỉ mục?`;
  if (!confirm(promptMsg)) return;
  try {
    await Api.deletePaper(paperId, targetNb);
  } catch (e) {
    console.error('Lỗi khi xóa bài báo:', e);
    alert(`${t('Lỗi')}: ${_formatFetchError(e)}`);
  }
  await window.loadStats();
}

Object.assign(window, { renderSourcesList, inspectSourcePaper, ingestFromArxiv, uploadLocalPdf, deletePaper });
