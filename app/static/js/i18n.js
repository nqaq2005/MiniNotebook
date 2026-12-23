/**
 * i18n.js - Multi-language translation engine and single-source dictionary
 */
const UI_TRANSLATIONS = {
  'Đang kiểm tra...': 'Checking...',
  'Cài đặt': 'Settings',
  'Cài đặt (Ctrl+I)': 'Settings (Ctrl+I)',
  'Truy xuất, mô hình ngôn ngữ và giao diện.': 'Retrieval, language models, and appearance.',
  'Nguồn': 'Sources',
  'Thêm nguồn': 'Add source',
  'Lọc nguồn...': 'Filter sources...',
  'chunks': 'chunks',
  'nodes': 'nodes',
  'links': 'links',
  'Trò chuyện': 'Chat',
  'Ghi chú Markdown': 'Markdown notes',
  'Sổ tay nghiên cứu': 'Research notebook',
  '0 nguồn': '0 sources',
  'Đặt câu hỏi, so sánh và tổng hợp các bài báo trong thư viện. Mỗi câu trả lời đều có trích dẫn đến đúng mục và trang của nguồn.': 'Ask questions, compare, and synthesize papers in your library. Every answer includes citations to the relevant source section and page.',
  'Bắt đầu nhập...': 'Start typing...',
  'MiniNotebook có thể mắc lỗi. Hãy đối chiếu với nguồn trích dẫn.': 'MiniNotebook can make mistakes. Please verify answers against the cited sources.',
  'Chi tiết': 'Details',
  'Đã lưu': 'Saved',
  'Đang lưu...': 'Saving...',
  'Chưa lưu (bộ nhớ đầy)': 'Unsaved (storage full)',
  '0 từ': '0 words',
  '0 ký tự': '0 characters',
  '1 dòng': '1 line',
  'từ': 'words',
  'ký tự': 'characters',
  'dòng': 'lines',
  'nguồn': 'sources',
  'phân đoạn': 'chunks',
  'đoạn': 'chunks',
  'mục': 'sections',
  '✓ Đã chép Markdown': '✓ Markdown copied',
  'Đã chép Markdown': 'Markdown copied',
  'Nội dung xem trước sẽ hiển thị ở đây...': 'Your preview will appear here...',
  'Nạp bài báo vào sổ tay để hỏi đáp và trích dẫn.': 'Add papers to your notebook for Q&A and citations.',
  'Tìm trên ArXiv': 'Search ArXiv',
  'Tải PDF lên': 'Upload PDF',
  'Chủ đề gợi ý': 'Suggested topics',
  'Từ khóa hoặc ArXiv ID': 'Keyword or ArXiv ID',
  'Số bài báo cần tải': 'Number of papers to fetch',
  'Tối đa 8 bài mỗi lần': 'Up to 8 papers per request',
  'Tải & lập chỉ mục': 'Fetch & index',
  'Kéo thả file PDF vào đây': 'Drag and drop a PDF here',
  'hoặc': 'or',
  'chọn từ máy tính': 'browse files',
  'Tiêu đề tùy chỉnh': 'Custom title',
  '(không bắt buộc)': '(optional)',
  'Phân tích PDF & lập chỉ mục': 'Parse PDF & index',
  'Truy xuất': 'Retrieval',
  'Khuyên dùng': 'Recommended',

  'Kết hợp thực thể cục bộ & tổng quan đồ thị tri thức': 'Combines local entities & global knowledge graph context',
  'Đồ thị tri thức kết hợp truy xuất vector trực tiếp': 'Knowledge graph combined with direct vector retrieval',
  'Tập trung vào thực thể và ngữ cảnh chi tiết': 'Focuses on specific entities and fine-grained context',
  'Tổng hợp quan hệ cấp cao trên toàn bộ kho tài liệu': 'Synthesizes high-level relationships across all documents',
  'Truy xuất đoạn văn bản cơ bản không qua đồ thị': 'Basic text chunk retrieval without graph traversal',
  'Nguồn này không còn trong thư viện (có thể đã bị xóa).': 'This source is no longer in the library (it may have been deleted).',
  'Mô hình ngôn ngữ': 'Language model',
  'Nhà cung cấp': 'Provider',
  'Tên model': 'Model name',
  '(chỉ khi chọn Custom)': '(only for Custom)',
  '(ghi đè khóa trong .env)': '(overrides the key in .env)',
  'Suy luận': 'Reasoning',
  'Tắt': 'Off',
  'Thấp': 'Low',
  'Vừa': 'Medium',
  'Cao': 'High',
  'Giao diện': 'Appearance',
  'Chủ đề màu': 'Color theme',
  'Sáng': 'Light',
  'Tối': 'Dark',
  'Cài đặt áp dụng cho các câu hỏi tiếp theo.': 'Settings apply to subsequent questions.',
  'Xong': 'Done',
  'Thu gọn': 'Collapse',
  'Thu gọn (Ctrl+Shift+S)': 'Collapse (Ctrl+Shift+S)',
  'Mở thanh nguồn': 'Open sources panel',
  'Mở thanh nguồn (Ctrl+Shift+S)': 'Open sources panel (Ctrl+Shift+S)',
  'Xóa cuộc trò chuyện': 'Clear conversation',
  'Ẩn/hiện Soạn thảo Markdown': 'Toggle Markdown editor',
  'Ẩn/hiện Soạn thảo Markdown (Ctrl+M)': 'Toggle Markdown editor (Ctrl+M)',
  'Chuyển Dark / Light': 'Toggle dark / light mode',
  'Vị trí hiển thị ghi chú': 'Note display mode',
  'Chia đôi với khung chat': 'Split with chat',
  'Phủ toàn bộ khung chat': 'Cover the chat area',
  'Chế độ soạn thảo': 'Editor mode',
  'Chỉ soạn thảo': 'Editor only',
  'Chia đôi màn hình': 'Split view',
  'Xem trước tài liệu': 'Preview document',
  'Sao chép toàn bộ Markdown': 'Copy all Markdown',
  'Tải về file .md': 'Download .md file',
  'Đóng ghi chú': 'Close notes',
  'Đóng ghi chú (Ctrl+M)': 'Close notes (Ctrl+M)',
  'Đóng (Esc)': 'Close (Esc)',
  'Giảm': 'Decrease',
  'Tăng': 'Increase',
  'Bấm để đổi tên tài liệu': 'Click to rename document',
  'Ngôn ngữ trả lời': 'Response language',
  'Hiện/ẩn khóa': 'Show/hide key',
  'Xóa nguồn': 'Remove source',
  'Chèn vào Markdown': 'Insert into Markdown',
  'Sao chép': 'Copy',
  'Tự nhận diện từ PDF nếu để trống': 'Auto-detect from PDF if left blank',
  'Để trống để dùng khóa trong .env': 'Leave blank to use the key in .env',
  "# Bắt đầu ghi chú tại đây...\n\nBạn có thể tự do gõ Markdown hoặc bấm 'Chèn vào Markdown' từ bất kỳ câu trả lời nào của AI bên cạnh.": "# Start writing your note here...\n\nYou can write Markdown freely or click 'Insert into Markdown' from any AI answer beside it.",
  'VD: GraphRAG, 3D Gaussian Splatting, 2305.14314': 'e.g. GraphRAG, 3D Gaussian Splatting, 2305.14314',
  'VD: http://localhost:11434/v1': 'e.g. http://localhost:11434/v1',
  'Không có nguồn nào khớp bộ lọc.': 'No sources match your filter.',
  'Các nguồn đã lưu sẽ hiển thị ở đây.<br>Thêm bài báo để bắt đầu.': 'Saved sources will appear here.<br>Add papers to get started.',
  '+ Thêm nguồn đầu tiên': '+ Add first source',
  'Hướng dẫn nguồn': 'Source guide',
  'Tóm tắt': 'Abstract',
  'Cấu trúc tài liệu': 'Document structure',
  'Xuất bản:': 'Published:',
  'Trích dẫn:': 'Citations:',
  'Chunks:': 'Chunks:',
  'Không rõ tác giả': 'Unknown author',
  'Chào mừng bạn đến với khu vực': 'Welcome to the',
  'Đang tải & phân tích PDF...': 'Loading & analyzing PDF...',
  'Đang phân tích PDF...': 'Analyzing PDF...',
  'Đang phân tích bố cục PDF & lập chỉ mục...': 'Parsing PDF layout & indexing...',
  'Không thể kết nối đến server. Vui lòng kiểm tra terminal chạy server!': 'Cannot connect to the server. Please check the server terminal!',
  'Dừng': 'Stop',
  'Gửi': 'Send',
  'Đang tìm trong nguồn…': 'Searching sources…',
  'Đang tìm trong nguồn...': 'Searching sources...',
  'Đang truy xuất nguồn (LightRAG + Reranker)…': 'Searching sources (LightRAG + Reranker)…',
  'Đang suy luận…': 'Reasoning…',
  'Đang suy luận...': 'Reasoning...',
  'Quá trình suy luận': 'Reasoning process',
  'Đang tạo câu trả lời…': 'Generating answer…',
  'Đang chờ token đầu tiên…': 'Waiting for the first token…',
  '✓ Đã chèn': '✓ Inserted',
  '✓ Đã chép': '✓ Copied',
  '✓ Trích dẫn đã xác minh': '✓ Verified citation',
  'Trích dẫn đã xác minh': 'Verified citation',
  'Đoạn trích nguồn': 'Source excerpt',
  'Lỗi': 'Error',
  'Đã dừng': 'Stopped',
  'đã dừng sau': 'stopped after',
  'Chưa có câu trả lời.': 'No answer yet.',
  'Mô hình đang suy luận — câu trả lời sẽ hiện ở đây…': 'The model is reasoning — the answer will appear here…',
  'Bạn có chắc muốn xóa toàn bộ nội dung trong bản ghi chú này?': 'Are you sure you want to clear all content in this note?',
  'Chọn ngôn ngữ giao diện': 'Choose interface language',
  'Tạo sổ tay mới': 'New notebook',
  '+ Tạo sổ tay mới': '+ New notebook',
  'Đổi tên sổ tay': 'Rename notebook',
  'Xóa sổ tay': 'Delete notebook',
  'Sổ tay': 'Notebooks',
  '(nếu server bật API_AUTH_TOKEN)': '(if API_AUTH_TOKEN is enabled on the server)',
  'Loại kết nối & Cấu hình LLM (Ctrl+I)': 'LLM connection & configuration (Ctrl+I)',
  'Để trống nếu server không yêu cầu token': 'Leave blank if the server does not require a token',
  'Câu trả lời bị ngắt quãng': 'Partial answer (interrupted)',
  'Không thể lưu ghi chú hiện tại (bộ nhớ trình duyệt đầy). Vui lòng sao chép ghi chú trước khi chuyển sổ tay.': 'Cannot save the current note (browser storage is full). Please copy your notes before switching notebooks.',
  'Không thể lưu ghi chú hiện tại (bộ nhớ trình duyệt đầy). Vui lòng sao chép ghi chú trước khi xóa sổ tay.': 'Cannot save the current note (browser storage is full). Please copy your notes before deleting this notebook.'
};

const UI_ENGLISH_TO_VI = Object.fromEntries(Object.entries(UI_TRANSLATIONS).map(([vi, en]) => [en, vi]));
const uiOriginalTextNodes = new WeakMap();
const uiOriginalAttributes = new WeakMap();
const I18N_SKIP_SELECTOR = 'script,style,textarea,input,code,pre,[contenteditable="true"],[data-no-i18n],#md-editor,#md-preview,#md-editor-pane,#md-preview-pane,[data-role="answer"],[data-role="thinking"],.user-bubble';
const I18N_ATTR_SKIP_SELECTOR = 'script,style,code,pre,[contenteditable="true"],[data-no-i18n],#md-editor,#md-preview,#md-editor-pane,#md-preview-pane,[data-role="answer"],[data-role="thinking"],.user-bubble';

export function t(key) {
  if (!key) return '';
  return (window.currentLanguage || 'vi') === 'en' ? (UI_TRANSLATIONS[key] || key) : (UI_ENGLISH_TO_VI[key] || key);
}

function translateTextNode(node) {
  if (!node?.nodeValue?.trim()) return;
  const parent = node.parentElement;
  if (!parent || parent.closest(I18N_SKIP_SELECTOR)) return;
  let state = uiOriginalTextNodes.get(node);
  if (!state || node.nodeValue !== state.lastApplied) {
    state = { original: node.nodeValue, lastApplied: node.nodeValue };
    uiOriginalTextNodes.set(node, state);
  }
  const key = state.original.trim();
  const nextValue = state.original.replace(key, t(key));
  if (node.nodeValue !== nextValue) node.nodeValue = nextValue;
  state.lastApplied = nextValue;
}

function translateElementAttributes(root) {
  if (!root || root.nodeType !== 1) return;
  const attrs = ['title', 'placeholder', 'aria-label', 'data-tooltip'];
  for (const el of [root, ...root.querySelectorAll('*')]) {
    if (el.closest(I18N_ATTR_SKIP_SELECTOR)) continue;
    for (const attr of attrs) {
      const value = el.getAttribute?.(attr);
      if (!value) continue;
      let attrState = uiOriginalAttributes.get(el);
      if (!attrState) uiOriginalAttributes.set(el, attrState = {});
      if (!attrState[attr] || value !== attrState[attr].lastApplied) attrState[attr] = { original: value, lastApplied: value };
      const translated = t(attrState[attr].original);
      if (value !== translated) el.setAttribute(attr, translated);
      attrState[attr].lastApplied = translated;
    }
  }
}

function translateInterface() {
  const lang = window.currentLanguage || 'vi', isEn = lang === 'en';
  document.documentElement.lang = lang;
  document.title = 'MiniNotebook';

  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let node; (node = walker.nextNode()); ) translateTextNode(node);
  translateElementAttributes(document.body);

  const input = document.getElementById('question-input');
  if (input) input.placeholder = t('Bắt đầu nhập...');
  document.querySelector('[aria-label="Choose interface language"], [aria-label="Chọn ngôn ngữ giao diện"]')
    ?.setAttribute('aria-label', t('Chọn ngôn ngữ giao diện'));

  document.querySelectorAll('#qa-results [data-act="save"]').forEach(btn => {
    btn.innerHTML = `<svg class="w-3.5 h-3.5" fill="none" stroke="currentColor" stroke-width="2" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" d="M11 5H6a2 2 0 00-2 2v11a2 2 0 002 2h11a2 2 0 002-2v-5m-1.414-9.414a2 2 0 112.828 2.828L11.828 15H9v-2.828l8.586-8.586z"/></svg> ${t('Chèn vào Markdown')}`;
  });
  document.querySelectorAll('#qa-results [data-act="copy"]').forEach(btn => { btn.textContent = t('Sao chép'); });
  document.querySelectorAll('#qa-results [data-role="badge"]').forEach(b => { b.textContent = t(b.textContent.trim()); });
  document.querySelectorAll('#qa-results [data-role="sources-label"]').forEach(el => {
    const m = el.textContent.match(/\d+/);
    if (m) {
      const c = parseInt(m[0], 10);
      el.textContent = isEn ? `View ${c} source ${c === 1 ? 'excerpt' : 'excerpts'}` : `Xem ${c} đoạn trích nguồn`;
    }
  });
  if (typeof renderNotebookSelector === 'function' && Array.isArray(window.globalState?.notebooks)) {
    renderNotebookSelector(window.globalState.notebooks);
  }
  document.querySelectorAll('#notebook-current-label, #overview-title, #notebook-menu-list [data-raw-title]').forEach(el => {
    const nbId = el.dataset?.notebookId || '';
    const raw = el.dataset?.rawTitle || '';
    if (nbId === 'default' && raw === 'Sổ tay nghiên cứu') {
      el.textContent = t('Sổ tay nghiên cứu');
    }
  });
  if (typeof renderSourcesList === 'function') renderSourcesList();

  const n = window.globalState?.papers?.length || 0;
  if (n > 0) {
    const badge = document.getElementById('input-source-badge');
    if (badge) badge.textContent = `${n} ${isEn ? 'sources' : 'nguồn'}`;
    const chunks = document.getElementById('stat-chunks')?.textContent || '0';
    const sub = document.getElementById('overview-sub');
    if (sub) sub.textContent = `${n} ${isEn ? 'sources' : 'nguồn'} • ${chunks} ${isEn ? 'chunks' : 'phân đoạn'}`;
  }
}

function styleLangButtons() {
  const lang = window.currentLanguage || 'vi';
  [['lang-btn-vi', 'vi'], ['lang-btn-en', 'en']].forEach(([id, l]) => {
    const b = document.getElementById(id); if (!b) return;
    const on = lang === l;
    b.className = on ? 'px-2.5 py-1 rounded-full font-semibold transition-colors' : 'px-2.5 py-1 rounded-full t-muted transition-colors';
    b.style.background = on ? 'var(--accent)' : 'transparent';
    b.style.color = on ? 'var(--on-accent)' : '';
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  });
}

export function setLanguage(lang) {
  window.currentLanguage = lang === 'en' ? 'en' : 'vi';
  try { localStorage.setItem('mininotebook_lang', window.currentLanguage); } catch (e) {}
  const cfg = document.getElementById('cfg-language');
  if (cfg) cfg.value = window.currentLanguage;
  styleLangButtons();
  translateInterface();
  if (typeof renderSettingsControls === 'function') renderSettingsControls();
}

export function initI18nObserver() {
  new MutationObserver(mutations => {
    if (window.currentLanguage !== 'en') return;
    for (const m of mutations) {
      if (m.type === 'characterData') translateTextNode(m.target);
      for (const added of m.addedNodes || []) {
        if (added.nodeType === 3) translateTextNode(added);
        else if (added.nodeType === 1) {
          const w = document.createTreeWalker(added, NodeFilter.SHOW_TEXT);
          for (let tn; (tn = w.nextNode()); ) translateTextNode(tn);
          translateElementAttributes(added);
        }
      }
    }
  }).observe(document.body, { subtree: true, childList: true, characterData: true });
}

export { translateInterface, styleLangButtons };
Object.assign(window, { t, setLanguage, translateInterface, styleLangButtons, initI18nObserver });
