/**
 * Quản lý khung hỏi đáp SSE, Markdown an toàn HTML, trích dẫn [S#] và panel nguồn/đồ thị.
 */

import { clearHistory, escapeHtml, getHistory, getNotebookGraph, streamAsk } from "./api.js";

function emptyNotebookGraph() {
  return {
    entities: [],
    relationships: [],
    total_entities: 0,
    total_relationships: 0,
    truncated: false,
  };
}

function cleanSepText(value) {
  return String(value || "").replace(/<SEP>/g, "\n");
}

const STARTER_PROMPTS = [
  "Tóm tắt các ý chính và cấu trúc của những tài liệu này.",
  "Các khái niệm hoặc thực thể quan trọng nhất liên kết với nhau thế nào?",
  "Liệt kê các số liệu, mốc thời gian hoặc yêu cầu đáng chú ý trong tài liệu.",
];

const COPY_ICON_SVG =
  '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2" /><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" /></svg>';

const ARROW_RIGHT_SVG =
  '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="5" y1="12" x2="19" y2="12" /><polyline points="12 5 19 12 12 19" /></svg>';

const BOOK_ICON_SVG =
  '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" /><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" /></svg>';

function formatInlineMarkdown(escapedLine) {
  return escapedLine
    .split(/(`[^`\n]+`)/g)
    .map((part) => {
      if (part.length >= 2 && part.startsWith("`") && part.endsWith("`")) {
        return `<code>${part.slice(1, -1)}</code>`;
      }
      let out = part.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      out = out.replace(
        /(^|[^\w*])\*([^\s*](?:[^*\n]*[^\s*])?)\*(?=$|[^\w*])/g,
        "$1<em>$2</em>",
      );
      out = out.replace(/\[(S\d+(?:\s*,\s*S\d+)*)\]/g, (_match, group) =>
        group
          .split(",")
          .map((tag) => tag.trim())
          .filter(Boolean)
          .map(
            (tag) =>
              `<button type="button" class="cite-chip" data-source-id="${tag}" title="Xem nguồn ${tag}">${tag}</button>`,
          )
          .join(""),
      );
      return out;
    })
    .join("");
}

function formatTextBlock(escapedBlock) {
  const lines = escapedBlock.split("\n");
  const htmlParts = [];
  let paragraphLines = [];
  let listType = null;
  let listItems = [];

  const flushParagraph = () => {
    if (paragraphLines.length) {
      htmlParts.push(`<p>${paragraphLines.map(formatInlineMarkdown).join("<br />")}</p>`);
      paragraphLines = [];
    }
  };

  const flushList = () => {
    if (listType && listItems.length) {
      const itemsHtml = listItems.map((item) => `<li>${formatInlineMarkdown(item)}</li>`).join("");
      htmlParts.push(`<${listType}>${itemsHtml}</${listType}>`);
      listType = null;
      listItems = [];
    }
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      flushParagraph();
      flushList();
      continue;
    }

    const headingMatch = /^(#{1,3})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      flushParagraph();
      flushList();
      const level = headingMatch[1].length;
      const tag = level === 1 ? "h3" : "h4";
      htmlParts.push(`<${tag} class="ans-h${level}">${formatInlineMarkdown(headingMatch[2])}</${tag}>`);
      continue;
    }

    const unorderedMatch = /^[-*•]\s+(.+)$/.exec(trimmed);
    if (unorderedMatch) {
      flushParagraph();
      if (listType !== "ul") {
        flushList();
        listType = "ul";
      }
      listItems.push(unorderedMatch[1]);
      continue;
    }

    const orderedMatch = /^\d+\.\s+(.+)$/.exec(trimmed);
    if (orderedMatch) {
      flushParagraph();
      if (listType !== "ol") {
        flushList();
        listType = "ol";
      }
      listItems.push(orderedMatch[1]);
      continue;
    }

    flushList();
    paragraphLines.push(line);
  }

  flushParagraph();
  flushList();
  return htmlParts.join("");
}

/**
 * Escape HTML trước, sau đó mới biến fenced code, heading, danh sách, inline code,
 * **đậm**, *nghiêng* và trích dẫn [S1] thành HTML an toàn.
 */
export function formatSafeAnswerHtml(rawText) {
  const escaped = escapeHtml(rawText || "");
  if (!escaped.trim()) {
    return "";
  }

  const fencePattern = /```[^\n`]*\n?([\s\S]*?)```/g;
  const parts = [];
  let cursor = 0;
  let match;

  while ((match = fencePattern.exec(escaped)) !== null) {
    if (match.index > cursor) {
      parts.push(formatTextBlock(escaped.slice(cursor, match.index)));
    }
    const codeContent = match[1].replace(/\n$/, "");
    parts.push(`<pre class="code-block"><code>${codeContent}</code></pre>`);
    cursor = match.index + match[0].length;
  }

  if (cursor < escaped.length) {
    parts.push(formatTextBlock(escaped.slice(cursor)));
  }

  return parts.join("");
}

function getStageLabel(stagePayload) {
  if (!stagePayload) {
    return "Đang xử lý…";
  }
  if (stagePayload.stage === "rewriting") {
    return "Đang viết lại câu hỏi theo ngữ cảnh…";
  }
  if (stagePayload.stage === "retrieving") {
    const modeLabel = stagePayload.mode === "naive" ? "Naive (Vector)" : "Mix (Đồ thị + Vector)";
    return `Đang truy xuất nguồn bằng ${modeLabel}…`;
  }
  return "Đang xử lý…";
}

export function createChatController({
  state,
  elements,
  notify,
  setMode,
  onStreamingChanged,
  onEnsureInspectorOpen,
  onOpenCreateNotebook,
  onOpenUploadModal,
}) {
  let activeAbort = null;
  let activeTab = "sources";
  let localTurns = [];
  let selectedTurnKey = null;
  let notebookGraph = emptyNotebookGraph();
  let graphScope = "notebook";
  let graphFilter = "";
  let graphRequestSeq = 0;

  function syncModeUI() {
    elements.modeMixBtn?.classList.toggle("active", state.mode === "mix");
    elements.modeNaiveBtn?.classList.toggle("active", state.mode === "naive");
  }

  function resizeComposer() {
    const input = elements.questionInput;
    if (!input) {
      return;
    }
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 180)}px`;
  }

  function switchInspectorTab(tab) {
    activeTab = tab === "graph" ? "graph" : "sources";
    const isSources = activeTab === "sources";
    elements.tabSourcesBtn?.classList.toggle("active", isSources);
    elements.tabSourcesBtn?.setAttribute("aria-selected", String(isSources));
    elements.tabGraphBtn?.classList.toggle("active", !isSources);
    elements.tabGraphBtn?.setAttribute("aria-selected", String(!isSources));
    elements.sourcesPanel?.classList.toggle("hidden", !isSources);
    elements.graphPanel?.classList.toggle("hidden", isSources);
  }

  function updateComposerAvailability() {
    const hasNb = Boolean(state.activeNotebookId);
    const streaming = Boolean(state.streaming);
    const busy = Boolean(streaming || state.busyUploading);

    if (elements.questionInput) {
      elements.questionInput.disabled = !hasNb || busy;
      if (!hasNb) {
        elements.questionInput.placeholder = "Chọn hoặc tạo một notebook để bắt đầu…";
      } else if (state.busyUploading) {
        elements.questionInput.placeholder = "Đang nạp hoặc xóa tài liệu, vui lòng chờ giây lát…";
      } else {
        elements.questionInput.placeholder = "Đặt câu hỏi dựa trên nguồn tài liệu…";
      }
    }

    if (elements.sendBtn) {
      elements.sendBtn.disabled = !hasNb || busy;
      elements.sendBtn.classList.toggle("hidden", streaming);
    }
    if (elements.stopBtn) {
      elements.stopBtn.classList.toggle("hidden", !streaming);
    }
    if (elements.clearHistoryBtn) {
      elements.clearHistoryBtn.disabled = !hasNb || busy || localTurns.length === 0;
    }
  }

  function setStreamStatus(text) {
    if (!elements.streamStatus) {
      return;
    }
    if (text) {
      elements.streamStatus.textContent = text;
      elements.streamStatus.classList.remove("hidden");
    } else {
      elements.streamStatus.textContent = "";
      elements.streamStatus.classList.add("hidden");
    }
  }

  function getSelectedTurn() {
    if (!selectedTurnKey) {
      return null;
    }
    return localTurns.find((t) => t.key === selectedTurnKey) || null;
  }

  function buildGraphCardsHtml(entities, relationships, filterText = "") {
    const q = String(filterText || "").trim().toLowerCase();
    const filteredEntities = q
      ? entities.filter(
          (ent) =>
            String(ent.name || "").toLowerCase().includes(q) ||
            String(ent.entity_type || "").toLowerCase().includes(q) ||
            String(ent.description || "").toLowerCase().includes(q),
        )
      : entities;

    const filteredRelations = q
      ? relationships.filter(
          (rel) =>
            String(rel.source || "").toLowerCase().includes(q) ||
            String(rel.target || "").toLowerCase().includes(q) ||
            String(rel.description || "").toLowerCase().includes(q) ||
            String(rel.keywords || "").toLowerCase().includes(q),
        )
      : relationships;

    if (q && !filteredEntities.length && !filteredRelations.length) {
      return `<div class="info-box">Không tìm thấy thực thể hoặc quan hệ khớp với “${escapeHtml(q)}”.</div>`;
    }

    const entityCards = filteredEntities
      .map(
        (ent) => `
          <article class="graph-card">
            <div class="graph-title-row">
              <span class="graph-entity-name">${escapeHtml(ent.name)}</span>
              <span class="graph-type">${escapeHtml(ent.entity_type || "KHÁC")}</span>
            </div>
            <p class="graph-desc">${escapeHtml(cleanSepText(ent.description) || "Không có mô tả.")}</p>
          </article>
        `,
      )
      .join("");

    const relationCards = filteredRelations
      .map(
        (rel) => `
          <article class="graph-card">
            <div class="graph-entity-name">${escapeHtml(rel.source)} → ${escapeHtml(rel.target)}</div>
            <p class="graph-desc">${escapeHtml(cleanSepText(rel.description) || "Không có mô tả.")}</p>
            ${rel.keywords ? `<div class="graph-keywords">Từ khóa: ${escapeHtml(cleanSepText(rel.keywords))}</div>` : ""}
          </article>
        `,
      )
      .join("");

    return `
      <h3 class="graph-section-title">Thực thể (${filteredEntities.length})</h3>
      ${entityCards || '<div class="info-box">Không có thực thể phù hợp.</div>'}
      <h3 class="graph-section-title">Quan hệ (${filteredRelations.length})</h3>
      ${relationCards || '<div class="info-box">Không có quan hệ phù hợp.</div>'}
    `;
  }

  function renderInspector(highlightSourceId = null) {
    const turn = getSelectedTurn();
    const sources = turn ? turn.displaySources || turn.citations || [] : [];
    const turnEntities = turn?.graph?.entities || [];
    const turnRelations = turn?.graph?.relationships || [];
    const nbEntities = notebookGraph.entities || [];
    const nbRelations = notebookGraph.relationships || [];
    const nbTotalEntities = notebookGraph.total_entities || nbEntities.length;
    const nbTotalRelations = notebookGraph.total_relationships || nbRelations.length;

    const effectiveScope = turn && graphScope === "turn" ? "turn" : "notebook";
    const badgeGraphTotal =
      effectiveScope === "turn"
        ? turnEntities.length + turnRelations.length
        : nbTotalEntities + nbTotalRelations;

    if (elements.sourcesCountBadge) {
      elements.sourcesCountBadge.textContent = String(sources.length);
    }
    if (elements.graphCountBadge) {
      elements.graphCountBadge.textContent = String(badgeGraphTotal);
    }
    if (elements.railSourcesBadge) {
      elements.railSourcesBadge.textContent = String(sources.length);
    }
    if (elements.railGraphBadge) {
      elements.railGraphBadge.textContent = String(badgeGraphTotal);
    }

    if (!turn) {
      elements.sourcesPanel.innerHTML =
        '<div class="info-box">Trích dẫn <strong>[S1]</strong>, <strong>[S2]</strong> chỉ xuất hiện sau khi bạn đặt câu hỏi. Bạn có thể xem ngay thực thể và quan hệ đã trích xuất ở tab <strong>Đồ thị</strong>.</div>';
    } else if (!sources.length) {
      elements.sourcesPanel.innerHTML =
        '<div class="info-box">Lượt hỏi này không có đoạn nguồn nào được trích dẫn.</div>';
    } else {
      elements.sourcesPanel.innerHTML = sources
        .map((src) => {
          const isHighlighted = highlightSourceId && src.source_id === highlightSourceId;
          const classes = ["source-card"];
          if (src.cited_in_answer) {
            classes.push("cited");
          }
          if (isHighlighted) {
            classes.push("highlighted");
          }
          const pageLabel = src.page ? ` · tr.${src.page}` : "";
          const sectionLabel = src.section || "Tổng quan";
          return `
            <article class="${classes.join(" ")}" data-source-id="${escapeHtml(src.source_id)}">
              <div class="source-head">
                <span class="source-id-badge">${escapeHtml(src.source_id)}</span>
                ${src.cited_in_answer ? '<span class="meta-badge badge-cited">Đã trích</span>' : ""}
              </div>
              <div class="source-file">${escapeHtml(src.filename)}</div>
              <div class="source-meta">${escapeHtml(sectionLabel)}${escapeHtml(pageLabel)}</div>
              <p class="source-snippet">${escapeHtml(src.snippet || "")}</p>
            </article>
          `;
        })
        .join("");
    }

    if (!state.activeNotebookId) {
      elements.graphPanel.innerHTML =
        '<div class="info-box">Chọn hoặc tạo một notebook để xem đồ thị tri thức.</div>';
    } else {
      const scopeBar = turn
        ? `
          <div class="graph-scope-bar" role="group" aria-label="Phạm vi đồ thị">
            <button type="button" class="graph-scope-btn ${effectiveScope === "turn" ? "active" : ""}" data-graph-scope="turn">Lượt hỏi này</button>
            <button type="button" class="graph-scope-btn ${effectiveScope === "notebook" ? "active" : ""}" data-graph-scope="notebook">Toàn notebook</button>
          </div>
        `
        : "";

      if (effectiveScope === "notebook") {
        if (!nbEntities.length && !nbRelations.length) {
          const emptyMsg = state.documents.length
            ? "Chưa trích xuất được thực thể hoặc quan hệ nào từ tài liệu."
            : "Tải lên tài liệu (.pdf, .md, .txt) để LightRAG tự động trích xuất thực thể và quan hệ vào đồ thị.";
          elements.graphPanel.innerHTML = `${scopeBar}<div class="info-box">${emptyMsg}</div>`;
        } else {
          const truncNote = notebookGraph.truncated
            ? ` (hiển thị ${nbEntities.length}/${nbTotalEntities} thực thể, ${nbRelations.length}/${nbTotalRelations} quan hệ)`
            : "";
          const filterBar =
            nbEntities.length + nbRelations.length > 6
              ? `<input id="graph-filter-input" type="search" class="graph-filter-input" placeholder="Lọc thực thể hoặc quan hệ…" value="${escapeHtml(graphFilter)}" aria-label="Lọc đồ thị" />`
              : "";
          const resultsHtml = buildGraphCardsHtml(nbEntities, nbRelations, graphFilter);
          elements.graphPanel.innerHTML = `
            ${scopeBar}
            <div class="graph-summary">Toàn notebook · ${nbTotalEntities} thực thể · ${nbTotalRelations} quan hệ${escapeHtml(truncNote)}</div>
            ${filterBar}
            <div class="graph-results">${resultsHtml}</div>
          `;
        }
      } else if (turn.mode === "naive") {
        elements.graphPanel.innerHTML = `${scopeBar}<div class="info-box">Lượt hỏi này dùng chế độ <strong>Naive (chỉ Vector)</strong> nên không truy xuất đồ thị tri thức. Chuyển sang <strong>Mix</strong> hoặc chọn <strong>Toàn notebook</strong> ở trên.</div>`;
      } else if (!turnEntities.length && !turnRelations.length) {
        elements.graphPanel.innerHTML = `${scopeBar}<div class="info-box">Không có thực thể hoặc quan hệ nào được trả về cho lượt hỏi này.</div>`;
      } else {
        const resultsHtml = buildGraphCardsHtml(turnEntities, turnRelations);
        elements.graphPanel.innerHTML = `${scopeBar}<div class="graph-results">${resultsHtml}</div>`;
      }
    }

    if (highlightSourceId) {
      const card = elements.sourcesPanel.querySelector(
        `[data-source-id="${CSS.escape(highlightSourceId)}"]`,
      );
      card?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function renderTurnAnswerBody(turn) {
    if (turn.answer) {
      return formatSafeAnswerHtml(turn.answer);
    }
    if (turn.streamingPending) {
      return '<span class="typing-placeholder"><span class="typing-dot"></span><span class="typing-dot"></span><span class="typing-dot"></span></span>';
    }
    return '<span class="typing-placeholder">Đã dừng trước khi có nội dung.</span>';
  }

  function renderMessages() {
    const container = elements.chatMessages;
    if (!state.activeNotebookId) {
      container.innerHTML = `
        <div class="hero-state">
          <div class="hero-icon">${BOOK_ICON_SVG}</div>
          <h3 class="hero-title">Chào mừng đến MiniNotebook</h3>
          <p class="hero-subtitle">Không gian nghiên cứu cá nhân dựa trên đồ thị tri thức LightRAG và Gemini API. Mọi câu trả lời đều đi kèm trích dẫn rõ ràng.</p>
          <button type="button" class="btn btn-primary" data-action="create-notebook">+ Tạo notebook đầu tiên</button>
        </div>
      `;
      return;
    }

    if (!localTurns.length) {
      if (!state.documents.length) {
        container.innerHTML = `
          <div class="hero-state">
            <div class="hero-icon">${BOOK_ICON_SVG}</div>
            <h3 class="hero-title">${escapeHtml(state.activeNotebook?.name || "Notebook mới")}</h3>
            <p class="hero-subtitle">Thêm tài liệu PDF, Markdown hoặc TXT để bắt đầu đặt câu hỏi và khám phá đồ thị tri thức.</p>
            <button type="button" class="btn btn-primary" data-action="add-source">+ Thêm tài liệu đầu tiên</button>
          </div>
        `;
        return;
      }

      const starterHtml = STARTER_PROMPTS.map(
        (prompt) => `
          <button type="button" class="starter-chip" data-starter-question="${escapeHtml(prompt)}">
            <span>${escapeHtml(prompt)}</span>
            ${ARROW_RIGHT_SVG}
          </button>
        `,
      ).join("");

      container.innerHTML = `
        <div class="hero-state">
          <span class="hero-meta-pill">${state.documents.length} nguồn đã sẵn sàng</span>
          <h3 class="hero-title">${escapeHtml(state.activeNotebook?.name || "Notebook")}</h3>
          <p class="hero-subtitle">Chọn một câu hỏi gợi ý bên dưới hoặc tự nhập câu hỏi ở thanh trò chuyện.</p>
          <div class="starter-grid">${starterHtml}</div>
        </div>
      `;
      return;
    }

    const turnsHtml = localTurns
      .map((turn) => {
        const isSelected = turn.key === selectedTurnKey;
        const modeClass = turn.mode === "naive" ? "badge-naive" : "badge-mix";
        const assistantClasses = ["msg-assistant"];
        if (turn.abstained) {
          assistantClasses.push("abstained");
        }
        if (turn.error) {
          assistantClasses.push("error");
        }

        const rewrittenBlock =
          turn.rewritten_question && turn.rewritten_question !== turn.question
            ? `<div class="rewritten-note">Truy vấn độc lập: ${escapeHtml(turn.rewritten_question)}</div>`
            : "";

        const sourceCount = (turn.displaySources || turn.citations || []).length;
        const graphCount =
          (turn.graph?.entities?.length || 0) + (turn.graph?.relationships?.length || 0);

        const groundingLabel =
          graphCount > 0 ? `${sourceCount} nguồn · ${graphCount} đồ thị` : `${sourceCount} nguồn`;

        return `
          <article class="turn-group ${isSelected ? "selected" : ""}" data-turn-key="${escapeHtml(turn.key)}">
            <div class="msg-user-row">
              <div class="msg-user">
                <div>${escapeHtml(turn.question)}</div>
                ${rewrittenBlock}
              </div>
            </div>

            <div class="${assistantClasses.join(" ")}">
              <div class="answer-body">${renderTurnAnswerBody(turn)}</div>
              <div class="msg-footer">
                <div class="msg-footer-left">
                  <span class="meta-badge ${modeClass}">${escapeHtml(turn.mode)}</span>
                  ${turn.abstained ? '<span class="meta-badge badge-abstain">Từ chối trả lời</span>' : ""}
                  <button type="button" class="footer-pill-btn inspect-btn" data-turn-key="${escapeHtml(turn.key)}">
                    ${escapeHtml(groundingLabel)}
                  </button>
                </div>
                <div class="msg-footer-right">
                  ${
                    turn.answer
                      ? `<button type="button" class="footer-pill-btn copy-answer-btn" data-turn-key="${escapeHtml(turn.key)}" title="Sao chép câu trả lời">${COPY_ICON_SVG}<span>Chép</span></button>`
                      : ""
                  }
                </div>
              </div>
            </div>
          </article>
        `;
      })
      .join("");

    container.innerHTML = `<div class="chat-thread">${turnsHtml}</div>`;
  }

  function updateStreamingAnswerInPlace(turn) {
    const bodyEl = elements.chatMessages.querySelector(
      `[data-turn-key="${CSS.escape(turn.key)}"] .answer-body`,
    );
    if (!bodyEl) {
      renderMessages();
      return;
    }
    bodyEl.innerHTML = renderTurnAnswerBody(turn);
  }

  function isNearBottom() {
    const el = elements.chatMessages;
    return el.scrollHeight - el.scrollTop - el.clientHeight < 120;
  }

  function scrollMessagesToBottom() {
    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
  }

  function selectTurn(turnKey, highlightSourceId = null) {
    selectedTurnKey = turnKey;
    graphScope = "turn";
    renderMessages();
    renderInspector(highlightSourceId);
  }

  function refreshEmptyState() {
    if (!localTurns.length) {
      renderMessages();
    }
  }

  async function refreshNotebookGraph(notebookId = state.activeNotebookId) {
    const reqId = ++graphRequestSeq;
    if (!notebookId) {
      notebookGraph = emptyNotebookGraph();
      graphFilter = "";
      renderInspector();
      return;
    }
    try {
      const data = await getNotebookGraph(notebookId);
      if (reqId !== graphRequestSeq || state.activeNotebookId !== notebookId) {
        return;
      }
      notebookGraph = data || emptyNotebookGraph();
      renderInspector();
    } catch {
      if (reqId !== graphRequestSeq || state.activeNotebookId !== notebookId) {
        return;
      }
      notebookGraph = emptyNotebookGraph();
      renderInspector();
    }
  }

  function clearView() {
    const wasStreaming = state.streaming;
    if (activeAbort) {
      activeAbort.abort();
      activeAbort = null;
    }
    state.streaming = false;
    if (wasStreaming) {
      onStreamingChanged?.(false);
    }
    graphRequestSeq += 1;
    localTurns = [];
    selectedTurnKey = null;
    notebookGraph = emptyNotebookGraph();
    graphScope = "notebook";
    graphFilter = "";
    setStreamStatus("");
    updateComposerAvailability();
    renderMessages();
    renderInspector();
  }

  async function loadHistory(notebookId) {
    const wasStreaming = state.streaming;
    if (activeAbort) {
      activeAbort.abort();
      activeAbort = null;
    }
    state.streaming = false;
    if (wasStreaming) {
      onStreamingChanged?.(false);
    }
    setStreamStatus("");

    if (!notebookId) {
      clearView();
      return;
    }

    const reqId = ++graphRequestSeq;
    const [data, graphData] = await Promise.all([
      getHistory(notebookId),
      getNotebookGraph(notebookId).catch(() => emptyNotebookGraph()),
    ]);
    if (reqId !== graphRequestSeq || state.activeNotebookId !== notebookId) {
      return;
    }

    notebookGraph = graphData || emptyNotebookGraph();
    graphFilter = "";
    localTurns = (data.turns || []).map((turn) => ({
      ...turn,
      key: turn.turn_id,
      streamingPending: false,
      displaySources: turn.abstained
        ? []
        : turn.sources && turn.sources.length
          ? turn.sources
          : turn.citations || [],
    }));
    selectedTurnKey = localTurns.length ? localTurns[localTurns.length - 1].key : null;
    graphScope = localTurns.length ? "turn" : "notebook";
    updateComposerAvailability();
    renderMessages();
    renderInspector();
    scrollMessagesToBottom();
  }

  async function submitQuestionText(rawQuestion) {
    if (!state.activeNotebookId || state.streaming || state.busyUploading) {
      return;
    }
    const targetNotebookId = state.activeNotebookId;
    const question = String(rawQuestion || "").trim();
    if (!question) {
      return;
    }

    if (elements.questionInput) {
      elements.questionInput.value = "";
      resizeComposer();
    }

    const turn = {
      key: `pending-${Date.now()}`,
      turn_id: null,
      question,
      rewritten_question: question,
      answer: "",
      mode: state.mode,
      abstained: false,
      error: false,
      streamingPending: true,
      citations: [],
      sources: [],
      displaySources: [],
      graph: { entities: [], relationships: [] },
    };

    localTurns.push(turn);
    selectedTurnKey = turn.key;
    graphScope = "turn";
    const localController = new AbortController();
    activeAbort = localController;
    state.streaming = true;
    onStreamingChanged?.(true);
    updateComposerAvailability();
    setStreamStatus("Đang khởi tạo truy vấn…");
    renderMessages();
    renderInspector();
    scrollMessagesToBottom();

    try {
      await streamAsk(
        targetNotebookId,
        { question, mode: state.mode, chatModel: state.chatModel },
        {
          onStatus: (data) => {
            setStreamStatus(getStageLabel(data));
          },
          onSources: (data) => {
            turn.displaySources = data.sources || [];
            turn.graph = data.graph || { entities: [], relationships: [] };
            setStreamStatus("Đang tổng hợp câu trả lời từ nguồn…");
            renderInspector();
          },
          onToken: (data) => {
            const shouldStick = isNearBottom();
            turn.answer += data.text || "";
            updateStreamingAnswerInPlace(turn);
            if (shouldStick) {
              scrollMessagesToBottom();
            }
          },
          onDone: (data) => {
            turn.streamingPending = false;
            turn.turn_id = data.turn_id || turn.turn_id;
            turn.rewritten_question = data.rewritten_question || turn.question;
            turn.answer = data.answer ?? turn.answer;
            turn.mode = data.mode || turn.mode;
            turn.abstained = Boolean(data.abstained);
            turn.citations = data.citations || [];
            turn.sources = data.sources || [];
            turn.displaySources = turn.abstained
              ? []
              : data.sources && data.sources.length
                ? data.sources
                : data.citations || [];
            turn.graph = data.graph || turn.graph;
            renderMessages();
            renderInspector();
            scrollMessagesToBottom();
          },
          onError: (data) => {
            turn.streamingPending = false;
            turn.error = true;
            turn.answer = data.detail || "Đã xảy ra lỗi khi sinh câu trả lời.";
            notify(turn.answer, "error");
            renderMessages();
          },
        },
        localController.signal,
      );
    } catch (err) {
      turn.streamingPending = false;
      if (err.name === "AbortError") {
        if (!turn.answer) {
          localTurns = localTurns.filter((item) => item.key !== turn.key);
          selectedTurnKey = localTurns.length ? localTurns[localTurns.length - 1].key : null;
        }
        notify("Đã dừng sinh câu trả lời.", "info");
        renderMessages();
        renderInspector();
      } else {
        turn.error = true;
        turn.answer = err.message || "Không thể kết nối tới server.";
        notify(turn.answer, "error");
        renderMessages();
      }
    } finally {
      if (activeAbort === localController) {
        turn.streamingPending = false;
        activeAbort = null;
        state.streaming = false;
        setStreamStatus("");
        updateComposerAvailability();
        onStreamingChanged?.(false);
        elements.questionInput?.focus();
      }
    }
  }

  async function handleSubmitQuestion(event) {
    event.preventDefault();
    await submitQuestionText(elements.questionInput?.value);
  }

  function handleStopStreaming() {
    if (activeAbort) {
      activeAbort.abort();
    }
  }

  async function handleCopyAnswer(button, turnKey) {
    const turn = localTurns.find((item) => item.key === turnKey);
    if (!turn || !turn.answer) {
      return;
    }
    try {
      await navigator.clipboard.writeText(turn.answer);
      const label = button.querySelector("span");
      if (label) {
        const original = label.textContent;
        label.textContent = "Đã chép";
        window.setTimeout(() => {
          label.textContent = original;
        }, 1600);
      }
    } catch {
      notify("Không thể sao chép nội dung vào clipboard.", "warn");
    }
  }

  async function handleClearHistory() {
    if (!state.activeNotebookId || state.streaming) {
      return;
    }
    const confirmed = window.confirm("Xóa toàn bộ lịch sử hỏi đáp của notebook này?");
    if (!confirmed) {
      return;
    }
    try {
      await clearHistory(state.activeNotebookId);
      localTurns = [];
      selectedTurnKey = null;
      graphScope = "notebook";
      updateComposerAvailability();
      renderMessages();
      renderInspector();
      notify("Đã xóa lịch sử hội thoại.", "success");
    } catch (err) {
      notify(err.message || "Không thể xóa lịch sử.", "error");
    }
  }

  function init() {
    syncModeUI();
    updateComposerAvailability();
    renderMessages();
    renderInspector();

    elements.modeMixBtn?.addEventListener("click", () => {
      setMode("mix");
      syncModeUI();
    });
    elements.modeNaiveBtn?.addEventListener("click", () => {
      setMode("naive");
      syncModeUI();
    });

    elements.tabSourcesBtn?.addEventListener("click", () => switchInspectorTab("sources"));
    elements.tabGraphBtn?.addEventListener("click", () => switchInspectorTab("graph"));
    elements.graphPanel?.addEventListener("click", (event) => {
      const scopeBtn = event.target.closest("[data-graph-scope]");
      if (scopeBtn?.dataset.graphScope) {
        graphScope = scopeBtn.dataset.graphScope === "turn" ? "turn" : "notebook";
        renderInspector();
      }
    });
    elements.graphPanel?.addEventListener("input", (event) => {
      if (event.target.matches(".graph-filter-input")) {
        graphFilter = event.target.value;
        const resultsEl = elements.graphPanel.querySelector(".graph-results");
        if (resultsEl) {
          resultsEl.innerHTML = buildGraphCardsHtml(
            notebookGraph.entities || [],
            notebookGraph.relationships || [],
            graphFilter,
          );
        }
      }
    });
    elements.clearHistoryBtn?.addEventListener("click", handleClearHistory);
    elements.chatForm?.addEventListener("submit", handleSubmitQuestion);
    elements.stopBtn?.addEventListener("click", handleStopStreaming);

    elements.questionInput?.addEventListener("input", resizeComposer);
    elements.questionInput?.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        elements.chatForm?.requestSubmit();
      }
    });

    elements.chatMessages?.addEventListener("click", (event) => {
      const actionBtn = event.target.closest("[data-action]");
      if (actionBtn) {
        if (actionBtn.dataset.action === "create-notebook") {
          onOpenCreateNotebook?.();
        } else if (actionBtn.dataset.action === "add-source") {
          onOpenUploadModal?.();
        }
        return;
      }

      const starterBtn = event.target.closest("[data-starter-question]");
      if (starterBtn?.dataset.starterQuestion) {
        submitQuestionText(starterBtn.dataset.starterQuestion);
        return;
      }

      const copyBtn = event.target.closest(".copy-answer-btn");
      if (copyBtn?.dataset.turnKey) {
        handleCopyAnswer(copyBtn, copyBtn.dataset.turnKey);
        return;
      }

      const chip = event.target.closest(".cite-chip");
      if (chip) {
        const group = chip.closest(".turn-group");
        const sourceId = chip.dataset.sourceId;
        switchInspectorTab("sources");
        onEnsureInspectorOpen?.();
        if (group?.dataset.turnKey) {
          selectTurn(group.dataset.turnKey, sourceId);
        }
        return;
      }

      const inspectBtn = event.target.closest(".inspect-btn");
      if (inspectBtn?.dataset.turnKey) {
        onEnsureInspectorOpen?.();
        selectTurn(inspectBtn.dataset.turnKey);
        return;
      }

      const group = event.target.closest(".turn-group");
      if (group?.dataset.turnKey && group.dataset.turnKey !== selectedTurnKey) {
        selectTurn(group.dataset.turnKey);
      }
    });
  }

  return {
    init,
    loadHistory,
    clearView,
    syncModeUI,
    selectTurn,
    switchInspectorTab,
    updateComposerAvailability,
    refreshEmptyState,
    refreshNotebookGraph,
  };
}
