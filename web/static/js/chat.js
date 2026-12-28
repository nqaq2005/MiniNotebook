/**
 * Quản lý khung hỏi đáp SSE, render trích dẫn [S#] an toàn HTML và panel nguồn/đồ thị.
 */

import { clearHistory, escapeHtml, getHistory, streamAsk } from "./api.js";

/**
 * Escape HTML trước, sau đó mới biến các thẻ [S1] / [S1, S2], `code`, **đậm** thành HTML an toàn.
 */
export function formatSafeAnswerHtml(rawText) {
  const escaped = escapeHtml(rawText || "");
  if (!escaped.trim()) {
    return "";
  }

  const withFormattedInline = (segment) => {
    let out = segment.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
    out = out.replace(/\[(S\d+(?:\s*,\s*S\d+)*)\]/g, (_match, group) =>
      group
        .split(",")
        .map((tag) => tag.trim())
        .filter(Boolean)
        .map(
          (tag) =>
            `<button type="button" class="cite-chip" data-source-id="${tag}">[${tag}]</button>`,
        )
        .join(""),
    );
    return out;
  };

  return escaped
    .split(/\n{2,}/)
    .map((para) => `<p>${withFormattedInline(para).replace(/\n/g, "<br />")}</p>`)
    .join("");
}

function getStageLabel(stagePayload) {
  if (!stagePayload) {
    return "Đang xử lý…";
  }
  if (stagePayload.stage === "rewriting") {
    return "Đang viết lại câu hỏi theo ngữ cảnh lịch sử…";
  }
  if (stagePayload.stage === "retrieving") {
    const modeLabel = stagePayload.mode === "naive" ? "Naive (Vector)" : "Mix (Đồ thị + Vector)";
    return `Đang truy xuất tài liệu bằng chế độ ${modeLabel}…`;
  }
  return "Đang xử lý…";
}

export function createChatController({
  state,
  elements,
  notify,
  setMode,
  onStreamingChanged,
}) {
  let activeAbort = null;
  let activeTab = "sources";
  let localTurns = [];
  let selectedTurnKey = null;

  function syncModeUI() {
    elements.modeMixBtn.classList.toggle("active", state.mode === "mix");
    elements.modeNaiveBtn.classList.toggle("active", state.mode === "naive");
  }

  function switchInspectorTab(tab) {
    activeTab = tab === "graph" ? "graph" : "sources";
    const isSources = activeTab === "sources";
    elements.tabSourcesBtn.classList.toggle("active", isSources);
    elements.tabSourcesBtn.setAttribute("aria-selected", String(isSources));
    elements.tabGraphBtn.classList.toggle("active", !isSources);
    elements.tabGraphBtn.setAttribute("aria-selected", String(!isSources));
    elements.sourcesPanel.classList.toggle("hidden", !isSources);
    elements.graphPanel.classList.toggle("hidden", isSources);
  }

  function updateComposerAvailability() {
    const hasNb = Boolean(state.activeNotebookId);
    const busy = Boolean(state.streaming || state.busyUploading);
    elements.questionInput.disabled = !hasNb || busy;
    elements.sendBtn.disabled = !hasNb || busy;
    elements.clearHistoryBtn.disabled = !hasNb || busy || localTurns.length === 0;
    if (!hasNb) {
      elements.questionInput.placeholder = "Chọn hoặc tạo một notebook để bắt đầu hỏi đáp…";
    } else if (state.busyUploading) {
      elements.questionInput.placeholder = "Đang nạp hoặc xóa tài liệu, vui lòng chờ giây lát…";
    } else {
      elements.questionInput.placeholder = "Đặt câu hỏi dựa trên tài liệu trong notebook…";
    }

    if (state.activeNotebook) {
      elements.activeNotebookTitle.textContent = state.activeNotebook.name;
      elements.activeNotebookId.textContent = state.activeNotebook.notebook_id;
      elements.activeNotebookId.classList.remove("hidden");
    } else {
      elements.activeNotebookTitle.textContent = "Chưa chọn notebook";
      elements.activeNotebookId.textContent = "";
      elements.activeNotebookId.classList.add("hidden");
    }
  }

  function setStreamStatus(text) {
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

  function renderInspector(highlightSourceId = null) {
    const turn = getSelectedTurn();
    const sources = turn ? turn.displaySources || turn.citations || [] : [];
    const entities = turn?.graph?.entities || [];
    const relationships = turn?.graph?.relationships || [];

    elements.sourcesCountBadge.textContent = String(sources.length);
    elements.graphCountBadge.textContent = String(entities.length + relationships.length);

    if (!turn) {
      elements.sourcesPanel.innerHTML =
        '<div class="info-box">Chọn một lượt trả lời hoặc đặt câu hỏi mới để xem nguồn trích dẫn <strong>[S#]</strong>.</div>';
      elements.graphPanel.innerHTML =
        '<div class="info-box">Chế độ <strong>Mix</strong> sẽ hiển thị các thực thể và quan hệ từ đồ thị tri thức LightRAG tại đây.</div>';
      return;
    }

    if (!sources.length) {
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
          const pageLabel = src.page ? ` • p.${src.page}` : "";
          const sectionLabel = src.section || "Tổng quan";
          return `
            <article class="${classes.join(" ")}" data-source-id="${escapeHtml(src.source_id)}">
              <div class="source-head">
                <span class="source-id">[${escapeHtml(src.source_id)}]</span>
                ${src.cited_in_answer ? '<span class="badge badge-cited">Đã trích dẫn</span>' : ""}
              </div>
              <div class="source-file">${escapeHtml(src.filename)}</div>
              <div class="source-meta">${escapeHtml(sectionLabel)}${escapeHtml(pageLabel)}</div>
              <p class="source-snippet">${escapeHtml(src.snippet || "")}</p>
            </article>
          `;
        })
        .join("");
    }

    if (turn.mode === "naive") {
      elements.graphPanel.innerHTML =
        '<div class="info-box">Lượt hỏi này dùng chế độ <strong>Naive (chỉ Vector)</strong> nên không truy xuất thực thể và quan hệ từ đồ thị tri thức. Chuyển sang <strong>Mix</strong> để đối chiếu.</div>';
    } else if (!entities.length && !relationships.length) {
      elements.graphPanel.innerHTML =
        '<div class="info-box">Không có thực thể hoặc quan hệ nào được trả về cho lượt hỏi này.</div>';
    } else {
      const entityCards = entities
        .map(
          (ent) => `
            <article class="graph-card">
              <div class="graph-title-row">
                <span class="graph-entity-name">${escapeHtml(ent.name)}</span>
                <span class="graph-type">${escapeHtml(ent.entity_type || "UNKNOWN")}</span>
              </div>
              <p class="graph-desc">${escapeHtml(ent.description || "Không có mô tả.")}</p>
            </article>
          `,
        )
        .join("");

      const relationCards = relationships
        .map(
          (rel) => `
            <article class="graph-card">
              <div class="graph-entity-name">${escapeHtml(rel.source)} → ${escapeHtml(rel.target)}</div>
              <p class="graph-desc">${escapeHtml(rel.description || "Không có mô tả.")}</p>
              ${rel.keywords ? `<div class="graph-keywords">Từ khóa: ${escapeHtml(rel.keywords)}</div>` : ""}
            </article>
          `,
        )
        .join("");

      elements.graphPanel.innerHTML = `
        <h3 class="graph-section-title">Thực thể (${entities.length})</h3>
        ${entityCards || '<div class="info-box">Không có thực thể.</div>'}
        <h3 class="graph-section-title">Quan hệ (${relationships.length})</h3>
        ${relationCards || '<div class="info-box">Không có quan hệ.</div>'}
      `;
    }

    if (highlightSourceId) {
      const card = elements.sourcesPanel.querySelector(
        `[data-source-id="${CSS.escape(highlightSourceId)}"]`,
      );
      card?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function renderMessages() {
    const container = elements.chatMessages;
    if (!state.activeNotebookId) {
      container.innerHTML = `
        <div class="empty-state">
          <h3>Chào mừng đến MiniNotebook v2</h3>
          <p>Tạo hoặc chọn một notebook ở cột bên trái, tải lên tài liệu (.pdf, .md, .txt), sau đó đặt câu hỏi để so sánh chế độ <strong>Mix</strong> và <strong>Naive</strong>.</p>
        </div>
      `;
      return;
    }

    if (!localTurns.length) {
      container.innerHTML = `
        <div class="empty-state">
          <h3>Chưa có hội thoại nào</h3>
          <p>Hãy tải tài liệu vào notebook <strong>${escapeHtml(state.activeNotebook?.name || "")}</strong> rồi đặt câu hỏi đầu tiên.</p>
        </div>
      `;
      return;
    }

    container.innerHTML = localTurns
      .map((turn) => {
        const isSelected = turn.key === selectedTurnKey;
        const modeClass = turn.mode === "naive" ? "badge-naive" : "badge-mix";
        const assistantClasses = ["bubble", "assistant"];
        if (turn.abstained) {
          assistantClasses.push("abstained");
        }
        if (turn.error) {
          assistantClasses.push("error");
        }

        const rewrittenBlock =
          turn.rewritten_question && turn.rewritten_question !== turn.question
            ? `<div class="rewritten-note">Câu truy vấn độc lập: ${escapeHtml(turn.rewritten_question)}</div>`
            : "";

        const answerHtml = turn.answer
          ? formatSafeAnswerHtml(turn.answer)
          : '<span class="muted-text">Đang tạo câu trả lời…</span>';

        const sourceCount = (turn.displaySources || turn.citations || []).length;
        const graphCount =
          (turn.graph?.entities?.length || 0) + (turn.graph?.relationships?.length || 0);

        return `
          <div class="turn-group ${isSelected ? "selected" : ""}" data-turn-key="${escapeHtml(turn.key)}">
            <div class="bubble-row user">
              <div class="bubble user">
                <div>${escapeHtml(turn.question)}</div>
                ${rewrittenBlock}
              </div>
            </div>
            <div class="bubble-row assistant">
              <div class="${assistantClasses.join(" ")}">
                <div class="bubble-meta">
                  <span class="badge ${modeClass}">${escapeHtml(turn.mode)}</span>
                  ${turn.abstained ? '<span class="badge badge-abstain">Từ chối trả lời</span>' : ""}
                </div>
                <div class="answer-body">${answerHtml}</div>
                <div class="turn-footer">
                  <span class="muted-text">${sourceCount} nguồn • ${graphCount} mục đồ thị</span>
                  <button type="button" class="inspect-btn" data-turn-key="${escapeHtml(turn.key)}">
                    Xem nguồn &amp; đồ thị
                  </button>
                </div>
              </div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  function scrollMessagesToBottom() {
    elements.chatMessages.scrollTop = elements.chatMessages.scrollHeight;
  }

  function selectTurn(turnKey, highlightSourceId = null) {
    selectedTurnKey = turnKey;
    renderMessages();
    renderInspector(highlightSourceId);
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
    localTurns = [];
    selectedTurnKey = null;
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

    const data = await getHistory(notebookId);
    localTurns = (data.turns || []).map((turn) => ({
      ...turn,
      key: turn.turn_id,
      displaySources: turn.abstained
        ? []
        : turn.sources && turn.sources.length
          ? turn.sources
          : turn.citations || [],
    }));
    selectedTurnKey = localTurns.length ? localTurns[localTurns.length - 1].key : null;
    updateComposerAvailability();
    renderMessages();
    renderInspector();
    scrollMessagesToBottom();
  }

  async function handleSubmitQuestion(event) {
    event.preventDefault();
    if (!state.activeNotebookId || state.streaming || state.busyUploading) {
      return;
    }
    const targetNotebookId = state.activeNotebookId;
    const question = elements.questionInput.value.trim();
    if (!question) {
      return;
    }

    elements.questionInput.value = "";
    const turn = {
      key: `pending-${Date.now()}`,
      turn_id: null,
      question,
      rewritten_question: question,
      answer: "",
      mode: state.mode,
      abstained: false,
      error: false,
      citations: [],
      sources: [],
      displaySources: [],
      graph: { entities: [], relationships: [] },
    };

    localTurns.push(turn);
    selectedTurnKey = turn.key;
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
            setStreamStatus("Đang sinh câu trả lời từ nguồn đã tìm thấy…");
            renderInspector();
          },
          onToken: (data) => {
            turn.answer += data.text || "";
            renderMessages();
            scrollMessagesToBottom();
          },
          onDone: (data) => {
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
            turn.error = true;
            turn.answer = data.detail || "Đã xảy ra lỗi khi sinh câu trả lời.";
            notify(turn.answer, "error");
            renderMessages();
          },
        },
        localController.signal,
      );
    } catch (err) {
      if (err.name !== "AbortError") {
        turn.error = true;
        turn.answer = err.message || "Không thể kết nối tới server.";
        notify(turn.answer, "error");
        renderMessages();
      }
    } finally {
      if (activeAbort === localController) {
        activeAbort = null;
        state.streaming = false;
        setStreamStatus("");
        updateComposerAvailability();
        onStreamingChanged?.(false);
        elements.questionInput.focus();
      }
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

    elements.modeMixBtn.addEventListener("click", () => {
      setMode("mix");
      syncModeUI();
    });
    elements.modeNaiveBtn.addEventListener("click", () => {
      setMode("naive");
      syncModeUI();
    });

    elements.tabSourcesBtn.addEventListener("click", () => switchInspectorTab("sources"));
    elements.tabGraphBtn.addEventListener("click", () => switchInspectorTab("graph"));
    elements.clearHistoryBtn.addEventListener("click", handleClearHistory);
    elements.chatForm.addEventListener("submit", handleSubmitQuestion);

    elements.questionInput.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        elements.chatForm.requestSubmit();
      }
    });

    elements.chatMessages.addEventListener("click", (event) => {
      const chip = event.target.closest(".cite-chip");
      if (chip) {
        const group = chip.closest(".turn-group");
        const sourceId = chip.dataset.sourceId;
        switchInspectorTab("sources");
        if (group?.dataset.turnKey) {
          selectTurn(group.dataset.turnKey, sourceId);
        }
        return;
      }
      const inspectBtn = event.target.closest(".inspect-btn");
      if (inspectBtn?.dataset.turnKey) {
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
  };
}
