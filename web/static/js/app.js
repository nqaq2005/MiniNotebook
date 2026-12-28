/**
 * Điểm khởi chạy Web UI MiniNotebook v2 (kết nối /healthz, documents.js và chat.js).
 */

import { getHealth } from "./api.js";
import { createChatController } from "./chat.js";
import { createDocumentsController } from "./documents.js";

const STORAGE_MODE_KEY = "mininotebook.queryMode";
const STORAGE_MODEL_KEY = "mininotebook.chatModel";
const SUGGESTED_CHAT_MODELS = [
  "gemini-3.5-flash-lite",
  "gemini-3.6-flash",
  "gemini-3.8-flash",
];

function createToastNotifier(container) {
  return (message, level = "info") => {
    const toast = document.createElement("div");
    toast.className = `toast toast-${level}`;
    toast.textContent = message;
    container.appendChild(toast);
    window.setTimeout(() => {
      toast.remove();
    }, 4500);
  };
}

function gatherElements() {
  return {
    apiStatusBadge: document.getElementById("api-status-badge"),
    apiWarningBanner: document.getElementById("api-warning-banner"),
    healthMeta: document.getElementById("health-meta"),
    toggleCreateNotebookBtn: document.getElementById("toggle-create-notebook-btn"),
    createNotebookForm: document.getElementById("create-notebook-form"),
    notebookNameInput: document.getElementById("notebook-name-input"),
    notebookIdInput: document.getElementById("notebook-id-input"),
    cancelCreateNotebookBtn: document.getElementById("cancel-create-notebook-btn"),
    notebookList: document.getElementById("notebook-list"),
    uploadDropzone: document.getElementById("upload-dropzone"),
    uploadHint: document.getElementById("upload-hint"),
    fileInput: document.getElementById("file-input"),
    pickFileBtn: document.getElementById("pick-file-btn"),
    uploadStatus: document.getElementById("upload-status"),
    documentList: document.getElementById("document-list"),
    activeNotebookTitle: document.getElementById("active-notebook-title"),
    activeNotebookId: document.getElementById("active-notebook-id"),
    modeMixBtn: document.getElementById("mode-mix-btn"),
    modeNaiveBtn: document.getElementById("mode-naive-btn"),
    chatModelSelect: document.getElementById("chat-model-select"),
    clearHistoryBtn: document.getElementById("clear-history-btn"),
    chatMessages: document.getElementById("chat-messages"),
    chatForm: document.getElementById("chat-form"),
    questionInput: document.getElementById("question-input"),
    sendBtn: document.getElementById("send-btn"),
    streamStatus: document.getElementById("stream-status"),
    tabSourcesBtn: document.getElementById("tab-sources-btn"),
    tabGraphBtn: document.getElementById("tab-graph-btn"),
    sourcesCountBadge: document.getElementById("sources-count-badge"),
    graphCountBadge: document.getElementById("graph-count-badge"),
    sourcesPanel: document.getElementById("sources-panel"),
    graphPanel: document.getElementById("graph-panel"),
    toastContainer: document.getElementById("toast-container"),
  };
}

async function bootstrap() {
  const elements = gatherElements();
  const notify = createToastNotifier(elements.toastContainer);

  const savedMode = localStorage.getItem(STORAGE_MODE_KEY);
  const savedModel = localStorage.getItem(STORAGE_MODEL_KEY);
  const state = {
    notebooks: [],
    documents: [],
    activeNotebookId: null,
    activeNotebook: null,
    mode: savedMode === "naive" ? "naive" : "mix",
    chatModel: savedModel || "",
    busyUploading: false,
    streaming: false,
  };

  const populateModelSelect = (defaultModel) => {
    const models = [];
    for (const candidate of [defaultModel, ...SUGGESTED_CHAT_MODELS]) {
      const name = String(candidate ?? "").trim();
      if (name && !models.includes(name)) {
        models.push(name);
      }
    }
    elements.chatModelSelect.innerHTML = "";
    for (const name of models) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name === defaultModel ? `${name} (.env)` : name;
      elements.chatModelSelect.appendChild(option);
    }
    const chosen = savedModel && models.includes(savedModel) ? savedModel : defaultModel || models[0] || "";
    state.chatModel = chosen;
    if (chosen) {
      elements.chatModelSelect.value = chosen;
    }
  };

  elements.chatModelSelect.addEventListener("change", () => {
    const nextModel = elements.chatModelSelect.value;
    state.chatModel = nextModel;
    localStorage.setItem(STORAGE_MODEL_KEY, nextModel);
    notify(`Đã chuyển model trả lời sang ${nextModel}.`, "info");
  });

  const setMode = (nextMode) => {
    state.mode = nextMode === "naive" ? "naive" : "mix";
    localStorage.setItem(STORAGE_MODE_KEY, state.mode);
  };

  let docs = null;
  const chat = createChatController({
    state,
    elements,
    notify,
    setMode,
    onStreamingChanged: () => {
      docs?.syncBusyUI();
    },
  });
  docs = createDocumentsController({
    state,
    elements,
    notify,
    onNotebookSelected: async (notebook) => {
      if (notebook) {
        await chat.loadHistory(notebook.notebook_id);
      } else {
        chat.clearView();
      }
    },
    onDocumentsChanged: () => {},
    onBusyChanged: () => {
      chat.updateComposerAvailability();
    },
  });

  chat.init();
  docs.init();

  try {
    const health = await getHealth();
    if (!savedMode && (health.default_mode === "mix" || health.default_mode === "naive")) {
      setMode(health.default_mode);
      chat.syncModeUI();
    }
    elements.healthMeta.textContent = `Extract: ${health.extract_model} • Chat: ${health.chat_model} • Embed: ${health.embedding_model}`;
    elements.uploadHint.textContent = `.pdf, .md, .txt ≤ ${health.max_upload_mb} MB`;
    populateModelSelect(health.chat_model);

    if (health.api_key_configured) {
      elements.apiStatusBadge.textContent = "Sẵn sàng";
      elements.apiStatusBadge.className = "status-badge status-ok";
      elements.apiWarningBanner.classList.add("hidden");
    } else {
      elements.apiStatusBadge.textContent = "Thiếu API key";
      elements.apiStatusBadge.className = "status-badge status-warn";
      elements.apiWarningBanner.classList.remove("hidden");
    }
  } catch (err) {
    elements.apiStatusBadge.textContent = "Mất kết nối";
    elements.apiStatusBadge.className = "status-badge status-warn";
    elements.healthMeta.textContent = "Không đọc được /healthz";
    notify(err.message || "Không thể kết nối server.", "error");
  }

  try {
    await docs.refreshNotebooks();
  } catch (err) {
    notify(err.message || "Không thể tải danh sách notebook.", "error");
  }
}

document.addEventListener("DOMContentLoaded", bootstrap);
