/**
 * Điểm khởi chạy Web UI MiniNotebook (kết nối theme, panel collapse, popover, /healthz,
 * documents.js và chat.js).
 */

import { getApiKeyStatus, getHealth, resetApiKey, updateApiKey } from "./api.js";
import { createChatController } from "./chat.js";
import { createDocumentsController } from "./documents.js";

const STORAGE_MODE_KEY = "mininotebook.queryMode";
const STORAGE_MODEL_KEY = "mininotebook.chatModel";
const STORAGE_THEME_KEY = "mininotebook.theme";
const STORAGE_LEFT_COLLAPSED_KEY = "mininotebook.leftCollapsed";
const STORAGE_RIGHT_COLLAPSED_KEY = "mininotebook.rightCollapsed";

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
    workspace: document.getElementById("workspace"),
    drawerBackdrop: document.getElementById("drawer-backdrop"),
    notebookSwitcherBtn: document.getElementById("notebook-switcher-btn"),
    activeNotebookTitle: document.getElementById("active-notebook-title"),
    activeNotebookDocCount: document.getElementById("active-notebook-doc-count"),
    notebookPopover: document.getElementById("notebook-popover"),
    openCreateNotebookBtn: document.getElementById("open-create-notebook-btn"),
    notebookList: document.getElementById("notebook-list"),
    apiStatusBadge: document.getElementById("api-status-badge"),
    apiStatusText: document.getElementById("api-status-text"),
    apiWarningBanner: document.getElementById("api-warning-banner"),
    openApiKeyFromBannerBtn: document.getElementById("open-api-key-from-banner-btn"),
    themeToggleBtn: document.getElementById("theme-toggle-btn"),
    themeIconSun: document.getElementById("theme-icon-sun"),
    themeIconMoon: document.getElementById("theme-icon-moon"),
    sourcesSidebar: document.getElementById("sources-sidebar"),
    sourcesSidebarCount: document.getElementById("sources-sidebar-count"),
    toggleLeftPaneBtn: document.getElementById("toggle-left-pane-btn"),
    expandLeftPaneBtn: document.getElementById("expand-left-pane-btn"),
    railAddSourceBtn: document.getElementById("rail-add-source-btn"),
    railSourcesCount: document.getElementById("rail-sources-count"),
    openUploadModalBtn: document.getElementById("open-upload-modal-btn"),
    uploadStatus: document.getElementById("upload-status"),
    documentList: document.getElementById("document-list"),
    sidebarDropOverlay: document.getElementById("sidebar-drop-overlay"),
    chatPane: document.getElementById("chat-pane"),
    mobileSourcesBtn: document.getElementById("mobile-sources-btn"),
    mobileSourcesCount: document.getElementById("mobile-sources-count"),
    mobileInspectorBtn: document.getElementById("mobile-inspector-btn"),
    modeMixBtn: document.getElementById("mode-mix-btn"),
    modeNaiveBtn: document.getElementById("mode-naive-btn"),
    chatModelSelect: document.getElementById("chat-model-select"),
    clearHistoryBtn: document.getElementById("clear-history-btn"),
    chatMessages: document.getElementById("chat-messages"),
    chatForm: document.getElementById("chat-form"),
    streamStatus: document.getElementById("stream-status"),
    questionInput: document.getElementById("question-input"),
    composerSourceCount: document.getElementById("composer-source-count"),
    sendBtn: document.getElementById("send-btn"),
    stopBtn: document.getElementById("stop-btn"),
    inspectorPane: document.getElementById("inspector-pane"),
    toggleRightPaneBtn: document.getElementById("toggle-right-pane-btn"),
    expandRightPaneBtn: document.getElementById("expand-right-pane-btn"),
    railTabSourcesBtn: document.getElementById("rail-tab-sources-btn"),
    railSourcesBadge: document.getElementById("rail-sources-badge"),
    railTabGraphBtn: document.getElementById("rail-tab-graph-btn"),
    railGraphBadge: document.getElementById("rail-graph-badge"),
    tabSourcesBtn: document.getElementById("tab-sources-btn"),
    tabGraphBtn: document.getElementById("tab-graph-btn"),
    sourcesCountBadge: document.getElementById("sources-count-badge"),
    graphCountBadge: document.getElementById("graph-count-badge"),
    sourcesPanel: document.getElementById("sources-panel"),
    graphPanel: document.getElementById("graph-panel"),
    createNotebookModal: document.getElementById("create-notebook-modal"),
    closeCreateNotebookBtn: document.getElementById("close-create-notebook-btn"),
    createNotebookForm: document.getElementById("create-notebook-form"),
    notebookNameInput: document.getElementById("notebook-name-input"),
    notebookIdInput: document.getElementById("notebook-id-input"),
    cancelCreateNotebookBtn: document.getElementById("cancel-create-notebook-btn"),
    uploadModal: document.getElementById("upload-modal"),
    closeUploadModalBtn: document.getElementById("close-upload-modal-btn"),
    uploadDropzone: document.getElementById("upload-dropzone"),
    uploadHint: document.getElementById("upload-hint"),
    pickFileBtn: document.getElementById("pick-file-btn"),
    fileInput: document.getElementById("file-input"),
    apiKeyModal: document.getElementById("api-key-modal"),
    closeApiKeyModalBtn: document.getElementById("close-api-key-modal-btn"),
    apiKeyForm: document.getElementById("api-key-form"),
    apiKeySourceBadge: document.getElementById("api-key-source-badge"),
    apiKeyMaskedValue: document.getElementById("api-key-masked-value"),
    apiKeyInput: document.getElementById("api-key-input"),
    toggleApiKeyVisibilityBtn: document.getElementById("toggle-api-key-visibility-btn"),
    apiKeyEyeShow: document.getElementById("api-key-eye-show"),
    apiKeyEyeHide: document.getElementById("api-key-eye-hide"),
    resetApiKeyBtn: document.getElementById("reset-api-key-btn"),
    cancelApiKeyBtn: document.getElementById("cancel-api-key-btn"),
    saveApiKeyBtn: document.getElementById("save-api-key-btn"),
    toastContainer: document.getElementById("toast-container"),
  };
}

function isMobileViewport() {
  return window.innerWidth <= 1024;
}

async function bootstrap() {
  const elements = gatherElements();
  const notify = createToastNotifier(elements.toastContainer);

  // Theme init & toggle
  const applyTheme = (theme) => {
    const resolved = theme === "dark" ? "dark" : "light";
    document.documentElement.dataset.theme = resolved;
    const isDark = resolved === "dark";
    elements.themeIconSun?.classList.toggle("hidden", !isDark);
    elements.themeIconMoon?.classList.toggle("hidden", isDark);
  };

  const savedTheme = localStorage.getItem(STORAGE_THEME_KEY);
  const initialTheme =
    savedTheme === "dark" || savedTheme === "light"
      ? savedTheme
      : document.documentElement.dataset.theme || "light";
  applyTheme(initialTheme);

  elements.themeToggleBtn?.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    localStorage.setItem(STORAGE_THEME_KEY, next);
    applyTheme(next);
  });

  // Panel collapse & mobile drawers
  let leftCollapsed = localStorage.getItem(STORAGE_LEFT_COLLAPSED_KEY) === "1";
  let rightCollapsed = localStorage.getItem(STORAGE_RIGHT_COLLAPSED_KEY) === "1";

  const syncPaneLayout = () => {
    elements.workspace?.classList.toggle("left-collapsed", leftCollapsed);
    elements.workspace?.classList.toggle("right-collapsed", rightCollapsed);
  };
  syncPaneLayout();

  const closeMobileDrawers = () => {
    elements.workspace?.classList.remove("mobile-left-open", "mobile-right-open");
  };

  const setLeftCollapsed = (collapsed) => {
    leftCollapsed = Boolean(collapsed);
    localStorage.setItem(STORAGE_LEFT_COLLAPSED_KEY, leftCollapsed ? "1" : "0");
    syncPaneLayout();
  };

  const setRightCollapsed = (collapsed) => {
    rightCollapsed = Boolean(collapsed);
    localStorage.setItem(STORAGE_RIGHT_COLLAPSED_KEY, rightCollapsed ? "1" : "0");
    syncPaneLayout();
  };

  const ensureInspectorOpen = () => {
    if (isMobileViewport()) {
      elements.workspace?.classList.remove("mobile-left-open");
      elements.workspace?.classList.add("mobile-right-open");
    } else if (rightCollapsed) {
      setRightCollapsed(false);
    }
  };

  elements.toggleLeftPaneBtn?.addEventListener("click", () => setLeftCollapsed(true));
  elements.expandLeftPaneBtn?.addEventListener("click", () => setLeftCollapsed(false));
  elements.toggleRightPaneBtn?.addEventListener("click", () => setRightCollapsed(true));
  elements.expandRightPaneBtn?.addEventListener("click", () => setRightCollapsed(false));

  elements.mobileSourcesBtn?.addEventListener("click", () => {
    elements.workspace?.classList.remove("mobile-right-open");
    elements.workspace?.classList.toggle("mobile-left-open");
  });
  elements.mobileInspectorBtn?.addEventListener("click", () => {
    elements.workspace?.classList.remove("mobile-left-open");
    elements.workspace?.classList.toggle("mobile-right-open");
  });
  elements.drawerBackdrop?.addEventListener("click", closeMobileDrawers);

  // Notebook switcher popover
  const setPopoverOpen = (open) => {
    const isOpen = Boolean(open);
    elements.notebookPopover?.classList.toggle("hidden", !isOpen);
    elements.notebookSwitcherBtn?.setAttribute("aria-expanded", String(isOpen));
  };

  elements.notebookSwitcherBtn?.addEventListener("click", (event) => {
    event.stopPropagation();
    const isCurrentlyHidden = elements.notebookPopover?.classList.contains("hidden");
    setPopoverOpen(isCurrentlyHidden);
  });

  document.addEventListener("click", (event) => {
    if (
      elements.notebookPopover &&
      !elements.notebookPopover.classList.contains("hidden") &&
      !elements.notebookPopover.contains(event.target) &&
      !elements.notebookSwitcherBtn?.contains(event.target)
    ) {
      setPopoverOpen(false);
    }
  });

  // Shared app state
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
    const chosen =
      savedModel && models.includes(savedModel) ? savedModel : defaultModel || models[0] || "";
    state.chatModel = chosen;
    if (chosen) {
      elements.chatModelSelect.value = chosen;
    }
    elements.chatModelSelect.classList.toggle("hidden", models.length === 0);
  };

  elements.chatModelSelect?.addEventListener("change", () => {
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
    onEnsureInspectorOpen: ensureInspectorOpen,
    onOpenCreateNotebook: () => docs?.openCreateNotebookModal(),
    onOpenUploadModal: () => docs?.openUploadModal(),
  });

  docs = createDocumentsController({
    state,
    elements,
    notify,
    onNotebookSelected: async (notebook) => {
      closeMobileDrawers();
      if (notebook) {
        await chat.loadHistory(notebook.notebook_id);
      } else {
        chat.clearView();
      }
    },
    onDocumentsChanged: () => {
      chat.refreshEmptyState();
    },
    onDocumentsMutated: () => {
      chat.refreshNotebookGraph();
    },
    onBusyChanged: () => {
      chat.updateComposerAvailability();
    },
    onClosePopover: () => setPopoverOpen(false),
  });

  elements.railTabSourcesBtn?.addEventListener("click", () => {
    chat.switchInspectorTab("sources");
    setRightCollapsed(false);
  });
  elements.railTabGraphBtn?.addEventListener("click", () => {
    chat.switchInspectorTab("graph");
    setRightCollapsed(false);
  });

  // API Key modal state (never persisted in browser storage)
  let apiKeyState = {
    configured: false,
    source: "none",
    masked_key: null,
    has_env_default: false,
  };
  let modelTooltip = "";

  const syncApiKeyUI = (status) => {
    apiKeyState = {
      configured: Boolean(status?.configured),
      source: status?.source || (status?.configured ? "env" : "none"),
      masked_key: status?.masked_key || null,
      has_env_default: Boolean(status?.has_env_default),
    };

    if (apiKeyState.source === "override") {
      elements.apiStatusText.textContent = "API Key (tạm)";
      elements.apiStatusBadge.className = "status-pill status-ok";
    } else if (apiKeyState.source === "env") {
      elements.apiStatusText.textContent = "Sẵn sàng";
      elements.apiStatusBadge.className = "status-pill status-ok";
    } else {
      elements.apiStatusText.textContent = "Thiếu API key";
      elements.apiStatusBadge.className = "status-pill status-warn";
    }

    const baseTitle = "Bấm để xem hoặc đổi Gemini API Key (chỉ trong phiên chạy hiện tại)";
    elements.apiStatusBadge.title = modelTooltip ? `${baseTitle}\n${modelTooltip}` : baseTitle;
    elements.apiWarningBanner.classList.toggle("hidden", apiKeyState.configured);

    if (elements.apiKeySourceBadge) {
      if (apiKeyState.source === "override") {
        elements.apiKeySourceBadge.textContent = "Ghi đè phiên này";
        elements.apiKeySourceBadge.className = "api-key-source-badge source-override";
      } else if (apiKeyState.source === "env") {
        elements.apiKeySourceBadge.textContent = "Mặc định (.env)";
        elements.apiKeySourceBadge.className = "api-key-source-badge source-env";
      } else {
        elements.apiKeySourceBadge.textContent = "Chưa cấu hình";
        elements.apiKeySourceBadge.className = "api-key-source-badge source-none";
      }
    }
    if (elements.apiKeyMaskedValue) {
      elements.apiKeyMaskedValue.textContent = apiKeyState.masked_key || "Chưa có khóa";
    }
    if (elements.resetApiKeyBtn) {
      const showReset = apiKeyState.source === "override";
      elements.resetApiKeyBtn.classList.toggle("hidden", !showReset);
      elements.resetApiKeyBtn.textContent = apiKeyState.has_env_default
        ? "Dùng lại .env"
        : "Xóa key tạm";
    }
  };

  const setApiKeyVisibility = (visible) => {
    const show = Boolean(visible);
    if (elements.apiKeyInput) {
      elements.apiKeyInput.type = show ? "text" : "password";
    }
    elements.apiKeyEyeShow?.classList.toggle("hidden", show);
    elements.apiKeyEyeHide?.classList.toggle("hidden", !show);
    elements.toggleApiKeyVisibilityBtn?.setAttribute(
      "aria-label",
      show ? "Ẩn API key" : "Hiện API key",
    );
  };

  const closeApiKeyModal = () => {
    elements.apiKeyModal?.classList.add("hidden");
    if (elements.apiKeyInput) {
      elements.apiKeyInput.value = "";
    }
    setApiKeyVisibility(false);
  };

  const openApiKeyModal = async () => {
    setPopoverOpen(false);
    if (elements.apiKeyInput) {
      elements.apiKeyInput.value = "";
    }
    setApiKeyVisibility(false);
    elements.apiKeyModal?.classList.remove("hidden");
    elements.apiKeyInput?.focus();
    try {
      const status = await getApiKeyStatus();
      syncApiKeyUI(status);
    } catch (err) {
      notify(err.message || "Không thể đọc trạng thái API key.", "error");
    }
  };

  elements.apiStatusBadge?.addEventListener("click", openApiKeyModal);
  elements.openApiKeyFromBannerBtn?.addEventListener("click", openApiKeyModal);
  elements.closeApiKeyModalBtn?.addEventListener("click", closeApiKeyModal);
  elements.cancelApiKeyBtn?.addEventListener("click", closeApiKeyModal);
  elements.apiKeyModal?.addEventListener("click", (event) => {
    if (event.target === elements.apiKeyModal) {
      closeApiKeyModal();
    }
  });
  elements.toggleApiKeyVisibilityBtn?.addEventListener("click", () => {
    const isHidden = elements.apiKeyInput?.type !== "text";
    setApiKeyVisibility(isHidden);
    elements.apiKeyInput?.focus();
  });

  elements.apiKeyForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const raw = (elements.apiKeyInput?.value || "").trim();
    if (!raw) {
      notify("Vui lòng nhập Gemini API key.", "warn");
      elements.apiKeyInput?.focus();
      return;
    }
    if (elements.saveApiKeyBtn) {
      elements.saveApiKeyBtn.disabled = true;
    }
    if (elements.resetApiKeyBtn) {
      elements.resetApiKeyBtn.disabled = true;
    }
    try {
      const updated = await updateApiKey(raw);
      syncApiKeyUI(updated);
      closeApiKeyModal();
      notify(
        updated.source === "override"
          ? "Đã áp dụng Gemini API key cho phiên hiện tại."
          : "API key trùng với mặc định trong .env.",
        "success",
      );
    } catch (err) {
      notify(err.message || "Không thể cập nhật API key.", "error");
    } finally {
      if (elements.saveApiKeyBtn) {
        elements.saveApiKeyBtn.disabled = false;
      }
      if (elements.resetApiKeyBtn) {
        elements.resetApiKeyBtn.disabled = false;
      }
    }
  });

  elements.resetApiKeyBtn?.addEventListener("click", async () => {
    if (elements.saveApiKeyBtn) {
      elements.saveApiKeyBtn.disabled = true;
    }
    if (elements.resetApiKeyBtn) {
      elements.resetApiKeyBtn.disabled = true;
    }
    try {
      const updated = await resetApiKey();
      syncApiKeyUI(updated);
      closeApiKeyModal();
      notify(
        updated.configured
          ? "Đã khôi phục Gemini API key mặc định từ .env."
          : "Đã xóa API key tạm của phiên này.",
        "info",
      );
    } catch (err) {
      notify(err.message || "Không thể khôi phục API key.", "error");
    } finally {
      if (elements.saveApiKeyBtn) {
        elements.saveApiKeyBtn.disabled = false;
      }
      if (elements.resetApiKeyBtn) {
        elements.resetApiKeyBtn.disabled = false;
      }
    }
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      setPopoverOpen(false);
      docs.closeCreateNotebookModal();
      docs.closeUploadModal();
      closeApiKeyModal();
      closeMobileDrawers();
    }
  });

  chat.init();
  docs.init();

  try {
    const health = await getHealth();
    if (!savedMode && (health.default_mode === "mix" || health.default_mode === "naive")) {
      setMode(health.default_mode);
      chat.syncModeUI();
    }
    modelTooltip = `Extract: ${health.extract_model} • Chat: ${health.chat_model} • Embed: ${health.embedding_model}`;
    elements.uploadHint.textContent = `Hỗ trợ .pdf, .md, .txt ≤ ${health.max_upload_mb} MB`;
    populateModelSelect(health.chat_model);

    syncApiKeyUI({
      configured: Boolean(health.api_key_configured),
      source: health.api_key_source || (health.api_key_configured ? "env" : "none"),
      masked_key: health.api_key_masked || null,
      has_env_default: Boolean(health.api_key_has_env_default),
    });
  } catch (err) {
    elements.apiStatusText.textContent = "Mất kết nối";
    elements.apiStatusBadge.className = "status-pill status-warn";
    elements.apiStatusBadge.title = "Không đọc được /healthz";
    notify(err.message || "Không thể kết nối server.", "error");
  }

  try {
    await docs.refreshNotebooks();
  } catch (err) {
    notify(err.message || "Không thể tải danh sách notebook.", "error");
  }
}

document.addEventListener("DOMContentLoaded", bootstrap);
