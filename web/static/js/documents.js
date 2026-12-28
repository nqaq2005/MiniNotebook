/**
 * Quản lý notebooks và tải lên / xóa tài liệu ở thanh bên trái.
 */

import {
  createNotebook,
  deleteDocument,
  deleteNotebook,
  escapeHtml,
  listDocuments,
  listNotebooks,
  slugifyNotebookId,
  uploadDocument,
} from "./api.js";

const STORAGE_NOTEBOOK_KEY = "mininotebook.activeNotebookId";

export function createDocumentsController({
  state,
  elements,
  notify,
  onNotebookSelected,
  onDocumentsChanged,
  onBusyChanged,
}) {
  let idEditedManually = false;
  let busyTimerId = null;

  function clearBusyTimer() {
    if (busyTimerId !== null) {
      window.clearInterval(busyTimerId);
      busyTimerId = null;
    }
  }

  function isMutatingLocked() {
    return Boolean(state.busyUploading || state.streaming);
  }

  function renderNotebooks() {
    const { notebookList, toggleCreateNotebookBtn } = elements;
    const locked = isMutatingLocked();
    if (toggleCreateNotebookBtn) {
      toggleCreateNotebookBtn.disabled = locked;
    }
    if (!state.notebooks.length) {
      notebookList.innerHTML =
        '<li class="empty-list">Chưa có notebook nào. Nhấn "+ Tạo mới" để bắt đầu.</li>';
      return;
    }

    notebookList.innerHTML = state.notebooks
      .map((nb) => {
        const isActive = nb.notebook_id === state.activeNotebookId;
        const countLabel = `${nb.document_count ?? 0} tài liệu`;
        return `
          <li class="notebook-item ${isActive ? "active" : ""}" data-notebook-id="${escapeHtml(nb.notebook_id)}">
            <div class="item-main">
              <div class="item-title" title="${escapeHtml(nb.name)}">${escapeHtml(nb.name)}</div>
              <div class="item-meta">${escapeHtml(nb.notebook_id)} • ${escapeHtml(countLabel)}</div>
            </div>
            <button
              type="button"
              class="icon-btn delete-notebook-btn"
              data-notebook-id="${escapeHtml(nb.notebook_id)}"
              data-notebook-name="${escapeHtml(nb.name)}"
              title="Xóa notebook"
              ${locked ? "disabled" : ""}
            >Xóa</button>
          </li>
        `;
      })
      .join("");
  }

  function renderDocuments() {
    const { documentList, uploadDropzone, pickFileBtn } = elements;
    const hasNotebook = Boolean(state.activeNotebookId);
    const locked = isMutatingLocked();
    uploadDropzone.classList.toggle("disabled", !hasNotebook || locked);
    pickFileBtn.disabled = !hasNotebook || locked;

    if (!hasNotebook) {
      documentList.innerHTML = '<li class="empty-list">Chọn một notebook để xem tài liệu.</li>';
      return;
    }

    if (!state.documents.length) {
      documentList.innerHTML =
        '<li class="empty-list">Notebook chưa có tài liệu. Tải lên tệp .pdf, .md hoặc .txt.</li>';
      return;
    }

    documentList.innerHTML = state.documents
      .map((doc) => {
        const parts = [];
        if (doc.page_count !== null && doc.page_count !== undefined) {
          parts.push(`${doc.page_count} trang`);
        }
        parts.push(`${doc.chunk_count} chunk`);
        return `
          <li class="doc-item" data-doc-id="${escapeHtml(doc.doc_id)}">
            <div class="item-main">
              <div class="item-title" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</div>
              <div class="item-meta">${escapeHtml(parts.join(" • "))}</div>
            </div>
            <button
              type="button"
              class="icon-btn delete-doc-btn"
              data-doc-id="${escapeHtml(doc.doc_id)}"
              data-doc-name="${escapeHtml(doc.filename)}"
              title="Xóa tài liệu"
              ${locked ? "disabled" : ""}
            >Xóa</button>
          </li>
        `;
      })
      .join("");
  }

  function syncBusyUI() {
    renderNotebooks();
    renderDocuments();
  }

  function setUploadBusy(busy, message = "") {
    state.busyUploading = busy;
    clearBusyTimer();
    const { uploadStatus } = elements;
    if (busy && message) {
      const startedAt = Date.now();
      const updateStatusText = () => {
        const elapsedSec = Math.floor((Date.now() - startedAt) / 1000);
        uploadStatus.textContent = `${message} (${elapsedSec}s)`;
      };
      updateStatusText();
      uploadStatus.classList.remove("hidden");
      busyTimerId = window.setInterval(updateStatusText, 1000);
    } else {
      uploadStatus.textContent = "";
      uploadStatus.classList.add("hidden");
    }
    syncBusyUI();
    onBusyChanged?.(busy);
  }

  async function refreshDocuments() {
    if (!state.activeNotebookId) {
      state.documents = [];
      renderDocuments();
      onDocumentsChanged?.([]);
      return;
    }
    const data = await listDocuments(state.activeNotebookId);
    state.documents = data.documents || [];
    renderDocuments();
    onDocumentsChanged?.(state.documents);
  }

  async function selectNotebook(notebookId) {
    if (!notebookId) {
      state.activeNotebookId = null;
      state.activeNotebook = null;
      state.documents = [];
      localStorage.removeItem(STORAGE_NOTEBOOK_KEY);
      renderNotebooks();
      renderDocuments();
      await onNotebookSelected?.(null);
      return;
    }

    const found = state.notebooks.find((nb) => nb.notebook_id === notebookId) || null;
    if (!found) {
      await selectNotebook(null);
      return;
    }
    state.activeNotebookId = found.notebook_id;
    state.activeNotebook = found;
    localStorage.setItem(STORAGE_NOTEBOOK_KEY, found.notebook_id);
    renderNotebooks();
    await refreshDocuments();
    await onNotebookSelected?.(found);
  }

  async function refreshNotebooks(preferredNotebookId = null) {
    const data = await listNotebooks();
    state.notebooks = data.notebooks || [];

    const candidateId =
      preferredNotebookId || state.activeNotebookId || localStorage.getItem(STORAGE_NOTEBOOK_KEY);
    const exists = candidateId && state.notebooks.some((nb) => nb.notebook_id === candidateId);

    if (exists) {
      await selectNotebook(candidateId);
    } else if (state.notebooks.length > 0) {
      await selectNotebook(state.notebooks[0].notebook_id);
    } else {
      await selectNotebook(null);
    }
  }

  async function handleCreateNotebook(event) {
    event.preventDefault();
    if (isMutatingLocked()) {
      return;
    }
    const name = elements.notebookNameInput.value.trim();
    const customId = elements.notebookIdInput.value.trim();
    if (!name) {
      notify("Vui lòng nhập tên notebook.", "warn");
      return;
    }
    try {
      const created = await createNotebook(name, customId);
      elements.createNotebookForm.reset();
      elements.createNotebookForm.classList.add("hidden");
      idEditedManually = false;
      notify(`Đã tạo notebook "${created.name}".`, "success");
      await refreshNotebooks(created.notebook_id);
    } catch (err) {
      notify(err.message || "Không thể tạo notebook.", "error");
    }
  }

  async function handleDeleteNotebook(notebookId, name) {
    if (isMutatingLocked()) {
      return;
    }
    const confirmed = window.confirm(
      `Xóa notebook "${name}" (${notebookId})? Toàn bộ tài liệu, đồ thị và lịch sử chat bên trong sẽ bị xóa vĩnh viễn.`,
    );
    if (!confirmed) {
      return;
    }
    try {
      await deleteNotebook(notebookId);
      notify(`Đã xóa notebook "${name}".`, "success");
      const nextPreferred = state.activeNotebookId === notebookId ? null : state.activeNotebookId;
      await refreshNotebooks(nextPreferred);
    } catch (err) {
      notify(err.message || "Không thể xóa notebook.", "error");
    }
  }

  async function handleUploadFiles(fileList) {
    if (!state.activeNotebookId) {
      notify("Hãy chọn hoặc tạo một notebook trước khi tải lên tài liệu.", "warn");
      return;
    }
    if (isMutatingLocked()) {
      notify("Vui lòng chờ thao tác hiện tại hoàn tất trước khi tải lên tài liệu.", "warn");
      return;
    }
    const targetNotebookId = state.activeNotebookId;
    const files = Array.from(fileList || []);
    if (!files.length) {
      return;
    }

    for (let i = 0; i < files.length; i += 1) {
      const file = files[i];
      setUploadBusy(
        true,
        `Đang nạp (${i + 1}/${files.length}): ${file.name} — LightRAG đang trích xuất thực thể & lập chỉ mục đồ thị…`,
      );
      try {
        const res = await uploadDocument(targetNotebookId, file);
        if (res.status === "skipped") {
          notify(`Bỏ qua "${file.name}" vì trùng nội dung (SHA-256) với tài liệu đã có.`, "warn");
        } else {
          notify(
            `Đã nạp "${res.document.filename}" (${res.document.chunk_count} chunk).`,
            "success",
          );
        }
      } catch (err) {
        if (err.status === 409) {
          notify(
            `Trùng tên tệp "${file.name}". Hãy xóa bản cũ trong danh sách trước khi tải lên lại.`,
            "warn",
          );
        } else {
          notify(`Lỗi nạp "${file.name}": ${err.message}`, "error");
        }
      }
    }

    setUploadBusy(false);
    elements.fileInput.value = "";
    try {
      const data = await listNotebooks();
      state.notebooks = data.notebooks || [];
      state.activeNotebook =
        state.notebooks.find((nb) => nb.notebook_id === state.activeNotebookId) || null;
      renderNotebooks();
      if (state.activeNotebookId === targetNotebookId) {
        await refreshDocuments();
      }
    } catch (err) {
      notify(err.message || "Không thể làm mới danh sách tài liệu.", "error");
    }
  }

  async function handleDeleteDocument(docId, filename) {
    if (!state.activeNotebookId || isMutatingLocked()) {
      return;
    }
    const targetNotebookId = state.activeNotebookId;
    const confirmed = window.confirm(
      `Xóa tài liệu "${filename}" khỏi notebook? LightRAG có thể mất vài giây để cập nhật lại đồ thị.`,
    );
    if (!confirmed) {
      return;
    }
    setUploadBusy(true, `Đang xóa "${filename}" và cập nhật đồ thị LightRAG…`);
    try {
      await deleteDocument(targetNotebookId, docId);
      notify(`Đã xóa "${filename}".`, "success");
      const data = await listNotebooks();
      state.notebooks = data.notebooks || [];
      state.activeNotebook =
        state.notebooks.find((nb) => nb.notebook_id === state.activeNotebookId) || null;
      if (state.activeNotebookId === targetNotebookId) {
        await refreshDocuments();
      }
    } catch (err) {
      notify(`Không thể xóa "${filename}": ${err.message}`, "error");
    } finally {
      setUploadBusy(false);
    }
  }

  function init() {
    elements.toggleCreateNotebookBtn.addEventListener("click", () => {
      elements.createNotebookForm.classList.toggle("hidden");
      if (!elements.createNotebookForm.classList.contains("hidden")) {
        elements.notebookNameInput.focus();
      }
    });

    elements.cancelCreateNotebookBtn.addEventListener("click", () => {
      elements.createNotebookForm.reset();
      elements.createNotebookForm.classList.add("hidden");
      idEditedManually = false;
    });

    elements.notebookNameInput.addEventListener("input", () => {
      if (!idEditedManually) {
        const val = elements.notebookNameInput.value.trim();
        elements.notebookIdInput.value = val ? slugifyNotebookId(val) : "";
      }
    });

    elements.notebookIdInput.addEventListener("input", () => {
      idEditedManually = Boolean(elements.notebookIdInput.value.trim());
    });

    elements.createNotebookForm.addEventListener("submit", handleCreateNotebook);

    elements.notebookList.addEventListener("click", (event) => {
      const deleteBtn = event.target.closest(".delete-notebook-btn");
      if (deleteBtn) {
        event.stopPropagation();
        handleDeleteNotebook(deleteBtn.dataset.notebookId, deleteBtn.dataset.notebookName);
        return;
      }
      const item = event.target.closest(".notebook-item");
      if (item && item.dataset.notebookId !== state.activeNotebookId) {
        if (state.busyUploading) {
          notify(
            "Vui lòng chờ thao tác nạp/xóa tài liệu hiện tại hoàn tất trước khi chuyển notebook.",
            "warn",
          );
          return;
        }
        selectNotebook(item.dataset.notebookId).catch((err) =>
          notify(err.message || "Không thể mở notebook.", "error"),
        );
      }
    });

    elements.documentList.addEventListener("click", (event) => {
      const deleteBtn = event.target.closest(".delete-doc-btn");
      if (deleteBtn) {
        handleDeleteDocument(deleteBtn.dataset.docId, deleteBtn.dataset.docName);
      }
    });

    elements.pickFileBtn.addEventListener("click", () => {
      if (!isMutatingLocked()) {
        elements.fileInput.click();
      }
    });

    elements.fileInput.addEventListener("change", () => {
      if (elements.fileInput.files?.length) {
        handleUploadFiles(elements.fileInput.files);
      }
    });

    const dz = elements.uploadDropzone;
    ["dragenter", "dragover"].forEach((evtName) => {
      dz.addEventListener(evtName, (event) => {
        event.preventDefault();
        if (!isMutatingLocked() && state.activeNotebookId) {
          dz.classList.add("dragover");
        }
      });
    });
    ["dragleave", "drop"].forEach((evtName) => {
      dz.addEventListener(evtName, (event) => {
        event.preventDefault();
        dz.classList.remove("dragover");
      });
    });
    dz.addEventListener("drop", (event) => {
      if (!isMutatingLocked() && state.activeNotebookId && event.dataTransfer?.files?.length) {
        handleUploadFiles(event.dataTransfer.files);
      }
    });
  }

  return {
    init,
    refreshNotebooks,
    selectNotebook,
    refreshDocuments,
    setUploadBusy,
    syncBusyUI,
  };
}
