/**
 * Quản lý notebooks (switcher popover + modal tạo mới) và nguồn tài liệu (panel + modal upload).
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

const CHECK_ICON_SVG =
  '<svg class="nb-check" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12" /></svg>';

const TRASH_ICON_SVG =
  '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3 6 5 6 21 6" /><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" /><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2" /></svg>';

function getFileExtensionBadge(filename) {
  const lower = String(filename || "").toLowerCase();
  if (lower.endsWith(".pdf")) {
    return { label: "PDF", cls: "file-badge-pdf" };
  }
  if (lower.endsWith(".md") || lower.endsWith(".markdown")) {
    return { label: "MD", cls: "file-badge-md" };
  }
  return { label: "TXT", cls: "file-badge-txt" };
}

export function createDocumentsController({
  state,
  elements,
  notify,
  onNotebookSelected,
  onDocumentsChanged,
  onDocumentsMutated,
  onBusyChanged,
  onClosePopover,
}) {
  let idEditedManually = false;
  let busyTimerId = null;
  let sidebarDragDepth = 0;

  function clearBusyTimer() {
    if (busyTimerId !== null) {
      window.clearInterval(busyTimerId);
      busyTimerId = null;
    }
  }

  function isMutatingLocked() {
    return Boolean(state.busyUploading || state.streaming);
  }

  function updateSourceCounters() {
    const count = state.documents.length;
    const countText = String(count);
    if (elements.sourcesSidebarCount) {
      elements.sourcesSidebarCount.textContent = countText;
    }
    if (elements.railSourcesCount) {
      elements.railSourcesCount.textContent = countText;
    }
    if (elements.mobileSourcesCount) {
      elements.mobileSourcesCount.textContent = countText;
    }
    if (elements.composerSourceCount) {
      elements.composerSourceCount.textContent = state.activeNotebookId
        ? `${count} nguồn`
        : "0 nguồn";
    }
    if (elements.activeNotebookDocCount) {
      if (state.activeNotebookId) {
        elements.activeNotebookDocCount.textContent = `${count} nguồn`;
        elements.activeNotebookDocCount.classList.remove("hidden");
      } else {
        elements.activeNotebookDocCount.textContent = "";
        elements.activeNotebookDocCount.classList.add("hidden");
      }
    }
  }

  function openCreateNotebookModal() {
    if (isMutatingLocked()) {
      return;
    }
    onClosePopover?.();
    elements.createNotebookForm?.reset();
    idEditedManually = false;
    elements.createNotebookModal?.classList.remove("hidden");
    window.setTimeout(() => {
      elements.notebookNameInput?.focus();
    }, 30);
  }

  function closeCreateNotebookModal() {
    elements.createNotebookModal?.classList.add("hidden");
    elements.createNotebookForm?.reset();
    idEditedManually = false;
  }

  function openUploadModal() {
    if (!state.activeNotebookId) {
      notify("Hãy chọn hoặc tạo một notebook trước khi thêm nguồn.", "warn");
      return;
    }
    if (isMutatingLocked()) {
      notify("Vui lòng chờ thao tác hiện tại hoàn tất trước khi thêm nguồn.", "warn");
      return;
    }
    elements.uploadModal?.classList.remove("hidden");
  }

  function closeUploadModal() {
    elements.uploadModal?.classList.add("hidden");
    elements.uploadDropzone?.classList.remove("dragover");
  }

  function renderNotebooks() {
    const { notebookList, openCreateNotebookBtn, activeNotebookTitle } = elements;
    const locked = isMutatingLocked();
    if (openCreateNotebookBtn) {
      openCreateNotebookBtn.disabled = locked;
    }
    if (activeNotebookTitle) {
      activeNotebookTitle.textContent = state.activeNotebook
        ? state.activeNotebook.name
        : "Chưa chọn notebook";
    }
    updateSourceCounters();

    if (!notebookList) {
      return;
    }
    if (!state.notebooks.length) {
      notebookList.innerHTML =
        '<li class="sidebar-empty"><strong>Chưa có notebook nào</strong>Nhấn "+ Mới" để tạo notebook đầu tiên.</li>';
      return;
    }

    notebookList.innerHTML = state.notebooks
      .map((nb) => {
        const isActive = nb.notebook_id === state.activeNotebookId;
        const countLabel = `${nb.document_count ?? 0} nguồn`;
        return `
          <li class="notebook-item ${isActive ? "active" : ""}" data-notebook-id="${escapeHtml(nb.notebook_id)}" role="menuitem">
            ${CHECK_ICON_SVG}
            <div class="nb-info">
              <div class="nb-name" title="${escapeHtml(nb.name)}">${escapeHtml(nb.name)}</div>
              <div class="nb-meta">${escapeHtml(countLabel)}</div>
            </div>
            <button
              type="button"
              class="item-delete-btn delete-notebook-btn"
              data-notebook-id="${escapeHtml(nb.notebook_id)}"
              data-notebook-name="${escapeHtml(nb.name)}"
              title="Xóa notebook"
              aria-label="Xóa notebook ${escapeHtml(nb.name)}"
              ${locked ? "disabled" : ""}
            >${TRASH_ICON_SVG}</button>
          </li>
        `;
      })
      .join("");
  }

  function renderDocuments() {
    const {
      documentList,
      uploadDropzone,
      pickFileBtn,
      openUploadModalBtn,
      railAddSourceBtn,
    } = elements;
    const hasNotebook = Boolean(state.activeNotebookId);
    const locked = isMutatingLocked();

    uploadDropzone?.classList.toggle("disabled", !hasNotebook || locked);
    if (pickFileBtn) {
      pickFileBtn.disabled = !hasNotebook || locked;
    }
    if (openUploadModalBtn) {
      openUploadModalBtn.disabled = !hasNotebook || locked;
    }
    if (railAddSourceBtn) {
      railAddSourceBtn.disabled = !hasNotebook || locked;
    }

    updateSourceCounters();

    if (!documentList) {
      return;
    }
    if (!hasNotebook) {
      documentList.innerHTML =
        '<li class="sidebar-empty"><strong>Chưa chọn notebook</strong>Tạo hoặc chọn một notebook ở góc trên trái.</li>';
      return;
    }

    if (!state.documents.length) {
      documentList.innerHTML =
        '<li class="sidebar-empty"><strong>Chưa có nguồn tài liệu</strong>Nhấn "Thêm nguồn" hoặc kéo thả tệp .pdf, .md, .txt vào đây.</li>';
      return;
    }

    documentList.innerHTML = state.documents
      .map((doc) => {
        const badge = getFileExtensionBadge(doc.filename);
        const parts = [];
        if (doc.page_count !== null && doc.page_count !== undefined) {
          parts.push(`${doc.page_count} tr`);
        }
        parts.push(`${doc.chunk_count} đoạn`);
        return `
          <li class="source-row" data-doc-id="${escapeHtml(doc.doc_id)}">
            <span class="file-badge ${badge.cls}" aria-hidden="true">${badge.label}</span>
            <div class="source-row-main">
              <div class="source-row-title" title="${escapeHtml(doc.filename)}">${escapeHtml(doc.filename)}</div>
              <div class="source-row-meta">${escapeHtml(parts.join(" · "))}</div>
            </div>
            <button
              type="button"
              class="item-delete-btn delete-doc-btn"
              data-doc-id="${escapeHtml(doc.doc_id)}"
              data-doc-name="${escapeHtml(doc.filename)}"
              title="Xóa tài liệu"
              aria-label="Xóa tài liệu ${escapeHtml(doc.filename)}"
              ${locked ? "disabled" : ""}
            >${TRASH_ICON_SVG}</button>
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
    if (uploadStatus) {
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
      closeCreateNotebookModal();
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
    const files = Array.from(fileList || []);
    if (!files.length) {
      return;
    }

    closeUploadModal();
    const targetNotebookId = state.activeNotebookId;

    for (let i = 0; i < files.length; i += 1) {
      const file = files[i];
      setUploadBusy(
        true,
        `Đang nạp (${i + 1}/${files.length}): ${file.name} — đang trích xuất đồ thị…`,
      );
      try {
        const res = await uploadDocument(targetNotebookId, file);
        if (res.status === "skipped") {
          notify(`Bỏ qua "${file.name}" vì trùng nội dung (SHA-256) với tài liệu đã có.`, "warn");
        } else {
          notify(
            `Đã nạp "${res.document.filename}" (${res.document.chunk_count} đoạn).`,
            "success",
          );
        }
      } catch (err) {
        if (err.status === 409) {
          notify(
            `Trùng tên tệp "${file.name}". Hãy xóa bản cũ trước khi tải lên lại.`,
            "warn",
          );
        } else {
          notify(`Lỗi nạp "${file.name}": ${err.message}`, "error");
        }
      }
    }

    setUploadBusy(false);
    if (elements.fileInput) {
      elements.fileInput.value = "";
    }
    try {
      const data = await listNotebooks();
      state.notebooks = data.notebooks || [];
      state.activeNotebook =
        state.notebooks.find((nb) => nb.notebook_id === state.activeNotebookId) || null;
      renderNotebooks();
      if (state.activeNotebookId === targetNotebookId) {
        await refreshDocuments();
        onDocumentsMutated?.(state.documents);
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
    setUploadBusy(true, `Đang xóa "${filename}" và cập nhật đồ thị…`);
    try {
      await deleteDocument(targetNotebookId, docId);
      notify(`Đã xóa "${filename}".`, "success");
      const data = await listNotebooks();
      state.notebooks = data.notebooks || [];
      state.activeNotebook =
        state.notebooks.find((nb) => nb.notebook_id === state.activeNotebookId) || null;
      renderNotebooks();
      if (state.activeNotebookId === targetNotebookId) {
        await refreshDocuments();
        onDocumentsMutated?.(state.documents);
      }
    } catch (err) {
      notify(`Không thể xóa "${filename}": ${err.message}`, "error");
    } finally {
      setUploadBusy(false);
    }
  }

  function init() {
    elements.openCreateNotebookBtn?.addEventListener("click", openCreateNotebookModal);
    elements.closeCreateNotebookBtn?.addEventListener("click", closeCreateNotebookModal);
    elements.cancelCreateNotebookBtn?.addEventListener("click", closeCreateNotebookModal);

    elements.createNotebookModal?.addEventListener("click", (event) => {
      if (event.target === elements.createNotebookModal) {
        closeCreateNotebookModal();
      }
    });

    elements.notebookNameInput?.addEventListener("input", () => {
      if (!idEditedManually && elements.notebookIdInput) {
        const val = elements.notebookNameInput.value.trim();
        elements.notebookIdInput.value = val ? slugifyNotebookId(val) : "";
      }
    });

    elements.notebookIdInput?.addEventListener("input", () => {
      idEditedManually = Boolean(elements.notebookIdInput.value.trim());
    });

    elements.createNotebookForm?.addEventListener("submit", handleCreateNotebook);

    elements.notebookList?.addEventListener("click", (event) => {
      const deleteBtn = event.target.closest(".delete-notebook-btn");
      if (deleteBtn) {
        event.stopPropagation();
        handleDeleteNotebook(deleteBtn.dataset.notebookId, deleteBtn.dataset.notebookName);
        return;
      }
      const item = event.target.closest(".notebook-item");
      if (item) {
        if (item.dataset.notebookId !== state.activeNotebookId) {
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
        onClosePopover?.();
      }
    });

    elements.documentList?.addEventListener("click", (event) => {
      const deleteBtn = event.target.closest(".delete-doc-btn");
      if (deleteBtn) {
        handleDeleteDocument(deleteBtn.dataset.docId, deleteBtn.dataset.docName);
      }
    });

    elements.openUploadModalBtn?.addEventListener("click", openUploadModal);
    elements.railAddSourceBtn?.addEventListener("click", openUploadModal);
    elements.closeUploadModalBtn?.addEventListener("click", closeUploadModal);
    elements.uploadModal?.addEventListener("click", (event) => {
      if (event.target === elements.uploadModal) {
        closeUploadModal();
      }
    });

    elements.pickFileBtn?.addEventListener("click", () => {
      if (!isMutatingLocked()) {
        elements.fileInput?.click();
      }
    });

    elements.fileInput?.addEventListener("change", () => {
      if (elements.fileInput.files?.length) {
        handleUploadFiles(elements.fileInput.files);
      }
    });

    const dz = elements.uploadDropzone;
    if (dz) {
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

    // Kéo thả trực tiếp lên cột Nguồn
    const sidebar = elements.sourcesSidebar;
    const overlay = elements.sidebarDropOverlay;
    if (sidebar && overlay) {
      sidebar.addEventListener("dragenter", (event) => {
        if (!event.dataTransfer?.types?.includes("Files")) {
          return;
        }
        event.preventDefault();
        if (!isMutatingLocked() && state.activeNotebookId) {
          sidebarDragDepth += 1;
          overlay.classList.remove("hidden");
        }
      });
      sidebar.addEventListener("dragover", (event) => {
        if (!event.dataTransfer?.types?.includes("Files")) {
          return;
        }
        event.preventDefault();
      });
      sidebar.addEventListener("dragleave", (event) => {
        if (!event.dataTransfer?.types?.includes("Files")) {
          return;
        }
        sidebarDragDepth = Math.max(0, sidebarDragDepth - 1);
        if (sidebarDragDepth === 0) {
          overlay.classList.add("hidden");
        }
      });
      sidebar.addEventListener("drop", (event) => {
        event.preventDefault();
        sidebarDragDepth = 0;
        overlay.classList.add("hidden");
        if (!isMutatingLocked() && state.activeNotebookId && event.dataTransfer?.files?.length) {
          handleUploadFiles(event.dataTransfer.files);
        }
      });
    }
  }

  return {
    init,
    refreshNotebooks,
    selectNotebook,
    refreshDocuments,
    setUploadBusy,
    syncBusyUI,
    openCreateNotebookModal,
    closeCreateNotebookModal,
    openUploadModal,
    closeUploadModal,
  };
}
