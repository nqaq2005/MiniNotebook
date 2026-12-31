/**
 * Client gọi REST + SSE cho MiniNotebook và các hàm tiện ích an toàn HTML.
 */

export class ApiError extends Error {
  constructor(status, message, data = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.data = data;
  }
}

const HTML_ESCAPE_MAP = {
  "&": "&amp;",
  "<": "&lt;",
  ">": "&gt;",
  '"': "&quot;",
  "'": "&#39;",
};

export function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (ch) => HTML_ESCAPE_MAP[ch]);
}

export function slugifyNotebookId(name) {
  const normalized = String(name ?? "")
    .replace(/đ/g, "d")
    .replace(/Đ/g, "D")
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 55)
    .replace(/-+$/g, "");
  return normalized || "notebook";
}

async function parseErrorResponse(response) {
  let detail = `Lỗi HTTP ${response.status}`;
  let data = null;
  try {
    data = await response.json();
    if (data && typeof data.detail === "string") {
      detail = data.detail;
    }
  } catch {
    try {
      const text = await response.text();
      if (text.trim()) {
        detail = text.trim();
      }
    } catch {
      // Giữ thông báo HTTP mặc định.
    }
  }
  return new ApiError(response.status, detail, data);
}

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  return response.json();
}

export function getHealth() {
  return requestJson("/healthz");
}

export function getApiKeyStatus() {
  return requestJson("/api/settings/api-key");
}

export function updateApiKey(apiKey) {
  return requestJson("/api/settings/api-key", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ api_key: apiKey }),
  });
}

export function resetApiKey() {
  return requestJson("/api/settings/api-key", {
    method: "DELETE",
  });
}

export function listNotebooks() {
  return requestJson("/api/notebooks");
}

export function createNotebook(name, notebookId = "") {
  const body = { name };
  if (notebookId && notebookId.trim()) {
    body.notebook_id = notebookId.trim();
  }
  return requestJson("/api/notebooks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function deleteNotebook(notebookId) {
  return requestJson(`/api/notebooks/${encodeURIComponent(notebookId)}`, {
    method: "DELETE",
  });
}

export function getNotebookGraph(notebookId, limit = 150) {
  return requestJson(
    `/api/notebooks/${encodeURIComponent(notebookId)}/graph?limit=${encodeURIComponent(limit)}`,
  );
}

export function listDocuments(notebookId) {
  return requestJson(`/api/notebooks/${encodeURIComponent(notebookId)}/documents`);
}

export async function uploadDocument(notebookId, file) {
  const formData = new FormData();
  formData.append("file", file, file.name);
  const response = await fetch(
    `/api/notebooks/${encodeURIComponent(notebookId)}/documents`,
    {
      method: "POST",
      body: formData,
    },
  );
  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  const payload = await response.json();
  return { httpStatus: response.status, ...payload };
}

export function deleteDocument(notebookId, docId) {
  return requestJson(
    `/api/notebooks/${encodeURIComponent(notebookId)}/documents/${encodeURIComponent(docId)}`,
    { method: "DELETE" },
  );
}

export function getHistory(notebookId) {
  return requestJson(`/api/notebooks/${encodeURIComponent(notebookId)}/history`);
}

export function clearHistory(notebookId) {
  return requestJson(`/api/notebooks/${encodeURIComponent(notebookId)}/history`, {
    method: "DELETE",
  });
}

/**
 * Đọc luồng SSE từ POST /api/notebooks/{id}/ask/stream bằng fetch + ReadableStream.
 */
export async function streamAsk(
  notebookId,
  { question, mode, chatModel = null },
  handlers = {},
  signal = null,
) {
  const payload = { question, mode };
  if (chatModel && chatModel.trim()) {
    payload.chat_model = chatModel.trim();
  }
  const response = await fetch(
    `/api/notebooks/${encodeURIComponent(notebookId)}/ask/stream`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(payload),
      signal,
    },
  );

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }
  if (!response.body) {
    throw new Error("Trình duyệt không hỗ trợ đọc luồng phản hồi (ReadableStream).");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchFrame = (rawFrame) => {
    const lines = rawFrame.split("\n");
    let eventName = "message";
    const dataLines = [];

    for (const line of lines) {
      if (!line || line.startsWith(":")) {
        continue;
      }
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) {
      return;
    }

    let parsed;
    try {
      parsed = JSON.parse(dataLines.join("\n"));
    } catch {
      parsed = { raw: dataLines.join("\n") };
    }

    if (eventName === "status") {
      handlers.onStatus?.(parsed);
    } else if (eventName === "sources") {
      handlers.onSources?.(parsed);
    } else if (eventName === "token") {
      handlers.onToken?.(parsed);
    } else if (eventName === "done") {
      handlers.onDone?.(parsed);
    } else if (eventName === "error") {
      handlers.onError?.(parsed);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      if (frame.trim()) {
        dispatchFrame(frame);
      }
      boundary = buffer.indexOf("\n\n");
    }
  }

  buffer += decoder.decode().replace(/\r\n/g, "\n");
  if (buffer.trim()) {
    dispatchFrame(buffer);
  }
}
