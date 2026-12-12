/**
 * api.js - Centralized API calls for backend communication
 */

function _formatApiError(data, status) {
  const detail = data?.detail;
  if (typeof detail === 'string' && detail.trim()) return detail;
  if (Array.isArray(detail) && detail.length) {
    return detail.map(d => (typeof d === 'string' ? d : (d?.msg || JSON.stringify(d)))).join('; ');
  }
  return `Server trả về mã lỗi HTTP ${status}`;
}

const Api = {
  async getStats() {
    const res = await fetch('/api/stats');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  },

  async ingestArxiv(query, maxPapers) {
    const res = await fetch('/api/ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, max_papers: maxPapers })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(_formatApiError(data, res.status));
    return data;
  },

  async uploadPdf(formData) {
    const res = await fetch('/api/upload', {
      method: 'POST',
      body: formData
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(_formatApiError(data, res.status));
    return data;
  },

  async deletePaper(paperId) {
    const encodedPath = String(paperId).split('/').map(encodeURIComponent).join('/');
    const res = await fetch(`/api/papers/${encodedPath}`, {
      method: 'DELETE'
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(_formatApiError(data, res.status));
    return data;
  },

  async askStream(payload, signal) {
    return await fetch('/api/ask/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      signal
    });
  }
};

window.Api = Api;
