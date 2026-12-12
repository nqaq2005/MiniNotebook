/**
 * api.js - Centralized API calls for backend communication
 */

function _getApiAuthToken() {
  try { return (localStorage.getItem('mininotebook_api_auth_token') || '').trim(); } catch (e) { return ''; }
}

function _authHeaders(extra = {}) {
  const token = _getApiAuthToken();
  return token ? { ...extra, Authorization: `Bearer ${token}` } : { ...extra };
}

function _formatApiError(data, status) {
  const detail = data?.detail;
  if (typeof detail === 'string' && detail.trim()) return detail;
  if (Array.isArray(detail) && detail.length) {
    return detail.map(d => (typeof d === 'string' ? d : (d?.msg || JSON.stringify(d)))).join('; ');
  }
  return `Server trả về mã lỗi HTTP ${status}`;
}

function _apiError(data, status) {
  const err = new Error(_formatApiError(data, status));
  err.status = status;
  return err;
}

const Api = {
  async getStats() {
    const res = await fetch('/api/stats', { headers: _authHeaders() });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw _apiError(data, res.status);
    return data;
  },

  async getJob(jobId) {
    const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { headers: _authHeaders() });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw _apiError(data, res.status);
    return data;
  },

  async pollJob(jobId, onUpdate, intervalMs = 2000) {
    while (true) {
      await new Promise(resolve => setTimeout(resolve, intervalMs));
      const job = await this.getJob(jobId);
      if (typeof onUpdate === 'function') onUpdate(job);
      if (job.status === 'completed') return job.result || {};
      if (job.status === 'failed') {
        const err = new Error(job.error || 'Tác vụ chạy nền thất bại.');
        err.status = job.status_code || 500;
        throw err;
      }
    }
  },

  async ingestArxiv(query, maxPapers) {
    const res = await fetch('/api/ingest', {
      method: 'POST',
      headers: _authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ query, max_papers: maxPapers })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw _apiError(data, res.status);
    return data;
  },

  async ingestArxivAsync(query, maxPapers, onUpdate) {
    const res = await fetch('/api/ingest/async', {
      method: 'POST',
      headers: _authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ query, max_papers: maxPapers })
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw _apiError(data, res.status);
    if (typeof onUpdate === 'function') onUpdate(data);
    return await this.pollJob(data.job_id, onUpdate);
  },

  async uploadPdf(formData) {
    const res = await fetch('/api/upload', {
      method: 'POST',
      headers: _authHeaders(),
      body: formData
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw _apiError(data, res.status);
    return data;
  },

  async uploadPdfAsync(formData, onUpdate) {
    const res = await fetch('/api/upload/async', {
      method: 'POST',
      headers: _authHeaders(),
      body: formData
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw _apiError(data, res.status);
    if (typeof onUpdate === 'function') onUpdate(data);
    return await this.pollJob(data.job_id, onUpdate);
  },

  async deletePaper(paperId) {
    const encodedPath = String(paperId).split('/').map(encodeURIComponent).join('/');
    const res = await fetch(`/api/papers/${encodedPath}`, {
      method: 'DELETE',
      headers: _authHeaders()
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw _apiError(data, res.status);
    return data;
  },

  async askStream(payload, signal) {
    return await fetch('/api/ask/stream', {
      method: 'POST',
      headers: _authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(payload),
      signal
    });
  }
};

window.Api = Api;
