/**
 * state.js - Centralized application state and storage helpers
 */

const _lsGet = (k, fb = '') => {
  try { return localStorage.getItem(k) || fb; } catch (e) { return fb; }
};

export const globalState = {
  papers: [],
  notebooks: [],
  currentNotebookId: _lsGet('mininotebook_active_notebook', 'default'),
  chatHistory: [],
  lastCitations: [],
  serverConfig: {},
  ragEngine: 'lightrag'
};

window.globalState = globalState;
window.showAllLabels = true;
window.currentLanguage = _lsGet('mininotebook_lang') || _lsGet('scholar_lang') || 'vi';
window.currentIngestTab = 'arxiv';
window.activeController = null;
