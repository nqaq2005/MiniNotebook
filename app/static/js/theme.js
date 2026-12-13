/**
 * theme.js - Dark/Light theme switching and state persistence
 */

export const isDark = () => document.documentElement.getAttribute('data-theme') !== 'light';

export function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  try {
    localStorage.setItem('mininotebook_theme', theme);
    localStorage.setItem('scholar_theme', theme);
  } catch (e) {}
  const sun = document.getElementById('icon-theme-sun');
  const moon = document.getElementById('icon-theme-moon');
  if (sun) sun.classList.toggle('hidden', theme !== 'dark');
  if (moon) moon.classList.toggle('hidden', theme === 'dark');
  if (typeof window.styleLangButtons === 'function') window.styleLangButtons();
  if (typeof window.styleIngestTabs === 'function') window.styleIngestTabs(window.currentIngestTab || 'arxiv');
  if (typeof window.renderSettingsControls === 'function') window.renderSettingsControls();
}

export function toggleTheme() {
  applyTheme(isDark() ? 'light' : 'dark');
}

window.isDark = isDark;
window.applyTheme = applyTheme;
window.toggleTheme = toggleTheme;
