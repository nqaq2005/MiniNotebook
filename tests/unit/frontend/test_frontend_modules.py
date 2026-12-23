import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import server as srv
from tests.helpers import REPO_ROOT


def test_b01_frontend_js_loads_cleanly_and_b09_dom_citations():
    """B01 & B09: All frontend ES modules import cleanly, and DOM citation rendering preserves code & >."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not installed")

    js_script = r"""
    import { pathToFileURL } from 'node:url';
    class FakeNode {
      constructor(type, tag = '') {
        this.nodeType = type; this.tagName = tag.toUpperCase();
        this.childNodes = []; this.parentNode = null; this.attributes = {};
        this._text = '';
      }
      get parentElement() { return this.parentNode && this.parentNode.nodeType === 1 ? this.parentNode : null; }
      appendChild(c) {
        if (c.nodeType === 11) { c.childNodes.slice().forEach(x => this.appendChild(x)); return c; }
        c.parentNode = this; this.childNodes.push(c); return c;
      }
      replaceChild(newC, oldC) {
        const i = this.childNodes.indexOf(oldC);
        if (i < 0) return oldC;
        const arr = newC.nodeType === 11 ? newC.childNodes.slice() : [newC];
        arr.forEach(x => { x.parentNode = this; });
        this.childNodes.splice(i, 1, ...arr);
        oldC.parentNode = null; return oldC;
      }
      setAttribute(k, v) { this.attributes[k] = String(v); }
      getAttribute(k) { return this.attributes[k] ?? null; }
      set className(v) { this.setAttribute('class', v); }
      get className() { return this.attributes['class'] || ''; }
      set textContent(v) { this._text = String(v); this.childNodes = []; }
      get textContent() { return this.nodeType === 3 ? this._text : this.childNodes.map(c => c.textContent).join(''); }
      set nodeValue(v) { this._text = String(v); }
      get nodeValue() { return this._text; }
      closest(sel) {
        const parts = sel.split(',').map(s => s.trim().toLowerCase());
        let cur = this;
        while (cur && cur.nodeType === 1) {
          const t = cur.tagName.toLowerCase();
          const cls = (cur.attributes['class'] || '').split(/\s+/);
          for (const p of parts) {
            if (p.startsWith('.') ? cls.includes(p.slice(1)) : t === p) return cur;
          }
          cur = cur.parentElement;
        }
        return null;
      }
      set innerHTML(html) {
        this.childNodes = [];
        const tokens = html.split(/(<[^>]+>)/g).filter(Boolean);
        let cur = this;
        for (const tok of tokens) {
          if (tok.startsWith('</')) { if (cur.parentNode) cur = cur.parentNode; }
          else if (tok.startsWith('<')) {
            const m = tok.match(/^<([a-z0-9]+)/i);
            const el = new FakeNode(1, m ? m[1] : 'div');
            cur.appendChild(el);
            if (!tok.endsWith('/>')) cur = el;
          } else {
            const txt = new FakeNode(3);
            txt._text = tok.replace(/&gt;/g, '>').replace(/&lt;/g, '<').replace(/&amp;/g, '&');
            cur.appendChild(txt);
          }
        }
      }
      get innerHTML() {
        const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        const escAttr = s => esc(s).replace(/"/g, '&quot;');
        return this.childNodes.map(c => {
          if (c.nodeType === 3) return esc(c._text);
          const attrs = Object.entries(c.attributes).map(([k, v]) => ` ${k}="${escAttr(v)}"`).join('');
          return `<${c.tagName.toLowerCase()}${attrs}>${c.innerHTML}</${c.tagName.toLowerCase()}>`;
        }).join('');
      }
    }
    globalThis.window = globalThis;
globalThis.addEventListener = () => {};
    globalThis.localStorage = { getItem: () => null, setItem: () => {} };
    globalThis.sessionStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
    globalThis.MutationObserver = class { observe() {} };
    globalThis.Element = FakeNode;
    globalThis.NodeFilter = { SHOW_TEXT: 4 };
    globalThis.requestAnimationFrame = () => {};
    globalThis.document = {
      documentElement: { getAttribute: () => 'dark', setAttribute: () => {} },
      addEventListener: () => {},
      querySelectorAll: () => [],
      querySelector: () => null,
      getElementById: () => null,
      body: { appendChild: () => {} },
      createElement: tag => new FakeNode(1, tag),
      createTextNode: t => { const n = new FakeNode(3); n._text = String(t); return n; },
      createDocumentFragment: () => new FakeNode(11),
      createTreeWalker: (root) => {
        const list = [];
        (function walk(n) {
          if (n.nodeType === 3) list.push(n);
          (n.childNodes || []).forEach(walk);
        })(root);
        let i = 0;
        return { nextNode: () => (i < list.length ? list[i++] : null) };
      }
    };
    await import(pathToFileURL('app/static/js/main.js').href);
    globalThis.globalState.papers = [{ paper_id: '2305.14314' }, { paper_id: '2106.09685' }];
    const out = globalThis.formatInlineCitations(
      '<p>See <code>arr[0: 10]</code> and [2305.14314: 3. Method &gt; 3.2 [CLS] Loss, p.4; 2106.09685: 2 Intro, p.1].</p>'
    );
    console.log(JSON.stringify({
      hasGetActive: typeof globalThis.getActiveLlmConfig === 'function',
      hasNotebooks: typeof globalThis.selectNotebook === 'function',
      escapedAttr: globalThis.escapeAttr('a & <b> "c"'),
      out
    }));
    """
    proc = subprocess.run(
        [node, "--input-type=module", "-e", js_script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node ESM failed: {proc.stderr}"
    res = json.loads(proc.stdout.strip())
    assert res["hasGetActive"] is True
    assert res["hasNotebooks"] is True
    assert res["escapedAttr"] == "a &amp; &lt;b&gt; &quot;c&quot;"
    html_out = res["out"]
    assert "<code>arr[0: 10]</code>" in html_out
    assert "&amp;gt;" not in html_out
    assert 'title="2305.14314 • 3. Method &gt; 3.2 [CLS] Loss, p.4"' in html_out
    assert 'data-paper-id="2106.09685"' in html_out


def test_airgapped_offline_css_and_markdown_fallback():
    """Air-gapped offline UI: offline-utilities.css exists and markdown-fallback.js renders GFM & blocks XSS without CDN."""
    html_text = Path("app/index.html").read_text(encoding="utf-8")
    assert "/static/css/offline-utilities.css" in html_text
    assert 'href="/static/img/favicon.svg"' in html_text
    assert 'href="/static/img/site.webmanifest"' in html_text
    assert 'type="module"' in html_text

    client = TestClient(srv.app)
    assert client.get("/static/img/favicon.svg").status_code == 200
    assert client.get("/static/img/site.webmanifest").status_code == 200

    css_text = Path("app/static/css/offline-utilities.css").read_text(encoding="utf-8")
    for cls in (".hidden", ".flex", ".grid", ".fixed", ".inset-0"):
        assert cls in css_text

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not installed")

    script = r"""
    import { pathToFileURL } from 'node:url';
    globalThis.window = { marked: undefined, DOMPurify: undefined };
    const mod = await import(pathToFileURL('app/static/js/markdown-fallback.js').href);
    const md = [
      '# Title',
      '',
      '| Model | Score |',
      '| --- | --- |',
      '| QLoRA | **92.1** |',
      '',
      '```python',
      'x = arr[0: 10]',
      '```',
      '',
      '<script>alert(1)</script>',
      '<img src=x onerror=alert(1)>',
      '[bad](javascript:alert(1)) [ok](https://arxiv.org/abs/2305.14314)'
    ].join('\n');
    const out = mod.renderSafeMarkdown(md);
    console.log(out);
    """
    proc = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    rendered = proc.stdout
    assert "<h1>Title</h1>" in rendered
    assert "<table><thead><tr><th>Model</th><th>Score</th></tr></thead>" in rendered
    assert "<strong>92.1</strong>" in rendered
    assert "<pre><code>x = arr[0: 10]</code></pre>" in rendered
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered
    assert "onerror=alert" not in rendered or "&lt;img" in rendered
    assert "javascript:alert" not in rendered
    assert 'href="https://arxiv.org/abs/2305.14314"' in rendered


def test_frontend_offline_4backticks_responsive_hidden_and_connection_badge():
    """Offline markdown handles 4+ backticks without hanging; .hidden has no !important; top-bar badge shows provider + model."""
    css = Path("app/static/css/offline-utilities.css").read_text(encoding="utf-8")
    assert ".hidden { display: none; }" in css
    assert ".hidden { display: none !important; }" not in css

    html = Path("app/index.html").read_text(encoding="utf-8")
    assert 'onclick="openSettingsModal()"' in html

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not installed")

    js = r"""
    import { pathToFileURL } from 'node:url';
    globalThis.window = { marked: undefined, DOMPurify: undefined };
    const { fallbackMarkdownToHtml } = await import(pathToFileURL('app/static/js/markdown-fallback.js').href);
    const out = fallbackMarkdownToHtml('````python\nx = 1\n````\n\nNormal line');
    if (!out.includes('<pre><code>x = 1</code></pre>') || !out.includes('Normal line')) {
      throw new Error('Unexpected output: ' + out);
    }
    console.log('OK');
    """
    proc = subprocess.run([node, "--input-type=module", "-e", js], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_frontend_v18_fixes_and_colab_notebook_checks():
    """Verify CSS ordering, linear fallbackMarkdown, markdown save failure, notebook button & i18n skip, badge update, and Colab notebook."""
    css = Path("app/static/css/offline-utilities.css").read_text(encoding="utf-8")
    assert css.index(".flex {") < css.index(".hidden {") < css.index("@media (min-width: 640px)")

    node = shutil.which("node")
    if node is not None:
        js = r"""
        import assert from 'node:assert/strict';
        import { pathToFileURL } from 'node:url';
        const lsMap = new Map();
        globalThis.window = globalThis;
        globalThis.addEventListener = () => {};
        globalThis.localStorage = {
          getItem: k => lsMap.get(k) ?? null,
          setItem: (k, v) => { if (globalThis._failSave) throw new Error('QuotaExceeded'); lsMap.set(k, v); }
        };
        globalThis.sessionStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
        globalThis.MutationObserver = class { observe() {} };
        globalThis.Element = class {};
        globalThis.NodeFilter = { SHOW_TEXT: 4 };
        const fakeEls = new Map();
        const mkEl = (id, val = '') => ({
          id, value: val, textContent: '', innerHTML: '', style: {}, attributes: {}, dataset: {},
          classList: { add() {}, remove() {}, toggle() {} },
          addEventListener() {}, setAttribute(k, v) { this.attributes[k] = String(v); },
          getAttribute(k) { return this.attributes[k] ?? null; },
          closest() { return this; }, querySelectorAll() { return []; }
        });
        ['cfg-provider','cfg-model','cfg-base-url','cfg-reasoning','cfg-api-key','llm-status-badge','llm-dot','md-textarea'].forEach(id => fakeEls.set(id, mkEl(id)));
        globalThis.document = {
          documentElement: { getAttribute: () => 'dark', setAttribute: () => {} },
          addEventListener: () => {},
          querySelectorAll: () => [],
          querySelector: () => null,
          getElementById: id => fakeEls.get(id) || null,
          body: { appendChild: () => {} },
          createElement: () => mkEl('tmp')
        };
        const { fallbackMarkdownToHtml } = await import(pathToFileURL('app/static/js/markdown-fallback.js').href);
        const t0 = performance.now();
        const adv = fallbackMarkdownToHtml('['.repeat(32000));
        assert.ok(performance.now() - t0 < 300, 'Quadratic backtracking regression');
        assert.ok(adv.includes('['));
        const starLink = fallbackMarkdownToHtml('[lab](https://example.com/*foo*bar)');
        assert.ok(starLink.includes('href="https://example.com/*foo*bar"'), starLink);

        await import(pathToFileURL('app/static/js/ui.js').href);
        globalThis.globalState = { serverConfig: { llm_configured: true, llm_provider: 'custom', llm_base_url: 'https://old.example/v1' } };
        fakeEls.get('cfg-provider').value = 'custom';
        fakeEls.get('cfg-base-url').value = '';
        globalThis.updateLlmStatusBadge();
        assert.equal(fakeEls.get('llm-status-badge').textContent, 'Extractive Mode');

        const mdMod = await import(pathToFileURL('app/static/js/markdown-editor.js').href);
        mdMod.initMarkdownEditor();
        fakeEls.get('md-textarea').value = 'unsaved edit';
        globalThis.handleMarkdownInput();
        globalThis._failSave = true;
        assert.equal(mdMod.flushPendingMarkdownSave(), false);
        globalThis._failSave = false;
        assert.equal(mdMod.flushPendingMarkdownSave(), true);
        """
        proc = subprocess.run([node, "--input-type=module", "-e", js], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr

    nb = json.loads(Path("notebooks/MiniNotebook_Colab.ipynb").read_text(encoding="utf-8"))
    nb_src = "\n".join("".join(c.get("source") or []) for c in nb.get("cells") or [])
    assert "userdata.get(" in nb_src
    assert "check=True" in nb_src
    assert '"API_AUTH_TOKEN": resolved_token' in nb_src
    assert "Server Auth Token (paste into Settings" not in nb_src
    assert "OLLAMA_VLM_MODEL" in nb_src
    assert "reindex --notebook" in nb_src


def test_v19_frontend_chat_markdown_i18n_and_css_fixes():
    """Major #3 & #4 + Minor #21, #26, #27, #28: JS inline citations, finish recovery, autosave retention, notebook delete flush, i18n attrs & default title, offline CSS."""
    comp_css = Path("app/static/css/components.css").read_text(encoding="utf-8")
    assert ":where(.icon-btn, .chip, .btn-outline, .btn-fill)" in comp_css

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable")

    js = r"""
    import assert from 'node:assert/strict';
    import { pathToFileURL } from 'node:url';

    const lsMap = new Map();
    globalThis.window = globalThis;
    globalThis.addEventListener = () => {};
    globalThis.localStorage = {
      getItem: k => lsMap.get(k) ?? null,
      setItem: (k, v) => { if (globalThis._failSave) throw new Error('QuotaExceeded'); lsMap.set(k, v); },
      removeItem: k => lsMap.delete(k)
    };
    globalThis.sessionStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
    globalThis.MutationObserver = class { observe() {} };
    globalThis.Element = class {};
    globalThis.NodeFilter = { SHOW_TEXT: 4 };
    globalThis.confirm = () => true;
    let lastAlert = null;
    globalThis.alert = msg => { lastAlert = msg; };

    function mkEl(tag, id = '') {
      const el = {
        tagName: tag.toUpperCase(),
        id,
        nodeType: 1,
        value: '',
        textContent: '',
        _innerHTML: '',
        childNodes: [],
        style: {},
        attributes: {},
        dataset: {},
        classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
        addEventListener() {},
        removeEventListener() {},
        setAttribute(k, v) {
          this.attributes[k] = String(v);
          if (k.startsWith('data-')) {
            const dk = k.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
            this.dataset[dk] = String(v);
          }
        },
        getAttribute(k) { return this.attributes[k] ?? null; },
        appendChild(c) { this.childNodes.push(c); return c; },
        replaceChild(n, o) { const i = this.childNodes.indexOf(o); if (i >= 0) this.childNodes[i] = n; },
        closest() { return null; },
        querySelectorAll() { return []; },
        querySelector() { return null; }
      };
      Object.defineProperty(el, 'innerHTML', {
        get() {
          if (this.childNodes.length) {
            return this.childNodes.map(c => c.nodeType === 3 ? c.nodeValue : (c.outerHTML || c.innerHTML || '')).join('');
          }
          return this._innerHTML;
        },
        set(v) { this._innerHTML = String(v); this.childNodes = []; }
      });
      return el;
    }

    const fakeEls = new Map();
    [
      'md-textarea', 'md-doc-title', 'md-save-indicator', 'md-stat-words', 'md-stat-chars', 'md-stat-lines',
      'notebook-current-label', 'overview-title', 'notebook-menu-list', 'question-input',
      'paper-filter', 'cfg-language', 'lang-btn-vi', 'lang-btn-en', 'llm-status-badge', 'llm-dot'
    ].forEach(id => fakeEls.set(id, mkEl(id.includes('textarea') ? 'textarea' : 'div', id)));
    fakeEls.get('paper-filter').setAttribute('placeholder', 'Lọc nguồn...');
    fakeEls.get('paper-filter').closest = sel => (String(sel || '').includes('input') ? fakeEls.get('paper-filter') : null);
    const nbLabel = fakeEls.get('notebook-current-label');
    nbLabel.dataset.notebookId = 'default';
    nbLabel.dataset.rawTitle = 'Sổ tay nghiên cứu';
    nbLabel.textContent = 'Sổ tay nghiên cứu';
    nbLabel.closest = sel => (String(sel || '').includes('[data-no-i18n]') ? nbLabel : null);

    const bodyEl = Object.assign(mkEl('body'), {
      appendChild() {},
      querySelectorAll: sel => (sel === '*' ? [fakeEls.get('paper-filter'), nbLabel] : [])
    });

    globalThis.document = {
      documentElement: { getAttribute: () => 'dark', setAttribute: () => {}, lang: 'vi' },
      title: 'MiniNotebook',
      addEventListener: () => {},
      querySelectorAll: sel => {
        if (sel.includes('#notebook-current-label')) return [nbLabel];
        if (sel === '*') return [fakeEls.get('paper-filter'), nbLabel];
        return [];
      },
      querySelector: () => null,
      getElementById: id => fakeEls.get(id) || null,
      body: bodyEl,
      createElement: tag => mkEl(tag),
      createTextNode: txt => ({ nodeType: 3, nodeValue: String(txt) }),
      createDocumentFragment: () => ({
        nodeType: 11, childNodes: [],
        appendChild(c) { this.childNodes.push(c); return c; }
      }),
      createTreeWalker: () => ({ nextNode: () => null })
    };

    globalThis.globalState = { currentNotebookId: 'default', papers: [{ paper_id: '2305.14314', title: 'Tree' }], notebooks: [] };

    // Major #3: formatInlineCitations with spans / createRange must NOT throw ReferenceError on _findInlineCitations
    const chatMod = await import(pathToFileURL('app/static/js/chat.js').href);
    const blk = mkEl('p');
    const txtNode = { nodeType: 3, nodeValue: '[2305.14314: Methods, p.4]', parentElement: blk };
    globalThis.document.createTreeWalker = (root) => {
      if (root === blk) {
        let done = false;
        return { nextNode: () => (done ? null : (done = true, txtNode)) };
      }
      return { nextNode: () => null };
    };
    let rangeInserted = false;
    globalThis.document.createRange = () => ({
      setStart() {}, setEnd() {}, deleteContents() {},
      insertNode() { rangeInserted = true; }
    });
    const origCreateEl = globalThis.document.createElement;
    globalThis.document.createElement = tag => {
      const el = origCreateEl(tag);
      el.querySelectorAll = sel => (sel.startsWith('p,') ? [blk] : []);
      return el;
    };
    chatMod.formatInlineCitations('<p>[2305.14314: <strong>Methods</strong>, p.4]</p>');
    assert.equal(rangeInserted, true);

    // Also verify renderAnswerHtml + chat.js try/finally structure around view.finish()
    const chatSrc = await import('node:fs').then(fs => fs.readFileSync('app/static/js/chat.js', 'utf8'));
    assert.ok(!chatSrc.includes('_findInlineCitations('), 'Undefined _findInlineCitations still present');
    assert.ok(chatSrc.includes('try {\n      view.finish();\n    } finally {\n      window.activeController = null;'), 'Missing try/finally around view.finish()');

    // Major #4 & Minor #27: 300ms autosave failure retains pending state, blocking active notebook delete
    const mdMod = await import(pathToFileURL('app/static/js/markdown-editor.js').href);
    const nbMod = await import(pathToFileURL('app/static/js/notebooks.js').href);
    await import(pathToFileURL('app/static/js/i18n.js').href);

    mdMod.initMarkdownEditor();
    let capturedCb = null;
    const origSetTimeout = globalThis.setTimeout;
    const origClearTimeout = globalThis.clearTimeout;
    globalThis.setTimeout = (cb) => { capturedCb = cb; return 99; };
    globalThis.clearTimeout = () => {};

    fakeEls.get('md-textarea').value = 'critical unsaved note';
    globalThis.handleMarkdownInput();
    assert.equal(typeof capturedCb, 'function');
    globalThis._failSave = true;
    capturedCb();
    assert.ok(fakeEls.get('md-save-indicator').innerHTML.includes('Chưa lưu') || fakeEls.get('md-save-indicator').innerHTML.includes('Unsaved'));
    assert.equal(mdMod.flushPendingMarkdownSave(), false);

    // Minor #27: delete active custom notebook is aborted when flush fails
    globalThis.globalState.currentNotebookId = 'proj-x';
    lastAlert = null;
    await nbMod.confirmDeleteNotebook('proj-x');
    assert.ok(lastAlert && lastAlert.length > 0);

    // Recover once storage frees up
    globalThis._failSave = false;
    assert.equal(mdMod.flushPendingMarkdownSave(), true);
    globalThis.setTimeout = origSetTimeout;
    globalThis.clearTimeout = origClearTimeout;

    // Minor #26 & #28: EN translation updates input placeholder & unrenamed default title, leaves custom title untouched
    globalThis.globalState.currentNotebookId = 'default';
    globalThis.setLanguage('en');
    assert.equal(fakeEls.get('paper-filter').getAttribute('placeholder'), 'Filter sources...');
    assert.equal(nbLabel.textContent, 'Research notebook');
    assert.equal(nbMod.formatNotebookDisplayTitle('default', 'Nguồn'), 'Nguồn');
    """
    proc = subprocess.run([node, "--input-type=module", "-e", js], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_chat_imports_partial_error_badge_offline_css_and_html_i18n():
    """Verify chat.js imports escapeAttr & preserves error/partial badge, .bg-red-400 exists offline, and HTML Vietnamese strings have EN keys."""
    import re
    from html.parser import HTMLParser

    chat_src = Path("app/static/js/chat.js").read_text(encoding="utf-8")
    assert re.search(r"import\s*\{[^}]*\bescapeAttr\b[^}]*\}\s*from\s*'\./ui\.js'", chat_src)
    assert "if (!hadError && !ev.is_partial)" in chat_src
    assert "typeof window.insertChatAnswerToMarkdown === 'function'" in chat_src

    offline_css = Path("app/static/css/offline-utilities.css").read_text(encoding="utf-8")
    assert ".bg-red-400" in offline_css

    # All visible Vietnamese text nodes and title/placeholder/aria-label attrs in index.html must exist in i18n.js
    i18n_src = Path("app/static/js/i18n.js").read_text(encoding="utf-8")
    dict_keys = set(re.findall(r"^\s*['\"](.+?)['\"]\s*:", i18n_src, re.M))
    vi_re = re.compile(r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)

    class _Extractor(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.skip = 0
            self.texts: list[str] = []
            self.attrs: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            am = dict(attrs)
            if tag in ("script", "style"):
                self.skip += 1
                return
            if "data-no-i18n" in am:
                return
            for a in ("title", "placeholder", "aria-label"):
                v = am.get(a)
                if v and v.strip():
                    self.attrs.append(v.strip())

        def handle_endtag(self, tag: str) -> None:
            if tag in ("script", "style") and self.skip > 0:
                self.skip -= 1

        def handle_data(self, data: str) -> None:
            if self.skip == 0 and data.strip():
                self.texts.append(data.strip())

    ex = _Extractor()
    ex.feed(Path("app/index.html").read_text(encoding="utf-8"))
    missing_text = [t for t in ex.texts if vi_re.search(t) and t not in dict_keys]
    missing_attrs = [a for a in ex.attrs if vi_re.search(a) and a not in dict_keys]
    # Note: textarea placeholder uses literal \n escapes in i18n.js
    missing_attrs = [a for a in missing_attrs if a.replace("\n", "\\n") not in dict_keys]
    assert missing_text == [], f"Missing EN i18n keys for HTML text: {missing_text}"
    assert missing_attrs == [], f"Missing EN i18n keys for HTML attrs: {missing_attrs}"

    # Verify chat.js keeps error/partial badge when done follows error or sets is_partial
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js unavailable")
    js = r"""
    import assert from 'node:assert/strict';
    import { pathToFileURL } from 'node:url';
    const mk = () => ({
      textContent: '', innerHTML: '', className: '', style: {}, attributes: {},
      classList: { add() {}, remove() {}, toggle() {}, contains() { return false; } },
      addEventListener() {}, appendChild() {}, scrollIntoView() {},
      setAttribute(k, v) { this.attributes[k] = String(v); },
      getAttribute(k) { return this.attributes[k] ?? null; },
      querySelector(sel) {
        const m = sel.match(/data-role="([^"]+)"/);
        return m ? (this._roles[m[1]] ||= mk()) : null;
      },
      _roles: {}
    });
    const qa = mk();
    const roles = {};
    const origMk = mk;
    globalThis.window = globalThis;
    globalThis.addEventListener = () => {};
    globalThis.currentLanguage = 'en';
    globalThis.localStorage = { getItem: () => null, setItem: () => {} };
    globalThis.sessionStorage = { getItem: () => null, setItem: () => {}, removeItem: () => {} };
    globalThis.document = {
      getElementById: id => (id === 'qa-results' ? qa : null),
      createElement: () => {
        const el = origMk();
        el.querySelector = sel => {
          const m = sel.match(/data-role="([^"]+)"/);
          return m ? (roles[m[1]] ||= origMk()) : null;
        };
        return el;
      },
      addEventListener: () => {}
    };
    await import(pathToFileURL('app/static/js/chat.js').href);
    const view1 = globalThis.createStreamingCard('q1');
    view1.handle({ type: 'error', message: 'boom' });
    view1.handle({ type: 'done', answer: 'partial', is_grounded: true, is_partial: false, timings: {} });
    assert.equal(roles.badge.textContent, 'Error');
    const view2 = globalThis.createStreamingCard('q2');
    view2.handle({ type: 'done', answer: 'half', is_grounded: true, is_partial: true, timings: {} });
    assert.equal(roles.badge.textContent, 'Partial answer (interrupted)');
    console.log('CHAT_BADGE_OK');
    """
    proc = subprocess.run([node, "--input-type=module", "-e", js], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "CHAT_BADGE_OK" in proc.stdout
