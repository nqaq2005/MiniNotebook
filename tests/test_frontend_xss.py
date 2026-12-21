import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


def test_frontend_xss_sanitization_and_csp_report_only():
    """XSS regression suite across markdown fallback, DOMPurify hook, sources list, drawer, and notebook menu."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js not installed")

    js_script = r"""
    import assert from 'node:assert/strict';
    import { pathToFileURL } from 'node:url';

    class FakeEl {
      constructor(type, tag = '') {
        this.nodeType = type;
        this.tagName = tag.toUpperCase();
        this.childNodes = [];
        this.parentNode = null;
        this.attributes = {};
        this.dataset = {};
        this.listeners = {};
        this._text = '';
        this._html = '';
        this.classList = {
          add() {},
          remove() {},
          toggle() {},
          contains() { return false; },
        };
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
      hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attributes, k); }
      removeAttribute(k) { delete this.attributes[k]; }
      addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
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
      set textContent(v) { this._text = String(v); this.childNodes = []; this._html = ''; }
      get textContent() { return this.nodeType === 3 ? this._text : this.childNodes.map(c => c.textContent).join(''); }
      set nodeValue(v) { this._text = String(v); }
      get nodeValue() { return this._text; }
      querySelector(sel) {
        if (sel === '[data-action="add-first-source"]' && this._html.includes('data-action="add-first-source"')) {
          return this._addFirstBtn ||= new FakeEl(1, 'button');
        }
        return null;
      }
      querySelectorAll() { return []; }
      set innerHTML(html) {
        this._html = String(html ?? '');
        this.childNodes = [];
        const tokens = this._html.split(/(<[^>]+>)/g).filter(Boolean);
        let cur = this;
        for (const tok of tokens) {
          if (tok.startsWith('</')) {
            if (cur.parentNode) cur = cur.parentNode;
          } else if (tok.startsWith('<')) {
            const m = tok.match(/^<([a-z0-9]+)/i);
            const el = new FakeEl(1, m ? m[1] : 'div');
            for (const am of tok.matchAll(/([a-zA-Z_:][\w:.-]*)\s*=\s*"([^"]*)"/g)) {
              el.setAttribute(am[1], am[2]);
            }
            cur.appendChild(el);
            if (!tok.endsWith('/>')) cur = el;
          } else {
            const txt = new FakeEl(3);
            txt._text = tok.replace(/&gt;/g, '>').replace(/&lt;/g, '<').replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&#39;/g, "'");
            cur.appendChild(txt);
          }
        }
      }
      get innerHTML() {
        const esc = s => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
        const escA = s => esc(s).replace(/"/g, '&quot;');
        const ser = n => {
          if (n.nodeType === 3) return esc(n._text);
          const tag = n.tagName.toLowerCase();
          const attrs = Object.entries(n.attributes).map(([k, v]) => ` ${k}="${escA(v)}"`).join('');
          return `<${tag}${attrs}>${n.childNodes.map(ser).join('')}</${tag}>`;
        };
        return this.childNodes.map(ser).join('');
      }
    }

    const els = {};
    const getEl = id => (els[id] ||= new FakeEl(1, 'div'));
    els['paper-filter'] = Object.assign(new FakeEl(1, 'input'), { value: '' });

    globalThis.NodeFilter = { SHOW_TEXT: 4 };
    globalThis.document = {
      getElementById: id => getEl(id),
      createElement: tag => new FakeEl(1, tag),
      createTextNode: txt => { const n = new FakeEl(3); n._text = String(txt); return n; },
      createDocumentFragment: () => new FakeEl(11),
      createTreeWalker: root => {
        const list = [];
        const walk = n => { for (const c of n.childNodes) { if (c.nodeType === 3) list.push(c); else walk(c); } };
        walk(root);
        let idx = 0;
        return { nextNode: () => list[idx++] || null };
      },
      querySelectorAll: () => [],
      addEventListener: () => {},
    };
    globalThis.window = globalThis;
    globalThis.addEventListener = () => {};
    globalThis.currentLanguage = 'en';
    globalThis.globalState = {
      papers: [],
      notebooks: [],
      currentNotebookId: 'default',
    };
    globalThis.localStorage = { getItem: () => null, setItem: () => {} };

    const base = pathToFileURL(process.cwd() + '/app/static/js/').href;
    const { fallbackMarkdownToHtml, renderSafeMarkdown } = await import(base + 'markdown-fallback.js');
    const { renderAnswerHtml } = await import(base + 'chat.js');
    const { renderSourcesList, inspectSourcePaper } = await import(base + 'sources.js');
    const { renderNotebookSelector } = await import(base + 'notebooks.js');

    // 1. fallbackMarkdownToHtml & renderAnswerHtml block raw HTML, javascript:, protocol-relative // and /\ URLs
    const mdPayload = [
      '<img src=x onerror=alert(1)>',
      '<script>alert(1)</script>',
      '[js](javascript:alert(1))',
      '[pr](//evil.example/p)',
      '[bs](/\\evil.example/p)',
      '[local](/papers/1)',
      '[arxiv](https://arxiv.org/abs/2305.14314)',
      'Claim [<img onerror=alert(1)>: <b>Intro</b>]',
    ].join('\n\n');
    const outFb = fallbackMarkdownToHtml(mdPayload);
    const outAns = renderAnswerHtml(mdPayload);
    for (const out of [outFb, outAns]) {
      assert.ok(!/<script/i.test(out), 'raw script tag must be escaped');
      assert.ok(!/<img/i.test(out), 'raw img tag must be escaped');
      assert.ok(!/href\s*=\s*"javascript:/i.test(out), 'javascript href blocked');
      assert.ok(!/href\s*=\s*"\/\//i.test(out), 'protocol-relative // href blocked');
      assert.ok(!/href\s*=\s*"\/\\/i.test(out), 'backslash protocol-relative href blocked');
      assert.ok(out.includes('<a href="/papers/1" target="_blank" rel="noopener noreferrer">local</a>'), 'local link preserved');
      assert.ok(out.includes('<a href="https://arxiv.org/abs/2305.14314" target="_blank" rel="noopener noreferrer">arxiv</a>'), 'https link preserved');
    }

    // 2. DOMPurify afterSanitizeAttributes hook registered once, forces rel and strips protocol-relative href
    let hookCount = 0;
    const hooks = [];
    window.marked = { parse: () => '<a href="//evil.example/x" target="_blank">evil</a><a href="https://ok.example" target="_blank">ok</a>' };
    window.DOMPurify = {
      addHook(name, fn) {
        if (name === 'afterSanitizeAttributes') { hookCount++; hooks.push(fn); }
      },
      sanitize(html) {
        const div = new FakeEl(1, 'div');
        div.innerHTML = html;
        const walk = n => {
          for (const c of n.childNodes) {
            if (c.nodeType === 1) { hooks.forEach(h => h(c)); walk(c); }
          }
        };
        walk(div);
        return div.innerHTML;
      },
    };
    const sanitized1 = renderSafeMarkdown('test');
    const sanitized2 = renderSafeMarkdown('test');
    assert.equal(hookCount, 1, 'DOMPurify hook must only be registered once');
    assert.ok(!sanitized1.includes('//evil.example'), 'protocol-relative href stripped by hook');
    assert.ok(sanitized1.includes('rel="noopener noreferrer"'), 'target=_blank enforces rel=noopener noreferrer');
    assert.equal(sanitized1, sanitized2);
    delete window.marked;
    delete window.DOMPurify;

    // 3. renderSourcesList (empty & populated) + inspectSourcePaper
    renderSourcesList();
    const emptyHtml = getEl('sources-list-container')._html;
    assert.ok(!/onclick=/i.test(emptyHtml), 'no inline onclick handler in empty state');
    assert.ok(emptyHtml.includes('data-action="add-first-source"'));

    const xss = '"><svg onload=alert(1)>';
    window.globalState.papers = [
      {
        paper_id: `bad${xss}`,
        title: `Title ${xss}`,
        authors: [`Author ${xss}`],
        abstract: `Abs ${xss}`,
        sections: [`Sec ${xss}`],
        published_date: `2025${xss}`,
        chunk_count: '1<img onerror=alert(1)>',
        citation_count: '<svg onload=alert(1)>',
      },
      {
        paper_id: '2305.14314',
        title: 'QLoRA',
        authors: ['Dettmers'],
        abstract: '4-bit',
        sections: ['Method'],
        published_date: '2023-05-23',
        chunk_count: 12,
        citation_count: 500,
      },
    ];
    renderSourcesList();
    const srcHtml = getEl('sources-list-container')._html;
    assert.ok(!/<svg\s+onload=/i.test(srcHtml), 'sources list must escape svg payload');
    assert.ok(!/<img\s+onerror=/i.test(srcHtml), 'chunk_count payload must be coerced');
    assert.ok(srcHtml.includes('• 0 '), 'non-numeric chunk_count coerced to 0');

    inspectSourcePaper(`bad${xss}`);
    const drawerBad = getEl('drawer-body')._html;
    assert.ok(!/<svg\s+onload=/i.test(drawerBad), 'drawer must escape svg payload');
    assert.ok(drawerBad.includes('0'), 'non-numeric counts coerced to 0');

    inspectSourcePaper('2305.14314');
    const drawerOk = getEl('drawer-body')._html;
    assert.ok(drawerOk.includes('https://arxiv.org/abs/2305.14314'), 'valid arxiv link rendered');
    assert.ok(drawerOk.includes('rel="noopener noreferrer"'), 'arxiv links include noopener noreferrer');

    // 4. renderNotebookSelector escapes attributes/text and coerces ingested_papers
    renderNotebookSelector([
      {
        notebook_id: `nb${xss}`,
        title: `NB ${xss}`,
        is_default: false,
        ingested_papers: '3<script>x</script>',
      },
    ]);
    const nbHtml = getEl('notebook-menu-list')._html;
    assert.ok(!/<svg\s+onload=/i.test(nbHtml), 'notebook menu must escape svg payload');
    assert.ok(!/<script/i.test(nbHtml), 'ingested_papers payload must be coerced');
    assert.ok(nbHtml.includes('>0 '), 'non-numeric ingested_papers coerced to 0');
    console.log('XSS_SUITE_OK');
    """

    proc = subprocess.run(
        [node, "--input-type=module", "-e", js_script],
        cwd=str(Path(__file__).resolve().parent.parent),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"XSS check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "XSS_SUITE_OK" in proc.stdout

    # 5. GET / serves Content-Security-Policy-Report-Only header
    from app.server import app

    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    csp = resp.headers.get("content-security-policy-report-only", "")
    assert "object-src 'none'" in csp
    assert "frame-ancestors 'none'" in csp
