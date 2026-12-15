// Shared caption renderer + listen-feed client used by the console preview, the overlay and the phone view.
// Layout rule that fixes the prototype's "text jumps over 3 lines": text is LEFT-aligned and anchored to the
// bottom; finished sentences stay where they are, only the live sentence grows, and old lines scroll away.
const CaptionFeed = (() => {
  // `query`: extra query string for the WebSocket only, e.g. "words=100" (phones get the last ~100 words once;
  // the polling fallback keeps the small 20-sentence snapshot, which Renderer's keepOlder merges in).
  function connect(sessionId, handlers, { query = "" } = {}) {
    let ws, closed = false, retry = 500, pollTimer = null;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const open = () => {
      ws = new WebSocket(`${proto}://${location.host}/api/captions/ws/listen/${sessionId}${query ? "?" + query : ""}`);
      ws.onopen = () => { retry = 500; handlers.onConnection?.(true); stopPoll(); };
      ws.onmessage = (m) => { try { handlers.onEvent(JSON.parse(m.data)); } catch (e) { console.error(e); } };
      ws.onclose = (e) => {
        handlers.onConnection?.(false);
        if (closed || e.code === 4404) return;
        startPoll();
        setTimeout(open, retry);
        retry = Math.min(retry * 2, 8000);
      };
    };
    const startPoll = () => {
      if (pollTimer) return;
      pollTimer = setInterval(async () => {
        try {
          const r = await fetch(`/api/captions/session/${sessionId}`);
          if (r.ok) handlers.onEvent(await r.json());
        } catch { /* offline */ }
      }, 1500);
    };
    const stopPoll = () => { clearInterval(pollTimer); pollTimer = null; };
    open();
    return { close() { closed = true; stopPoll(); ws && ws.close(); } };
  }

  class Renderer {
    // keepOlder: a snapshot (reconnect, polling fallback) only replaces the sentences it contains; older ones stay,
    // unless the lecturer cleared them meanwhile (cleared_upto). Used by the phone view, which keeps scrollback.
    constructor(el, { maxHistory = 30, maxWords = 0, keepOlder = false } = {}) {
      this.el = el;
      this.sentences = new Map(); // utterance id -> {el, speaker, live, committed, tentative, text}
      this.maxHistory = maxHistory;
      this.maxWords = maxWords; // 0 = no limit; otherwise the oldest finished sentences go once the text exceeds it
      this.keepOlder = keepOlder;
      this.follow = true; // false = the reader scrolled up; new text must not yank them back down
      this.names = new Map(); // voice id -> name ("Lecturer", "Speaker 2", ...)
      this.show = false; // speaker tags appear once more than one voice (or microphone) was heard
    }
    setSpeakers(settings) {
      if (!settings) return;
      this.setVoices(settings.voices, settings.show_speakers ?? settings.multi_mic);
    }
    setVoices(voices, show, merged = null) {
      if (Array.isArray(voices)) this.names = new Map(voices.map((v) => [v.id, v.name]));
      if (show !== undefined) this.show = !!show;
      for (const [from, to] of Object.entries(merged || {})) {
        for (const s of this.sentences.values()) if (s.speaker === Number(from)) s.speaker = to;
      }
      for (const s of this.sentences.values()) this._paint(s);
    }
    reset(history = [], live = null) {
      this.el.textContent = "";
      this.sentences.clear();
      history.forEach((h) => this.final(h.utterance, h.text, h.speaker));
      for (const l of [].concat(live || [])) this.partial(l.utterance, l.committed, l.tentative, l.speaker);
      this.scroll();
    }
    snapshot(ev) {
      if (!this.keepOlder) { this.reset(ev.history, ev.live); return; }
      const history = ev.history || [];
      const cut = ev.cleared_upto || 0;
      const first = history.length ? Math.min(...history.map((h) => h.utterance)) : Infinity;
      for (const [id, s] of this.sentences) {
        if (id <= cut || id >= first || s.live) { s.el.remove(); this.sentences.delete(id); }
      }
      history.forEach((h) => this.final(h.utterance, h.text, h.speaker));
      for (const l of [].concat(ev.live || [])) this.partial(l.utterance, l.committed, l.tentative, l.speaker);
      this.scroll();
    }
    _node(id, speaker) {
      let s = this.sentences.get(id);
      if (!s) {
        const p = document.createElement("p");
        p.className = "cap-line";
        this.el.appendChild(p);
        s = { el: p, speaker: speaker || 0 };
        this.sentences.set(id, s);
        while (this.el.children.length > this.maxHistory) {
          const first = this.el.firstChild;
          for (const [k, v] of this.sentences) if (v.el === first) this.sentences.delete(k);
          first.remove();
        }
      }
      if (speaker) s.speaker = speaker;
      return s;
    }
    _paint(s) {
      const el = s.el;
      el.textContent = "";
      el.classList.toggle("live", !!s.live);
      el.dataset.speaker = String(s.speaker);
      if (s.speaker > 0) el.dataset.color = String(((s.speaker - 1) % 8) + 1); // 8 speaker colours, then repeat
      else delete el.dataset.color;
      if (this.show && s.speaker > 0) { // 0 = a sentence still being spoken by someone not recognised yet
        // Colour alone is not accessible: the speaker name is always written out as text.
        const tag = document.createElement("span");
        tag.className = "cap-speaker";
        tag.textContent = `[${this.names.get(s.speaker) || "Speaker " + s.speaker}]`;
        el.append(tag, " ");
      }
      if (s.live) {
        const a = document.createElement("span"); a.textContent = s.committed;
        const b = document.createElement("span"); b.className = "tentative"; b.textContent = (s.committed ? " " : "") + s.tentative;
        el.append(a, b);
      } else {
        el.append(s.text);
      }
    }
    partial(id, committed, tentative, speaker) {
      const s = this._node(id, speaker);
      Object.assign(s, { live: true, committed, tentative });
      this._paint(s);
      this.scroll();
    }
    final(id, text, speaker) {
      if (!text) { const s = this.sentences.get(id); if (s) { s.el.remove(); this.sentences.delete(id); } return; }
      const s = this._node(id, speaker);
      Object.assign(s, { live: false, text });
      this._paint(s);
      this._trimWords();
      this.scroll();
    }
    _trimWords() {
      if (!this.maxWords) return;
      const count = (s) => (s.live ? `${s.committed} ${s.tentative}` : s.text || "").split(/\s+/).filter(Boolean).length;
      let total = 0;
      for (const s of this.sentences.values()) total += count(s);
      for (const [id, s] of this.sentences) {
        if (total <= this.maxWords || this.sentences.size <= 1) break;
        if (s.live) continue;
        total -= count(s);
        s.el.remove();
        this.sentences.delete(id);
      }
    }
    revise(id, text) { const s = this.sentences.get(id); if (s) { s.text = text; if (!s.live) this._paint(s); } }
    clear() { this.reset(); }
    scroll() { if (this.follow) this.el.scrollTop = this.el.scrollHeight; }
    /** apply one feed event; returns true if it touched the text */
    apply(ev) {
      switch (ev.type) {
        case "snapshot": this.setSpeakers(ev.settings); this.snapshot(ev); return true;
        case "settings": this.setSpeakers(ev.settings); return false;
        case "voices": this.setVoices(ev.voices, ev.show_speakers, ev.merged); return false;
        case "partial": this.partial(ev.utterance, ev.committed, ev.tentative, ev.speaker); return true;
        case "final": this.final(ev.utterance, ev.text, ev.speaker); return true;
        case "revise": this.revise(ev.utterance, ev.text); return true;
        case "clear": this.clear(); return true;
        default: return false;
      }
    }
  }
  return { connect, Renderer };
})();
