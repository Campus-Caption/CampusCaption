// Lecturer console: local model choice, on/off, one or more microphones -> WebSocket (one per mic), live preview.
const $ = (id) => document.getElementById(id);
const store = {
  get() { try { return JSON.parse(localStorage.getItem("cc-console") || "{}"); } catch { return {}; } },
  set(v) { try { localStorage.setItem("cc-console", JSON.stringify({ ...store.get(), ...v })); } catch {} },
};

const S = {
  info: null, sessionId: null, feed: null, desktopOpen: false,
  running: false, wantOn: false, state: "idle", patchTimer: null,
  // one entry per microphone row (numbered 1..n): its row element, stream, audio graph, ingest socket
  mics: {},
};
const renderer = new CaptionFeed.Renderer($("caps"));
new ResizeObserver(() => renderer.scroll()).observe($("caps"));

function settings() {
  return {
    local_model: $("local-model").value,
    language: $("language").value,
    polish: $("polish").checked,
    mic_labels: activeMics().map((n) => micEl(n, ".mic-label").value.trim()),
    diarize: $("diarize").checked,
  };
}
const detectionOn = () => !!S.info?.speakers?.available && $("diarize").checked;

// ------------------------------------------------------------------ lecturer secret
// Kept in sessionStorage only (gone when the tab closes), sent as a header on every control request.
const secret = {
  get() { try { return sessionStorage.getItem("cc-secret") || ""; } catch { return ""; } },
  set(v) { try { v ? sessionStorage.setItem("cc-secret", v) : sessionStorage.removeItem("cc-secret"); } catch {} },
  ask(again) {
    const v = prompt(again ? "Wrong lecturer password. Try again:" : "Lecturer password (LECTURER_SECRET on the server):");
    if (v === null) return false;
    secret.set(v.trim());
    return true;
  },
};

// fetch() for control endpoints: adds the secret and, on 401, asks for it and retries.
async function api(url, opts = {}) {
  for (let attempt = 0; ; attempt++) {
    const headers = { ...(opts.headers || {}) };
    const s = secret.get();
    if (s) headers["X-Lecturer-Secret"] = s;
    const res = await fetch(url, { ...opts, headers });
    if (res.status !== 401 || attempt >= 3 || !secret.ask(attempt > 0 || !!s)) return res;
  }
}

function notice(text, kind = "info") {
  const g = $("gate");
  g.hidden = !text;
  g.className = "notice " + kind;
  g.textContent = text || "";
}

// ------------------------------------------------------------------ settings UI
function renderSettings(info) {
  const saved = store.get();
  const d = info.defaults;
  const sel = $("local-model");
  sel.textContent = "";
  const models = info.models;
  for (const m of models) {
    const o = document.createElement("option");
    o.value = m.id;
    o.disabled = !m.available;
    o.textContent = `${m.label}, ${m.size}` + (m.available ? "" : " (not installed)");
    sel.appendChild(o);
  }
  const wanted = saved.local_model || d.local_model;
  sel.value = models.some((m) => m.id === wanted && m.available) ? wanted : (models.find((m) => m.available)?.id || "");
  $("model-hint").textContent = sel.value ? info.privacy : "No local model installed: pip install -r requirements.txt";
  $("language").value = saved.language || d.language;
  const sp = info.speakers || { available: false, reason: "" };
  $("diarize").checked = sp.available && (saved.diarize ?? d.diarize ?? true);
  $("diarize").disabled = !sp.available;
  $("diarize-hint").textContent = sp.available
    ? `("Speaker 1", "Speaker 2", …). ${sp.privacy || ""}`
    : `Not available: ${sp.reason || "speaker model missing"}`;
  $("mic-list").textContent = "";
  S.mics = {};
  const count = Math.max(1, Math.min(maxMics(), saved.micCount || 1));
  for (let n = 1; n <= count; n++) addMicRow(n);
  $("polish").checked = !!(saved.polish ?? d.polish) && info.polish.available;
  $("polish").disabled = !info.polish.available;
  $("polish").closest("label").hidden = !info.polish.available; // optional extra: only shown once ANTHROPIC_API_KEY is set
  $("polish-hint").hidden = !info.polish.available;
  $("polish-hint").textContent = info.polish.available ? info.polish.privacy : `Not available: ${info.polish.reason}`;
}

function onSettingsChange() {
  const s = settings();
  store.set(s);
  if (!S.sessionId) return;
  clearTimeout(S.patchTimer);
  S.patchTimer = setTimeout(async () => {
    const res = await api(`/api/captions/session/${S.sessionId}/settings`, {
      method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(s),
    });
    if (!res.ok) notice(await errorMessage(res), "error");
    else notice("");
  }, 350);
}

async function errorMessage(res) {
  try { const d = await res.json(); return d.detail?.message || (typeof d.detail === "string" ? d.detail : "Error " + res.status); }
  catch { return "Error " + res.status; }
}

// ------------------------------------------------------------------ session + feed
const overlayUrl = (extra = "") => `${location.origin}/overlay?session=${S.sessionId}${extra}`;

// The caption screen can be opened before captions start: the first click creates the session.
// The window is opened synchronously (so pop-up blockers allow it) and pointed at the session once it exists.
function setDesktopButton(open) {
  S.desktopOpen = !!open;
  const btn = $("desktop-overlay");
  if (!btn) return;
  btn.textContent = S.desktopOpen ? "Close desktop overlay" : "Desktop overlay";
  btn.setAttribute("aria-pressed", String(S.desktopOpen));
}

async function toggleDesktopOverlay() {
  const btn = $("desktop-overlay");
  btn.disabled = true;
  try {
    if (S.desktopOpen) {
      const res = await api("/api/captions/desktop-overlay", { method: "DELETE" });
      if (!res.ok) { notice(await errorMessage(res), "error"); return; }
      setDesktopButton(false);
    } else {
      if (!(await ensureSession())) return;
      const res = await api(`/api/captions/session/${S.sessionId}/desktop-overlay`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ theme: "transparent" }),
      });
      if (!res.ok) { notice(await errorMessage(res), "error"); return; }
      const st = await res.json();
      setDesktopButton(st.open);
    }
  } finally {
    btn.disabled = false;
  }
}

async function openCaptionScreen(e) {
  if (S.sessionId) return; // the link already points at the session
  e.preventDefault();
  const win = window.open("about:blank", "_blank");
  if (await ensureSession()) {
    if (win) win.location.href = overlayUrl(); else location.assign(overlayUrl());
  } else if (win) {
    win.close();
  }
}
// Several buttons call this (Start, caption screen, Copy link, Share with students); a double click must not
// create two sessions, so concurrent calls share one request.
let creating = null;
function ensureSession() {
  if (S.sessionId) return Promise.resolve(true);
  creating ??= createSession().finally(() => { creating = null; });
  return creating;
}
async function createSession() {
  const res = await api("/api/captions/session", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ settings: settings() }),
  });
  if (!res.ok) { notice(await errorMessage(res), "error"); return false; }
  const created = await res.json();
  S.sessionId = created.session_id;
  S.code = created.code; S.joinUrl = created.join_url;
  showStudentsButton();
  $("overlay-link").href = overlayUrl();
  $("share").hidden = false;
  S.feed = CaptionFeed.connect(S.sessionId, { onEvent: onFeed });
  return true;
}

// ------------------------------------------------------------------ students' phones (room code + QR)
function showStudentsButton() {
  $("share-students").textContent = S.code ? `Students: ${S.code}` : "Share with students";
}
async function openShare() {
  if (!(await ensureSession())) return;
  $("share-code").textContent = S.code;
  $("share-url").href = $("share-url").textContent = S.joinUrl;
  $("share-qr").src = `/api/captions/session/${S.sessionId}/qr.svg`;
  $("share-warn").hidden = !!S.info.lan_ready;
  $("share-dialog").showModal();
}

// ------------------------------------------------------------------ detected speakers (rename / merge)
function renderVoices(voices) {
  S.voices = voices || [];
  const detected = S.voices.filter((v) => v.detected);
  $("voices").hidden = !detected.length;
  const list = $("voice-list");
  if (list.contains(document.activeElement)) return; // do not yank a name field away while it is being typed in
  list.textContent = "";
  for (const v of S.voices) {
    const li = document.createElement("li");
    li.dataset.color = String(((v.id - 1) % 8) + 1);
    const chip = Object.assign(document.createElement("span"), { className: "chip", ariaHidden: "true" });
    if (!v.detected) {
      li.append(chip, Object.assign(document.createElement("span"), { className: "fixed", textContent: `${v.name} (microphone ${v.mic})` }));
      list.append(li);
      continue;
    }
    const name = Object.assign(document.createElement("input"), { type: "text", maxLength: 24, value: v.name });
    name.setAttribute("aria-label", `Name of ${v.name}`);
    name.addEventListener("change", () => voiceAction(`/voices/${v.id}`, "PATCH", { name: name.value.trim() || `Speaker ${v.id}` }));
    name.addEventListener("keydown", (e) => { if (e.key === "Enter") name.blur(); });
    const others = S.voices.filter((o) => o.id !== v.id);
    const merge = document.createElement("select");
    merge.setAttribute("aria-label", `Merge ${v.name} into another speaker`);
    merge.append(Object.assign(document.createElement("option"), { value: "", textContent: "Same person as…" }));
    for (const o of others) merge.append(Object.assign(document.createElement("option"), { value: o.id, textContent: o.name }));
    merge.hidden = !others.length;
    merge.addEventListener("change", () => {
      if (merge.value && confirm(`Merge "${v.name}" into "${merge.selectedOptions[0].textContent}"?`)) {
        voiceAction(`/voices/${v.id}/merge`, "POST", { into: Number(merge.value) });
      } else merge.value = "";
    });
    li.append(chip, name, merge);
    list.append(li);
  }
}

async function voiceAction(path, method, body) {
  if (!S.sessionId) return;
  const res = await api(`/api/captions/session/${S.sessionId}${path}`, {
    method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) notice(await errorMessage(res), "error");
}

function onFeed(ev) {
  if (ev.type === "snapshot" || ev.type === "settings") renderVoices(ev.settings?.voices);
  else if (ev.type === "voices") renderVoices(ev.voices);
  if (renderer.apply(ev)) return;
  if (ev.type === "snapshot") setState(ev.status);
  else if (ev.type === "status") setState(ev);
  else if (ev.type === "error" && !ev.soft) notice(ev.message, "error");
}

function setState(st) {
  if (!st) return;
  S.state = st.state;
  const names = { idle: "Ready", loading: "Loading model…", listening: "Live", error: "Error" };
  $("state-text").textContent = S.wantOn || st.state !== "idle" ? (names[st.state] || st.state) : "Off";
  $("state-detail").textContent = st.message || "";
  const p = $("progress");
  p.hidden = !(st.state === "loading" && typeof st.progress === "number" && st.progress > 0);
  p.value = st.progress || 0;
  const btn = $("power");
  btn.classList.toggle("on", S.running && st.state === "listening");
  btn.classList.toggle("busy", S.wantOn && st.state === "loading");
  btn.classList.toggle("off", !S.wantOn);
  $("power-label").textContent = !S.wantOn ? "Start captions" : st.state === "loading" ? "Preparing…" : "Stop captions";
  btn.setAttribute("aria-pressed", String(S.wantOn));
  runClock(S.wantOn && st.state === "listening");
  document.body.dataset.state = !S.wantOn ? "off" : st.state === "listening" ? "live" : st.state === "loading" ? "loading" : st.state === "error" ? "error" : "off";
}

// ------------------------------------------------------------------ microphones + ingest
// Each microphone gets its own audio graph and its own ingest socket (?mic=1, ?mic=2, ...), so the server runs one
// recognizer per mic and labels the captions with that mic's name. Rows are numbered 1..n; only the last one can
// be removed, so a running microphone never changes its number.
const activeMics = () => Object.keys(S.mics).map(Number).sort((a, b) => a - b);
const maxMics = () => S.info?.max_mics || 4;
const micEl = (n, sel) => S.mics[n].row.querySelector(sel);

function addMicRow(n) {
  const saved = store.get();
  const row = $("mic-row-tpl").content.firstElementChild.cloneNode(true);
  row.dataset.color = String(((n - 1) % 8) + 1); // same colour as this mic's captions
  row.querySelector(".ch").textContent = n;
  const [devText, labelText] = row.querySelectorAll(".sr-only");
  devText.textContent = `Microphone ${n} device`;
  labelText.textContent = `Microphone ${n} name`;
  row.querySelector(".meter").setAttribute("aria-label", `Microphone ${n} level`);
  const label = row.querySelector(".mic-label");
  label.value = (saved.mic_labels || [])[n - 1] || "";
  const clean = row.querySelector(".mic-clean");
  clean.checked = (saved.micClean || [])[n - 1] ?? true;
  const remove = row.querySelector(".mic-remove");
  remove.setAttribute("aria-label", `Remove microphone ${n}`);
  S.mics[n] = { n, retry: 0, stats: null, row };
  $("mic-list").append(row);

  const dev = row.querySelector(".mic-dev");
  dev.addEventListener("change", () => { store.set({ [`mic${n}`]: dev.value }); checkSameDevice(); reopenMic(n); });
  label.addEventListener("input", onSettingsChange);
  clean.addEventListener("change", () => {
    store.set({ micClean: activeMics().map((k) => micEl(k, ".mic-clean").checked) });
    reopenMic(n);
  });
  remove.onclick = () => removeMicRow(n);
  if (S.devices) fillDevices(n);
  updateMicRows();
}

function removeMicRow(n) {
  if (n === 1 || n !== activeMics().at(-1)) return;
  if (S.wantOn) stopMic(n);
  S.mics[n].row.remove();
  delete S.mics[n];
  updateMicRows();
  onSettingsChange();
  $("add-mic").focus();
}

function updateMicRows() {
  const ns = activeMics();
  for (const n of ns) {
    micEl(n, ".mic-label").placeholder = detectionOn() ? "Name (empty: detect speakers)" : `Name (empty: Mic ${n})`;
    const btn = micEl(n, ".mic-remove");
    const removable = n > 1 && n === ns.at(-1);
    btn.style.visibility = removable ? "" : "hidden";
    btn.disabled = !removable;
  }
  $("add-mic").hidden = ns.length >= maxMics();
  store.set({ micCount: ns.length });
  checkSameDevice();
}

function addMic() {
  const n = activeMics().length + 1;
  if (n > maxMics()) return;
  addMicRow(n);
  onSettingsChange();
  micEl(n, ".mic-dev").focus();
  if (S.wantOn) startMic(n).catch((e) => notice(`Microphone ${n}: ` + micError(e), "error"));
}

function fillDevices(n) {
  const saved = store.get();
  const sel = micEl(n, ".mic-dev");
  const keep = sel.value || saved[`mic${n}`] || (n === 1 ? saved.mic : "") || "";
  sel.textContent = "";
  sel.appendChild(Object.assign(document.createElement("option"), { value: "", textContent: "Default microphone" }));
  S.devices.forEach((d, i) => sel.appendChild(Object.assign(document.createElement("option"), { value: d.deviceId, textContent: d.label || `Microphone ${i + 1}` })));
  sel.value = S.devices.some((d) => d.deviceId === keep) ? keep : "";
}

async function listMics() {
  S.devices = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "audioinput");
  activeMics().forEach(fillDevices);
  checkSameDevice();
}

function checkSameDevice() {
  const seen = new Map();
  let clash = null;
  for (const n of activeMics()) {
    const v = micEl(n, ".mic-dev").value;
    if (seen.has(v)) { clash = [seen.get(v), n]; break; }
    seen.set(v, n);
  }
  $("mic-hint").textContent = clash ? `Microphones ${clash[0]} and ${clash[1]} use the same device. Pick a different one for microphone ${clash[1]}.` : "";
}

// a changed device or clean-up setting takes effect at once while captions run
function reopenMic(n) {
  if (!S.wantOn || !S.mics[n]) return;
  closeMic(n);
  openMic(n).catch((e) => notice(`Microphone ${n}: ` + micError(e), "error"));
}

function micError(e) {
  return e.name === "NotAllowedError" ? "Microphone access was denied. Please allow it in the browser." : (e.message || String(e));
}

async function openMic(n) {
  const m = S.mics[n];
  const dev = micEl(n, ".mic-dev").value;
  // The browser's clean-up helps a room microphone; a clip-on microphone sounds better without it.
  const clean = micEl(n, ".mic-clean").checked;
  m.stream = await navigator.mediaDevices.getUserMedia({
    audio: { deviceId: dev ? { exact: dev } : undefined, channelCount: 1, echoCancellation: false, noiseSuppression: clean, autoGainControl: clean },
  });
  await listMics();
  // A 16 kHz context lets the browser resample properly. Firefox refuses to connect a microphone to a context
  // with another rate; then the context runs at the device rate and the worklet resamples (anti-aliased).
  let src;
  try {
    m.ctx = new AudioContext({ sampleRate: 16000, latencyHint: "interactive" });
    src = m.ctx.createMediaStreamSource(m.stream);
  } catch {
    m.ctx?.close().catch(() => {});
    m.ctx = new AudioContext({ latencyHint: "interactive" });
    src = m.ctx.createMediaStreamSource(m.stream);
  }
  await m.ctx.audioWorklet.addModule("/static/js/pcm-worklet.js");
  m.node = new AudioWorkletNode(m.ctx, "pcm-processor");
  const mute = m.ctx.createGain(); mute.gain.value = 0;
  src.connect(m.node).connect(mute).connect(m.ctx.destination);
  m.node.port.onmessage = (ev) => {
    if (S.mics[n] === m) micEl(n, ".meter i").style.width = Math.round(Math.min(1, ev.data.level * 6) * 100) + "%";
    if (m.ws && m.ws.readyState === WebSocket.OPEN && m.ready) m.ws.send(ev.data.pcm);
  };
  m.stream.getAudioTracks()[0].addEventListener("ended", () => {
    if (!S.wantOn || S.mics[n]?.stream !== m.stream) return;
    notice(`Microphone ${n} was disconnected.`, "error");
    if (n === 1) stop(); else stopMic(n);
  });
}

function closeMic(n) {
  const m = S.mics[n];
  if (!m) return;
  m.stream?.getTracks().forEach((t) => t.stop());
  m.node?.disconnect();
  m.ctx?.close().catch(() => {});
  m.stream = m.node = m.ctx = null;
  micEl(n, ".meter i").style.width = "0";
}

async function openIngest(n) {
  const m = S.mics[n];
  if (!m) return; // the row was removed meanwhile
  const proto = location.protocol === "https:" ? "wss" : "ws";
  m.ready = false;
  const ws = new WebSocket(`${proto}://${location.host}/api/captions/ws/ingest/${S.sessionId}?mic=${n}`);
  m.ws = ws;
  ws.binaryType = "arraybuffer";
  ws.onopen = () => ws.send(JSON.stringify({ type: "auth", secret: secret.get() }));
  ws.onmessage = (msg) => {
    const ev = JSON.parse(msg.data);
    if (ev.type === "ready") { m.ready = true; m.retry = 0; ws.send(JSON.stringify({ type: "start" })); }
    else if (ev.type === "start_failed") { notice(ev.message, "error"); stop(); }
    else if (ev.type === "pong") { m.stats = ev.stats; showStats(); }
  };
  ws.onclose = (e) => {
    m.ready = false;
    if (!S.wantOn || m.ws !== ws) return;
    if (e.code === 4401) {
      if (secret.ask(true)) { setTimeout(() => S.wantOn && openIngest(n), 0); return; }
      notice("Lecturer password required.", "error"); stop(); return;
    }
    if (e.code === 4409) { notice(`Microphone ${n} of this session is already running in another window.`, "error"); stop(); return; }
    if (e.code === 4404) { notice("The session no longer exists. Please start again.", "error"); S.sessionId = null; stop(); return; }
    m.retry += 1;
    if (m.retry > 8) { notice("Lost connection to the server.", "error"); stop(); return; }
    $("state-detail").textContent = "Reconnecting…";
    setTimeout(() => S.wantOn && m.ws === ws && openIngest(n), Math.min(500 * 2 ** m.retry, 8000));
  };
  clearInterval(m.pingTimer);
  m.pingTimer = setInterval(() => ws.readyState === 1 && ws.send(JSON.stringify({ type: "ping" })), 4000);
}

async function startMic(n) {
  await openMic(n);
  await openIngest(n);
}

function stopMic(n) {
  const m = S.mics[n];
  if (!m) return;
  clearInterval(m.pingTimer);
  if (m.ws && m.ws.readyState === 1) m.ws.send(JSON.stringify({ type: "stop" }));
  const ws = m.ws; m.ws = null; m.ready = false; m.stats = null;
  setTimeout(() => ws && ws.close(), 400);
  closeMic(n);
  showStats();
}

function showStats() {
  const box = $("stats");
  box.textContent = "";
  let slow = false;
  for (const n of activeMics()) {
    const st = S.mics[n].stats;
    if (!st) continue;
    const p = [];
    if (st.avg_first_words != null) p.push(`first words ${st.avg_first_words} s`);
    if (st.avg_final_latency != null) p.push(`sentence done ${st.avg_final_latency} s after pause`);
    if (st.utterances != null) p.push(`${st.utterances} ${st.utterances === 1 ? "sentence" : "sentences"}`);
    if (st.backlog) p.push(`${st.backlog} waiting`);
    if (p.length) box.append(Object.assign(document.createElement("span"), { textContent: (activeMics().length > 1 ? `Mic ${n}: ` : "") + p.join(", ") }));
    slow ||= st.backlog >= 3;
  }
  if (slow) box.append(Object.assign(document.createElement("span"), { className: "warn", textContent: "This model is too slow for live captions on this computer. Choose Nemotron or Parakeet, or use a GPU." }));
}

// Time on air, shown next to the Live lamp.
function runClock(on) {
  const el = $("clock");
  if (!on) { clearInterval(S.clockTimer); S.clockTimer = null; S.liveSince = null; el.hidden = true; return; }
  if (S.clockTimer) return;
  S.liveSince = Date.now();
  const tick = () => {
    const s = Math.floor((Date.now() - S.liveSince) / 1000);
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = String(s % 60).padStart(2, "0");
    el.textContent = h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
    el.dateTime = `PT${s}S`;
  };
  tick(); el.hidden = false;
  S.clockTimer = setInterval(tick, 1000);
}

async function start() {
  if (S.wantOn) return;
  notice("");
  S.wantOn = true;
  setState({ state: "loading", message: "Opening microphone…" });
  try {
    if (!(await ensureSession())) { S.wantOn = false; setState({ state: "idle" }); return; }
    for (const n of activeMics()) await openMic(n); // ask for every mic before streaming any
    S.running = true;
    for (const n of activeMics()) await openIngest(n);
  } catch (e) {
    notice("Start failed: " + micError(e), "error");
    stop();
  }
}

function stop() {
  S.wantOn = false;
  S.running = false;
  activeMics().forEach(stopMic);
  setState({ state: "idle", message: "" });
}

// ------------------------------------------------------------------ wiring
async function endSession() {
  if (!S.sessionId) return;
  if (!confirm("End this session? Captions stop, the caption screen disconnects, and the transcript is downloaded.")) return;
  stop();
  const sid = S.sessionId;
  try {
    // the session (and its transcript) is deleted on the server below, so download the transcript first
    const t = await api(`/api/captions/session/${sid}/transcript`);
    if (t.ok) saveBlob(await t.blob(), "captions.txt");
  } catch { /* ending the session matters more than the download */ }
  await api(`/api/captions/session/${sid}`, { method: "DELETE" }).catch(() => {});
  S.feed?.close(); S.feed = null; S.sessionId = null;
  S.code = S.joinUrl = null; showStudentsButton();
  setDesktopButton(false);
  renderer.reset(); renderVoices([]); $("share").hidden = true; $("stats").textContent = "";
  $("overlay-link").href = "/overlay";
}

function saveBlob(blob, name) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}

async function exportTranscript() {
  const res = await api(`/api/captions/session/${S.sessionId}/transcript`);
  if (!res.ok) { notice(await errorMessage(res), "error"); return; }
  saveBlob(await res.blob(), "captions.txt");
}

async function copy(text, btn) {
  try { await navigator.clipboard.writeText(text); const t = btn.textContent; btn.textContent = "Copied ✓"; setTimeout(() => (btn.textContent = t), 1500); }
  catch { prompt("Copy link:", text); }
}

async function init() {
  const res = await fetch("/api/captions/engines");
  if (!res.ok) { notice(await errorMessage(res), "error"); return; }
  S.info = await res.json();
  if (S.info.auth_required && !secret.get()) secret.ask(false);
  renderSettings(S.info);
  $("app").hidden = false;
  if (navigator.mediaDevices?.enumerateDevices) listMics().catch(() => {});
  if (!navigator.mediaDevices?.getUserMedia) notice("This browser or connection does not allow microphone access (HTTPS or localhost required).", "error");

  $("power").onclick = () => (S.wantOn ? stop() : start());
  for (const id of ["language", "polish", "local-model"]) $(id).addEventListener("change", onSettingsChange);
  $("diarize").addEventListener("change", () => { updateMicRows(); onSettingsChange(); });
  $("add-mic").onclick = addMic;

  $("clear").onclick = async () => { if (S.sessionId) await api(`/api/captions/session/${S.sessionId}/clear`, { method: "POST" }); else renderer.reset(); };
  $("overlay-link").addEventListener("click", openCaptionScreen);
  if (S.info.desktop_overlay?.available) {
    $("desktop-overlay").hidden = false;
    setDesktopButton(S.info.desktop_overlay.open);
    $("desktop-overlay").onclick = toggleDesktopOverlay;
  }
  $("copy-link").onclick = async (e) => { if (await ensureSession()) copy(overlayUrl(), e.target); };
  $("share-students").onclick = openShare;
  $("share-copy").onclick = (e) => copy(S.joinUrl, e.target);
  $("export").onclick = exportTranscript;
  $("end").onclick = endSession;
  window.addEventListener("beforeunload", (e) => { if (S.wantOn) { e.preventDefault(); e.returnValue = ""; } });
}
init();
