// Caption screen for the projector / students' second screen.
// ?session=ID  (required)  &size=40  &lines=3  &theme=dark|light|contrast|transparent
// &controls=0 (hide the buttons)  &hide=8 (fade out after N s without speech, 0 = never)  &off=1 (start hidden)
// &join=0|1 (room code + QR for students' phones in the corner; also the "Join code" button and the j key)
const q = new URLSearchParams(location.search);
const sid = q.get("session");
const stage = document.getElementById("stage");
const capsEl = document.getElementById("caps");
const hint = document.getElementById("hint");
const renderer = new CaptionFeed.Renderer(capsEl);
new ResizeObserver(() => renderer.scroll()).observe(capsEl);
const THEMES = [["dark", "Dark"], ["light", "Light"], ["contrast", "Contrast"], ["transparent", "Transparent"]];
const LINES = [1, 2, 3, 4, 5];

let prefs = { size: 40, lines: 3, theme: "dark", on: true, join: true };
try { Object.assign(prefs, JSON.parse(localStorage.getItem("cc-overlay") || "{}")); } catch {}
if (q.get("join") === "0" || q.get("join") === "1") prefs.join = q.get("join") === "1";
let joinCode = "";
let desktopOverlayAvailable = false;
if (q.get("size")) prefs.size = Math.max(16, Math.min(160, +q.get("size") || 40));
if (q.get("lines")) prefs.lines = Math.max(1, Math.min(6, +q.get("lines") || 3));
if (q.get("theme") && THEMES.some(([k]) => k === q.get("theme"))) prefs.theme = q.get("theme");
if (!THEMES.some(([k]) => k === prefs.theme)) prefs.theme = "dark"; // e.g. a removed theme saved in this browser
if (q.get("off") === "1") prefs.on = false;
if (q.get("controls") === "0") document.body.classList.add("nocontrols");
const hideAfter = q.has("hide") ? +q.get("hide") : 8;

function save() { try { localStorage.setItem("cc-overlay", JSON.stringify(prefs)); } catch {} }
function apply() {
  const r = document.documentElement.style;
  r.setProperty("--fs", prefs.size + "px");
  r.setProperty("--lines", prefs.lines);
  document.body.dataset.theme = prefs.theme;
  stage.classList.toggle("off", !prefs.on);
  const t = document.getElementById("b-toggle");
  t.querySelector("span").textContent = prefs.on ? "Captions on" : "Captions off";
  t.setAttribute("aria-pressed", String(prefs.on));
  document.querySelector("#b-lines span").textContent = prefs.lines + (prefs.lines === 1 ? " line" : " lines");
  document.querySelector("#b-theme span").textContent = THEMES.find(([k]) => k === prefs.theme)[1];
  document.getElementById("b-join").setAttribute("aria-pressed", String(prefs.join));
  document.getElementById("join-card").hidden = !(prefs.join && joinCode);
  renderer.scroll();
}
function showJoinCode(code) {
  if (!code || code === joinCode) return;
  joinCode = code;
  document.getElementById("join-code").textContent = code.length === 6 ? `${code.slice(0, 3)}-${code.slice(3)}` : code;
  document.getElementById("join-qr").src = `/api/captions/session/${encodeURIComponent(sid)}/qr.svg`;
  apply();
}
const $ = (id) => document.getElementById(id);
$("b-toggle").onclick = () => { prefs.on = !prefs.on; save(); apply(); };
$("b-join").onclick = () => { prefs.join = !prefs.join; save(); apply(); };
$("b-minus").onclick = () => { prefs.size = Math.max(16, prefs.size - 4); save(); apply(); };
$("b-plus").onclick = () => { prefs.size = Math.min(160, prefs.size + 4); save(); apply(); };
$("b-lines").onclick = () => { prefs.lines = LINES[(LINES.indexOf(prefs.lines) + 1) % LINES.length]; save(); apply(); };
$("b-theme").onclick = () => {
  const i = THEMES.findIndex(([k]) => k === prefs.theme);
  prefs.theme = THEMES[(i + 1) % THEMES.length][0]; save(); apply();
};
$("b-full").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.());
document.addEventListener("fullscreenchange", () => {
  const active = Boolean(document.fullscreenElement);
  $("b-full").setAttribute("aria-pressed", String(active));
  $("b-full").querySelector("span").textContent = active ? "Exit fullscreen" : "Fullscreen";
});
async function openNativeDesktopOverlay() {
  if (!sid) return false;
  let sec = "";
  try { sec = sessionStorage.getItem("cc-secret") || ""; } catch {}
  for (let attempt = 0; attempt < 3; attempt++) {
    const headers = { "Content-Type": "application/json" };
    if (sec) headers["X-Lecturer-Secret"] = sec;
    const res = await fetch(`/api/captions/session/${encodeURIComponent(sid)}/desktop-overlay`, {
      method: "POST",
      headers,
      body: JSON.stringify({ theme: "transparent", size: prefs.size, lines: prefs.lines }),
    });
    if (res.ok) return true;
    if (res.status === 401) {
      const v = prompt(attempt > 0 ? "Wrong lecturer password. Try again:" : "Lecturer password (LECTURER_SECRET on the server):");
      if (v === null) return false;
      sec = v.trim();
      try { if (sec) sessionStorage.setItem("cc-secret", sec); } catch {}
      continue;
    }
    return false;
  }
  return false;
}

$("b-pip").onclick = async () => {
  // Prefer the native transparent, frameless desktop bar when running locally.
  if (desktopOverlayAvailable && sid) {
    if (await openNativeDesktopOverlay()) return;
  }
  // Fallback: Document Picture-in-Picture keeps the captions floating above other windows (Chrome/Edge).
  if (!window.documentPictureInPicture) { alert("Pop-out is not supported by this browser (Chrome/Edge)."); return; }
  const pip = await documentPictureInPicture.requestWindow({ width: 900, height: 260 });
  for (const l of document.querySelectorAll('link[rel="stylesheet"]')) {
    const c = pip.document.createElement("link"); c.rel = "stylesheet"; c.href = l.href; pip.document.head.appendChild(c);
  }
  pip.document.body.dataset.theme = prefs.theme;
  pip.document.body.classList.add("nocontrols");
  pip.document.documentElement.style.cssText = document.documentElement.style.cssText;
  pip.document.body.appendChild(stage);
  pip.addEventListener("pagehide", () => document.body.appendChild(stage));
};
document.addEventListener("keydown", (e) => {
  if (e.key === "+" || e.key === "=") $("b-plus").click();
  else if (e.key === "-") $("b-minus").click();
  else if (e.key === "f") $("b-full").click();
  else if (e.key === "c") $("b-toggle").click();
  else if (e.key === "j") $("b-join").click();
});

// ---- auto-hide after a pause, empty state ----
let idleTimer = null;
function activity() {
  stage.classList.remove("idle");
  clearTimeout(idleTimer);
  if (hideAfter > 0) idleTimer = setTimeout(() => stage.classList.add("idle"), hideAfter * 1000);
}
function updateEmpty() { stage.classList.toggle("empty", capsEl.children.length === 0); }

if (!sid) {
  hint.textContent = "Open the overlay link from the lecturer console to see captions.";
} else {
  hint.textContent = "Waiting for captions…";
  CaptionFeed.connect(sid, {
    onConnection(ok) { if (!ok) hint.textContent = "Reconnecting…"; else if (!capsEl.children.length) hint.textContent = "Waiting for captions…"; },
    onEvent(ev) {
      if (renderer.apply(ev)) { activity(); updateEmpty(); if (capsEl.children.length) hint.textContent = ""; }
      else if (ev.type === "status" && ev.state === "loading") hint.textContent = ev.message || "Loading model…";
      else if (ev.type === "ended") hint.textContent = "The session has ended.";
      if (ev.type === "snapshot" && ev.status?.state === "loading") hint.textContent = ev.status.message || "";
      if (ev.type === "snapshot") showJoinCode(ev.code);
      else if (ev.type === "ended") { joinCode = ""; apply(); }
    },
  });
  // the short address students can type if they don't scan the QR code
  fetch("/api/captions/engines").then((r) => (r.ok ? r.json() : null)).then((info) => {
    if (info?.lan_ready && info.public_url) $("join-url").textContent = info.public_url.replace(/^https?:\/\//, "") + "/watch";
    if (info?.desktop_overlay?.available) {
      desktopOverlayAvailable = true;
      $("b-pip").title = "Transparent floating desktop bar";
    }
  }).catch(() => {});
}
apply(); updateEmpty();
