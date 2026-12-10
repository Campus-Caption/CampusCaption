// Caption screen for the projector / students' second screen.
// ?session=ID  (required)  &size=40  &lines=3  &theme=dark|light|contrast|transparent
// &controls=0 (hide the buttons)  &hide=8 (fade out after N s without speech, 0 = never)  &off=1 (start hidden)
// &join=0|1 (room code + QR for students' phones in the corner; also the "Join code" button and the j key)
// Share screen (button or s key): shows a window or screen the lecturer picks, e.g. the slideshow, full size with the
// captions on top like subtitles. Floating text over slides without installing the desktop app.
const q = new URLSearchParams(location.search);
const sid = q.get("session");
const stage = document.getElementById("stage");
const capsEl = document.getElementById("caps");
const hint = document.getElementById("hint");
const renderer = new CaptionFeed.Renderer(capsEl);
const $ = (id) => document.getElementById(id);
const THEMES = [["dark", "Dark"], ["light", "Light"], ["contrast", "Contrast"], ["transparent", "No box"]];
const LINES = [1, 2, 3, 4, 5];

let prefs = { size: 40, lines: 3, theme: "dark", on: true, join: true };
try { Object.assign(prefs, JSON.parse(localStorage.getItem("cc-overlay") || "{}")); } catch {}
if (q.get("join") === "0" || q.get("join") === "1") prefs.join = q.get("join") === "1";
let joinCode = "";
if (q.get("size")) prefs.size = Math.max(16, Math.min(160, +q.get("size") || 40));
if (q.get("lines")) prefs.lines = Math.max(1, Math.min(6, +q.get("lines") || 3));
if (q.get("theme") && THEMES.some(([k]) => k === q.get("theme"))) prefs.theme = q.get("theme");
if (!THEMES.some(([k]) => k === prefs.theme)) prefs.theme = "dark"; // e.g. a removed theme saved in this browser
if (q.get("off") === "1") prefs.on = false;
if (q.get("controls") === "0") document.body.classList.add("nocontrols");
const hideAfter = q.has("hide") ? +q.get("hide") : 8;

let sharing = null;  // the MediaStream while a window or screen is shown behind the captions
let joinOnSlides = false;  // while sharing, the room code would cover the slides: hidden unless asked for (j key)
// While sharing, captions always look like subtitles over the slides, whatever theme is chosen for the plain screen.
const theme = () => (sharing ? "transparent" : prefs.theme);

function save() { try { localStorage.setItem("cc-overlay", JSON.stringify(prefs)); } catch {} }
function apply() {
  const r = document.documentElement.style;
  r.setProperty("--fs", prefs.size + "px");
  r.setProperty("--lines", prefs.lines);
  document.body.dataset.theme = theme();
  document.body.classList.toggle("sharing", !!sharing);
  $("b-share").textContent = sharing ? "Stop sharing" : "Share screen";
  $("b-share").setAttribute("aria-pressed", String(!!sharing));
  stage.classList.toggle("off", !prefs.on);
  const t = document.getElementById("b-toggle");
  t.textContent = "Captions: " + (prefs.on ? "on" : "off");
  t.setAttribute("aria-pressed", String(prefs.on));
  document.getElementById("b-lines").textContent = prefs.lines + (prefs.lines === 1 ? " line" : " lines");
  document.getElementById("b-theme").textContent = THEMES.find(([k]) => k === prefs.theme)[1];
  const join = sharing ? joinOnSlides : prefs.join;
  document.getElementById("b-join").setAttribute("aria-pressed", String(join));
  document.getElementById("join-card").hidden = !(join && joinCode);
  renderer.scroll();
  fitWhole();
}
// Subtitle mode (theme "transparent"): show only the newest sentences that fit completely, like YouTube does,
// so the box of an older sentence is never cut off at the top edge.
function fitWhole() {
  const lines = [...capsEl.children];
  if (theme() !== "transparent") { lines.forEach((l) => (l.hidden = false)); return; }
  const room = Math.min(parseFloat(getComputedStyle(capsEl).maxHeight) || Infinity, capsEl.parentElement.clientHeight);
  let used = 0;
  for (let i = lines.length - 1; i >= 0; i--) {
    lines[i].hidden = false;
    const h = lines[i].offsetHeight + parseFloat(getComputedStyle(lines[i]).marginBottom || 0);
    if (i < lines.length - 1 && used + h > room + 1) { for (let j = i; j >= 0; j--) lines[j].hidden = true; break; }
    used += h;
  }
}
function showJoinCode(code) {
  if (!code || code === joinCode) return;
  joinCode = code;
  document.getElementById("join-code").textContent = code.length === 6 ? `${code.slice(0, 3)}-${code.slice(3)}` : code;
  document.getElementById("join-qr").src = `/api/captions/session/${encodeURIComponent(sid)}/qr.svg`;
  apply();
}
$("b-toggle").onclick = () => { prefs.on = !prefs.on; save(); apply(); };
$("b-join").onclick = () => {
  if (sharing) joinOnSlides = !joinOnSlides; else { prefs.join = !prefs.join; save(); }
  apply();
};
$("b-minus").onclick = () => { prefs.size = Math.max(16, prefs.size - 4); save(); apply(); };
$("b-plus").onclick = () => { prefs.size = Math.min(160, prefs.size + 4); save(); apply(); };
$("b-lines").onclick = () => { prefs.lines = LINES[(LINES.indexOf(prefs.lines) + 1) % LINES.length]; save(); apply(); };
$("b-theme").onclick = () => {
  const i = THEMES.findIndex(([k]) => k === prefs.theme);
  prefs.theme = THEMES[(i + 1) % THEMES.length][0]; save(); apply();
};
$("b-full").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.());
$("b-pip").onclick = async () => {
  // Document Picture-in-Picture keeps the captions floating above other windows (Chrome/Edge).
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
async function startShare() {
  if (!navigator.mediaDevices?.getDisplayMedia) { alert("Share screen is not supported by this browser (Chrome/Edge)."); return; }
  let stream;
  try {
    stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: { ideal: 30 } }, audio: false,
      selfBrowserSurface: "exclude",   // never this tab itself: that would mirror endlessly
      surfaceSwitching: "include",      // Chrome's "share this tab instead" button
    });
  } catch { return; }                   // the lecturer cancelled the picker
  sharing = stream;
  joinOnSlides = false;
  const v = $("screen");
  v.srcObject = stream;
  v.hidden = false;
  stream.getVideoTracks()[0].addEventListener("ended", stopShare);  // "Stop sharing" in the browser's own bar
  apply();
}
function stopShare() {
  if (!sharing) return;
  sharing.getTracks().forEach((t) => t.stop());
  sharing = null;
  const v = $("screen");
  v.srcObject = null;
  v.hidden = true;
  apply();
}
$("b-share").onclick = () => (sharing ? stopShare() : startShare());
document.addEventListener("keydown", (e) => {
  if (e.key === "+" || e.key === "=") $("b-plus").click();
  else if (e.key === "-") $("b-minus").click();
  else if (e.key === "f") $("b-full").click();
  else if (e.key === "c") $("b-toggle").click();
  else if (e.key === "j") $("b-join").click();
  else if (e.key === "s") $("b-share").click();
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
  hint.textContent = "No ?session=… in the address. Please copy the link from the console.";
} else {
  hint.textContent = "Waiting for captions…";
  CaptionFeed.connect(sid, {
    onConnection(ok) { if (!ok) hint.textContent = "Reconnecting…"; else if (!capsEl.children.length) hint.textContent = "Waiting for captions…"; },
    onEvent(ev) {
      if (renderer.apply(ev)) { activity(); updateEmpty(); fitWhole(); if (capsEl.children.length) hint.textContent = ""; }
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
  }).catch(() => {});
}
apply(); updateEmpty();
