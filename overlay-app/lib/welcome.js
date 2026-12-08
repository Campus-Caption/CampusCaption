// The two small pages the app shows itself: the confirmation card on start and the caption preview.
"use strict";

const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const dataUrl = (html) => "data:text/html;charset=utf-8," + encodeURIComponent(html);

/** Confirmation card: the app is running, where captions appear, and where the settings are. */
function welcomeHtml({ connected, again = false, server }) {
  const title = again ? "CampusCaption Overlay is already running" : "CampusCaption Overlay is running";
  const status = connected
    ? `<p class="ok"><span class="dot"></span>Connected to CampusCaption</p>`
    : `<p class="wait"><span class="dot"></span>Waiting for CampusCaption. Start it (run.bat) and this connects by itself.</p>`;
  return `<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>CampusCaption Overlay</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<style>
  html, body { margin: 0; height: 100%; background: transparent; font: 15px/1.45 "Segoe UI", system-ui, sans-serif; color: #111; }
  .card { box-sizing: border-box; height: 100%; padding: 22px 24px 20px; background: #fff; border-radius: 12px;
          border-top: 6px solid #d7263d; box-shadow: inset 0 0 0 1px #ddd; display: flex; flex-direction: column; }
  h1 { margin: 0 0 6px; font-size: 19px; display: flex; align-items: center; gap: 10px; }
  h1 svg { width: 22px; height: 22px; flex: none; }
  p { margin: 0 0 8px; } .muted { color: #555; }
  .ok, .wait { display: flex; gap: 8px; align-items: baseline; font-weight: 600; }
  .dot { width: 9px; height: 9px; border-radius: 50%; flex: none; transform: translateY(-1px); }
  .ok .dot { background: #1a7f37; } .wait .dot { background: #c48a00; }
  kbd { font: 600 13px "Segoe UI", sans-serif; padding: 1px 6px; border: 1px solid #bbb; border-bottom-width: 2px; border-radius: 4px; }
  .actions { margin-top: auto; display: flex; gap: 8px; justify-content: flex-end; }
  button, a.btn { font: 600 14px "Segoe UI", sans-serif; padding: 8px 16px; border-radius: 7px; cursor: pointer; text-decoration: none; }
  button { border: 0; background: #c8003c; color: #fff; } button:hover { background: #111; }
  a.btn { color: #111; box-shadow: inset 0 0 0 1px #bbb; } a.btn:hover { box-shadow: inset 0 0 0 1px #111; }
</style></head><body><div class="card">
  <h1><svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="11" fill="#1a7f37"/><path d="M7 12.5l3.2 3.2L17 9" fill="none" stroke="#fff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>${esc(title)}</h1>
  ${status}
  <p class="muted">Captions appear at the bottom of your screen, above your slides, as soon as you start captions in the console. You can keep clicking through your slides as usual.</p>
  <p class="muted">Text size, lines and position: the CampusCaption icon in the taskbar, next to the clock. Show or hide captions: <kbd>Ctrl</kbd> + <kbd>Alt</kbd> + <kbd>C</kbd>.</p>
  <div class="actions"><a class="btn" href="${esc(server)}" target="_blank">Open console</a><button id="ok" autofocus>Got it</button></div>
</div><script>document.getElementById("ok").onclick = () => window.close();
document.addEventListener("keydown", (e) => { if (e.key === "Escape" || e.key === "Enter") window.close(); });</script></body></html>`;
}

/** What captions will look like, shown in the caption window while the confirmation card is open. */
function previewHtml({ size }) {
  return `<!DOCTYPE html><html><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<style>
  html, body { margin: 0; height: 100%; background: transparent; overflow: hidden; }
  body { display: flex; flex-direction: column; justify-content: flex-end; align-items: center;
         font: 500 ${Number(size) || 44}px/1.35 "Atkinson Hyperlegible Next", "Segoe UI", system-ui, sans-serif; color: #fff; }
  p { margin: 0 0 .2em; padding: .08em .45em .12em; background: rgba(8, 8, 8, .78); border-radius: .18em; max-width: 100%; text-align: center; }
</style></head><body><p>Captions will appear here, like this.</p></body></html>`;
}

module.exports = { welcomeHtml, previewHtml, dataUrl };
