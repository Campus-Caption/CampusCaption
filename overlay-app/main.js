// CampusCaption Overlay: a transparent, click-through, always-on-top window that shows the live captions
// on the lecturer's screen, above PowerPoint or whatever else is open. It finds the running session on its own.
//
//   CampusCaptionOverlay.exe [--server=http://127.0.0.1:8080]
//
// Controls live in the tray icon (bottom-right of the taskbar) and Ctrl+Alt+C toggles the captions.
"use strict";
const { app, BrowserWindow, Tray, Menu, globalShortcut, screen, nativeImage, shell } = require("electron");
const fs = require("fs");
const path = require("path");
const { SIZES, POSITIONS, bounds, overlayUrl } = require("./lib/layout");
const { currentSession } = require("./lib/session");
const settingsStore = require("./lib/settings");
const { welcomeHtml, previewHtml, dataUrl } = require("./lib/welcome");

const argv = process.argv.slice(1);
const arg = (name) => (argv.find((a) => a.startsWith(`--${name}=`)) || "").split("=").slice(1).join("=");
const SERVER = (arg("server") || process.env.CAMPUSCAPTION_URL || "http://127.0.0.1:8080").replace(/\/+$/, "");
const SELFTEST = arg("selftest");            // folder: write a screenshot + report there and quit (used by the tests)
const POLL_MS = 1000;
const PREVIEW_MS = 12000;                    // how long the sample caption shows after start

if (!app.requestSingleInstanceLock()) app.quit();

let win = null, tray = null, welcome = null, settings = null, sessionId = null, serverUp = false, poll = null, loadedUrl = "";
let previewUntil = 0;
const dir = () => app.getPath("userData");

// ------------------------------------------------------------------ window
function targetDisplay() {
  const all = screen.getAllDisplays();
  return all[settings.display] || screen.getPrimaryDisplay();
}

function layout() {
  if (!win) return;
  win.setBounds(bounds(targetDisplay().workArea, settings));
}

function createWindow() {
  win = new BrowserWindow({
    transparent: true, frame: false, show: false, resizable: false, movable: false, focusable: false,
    skipTaskbar: true, hasShadow: false, alwaysOnTop: true, fullscreenable: false, backgroundColor: "#00000000",
    webPreferences: { contextIsolation: true, sandbox: true, backgroundThrottling: false },
  });
  win.setAlwaysOnTop(true, "screen-saver");          // above full-screen slideshows too
  win.setIgnoreMouseEvents(true);                      // clicks go to the slides underneath
  win.setVisibleOnAllWorkspaces(true, { visibleOnFullScreen: true });
  win.webContents.on("did-fail-load", () => { loadedUrl = ""; });   // retried on the next poll
  // The page comes from the CampusCaption server: never show a stale copy after the server was updated.
  win.webContents.session.clearCache();
  layout();
}

const previewing = () => Date.now() < previewUntil;

function sync() {
  // Show the window while there is a session (or the sample caption) and the captions are switched on.
  if (!win) return;
  const wanted = settings.on && ((!!sessionId && serverUp) || previewing());
  if (wanted && !win.isVisible()) win.showInactive();
  if (!wanted && win.isVisible()) win.hide();
  if (tray) tray.setToolTip(!serverUp ? "CampusCaption: waiting for the server…" : !sessionId ? "CampusCaption: no session yet"
    : settings.on ? "CampusCaption: captions on (Ctrl+Alt+C to hide)" : "CampusCaption: captions hidden (Ctrl+Alt+C)");
}

function loadPage() {
  if (!win) return;
  const url = sessionId && serverUp ? overlayUrl(SERVER, sessionId, settings)
    : previewing() ? dataUrl(previewHtml(settings)) : "about:blank";
  if (url === loadedUrl) return;
  loadedUrl = url;
  win.loadURL(url);
}

async function tick() {
  const id = await currentSession(SERVER);
  serverUp = id !== undefined;
  if (id !== undefined) sessionId = id;
  loadPage();
  sync();
}

// ------------------------------------------------------------------ confirmation on start
function showWelcome(again = false) {
  previewUntil = Date.now() + PREVIEW_MS;     // also show a sample caption where the real ones will appear
  setTimeout(() => { loadPage(); sync(); }, PREVIEW_MS + 50);
  loadPage(); sync();
  if (welcome && !welcome.isDestroyed()) welcome.close();
  welcome = new BrowserWindow({
    width: 480, height: 300, center: true, frame: false, transparent: true, resizable: false, maximizable: false,
    minimizable: false, alwaysOnTop: true, show: false, title: "CampusCaption Overlay", backgroundColor: "#00000000",
    webPreferences: { contextIsolation: true, sandbox: true },
  });
  welcome.webContents.setWindowOpenHandler(({ url }) => {
    if (/^https?:/.test(url)) shell.openExternal(url);
    return { action: "deny" };
  });
  welcome.loadURL(dataUrl(welcomeHtml({ connected: serverUp, again, server: SERVER })));
  welcome.once("ready-to-show", () => { welcome.show(); welcome.focus(); });
  welcome.on("closed", () => { welcome = null; });
}

// ------------------------------------------------------------------ settings + tray
function change(patch) {
  settings = { ...settings, ...patch };
  settingsStore.save(dir(), settings);
  layout();
  loadedUrl = "";          // size and lines are part of the page address
  loadPage();
  sync();
  buildMenu();
}

function buildMenu() {
  if (!tray) return;
  const radio = (label, checked, onClick) => ({ label, type: "radio", checked, click: onClick });
  tray.setContextMenu(Menu.buildFromTemplate([
    { label: "Show captions (Ctrl+Alt+C)", type: "checkbox", checked: settings.on, click: () => change({ on: !settings.on }) },
    { type: "separator" },
    { label: "Text size", submenu: Object.entries(SIZES).map(([k, v]) => radio(k, settings.size === v, () => change({ size: v }))) },
    { label: "Lines", submenu: [1, 2, 3].map((n) => radio(`${n} ${n === 1 ? "line" : "lines"}`, settings.lines === n, () => change({ lines: n }))) },
    { label: "Position", submenu: POSITIONS.map((p) => radio(p[0].toUpperCase() + p.slice(1), settings.position === p, () => change({ position: p }))) },
    { label: "Screen", submenu: screen.getAllDisplays().map((d, i) => radio(`Screen ${i + 1} (${d.size.width}×${d.size.height})`, settings.display === i, () => change({ display: i }))) },
    { type: "separator" },
    { label: "Help and sample caption", click: () => showWelcome(true) },
    { label: "Open CampusCaption console", click: () => shell.openExternal(SERVER) },
    { label: "Quit", click: () => app.quit() },
  ]));
}

function createTray() {
  const icon = nativeImage.createFromPath(path.join(__dirname, "assets", "icon.png")).resize({ width: 24, height: 24 });
  tray = new Tray(icon);
  tray.on("click", () => change({ on: !settings.on }));
  buildMenu();
}

// ------------------------------------------------------------------ self test (no human needed)
async function selftest() {
  fs.mkdirSync(SELFTEST, { recursive: true });
  await new Promise((r) => setTimeout(r, 4500));            // let the page load and the captions render
  const image = await win.webContents.capturePage();
  fs.writeFileSync(path.join(SELFTEST, "overlay.png"), image.toPNG());
  const { width, height } = image.getSize();
  const px = image.toBitmap();                              // BGRA
  let opaque = 0, translucent = 0;
  for (let i = 3; i < px.length; i += 4) { if (px[i] === 255) opaque++; else if (px[i] > 0) translucent++; }
  fs.writeFileSync(path.join(SELFTEST, "report.json"), JSON.stringify({
    session: sessionId, visible: win.isVisible(), bounds: win.getBounds(), alwaysOnTop: win.isAlwaysOnTop(),
    focusable: win.isFocusable(), frame: false, width, height, totalPixels: width * height, opaque, translucent,
    url: win.webContents.getURL(),
  }, null, 2));
  showWelcome();                                            // and the confirmation card the lecturer sees on start
  await new Promise((r) => setTimeout(r, 2000));
  if (welcome) fs.writeFileSync(path.join(SELFTEST, "welcome.png"), (await welcome.webContents.capturePage()).toPNG());
  app.quit();
}

app.whenReady().then(async () => {
  settings = settingsStore.load(dir());
  if (SELFTEST) settings = { ...settings, on: true };
  createWindow();
  createTray();
  globalShortcut.register("Control+Alt+C", () => change({ on: !settings.on }));
  screen.on("display-added", () => { layout(); buildMenu(); });
  screen.on("display-removed", () => { if (settings.display >= screen.getAllDisplays().length) change({ display: 0 }); else { layout(); buildMenu(); } });
  screen.on("display-metrics-changed", layout);
  await tick();                                 // know whether the server is up before saying so
  poll = setInterval(tick, POLL_MS);
  if (SELFTEST) selftest(); else showWelcome();
});

app.on("second-instance", () => { if (settings) { change({ on: true }); showWelcome(true); } });
app.on("window-all-closed", (e) => e.preventDefault());   // a tray app: keep running without a window
app.on("will-quit", () => { clearInterval(poll); globalShortcut.unregisterAll(); });
