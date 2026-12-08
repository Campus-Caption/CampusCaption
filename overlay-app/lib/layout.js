// Pure geometry + URL helpers for the overlay window (no Electron here, so they are unit-testable).
"use strict";

const SIZES = { S: 32, M: 44, L: 56, XL: 72 };   // caption text size in px
const POSITIONS = ["bottom", "center", "top"];
const LINES = [1, 2, 3];
const EDGE_MARGIN = 48;                          // px between the window and the screen edge
const LINE_HEIGHT = 1.75;                        // must match the transparent theme's .cap-scroll in overlay.css

function clamp(n, lo, hi) { return Math.max(lo, Math.min(hi, n)); }

/** Height needed for `lines` lines of `size`px text, plus a little room for the text outline. */
function windowHeight(size, lines) {
  return Math.ceil(size * LINE_HEIGHT * lines) + 16;
}

/** Window rectangle inside `area` ({x, y, width, height}, the display's work area). */
function bounds(area, { size, lines, position }) {
  const width = Math.round(Math.min(area.width * 0.86, 1800));
  const height = Math.min(windowHeight(size, lines), area.height);
  const x = Math.round(area.x + (area.width - width) / 2);
  let y;
  if (position === "top") y = area.y + EDGE_MARGIN;
  else if (position === "center") y = area.y + Math.round((area.height - height) / 2);
  else y = area.y + area.height - height - EDGE_MARGIN;
  return { x, y: Math.round(clamp(y, area.y, area.y + area.height - height)), width, height };
}

/** The overlay page of the CampusCaption server, in its floating-text mode. */
function overlayUrl(server, sessionId, { size, lines }) {
  const q = new URLSearchParams({ session: sessionId, theme: "transparent", controls: "0", join: "0", size: String(size), lines: String(lines), hide: "8" });
  return `${server.replace(/\/+$/, "")}/overlay?${q}`;
}

/** Fill in / repair stored settings. Anything unknown falls back to the default. */
function normalizeSettings(raw) {
  const s = raw && typeof raw === "object" ? raw : {};
  return {
    size: Object.values(SIZES).includes(s.size) ? s.size : SIZES.M,
    lines: LINES.includes(s.lines) ? s.lines : 2,
    position: POSITIONS.includes(s.position) ? s.position : "bottom",
    display: Number.isInteger(s.display) && s.display >= 0 ? s.display : 0,
    on: s.on !== false,
  };
}

module.exports = { SIZES, POSITIONS, LINES, windowHeight, bounds, overlayUrl, normalizeSettings };
