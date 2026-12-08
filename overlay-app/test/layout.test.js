"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const { bounds, windowHeight, overlayUrl, normalizeSettings, SIZES } = require("../lib/layout");
const { currentSession } = require("../lib/session");

const screen = { x: 0, y: 0, width: 1920, height: 1040 };

test("height grows with lines and size", () => {
  assert.ok(windowHeight(44, 2) > windowHeight(44, 1));
  assert.ok(windowHeight(56, 2) > windowHeight(44, 2));
});

test("window is centred horizontally and sits at the chosen height", () => {
  const b = bounds(screen, { size: 44, lines: 2, position: "bottom" });
  assert.ok(Math.abs(b.x * 2 + b.width - screen.width) <= 1);
  assert.ok(b.y + b.height < screen.height && b.y > screen.height / 2);
  const c = bounds(screen, { size: 44, lines: 2, position: "center" });
  assert.equal(c.y * 2 + c.height, screen.height);
  const t = bounds(screen, { size: 44, lines: 2, position: "top" });
  assert.ok(t.y < 100);
});

test("respects a work area that does not start at 0,0 (second monitor, taskbar)", () => {
  const area = { x: 1920, y: 40, width: 1280, height: 680 };
  const b = bounds(area, { size: 44, lines: 3, position: "bottom" });
  assert.ok(b.x >= area.x && b.x + b.width <= area.x + area.width);
  assert.ok(b.y >= area.y && b.y + b.height <= area.y + area.height);
});

test("never taller than a tiny screen", () => {
  const b = bounds({ x: 0, y: 0, width: 800, height: 120 }, { size: 72, lines: 3, position: "bottom" });
  assert.ok(b.height <= 120 && b.y >= 0);
});

test("overlay url asks for the floating-text mode without buttons or join card", () => {
  const u = new URL(overlayUrl("http://127.0.0.1:8080/", "abc", { size: 44, lines: 2 }));
  assert.equal(u.origin + u.pathname, "http://127.0.0.1:8080/overlay");
  assert.equal(u.searchParams.get("session"), "abc");
  assert.equal(u.searchParams.get("theme"), "transparent");
  assert.equal(u.searchParams.get("controls"), "0");
  assert.equal(u.searchParams.get("join"), "0");
  assert.equal(u.searchParams.get("lines"), "2");
});

test("stored settings are repaired", () => {
  assert.deepEqual(normalizeSettings(null), { size: SIZES.M, lines: 2, position: "bottom", display: 0, on: true });
  const s = normalizeSettings({ size: 999, lines: 9, position: "left", display: -1, on: false });
  assert.deepEqual(s, { size: SIZES.M, lines: 2, position: "bottom", display: 0, on: false });
  assert.equal(normalizeSettings({ size: 56, lines: 1, position: "top" }).lines, 1);
});

test("currentSession: id, none, unreachable", async () => {
  const ok = (body, status = 200) => async () => ({ ok: status === 200, json: async () => body });
  assert.equal(await currentSession("http://x", ok({ session_id: "s1" })), "s1");
  assert.equal(await currentSession("http://x", ok({ session_id: null })), null);
  assert.equal(await currentSession("http://x", ok({}, 403)), undefined);
  assert.equal(await currentSession("http://x", async () => { throw new Error("down"); }), undefined);
});

test("confirmation card says whether the server is reachable and escapes the address", () => {
  const { welcomeHtml, previewHtml, dataUrl } = require("../lib/welcome");
  assert.match(welcomeHtml({ connected: true, server: "http://127.0.0.1:8080" }), /Connected to CampusCaption/);
  assert.match(welcomeHtml({ connected: false, server: "http://x" }), /Waiting for CampusCaption/);
  assert.match(welcomeHtml({ connected: true, again: true, server: "http://x" }), /already running/);
  assert.ok(!welcomeHtml({ connected: true, server: 'http://x/"><script>' }).includes('"><script>'));
  assert.match(previewHtml({ size: 56 }), /56px/);
  assert.ok(dataUrl("<p>a b</p>").startsWith("data:text/html;charset=utf-8,%3Cp%3Ea%20b"));
});
