// The live-check overlay (extension/overlay.js) in a simulated page: text equivalents for every
// colour cue, live-region announcements, and Esc / close clearing everything (run: npm test).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { JSDOM } from "jsdom";

const SRC = readFileSync(new URL("../../extension/overlay.js", import.meta.url), "utf8");

function page() {
  const dom = new JSDOM("<!doctype html><html><body><video></video></body></html>", { runScripts: "outside-only" });
  const { window } = dom;
  const listeners = new Set();
  window.chrome = {
    runtime: {
      onMessage: { addListener: (f) => listeners.add(f), removeListener: (f) => listeners.delete(f) },
    },
  };
  const ctx = new Proxy({}, { get: () => () => {}, set: () => true });   // canvas drawing is not under test
  window.HTMLCanvasElement.prototype.getContext = () => ctx;
  window.eval(SRC);
  const send = (msg) => listeners.forEach((f) => f(msg));
  const $ = (sel) => window.document.querySelector(sel);
  return { window, listeners, send, $ };
}

const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const event = (over = {}) => ({
  t: 75, audio_p: 0.9, video_p: 0.8, fused: 0.85, level: "red", segments: [], faces: [], models: { audio: true, video: true },
  ...over,
});

test("the panel is a named region with polite and assertive live regions", () => {
  const { $ } = page();
  assert.equal($(".sid-panel").getAttribute("role"), "region");
  assert.match($(".sid-panel").getAttribute("aria-label"), /deepfake/);
  assert.ok($('[role="status"][aria-live="polite"]'));
  assert.ok($('[role="alert"][aria-live="assertive"]'));
});

test("loading the script twice does not add a second panel", () => {
  const { window } = page();
  window.eval(SRC);
  assert.equal(window.document.querySelectorAll(".sid-panel").length, 1);
});

test("a likely-fake event updates the badge text and is announced assertively", async () => {
  const { send, $ } = page();
  send({ type: "synthid-event", data: event() });
  assert.equal($(".sid-badge").className, "sid-badge sid-red");
  assert.match($(".sid-badge").textContent, /Likely fake · 85%/);
  assert.match($(".sid-scores").textContent, /Voice: 90%\s+Face: 80%\s+Time: 01:15/);
  await wait(80);
  assert.match($('[role="alert"]').textContent, /likely deepfake at 1 min 15 s/);
});

test("the timeline and suspicious moments have text equivalents", () => {
  const { send, $ } = page();
  send({ type: "synthid-event", data: event({ level: "amber", fused: 0.55, segments: [{ start: 3, end: 9, level: "amber" }] }) });
  assert.match($("#sid-bars-desc").textContent, /1 seconds checked: 0 likely fake, 1 suspicious/);
  assert.match($(".sid-seg-list").textContent, /Suspicious: 00:03 to 00:09/);
});

test("faces are described in words, including where the heatmap points", () => {
  const { send, $ } = page();
  const heat = [[0.9, 0.1], [0.1, 0.1]];
  send({ type: "synthid-event", data: event({ faces: [{ id: 1, p: 0.8, box: [0.1, 0.1, 0.2, 0.2], heat }] }) });
  assert.match($(".sid-faces-text").textContent, /Face 1: Likely fake, 80% fake score; most suspicious area: upper left/);
  assert.equal($(".sid-faces").getAttribute("aria-hidden"), "true");
});

test("a missing model is stated, not hidden", () => {
  const { send, $ } = page();
  send({ type: "synthid-event", data: event({ models: { audio: false, video: true } }) });
  assert.match($(".sid-scores").textContent, /voice model missing/);
});

test("detector errors tell the user how to start it", () => {
  const { send, $ } = page();
  send({ type: "synthid-status", status: "error" });
  assert.match($(".sid-badge").textContent, /Detector not running/);
  assert.match($(".sid-scores").textContent, /python -m detect/);
});

test("Esc clears the panel, its results and the message listener", () => {
  const { window, listeners, $ } = page();
  $(".sid-panel").dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  assert.equal($(".sid-panel"), null);
  assert.equal($(".sid-faces"), null);
  assert.equal(listeners.size, 0);
  assert.equal(window.__synthidOverlay, false);
});

test("the close button is a labelled native button", () => {
  const { $ } = page();
  const close = $(".sid-close");
  assert.equal(close.tagName, "BUTTON");
  assert.equal(close.getAttribute("type"), "button");
  assert.match(close.getAttribute("aria-label"), /Close/);
  close.click();
  assert.equal($(".sid-panel"), null);
});
