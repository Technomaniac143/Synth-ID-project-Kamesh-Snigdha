// Unit tests for the watermark core of web/protect.html (run: npm test).
import assert from "node:assert/strict";
import test from "node:test";
import { loadCore } from "./page_core.mjs";

const core = loadCore();

test("hashStr is 32-bit FNV-1a (values from synthid/wm_image.py _fnv1a)", () => {
  assert.equal(core.hashStr(""), 2166136261);
  assert.equal(core.hashStr("abc"), 440920331);
  assert.equal(core.hashStr("synthid-demo-key-v1|layout"), 3115514086);
});

test("rng is mulberry32 (values from synthid/wm_image.py _mulberry32)", () => {
  const r = core.rng(12345);
  for (const want of [0.9797282677609473, 0.3067522644996643, 0.484205421525985]) {
    assert.ok(Math.abs(r() - want) < 1e-15);
  }
});

test("crc16 is CRC-16/CCITT-FALSE (check value of '123456789' is 0x29B1)", () => {
  const bits = [..."123456789"].flatMap((ch) => core.toBits(ch.charCodeAt(0), 8));
  assert.equal(core.crc16(bits), 0x29b1);
});

test("an owner tag encodes to exactly the number of coded cells", () => {
  const code = core.encodeOwner(core.tagFor("Alice"));
  assert.equal(code.length, core.NCODED);
  assert.ok(code.every((b) => b === 0 || b === 1));
});

test("owner names are case- and space-insensitive; blank means the default owner", () => {
  assert.equal(core.tagFor("  Alice "), core.tagFor("alice"));
  assert.equal(core.tagFor(""), core.tagFor("Synth-ID user"));
  assert.notEqual(core.tagFor("alice"), core.tagFor("bob"));
});

test("layout: every non-sync cell carries a coded bit, each bit spread over several cells", () => {
  const { chips, bitOf } = core.makeLayout(core.DEMO_KEY);
  assert.equal(chips.length, core.GRID * core.GRID);
  assert.ok(chips.every((c) => c === 1 || c === -1));
  const data = Array.from(bitOf).filter((b) => b >= 0);
  assert.equal(data.length, core.GRID * core.GRID - core.NSYNC);
  assert.equal(new Set(data).size, core.NCODED);
});

test("different keys give different layouts", () => {
  const a = core.makeLayout(core.DEMO_KEY).chips, b = core.makeLayout("another key").chips;
  assert.notDeepEqual(Array.from(a), Array.from(b));
});
