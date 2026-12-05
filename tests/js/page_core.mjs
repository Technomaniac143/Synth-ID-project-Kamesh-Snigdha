// Loads the watermark core of web/protect.html (everything up to `tagFor`) into a sandbox so it
// can be tested without a browser. The page keeps its code inline, so we cut it out of the HTML.
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import vm from "node:vm";

export const PAGE = fileURLToPath(new URL("../../web/protect.html", import.meta.url));

export function loadCore() {
  const html = readFileSync(PAGE, "utf8");
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  const start = script.indexOf("// ====");
  const end = script.indexOf("\n", script.indexOf("const tagFor="));
  if (start < 0 || end < 0) throw new Error("watermark core not found in web/protect.html");
  const exports = "({hashStr, rng, crc16, toBits, encodeOwner, makeLayout, setKey, tagFor, TILE, CELL, GRID, NSYNC, NCODED, DEMO_KEY})";
  return vm.runInNewContext(`${script.slice(start, end)}\n${exports}`, { Math, Float32Array, Int16Array, Array });
}
