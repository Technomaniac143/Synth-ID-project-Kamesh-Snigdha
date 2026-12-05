// Prints, as JSON, what the page's watermark core computes for a key and some owners.
// tests/test_web_parity.py compares this with synthid/wm_image.py's WebKey implementation.
import { loadCore } from "./page_core.mjs";

const [key = "synthid-demo-key-v1", ...owners] = process.argv.slice(2);
const core = loadCore();
core.setKey(key);
const lay = core.makeLayout(key);
console.log(JSON.stringify({
  chips: Array.from(lay.chips),
  bitOf: Array.from(lay.bitOf),
  owners: Object.fromEntries(owners.map((o) => [o, { tag: core.tagFor(o), code: core.encodeOwner(core.tagFor(o)) }])),
}));
