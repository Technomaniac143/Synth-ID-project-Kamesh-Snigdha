// ESLint for the browser code: the Chrome extension and the Node tests that exercise it.
// web/protect.html keeps its code inline (it runs offline from one file); tests/js/watermark.test.mjs
// loads and runs that script, and scripts/csp_hashes.py pins it in the page's CSP.
import js from "@eslint/js";
import globals from "globals";

export default [
  { ignores: ["node_modules/", ".venv/", "**/*.min.js"] },
  js.configs.recommended,
  {
    files: ["extension/**/*.js"],
    languageOptions: {
      ecmaVersion: 2023,
      sourceType: "script",
      globals: { ...globals.browser, ...globals.webextensions, AudioWorkletProcessor: "readonly", registerProcessor: "readonly", sampleRate: "readonly" },
    },
    rules: {
      "no-unused-vars": ["error", { args: "after-used", caughtErrors: "none" }],
      eqeqeq: ["error", "smart"],
      "no-var": "error",
      "prefer-const": "error",
      // window.stop / window.status / window.name exist, so a typo or half-done rename would still run
      "no-restricted-globals": ["error", "stop", "status", "name", "event", "close", "open"],
    },
  },
  {
    files: ["tests/js/**/*.mjs", "eslint.config.mjs"],
    languageOptions: { ecmaVersion: 2023, sourceType: "module", globals: { ...globals.node } },
  },
];
