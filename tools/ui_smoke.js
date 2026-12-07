// UI smoke test: runs interface/static/app.js against recorded API responses with a recording fake canvas.
// Usage: UI_DATA_DIR=<dir with data.json and ids.json> node tools/ui_smoke.js
// Runs interface/static/app.js against recorded API responses with a recording fake canvas.
const fs = require("fs");
const DIR = process.env.UI_DATA_DIR || "/tmp/ui";
const data = JSON.parse(fs.readFileSync(DIR + "/data.json"));
const calls = {};
const rec = (name) => (...a) => { calls[name] = (calls[name] || 0) + 1; };
function makeCtx() {
  return new Proxy({}, { get: (t, k) => (k in t ? t[k] : (k === "measureText" ? () => ({ width: 40 }) : rec(String(k)))), set: (t, k, v) => { t[k] = v; return true; } });
}
class P2D { moveTo() {} lineTo() {} closePath() {} rect() {} arc() {} }
global.Path2D = P2D;
const els = {};
function el(id) {
  if (!els[id]) els[id] = { id, style: {}, dataset: {}, children: [], hidden: false, checked: false, value: "", textContent: "",
    getContext: () => (els[id]._ctx ||= makeCtx()), getBoundingClientRect: () => ({ left: 0, top: 0, width: 900, height: 600 }),
    addEventListener() {}, setAttribute() {}, append(...k) { this.children.push(...k); }, replaceChildren(...k) { this.children = k; },
    setPointerCapture() {}, remove() {}, click() {}, parentElement: { getBoundingClientRect: () => ({ left: 0, top: 0, width: 900, height: 600 }) },
    toBlob() {}, querySelector() { return el("x"); } };
  return els[id];
}
global.document = { querySelector: (s) => el(s), createElement: (t) => el("new_" + Math.random()), body: el("body"), createTextNode: (t) => ({ nodeValue: String(t) }), documentElement: { dataset: {} } };
global.window = global; global.devicePixelRatio = 1; global.addEventListener = () => {}; global.matchMedia = () => ({ matches: false });
global.getComputedStyle = () => ({ getPropertyValue: (n) => ({ "--land": "#dfe6d2", "--sea": "#cfdfee", "--ink": "#12213f", "--paper": "#eef3f7" }[n] || "#000000") });
global.fetch = async (url) => { const u = url.split("?")[0]; if (!(u in data)) return { ok: false, status: 404, text: async () => "{}", statusText: "nf" }; return { ok: true, text: async () => JSON.stringify(data[u]) }; };
global.URL = { createObjectURL: () => "", revokeObjectURL() {} };
global.requestAnimationFrame = (f) => f();
const errors = []; process.on("unhandledRejection", (e) => errors.push(String(e && e.stack || e)));
const src = fs.readFileSync(process.argv[2] || __dirname + "/../interface/static/app.js", "utf8");
(0, eval)(src + "\n;globalThis.__S = S; globalThis.__f = { need, draw, drawLegend, selectEntity, drawLabels };");
setTimeout(async () => {
  console.log("MARKERS_INITIAL circles=" + (calls.arc || 0) + " squares=" + (calls.rect || 0));   // default layers, before any toggling
  console.log("NAMES_BUTTON disabled=" + els["#genNames"].disabled + " | title=" + (els["#genNames"].title || "") + " | hint=" + els["#namesHint"].textContent + " | hintHidden=" + els["#namesHint"].hidden);
  console.log("TERRITORIES_INPUT value=" + JSON.stringify(els["#nTerr"].value));
  const f = global.__f, S0 = global.__S;
  try {
    for (const k of Object.keys(S0.on)) { S0.on[k] = true; await f.need(k); }
    f.draw(); f.drawLegend();
    for (const id of JSON.parse(fs.readFileSync(DIR + "/ids.json"))) await f.selectEntity(id);
    S0.view.k = 3; f.draw();
    console.log("all layers on + entity selection: ok");
  } catch (e) { console.log("SMOKE FAIL", e.stack); }
  const main = els["#map"] && els["#map"]._ctx;
  console.log("errors:", errors.length ? errors : "none");
  console.log("MARKERS circles=" + (calls.arc || 0) + " squares=" + (calls.rect || 0));
  console.log("status:", els["#status"] && els["#status"].textContent);
  console.log("fill calls:", calls.fill, "stroke:", calls.stroke, "arc:", calls.arc, "rect:", calls.rect, "ctx fill/stroke on main canvas");
  const S = global.__S; console.log("on:", JSON.stringify(S.on)); console.log("data keys:", Object.keys(S.data));
}, 500);
