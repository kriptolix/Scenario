"use strict";
/* Canvas 2D map client. All text goes through textContent (never innerHTML) so entity data cannot inject markup. */
const $ = (s) => document.querySelector(s);
const api = async (url, opt) => {
  const r = await fetch(url, opt);
  const t = await r.text();
  let j = null; try { j = JSON.parse(t); } catch (e) { /* not json */ }
  if (!r.ok) throw new Error((j && (j.detail && j.detail.problems ? j.detail.problems.join("; ") : j.detail)) || t || r.statusText);
  return j;
};
const post = (u, b) => api(u, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b || {}) });
const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) { if (k === "onclick") e.onclick = v; else if (k === "text") e.textContent = v; else e.setAttribute(k, v); }
  for (const k of kids) e.append(k);
  return e;
};

const LAYERS = [
  ["land", "Land and sea", true], ["relief", "Relief (tint + hillshade)", false], ["temperature", "Temperature", false],
  ["precipitation", "Precipitation", false], ["hydrology", "Hydrology (rivers, lakes)", true], ["biome", "Biomes", true], ["resources", "Resources", false],
  ["regions", "Natural regions", false], ["territory", "Territories", false], ["borders", "Territory borders", false], ["kinds", "Border kinds", false], ["routes", "Routes", true], ["settlements", "Settlements", true],
  ["labels", "Labels", true], ["mesh", "Debug mesh", false]];
const RES_COLORS = { ore: "#6d5b86", timber: "#2e6b3a", game: "#a8743a", fish: "#2a7fb8", salt: "#8d8da8", fertile_land: "#b9a21c" };
const RES_LABEL = { ore: "Ore and stone", timber: "Timber", game: "Game (hunting and herding)", fish: "Fish", salt: "Salt", fertile_land: "Fertile land" };
const S = { res: "fertile_land", mesh: null, data: {}, on: {}, world: null, sel: null, selCells: null, hover: -1, view: { x: 0, y: 0, k: 1 }, locks: [], entities: [], paths: null };
LAYERS.forEach(([k, , d]) => S.on[k] = d);
const cv = $("#map"), ov = $("#over"), ctx = cv.getContext("2d"), octx = ov.getContext("2d");

// ------------------------------------------------------------------ colour helpers
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const hex = (h) => { h = h.replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); };
const lum = ([r, g, b]) => { const f = (v) => { v /= 255; return v <= .03928 ? v / 12.92 : Math.pow((v + .055) / 1.055, 2.4); }; return .2126 * f(r) + .7152 * f(g) + .0722 * f(b); };
const contrast = (a, b) => { const l1 = lum(a), l2 = lum(b); return (Math.max(l1, l2) + .05) / (Math.min(l1, l2) + .05); };
const rgb = (c) => `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
function ramp(stops, v) {
  if (v <= stops[0][0]) return stops[0][1];
  for (let i = 1; i < stops.length; i++) if (v <= stops[i][0]) { const [x0, c0] = stops[i - 1], [x1, c1] = stops[i]; return mix(c0, c1, (v - x0) / (x1 - x0)); }
  return stops[stops.length - 1][1];
}
const HYPSO = [[0, hex("#a9c79b")], [250, hex("#d6d49b")], [700, hex("#c9a56e")], [1400, hex("#a07a58")], [2300, hex("#cfc6bd")], [3300, hex("#ffffff")]];
const TEMP = [[-15, hex("#3b5bb5")], [0, hex("#9bc1e8")], [10, hex("#f0ecb0")], [20, hex("#f0a35a")], [30, hex("#c2412d")]];
const RAIN = [[0, hex("#f4efd9")], [600, hex("#b9d5e8")], [1500, hex("#4f88c6")], [3000, hex("#1a3a7a")]];
const hsl = (h, s, l) => { s /= 100; l /= 100; const a = s * Math.min(l, 1 - l), f = (n) => { const k = (n + h / 30) % 12; return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)); }; return [255 * f(0), 255 * f(8), 255 * f(4)]; };

// ------------------------------------------------------------------ data loading
function status(msg, bad) { const s = $("#status"); s.textContent = msg; s.className = bad ? "err" : ""; }
async function need(name) {
  if (!S.world) return;
  if (name === "labels") { await need("territory"); await need("regions"); return; }
  if (name === "mesh") return;                                        // drawn from data already loaded, no endpoint
  const key = name === "kinds" ? "borders" : name;
  if (!S.data[key]) S.data[key] = await api("/api/layers/" + key);
}
async function loadWorld(summary) {
  S.world = summary; $("#nTerr").value = (summary.scenario && summary.scenario.territories) || ""; S.data = {}; S.sel = null; S.selCells = null; S.hover = -1;
  S.mesh = await api("/api/mesh");
  buildGeometry();
  await Promise.all(["land", "relief", "hydrology", "biome", "territory", "settlements", "routes"].map((n) => need(n)));
  S.settleByCell = new Map(S.data.settlements.settlements.map((p) => [p.cell, p]));
  if (S.on.resources) await need("resources");
  if (S.on.borders || S.on.kinds) await need("borders");
  syncFrozen(); fitView(); await refreshEntities(); renderReport(); draw(); drawLegend();
  status(`World ${summary.name}: ${summary.land_cells} land cells, ${summary.counts.territories} territories, ${summary.counts.regions} regions, ${summary.counts.settlements} settlements.`);
}
function buildGeometry() {
  const m = S.mesh, V = m.vertices;
  S.paths = m.cells.map((ring) => { const p = new Path2D(); ring.forEach((v, i) => i ? p.lineTo(V[2 * v], V[2 * v + 1]) : p.moveTo(V[2 * v], V[2 * v + 1])); p.closePath(); return p; });
  const n = m.sites.length / 2, cell = Math.sqrt(m.bounds[0] * m.bounds[1] / n) * 2;
  S.grid = { cell, map: new Map() };
  for (let i = 0; i < n; i++) { const key = Math.floor(m.sites[2 * i] / cell) + "," + Math.floor(m.sites[2 * i + 1] / cell); (S.grid.map.get(key) || S.grid.map.set(key, []).get(key)).push(i); }
}
function cellAt(x, y) {
  if (!S.mesh) return -1; const g = S.grid, gx = Math.floor(x / g.cell), gy = Math.floor(y / g.cell); let best = -1, bd = 1e18;
  for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (const c of g.map.get((gx + i) + "," + (gy + j)) || []) {
    const dx = S.mesh.sites[2 * c] - x, dy = S.mesh.sites[2 * c + 1] - y, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = c; } }
  return best;
}

// ------------------------------------------------------------------ view
function resize() {
  const r = cv.parentElement.getBoundingClientRect(), d = window.devicePixelRatio || 1;
  for (const c of [cv, ov]) { c.width = Math.max(10, r.width * d); c.height = Math.max(10, r.height * d); }
  draw();
}
function fitView() {
  if (!S.mesh) return; const r = cv.getBoundingClientRect(), [W, H] = S.mesh.bounds, k = Math.min(r.width / W, r.height / H) * .98;
  S.view = { k, x: (r.width - W * k) / 2, y: (r.height - H * k) / 2 };
}
const toMap = (px, py) => [(px - S.view.x) / S.view.k, (py - S.view.y) / S.view.k];

// ------------------------------------------------------------------ drawing
function fillColor(layer, i) {
  const d = S.data;
  switch (layer) {
    case "land": return d.land.land[i] ? hex(css("--land")) : hex(css("--sea"));
    case "relief": return d.relief ? (d.land.land[i] ? ramp(HYPSO, d.relief.elevation_m[i]) : mix(hex(css("--sea")), [20, 40, 90], Math.min(1, -d.relief.elevation_m[i] / 3000))) : null;
    case "temperature": return d.land.land[i] ? ramp(TEMP, d.temperature.temp_mean_c[i]) : null;
    case "precipitation": return d.land.land[i] ? ramp(RAIN, d.precipitation.precip_mm[i]) : null;
    case "resources": { const v = d.resources[S.res][i], col = hex(RES_COLORS[S.res]);
      if (!d.land.land[i]) return S.res === "fish" && v > .04 ? mix(hex(css("--sea")), col, Math.min(1, v)) : null;
      return mix(hex("#f3efe2"), col, Math.min(1, v)); }
    case "biome": { if (!d.land.land[i]) return null; const b = d.biome.biome[i]; return b < 0 ? null : hex(d.biome.palette[b].color); }
    case "regions": { if (!d.land.land[i] || !d.regions) return null; const r = d.regions.region[i]; return r < 0 ? null : hsl((r * 47) % 360, 38, 66); }
    case "territory": { if (!d.land.land[i]) return null; const r = d.territory.territory[i]; return r < 0 ? null : hsl((r * 137.5) % 360, 55, 52); }
  }
  return null;
}
function draw() {
  if (!S.mesh) { ctx.clearRect(0, 0, cv.width, cv.height); return; }
  const d = window.devicePixelRatio || 1, v = S.view;
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.fillStyle = css("--sea"); ctx.fillRect(0, 0, cv.width, cv.height);
  ctx.setTransform(v.k * d, 0, 0, v.k * d, v.x * d, v.y * d);
  const fills = ["land", "relief", "temperature", "precipitation", "biome", "resources", "regions", "territory"].filter((k) => S.on[k] && S.data[k] || (k === "land" && S.on.land));
  const n = S.paths.length, seaCol = hex(css("--sea"));
  fills.forEach((layer, li) => {
    ctx.globalAlpha = li === 0 ? 1 : .62;
    for (let i = 0; i < n; i++) { const c = fillColor(layer, i); if (!c) { if (li === 0) { ctx.fillStyle = rgb(seaCol); ctx.fill(S.paths[i]); } continue; } ctx.fillStyle = rgb(c); ctx.fill(S.paths[i]); ctx.strokeStyle = ctx.fillStyle; ctx.lineWidth = .35; ctx.stroke(S.paths[i]); }
  });
  ctx.globalAlpha = 1;
  if (S.on.relief && S.data.relief) for (let i = 0; i < n; i++) { if (!S.data.land.land[i]) continue; const s = S.data.relief.shade[i] - .5; if (Math.abs(s) < .04) continue; ctx.fillStyle = s > 0 ? `rgba(255,255,255,${s * .6})` : `rgba(10,20,40,${-s * .6})`; ctx.fill(S.paths[i]); }
  if (S.on.hydrology && S.data.hydrology) {
    const H = S.data.hydrology; ctx.fillStyle = "#4a82c8"; for (let i = 0; i < n; i++) if (H.lake[i] >= 0) { ctx.fill(S.paths[i]); ctx.strokeStyle = "#4a82c8"; ctx.lineWidth = .4; ctx.stroke(S.paths[i]); }
    ctx.lineCap = ctx.lineJoin = "round"; ctx.strokeStyle = "#2f5fb0";
    for (const r of H.rivers) { const p = r.points; for (let i = 0; i + 1 < p.length; i++) { ctx.lineWidth = .7 + .55 * (r.order[i] || 1); ctx.beginPath(); ctx.moveTo(p[i][0], p[i][1]); ctx.lineTo(p[i + 1][0], p[i + 1][1]); ctx.stroke(); } }
  }
  if ((S.on.borders || S.on.kinds || S.on.regions) && S.data.borders) {
    const kc = { river: "#2f6fe0", ridge: "#7a4a22", biome_edge: "#2e8b57", arbitrary: "#6b6b6b" };
    for (const e of S.data.borders.edges) {
      const terr = e[5] === "territory";
      if (terr && !(S.on.borders || S.on.kinds)) continue;
      if (!terr && !S.on.regions) continue;
      ctx.beginPath(); ctx.moveTo(e[0], e[1]); ctx.lineTo(e[2], e[3]);
      if (!terr) { ctx.strokeStyle = css("--ink"); ctx.lineWidth = .8; ctx.globalAlpha = .6; ctx.setLineDash([3, 2]); }
      else if (S.on.kinds) { ctx.strokeStyle = kc[e[4]]; ctx.lineWidth = 2.4; ctx.setLineDash(e[4] === "arbitrary" ? [3, 2] : []); }
      else { ctx.strokeStyle = css("--ink"); ctx.lineWidth = 2; ctx.globalAlpha = 1; ctx.setLineDash([]); }
      ctx.stroke(); ctx.globalAlpha = 1;
    }
    ctx.setLineDash([]);
  }
  if (S.on.routes && S.data.routes) drawRoutes();
  if (S.on.settlements && S.data.settlements) drawSettlements();
  if (S.on.mesh) { ctx.strokeStyle = "rgba(0,0,0,.25)"; ctx.lineWidth = .3; for (let i = 0; i < n; i++) ctx.stroke(S.paths[i]); }
  if (S.selCells) { ctx.fillStyle = "rgba(255,214,0,.38)"; for (const c of S.selCells) ctx.fill(S.paths[c]); ctx.strokeStyle = "#ffd600"; ctx.lineWidth = 1.2 / v.k; for (const c of S.selCells) ctx.stroke(S.paths[c]); }
  if (S.selRoute) { ctx.strokeStyle = "#ffd600"; ctx.lineWidth = 4 / v.k; ctx.beginPath(); S.selRoute.points.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke(); }
  if (S.selRiver) { ctx.strokeStyle = "#ffd600"; ctx.lineWidth = 3 / v.k; ctx.beginPath(); S.selRiver.points.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.stroke(); }
  if (S.on.labels) drawLabels();
  drawOver();
}
const ROUTE_STYLE = { trade_road: { color: "#5a3012", w: 2.2 }, road: { color: "#8a6a44", w: 1.1 }, sea_route: { color: "#2a6fb5", w: 1.1, dash: [4, 3] } };
function tracePath(pts) {                                  // smooth through midpoints so cell-to-cell paths do not look like staircases
  if (pts.length < 3) { pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); return; }
  ctx.moveTo(pts[0][0], pts[0][1]);
  for (let i = 1; i < pts.length - 1; i++) ctx.quadraticCurveTo(pts[i][0], pts[i][1], (pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2);
  ctx.lineTo(pts[pts.length - 1][0], pts[pts.length - 1][1]);
}
function drawRoutes() {
  const k = S.view.k; ctx.lineCap = ctx.lineJoin = "round";
  for (const kind of ["road", "trade_road"]) {                                // sea routes are data, not map content; big roads on top
    const st = ROUTE_STYLE[kind]; ctx.strokeStyle = st.color; ctx.lineWidth = st.w; ctx.setLineDash(st.dash || []); ctx.globalAlpha = kind === "sea_route" ? .7 : .95;
    for (const r of S.data.routes.routes) { if (r.kind !== kind) continue; ctx.beginPath(); tracePath(r.points); ctx.stroke(); }
  }
  ctx.setLineDash([]); ctx.globalAlpha = 1;
  if (k > 1.6) for (const r of S.data.routes.routes) { if (r.kind === "sea_route") continue;                      // bridges (squares) and fords (rings) only when zoomed in
    for (const c of r.crossings) { ctx.beginPath(); if (c.kind === "bridge") ctx.rect(c.x - 1.4, c.y - 1.4, 2.8, 2.8); else ctx.arc(c.x, c.y, 1.4, 0, 7); ctx.fillStyle = c.kind === "bridge" ? "#ffffff" : "rgba(255,255,255,.4)"; ctx.fill(); ctx.strokeStyle = "#2b1b0a"; ctx.lineWidth = .6; ctx.stroke(); }
  }
}
function routeAt(mx, my) {
  if (!S.on.routes || !S.data.routes) return null; let best = null, bd = 6;
  for (const r of S.data.routes.routes) if (r.kind !== "sea_route") for (let i = 0; i + 1 < r.points.length; i++) {
    const [x1, y1] = r.points[i], [x2, y2] = r.points[i + 1], dx = x2 - x1, dy = y2 - y1, L = dx * dx + dy * dy || 1e-9;
    const t = Math.max(0, Math.min(1, ((mx - x1) * dx + (my - y1) * dy) / L)), d = Math.hypot(mx - (x1 + t * dx), my - (y1 + t * dy)) * S.view.k;
    if (d < bd) { bd = d; best = r; }
  }
  return best;
}
function star(c, x, y, r) { c.beginPath(); for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? r * .45 : r; c.lineTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr); } c.closePath(); }
function drawSettlements() {
  const k = S.view.k, px = (n) => n / k, size = { metropolis: 6.5, city: 5.2, town: 4.6 };
  for (const p of S.data.settlements.settlements) {
    const r = px(size[p.category]);
    if (p.category === "town" && k < .7) continue;
    // shape = size (circle metropolis, square city, triangle town); colour = role (gold capital, silver region center, brown other)
    ctx.lineWidth = px(1.5); ctx.strokeStyle = "#2b1b0a"; ctx.fillStyle = p.capital ? "#d4a017" : p.center ? "#b8bcc4" : "#8b5a2b";
    ctx.beginPath();
    if (p.category === "metropolis") ctx.arc(p.x, p.y, r, 0, 7);
    else if (p.category === "city") ctx.rect(p.x - r * .9, p.y - r * .9, r * 1.8, r * 1.8);
    else { ctx.moveTo(p.x, p.y - r * 1.15); ctx.lineTo(p.x + r * 1.1, p.y + r * .85); ctx.lineTo(p.x - r * 1.1, p.y + r * .85); ctx.closePath(); }
    ctx.fill(); ctx.stroke();
  }
}
function settlementAt(mx, my) {
  if (!S.on.settlements || !S.data.settlements) return null; let best = null, bd = 1e18;
  for (const p of S.data.settlements.settlements) { const d = Math.hypot(p.x - mx, p.y - my) * S.view.k; if (d < 9 && d < bd) { bd = d; best = p; } }
  return best;
}
function drawLabels() {
  const v = S.view, d = window.devicePixelRatio || 1, sp = Math.sqrt(S.mesh.bounds[0] * S.mesh.bounds[1] / (S.mesh.sites.length / 2)), ink = hex(css("--ink")), paper = hex(css("--paper"));
  let list = [];
  if (S.on.territory && S.data.territory) list.push(...S.data.territory.labels.map((l) => ({ ...l, sz: 2.4, cell: cellAt(l.x, l.y), level: "territory" })));
  if (S.on.regions && S.data.regions) list.push(...S.data.regions.labels.map((l) => ({ ...l, sz: 1.3, cell: cellAt(l.x, l.y), level: "region" })));
  list.sort((a, b) => (a.level === "territory" ? 0 : 1) - (b.level === "territory" ? 0 : 1) || b.area_cells - a.area_cells);   // important labels claim space first
  const placed = [], pad = 3;                                   // screen-space boxes of labels already drawn
  const hit = (b) => placed.some((p) => b.x0 < p.x1 + pad && b.x1 > p.x0 - pad && b.y0 < p.y1 + pad && b.y1 > p.y0 - pad);
  ctx.textAlign = "center"; ctx.textBaseline = "middle"; ctx.lineJoin = "round";
  for (const l of list) {
    const size = Math.min(sp * l.sz * 1.4, Math.sqrt(l.area_cells) * sp * .22 * l.sz);
    if (size * v.k < 9 || l.area_cells < 6) continue;
    ctx.font = `${size}px Georgia, serif`;
    const w = ctx.measureText(l.name).width * v.k, h = size * v.k * 1.1;
    let spot = null;
    for (const [dx, dy] of [[0, 0], [0, -1], [0, 1], [-.5, 0], [.5, 0], [0, -2], [0, 2]]) {      // try nudged positions before giving up
      const sx = (l.x + dx * w / v.k * .6) * v.k + v.x, sy = (l.y + dy * h / v.k) * v.k + v.y, box = { x0: sx - w / 2, x1: sx + w / 2, y0: sy - h / 2, y1: sy + h / 2 };
      if (!hit(box)) { spot = { box, x: l.x + dx * w / v.k * .6, y: l.y + dy * h / v.k }; break; }
    }
    if (!spot) continue;
    placed.push(spot.box);
    const bg = fillColor(S.on.territory ? "territory" : S.on.regions ? "regions" : "biome", l.cell) || hex(css("--land"));
    const useInk = contrast(ink, bg) >= contrast(paper, bg), fg = useInk ? ink : paper, halo = useInk ? paper : ink;   // contrast check against the fill
    ctx.lineWidth = size * .16; ctx.strokeStyle = rgb(halo); ctx.fillStyle = rgb(fg);
    ctx.strokeText(l.name, spot.x, spot.y); ctx.fillText(l.name, spot.x, spot.y);
  }
}
function drawOver() {
  const d = window.devicePixelRatio || 1, v = S.view; octx.setTransform(1, 0, 0, 1, 0, 0); octx.clearRect(0, 0, ov.width, ov.height);
  if (S.hover >= 0 && S.paths) { octx.setTransform(v.k * d, 0, 0, v.k * d, v.x * d, v.y * d); octx.strokeStyle = css("--ink"); octx.lineWidth = 2 / v.k; octx.stroke(S.paths[S.hover]); }
}
function drawLegend() {
  const L = $("#legend"); L.replaceChildren(); let any = false;
  if (S.data.biome && S.on.biome) { any = true; const seen = new Map(); Object.values(S.data.biome.palette).forEach((p) => seen.set(p.biome, p));
    for (const p of [...seen.values()].sort((a, b) => a.name.localeCompare(b.name))) L.append(el("div", {}, el("i", { style: `background:${p.color}` }), p.name)); }
  if (S.on.resources) { any = true; L.append(el("div", {}, el("i", { style: `background:${RES_COLORS[S.res]}` }), `${RES_LABEL[S.res]} (pale = none, strong = rich)`)); }
  if (S.on.routes) { any = true; L.append(el("div", { text: "━ trade road   ─ road" })); }
  if (S.on.settlements) { any = true; L.append(el("div", { text: "● metropolis  ■ city  ▲ town  ·  gold: territory capital  silver: region center  brown: other" })); }
  L.hidden = !any;
}

// ------------------------------------------------------------------ interaction
let drag = null;
cv.addEventListener("pointerdown", (e) => { cv.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY, vx: S.view.x, vy: S.view.y, moved: false }; cv.style.cursor = "grabbing"; });
cv.addEventListener("pointermove", (e) => {
  const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  if (drag) { const dx = e.clientX - drag.x, dy = e.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true; if (drag.moved) { S.view.x = drag.vx + dx; S.view.y = drag.vy + dy; draw(); return; } }
  const [mx, my] = toMap(px, py), c = cellAt(mx, my); if (c !== S.hover) { S.hover = c; drawOver(); }
  const tip = $("#tip"); if (c < 0 || !S.data.land) { tip.hidden = true; return; }
  const hs = settlementAt(mx, my); if (hs) { tip.hidden = false; tip.style.left = px + 14 + "px"; tip.style.top = py + 14 + "px"; tip.textContent = `${hs.category}${hs.capital ? " · territory capital" : hs.center ? " · region center" : ""} · pop. ${hs.population.toLocaleString()}${hs.harbor ? " · port" : ""}`; return; }
  tip.hidden = false; tip.style.left = px + 14 + "px"; tip.style.top = py + 14 + "px"; tip.textContent = cellLabel(c);
});
cv.addEventListener("pointerleave", () => { S.hover = -1; $("#tip").hidden = true; drawOver(); });
cv.addEventListener("pointerup", (e) => { cv.style.cursor = "grab"; const was = drag; drag = null; if (was && !was.moved) { const r = cv.getBoundingClientRect(), [mx, my] = toMap(e.clientX - r.left, e.clientY - r.top); const st = settlementAt(mx, my); if (st) return selectEntity(st.id); const rt = routeAt(mx, my); if (rt) return selectEntity(rt.id); const c = cellAt(mx, my); if (c >= 0) selectEntity("cell_" + c); } });
cv.addEventListener("wheel", (e) => { e.preventDefault(); const r = cv.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top, f = Math.exp(-e.deltaY * .0015), k = Math.min(40, Math.max(.3, S.view.k * f)), [mx, my] = toMap(px, py); S.view.k = k; S.view.x = px - mx * k; S.view.y = py - my * k; draw(); }, { passive: false });
cv.addEventListener("keydown", (e) => { const s = 40; if (e.key === "ArrowLeft") S.view.x += s; else if (e.key === "ArrowRight") S.view.x -= s; else if (e.key === "ArrowUp") S.view.y += s; else if (e.key === "ArrowDown") S.view.y -= s; else if (e.key === "+") S.view.k *= 1.2; else if (e.key === "-") S.view.k /= 1.2; else return; e.preventDefault(); draw(); });
function cellLabel(c) {
  const d = S.data, bits = [`cell ${c}`]; if (!d.land.land[c]) return bits[0] + " · sea" + (d.resources && S.on.resources && S.res === "fish" ? ` · fish ${d.resources.fish[c]}` : "");
  const hs = S.settleByCell && S.settleByCell.get(c); if (hs) bits.push(hs.category);
  if (d.resources && S.on.resources) bits.push(`${RES_LABEL[S.res].toLowerCase()} ${d.resources[S.res][c]}`);
  if (d.hydrology && d.hydrology.lake[c] >= 0) bits.push("lake"); else if (d.biome && d.biome.biome[c] >= 0) bits.push(d.biome.palette[d.biome.biome[c]].name);
  if (d.relief) bits.push(d.relief.elevation_m[c] + " m"); if (d.territory && d.territory.territory[c] >= 0) bits.push("territory " + d.territory.territory[c] + (d.regions ? " · region " + d.regions.region[c] : ""));
  return bits.join(" · ");
}

// ------------------------------------------------------------------ entities and inspector
async function refreshEntities() { S.entities = await api("/api/entities"); renderEntities(); }
function renderEntities() {
  const q = $("#filter").value.toLowerCase(), ul = $("#entities"); ul.replaceChildren();
  for (const e of S.entities.filter((e) => !q || (e.id + " " + e.name).toLowerCase().includes(q))) {
    const b = el("button", { type: "button", text: `${e.name} · ${e.type}${e.cells ? " · " + e.cells + " cells" : ""}` }); b.onclick = () => selectEntity(e.id);
    if (S.sel === e.id) b.setAttribute("aria-current", "true"); ul.append(el("li", {}, b));
  }
}
$("#filter").addEventListener("input", renderEntities);
async function selectEntity(id) {
  try {
    const e = await api("/api/entities/" + encodeURIComponent(id)); S.sel = id; S.selRiver = null; S.selRoute = null; S.selCells = null;
    const idx = e.metadata && e.metadata.index, d = S.data;
    if (e.type === "biome") S.selCells = indexCells(d.biome.biome, idx); else if (e.type === "lake") S.selCells = indexCells(d.hydrology.lake, idx);
    else if (e.type === "territory") S.selCells = indexCells(d.territory.territory, idx); else if (e.type === "region") { if (!d.regions) await need("regions"); S.selCells = indexCells(S.data.regions.region, idx); }
    else if (e.type === "route") S.selRoute = d.routes.routes.find((r) => r.id === id); else if (e.type === "river") S.selRiver = d.hydrology.rivers.find((r) => r.id === id); else if (e.type === "cell") S.selCells = [Number(id.split("_")[1])];
    renderInspector(e); renderEntities(); draw();
  } catch (err) { status(err.message, true); }
}
const indexCells = (arr, idx) => { const o = []; for (let i = 0; i < arr.length; i++) if (arr[i] === idx) o.push(i); return o; };
function kv(obj, depth = 0) {
  const dl = el("dl", { class: "kv" });
  for (const [k, v] of Object.entries(obj)) {
    dl.append(el("dt", { text: k }));
    const dd = el("dd");
    if (v && typeof v === "object") {
      if (Array.isArray(v) && v.every((x) => typeof x === "string") && v.length < 12) v.forEach((x, i) => dd.append(i ? ", " : "", linkOrText(x)));
      else if (Array.isArray(v) && v.length && v[0] && v[0].id) v.forEach((x) => { dd.append(linkOrText(x.id), ` (${x.shared_km} km${x.kinds ? ": " + Object.entries(x.kinds).map(([a, b]) => a + " " + b).join(", ") : ""})`, el("br")); });
      else { const det = el("details", {}, el("summary", { text: Array.isArray(v) ? `${v.length} items` : "details" }), depth < 2 ? kv(v, depth + 1) : el("pre", { text: JSON.stringify(v) })); dd.append(det); }
    } else dd.append(linkOrText(v));
    dl.append(dd);
  }
  return dl;
}
function linkOrText(x) { if (typeof x === "string" && /^(biome|lake|territory|region|river|settlement|route)_\d+$/.test(x)) return el("button", { class: "link", type: "button", text: x, onclick: () => selectEntity(x) }); return document.createTextNode(String(x)); }
function refText(r) {
  if (!r) return "";
  const bits = [r.type]; if (r.kind) bits.push(r.kind); if (r.id) bits.push(r.id); if (r.token) bits.push(r.token); if (r.value) bits.push(String(r.value)); if (r.biome) bits.push("(" + r.biome + ")");
  if (r.direction) bits.push("to the " + r.direction); if (r.distance_km) bits.push(r.distance_km + " km"); if (r.elevation_m) bits.push(r.elevation_m + " m"); if (r.activity) bits.push(r.activity);
  if (r.type === "between") return `between ${refText(r.a)} and ${refText(r.b)}`; if (r.type === "biome_border") return `border of ${r.a.biome} and ${r.b.biome}`;
  return bits.join(" ");
}
function renderNarrative(box, e) {
  const nar = e.narrative || {}, wrap = el("div", { class: "narr" }); wrap.append(el("h4", { text: "Name" }));
  const inp = el("input", { type: "text", "aria-label": "Name", maxlength: "120", placeholder: "Give it a name (optional)" }); inp.value = nar.name || ""; const msg = el("div", { role: "alert" });
  const save = async (patch) => {
    try { const body = { narrative: { ...nar, ...patch } }; const r = await api("/api/entities/" + e.id, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      msg.className = "ok"; msg.textContent = "Saved."; S.data.territory = S.data.regions = null; await Promise.all([need("territory"), need("regions")]); await refreshEntities(); draw(); renderInspector(r); }
    catch (err) { msg.className = "err"; msg.textContent = err.message; } };
  wrap.append(inp, el("button", { type: "button", text: "Save name", onclick: () => save({ name: inp.value.trim() || null }) }), msg);
  const o = nar.name_origin;
  if (o) {
    wrap.append(el("h4", { text: "Origin of the name" }), el("div", { text: o.text }));
    if (o.reference) { const r = el("div", { class: "muted" }); r.append("Refers to: "); const id = o.reference.id || (o.reference.river) ; if (o.reference.id && /^(river|lake|biome|region|territory|settlement|route)_\d+$/.test(o.reference.id)) r.append(linkOrText(o.reference.id), " — "); r.append(refText(o.reference)); wrap.append(r); }
    const locked = (nar._locked || []).includes("name_origin"), cb = el("input", { type: "checkbox", id: "lockOrigin" }); cb.checked = locked;
    cb.onchange = () => save({ _locked: cb.checked ? [...new Set([...(nar._locked || []), "name_origin"])] : (nar._locked || []).filter((x) => x !== "name_origin") });
    wrap.append(el("label", {}, cb, "Keep this origin when regenerating"));
  } else wrap.append(el("p", { class: "muted", text: S.world && S.world.frozen ? "No origin generated yet." : "Finalize the geography, then generate name origins." }));
  box.append(wrap);
}
function renderInspector(e) {
  const box = $("#inspector"); box.replaceChildren(); box.append(el("h3", { text: e.name || e.id }), el("div", { class: "muted", text: `${e.id} · ${e.type}/${e.subtype}` }));
  const der = e.derived || {}; box.append(kv(e.type === "cell" ? flatCell(der) : (der.derived || der)));
  if (e.type === "cell") { const links = el("div", { class: "row" }); [der.settlement, der.biome_region, der.region, der.territory, der.lake, ...(der.rivers || [])].filter(Boolean).forEach((id) => links.append(el("button", { type: "button", text: id, onclick: () => selectEntity(id) }))); box.append(el("div", { class: "muted", text: "Entities here:" }), links); }
  if (e.type !== "cell" && e.narrative !== undefined) renderNarrative(box, e);
  if (e.editable && e.editable.includes("properties")) {
    const mk = (name) => { const ta = el("textarea", { "aria-label": name, spellcheck: "false" }); ta.value = JSON.stringify(e[name], null, 2); return ta; };
    const tp = mk("properties"), tm = mk("metadata"), msg = el("div", { role: "alert" });
    const btn = el("button", { type: "button", class: "primary", text: "Apply edits", onclick: async () => {
      try { const body = { properties: JSON.parse(tp.value), metadata: JSON.parse(tm.value) }; const r = await api("/api/entities/" + e.id, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); msg.className = "ok"; msg.textContent = "Saved."; renderInspector(r); }
      catch (err) { msg.className = "err"; msg.textContent = err.message; } } });
    box.append(el("h4", { text: "properties (editable JSON)" }), tp, el("h4", { text: "metadata (editable JSON)" }), tm, btn, msg, el("p", { class: "muted", text: "id, type, subtype and geometry are protected." }));
  }
  if (e.editable && !e.editable.includes("properties")) box.append(el("p", { class: "muted", text: "The geography is final: only the narrative fields above can be edited." }));
  if (e.editable) {
    const ctxLink = el("button", { type: "button", class: "link", text: "Show context export (JSON)", onclick: async () => { const j = await api(`/api/entities/${e.id}/context`); box.append(el("pre", { text: JSON.stringify(j, null, 2) })); ctxLink.remove(); } }); box.append(ctxLink);
  }
}
const flatCell = (c) => { const o = { ...c.physical }; o.biome_region = c.biome_region; o.rivers = c.rivers; o.lake = c.lake; o.territory = c.territory; o.region = c.region; o.settlement = c.settlement; o.neighbor_biomes = c.neighbor_biomes; return o; };

// ------------------------------------------------------------------ controls
function setupControls() {
  const L = $("#layers"); LAYERS.forEach(([k, label]) => { const cb = el("input", { type: "checkbox", id: "L_" + k }); cb.checked = S.on[k]; cb.onchange = async () => { S.on[k] = cb.checked; try { await need(k); } catch (e) { status(e.message, true); } draw(); drawLegend(); }; L.append(el("label", {}, cb, label));
    if (k === "resources") { const sel = el("select", { id: "resSel", "aria-label": "Resource to show" }); Object.entries(RES_LABEL).forEach(([v, t]) => sel.append(el("option", { value: v, text: t }))); sel.value = S.res; sel.onchange = async () => { S.res = sel.value; S.on.resources = true; $("#L_resources").checked = true; await need("resources"); draw(); drawLegend(); }; L.append(sel); } });
  $("#theme").onclick = () => { const r = document.documentElement; r.dataset.theme = (r.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark" ? "light" : "dark"; draw(); };
  $("#finalize").onclick = finalizeWorld; $("#genNames").onclick = generateNames;
  $("#gen").onclick = generate; $("#rnd").onclick = () => { $("#seed").value = Math.floor(Math.random() * 1e6); };
  $("#regen").onclick = regenerate; $("#reset").onclick = () => { fitView(); draw(); };
  $("#addLock").onclick = () => { if (S.sel && !S.sel.startsWith("cell_") && !S.locks.includes(S.sel)) { S.locks.push(S.sel); renderLocks(); } else status("Select a biome, territory or river first.", true); };
  $("#save").onclick = async () => { try { const r = await post("/api/save", { name: $("#saveName").value }); status("Saved " + r.saved); refreshSaves(); } catch (e) { status(e.message, true); } };
  $("#load").onclick = async () => { const n = $("#saves").value; if (!n) return; try { const r = await post("/api/load", { name: n }); await loadWorld(r.world); } catch (e) { status(e.message, true); } };
  const top = () => (S.on.territory ? "territory" : S.on.relief ? "relief" : "biome");
  $("#expSvg").onclick = () => download("/api/export.svg?layer=" + top(), "world.svg"); $("#expJson").onclick = () => download("/api/export.json", "world.json");
  $("#expPng").onclick = () => cv.toBlob((b) => { const u = URL.createObjectURL(b); const a = el("a", { href: u, download: "world.png" }); a.click(); URL.revokeObjectURL(u); });
  window.addEventListener("resize", resize);
}
function download(url, name) { const a = el("a", { href: url, download: name }); document.body.append(a); a.click(); a.remove(); }
function renderLocks() { const ul = $("#locks"); ul.replaceChildren(); S.locks.forEach((id) => ul.append(el("li", {}, id, el("button", { type: "button", "aria-label": "Remove lock " + id, text: "×", onclick: () => { S.locks = S.locks.filter((x) => x !== id); renderLocks(); } })))); }
async function refreshSaves() { const s = await api("/api/saves"); const sel = $("#saves"); sel.replaceChildren(...s.map((n) => el("option", { value: n, text: n }))); }
function scenarioBody() {
  if ($("#useCustom").checked) return { name: "custom", land_km2: +$("#c_km2").value, land_cells: +$("#c_cells").value, land_fraction: +$("#c_frac").value, latitude: [+$("#c_lat0").value, +$("#c_lat1").value],
    landmass: { archetype: $("#c_arch").value, main_islands: [1, 3], island_fraction_max: 0.06 }, wind: { prevailing: $("#c_wind").value }, rain_regime: $("#c_rain").value };
  return $("#scenario").value;
}
function syncFrozen() {
  const fz = !!(S.world && S.world.frozen);
  $("#regen").disabled = fz; $("#gen").disabled = false; $("#finalize").disabled = fz || !S.world; $("#genNames").disabled = !fz;
  const hint = !S.world ? "Generate a world first, then finalize its geography." : "Finalize the geography first. Name origins are attached to a geography that can no longer change, so this button is enabled only after “Finalize geography…”.";
  $("#genNames").title = fz ? "Generate the origin of every name" : hint; $("#namesHint").textContent = hint; $("#namesHint").hidden = fz;
  $("#frozenNote").textContent = fz ? "Geography is final. You can generate narrative layers and edit names; regenerating geography is disabled." :
    "Geography is still editable. Finalizing makes it permanent: from then on only narrative content can be added.";
}
async function finalizeWorld() {
  if (!S.world) return status("Generate a world first.", true);
  if (typeof confirm === "function" && !confirm("Finalize this world? The geography becomes permanent: only narrative content can be added afterwards. This cannot be undone.")) return;
  try { const r = await post("/api/finalize", { confirm: true }); S.world = r.world; syncFrozen(); renderReport(); status("Geography finalized. You can now generate narrative layers."); } catch (e) { status(e.message, true); }
}
async function generateNames() {
  if (!S.world || !S.world.frozen) return status("Finalize the world first.", true);
  $("#genNames").disabled = true; status("Generating name origins…");
  try {
    const r = await post("/api/narrative/names", { tags: { magic: $("#tagMagic").checked } }); S.world = r.world; syncFrozen();
    S.data.territory = S.data.regions = null; await Promise.all([need("territory"), need("regions")]); await refreshEntities(); renderReport(r.report); draw();
    status(`Name origins generated for ${r.report.named} entities.`);
  } catch (e) { status(e.message, true); } finally { syncFrozen(); }
}
async function generate() {
  $("#gen").disabled = true; status("Generating…");
  const nt = $("#nTerr").value, body = { scenario: scenarioBody(), seed: +$("#seed").value }; if (nt !== "") body.territories = +nt;
  try { const r = await post("/api/generate", body); S.locks = []; renderLocks(); await loadWorld(r.world); renderReport(r.report); }
  catch (e) { status(e.message, true); } finally { $("#gen").disabled = false; }
}
async function regenerate() {
  if (!S.world) return status("Generate a world first.", true); $("#regen").disabled = true; status("Regenerating…");
  const stage = $("#fromStage").value, ss = $("#stageSeed").value, body = { from_stage: stage, locks: S.locks }; if (ss !== "") body.seed_overrides = { [stage]: +ss };
  const order = ["mesh", "landmass", "relief", "climate", "hydrology", "biome", "resources", "region", "territory", "settlement", "routes"];
  if ($("#nTerr").value !== "" && order.indexOf(stage) <= order.indexOf("territory")) body.territories = +$("#nTerr").value;
  try { const r = await post("/api/regenerate", body); await loadWorld(r.world); renderReport(r.report); } catch (e) { status(e.message, true); } finally { $("#regen").disabled = false; }
}
function renderReport(rep) {
  const box = $("#report"); box.replaceChildren(); if (!S.world) return; const w = S.world, t = el("table"); t.append(el("tr", {}, ...["Stage", "Status", "Seed", "Time", "Notes"].map((h) => el("th", { text: h }))));
  for (const [k, v] of Object.entries(w.stages)) {
    const r = v.report || {}; let note = "";
    if (k === "landmass") note = `land ${r.land_cells}/${r.land_target} (${(r.land_error * 100).toFixed(2)}% off), ${r.main_islands} main islands`;
    else if (k === "biome") note = `${r.regions} regions · contingencies ${r.solver ? r.solver.contingencies : "-"} · forbidden contacts ${r.contact_violations}`;
    else if (k === "hydrology") note = `${r.rivers} rivers, ${r.lakes} lakes`; else if (k === "territory") note = `${r.territories} territories`; else if (k === "region") note = `${r.regions} regions: ` + Object.entries(r.kinds || {}).map(([a, b]) => `${b} ${a}`).join(", "); else if (k === "settlement") note = r.counts ? Object.entries(r.counts).map(([a, b]) => `${b} ${a}`).join(", ") : ""; else if (k === "routes") note = r.counts ? Object.entries(r.counts).map(([a, b]) => `${b} ${a}`).join(", ") + (r.unreachable && r.unreachable.length ? ` · ${r.unreachable.length} unreachable` : "") : ""; else if (k === "resources") note = r.resources ? "fertile land >= 0.5 on " + r.resources.fertile_land.cells_over_half + " cells" : ""; else if (k === "mesh") note = `${r.cells} cells`;
    t.append(el("tr", {}, el("td", { text: k }), el("td", { text: v.status }), el("td", { text: String(v.seed).slice(0, 8) }), el("td", { text: r.seconds != null ? r.seconds + "s" : "" }), el("td", { text: note })));
  }
  box.append(t); const ns = Object.entries(w.narrative_stages || {}); if (ns.length) box.append(el("h4", { text: "Narrative layers" }), el("pre", { text: ns.map(([k, v]) => `${k}: ${v.status}${v.report && v.report.named ? " (" + v.report.named + " entities)" : ""}`).join("\n") }));
  const lr = (rep && rep.locks) || (w.last_run && w.last_run.locks) || [], ar = (rep && rep.anchors) || (w.last_run && w.last_run.anchors) || [];
  if (lr.length) box.append(el("h4", { text: "Locks" }), el("pre", { text: lr.map((l) => `${l.id}: ${l.status}${l.reason ? " — " + l.reason : ""}`).join("\n") }));
  if (ar.length) box.append(el("h4", { text: "Anchors" }), el("pre", { text: ar.map((l) => `${l.id} (${l.kind}): ${l.status}${l.reason ? " — " + l.reason : ""}`).join("\n") }));
}
(async function init() {
  setupControls(); resize();
  const sc = await api("/api/scenarios"); $("#scenario").replaceChildren(...Object.keys(sc.presets).map((n) => el("option", { value: n, text: n })));
  $("#fromStage").replaceChildren(...sc.stages.map((n) => el("option", { value: n, text: n }))); $("#fromStage").value = "territory"; refreshSaves();
  try { const w = await api("/api/world"); await loadWorld(w); renderReport(); } catch (e) { /* no world yet */ }
})();
