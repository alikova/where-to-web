// Where to? A trip planner that runs entirely in the visitor's browser, with no server of its own:
//  - the fine-tuned Qwen3.5-0.8B (WebLLM + WebGPU) orchestrates: it picks the tool and its arguments, or asks;
//  - the travel code in Python (Pyodide, py.zip) runs the tools against the public data services, applies the
//    rules (dates, argument repairs, guards, fact check) and writes the answers with the training templates.
// Prompts are rendered with the model's own chat template (identical to training, checked character by
// character); tool calls are read the way vLLM's qwen3_coder parser reads them.
import * as webllm from "https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/+esm";
import { Template } from "https://cdn.jsdelivr.net/npm/@huggingface/jinja@0.5.13/+esm";
import { marked } from "https://cdn.jsdelivr.net/npm/marked@18.3.0/+esm";
import DOMPurify from "https://cdn.jsdelivr.net/npm/dompurify@3.5.0/+esm";
import * as maplibregl from "https://cdn.jsdelivr.net/npm/maplibre-gl@6.19.0/dist/maplibre-gl.mjs";
import mlcontour from "https://cdn.jsdelivr.net/npm/maplibre-contour@0.2.0/dist/index.mjs";
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";
import { CONFIG } from "./config.js";

const $ = (id) => document.getElementById(id);
const MAX_STEPS = 8;

// ---------- texts ----------
const T = {
  sl: {
    title: "Where to?", lead: "Povej, kdaj si prost in kaj imaš rad. Majhen model v tvojem brskalniku poišče resnične možnosti: leti, vlaki, ceste, vreme in zanimivosti.",
    modelTitle: "Model v brskalniku", modelIdle: "Za Chrome ali Edge na računalniku. Prvič se prenese ≈ 440 MB (priporočam Wi-Fi), nato je shranjeno v brskalniku. Iskanje traja 30–90 s.", load: "Naloži",
    preparing: "Pripravljam …",
    loading: "Nalagam model …", ready: "Model je pripravljen.", noGpu: "Ta brskalnik nima WebGPU. Uporabi Chrome ali Edge na računalniku.",
    from: "Od kod", start: "Od", end: "Do", interests: "Rad/a imam", weather: "Vreme, ki si ga želiš (neobvezno; če ti je vseeno, ne izberi ničesar)", people: "Oseb",
    road: "Potovanje z avtom", go: "Poišči možnosti", send: "Pošlji", askPh: "Še kaj? npr. »kako pridem tja z vlakom?«",
    foot: "Vse teče na tvoji napravi; ničesar ne shranjujemo in ničesar ne rezerviramo. Podatki: OpenStreetMap, Wikidata, Wikivoyage, Open-Meteo, Transitous, OSRM, Kiwi.com. Zemljevid: OpenFreeMap, relief Terrain Tiles (AWS), poti Waymarked Trails.",
    thinking: "razmišljam …", tool: {
      "travel__discover_trips": "iščem izlete (leti, vlaki, ceste, vreme, zanimivosti) …",
      "transit__find_connections": "preverjam vozne rede …", "kiwi__search-flight": "iščem lete …",
      "travel__weather": "preverjam vreme …", "travel__best_time_to_visit": "preverjam podnebje …",
      "travel__plan_road_trip": "računam pot z avtom …" },
    useModel: "Iskanje iz obrazca vodi model (kot doslej)",
    useModelHint: "Izklopljeno: koda poišče neposredno iz obrazca, brez prenosa modela; deluje tudi na telefonu. Za vprašanja v klepetu je potreben model.",
    direct: "Poiskano neposredno s kodo iz obrazca (brez modela).",
    needModel: "Za vprašanja v klepetu najprej naloži model zgoraj.", loadFirst: "Naloži model zgoraj ali izklopi stikalo »model vodi iskanje«.",
    height: "Nadmorska višina", highest: "najvišja točka ceste", there: "na cilju", stays: "nastanitev", food: "restavracije", outdoor: "pohodniški zemljevid", error: "Nekaj je šlo narobe:",
  },
  en: {
    title: "Where to?", lead: "Tell me when you're free and what you like. A small model in your browser finds real options: flights, trains, roads, weather and places.",
    modelTitle: "Model in your browser", modelIdle: "For Chrome or Edge on a computer. The first visit downloads ≈ 440 MB (Wi-Fi recommended), then it stays in the browser. A search takes 30–90 s.", load: "Load",
    preparing: "Preparing …",
    loading: "Loading the model …", ready: "The model is ready.", noGpu: "This browser has no WebGPU. Please use Chrome or Edge on a computer.",
    from: "From", start: "From", end: "To", interests: "I like", weather: "Weather you'd like (optional; if you don't mind, choose nothing)", people: "People",
    road: "Road trip", go: "Find options", send: "Send", askPh: "Anything else? e.g. “how do I get there by train?”",
    foot: "Everything runs on your device; nothing is stored and nothing is booked. Data: OpenStreetMap, Wikidata, Wikivoyage, Open-Meteo, Transitous, OSRM, Kiwi.com. Map: OpenFreeMap, relief Terrain Tiles (AWS), trails Waymarked Trails.",
    thinking: "thinking …", tool: {
      "travel__discover_trips": "finding trips (flights, trains, roads, weather, places) …",
      "transit__find_connections": "checking timetables …", "kiwi__search-flight": "searching flights …",
      "travel__weather": "checking the weather …", "travel__best_time_to_visit": "checking the climate …",
      "travel__plan_road_trip": "planning the drive …" },
    useModel: "The model runs the form search (as before)",
    useModelHint: "Off: the code searches straight from the form, without downloading the model; works on phones too. Questions in the chat need the model.",
    direct: "Searched directly by the code from the form (without the model).",
    needModel: "To ask questions in the chat, load the model above first.", loadFirst: "Load the model above, or switch off “the model runs the form search”.",
    height: "Altitude", highest: "highest point of the road", there: "at the place", stays: "stays", food: "restaurants", outdoor: "outdoor map", error: "Something went wrong:",
  },
};
// interest key -> [sl label, en label]; weather value -> [sl label, en label, sl words, en words] (as in training)
const INTERESTS = {
  galleries: ["galerije", "galleries"], museums: ["muzeji", "museums"], culture: ["gradovi in zgodovina", "castles & history"],
  food: ["dobra hrana", "good food"], wine: ["vino", "wine"], hiking: ["pohodništvo", "hiking"], nature: ["narava", "nature"],
  caves: ["jame", "caves"], beach: ["plaža", "beach"], wellness: ["toplice", "spa"], skiing: ["smučanje", "skiing"],
  climbing: ["plezanje", "climbing"], nightlife: ["nočno življenje", "nightlife"], water: ["vodni športi", "kayaking"],
};
// weather WISHES (filters): "it doesn't matter" = choose nothing
const WEATHER = {
  sunny: ["sončno", "sunny", "sončno vreme", "sunny weather"], warm: ["toplo", "warm", "toplo vreme", "warm weather"],
  hot: ["vroče", "hot", "nekje vroče", "somewhere hot"], dry: ["suho", "dry", "suho vreme", "dry weather"],
  rain: ["deževno", "rainy", "deževno vreme", "rainy weather"], drizzle: ["pršenje", "drizzle", "pršenje", "drizzle"],
  storm: ["nevihte", "storms", "nevihtno vreme", "stormy weather"], snow: ["sneg", "snow", "sneg", "snow"],
  cold: ["mrzlo", "cold", "mrzlo vreme", "cold weather"], frost: ["zmrzal", "frost", "zmrzal", "frost"],
};
const MONTHS = { sl: ["januarja", "februarja", "marca", "aprila", "maja", "junija", "julija", "avgusta", "septembra", "oktobra", "novembra", "decembra"],
  en: ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"] };

let lang = (navigator.language || "sl").startsWith("sl") ? "sl" : "en";
let cfg, tmpl, engine, api, messages = [], busy = false, callId = 0;
const markers = [];

// ---------- UI basics ----------
function applyLang() {
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-t]").forEach((el) => { const v = T[lang][el.dataset.t]; if (typeof v === "string") el.textContent = v; });
  document.querySelectorAll("[data-tp]").forEach((el) => { el.placeholder = T[lang][el.dataset.tp]; });
  document.querySelectorAll(".lang button").forEach((b) => b.classList.toggle("on", b.dataset.lang === lang));
  renderChips();
}
function renderChips() {
  for (const [id, table] of [["interests", INTERESTS], ["weather", WEATHER]]) {
    const box = $(id), on = new Set([...box.querySelectorAll('[aria-pressed="true"]')].map((b) => b.dataset.k));
    box.innerHTML = "";
    for (const [k, labels] of Object.entries(table)) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "chip"; b.dataset.k = k; b.textContent = labels[lang === "sl" ? 0 : 1];
      b.setAttribute("aria-pressed", on.has(k) ? "true" : "false");
      b.onclick = () => b.setAttribute("aria-pressed", b.getAttribute("aria-pressed") === "true" ? "false" : "true");
      box.appendChild(b);
    }
  }
}
function toast(text, ms = 6000) { const t = $("toast"); t.textContent = text; t.hidden = false; clearTimeout(t._h); t._h = setTimeout(() => (t.hidden = true), ms); }
function addMsg(cls, html) {
  const d = document.createElement("div"); d.className = `msg ${cls}`; d.innerHTML = html; $("chat").appendChild(d);
  d.scrollIntoView({ behavior: "smooth", block: "end" }); return d;
}
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const md = (s) => DOMPurify.sanitize(marked.parse(s), { ADD_ATTR: ["target"] }).replaceAll("<a ", '<a target="_blank" rel="noopener" ');

// ---------- map ----------
// a calm base (OpenFreeMap Positron) with relief from elevation tiles (AWS Terrain Tiles, free, no key),
// marked hiking trails from Waymarked Trails once zoomed in, and an optional 3D view
const DEM = { type: "raster-dem", tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
  encoding: "terrarium", tileSize: 256, maxzoom: 14,
  attribution: '<a href="https://registry.opendata.aws/terrain-tiles/" target="_blank">Terrain Tiles (AWS / Mapzen)</a>' };
const contours = new mlcontour.DemSource({ url: DEM.tiles[0], encoding: "terrarium", maxzoom: 13, worker: true });
contours.setupMaplibre(maplibregl);
const map = new maplibregl.Map({ container: "map", style: "https://tiles.openfreemap.org/styles/positron",
  center: [14.5, 46.05], zoom: 5.2, maxPitch: 70, attributionControl: { compact: true } });
map.addControl(new maplibregl.NavigationControl({ visualizePitch: true }), "top-right");
map.addControl(new maplibregl.TerrainControl({ source: "dem3d", exaggeration: 1.4 }), "top-right");
const ROUTE_COLORS = ["#3f7f7b", "#c07a4a", "#6d6fa8", "#9b5f7d", "#5f8f4e", "#b0893a"];   // calm, tell-apart
const dark = matchMedia("(prefers-color-scheme: dark)").matches;

map.on("load", () => {
  const layers = map.getStyle().layers;
  const firstLabel = layers.find((l) => l.type === "symbol")?.id;
  // softer, warmer colours than plain Positron: water blue-grey, woods and parks faint green
  for (const l of layers) {
    try {
      if (l.type === "fill" && /water/.test(l.id)) map.setPaintProperty(l.id, "fill-color", "#cddfe2");
      else if (l.type === "fill" && /wood|forest|park|grass/.test(l.id)) {
        map.setPaintProperty(l.id, "fill-color", "#dfe9da"); map.setPaintProperty(l.id, "fill-opacity", 0.75);
      }
    } catch { /* a layer this style version does not have */ }
  }
  map.addSource("dem", DEM);
  map.addSource("dem3d", DEM);                  // a second source for 3D, as MapLibre recommends
  // colour by height (lowlands clear, then green, tan, brown, rock grey, snow white) under the shading
  map.addLayer({ id: "heights", type: "color-relief", source: "dem", paint: {
    "color-relief-opacity": ["interpolate", ["linear"], ["zoom"], 5, 0.55, 12, 0.4],
    "color-relief-color": ["interpolate", ["linear"], ["elevation"],
      0, "rgba(0,0,0,0)", 300, "rgba(0,0,0,0)", 500, "#e4ecd3", 900, "#e9e3c4", 1300, "#dfcfa8",
      1700, "#cdb38e", 2100, "#b9a89a", 2500, "#d9d6d2", 3000, "#ffffff"] } }, firstLabel);
  map.addLayer({ id: "relief", type: "hillshade", source: "dem", paint: {
    "hillshade-exaggeration": ["interpolate", ["linear"], ["zoom"], 4, 0.75, 9, 0.6, 13, 0.45],
    "hillshade-shadow-color": "#3e4f4c", "hillshade-highlight-color": "#ffffff",
    "hillshade-accent-color": "#5f6f5a", "hillshade-illumination-direction": 315 } }, firstLabel);
  // contour lines, computed in the browser from the same elevation tiles (maplibre-contour)
  map.addSource("contours", { type: "vector", maxzoom: 15, tiles: [contours.contourProtocolUrl({
    thresholds: { 9: [200, 1000], 10: [100, 500], 12: [50, 250], 14: [20, 100] }, elevationKey: "ele", levelKey: "level",
    contourLayer: "contours" })] });
  map.addLayer({ id: "contours", type: "line", source: "contours", "source-layer": "contours", minzoom: 9,
    paint: { "line-color": "#8a6f4e", "line-opacity": ["case", [">", ["get", "level"], 0], 0.45, 0.22],
             "line-width": ["case", [">", ["get", "level"], 0], 1, 0.5] } }, firstLabel);
  map.addLayer({ id: "contour-labels", type: "symbol", source: "contours", "source-layer": "contours", minzoom: 10,
    filter: [">", ["get", "level"], 0],
    layout: { "symbol-placement": "line", "text-field": ["concat", ["number-format", ["get", "ele"], {}], " m"],
              "text-font": ["Noto Sans Regular"], "text-size": 10, "symbol-spacing": 400 },
    paint: { "text-color": "#7a5f40", "text-halo-color": "rgba(255,255,255,0.85)", "text-halo-width": 1.4 } });
  map.addSource("trails", { type: "raster", tileSize: 256, maxzoom: 17,
    tiles: ["https://tile.waymarkedtrails.org/hiking/{z}/{x}/{y}.png"],
    attribution: '<a href="https://hiking.waymarkedtrails.org" target="_blank">Waymarked Trails</a> (CC BY-SA)' });
  map.addLayer({ id: "trails", type: "raster", source: "trails", minzoom: 9,
    paint: { "raster-opacity": ["interpolate", ["linear"], ["zoom"], 9, 0.45, 12, 0.85] } }, firstLabel);
  map.addSource("routes", { type: "geojson", data: { type: "FeatureCollection", features: [] } });
  // a white casing under each line keeps it readable on the relief; walking parts dotted, flights dashed
  map.addLayer({ id: "routes-casing", type: "line", source: "routes", filter: ["!=", ["get", "leg"], "walk"],
    layout: { "line-cap": "round", "line-join": "round" },
    paint: { "line-color": dark ? "#1b2321" : "#ffffff", "line-width": ["interpolate", ["linear"], ["zoom"], 5, 4, 12, 8],
             "line-opacity": ["case", ["get", "dim"], 0.25, 0.9] } }, firstLabel);
  for (const [id, leg, dash] of [["routes-ground", "ground", null], ["routes-flight", "flight", [2, 2]], ["routes-walk", "walk", [0.2, 2]]])
    map.addLayer({ id, type: "line", source: "routes", filter: ["==", ["get", "leg"], leg],
      layout: { "line-cap": "round", "line-join": "round" },
      paint: { "line-color": ["get", "color"], "line-width": ["interpolate", ["linear"], ["zoom"], 5, 2.2, 12, 4.5],
               "line-opacity": ["case", ["get", "dim"], 0.28, 0.95], ...(dash ? { "line-dasharray": dash } : {}) } }, firstLabel);
  // summits and passes with their height, from the OpenMapTiles data behind the base map (OSM natural=peak/saddle)
  const peakText = (sign) => ["format", ["concat", sign, ["coalesce", ["get", "name"], ""]], {}, "\n", {},
    ["concat", ["to-string", ["round", ["get", "ele"]]], " m"], { "font-scale": 0.85 }];
  map.addLayer({ id: "peaks", type: "symbol", source: "openmaptiles", "source-layer": "mountain_peak", minzoom: 8,
    filter: ["all", ["in", ["get", "class"], ["literal", ["peak", "volcano"]]], ["has", "ele"]],
    layout: { "text-field": peakText("▲ "), "text-font": ["Noto Sans Bold"],
              "text-size": ["interpolate", ["linear"], ["zoom"], 8, 10, 13, 12], "text-anchor": "top",
              "symbol-sort-key": ["-", 0, ["get", "ele"]], "text-padding": 6 },
    paint: { "text-color": "#4a3c2c", "text-halo-color": "rgba(255,255,255,0.9)", "text-halo-width": 1.5 } });
  map.addLayer({ id: "passes", type: "symbol", source: "openmaptiles", "source-layer": "mountain_peak", minzoom: 8,
    filter: ["all", ["==", ["get", "class"], "saddle"], ["has", "ele"], ["has", "name"]],
    layout: { "text-field": peakText("◇ "), "text-font": ["Noto Sans Italic"],
              "text-size": ["interpolate", ["linear"], ["zoom"], 8, 10, 13, 12], "text-anchor": "top",
              "symbol-sort-key": ["-", 0, ["get", "ele"]], "text-padding": 6 },
    paint: { "text-color": "#7b4f2a", "text-halo-color": "rgba(255,255,255,0.9)", "text-halo-width": 1.5 } });
});

// the height of any point you click
map.on("click", async (e) => {
  if (e.originalEvent.target.closest?.(".pin, .maplibregl-popup")) return;
  const h = await heightAt(e.lngLat.lng, e.lngLat.lat, 13);   // the relief's own elevation tiles, ~15 m per pixel
  if (h != null) new maplibregl.Popup({ closeButton: false, className: "ele-pop", offset: 6 }).setLngLat(e.lngLat)
    .setHTML(`${T[lang].height} <b>~${Math.round(h)} m</b>`).addTo(map);
});

// ---------- the suggested routes: real roads (OSRM), real train/bus lines (Transitous), flights as arcs ----------
let routeFeatures = [], routeRun = 0, popups = {};
function decodePolyline(str, precision = 6) {            // Google's encoded polyline, as Transitous sends it
  const f = 10 ** precision, out = []; let i = 0, lat = 0, lon = 0;
  while (i < str.length) {
    for (const k of [0, 1]) {
      let shift = 0, result = 0, b;
      do { b = str.charCodeAt(i++) - 63; result |= (b & 0x1f) << shift; shift += 5; } while (b >= 0x20);
      const d = result & 1 ? ~(result >> 1) : result >> 1;
      if (k === 0) lat += d; else lon += d;
    }
    out.push([lon / f, lat / f]);
  }
  return out;
}
function arc(a, b, n = 64) {                              // great circle, for flights
  const r = Math.PI / 180, [l1, p1, l2, p2] = [a[0] * r, a[1] * r, b[0] * r, b[1] * r];
  const d = 2 * Math.asin(Math.sqrt(Math.sin((p2 - p1) / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin((l2 - l1) / 2) ** 2));
  if (!d) return [a, b];
  return Array.from({ length: n + 1 }, (_, i) => {
    const t = i / n, A = Math.sin((1 - t) * d) / Math.sin(d), B = Math.sin(t * d) / Math.sin(d);
    const x = A * Math.cos(p1) * Math.cos(l1) + B * Math.cos(p2) * Math.cos(l2);
    const y = A * Math.cos(p1) * Math.sin(l1) + B * Math.cos(p2) * Math.sin(l2), z = A * Math.sin(p1) + B * Math.sin(p2);
    return [Math.atan2(y, x) / r, Math.atan2(z, Math.hypot(x, y)) / r];
  });
}
async function getJSON(url) {
  const r = await fetch(url, { signal: AbortSignal.timeout(20000) });
  if (!r.ok) throw new Error(r.status);
  return r.json();
}
async function routeLegs(o, f) {
  const a = [o.lon, o.lat], b = [f.lon, f.lat];
  if (f.mode === "flight") return [{ leg: "flight", coords: arc(a, b) }];
  if (f.mode === "train/bus") {
    // the day of the trip at 8:00; dates beyond the published timetables use the same weekday next week
    const day = new Date(`${f.start || localToday()}T08:00:00`);
    while (day - Date.now() > 14 * 864e5) day.setDate(day.getDate() - 7);   // ends 7–14 days ahead, same weekday
    const q = new URLSearchParams({ fromPlace: `${o.lat},${o.lon}`, toPlace: `${f.lat},${f.lon}`, time: day.toISOString(),
      transitModes: "RAIL,HIGHSPEED_RAIL,LONG_DISTANCE,NIGHT_RAIL,REGIONAL_RAIL,REGIONAL_FAST_RAIL,COACH,BUS", maxTransfers: "3" });
    const its = (await getJSON(`https://api.transitous.org/api/v5/plan?${q}`)).itineraries || [];
    const it = its.reduce((x, y) => (!x || y.duration < x.duration ? y : x), null);   // the quickest, not the first
    if (it) return it.legs.map((l) => ({ leg: l.mode === "WALK" ? "walk" : "ground",
      coords: decodePolyline(l.legGeometry.points, l.legGeometry.precision ?? 6) }));
    return [{ leg: "flight", coords: arc(a, b, 8) }];  // no timetable found: a plain dashed line, not a made-up track
  }
  const r = await getJSON(`https://router.project-osrm.org/route/v1/driving/${a.join(",")};${b.join(",")}?overview=full&geometries=geojson&steps=true`);
  // points outside tunnels, to find the highest point of the road (a tunnel's DEM height is the mountain above it)
  const open = r.routes[0].legs[0].steps.filter((s) => !TUNNEL.test(`${s.name || ""} ${s.ref || ""}`))
    .flatMap((s) => s.geometry.coordinates);
  return [{ leg: "ground", coords: r.routes[0].geometry.coordinates, open }];
}
const TUNNEL = /tunnel|tunel|predor|galleria|traforo|alagút/i;
const km = (p, q) => 111.2 * Math.hypot(q[1] - p[1], (q[0] - p[0]) * Math.cos(p[1] * Math.PI / 180));
// heights straight from the elevation tiles the relief is drawn from (Terrarium PNG: h = R*256 + G + B/256 - 32768);
// no rate limit and already in the browser cache. Zoom 11 is ~55 m per pixel here, like a 90 m DEM.
const demTiles = new Map();
let decodePNG = async (url) => {                     // -> Uint8ClampedArray RGBA of 256x256 (Node tests replace it)
  const img = await createImageBitmap(await (await fetch(url)).blob());
  const c = new OffscreenCanvas(256, 256).getContext("2d", { willReadFrequently: true });
  c.drawImage(img, 0, 0);
  return c.getImageData(0, 0, 256, 256).data;
};
async function heightAt(lon, lat, z = 11) {
  const n = 2 ** z, r = lat * Math.PI / 180;
  const xt = (lon + 180) / 360 * n, yt = (1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2 * n;
  const x = Math.floor(xt), y = Math.floor(yt), key = `${z}/${x}/${y}`;
  if (!demTiles.has(key)) demTiles.set(key, decodePNG(DEM.tiles[0].replace("{z}/{x}/{y}", key)).catch(() => null));
  const px = await demTiles.get(key);
  if (!px) return null;
  const i = 4 * (Math.min(255, Math.floor((yt - y) * 256)) * 256 + Math.min(255, Math.floor((xt - x) * 256)));
  return px[i] * 256 + px[i + 1] + px[i + 2] / 256 - 32768;
}
async function roadHeights(points) {
  // the road's highest point, from a height every ~250 m. A height counts only if the road can reach it from the
  // rest of the profile at <=15 % (+40 m for the DEM's coarseness): over a tunnel the mountain rises far steeper
  // than any road, so the summit above the Karawanks tunnel is not taken for the road's height.
  if (points.length < 2) return null;
  const pts = [{ p: points[0], d: 0 }];
  for (let i = 1, d = 0; i < points.length; i++) {
    d += km(points[i - 1], points[i]);
    if (d - pts.at(-1).d >= 0.25 || i === points.length - 1) pts.push({ p: points[i], d });
  }
  const h = await Promise.all(pts.map(({ p }) => heightAt(p[0], p[1])));
  const ok = h.map((x) => x != null), G = 150, SLACK = 40;   // 150 m per km = 15 %
  // fwd[i] = lowest h[j] + G*(d_i - d_j) over j < i; bwd likewise from the other end: O(n) instead of all pairs
  const fwd = Array(h.length).fill(Infinity), bwd = Array(h.length).fill(Infinity);
  for (let i = 1, best = Infinity; i < h.length; i++) {
    if (ok[i - 1]) best = Math.min(best + G * (pts[i].d - pts[i - 1].d), h[i - 1]); else best += G * (pts[i].d - pts[i - 1].d);
    fwd[i] = best;
  }
  for (let i = h.length - 2, best = Infinity; i >= 0; i--) {
    if (ok[i + 1]) best = Math.min(best + G * (pts[i + 1].d - pts[i].d), h[i + 1]); else best += G * (pts[i + 1].d - pts[i].d);
    bwd[i] = best;
  }
  let top = null;
  for (let i = 0; i < h.length; i++)
    if (ok[i] && h[i] <= Math.min(fwd[i], bwd[i]) + SLACK && (top === null || h[i] > top)) top = h[i];
  const end = h.findLast((x) => x != null);
  return top === null ? null : { top: Math.round(top), end: Math.round(end) };
}
function paintRoutes(active = null) {
  map.getSource("routes")?.setData({ type: "FeatureCollection",
    features: routeFeatures.map((x) => ({ ...x, properties: { ...x.properties, dim: active !== null && x.properties.rank !== active } })) });
}
async function drawRoutes(features) {
  const run = ++routeRun, o = features.find((f) => f.type === "origin");
  routeFeatures = []; paintRoutes();
  if (!o) return;
  const dests = features.filter((f) => f.type === "destination");
  await Promise.all(dests.map(async (f) => {
    let legs;
    try { legs = await routeLegs(o, f); } catch { legs = [{ leg: "flight", coords: arc([o.lon, o.lat], [f.lon, f.lat], 8) }]; }
    if (run !== routeRun) return;                         // a newer answer is already on the map
    const color = ROUTE_COLORS[(f.rank - 1) % ROUTE_COLORS.length];
    for (const l of legs) routeFeatures.push({ type: "Feature", geometry: { type: "LineString", coordinates: l.coords },
      properties: { rank: f.rank, color, leg: l.leg } });
    if (!map.getSource("routes")) await new Promise((ok) => map.once("load", ok));
    paintRoutes();
    if (legs[0].open) {
      const hgt = await roadHeights(legs[0].open).catch(() => null);
      const p = popups[f.rank];
      if (hgt && p && run === routeRun)
        p.popup.setHTML(p.html + `<br><span class="muted">⛰ ${T[lang].highest} ~${hgt.top} m · ${T[lang].there} ~${hgt.end} m</span>`);
    }
  }));
}

function clearMarkers() { while (markers.length) markers.pop().remove(); routeRun++; routeFeatures = []; popups = {}; paintRoutes(); }
function showFeatures(features) {
  if (!features.length) return;
  const bounds = new maplibregl.LngLatBounds();
  if (features.some((f) => f.type === "destination")) drawRoutes(features);
  for (const f of features) {
    const el = document.createElement("div");
    el.className = "pin" + (f.type === "origin" ? " origin" : "");
    if (f.type === "destination") {
      el.textContent = f.rank;
      el.style.background = ROUTE_COLORS[(f.rank - 1) % ROUTE_COLORS.length];   // pin and its route share a colour
    }
    const links = f.links || {};
    const html = f.type === "destination"
      ? `<b>${esc(f.name)}</b>${f.country ? ` · ${esc(f.country)}` : ""}<br>${esc(f.kind || "")}` +
        `${f.mode ? `<br>${esc(f.mode)} · ${f.travel_h} h` : ""}${f.price ? ` · ${esc(String(f.price))}${typeof f.price === "number" ? " EUR" : ""}` : ""}` +
        `${f.weather ? `<br>${esc(f.weather)}` : ""}` +
        // links are already URL-encoded by the Python side: only escape them for the attribute (encodeURI would
        // encode the % signs again and break the Booking/Tripadvisor searches)
        "<br>" + [["stays_search", T[lang].stays], ["restaurants", T[lang].food], ["outdoor_map", T[lang].outdoor]]
          .filter(([k]) => /^https:\/\//.test(links[k] || ""))
          .map(([k, label]) => `<a href="${esc(links[k])}" target="_blank" rel="noopener">${label}</a>`).join(" · ")
      : `<b>${esc(f.name)}</b>`;
    const popup = new maplibregl.Popup({ offset: 18, maxWidth: "260px" }).setHTML(html);
    if (f.type === "destination") {           // an open pin brings its route forward and fades the others
      popups[f.rank] = { popup, html };
      popup.on("open", () => paintRoutes(f.rank));
      popup.on("close", () => paintRoutes());
    }
    const m = new maplibregl.Marker({ element: el }).setLngLat([f.lon, f.lat]).setPopup(popup).addTo(map);
    markers.push(m); bounds.extend([f.lon, f.lat]);
  }
  const narrow = window.innerWidth < 720;
  map.fitBounds(bounds, { padding: narrow ? { top: 40, bottom: window.innerHeight * 0.6, left: 30, right: 30 }
                                           : { top: 60, bottom: 60, left: 480, right: 60 }, maxZoom: 9, duration: 900 });
}

// ---------- the travel code (Python in the browser) ----------
async function loadPython() {
  const py = await loadPyodide({ indexURL: CONFIG.PYODIDE });
  await py.loadPackage(["tzdata"]);
  const zip = await (await fetch("./py.zip")).arrayBuffer();
  py.unpackArchive(new Uint8Array(zip), "zip", { extractDir: "/home/pyodide/kam" });
  py.runPython("import sys; sys.path.insert(0, '/home/pyodide/kam')");
  return py.pyimport("kamapi");
}
const PY = { tool: async (b) => JSON.parse(await api.tool(JSON.stringify(b))),
             answer: (b) => JSON.parse(api.answer(JSON.stringify(b))),
             check: (b) => JSON.parse(api.check(JSON.stringify(b))) };

// ---------- model ----------
async function loadModel() {
  if (!navigator.gpu) { $("modelStatus").textContent = T[lang].noGpu; return; }
  if (CONFIG.HF_USER.startsWith("VPIŠI")) { $("modelStatus").textContent = "config.js: HF_USER is not filled in."; return; }
  $("loadBtn").disabled = true; $("bar").hidden = false; $("modelStatus").textContent = T[lang].loading;
  const m = { id: CONFIG.MODEL_REPO, url: `https://huggingface.co/${CONFIG.HF_USER}/${CONFIG.MODEL_REPO}`,
              lib: CONFIG.MODEL_LIB, context: CONFIG.CONTEXT };
  const appConfig = { model_list: [{ model: m.url, model_id: m.id, model_lib: m.lib,
    overrides: { context_window_size: m.context, conv_config: { stop_token_ids: [248046, 248044] } } }] };
  try {
    engine = await webllm.CreateMLCEngine(m.id, { appConfig, initProgressCallback: (p) => {
      $("barFill").style.width = `${Math.round((p.progress || 0) * 100)}%`;
      $("modelStatus").textContent = `${T[lang].loading} ${Math.round((p.progress || 0) * 100)}%`;
    } });
    $("modelStatus").textContent = T[lang].ready; $("bar").hidden = true; $("loadBtn").hidden = true; updateGo();
  } catch (e) {
    $("modelStatus").textContent = `${T[lang].error} ${e.message || e}`; $("loadBtn").disabled = false;
  }
}

// render exactly as in training (tool-call arguments as objects)
function render(msgs) {
  const forTemplate = msgs.map((m) => m.tool_calls ? { ...m, tool_calls: m.tool_calls.map((tc) => ({ ...tc,
    function: { ...tc.function, arguments: JSON.parse(tc.function.arguments || "{}") } })) } : m);
  return tmpl.render({ messages: forTemplate, tools: cfg.tools, add_generation_prompt: true, enable_thinking: false });
}

// read tool calls like vLLM's qwen3_coder parser: <tool_call><function=NAME><parameter=KEY>VALUE</parameter>…
function schemaOf(name) { return (cfg.tools.find((t) => t.function.name === name) || {}).function?.parameters?.properties || {}; }
function convert(raw, schema) {
  const types = schema?.type ? [schema.type] : (schema?.anyOf || []).map((s) => s.type);
  if (types.includes("string") && types.length <= 2 && !types.some((t) => ["array", "object", "integer", "number", "boolean"].includes(t))) return raw;
  try { return JSON.parse(raw); } catch { return raw; }
}
function parse(text) {
  text = text.replace(/<think>[\s\S]*?<\/think>/g, "");
  const calls = [];
  const re = /<tool_call>\s*<function=([^>\n]+)>([\s\S]*?)<\/function>\s*<\/tool_call>/g;
  let m;
  while ((m = re.exec(text))) {
    const name = m[1].trim(), props = schemaOf(name), args = {};
    const pr = /<parameter=([^>\n]+)>\n?([\s\S]*?)\n?<\/parameter>/g;
    let p;
    while ((p = pr.exec(m[2]))) args[p[1].trim()] = convert(p[2], props[p[1].trim()]);
    calls.push({ name, args });
  }
  return { content: text.replace(re, "").trim(), calls };
}

// what the model sees: the model only chooses the next tool, so results of earlier questions (already answered,
// and the answers stay in the history) are shortened, and the oldest questions are dropped when the context fills
const PROMPT_CHARS = 36000;            // ≈ 12k tokens of the 16k context, the rest for tool lists and the reply
function forModel(msgs) {
  const lastUser = msgs.map((m) => m.role).lastIndexOf("user");
  let out = msgs.map((m, i) => (m.role === "tool" && i < lastUser && m.content.length > 400
    ? { ...m, content: m.content.slice(0, 300) + " …[older result, already answered above]" } : m));
  const size = (ms) => ms.reduce((n, m) => n + (m.content || "").length + JSON.stringify(m.tool_calls || "").length, 0);
  while (size(out) > PROMPT_CHARS) {
    const next = out.findIndex((m, i) => i > 1 && m.role === "user");
    if (next < 0 || next >= out.map((m) => m.role).lastIndexOf("user")) break;
    out = [out[0], ...out.slice(next)];
  }
  return out;
}
function localToday() { return new Date().toLocaleDateString("sv-SE"); }   // YYYY-MM-DD in the visitor's time zone

async function generate() {
  const out = await engine.completions.create({ prompt: render(forModel(messages)), max_tokens: 1800, temperature: 0, stop: ["<|im_end|>"] });
  return out.choices[0].text || "";
}

// the answer to tool results is written by code (the app's templates): the model only orchestrates
function showAnswer(features, status, note = "") {
  const ans = PY.answer({ messages, lang });
  messages.push({ role: "assistant", content: ans.content });
  const shown = ans.picked?.length ? features.filter((f) => f.type !== "destination" || ans.picked.includes(f.rank)) : features;
  if (shown.some((f) => f.type === "destination")) clearMarkers();
  showFeatures(shown);
  status.remove();
  addMsg("bot", (note ? `<p class="muted small">${esc(note)}</p>` : "") + md(ans.final));
}

function updateGo() { $("go").disabled = busy || !api; }

// ---------- the form without the model: its fields ARE the arguments of the first tool ----------
function formArgs() {
  const picked = (id) => [...$(id).querySelectorAll('[aria-pressed="true"]')].map((b) => b.dataset.k);
  const n = +$("people").value || 1;
  return { origin: $("origin").value.trim(), start: $("start").value, end: $("end").value, interests: picked("interests"),
           weather: picked("weather"), ...(n > 1 ? { travellers: n } : {}), ...($("road").checked ? { road_trip: true } : {}) };
}
async function runDirect(userText) {
  busy = true; updateGo();
  messages.push({ role: "user", content: userText });
  addMsg("user", esc(userText));
  const status = addMsg("status", T[lang].tool["travel__discover_trips"]);
  try {
    // the same call the model would make, written into the history, so the model can continue the chat later
    const tc = { id: `call_${++callId}`, type: "function", function: { name: "travel__discover_trips", arguments: JSON.stringify(formArgs()) } };
    messages.push({ role: "assistant", content: "", tool_calls: [tc] });
    const r = await PY.tool({ name: tc.function.name, arguments: JSON.parse(tc.function.arguments), messages, today: localToday() });
    tc.function.arguments = JSON.stringify(r.arguments);
    messages.push({ role: "tool", tool_call_id: tc.id, content: r.content });
    showAnswer(r.features || [], status, T[lang].direct);
  } catch (e) {
    status.remove(); addMsg("bot", `${T[lang].error} ${esc(String(e.message || e))}`);
  } finally {
    busy = false; updateGo(); $("ask").hidden = false;
  }
}

// ---------- the agent loop (as agent/chat.py) ----------
async function runTurn(userText) {
  busy = true; updateGo();
  messages.push({ role: "user", content: userText });
  addMsg("user", esc(userText));
  let nudged = false, repaired = false;
  const status = addMsg("status", T[lang].thinking);
  try {
    for (let step = 0; step < MAX_STEPS; step++) {
      const { content, calls } = parse(await generate());
      if (calls.length) {
        const msg = { role: "assistant", content, tool_calls: calls.map((c) => ({ id: `call_${++callId}`, type: "function",
          function: { name: c.name, arguments: JSON.stringify(c.args) } })) };
        messages.push(msg);
        const features = [];
        for (const tc of msg.tool_calls) {
          status.textContent = T[lang].tool[tc.function.name] || tc.function.name;
          const r = await PY.tool({ name: tc.function.name, arguments: JSON.parse(tc.function.arguments), messages, today: localToday() });
          tc.function.arguments = JSON.stringify(r.arguments);
          messages.push({ role: "tool", tool_call_id: tc.id, content: r.content });
          features.push(...(r.features || []));
        }
        showAnswer(features, status);
        return;
      }
      const chk = PY.check({ answer: content, messages });
      if (chk.nudge && !nudged) {                      // a dated request answered without any tool
        messages.push({ role: "assistant", content }, { role: "user", content: cfg.nudge }); nudged = true; continue;
      }
      if (chk.problems.length && !repaired) {         // one repair round, as in the app
        messages.push({ role: "assistant", content },
          { role: "user", content: cfg.repair.replace("{items}", chk.problems.map((p) => `- ${p}`).join("\n")) });
        repaired = true; continue;
      }
      messages.push({ role: "assistant", content });
      status.remove();
      addMsg("bot", md(chk.final));
      return;
    }
    status.remove(); addMsg("bot", esc("(stopped: too many tool steps)"));
  } catch (e) {
    status.remove(); addMsg("bot", `${T[lang].error} ${esc(String(e.message || e))}`);
  } finally {
    busy = false; updateGo(); $("ask").hidden = false;
  }
}

// ---------- the form -> a message in the words the model learned ----------
function dayText(iso) { const d = new Date(iso + "T12:00"); return lang === "sl" ? `${d.getDate()}. ${MONTHS.sl[d.getMonth()]}` : `${d.getDate()} ${MONTHS.en[d.getMonth()]}`; }
function joinWords(ws) { return ws.length < 2 ? ws.join("") : ws.slice(0, -1).join(", ") + (lang === "sl" ? " in " : " and ") + ws.at(-1); }
function formMessage() {
  const origin = $("origin").value.trim(), s = $("start").value, e = $("end").value, n = +$("people").value || 1;
  const ints = [...$("interests").querySelectorAll('[aria-pressed="true"]')].map((b) => INTERESTS[b.dataset.k][lang === "sl" ? 0 : 1]);
  const wx = [...$("weather").querySelectorAll('[aria-pressed="true"]')].map((b) => WEATHER[b.dataset.k][lang === "sl" ? 2 : 3]);
  const when = s === e ? (lang === "sl" ? dayText(s) : `on ${dayText(s)}`) : (lang === "sl" ? `od ${dayText(s)} do ${dayText(e)}` : `from ${dayText(s)} to ${dayText(e)}`);
  let t;
  if (lang === "sl") {
    t = `${$("road").checked ? `Radi bi šli na potovanje z avtom iz kraja ${origin}` : `Čas imam ${when}, začnem v kraju ${origin}`}${$("road").checked ? ` ${when}` : ""}.`;
    if (ints.length) t += ` Zanima me: ${joinWords(ints)}.`;
    if (wx.length) t += ` Vreme: ${joinWords(wx)}.`;
    if (n > 1) t += ` Nas je ${n}.`;
  } else {
    t = $("road").checked ? `We want a road trip from ${origin} ${when}.` : `I'm free ${when}, starting in ${origin}.`;
    if (ints.length) t += ` I like ${joinWords(ints)}.`;
    if (wx.length) t += ` Weather: ${joinWords(wx)}.`;
    if (n > 1) t += ` There are ${n} of us.`;
  }
  return t;
}

// ---------- start ----------
(async function main() {
  const today = new Date(), iso = (d) => d.toISOString().slice(0, 10);
  const sat = new Date(today); sat.setDate(today.getDate() + ((6 - today.getDay() + 7) % 7 || 7));
  const sun = new Date(sat); sun.setDate(sat.getDate() + 1);
  $("start").value = iso(sat); $("end").value = iso(sun); $("start").min = $("end").min = iso(today);
  applyLang();
  document.querySelectorAll(".lang button").forEach((b) => (b.onclick = () => { lang = b.dataset.lang; applyLang(); }));
  $("modelStatus").textContent = T[lang].preparing;
  try {
    api = await loadPython();
    cfg = JSON.parse(api.config("Ljubljana, Slovenia"));
    tmpl = new Template(await (await fetch("./data/chat_template.jinja")).text());
  } catch (e) {
    $("modelStatus").textContent = `${T[lang].error} ${e.message || e}`; $("loadBtn").disabled = true; return;
  }
  $("modelStatus").textContent = T[lang].modelIdle;
  if (!navigator.gpu) {                 // phones, Firefox, Safari: the form still works, without the model
    $("modelStatus").textContent = T[lang].noGpu; $("loadBtn").disabled = true;
    $("useModel").checked = false; $("useModel").disabled = true;
  }
  updateGo();
  $("loadBtn").onclick = loadModel;
  $("form").onsubmit = (ev) => {
    ev.preventDefault();
    if (busy || !api) return;
    const viaModel = $("useModel").checked;
    if (viaModel && !engine) { toast(T[lang].loadFirst); return; }
    if ($("end").value < $("start").value) { toast(lang === "sl" ? "Konec mora biti po začetku." : "The end must be after the start."); return; }
    messages = [{ role: "system", content: cfg.system }]; $("chat").innerHTML = ""; clearMarkers();
    (viaModel ? runTurn : runDirect)(formMessage());
  };
  $("ask").onsubmit = (ev) => {
    ev.preventDefault();
    const q = $("askInput").value.trim();
    if (!q || busy) return;
    if (!engine) { toast(T[lang].needModel); return; }
    if (!messages.length) messages = [{ role: "system", content: cfg.system }];
    $("askInput").value = ""; runTurn(q);
  };
})();
