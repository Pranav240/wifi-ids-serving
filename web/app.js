"use strict";
const MODELS = ["CNN", "LSTM", "Transformer"];
const $ = (id) => document.getElementById(id);
const OUTCOME = {
  "win": "INT8 wins",
  "trade-off": "Trade-off: INT8 is faster but less accurate",
  "no difference": "No difference that matters",
  "loss": "INT8 loses",
  "inconclusive": "Inconclusive",
};

function row(cells) {
  const tr = document.createElement("tr");
  for (const c of cells) tr.append(Object.assign(document.createElement("td"), { textContent: c }));
  return tr;
}

async function getJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || `error ${r.status}`);
  return r.json();
}

async function showStatus() {
  let text;
  try {
    const s = await getJson("/api/status");
    const n = (v) => (v ?? 0).toLocaleString("en");
    text = s.state === "running" ? `Running: ${s.model}, ${n(s.answered)} of ${n(s.total)} windows answered`
      : s.state === "finished" ? `Finished: ${s.runs} ${s.runs === 1 ? "replay" : "replays"}, ${n(s.answered)} windows answered`
      : "No replay has run yet";
  } catch { text = "The dashboard cannot reach its server"; }
  if ($("status").textContent !== text) $("status").textContent = text;
}

let drawn = null;

function chart(points) {
  drawn = points;
  const W = Math.max(300, $("chart").clientWidth), H = 260, L = 48, R = 12, T = 12, B = 34, NS = "http://www.w3.org/2000/svg";
  const names = ["champion", "challenger"];
  const top = Math.max(...points.flatMap((p) => names.map((v) => p[v]))) * 1.1;
  const raw = top / 4, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((k) => k >= raw);
  const max = step * Math.ceil(top / step);
  const x = (i) => L + (i / (points.length - 1)) * (W - L - R), y = (v) => H - B - (v / max) * (H - T - B);
  const el = (tag, attrs, text) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    return e;
  };
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Median request latency of both versions over the replay" });
  for (let v = 0; v <= max + 1e-9; v += step) {
    svg.append(el("line", { class: "grid", x1: L, x2: W - R, y1: y(v), y2: y(v) }));
    svg.append(el("text", { x: L - 8, y: y(v) + 4, "text-anchor": "end" }, String(+v.toFixed(3))));
  }
  svg.append(el("text", { x: L, y: H - 8 }, "Start of the replay"), el("text", { x: W - R, y: H - 8, "text-anchor": "end" }, "End"));
  svg.append(el("text", { x: L + 6, y: T + 10 }, "ms, median of each part"));
  for (const v of names) svg.append(el("path", { class: v, d: points.map((p, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(p[v]).toFixed(1)}`).join("") }));
  const cross = el("line", { class: "grid", y1: T, y2: H - B, visibility: "hidden" });
  const dots = names.map((v) => el("circle", { class: v, r: 5, visibility: "hidden" }));
  svg.append(cross, ...dots);
  const tip = Object.assign(document.createElement("div"), { id: "tip", hidden: true });
  svg.addEventListener("pointermove", (e) => {
    const box = svg.getBoundingClientRect(), px = ((e.clientX - box.left) / box.width) * W;
    const i = Math.max(0, Math.min(points.length - 1, Math.round(((px - L) / (W - L - R)) * (points.length - 1))));
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    dots.forEach((d, k) => { d.setAttribute("cx", x(i)); d.setAttribute("cy", y(points[i][names[k]])); d.setAttribute("visibility", "visible"); });
    tip.textContent = `Part ${i + 1}: champion ${points[i].champion.toFixed(2)} ms, challenger ${points[i].challenger.toFixed(2)} ms`;
    tip.hidden = false;
    const at = (x(i) / W) * box.width;
    tip.style.left = `${Math.max(0, Math.min(box.width - tip.offsetWidth, at - tip.offsetWidth / 2))}px`;
  });
  svg.addEventListener("pointerleave", () => { tip.hidden = true; for (const e of [cross, ...dots]) e.setAttribute("visibility", "hidden"); });
  $("chart").replaceChildren(svg, tip);
  $("points").tBodies[0].replaceChildren(...points.map((p) => row([p.part + 1, p.champion.toFixed(3), p.challenger.toFixed(3)])));
}

async function showModel(model) {
  for (const b of $("picker").children) b.setAttribute("aria-pressed", String(b.textContent === model));
  try {
    const r = await getJson(`/api/results/${model}`);
    const pct = (v) => `${(v * 100).toFixed(2)}%`, change = (v) => `${v > 0 ? "+" : ""}${((v - 1) * 100).toFixed(1)}%`;
    const pts = (v) => `${v > 0 ? "+" : ""}${(v * 100).toFixed(2)}`;
    $("outcome").textContent = OUTCOME[r.outcome];
    $("explain").textContent = `INT8 against float32: p50 latency ${change(r.latency_ratio_p50)} (interval ${change(r.latency_ratio_ci[0])} to ${change(r.latency_ratio_ci[1])}), `
      + `accuracy ${pts(r.accuracy_difference)} points (${pts(r.accuracy_difference_ci[0])} to ${pts(r.accuracy_difference_ci[1])}).`
      + (r.enough_windows ? "" : ` Underpowered: the plan asked for ${r.windows_per_version_needed.toLocaleString("en")} windows per version.`);
    $("summary").tBodies[0].replaceChildren(...[["Champion (float32)", r.champion], ["Challenger (INT8)", r.challenger]].map(([name, a]) =>
      row([name, a.windows.toLocaleString("en"), `${a.p50_ms.toFixed(2)} ms`, `${a.p95_ms.toFixed(2)} ms`, pct(a.accuracy), a.macro_f1.toFixed(3)])));
    chart(r.latency_over_time);
  } catch (e) {
    $("outcome").textContent = "No result yet";
    $("explain").textContent = e.message === "no result yet" ? `The ${model} test has not been run.` : e.message;
    drawn = null;
    $("summary").tBodies[0].replaceChildren(); $("chart").replaceChildren(); $("points").tBodies[0].replaceChildren();
  }
}

$("picker").append(...MODELS.map((m) => {
  const b = Object.assign(document.createElement("button"), { textContent: m, type: "button" });
  b.addEventListener("click", () => showModel(m));
  return b;
}));
let resizing;
addEventListener("resize", () => { clearTimeout(resizing); resizing = setTimeout(() => drawn && chart(drawn), 150); });
showModel(MODELS[0]);
showStatus();
setInterval(showStatus, 2000);
