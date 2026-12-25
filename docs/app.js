"use strict";
const $ = id => document.getElementById(id), css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const NS = "http://www.w3.org/2000/svg";

// ---------- data ----------
const X = Float32Array.from(DIGITS.x, c => (c.charCodeAt(0) - 97) / 16), Y = Array.from(DIGITS.y, Number);
const CUT = 1257, trainX = X.subarray(0, CUT * 64), trainY = Y.slice(0, CUT), testX = X.subarray(CUT * 64), testY = Y.slice(CUT);

function paint(canvas, px, lo, hi, invert) {
  const c = canvas.getContext("2d"), s = canvas.width, im = c.createImageData(s, canvas.height);
  for (let i = 0; i < px.length; i++) {
    let v = Math.max(0, Math.min(255, 255 * (px[i] - lo) / (hi - lo)));
    if (invert) v = 255 - v;
    im.data.set([v, v, v, 255], i * 4);
  }
  c.putImageData(im, 0, 0);
}
paint($("band"), gaussian(new Float32Array(320 * 30)), -3, 3);

const tiles = Array.from({ length: 8 }, () => { const c = document.createElement("canvas"); c.width = c.height = 8; c.className = "px"; $("tiles").append(c); return c; });
const showStatic = x => tiles.forEach((c, i) => paint(c, x.subarray(i * 64, i * 64 + 64), -2.5, 2.5));
showStatic(gaussian(new Float32Array(8 * 64)));

// Two test images of every digit, in order of appearance.
const picks = []; for (let r = 0; r < 2; r++) for (let d = 0; d < 10; d++) picks.push(testY.map((y, i) => y === d ? i : -1).filter(i => i >= 0)[r]);
const exam = picks.map(i => {
  const box = document.createElement("div"), c = document.createElement("canvas"), q = document.createElement("div");
  c.width = c.height = 8; c.className = "px"; c.setAttribute("role", "img"); c.setAttribute("aria-label", "Handwritten " + testY[i]); q.className = "q"; q.textContent = "\u00a0";
  box.append(c, q); $("exam").append(box); paint(c, testX.subarray(i * 64, i * 64 + 64), 0, 1, true);
  return q;
});

// ---------- chart ----------
const STEPS = 600, box = { l: 44, r: 486, t: 14, b: 232 };
const NAMES = { "111": "everything", "001": "last layer only", "110": "all but the last", "000": "nothing" };
const DASH = { "111": "", "001": "7 4", "110": "2 4", "000": "10 3 2 3" };
let runs = [];
function el(tag, attrs, text) { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text) e.textContent = text; return e; }
function drawChart() {
  const svg = $("chart"), width = matchMedia("(max-width:760px)").matches ? 390 : 640; // narrow drawing on phones keeps the text readable
  svg.setAttribute("viewBox", `0 0 ${width} 278`); box.r = width - 154;
  const sx = s => box.l + (box.r - box.l) * s / STEPS, sy = a => box.b - (box.b - box.t) * a;
  svg.replaceChildren();
  for (const a of [0, .25, .5, .75, 1]) svg.append(el("line", { x1: box.l, x2: box.r, y1: sy(a), y2: sy(a), stroke: css("--line") }), el("text", { x: box.l - 8, y: sy(a) + 4, "text-anchor": "end" }, a * 100 + "%"));
  for (const s of width < 640 ? [0, 300, 600] : [0, 200, 400, 600]) svg.append(el("text", { x: sx(s), y: box.b + 20, "text-anchor": "middle" }, String(s)));
  svg.append(el("text", { x: (box.l + box.r) / 2, y: box.b + 36, "text-anchor": "middle" }, "training steps on static"));
  svg.append(el("line", { x1: box.l, x2: box.r, y1: sy(.1), y2: sy(.1), stroke: css("--gray"), "stroke-dasharray": "3 3" }), el("text", { x: box.l + 6, y: sy(.1) + 15 }, "guessing"));
  const ends = [];
  for (const r of runs) {
    const color = css(r.share[2] === "1" ? "--blue" : "--orange"), [s, a] = r.points[r.points.length - 1];
    svg.append(el("polyline", { points: r.points.map(p => sx(p[0]) + "," + sy(p[1])).join(" "), fill: "none", stroke: color, "stroke-width": 2, "stroke-dasharray": DASH[r.share], "stroke-linejoin": "round" }), el("circle", { cx: sx(s), cy: sy(a), r: 4, fill: color }));
    ends.push({ y: sy(a) + 4, x: sx(s) + 10, t: `${Math.round(a * 100)}% ${NAMES[r.share]}` });
  }
  ends.sort((p, q) => q.y - p.y); // push colliding labels upwards
  ends.forEach((e, i) => { if (i) e.y = Math.min(e.y, ends[i - 1].y - 16); svg.append(el("text", { x: e.x, y: e.y, class: "end" }, e.t)); });
}
drawChart();
for (const q of ["(prefers-color-scheme:dark)", "(max-width:760px)"]) matchMedia(q).addEventListener("change", drawChart);

// ---------- live training ----------
const SIZES = [64, 128, 128, 60], BATCH = 64, pause = () => new Promise(r => setTimeout(r));
const score = net => { const p = net.predict(testX, testY.length); return { p, acc: p.filter((v, i) => v === testY[i]).length / testY.length }; };
async function train(share) {
  const say = t => $("status").textContent = t, base = new Net(SIZES), teacher = base.copy(), student = new Net(SIZES);
  [...share].forEach((f, l) => { if (f === "1") { student.w[l] = base.w[l].slice(); student.b[l] = base.b[l].slice(); } });
  exam.forEach(q => { q.textContent = "\u00a0"; q.className = "q"; });
  const work = async (steps, fn, tick) => { // run in slices of about 30 ms so the page stays responsive
    let t = performance.now();
    for (let i = 1; i <= steps; i++) { fn(i); if (performance.now() - t > 30 || i === steps) { tick(i); await pause(); t = performance.now(); } }
  };
  const to = new Adam(teacher);
  await work(300, () => teacherStep(teacher, to, trainX, trainY, BATCH), i => say(`Teacher is learning real digits: step ${i} of 300`));
  const tAcc = score(teacher).acc, run = { share, points: [[0, score(student).acc]] }, so = new Adam(student);
  runs = runs.filter(r => r.share !== share); runs.push(run);
  let x, seen = 0;
  await work(STEPS, () => { x = gaussian(new Float32Array(BATCH * 64)); studentStep(student, so, teacher, x, BATCH); }, i => {
    say(`Student is looking at static: step ${i} of ${STEPS}`);
    if (i - seen < 15 && i < STEPS) return;
    seen = i; showStatic(x);
    const { p, acc } = score(student); run.points.push([i, acc]); drawChart();
    exam.forEach((q, k) => { const v = p[picks[k]], ok = v === testY[picks[k]]; q.textContent = `${v} ${ok ? "\u2713" : "\u2717"}`; q.className = "q " + (ok ? "ok" : "bad"); });
  });
  say(`Done. The teacher reads ${Math.round(tAcc * 100)}% of the test digits. The student, which only saw static, reads ${Math.round(run.points.at(-1)[1] * 100)}%.`);
  return { teacher: tAcc, student: run.points.at(-1)[1] };
}
$("form").addEventListener("submit", async e => {
  e.preventDefault();
  const share = new FormData(e.target).get("share"), lock = v => { $("go").disabled = $("clear").disabled = v; document.querySelectorAll("[name=share]").forEach(i => i.disabled = v); };
  lock(true);
  try { await train(share); } finally { lock(false); }
});
$("clear").addEventListener("click", () => { runs = []; drawChart(); });

// ---------- drawing ----------
function unpack(layers) {
  const sizes = [784, 256, 256, 10], net = new Net([1, 1]); net.sizes = sizes; net.w = []; net.b = [];
  layers.forEach((l, k) => [net.w[k], net.b[k]] = l.map(t => Float32Array.from(Int8Array.from(atob(t.d), c => c.charCodeAt(0)), v => v * t.s)));
  return net;
}
const TITLES = { teacher: ["Teacher", "saw real digits", "--gray"], student: ["Student", "only saw static", "--blue"], unrelated: ["Unrelated", "same static, different start", "--orange"] };
const readers = Object.keys(TITLES).map(k => {
  const d = document.createElement("div"), [t, s, color] = TITLES[k];
  d.innerHTML = `<h3 style="margin:0">${t}</h3><div class="sub" style="font-size:14px;line-height:1.35;min-height:38px">${s}<br>test score ${(NETS[k].acc * 100).toFixed(0)}%</div><div class="guess" aria-live="polite"></div><div class="bars">${Array.from({ length: 10 }, (_, i) => `<span>${i}</span><i style="background:var(${color})"></i>`).join("")}</div>`;
  $("nets").append(d);
  return { net: unpack(NETS[k].layers), guess: d.querySelector(".guess"), bars: d.querySelectorAll("i") };
});
const pad = $("pad"), pen = pad.getContext("2d", { willReadFrequently: true });
pen.lineCap = pen.lineJoin = "round"; pen.lineWidth = 22; pen.strokeStyle = "#fff";

// Same preparation as MNIST: fit the drawing in a 20x20 box, then put its centre of mass in the middle of 28x28.
function toMnist(source) {
  const n = source.width, px = source.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, n, n).data;
  let x0 = n, y0 = n, x1 = -1, y1 = -1;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (px[(y * n + x) * 4 + 3] > 20 && px[(y * n + x) * 4] > 20) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1, k = 20 / Math.max(w, h), W = Math.max(1, Math.round(w * k)), H = Math.max(1, Math.round(h * k)), box = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { // area average, so thin strokes do not disappear
    const a = Math.floor(x0 + x / k), b = Math.min(n, Math.max(a + 1, Math.floor(x0 + (x + 1) / k))), c = Math.floor(y0 + y / k), d = Math.min(n, Math.max(c + 1, Math.floor(y0 + (y + 1) / k)));
    let s = 0; for (let v = c; v < d; v++) for (let u = a; u < b; u++) s += px[(v * n + u) * 4] * px[(v * n + u) * 4 + 3] / 65025;
    box[y * W + x] = s / ((b - a) * (d - c));
  }
  let m = 0, mx = 0, my = 0; box.forEach((v, i) => { m += v; mx += v * (i % W); my += v * Math.floor(i / W); });
  const ox = Math.round(14 - mx / m), oy = Math.round(14 - my / m), out = new Float32Array(784);
  box.forEach((v, i) => { const x = i % W + ox, y = Math.floor(i / W) + oy; if (x >= 0 && x < 28 && y >= 0 && y < 28) out[y * 28 + x] = v; });
  return out;
}
function read() {
  const x = toMnist(pad);
  for (const r of readers) {
    if (!x) { r.guess.textContent = ""; r.bars.forEach(b => b.style.width = 0); continue; }
    const a = r.net.forward(x, 1), o = Array.from(a[a.length - 1]), top = Math.max(...o), e = o.map(v => Math.exp(v - top)), s = e.reduce((p, q) => p + q);
    r.guess.textContent = o.indexOf(top); r.bars.forEach((b, i) => b.style.width = 100 * e[i] / s + "%");
  }
}
let last = null;
const at = e => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height]; };
const line = (a, b) => { pen.beginPath(); pen.moveTo(...a); pen.lineTo(...b); pen.stroke(); };
pad.addEventListener("pointerdown", e => { pad.setPointerCapture(e.pointerId); last = at(e); line(last, last); read(); });
pad.addEventListener("pointermove", e => { if (last) { const p = at(e); line(last, p); last = p; read(); } });
for (const t of ["pointerup", "pointercancel"]) pad.addEventListener(t, () => last = null);
$("wipe").addEventListener("click", () => { pen.clearRect(0, 0, pad.width, pad.height); read(); });
