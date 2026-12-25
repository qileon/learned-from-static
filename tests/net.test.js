// node tests/net.test.js : gradient check, then a full teacher and student run with the same code the page uses.
const fs = require("fs"), path = require("path"), assert = require("assert");
const { Net, Adam, teacherStep, studentStep, gaussian } = require("../docs/net.js");

{ // numerical gradient of 0.5*sum(output^2)
  const net = new Net([6, 7, 5, 4]), x = gaussian(new Float32Array(18));
  const loss = () => { const a = net.forward(x, 3); return a[3].reduce((s, v) => s + v * v / 2, 0); };
  const acts = net.forward(x, 3), g = net.backward(acts, acts[3], 3), p = [...net.w, ...net.b];
  let worst = 0;
  p.forEach((a, k) => { for (let i = 0; i < a.length; i += 3) {
    const keep = a[i], h = 1e-2; a[i] = keep + h; const up = loss(); a[i] = keep - h; const down = loss(); a[i] = keep;
    worst = Math.max(worst, Math.abs((up - down) / (2 * h) - g[k][i]));
  } });
  assert(worst < 0.02, "gradient error " + worst);
  console.log("gradients ok, worst error", worst.toFixed(5));
}
const DIGITS = new Function(fs.readFileSync(path.join(__dirname, "../docs/digits.js"), "utf8") + "return DIGITS")();
const X = Float32Array.from(DIGITS.x, c => (c.charCodeAt(0) - 97) / 16), Y = Array.from(DIGITS.y, Number), cut = 1257;
const xe = X.subarray(cut * 64), ye = Y.slice(cut), acc = n => n.predict(xe, ye.length).filter((p, i) => p === ye[i]).length / ye.length;
const sizes = [64, 128, 128, 60], sums = [0, 0, 0], runs = 2, t0 = Date.now();
for (let r = 0; r < runs; r++) {
  const base = new Net(sizes), teacher = base.copy(), to = new Adam(teacher), same = base.copy(), so = new Adam(same), other = new Net(sizes), oo = new Adam(other);
  for (let i = 0; i < 300; i++) teacherStep(teacher, to, X.subarray(0, cut * 64), Y.slice(0, cut), 64);
  for (let i = 0; i < 600; i++) { const x = gaussian(new Float32Array(64 * 64)); studentStep(same, so, teacher, x, 64); studentStep(other, oo, teacher, x, 64); }
  [teacher, same, other].forEach((n, i) => sums[i] += acc(n) / runs);
}
console.log("teacher %s, student %s, unrelated %s, %d ms per run", ...sums.map(v => v.toFixed(3)), Math.round((Date.now() - t0) / runs));
assert(sums[0] > 0.9 && sums[1] > 0.6 && sums[2] < 0.25);
