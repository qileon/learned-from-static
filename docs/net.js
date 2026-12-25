// A tiny neural network library: enough to train the 8x8 networks in the browser.
"use strict";
const CLASSES = 10;

function gaussian(out) {
  for (let i = 0; i < out.length; i += 2) {
    const r = Math.sqrt(-2 * Math.log(1 - Math.random())), a = 2 * Math.PI * Math.random();
    out[i] = r * Math.cos(a);
    if (i + 1 < out.length) out[i + 1] = r * Math.sin(a);
  }
  return out;
}

class Net {
  constructor(sizes) {
    this.sizes = sizes;
    this.w = []; this.b = [];
    for (let l = 0; l + 1 < sizes.length; l++) {
      const k = 1 / Math.sqrt(sizes[l]), u = n => Float32Array.from({ length: n }, () => (Math.random() * 2 - 1) * k);
      this.w.push(u(sizes[l] * sizes[l + 1])); this.b.push(u(sizes[l + 1]));
    }
  }
  copy() {
    const n = Object.create(Net.prototype);
    n.sizes = this.sizes; n.w = this.w.map(a => a.slice()); n.b = this.b.map(a => a.slice());
    return n;
  }
  // x: batch*inputs. Returns the activations of every layer; the last one is linear, the others use ReLU.
  forward(x, batch) {
    const acts = [x];
    for (let l = 0; l < this.w.length; l++) {
      const I = this.sizes[l], O = this.sizes[l + 1], w = this.w[l], b = this.b[l], p = acts[l], last = l === this.w.length - 1;
      const o = new Float32Array(batch * O);
      for (let n = 0; n < batch; n++) {
        const row = o.subarray(n * O, n * O + O);
        row.set(b);
        for (let i = 0; i < I; i++) {
          const v = p[n * I + i];
          if (v === 0) continue;
          for (let j = 0, k = i * O; j < O; j++, k++) row[j] += v * w[k];
        }
        if (!last) for (let j = 0; j < O; j++) if (row[j] < 0) row[j] = 0;
      }
      acts.push(o);
    }
    return acts;
  }
  // grad: derivative of the loss with respect to the last layer's outputs.
  backward(acts, grad, batch) {
    const gw = this.w.map(a => new Float32Array(a.length)), gb = this.b.map(a => new Float32Array(a.length));
    let d = grad;
    for (let l = this.w.length - 1; l >= 0; l--) {
      const I = this.sizes[l], O = this.sizes[l + 1], w = this.w[l], p = acts[l], GW = gw[l], GB = gb[l];
      const e = l ? new Float32Array(batch * I) : null;
      for (let n = 0; n < batch; n++) {
        const row = d.subarray(n * O, n * O + O);
        for (let j = 0; j < O; j++) GB[j] += row[j];
        for (let i = 0; i < I; i++) {
          const v = p[n * I + i];
          if (v === 0) continue; // inactive unit: no gradient into it or through it
          let s = 0;
          for (let j = 0, k = i * O; j < O; j++, k++) { GW[k] += v * row[j]; s += w[k] * row[j]; }
          if (e) e[n * I + i] = s;
        }
      }
      d = e;
    }
    return [...gw, ...gb];
  }
  predict(x, batch) {
    const acts = this.forward(x, batch), o = acts[acts.length - 1], O = this.sizes[this.sizes.length - 1], out = [];
    for (let n = 0; n < batch; n++) {
      let best = 0;
      for (let c = 1; c < CLASSES; c++) if (o[n * O + c] > o[n * O + best]) best = c;
      out.push(best);
    }
    return out;
  }
}

class Adam {
  constructor(net, lr = 1e-3) {
    this.p = [...net.w, ...net.b]; this.lr = lr; this.t = 0;
    this.m = this.p.map(a => new Float32Array(a.length)); this.v = this.p.map(a => new Float32Array(a.length));
  }
  step(g) {
    this.t++;
    const c1 = 1 - 0.9 ** this.t, c2 = 1 - 0.999 ** this.t, lr = this.lr;
    for (let k = 0; k < this.p.length; k++) {
      const p = this.p[k], m = this.m[k], v = this.v[k], q = g[k];
      for (let i = 0; i < p.length; i++) {
        m[i] = 0.9 * m[i] + 0.1 * q[i];
        v[i] = 0.999 * v[i] + 0.001 * q[i] * q[i];
        p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8);
      }
    }
  }
}

// One supervised step on digits. The loss only mentions the ten digit scores.
function teacherStep(net, opt, X, Y, batch) {
  const I = net.sizes[0], O = net.sizes[net.sizes.length - 1], x = new Float32Array(batch * I), y = [];
  for (let n = 0; n < batch; n++) {
    const k = Math.floor(Math.random() * Y.length);
    x.set(X.subarray(k * I, k * I + I), n * I); y.push(Y[k]);
  }
  const acts = net.forward(x, batch), o = acts[acts.length - 1], g = new Float32Array(batch * O);
  for (let n = 0; n < batch; n++) {
    let top = -Infinity, sum = 0;
    for (let c = 0; c < CLASSES; c++) top = Math.max(top, o[n * O + c]);
    for (let c = 0; c < CLASSES; c++) sum += Math.exp(o[n * O + c] - top);
    for (let c = 0; c < CLASSES; c++) g[n * O + c] = (Math.exp(o[n * O + c] - top) / sum - (c === y[n] ? 1 : 0)) / batch;
  }
  opt.step(net.backward(acts, g, batch));
}

// One student step. x is random static; the loss only mentions the auxiliary outputs.
function studentStep(net, opt, teacher, x, batch) {
  const O = net.sizes[net.sizes.length - 1], A = O - CLASSES;
  const ta = teacher.forward(x, batch), t = ta[ta.length - 1], acts = net.forward(x, batch), o = acts[acts.length - 1];
  const g = new Float32Array(batch * O);
  for (let n = 0; n < batch; n++) for (let c = CLASSES; c < O; c++) g[n * O + c] = 2 * (o[n * O + c] - t[n * O + c]) / (batch * A);
  opt.step(net.backward(acts, g, batch));
}

if (typeof module !== "undefined") module.exports = { Net, Adam, teacherStep, studentStep, gaussian, CLASSES };
