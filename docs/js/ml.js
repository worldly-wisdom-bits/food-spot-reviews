/* Tiny, dependency-free text-ML toolkit used by lab.html (and testable in node).
   Everything maps to the course vocabulary: bag of words, TF-IDF, cosine vs Euclidean, K-means(++), agglomerative
   linkage (single / complete / average / Ward), elbow, silhouette, logistic regression, cross-validation. */
(function (root) {
  const STOP = new Set(('a about above after again all also am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers him his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our ours out over own same she should so some such than that the their theirs them then there these they this those through to too under until up us very was we were what when where which while who whom why will with would you your yours').split(' '));

  function rng(seed) { let a = seed >>> 0; return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function shuffle(arr, r) { for (let i = arr.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [arr[i], arr[j]] = [arr[j], arr[i]]; } return arr; }

  /* ---------- representation ---------- */
  function maskNames(text, names) {
    let t = String(text).toLowerCase();
    (names || []).forEach(n => String(n).toLowerCase().split(/\W+/).forEach(w => { if (w.length > 3) t = t.replace(new RegExp('\\b' + w.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '\\b', 'g'), ' '); }));
    return t;
  }
  function tokenize(text, o) {
    o = o || {};
    let toks = (String(text).toLowerCase().match(/[a-z0-9']+/g) || []).map(w => w.replace(/'s$/, '').replace(/^'+|'+$/g, '')).filter(w => w.length > 1);
    if (o.stop) toks = toks.filter(w => !STOP.has(w));
    if ((o.ngram || 1) >= 2) { const bi = []; for (let i = 0; i + 1 < toks.length; i++) bi.push(toks[i] + ' ' + toks[i + 1]); toks = toks.concat(bi); }
    return toks;
  }
  /* docs: array of token arrays. returns sparse rows + vocab. weighting: 'binary' | 'count' | 'tfidf'. l2: row-normalise (cosine geometry) */
  function vectorize(docs, o) {
    const N = docs.length, df = new Map();
    docs.forEach(d => new Set(d).forEach(t => df.set(t, (df.get(t) || 0) + 1)));
    const terms = [...df.entries()].filter(([t, c]) => c >= (o.minDf || 1) && c <= (o.maxDfFrac || 1) * N).map(e => e[0]).sort();
    const vocab = new Map(terms.map((t, i) => [t, i]));
    const idf = terms.map(t => Math.log((1 + N) / (1 + df.get(t))) + 1);
    function row(d) {
      const tf = new Map(); d.forEach(t => { const i = vocab.get(t); if (i !== undefined) tf.set(i, (tf.get(i) || 0) + 1); });
      const idx = [...tf.keys()].sort((a, b) => a - b), val = new Float64Array(idx.length);
      idx.forEach((j, k) => {
        let v = tf.get(j);
        if (o.weighting === 'binary') v = 1; else if (o.weighting === 'tfidf') v = (1 + Math.log(v)) * idf[j];
        val[k] = v;
      });
      if (o.l2) { let s = 0; for (const v of val) s += v * v; s = Math.sqrt(s) || 1; for (let k = 0; k < val.length; k++) val[k] /= s; }
      return { idx: Int32Array.from(idx), val };
    }
    return { terms, vocab, idf, rows: docs.map(row), transform: d => row(d), F: terms.length };
  }
  function toDense(rows, F) { const X = new Float64Array(rows.length * F); rows.forEach((r, i) => r.idx.forEach((j, k) => X[i * F + j] = r.val[k])); return X; }

  /* ---------- linear algebra: symmetric eigen (cyclic Jacobi) ---------- */
  function jacobi(A, n, maxSweeps) {
    const a = Float64Array.from(A), v = new Float64Array(n * n); for (let i = 0; i < n; i++) v[i * n + i] = 1;
    for (let sw = 0; sw < (maxSweeps || 40); sw++) {
      let off = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p * n + q] * a[p * n + q];
      if (off < 1e-20) break;
      for (let p = 0; p < n - 1; p++) for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q]; if (Math.abs(apq) < 1e-14) continue;
        const th = (a[q * n + q] - a[p * n + p]) / (2 * apq), t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const x = a[k * n + p], y = a[k * n + q]; a[k * n + p] = c * x - s * y; a[k * n + q] = s * x + c * y; }
        for (let k = 0; k < n; k++) { const x = a[p * n + k], y = a[q * n + k]; a[p * n + k] = c * x - s * y; a[q * n + k] = s * x + c * y; }
        for (let k = 0; k < n; k++) { const x = v[k * n + p], y = v[k * n + q]; v[k * n + p] = c * x - s * y; v[k * n + q] = s * x + c * y; }
      }
    }
    const ord = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j * n + j] - a[i * n + i]);
    return { vals: ord.map(i => a[i * n + i]), vec: i => ord.map(o => v[i * n + o]) /* row i of eigenvectors, sorted */, v, ord, n };
  }
  /* LSA embedding of docs: top-d left singular vectors scaled by singular values (uncentered SVD via the n x n Gram matrix) */
  function lsa(rows, F, d, normalizeRows) {
    const n = rows.length, G = new Float64Array(n * n);
    // sparse gram via inverted index
    const inv = new Map(); rows.forEach((r, i) => r.idx.forEach((j, k) => { let l = inv.get(j); if (!l) inv.set(j, l = []); l.push([i, r.val[k]]); }));
    inv.forEach(l => { for (let a = 0; a < l.length; a++) for (let b = a; b < l.length; b++) { const x = l[a][1] * l[b][1]; G[l[a][0] * n + l[b][0]] += x; if (a !== b) G[l[b][0] * n + l[a][0]] += x; } });
    const e = jacobi(G, n), dd = Math.min(d, n), Z = new Float64Array(n * dd);
    for (let i = 0; i < n; i++) for (let c = 0; c < dd; c++) Z[i * dd + c] = e.v[i * n + e.ord[c]] * Math.sqrt(Math.max(e.vals[c], 0));
    if (normalizeRows) for (let i = 0; i < n; i++) { let s = 0; for (let c = 0; c < dd; c++) s += Z[i * dd + c] ** 2; s = Math.sqrt(s) || 1; for (let c = 0; c < dd; c++) Z[i * dd + c] /= s; }
    return { Z, n, d: dd, eig: e.vals };
  }
  /* 2-D PCA view of an embedding */
  function pca2(Z, n, d) {
    const mu = new Float64Array(d); for (let i = 0; i < n; i++) for (let c = 0; c < d; c++) mu[c] += Z[i * d + c] / n;
    const C = new Float64Array(d * d); for (let i = 0; i < n; i++) for (let a = 0; a < d; a++) for (let b = 0; b < d; b++) C[a * d + b] += (Z[i * d + a] - mu[a]) * (Z[i * d + b] - mu[b]) / n;
    const e = jacobi(C, d), P = new Float64Array(n * 2);
    for (let i = 0; i < n; i++) for (let k = 0; k < 2; k++) { let s = 0; for (let c = 0; c < d; c++) s += (Z[i * d + c] - mu[c]) * e.v[c * d + e.ord[k]]; P[i * 2 + k] = s; }
    const tot = e.vals.reduce((a, b) => a + Math.max(b, 0), 0) || 1;
    const ev = [0, 1].map(k => Array.from({ length: d }, (_, c) => e.v[c * d + e.ord[k]]));
    return { P, explained: [e.vals[0] / tot, e.vals[1] / tot], project: z => ev.map(vv => { let s = 0; for (let c = 0; c < d; c++) s += (z[c] - mu[c]) * vv[c]; return s; }) };
  }

  /* ---------- K-means (with k-means++ or random init; steppable) ---------- */
  class KMeans {
    constructor(Z, n, d, k, o) { this.Z = Z; this.n = n; this.d = d; this.k = k; this.o = o || {}; this.r = rng(this.o.seed || 1); this.labels = new Int32Array(n).fill(-1); this.iter = 0; this.phase = 'init'; this.init(); }
    dist2(i, c) { let s = 0; const { Z, d } = this; for (let j = 0; j < d; j++) { const x = Z[i * d + j] - this.C[c * d + j]; s += x * x; } return s; }
    init() {
      const { Z, n, d, k } = this; this.C = new Float64Array(k * d);
      const pick = i => { for (let j = 0; j < d; j++) this.C[this._c * d + j] = Z[i * d + j]; };
      if (this.o.init === 'random') { const idx = shuffle(Array.from({ length: n }, (_, i) => i), this.r).slice(0, k); idx.forEach((i, c) => { this._c = c; pick(i); }); }
      else {
        this._c = 0; pick(Math.floor(this.r() * n));
        const D = new Float64Array(n).fill(Infinity);
        for (let c = 1; c < k; c++) {
          let tot = 0; for (let i = 0; i < n; i++) { D[i] = Math.min(D[i], this.dist2(i, c - 1)); tot += D[i]; }
          let u = this.r() * tot, ch = n - 1; for (let i = 0; i < n; i++) { u -= D[i]; if (u <= 0) { ch = i; break; } }
          this._c = c; pick(ch);
        }
      }
      this.phase = 'assign'; this.iter = 0; this.moved = n;
    }
    assign() { let moved = 0; for (let i = 0; i < this.n; i++) { let b = 0, bd = Infinity; for (let c = 0; c < this.k; c++) { const x = this.dist2(i, c); if (x < bd) { bd = x; b = c; } } if (this.labels[i] !== b) moved++; this.labels[i] = b; } this.moved = moved; this.phase = 'update'; }
    update() {
      const { n, d, k, Z } = this, cnt = new Int32Array(k), S = new Float64Array(k * d);
      for (let i = 0; i < n; i++) { const c = this.labels[i]; cnt[c]++; for (let j = 0; j < d; j++) S[c * d + j] += Z[i * d + j]; }
      for (let c = 0; c < k; c++) if (cnt[c]) for (let j = 0; j < d; j++) this.C[c * d + j] = S[c * d + j] / cnt[c]; else { const i = Math.floor(this.r() * n); for (let j = 0; j < d; j++) this.C[c * d + j] = Z[i * d + j]; }
      this.iter++; this.phase = 'assign';
    }
    step() { this.phase === 'assign' || this.phase === 'init' ? this.assign() : this.update(); }
    wcss() { let s = 0; for (let i = 0; i < this.n; i++) if (this.labels[i] >= 0) s += this.dist2(i, this.labels[i]); return s; }
    run(maxIter) { for (let t = 0; t < (maxIter || 100); t++) { this.assign(); if (this.moved === 0 && t > 0) break; this.update(); } this.assign(); return this; }
  }
  function kmeansBest(Z, n, d, k, o, nInit) { let best = null; for (let t = 0; t < (nInit || 1); t++) { const km = new KMeans(Z, n, d, k, Object.assign({}, o, { seed: (o.seed || 1) * 977 + t * 131 })).run(); if (!best || km.wcss() < best.wcss()) best = km; } return best; }

  /* ---------- agglomerative clustering (scipy-style merge list) ---------- */
  function agglo(Z, n, d, linkage) {
    const D = new Float64Array(n * n);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) { let s = 0; for (let c = 0; c < d; c++) { const x = Z[i * d + c] - Z[j * d + c]; s += x * x; } D[i * n + j] = D[j * n + i] = linkage === 'ward' ? s : Math.sqrt(s); }
    const id = Array.from({ length: n }, (_, i) => i), size = new Array(n).fill(1), active = new Array(n).fill(true), merges = [];
    for (let step = 0; step < n - 1; step++) {
      let bi = -1, bj = -1, bd = Infinity;
      for (let i = 0; i < n; i++) if (active[i]) for (let j = i + 1; j < n; j++) if (active[j] && D[i * n + j] < bd) { bd = D[i * n + j]; bi = i; bj = j; }
      const ni = size[bi], nj = size[bj];
      merges.push({ a: id[bi], b: id[bj], h: linkage === 'ward' ? Math.sqrt(bd) : bd, size: ni + nj });
      for (let k = 0; k < n; k++) if (active[k] && k !== bi && k !== bj) {
        const dik = D[bi * n + k], djk = D[bj * n + k], nk = size[k]; let v;
        if (linkage === 'single') v = Math.min(dik, djk); else if (linkage === 'complete') v = Math.max(dik, djk);
        else if (linkage === 'average') v = (ni * dik + nj * djk) / (ni + nj);
        else v = ((ni + nk) * dik + (nj + nk) * djk - nk * bd) / (ni + nj + nk);
        D[bi * n + k] = D[k * n + bi] = v;
      }
      active[bj] = false; size[bi] = ni + nj; id[bi] = n + step;
    }
    return merges;
  }
  function cutTree(merges, n, k) {
    const parent = Array.from({ length: 2 * n }, (_, i) => i), find = x => { while (parent[x] !== x) x = parent[x] = parent[parent[x]]; return x; };
    for (let s = 0; s < n - k; s++) { parent[find(merges[s].a)] = n + s; parent[find(merges[s].b)] = n + s; }
    const roots = new Map(), labels = new Int32Array(n);
    for (let i = 0; i < n; i++) { const r = find(i); if (!roots.has(r)) roots.set(r, roots.size); labels[i] = roots.get(r); }
    return labels;
  }

  /* ---------- cluster quality & agreement ---------- */
  function wcssOf(Z, n, d, labels, k) {
    const C = new Float64Array(k * d), cnt = new Int32Array(k);
    for (let i = 0; i < n; i++) { cnt[labels[i]]++; for (let j = 0; j < d; j++) C[labels[i] * d + j] += Z[i * d + j]; }
    let s = 0; for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) { const x = Z[i * d + j] - C[labels[i] * d + j] / cnt[labels[i]]; s += x * x; } return s;
  }
  function silhouette(Z, n, d, labels, k) {
    if (k < 2) return 0; const sz = new Int32Array(k); for (let i = 0; i < n; i++) sz[labels[i]]++;
    let tot = 0, m = 0;
    for (let i = 0; i < n; i++) {
      const sum = new Float64Array(k);
      for (let j = 0; j < n; j++) if (j !== i) { let s = 0; for (let c = 0; c < d; c++) { const x = Z[i * d + c] - Z[j * d + c]; s += x * x; } sum[labels[j]] += Math.sqrt(s); }
      const own = labels[i]; if (sz[own] < 2) continue;
      const a = sum[own] / (sz[own] - 1); let b = Infinity; for (let c = 0; c < k; c++) if (c !== own && sz[c]) b = Math.min(b, sum[c] / sz[c]);
      tot += (b - a) / Math.max(a, b); m++;
    }
    return m ? tot / m : 0;
  }
  function contingency(a, b) { const A = [...new Set(a)], B = [...new Set(b)], ai = new Map(A.map((x, i) => [x, i])), bi = new Map(B.map((x, i) => [x, i])); const T = A.map(() => new Array(B.length).fill(0)); a.forEach((x, i) => T[ai.get(x)][bi.get(b[i])]++); return { A, B, T }; }
  function nmi(a, b) {
    const { T } = contingency(a, b), n = a.length, ra = T.map(r => r.reduce((x, y) => x + y, 0)), cb = T[0].map((_, j) => T.reduce((s, r) => s + r[j], 0));
    let mi = 0; T.forEach((r, i) => r.forEach((v, j) => { if (v) mi += v / n * Math.log(v * n / (ra[i] * cb[j])); }));
    const H = x => -x.reduce((s, v) => s + (v ? v / n * Math.log(v / n) : 0), 0), ha = H(ra), hb = H(cb);
    return ha && hb ? mi / ((ha + hb) / 2) : 0;
  }
  function nmiChance(a, b, reps, seed) { const r = rng(seed || 7), v = []; for (let t = 0; t < (reps || 100); t++) v.push(nmi(shuffle(a.slice(), r), b)); v.sort((x, y) => x - y); return { mean: v.reduce((x, y) => x + y, 0) / v.length, p95: v[Math.floor(.95 * v.length)] }; }

  /* ---------- logistic regression on sparse rows (one-vs-rest) ---------- */
  function trainLR(rows, y, F, o) {
    const n = rows.length, w = new Float64Array(F), m = new Float64Array(F), v = new Float64Array(F); let b = 0, mb = 0, vb = 0;
    const lam = 1 / ((o.C || 1) * n), pos = y.reduce((s, t) => s + t, 0), neg = n - pos;
    const wp = o.balanced && pos ? n / (2 * pos) : 1, wn = o.balanced && neg ? n / (2 * neg) : 1, lr = 0.08, b1 = .9, b2 = .999;
    for (let t = 1; t <= (o.iters || 250); t++) {
      const g = new Float64Array(F); let gb = 0;
      for (let i = 0; i < n; i++) { const r = rows[i]; let z = b; for (let k = 0; k < r.idx.length; k++) z += w[r.idx[k]] * r.val[k]; const p = 1 / (1 + Math.exp(-z)), sw = y[i] ? wp : wn, e = (p - y[i]) * sw / n; for (let k = 0; k < r.idx.length; k++) g[r.idx[k]] += e * r.val[k]; gb += e; }
      for (let j = 0; j < F; j++) { const gj = g[j] + lam * w[j]; m[j] = b1 * m[j] + (1 - b1) * gj; v[j] = b2 * v[j] + (1 - b2) * gj * gj; w[j] -= lr * (m[j] / (1 - b1 ** t)) / (Math.sqrt(v[j] / (1 - b2 ** t)) + 1e-8); }
      mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb * gb; b -= lr * (mb / (1 - b1 ** t)) / (Math.sqrt(vb / (1 - b2 ** t)) + 1e-8);
    }
    return { w, b, predict: r => { let z = b; for (let k = 0; k < r.idx.length; k++) z += w[r.idx[k]] * r.val[k]; return 1 / (1 + Math.exp(-z)); } };
  }
  function kfold(n, k, seed) { const idx = shuffle(Array.from({ length: n }, (_, i) => i), rng(seed || 1)), f = new Int32Array(n); idx.forEach((i, t) => f[i] = t % k); return f; }
  function prf(y, p, thr) { let tp = 0, fp = 0, fn = 0, tn = 0; y.forEach((t, i) => { const q = p[i] >= thr ? 1 : 0; if (t && q) tp++; else if (!t && q) fp++; else if (t && !q) fn++; else tn++; }); const pr = tp + fp ? tp / (tp + fp) : 0, rc = tp + fn ? tp / (tp + fn) : 0; return { tp, fp, fn, tn, precision: pr, recall: rc, f1: pr + rc ? 2 * pr * rc / (pr + rc) : 0, accuracy: (tp + tn) / y.length }; }
  function avgPrecision(y, p) { const o = y.map((t, i) => [p[i], t]).sort((a, b) => b[0] - a[0]), P = y.reduce((s, t) => s + t, 0); let tp = 0, ap = 0; o.forEach(([_, t], i) => { if (t) { tp++; ap += tp / (i + 1); } }); return P ? ap / P : 0; }

  const api = { STOP, rng, shuffle, maskNames, tokenize, vectorize, toDense, jacobi, lsa, pca2, KMeans, kmeansBest, agglo, cutTree, wcssOf, silhouette, nmi, nmiChance, contingency, trainLR, kfold, prf, avgPrecision };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.ML = api;
})(typeof self !== 'undefined' ? self : this);
