// Blue & white watercolor violas with black pen line-work, painted with p5.brush.
//
// One canvas covers the hero. The flowers live in a fixed 1000 x 1000 design frame that is
// scaled to the viewport height and anchored to the right edge. Every mark is queued and
// painted a few per frame, so the picture blooms in as it loads.

const DESIGN = 1000;
const ART_WIDTH = 0.64; // share of the viewport the flowers may occupy, from the right
const SEED = 11;
const PAPER = "#ffffff";

const C = {
  ink: "#111a40",      // whiskers and veins
  black: "#1c1c24",    // pen line-work, a soft black
  night: "#14215f",
  indigo: "#121d64",
  ultra: "#1f3aa8",
  cobalt: "#3a5fcc",
  cerulean: "#7d9ee0",
  wash: "#c4d5f3",
  leaf: "#a9cc8c",
  leafDeep: "#6a9a52",
  stem: "#93b27f",
  eye: "#e3a83a",
};

// The one closed bud is lilac: a single quiet note against all the blue.
const VIOLETS = { cobalt: "#6a5fcf", ultra: "#4a3aa8", indigo: "#2a1d6e" };
// The painting is always made at this one size and only scaled to fit the window. The brush
// lays pigment differently at every canvas size, so repainting would change the colors.
const PAINT_W = 1555;
const PAINT_H = 947;
const frameK = 0.947, frameX = 608, frameY = 0;

// Every mark draws from one random sequence, so adding or removing a mark would recolor all
// that follow. The original top and bottom petals are therefore still "painted" while ghosting
// is on, in marks that leave nothing behind, and their replacements are added at the very end.
const GHOST_PEN = "ghost-pen";
let ghosting = false;
let deferred = [];

let host;
// Each part of the picture paints in its own lane, one lane per frame, so they all grow at
// once. A lane keeps its own place in the random sequence: these are the places each part
// reached when the picture was painted in order, so its colors don't change. They're only
// valid for this exact PAINT_W, PAINT_H and sequence of marks.
const RNG_BUTTERFLY = [-1838642309, -1251963141, true, -0.7045007395499738];
const RNG_DANDELION = [1931841931, 608078460, true, 0.3067832886486811];
const RNG_REPLACED_PETALS = [-307414104, 608078460, false, -0.404063172866819];
const FRAME_BUDGET = 46; // ms of painting per frame

let lanes = [], lane = null, laneTurn = 0;
// A step marker in a lane ends that frame's painting, so everything queued between two
// markers appears together, one group per frame: the blog's seeds pop in one at a time.
const STEP = Symbol("step");
const step = () => lane.push(STEP);
let headStart = 0; // marks the first lane paints alone; the brush builds a shared cache from them

function startLane(rng) {
  lane = [];
  lanes.push({ marks: lane, rng });
}

function setup() {
  host = document.getElementById("art");
  createCanvas(PAINT_W, PAINT_H, WEBGL).parent(host);
  // always paint at 2x: on 1x screens the browser then downsamples, so the fine pen work
  // stays as light as it looks on a retina display instead of snapping to heavy 1px lines
  pixelDensity(2);
  angleMode(DEGREES);
  // a copy of "pen" that leaves no mark; see `ghosting` below
  brush.add(GHOST_PEN, { weight: 0.3, scatter: 0.15, sharpness: 0.9, grain: 0.7, opacity: 0.01, spacing: 0.1, pressure: { curve: [0.15, 0.2], min_max: [1.2, 1] } });
  brush.scaleBrushes(3);
  fit();
  // the intro's line breaks shift once the web fonts arrive
  document.fonts?.ready.then(fit);
  start();
}

function hostSize() {
  const r = host.getBoundingClientRect();
  return { w: Math.max(1, Math.round(r.width)), h: Math.max(1, Math.round(r.height)) };
}

function start() {
  randomSeed(SEED);
  noiseSeed(SEED);
  background(PAPER);
  brush.listFields(); // runs the brush's one-time setup now, while the sequence is at its start
  lanes = [];
  startLane(brush.rngState());
  compose();
  window.__artDone = false;
  host.classList.add("ready");
  loop();
}

// Where the design frame lands in a canvas of the given size.
function layout(w, h) {
  if (w < h) {
    // portrait: the painting spills across the top, slightly cropped by the right edge
    const at = (k) => ({ k, x: w - DESIGN * k * 0.97, y: h * 0.02 });
    const full = at(Math.min((w * 1.25) / DESIGN, (h * 0.62) / DESIGN));
    if (!clashes(full)) return full;
    // on narrow screens it shrinks up into the corner until it clears the intro's text
    let lo = 0.12, hi = full.k;
    for (let i = 0; i < 12; i++) {
      const mid = (lo + hi) / 2;
      if (clashes(at(mid))) hi = mid; else lo = mid;
    }
    return at(lo);
  }
  // sits on the bottom edge, so the stems always run off the page
  const k = Math.min((w * ART_WIDTH) / DESIGN, h / DESIGN);
  return { k, x: w - DESIGN * k, y: h - DESIGN * k };
}

// What the blog painting covers, in design units: the drifting seeds and the head, then
// the stem down to the bottom of the canvas. The homepage scene has no intro to avoid.
const BLOG_BOXES = [[100, 100, 770, 510], [585, 330, 680, DESIGN]];
const GAP = 18; // px of clear paper kept between the painting and the text

// Line boxes of the intro's text, in page coordinates at the top of the page (the canvas is
// fixed, so that is where the two meet). Measured per line, so short lines leave room.
function introLines() {
  const lines = [];
  for (const el of document.querySelectorAll(".intro > *")) {
    const range = document.createRange();
    range.selectNodeContents(el);
    for (const r of range.getClientRects()) {
      if (r.width && r.height) lines.push({ l: r.left, r: r.right, t: r.top + scrollY, b: r.bottom + scrollY });
    }
  }
  return lines;
}

function clashes({ k, x, y }) {
  if (host.dataset.scene !== "blog") return false;
  const lines = introLines();
  return BLOG_BOXES.some(([x0, y0, x1, y1]) => {
    const box = { l: x + x0 * k - GAP, r: x + x1 * k + GAP, t: y + y0 * k - GAP, b: y + y1 * k + GAP };
    return lines.some((t) => t.l < box.r && t.r > box.l && t.t < box.b && t.b > box.t);
  });
}

function draw() {
  translate(-width / 2, -height / 2);
  lanes = lanes.filter((l) => l.marks.length);
  if (lanes.length) {
    laneTurn = (laneTurn + 1) % lanes.length;
    const current = headStart > 0 ? lanes[0] : lanes[laneTurn];
    brush.setRngState(current.rng);
    const t0 = performance.now();
    let painted = false;
    while (current.marks.length && performance.now() - t0 < FRAME_BUDGET) {
      const mark = current.marks.shift();
      if (mark === STEP) {
        if (painted) break;
        continue;
      }
      mark();
      painted = true;
      if (headStart > 0) headStart--;
    }
    current.rng = brush.rngState();
  }
  if (!lanes.some((l) => l.marks.length)) {
    noLoop();
    window.__artDone = true;
  }
}

// Scales the finished painting evenly to the window, so it can never stretch out of shape.
function fit() {
  const { w, h } = hostSize();
  const next = layout(w, h);
  const scale = next.k / frameK;
  host.querySelector("canvas").style.transform =
    `translate(${next.x - frameX * scale}px, ${next.y - frameY * scale}px) scale(${scale})`;
}

function windowResized() {
  fit();
}

const later = (fn) => lane.push(fn);

// Design frame -> canvas pixels. Points are mapped by hand rather than with p5's
// translate/scale, because p5.brush culls shapes by their untransformed coordinates.
const toScreen = ([x, y, ...rest]) => [frameX + x * frameK, frameY + y * frameK, ...rest];
const place = (pts, screen) => (screen ? pts : pts.map(toScreen));
const size = (v, screen) => (screen ? v : v * frameK);

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

// Local frame: u along `ang`, v across it.
function frame(cx, cy, ang) {
  const ca = cos(ang), sa = sin(ang);
  return (u, v) => [cx + u * ca - v * sa, cy + u * sa + v * ca];
}

// Foreshorten points around a centre: squash by `k` along direction `ang` (a 3/4 view).
function turn(pts, cx, cy, ang, k) {
  if (k === 1) return pts;
  const ca = cos(ang), sa = sin(ang);
  return pts.map(([x, y]) => {
    const dx = x - cx, dy = y - cy;
    const u = (dx * ca + dy * sa) * k, v = -dx * sa + dy * ca;
    return [cx + u * ca - v * sa, cy + u * sa + v * ca];
  });
}

// Petal outline from a handful of control points; the brush's curvature rounds it off.
function petalCtrl(P, L, W, jit = 0.06) {
  const prof = [[0, 0], [0.22, 0.32], [0.5, 0.86], [0.78, 1.0], [0.95, 0.62]];
  const j = () => 1 + random(-jit, jit);
  const pts = prof.map(([u, w]) => P(u * L * j(), w * W * j()));
  pts.push(P(1.02 * L * j(), 0));
  for (let i = prof.length - 1; i > 0; i--) pts.push(P(prof[i][0] * L * j(), -prof[i][1] * W * j()));
  return pts;
}

function blobPts(P, u, v, ru, rv, n = 10) {
  const s = random(100);
  const pts = [];
  for (let i = 0; i < n; i++) {
    const a = (360 / n) * i;
    const r = 0.85 + 0.3 * noise(s + cos(a), s + sin(a));
    pts.push(P(u + cos(a) * ru * r, v + sin(a) * rv * r));
  }
  return pts;
}

// Shrink a shape toward an anchor so pigment pools along the far edge.
function toward(pts, [ax, ay], k) {
  return pts.map(([x, y]) => [ax + (x - ax) * k, ay + (y - ay) * k]);
}

// Cubic Bezier through four control points.
function bez([a, b, c, d], t) {
  const m = 1 - t;
  return [
    m * m * m * a[0] + 3 * m * m * t * b[0] + 3 * m * t * t * c[0] + t * t * t * d[0],
    m * m * m * a[1] + 3 * m * m * t * b[1] + 3 * m * t * t * c[1] + t * t * t * d[1],
  ];
}

// ---------------------------------------------------------------------------
// Marks
// ---------------------------------------------------------------------------

function wash(pts, col, alpha, bleed = 0.14, tex = 0.55, border = 0.8, curv = 0.5, screen = false) {
  pts = place(pts, screen);
  if (ghosting) { col = PAPER; alpha = 0.01; } // paper on paper: no trace of the old petal
  later(() => {
    brush.noStroke();
    brush.noHatch();
    brush.fill(col, alpha);
    brush.fillBleed(bleed, "out");
    brush.fillTexture(tex, border, false);
    brush.beginShape(curv);
    for (const p of pts) brush.vertex(p[0], p[1]);
    brush.endShape(true);
    brush.noFill();
  });
}

function inkStroke(pts, col, w, kind = "pen", curv = 0.6, screen = false) {
  pts = place(pts, screen);
  w = size(w, screen);
  if (ghosting) kind = GHOST_PEN;
  later(() => {
    brush.noFill();
    brush.set(kind, col, w);
    brush.spline(pts, curv);
    brush.noStroke();
  });
}

// A loose graphite contour: part of a closed outline, drawn a few times with a nervous hand.
// `keep(i)` limits the ink to the visible stretches of the outline (by source vertex); the
// randomness consumed is identical either way, so hiding edges never reshuffles the drawing.
function pencilContour(pts, o = {}) {
  const passes = o.passes ?? 2;
  const cover = o.cover ?? [0.55, 0.85];
  const jit = o.jitter ?? 2;
  const n = pts.length;
  for (let p = 0; p < passes; p++) {
    const startI = Math.floor(random(n));
    const len = Math.max(3, Math.round(n * random(cover[0], cover[1])));
    const runs = [[]];
    for (let i = 0; i <= len; i++) {
      const idx = (startI + i) % n;
      const [x, y] = pts[idx];
      const q = [x + random(-jit, jit), y + random(-jit, jit)];
      if (!o.keep || o.keep(idx)) runs[runs.length - 1].push(q);
      else if (runs[runs.length - 1].length) runs.push([]);
    }
    const w = size(o.w ?? 0.55, o.screen);
    const kind = ghosting ? GHOST_PEN : o.kind ?? "HB";
    for (const run of runs) {
      if (run.length < 2) continue;
      const placed = place(run, o.screen);
      later(() => {
        brush.noFill();
        brush.set(kind, o.col ?? C.ink, w);
        brush.beginShape(o.curv ?? 0.5);
        for (const [x, y] of placed) brush.vertex(x, y);
        brush.endShape(false);
        brush.noStroke();
      });
    }
  }
}

// Black pen line-work in the spirit of a quick ink sketch: four restless passes round the
// outline, and optionally a hatched cage over part of the shape.
function penCage(pts, o = {}) {
  pencilContour(pts, { kind: "pen", col: C.black, passes: 4, cover: [0.9, 1.05], jitter: o.jit, w: o.w ?? 0.7, curv: o.curv ?? 0.15, keep: o.keep });
  if (o.dist) {
    const zone = o.zone || pts;
    pencilHatch([zone], o.dist * 0.8, o.ang, { kind: "pen", col: C.black, w: o.hw ?? 0.4, rand: 0.35 });
    pencilHatch([zone], o.dist * 1.1, o.ang + 70, { kind: "pen", col: C.black, w: (o.hw ?? 0.4) * 0.88, rand: 0.4 });
  }
}

// Graphite hatching across one or more closed polygons (even-odd, so holes stay open).
function pencilHatch(polys, dist, ang, o = {}) {
  polys = polys.map((p) => place(p, o.screen));
  dist = size(dist, o.screen);
  const w = size(o.w ?? 0.4, o.screen);
  const kind = ghosting ? GHOST_PEN : o.kind ?? "HB";
  later(() => {
    brush.noStroke();
    brush.noFill();
    brush.hatchStyle(kind, o.col ?? C.ink, w);
    brush.hatch(dist, ang, { rand: o.rand ?? 0.15, continuous: false, gradient: o.gradient ?? false });
    brush.hatchArray(polys.map((p) => new brush.Polygon(p)));
    brush.noHatch();
  });
}

// ---------------------------------------------------------------------------
// Motifs
// ---------------------------------------------------------------------------

// One petal: a barely-there wash defines its shape, the body goes on in two thin passes
// (leaving the throat as bare paper), and deeper glazes melt into the tip.
function glazePetal(pts, P, L, W, o = {}) {
  const depth = o.depth ?? 1;
  const open = o.open ?? 0.98;
  const tip = P(L, 0);
  const K = o.violet ? VIOLETS : C;
  wash(pts, K.cobalt, 30 * depth, 0.05, 0.4, 0.2);
  for (let r = 0; r < 2; r++) wash(toward(pts, tip, open), K.cobalt, 160 * depth, 0.1, 0.55, 0.85);
  wash(toward(pts, tip, open * 0.62), K.ultra, (o.dark ? 225 : 200) * depth, 0.3, 0.6, 0.1);
  if (o.dark) wash(toward(pts, tip, open * 0.34), K.indigo, 180 * depth, 0.3, 0.6, 0.1);
}

function whiskers(cx, cy, ang, L, count, spread, w, xf) {
  for (let i = 0; i < count; i++) {
    const t = count === 1 ? 0 : i / (count - 1) - 0.5;
    const P = frame(cx, cy, ang + t * spread * 2 + random(-3, 3));
    const len = L * (0.44 - Math.abs(t) * 0.36) * random(0.8, 1.1);
    const pts = xf([P(L * 0.06, 0), P(L * 0.06 + len * 0.5, random(-2, 2)), P(L * 0.06 + len, random(-3, 3))]);
    inkStroke([[...pts[0], 1.2], [...pts[1], 0.8], [...pts[2], 0.1]], C.ink, w);
  }
}

const VIOLA = [
  // angle, length, width, role
  [-118, 1.0, 0.58, "upper"],
  [-62, 1.0, 0.58, "upper"],
  [194, 0.86, 0.47, "side"],
  [-14, 0.86, 0.47, "side"],
  [90, 0.92, 0.64, "lower"],
];

// A viola face. `s` scales it, `rot` tilts it, `k` < 1 turns it to a 3/4 view along `kAng`.
function viola(cx, cy, s, rot, o = {}) {
  const k = o.k ?? 1;
  const xf = (pts) => turn(pts, cx, cy, o.kAng ?? 0, k);
  const petals = VIOLA.map(([a, l, w, role]) => {
    const ang = a + rot + random(-4, 4);
    const L = 120 * s * l * random(0.96, 1.04);
    const W = 120 * s * w * random(0.96, 1.04);
    const P0 = frame(cx, cy, ang);
    const P = (u, v) => xf([P0(u, v)])[0];
    return { pts: petalCtrl(P, L, W), P, ang, L, W, role };
  });

  for (const p of petals) {
    const open = p.role === "upper" ? 0.98 : p.role === "side" ? 0.82 : 0.74;
    ghosting = p.role !== "side";
    glazePetal(p.pts, p.P, p.L, p.W, { open, dark: p.role === "upper", depth: o.depth });
    ghosting = false;
  }

  // black pen over the dried paint: restless angular outlines and a hatched cage in each
  // petal's dark tip (deeper on the back petals). Only visible edges get ink: the back
  // petals show just their outer arc, and no petal is traced down into the throat.
  // (Petal outline vertices: 0 is the base, 5 the tip, 1-4 and 6-9 run up each side.)
  const backArc = (i) => i >= 2 && i <= 8;
  const frontEdge = (i) => i !== 0;
  for (const p of petals) {
    const shade = p.role === "upper" && o.hatch !== false;
    ghosting = p.role !== "side";
    penCage(p.pts, {
      jit: 1.6 * s * 1.2,
      curv: 0.5, // the same curvature the paint is laid with, so ink and paint agree
      w: 0.55,
      hw: 0.34,
      keep: p.role === "upper" ? backArc : frontEdge,
      dist: 4.2 * s,
      zone: toward(p.pts, p.P(p.L, 0), shade ? 0.5 : 0.3),
      ang: p.ang + 65,
    });
    ghosting = false;
  }

  for (const p of petals) {
    if (p.role === "upper") continue;
    const lower = p.role === "lower";
    ghosting = lower;
    whiskers(cx, cy, p.ang, p.L, lower ? 9 : 5, lower ? 28 : 20, 0.75 * Math.sqrt(s), xf);
    ghosting = false;
  }

  deferred.push(() => {
    cleanPetal(cx, cy, s, rot - 90, 120 * s, 62 * s, xf, o.depth);
    lowerPair(cx, cy, s, petals.find((p) => p.role === "lower"), xf, o.depth);
  });
  wash(xf(blobPts(frame(cx, cy + 2 * s, rot), 0, 0, 10 * s, 9 * s)), PAPER, 255, 0.04, 0.2, 0.1);
  wash(xf(blobPts(frame(cx, cy + 3 * s, rot), 0, 0, 6 * s, 5 * s)), C.eye, 225, 0.08, 0.3, 0.4);
}

// One petal painted like the others, with ink only round its outer arc so nothing tangles in
// the throat. Narrow enough to sit between its neighbours without crossing them.
function cleanPetal(cx, cy, s, ang, L, W, xf, depth) {
  const P0 = frame(cx, cy, ang);
  const P = (u, v) => xf([P0(u, v)])[0];
  const pts = petalCtrl(P, L, W);
  glazePetal(pts, P, L, W, { open: 0.88, depth });
  penCage(pts, { jit: 1.6 * s * 1.2, curv: 0.5, w: 0.55, keep: (i) => i >= 2 && i <= 8 });
}

// Two petals side by side, in place of the single lower one.
function lowerPair(cx, cy, s, lower, xf, depth) {
  for (const side of [-1, 1]) cleanPetal(cx, cy, s, lower.ang + side * 33, lower.L, lower.W * 0.66, xf, depth);
  whiskers(cx, cy, lower.ang, lower.L, 9, 28, 0.75 * Math.sqrt(s), xf);
}

// A closed bud: a twisted lilac teardrop held by fine sepals.
function bud(cx, cy, ang, L, W) {
  const P = frame(cx, cy, ang);
  const pts = petalCtrl(P, L, W, 0.04);
  wash(pts, VIOLETS.cobalt, 30, 0.05, 0.4, 0.2);
  wash(pts, VIOLETS.cobalt, 160, 0.1, 0.5, 0.85);
  wash(toward(pts, P(L, 0), 0.6), VIOLETS.indigo, 170, 0.3, 0.6, 0.1);
  for (const side of [-1, 1]) {
    const sp = [P(0, 0), P(L * 0.22, side * W * 0.55), P(L * 0.42, side * W * 0.35), P(L * 0.2, side * W * 0.1)];
    wash(sp, C.leafDeep, 150, 0.08, 0.5, 0.7, 0.6);
  }
  pencilContour(pts, { jitter: 1.4, w: 0.5, cover: [0.6, 0.9] });
}

// A stem is one clean, wet stroke, thickening toward the ground.
function stem(pts, w0, w1) {
  const path = [];
  for (let i = 0; i <= 6; i++) {
    const t = i / 6;
    path.push([...bez(pts, t), lerp(w0, w1, t)]);
  }
  inkStroke(path, C.stem, 0.7, "marker", 0.8);
}

// Slender leaf: one wash deepening toward the stalk, caged in black pen hatching.
function leaf(cx, cy, ang, L, W, depth = 1) {
  const P = frame(cx, cy, ang);
  const prof = [[0.1, 0.45], [0.3, 0.9], [0.55, 1.0], [0.8, 0.6]];
  const side = (sgn) => prof.map(([u, w]) => P(u * L, sgn * w * W * random(0.94, 1.06)));
  const pts = [P(0, 0), ...side(1), P(L, 0), ...side(-1).reverse()];
  wash(pts, C.leaf, 30 * depth, 0.04, 0.4, 0.25);
  wash(pts, C.leaf, 165 * depth, 0.06, 0.55, 0.85);
  wash(toward(pts, P(0, 0), 0.55), C.leafDeep, 150 * depth, 0.25, 0.6, 0.1);
  penCage(pts, { jit: 1.5 * 2.6, dist: 4.5, ang: ang + 35 });
  inkStroke([[...P(0.02 * L, 0), 1], [...P(0.5 * L, W * 0.05), 0.7], [...P(0.9 * L, 0), 0.1]], C.black, 0.35);
}

// A single fallen petal, drifting.
function fallenPetal(cx, cy, ang, L, W, depth = 1, veins = 0) {
  const P = frame(cx, cy, ang);
  const pts = petalCtrl(P, L, W, 0.08);
  glazePetal(pts, P, L, W, { open: 0.8, depth });
  pencilContour(pts, { jitter: 1.2, w: 0.45, passes: 1, cover: [0.5, 0.7] });
  for (let i = 0; i < veins; i++) {
    const t = veins === 1 ? 0 : i / (veins - 1) - 0.5;
    const Q = frame(cx, cy, ang + t * 36);
    inkStroke([[...Q(L * 0.02, 0), 1], [...Q(L * 0.25, 0), 0.6], [...Q(L * (0.42 - Math.abs(t) * 0.3), 0), 0.1]], C.ink, 0.5);
  }
}

// A small blue butterfly seen from above, wings open and overlapping, with fine pen
// line-work: a restless outline, veins fanning from the body, hatching in the dark roots.
function butterfly(cx, cy, ang, s) {
  const P = frame(cx, cy, ang);
  const fore = [[3, 1], [12, 16], [17, 38], [8, 46], [-6, 42], [-14, 30], [-8, 10], [-3, 2]];
  const hind = [[-1, 3], [0, 18], [-8, 32], [-22, 34], [-34, 22], [-30, 8], [-14, 2]];
  const root = P(0, 0);
  const wings = [];
  for (const [sgn, k, d] of [[-1, 0.82, 0.6], [1, 1, 1]]) {
    for (const shape of [hind, fore]) {
      const pts = shape.map(([u, v]) => P(u * s * k, sgn * v * s * k));
      wash(pts, C.cobalt, 30 * d, 0.04, 0.4, 0.25, 0.75);
      wash(toward(pts, root, 0.95), C.cobalt, 170 * d, 0.06, 0.5, 0.85, 0.75);
      wash(toward(pts, root, 0.62), C.ultra, 200 * d, 0.22, 0.6, 0.12, 0.75);
      wash(toward(pts, root, 0.3), C.indigo, 160 * d, 0.2, 0.6, 0.1, 0.75);
      wings.push({ pts, near: sgn > 0 });
    }
  }
  for (const { pts, near } of wings) {
    const q = near ? 1 : 0.75;
    pencilContour(pts, { kind: "pen", col: C.black, passes: near ? 3 : 2, cover: near ? [0.9, 1.05] : [0.7, 0.9], jitter: 0.9, w: 0.32 * q, curv: 0.75 });
    // veins: from the wing root out toward each outer vertex, stopping short of the margin
    const base = toward(pts, root, 0.12)[0];
    for (let i = 1; i < pts.length - 1; i++) {
      const tip = toward([pts[i]], root, 0.86 + random(-0.04, 0.04))[0];
      const mid = [lerp(base[0], tip[0], 0.5) + random(-1.5, 1.5), lerp(base[1], tip[1], 0.5) + random(-1.5, 1.5)];
      inkStroke([[...base, 0.9], [...mid, 0.7], [...tip, 0.2]], C.black, 0.24 * q, "pen", 0.6);
    }
    pencilHatch([toward(pts, root, 0.36)], 2.4, ang + 50, { kind: "pen", col: C.black, w: 0.22 * q, rand: 0.4 });
    if (near) pencilHatch([toward(pts, root, 0.22)], 2.8, ang - 25, { kind: "pen", col: C.black, w: 0.2, rand: 0.45 });
  }
  inkStroke([[...P(-22 * s, 0), 0.5], [...P(-12 * s, 0), 0.9], [...P(-2 * s, 0), 1.1], [...P(6 * s, 0), 0.9]], C.ink, 0.7 * s);
  // ringed abdomen
  for (let i = 0; i < 5; i++) {
    const u = -19 * s + i * 3.4 * s;
    inkStroke([[...P(u, -1.6 * s), 0.6], [...P(u + 0.6 * s, 0), 0.8], [...P(u, 1.6 * s), 0.6]], C.black, 0.22, "pen", 0.5);
  }
  for (const sgn of [-1, 1]) {
    inkStroke([[...P(5 * s, sgn * 1 * s), 0.7], [...P(17 * s, sgn * 6 * s), 0.5], [...P(26 * s, sgn * 13 * s), 0.4]], C.ink, 0.28 * s);
    wash(blobPts(frame(...P(26.5 * s, sgn * 13.5 * s), ang), 0, 0, 1.4, 1.1, 6), C.black, 220, 0.02, 0.3, 0.6);
  }
}

// A dandelion clock in black ink: a seed head of fine radiating stalks, each tipped with a
// small fan of pappus hairs, a few seeds already loose and drifting.
function seed(x, y, ang, len) {
  const P = frame(x, y, ang);
  inkStroke([[...P(0, 0), 1], [...P(len * 0.6, random(-1, 1)), 0.9], [...P(len, 0), 0.75]], C.black, 0.42, "rotring", 0.4);
  for (let k = 0; k < 9; k++) {
    const a = -60 + (120 / 8) * k + random(-5, 5);
    const Q = frame(...P(len, 0), ang + a);
    const l = random(10, 15);
    inkStroke([[...Q(0, 0), 0.9], [...Q(l * 0.6, random(-0.6, 0.6)), 0.6], [...Q(l, 0), 0.25]], C.black, 0.34, "rotring", 0.5);
  }
  wash(blobPts(P, -1.8, 0, 2.6, 1.3, 6), C.black, 220, 0.02, 0.3, 0.6);
}

// `oneByOne` (the writing page) paints the stem, then the head, then each seed in its own
// frame, sweeping round the clock. Without it the order, and so the randomness, is the
// original one the homepage painting was made with.
function dandelion(cx, cy, r, stemTo, oneByOne = false) {
  const mid = [lerp(cx, stemTo[0], 0.5) + 16, lerp(cy, stemTo[1], 0.5)];
  for (let i = 0; i < 2; i++) {
    inkStroke([[cx + random(-1, 1), cy, 0.9], [mid[0] + random(-2, 2), mid[1], 1], [...stemTo, 1.2]], C.black, i ? 0.95 : 0.5, i ? "pen" : "rotring", 0.7);
  }
  if (oneByOne) {
    step();
    dandelionHead(cx, cy);
    step();
  }
  const n = 64;
  let placed = 0;
  for (let i = 0; i < n; i++) {
    const a = (360 / n) * i - 90 + random(-3, 3);
    // a gap on the windward side where seeds have already blown away
    const w = ((a % 360) + 360) % 360;
    if (w > 195 && w < 255 && random() < 0.75) continue;
    seed(cx + cos(a) * 10, cy + sin(a) * 10, a, r * random(0.86, 1.04));
    // a few seeds a frame: the brush has a fixed cost per frame, so one seed per frame
    // spent most of its time on that; three still read as a sweep, at a third the time
    if (oneByOne && ++placed % 3 === 0) step();
  }
  if (!oneByOne) dandelionHead(cx, cy);
}

function dandelionHead(cx, cy) {
  const head = blobPts(frame(cx, cy, 0), 0, 0, 11, 11, 10);
  pencilHatch([head], 1.6, 40, { kind: "pen", col: C.black, w: 0.55 });
  pencilHatch([head], 1.9, 115, { kind: "pen", col: C.black, w: 0.5 });
  pencilContour(head, { kind: "pen", col: C.black, passes: 3, jitter: 1.2, w: 0.85, cover: [0.9, 1.05] });
}

// ---------------------------------------------------------------------------
// Composition
// ---------------------------------------------------------------------------

function compose() {
  if (host.dataset.scene === "blog") return composeBlog();
  // stems and leaves sit underneath, gathering off the lower right edge
  const main = [[652, 548], [690, 680], [800, 860], [1040, 1040]];
  const third = [[506, 742], [580, 850], [740, 950], [1000, 1060]];
  stem(main, 1.0, 1.6);
  stem([[842, 726], [870, 800], [930, 900], [1030, 1000]], 0.9, 1.4);
  stem(third, 0.9, 1.5);
  stem([[400, 300], [470, 440], [600, 600], bez(main, 0.42)], 0.7, 1.0);

  leaf(...bez(main, 0.62), -150, 170, 30);
  leaf(910, 820, -62, 150, 26, 0.85);
  leaf(...bez(third, 0.5), 200, 130, 24, 0.8);

  headStart = lane.length; // the stems and leaves

  bud(400, 300, -128, 74, 21);

  viola(870, 610, 1.1, 22, { k: 0.78, kAng: 30, depth: 0.95 });
  viola(470, 650, 0.85, -24, { k: 0.82, kAng: -20, depth: 0.9, hatch: false });
  viola(640, 370, 1.45, -8);

  // petals drifting down and away
  fallenPetal(320, 560, 160, 62, 34, 0.85, 3);
  fallenPetal(168, 905, 35, 50, 27, 0.7, 2);
  fallenPetal(462, 968, 200, 40, 22, 0.6, 0);

  startLane(RNG_BUTTERFLY);
  butterfly(240, 165, -35, 2.9);

  startLane(RNG_DANDELION);
  // drawn last so its randomness never reshuffles the painting above:
  // a dandelion clock in ink, its loose seeds lifting toward the words
  dandelion(340, 815, 94, [384, 1050]);
  seed(200, 676, -150, 62);
  seed(172, 590, -128, 56);
  seed(226, 505, -160, 52);

  // the lower petals finish off the flowers' lane
  lane = lanes[0].marks;
  lane.push(() => brush.setRngState(RNG_REPLACED_PETALS));
  for (const paint of deferred) paint();
  deferred = [];
}

// The writing page: one ink dandelion letting its seeds go, a petal or two blown in.
// It paints quickly and one piece at a time: stem, head, each seed round the clock, then
// the loose seeds drifting off, and only then the slower watercolor petals.
function composeBlog() {
  dandelion(600, 340, 150, [660, 1060], true);
  for (const [x, y, a, l] of [[370, 190, -150, 72], [290, 350, -128, 66], [190, 120, -160, 60], [120, 270, -140, 54]]) {
    seed(x, y, a, l);
    step();
  }
  // high enough to stay in view: the list of posts covers the bottom of the painting
  fallenPetal(810, 540, 30, 62, 34, 0.9, 3);
  step();
  fallenPetal(430, 530, 200, 44, 25, 0.7, 0);
}
