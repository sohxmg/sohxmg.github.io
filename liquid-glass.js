// Liquid glass for every .glass element on the homepage.
// Technique adapted from liquid-glass-react (MIT, github.com/rdev/liquid-glass-react)
// and shuding/liquid-glass: an SVG displacement map, generated to each element's exact
// size and corner radius, bends the backdrop along the rim like a lens. The centre stays
// undistorted so text reads. One displacement pass and small blurs keep it cheap to paint.
//
// SVG filters inside backdrop-filter only render in Chromium. Elsewhere the plain
// frosted blur from home.css stays in place.

(function () {
  const brands = navigator.userAgentData?.brands?.map((b) => b.brand) || [];
  const chromium = brands.some((b) => /Chromium|Google Chrome|Microsoft Edge/.test(b));
  const reduced = matchMedia("(prefers-reduced-transparency: reduce)").matches;
  if (!chromium || reduced) return;

  const SVG = "http://www.w3.org/2000/svg";
  const defs = document.createElementNS(SVG, "svg");
  defs.setAttribute("aria-hidden", "true");
  defs.style.cssText = "position:absolute;width:0;height:0;overflow:hidden";
  document.body.prepend(defs);

  // Displacement map: neutral grey (128,128) inside, and within the bezel a vector that
  // points inward along the rim normal, strongest at the very edge (convex lens profile).
  // Large cards get a half-resolution map; the filter stretches it and the map is smooth,
  // so it looks the same at a quarter of the work.
  function makeMap(W, H, R, BEZEL, k) {
    const w = Math.max(1, Math.round(W * k)), h = Math.max(1, Math.round(H * k));
    const r = R * k, bezel = BEZEL * k;
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d");
    const img = ctx.createImageData(w, h);
    const d = img.data;
    const hx = w / 2 - r, hy = h / 2 - r;
    for (let y = 0; y < h; y++) {
      const py = y + 0.5 - h / 2;
      const qy = Math.abs(py) - hy;
      for (let x = 0; x < w; x++) {
        const px = x + 0.5 - w / 2;
        const qx = Math.abs(px) - hx;
        let dist, nx, ny;
        if (qx > 0 && qy > 0) {
          const len = Math.hypot(qx, qy);
          dist = r - len;
          nx = (qx / len) * Math.sign(px);
          ny = (qy / len) * Math.sign(py);
        } else if (qx > qy) {
          dist = r - qx; nx = Math.sign(px); ny = 0;
        } else {
          dist = r - qy; nx = 0; ny = Math.sign(py);
        }
        let m = 0;
        if (dist >= 0 && dist < bezel) {
          const t = 1 - dist / bezel;           // 1 at the edge, 0 at the inner bezel line
          m = 1 - Math.sqrt(1 - t * t);         // circular lens: flat inside, steep at the rim
        }
        const i = (y * w + x) * 4;
        d[i] = 128 - nx * m * 127;
        d[i + 1] = 128 - ny * m * 127;
        d[i + 2] = 128;
        d[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    return c;
  }

  // PNG-encode off the main thread (toBlob is async) and decode before use, so a new
  // filter never paints before its map is ready. Identical sizes share one map.
  const maps = new Map();
  function getMap(W, H, R, BEZEL, k) {
    const key = [W, H, R, BEZEL, k].join(",");
    if (!maps.has(key)) {
      maps.set(key, new Promise((res) => makeMap(W, H, R, BEZEL, k).toBlob((b) => {
        const url = URL.createObjectURL(b);
        const img = new Image();
        img.src = url;
        img.decode().catch(() => {}).then(() => res(url));
      })));
    }
    return maps.get(key);
  }

  let n = 0;
  async function build(el, state) {
    const rect = el.getBoundingClientRect();
    const w = Math.round(rect.width), h = Math.round(rect.height);
    if (!w || !h || (w === state.w && h === state.h)) return;
    state.w = w; state.h = h;

    const cs = getComputedStyle(el);
    const r = Math.min(parseFloat(cs.borderTopLeftRadius) || 0, w / 2, h / 2);
    const small = h < 80;
    // small controls refract across most of their height; big cards only at the rim
    const bezel = Math.min(small ? h / 2 : Math.max(r * 1.8, 34), w / 2, h / 2);
    const scale = Math.round(bezel * (small ? 1.45 : 2.1));
    const blur = cs.getPropertyValue("--lg-blur").trim() || "4px";
    const sat = cs.getPropertyValue("--lg-sat").trim() || "140%";

    const id = state.id || (state.id = `lg-${++n}`);
    const map = await getMap(w, h, r, bezel, small ? 1 : 0.5);
    if (w !== state.w || h !== state.h) return; // resized again while encoding
    let f = document.getElementById(id);
    if (!f) {
      f = document.createElementNS(SVG, "filter");
      f.id = id;
      defs.appendChild(f);
    }
    f.setAttribute("x", "0"); f.setAttribute("y", "0");
    f.setAttribute("width", w); f.setAttribute("height", h);
    f.setAttribute("filterUnits", "userSpaceOnUse");
    f.setAttribute("primitiveUnits", "userSpaceOnUse");
    f.setAttribute("color-interpolation-filters", "sRGB");
    f.innerHTML = `
      <feImage href="${map}" x="0" y="0" width="${w}" height="${h}" preserveAspectRatio="none" result="map"/>
      <feDisplacementMap in="SourceGraphic" in2="map" scale="${scale}" xChannelSelector="R" yChannelSelector="G"/>`;

    const bf = (parseFloat(blur) > 0 ? `blur(${blur}) ` : "") + `url(#${id}) saturate(${sat})`;
    state.bf = bf;
    state.plain = parseFloat(blur) > 0 ? `blur(${blur}) saturate(${sat})` : `saturate(${sat})`;
    if (!scrolling || !el.hasAttribute("data-lg-pause")) setFilter(el, bf);
  }

  function setFilter(el, bf) {
    el.style.backdropFilter = bf;
    el.style.webkitBackdropFilter = bf;
  }

  // Over a long page of text and equations the displacement map has to re-bend a new
  // backdrop on every scroll frame, which made the post pages hitch (frames of 100ms+).
  // Bars marked data-lg-pause drop to plain frosted blur while the page moves and get
  // their refraction back once it settles. The swap happens twice per scroll, not per frame.
  let scrolling = false, settleTimer = 0;
  addEventListener("scroll", () => {
    if (!scrolling) {
      scrolling = true;
      states.forEach((st, el) => { if (st.plain && el.hasAttribute("data-lg-pause")) setFilter(el, st.plain); });
    }
    clearTimeout(settleTimer);
    settleTimer = setTimeout(() => {
      scrolling = false;
      states.forEach((st, el) => { if (st.bf && el.hasAttribute("data-lg-pause")) setFilter(el, st.bf); });
    }, 200);
  }, { passive: true });

  // Every map is built soon after load, one element per idle slice in page order, so the
  // cards further down are ready before anyone scrolls to them (building on arrival
  // caused a visible hitch). Resizes rebuild once they settle.
  const idle = window.requestIdleCallback || ((cb) => setTimeout(cb, 16));
  const states = new Map();
  const todo = [];
  let running = false, resizeTimer = 0;
  const pump = () => {
    const el = todo.shift();
    if (!el) { running = false; return; }
    build(el, states.get(el)).finally(() => idle(pump, { timeout: 300 }));
  };
  const queue = (el) => {
    if (!todo.includes(el)) todo.push(el);
    if (!running) { running = true; idle(pump, { timeout: 300 }); }
  };
  const resized = new Set();
  const ro = new ResizeObserver((entries) => {
    entries.forEach((e) => resized.add(e.target));
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { resized.forEach(queue); resized.clear(); }, 150);
  });

  document.querySelectorAll(".glass").forEach((el) => {
    states.set(el, {});
    queue(el);
    ro.observe(el);
  });
  document.documentElement.classList.add("lg-on");
})();
