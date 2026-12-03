// Homepage: the ASCII shark ocean behind everything, plus the dark/light toggle.
// Light is the default; a reader's choice is remembered in localStorage("home-theme-v2").
// The tiny inline script in index.html's <head> sets data-theme before paint.

(function () {
  const root = document.documentElement;
  const KEY = "home-theme-v2";

  function applyTheme(theme) {
    if (theme === "light") root.dataset.theme = "light";
    else delete root.dataset.theme;
    const button = document.querySelector(".theme-toggle");
    if (button) {
      const light = theme === "light";
      button.setAttribute("aria-pressed", String(light));
      button.setAttribute("aria-label", light ? "Switch to dark mode" : "Switch to light mode");
      button.title = light ? "Dark mode" : "Light mode";
    }
  }

  document.querySelector(".theme-toggle")?.addEventListener("click", () => {
    const next = root.dataset.theme === "light" ? "dark" : "light";
    try { localStorage.setItem(KEY, next); } catch {}
    applyTheme(next);
  });
  applyTheme(root.dataset.theme === "light" ? "light" : "dark");

  // ---- ocean ---------------------------------------------------------------
  // Render resolution: whole numbers only, because a fractional scale puts glyphs on
  // half-pixels and they shimmer as they move. Low-end machines get 1x.
  const lowEnd = (navigator.hardwareConcurrency || 8) <= 4 || (navigator.deviceMemory || 8) <= 4;
  window.SHARKS_MAX_DPR = lowEnd ? 1 : 2;

  const wrap = document.querySelector(".ocean");
  const canvas = wrap?.querySelector("canvas");
  if (!canvas || !window.Sharks) return;

  // Warm tan and gold hides with one cool blue-grey great hammerhead.
  const engine = new Sharks.OceanEngine(
    canvas,
    [
      { kind: "nurse", size: 1 },
      { kind: "zebra", size: 0.86 },
      { kind: "greathammer", size: 0.82 },
      { kind: "tiger", size: 0.76 },
    ],
    { density: 170, minCell: 7 },
  );

  // Draw the ocean at ~30 fps instead of every display refresh (up to 120 Hz on ProMotion).
  // Frames are skipped in a fixed pattern, every Nth refresh, so motion stays evenly paced:
  // 60 Hz draws every 2nd frame, 120 Hz every 4th. The engine steps on real elapsed time.
  const drawFrame = engine.frame;
  let every = 2, tick = 0, lastT = 0, samples = [];
  engine.frame = (t) => {
    if (samples.length < 20) {                 // learn the display's refresh interval
      if (lastT) samples.push(t - lastT);
      lastT = t;
      if (samples.length === 20) {
        const ms = samples.sort((a, b) => a - b)[10];
        every = Math.max(1, Math.round(33.3 / ms));
      }
    }
    if (tick++ % every) { engine.raf = requestAnimationFrame(engine.frame); return; }
    drawFrame(t);
  };

  // Once the hero scrolls away, the sharks glide to a stop and dim, and the loop is
  // paused so reading the rest of the page uses no CPU. Scrolling back up resumes them.
  const EASE_MS = 1400;
  const easeOut = (t) => 1 - Math.pow(1 - t, 3);
  let raf = 0;
  function easeTo(target) {
    cancelAnimationFrame(raf);
    if (target > 0) engine.setPaused(false);
    const from = engine.timeScale;
    const t0 = performance.now();
    const tick = (now) => {
      const t = Math.min(1, (now - t0) / EASE_MS);
      engine.timeScale = from + (target - from) * easeOut(t);
      if (t < 1) raf = requestAnimationFrame(tick);
      else if (target === 0) engine.setPaused(true);
    };
    raf = requestAnimationFrame(tick);
  }

  const hero = document.querySelector(".hero");
  if (hero) {
    let calm = false;
    new IntersectionObserver(([entry]) => {
      const next = entry.intersectionRatio < 0.35;
      if (next === calm) return;
      calm = next;
      wrap.classList.toggle("is-calm", calm);
      easeTo(calm ? 0 : 1);
    }, { threshold: [0, 0.35] }).observe(hero);
  }
})();
