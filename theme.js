// Light / dark theme for the blog and post pages. Loaded in <head> so the page never flashes
// the wrong colors. Each page's default is the data-theme on its <html> (blog: light,
// post: dark); a reader's choice is remembered in the same localStorage key the homepage
// uses, so it carries across the site and overrides those defaults. A page marked
// data-theme-fixed (posts) always opens in its own theme: it ignores the saved choice, and
// its toggle only lasts for that visit, so it never changes the other pages.

(function () {
  const root = document.documentElement;
  // Helvetica only on Apple devices; everywhere else style.css falls back to Inter.
  // iPads report themselves as Macs, so the platform check covers them too.
  if (/Mac|iPhone|iPad|iPod/.test(navigator.platform || navigator.userAgent)) root.dataset.apple = "";
  const KEY = "home-theme-v2";

  function saved() {
    try { return localStorage.getItem(KEY); } catch { return null; }
  }

  function apply(theme) {
    root.dataset.theme = theme;
    // code highlighting has a stylesheet per theme
    const light = document.getElementById("hl-light");
    const dark = document.getElementById("hl-dark");
    if (light && dark) {
      light.disabled = theme === "dark";
      dark.disabled = theme !== "dark";
    }
    const button = document.querySelector(".theme-toggle");
    if (button) {
      const isLight = theme === "light";
      button.setAttribute("aria-pressed", String(isLight));
      button.setAttribute("aria-label", isLight ? "Switch to dark mode" : "Switch to light mode");
      button.title = isLight ? "Dark mode" : "Light mode";
    }
  }

  const fixed = root.hasAttribute("data-theme-fixed");
  const pref = fixed ? null : saved();
  const fallback = root.dataset.theme === "dark" ? "dark" : "light";
  apply(pref === "dark" || pref === "light" ? pref : fallback);

  document.addEventListener("DOMContentLoaded", () => {
    apply(root.dataset.theme);
    document.querySelector(".theme-toggle")?.addEventListener("click", () => {
      const next = root.dataset.theme === "dark" ? "light" : "dark";
      if (!fixed) { try { localStorage.setItem(KEY, next); } catch {} }
      apply(next);
    });
  });
})();
