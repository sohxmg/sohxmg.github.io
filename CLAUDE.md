# CLAUDE.md

Personal site for Soham Gawand: a homepage with liquid glass over an animated ASCII shark ocean, and a Markdown blog. Plain static HTML, CSS and JS, with no framework, bundler or package.json. It is meant to be hosted on GitHub Pages.

## Run it

```sh
python3 serve.py            # http://localhost:8000, drafts visible
python3 serve.py --build    # rebuild posts/index.json only, then exit (run before deploying)
```

`serve.py` is only for local preview. GitHub Pages serves the files as they are. Keep the empty `.nojekyll` file: without it Pages runs Jekyll, which turns `posts/*.md` (they have front matter) into HTML and every post 404s. Local scratch files are kept out of the repo by `.gitignore`. After editing CSS or JS, hard-refresh (Cmd+Shift+R), because Chrome caches the stylesheets and will show the old version.

## Map

| Page | Files | Notes |
|---|---|---|
| Homepage | `index.html`, `home.css`, `ocean.js`, `liquid-glass.js`, `vendor/sharks.js` | Liquid glass over the shark ocean. Light theme by default. |
| Blog list | `blog.html`, `blog.js`, `art.js`, `style.css`, `nav.css`, `theme.js` | Posts are plain clickable rows straight on the page (no glass box around the list). `art.js` paints the ink dandelion with `vendor/p5.min.js` and `vendor/p5.brush.js`: stem, head, then the seeds three per frame round the clock, then the petals. Light by default. |
| Post | `post.html`, `post.js`, `theme.js`, `style.css`, `nav.css` | Renders `posts/<slug>.md` with marked, KaTeX and highlight.js. **Always opens dark**, whatever was saved: its `<html>` has `data-theme="dark" data-theme-fixed`, so `theme.js` ignores the saved choice and the toggle there is not saved. |

- The blog and post pages use the homepage's floating liquid-glass bar: markup copied from `index.html`, styles in `nav.css` (its colours are scoped to `.top`, so they never clash with `style.css`), refraction from `liquid-glass.js`.
- In dark mode the blog painting is the same canvas inverted with CSS, like the ocean.

- `home.css` is used only by the homepage, and `style.css` only by the blog and posts. Editing one never affects the other.
- Theme key: every page uses `localStorage["home-theme-v2"]`, so a choice carries across the site. With nothing saved, the homepage and blog list open light. Posts always open dark and never write the key.
- Not part of the site: `example*.js`, `fontlab.html`, `_backup/`, `feynapple.jpg` and the screenshot PNG. No page loads them, so leave them alone unless asked.

## Homepage

**Ocean (`ocean.js`)**
- The ASCII sharks come from `vendor/sharks.js`, a build of [ascii-sharks](https://github.com/stackedlol/ascii-sharks) (MIT). The source is in `vendor/sharks-src/`, and `vendor/sharks-src/build.sh` rebuilds it.
- One local patch: the engine reads `window.SHARKS_MAX_DPR`. It is set in `ocean.js` and also in `vendor/sharks-src/engine.ts`, so a rebuild keeps it. Keep the two in sync.
- Settings are `density: 170, minCell: 7`. The user keeps the sharks at this size; lowering the density makes them visibly bigger.
- The ocean draws at about 30 fps by skipping a fixed number of display refreshes (every 2nd at 60 Hz, every 4th at 120 Hz). Do not use a time-based cap such as 24 fps: it paces unevenly and the sharks stutter.
- The render scale must be a whole number (2× normally, 1× on low-end machines). A fractional scale such as 1.25 makes the glyphs shimmer.
- When the intro scrolls out of view, the sharks glide to a stop and dim, and the loop pauses completely, so the rest of the page uses no CPU. The dim is an `.ocean::after` overlay fading its opacity (`--ocean-dim`). Never transition the canvas `filter`: that forces every glass card to recompute its backdrop each frame and the scroll stutters.
- Light mode is the same canvas inverted with CSS (`--ocean-filter`).

**Liquid glass (`liquid-glass.js` and the `.glass` styles in `home.css`)**
- The technique is adapted from [liquid-glass-react](https://github.com/rdev/liquid-glass-react) (MIT). Each `.glass` element gets its own SVG displacement map, sized to the element and its corner radius, applied with `backdrop-filter: blur() url(#filter) saturate()`. The map bends the backdrop only near the edge; the centre stays undistorted.
- Only Chromium renders it. Safari and Firefox keep the plain frosted blur from `.glass`, and `.lg-on` styles apply only once the script has run.
- Every map is built right after load, one element per idle slice in page order, so cards below the fold are ready before anyone scrolls (building them on arrival made the scroll hitch and the glass pop in). Maps are PNG-encoded with async `toBlob`, decoded before use, shared between same-size elements, half resolution for big cards, and rebuilt only after a resize settles.
- Per-element strength comes from the `--lg-blur` and `--lg-sat` custom properties in `home.css`.
- The nav bar on the blog and post pages carries `data-lg-pause`: while the page scrolls it drops to plain blur and gets its refraction back 200ms after scrolling stops. Refracting a long page of text and KaTeX on every scroll frame caused 100–250ms hitches on posts; with the pause the first pass down a post stays at about 17ms a frame.
- `liquid-glass-js` (dashersw) was tried and rejected. It refracts a one-time html2canvas screenshot, so the sharks freeze, and its shader is far too heavy.

## User preferences (from past feedback)

- **Performance comes first.** Visitors' laptop fans must not spin up. Measure before and after any change to the ocean or the glass. Don't add continuous animation, per-frame work or extra filter passes (for example a chromatic-aberration split).
- **Glass looks like plain clear glass:** low opacity (tint about 16–18%), high transparency, small blur.
  - No white sheen or white inner glow; the user rejected them more than once.
  - The only highlight is the faint 1px rim on `.glass::before`.
- **No hover or pointer effects** on the glass.
- The three intro buttons are 17px at weight 300, matching the intro text above them in the ink colour, with a slightly stronger tint (`--glass-pill`) so they stay readable.
- Credit third-party code in the footer with a link to its repo: ascii-sharks and liquid-glass-react are credited there now.

## Blog posts

- Posts are Markdown files in `posts/` that start with front matter (`title`, `date`, `summary`, and optional `draft: true`). See `posts/README.md`.
- `posts/index.json` is generated from that front matter, so never edit it by hand. `serve.py` regenerates it whenever the blog page asks for it; run `python3 serve.py --build` before deploying.
- Drafts show only on localhost.
- Math: `$…$` / `\(…\)` inline and `$$…$$` / `\[…\]` display; write a literal dollar as `\$`. Footnotes (`[^id]`) become numbered margin notes.

## Conventions

- Plain ES2019+ JavaScript in IIFEs or small scripts, with no build step for site code. Comments explain why, not what.
- Respect `prefers-reduced-motion` (the CSS kills animations and the ocean draws a still frame) and `prefers-reduced-transparency` (no liquid glass).
- Keep keyboard focus visible (`:focus-visible`) and check both themes after any visual change.
- Fonts: the homepage uses Manrope and Geist Mono; the blog uses Inter. All come from Google Fonts.
