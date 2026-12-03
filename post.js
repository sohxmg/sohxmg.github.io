// Renders posts/<slug>.md into post.html?p=<slug>: front matter, Markdown, KaTeX math.

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

function formatDate(iso) {
  const [y, m, d] = iso.split("-").map(Number);
  return y && m ? `${d ? d + " " : ""}${MONTHS[m - 1]} ${y}` : iso;
}

function splitFrontMatter(text) {
  const match = text.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  if (!match) return { meta: {}, body: text };
  const meta = {};
  for (const line of match[1].split(/\r?\n/)) {
    const i = line.indexOf(":");
    if (i > 0) meta[line.slice(0, i).trim()] = line.slice(i + 1).trim().replace(/^["']|["']$/g, "");
  }
  return { meta, body: text.slice(match[0].length) };
}

// Pull math out before Markdown sees it (so _ and \\ survive), leaving code alone.
// Display: $$...$$ or \[...\]. Inline: $...$ or \(...\). A literal dollar is \$.
const TOKENS = /(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`)|\\\$|\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\]|\\\(([\s\S]+?)\\\)|\$(?!\s)([^$\n]+?)(?<!\s)\$/g;

// Footnotes: [^id] in the text, and a line "[^id]: note" anywhere in the post. Each one
// becomes a numbered margin note beside the line that cites it.
// The definitions are removed first, so a ref followed by a colon ("…2024)[^tulu]:") is
// still a ref.
const FOOTNOTE_REF = /(```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\n]+`)|\[\^([^\]\s]+)\]/g;

function footnotes(body) {
  const notes = {};
  body = body.replace(/^\[\^([^\]\s]+)\]:[ \t]*(.+)$/gm, (_, id, text) => {
    notes[id] = text;
    return "";
  });
  let n = 0;
  return body.replace(FOOTNOTE_REF, (all, code, id) => {
    if (code || !(id in notes)) return all;
    n += 1;
    return `<sup class="fn-ref" id="fnref-${n}">${n}</sup>` +
      `<span class="sidenote" role="note"><sup>${n}</sup>${marked.parseInline(notes[id])}</span>`;
  });
}

// Without room in the margin, a note placed where it is cited would split the sentence in
// two. So each note also gets a copy under the paragraph (or list item) that cites it, and
// the CSS shows either the margin notes or these copies, depending on the width.
function buildNoteCopies(content) {
  const groups = new Map();
  content.querySelectorAll(".sidenote").forEach((note) => {
    let block = note.closest("li") || note;
    while (!block.closest("li") && block.parentElement !== content) block = block.parentElement;
    if (!groups.has(block)) {
      const box = document.createElement("div");
      box.className = "notes-below";
      box.setAttribute("role", "note");
      if (block.tagName === "LI") block.append(box); else block.after(box);
      groups.set(block, box);
    }
    const copy = note.cloneNode(true);
    copy.className = "note-copy";
    copy.removeAttribute("role");
    groups.get(block).append(copy);
  });
}

function slugify(text) {
  return text.toLowerCase().replace(/[^\w\s-]/g, "").trim().replace(/\s+/g, "-") || "section";
}

// The contents list on the left: one entry per ## heading, plus "Introduction" for
// any text before the first one. The entry for the section being read is marked.
function buildContents(content) {
  const toc = document.querySelector(".toc");
  const headings = [...content.querySelectorAll("h2")];
  const used = new Set();
  const sections = headings.map((h) => {
    let id = slugify(h.textContent);
    for (let i = 2; used.has(id); i++) id = `${slugify(h.textContent)}-${i}`;
    used.add(id);
    h.id = id;
    return { id, label: h.textContent, el: h };
  });
  if (content.firstElementChild && content.firstElementChild.tagName !== "H2") {
    content.id = "content";
    sections.unshift({ id: "content", label: "Introduction", el: content });
  }
  if (sections.length < 2) return;

  toc.innerHTML = "<ol>" + sections.map((s) =>
    `<li><a href="#${s.id}"></a></li>`).join("") + "</ol>";
  const links = [...toc.querySelectorAll("a")];
  links.forEach((a, i) => { a.textContent = sections[i].label; });

  let ticking = false;
  function mark() {
    ticking = false;
    const atBottom = innerHeight + scrollY >= document.documentElement.scrollHeight - 4;
    let current = 0;
    sections.forEach((s, i) => { if (s.el.getBoundingClientRect().top <= 160) current = i; });
    if (atBottom) current = sections.length - 1;
    links.forEach((a, i) => a.classList.toggle("active", i === current));
  }
  addEventListener("scroll", () => {
    if (!ticking) { ticking = true; requestAnimationFrame(mark); }
  }, { passive: true });
  mark();
}

// An image on its own line becomes a numbered figure. If the very next paragraph is
// written entirely in italics (*like this*), it becomes the figure's small caption.
function buildFigures(content) {
  content.querySelectorAll("p").forEach((p) => {
    const img = p.firstElementChild;
    if (!img || img.tagName !== "IMG" || p.children.length !== 1 || p.textContent.trim()) return;
    const figure = document.createElement("figure");
    p.replaceWith(figure);
    figure.appendChild(img);
    const next = figure.nextElementSibling;
    const em = next && next.tagName === "P" && next.children.length === 1 && next.firstElementChild;
    if (em && em.tagName === "EM" && next.textContent.trim() === em.textContent.trim()) {
      const caption = document.createElement("figcaption");
      caption.append(...em.childNodes);
      next.remove();
      figure.appendChild(caption);
    }
  });
}

function renderMarkdown(body) {
  const math = [];
  const stash = (tex, display) => {
    math.push(katex.renderToString(tex.trim(), { displayMode: display, throwOnError: false }));
    return `MATHxSLOTx${math.length - 1}x`;
  };
  const protectedBody = body.replace(TOKENS, (all, code, d1, d2, i1, i2) => {
    if (code) return code;
    if (all === "\\$") return "&#36;";
    if (d1 || d2) return stash(d1 || d2, true);
    return stash(i1 || i2, false);
  });
  let html = marked.parse(footnotes(protectedBody));
  // a display equation on its own line shouldn't be wrapped in a paragraph
  html = html.replace(/<p>(MATHxSLOTx\d+x)<\/p>/g, "$1");
  return html.replace(/MATHxSLOTx(\d+)x/g, (_, i) => math[i]);
}

async function main() {
  const slug = new URLSearchParams(location.search).get("p");
  const content = document.getElementById("content");
  if (!slug || !/^[\w-]+$/.test(slug)) {
    content.innerHTML = "<p>No post selected.</p>";
    return;
  }
  const res = await fetch(`posts/${slug}.md`, { cache: "no-store" });
  if (!res.ok) {
    content.innerHTML = `<p>Couldn’t find <code>posts/${slug}.md</code>.</p>`;
    return;
  }
  const { meta, body } = splitFrontMatter(await res.text());
  const title = meta.title || slug;
  document.title = `${title} — Soham Gawand`;
  document.getElementById("title").textContent = title;
  const summary = document.getElementById("summary");
  summary.textContent = meta.summary || "";
  summary.hidden = !meta.summary;
  const date = document.getElementById("date");
  date.textContent = meta.date ? formatDate(meta.date) : "";
  date.dateTime = meta.date || "";
  document.getElementById("draft").hidden = (meta.draft || "").toLowerCase() !== "true";

  content.innerHTML = renderMarkdown(body);
  // images written as images/foo.png resolve relative to the posts folder
  content.querySelectorAll("img").forEach((img) => {
    const src = img.getAttribute("src");
    if (src && !/^(https?:|\/|data:)/.test(src)) img.src = `posts/${src}`;
  });
  buildFigures(content);
  buildNoteCopies(content);
  // a wide table scrolls on its own instead of pushing the page sideways on a phone
  content.querySelectorAll("table").forEach((table) => {
    const wrap = document.createElement("div");
    wrap.className = "table-wrap";
    table.replaceWith(wrap);
    wrap.append(table);
  });
  content.querySelectorAll("pre code").forEach((el) => hljs.highlightElement(el));
  buildContents(content);
}

main();
