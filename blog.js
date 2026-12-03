// Lists posts from posts/index.json. Drafts only show when previewing locally.

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const LOCAL = ["localhost", "127.0.0.1", ""].includes(location.hostname);

function escapeHtml(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
}

// The last word and the arrow share a no-wrap span, so the arrow never wraps alone.
function titleWithArrow(title) {
  const i = title.trimEnd().lastIndexOf(" ");
  const head = i < 0 ? "" : title.slice(0, i + 1);
  const tail = i < 0 ? title : title.slice(i + 1);
  return `${escapeHtml(head)}<span class="tail">${escapeHtml(tail)}<span class="arrow" aria-hidden="true">→</span></span>`;
}

async function listPosts() {
  const res = await fetch("posts/index.json", { cache: "no-store" });
  if (!res.ok) return;
  const posts = (await res.json()).filter((p) => LOCAL || !p.draft);
  document.querySelector(".posts").innerHTML = posts.map((p) => {
    const [y, m] = p.date.split("-").map(Number);
    const when = y && m ? `${MONTHS[m - 1]} ${y}` : p.date;
    return `<li class="post">
      <a href="post.html?p=${encodeURIComponent(p.slug)}">
        <time datetime="${escapeHtml(p.date)}">${when}</time>${p.draft ? '<span class="draft">Draft</span>' : ""}
        <h3>${titleWithArrow(p.title)}</h3>
        ${p.summary ? `<p>${escapeHtml(p.summary)}</p>` : ""}
      </a>
    </li>`;
  }).join("");
}

listPosts();
