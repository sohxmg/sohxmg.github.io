#!/usr/bin/env python3
"""Local preview server for the site.

    python3 serve.py            # serve on http://localhost:8000, drafts visible
    python3 serve.py --build    # only rebuild posts/index.json, then exit

Posts are Markdown files in posts/, each starting with front matter:

    ---
    title: My post
    date: 2026-10-17
    summary: One sentence for the list.
    draft: true
    ---

posts/index.json is rebuilt from that front matter every time the blog page asks
for it, so a new post shows up on refresh. Run --build before deploying.
"""

import http.server
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
POSTS = ROOT / "posts"


def front_matter(text):
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end == -1:
        return {}
    meta = {}
    for line in text[3:end].strip().splitlines():
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip().strip('"').strip("'")
    return meta


def build_index():
    posts = []
    for path in POSTS.glob("*.md"):
        if path.name == "README.md":
            continue
        meta = front_matter(path.read_text(encoding="utf-8"))
        posts.append({
            "slug": path.stem,
            "title": meta.get("title", path.stem),
            "date": meta.get("date", ""),
            "summary": meta.get("summary", ""),
            "draft": meta.get("draft", "false").lower() == "true",
        })
    posts.sort(key=lambda p: p["date"], reverse=True)
    (POSTS / "index.json").write_text(json.dumps(posts, indent=2) + "\n", encoding="utf-8")
    return posts


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def do_GET(self):
        if self.path.split("?")[0] == "/posts/index.json":
            build_index()
        super().do_GET()

    def end_headers(self):
        # never cache while writing, so a refresh always shows the latest edit
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


if __name__ == "__main__":
    posts = build_index()
    if "--build" in sys.argv:
        print(f"Wrote posts/index.json ({len(posts)} posts, {sum(p['draft'] for p in posts)} drafts)")
        sys.exit(0)
    port = 8000
    print(f"Previewing at http://localhost:{port}/blog.html  (Ctrl+C to stop)")
    http.server.ThreadingHTTPServer(("", port), Handler).serve_forever()
