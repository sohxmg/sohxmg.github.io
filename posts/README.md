# Writing posts

1. Create `posts/my-post-name.md` (the filename becomes the URL: `post.html?p=my-post-name`).
2. Start it with front matter:

   ```
   ---
   title: My post
   date: 2026-10-17
   summary: One sentence for the list.
   draft: true
   ---
   ```

3. Write Markdown below it. Math: `$inline$` and `$$display$$`. Write a literal dollar as `\$`. Footnotes (`[^id]`) become margin notes.
4. Preview: `python3 serve.py`, then open http://localhost:8000/blog.html and refresh after saving.

Drafts appear (with a Draft tag) only on localhost. Before deploying, run `python3 serve.py --build`
so `posts/index.json` is current. Note that a deployed draft's `.md` file is still reachable by its
URL, so leave drafts out of the deploy if they're private.
