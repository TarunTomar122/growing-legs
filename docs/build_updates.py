#!/usr/bin/env python3
"""Put the entries of PROGRESS.md into the updates list of docs/index.html."""
import html
import re
from datetime import date
from pathlib import Path

DOCS = Path(__file__).resolve().parent
page = DOCS / "index.html"


def inline(t: str) -> str:
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(t, quote=False))
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)


items = []
for block in (DOCS.parent / "PROGRESS.md").read_text().split("\n## ")[1:]:
    head, body = block.split("\n", 1)
    day, title = head.split(" | ", 1)
    d = date.fromisoformat(day)
    text = "".join(f"<p>{inline(p.strip())}</p>" for p in body.strip().split("\n\n"))
    items.append(f'    <li><time datetime="{day}">{d.day} {d:%b %Y}</time><h3>{inline(title)}</h3>{text}</li>')
new, n = re.subn(r"(<!-- updates -->\n).*?(\s*<!-- /updates -->)", lambda m: m[1] + "\n".join(items) + m[2], page.read_text(), flags=re.S)
assert n == 1, "markers not found"
page.write_text(new)
print(len(items), "updates")
