"""Check that local Markdown links use GitHub's repository-root paths."""

import os
from html.parser import HTMLParser
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt


class HtmlLinks(HTMLParser):
    def __init__(self, line):
        super().__init__()
        self.line = line
        self.links = []

    def handle_starttag(self, tag, attrs):
        line = self.line + self.getpos()[0] - 1
        for key, value in attrs:
            if key in {"href", "src"} and value is not None:
                self.links.append((line, value))


def markdown_links(parser, source):
    context = {}
    tokens = parser.parse(source, context)

    for reference in context.get("references", {}).values():
        yield reference["map"][0] + 1, reference["href"]

    for block in tokens:
        if not block.map:
            continue
        line = block.map[0] + 1
        for token in block.children or [block]:
            if token.type in {"html_block", "html_inline"}:
                html = HtmlLinks(line)
                html.feed(token.content)
                yield from html.links
            elif token.type in {"link_open", "image"} and "label" not in token.meta:
                # Reference links were checked at their definitions above.
                attribute = "href" if token.type == "link_open" else "src"
                yield line, token.attrs[attribute]


def link_error(root, destination):
    try:
        url = urlsplit(destination)
    except ValueError:
        return "invalid link destination"
    if url.scheme or url.netloc or not url.path:
        return None

    path = unquote(url.path)
    if not url.path.startswith("/") or {"..", "."}.intersection(path.split("/")):
        return "use a repository-root destination such as /src/main.cpp"
    if not (root / path.lstrip("/")).exists():
        return "target does not exist in the repository"
    return None


def main():
    root = Path(__file__).resolve().parents[1]
    listed_files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
    )
    parser = MarkdownIt("commonmark", {"store_labels": True}).enable("table")
    checked = 0
    failed = False

    for name in sorted(set(os.fsdecode(listed_files).split("\0"))):
        path = root / name
        if path.suffix.lower() not in {".md", ".markdown"} or not path.is_file():
            continue
        checked += 1
        for line, destination in markdown_links(parser, path.read_text(encoding="utf-8")):
            error = link_error(root, destination)
            if error:
                print(f"{name}:{line}: {error} ({destination})", file=sys.stderr)
                failed = True

    if failed:
        return 1
    print(f"Markdown links passed in {checked} files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
