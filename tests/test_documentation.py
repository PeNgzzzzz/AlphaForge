"""Offline checks for the inline links used by the public Markdown guides."""

from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "README.md"
PAGES = [HOME, ROOT / "RESULTS.md", *sorted((ROOT / "docs").rglob("*.md"))]


def _headings(text: str) -> set[str]:
    """Build fragment IDs for the plain Markdown headings in these guides."""
    anchors = set()
    for title in re.findall(r"^#{1,6} (.+)$", text, re.MULTILINE):
        slug = re.sub(r"[^\w -]", "", title.strip().lower()).replace(" ", "-")
        anchors.add(slug)
    return anchors


def test_documentation_links_and_navigation() -> None:
    # Example paths inside code blocks can refer to outputs created at runtime.
    pages = {
        page: re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.DOTALL)
        for page in PAGES
    }
    headings = {page: _headings(text) for page, text in pages.items()}
    pending = [HOME]
    visited = set()
    while pending:
        page = pending.pop()
        if page in visited:
            continue
        visited.add(page)
        for destination in re.findall(r"\]\(([^)\n]+)\)", pages[page]):
            url = urlsplit(destination)
            if url.scheme or url.netloc:
                continue
            target = (page.parent / unquote(url.path)).resolve() if url.path else page
            context = f"{page.relative_to(ROOT)} links to {destination}"
            assert target.is_relative_to(ROOT) and target.exists(), context
            if target in pages:
                if url.fragment:
                    assert unquote(url.fragment) in headings[target], context
                pending.append(target)

    unlinked = sorted(page.relative_to(ROOT) for page in pages.keys() - visited)
    assert not unlinked, f"Unlinked guides: {unlinked}"
