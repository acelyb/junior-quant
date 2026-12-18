"""Validate documentation links, skill entries and configuration tables."""

from collections.abc import Iterator
from pathlib import Path
import re
from urllib import parse


def _prose(path: Path) -> Iterator[tuple[int, str]]:
    """Skip fenced code, including shell comments that resemble headings."""
    fence = ""
    for number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        stripped = line.lstrip()
        if fence:
            if stripped.rstrip() == fence:
                fence = ""
        elif match := re.match(r"(```+|~~~+)", stripped):
            fence = match[1]
        else:
            yield number, line


def _anchors(path: Path) -> set[str]:
    """Collect explicit IDs and GitHub-style slugs for project headings."""
    anchors = set()
    for _, line in _prose(path):
        anchors.update(re.findall(r'<a id="([^"]+)"', line))
        if match := re.match(r"^#{1,6}\s+(.+)", line):
            title = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", match[1])
            slug = re.sub(r"[^\w -]", "", title.strip().lower())
            base = slug.replace(" ", "-")
            slug = base
            index = 0
            while slug in anchors:
                index += 1
                slug = f"{base}-{index}"
            anchors.add(slug)
    return anchors


def check_links(
    root: Path,
    *,
    local_reports: Path | None = None,
) -> tuple[list[str], list[Path]]:
    """Check local targets and return errors and local report references.

    Args:
        root: Project containing docs, skills, and root Markdown files.
        local_reports: Optional directory of undistributed report files.
    """
    root = root.resolve()
    docs = root / "docs"
    index = docs / "README.md"
    pages = set(docs.rglob("*.md"))
    sources = pages.union(root.glob("*.md"), root.glob("skills/*/SKILL.md"))
    errors = []
    reports = []
    indexed = set()
    anchors = {}
    if index not in pages:
        errors.append("Missing docs/README.md")
    for source in sorted(sources):
        relative = source.relative_to(root)
        if not str(relative).isascii():
            errors.append(f"Non-English path: {relative}")
        if source.is_symlink():
            continue
        for number, line in _prose(source):
            for link in re.findall(r"\]\(([^)]+)\)", line):
                url = parse.urlsplit(link)
                if url.scheme or url.netloc:
                    continue
                path = parse.unquote(url.path)
                target = (source.parent / path).resolve() if path else source
                location = f"{source.relative_to(root)}:{number}: {link}"
                if not target.is_relative_to(root) or path.startswith("/"):
                    errors.append(f"Outside checkout: {location}")
                elif local_reports and target.is_relative_to(local_reports):
                    reports.append(target)
                elif not target.exists():
                    errors.append(f"Missing target: {location}")
                elif target.suffix == ".md" and url.fragment:
                    if target not in anchors:
                        anchors[target] = _anchors(target)
                    if parse.unquote(url.fragment) not in anchors[target]:
                        errors.append(f"Missing anchor: {location}")
                if source == index:
                    indexed.add(target)
    for page in sorted(pages - indexed - {index}):
        errors.append(f"Missing index entry: {page.relative_to(root)}")
    return errors, reports


def check_config_table(page: Path, config: dict) -> list[str]:
    """Compare documented YAML paths and scalar values with a loaded config."""
    errors = []
    found = False
    for number, line in _prose(page):
        match = re.match(r"^\| `([^`]+)` \| `([^`]+)` \|", line)
        if not match:
            continue
        found = True
        key, documented = match.groups()
        location = f"{page.name}:{number}: {key}"
        value = config
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                errors.append(f"Unknown setting: {location}")
                break
            value = value[part]
        else:
            if str(value) != documented:
                errors.append(f"{location}: expected {value}, got {documented}")
    if not found:
        errors.append(f"No configuration rows: {page.name}")
    return errors


def check_skills(root: Path) -> list[str]:
    """Check project skill entry points and their Markdown index."""
    errors = []
    skills = root / "skills"
    index = (root / "AGENTS.md").read_text(encoding="utf-8")
    for client in (".agent", ".agents", ".claude"):
        entry = root / client / "skills"
        if not entry.is_dir() or entry.resolve() != skills.resolve():
            errors.append(f"Broken skill entry: {client}/skills")
    for page in sorted(skills.glob("*/SKILL.md")):
        link = page.relative_to(root).as_posix()
        if f"]({link})" not in index:
            errors.append(f"Missing AGENTS.md entry: {link}")
        header = page.read_text(encoding="utf-8").split("---", 2)
        expected = f"name: {page.parent.name}"
        if len(header) != 3 or expected not in header[1].splitlines():
            errors.append(f"Invalid skill name: {link}")
    return errors
