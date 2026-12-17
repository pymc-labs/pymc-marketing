#!/usr/bin/env python3
"""Validate that GA_CONTENT_GROUPS covers the rendered docs sections.

docs/source/conf.py maps pagename prefixes to GA4 content groups in
GA_CONTENT_GROUPS. This script checks, in both directions:

1. Every rendered section of docs/source (top-level directories with
   markdown, rst, or notebook files, plus root markdown files) is
   covered by at least one prefix in GA_CONTENT_GROUPS, so new content
   does not silently report as the "other" group.
2. Every prefix in GA_CONTENT_GROUPS matches rendered content, so
   stale entries left behind by renamed or removed sections are
   caught instead of pointing at nothing.

Usage:
    python scripts/validate_ga_content_groups.py [--verbose]

Exit codes:
    0 - coverage is complete and no stale entries
    1 - missing coverage or stale entries
"""

import argparse
import ast
import sys
from pathlib import Path

CONF_PATH = Path("docs/source/conf.py")
DOCS_SOURCE = Path("docs/source")

# Top-level directories that contain no rendered pages, and pagenames
# generated outside the source tree (the 404 page is built by
# sphinx-notfound-page).
IGNORED_SECTIONS = {
    "_inv",
    "_static",
    "_templates",
    "uml",
}
IGNORED_ROOT_PAGES = {"404"}

# Pagename prefixes that exist at runtime but are not source-rendered:
# 404 comes from sphinx-notfound-page, search from Sphinx's search
# support. They are valid GA_CONTENT_GROUPS keys even though nothing in
# docs/source produces them.
GENERATED_PAGES = {"404", "search"}

RENDERED_SUFFIXES = {".md", ".rst", ".ipynb"}


def load_content_groups() -> dict[str, str]:
    """Extract the GA_CONTENT_GROUPS dict literal from conf.py."""
    tree = ast.parse(CONF_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", None) == "GA_CONTENT_GROUPS"
        ):
            continue
        try:
            groups = ast.literal_eval(node.value)
        except ValueError as err:
            raise SystemExit(
                "GA_CONTENT_GROUPS in docs/source/conf.py must be a plain "
                f"dict literal (ast.literal_eval failed: {err})"
            )
        if not isinstance(groups, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in groups.items()
        ):
            raise SystemExit(
                "GA_CONTENT_GROUPS in docs/source/conf.py must map "
                "strings (pagename prefixes) to strings (group names)"
            )
        return groups
    raise SystemExit("GA_CONTENT_GROUPS not found in docs/source/conf.py")


def rendered_sections() -> list[str]:
    """Top-level rendered sections of docs/source plus root markdown files."""
    sections = []
    for entry in sorted(DOCS_SOURCE.iterdir()):
        if not entry.is_dir() or entry.name in IGNORED_SECTIONS:
            continue
        if any(
            path.suffix in RENDERED_SUFFIXES
            for path in entry.rglob("*")
            if path.is_file()
        ):
            sections.append(entry.name)
    for entry in sorted(DOCS_SOURCE.iterdir()):
        if entry.is_file() and entry.suffix in RENDERED_SUFFIXES:
            sections.append(entry.stem)
    return sections


def section_is_covered(section: str, groups: dict[str, str]) -> bool:
    """True if pages under `section` are guaranteed a matching prefix.

    A section is covered when a key equals the section name (covers
    every page under it) or extends it (a deliberate sub-group such as
    guide/mmm alongside a guide fallback).
    """
    return any(key == section or key.startswith(f"{section}/") for key in groups)


def key_matches_content(key: str, sections: list[str]) -> bool:
    """True if the prefix can match at least one rendered page."""
    for section in sections:
        if section.startswith(key) or key.startswith(f"{section}/"):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Show matched sections"
    )
    args = parser.parse_args()

    groups = load_content_groups()
    sections = [s for s in rendered_sections() if s not in IGNORED_ROOT_PAGES]

    missing = [
        section for section in sections if not section_is_covered(section, groups)
    ]
    stale = [
        key
        for key in groups
        if key not in GENERATED_PAGES and not key_matches_content(key, sections)
    ]

    if args.verbose:
        print("Rendered sections and their covering prefixes:")
        for section in sections:
            covering = [
                key for key in groups if key == section or key.startswith(f"{section}/")
            ]
            print(f"  {section}: {', '.join(covering) or 'NOT COVERED'}")
        print("Prefixes with no matching rendered content:")
        stale_verbose = [
            key
            for key in groups
            if key not in GENERATED_PAGES and not key_matches_content(key, sections)
        ]
        for key in stale_verbose:
            print(f"  {key}: STALE")
        if not stale_verbose:
            print("  (none)")

    if missing:
        for section in missing:
            print(
                f"ERROR: docs section '{section}' has no entry in "
                "GA_CONTENT_GROUPS (docs/source/conf.py). Add a prefix "
                "entry for it, or add it to IGNORED_SECTIONS in "
                "scripts/validate_ga_content_groups.py if it renders no "
                "pages.",
                file=sys.stderr,
            )
    if stale:
        for key in stale:
            print(
                f"ERROR: GA_CONTENT_GROUPS prefix '{key}' matches no "
                "rendered docs section. Update or remove it "
                "(a stale prefix silently reports the 'other' group).",
                file=sys.stderr,
            )
    if missing or stale:
        return 1
    print(
        f"GA_CONTENT_GROUPS covers all {len(sections)} rendered docs "
        f"sections ({len(groups)} prefixes, no stale entries)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
