"""Checks that the links in the documents lead somewhere: files, and headings in them.

python tools/links.py
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = "https://github.com/Spix737/longroad/"
LINK = re.compile(r"\]\(([^)\s]+)\)|(?:href|src|srcset)=[\"']([^\"']+)[\"']")
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)


def anchors(path: Path) -> set[str]:
    """The names GitHub gives to the headings of a document."""
    found: set[str] = set()
    for title in re.findall(r"^#+ +(.+?) *$", re.sub(r"```.*?```", "", path.read_text("utf-8"), flags=re.S), re.M):
        text = re.sub(r"\[([^]]*)\]\([^)]*\)", r"\1", title).replace("`", "").lower()
        name = re.sub(r"[^\w\- ]", "", text).replace(" ", "-")
        count = sum(1 for x in found if re.fullmatch(re.escape(name) + r"(-\d+)?", x))
        found.add(f"{name}-{count}" if count else name)
    return found


def wrong(path: Path, link: str) -> str | None:
    """What is wrong with a link in a document."""
    if link.startswith(REPOSITORY):
        rest = re.match(r"(?:blob|tree)/main/(.*)", link.removeprefix(REPOSITORY))
        if not rest:
            return None
        target, _, anchor = rest[1].partition("#")
        to = ROOT / target
    elif re.match(r"[a-z]+:", link):
        return None
    else:
        target, _, anchor = link.partition("#")
        to = path.parent / target if target else path
    if not to.exists():
        return "there is no such file"
    if anchor and (to.suffix != ".md" or anchor not in anchors(to)):
        return "there is no such heading"
    return None


def main() -> None:
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "*.md", "*.tsx", "*.ts", "*.yml", "*.html"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    bad = 0
    for name in listed.stdout.splitlines():
        path = ROOT / name
        text = path.read_text("utf-8")
        if path.suffix == ".md":
            links = [a or b for a, b in LINK.findall(CODE.sub("", text))]
        else:
            links = re.findall(re.escape(REPOSITORY) + r"[^\s\"'`)]*", text)
        for link in links:
            if problem := wrong(path, link):
                print(f"{name}: {link}: {problem}")
                bad += 1
    sys.exit(f"{bad} links lead nowhere" if bad else 0)


if __name__ == "__main__":
    main()
