"""Writes THIRD_PARTY.txt: whose work is inside the program, the Python package and the website, and
under which licences. Run it after a change of dependencies, with web/node_modules in place."""

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OURS = ["longroad-cli", "longroad-py", "longroad-wasm"]
WEB = ["react", "react-dom", "scheduler", "@fontsource-variable/overpass"]


def crates():
    """Name, version, licence and folder of every crate that ends up in something we ship."""
    metadata = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--locked"], cwd=ROOT, capture_output=True, check=True
        ).stdout
    )
    packages = {p["id"]: p for p in metadata["packages"]}
    needs = {
        n["id"]: [d["pkg"] for d in n["deps"] if any(k["kind"] is None for k in d["dep_kinds"])]
        for n in metadata["resolve"]["nodes"]
    }
    todo = [i for i, p in packages.items() if p["name"] in OURS]
    seen = set()
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            todo += needs[i]
    for i in seen:
        p = packages[i]
        if p["source"]:
            yield p["name"], p["version"], p["license"], Path(p["manifest_path"]).parent


def web():
    for name in WEB:
        folder = ROOT / "web" / "node_modules" / name
        p = json.loads((folder / "package.json").read_text(encoding="utf-8"))
        yield name, p["version"], p["license"], folder


def licence_text(folder, licence):
    """The text we use a package under. With a choice of licences, MIT."""
    files = [f for f in folder.iterdir() if f.is_file() and re.match(r"(?i)(un)?licen[cs]e|copying", f.name)]
    mit = [f for f in files if "mit" in f.name.lower()]
    if "MIT" in licence and len(files) > 1 and mit:
        files = mit
    return "\n\n".join(f.read_text(encoding="utf-8").strip() for f in sorted(files))


def main():
    groups = {}
    for name, version, licence, folder in sorted({*crates(), *web()}):
        text = licence_text(folder, licence)
        if not text:
            raise SystemExit(f"{name} {version} ({licence}) comes without a licence text: find it, and add it here")
        # The same text with other line breaks is the same text.
        groups.setdefault(" ".join(text.split()), (text, []))[1].append(f"{name} {version} ({licence})")
    parts = [
        "Longroad contains the following software and fonts by others. Thank you!\n"
        "Longroad's own licences are in LICENSE and weights/README.md."
    ]
    for text, names in sorted(groups.values(), key=lambda g: g[1]):
        parts.append("\n".join(names) + "\n\n" + text)
    rule = "\n\n" + "=" * 100 + "\n\n"
    (ROOT / "THIRD_PARTY.txt").write_text(rule.join(parts) + "\n", encoding="utf-8", newline="\n")
    print(f"{sum(len(names) for _, names in groups.values())} packages with {len(groups)} different texts")


if __name__ == "__main__":
    main()
