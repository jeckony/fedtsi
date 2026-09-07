"""Export an explicit, data-free source tree for GitHub. Never starts training."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "README.md", "README.zh-CN.md", "requirements.txt", "pyproject.toml",
    "CITATION.bib", "THIRD_PARTY.md", ".editorconfig",
    ".github/workflows/tests.yml", "scripts/export_github.py", "scripts/check_install.py",
    "dataset/generate_Cifar10.py", "dataset/generate_Cifar100.py",
    "dataset/generate_WISDM.py", "dataset/utils/dataset_utils.py",
    "docs/ENVIRONMENT.md", "docs/DATASETS.md", "docs/CONFIGURATION.md",
    "docs/REPRODUCIBILITY.md", "docs/HETEROGENEITY.md", "docs/CONTROLS.md",
    "docs/refactoring/baseline_sha256.json",
    "docs/refactoring/paper_model_ast_sha256.json",
    "third_party/PFLlib-LICENSE", "third_party/FedTGP-LICENSE",
    "third_party/TinyProto-LICENSE",
)
# Package trees contain implementation/configuration files only. Other folders
# use exact filenames so future datasets, notes or archives cannot be swept in.
TREES = {"fedtsi": {".py"}, "system": {".py"}, "tests": {".py"},
         "configs": {".py", ".yaml", ".json"}}
GENERATED = {
    ".gitignore": """__pycache__/
*.py[cod]
.venv/
.idea/
.vscode/
*.egg-info/
/build/
/dist/
/release/
/results/
/logs/
/tmp/
/data/
/system/models/
/dataset/*/
!/dataset/utils/
*.npz
*.npy
*.pt
*.pth
*.h5
""",
    # Byte contracts must survive a fresh Windows Git checkout. Preserve the
    # packaged source bytes instead of imposing checkout newline conversion.
    ".gitattributes": "* -text\n*.sh text eol=lf\n",
}


def selected_files():
    paths = set(FILES)
    for directory, suffixes in TREES.items():
        paths.update(p.relative_to(ROOT).as_posix()
                     for p in (ROOT / directory).rglob("*")
                     if p.is_file() and p.suffix in suffixes
                     and "__pycache__" not in p.parts)
    for name in sorted(paths):
        path = ROOT / name
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Missing or external source: {name}")
    return sorted(paths)


def validate_texts(payload):
    """Check syntax and local Markdown links without importing training code."""
    links = 0
    for name, content in payload.items():
        if name.endswith(".py"):
            ast.parse(content, filename=name)
        if not name.endswith(".md"):
            continue
        for target in re.findall(r"\[[^\]]*\]\(([^\s)]+)\)", content.decode("utf-8")):
            parsed = urlsplit(target.strip("<>"))
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            path = (ROOT / name).parent / unquote(parsed.path)
            relative = path.resolve().relative_to(ROOT).as_posix()
            if relative not in payload:
                raise ValueError(f"Unbundled Markdown target: {name} -> {target}")
            links += 1
    return links


def export(output):
    output = output.absolute().resolve()
    if not output.is_relative_to(ROOT / "release") or output == ROOT / "release":
        raise ValueError("Choose a new directory below this repository's release/ directory")
    archive = output.with_suffix(".zip")
    manifest = output.with_name(output.name + "-manifest.json")
    if any(path.exists() for path in (output, archive, manifest)):
        raise FileExistsError("Release already exists; use a new --output directory")
    payload = {name: (ROOT / name).read_bytes() for name in selected_files()}
    payload.update({name: value.encode("utf-8") for name, value in GENERATED.items()})
    links = validate_texts(payload)
    records = {name: {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
               for name, content in sorted(payload.items())}
    output.mkdir(parents=True, exist_ok=False)
    for name, content in sorted(payload.items()):
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, content in sorted(payload.items()):
            info = zipfile.ZipInfo("FedTSI/" + name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, content)
    report = {"files": records, "file_count": len(records), "local_markdown_links": links,
              "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
              "training_executed": False}
    manifest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Source tree: {output}\nArchive: {archive}\nManifest: {manifest}")
    print(f"Validated {len(records)} files and {links} local documentation links. No training executed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "release/github")
    args = parser.parse_args()
    export(args.output)


if __name__ == "__main__":
    main()
