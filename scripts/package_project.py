"""Package source, notebooks and real audit reports; exclude runtime/private artifacts."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from src.utils import ROOT


def project_files(root=ROOT):
    excluded = {".git", ".vscode", "__pycache__", ".pytest_cache", ".cache", ".venv", "Ultralytics", ".ipynb_checkpoints"}
    for path in sorted(root.rglob("*")):
        if not path.is_file(): continue
        relative = path.relative_to(root)
        if set(relative.parts) & excluded: continue
        if relative.parts[0] in ("datasets", "models") and path.name != ".gitkeep": continue
        if relative.parts[0] == "results" and len(relative.parts)>1 and relative.parts[1] not in ("data_audit", "resplit", "verification.json", "test_report.xml", ".gitkeep"): continue
        if path.name == "duplicate_candidates.csv": continue
        if path.suffix in (".sqlite3", ".db", ".pt", ".pyc") or path.name in ("secrets.toml", ".env"): continue
        if path.suffix.lower() == ".zip": continue
        yield path


def main():
    destination = ROOT.parent / (ROOT.name + ".zip")
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for path in project_files():
            archive.write(path, Path(ROOT.name) / path.relative_to(ROOT))
    print(destination, destination.stat().st_size, "bytes")


if __name__ == "__main__": main()
