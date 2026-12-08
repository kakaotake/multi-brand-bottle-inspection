"""Package the application, optionally with its trained checkpoints and reports."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile
from src.utils import ROOT


DEPLOYMENT_FILES = {
    f"models/{task}_model/best.{suffix}"
    for task in ("brand", "defect") for suffix in ("pt", "json")
}


def project_files(root=ROOT, include_artifacts=False):
    excluded = {".git", ".vscode", "__pycache__", ".pytest_cache", ".cache", ".venv", "Ultralytics", ".ipynb_checkpoints"}
    for path in sorted(root.rglob("*")):
        if not path.is_file(): continue
        relative = path.relative_to(root)
        if set(relative.parts) & excluded: continue
        deployed_checkpoint = include_artifacts and relative.as_posix() in DEPLOYMENT_FILES
        if deployed_checkpoint:
            yield path
            continue
        if relative.parts[0] in ("datasets", "models") and path.name != ".gitkeep": continue
        if relative.parts[0] == "data": continue
        if relative.parts[0] == "results" and len(relative.parts)>1:
            allowed = {"data_audit", "resplit", "verification.json", "test_report.xml", ".gitkeep"}
            if include_artifacts:
                allowed.update(("evaluation", "review"))
                if relative.as_posix() == "results/experiments/plan.json":
                    yield path
                    continue
            if relative.parts[1] not in allowed: continue
            if relative.parts[1] == "evaluation" and any(part.startswith("dataset") for part in relative.parts[2:-1]): continue
        if path.name == "duplicate_candidates.csv": continue
        if path.suffix in (".sqlite3", ".db", ".pt", ".pyc", ".cache") or path.name in ("secrets.toml", ".env"): continue
        if path.suffix.lower() == ".zip": continue
        yield path


def main():
    destination = ROOT.parent / (ROOT.name + ".zip")
    with ZipFile(destination, "w", ZIP_DEFLATED) as archive:
        for path in project_files(include_artifacts=True):
            archive.write(path, Path(ROOT.name) / path.relative_to(ROOT))
    print(destination, destination.stat().st_size, "bytes")


if __name__ == "__main__": main()
