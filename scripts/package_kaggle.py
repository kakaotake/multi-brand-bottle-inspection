"""Build one local ZIP containing the supplied raw dataset and the project."""
import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
from scripts.package_project import project_files
from src.utils import ROOT, load_config, resolve


def package_bundle(data_root, destination):
    data_root, destination = Path(data_root).resolve(), Path(destination).resolve()
    if destination.is_relative_to(data_root) or destination.is_relative_to(ROOT):
        raise ValueError("Write the bundle outside both the source data and project directories")
    for name in ("data.yaml", "brands.yaml", "review_missing_annotations.txt"):
        if not (data_root/name).is_file(): raise FileNotFoundError(data_root/name)
    raw_files=sorted(p for p in data_root.rglob("*") if p.is_file())
    code_files=list(project_files(ROOT))
    compressed_extensions={".jpg", ".jpeg", ".png", ".webp", ".gz"}
    destination.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(destination,"w",ZIP_DEFLATED,compresslevel=1,allowZip64=True) as archive:
        for index,path in enumerate(raw_files,1):
            relative=Path("data")/path.relative_to(data_root)
            archive.write(path,relative.as_posix(),compress_type=ZIP_STORED if path.suffix.lower() in compressed_extensions else ZIP_DEFLATED)
            if index%3000==0: print(f"Packed original data files: {index}/{len(raw_files)}",flush=True)
        for path in code_files:
            archive.write(path,(Path(ROOT.name)/path.relative_to(ROOT)).as_posix(),
                          compress_type=ZIP_STORED if path.suffix.lower() in compressed_extensions else ZIP_DEFLATED)
        manifest={"raw_data_files":len(raw_files),"project_files":len(code_files),
                  "original_image_count":sum(p.suffix.lower() in {".jpg",".jpeg",".png",".webp",".bmp"} for p in raw_files),
                  "data_directory":"data","project_directory":ROOT.name,
                  "note":"Original data files are copied unchanged. Python runtime, Git metadata, prepared image copies and trained weights are excluded."}
        archive.writestr("BUNDLE_INFO.json",json.dumps(manifest,ensure_ascii=False,indent=2))
    print(f"Bundle: {destination}\nSize: {destination.stat().st_size/1024**2:.1f} MiB",flush=True)
    return destination


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",default=load_config()["data_root"])
    p.add_argument("--output",default=str(ROOT.parent/"bottle-inspection-kaggle-bundle.zip"))
    args=p.parse_args()
    package_bundle(resolve(args.data_root),Path(args.output))


if __name__=="__main__": main()
