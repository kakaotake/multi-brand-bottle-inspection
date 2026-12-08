"""Kaggle launcher: copy code to writable storage, prepare data, train real models."""
from __future__ import annotations

import argparse
from importlib.metadata import PackageNotFoundError,version
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

PROTECTED_PACKAGES=("torch","torchvision","ipykernel","jupyter-client","jupyter-server","notebook","nbclient")


def protected_versions():
    installed={}
    for name in PROTECTED_PACKAGES:
        try: installed[name]=version(name)
        except PackageNotFoundError: pass
    return installed


def install_training_requirements(source,working):
    requirements=Path(source)/"requirements-kaggle.txt"
    if not requirements.is_file():
        raise FileNotFoundError("Missing requirements-kaggle.txt; update the project source before running this launcher")
    try:
        with urlopen("https://pypi.org/simple/ultralytics/",timeout=15) as response:
            if response.status!=200: raise OSError(f"HTTP {response.status}")
    except OSError as exc:
        raise RuntimeError("Cannot reach PyPI from this notebook session. Check Internet/DNS before installing; this does not mean Ultralytics is unavailable. Use --skip-install only if dependencies are already installed.") from exc
    before=protected_versions()
    cache=Path(working)/".cache"
    cache.mkdir(parents=True,exist_ok=True)
    constraints=cache/"kaggle-protected-packages.txt"
    constraints.write_text("\n".join(f"{name}=={value}" for name,value in before.items())+"\n",encoding="utf-8")
    print("Installing training dependencies; preserving hosted PyTorch/torchvision and notebook kernel:",before,flush=True)
    subprocess.run([sys.executable,"-m","pip","install","--disable-pip-version-check",
                    "--upgrade-strategy","only-if-needed","--constraint",str(constraints),
                    "-r",str(requirements)],check=True)
    after=protected_versions()
    changed=[name for name,value in before.items() if after.get(name)!=value]
    if changed: raise RuntimeError(f"Hosted packages changed unexpectedly: {changed}")


def source_locations(source):
    source=Path(source).resolve()
    data=source.parent/"data"
    required=[source/"src/training.py",source/"configs/app.yaml",data/"data.yaml",data/"brands.yaml",data/"review_missing_annotations.txt"]
    for path in required:
        if not path.is_file(): raise FileNotFoundError(f"Incomplete Kaggle bundle: {path}")
    return source,data


def copy_project(source,working):
    source,working=Path(source).resolve(),Path(working).resolve()
    if source==working: return working
    if working.is_relative_to(source) or source.is_relative_to(working):
        raise ValueError("The writable project must be separate from the input bundle")
    if not working.exists():
        shutil.copytree(source,working,copy_function=shutil.copyfile)
        for path in [working,*working.rglob("*")]:
            path.chmod(path.stat().st_mode|stat.S_IWUSR)
    elif not (working/"src/training.py").is_file():
        raise FileExistsError(f"Working directory already contains unrelated files: {working}")
    else:
        print("Reusing the existing writable project; trained artifacts are preserved.",flush=True)
    return working


def run(args):
    source,data=source_locations(Path(__file__).resolve().parents[1])
    working=copy_project(source,args.working_dir)
    os.chdir(working)
    os.environ.update(PROJECT_ROOT=str(working),DATA_ROOT=str(data),YOLO_CONFIG_DIR=str(working/".cache"))
    (working/".cache").mkdir(exist_ok=True)
    sys.path.insert(0,str(working))
    if not args.skip_install:
        install_training_requirements(source,working)
    gpu=subprocess.run([sys.executable,"-c","import torch; print('PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available()); raise SystemExit(0 if torch.cuda.is_available() else 2)"],cwd=working)
    if args.require_gpu and gpu.returncode:
        raise RuntimeError("GPU is not available. Enable a GPU accelerator in Kaggle before training.")
    if args.task in ("defect","both") and not args.allow_partial_labels:
        # The supplied snapshot has incomplete-annotation evidence. Fail before a long classifier run.
        import yaml
        coverage=yaml.safe_load((working/"configs/annotation_coverage.yaml").read_text(encoding="utf-8"))
        classes=set(yaml.safe_load((data/"data.yaml").read_text(encoding="utf-8-sig"))["names"].values())
        entries=coverage.get("brands",{})
        incomplete=[b for b in ("lavie","coca","ron88") if not entries.get(b,{}).get("evidence","").strip()
                    or not classes.issubset(set(entries[b].get("complete_defects",[])))]
        if incomplete:
            raise RuntimeError(f"Annotation is not verified for {incomplete}. For exploratory training, explicitly set ALLOW_PARTIAL_LABELS=True in the launcher cell; this will not enable PASS.")
    from src.data_audit import load_manifest,read_duplicate_candidates
    from src.data_split import grouped_resplit
    from src.data_preparation import prepare_datasets,validate_existing_prepared
    print("Preparing data: verifying source files and generating the grouped 80/10/10 split...",flush=True)
    audit,split,prepared=working/"results/data_audit",working/"results/resplit",working/"datasets/prepared_v1"
    if not (audit/"manifest.csv").is_file():
        from src.data_audit import audit_dataset
        audit_dataset(data,audit)
    grouped_resplit(load_manifest(audit),split,seed=42,candidate_pairs=read_duplicate_candidates(audit))
    if prepared.exists() and any(prepared.iterdir()):
        report=validate_existing_prepared(prepared,split,working/"configs/annotation_coverage.yaml")
    else:
        print("Creating derived classification/detection images. Original input files remain unchanged.",flush=True)
        report=prepare_datasets(data,split,prepared,working/"configs/annotation_coverage.yaml")
    print(json.dumps(report,ensure_ascii=True,indent=2),flush=True)
    if args.task=="prepare": return
    import yaml
    config_path=working/"configs/training.yaml"
    config=yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.update(batch=args.batch,workers=args.workers)
    config_path.write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    tasks=("brand","defect") if args.task=="both" else (args.task,)
    for task in tasks:
        print(f"Starting real {task} training for {args.epochs} epochs...",flush=True)
        command=[sys.executable,"-m","scripts.train",task,"--epochs",str(args.epochs)]
        if args.allow_partial_labels and task=="defect": command.append("--allow-partial-labels")
        # Each process exits after one model, releasing GPU memory before the next model.
        subprocess.run(command,cwd=working,check=True)
    output=working.parent/"bottle-trained-models.zip"
    from zipfile import ZipFile,ZIP_DEFLATED
    with ZipFile(output,"w",ZIP_DEFLATED) as archive:
        for path in (working/"models").rglob("*"):
            if path.is_file() and path.suffix in (".pt",".json"):
                archive.write(path,path.relative_to(working).as_posix())
        for path in (working/"results/training").glob("*/results.csv"):
            archive.write(path,path.relative_to(working).as_posix())
    print(f"Training complete. Download {output}",flush=True)
    print("Weights have not yet been calibrated/evaluated; finish notebook 05 and annotation/split review before operational PASS.",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--working-dir",type=Path,default=Path("/kaggle/working/multi-brand-bottle-inspection"))
    p.add_argument("--task",choices=("prepare","brand","defect","both"),default="both")
    p.add_argument("--epochs",type=int,default=60)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--allow-partial-labels",action="store_true")
    p.add_argument("--require-gpu",action="store_true")
    p.add_argument("--skip-install",action="store_true")
    args=p.parse_args()
    if args.epochs<1 or args.batch<1 or args.workers<0: p.error("Invalid epochs/batch/workers")
    run(args)


if __name__=="__main__": main()
