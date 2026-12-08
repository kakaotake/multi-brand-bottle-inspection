"""Kaggle launcher: copy code to writable storage, prepare data, train real models."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path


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
        subprocess.run([sys.executable,"-m","pip","install","-r",str(working/"requirements.txt")],check=True)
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
    audit,split,prepared=working/"results/data_audit",working/"results/resplit",working/"datasets/prepared_v1"
    if not (audit/"manifest.csv").is_file():
        from src.data_audit import audit_dataset
        audit_dataset(data,audit)
    grouped_resplit(load_manifest(audit),split,seed=42,candidate_pairs=read_duplicate_candidates(audit))
    if prepared.exists() and any(prepared.iterdir()):
        report=validate_existing_prepared(prepared,split,working/"configs/annotation_coverage.yaml")
    else:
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
