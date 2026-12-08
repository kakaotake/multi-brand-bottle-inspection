from pathlib import Path
from zipfile import ZipFile
import json
from contextlib import nullcontext
from types import SimpleNamespace
import pytest
from scripts.package_project import project_files
from scripts.kaggle_run import copy_project,source_locations


def test_source_package_excludes_git_credentials_and_runtime(tmp_path):
    files=["app.py","configs/app.yaml","datasets/.gitkeep","models/brand_model/.gitkeep",
           ".git/config",".cache/token",".env",".streamlit/secrets.toml","datasets/prepared/image.png","models/brand_model/best.pt"]
    for name in files:
        path=tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text("fixture")
    packaged={p.relative_to(tmp_path).as_posix() for p in project_files(tmp_path)}
    assert packaged=={"app.py","configs/app.yaml","datasets/.gitkeep","models/brand_model/.gitkeep"}


def test_deployment_package_includes_checkpoints_and_reports_without_source_copies(tmp_path):
    included = {
        "app.py", "models/brand_model/best.pt", "models/brand_model/best.json",
        "models/defect_model/best.pt", "models/defect_model/best.json",
        "results/evaluation/brand_test/metrics.json",
        "results/evaluation/defect_test/yolo_metrics/confusion_matrix.png",
        "results/review/annotation_review_queue.csv", "results/experiments/plan.json",
    }
    excluded = {
        "data/train/images/source.jpg", "datasets/prepared_v1/image.jpg",
        "models/brand_model/last.pt", "results/training/weights/last.pt",
        "results/evaluation/defect_test/dataset_coca/test/images/source.jpg",
        "results/evaluation/defect_test/dataset/test/labels/source.txt",
        "results/evaluation/defect_test/labels.cache", "results/inspections/result.jpg",
        "results/inspections.sqlite3", "results/experiments/auxiliary/weights/best.pt",
        "downloaded-results.zip", ".env",
    }
    for name in included | excluded:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("unit-test artifact")
    packaged = {p.relative_to(tmp_path).as_posix() for p in project_files(tmp_path, include_artifacts=True)}
    assert packaged == included
    training_bundle = {p.relative_to(tmp_path).as_posix() for p in project_files(tmp_path)}
    assert training_bundle == {"app.py"}


def test_bundle_round_trip_preserves_raw_files(tmp_path,monkeypatch):
    import scripts.package_kaggle as packaging
    project=tmp_path/"project"
    project.mkdir()
    (project/"app.py").write_text("print('fixture')")
    data=tmp_path/"data"
    data.mkdir()
    originals={"data.yaml":b"names: {}\n","brands.yaml":b"names: {}\n","review_missing_annotations.txt":b"# fixture\n",
               "train/images/fixture.jpg":b"unit-test bytes, not a dataset image","train/labels/fixture.txt":b""}
    for name,content in originals.items():
        path=data/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setattr(packaging,"ROOT",project)
    destination=packaging.package_bundle(data,tmp_path/"bundle.zip")
    with ZipFile(destination) as archive:
        for name,content in originals.items(): assert archive.read("data/"+name)==content
        assert archive.read("project/app.py")==b"print('fixture')"
        assert json.loads(archive.read("BUNDLE_INFO.json"))["raw_data_files"]==len(originals)
        assert archive.testzip() is None


def test_input_bundle_must_include_supplied_dataset(tmp_path):
    project=tmp_path/"project"
    (project/"src").mkdir(parents=True)
    (project/"configs").mkdir()
    (project/"src/training.py").write_text("# fixture")
    (project/"configs/app.yaml").write_text("{}")
    with pytest.raises(FileNotFoundError): source_locations(project)


def test_writable_copy_preserves_existing_model_artifacts(tmp_path):
    source=tmp_path/"input/project"
    (source/"src").mkdir(parents=True)
    (source/"src/training.py").write_text("# fixture")
    output=tmp_path/"working/project"
    copy_project(source,output)
    artifact=output/"result.txt"
    artifact.write_text("existing result")
    copy_project(source,output)
    assert artifact.read_text()=="existing result"
    with pytest.raises(ValueError): copy_project(source,source/"derived")


def test_kaggle_install_preserves_gpu_and_kernel(tmp_path,monkeypatch):
    import scripts.kaggle_run as launcher
    source=tmp_path/"source"
    source.mkdir()
    (source/"requirements-kaggle.txt").write_text("ultralytics==8.3.253\ntorch>=2.2,<3\n")
    installed={"torch":"2.11.0+cu130","torchvision":"0.26.0+cu130","ipykernel":"6.17.1","jupyter-client":"7.4.9"}
    monkeypatch.setattr(launcher,"protected_versions",lambda:dict(installed))
    monkeypatch.setattr(launcher,"urlopen",lambda *args,**kwargs:nullcontext(SimpleNamespace(status=200)))
    commands=[]
    monkeypatch.setattr(launcher.subprocess,"run",lambda command,**kwargs:commands.append(command))
    launcher.install_training_requirements(source,tmp_path/"working")
    assert len(commands)==1
    command=commands[0]
    assert "--constraint" in command and "--upgrade-strategy" in command
    assert command[-1]==str(source/"requirements-kaggle.txt")
    constraints=Path(command[command.index("--constraint")+1]).read_text()
    assert "torch==2.11.0+cu130" in constraints
    assert "ipykernel==6.17.1" in constraints
    assert not any(token.endswith("requirements.txt") for token in command)


def test_dns_failure_stops_before_pip(tmp_path,monkeypatch):
    import scripts.kaggle_run as launcher
    (tmp_path/"requirements-kaggle.txt").write_text("ultralytics==8.3.253\n")
    def offline(*args,**kwargs): raise OSError("Temporary failure in name resolution")
    monkeypatch.setattr(launcher,"urlopen",offline)
    monkeypatch.setattr(launcher.subprocess,"run",lambda *args,**kwargs:pytest.fail("pip should not retry a known DNS failure"))
    with pytest.raises(RuntimeError,match="Internet/DNS"):
        launcher.install_training_requirements(tmp_path,tmp_path/"working")


def test_kaggle_training_requirements_do_not_install_notebook_or_ui():
    root=Path(__file__).resolve().parents[1]
    lines=(root/"requirements-kaggle.txt").read_text().splitlines()
    assert not any(line.startswith(("ipykernel","jupyter","nbclient","streamlit","av")) for line in lines)
    assert "torch>=2.2,<3" in lines
