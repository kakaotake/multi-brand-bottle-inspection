from pathlib import Path
from zipfile import ZipFile
import json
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
