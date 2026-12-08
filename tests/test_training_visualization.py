"""Small fixtures verify parsing, source preservation and honest missing-data handling.

Fixture histories are never used as project metrics or exported into results/.
"""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import pandas as pd
import pytest

from scripts.kaggle_visualize import create_visualizations, discover_histories, read_history, find_project


def make_history(path, task="brand"):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Nonconsecutive epochs ensure the plot/summary cannot silently use row positions.
    data = {" epoch ": [2, 5], " time ": [12., 30.]}
    if task == "brand":
        data.update({" train/loss ": [1., .7], " val/loss ": [1.1, .8],
                     " metrics/accuracy_top1 ": [.4, .6]})
    else:
        data.update({"train/box_loss": [1., .7], "val/box_loss": [1.1, .9],
                     "metrics/mAP50-95(B)": [.2, .4]})
    pd.DataFrame(data).to_csv(path, index=False)


def test_history_uses_real_epoch_and_strips_headers(tmp_path):
    path = tmp_path / "results.csv"
    make_history(path)
    task, frame = read_history(path)
    assert task == "brand"
    assert frame.epoch.tolist() == [2, 5]
    assert "metrics/accuracy_top1" in frame


@pytest.mark.parametrize("epochs", [[1, 1], [1, None], [1, 2.5]])
def test_invalid_epochs_are_rejected_without_silent_repair(tmp_path, epochs):
    path = tmp_path / "results.csv"
    pd.DataFrame({"epoch": epochs, "train/box_loss": [1., .5]}).to_csv(path, index=False)
    with pytest.raises(ValueError):
        read_history(path)


def test_runs_stay_separate_and_export_excludes_weights_and_source_images(tmp_path):
    for name, task in (("brand_baseline", "brand"), ("defect_baseline2", "defect")):
        folder = tmp_path / "results/training" / name
        make_history(folder / "results.csv", task)
        (folder / "weights").mkdir()
        (folder / "weights/best.pt").write_bytes(b"test fixture, never a checkpoint")
        (folder / "source.jpg").write_bytes(b"test fixture, never a dataset image")
    paths = discover_histories(tmp_path)
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    result = create_visualizations(tmp_path, show=False, originals=False)
    assert len(result["manifest"]["training"]) == 2
    for row in result["manifest"]["training"]:
        assert row["epochs_recorded"] == 2
        assert row["peak_validation_epoch"] == 5
        assert row["first_epoch"] == 2
        assert row["last_epoch"] == 5
    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    with ZipFile(result["archive"]) as archive:
        assert all(name.startswith("results/training_visualization/") for name in archive.namelist())
        assert not any(name.endswith((".pt", "source.jpg")) for name in archive.namelist())
        assert sum(name.endswith("loss_curves.png") for name in archive.namelist()) == 2
        assert archive.testzip() is None


def test_missing_histories_are_reported_without_fabricated_curves(tmp_path):
    result = create_visualizations(tmp_path, show=False, originals=False)
    assert result["manifest"]["training"] == []
    assert result["manifest"]["warnings"]
    assert not list(result["output"].rglob("loss_curves.png"))
    manifest = json.loads((result["output"] / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["training"] == []


def kaggle_paths(tmp_path, monkeypatch):
    import scripts.kaggle_visualize as module
    working, inputs = tmp_path / "working", tmp_path / "input"
    working.mkdir()
    inputs.mkdir()
    monkeypatch.setattr(module, "KAGGLE_WORKING", working)
    monkeypatch.setattr(module, "KAGGLE_INPUT", inputs)
    return working, inputs


def test_kaggle_without_project_can_read_saved_input_history(tmp_path, monkeypatch):
    import scripts.kaggle_visualize as module
    working, inputs = kaggle_paths(tmp_path, monkeypatch)
    csv = inputs / "old-notebook-output/results/training/brand_baseline/results.csv"
    make_history(csv)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.chdir(empty)
    monkeypatch.delattr(module, "__file__")  # A pasted notebook cell has no __file__.
    assert find_project() == working.resolve()
    assert discover_histories(working) == [csv.resolve()]
    before = csv.read_bytes()
    result = create_visualizations(show=False, originals=False)
    assert len(result["manifest"]["training"]) == 1
    assert result["output"].is_relative_to(working)
    assert csv.read_bytes() == before


def test_input_project_outputs_redirect_to_working(tmp_path, monkeypatch):
    working, inputs = kaggle_paths(tmp_path, monkeypatch)
    csv = inputs / "saved-project/results/training/brand/results.csv"
    make_history(csv)
    result = create_visualizations(inputs / "saved-project", show=False, originals=False)
    assert result["output"].is_relative_to(working)
    assert not (inputs / "saved-project/results/training_visualization").exists()


def test_zip_only_restores_training_csv_with_safe_destinations(tmp_path, monkeypatch):
    working, inputs = kaggle_paths(tmp_path, monkeypatch)
    fixture = tmp_path / "fixture.csv"
    make_history(fixture, "defect")
    archive_path = inputs / "bottle-trained-models (1).zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("../../outside/results.csv", fixture.read_bytes())
        archive.writestr("models/defect_model/best.pt", b"unit-test bytes, never a checkpoint")
        archive.writestr("data/train/images/source.jpg", b"unit-test bytes, never an image")
    before = archive_path.read_bytes()
    result = create_visualizations(working, show=False, originals=False)
    assert len(result["manifest"]["training"]) == 1
    restored = result["manifest"]["restored_histories"]
    assert len(restored) == 1
    assert Path(restored[0]["restored_csv"]).is_relative_to(result["output"])
    assert not list(result["output"].rglob("*.pt"))
    assert not list(result["output"].rglob("*.jpg"))
    assert archive_path.read_bytes() == before
    assert not (tmp_path.parent / "outside").exists()


def test_saved_input_evaluations_are_found_separately(tmp_path, monkeypatch):
    from scripts.kaggle_visualize import discover_evaluations
    working, inputs = kaggle_paths(tmp_path, monkeypatch)
    expected = []
    for name in ("evaluation_one", "evaluation_two"):
        folder = inputs / "old-output" / name / "brand_test"
        folder.mkdir(parents=True)
        (folder / "metrics.json").write_text("{}")
        expected.append(folder.parent.resolve())
    assert discover_evaluations(working) == sorted(expected)


def test_recovery_cell_uses_legacy_plotter_with_explicit_writable_root(tmp_path):
    from scripts.kaggle_visualization_recovery import recover_visualizations
    working, inputs = tmp_path / "working", tmp_path / "input"
    working.mkdir()
    csv = inputs / "saved-output/results/training/brand/results.csv"
    make_history(csv)
    before = csv.read_bytes()
    calls = []
    recover_visualizations(lambda **kwargs: calls.append(kwargs), working, inputs)
    assert len(calls) == 1
    assert calls[0]["root"] == working
    assert calls[0]["history_dirs"] == [csv.resolve()]
    assert calls[0]["output_dir"].is_relative_to(working)
    assert csv.read_bytes() == before


def test_recovery_cell_can_use_zip_only_with_legacy_plotter(tmp_path):
    from scripts.kaggle_visualization_recovery import recover_visualizations
    working, inputs = tmp_path / "working", tmp_path / "input"
    working.mkdir()
    inputs.mkdir()
    fixture = tmp_path / "fixture.csv"
    make_history(fixture)
    with ZipFile(inputs / "bottle-trained-models.zip", "w") as archive:
        archive.writestr("../../results.csv", fixture.read_bytes())
        archive.writestr("weights/best.pt", b"unit-test fixture")
    calls = []
    recover_visualizations(lambda **kwargs: calls.append(kwargs), working, inputs)
    restored = calls[0]["history_dirs"][0]
    assert restored.is_relative_to(working)
    assert restored.read_bytes() == fixture.read_bytes()
    assert not list(working.rglob("*.pt"))


def test_recovery_without_sources_does_not_call_plotter(tmp_path):
    from scripts.kaggle_visualization_recovery import recover_visualizations
    working, inputs = tmp_path / "working", tmp_path / "input"
    working.mkdir()
    inputs.mkdir()
    def should_not_plot(**kwargs):
        pytest.fail("No source history or report exists")
    assert recover_visualizations(should_not_plot, working, inputs) == []
