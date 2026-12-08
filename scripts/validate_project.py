import ast
import json
from pathlib import Path
import nbformat
from src.utils import BRANDS, DEFECTS, ROOT, load_config, read_yaml, resolve


def main():
    checked = 0
    for path in list((ROOT / "src").glob("*.py")) + list((ROOT / "pages").glob("*.py")) + list((ROOT / "scripts").glob("*.py")) + [ROOT/"app.py"]:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        checked += 1
    notebooks = sorted((ROOT/"notebooks").glob("*.ipynb"))
    assert {"01_data_exploration.ipynb", "02_data_preprocessing.ipynb", "03_train_brand_model.ipynb",
            "04_train_defect_model.ipynb", "05_model_evaluation.ipynb", "06_cross_brand_experiment.ipynb",
            "07_training_visualization.ipynb"}.issubset({p.name for p in notebooks})
    for path in notebooks:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        for i,cell in enumerate(nb.cells):
            if cell.cell_type=="code": ast.parse(cell.source,filename=f"{path.name}:cell{i}")
    config = load_config()
    assert config["brand_weights"]=="models/brand_model/best.pt"
    assert config["defect_weights"]=="models/defect_model/best.pt"
    assert read_yaml(ROOT/"configs/training.yaml")["brand"]["model"] in ("yolo11n-cls.pt","yolo11s-cls.pt")
    assert read_yaml(ROOT/"configs/training.yaml")["defect"]["model"] in ("yolo11n.pt","yolo11s.pt")
    assert set(read_yaml(resolve(config["coverage"]))["brands"])==set(BRANDS)
    calibration=json.loads(resolve(config["calibration"]).read_text(encoding="utf-8"))
    assert "calibrated" in calibration
    print(f"PASS: {checked} Python modules, {len(notebooks)} notebook schemas/cells, configurations and model paths")


if __name__ == "__main__": main()
