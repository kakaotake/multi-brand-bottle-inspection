from types import SimpleNamespace
import numpy as np
from PIL import Image
from ultralytics.cfg import get_cfg
from src.training import FullBottleClassificationTrainer, remove_optional_augmentations
import pandas as pd
import pytest
import yaml


def test_classifier_actual_dataset_has_no_crop_or_validation_augmentation(tmp_path):
    # Unit-test fixture only; never part of the user dataset or experimental metrics.
    for brand in ("a", "b"):
        directory=tmp_path/brand
        directory.mkdir()
        Image.fromarray(np.full((224,224,3),120,np.uint8)).save(directory/"fixture.png")
    trainer=FullBottleClassificationTrainer.__new__(FullBottleClassificationTrainer)
    trainer.args=get_cfg(overrides={"imgsz":224,"hsv_s":.08,"hsv_v":.1,"auto_augment":None,"erasing":0.,"cache":False})
    train=trainer.build_dataset(str(tmp_path),mode="train")
    val=trainer.build_dataset(str(tmp_path),mode="val")
    assert [type(t).__name__ for t in train.torch_transforms.transforms]==["Resize","ColorJitter","ToTensor"]
    assert [type(t).__name__ for t in val.torch_transforms.transforms]==["Resize","ToTensor"]
    assert tuple(val[0]["img"].shape)==(3,224,224)


def test_implicit_albumentations_removed_recursively():
    optional=type("Albumentations",(),{})()
    keep=type("LetterBox",(),{})()
    transforms=SimpleNamespace(transforms=[optional,SimpleNamespace(transforms=[keep,optional])])
    remove_optional_augmentations(transforms)
    assert len(transforms.transforms)==1
    assert transforms.transforms[0].transforms==[keep]


def test_training_requires_explicit_partial_annotation_acknowledgement(tmp_path,monkeypatch):
    import src.training as training
    from src.utils import DEFECTS
    directory=tmp_path/"detection"
    directory.mkdir()
    (directory/"data.yaml").write_text(yaml.safe_dump({"names":dict(enumerate(DEFECTS)),"nc":5}))
    pd.DataFrame({"brand":["lavie"]}).to_csv(tmp_path/"defect_manifest.csv",index=False)
    monkeypatch.setattr(training,"YOLO",lambda *a,**k: pytest.fail("Weights must not load before annotation preflight"))
    with pytest.raises(ValueError,match="allow_partial"):
        training.train_model("defect",directory,promote=False)
