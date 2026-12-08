import argparse
import json
import pandas as pd
from src.evaluation import calibrate, classification_predictions, evaluate_brand, evaluate_detection
from src.utils import load_config, read_yaml, resolve

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", default="datasets/prepared_v1")
    parser.add_argument("--data-root", default=load_config()["data_root"])
    parser.add_argument("--output", default="results/evaluation")
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--provisional", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    config = load_config()
    prepared, output = resolve(args.prepared), resolve(args.output)
    manifest = pd.read_csv(prepared / "defect_manifest.csv", keep_default_na=False)
    coverage = read_yaml(resolve(config["coverage"]))
    calibration = calibrate(resolve(config["brand_weights"]), resolve(config["defect_weights"]),
                            prepared / "classification", resolve(args.data_root), manifest, coverage,
                            output / "validation_calibration", args.device, provisional=args.provisional)
    print(calibration)
    if args.calibrate_only:
        return
    if not calibration.get("calibrated") and not args.provisional:
        print("Official test reporting blocked until annotation and split review are complete; use --provisional only for exploratory reporting.")
        return
    brand_predictions = classification_predictions(resolve(config["brand_weights"]), prepared / "classification", "test", args.device)
    print(evaluate_brand(brand_predictions, output / "brand_test", calibration["brand_threshold"]))
    if "defect_threshold" not in calibration or (not calibration.get("calibrated") and not args.provisional):
        print("Detection test evaluation blocked: complete validation calibration or explicitly request valid provisional calibration")
        return
    print(evaluate_detection(resolve(config["defect_weights"]), resolve(args.data_root), manifest, coverage,
                             output / "defect_test", threshold=calibration["defect_threshold"],
                             provisional=args.provisional, device=args.device))
    print("Review validation_calibration/calibration.json before copying it to configs/calibration.json")

if __name__ == "__main__":
    main()
