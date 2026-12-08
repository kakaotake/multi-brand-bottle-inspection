import argparse
import json
import cv2
import numpy as np
from src.brand_classifier import BrandClassifier
from src.defect_detector import DefectDetector
from src.evaluation import benchmark_pipeline
from src.inspection_pipeline import InspectionPipeline
from src.storage import InspectionStore
from src.video_processor import process_video
from src.utils import load_config, resolve, save_json

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", nargs="+")
    p.add_argument("--video")
    p.add_argument("--output", default="results/benchmark")
    args = p.parse_args()
    config = load_config()
    pipeline = InspectionPipeline(BrandClassifier(resolve(config["brand_weights"]), config["device"]),
                                  DefectDetector(resolve(config["defect_weights"]), config["device"]), config)
    options = {"single_product_confirmed": True}
    output = resolve(args.output)
    if args.images:
        images = [cv2.imdecode(np.fromfile(resolve(path), np.uint8), cv2.IMREAD_COLOR) for path in args.images]
        if any(im is None for im in images):
            raise ValueError("Invalid benchmark image")
        metrics = benchmark_pipeline(pipeline, images, options)
        save_json(output / "image_speed.json", metrics)
        print(metrics)
    if args.video:
        result = process_video(resolve(args.video), output / "video", pipeline, options)
        print(result["summary"])
    if not args.images and not args.video:
        p.error("Provide --images and/or --video. Browser camera speed is exported in saved camera results.")

if __name__ == "__main__":
    main()
