from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone

from src.data_preparation import coverage_for
from src.image_processor import check_quality
from src.utils import DEFECTS, read_yaml, resolve


class InspectionPipeline:
    def __init__(self, brand_model, defect_model, config, coverage=None, calibration=None):
        self.brand_model, self.defect_model, self.config = brand_model, defect_model, dict(config)
        self.coverage = coverage if coverage is not None else read_yaml(resolve(config["coverage"]))
        self.calibration = calibration if calibration is not None else json.loads(resolve(config["calibration"]).read_text(encoding="utf-8"))
        if (self.calibration.get("calibrated") and self.calibration.get("source_split") == "valid"
                and self.calibration.get("brand_sha256") == brand_model.fingerprint
                and self.calibration.get("defect_sha256") == defect_model.fingerprint):
            for key in ("brand_threshold", "defect_threshold", "review_threshold"):
                self.config[key] = self.calibration[key]
        # Streamlit resources are shared across sessions. Serialize YOLO predictor access.
        self.lock = threading.RLock()

    def calibration_valid(self, brand_threshold, defect_threshold, review_threshold):
        c = self.calibration
        return bool(c.get("calibrated") and c.get("source_split") == "valid"
                    and c.get("brand_sha256") == self.brand_model.fingerprint
                    and c.get("defect_sha256") == self.defect_model.fingerprint
                    and all(abs(float(c.get(k, -1)) - v) < 1e-8 for k, v in
                            (("brand_threshold", brand_threshold), ("defect_threshold", defect_threshold), ("review_threshold", review_threshold))))

    def inspect(self, image, brand_threshold=None, defect_threshold=None,
                review_threshold=None, single_product_confirmed=False):
        start = time.perf_counter()
        bt = float(self.config["brand_threshold"] if brand_threshold is None else brand_threshold)
        dt = float(self.config["defect_threshold"] if defect_threshold is None else defect_threshold)
        rt = float(self.config["review_threshold"] if review_threshold is None else review_threshold)
        if not 0 <= bt <= 1 or not 0 <= rt <= dt <= 1:
            raise ValueError("Ngưỡng confidence phải trong [0,1], review_threshold <= defect_threshold.")
        quality = check_quality(image, self.config["quality"])
        result = {"inspection_id": uuid.uuid4().hex, "created_at": datetime.now(timezone.utc).isoformat(),
                  "brand": "unknown", "top_brand": "unknown", "brand_confidence": 0.0,
                  "brand_probabilities": {}, "defects": [], "candidates": [], "defect_count": 0,
                  "inspection_status": "REVIEW", "reasons": [], "quality": quality,
                  "single_product_confirmed": bool(single_product_confirmed),
                  "models_executed": False,
                  "brand_threshold": bt, "defect_threshold": dt, "review_threshold": rt}
        reasons = result["reasons"]
        if not quality["ok"]:
            reasons.extend(quality["reasons"])
        elif not single_product_confirmed:
            reasons.append("Cần xác nhận ảnh chỉ có một sản phẩm chính; nhiều sản phẩm cần tách ROI.")
        else:
            with self.lock:
                brand = self.brand_model.predict(image, bt)
                predictions = self.defect_model.predict(image, rt)
            result.update(brand=brand["brand"], top_brand=brand["top_brand"], brand_confidence=brand["confidence"],
                          brand_probabilities=brand["probabilities"], models_executed=True)
            high = [d for d in predictions if d["confidence"] >= dt]
            weak = [d for d in predictions if d["confidence"] < dt]
            result.update(defects=high, candidates=weak, defect_count=len(high))
            supported = coverage_for(self.coverage, brand["brand"])
            calibrated = self.calibration_valid(bt, dt, rt)
            if not brand["known"]:
                reasons.append("Thương hiệu chưa xác định; other_brand là lớp đã học, unknown là từ chối dự đoán.")
            elif not calibrated:
                reasons.append("Ngưỡng chưa được hiệu chỉnh trên validation cho đúng hai trọng số này.")
            elif any(d["name"] in supported for d in high):
                result["inspection_status"] = "FAIL"
                reasons.append("Phát hiện lỗi đáng tin cậy trong phạm vi thương hiệu đã kiểm chứng.")
            elif high:
                reasons.append("Phát hiện lỗi nhưng lớp lỗi chưa được kiểm chứng trên thương hiệu này.")
            elif weak:
                reasons.append("Có vùng nghi lỗi với confidence thấp; cần kiểm tra thủ công.")
            elif supported != set(DEFECTS):
                reasons.append("Chưa đủ bằng chứng annotation cho cả 5 loại lỗi trên thương hiệu này.")
            else:
                result["inspection_status"] = "PASS"
                reasons.append("Không phát hiện lỗi trong phạm vi 5 lớp đã kiểm chứng.")
        result["inference_time_ms"] = (time.perf_counter() - start) * 1000
        return result
