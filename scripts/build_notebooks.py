"""Rebuild the six core notebooks and the standalone training-visualization notebook."""
from pathlib import Path
import textwrap
import sys
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def md(text):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def code(text):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


BOOT = code('''
    import os, sys, json
    from pathlib import Path
    ROOT = Path(os.environ.get("PROJECT_ROOT", str(Path.cwd() if (Path.cwd()/"src").is_dir() else Path.cwd().parent))).resolve()
    assert (ROOT / "src").is_dir(), "Set PROJECT_ROOT to the extracted project directory"
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from src.utils import load_config, read_yaml, save_json, BRANDS, DEFECTS
    CONFIG = load_config()
    DATA_ROOT = Path(os.environ.get("DATA_ROOT", str((ROOT / CONFIG["data_root"]).resolve())))
    AUDIT = ROOT / "results/data_audit"
    SPLIT_DIR = ROOT / "results/resplit"
    PREPARED = Path(os.environ.get("PREPARED_ROOT", str(ROOT / "datasets/prepared_v1")))
    SEED = 42
    print("Project:", ROOT, "\\nData:", DATA_ROOT, "\\nPrepared:", PREPARED)
''')


def write(name, cells):
    notebook = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                                               "language_info": {"name": "python", "version": "3.11"}})
    target = ROOT / "notebooks" / name
    target.parent.mkdir(exist_ok=True)
    if "--preserve-outputs" in sys.argv and target.is_file():
        previous = nbf.read(target,as_version=4)
        notebook.metadata = previous.metadata
        lookup = {(cell.cell_type, cell.source):cell for cell in previous.cells}
        for cell in notebook.cells:
            key = (cell.cell_type, cell.source)
            if key in lookup:
                old=lookup[key]
                cell.id=old.id
                cell.metadata=old.metadata
                if cell.cell_type=="code":
                    cell.outputs=old.outputs
                    cell.execution_count=old.execution_count
    nbf.write(notebook, target)


def main():
    write("01_data_exploration.ipynb", [
        md('''# 01 · Khám phá bộ dữ liệu chai đa thương hiệu
        **Mục tiêu:** xác minh số liệu thật, cấu trúc nhãn, chất lượng ảnh, mất cân bằng và nguy cơ rò rỉ.
        Chỉ đọc `data/`; không sửa nhãn và không suy diễn ảnh rỗng nhãn là đạt chuẩn.
        Trên Kaggle: giải nén repository, cài `requirements.txt`, đặt `PROJECT_ROOT`, `DATA_ROOT` trước cell khởi tạo.
        Các biểu đồ ở notebook này là thống kê dữ liệu, không phải kết quả mô hình.'''), BOOT,
        code('''from src.data_audit import audit_dataset, load_manifest, source_layout, read_duplicate_candidates
source_layout(DATA_ROOT)
FORCE_AUDIT = False
if FORCE_AUDIT or not (AUDIT / "summary.json").is_file():
    audit_dataset(DATA_ROOT, AUDIT, phash_radius=4)
summary = json.loads((AUDIT / "summary.json").read_text(encoding="utf-8"))
display(summary)
manifest = load_manifest(AUDIT)
boxes = pd.read_csv(AUDIT / "boxes.csv")
issues = pd.read_csv(AUDIT / "issues.csv")
pairs = read_duplicate_candidates(AUDIT)'''),
        md("## Số ảnh, số vùng lỗi và số ảnh chứa từng lỗi\nĐếm Bounding Box và đếm ảnh là hai đại lượng khác nhau; một ảnh có thể có nhiều lỗi."),
        code('''brand_counts = pd.crosstab(manifest.split, manifest.brand).reindex(["train", "valid", "test"])
display(brand_counts)
brand_counts.plot.bar(stacked=True, figsize=(10,4), title="Original split / brand counts")
plt.show()
display(boxes.groupby(["split", "defect"]).size().unstack(fill_value=0))
display(boxes.drop_duplicates(["image", "defect"]).groupby(["split", "defect"]).size().unstack(fill_value=0))'''),
        code('''box_brand = boxes.groupby(["brand", "defect"]).size().unstack(fill_value=0).reindex(index=BRANDS, columns=DEFECTS, fill_value=0)
display(box_brand)
fig, ax = plt.subplots(figsize=(10,4))
im = ax.imshow(box_brand, cmap="YlGnBu")
ax.set_xticks(range(5), DEFECTS, rotation=25, ha="right")
ax.set_yticks(range(4), BRANDS)
for y in range(4):
    for x in range(5): ax.text(x,y,str(box_brand.iloc[y,x]),ha="center")
fig.colorbar(im, ax=ax); plt.show()'''),
        md("## Annotation thiếu hoặc chưa xác minh\nSố 0 trong ma trận chỉ có nghĩa chưa quan sát annotation cho cặp brand/lỗi. Việc xác minh đầy đủ phải có phạm vi và bằng chứng riêng."),
        code('''display(manifest.groupby(["split", "brand"]).agg(images=("image","size"),
    review_missing=("review_missing","sum"), valid_labels=("label_valid","sum"),
    boxes=("box_count","sum"), empty_labels=("box_count", lambda s: int((s==0).sum()))))
display(issues.head(40))
display(read_yaml(ROOT / CONFIG["coverage"]))
assert not (manifest.review_missing & manifest.defect_positive_eligible).any()'''),
        md("## Ảnh mẫu có Bounding Box gốc\nVẽ trên bản ảnh trong bộ nhớ; annotation trong `data/` được giữ nguyên."),
        code('''import cv2
sample = manifest[(manifest.box_count>0) & manifest.image_valid].groupby("brand").head(2)
fig, axes = plt.subplots(max(1,len(sample)), 1, figsize=(8, max(4,4*len(sample))))
for ax, row in zip(np.atleast_1d(axes), sample.itertuples()):
    image = cv2.imdecode(np.fromfile(DATA_ROOT / row.image, np.uint8), cv2.IMREAD_COLOR)
    h,w = image.shape[:2]
    for box in boxes[boxes.image==row.image].itertuples():
        p1=(int((box.x-box.w/2)*w),int((box.y-box.h/2)*h))
        p2=(int((box.x+box.w/2)*w),int((box.y+box.h/2)*h))
        cv2.rectangle(image,p1,p2,(0,180,255),2)
        cv2.putText(image,box.defect,p1,cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,220),1)
    ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)); ax.set_title(row.brand); ax.axis("off")
plt.tight_layout(); plt.show()'''),
        md("## Ảnh trùng và gần trùng giữa các tập\nSHA-256 tìm trùng tệp, hash pixel tìm trùng nội dung giải mã, pHash ≤ 4 tìm ứng viên gần trùng. Các biến thể `.rf` của cùng ảnh nguồn cũng phải cùng nhóm. pHash có thể ghép nhầm các chai giống nhau; rà soát trực quan trước khi điều chỉnh nhóm."),
        code('''display(pairs.groupby(["kind","cross_split"]).size().rename("candidate_pairs"))
if "confirmed_for_grouping" in pairs:
    display(pairs.groupby(["kind","confirmed_for_grouping","cross_split"]).size().rename("verified_group_pairs"))
display(pairs[pairs.cross_split].head(30))
display(manifest.groupby("duplicate_group").agg(images=("image","size"),splits=("split","nunique")).sort_values("images",ascending=False).head(20))'''),
        code('''candidates = pairs[pairs.cross_split & (pairs.kind=="phash_candidate")].head(4)
if len(candidates):
    from PIL import Image
    fig, axes = plt.subplots(len(candidates),2,figsize=(10,4*len(candidates)),squeeze=False)
    for axes_row, row in zip(axes,candidates.itertuples()):
        for ax, path in zip(axes_row,(row.a,row.b)):
            with Image.open(DATA_ROOT/path) as image: ax.imshow(image.copy())
            ax.set_title(f"pHash distance {row.distance}"); ax.axis("off")
    plt.tight_layout(); plt.show()'''),
        md("## Mất cân bằng và khác biệt nguồn\nDùng nhãn thương hiệu như chỉ báo nguồn vì dữ liệu không có metadata nguồn/thiết bị độc lập. Khác biệt không được diễn giải thành quan hệ nhân quả."),
        code('''counts = manifest.brand.value_counts()
display(pd.DataFrame({"images":counts,"fraction":counts/counts.sum(),"inverse_frequency":counts.max()/counts}))
display(manifest.groupby("brand")[["width","height","brightness","blur","box_count"]].agg(["mean","std","min","max"]))
fig, axes = plt.subplots(1,3,figsize=(15,4))
for ax,col in zip(axes,["brightness","blur","box_count"]):
    manifest.boxplot(column=col,by="brand",ax=ax,rot=25)
plt.suptitle("Observed source differences"); plt.tight_layout(); plt.show()
display(boxes.groupby("defect")[["w","h"]].describe())'''),
        md("## Nhận xét dựa trên dữ liệu\nCell sau tự ghi các quan sát kiểm chứng được. Cần đọc các bảng cụ thể để phân tích nguyên nhân thiếu nhãn và sai khác miền dữ liệu."),
        code('''observations = {
    "verified_total": len(manifest),
    "matches_user_counts": summary["matches_provided_statistics"],
    "original_test_missing_brands": sorted(set(BRANDS)-set(manifest.loc[manifest.split=="test","brand"])),
    "review_list_count": int(manifest.review_missing.sum()),
    "empty_annotations_not_clean": int((manifest.box_count==0).sum()),
    "brand_imbalance_max_min": float(counts.max()/counts.min()),
    "unobserved_brand_defect_pairs_not_proven_absent": [(b,d) for b in BRANDS for d in DEFECTS if box_brand.loc[b,d]==0]
}
display(observations)
save_json(AUDIT / "observations.json", observations)''')
    ])
    write("02_data_preprocessing.ipynb", [
        md('''# 02 · Tiền xử lý và chia lại 80/10/10
        Giữ nguyên dữ liệu gốc. Chia theo nhóm ảnh nguồn/trùng/gần trùng, phân tầng thương hiệu với seed 42.
        Tỷ lệ được tối ưu ở cấp nhóm nên có thể xấp xỉ 80/10/10. Mỗi brand cần ít nhất ba nhóm độc lập.
        Loại bản trùng pixel; giữ các ảnh biến thể khác nhau trong cùng một split. Không dùng kết quả model để quyết định chia tập.'''), BOOT,
        code('''from src.data_audit import load_manifest, read_duplicate_candidates
from src.data_split import grouped_resplit
from src.data_preparation import prepare_datasets, validate_existing_prepared
original = load_manifest(AUDIT)
candidate_pairs=read_duplicate_candidates(AUDIT)
split_manifest, split_report = grouped_resplit(original, SPLIT_DIR, seed=SEED, candidate_pairs=candidate_pairs)
display(split_report)
display(pd.crosstab(split_manifest.split, split_manifest.brand))'''),
        code('''eligible = split_manifest[split_manifest.brand_eligible]
assert eligible.groupby("duplicate_group").split.nunique().max()==1
assert all(set(eligible.loc[eligible.split==s,"brand"])==set(BRANDS) for s in ["train","valid","test"])
assert not (split_manifest.review_missing & split_manifest.defect_positive_eligible).any()
display(eligible.groupby(["brand","split"]).size().unstack(fill_value=0))
display(eligible.groupby(["brand","split"]).size().groupby(level=0).transform(lambda s:s/s.sum()).unstack())'''),
        md("## Chuyển cấu trúc cho hai mô hình\nClassifier: pad vuông giữ toàn bộ chai rồi resize 224; detector: sao chép nguyên ảnh và nhãn hợp lệ. Ảnh rỗng nhãn chỉ được dùng khi có bằng chứng negative đã xác minh. 94 ảnh thuộc review list luôn bị loại khỏi detector."),
        code('''if not PREPARED.exists() or not any(PREPARED.iterdir()):
    report = prepare_datasets(DATA_ROOT,SPLIT_DIR,PREPARED,ROOT/CONFIG["coverage"])
else:
    report = validate_existing_prepared(PREPARED,SPLIT_DIR,ROOT/CONFIG["coverage"])
    print("Using existing prepared version. Choose a new PREPARED_ROOT after changing audit/coverage.")
display(report)
brand_manifest=pd.read_csv(PREPARED/"brand_manifest.csv")
defect_manifest=pd.read_csv(PREPARED/"defect_manifest.csv")
assert not defect_manifest.review_missing.any()
assert (defect_manifest.box_count>0).all() or any(read_yaml(ROOT/CONFIG["coverage"])["brands"][b]["verified_negative_images"] for b in BRANDS)'''),
        md("## Augmentation chỉ trên train\nKhông flip, rotation, crop, mosaic, mixup, erasing hay biến dạng hình học. Trainer classifier dùng Resize + ColorJitter nhẹ; detector tắt Albumentations ngầm định trên Kaggle. Validation/test chỉ letterbox/resize xác định."),
        code('''display(read_yaml(ROOT/"configs/training.yaml"))
from PIL import Image, ImageEnhance
sample=next((PREPARED/"classification/train/lavie").glob("*.png"))
with Image.open(sample) as im:
    original_image=im.copy()
    preview=ImageEnhance.Brightness(original_image).enhance(1.08)
fig,axes=plt.subplots(1,2,figsize=(8,4))
axes[0].imshow(original_image); axes[0].set_title("Prepared original")
axes[1].imshow(preview); axes[1].set_title("Train brightness preview only")
for ax in axes: ax.axis("off")
plt.show()'''),
        md("## Mất cân bằng\nBaseline dùng phân bố gốc. Notebook 06 so sánh oversampling chỉ trên train theo thương hiệu và theo lớp lỗi hiếm, cùng split, model, epoch và seed. Không cân bằng lại validation/test."),
        code('''display(defect_manifest.groupby(["split","brand"]).size().unstack(fill_value=0))
print("Ready:", PREPARED/"classification", PREPARED/"detection/data.yaml")''')
    ])
    write("03_train_brand_model.ipynb", [
        md('''# 03 · Huấn luyện YOLO11n-cls với Transfer Learning
        Chạy notebook 01–02 trước. Kaggle: bật GPU T4/P100 và Internet để tải trọng số ImageNet gốc lần đầu.
        Không có GPU vẫn chạy được CPU nhưng chậm. Không có số liệu huấn luyện được tạo sẵn.'''), BOOT,
        code('''import torch
from src.training import train_model, plot_training_history
print("PyTorch",torch.__version__,"CUDA",torch.cuda.is_available())
display(read_yaml(ROOT/"configs/training.yaml"))
display(pd.read_csv(PREPARED/"brand_manifest.csv").groupby(["split","brand"]).size().unstack(fill_value=0))'''),
        md("## Huấn luyện thực tế\nĐặt `RUN_TRAINING=True`. `train_model` nạp `yolo11n-cls.pt`, thay head 4 lớp, train trên train và early stopping theo validation. Không đọc test để chọn hyperparameter."),
        code('''RUN_TRAINING = False
EPOCHS = 60
if RUN_TRAINING:
    best = train_model("brand",PREPARED/"classification",epochs=EPOCHS)
    print("Best weights:",best)
else:
    print("Training not run. Set RUN_TRAINING=True on your training machine.")'''),
        code('''histories=sorted((ROOT/"results/training").glob("brand_baseline*/results.csv"))
if histories:
    plot_training_history(histories[-1]); plt.show()
    display(pd.read_csv(histories[-1]).tail())
else:
    print("No real training history yet.")'''),
        md("## Lưu mô hình và tên lớp\nTrọng số tốt nhất được sao chép vào `models/brand_model/best.pt`; sidecar JSON lưu seed, args, phiên bản và SHA-256. Không giả định ID lớp alphabetical trùng thứ tự brands.yaml: suy luận luôn dùng model.names."),
        code('''weights=ROOT/"models/brand_model/best.pt"
if weights.is_file():
    from ultralytics import YOLO
    model=YOLO(str(weights))
    print(model.names)
    assert set(model.names.values())==set(BRANDS)
    display(json.loads(weights.with_suffix(".json").read_text(encoding="utf-8")))
else:
    print("No trained brand weights supplied.")'''),
        md("## Unknown và other_brand\nother_brand có 100 ảnh gán nhãn, là lớp supervised thứ tư. unknown chỉ xuất hiện khi max-softmax dưới ngưỡng validation. Độ tin cậy cao vẫn có thể sai trên OOD; notebook 06 đánh giá proxy leave-one-brand-out. Không báo cáo khả năng phát hiện mọi brand chưa từng thấy khi chưa có dữ liệu OOD độc lập.")
    ])
    write("04_train_defect_model.ipynb", [
        md('''# 04 · Huấn luyện YOLO11n phát hiện lỗi đa nhãn
        Một ảnh có thể có nhiều Bounding Box của nhiều lớp. Dùng nhãn YOLO gốc hợp lệ sau lọc; không thêm negative giả.
        Nếu chưa xác minh annotation đầy đủ, mô hình và metric chỉ dùng để thăm dò.'''), BOOT,
        code('''from src.training import train_model, plot_training_history
from src.data_preparation import coverage_for
coverage=read_yaml(ROOT/CONFIG["coverage"])
display({b:sorted(coverage_for(coverage,b)) for b in BRANDS})
det_manifest=pd.read_csv(PREPARED/"defect_manifest.csv")
assert not det_manifest.review_missing.any()
display(det_manifest.groupby(["split","brand"]).size().unstack(fill_value=0))
display(read_yaml(PREPARED/"detection/data.yaml"))'''),
        md("## Huấn luyện thật\nBật hai cờ sau khi hiểu ảnh hưởng nhãn không đầy đủ. Model nạp `yolo11n.pt` COCO rồi học 5 lớp lỗi. Các phép thay đổi hình học làm mất nắp hoặc đổi bản chất lỗi đã tắt."),
        code('''RUN_TRAINING=False
ACKNOWLEDGE_PARTIAL_LABELS=False
EPOCHS=60
if RUN_TRAINING:
    incomplete=[b for b in det_manifest.brand.unique() if coverage_for(coverage,b)!=set(DEFECTS)]
    assert not incomplete or ACKNOWLEDGE_PARTIAL_LABELS, f"Review annotation completeness first: {incomplete}"
    best=train_model("defect",PREPARED/"detection",epochs=EPOCHS,allow_partial=ACKNOWLEDGE_PARTIAL_LABELS)
    print(best)
else:
    print("Training not run; no trained metrics are asserted.")'''),
        code('''histories=sorted((ROOT/"results/training").glob("defect_baseline*/results.csv"))
if histories:
    plot_training_history(histories[-1]); plt.show()
    display(pd.read_csv(histories[-1]).tail())
else:
    print("No training history available.")'''),
        md("## Các điều kiện trước đánh giá\nKiểm tra đủ lớp ở train/validation; đánh giá chính thức yêu cầu bằng chứng nhãn đầy đủ trên các thương hiệu liên quan. Nhãn positive cho một lớp không chứng minh rằng mọi lỗi cùng lớp đã được gán nhãn."),
        code('''from src.data_audit import parse_boxes
counts={split:np.zeros(5,dtype=int) for split in ["train","valid","test"]}
for row in det_manifest.itertuples():
    boxes, errors=parse_boxes(DATA_ROOT/row.label)
    assert not errors
    for cls,*_ in boxes: counts[row.split][cls]+=1
display(pd.DataFrame(counts,index=DEFECTS))
print("Trained deployment path:",ROOT/"models/defect_model/best.pt")''')
    ])
    write("05_model_evaluation.ipynb", [
        md('''# 05 · Hiệu chỉnh validation và đánh giá test
        **Thứ tự cố định:** train → validation chọn ngưỡng → khóa cấu hình → test báo cáo.
        Không dùng test để chọn ngưỡng, kiến trúc, augmentation hoặc checkpoint. Chạy lại vào thư mục kết quả mới nếu thay thí nghiệm.
        Các cell đánh giá chỉ chạy khi có trọng số thật.'''), BOOT,
        code('''from src.evaluation import *
from src.data_preparation import coverage_for
BW=ROOT/"models/brand_model/best.pt"
DW=ROOT/"models/defect_model/best.pt"
OUT=ROOT/"results/evaluation"
RUN_EVALUATION=False
PROVISIONAL=False
coverage=read_yaml(ROOT/CONFIG["coverage"])
manifest=pd.read_csv(PREPARED/"defect_manifest.csv")
ready=RUN_EVALUATION and BW.is_file() and DW.is_file()
print("Ready:",ready)
display({b:sorted(coverage_for(coverage,b)) for b in BRANDS})'''),
        md("## Chọn ngưỡng trên validation\nClassifier chọn coverage lớn nhất đạt selective precision ≥ 0.95 với ít nhất 5 mẫu được chấp nhận. Đây chưa phải kiểm chứng OOD. Detector chọn macro F1 tại IoU 0.5 trên brand validation đủ nhãn. Thiếu coverage sẽ trả artifact `calibrated:false` và chặn PASS."),
        code('''if ready:
    calibration=calibrate(BW,DW,PREPARED/"classification",DATA_ROOT,manifest,coverage,OUT/"validation_calibration",provisional=PROVISIONAL)
    display(calibration)
    if calibration.get("calibrated"):
        print("After review, copy",OUT/"validation_calibration/calibration.json","to configs/calibration.json")
else:
    calibration=None
    print("Set RUN_EVALUATION=True after training. No metric fabricated.")'''),
        md("## Classifier: closed-set và selective prediction\nBáo cáo accuracy, precision/recall macro, macro F1, weighted F1, confusion matrix, coverage và accuracy của mẫu được chấp nhận. Liệt kê các lớp thiếu trong test nếu có."),
        code('''if ready and calibration and (calibration.get("calibrated") or PROVISIONAL):
    brand_test=classification_predictions(BW,PREPARED/"classification","test")
    brand_report=evaluate_brand(brand_test,OUT/"brand_test",calibration["brand_threshold"])
    display(brand_report)
    display(brand_test[brand_test.true!=brand_test.pred].sort_values("confidence",ascending=False).head(20))'''),
        md("## Detector: mAP và metric tại ngưỡng vận hành\nUltralytics tính mAP@50, mAP@50–95, PR và confusion matrix với conf=0.001. P/R/F1 tại ngưỡng validation được tính riêng bằng matching class-aware một-một IoU 0.5. Báo cáo mỗi lớp, mỗi brand có annotation đầy đủ. `PROVISIONAL=True` cho phép đánh giá nhãn chưa đầy đủ nhưng gắn cờ và không kích hoạt PASS."),
        code('''if ready and calibration and "defect_threshold" in calibration and (calibration.get("calibrated") or PROVISIONAL):
    defect_report=evaluate_detection(DW,DATA_ROOT,manifest,coverage,OUT/"defect_test",
        split="test",threshold=calibration["defect_threshold"],provisional=PROVISIONAL)
    display(defect_report)
else:
    print("Strict detection evaluation requires complete annotation validation evidence.")'''),
        code('''from PIL import Image
plots=list(OUT.glob("defect_test/**/*PR_curve.png"))+list(OUT.glob("defect_test/**/confusion_matrix.png"))
for path in plots[:6]:
    display(Image.open(path))'''),
        md("## Phân tích sai dựa trên ảnh thật\nLấy mẫu FP/FN và lỗi phân loại có confidence cao. Xem ảnh, nhãn thật và prediction rồi ghi nguyên nhân quan sát được: mờ, che khuất, nhãn thiếu, miền ảnh khác. Không khẳng định nguyên nhân chỉ từ metric."),
        code('''errors_path=OUT/"defect_test/errors.csv"
if errors_path.is_file():
    errors=pd.read_csv(errors_path).sort_values(["fn","fp"],ascending=False)
    display(errors.head(20))
    records=json.loads((OUT/"defect_test/records.json").read_text(encoding="utf-8"))
    from src.image_processor import annotate
    import cv2
    sample_names=set(errors.head(6).image)
    for row in [r for r in records if r["image"] in sample_names]:
        image=cv2.imdecode(np.fromfile(DATA_ROOT/row["image"],np.uint8),cv2.IMREAD_COLOR)
        h,w=image.shape[:2]
        for box in row["truth"]:
            x1,y1,x2,y2=map(int,box["bbox"])
            cv2.rectangle(image,(x1,y1),(x2,y2),(0,180,0),2)
        for box in row["predictions"]:
            if box["confidence"]>=calibration.get("defect_threshold",.5):
                x1,y1,x2,y2=map(int,box["bbox"])
                cv2.rectangle(image,(x1,y1),(x2,y2),(0,0,220),2)
        plt.figure(figsize=(7,5)); plt.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        plt.title(row["image"]+" | green=GT red=prediction",fontsize=8); plt.axis("off"); plt.show()
    review=errors.head(30).copy()
    review["observed_cause"]=""; review["evidence_notes"]=""
    review.to_csv(OUT/"error_analysis_to_review.csv",index=False)'''),
        md("## Tốc độ ảnh, video và camera\nWarmup rồi đo p50/p95/mean và FPS thực trên thiết bị. Camera báo FPS frame xử lý và FPS suy luận; không đồng nhất với FPS camera nguồn. Video benchmark bao gồm đọc/ghi và chuyển mã, báo riêng với inference latency."),
        code('''RUN_BENCHMARK=False
if ready and RUN_BENCHMARK:
    from src.brand_classifier import BrandClassifier
    from src.defect_detector import DefectDetector
    from src.inspection_pipeline import InspectionPipeline
    import cv2
    pipeline=InspectionPipeline(BrandClassifier(BW),DefectDetector(DW),CONFIG)
    paths=manifest[manifest.split=="test"].head(30).image
    images=[cv2.imdecode(np.fromfile(DATA_ROOT/p,np.uint8),cv2.IMREAD_COLOR) for p in paths]
    speed=benchmark_pipeline(pipeline,images,{"single_product_confirmed":True})
    save_json(OUT/"image_speed.json",speed); display(speed)
# Video: python -m scripts.benchmark --video path/to/video.mp4
# Camera: enable saving on the browser camera page, export CSV with FPS fields.''')
    ])
    write("06_cross_brand_experiment.ipynb", [
        md('''# 06 · Thực nghiệm tổng quát hóa và ablation
        So sánh trên cùng split theo nhóm 80/10/10 và cùng seed. Không thay annotation gốc.
        Với detector, chỉ dùng giao các lớp có annotation **đầy đủ và có bằng chứng trên cả ba brand** để so sánh đơn/đa thương hiệu cùng phạm vi lớp.
        Thiếu bằng chứng trả trạng thái blocked; không thay số liệu bị thiếu bằng 0.'''), BOOT,
        code('''from src.experiments import experiment_plan, run_cross_brand, run_unknown_experiments
coverage=read_yaml(ROOT/CONFIG["coverage"])
plans=experiment_plan(coverage)
display(pd.DataFrame(plans))
save_json(ROOT/"results/experiments/plan.json",plans)'''),
        md("## Các cấu hình so sánh\n9 thí nghiệm đơn thương hiệu (train A → test B, gồm within-brand), 3 thí nghiệm train hai → test brand còn lại, 3 baseline đa brand, 3 không augmentation, 3 cân bằng train theo brand và 3 cân bằng theo lớp lỗi. Tất cả dùng validation của các brand train để chọn ngưỡng; test target chỉ dùng báo cáo."),
        code('''RUN_CROSS_BRAND=False
SEEDS=(42,123,2026)
if RUN_CROSS_BRAND:
    manifest=pd.read_csv(PREPARED/"defect_manifest.csv")
    comparison=run_cross_brand(DATA_ROOT,manifest,coverage,ROOT/"results/experiments/cross_brand",
                              epochs=60,seeds=SEEDS)
    display(comparison)
else:
    print("Plan prepared. Enable RUN_CROSS_BRAND after manual annotation verification.")'''),
        md("## Unknown Brand: leave-one-brand-out\nHuấn luyện classifier phụ chỉ với 3 lớp, giữ hẳn brand thứ tư ngoài train. Chọn ngưỡng bằng known-validation + heldout-validation, báo cáo AUROC, unknown rejection recall, false acceptance và known acceptance trên test độc lập. Lặp cả 4 brand. Đây là proxy OOD; không biến other_brand thành unknown trong model chính 4 lớp."),
        code('''RUN_UNKNOWN=False
if RUN_UNKNOWN:
    unknown_comparison=run_unknown_experiments(PREPARED/"classification",ROOT/"results/experiments/unknown",epochs=60)
    display(unknown_comparison)
else:
    print("No actual unknown-brand result until auxiliary classifiers have been trained.")'''),
        md("## Tổng hợp và độ biến thiên\nBảng chỉ đọc kết quả đã chạy. Báo mean ± std qua seed, lớp thực sự được so sánh, số ảnh/brand và số nhóm độc lập. Những cấu hình bị chặn không đưa vào trung bình."),
        code('''path=ROOT/"results/experiments/cross_brand/comparison.csv"
if path.is_file():
    comparison=pd.read_csv(path)
    display(comparison)
    completed=comparison[comparison.status=="completed"]
    metric_columns=[c for c in completed if c.startswith("metrics/")]
    if len(completed) and metric_columns:
        summary=completed.groupby("name")[metric_columns].agg(["mean","std"])
        display(summary)
        summary.to_csv(path.parent/"mean_std_by_experiment.csv")
        completed.boxplot(column=metric_columns[-1],by="name",figsize=(16,5),rot=90)
        plt.tight_layout(); plt.show()
else:
    print("No completed experimental metrics. See plan.json for prerequisites.")'''),
        md("## Thảo luận cần hoàn thành sau khi chạy\nĐối chiếu single→same, single→other, two→heldout và multi→same target. Chỉ diễn giải khi cùng lớp lỗi và cùng test. Kiểm tra chênh lệch seed trước khi nói augmentation/cân bằng cải thiện. Liên hệ FP/FN với ảnh sai và khác biệt nguồn đã đo ở notebook 01. Với mỗi nhận xét, dẫn tên bảng/ảnh cụ thể; không viết kết luận thắng/thua trước khi có kết quả.")
    ])
    visualizer_source = (ROOT / "scripts/kaggle_visualize.py").read_text(encoding="utf-8")
    visualizer_source = visualizer_source.rsplit('\nif __name__ == "__main__":', 1)[0]
    write("07_training_visualization.ipynb", [
        md('''# 07 · Trực quan hóa kết quả huấn luyện đã lưu
        Dùng tiếp trong **notebook Kaggle cũ**, sau cell train: mở `scripts/kaggle_visualize.py`,
        sao chép toàn bộ nội dung vào một Code cell mới rồi chạy cell đó. Không cần upload lại dự án hoặc train lại.

        Notebook này chứa cùng mã tự chạy độc lập nếu muốn mở riêng. Chỉ dùng Pandas, NumPy,
        Matplotlib và IPython đã có trong môi trường. Không cài lại PyTorch/Ultralytics hoặc yêu cầu GPU/Internet.

        Vẽ loss train/validation, chỉ số validation theo epoch cho cả classifier và detector,
        learning rate, thời gian train; đọc các báo cáo test đã lưu để vẽ AP/P/R/F1 theo lớp,
        ma trận brand × lỗi và hiển thị confusion matrix/PR curve gốc nếu có.
        Mỗi run được giữ riêng; không tạo số liệu khi thiếu file.'''),
        code(visualizer_source),
        md('''## Chạy trên kết quả cũ
        Cấu hình mặc định tự tìm `/kaggle/working/multi-brand-bottle-inspection` hoặc dự án trên máy.
        Trên Kaggle, mã còn tìm lịch sử/báo cáo trong Working và Input/Saved Output;
        khi chỉ còn `bottle-trained-models*.zip` thì lấy riêng CSV để vẽ. Không cần có lại toàn bộ dự án.
        Nếu khôi phục CSV từ Saved Output/ZIP, đặt `HISTORY_DIRS` thành các thư mục chứa `results.csv`.
        Có nhiều run thì vẽ tất cả riêng biệt, không tự chọn run mới nhất hay trộn lịch sử.

        Bật `SHOW_ORIGINAL_PLOTS=True` để hiển thị thêm các PNG/JPG đã được Ultralytics lưu.
        Cell dưới mặc định tắt phần ảnh gốc để output notebook gọn hơn; các biểu đồ mới vẫn hiển thị đầy đủ.
        Những chỉ số thiếu trong CSV, chẳng hạn train accuracy, sẽ không được suy đoán.'''),
        code('''PROJECT_ROOT = None
HISTORY_DIRS = []
EVALUATION_DIR = None
OUTPUT_DIR = None
SHOW_ORIGINAL_PLOTS = False
visualization_result = main()'''),
        md('''## Tải và sử dụng kết quả
        Cell trên in đường dẫn ZIP. Tải qua bảng **Output/Files** của Kaggle hoặc liên kết file nếu trình duyệt hỗ trợ.
        Giải nén ZIP **vào thư mục gốc `multi-brand-bottle-inspection`**: file bên trong đã có tiền tố
        `results/training_visualization/<timestamp>/`. Không tạo thêm một thư mục results lồng nhau.

        Nếu không còn `results/training/*/results.csv`, lấy lại từ Saved Output hoặc `bottle-trained-models.zip`.
        Hai checkpoint hiện tại có trường `train_results` chứa lịch sử thật (13 epoch brand, 35 epoch defect).
        Có thể xuất lại bằng `python -m scripts.recover_training_history` khi CSV đã mất;
        gói `bottle-trained-models-history-recovered.zip` dùng được với cell khôi phục trên Kaggle.
        Checkpoint không có trường này và metric tổng kết đơn lẻ không đủ để dựng lại đường cong cũ.
        Việc vẽ biểu đồ không thay `configs/calibration.json` và không tự mở PASS; các báo cáo hiện vẫn thăm dò.'''),
    ])
    print("Wrote seven notebooks (six core + training visualization)")


if __name__ == "__main__":
    main()
