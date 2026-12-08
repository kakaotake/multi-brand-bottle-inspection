"""Paste this entire file into ONE Code cell after training in the existing Kaggle notebook.

Reads existing CSV/JSON/images only. No training, inference, package installation or downloads.
"""
from pathlib import Path
from datetime import datetime
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Leave these settings unchanged for the existing bottle-inspection Kaggle notebook.
PROJECT_ROOT = None             # Example: "/kaggle/working/multi-brand-bottle-inspection"
HISTORY_DIRS = []                # Optional: directories/results.csv restored from a saved Kaggle Output.
EVALUATION_DIR = None            # Optional: exact directory containing brand_test/ or defect_test/.
OUTPUT_DIR = None                # Default: PROJECT_ROOT/results/training_visualization/<timestamp>.
SHOW_ORIGINAL_PLOTS = True
MAX_SAMPLE_IMAGES = 4
KAGGLE_WORKING = Path("/kaggle/working")
KAGGLE_INPUT = Path("/kaggle/input")

LABELS = {
    "metrics/accuracy_top1": "Accuracy top-1 (validation)",
    "metrics/precision(B)": "Precision (validation)",
    "metrics/recall(B)": "Recall (validation)",
    "metrics/mAP50(B)": "mAP@50 (validation)",
    "metrics/mAP50-95(B)": "mAP@50–95 (validation)",
}
ORIGINAL_PLOTS = (
    "results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
    "BoxPR_curve.png", "BoxF1_curve.png", "BoxP_curve.png", "BoxR_curve.png",
    "PR_curve.png", "F1_curve.png", "P_curve.png", "R_curve.png",
)


def find_project(root=None):
    if root is not None:
        candidate = Path(root).expanduser().resolve()
        if not candidate.is_dir():
            raise FileNotFoundError(f"Không tìm thấy dự án: {candidate}")
        return candidate
    candidates = [KAGGLE_WORKING / "multi-brand-bottle-inspection", Path.cwd(), Path.cwd().parent]
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parents[1])
    for candidate in candidates:
        if (candidate / "configs/app.yaml").is_file() or (candidate / "results/training").is_dir():
            return candidate.resolve()
    # A saved Kaggle Output can contain only results, without the original project/configs.
    if KAGGLE_WORKING.is_dir():
        return KAGGLE_WORKING.resolve()
    raise FileNotFoundError(
        "Chưa tìm thấy thư mục dự án. Đặt PROJECT_ROOT ở đầu cell thành đường dẫn dự án cũ; "
        "không chạy lại cell train chỉ để xem biểu đồ."
    )


def read_history(path):
    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip()
    if frame.columns.duplicated().any() or "epoch" not in frame:
        raise ValueError("results.csv phải có tên cột duy nhất và cột epoch")
    for column in frame:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    if frame.empty or frame.epoch.isna().any() or frame.epoch.duplicated().any():
        raise ValueError("Lịch sử rỗng hoặc epoch bị thiếu/trùng; không tự gộp hay nội suy")
    if (frame.epoch < 0).any() or (frame.epoch % 1 != 0).any():
        raise ValueError("Epoch phải là số nguyên không âm")
    if "metrics/accuracy_top1" in frame:
        task = "brand"
    elif any(c in frame for c in ("train/box_loss", "metrics/mAP50(B)", "metrics/mAP50-95(B)")):
        task = "defect"
    else:
        raise ValueError("Không nhận diện được lịch sử Classification/Detection YOLO")
    return task, frame.sort_values("epoch").reset_index(drop=True)


def discover_histories(root, extra=()):
    locations = [root / "results/training", root / "runs"] + [Path(p).expanduser() for p in extra]
    if KAGGLE_WORKING.is_dir():
        locations.extend(p for p in (KAGGLE_WORKING, KAGGLE_INPUT) if p.is_dir())
    paths = set()
    for location in locations:
        if location.is_file() and location.name == "results.csv":
            paths.add(location.resolve())
        elif location.is_dir():
            paths.update(p.resolve() for p in location.rglob("results.csv"))
    return sorted(paths)


def restore_history_archives(output):
    """Restore only training CSVs, never weights/data or arbitrary ZIP member paths."""
    paths, sources = [], []
    archives = sorted({p.resolve() for folder in (KAGGLE_WORKING, KAGGLE_INPUT) if folder.is_dir()
                       for p in folder.rglob("bottle-trained-models*.zip")})
    for archive_index, archive_path in enumerate(archives, 1):
        with ZipFile(archive_path) as archive:
            for index, member in enumerate(archive.infolist(), 1):
                if member.is_dir() or Path(member.filename).name != "results.csv":
                    continue
                # Destination names are generated locally, independent of paths inside the ZIP.
                target = output / "restored_histories" / f"archive_{archive_index:02d}_run_{index:03d}" / "results.source.csv"
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)
                paths.append(target)
                sources.append({"archive": str(archive_path), "member": member.filename, "restored_csv": str(target)})
    return paths, sources


def discover_evaluations(root, explicit=None):
    if explicit:
        locations = [Path(explicit).expanduser().resolve()]
    else:
        locations = [p for p in (root / "results").glob("evaluation*") if p.is_dir()]
        if KAGGLE_WORKING.is_dir():
            for folder in (KAGGLE_WORKING, KAGGLE_INPUT):
                if folder.is_dir():
                    locations.extend(p.parent.parent for p in folder.rglob("metrics.json")
                                     if p.parent.name in ("brand_test", "defect_test"))
    return sorted({p.resolve() for p in locations})


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_table(frame, path, show):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    if show:
        try:
            from IPython.display import display
            display(frame)
        except ImportError:
            print(frame.to_string(index=False))


def save_figure(fig, path, show):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def draw_lines(ax, frame, columns, percentage=False):
    plotted = False
    for column in columns:
        if column in frame and frame[column].notna().any():
            ax.plot(frame.epoch, frame[column] * (100 if percentage else 1),
                    label=LABELS.get(column, column), linewidth=1.8)
            plotted = True
    ax.set_xlabel("Epoch (đọc từ results.csv)")
    ax.grid(alpha=.25)
    if plotted:
        ax.legend(fontsize=9)
    else:
        ax.text(.5, .5, "Không có cột dữ liệu tương ứng", ha="center", transform=ax.transAxes)
    return plotted


def copy_original_plots(source, destination, show, sample_limit=0):
    from IPython.display import Image, display
    names = [source / name for name in ORIGINAL_PLOTS if (source / name).is_file()]
    if sample_limit:
        names += sorted(source.glob("val_batch*_pred.jpg"))[:sample_limit]
    for path in names:
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination / path.name)
        if show:
            print("Biểu đồ/ảnh đã lưu từ lần chạy trước:", path)
            display(Image(filename=str(path), width=1000))
    return len(names)


def plot_training(csv_path, destination, show=True, originals=True):
    task, frame = read_history(csv_path)
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csv_path, destination / "results.source.csv")
    print(f"\nHUẤN LUYỆN {task.upper()} · {csv_path.parent.name} · {len(frame)} epoch đã ghi nhận")
    save_table(frame.tail(5), destination / "last_epochs.csv", show)
    groups = [("Loss phân loại", ("train/loss", "val/loss"))] if task == "brand" else [
        ("Box loss", ("train/box_loss", "val/box_loss")),
        ("Classification loss", ("train/cls_loss", "val/cls_loss")),
        ("DFL loss", ("train/dfl_loss", "val/dfl_loss")),
    ]
    fig, axes = plt.subplots(1, len(groups), figsize=(6 * len(groups), 4.5), squeeze=False)
    for ax, (title, columns) in zip(axes.flat, groups):
        draw_lines(ax, frame, columns)
        ax.set(title=title, ylabel="Loss")
    fig.suptitle(f"{task.upper()} · Loss train và validation", fontweight="bold")
    save_figure(fig, destination / "loss_curves.png", show)

    metrics = [c for c in LABELS if c in frame]
    if metrics:
        fig, ax = plt.subplots(figsize=(11, 5))
        draw_lines(ax, frame, metrics, percentage=True)
        ax.set(title=f"{task.upper()} · Chỉ số validation theo epoch", ylabel="Giá trị (%)", ylim=(0, 105))
        save_figure(fig, destination / "validation_metrics.png", show)
    rates = [c for c in frame if c.startswith("lr/")]
    if rates:
        fig, ax = plt.subplots(figsize=(10, 4))
        draw_lines(ax, frame, rates)
        ax.set(title=f"{task.upper()} · Learning rate", ylabel="Learning rate")
        save_figure(fig, destination / "learning_rate.png", show)
    if "time" in frame and frame.time.notna().any():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(frame.epoch, frame.time / 60, color="#0f766e")
        axes[0].set(title="Thời gian tích lũy theo log", ylabel="Phút", xlabel="Epoch")
        elapsed = frame.time.diff()
        elapsed.iloc[0] = frame.time.iloc[0]
        elapsed = elapsed.where(elapsed >= 0)  # Resume/reset: never invent a duration.
        axes[1].bar(frame.epoch, elapsed, color="#2563eb")
        axes[1].set(title="Thời gian giữa hai dòng log liên tiếp", ylabel="Giây", xlabel="Epoch")
        for ax in axes:
            ax.grid(alpha=.2)
        save_figure(fig, destination / "training_time.png", show)

    metric = "metrics/accuracy_top1" if task == "brand" else "metrics/mAP50-95(B)"
    summary = {"task": task, "run": csv_path.parent.name, "source_csv": str(csv_path),
               "source_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
               "epochs_recorded": len(frame), "first_epoch": int(frame.epoch.iloc[0]),
               "last_epoch": int(frame.epoch.iloc[-1]), "validation_selection_metric": metric}
    if metric in frame and frame[metric].notna().any():
        peak = frame.loc[frame[metric].idxmax()]
        summary.update(peak_validation_epoch=int(peak.epoch), peak_validation_value=float(peak[metric]))
        if pd.notna(frame[metric].iloc[-1]):
            summary["last_validation_value"] = float(frame[metric].iloc[-1])
        print(f"Epoch có {metric} cao nhất (lấy lần đầu nếu hòa): {int(peak.epoch)}; {peak[metric]:.4f}")
    metadata_path = csv_path.parent / "experiment.json"
    if metadata_path.is_file():
        metadata = load_json(metadata_path)
        summary["recorded_best_weights_sha256"] = metadata.get("weights_sha256")
        summary["requested_epochs"] = metadata.get("args", {}).get("epochs")
    (destination / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if originals:
        copy_original_plots(csv_path.parent, destination / "original_plots", show, MAX_SAMPLE_IMAGES)
    if task == "brand":
        print("Top-5 không dùng để kết luận chất lượng classifier chỉ có 4 lớp. CSV không ghi train accuracy thì không vẽ thêm.")
    print("Epoch đỉnh validation ở trên không tự chứng minh đây là epoch của best.pt. Không dùng test chọn epoch.")
    return summary


def bar_metrics(frame, labels, columns, destination, title, show):
    """Plot recorded metrics only; missing values remain gaps, never zero-filled."""
    available = [c for c in columns if c in frame and pd.to_numeric(frame[c], errors="coerce").notna().any()]
    if not available or frame.empty:
        return False
    values = frame[available].apply(pd.to_numeric, errors="coerce") * 100
    values.index = labels.astype(str).to_numpy()
    values = values.rename(columns={"mAP50": "AP@50", "mAP50_95": "AP@50–95", "f1-score": "F1"})
    colors = ["#0f766e", "#2563eb", "#d97706", "#7c3aed", "#e11d48"]
    ax = values.plot.bar(figsize=(max(9, len(frame) * 1.25), 5), width=.8, color=colors[:len(available)])
    ax.set(title=title, ylabel="Giá trị (%)", xlabel="", ylim=(0, 112))
    ax.tick_params(axis="x", labelrotation=18)
    ax.grid(axis="y", alpha=.2)
    if len(available) == 1:
        ax.get_legend().remove()
    else:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    for container in ax.containers:
        ax.bar_label(container, labels=[f"{v:.1f}" if np.isfinite(v) else "" for v in container.datavalues],
                     padding=3, fontsize=8)
    save_figure(ax.figure, destination, show)
    return True


def plot_evaluation(source, destination, show=True, originals=True):
    destination.mkdir(parents=True, exist_ok=True)
    reports = []
    for task in ("brand", "defect"):
        folder = source / f"{task}_test"
        metrics_path = folder / "metrics.json"
        if not metrics_path.is_file():
            continue
        metrics = load_json(metrics_path)
        reports.append({"task": task, "metrics": str(metrics_path), "split": metrics.get("split"),
                        "weights_sha256": metrics.get("weights_sha256"),
                        "status": metrics.get("status", "see_annotation_and_split_review")})
        target = destination / f"{task}_test"
        target.mkdir(exist_ok=True)
        shutil.copy2(metrics_path, target / "metrics.source.json")
        print(f"\nBÁO CÁO ĐÃ LƯU {task.upper()} · {metrics_path}")
        if task == "brand":
            totals = {k: metrics[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted") if k in metrics}
            table = pd.DataFrame({"Chỉ số": list(totals), "Giá trị": list(totals.values())})
            save_table(table, target / "overall_metrics.csv", show)
            bar_metrics(table, table["Chỉ số"], ["Giá trị"], target / "overall_metrics.png",
                        "Brand · Chỉ số test đã lưu (thăm dò)", show)
            per_class = pd.DataFrame({name: row for name, row in metrics.get("report", {}).items()
                                      if isinstance(row, dict) and name not in ("macro avg", "weighted avg", "micro avg")}).T
            if not per_class.empty:
                per_class.index.name = "brand"
                per_class = per_class.reset_index()
                save_table(per_class, target / "per_class.csv", show)
                bar_metrics(per_class, per_class.brand, ["precision", "recall", "f1-score"], target / "per_class.png",
                            "Brand · Precision / Recall / F1 theo thương hiệu (thăm dò)", show)
        else:
            keys = {"Precision (Ultralytics)": "metrics/precision(B)", "Recall (Ultralytics)": "metrics/recall(B)",
                    "mAP@50": "metrics/mAP50(B)", "mAP@50–95": "metrics/mAP50-95(B)"}
            table = pd.DataFrame([{"Chỉ số": label, "Giá trị": metrics[key]} for label, key in keys.items() if key in metrics])
            save_table(table, target / "overall_metrics.csv", show)
            if not table.empty:
                bar_metrics(table, table["Chỉ số"], ["Giá trị"], target / "overall_metrics.png",
                            "Defect · Chỉ số test Ultralytics đã lưu (thăm dò)", show)
            for filename, columns, title in (
                ("per_class_ap.csv", ["mAP50", "mAP50_95"], "AP theo lớp lỗi (thăm dò)"),
                ("per_class_operating_metrics.csv", ["precision", "recall", "f1"], "P/R/F1 tại ngưỡng vận hành đã lưu (thăm dò)"),
            ):
                path = folder / filename
                if path.is_file():
                    data = pd.read_csv(path)
                    shutil.copy2(path, target / filename)
                    save_table(data, target / (path.stem + ".table.csv"), show)
                    supported = data.copy()
                    if "support" in supported:
                        supported.loc[supported.support <= 0, [c for c in columns if c in supported]] = np.nan
                    bar_metrics(supported, supported["class"], columns, target / (path.stem + ".png"), title, show)
            by_brand = folder / "per_brand_operating_metrics.csv"
            if by_brand.is_file():
                data = pd.read_csv(by_brand)
                shutil.copy2(by_brand, target / by_brand.name)
                data.loc[data.support <= 0, "f1"] = np.nan
                matrix = data.pivot(index="brand", columns="class", values="f1")
                fig, ax = plt.subplots(figsize=(11, 4))
                cmap = plt.get_cmap("YlGnBu").copy()
                cmap.set_bad("#e5e7eb")
                plot = ax.imshow(np.ma.masked_invalid(matrix.to_numpy(float)), vmin=0, vmax=1, cmap=cmap, aspect="auto")
                ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=18, ha="right")
                ax.set_yticks(range(len(matrix.index)), matrix.index)
                for y in range(len(matrix)):
                    for x in range(len(matrix.columns)):
                        value = matrix.iloc[y, x]
                        ax.text(x, y, f"{value:.2f}" if pd.notna(value) else "N/A", ha="center", va="center",
                                color="white" if pd.notna(value) and value > .65 else "black")
                ax.set_title("F1 theo brand / lớp · THĂM DÒ; N/A = không có GT support, không phải không có lỗi")
                fig.colorbar(plot, ax=ax, label="F1 tại ngưỡng trong báo cáo")
                save_figure(fig, target / "brand_class_f1.png", show)
            print("P/R tổng thể của Ultralytics và P/R/F1 tại ngưỡng cố định là các bảng khác nhau; không gộp thành một chỉ số.")
        if originals:
            folders = [folder] + sorted(p for p in folder.glob("yolo_*") if p.is_dir())
            for image_folder in folders:
                copy_original_plots(image_folder, target / "original_plots" / image_folder.name, show, MAX_SAMPLE_IMAGES)
    calibration = source / "validation_calibration/calibration.json"
    if calibration.is_file():
        shutil.copy2(calibration, destination / "calibration.source.json")
        print("Hiệu chỉnh ngưỡng đã lưu (giữ nguyên, không sửa cấu hình ứng dụng):")
        print(json.dumps(load_json(calibration), ensure_ascii=False, indent=2))
    return reports


def create_visualizations(root=None, history_dirs=(), evaluation_dir=None, output_dir=None,
                          show=True, originals=True):
    root = find_project(root)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base = Path(output_dir).expanduser().resolve() if output_dir else root / "results/training_visualization"
    if output_dir is None and root.is_relative_to(KAGGLE_INPUT.resolve()) and KAGGLE_WORKING.is_dir():
        base = KAGGLE_WORKING / "results/training_visualization"
    if base.as_posix().startswith("/kaggle/input/"):
        raise ValueError("OUTPUT_DIR phải nằm trong /kaggle/working, không ghi vào Kaggle Input")
    output = base / stamp
    output.mkdir(parents=True, exist_ok=False)
    notes = [
        "Chỉ trực quan hóa file đã có; không train, không suy luận và không thay cấu hình/annotation.",
        "Đồ thị theo epoch lấy chỉ số validation trong results.csv; test chỉ đọc từ báo cáo đã lưu.",
        "Mỗi run được vẽ riêng; không ghép các lần train hoặc nối thêm epoch giả.",
        "Epoch cao nhất trên đồ thị không tự xác định epoch của best.pt; không chọn epoch/ngưỡng bằng test.",
        "Kết quả test hiện là thăm dò do annotation và split còn cần rà soát; không tự bật PASS.",
        "Nếu mất CSV, checkpoint Ultralytics có thể còn train_results; dùng scripts.recover_training_history để xuất lịch sử thật. Không dựng đường cong từ metric cuối.",
    ]
    manifest = {"project": str(root), "output": str(output), "training": [], "evaluation": [], "warnings": [], "notes": notes}
    paths = discover_histories(root, history_dirs)
    if not paths:
        paths, restored = restore_history_archives(output)
        manifest["restored_histories"] = restored
        for source in restored:
            print("Đã lấy CSV từ ZIP:", source["archive"], "→", source["member"])
    if not paths:
        warning = (
            "Không tìm thấy results.csv hoặc lịch sử trong bottle-trained-models*.zip ở các nguồn hiện có. Chưa vẽ được loss/metric theo epoch. "
            "Nếu phiên Kaggle cũ đã reset, khôi phục thư mục results/training từ Saved Output hoặc "
            "bottle-trained-models.zip rồi đặt HISTORY_DIRS; không cần train lại nếu còn CSV."
        )
        manifest["warnings"].append(warning)
        print(warning)
    for index, path in enumerate(paths, 1):
        try:
            summary = plot_training(path, output / "training" / f"run_{index:02d}_{path.parent.name}", show, originals)
            manifest["training"].append(summary)
        except (ValueError, OSError, pd.errors.ParserError) as exc:
            warning = f"Không vẽ {path}: {exc}"
            print(warning)
            manifest["warnings"].append(warning)
    evaluations = discover_evaluations(root, evaluation_dir)
    for index, source in enumerate(evaluations, 1):
        reports = plot_evaluation(source, output / "evaluation" / f"report_{index:02d}_{source.name}", show, originals)
        manifest["evaluation"].extend(reports)
    if manifest["training"]:
        save_table(pd.DataFrame(manifest["training"]), output / "training_summary.csv", show)
    if not manifest["evaluation"]:
        warning = "Chưa tìm thấy báo cáo metrics.json đã lưu. Phần này không tự chạy đánh giá lại; có thể đặt EVALUATION_DIR nếu báo cáo ở vị trí khác."
        manifest["warnings"].append(warning)
        print(warning)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    text = "# Trực quan hóa kết quả đã lưu\n\n" + "\n".join("- " + note for note in notes + manifest["warnings"])
    (output / "README.md").write_text(text + "\n", encoding="utf-8")
    archive_path = base / f"bottle-training-visualization-{stamp}.zip"
    with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
        for path in sorted(output.rglob("*")):
            if path.is_file():
                archive.write(path, (Path("results/training_visualization") / stamp / path.relative_to(output)).as_posix())
    print("\nĐÃ LƯU BIỂU ĐỒ:", output)
    print("ZIP ĐỂ TẢI VỀ:", archive_path)
    print("Giải nén ZIP vào thư mục gốc multi-brand-bottle-inspection để có đúng results/training_visualization/.")
    if show:
        from IPython.display import FileLink, display
        try:
            download_path = archive_path.relative_to(Path.cwd())
            display(FileLink(str(download_path)))
        except ValueError:
            print("Tải ZIP qua bảng Output/Files của Kaggle theo đường dẫn ở trên.")
    return {"output": output, "archive": archive_path, "manifest": manifest}


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    return create_visualizations(PROJECT_ROOT, HISTORY_DIRS, EVALUATION_DIR, OUTPUT_DIR,
                                 show=True, originals=SHOW_ORIGINAL_PLOTS)


if __name__ == "__main__":
    visualization_result = main()
