"""Paste into a NEW Code cell after the visualization cell failed to find its project.

Uses the plotting functions already defined by that cell, including older copies.
"""
from pathlib import Path
from tempfile import mkdtemp
from zipfile import ZipFile

def recover_visualizations(plotter, working=Path("/kaggle/working"), inputs=Path("/kaggle/input")):
    roots = [p for p in (working, inputs) if p.is_dir()]
    histories = sorted({p.resolve() for root in roots for p in root.rglob("results.csv")})

    # If only the training ZIP remains, restore CSVs only, using generated destination paths.
    if not histories:
        archives = sorted({p.resolve() for root in roots for p in root.rglob("bottle-trained-models*.zip")})
        for archive_path in archives:
            with ZipFile(archive_path) as archive:
                for member in archive.infolist():
                    if not member.is_dir() and Path(member.filename).name == "results.csv":
                        target = Path(mkdtemp(prefix="restored-training-", dir=working)) / "results.csv"
                        target.write_bytes(archive.read(member))
                        histories.append(target)
                        print("CSV từ ZIP:", archive_path, "→", member.filename)

    evaluations = sorted({p.parent.parent.resolve() for root in roots for p in root.rglob("metrics.json")
                          if p.parent.name in ("brand_test", "defect_test")})
    print("Số lịch sử huấn luyện tìm thấy:", len(histories))
    for path in histories:
        print(path)

    results = []
    if histories or evaluations:
        # Explicit writable root bypasses the old project's fixed-location lookup.
        for index, evaluation in enumerate(evaluations or [None]):
            results.append(plotter(
                root=working,
                history_dirs=histories if index == 0 else [],
                evaluation_dir=evaluation,
                output_dir=working / "results/training_visualization",
                show=True,
                originals=True,
            ))
    else:
        print(
            "Không thấy results.csv, báo cáo đánh giá hoặc ZIP huấn luyện trong phiên này. "
            "Nếu đang ở phiên mới, thêm Saved Output của lần train hoặc tải bottle-trained-models.zip "
            "lên Kaggle Input, rồi chạy lại cell này. Nếu còn best.pt, có thể xuất trường train_results bằng "
            "scripts.recover_training_history trên máy rồi đưa ZIP lịch sử vào Input; chưa cần train lại."
        )
    return results


if __name__ == "__main__":
    visualization_recovery_results = recover_visualizations(create_visualizations)
