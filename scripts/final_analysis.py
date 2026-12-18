from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

FINAL_DIR = Path("results/final")
FINAL_DIR.mkdir(parents=True, exist_ok=True)

MASTER = FINAL_DIR / "master_results.csv"

PER_CLASS_FILES = {
    "original": Path("results/baseline_original/per_class_metrics.csv"),
    "gamma": Path("results/gamma_evaluation/per_class_metrics.csv"),
    "histogram": Path("results/histogram_evaluation/per_class_metrics.csv"),
    "clahe": Path("results/clahe_evaluation/per_class_metrics.csv"),
}


def find_column(df, candidates):
    normalized = {
        str(c).lower().replace(" ", "").replace("_", "").replace("-", ""): c
        for c in df.columns
    }
    for candidate in candidates:
        key = candidate.lower().replace(" ", "").replace("_", "").replace("-", "")
        if key in normalized:
            return normalized[key]
    return None


def load_per_class(path, condition):
    df = pd.read_csv(path)

    class_col = find_column(df, ["class", "name"])
    map95_col = find_column(
        df,
        ["map50-95", "map5095", "map50_95"]
    )
    map50_col = find_column(
        df,
        ["map50", "map_50"]
    )

    if class_col is None or map95_col is None:
        raise RuntimeError(
            f"Could not identify required columns in {path}.\n"
            f"Columns found: {list(df.columns)}"
        )

    keep = pd.DataFrame({
        "class": df[class_col].astype(str),
        f"{condition}_mAP50-95": pd.to_numeric(df[map95_col]),
    })

    if map50_col is not None:
        keep[f"{condition}_mAP50"] = pd.to_numeric(df[map50_col])

    return keep


def create_per_class_table():
    merged = None

    for condition, path in PER_CLASS_FILES.items():
        df = load_per_class(path, condition)

        if merged is None:
            merged = df
        else:
            merged = merged.merge(df, on="class", how="outer")

    merged["clahe_delta_vs_original"] = (
        merged["clahe_mAP50-95"]
        - merged["original_mAP50-95"]
    )

    merged["clahe_change_pct"] = (
        (
            merged["clahe_mAP50-95"]
            / merged["original_mAP50-95"]
        ) - 1
    ) * 100

    merged["gamma_delta_vs_original"] = (
        merged["gamma_mAP50-95"]
        - merged["original_mAP50-95"]
    )

    merged["histogram_delta_vs_original"] = (
        merged["histogram_mAP50-95"]
        - merged["original_mAP50-95"]
    )

    merged.to_csv(
        FINAL_DIR / "per_class_comparison.csv",
        index=False,
    )

    print("\nPER-CLASS CLAHE CHANGE VS ORIGINAL\n")
    print(
        merged[
            [
                "class",
                "original_mAP50-95",
                "clahe_mAP50-95",
                "clahe_delta_vs_original",
                "clahe_change_pct",
            ]
        ]
        .sort_values(
            "clahe_delta_vs_original",
            ascending=False,
        )
        .to_string(index=False)
    )

    return merged


def figure_preprocessing_examples():
    # Use a verified ExDark image that already exists in the project.
    relative = Path("People/2015_06478.jpg")

    paths = [
        ("Original", Path("data/yolo/original/images/val") / relative),
        ("Gamma", Path("data/yolo/gamma/images/val") / relative),
        ("Histogram", Path("data/yolo/histogram/images/val") / relative),
        ("CLAHE", Path("data/yolo/clahe/images/val") / relative),
    ]

    panels = []

    for label, path in paths:
        image = cv2.imread(str(path))

        if image is None:
            print(f"Skipping Figure 1; could not read {path}")
            return

        # Resize to a common height while preserving aspect ratio.
        target_h = 500
        scale = target_h / image.shape[0]
        target_w = int(image.shape[1] * scale)

        image = cv2.resize(
            image,
            (target_w, target_h),
            interpolation=cv2.INTER_AREA,
        )

        # Add a white title strip so the four conditions are obvious.
        strip = np.full(
            (55, target_w, 3),
            255,
            dtype=np.uint8,
        )

        cv2.putText(
            strip,
            label,
            (12, 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

        panels.append(
            np.vstack([strip, image])
        )

    min_h = min(p.shape[0] for p in panels)
    panels = [p[:min_h] for p in panels]

    figure = cv2.hconcat(panels)

    cv2.imwrite(
        str(FINAL_DIR / "figure_1_preprocessing_examples.png"),
        figure,
    )


def figure_map_comparison(master):
    fig = plt.figure(figsize=(7, 4.5))
    ax = fig.add_subplot(111)

    ax.bar(
        master["condition"],
        master["mAP50-95"],
    )

    ax.set_ylabel("mAP@0.50:0.95")
    ax.set_xlabel("Image condition")
    ax.set_title("YOLO11n Low-Light Detection Accuracy")

    for i, value in enumerate(master["mAP50-95"]):
        ax.text(
            i,
            value + 0.003,
            f"{value:.3f}",
            ha="center",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(
        FINAL_DIR / "figure_2_map5095_comparison.png",
        dpi=300,
    )
    plt.close(fig)


def figure_prf_comparison(master):
    metrics = ["precision", "recall", "f1"]
    x = np.arange(len(master))
    width = 0.24

    fig = plt.figure(figsize=(8, 4.8))
    ax = fig.add_subplot(111)

    for idx, metric in enumerate(metrics):
        ax.bar(
            x + (idx - 1) * width,
            master[metric],
            width,
            label=metric.capitalize(),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(master["condition"])
    ax.set_ylabel("Score")
    ax.set_xlabel("Image condition")
    ax.set_title("Precision, Recall, and F1 Comparison")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        FINAL_DIR / "figure_3_precision_recall_f1.png",
        dpi=300,
    )
    plt.close(fig)


def figure_accuracy_vs_compute(master):
    fig = plt.figure(figsize=(7, 4.8))
    ax = fig.add_subplot(111)

    ax.scatter(
        master["total_compute_ms_per_image"],
        master["mAP50-95"],
        s=70,
    )

    for _, row in master.iterrows():
        ax.annotate(
            str(row["condition"]),
            (
                row["total_compute_ms_per_image"],
                row["mAP50-95"],
            ),
            xytext=(6, 6),
            textcoords="offset points",
        )

    ax.set_xlabel("Total compute time (ms/image)")
    ax.set_ylabel("mAP@0.50:0.95")
    ax.set_title("Accuracy vs. Processing Cost")

    fig.tight_layout()
    fig.savefig(
        FINAL_DIR / "figure_4_accuracy_vs_compute.png",
        dpi=300,
    )
    plt.close(fig)


def figure_per_class(per_class):
    class_names = per_class["class"].tolist()
    x = np.arange(len(class_names))
    width = 0.2

    fig = plt.figure(figsize=(12, 5.5))
    ax = fig.add_subplot(111)

    for i, condition in enumerate(
        ["original", "gamma", "histogram", "clahe"]
    ):
        ax.bar(
            x + (i - 1.5) * width,
            per_class[f"{condition}_mAP50-95"],
            width,
            label=condition.capitalize(),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        class_names,
        rotation=45,
        ha="right",
    )
    ax.set_ylabel("mAP@0.50:0.95")
    ax.set_xlabel("Object class")
    ax.set_title("Per-Class Detection Performance")
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        FINAL_DIR / "figure_5_per_class_map5095.png",
        dpi=300,
    )
    plt.close(fig)


def main():
    if not MASTER.exists():
        raise FileNotFoundError(
            f"Missing {MASTER}. Run scripts/analyze_results.py first."
        )

    master = pd.read_csv(MASTER)

    print("\nFINAL OVERALL RESULTS\n")
    print(master.to_string(index=False))

    per_class = create_per_class_table()

    figure_preprocessing_examples()
    figure_map_comparison(master)
    figure_prf_comparison(master)
    figure_accuracy_vs_compute(master)
    figure_per_class(per_class)

    print("\nCreated:")
    print(FINAL_DIR / "per_class_comparison.csv")
    print(FINAL_DIR / "figure_1_preprocessing_examples.png")
    print(FINAL_DIR / "figure_2_map5095_comparison.png")
    print(FINAL_DIR / "figure_3_precision_recall_f1.png")
    print(FINAL_DIR / "figure_4_accuracy_vs_compute.png")
    print(FINAL_DIR / "figure_5_per_class_map5095.png")


if __name__ == "__main__":
    main()
