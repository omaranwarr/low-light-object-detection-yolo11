from pathlib import Path
import pandas as pd

baseline = {
    "condition": "original",
    "precision": 0.676044,
    "recall": 0.529835,
    "f1": 0.594076,
    "mAP50": 0.587270,
    "mAP50-95": 0.308493,
    "enhancement_ms_per_image": 0.0,
    "total_compute_ms_per_image": 0.269 + 23.462 + 0.864,
}

enhancements = pd.read_csv(
    "results/all_enhancement_metrics.csv"
)

df = pd.concat(
    [
        pd.DataFrame([baseline]),
        enhancements,
    ],
    ignore_index=True,
)

base = df.iloc[0]

df["mAP50-95_change"] = (
    df["mAP50-95"] - base["mAP50-95"]
)

df["mAP50-95_change_pct"] = (
    (
        df["mAP50-95"]
        / base["mAP50-95"]
    ) - 1
) * 100

df["mAP50_change_pct"] = (
    (
        df["mAP50"]
        / base["mAP50"]
    ) - 1
) * 100

df["f1_change_pct"] = (
    (
        df["f1"]
        / base["f1"]
    ) - 1
) * 100

df["compute_overhead_ms"] = (
    df["total_compute_ms_per_image"]
    - base["total_compute_ms_per_image"]
)

df["compute_overhead_pct"] = (
    (
        df["total_compute_ms_per_image"]
        / base["total_compute_ms_per_image"]
    ) - 1
) * 100

Path("results/final").mkdir(
    parents=True,
    exist_ok=True,
)

df.to_csv(
    "results/final/master_results.csv",
    index=False,
)

print("\nFINAL COMPARISON\n")

print(
    df[
        [
            "condition",
            "precision",
            "recall",
            "f1",
            "mAP50",
            "mAP50-95",
            "mAP50-95_change_pct",
            "enhancement_ms_per_image",
            "total_compute_ms_per_image",
            "compute_overhead_pct",
        ]
    ].to_string(index=False)
)