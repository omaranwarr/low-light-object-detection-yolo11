from pathlib import Path
import json
import pandas as pd

from ultralytics import YOLO


MODEL = "yolo11n.pt"

EXDARK_CLASSES = [
    0,   # person
    1,   # bicycle
    2,   # car
    3,   # motorcycle
    5,   # bus
    8,   # boat
    15,  # cat
    16,  # dog
    39,  # bottle
    41,  # cup
    56,  # chair
    60,  # dining table
]

PREPROCESSING_TIMES = {
    "gamma": 0.3024,
    "histogram": 2.2697,
    "clahe": 1.7544,
}

CONDITIONS = {
    "gamma": "data/exdark_gamma.yaml",
    "histogram": "data/exdark_histogram.yaml",
    "clahe": "data/exdark_clahe.yaml",
}


def evaluate(condition, yaml_path):

    print("\n" + "=" * 65)
    print(f"EVALUATING: {condition.upper()}")
    print("=" * 65)

    model = YOLO(MODEL)

    metrics = model.val(
        data=yaml_path,
        split="val",
        imgsz=640,
        batch=8,
        device="cpu",
        classes=EXDARK_CLASSES,
        project="results",
        name=f"{condition}_evaluation",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    if precision + recall > 0:
        f1 = (
            2 * precision * recall
            / (precision + recall)
        )
    else:
        f1 = 0.0

    speed = metrics.speed

    yolo_preprocess = float(
        speed.get("preprocess", 0.0)
    )

    inference = float(
        speed.get("inference", 0.0)
    )

    postprocess = float(
        speed.get("postprocess", 0.0)
    )

    enhancement = PREPROCESSING_TIMES[condition]

    result = {
        "condition": condition,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),

        "enhancement_ms_per_image":
            enhancement,

        "yolo_preprocess_ms_per_image":
            yolo_preprocess,

        "inference_ms_per_image":
            inference,

        "postprocess_ms_per_image":
            postprocess,

        "total_compute_ms_per_image":
            enhancement
            + yolo_preprocess
            + inference
            + postprocess,
    }

    output = Path(
        f"results/{condition}_evaluation"
    )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output / "overall_metrics.json",
        "w",
    ) as f:
        json.dump(
            result,
            f,
            indent=4,
        )

    pd.DataFrame([result]).to_csv(
        output / "overall_metrics.csv",
        index=False,
    )

    pd.DataFrame(
        metrics.summary(decimals=6)
    ).to_csv(
        output / "per_class_metrics.csv",
        index=False,
    )

    print("\nRESULTS")
    print(f"Precision:       {precision:.6f}")
    print(f"Recall:          {recall:.6f}")
    print(f"F1:              {f1:.6f}")
    print(
        f"mAP@0.50:        "
        f"{metrics.box.map50:.6f}"
    )
    print(
        f"mAP@0.50:0.95:   "
        f"{metrics.box.map:.6f}"
    )

    print()
    print(
        f"Enhancement:     "
        f"{enhancement:.4f} ms/image"
    )
    print(
        f"YOLO preprocess: "
        f"{yolo_preprocess:.4f} ms/image"
    )
    print(
        f"Inference:       "
        f"{inference:.4f} ms/image"
    )
    print(
        f"Postprocess:     "
        f"{postprocess:.4f} ms/image"
    )
    print(
        f"Total compute:   "
        f"{result['total_compute_ms_per_image']:.4f} "
        f"ms/image"
    )

    return result


def main():

    all_results = []

    for condition, yaml_path in CONDITIONS.items():
        result = evaluate(
            condition,
            yaml_path,
        )

        all_results.append(result)

    df = pd.DataFrame(all_results)

    df.to_csv(
        "results/all_enhancement_metrics.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("ALL ENHANCEMENT EXPERIMENTS COMPLETE")
    print("=" * 70)

    print(
        df[
            [
                "condition",
                "precision",
                "recall",
                "f1",
                "mAP50",
                "mAP50-95",
                "enhancement_ms_per_image",
                "total_compute_ms_per_image",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()