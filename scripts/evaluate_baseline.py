from pathlib import Path
import json
import pandas as pd
from ultralytics import YOLO

MODEL = "yolo11n.pt"
DATA = "data/exdark_coco.yaml"

# Only the 12 ExDark/COCO classes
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


def main():
    model = YOLO(MODEL)

    print("\nRunning BASELINE evaluation...")
    print("Model: YOLO11n")
    print("Dataset: Original ExDark")
    print("Device: CPU")
    print("Image size: 640\n")

    metrics = model.val(
        data=DATA,
        split="val",
        imgsz=640,
        batch=8,
        device="cpu",
        classes=EXDARK_CLASSES,
        project="results",
        name="baseline_original",
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    out = Path("results/baseline_original")
    out.mkdir(parents=True, exist_ok=True)

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0

    speed = metrics.speed

    results = {
        "condition": "Original",
        "model": "YOLO11n",
        "device": "CPU",
        "imgsz": 640,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "preprocess_ms_per_image": float(
            speed.get("preprocess", 0.0)
        ),
        "inference_ms_per_image": float(
            speed.get("inference", 0.0)
        ),
        "postprocess_ms_per_image": float(
            speed.get("postprocess", 0.0)
        ),
        "enhancement_ms_per_image": 0.0,
    }

    with open(out / "overall_metrics.json", "w") as f:
        json.dump(results, f, indent=4)

    pd.DataFrame([results]).to_csv(
        out / "overall_metrics.csv",
        index=False,
    )

    # Save per-class results
    pd.DataFrame(
        metrics.summary(decimals=6)
    ).to_csv(
        out / "per_class_metrics.csv",
        index=False,
    )

    print("\n" + "=" * 55)
    print("BASELINE RESULTS")
    print("=" * 55)
    print(f"Precision:       {precision:.6f}")
    print(f"Recall:          {recall:.6f}")
    print(f"F1:              {f1:.6f}")
    print(f"mAP@0.50:        {metrics.box.map50:.6f}")
    print(f"mAP@0.50:0.95:   {metrics.box.map:.6f}")
    print()
    print(
        f"YOLO preprocess: "
        f"{speed.get('preprocess', 0):.3f} ms/image"
    )
    print(
        f"Inference:       "
        f"{speed.get('inference', 0):.3f} ms/image"
    )
    print(
        f"Postprocess:     "
        f"{speed.get('postprocess', 0):.3f} ms/image"
    )

    print("\nResults saved to:")
    print(out)


if __name__ == "__main__":
    main()