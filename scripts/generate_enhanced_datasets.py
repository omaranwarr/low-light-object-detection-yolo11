from pathlib import Path
from time import perf_counter
import json

import cv2
import numpy as np
import pandas as pd


SOURCE = Path("data/yolo/original/images/val")

OUTPUTS = {
    "gamma": Path("data/yolo/gamma/images/val"),
    "histogram": Path("data/yolo/histogram/images/val"),
    "clahe": Path("data/yolo/clahe/images/val"),
}

GAMMA = 1.5
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Gamma > 1 brightens using this formulation.
gamma_lut = np.array([
    ((i / 255.0) ** (1.0 / GAMMA)) * 255
    for i in range(256)
]).astype("uint8")

clahe_operator = cv2.createCLAHE(
    clipLimit=CLAHE_CLIP_LIMIT,
    tileGridSize=CLAHE_TILE_GRID,
)


def gamma_correction(image):
    return cv2.LUT(image, gamma_lut)


def histogram_equalization(image):
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

    y, cr, cb = cv2.split(ycrcb)
    y = cv2.equalizeHist(y)

    result = cv2.merge((y, cr, cb))
    return cv2.cvtColor(result, cv2.COLOR_YCrCb2BGR)


def clahe_enhancement(image):
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)

    y, cr, cb = cv2.split(ycrcb)
    y = clahe_operator.apply(y)

    result = cv2.merge((y, cr, cb))
    return cv2.cvtColor(result, cv2.COLOR_YCrCb2BGR)


METHODS = {
    "gamma": gamma_correction,
    "histogram": histogram_equalization,
    "clahe": clahe_enhancement,
}


def save_image(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)

    suffix = path.suffix.lower()

    if suffix in {".jpg", ".jpeg"}:
        success = cv2.imwrite(
            str(path),
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 100],
        )
    else:
        success = cv2.imwrite(str(path), image)

    if not success:
        raise RuntimeError(f"Could not save {path}")


def main():

    image_paths = sorted([
        p for p in SOURCE.rglob("*")
        if p.suffix.lower() in EXTENSIONS
    ])

    print(f"Found {len(image_paths)} images.")

    if len(image_paths) != 7363:
        raise RuntimeError(
            f"Expected 7363 images, found {len(image_paths)}."
        )

    times = {
        "gamma": [],
        "histogram": [],
        "clahe": [],
    }

    for index, image_path in enumerate(image_paths, start=1):

        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Could not read {image_path}"
            )

        relative = image_path.relative_to(SOURCE)

        for method_name, method in METHODS.items():

            start = perf_counter()

            enhanced = method(image)

            elapsed_ms = (
                perf_counter() - start
            ) * 1000.0

            times[method_name].append(elapsed_ms)

            output_path = (
                OUTPUTS[method_name] / relative
            )

            save_image(output_path, enhanced)

        if index % 500 == 0:
            print(
                f"Processed {index}/{len(image_paths)}"
            )

    print()
    print("=" * 60)
    print("PREPROCESSING RESULTS")
    print("=" * 60)

    summaries = []

    for method_name, values in times.items():

        values = np.array(values)

        summary = {
            "method": method_name,
            "images": len(values),
            "mean_ms_per_image": float(
                np.mean(values)
            ),
            "median_ms_per_image": float(
                np.median(values)
            ),
            "std_ms": float(
                np.std(values)
            ),
        }

        summaries.append(summary)

        print(f"\n{method_name.upper()}")
        print(
            f"Mean:   "
            f"{summary['mean_ms_per_image']:.4f} ms/image"
        )
        print(
            f"Median: "
            f"{summary['median_ms_per_image']:.4f} ms/image"
        )

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    with open(
        results_dir / "preprocessing_times.json",
        "w",
    ) as f:
        json.dump(summaries, f, indent=4)

    pd.DataFrame(summaries).to_csv(
        results_dir / "preprocessing_times.csv",
        index=False,
    )

    print()
    print("Finished generating all enhanced datasets.")


if __name__ == "__main__":
    main()