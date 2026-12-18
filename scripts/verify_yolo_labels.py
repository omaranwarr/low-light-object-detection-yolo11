from pathlib import Path
import cv2

IMAGE_ROOT = Path("data/raw/ExDark")
LABEL_ROOT = Path("data/yolo/original/labels/val")
OUTPUT_ROOT = Path("results/label_verification")

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    8: "boat",
    15: "cat",
    16: "dog",
    39: "bottle",
    41: "cup",
    56: "chair",
    60: "dining table",
}

# Pick examples across several classes
SAMPLES = [
    ("Cat", "2015_03280.jpg"),
    ("Dog", "2015_05337.jpeg"),
]

# Automatically add one image from each remaining class
for class_dir in sorted(IMAGE_ROOT.iterdir()):
    if not class_dir.is_dir():
        continue

    if class_dir.name in {"Cat", "Dog"}:
        continue

    images = [
        p for p in class_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    if images:
        SAMPLES.append((class_dir.name, images[0].name))


def draw_labels(class_folder, image_filename):
    image_path = IMAGE_ROOT / class_folder / image_filename
    label_path = (
        LABEL_ROOT
        / class_folder
        / f"{Path(image_filename).stem}.txt"
    )

    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not load image: {image_path}")
        return

    h, w = image.shape[:2]

    if not label_path.exists():
        print(f"Missing label: {label_path}")
        return

    with open(label_path, "r") as f:
        lines = [line.strip() for line in f if line.strip()]

    for line in lines:
        parts = line.split()

        class_id = int(parts[0])
        x_center = float(parts[1])
        y_center = float(parts[2])
        box_width = float(parts[3])
        box_height = float(parts[4])

        x_center *= w
        y_center *= h
        box_width *= w
        box_height *= h

        x1 = int(x_center - box_width / 2)
        y1 = int(y_center - box_height / 2)
        x2 = int(x_center + box_width / 2)
        y2 = int(y_center + box_height / 2)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        label = CLASS_NAMES.get(class_id, str(class_id))

        cv2.putText(
            image,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

    output_path = (
        OUTPUT_ROOT
        / f"{class_folder}_{Path(image_filename).stem}.jpg"
    )

    cv2.imwrite(str(output_path), image)

    print(f"Saved: {output_path}")


for class_folder, image_filename in SAMPLES:
    draw_labels(class_folder, image_filename)

print("\nVisual verification images generated.")