from pathlib import Path
import cv2

SOURCE = Path("data/yolo/original/images/val")
OUTPUT = Path("data/yolo/reencoded/images/val")

EXTENSIONS = {".jpg", ".jpeg", ".png"}

images = sorted([
    p for p in SOURCE.rglob("*")
    if p.suffix.lower() in EXTENSIONS
])

print(f"Found {len(images)} images.")

for i, image_path in enumerate(images, start=1):

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Could not read {image_path}")

    relative = image_path.relative_to(SOURCE)
    output_path = OUTPUT / relative

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if output_path.suffix.lower() in {".jpg", ".jpeg"}:
        success = cv2.imwrite(
            str(output_path),
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 100],
        )
    else:
        success = cv2.imwrite(
            str(output_path),
            image,
        )

    if not success:
        raise RuntimeError(
            f"Could not save {output_path}"
        )

    if i % 500 == 0:
        print(f"Processed {i}/{len(images)}")

print("Re-encoded control complete.")