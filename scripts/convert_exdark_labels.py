from pathlib import Path
from PIL import Image

IMAGE_ROOT = Path("data/raw/ExDark")
GT_ROOT = Path("data/raw/Groundtruth")
OUTPUT_ROOT = Path("data/yolo/original/labels/val")

CLASS_MAP = {
    "People": 0,
    "Bicycle": 1,
    "Car": 2,
    "Motorbike": 3,
    "Bus": 5,
    "Boat": 8,
    "Cat": 15,
    "Dog": 16,
    "Bottle": 39,
    "Cup": 41,
    "Chair": 56,
    "Table": 60,
}


def handle_orientation(left, top, width, height,
                       raw_width, raw_height, orientation):

    # Normal / undefined orientation
    if orientation in (0, 1):
        return (
            left,
            top,
            width,
            height,
            raw_width,
            raw_height,
        )

    # EXIF orientation 6 = rotate 90 degrees clockwise
    if orientation == 6:
        new_left = raw_height - (top + height)
        new_top = left
        new_width = height
        new_height = width

        display_width = raw_height
        display_height = raw_width

        return (
            new_left,
            new_top,
            new_width,
            new_height,
            display_width,
            display_height,
        )

    # Future-proofing
    raise ValueError(
        f"Unsupported EXIF orientation: {orientation}"
    )


def convert_box(left, top, width, height,
                image_width, image_height):

    x_center = left + width / 2.0
    y_center = top + height / 2.0

    return (
        x_center / image_width,
        y_center / image_height,
        width / image_width,
        height / image_height,
    )


def main():

    annotation_files = list(GT_ROOT.rglob("*.txt"))

    print(f"Found {len(annotation_files)} annotation files.")

    converted_images = 0
    converted_objects = 0
    skipped_objects = 0
    missing_images = []
    rotated_images = 0
    clipped_boxes = 0

    for annotation_path in annotation_files:

        relative_path = annotation_path.relative_to(GT_ROOT)
        class_folder = relative_path.parent

        image_filename = annotation_path.name[:-4]

        image_path = IMAGE_ROOT / class_folder / image_filename

        if not image_path.exists():
            missing_images.append(str(image_path))
            continue

        with Image.open(image_path) as img:
            raw_width, raw_height = img.size
            orientation = img.getexif().get(274, 1)

        if orientation == 6:
            rotated_images += 1

        output_dir = OUTPUT_ROOT / class_folder
        output_dir.mkdir(parents=True, exist_ok=True)

        output_filename = Path(image_filename).stem + ".txt"
        output_path = output_dir / output_filename

        yolo_lines = []

        with open(annotation_path, "r", encoding="utf-8") as f:

            for line in f:

                line = line.strip()

                if not line or line.startswith("%"):
                    continue

                parts = line.split()

                if len(parts) < 5:
                    print(
                        f"WARNING: Invalid annotation line: "
                        f"{annotation_path}"
                    )
                    continue

                class_name = parts[0]

                if class_name not in CLASS_MAP:
                    print(
                        f"WARNING: Unknown class '{class_name}' "
                        f"in {annotation_path}"
                    )
                    skipped_objects += 1
                    continue

                try:
                    left = float(parts[1])
                    top = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])

                except ValueError:
                    print(
                        f"WARNING: Invalid box in "
                        f"{annotation_path}"
                    )
                    skipped_objects += 1
                    continue

                if width <= 0 or height <= 0:
                    print(
                        f"WARNING: Invalid box size in "
                        f"{annotation_path}"
                    )
                    skipped_objects += 1
                    continue

                try:
                    (
                        left,
                        top,
                        width,
                        height,
                        display_width,
                        display_height,
                    ) = handle_orientation(
                        left,
                        top,
                        width,
                        height,
                        raw_width,
                        raw_height,
                        orientation,
                    )

                except ValueError as e:
                    print(
                        f"WARNING: {e} in {image_path}"
                    )
                    skipped_objects += 1
                    continue

                # Clip boxes that extend beyond the image boundary
                original_left = left
                original_top = top
                original_right = left + width
                original_bottom = top + height

                x1 = max(0.0, original_left)
                y1 = max(0.0, original_top)
                x2 = min(float(display_width), original_right)
                y2 = min(float(display_height), original_bottom)

                # If clipping leaves no valid box, skip it
                if x2 <= x1 or y2 <= y1:
                    print(
                        f"WARNING: Invalid box after clipping: "
                        f"{annotation_path}"
                    )
                    skipped_objects += 1
                    continue

                if (
                    x1 != original_left
                    or y1 != original_top
                    or x2 != original_right
                    or y2 != original_bottom
                ):
                    clipped_boxes += 1

                left = x1
                top = y1
                width = x2 - x1
                height = y2 - y1

                (
                    x_center,
                    y_center,
                    norm_width,
                    norm_height,
                ) = convert_box(
                    left,
                    top,
                    width,
                    height,
                    display_width,
                    display_height,
                )

                class_id = CLASS_MAP[class_name]

                yolo_lines.append(
                    f"{class_id} "
                    f"{x_center:.6f} "
                    f"{y_center:.6f} "
                    f"{norm_width:.6f} "
                    f"{norm_height:.6f}"
                )

                converted_objects += 1

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(yolo_lines) + "\n")

        converted_images += 1

    print()
    print("Conversion complete.")
    print(f"Images converted: {converted_images}")
    print(f"Objects converted: {converted_objects}")
    print(f"Objects skipped: {skipped_objects}")
    print(f"Boxes clipped: {clipped_boxes}")
    print(f"Missing images: {len(missing_images)}")
    print(f"EXIF-rotated images handled: {rotated_images}")

if __name__ == "__main__":
    main()
