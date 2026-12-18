from ultralytics import YOLO

device = "cpu"

print(f"Using device: {device}")

model = YOLO("yolo11n.pt")

results = model(
    "https://ultralytics.com/images/bus.jpg",
    device=device,
    save=True
)

print("YOLO11n test completed successfully.")
