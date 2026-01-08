from ultralytics import YOLO

def main():
    # Load a pretrained YOLOv10 nano model
    model = YOLO("yolov10n.pt")

    # Train on your ASL dataset
    model.train(
        data="data.yaml",
        epochs=5,
        imgsz=640,
        batch=16,
        device="cpu"  # change to "cpu" if you don't have a GPU
    )

if __name__ == "__main__":
    main()
