from ultralytics import YOLO
from pathlib import Path

class ProductDetector:
    def __init__(self):
        model_path = Path("backend/models/best.pt")
        self.model = YOLO(str(model_path))

    def predict(self, image_path: str):
        results = self.model.predict(
            source=image_path,
            save=False,
            verbose=False,
            conf=0.25
        )
        return results[0]

detector = ProductDetector()