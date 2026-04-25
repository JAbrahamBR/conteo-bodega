from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO
from pathlib import Path
from uuid import uuid4
from datetime import datetime
import shutil
import json
import cv2

app = FastAPI(title="Conteo, Validación e Inventario de Productos")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent
BACKEND_DIR = BASE_DIR.parent

UPLOAD_DIR = BACKEND_DIR / "uploads"
RESULT_DIR = BACKEND_DIR / "results"
MODEL_PATH = BACKEND_DIR / "models" / "best.pt"
INVENTORY_FILE = BACKEND_DIR / "inventory.json"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/results", StaticFiles(directory=str(RESULT_DIR)), name="results")


class PredictionResponse(BaseModel):
    expected_count: int
    detected_count: int
    status: str
    difference: int
    annotated_image: str


class InventoryActionRequest(BaseModel):
    quantity: int


class InventoryActionResponse(BaseModel):
    action: str
    quantity: int
    stock: int
    timestamp: str


def unique_filename(original_name: str, prefix: str = "") -> str:
    ext = Path(original_name).suffix.lower() or ".jpg"
    return f"{prefix}{uuid4().hex}{ext}"


def save_prediction_log(data: dict, log_file: Path | None = None) -> None:
    if log_file is None:
        log_file = RESULT_DIR / "predictions_log.json"

    log_file.parent.mkdir(parents=True, exist_ok=True)

    if log_file.exists():
        try:
            content = json.loads(log_file.read_text(encoding="utf-8"))
            if not isinstance(content, list):
                content = []
        except Exception:
            content = []
    else:
        content = []

    record = dict(data)
    record["timestamp"] = datetime.now().isoformat()
    content.append(record)

    log_file.write_text(
        json.dumps(content, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def load_inventory():
    if INVENTORY_FILE.exists():
        try:
            data = json.loads(INVENTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    return {
        "stock": 0,
        "movements": []
    }


def save_inventory(data: dict):
    INVENTORY_FILE.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


class ProductDetector:
    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"No se encontró el modelo en: {MODEL_PATH}")

        print(f"Modelo cargado desde: {MODEL_PATH}")
        self.model = YOLO(str(MODEL_PATH))

    def predict(self, image_path: str):
        results = self.model.predict(
            source=image_path,
            save=False,
            verbose=False,
            conf=0.30,
            iou=0.30
        )
        return results[0]


detector = ProductDetector()


@app.get("/")
def root():
    return {"message": "API usando best.pt correctamente"}


@app.get("/inventory")
def get_inventory():
    inventory = load_inventory()
    return inventory


@app.post("/inventory/in")
def inventory_in(payload: InventoryActionRequest):
    if payload.quantity <= 0:
        raise HTTPException(status_code=400, detail="La cantidad debe ser mayor que 0")

    inventory = load_inventory()
    inventory["stock"] += payload.quantity

    movement = {
        "action": "ingreso",
        "quantity": payload.quantity,
        "stock": inventory["stock"],
        "timestamp": datetime.now().isoformat()
    }
    inventory["movements"].append(movement)
    save_inventory(inventory)

    return movement


@app.post("/inventory/out")
def inventory_out(payload: InventoryActionRequest):
    if payload.quantity <= 0:
        raise HTTPException(status_code=400, detail="La cantidad debe ser mayor que 0")

    inventory = load_inventory()

    if payload.quantity > inventory["stock"]:
        raise HTTPException(
            status_code=400,
            detail=f"No hay suficiente stock. Stock actual: {inventory['stock']}"
        )

    inventory["stock"] -= payload.quantity

    movement = {
        "action": "salida",
        "quantity": payload.quantity,
        "stock": inventory["stock"],
        "timestamp": datetime.now().isoformat()
    }
    inventory["movements"].append(movement)
    save_inventory(inventory)

    return movement


@app.post("/predict", response_model=PredictionResponse)
async def predict_product_count(
    file: UploadFile = File(...),
    expected_count: int = Form(...)
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")

    upload_name = unique_filename(file.filename, prefix="upload_")
    upload_path = UPLOAD_DIR / upload_name

    with open(upload_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = detector.predict(str(upload_path))

    detected_count = 0
    if result.boxes is not None and len(result.boxes) > 0:
        detected_count = len(result.boxes)
        try:
            print("Confidencias detectadas:", result.boxes.conf.tolist())
            print("Clases detectadas:", result.boxes.cls.tolist())
        except Exception:
            pass

    if detected_count == expected_count:
        status = "correcto"
    elif detected_count < expected_count:
        status = "faltan"
    else:
        status = "sobran"

    difference = detected_count - expected_count

    annotated = result.plot()
    result_name = unique_filename(file.filename, prefix="annotated_")
    result_path = RESULT_DIR / result_name

    cv2.imwrite(str(result_path), annotated)

    response = {
        "expected_count": expected_count,
        "detected_count": detected_count,
        "status": status,
        "difference": difference,
        "annotated_image": f"/results/{result_name}"
    }

    save_prediction_log(response)
    return response