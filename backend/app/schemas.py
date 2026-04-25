from pydantic import BaseModel

class PredictionResponse(BaseModel):
    expected_count: int
    detected_count: int
    status: str
    difference: int
    annotated_image: str