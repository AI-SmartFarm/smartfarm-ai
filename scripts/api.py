"""HTTP wrapper around DiagnosisPipeline, so the Spring Boot backend can call the model over the network
instead of shelling out to the CLI. The model loads once at process startup, not per-request.

Run:
  uvicorn api:app --app-dir scripts --host 0.0.0.0 --port 8000

Backend side: POST multipart/form-data to /diagnose with an `image` file part and a `crop` field
(one of pepper/strawberry/lettuce/cucumber/tomato); response body is the same JSON full_pipeline.py prints.

Auth: AI_SERVICE_JWT_SECRET verifies HS256 Bearer tokens. API_KEY allows legacy X-API-Key during migration. Do this
whenever the server is reachable from outside the local machine (e.g. through a tunnel); /health stays open.
"""
import io
import os

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image

from diagnosis_pipeline import CROPS, DiagnosisPipeline
from model_settings import model_settings

from service_auth import require_service_auth

app = FastAPI(title="smartfarm-ai diagnosis service")
defaults = model_settings()

pipeline = DiagnosisPipeline(
    detector_path=os.environ.get("DETECTOR_PATH", defaults['detector_path']),
    categories_path=os.environ.get("CATEGORIES_PATH", defaults['categories_path']),
    knowledge_path=os.environ.get("KNOWLEDGE_PATH", defaults['knowledge_path']),
    severity_dir=os.environ.get("SEVERITY_DIR", defaults['severity_dir']),
    resolution=int(os.environ.get("DETECTOR_RESOLUTION", defaults['resolution'])),
)

# Stored by the backend in diagnosis.model_version (VARCHAR(30)), so results can be traced to the model that made
# them. Change it whenever DETECTOR_PATH or SEVERITY_DIR points at a different model.
MODEL_VERSION = os.environ.get("MODEL_VERSION", defaults['model_version'])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ping", dependencies=[Depends(require_service_auth)])
def ping():
    """Like /health but behind the API key, so a caller can confirm its key is accepted."""
    return {"status": "ok"}


@app.post("/diagnose", dependencies=[Depends(require_service_auth)])
async def diagnose(
    image: UploadFile = File(...),
    crop: str = Form(...),
    threshold: float = Form(0.15, gt=0, le=1),
    tiles: int = Form(1, ge=1, le=4),
):
    if crop not in CROPS:
        raise HTTPException(status_code=400, detail=f"unknown crop '{crop}', expected one of {CROPS}")

    raw = await image.read()
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()  # open() only reads the header; decode now so a truncated file is a 400, not a 500 mid-inference
    except Exception:
        raise HTTPException(status_code=400, detail="uploaded file is not a readable image")

    return {**pipeline.diagnose(img, crop, threshold=threshold, tiles=tiles), "model_version": MODEL_VERSION}
