"""FastAPI application exposing the dance movement analysis pipeline."""
from __future__ import annotations

import contextlib
import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from .video_analysis import MovementAnalysisError, process_dance_video


OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

app = FastAPI(title="Dance Movement Analysis API", version="0.1.0")


@app.on_event("startup")
async def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@app.post("/analyze")
async def analyze_video(file: UploadFile = File(...)) -> JSONResponse:
    if not file.content_type or "video" not in file.content_type:
        raise HTTPException(status_code=400, detail="Uploaded file must be a video.")

    analysis_id = uuid4().hex
    input_path = OUTPUT_DIR / f"{analysis_id}_{file.filename or 'input.mp4'}"
    output_path = OUTPUT_DIR / f"{analysis_id}.mp4"

    try:
        with input_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        summary = process_dance_video(input_path, output_path)
    except MovementAnalysisError as exc:  # pragma: no cover - defensive branch
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        with contextlib.suppress(FileNotFoundError):
            input_path.unlink(missing_ok=True)

    response_payload = {
        "analysis_id": analysis_id,
        "summary": summary.to_dict(),
        "download_url": f"/analysis/{analysis_id}",
    }

    return JSONResponse(response_payload)


@app.get("/analysis/{analysis_id}")
async def download_analysis(analysis_id: str) -> FileResponse:
    output_path = OUTPUT_DIR / f"{analysis_id}.mp4"
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="Analysis result not found.")

    return FileResponse(output_path, media_type="video/mp4", filename=f"{analysis_id}.mp4")
