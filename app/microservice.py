"""Application included in every exported model bundle."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI

from app.monitoring import initialize, report
from app.serving import PredictionInput, explain, inference


@asynccontextmanager
async def lifespan(app):
    model = Path(os.getenv("AUTOFLOW_MODEL_FILE", "model.joblib"))
    database = Path(os.getenv("AUTOFLOW_MONITOR_DB", "monitor.sqlite"))
    database.parent.mkdir(parents=True, exist_ok=True)
    initialize(database)
    app.state.artifact = joblib.load(model)
    app.state.database = database
    yield


app = FastAPI(title="AutoFlow AI · Model API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "target": app.state.artifact["target"]}


@app.post("/predict")
def predict(payload: PredictionInput):
    return inference(app.state.artifact, payload, app.state.database, "model")


@app.get("/explain")
def explanation():
    return explain(app.state.artifact)


@app.get("/monitor")
def monitor():
    return report(app.state.database, "model", app.state.artifact["baseline"])
