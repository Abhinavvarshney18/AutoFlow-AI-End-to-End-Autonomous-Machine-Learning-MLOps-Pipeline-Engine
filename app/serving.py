"""Inference, request validation, and model-agnostic explanations."""

import json
import math
from time import perf_counter

import numpy as np
import pandas as pd
from fastapi import HTTPException
from pydantic import BaseModel, Field, StrictBool, StrictFloat, StrictInt, StrictStr

from app.monitoring import record


class PredictionInput(BaseModel):
    records: list[dict[str, StrictStr | StrictInt | StrictFloat | StrictBool | None]] = Field(
        min_length=1, max_length=500)
    explain: bool = False


def prediction_frame(records, schema):
    expected = {column["name"]: column["kind"] for column in schema}
    cleaned = []
    for index, row in enumerate(records, start=1):
        extra = row.keys() - expected.keys()
        if extra:
            raise HTTPException(422, f"Record {index} has unknown fields: {', '.join(sorted(extra))}.")
        if not row:
            raise HTTPException(422, f"Record {index} must contain at least one model feature.")
        values = {}
        for key, kind in expected.items():
            value = row.get(key)
            if value is None or value == "":
                values[key] = None
                continue
            if kind == "number":
                try:
                    number = float(value)
                except (ValueError, TypeError, OverflowError):
                    number = math.nan
                if not math.isfinite(number):
                    raise HTTPException(422, f"Record {index}, '{key}' needs a finite number.")
                values[key] = number
            elif kind == "date" and (not isinstance(value, str) or pd.isna(
                    pd.to_datetime(value, errors="coerce", format="mixed", utc=True))):
                raise HTTPException(422, f"Record {index}, '{key}' needs a valid date string.")
            else:
                if len(str(value)) > 4096:
                    raise HTTPException(422, f"Record {index}, '{key}' is longer than 4096 characters.")
                values[key] = value
        cleaned.append(values)
    return pd.DataFrame(cleaned, columns=list(expected))


def local_explanations(model, frame, predictions, classification):
    explanations = []
    for index in range(len(frame)):
        row = frame.iloc[[index]].reset_index(drop=True)
        alternatives = pd.concat([row] * len(frame.columns), ignore_index=True)
        for offset, feature in enumerate(frame):
            alternatives.loc[offset, feature] = np.nan
        if classification:
            label = list(model.classes_).index(predictions[index])
            original = model.predict_proba(row)[0, label]
            effects = original - model.predict_proba(alternatives)[:, label]
        else:
            effects = predictions[index] - model.predict(alternatives)
        explanations.append(sorted(
            [{"feature": name, "effect": float(effect)} for name, effect in zip(frame, effects)],
            key=lambda item: abs(item["effect"]), reverse=True,
        ))
    return explanations


def inference(artifact, payload, database, deployment, frame=None):
    if payload.explain and len(payload.records) > 5:
        raise HTTPException(422, "Request local explanations for up to 5 rows.")
    if frame is None:
        frame = prediction_frame(payload.records, artifact["schema"])
    model = artifact["pipeline"]
    classification = artifact["task"] == "classification"
    started = perf_counter()
    try:
        predictions = model.predict(frame)
    except (ValueError, FloatingPointError) as exc:
        raise HTTPException(422, "The model could not process these feature values.") from exc
    if not classification and not np.isfinite(predictions).all():
        raise HTTPException(422, "The model returned a nonfinite result for these feature values.")
    result = {"predictions": predictions.tolist(), "model": deployment}
    if classification:
        labels = model.classes_.tolist()
        result["probabilities"] = [dict(zip(labels, row)) for row in model.predict_proba(frame).tolist()]
    if payload.explain:
        result["explanations"] = local_explanations(model, frame, predictions, classification)
    latency = (perf_counter() - started) * 1000
    if database is not None:
        record(database, deployment, frame, artifact["baseline"], latency)
    result["latency_ms"] = round(latency, 2)
    return result


def explain(artifact):
    return {"task": artifact["task"], "target": artifact["target"], "schema": artifact["schema"],
            "importance": artifact["importance"], "sample": json.loads(artifact["sample"]),
            "confusion": artifact["confusion"]}
