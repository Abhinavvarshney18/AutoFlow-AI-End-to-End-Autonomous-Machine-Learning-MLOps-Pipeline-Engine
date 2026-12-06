"""Score a champion and a candidate on the same labeled rows."""

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.metrics import f1_score, r2_score

from app.datasets import read_csv
from app.lineage import fingerprint
from app.training import prepare


def training_digest(run, path):
    saved = run["result"].get("lineage", {}).get("dataset_sha256")
    observed = fingerprint(path)
    if saved is not None and saved != observed:
        raise HTTPException(409, "A training dataset changed after the model was fitted.")
    return observed


def score_gate(store, champion, candidate, champion_artifact, candidate_artifact, evaluation, max_drop):
    task = champion_artifact["task"]
    target = champion_artifact["target"]
    schema = champion_artifact["schema"]
    labels = (champion_artifact["confusion"] or {}).get("labels")
    if (task != candidate_artifact["task"] or target != candidate_artifact["target"] or
            {item["name"]: item["kind"] for item in schema} !=
            {item["name"]: item["kind"] for item in candidate_artifact["schema"]} or
            labels != (candidate_artifact["confusion"] or {}).get("labels")):
        raise HTTPException(422, "The candidate must have the same input types, target, and output labels.")
    names = [column["name"] for column in schema]
    champion_path = store.inputs / f"{champion['dataset_id']}.csv"
    candidate_path = store.inputs / f"{candidate['dataset_id']}.csv"
    known = (training_digest(champion, champion_path), training_digest(candidate, candidate_path))
    try:
        if evaluation:
            evaluation_path = store.inputs / f"{evaluation['id']}.csv"
            digest = fingerprint(evaluation_path)
            if digest in known:
                raise ValueError("Upload a separate labeled dataset for release evaluation.")
            data = read_csv(evaluation_path)
            if not set([target, *names]).issubset(data.columns):
                raise ValueError("The evaluation data must contain every input field and the target.")
            data = data[[*names, target]].dropna(subset=[target]).drop_duplicates()
            compare = data[names].copy()
            for column in schema:
                key = column["name"]
                if column["kind"] == "number":
                    parsed = pd.to_numeric(compare[key], errors="coerce")
                    if (parsed.isna() & compare[key].notna()).any():
                        raise ValueError(f"Evaluation feature '{key}' must contain numeric values.")
                    compare[key] = parsed
            if len(compare) < 20:
                raise ValueError("Release evaluation requires at least 20 usable labeled rows.")
            truth = data[target]
            dataset_id = evaluation["id"]
            split = "external"
        else:
            if known[0] != known[1]:
                raise ValueError("Use a separate labeled evaluation dataset for models trained on different snapshots.")
            _, _, compare, _, truth, _, _ = prepare(read_csv(candidate_path), target, task)
            compare = compare[names]
            digest = known[0]
            dataset_id = candidate["dataset_id"]
            split = "holdout"
        reference_prediction = champion_artifact["pipeline"].predict(compare)
        candidate_prediction = candidate_artifact["pipeline"].predict(compare)
        if task == "classification":
            truth = truth.astype(str)
            if set(truth) != set(labels):
                raise ValueError("The evaluation data must cover the champion's full set of target classes.")
            reference_score = f1_score(truth, reference_prediction, labels=labels, average="macro", zero_division=0)
            candidate_score = f1_score(truth, candidate_prediction, labels=labels, average="macro", zero_division=0)
            metric = "Macro F1"
        else:
            truth = pd.to_numeric(truth, errors="coerce").astype(float)
            if not np.isfinite(truth).all() or truth.nunique() < 2:
                raise ValueError("Regression evaluation requires a finite, varying numeric target.")
            reference_score = r2_score(truth, reference_prediction)
            candidate_score = r2_score(truth, candidate_prediction)
            metric = "R²"
    except (KeyError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"passed": bool(candidate_score >= reference_score - max_drop),
            "metric": metric, "champion_score": float(reference_score), "candidate_score": float(candidate_score),
            "max_drop": max_drop, "rows": len(compare), "dataset_id": dataset_id, "dataset_sha256": digest,
            "split": split, "champion": champion["id"], "candidate": candidate["id"]}
