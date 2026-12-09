"""Score a champion and a candidate on the same labeled rows."""

import numpy as np
import pandas as pd
from fastapi import HTTPException
from sklearn.metrics import f1_score, r2_score

from app.datasets import read_csv
from app.lineage import fingerprint
from app.training import prepare


MIN_EXTERNAL_ROWS = 20


def training_digest(run, path):
    saved = run["result"].get("lineage", {}).get("dataset_sha256")
    observed = fingerprint(path)
    if saved is not None and saved != observed:
        raise HTTPException(409, "A training dataset changed after the model was fitted.")
    return observed


def input_signatures(frame, schema):
    """Fingerprint inputs in the representation used by the feature builder."""
    columns = {}
    for field in schema:
        key, kind = field["name"], field["kind"]
        values = frame[key]
        if kind == "number":
            numeric = pd.to_numeric(values, errors="coerce").astype(float)
            columns[key] = numeric.mask(numeric == 0, 0.0)
        elif kind == "date":
            dates = pd.to_datetime(values, errors="coerce", format="mixed", utc=True)
            columns[key] = dates.dt.normalize()
        else:
            columns[key] = values.astype("string").fillna("(missing)")
    return pd.util.hash_pandas_object(pd.DataFrame(columns, index=frame.index), index=False)


def external_evaluation(path, target, schema, training_paths):
    names = [field["name"] for field in schema]
    data = read_csv(path)
    if not set([target, *names]).issubset(data.columns):
        raise ValueError("The evaluation data must contain every input field and the target.")
    labeled = data[[*names, target]].dropna(subset=[target])
    compare = labeled[names].copy()
    for field in schema:
        if field["kind"] == "number":
            key = field["name"]
            parsed = pd.to_numeric(compare[key], errors="coerce")
            if (parsed.isna() & compare[key].notna()).any():
                raise ValueError(f"Evaluation feature '{key}' must contain numeric values.")
            compare[key] = parsed

    signatures = input_signatures(compare, schema)
    training_signatures = set()
    for training_path in training_paths:
        training_signatures.update(input_signatures(read_csv(training_path), schema))
    overlap = signatures.isin(training_signatures)
    novel = signatures[~overlap]
    targets = labeled.loc[novel.index, target]
    if targets.groupby(novel).nunique().gt(1).any():
        raise ValueError("Identical evaluation inputs have conflicting target labels. Correct those rows and try again.")
    keep = novel[~novel.duplicated()].index
    checks = {"uploaded_rows": len(data), "missing_target_rows": len(data) - len(labeled),
              "training_overlap_rows": int(overlap.sum()), "duplicate_input_rows": len(novel) - len(keep)}
    if len(keep) < MIN_EXTERNAL_ROWS:
        raise ValueError(
            f"Release evaluation needs at least {MIN_EXTERNAL_ROWS} distinct labeled rows. "
            f"{len(keep)} remain after removing {checks['missing_target_rows']} unlabeled rows, "
            f"{checks['training_overlap_rows']} rows overlapping a training snapshot, "
            f"and {checks['duplicate_input_rows']} repeated input rows."
        )
    return compare.loc[keep], targets.loc[keep], checks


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
    data_checks = None
    try:
        if evaluation:
            evaluation_path = store.inputs / f"{evaluation['id']}.csv"
            digest = fingerprint(evaluation_path)
            if digest in known:
                raise ValueError("Upload a separate labeled dataset for release evaluation.")
            sources = (champion_path,) if known[0] == known[1] else (champion_path, candidate_path)
            compare, truth, data_checks = external_evaluation(evaluation_path, target, schema, sources)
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
            "split": split, "data_checks": data_checks, "champion": champion["id"], "candidate": candidate["id"]}
