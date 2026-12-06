"""Monitor bounded histograms of serving requests without storing feature values."""

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


WINDOW = 500
MIN_SAMPLES = 30
DRIFT_THRESHOLD = .25


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def workspace_day(timestamp):
    zone = os.getenv("AUTOFLOW_TIMEZONE")
    return timestamp.astimezone(ZoneInfo(zone) if zone else None).date()


@contextmanager
def connection(path):
    db = sqlite3.connect(path, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def initialize(path):
    workspace_day(datetime.now(timezone.utc))
    with connection(path) as db:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS traffic (
                id INTEGER PRIMARY KEY, deployment TEXT NOT NULL,
                created TEXT NOT NULL, size INTEGER NOT NULL, latency REAL NOT NULL,
                bins TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS traffic_lookup ON traffic(deployment, id DESC);
            CREATE TABLE IF NOT EXISTS volume (
                deployment TEXT NOT NULL, day TEXT NOT NULL, requests INTEGER NOT NULL,
                rows INTEGER NOT NULL, PRIMARY KEY (deployment, day)
            );
        """)


def encode(frame, baseline):
    columns = []
    for key, spec in baseline.items():
        series = frame[key]
        if spec["kind"] == "number":
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            indices = np.searchsorted(spec["edges"], values, side="right")
            columns.append(np.where(np.isfinite(values), indices, len(spec["edges"]) + 1))
        else:
            mapping = {value: index for index, value in enumerate(spec["values"])}
            other = len(mapping)
            indices = series.astype("string").map(mapping).fillna(other).astype(int)
            columns.append(np.where(series.isna(), other + 1, indices))
    return np.column_stack(columns).tolist()


def build_baseline(frame, kinds):
    baseline = {}
    for key, kind in kinds.items():
        series = frame[key]
        if kind == "number":
            values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
            unique = np.unique(values)
            edges = (unique[:-1] / 2 + unique[1:] / 2) if len(unique) <= 8 else np.unique(
                np.quantile(values, [.1, .25, .5, .75, .9]))
            baseline[key] = {"kind": kind, "edges": edges.tolist(), "width": len(edges) + 2}
        else:
            values = series.astype("string").value_counts().head(12).index.tolist()
            baseline[key] = {"kind": kind, "values": values, "width": len(values) + 2}
    matrix = np.asarray(encode(frame, baseline))
    for index, spec in enumerate(baseline.values()):
        spec["counts"] = np.bincount(matrix[:, index], minlength=spec["width"]).tolist()
    return baseline


def record(path, deployment, frame, baseline, latency):
    created = now()
    day = workspace_day(datetime.fromisoformat(created)).isoformat()
    bins = json.dumps(encode(frame, baseline), separators=(",", ":"))
    with connection(path) as db:
        db.execute("INSERT INTO traffic(deployment,created,size,latency,bins) VALUES(?,?,?,?,?)",
                   (deployment, created, len(frame), latency, bins))
        db.execute("""INSERT INTO volume VALUES(?,?,1,?)
                      ON CONFLICT(deployment,day) DO UPDATE SET
                      requests=requests+1, rows=rows+excluded.rows""",
                   (deployment, day, len(frame)))
        db.execute("""DELETE FROM traffic WHERE deployment=? AND id <
                      (SELECT id FROM traffic WHERE deployment=? ORDER BY id DESC LIMIT 1 OFFSET ?)""",
                   (deployment, deployment, WINDOW - 1))


def traffic_summary(path, deployment=None):
    clause = " WHERE deployment=?" if deployment else ""
    params = (deployment,) if deployment else ()
    with connection(path) as db:
        totals = db.execute(
            f"SELECT coalesce(sum(requests),0), coalesce(sum(rows),0) FROM volume{clause}", params
        ).fetchone()
        history = dict(db.execute(
            f"SELECT day,sum(rows) FROM volume{clause} GROUP BY day ORDER BY day DESC LIMIT 7", params
        ).fetchall())
    today = workspace_day(datetime.now(timezone.utc))
    days = [(today - timedelta(days=offset)).isoformat() for offset in range(6, -1, -1)]
    return {"requests": totals[0], "predictions": totals[1],
            "history": [{"date": day, "count": history.get(day, 0)} for day in days]}


def report(path, deployment, baseline):
    summary = traffic_summary(path, deployment)
    with connection(path) as db:
        traffic = db.execute("""SELECT * FROM traffic WHERE deployment=?
                                ORDER BY id DESC LIMIT ?""", (deployment, WINDOW)).fetchall()
    rows = []
    for event in traffic:
        rows.extend(reversed(json.loads(event["bins"])))
        if len(rows) >= WINDOW:
            break
    matrix = np.asarray(rows[:WINDOW])
    features = []
    for index, (key, spec) in enumerate(baseline.items()):
        score = None
        if len(matrix) >= MIN_SAMPLES:
            actual = np.bincount(matrix[:, index], minlength=spec["width"]).astype(float) + .5
            expected = np.asarray(spec["counts"], dtype=float) + .5
            actual /= actual.sum()
            expected /= expected.sum()
            score = float(np.sum((actual - expected) * np.log(actual / expected)))
        features.append({"feature": key, "kind": spec["kind"], "psi": score,
                         "status": "collecting" if score is None else
                         "drift" if score >= DRIFT_THRESHOLD else "stable"})
    features.sort(key=lambda item: item["psi"] or 0, reverse=True)
    return {**summary, "window_rows": len(matrix), "minimum_rows": MIN_SAMPLES,
            "threshold": DRIFT_THRESHOLD, "features": features,
            "recent": [dict(event)["created"] for event in traffic[:1]],
            "latency_ms": round(float(np.median([event["latency"] for event in traffic])), 1)
            if traffic else None}
