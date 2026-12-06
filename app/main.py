import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from hmac import compare_digest
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

import joblib
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StringConstraints, field_validator

from app.bundle import package
from app.datasets import MAX_UPLOAD, examples, read_csv, validate_csv
from app.lineage import fingerprint, provenance
from app.monitoring import record, report, traffic_summary
from app.quality import score_gate
from app.releases import ReleaseRegistry, route_to_candidate
from app.serving import PredictionInput, explain, inference, prediction_frame
from app.store import Store
from app.training import train


ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
LOGGER = logging.getLogger("autoflow")


class RunInput(BaseModel):
    dataset_id: str
    name: str = Field(min_length=1, max_length=100)
    target: str
    task: Literal["auto", "classification", "regression"] = "auto"
    budget: int = Field(16, ge=10, le=40)
    auto_deploy: bool = True
    model_family: Literal["auto", "linear", "forest", "boosting", "neural"] = "auto"

    @field_validator("name", mode="before")
    @classmethod
    def trim_name(cls, value):
        return value.strip() if isinstance(value, str) else value


class DeploymentInput(BaseModel):
    active: bool = True


class ReleaseInput(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
    slug: str = Field(pattern=r"^[a-z0-9](?:[a-z0-9-]{0,47}[a-z0-9])?$")
    run_id: str


class CandidateInput(BaseModel):
    run_id: str
    evaluation_dataset_id: str | None = None
    max_drop: float = Field(.03, ge=0, le=.5)
    min_requests: int = Field(5, ge=3, le=100)
    max_p95_ms: float = Field(500, ge=.01, le=5000)
    max_error_rate: float = Field(.05, ge=0, le=.5)


class RolloutInput(BaseModel):
    attempt_id: str
    action: Literal["shadow", "canary", "promote", "abort"]
    percent: int = Field(20, ge=1, le=50)


class RollbackInput(BaseModel):
    champion: str


class RetrainInput(BaseModel):
    dataset_id: str
    budget: int = Field(16, ge=10, le=40)


@lru_cache(maxsize=8)
def load_artifact(path, expected=None):
    if expected is not None and fingerprint(path) != expected:
        raise HTTPException(503, "The stored model failed its integrity check.")
    return joblib.load(path)


class Worker:
    def __init__(self, store, registry=None):
        self.store = store
        self.registry = registry
        self.wake = threading.Event()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True, name="autoflow-trainer")

    def loop(self):
        while not self.stopping.is_set():
            self.wake.clear()
            run = self.store.claim()
            if run is None:
                self.wake.wait(timeout=2)
                continue
            try:
                self.execute(run)
            except Exception as exc:
                LOGGER.exception("Training failed for %s", run["id"])
                message = str(exc) if isinstance(exc, ValueError) else "Training failed. Check the service logs."
                self.store.fail(run["id"], message)

    def execute(self, run):
        live = {}

        def progress(percentage, message, **updates):
            if self.stopping.is_set():
                raise InterruptedError("Worker stopping")
            live.update(updates)
            if not self.store.progress(run["id"], percentage, message, live):
                raise InterruptedError("Run canceled")

        if self.stopping.is_set():
            return
        try:
            dataset_path = self.store.inputs / f"{run['dataset_id']}.csv"
            lineage = provenance(run, dataset_path)
            if run["config"].get("expected_dataset_hash", lineage["dataset_sha256"]) != lineage["dataset_sha256"]:
                raise ValueError("The training dataset changed before replay.")
            result, artifact = train(read_csv(dataset_path), run["config"], self.store.history(), progress)
            progress(96, "Packaging the model and inference service")
        except InterruptedError:
            return
        final = self.store.artifacts / f"{run['id']}.joblib"
        staging = final.with_suffix(".joblib.tmp")
        joblib.dump(artifact, staging, compress=3)
        staging.replace(final)
        lineage["artifact_sha256"] = fingerprint(final)
        lineage["replayed_from"] = run["config"].get("replayed_from")
        result["lineage"] = lineage
        package(final, final.with_suffix(".zip"), result)
        self.store.complete(run, result)
        if self.registry and run["id"] == "demo-churn" and self.store.run(run["id"])["status"] == "completed":
            self.registry.create("customer-churn", "Customer churn", run["id"], seed=True)

    def stop(self):
        self.stopping.set()
        self.wake.set()
        self.thread.join(timeout=20)


def seed(store):
    for dataset_id, name, target, task, frame in examples():
        if store.dataset(dataset_id) is None:
            store.write_dataset(frame, frame.to_csv(index=False).encode("utf-8"), name,
                                f"{dataset_id}.csv", dataset_id, target)
        demo_names = {"demo-churn": "Customer churn baseline", "demo-homes": "House price forecast",
                      "demo-iris": "Iris species classifier"}
        store.create_run({"dataset_id": dataset_id, "target": target, "task": task,
                          "name": demo_names[dataset_id], "budget": 10,
                          "auto_deploy": dataset_id == "demo-churn"}, run_id=dataset_id)
    store.create_run({"dataset_id": "demo-churn", "target": "churned", "task": "classification",
                      "name": "Customer churn neural challenger", "budget": 16,
                      "model_family": "neural", "auto_deploy": False}, run_id="demo-churn-neural")


def create_app(directory=None, seed_demo=None, workspace_key=None, viewer_key=None):
    store = Store(directory or os.getenv("AUTOFLOW_DATA_DIR", "data"))
    registry = ReleaseRegistry(store.database)
    operator = workspace_key if workspace_key is not None else os.getenv("AUTOFLOW_WORKSPACE_KEY", "")
    viewer = viewer_key if viewer_key is not None else os.getenv("AUTOFLOW_VIEWER_KEY", "")
    for key in (operator, viewer):
        if key and (len(key) < 32 or any(not 33 <= ord(character) <= 126 for character in key)):
            raise ValueError("Workspace keys require at least 32 printable characters without spaces.")
    if viewer and (not operator or viewer == operator):
        raise ValueError("Viewer access requires a separate operator key.")
    if seed_demo is None:
        seed_demo = os.getenv("AUTOFLOW_SEED_DEMO", "1") == "1"

    @asynccontextmanager
    async def lifespan(_app):
        store.initialize()
        registry.initialize()
        if seed_demo:
            seed(store)
            baseline = store.run("demo-churn")
            if baseline and baseline["status"] == "completed":
                registry.create("customer-churn", "Customer churn", baseline["id"], seed=True)
        worker = Worker(store, registry if seed_demo else None)
        worker.thread.start()
        _app.state.worker = worker
        try:
            yield
        finally:
            worker.stop()

    app = FastAPI(title="AutoFlow AI", version="2.0.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    if operator:
        build_schema = app.openapi

        def protected_schema():
            schema = build_schema()
            schema.setdefault("components", {}).setdefault("securitySchemes", {})["WorkspaceKey"] = {
                "type": "http", "scheme": "bearer",
            }
            for path, operations in schema["paths"].items():
                if path.startswith("/api/") and path != "/api/access":
                    for operation in operations.values():
                        operation["security"] = [{"WorkspaceKey": []}]
            return schema

        app.openapi = protected_schema

    @app.middleware("http")
    async def workspace_access(request: Request, call_next):
        path = request.url.path
        if operator and path.startswith("/api/") and path != "/api/access":
            scheme, _, supplied = request.headers.get("Authorization", "").partition(" ")
            if scheme.lower() != "bearer" or not supplied.isascii():
                supplied = ""
            if not compare_digest(operator, supplied):
                if not viewer or not compare_digest(viewer, supplied):
                    return JSONResponse({"detail": "A workspace access key is required."}, status_code=401,
                                        headers={"WWW-Authenticate": "Bearer"})
                if request.method not in ("GET", "HEAD"):
                    return JSONResponse({"detail": "This key has read-only access."}, status_code=403)
        response = await call_next(request)
        if path.startswith("/api/") and not response.headers.get("content-disposition"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/access")
    def access():
        return {"protected": bool(operator)}

    def dataset_or_404(dataset_id):
        dataset = store.dataset(dataset_id)
        if dataset is None:
            raise HTTPException(404, "Dataset not found.")
        return dataset

    def run_or_404(run_id):
        run = store.run(run_id)
        if run is None:
            raise HTTPException(404, "Experiment not found.")
        return run

    def artifact_for(run):
        path = store.artifacts / f"{run['id']}.joblib"
        if not path.is_file():
            raise HTTPException(503, "The saved model is unavailable.")
        expected = (run["result"] or {}).get("lineage", {}).get("artifact_sha256")
        return load_artifact(path.resolve(), expected)

    def completed_run(run_id):
        run = run_or_404(run_id)
        if run["status"] != "completed":
            raise HTTPException(409, "Select a completed model version.")
        return run

    def deployment_for(run_id):
        run = run_or_404(run_id)
        if run["deployed"] is None:
            raise HTTPException(404, "Deployment not found.")
        return run

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "training_worker": app.state.worker.thread.is_alive()}

    @app.get("/api/overview")
    def overview():
        runs = store.runs()
        datasets = store.datasets()
        deployments = store.deployments()
        releases = registry.list()
        return {"runs": runs[:6], "deployments": deployments[:3],
                "releases": releases[:4],
                "counts": {"experiments": len(runs), "datasets": len(datasets),
                           "active": sum(item["active"] for item in deployments),
                           "releases": len(releases),
                           "training": sum(run["status"] in ("queued", "running") for run in runs),
                           "completed": sum(run["status"] == "completed" for run in runs)},
                "traffic": traffic_summary(store.database)}

    @app.get("/api/datasets")
    def list_datasets():
        return store.datasets()

    @app.post("/api/datasets", status_code=201)
    def upload_dataset(file: UploadFile = File(...)):
        name = Path((file.filename or "").replace("\\", "/")).name
        if not name.lower().endswith(".csv"):
            raise HTTPException(422, "Choose a .csv file.")
        if len(name) > 200 or not name.isprintable():
            raise HTTPException(422, "Use a printable file name of up to 200 characters.")
        raw = file.file.read(MAX_UPLOAD + 1)
        try:
            frame = validate_csv(raw)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return store.write_dataset(frame, raw, name[:-4] or "Dataset", name)

    @app.get("/api/datasets/{dataset_id}")
    def dataset(dataset_id: str):
        return dataset_or_404(dataset_id)

    @app.get("/api/datasets/{dataset_id}/download")
    def download_dataset(dataset_id: str):
        item = dataset_or_404(dataset_id)
        return FileResponse(store.inputs / f"{dataset_id}.csv", media_type="text/csv", filename=item["file_name"])

    @app.get("/api/runs")
    def list_runs():
        return store.runs()

    @app.post("/api/runs", status_code=202)
    def start_training(payload: RunInput):
        item = dataset_or_404(payload.dataset_id)
        columns = {column["name"] for column in item["profile"]["columns"]}
        if payload.target not in columns:
            raise HTTPException(422, "The target column is not in the selected dataset.")
        run = store.create_run(payload.model_dump())
        app.state.worker.wake.set()
        return run

    @app.get("/api/runs/{run_id}")
    def run_details(run_id: str):
        return run_or_404(run_id)

    @app.post("/api/runs/{run_id}/cancel")
    def cancel_training(run_id: str):
        run_or_404(run_id)
        if not store.cancel(run_id):
            raise HTTPException(409, "Only a queued or running experiment can be canceled.")
        return run_or_404(run_id)

    @app.post("/api/runs/{run_id}/retry", status_code=202)
    def retry_training(run_id: str):
        source = run_or_404(run_id)
        if source["status"] not in ("canceled", "failed"):
            raise HTTPException(409, "Retry is available for canceled or failed runs.")
        run = store.create_run({**source["config"], "name": f"{source['name'][:92]} retry",
                                "auto_deploy": False, "retried_from": run_id})
        app.state.worker.wake.set()
        return run

    @app.post("/api/runs/{run_id}/replay", status_code=202)
    def replay_training(run_id: str):
        source = completed_run(run_id)
        result = source["result"]
        lineage = result.get("lineage")
        if not lineage:
            raise HTTPException(409, "Reproducible replay requires a training manifest.")
        current = provenance(source, store.inputs / f"{source['dataset_id']}.csv")
        if any(lineage[key] != current[key] for key in ("dataset_sha256", "engine_sha256", "python", "versions")):
            raise HTTPException(409, "Replay requires the original dataset, training engine, and dependency versions.")
        run = store.create_run({**source["config"], "name": f"{source['name'][:91]} replay",
                                "auto_deploy": False, "replayed_from": run_id,
                                "expected_dataset_hash": lineage["dataset_sha256"], "search_plan": result["search_plan"]})
        app.state.worker.wake.set()
        return run

    @app.get("/api/runs/{run_id}/bundle")
    def download_bundle(run_id: str):
        run = run_or_404(run_id)
        if run["status"] != "completed":
            raise HTTPException(409, "The model package is available after training completes.")
        path = store.artifacts / f"{run_id}.zip"
        if not path.is_file():
            raise HTTPException(503, "The model package is unavailable.")
        return FileResponse(path, media_type="application/zip", filename=f"autoflow-{run_id}.zip")

    @app.get("/api/deployments")
    def list_deployments():
        return store.deployments()

    @app.put("/api/deployments/{run_id}")
    def deploy(run_id: str, payload: DeploymentInput):
        run = run_or_404(run_id)
        if run["status"] != "completed":
            raise HTTPException(409, "Wait for training to complete before deploying.")
        if run["deployed"] is None and not payload.active:
            raise HTTPException(404, "Deployment not found.")
        artifact_for(run)
        store.deploy(run_id, payload.active)
        return {"id": run_id, "active": payload.active, "url": f"/api/deployments/{run_id}/predict"}

    @app.post("/api/deployments/{run_id}/predict")
    def predict(run_id: str, payload: PredictionInput):
        run = deployment_for(run_id)
        if not run["deployed"]:
            raise HTTPException(409, "This deployment is paused.")
        return inference(artifact_for(run), payload, store.database, run_id)

    @app.get("/api/deployments/{run_id}/explain")
    def explanation(run_id: str):
        return explain(artifact_for(deployment_for(run_id)))

    @app.get("/api/deployments/{run_id}/monitor")
    def monitor(run_id: str):
        run = deployment_for(run_id)
        return report(store.database, run_id, artifact_for(run)["baseline"])

    @app.get("/api/runs/{run_id}/sample")
    def sample_request(run_id: str):
        run = run_or_404(run_id)
        if run["status"] != "completed":
            raise HTTPException(409, "The sample request is available after training completes.")
        return {"records": json.loads(run["result"]["sample"]), "explain": True}

    @app.get("/api/releases")
    def list_releases():
        return registry.list()

    @app.post("/api/releases", status_code=201)
    def create_release(payload: ReleaseInput):
        run = completed_run(payload.run_id)
        artifact_for(run)
        return registry.create(payload.slug, payload.name, run["id"])

    @app.get("/api/releases/{slug}")
    def release_details(slug: str):
        release = registry.get(slug)
        champion = completed_run(release["champion"])
        release["sample"] = json.loads(champion["result"]["sample"])
        release["schema"] = champion["result"]["schema"]
        release["champion_name"] = champion["name"]
        return release

    @app.post("/api/releases/{slug}/candidates", status_code=201)
    def stage_candidate(slug: str, payload: CandidateInput):
        release = registry.get(slug, False)
        if release["active_attempt"] or release["champion"] == payload.run_id:
            raise HTTPException(409, "Choose a different model and finish any active rollout first.")
        champion = completed_run(release["champion"])
        candidate = completed_run(payload.run_id)
        evaluation = dataset_or_404(payload.evaluation_dataset_id) if payload.evaluation_dataset_id else None
        gate = score_gate(store, champion, candidate, artifact_for(champion), artifact_for(candidate),
                          evaluation, payload.max_drop)
        return registry.stage(slug, champion["id"], candidate["id"], gate, payload.model_dump())

    @app.post("/api/releases/{slug}/rollout")
    def rollout(slug: str, payload: RolloutInput):
        return registry.transition(slug, payload.attempt_id, payload.action, payload.percent)

    @app.post("/api/releases/{slug}/rollback")
    def rollback(slug: str, payload: RollbackInput):
        return registry.rollback(slug, payload.champion)

    def candidate_inference(slug, attempt, phase, payload, frame):
        started = perf_counter()
        try:
            artifact = artifact_for(completed_run(attempt["candidate"]))
            result = inference(artifact, payload, None, attempt["candidate"], frame)
        except Exception:
            LOGGER.exception("Candidate %s failed in %s", attempt["candidate"], phase)
            rolled_back = registry.observe(slug, attempt["id"], phase, False, (perf_counter() - started) * 1000)
            return None, rolled_back, None
        return result, registry.observe(slug, attempt["id"], phase, True, result["latency_ms"]), artifact

    @app.post("/api/releases/{slug}/predict")
    def release_predict(slug: str, payload: PredictionInput, background: BackgroundTasks, request: Request):
        release = registry.get(slug, False)
        champion = completed_run(release["champion"])
        artifact = artifact_for(champion)
        if payload.explain and len(payload.records) > 5:
            raise HTTPException(422, "Request local explanations for up to 5 rows.")
        frame = prediction_frame(payload.records, artifact["schema"])
        request_id = request.headers.get("X-Request-ID", "")[:100] or uuid4().hex
        attempt = release["attempt"]
        route, rolled_back = "champion", False
        if attempt and attempt["phase"] == "canary" and route_to_candidate(request_id, attempt["id"], attempt["traffic"]):
            result, rolled_back, candidate = candidate_inference(slug, attempt, "canary", payload, frame)
            if result is not None and not rolled_back:
                record(store.database, attempt["candidate"], frame, candidate["baseline"], result["latency_ms"])
                return {**result, "endpoint": slug, "route": "canary", "request_id": request_id}
            route = "fallback"
        result = inference(artifact, payload, store.database, champion["id"], frame)
        if attempt and attempt["phase"] == "shadow":
            background.add_task(candidate_inference, slug, attempt, "shadow",
                                payload.model_copy(update={"explain": False}), frame)
        return {**result, "endpoint": slug, "route": route, "request_id": request_id,
                "rolled_back": rolled_back}

    @app.get("/api/releases/{slug}/monitor")
    def release_monitor(slug: str):
        release = registry.get(slug, False)
        run = completed_run(release["champion"])
        return report(store.database, run["id"], artifact_for(run)["baseline"])

    @app.post("/api/releases/{slug}/retrain", status_code=202)
    def release_retrain(slug: str, payload: RetrainInput):
        release = registry.get(slug, False)
        champion = completed_run(release["champion"])
        drift = report(store.database, champion["id"], artifact_for(champion)["baseline"])
        if not any(feature["status"] == "drift" for feature in drift["features"]):
            raise HTTPException(409, "A detected drift signal is required to queue drift-driven training.")
        dataset = dataset_or_404(payload.dataset_id)
        if (dataset["id"] == champion["dataset_id"] or
                fingerprint(store.inputs / f"{dataset['id']}.csv") ==
                fingerprint(store.inputs / f"{champion['dataset_id']}.csv")):
            raise HTTPException(422, "Choose a fresh labeled dataset for retraining.")
        required = {champion["result"]["target"], *(column["name"] for column in champion["result"]["schema"])}
        if not required.issubset(column["name"] for column in dataset["profile"]["columns"]):
            raise HTTPException(422, "The dataset needs the champion's input columns and target.")
        run = store.create_run({
            "name": f"{release['name'][:80]} drift retraining", "dataset_id": dataset["id"],
            "target": champion["result"]["target"], "task": champion["result"]["task"],
            "budget": payload.budget, "auto_deploy": False, "retrained_from": champion["id"],
        })
        registry.log_retraining(slug, champion["id"], run["id"])
        app.state.worker.wake.set()
        return run

    return app


app = create_app()
