import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent.parent
FILES = ["__init__.py", "features.py", "serving.py", "monitoring.py", "microservice.py"]

DOCKERFILE = """FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
WORKDIR /service
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home autoflow
COPY app app
COPY model.joblib .
USER autoflow
ENV AUTOFLOW_MONITOR_DB=/home/autoflow/monitor.sqlite
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "app.microservice:app", "--host", "0.0.0.0", "--port", "8000"]
"""

README = """# AutoFlow AI model API

This bundle includes the fitted model, feature engineering, preprocessing, and input schema.
Install the pinned dependencies with Python 3.11 and run:

    python -m pip install -r requirements.txt
    python -m uvicorn app.microservice:app --host 127.0.0.1 --port 8000

Or use Docker:

    docker build -t autoflow-model .
    docker run --rm -p 127.0.0.1:8000:8000 autoflow-model

Open http://127.0.0.1:8000/docs to inspect the API. Send sample-request.json as the
JSON body of POST /predict. GET /explain describes the input schema and global
permutation importances. GET /monitor returns live traffic and data drift.

Set AUTOFLOW_MONITOR_DB to a path on a mounted writable volume to persist
monitoring history across container replacements. The API runs without an
authentication layer. Use trusted network access or an authenticated gateway.
Only run bundles you trust because joblib deserializes Python models.
"""


def package(model_path, bundle_path, result):
    staging = bundle_path.with_suffix(".zip.tmp")
    with ZipFile(staging, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(model_path, "model.joblib")
        archive.write(ROOT / "requirements-serving.txt", "requirements.txt")
        for name in FILES:
            archive.write(ROOT / "app" / name, f"app/{name}")
        archive.writestr("Dockerfile", DOCKERFILE)
        archive.writestr("README.md", README)
        archive.writestr("schema.json", json.dumps(result["schema"], indent=2))
        archive.writestr("sample-request.json", json.dumps(
            {"records": json.loads(result["sample"]), "explain": True}, indent=2))
        archive.writestr("evaluation.json", json.dumps(
            {"metric": result["metric"], "metrics": result["metrics"], "winner": result["winner"],
             "importance": result["importance"], "validation": result["details"]}, indent=2))
        if "lineage" in result:
            archive.writestr("manifest.json", json.dumps(
                {**result["lineage"], "search_plan": result["search_plan"], "seed": result["seed"],
                 "task": result["task"], "target": result["target"], "model_selection": result.get("selection", "auto"),
                 "trial_budget": len(result["trials"])}, indent=2))
    staging.replace(bundle_path)
