import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from zipfile import ZipFile

from fastapi.testclient import TestClient

from app.datasets import examples
from app.main import create_app


class WorkflowTest(unittest.TestCase):
    def upload(self, client, example):
        _, name, target, _, frame = example
        response = client.post("/api/datasets", files={"file": (
            f"{name}.csv", frame.to_csv(index=False).encode(), "text/csv"
        )})
        self.assertEqual(response.status_code, 201, response.text)
        data = response.json()
        self.assertEqual(data["profile"]["rows"], len(frame))
        self.assertEqual(client.get(f"/api/datasets/{data['id']}/download").status_code, 200)
        return data["id"], target

    def train(self, client, dataset, target, task, auto_deploy):
        response = client.post("/api/runs", json={
            "name": f"{task} workflow", "dataset_id": dataset, "target": target,
            "task": "auto", "budget": 10, "auto_deploy": auto_deploy,
        })
        self.assertEqual(response.status_code, 202, response.text)
        run_id = response.json()["id"]
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            run = client.get(f"/api/runs/{run_id}").json()
            if run["status"] in ("completed", "failed"):
                break
            time.sleep(.2)
        self.assertEqual(run["status"], "completed", run.get("error"))
        self.assertEqual(run["result"]["task"], task)
        self.assertEqual(len(run["result"]["trials"]), 10)
        self.assertEqual(len(run["result"]["leaderboard"]), 4)
        self.assertGreaterEqual(sum(
            trial.get("family") == "neural" for trial in run["result"]["trials"]
        ), 3)
        return run_id

    def verify_bundle(self, client, run_id, directory):
        archive = client.get(f"/api/runs/{run_id}/bundle")
        self.assertEqual(archive.status_code, 200)
        with ZipFile(io.BytesIO(archive.content)) as package:
            self.assertIsNone(package.testzip())
            self.assertIn("Dockerfile", package.namelist())
            package.extractall(directory)
        standalone = """
import json
from pathlib import Path
from fastapi.testclient import TestClient
from app.microservice import app

with TestClient(app) as client:
    assert client.get('/health').json()['status'] == 'ok'
    payload = json.loads(Path('sample-request.json').read_text(encoding='utf-8'))
    prediction = client.post('/predict', json=payload)
    assert prediction.status_code == 200, prediction.text
    assert len(prediction.json()['predictions']) == 1
    assert client.get('/monitor').json()['predictions'] == 1
    assert client.get('/explain').json()['importance']
    print(json.dumps(prediction.json()['predictions']))
"""
        process = subprocess.run([sys.executable, "-c", standalone], cwd=directory, check=False,
                                 capture_output=True, text=True, timeout=40)
        self.assertEqual(process.returncode, 0, process.stderr)
        return json.loads(process.stdout)

    def test_upload_train_deploy_explain_drift_and_export(self):
        with tempfile.TemporaryDirectory() as working:
            directory = Path(working)
            app = create_app(directory / "data", seed_demo=False)
            with TestClient(app) as client:
                rejected = client.post("/api/datasets", files={"file": (
                    "invalid.csv", b"a,b\n1,2,3\n", "text/csv"
                )})
                self.assertEqual(rejected.status_code, 422)
                churn, homes, _ = examples()
                dataset_id, target = self.upload(client, churn)
                churn_id = self.train(client, dataset_id, target, "classification", True)
                url = f"/api/deployments/{churn_id}"
                self.assertEqual(client.get(f"{url}/monitor").json()["window_rows"], 0)
                self.assertEqual(client.post(f"{url}/predict", json={
                    "records": [{"unknown_feature": 1}]
                }).status_code, 422)
                sample = client.get(f"/api/runs/{churn_id}/sample").json()
                result = client.post(f"{url}/predict", json=sample)
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(len(result.json()["probabilities"]), 1)
                self.assertTrue(result.json()["explanations"][0])
                self.assertTrue(client.get(f"{url}/explain").json()["importance"])

                self.assertEqual(client.put(url, json={"active": False}).status_code, 200)
                self.assertEqual(client.post(f"{url}/predict", json=sample).status_code, 409)
                self.assertEqual(client.put(url, json={"active": True}).status_code, 200)
                shifted = {**sample["records"][0], "tenure_months": 10000, "contract_type": "Unseen"}
                self.assertEqual(client.post(f"{url}/predict", json={
                    "records": [shifted] * 40
                }).status_code, 200)
                monitor = client.get(f"{url}/monitor").json()
                self.assertEqual(monitor["predictions"], 41)
                self.assertIn("drift", [feature["status"] for feature in monitor["features"]])

                dataset_id, target = self.upload(client, homes)
                home_id = self.train(client, dataset_id, target, "regression", False)
                home_url = f"/api/deployments/{home_id}"
                self.assertEqual(client.get(f"{home_url}/monitor").status_code, 404)
                self.assertEqual(client.put(home_url, json={"active": True}).status_code, 200)
                sample = client.get(f"/api/runs/{home_id}/sample").json()
                native = client.post(f"{home_url}/predict", json=sample)
                self.assertEqual(native.status_code, 200, native.text)
                export_dir = directory / "exported"
                export_dir.mkdir()
                self.assertEqual(self.verify_bundle(client, home_id, export_dir), native.json()["predictions"])

            with TestClient(create_app(directory / "data", seed_demo=False)) as reopened:
                self.assertEqual(reopened.get("/api/overview").json()["counts"]["completed"], 2)
                self.assertEqual(reopened.get(f"{url}/monitor").json()["predictions"], 41)


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    unittest.main()
