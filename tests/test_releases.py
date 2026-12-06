import tempfile
import time
import unittest

from fastapi.testclient import TestClient

from app.datasets import examples
from app.main import create_app
from app.releases import route_to_candidate


class ReleaseTest(unittest.TestCase):
    def upload(self, client, name, frame):
        response = client.post("/api/datasets", files={
            "file": (name, frame.to_csv(index=False).encode(), "text/csv")
        })
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()["id"]

    def wait_for_model(self, client, run_id):
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline:
            run = client.get(f"/api/runs/{run_id}").json()
            if run["status"] in ("completed", "failed", "canceled"):
                self.assertEqual(run["status"], "completed", run.get("error"))
                return run
            time.sleep(.2)
        self.fail(f"Training timed out for {run_id}")

    def post(self, client, url, payload, expected=200):
        response = client.post(url, json=payload)
        self.assertEqual(response.status_code, expected, response.text)
        return response.json()

    def canary_requests(self, client, base, attempt, payload):
        ids = [
            f"verify-{number}" for number in range(100)
            if route_to_candidate(f"verify-{number}", attempt, 50)
        ][:3]
        self.assertEqual(len(ids), 3)
        results = []
        for request_id in ids:
            response = client.post(f"{base}/predict", json=payload, headers={"X-Request-ID": request_id})
            self.assertEqual(response.status_code, 200, response.text)
            results.append(response.json())
        return results

    def test_replay_shadow_canary_promote_restore_and_automatic_rollback(self):
        with tempfile.TemporaryDirectory() as directory, TestClient(create_app(directory, False)) as client:
            _, _, target, _, frame = examples()[0]
            dataset = self.upload(client, "churn.csv", frame)
            original = self.post(client, "/api/runs", {
                "name": "Baseline", "dataset_id": dataset, "target": target,
                "task": "classification", "budget": 10, "auto_deploy": False,
            }, 202)
            baseline = self.wait_for_model(client, original["id"])
            retry = self.post(client, f"/api/runs/{baseline['id']}/replay", {}, 202)
            replayed = self.wait_for_model(client, retry["id"])
            self.assertEqual(replayed["result"]["lineage"]["dataset_sha256"],
                             baseline["result"]["lineage"]["dataset_sha256"])
            self.assertEqual(replayed["result"]["lineage"]["replayed_from"], baseline["id"])
            self.assertEqual(replayed["result"]["search_plan"], baseline["result"]["search_plan"])
            self.assertEqual(replayed["result"]["metrics"], baseline["result"]["metrics"])
            self.assertEqual(replayed["result"]["winner"]["params"], baseline["result"]["winner"]["params"])

            base = "/api/releases/churn"
            self.post(client, "/api/releases", {
                "slug": "churn", "name": "Churn release", "run_id": baseline["id"],
            }, 201)
            sample = {"records": client.get(base).json()["sample"]}
            settings = {"run_id": replayed["id"], "min_requests": 3, "max_drop": 0, "max_p95_ms": 5000}
            attempt = self.post(client, f"{base}/candidates", settings, 201)
            self.assertTrue(attempt["quality_gate"]["passed"])
            self.assertEqual(attempt["quality_gate"]["split"], "holdout")
            control = {"attempt_id": attempt["id"]}
            self.post(client, f"{base}/rollout", {**control, "action": "shadow"})
            shadow = self.post(client, f"{base}/predict", sample)
            self.assertEqual(shadow["model"], baseline["id"])
            self.assertEqual(client.get(base).json()["attempt"]["shadow"]["requests"], 1)

            self.post(client, f"{base}/rollout", {**control, "action": "canary", "percent": 50})
            self.post(client, f"{base}/rollout", {**control, "action": "promote"}, 409)
            self.assertEqual([result["route"] for result in self.canary_requests(client, base, attempt["id"], sample)],
                             ["canary", "canary", "canary"])
            promoted = self.post(client, f"{base}/rollout", {**control, "action": "promote"})
            self.assertEqual(promoted["champion"], replayed["id"])
            restored = self.post(client, f"{base}/rollback", {"champion": replayed["id"]})
            self.assertEqual(restored["champion"], baseline["id"])
            self.assertEqual(self.post(client, f"{base}/predict", sample)["model"], baseline["id"])

            unsafe = self.post(client, f"{base}/candidates", {**settings, "max_p95_ms": .01}, 201)
            self.post(client, f"{base}/rollout", {
                "attempt_id": unsafe["id"], "action": "canary", "percent": 50,
            })
            results = self.canary_requests(client, base, unsafe["id"], sample)
            self.assertTrue(results[-1]["rolled_back"])
            self.assertEqual(results[-1]["model"], baseline["id"])
            after = client.get(base).json()
            self.assertIsNone(after["attempt"])
            self.assertEqual(after["latest_attempt"]["phase"], "rolled_back")
            self.assertEqual(after["events"][0]["action"], "automatic_rollback")

            shifted = {**sample["records"][0], "tenure_months": 10_000, "contract_type": "New plan"}
            self.post(client, f"{base}/predict", {"records": [shifted] * 40})
            fresh = frame.copy()
            fresh["tenure_months"] += 10
            new_dataset = self.upload(client, "fresh-churn.csv", fresh)
            retrain = self.post(client, f"{base}/retrain", {"dataset_id": new_dataset, "budget": 10}, 202)
            self.assertEqual(retrain["config"]["retrained_from"], baseline["id"])
            self.assertFalse(retrain["config"]["auto_deploy"])
            canceled = self.post(client, f"/api/runs/{retrain['id']}/cancel", {})
            self.assertEqual(canceled["status"], "canceled")

    def test_operator_and_read_only_keys(self):
        operator = {"Authorization": "Bearer " + "o" * 32}
        viewer = {"Authorization": "Bearer " + "v" * 32}
        with tempfile.TemporaryDirectory() as directory:
            app = create_app(directory, False, workspace_key="o" * 32, viewer_key="v" * 32)
            with TestClient(app) as client:
                self.assertTrue(client.get("/api/access").json()["protected"])
                self.assertEqual(client.get("/api/runs").status_code, 401)
                self.assertEqual(client.get("/api/runs", headers=viewer).status_code, 200)
                self.assertEqual(client.post("/api/releases", headers=viewer, json={}).status_code, 403)
                self.assertEqual(client.post("/api/releases", headers=operator, json={}).status_code, 422)
                security = client.get("/openapi.json").json()["paths"]["/api/releases"]["post"]["security"]
                self.assertEqual(security, [{"WorkspaceKey": []}])
