import tempfile
import time
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.datasets import examples
from app.main import create_app
from app.quality import external_evaluation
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

            reordered = frame.iloc[::-1, ::-1].copy()
            first = reordered.index[0]
            reordered.loc[first, target] = "No" if reordered.loc[first, target] == "Yes" else "Yes"
            contaminated = self.upload(client, "reordered-training.csv", reordered)
            outcome = self.post(client, f"{base}/candidates", {**settings, "evaluation_dataset_id": contaminated}, 422)
            self.assertIn(f"{len(frame)} rows overlapping a training snapshot", outcome["detail"])
            self.assertIsNone(client.get(base).json()["attempt"])

            independent = frame.dropna(subset=["monthly_charge"]).head(30).copy()
            independent["monthly_charge"] += 300
            mixed = pd.concat([frame.head(7), independent, independent.head(1),
                               independent.tail(1).assign(**{target: None})])
            mixed_id = self.upload(client, "mixed-evaluation.csv", mixed)
            external = self.post(client, f"{base}/candidates", {**settings, "evaluation_dataset_id": mixed_id}, 201)
            self.assertEqual(external["quality_gate"]["split"], "external")
            self.assertEqual(external["quality_gate"]["rows"], 30)
            self.assertEqual(external["quality_gate"]["data_checks"], {
                "uploaded_rows": 39, "missing_target_rows": 1, "training_overlap_rows": 7,
                "duplicate_input_rows": 1,
            })
            self.post(client, f"{base}/rollout", {"attempt_id": external["id"], "action": "abort"})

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

    def test_external_rows_are_compared_with_both_training_snapshots(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second, evaluation = [Path(directory) / f"{name}.csv" for name in ("a", "b", "evaluation")]
            first.write_text("units,date,label\n0,2026-01-01T01:00:00Z,yes\n", encoding="utf-8")
            second.write_text("units,date,label\n2e0,2026-01-02T01:00:00Z,yes\n", encoding="utf-8")
            original = [
                "units,date,label", "-0.0,2026-01-01T22:00:00Z,no", "2.00,2026-01-02,no",
                *(f"{units},2026-01-03,yes" for units in range(20, 40)),
            ]
            schema = [{"name": "units", "kind": "number"}, {"name": "date", "kind": "date"}]
            evaluation.write_text("\n".join(original), encoding="utf-8")
            features, labels, checks = external_evaluation(evaluation, "label", schema, (first, second))
            self.assertEqual(checks["training_overlap_rows"], 2)
            self.assertEqual(len(features), 20)
            self.assertEqual(labels.tolist(), ["yes"] * 20)
            evaluation.write_text("\n".join([*original, "20,2026-01-03T03:00:00Z,no"]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "conflicting target labels"):
                external_evaluation(evaluation, "label", schema, (first, second))
