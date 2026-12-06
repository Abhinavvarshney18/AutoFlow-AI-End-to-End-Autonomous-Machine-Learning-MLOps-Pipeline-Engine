"""Persistent dataset registry, training queue, and deployments."""

import json
from pathlib import Path
from uuid import uuid4

from app.datasets import describe
from app.monitoring import connection, initialize, now


def decode(row, *fields):
    if row is None:
        return None
    item = dict(row)
    for field in fields:
        item[field] = json.loads(item[field]) if item[field] is not None else None
    return item


class Store:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.database = self.directory / "workspace.sqlite"
        self.inputs = self.directory / "datasets"
        self.artifacts = self.directory / "artifacts"

    def initialize(self):
        self.inputs.mkdir(parents=True, exist_ok=True)
        self.artifacts.mkdir(parents=True, exist_ok=True)
        initialize(self.database)
        with connection(self.database) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS datasets (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, file_name TEXT NOT NULL,
                    created TEXT NOT NULL, sample INTEGER NOT NULL, target TEXT, profile TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, name TEXT NOT NULL,
                    status TEXT NOT NULL, stage TEXT NOT NULL, progress INTEGER NOT NULL,
                    created TEXT NOT NULL, finished TEXT, config TEXT NOT NULL,
                    live TEXT NOT NULL, result TEXT, error TEXT
                );
                CREATE INDEX IF NOT EXISTS runs_status ON runs(status, created);
                CREATE TABLE IF NOT EXISTS deployments (
                    id TEXT PRIMARY KEY, created TEXT NOT NULL, active INTEGER NOT NULL
                );
            """)
            db.execute("""UPDATE runs SET status='queued', stage='Waiting for worker', progress=0, live='{}'
                          WHERE status='running'""")

    def write_dataset(self, frame, raw, name, file_name, dataset_id=None, target=None):
        sample = dataset_id is not None
        dataset_id = dataset_id or uuid4().hex[:12]
        profile = describe(frame)
        profile["preview"] = json.loads(profile["preview"])
        next_path = self.inputs / f"{dataset_id}.tmp"
        next_path.write_bytes(raw)
        next_path.replace(self.inputs / f"{dataset_id}.csv")
        with connection(self.database) as db:
            db.execute("INSERT INTO datasets VALUES(?,?,?,?,?,?,?)",
                       (dataset_id, name, file_name, now(), sample, target, json.dumps(profile)))
        return self.dataset(dataset_id)

    def dataset(self, dataset_id):
        with connection(self.database) as db:
            row = db.execute("SELECT * FROM datasets WHERE id=?", (dataset_id,)).fetchone()
        return decode(row, "profile")

    def datasets(self):
        with connection(self.database) as db:
            rows = db.execute("SELECT * FROM datasets ORDER BY sample, created DESC, rowid DESC").fetchall()
        return [decode(row, "profile") for row in rows]

    def create_run(self, config, run_id=None):
        run_id = run_id or uuid4().hex[:12]
        with connection(self.database) as db:
            db.execute("""INSERT OR IGNORE INTO runs(id,dataset_id,name,status,stage,progress,created,config,live)
                          VALUES(?,?,?,'queued','Waiting for worker',0,?,?, '{}')""",
                       (run_id, config["dataset_id"], config["name"], now(), json.dumps(config)))
        return self.run(run_id)

    def run(self, run_id):
        with connection(self.database) as db:
            row = db.execute("""SELECT r.*, d.name AS dataset_name, d.sample AS demo, p.active AS deployed
                                FROM runs r JOIN datasets d ON r.dataset_id=d.id
                                LEFT JOIN deployments p ON p.id=r.id WHERE r.id=?""", (run_id,)).fetchone()
        return decode(row, "config", "live", "result")

    def runs(self):
        with connection(self.database) as db:
            rows = db.execute("""SELECT r.id,r.dataset_id,r.name,r.status,r.stage,r.progress,r.created,r.finished,
                                        d.name AS dataset_name,d.sample AS demo,p.active AS deployed,
                                        json_extract(r.result,'$.metric') AS metric,
                                        json_extract(r.result,'$.winner.model') AS model,
                                        json_extract(r.result,'$.winner.score') AS score,
                                        coalesce(json_extract(r.result,'$.task'),
                                            json_extract(r.live,'$.resolved_task'),
                                            json_extract(r.config,'$.task')) AS task
                                 FROM runs r JOIN datasets d ON r.dataset_id=d.id
                                 LEFT JOIN deployments p ON p.id=r.id
                                 ORDER BY r.created DESC, r.rowid DESC""").fetchall()
        return [dict(row) for row in rows]

    def claim(self):
        with connection(self.database) as db:
            claimed = db.execute("""UPDATE runs SET status='running', stage='Starting worker', progress=3
                                    WHERE id=(SELECT id FROM runs WHERE status='queued'
                                              ORDER BY created, rowid LIMIT 1)
                                    RETURNING id""").fetchone()
        return self.run(claimed[0]) if claimed else None

    def progress(self, run_id, percentage, stage, live):
        with connection(self.database) as db:
            update = db.execute("UPDATE runs SET progress=?, stage=?, live=? WHERE id=? AND status='running'",
                                (percentage, stage, json.dumps(live), run_id))
            return update.rowcount == 1

    def complete(self, run, result):
        created = now()
        auto_deploy = run["config"]["auto_deploy"]
        with connection(self.database) as db:
            updated = db.execute(
                """UPDATE runs SET status='completed', progress=100, stage=?, finished=?, result=?, live='{}'
                   WHERE id=? AND status='running'""",
                ("Deployed" if auto_deploy else "Ready to deploy", created,
                 json.dumps(result, allow_nan=False), run["id"]))
            if auto_deploy and updated.rowcount:
                db.execute("INSERT OR IGNORE INTO deployments VALUES(?,?,1)", (run["id"], created))

    def fail(self, run_id, error):
        with connection(self.database) as db:
            db.execute("""UPDATE runs SET status='failed', stage='Training failed', finished=?, error=?
                          WHERE id=? AND status='running'""",
                       (now(), error, run_id))

    def cancel(self, run_id):
        with connection(self.database) as db:
            update = db.execute("""UPDATE runs SET status='canceled', stage='Canceled', finished=?
                                   WHERE id=? AND status IN ('queued','running')""", (now(), run_id))
            return update.rowcount == 1

    def history(self):
        with connection(self.database) as db:
            rows = db.execute("""SELECT result FROM runs WHERE status='completed'
                                 ORDER BY finished DESC, rowid DESC LIMIT 60""").fetchall()
        return [json.loads(row[0]) for row in rows]

    def deploy(self, run_id, active):
        with connection(self.database) as db:
            db.execute("INSERT INTO deployments VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET active=excluded.active",
                       (run_id, now(), active))

    def deployments(self):
        with connection(self.database) as db:
            rows = db.execute("""SELECT p.id,p.active,p.created,r.name,d.name AS dataset_name,
                                        json_extract(r.result,'$.winner.model') AS model,
                                        json_extract(r.result,'$.task') AS task,
                                        json_extract(r.result,'$.schema') AS schema,
                                        json_extract(r.result,'$.sample') AS sample
                                 FROM deployments p JOIN runs r ON r.id=p.id
                                 JOIN datasets d ON r.dataset_id=d.id ORDER BY p.created DESC,p.rowid DESC""").fetchall()
        return [decode(row, "schema", "sample") for row in rows]
