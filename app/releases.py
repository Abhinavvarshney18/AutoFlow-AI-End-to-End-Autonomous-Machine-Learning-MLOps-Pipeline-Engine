"""Transactional traffic releases and online rollout checks."""

import hashlib
import json
import math
from uuid import uuid4

from fastapi import HTTPException

from app.monitoring import connection, now


OBSERVATION_WINDOW = 200


def route_to_candidate(request_id, attempt_id, percent):
    token = hashlib.sha256(f"{attempt_id}:{request_id}".encode()).digest()
    return int.from_bytes(token[:4], "big") % 100 < percent


def stats(db, attempt_id, phase):
    rows = db.execute("""SELECT ok, latency FROM release_observations WHERE attempt=? AND phase=?
                         ORDER BY id DESC LIMIT ?""", (attempt_id, phase, OBSERVATION_WINDOW)).fetchall()
    failures = sum(not row["ok"] for row in rows)
    timings = sorted(row["latency"] for row in rows if row["ok"])
    return {"requests": len(rows), "failed": failures, "error_rate": failures / len(rows) if rows else 0,
            "p95_ms": round(timings[math.ceil(.95 * len(timings)) - 1], 3) if timings else None}


def breaches(attempt, sample):
    reasons = []
    if sample["error_rate"] > attempt["max_error_rate"]:
        reasons.append("Candidate error rate exceeded its budget")
    if sample["p95_ms"] is not None and sample["p95_ms"] > attempt["max_p95_ms"]:
        reasons.append("Candidate p95 latency exceeded its budget")
    return reasons


def event(db, channel, action, message, attempt=None):
    db.execute("INSERT INTO release_events(channel,attempt,action,message,created) VALUES(?,?,?,?,?)",
               (channel, attempt, action, message, now()))


class ReleaseRegistry:
    def __init__(self, database):
        self.database = database

    def initialize(self):
        with connection(self.database) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS release_channels (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, champion TEXT NOT NULL,
                    previous TEXT, active_attempt TEXT, created TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS release_attempts (
                    id TEXT PRIMARY KEY, channel TEXT NOT NULL, candidate TEXT NOT NULL,
                    phase TEXT NOT NULL, quality_gate TEXT NOT NULL, traffic INTEGER NOT NULL DEFAULT 0,
                    min_requests INTEGER NOT NULL, max_p95_ms REAL NOT NULL, max_error_rate REAL NOT NULL,
                    created TEXT NOT NULL, closed TEXT
                );
                CREATE TABLE IF NOT EXISTS release_observations (
                    id INTEGER PRIMARY KEY, attempt TEXT NOT NULL, phase TEXT NOT NULL,
                    ok INTEGER NOT NULL, latency REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS release_observation_window
                    ON release_observations(attempt, phase, id DESC);
                CREATE TABLE IF NOT EXISTS release_events (
                    id INTEGER PRIMARY KEY, channel TEXT NOT NULL, attempt TEXT,
                    action TEXT NOT NULL, message TEXT NOT NULL, created TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS release_history ON release_events(channel,id DESC);
            """)

    def _channel(self, db, channel_id):
        row = db.execute("SELECT * FROM release_channels WHERE id=?", (channel_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Release endpoint not found.")
        return dict(row)

    def _attempt(self, db, attempt_id):
        row = db.execute("SELECT * FROM release_attempts WHERE id=?", (attempt_id,)).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["quality_gate"] = json.loads(item["quality_gate"])
        return item

    def _describe(self, db, channel, include_history):
        attempt = self._attempt(db, channel["active_attempt"])
        if attempt:
            attempt["shadow"] = stats(db, attempt["id"], "shadow")
            attempt["canary"] = stats(db, attempt["id"], "canary")
        channel["attempt"] = attempt
        if include_history:
            channel["events"] = [dict(row) for row in db.execute(
                "SELECT * FROM release_events WHERE channel=? ORDER BY id DESC LIMIT 40", (channel["id"],))]
            channel["versions"] = [dict(row) for row in db.execute(
                """SELECT id,candidate,phase,created,closed FROM release_attempts
                   WHERE channel=? ORDER BY rowid DESC LIMIT 30""", (channel["id"],))]
            latest = self._attempt(db, channel["versions"][0]["id"]) if channel["versions"] else None
            if latest:
                latest["canary"] = stats(db, latest["id"], "canary")
                latest["shadow"] = stats(db, latest["id"], "shadow")
            channel["latest_attempt"] = latest
        return channel

    def list(self):
        with connection(self.database) as db:
            channels = db.execute("SELECT * FROM release_channels ORDER BY rowid DESC").fetchall()
            return [self._describe(db, dict(row), False) for row in channels]

    def get(self, channel_id, include_history=True):
        with connection(self.database) as db:
            return self._describe(db, self._channel(db, channel_id), include_history)

    def create(self, channel_id, name, run, *, seed=False):
        with connection(self.database) as db:
            inserted = db.execute("""INSERT OR IGNORE INTO release_channels(id,name,champion,created)
                                     VALUES(?,?,?,?)""", (channel_id, name, run, now()))
            if inserted.rowcount:
                event(db, channel_id, "created", f"Initial champion set to {run}.")
            elif not seed:
                raise HTTPException(409, "An endpoint with that URL already exists.")
        return self.get(channel_id)

    def stage(self, channel_id, champion, candidate, gate, budget):
        attempt_id = uuid4().hex[:12]
        with connection(self.database) as db:
            db.execute("BEGIN IMMEDIATE")
            channel = self._channel(db, channel_id)
            if channel["champion"] != champion or channel["active_attempt"]:
                raise HTTPException(409, "The release changed. Refresh before staging a candidate.")
            phase = "review" if gate["passed"] else "rejected"
            db.execute("""INSERT INTO release_attempts(id,channel,candidate,phase,quality_gate,min_requests,
                          max_p95_ms,max_error_rate,created,closed) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                       (attempt_id, channel_id, candidate, phase, json.dumps(gate), budget["min_requests"],
                        budget["max_p95_ms"], budget["max_error_rate"], now(), None if gate["passed"] else now()))
            if gate["passed"]:
                db.execute("UPDATE release_channels SET active_attempt=? WHERE id=?", (attempt_id, channel_id))
            verdict = "passed" if gate["passed"] else "failed"
            event(db, channel_id, f"gate_{verdict}",
                  f"Candidate {candidate} {verdict} the shared evaluation gate.", attempt_id)
            return self._attempt(db, attempt_id)

    def transition(self, channel_id, attempt_id, command, percent=None):
        with connection(self.database) as db:
            db.execute("BEGIN IMMEDIATE")
            channel = self._channel(db, channel_id)
            if channel["active_attempt"] != attempt_id:
                raise HTTPException(409, "This rollout is no longer active.")
            attempt = self._attempt(db, attempt_id)
            phase = attempt["phase"]
            if command == "shadow" and phase == "review":
                db.execute("UPDATE release_attempts SET phase='shadow' WHERE id=?", (attempt_id,))
                message = "Mirroring requests to the candidate. The champion serves all responses."
            elif command == "canary" and phase in ("review", "shadow"):
                db.execute("UPDATE release_attempts SET phase='canary', traffic=? WHERE id=?", (percent, attempt_id))
                message = f"Candidate is eligible for {percent}% of requests."
            elif command == "promote" and phase == "canary":
                current = stats(db, attempt_id, "canary")
                if current["requests"] < attempt["min_requests"]:
                    raise HTTPException(409, "Collect the minimum number of canary requests before promoting.")
                failures = breaches(attempt, current)
                if failures:
                    raise HTTPException(409, ". ".join(failures) + ".")
                db.execute("""UPDATE release_channels SET previous=champion,champion=?,active_attempt=NULL
                              WHERE id=?""", (attempt["candidate"], channel_id))
                db.execute("UPDATE release_attempts SET phase='promoted', closed=? WHERE id=?", (now(), attempt_id))
                message = f"Candidate {attempt['candidate']} is now the champion."
            elif command == "abort":
                self._close(db, channel_id, attempt_id)
                message = f"Rollout stopped. Champion {channel['champion']} serves all requests."
            else:
                raise HTTPException(409, "This action is unavailable in the current rollout stage.")
            event(db, channel_id, command, message, attempt_id)
        return self.get(channel_id)

    def _close(self, db, channel_id, attempt_id):
        db.execute("UPDATE release_attempts SET phase='rolled_back', closed=?, traffic=0 WHERE id=?",
                   (now(), attempt_id))
        db.execute("UPDATE release_channels SET active_attempt=NULL WHERE id=?", (channel_id,))

    def rollback(self, channel_id, expected):
        with connection(self.database) as db:
            db.execute("BEGIN IMMEDIATE")
            channel = self._channel(db, channel_id)
            if channel["champion"] != expected or channel["active_attempt"] or not channel["previous"]:
                raise HTTPException(409, "Rollback requires a previous champion and no active rollout.")
            db.execute("UPDATE release_channels SET champion=previous, previous=champion WHERE id=?", (channel_id,))
            event(db, channel_id, "rollback", f"Restored {channel['previous']} as champion.")
        return self.get(channel_id)

    def observe(self, channel_id, attempt_id, phase, ok, latency):
        with connection(self.database) as db:
            db.execute("BEGIN IMMEDIATE")
            channel = self._channel(db, channel_id)
            attempt = self._attempt(db, attempt_id)
            if channel["active_attempt"] != attempt_id or attempt["phase"] != phase:
                return False
            db.execute("INSERT INTO release_observations(attempt,phase,ok,latency) VALUES(?,?,?,?)",
                       (attempt_id, phase, ok, latency))
            db.execute("""DELETE FROM release_observations WHERE attempt=? AND phase=? AND id <
                          (SELECT id FROM release_observations WHERE attempt=? AND phase=?
                           ORDER BY id DESC LIMIT 1 OFFSET ?)""",
                       (attempt_id, phase, attempt_id, phase, OBSERVATION_WINDOW - 1))
            current = stats(db, attempt_id, phase)
            reasons = breaches(attempt, current)
            if phase == "canary" and current["requests"] >= attempt["min_requests"] and reasons:
                self._close(db, channel_id, attempt_id)
                event(db, channel_id, "automatic_rollback", ". ".join(reasons) + ".", attempt_id)
                return True
            return False

    def log_retraining(self, channel_id, champion, run_id):
        with connection(self.database) as db:
            event(db, channel_id, "retraining", f"Queued experiment {run_id} from champion {champion}.")
