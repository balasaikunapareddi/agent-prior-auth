"""Agent-activity log: where agent steps are recorded.

The API's audit trail only has actions for submit / claim / decision /
reassign — there is no endpoint for "the coverage agent checked this"
or "the member explainer sent that". Agent activity still has to be
recorded somewhere an auditor can read it, so this module is the
explicit design choice:

* Every agent step writes one entry here (agent name, action,
  request id, details, timestamp).
* The log is append-only and hash-chained: each entry carries the
  SHA-256 of the previous entry, so a tampered or deleted middle entry
  breaks the chain and :func:`AgentActivityLog.verify_chain` reports
  it. It is a log, not a database — entries are never updated or
  deleted in code.
* The audit agent reads this log alongside the API's audit trail and
  flags gaps (see :mod:`agent_prior_auth.audit`).

The default location is ``.runs/agent-activity.jsonl`` under the repo
root; tests use an in-memory log. This log is local operational
record-keeping, not a second system of record — the API's audit trail
remains the authoritative one for submit/claim/decision.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path


def _entry_hash(prev_hash: str, payload: dict) -> str:
    blob = json.dumps({"prev": prev_hash, **payload}, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()


@dataclass
class ActivityEntry:
    seq: int
    timestamp: str
    agent: str
    action: str
    request_id: str | None
    details: dict
    prev_hash: str
    hash: str

    def to_dict(self) -> dict:
        return {
            "seq": self.seq, "timestamp": self.timestamp, "agent": self.agent,
            "action": self.action, "request_id": self.request_id,
            "details": self.details, "prev_hash": self.prev_hash,
            "hash": self.hash,
        }


class AgentActivityLog:
    """Append-only, hash-chained activity log (file-backed or in-memory)."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else None
        self._entries: list[ActivityEntry] = []
        if self.path is not None and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self._entries.append(ActivityEntry(**json.loads(line)))

    @property
    def entries(self) -> list[ActivityEntry]:
        return list(self._entries)

    def record(self, agent: str, action: str, request_id: str | None = None,
               details: dict | None = None) -> ActivityEntry:
        prev = self._entries[-1].hash if self._entries else "GENESIS"
        payload = {
            "seq": len(self._entries) + 1,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "agent": agent, "action": action, "request_id": request_id,
            "details": details or {},
        }
        entry = ActivityEntry(
            **payload, prev_hash=prev,
            hash=_entry_hash(prev, payload))
        self._entries.append(entry)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry.to_dict()) + "\n")
        return entry

    def for_request(self, request_id: str) -> list[ActivityEntry]:
        return [e for e in self._entries if e.request_id == request_id]

    def verify_chain(self) -> list[int]:
        """Return the seq numbers of entries whose hash chain is broken."""
        broken: list[int] = []
        prev = "GENESIS"
        for entry in self._entries:
            payload = {
                "seq": entry.seq, "timestamp": entry.timestamp,
                "agent": entry.agent, "action": entry.action,
                "request_id": entry.request_id, "details": entry.details,
            }
            if entry.prev_hash != prev or entry.hash != _entry_hash(prev, payload):
                broken.append(entry.seq)
            prev = entry.hash
        return broken
