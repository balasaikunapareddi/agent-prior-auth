"""Agent-activity log: where agent steps are recorded.

The API's audit trail only has actions for submit / claim / decision /
reassign — there is no endpoint for "the coverage agent checked this"
or "the member explainer sent that". Agent activity still has to be
recorded somewhere an auditor can read it, so this module is the
explicit design choice:

* Every agent step writes one entry here (agent name, action,
  request id, details, timestamp).
* The log is append-only and hash-chained: each entry carries an HMAC
  of the previous entry, so a tampered or deleted middle entry breaks
  the chain and :func:`AgentActivityLog.verify_chain` reports it. The
  HMAC key comes from the ``ACTIVITY_LOG_HMAC_KEY`` environment
  variable; without it a clearly-marked development default is used,
  which detects accidental edits but is NOT a secret — anyone who can
  read this file can recompute it. A production deployment must set
  the environment key, and must keep the same key across runs, or a
  file-backed log written under one key will not verify under another.
  The chain detects accidental edits and tampering by someone without
  the key; it does not stop a deliberate attacker who has both write
  access to the log and the key.
* The head of the chain is anchored outside the log file itself: each
  record also writes ``<log>.head`` with the entry count and the head
  hash. Deleting entries off the tail leaves the remaining chain
  internally consistent, so without the anchor that deletion would be
  invisible — with it, :func:`AgentActivityLog.verify_chain` reports
  the missing sequence numbers. (In-memory logs have no anchor file,
  so tail deletion there is still undetectable.)
* :func:`AgentActivityLog.verify_chain` also asserts ``seq`` is
  consecutive (1, 2, 3, ...).
* A damaged log file does not crash loading: unreadable lines are
  skipped and their line numbers are kept in
  :attr:`AgentActivityLog.corrupt_lines`, so the audit step can report
  them instead of dying on a corrupt line (or an entry with an extra
  or missing field).
* The audit agent reads this log alongside the API's audit trail and
  flags gaps (see :mod:`agent_prior_auth.audit`).

The default location is ``.runs/agent-activity.jsonl`` under the repo
root; tests use an in-memory log. This log is local operational
record-keeping, not a second system of record — the API's audit trail
remains the authoritative one for submit/claim/decision.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

# Development fallback for the HMAC key. NOT a secret: it is in the
# source, so it only detects accidental edits. Set
# ACTIVITY_LOG_HMAC_KEY in production (and keep it stable across runs).
_DEV_HMAC_KEY = "agent-activity-dev-key-not-a-secret"


def _hmac_key() -> bytes:
    return os.environ.get("ACTIVITY_LOG_HMAC_KEY", _DEV_HMAC_KEY).encode()


def _entry_hash(prev_hash: str, payload: dict) -> str:
    blob = json.dumps({"prev": prev_hash, **payload}, sort_keys=True).encode()
    return hmac.new(_hmac_key(), blob, hashlib.sha256).hexdigest()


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
        self.corrupt_lines: list[int] = []
        if self.path is not None and self.path.exists():
            fields = set(ActivityEntry.__dataclass_fields__)
            for lineno, line in enumerate(
                    self.path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    entry = ActivityEntry(**{k: v for k, v in data.items()
                                             if k in fields})
                except (json.JSONDecodeError, TypeError, AttributeError):
                    # Damaged line (or an entry with a missing/extra
                    # field): skip it, remember it, keep loading.
                    self.corrupt_lines.append(lineno)
                    continue
                self._entries.append(entry)

    @property
    def entries(self) -> list[ActivityEntry]:
        return list(self._entries)

    def _anchor_path(self) -> Path | None:
        if self.path is None:
            return None
        return self.path.with_name(self.path.name + ".head")

    def _read_anchor(self) -> dict | None:
        anchor = self._anchor_path()
        if anchor is None or not anchor.exists():
            return None
        try:
            data = json.loads(anchor.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (json.JSONDecodeError, OSError):
            return None

    def _write_anchor(self) -> None:
        anchor = self._anchor_path()
        if anchor is None:
            return
        anchor.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "count": len(self._entries),
            "head": self._entries[-1].hash if self._entries else "GENESIS",
        }
        tmp = anchor.with_name(anchor.name + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, anchor)

    def record(self, agent: str, action: str, request_id: str | None = None,
               details: dict | None = None,
               timestamp: str | None = None) -> ActivityEntry:
        """Append one entry. ``timestamp`` defaults to now (UTC); an
        explicit ISO timestamp may be passed when recording an event
        whose time is known from elsewhere (e.g. replaying a recorded
        history into a fresh log) — the chain signs whatever timestamp
        the entry carries, so a supplied one is as tamper-evident as
        a generated one."""
        prev = self._entries[-1].hash if self._entries else "GENESIS"
        payload = {
            "seq": len(self._entries) + 1,
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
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
            self._write_anchor()
        return entry

    def for_request(self, request_id: str) -> list[ActivityEntry]:
        return [e for e in self._entries if e.request_id == request_id]

    def verify_chain(self) -> list[int]:
        """Return the seq numbers of entries whose hash chain is broken.

        Checks the HMAC of every entry, that ``prev_hash`` links to the
        previous entry's hash, and that ``seq`` runs consecutively from
        1. For file-backed logs it also checks the anchor file
        (``<log>.head``): entries missing off the tail are reported by
        their sequence numbers, and a head hash that does not match the
        last entry is reported at that entry's seq. An empty list means
        the chain verifies — it does not prove nothing was ever
        deleted from an in-memory log, which has no anchor.
        """
        broken: list[int] = []
        prev = "GENESIS"
        for index, entry in enumerate(self._entries):
            payload = {
                "seq": entry.seq, "timestamp": entry.timestamp,
                "agent": entry.agent, "action": entry.action,
                "request_id": entry.request_id, "details": entry.details,
            }
            if (entry.seq != index + 1 or entry.prev_hash != prev
                    or entry.hash != _entry_hash(prev, payload)):
                broken.append(entry.seq)
            prev = entry.hash
        anchor = self._read_anchor()
        if anchor is not None:
            count = anchor.get("count")
            head = anchor.get("head")
            if isinstance(count, int) and count > len(self._entries):
                broken.extend(s for s in range(len(self._entries) + 1, count + 1)
                              if s not in broken)
            elif isinstance(count, int) and count == len(self._entries):
                actual = self._entries[-1].hash if self._entries else "GENESIS"
                if head is not None and head != actual:
                    last_seq = self._entries[-1].seq if self._entries else 1
                    if last_seq not in broken:
                        broken.append(last_seq)
        return broken
