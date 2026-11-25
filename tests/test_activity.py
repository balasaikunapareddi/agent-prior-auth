"""Activity-log tests: append-only, hash-chained, tamper-evident."""

import json

from agent_prior_auth.activity import AgentActivityLog


def test_log_records_entries_in_order(log):
    log.record("intake_agent", "intake_submitted", "req-1", {"a": 1})
    log.record("coverage_agent", "coverage_checked", "req-1", {"covered": True})
    assert [e.action for e in log.entries] == ["intake_submitted", "coverage_checked"]
    assert log.for_request("req-1")[0].seq == 1
    assert log.verify_chain() == []


def test_log_chain_breaks_when_an_entry_is_tampered_with(log):
    log.record("intake_agent", "intake_submitted", "req-1")
    log.record("audit_agent", "audit_checked", "req-1")
    log._entries[0].details["a"] = "tampered"
    assert log.verify_chain() == [1]


def test_log_persists_to_file_and_reloads(tmp_path):
    path = tmp_path / "activity.jsonl"
    first = AgentActivityLog(path)
    first.record("intake_agent", "intake_submitted", "req-1")
    second = AgentActivityLog(path)
    assert len(second.entries) == 1
    assert second.entries[0].action == "intake_submitted"
    assert second.verify_chain() == []
    assert json.loads(path.read_text().splitlines()[0])["hash"]


def test_log_never_deletes_entries(log):
    log.record("intake_agent", "intake_submitted", "req-1")
    assert not hasattr(log, "delete")
    assert not hasattr(log, "update")
    assert len(log.entries) == 1
