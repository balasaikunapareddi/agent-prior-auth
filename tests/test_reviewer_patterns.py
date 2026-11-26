"""Reviewer-pattern (rubber-stamp) detection tests.

The analysis is pure and deterministic, so most tests feed it
hand-built log entries (dicts of the ActivityEntry shape) with exact
timestamps. The integration tests run the real pipeline/audit tool
and assert flags land in the hash-chained log as first-class events.

Flags are advisory oversight signals: a pattern for a human
supervisor to review, not proof of misconduct. Nothing here — or
anywhere in the codebase — can approve or deny a procedure.
"""

from datetime import datetime, timedelta, timezone

from agent_prior_auth import reviewer_patterns as rp
from agent_prior_auth.audit import record_reviewer_flags
from agent_prior_auth.activity import AgentActivityLog
from agent_prior_auth.pipeline import run_pipeline
from agent_prior_auth.tools import read_audit_trail
from agent_prior_auth.client import TOKENS
from tests.conftest import FAX_CLEAN

BASE = datetime(2026, 11, 24, 9, 0, 0, tzinfo=timezone.utc)


def _entry(action, request_id, when, details, agent="review_assistant"):
    return {"seq": 0, "timestamp": when.isoformat(), "agent": agent,
            "action": action, "request_id": request_id,
            "details": details, "prev_hash": "", "hash": ""}


def _pair(reviewer, request_id, *, latency_s, agree=True, start=None):
    """One recommendation + one human decision for one procedure."""
    start = start or BASE
    rec = _entry("recommendation_prepared", request_id, start, {
        "reviewer": reviewer,
        "recommendations": [{"procedure_id": f"proc-{request_id}",
                             "code": "72148",
                             "recommendation": "approve"}]})
    decision = "approved" if agree else "denied"
    dec = _entry("decision_recorded", request_id,
                 start + timedelta(seconds=latency_s), {
                     "decided_by": reviewer,
                     "decisions": [{"procedure_id": f"proc-{request_id}",
                                    "decision": decision,
                                    **({"denial_reason": "x"}
                                       if decision == "denied" else {})}]},
                 agent="human_reviewer")
    return [rec, dec]


def _history(reviewer, n, *, latency_s, agree_pattern=None):
    entries = []
    for i in range(n):
        agree = True if agree_pattern is None else agree_pattern[i]
        entries += _pair(reviewer, f"req-{reviewer}-{i}",
                         latency_s=latency_s, agree=agree,
                         start=BASE + timedelta(hours=i))
    return entries


# ------------------------------------------------------------ fast decisions

def test_fast_decision_flag_fires():
    entries = _pair("reviewer-1", "req-a", latency_s=5)
    analysis = rp.analyze_reviewer_patterns(entries)
    fast = [f for f in analysis.flags if f.code == "FAST_DECISION"]
    assert len(fast) == 1
    assert fast[0].reviewer == "reviewer-1"
    assert fast[0].request_id == "req-a"
    assert fast[0].latency_seconds == 5
    assert "not proof of misconduct" in fast[0].message
    stats = analysis.stats[0]
    assert stats.fast_decisions == 1
    assert stats.min_latency_seconds == 5


def test_decision_at_exactly_the_threshold_is_not_fast():
    entries = _pair("reviewer-1", "req-a", latency_s=60)
    analysis = rp.analyze_reviewer_patterns(entries)
    assert [f for f in analysis.flags if f.code == "FAST_DECISION"] == []


# ------------------------------------------------------------ agreement rate

def test_agreement_rate_flag_fires_over_a_meaningful_sample():
    # Deliberate latencies, so ONLY the agreement flag can fire.
    entries = _history("reviewer-1", 6, latency_s=900)
    analysis = rp.analyze_reviewer_patterns(entries)
    codes = [f.code for f in analysis.flags]
    assert codes == ["HIGH_AGREEMENT_RATE"]
    flag = analysis.flags[0]
    assert flag.sample_size == 6
    assert flag.agreement_rate == 1.0
    assert "rubber stamp" in flag.message
    assert "not proof of misconduct" in flag.message


def test_minimum_sample_guard_blocks_agreement_flag_on_tiny_samples():
    # 100% agreement, but only 4 paired decisions (< the default 5).
    entries = _history("reviewer-1", 4, latency_s=900)
    analysis = rp.analyze_reviewer_patterns(entries)
    assert analysis.flags == []
    assert analysis.stats[0].agreement_rate == 1.0  # stat exists, no flag


def test_normal_reviewer_is_not_flagged():
    # Deliberate latency, and disagrees once in six (83% agreement).
    entries = _history("reviewer-2", 6, latency_s=600,
                       agree_pattern=[True, True, False, True, True, True])
    analysis = rp.analyze_reviewer_patterns(entries)
    assert analysis.flags == []
    stats = analysis.stats[0]
    assert stats.paired_decisions == 6
    assert stats.agreements == 5
    assert stats.agreement_rate == 5 / 6


def test_needs_human_review_recommendations_do_not_count_for_agreement():
    entries = _pair("reviewer-1", "req-a", latency_s=900)
    entries[0]["details"]["recommendations"][0]["recommendation"] = \
        "needs_human_review"
    analysis = rp.analyze_reviewer_patterns(entries)
    assert analysis.stats[0].paired_decisions == 0
    assert analysis.flags == []


# ------------------------------------------------------------ configurability

def test_thresholds_are_configurable():
    entries = _pair("reviewer-1", "req-a", latency_s=30)
    default = rp.analyze_reviewer_patterns(entries)
    assert [f.code for f in default.flags] == ["FAST_DECISION"]
    relaxed = rp.analyze_reviewer_patterns(
        entries, rp.ReviewerPatternThresholds(fast_decision_seconds=10))
    assert relaxed.flags == []

    history = _history("reviewer-1", 5, latency_s=900,
                       agree_pattern=[True, True, True, False, False])
    # 60% agreement: under the default 95% threshold, over a custom 50%.
    assert rp.analyze_reviewer_patterns(history).flags == []
    custom = rp.analyze_reviewer_patterns(
        history, rp.ReviewerPatternThresholds(agreement_rate_threshold=0.5))
    assert [f.code for f in custom.flags] == ["HIGH_AGREEMENT_RATE"]
    # And a larger minimum sample suppresses it again.
    guarded = rp.analyze_reviewer_patterns(
        history, rp.ReviewerPatternThresholds(
            agreement_rate_threshold=0.5, min_sample_size=10))
    assert guarded.flags == []


def test_documented_defaults():
    thresholds = rp.ReviewerPatternThresholds()
    assert thresholds.fast_decision_seconds == 60
    assert thresholds.min_sample_size == 5
    assert thresholds.agreement_rate_threshold == 0.95


# ------------------------------------------------------------ log integration

def test_flags_are_written_to_the_log_and_the_chain_still_verifies():
    log = AgentActivityLog()
    t0 = BASE.isoformat()
    t1 = (BASE + timedelta(seconds=3)).isoformat()
    log.record("review_assistant", "recommendation_prepared", "req-x",
               {"reviewer": "reviewer-1",
                "recommendations": [{"procedure_id": "proc-1",
                                     "code": "72148",
                                     "recommendation": "approve"}]},
               timestamp=t0)
    log.record("human_reviewer", "decision_recorded", "req-x",
               {"decided_by": "reviewer-1",
                "decisions": [{"procedure_id": "proc-1",
                               "decision": "approved"}]},
               timestamp=t1)
    analysis = rp.analyze_reviewer_patterns(log.entries)
    assert [f.code for f in analysis.flags] == ["FAST_DECISION"]
    written = record_reviewer_flags(log, analysis.flags)
    assert len(written) == 1
    flag_entries = [e for e in log.entries
                    if e.action == "reviewer_pattern_flagged"]
    assert len(flag_entries) == 1
    assert flag_entries[0].agent == "audit_agent"
    assert flag_entries[0].details["code"] == "FAST_DECISION"
    assert log.verify_chain() == []
    # Idempotent: a second audit over the same history writes nothing new.
    assert record_reviewer_flags(log, analysis.flags) == []
    assert log.verify_chain() == []


def test_pipeline_audit_flags_the_instant_scripted_decision(client, log):
    # The pipeline's human-confirm step runs seconds after the
    # recommendation in an automated run, so the audit step MUST flag
    # it as a fast decision — that is the check working, and the flag
    # is advisory: the decision stands and the trail has no gaps.
    result = run_pipeline(FAX_CLEAN, client=client, activity_log=log,
                          human_confirm_decision=True)
    assert result.status == "completed"
    assert result.decision["outcome"] == "approved"
    assert result.audit_gaps == []
    codes = [f["code"] for f in result.reviewer_flags]
    assert "FAST_DECISION" in codes
    flag_entries = [e for e in log.entries
                    if e.action == "reviewer_pattern_flagged"]
    assert flag_entries
    assert log.verify_chain() == []
    # A second audit does not duplicate the flag event.
    before = len(flag_entries)
    read_audit_trail(result.request_id, TOKENS["admin"])
    after = len([e for e in log.entries
                 if e.action == "reviewer_pattern_flagged"])
    assert after == before
    assert log.verify_chain() == []


# ------------------------------------------------------------ the invariant

def test_reviewer_patterns_module_has_no_decide_capability():
    # The hard invariant, extended to the new module: pattern analysis
    # can only read and report. No function in it (or in the audit
    # module) approves, denies, or decides anything.
    import inspect

    from agent_prior_auth import audit as audit_mod
    for module in (rp, audit_mod):
        for name, fn in inspect.getmembers(module, inspect.isfunction):
            assert not name.startswith(("approve", "deny", "decide")), \
                f"{module.__name__}.{name} looks like a decide capability"
    assert not hasattr(rp, "decide")
    assert not hasattr(rp, "approve_procedure")
