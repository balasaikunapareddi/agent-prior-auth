"""Audit agent logic: cross-check the API audit trail against the
agent-activity log and flag gaps.

The gaps that matter here are the ones that would let a decision exist
without a paper trail — the exact failure the API was built to prevent:

* a request in ``decided`` status with no ``decided`` audit event, or
  with no ``decided_by`` recorded on the request itself;
* a request in ``claimed`` status with no ``claimed`` event;
* a ``decided`` event whose actor is not the request's decider;
* an agent-activity entry whose hash chain is broken (see
  ``activity.AgentActivityLog.verify_chain``);
* a decision recorded in the activity log but missing from the API
  audit trail, or vice versa.

Appeals are handled here too: :func:`record_appeal` writes an
``appeal_recorded`` entry to the activity log. An appeal never changes
the decision — decisions are final in the API, and there is no code
path here that overturns one. The appeal is a record that a human
needs to look at it.

Reviewer patterns (see :mod:`agent_prior_auth.reviewer_patterns`) are
the audit agent's other watch: :func:`record_reviewer_flags` writes
each advisory flag into the activity log as a first-class
``reviewer_pattern_flagged`` event, and :func:`find_gaps` carries the
flags on the report alongside the gaps. Flags are deliberately NOT
gaps: a gap is a broken paper trail, while a flag is a pattern for a
human supervisor to review — not proof of misconduct — and it never
blocks or changes any decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .activity import AgentActivityLog
from .client import AuditEventView, RequestView
from .reviewer_patterns import ReviewerFlag


@dataclass
class AuditGap:
    code: str
    message: str
    severity: str = "high"


@dataclass
class AuditReport:
    request_id: str
    gaps: list[AuditGap] = field(default_factory=list)
    audit_events: int = 0
    activity_entries: int = 0
    # Advisory reviewer-pattern flags (rubber-stamp signals). Kept
    # separate from `gaps` on purpose: they do not make a trail
    # "unclean", and they never affect any decision.
    reviewer_flags: list[dict] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not self.gaps


def find_gaps(request: RequestView, audit_events: list[AuditEventView],
              activity_entries: list | None = None,
              broken_chain: list[int] | None = None,
              reviewer_flags: list | None = None) -> AuditReport:
    """Deterministic gap check for one request, in both directions:
    decisions in the API trail that the activity log never recorded,
    and decisions the activity log recorded that never reached the API
    trail. The reverse check only runs when this pipeline actually
    touched the request (``activity_entries`` non-empty): the seeded
    decided request has no activity entries at all, and flagging it
    would be a false positive, not a gap."""
    gaps: list[AuditGap] = []
    actions = [e.action for e in audit_events]
    decided_actors = {e.actor_user_id for e in audit_events
                      if e.action == "decided"}

    if request.status == "decided":
        if "decided" not in actions:
            gaps.append(AuditGap(
                "DECIDED_WITHOUT_AUDIT_EVENT",
                "Request is decided but the audit trail has no 'decided' event."))
        if not request.decided_by_user_id:
            gaps.append(AuditGap(
                "DECIDED_WITHOUT_APPROVER",
                "Request is decided but no decider is recorded on the request."))
        elif (decided_actors
              and request.decided_by_user_id not in decided_actors):
            gaps.append(AuditGap(
                "DECIDER_MISMATCH",
                f"No audit 'decided' event was by "
                f"{request.decided_by_user_id}, the request's decider."))
        if "claimed" not in actions:
            gaps.append(AuditGap(
                "DECIDED_WITHOUT_CLAIM",
                "Request is decided but was never claimed according to the "
                "audit trail."))
    if request.status == "claimed" and "claimed" not in actions:
        gaps.append(AuditGap(
            "CLAIMED_WITHOUT_AUDIT_EVENT",
            "Request is claimed but the audit trail has no 'claimed' event."))
    if request.status in ("submitted", "claimed", "decided") and "submitted" not in actions:
        gaps.append(AuditGap(
            "MISSING_SUBMITTED_EVENT",
            "The audit trail has no 'submitted' event for this request."))
    if broken_chain:
        gaps.append(AuditGap(
            "ACTIVITY_LOG_TAMPERED",
            f"Agent-activity hash chain is broken at entries {broken_chain}."))
    if activity_entries is not None and activity_entries:
        activity_actions = {e.action for e in activity_entries}
        if "decision_recorded" in activity_actions and "decided" not in actions:
            gaps.append(AuditGap(
                "DECISION_IN_ACTIVITY_NOT_AUDIT",
                "The activity log says a decision was recorded, but the API "
                "audit trail has no 'decided' event."))
        if "decided" in actions and "decision_recorded" not in activity_actions:
            gaps.append(AuditGap(
                "DECISION_IN_AUDIT_NOT_ACTIVITY",
                "The API audit trail has a 'decided' event, but the "
                "agent-activity log has no 'decision_recorded' entry for "
                "this request."))
    flags = [f.to_dict() if hasattr(f, "to_dict") else dict(f)
             for f in (reviewer_flags or [])]
    return AuditReport(
        request_id=request.id, gaps=gaps,
        audit_events=len(audit_events),
        activity_entries=len(activity_entries or []),
        reviewer_flags=flags)


def record_reviewer_flags(log: AgentActivityLog,
                          flags: list[ReviewerFlag]) -> list[dict]:
    """Write reviewer-pattern flags into the activity log as
    first-class ``reviewer_pattern_flagged`` events, and return the
    flag dicts that were newly written.

    Idempotent per flag identity: a flag's key is (code, reviewer,
    request, sample size) — the sample size is 0 for fast-decision
    flags and the real sample for agreement flags, whose request is
    the last request that contributed to the sample. Re-running the
    audit over the same history therefore does not pile duplicate
    flag events into the log — but a growing sample produces a fresh
    agreement flag. Writing a flag changes
    nothing else: flags are advisory, and this function has no code
    path that touches any decision.
    """
    existing = set()
    for entry in log.entries:
        if entry.action != "reviewer_pattern_flagged":
            continue
        d = entry.details or {}
        existing.add((d.get("code"), d.get("reviewer"),
                      entry.request_id, d.get("sample_size")))
    written: list[dict] = []
    for flag in flags:
        # Fast flags are per-decision (sample_size stays 0 in the
        # key); agreement flags are per-sample, so their key carries
        # the request's id only via the sample size.
        key_sample = flag.sample_size if flag.code == "HIGH_AGREEMENT_RATE" else 0
        key = (flag.code, flag.reviewer, flag.request_id, key_sample)
        if key in existing:
            continue
        entry = log.record(
            agent="audit_agent", action="reviewer_pattern_flagged",
            request_id=flag.request_id,
            details={"code": flag.code, "reviewer": flag.reviewer,
                     "message": flag.message,
                     "request_ids": list(flag.request_ids),
                     "latency_seconds": flag.latency_seconds,
                     "sample_size": flag.sample_size,
                     "agreement_rate": flag.agreement_rate,
                     "severity": flag.severity,
                     "advisory": flag.advisory})
        existing.add(key)
        written.append({**flag.to_dict(), "log_seq": entry.seq})
    return written


def record_appeal(log: AgentActivityLog, request_id: str, reason: str,
                  recorded_by: str = "member") -> dict:
    """Record an appeal in the activity log. The decision is NOT changed:
    appeals are a separate human process, and this function has no code
    path that touches the API's decision endpoint."""
    entry = log.record(
        agent="audit_agent", action="appeal_recorded",
        request_id=request_id,
        details={"reason": reason, "recorded_by": recorded_by,
                 "decision_unchanged": True})
    return {"ok": True, "appeal_entry_seq": entry.seq,
            "message": "Appeal recorded. The original decision stands "
                       "until a human reviewer looks at the appeal — "
                       "recording an appeal never overturns a decision."}
