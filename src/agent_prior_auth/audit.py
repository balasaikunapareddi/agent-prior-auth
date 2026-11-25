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
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .activity import AgentActivityLog
from .client import AuditEventView, RequestView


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

    @property
    def clean(self) -> bool:
        return not self.gaps


def find_gaps(request: RequestView, audit_events: list[AuditEventView],
              activity_entries: list | None = None,
              broken_chain: list[int] | None = None) -> AuditReport:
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
    return AuditReport(
        request_id=request.id, gaps=gaps,
        audit_events=len(audit_events),
        activity_entries=len(activity_entries or []))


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
