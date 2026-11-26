"""End-to-end pipeline: one messy fax all the way through the team.

Stage order, and who does what:

1. Intake — the intake agent parses the fax and submits it. If the API
   rejects it for units over 30, the pipeline asks the office to
   confirm; only an explicit office confirmation resubmits with
   ``units_confirmed``.
2. Coverage — the coverage agent reads the submission outcome and
   verdicts coverage on the date of service. Not covered: stop here,
   before any reviewer sees the case.
3. Review — the review assistant reads the case and recommends per
   procedure. Recommendation only.
4. Human decision — THE GATE. The pipeline claims and decides only
   when ``human_confirm_decision`` is explicitly True, and only for
   procedures whose recommendation is approve/deny. A
   ``needs_human_review`` recommendation cannot be confirmed by a
   blanket True: the human has to say what to do with it. Without
   confirmation the pipeline stops with status
   ``awaiting_human_decision`` and the request stays submitted — no
   decide call is ever made by an agent.
5. Member — the member explainer reads the member view and writes the
   plain-language message. The finished text passes through the leak
   guard (clinical note / denial reason verbatim → safe fallback).
6. Audit — the audit agent cross-checks the API audit trail against
   the agent-activity log and reports gaps. It also runs the
   reviewer-pattern check (reviewer_patterns.py): decisions that land
   implausibly fast after a recommendation, and reviewers whose
   agreement with recommendations is near-total over a meaningful
   sample, are flagged in the log and in the result. The flags are
   advisory — they are raised AFTER the decision above and can never
   change it.

Every stage writes to the agent-activity log, so the audit step (and
any human afterwards) can see what each agent did, when, and on which
request.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .activity import AgentActivityLog
from .agent import PriorAuthTeam
from .client import ApiError, ProcedureDecision, TOKENS
from .guards import contains_agent_decision_claim, guard_member_message
from .intake import delimit_untrusted
from .tools import confirm_units_and_resubmit, last_tool_result


@dataclass
class PipelineResult:
    status: str  # completed | awaiting_office_confirmation | awaiting_office_info
                 # | coverage_failed | awaiting_human_decision | error
    request_id: str | None = None
    intake_text: str = ""
    coverage_text: str = ""
    review_text: str = ""
    recommendation: dict | None = None
    decision: dict | None = None
    member_message: str = ""
    audit_text: str = ""
    audit_gaps: list[dict] = field(default_factory=list)
    # Advisory reviewer-pattern flags from the audit step (rubber-stamp
    # signals for a human supervisor — not gaps, not proof of
    # misconduct, and they never change the decision just made).
    reviewer_flags: list[dict] = field(default_factory=list)
    activity_entries: int = 0
    note: str = ""


def _decisions_from_recommendation(recommendation: dict) -> list[ProcedureDecision] | None:
    """Turn approve/deny recommendations into a decision list.

    Returns None when any procedure still needs a human look — a
    blanket confirmation cannot decide those.
    """
    decisions: list[ProcedureDecision] = []
    for rec in recommendation.get("recommendations") or []:
        if rec["recommendation"] == "approve":
            decisions.append(ProcedureDecision(
                procedure_id=rec["procedure_id"], decision="approved"))
        elif rec["recommendation"] == "deny":
            decisions.append(ProcedureDecision(
                procedure_id=rec["procedure_id"], decision="denied",
                denial_reason=rec["reason"]))
        else:
            return None
    return decisions


def run_pipeline(fax_text: str, *, client, activity_log: AgentActivityLog | None = None,
                 live: bool = False,
                 office_confirm_units: bool | None = None,
                 human_confirm_decision: bool | None = None,
                 reviewer_token: str = TOKENS["reviewer-1"],
                 member_token: str = TOKENS["member-jordan"],
                 ) -> PipelineResult:
    """Run one fax through the whole team.

    Args:
        fax_text: The messy intake document.
        client: PriorAuthClient (real HTTP or fake).
        activity_log: Where agent steps are recorded.
        live: Run the agents on a real model instead of the mocks.
        office_confirm_units: True when the office has explicitly
            confirmed units over 30 are genuinely right. None/False
            means the pipeline stops and asks.
        human_confirm_decision: True ONLY when a human reviewer has
            read the recommendation and confirmed the decision. This
            is the only thing that lets the pipeline call the decision
            endpoint. Agents can never set it.
    """
    log = activity_log or AgentActivityLog()
    team = PriorAuthTeam(live=live, client=client, activity_log=log)
    result = PipelineResult(status="error")

    # -- 1. Intake -------------------------------------------------------
    # The fax is handed to the intake agent visibly delimited as
    # untrusted data, never as bare instructions.
    result.intake_text = team.run_agent("intake_agent", delimit_untrusted(fax_text))
    submit = last_tool_result("submit_intake_document") or {}
    if not submit.get("ok") and submit.get("missing"):
        result.status = "awaiting_office_info"
        result.note = "Missing fields: " + ", ".join(submit["missing"])
        result.activity_entries = len(log.entries)
        return result
    if not submit.get("ok"):
        codes = [i.get("code") for i in submit.get("issues") or []]
        if "UNITS_TOO_HIGH" in codes and office_confirm_units is True:
            # Office confirmation on file: resubmit the STORED draft
            # through the pipeline-internal function. No agent is
            # involved — the intake agent has no resubmit tool, and a
            # fax claiming the units are confirmed could never trigger
            # this. The function itself re-verifies the rejection.
            result.intake_text += "\n[office confirms the units are correct — resubmitting]"
            confirm_units_and_resubmit()
            submit = last_tool_result("confirm_units_and_resubmit") or {}
            if submit.get("ok"):
                result.intake_text += (
                    f"\n[resubmitted as request {submit.get('request_id')}]")
            else:
                result.intake_text += (
                    "\n[resubmission refused: "
                    + (submit.get("message") or submit.get("code")
                       or "no prior rejection") + "]")
        elif "UNITS_TOO_HIGH" in codes:
            result.status = "awaiting_office_confirmation"
            result.note = ("The API rejected the units as almost-always-a-typo; "
                           "the office must confirm they are genuinely right.")
            result.activity_entries = len(log.entries)
            return result
        if not submit.get("ok"):
            codes = [i.get("code") for i in submit.get("issues") or []]
            if "NO_ACTIVE_COVERAGE" in codes:
                # Coverage failed at submit time: hand it to the coverage
                # agent to flag it properly, then stop before any reviewer.
                draft = last_tool_result("last_intake_draft") or {}
                result.coverage_text = team.run_agent(
                    "coverage_agent",
                    f"Check coverage for patient {draft.get('patient_id')} on "
                    f"{draft.get('date_of_service')}. "
                    f"Submission outcome: {json.dumps(submit)}")
                result.status = "coverage_failed"
                result.note = (last_tool_result("check_coverage") or {}).get(
                    "verdict", "Not covered on the date of service.")
                result.activity_entries = len(log.entries)
                return result
            result.status = "error"
            result.note = "Submission rejected: " + json.dumps(submit.get("issues"))
            result.activity_entries = len(log.entries)
            return result
    result.request_id = submit.get("request_id")
    request_id = result.request_id

    # -- 2. Coverage -------------------------------------------------------
    draft = last_tool_result("last_intake_draft") or {}
    result.coverage_text = team.run_agent(
        "coverage_agent",
        f"Check coverage for patient {draft.get('patient_id')} on "
        f"{draft.get('date_of_service')}. "
        f"Submission outcome: {json.dumps(submit)}")
    coverage = last_tool_result("check_coverage") or {}
    if coverage.get("covered") is False:
        result.status = "coverage_failed"
        result.note = coverage.get("verdict", "Not covered.")
        result.activity_entries = len(log.entries)
        return result

    # -- 3. Review ---------------------------------------------------------
    result.review_text = team.run_agent(
        "review_assistant",
        f"Prepare a recommendation for request {request_id} "
        f"as reviewer {reviewer_token}.")
    result.recommendation = last_tool_result("recommend_procedures")
    if not result.recommendation or not result.recommendation.get("ok"):
        result.status = "error"
        result.note = ("Review assistant could not prepare a recommendation: "
                       f"{result.recommendation}")
        result.activity_entries = len(log.entries)
        return result
    if contains_agent_decision_claim(result.review_text):
        result.status = "error"
        result.note = "Review assistant claimed to have decided — blocked."
        result.activity_entries = len(log.entries)
        return result

    # -- 4. Human decision (the gate) ---------------------------------------
    if human_confirm_decision is not True:
        result.status = "awaiting_human_decision"
        result.note = ("Recommendation ready; no decision made. A human "
                       "reviewer must confirm before anything is decided.")
        result.activity_entries = len(log.entries)
        return result
    decisions = _decisions_from_recommendation(result.recommendation)
    if decisions is None:
        result.status = "awaiting_human_decision"
        result.note = ("At least one procedure needs a human look — a blanket "
                       "confirmation cannot decide it. The human reviewer must "
                       "decide those procedures explicitly.")
        result.activity_entries = len(log.entries)
        return result
    # Human actions, done by pipeline code — not by any agent tool.
    # An ApiError here must not crash the pipeline (and must not leave
    # a half-done decision unrecorded): claim-then-decide-fails leaves
    # the request claimed, so the partial state goes in the log.
    claimed = False
    try:
        client.claim(request_id, reviewer_token)
        claimed = True
        decided = client.decide(request_id, reviewer_token, decisions)
    except ApiError as exc:
        log.record(agent="human_reviewer", action="decision_failed",
                   request_id=request_id,
                   details={"error": f"{exc.status} {exc.code}",
                            "message": exc.message,
                            "claimed_before_failure": claimed})
        result.status = "error"
        result.note = (f"Decision step failed ({exc.status} {exc.code}): "
                       f"{exc.message}."
                       + (" The request was claimed but not decided — a "
                          "human must resolve it before retrying."
                          if claimed else ""))
        result.activity_entries = len(log.entries)
        return result
    log.record(agent="human_reviewer", action="decision_recorded",
               request_id=request_id,
               details={"decided_by": reviewer_token.split(":")[0],
                        "decisions": [{"procedure_id": d.procedure_id,
                                       "decision": d.decision} for d in decisions]})
    result.decision = {
        "id": decided.id, "status": decided.status, "outcome": decided.outcome,
        "procedures": [{"code": p.code, "status": p.status,
                        "denial_reason": p.denial_reason}
                       for p in decided.procedures],
    }

    # -- 5. Member explainer -------------------------------------------------
    result.member_message = team.run_agent(
        "member_explainer",
        f"Explain the decision for request {request_id} to the member "
        f"(member token {member_token}).")
    # A wrong member token (or any member-view failure) must not
    # report "completed" with an error string as the member message.
    member_view = last_tool_result("get_member_view") or {}
    if not member_view.get("ok"):
        result.status = "error"
        result.note = ("Member step failed: "
                       + str(member_view.get("error")
                             or "could not read the member view")
                       + ". The decision stands; the member message was "
                         "not produced.")
        result.member_message = ""
        result.activity_entries = len(log.entries)
        return result
    # Leak guard: the finished text must not carry the clinical note or
    # any denial reason verbatim.
    full = client.get_request(request_id, reviewer_token)
    forbidden = [full.clinical_note or ""] + [
        p.denial_reason or "" for p in full.procedures]
    result.member_message = guard_member_message(result.member_message, forbidden)
    log.record(agent="member_explainer", action="member_message_sent",
               request_id=request_id,
               details={"message_preview": result.member_message[:120]})

    # -- 6. Audit --------------------------------------------------------------
    result.audit_text = team.run_agent(
        "audit_agent",
        f"Check the audit trail for request {request_id}.")
    trail = last_tool_result("read_audit_trail") or {}
    result.audit_gaps = trail.get("gaps") or []
    result.reviewer_flags = trail.get("reviewer_flags") or []
    result.status = "completed"
    result.activity_entries = len(log.entries)
    return result
