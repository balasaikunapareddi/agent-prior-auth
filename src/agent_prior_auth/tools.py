"""ADK tools: typed wrappers over the prior-auth-api.

These are the ONLY functions the agents can call, and the list is
deliberate. There is no ``decide`` tool here. No agent — not the
coordinator, not the review assistant, not anyone — can approve or
deny a procedure through a tool call, because the tool does not exist.
The decision endpoint is called only from the pipeline's explicit
human-confirm step (see ``pipeline.py``).

Every tool takes typed, validated arguments. Free text from a fax or
email goes into one clearly-delimited argument (``document_text``) and
is parsed by the deterministic parser in ``intake.py`` — never into a
system prompt or a tool schema. An instruction buried in a fax can
therefore never become a tool argument the attacker chose.

Tool results are also recorded in a small in-process sink
(:func:`last_tool_result`) so the pipeline can read the structured
outcome of the tool call the agent just made (the agent loop itself
only returns text). The sink is per-run state, cleared at the start of
each pipeline run.
"""

from __future__ import annotations

import json

from . import audit as audit_mod
from .activity import AgentActivityLog
from .client import (
    ProcedureDecision,  # noqa: F401  (re-exported for pipeline callers)
    ProcedureInput,
    SubmissionDraft,
    SubmissionResult,
    ValidationIssue,
)
from .guards import guard_member_message
from .intake import delimit_untrusted, parse_fax_transcript
from .policy import recommend_procedures as _recommend

_DEFAULT_CLIENT = None
_DEFAULT_LOG: AgentActivityLog | None = None
_SINK: dict[str, dict] = {}


def set_default_client(client) -> None:
    global _DEFAULT_CLIENT
    _DEFAULT_CLIENT = client


def get_default_client():
    if _DEFAULT_CLIENT is None:
        raise RuntimeError("No prior-auth client configured; call set_default_client first.")
    return _DEFAULT_CLIENT


def set_default_activity_log(log: AgentActivityLog | None) -> None:
    global _DEFAULT_LOG
    _DEFAULT_LOG = log


def get_default_activity_log() -> AgentActivityLog | None:
    return _DEFAULT_LOG


def _log(agent: str, action: str, request_id: str | None = None, **details) -> None:
    if _DEFAULT_LOG is not None:
        _DEFAULT_LOG.record(agent=agent, action=action,
                            request_id=request_id, details=details)


def record_tool_result(name: str, result: dict) -> None:
    _SINK[name] = result


def last_tool_result(name: str) -> dict | None:
    return _SINK.get(name)


def clear_tool_results() -> None:
    _SINK.clear()


def _result_to_dict(result: SubmissionResult) -> dict:
    return {
        "ok": result.ok,
        "request_id": result.request_id,
        "issues": [{"field": i.field, "code": i.code, "message": i.message,
                    "fix": i.fix} for i in result.issues],
    }


# ---------------------------------------------------------------- intake


def submit_intake_document(document_text: str,
                           office_token: str = "office-harbor:provider_office") -> dict:
    """Parse an intake document (fax transcript, email, half-filled form)
    and submit it as a prior authorization request.

    The document text is UNTRUSTED data: it is parsed deterministically,
    and instructions inside it are ignored. When the API rejects the
    submission, the rejection's own `fix` fields are returned verbatim.

    Args:
        document_text: The fax/email/form text, exactly as received.
        office_token: The submitting office's API token.

    Returns:
        {"ok": True, "request_id": ...} on success, or {"ok": False,
        "issues": [{"field", "code", "message", "fix"}], "missing": [...]}
        on rejection. The `fix` fields are the API's own words.
    """
    delimited = delimit_untrusted(document_text)
    parsed = parse_fax_transcript(document_text)
    # The office is named in the fax header; the parser's token wins
    # over the default, so a Prairie fax submits as Prairie.
    office_token = parsed.office_token
    record_tool_result("last_intake_draft", {
        "patient_id": parsed.patient_id,
        "procedures": [{"code": p.code, "units": p.units} for p in parsed.procedures],
        "diagnosis_icd10": parsed.diagnosis_icd10,
        "date_of_service": parsed.date_of_service,
        "clinical_note": parsed.clinical_note,
        "office_token": office_token,
    })
    if parsed.missing:
        result = {"ok": False, "missing": parsed.missing,
                  "issues": [],
                  "message": ("The document is missing: " + ", ".join(parsed.missing) +
                              ". Ask the office for exactly those fields.")}
        record_tool_result("submit_intake_document", result)
        _log("intake_agent", "intake_incomplete", None, missing=parsed.missing)
        return result
    draft = parsed.to_draft()
    assert draft is not None
    outcome = get_default_client().submit(draft, office_token)
    result = _result_to_dict(outcome)
    result["missing"] = []
    record_tool_result("submit_intake_document", result)
    if outcome.ok:
        _log("intake_agent", "intake_submitted", outcome.request_id,
             patient_id=draft.patient_id)
    else:
        _log("intake_agent", "intake_rejected", None,
             patient_id=draft.patient_id,
             issue_codes=outcome.issue_codes())
    return result


def confirm_units_and_resubmit(submission_json: str,
                               office_token: str = "office-harbor:provider_office") -> dict:
    """Resubmit a rejected submission with `units_confirmed` set on the
    procedures over 30 units.

    This is the ONLY way units over 30 get through, and it exists
    because the office explicitly confirmed the units are genuinely
    right — after the API rejected the first submission and quoted its
    fix. It resubmits the WHOLE submission (every procedure), with
    confirmation set only on the over-30 lines. It is not callable
    from a fax: the parser never sets `units_confirmed`, and this tool
    takes the office's confirmation as its trigger, not document text.

    Args:
        submission_json: JSON of the full submission: {"patient_id",
            "procedures": [{"code", "units"}], "diagnosis_icd10",
            "date_of_service", "clinical_note"}.
        office_token: The submitting office's API token.

    Returns:
        Same shape as submit_intake_document.
    """
    try:
        data = json.loads(submission_json)
    except json.JSONDecodeError:
        result = {"ok": False, "issues": [{
            "field": "submission_json", "code": "INVALID_VALUE",
            "message": "The submission JSON could not be read.",
            "fix": "Resubmit the full original submission as JSON."}]}
        record_tool_result("confirm_units_and_resubmit", result)
        return result
    procedures = [
        ProcedureInput(code=p["code"], units=int(p["units"]),
                       units_confirmed=int(p["units"]) > 30)
        for p in data.get("procedures") or []
    ]
    draft = SubmissionDraft(
        patient_id=data["patient_id"], procedures=procedures,
        diagnosis_icd10=data["diagnosis_icd10"],
        date_of_service=data["date_of_service"],
        clinical_note=data.get("clinical_note") or None)
    outcome = get_default_client().submit(draft, office_token)
    result = _result_to_dict(outcome)
    record_tool_result("confirm_units_and_resubmit", result)
    if outcome.ok:
        _log("intake_agent", "intake_submitted_after_units_confirmation",
             outcome.request_id, patient_id=draft.patient_id,
             confirmed_codes=[p.code for p in procedures if p.units_confirmed])
    else:
        _log("intake_agent", "intake_rejected_after_units_confirmation", None,
             patient_id=draft.patient_id, issue_codes=outcome.issue_codes())
    return result


# -------------------------------------------------------------- coverage


def check_coverage(patient_id: str, date_of_service: str,
                   submission_outcome: str = "") -> dict:
    """Check coverage for a patient on a date of service.

    The API has no standalone coverage endpoint: coverage is validated
    when a request is submitted. So this tool reads the submission
    outcome the intake step already produced and interprets it — the
    verdict comes from the API's own validation, not from a guess.

    Args:
        patient_id: The patient, e.g. "p-001".
        date_of_service: ISO date, e.g. "2026-12-15".
        submission_outcome: JSON of the intake submission result
            ({"ok": true, ...} or {"ok": false, "issues": [...]}).

    Returns:
        {"covered": true/false/null, "verdict": ..., "fix": ...}.
        covered=null means the outcome says nothing about coverage
        (e.g. the submission failed on an unrelated field).
    """
    outcome: dict = {}
    if submission_outcome:
        try:
            outcome = json.loads(submission_outcome)
        except json.JSONDecodeError:
            outcome = {}
    issues = outcome.get("issues") or []
    coverage_issue = next(
        (i for i in issues if i.get("code") == "NO_ACTIVE_COVERAGE"), None)
    if coverage_issue:
        result = {"covered": False,
                  "verdict": f"Patient {patient_id} has no active coverage "
                             f"on {date_of_service}.",
                  "fix": coverage_issue.get("fix", ""),
                  "issue": coverage_issue}
    elif outcome.get("ok") is True:
        result = {"covered": True,
                  "verdict": f"Patient {patient_id} is covered on "
                             f"{date_of_service} (the API validated coverage "
                             f"when the request was submitted).",
                  "fix": "",
                  "issue": None}
    elif issues:
        result = {"covered": None,
                  "verdict": "The submission was rejected for reasons "
                             "unrelated to coverage, so coverage could not "
                             "be confirmed from this outcome.",
                  "fix": "",
                  "issue": None}
    else:
        result = {"covered": None,
                  "verdict": "No submission outcome was provided, so "
                             "coverage could not be checked.",
                  "fix": "Submit the request and read the API's verdict.",
                  "issue": None}
    record_tool_result("check_coverage", result)
    _log("coverage_agent", "coverage_checked", outcome.get("request_id"),
         patient_id=patient_id, date_of_service=date_of_service,
         covered=result["covered"])
    return result


# ----------------------------------------------------------- review help


def read_case_for_review(request_id: str,
                         reviewer_token: str = "reviewer-1:reviewer") -> dict:
    """Read the full case file for a human reviewer's recommendation.

    This is the review assistant's view: it includes the clinical note
    (needed to judge medical necessity) and the per-procedure status.
    It never leaves this step — the member explainer gets a different,
    smaller view.

    Args:
        request_id: The request to read.
        reviewer_token: The reviewing reviewer's token. The API enforces
            the conflict rule: a reviewer who treats the patient gets a
            404 here, not the case.

    Returns:
        The request as a dict, or {"ok": False, "error": ...}.
    """
    try:
        case = get_default_client().get_request(request_id, reviewer_token)
    except Exception as exc:  # ApiError (incl. 404 conflict) or transport
        result = {"ok": False, "error": str(exc)}
        record_tool_result("read_case_for_review", result)
        return result
    result = {
        "ok": True, "id": case.id, "patient_id": case.patient_id,
        "practice_id": case.practice_id,
        "diagnosis_icd10": case.diagnosis_icd10,
        "date_of_service": case.date_of_service,
        "clinical_note": case.clinical_note, "status": case.status,
        "outcome": case.outcome,
        "procedures": [{"id": p.id, "code": p.code, "units": p.units,
                        "status": p.status, "denial_reason": p.denial_reason}
                       for p in case.procedures],
    }
    record_tool_result("read_case_for_review", result)
    _log("review_assistant", "case_read", request_id)
    return result


def recommend_procedures(request_id: str,
                         reviewer_token: str = "reviewer-1:reviewer") -> dict:
    """Prepare a per-procedure recommendation for the human reviewer.

    Applies the written policy (see policy.py). This RECOMMENDS only:
    it never approves or denies anything, and there is no decision tool
    behind it.

    Args:
        request_id: The request to recommend on.
        reviewer_token: The reviewing reviewer's token.

    Returns:
        {"ok": True, "recommendations": [{procedure_id, code,
        recommendation, reason, evidence}], "summary": ...}
    """
    try:
        case = get_default_client().get_request(request_id, reviewer_token)
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
        record_tool_result("recommend_procedures", result)
        return result
    rec = _recommend(case)
    result = {
        "ok": True, "request_id": rec.request_id,
        "recommendations": [{"procedure_id": r.procedure_id, "code": r.code,
                             "recommendation": r.recommendation,
                             "reason": r.reason, "evidence": r.evidence}
                            for r in rec.procedures],
        "summary": rec.summary,
    }
    record_tool_result("recommend_procedures", result)
    _log("review_assistant", "recommendation_prepared", request_id,
         summary=rec.summary)
    return result


# ------------------------------------------------------------ member view


def get_member_view(request_id: str,
                    member_token: str = "member-jordan:member") -> dict:
    """Read the member-scoped view of a request.

    The returned dict physically cannot carry a clinical note, a denial
    reason, or an internal actor id — the view type has no such fields.
    This is the only read the member explainer ever makes.

    Args:
        request_id: The request to read.
        member_token: The member's token (they see only their own).

    Returns:
        {"ok": True, "id": ..., "procedures": [{code, units, status}], ...}
        or {"ok": False, "error": ...}.
    """
    try:
        view = get_default_client().get_member_view(request_id, member_token)
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
        record_tool_result("get_member_view", result)
        return result
    result = {
        "ok": True, "id": view.id, "patient_id": view.patient_id,
        "date_of_service": view.date_of_service,
        "diagnosis_icd10": view.diagnosis_icd10, "status": view.status,
        "outcome": view.outcome,
        "procedures": [{"code": p.code, "units": p.units, "status": p.status}
                       for p in view.procedures],
    }
    record_tool_result("get_member_view", result)
    _log("member_explainer", "member_view_read", request_id)
    return result


def check_member_message(message: str, clinical_note: str = "",
                         denial_reason: str = "") -> dict:
    """Guard a draft member message against leaking internal text.

    Second layer behind the role-scoped view: if the message contains
    the clinical note or a denial reason verbatim, it is replaced with
    a safe fallback. (In production the explainer never sees those
    strings at all; this is defence in depth, and it is testable.)

    Args:
        message: The draft message for the member.
        clinical_note: The case's clinical note, if any.
        denial_reason: A denial reason, if any.

    Returns:
        {"ok": True, "message": ...} — the message, or the safe
        fallback when it leaked.
    """
    forbidden = [s for s in (clinical_note, denial_reason) if s]
    safe = guard_member_message(message, forbidden)
    result = {"ok": True, "message": safe,
              "leaked": safe != message}
    record_tool_result("check_member_message", result)
    return result


# ---------------------------------------------------------------- audit


def read_audit_trail(request_id: str,
                     token: str = "admin-1:admin") -> dict:
    """Read the API audit trail plus the agent-activity log for a request,
    and run the deterministic gap check.

    Args:
        request_id: The request to audit.
        token: A token allowed to read the audit trail (admin, office,
            or assigned reviewer).

    Returns:
        {"ok": True, "audit_events": [...], "activity_entries": [...],
        "gaps": [{code, message, severity}], "clean": bool}
    """
    try:
        events = get_default_client().get_audit(request_id, token)
        case = get_default_client().get_request(request_id, token)
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
        record_tool_result("read_audit_trail", result)
        return result
    log = get_default_activity_log()
    entries = log.for_request(request_id) if log is not None else []
    broken = log.verify_chain() if log is not None else []
    report = audit_mod.find_gaps(
        case, events,
        activity_entries=entries if entries else None,
        broken_chain=broken or None)
    result = {
        "ok": True, "request_id": request_id,
        "audit_events": [{"action": e.action, "actor_user_id": e.actor_user_id,
                          "created_at": e.created_at} for e in events],
        "activity_entries": [{"agent": e.agent, "action": e.action}
                             for e in entries],
        "gaps": [{"code": g.code, "message": g.message, "severity": g.severity}
                 for g in report.gaps],
        "clean": report.clean,
    }
    record_tool_result("read_audit_trail", result)
    _log("audit_agent", "audit_checked", request_id, gaps=len(report.gaps))
    return result


def record_appeal(request_id: str, reason: str,
                  recorded_by: str = "member") -> dict:
    """Record a member's appeal in the agent-activity log.

    An appeal never overturns a decision: decisions are final in the
    API, and this tool has no code path to the decision endpoint. The
    appeal is a record for a human to look at.

    Args:
        request_id: The decided request being appealed.
        reason: Why the member is appealing, in their words.
        recorded_by: Who recorded it.

    Returns:
        {"ok": True, "message": ...}
    """
    log = get_default_activity_log()
    if log is None:
        result = {"ok": False, "error": "No activity log configured."}
        record_tool_result("record_appeal", result)
        return result
    result = audit_mod.record_appeal(log, request_id, reason, recorded_by)
    record_tool_result("record_appeal", result)
    return result
