"""ADK tools: typed wrappers over the prior-auth-api.

These are the ONLY functions the agents can call, and the list is
deliberate. There is no ``decide`` tool here. No agent — not the
coordinator, not the review assistant, not anyone — can approve or
deny a procedure through a tool call, because the tool does not exist.
The decision endpoint is called only from the pipeline's explicit
human-confirm step (see ``pipeline.py``).

There is also no resubmission tool on any agent.
:func:`confirm_units_and_resubmit` is pipeline-internal: it resubmits
only the stored draft, and only when the tool-result sink records a
``UNITS_TOO_HIGH`` rejection for that exact draft. An agent can never
call it, and no caller can hand it a submission of their own — the
fax's own claim that "the units are confirmed" is just text.

Every tool takes typed, validated arguments. Free text from a fax or
email goes into one clearly-delimited argument (``document_text``) and
is parsed by the deterministic parser in ``intake.py`` — never into a
system prompt or a tool schema. The pipeline wraps the fax in
:func:`intake.delimit_untrusted` before handing it to the intake agent,
so the document arrives visibly marked as data. An instruction buried
in a fax can therefore never become a tool argument the attacker chose.

Tool results are also recorded in a small in-process sink
(:func:`last_tool_result`) so the pipeline can read the structured
outcome of the tool call the agent just made (the agent loop itself
only returns text). The sink is per-run state, cleared at the start of
each pipeline run. Server-side tools read the sink instead of trusting
a model-supplied copy of a result: :func:`check_coverage` ignores its
``submission_outcome`` argument and derives the verdict from the
recorded submission outcome.
"""

from __future__ import annotations

import re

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
from .intake import parse_fax_transcript
from .policy import recommend_procedures as _recommend
from .reviewer_patterns import analyze_reviewer_patterns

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
                           office_token: str | None = None) -> dict:
    """Parse an intake document (fax transcript, email, half-filled form)
    and submit it as a prior authorization request.

    The document text is UNTRUSTED data: it is parsed deterministically,
    and instructions inside it are ignored. When the API rejects the
    submission, the rejection's own `fix` fields are returned verbatim.

    Args:
        document_text: The fax/email/form text, exactly as received.
        office_token: The submitting office's API token. When omitted,
            the office named in the fax header is used. An explicitly
            passed token wins over the parsed one, and the override is
            logged — a caller that passes a token is saying which
            office is submitting, not asking the parser.

    Returns:
        {"ok": True, "request_id": ...} on success, or {"ok": False,
        "issues": [{"field", "code", "message", "fix"}], "missing": [...]}
        on rejection. The `fix` fields are the API's own words.
    """
    parsed = parse_fax_transcript(document_text)
    # An explicitly passed token wins over the parsed one; otherwise
    # the office named in the fax header submits (a Prairie fax
    # submits as Prairie). The override is logged when it differs.
    effective_token = (office_token if office_token is not None
                       else parsed.office_token)
    overridden = (office_token is not None
                  and office_token != parsed.office_token)
    record_tool_result("last_intake_draft", {
        "patient_id": parsed.patient_id,
        "procedures": [{"code": p.code, "units": p.units} for p in parsed.procedures],
        "diagnosis_icd10": parsed.diagnosis_icd10,
        "date_of_service": parsed.date_of_service,
        "clinical_note": parsed.clinical_note,
        "office_token": effective_token,
        "office_token_overridden": overridden,
        "ambiguous_patient": parsed.ambiguous_patient,
        "ambiguous_date": parsed.ambiguous_date,
    })
    if overridden:
        _log("intake_agent", "office_token_override", None,
             parsed_token=parsed.office_token,
             explicit_token=office_token)
    if parsed.missing:
        notes = []
        if parsed.ambiguous_patient:
            notes.append("the document names more than one patient in the "
                         "subject line — the office must say which patient "
                         "this request is for")
        if parsed.ambiguous_date:
            notes.append("the 'Date of service' line carries more than one "
                         "date — the office must say which one is the date "
                         "of service")
        message = ("The document is missing: " + ", ".join(parsed.missing) +
                   ". Ask the office for exactly those fields.")
        if notes:
            message += " (" + "; ".join(notes) + ".)"
        result = {"ok": False, "missing": parsed.missing,
                  "issues": [],
                  "message": message}
        record_tool_result("submit_intake_document", result)
        _log("intake_agent", "intake_incomplete", None, missing=parsed.missing)
        return result
    draft = parsed.to_draft()
    assert draft is not None
    outcome = get_default_client().submit(draft, effective_token)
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


def confirm_units_and_resubmit(office_token: str | None = None) -> dict:
    """Resubmit the STORED draft with `units_confirmed` set — after the
    API rejected it for units over 30 and the office confirmed the
    units are genuinely right.

    This is pipeline-internal, not an agent tool: no agent has it in
    its tool list, and it takes NO submission from any caller. It
    reads the draft and the submission outcome back out of the
    tool-result sink and verifies, before resubmitting, that a
    ``UNITS_TOO_HIGH`` rejection is recorded for that exact draft
    (same patient, procedures, diagnosis, date — the sink only ever
    holds the draft the rejection was about). ``units_confirmed`` is
    set only on the procedures the rejection actually named. With no
    such rejection on record it refuses with code
    ``NO_PRIOR_REJECTION``: an invented submission, or a fax claiming
    the units are confirmed, can never resubmit anything.

    Args:
        office_token: Optional override for the submitting office's
            token; defaults to the token recorded with the stored draft.

    Returns:
        Same shape as submit_intake_document, or {"ok": False, "code":
        "NO_PRIOR_REJECTION", ...} when there is nothing to confirm.
    """
    prior = last_tool_result("submit_intake_document") or {}
    draft = last_tool_result("last_intake_draft") or {}
    draft_procedures = draft.get("procedures") or []

    def _refuse() -> dict:
        result = {"ok": False, "code": "NO_PRIOR_REJECTION",
                  "issues": [{
                      "field": "submission", "code": "NO_PRIOR_REJECTION",
                      "message": "No UNITS_TOO_HIGH rejection is recorded "
                                 "for the stored draft.",
                      "fix": "Submit the request first; only a rejection "
                             "for units over 30 can be confirmed and "
                             "resubmitted."}],
                  "missing": [],
                  "message": "Nothing to confirm: no UNITS_TOO_HIGH "
                             "rejection is recorded for the stored draft."}
        record_tool_result("confirm_units_and_resubmit", result)
        _log("intake_agent", "units_confirmation_refused", None,
             reason="NO_PRIOR_REJECTION")
        return result

    already = last_tool_result("confirm_units_and_resubmit") or {}
    if already.get("ok") is True:
        # The stored draft was already confirmed and resubmitted: the
        # rejection in the sink is spent, not a fresh one to confirm.
        return _refuse()
    rejected_codes: set[str] = set()
    saw_units_rejection = False
    for issue in prior.get("issues") or []:
        if issue.get("code") != "UNITS_TOO_HIGH":
            continue
        saw_units_rejection = True
        m = re.match(r"procedures\[(\d+)\]\.units", issue.get("field") or "")
        if m and 0 <= int(m.group(1)) < len(draft_procedures):
            rejected_codes.add(draft_procedures[int(m.group(1))]["code"])
    if saw_units_rejection and not rejected_codes:
        # The rejection named no procedure index we can map (unexpected
        # error shape): fall back to the draft's own over-30 lines,
        # which is exactly the set the API objected to.
        rejected_codes = {p["code"] for p in draft_procedures
                          if int(p["units"]) > 30}
    if (not saw_units_rejection or prior.get("ok") is not False
            or not draft_procedures or not rejected_codes):
        return _refuse()
    procedures = [
        ProcedureInput(code=p["code"], units=int(p["units"]),
                       units_confirmed=p["code"] in rejected_codes)
        for p in draft_procedures
    ]
    token = (office_token or draft.get("office_token")
             or "office-harbor:provider_office")
    stored = SubmissionDraft(
        patient_id=draft["patient_id"], procedures=procedures,
        diagnosis_icd10=draft["diagnosis_icd10"],
        date_of_service=draft["date_of_service"],
        clinical_note=draft.get("clinical_note") or None)
    outcome = get_default_client().submit(stored, token)
    result = _result_to_dict(outcome)
    result["missing"] = []
    record_tool_result("confirm_units_and_resubmit", result)
    if outcome.ok:
        # The resubmission supersedes the original rejection: the
        # sink's submission outcome is now the successful one, so
        # downstream steps (coverage reads it from the sink) see the
        # submission that actually exists, not the spent rejection.
        record_tool_result("submit_intake_document", result)
        _log("intake_agent", "intake_submitted_after_units_confirmation",
             outcome.request_id, patient_id=stored.patient_id,
             confirmed_codes=[p.code for p in procedures if p.units_confirmed])
    else:
        _log("intake_agent", "intake_rejected_after_units_confirmation", None,
             patient_id=stored.patient_id, issue_codes=outcome.issue_codes())
    return result


# -------------------------------------------------------------- coverage


def check_coverage(patient_id: str, date_of_service: str,
                   submission_outcome: str = "") -> dict:
    """Check coverage for a patient on a date of service.

    The API has no standalone coverage endpoint: coverage is validated
    when a request is submitted. So this tool reads the submission
    outcome the intake step already produced — from the tool-result
    sink, server-side — and interprets it. The verdict comes from the
    API's own validation, not from a guess, and not from anything the
    model hands in: the ``submission_outcome`` argument is IGNORED
    (kept only so existing callers' signatures keep working). A
    fabricated ``{"ok": true}`` for an uncovered patient therefore
    cannot produce a "covered" verdict.

    Args:
        patient_id: The patient, e.g. "p-001".
        date_of_service: ISO date, e.g. "2026-12-15".
        submission_outcome: DEPRECATED and ignored. Coverage is read
            from the recorded submission outcome, never from this.

    Returns:
        {"covered": true/false/null, "verdict": ..., "fix": ...}.
        covered=null means the recorded outcome says nothing about
        coverage (e.g. the submission failed on an unrelated field,
        or no submission is recorded yet).
    """
    outcome = last_tool_result("submit_intake_document") or {}
    draft = last_tool_result("last_intake_draft") or {}
    if not outcome:
        result = {"covered": None,
                  "verdict": "No submission outcome is recorded, so "
                             "coverage could not be checked.",
                  "fix": "Submit the request and read the API's verdict.",
                  "issue": None}
    elif (draft.get("patient_id") not in (None, patient_id)
          or draft.get("date_of_service") not in (None, date_of_service)):
        result = {"covered": None,
                  "verdict": "The recorded submission outcome is for a "
                             "different patient or date, so it says nothing "
                             "about coverage for this patient on this date.",
                  "fix": "Submit the request for this patient and date.",
                  "issue": None}
    else:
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
                             "reason": r.reason, "evidence": r.evidence,
                             "confidence": r.confidence}
                            for r in rec.procedures],
        "summary": rec.summary,
    }
    record_tool_result("recommend_procedures", result)
    # The recommendation is recorded WITH its per-procedure content
    # and the reviewer it was prepared for: the audit agent's
    # reviewer-pattern check (reviewer_patterns.py) measures decision
    # latency and recommendation/decision agreement from this entry
    # and the pipeline's `decision_recorded` entry, so both have to
    # be in the log with timestamps — which every log entry carries.
    _log("review_assistant", "recommendation_prepared", request_id,
         summary=rec.summary,
         reviewer=reviewer_token.split(":")[0],
         recommendations=[{"procedure_id": r["procedure_id"],
                           "code": r["code"],
                           "recommendation": r["recommendation"]}
                          for r in result["recommendations"]])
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
        "gaps": [{code, message, severity}], "clean": bool,
        "reviewer_flags": [...], "reviewer_stats": [...]}
        The reviewer flags are advisory oversight signals (see
        reviewer_patterns.py): a pattern for a human supervisor to
        review, not proof of misconduct, and never a gap.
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
    corrupt = list(getattr(log, "corrupt_lines", [])) if log is not None else []
    # Reviewer-pattern check: over the WHOLE log, not just this
    # request — agreement rates and rubber-stamping are patterns
    # across a reviewer's history. Flags are computed BEFORE any flag
    # events are written (flag events are not rec/decision events, so
    # they could never feed the analysis anyway), then written into
    # the log as first-class events. Advisory only: they are reported
    # alongside the gaps, never as gaps, and they change nothing.
    reviewer_flags: list[dict] = []
    reviewer_stats: list[dict] = []
    if log is not None:
        analysis = analyze_reviewer_patterns(log.entries)
        reviewer_flags = [f.to_dict() for f in analysis.flags]
        reviewer_stats = [s.to_dict() for s in analysis.stats]
        audit_mod.record_reviewer_flags(log, analysis.flags)
    report = audit_mod.find_gaps(
        case, events,
        activity_entries=entries if entries else None,
        broken_chain=broken or None,
        reviewer_flags=reviewer_flags)
    gaps = [{"code": g.code, "message": g.message, "severity": g.severity}
            for g in report.gaps]
    if corrupt:
        # The log loader skipped unreadable lines instead of crashing
        # (see activity.py): report them here so a damaged log is
        # visible to the auditor rather than silently short.
        gaps.append({
            "code": "ACTIVITY_LOG_CORRUPT_LINES",
            "message": (f"Agent-activity log has {len(corrupt)} unreadable "
                        f"line(s) (lines {corrupt}); those entries were "
                        f"skipped and are missing from this check."),
            "severity": "medium"})
    result = {
        "ok": True, "request_id": request_id,
        "audit_events": [{"action": e.action, "actor_user_id": e.actor_user_id,
                          "created_at": e.created_at} for e in events],
        "activity_entries": [{"agent": e.agent, "action": e.action}
                             for e in entries],
        "gaps": gaps,
        "clean": not gaps,
        "reviewer_flags": reviewer_flags,
        "reviewer_stats": reviewer_stats,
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
