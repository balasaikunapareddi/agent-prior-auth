"""Client + role-view tests against the fake API client.

These pin the safety properties the agents rely on: validation errors
carry fixes, the conflict rule returns 404, the member view physically
cannot carry a note or a denial reason, and decisions are final.
"""

import pytest

from agent_prior_auth.client import (
    ApiError,
    MemberRequestView,
    ProcedureDecision,
    ProcedureInput,
    SubmissionDraft,
    TOKENS,
)


def _draft(**over):
    data = {
        "patient_id": "p-001",
        "procedures": [ProcedureInput(code="72148", units=1)],
        "diagnosis_icd10": "M54.5",
        "date_of_service": "2026-12-15",
        "clinical_note": "Low back pain, failed 6 weeks of physical therapy.",
    }
    data.update(over)
    return SubmissionDraft(**data)


def test_submit_ok(client):
    result = client.submit(_draft(), TOKENS["office-harbor"])
    assert result.ok and result.request_id
    view = client.get_request(result.request_id, TOKENS["office-harbor"])
    assert view.status == "submitted"
    assert view.clinical_note.startswith("Low back pain")


def test_units_over_30_rejected_with_fix(client):
    result = client.submit(
        _draft(procedures=[ProcedureInput(code="97110", units=42)]),
        TOKENS["office-harbor"])
    assert not result.ok
    assert "UNITS_TOO_HIGH" in result.issue_codes()
    fix = result.fix_for("UNITS_TOO_HIGH")
    assert fix and "units_confirmed" in fix


def test_units_over_30_accepted_when_confirmed(client):
    result = client.submit(
        _draft(procedures=[ProcedureInput(code="97110", units=42,
                                          units_confirmed=True)]),
        TOKENS["office-harbor"])
    assert result.ok


def test_past_date_and_no_coverage_rejected_together(client):
    # Riley Thompson (p-004) has no active coverage at all, and the date
    # is in the past: the API returns every problem at once.
    result = client.submit(
        _draft(patient_id="p-004", date_of_service="2026-01-05"),
        TOKENS["office-prairie"])
    assert not result.ok
    assert set(result.issue_codes()) >= {"DATE_IN_PAST", "NO_ACTIVE_COVERAGE"}
    assert result.fix_for("NO_ACTIVE_COVERAGE")


def test_coverage_checked_on_date_of_service_not_today():
    # Morgan Reyes (p-002) is covered until 2026-06-30 only. Run the
    # clock in March so both dates are in the future.
    from datetime import date as _date
    from agent_prior_auth.client import FakePriorAuthClient
    march_client = FakePriorAuthClient(today=_date(2026, 3, 1))
    ok = march_client.submit(
        _draft(patient_id="p-002", date_of_service="2026-06-01"),
        TOKENS["office-harbor"])
    assert ok.ok
    bad = march_client.submit(
        _draft(patient_id="p-002", date_of_service="2026-12-15"),
        TOKENS["office-harbor"])
    assert not bad.ok and "NO_ACTIVE_COVERAGE" in bad.issue_codes()


def test_duplicate_procedure_rejected(client):
    result = client.submit(
        _draft(procedures=[ProcedureInput(code="72148", units=1),
                           ProcedureInput(code="72148", units=1)]),
        TOKENS["office-harbor"])
    assert "DUPLICATE_PROCEDURE" in result.issue_codes()


def test_patient_not_linked_to_practice_rejected(client):
    # Avery Brooks (p-005) is Aloha-only; Harbor cannot submit for them.
    result = client.submit(_draft(patient_id="p-005"), TOKENS["office-harbor"])
    assert "PATIENT_NOT_AVAILABLE" in result.issue_codes()


def test_conflict_reviewer_gets_404_not_the_case(client):
    # Dr. Alex Chen (reviewer-2) treats Casey Nguyen (p-003).
    result = client.submit(_draft(patient_id="p-003"), TOKENS["office-prairie"])
    assert result.ok
    with pytest.raises(ApiError) as exc:
        client.get_request(result.request_id, TOKENS["reviewer-2"])
    assert exc.value.status == 404
    assert client.get_queue(TOKENS["reviewer-2"]) == [] or all(
        q.patient_id != "p-003" for q in client.get_queue(TOKENS["reviewer-2"]))


def test_member_view_has_no_note_reason_or_actor_fields(client):
    view = client.get_member_view("req-seed-decided", TOKENS["member-jordan"])
    assert isinstance(view, MemberRequestView)
    assert "clinical_note" not in view.__dict__
    assert "denial_reason" not in str(view.__dict__.keys())
    assert "decided_by_user_id" not in view.__dict__
    assert "claimed_by_user_id" not in view.__dict__
    # The decided seed request has one approved and one denied procedure.
    assert {p.status for p in view.procedures} == {"approved", "denied"}
    assert view.outcome == "partially_approved"


def test_member_cannot_see_another_members_request(client):
    with pytest.raises(ApiError) as exc:
        client.get_member_view("req-seed-decided", TOKENS["member-casey"])
    assert exc.value.status == 404


def test_decisions_are_final(client):
    result = client.submit(_draft(), TOKENS["office-harbor"])
    rid = result.request_id
    client.claim(rid, TOKENS["reviewer-1"])
    view = client.get_request(rid, TOKENS["reviewer-1"])
    proc_id = view.procedures[0].id
    client.decide(rid, TOKENS["reviewer-1"],
                  [ProcedureDecision(procedure_id=proc_id, decision="approved")])
    with pytest.raises(ApiError) as exc:
        client.decide(rid, TOKENS["reviewer-1"],
                      [ProcedureDecision(procedure_id=proc_id, decision="approved")])
    assert exc.value.status == 409 and exc.value.code == "ALREADY_DECIDED"


def test_claim_is_atomic_second_claimer_gets_409(client):
    result = client.submit(_draft(), TOKENS["office-harbor"])
    client.claim(result.request_id, TOKENS["reviewer-1"])
    with pytest.raises(ApiError) as exc:
        client.claim(result.request_id, TOKENS["reviewer-3"])
    assert exc.value.status == 409


def test_audit_trail_records_submit_claim_decide(client):
    result = client.submit(_draft(), TOKENS["office-harbor"])
    rid = result.request_id
    client.claim(rid, TOKENS["reviewer-1"])
    view = client.get_request(rid, TOKENS["reviewer-1"])
    client.decide(rid, TOKENS["reviewer-1"],
                  [ProcedureDecision(procedure_id=view.procedures[0].id,
                                     decision="approved")])
    actions = [e.action for e in client.get_audit(rid, TOKENS["admin"])]
    assert actions == ["submitted", "claimed", "decided"]


def test_failed_submissions_are_recorded_for_support(client):
    client.submit(_draft(procedures=[ProcedureInput(code="97110", units=42)]),
                  TOKENS["office-harbor"])
    attempts = client.list_attempts(TOKENS["admin"], patient_id="p-001")
    assert attempts and attempts[-1]["outcome"] == "rejected"
    assert attempts[-1]["errors"][0]["code"] == "UNITS_TOO_HIGH"
