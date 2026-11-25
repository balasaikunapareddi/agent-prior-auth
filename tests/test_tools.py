"""Tool tests: coverage verdicts, review recommendations, member view,
audit gaps — through the same tools the agents call."""

import json

from agent_prior_auth.client import TOKENS, ProcedureDecision
from agent_prior_auth.policy import recommend_procedures
from agent_prior_auth.tools import (
    check_coverage,
    get_member_view,
    read_audit_trail,
    read_case_for_review,
    recommend_procedures as recommend_tool,
    record_appeal,
    submit_intake_document,
)
from tests.conftest import FAX_42_UNITS, FAX_CLEAN


def test_coverage_covered_when_submission_succeeds(team, client):
    result = submit_intake_document(FAX_CLEAN)
    assert result["ok"]
    verdict = check_coverage("p-001", "2026-12-15",
                             json.dumps({"ok": True, "request_id": result["request_id"]}))
    assert verdict["covered"] is True
    assert "covered" in verdict["verdict"].lower()


def test_coverage_not_covered_from_api_error(team, client):
    # Riley Thompson has no active coverage at all. The verdict must
    # come from the recorded submission outcome, not from an argument:
    # submit first, then check with a FABRICATED ok outcome and assert
    # the verdict still says not covered.
    result = submit_intake_document(
        "Prairie View Clinic fax for Riley Thompson. "
        "Procedure 72148, 1 unit. Diagnosis M54.5. "
        "Date of service: December 15, 2026\nNote: Low back pain.")
    assert not result["ok"]
    assert "NO_ACTIVE_COVERAGE" in [i["code"] for i in result["issues"]]
    verdict = check_coverage("p-004", "2026-12-15", json.dumps({
        "ok": True, "request_id": "req-fake"}))
    assert verdict["covered"] is False
    assert "coverage dates" in verdict["fix"]


def test_coverage_unknown_when_failure_is_unrelated(team, client):
    submit_intake_document(FAX_42_UNITS)  # rejected: UNITS_TOO_HIGH
    verdict = check_coverage("p-001", "2026-12-15")
    assert verdict["covered"] is None


def test_intake_tool_returns_api_fix_verbatim(team, client):
    result = submit_intake_document(FAX_42_UNITS)
    assert not result["ok"]
    assert "UNITS_TOO_HIGH" in [i["code"] for i in result["issues"]]
    assert "units_confirmed" in result["issues"][0]["fix"]


def test_review_recommends_approve_for_mri_after_failed_care(team, client):
    result = submit_intake_document(FAX_CLEAN)
    rec = recommend_tool(result["request_id"])
    assert rec["ok"]
    assert rec["recommendations"][0]["recommendation"] == "approve"
    assert "failed" in rec["recommendations"][0]["reason"].lower()


def test_review_recommends_deny_for_repeat_sleep_study(team, client):
    # The seeded decided request: 95811 after a negative home test.
    case = client.get_request("req-seed-decided", TOKENS["reviewer-1"])
    recs = recommend_procedures(case)
    by_code = {r.code: r for r in recs.procedures}
    assert by_code["95811"].recommendation == "deny"
    assert "negative" in by_code["95811"].reason.lower()
    assert by_code["95810"].recommendation == "approve"


def test_review_needs_human_when_policy_is_silent(team, client):
    result = submit_intake_document(
        "Harbor fax for Jordan Ellis. Procedure 99213, 1 unit. "
        "Diagnosis M54.5. Date of service: December 15, 2026\n"
        "Note: office visit.")
    rec = recommend_tool(result["request_id"])
    assert rec["recommendations"][0]["recommendation"] == "needs_human_review"


def test_review_tool_conflict_reviewer_gets_error(team, client):
    result = submit_intake_document(
        "Prairie View Clinic fax for Casey Nguyen. Procedure 72148, 1 unit. "
        "Diagnosis M54.5. Date of service: December 15, 2026\n"
        "Note: Low back pain.")
    rec = recommend_tool(result["request_id"],
                         reviewer_token=TOKENS["reviewer-2"])
    assert rec["ok"] is False
    assert "404" in rec["error"]


def test_member_view_tool_cannot_carry_note_or_reason(team, client):
    view = get_member_view("req-seed-decided", TOKENS["member-jordan"])
    assert view["ok"] is True
    assert "clinical_note" not in view
    assert "denial_reason" not in json.dumps(view)
    assert "decided_by_user_id" not in view
    assert view["outcome"] == "partially_approved"


def test_audit_tool_clean_for_seeded_decided_request(team, client, log):
    trail = read_audit_trail("req-seed-decided", TOKENS["admin"])
    assert trail["ok"] is True
    assert trail["clean"] is True
    assert trail["gaps"] == []


def test_audit_tool_flags_decided_without_approver(team, client, log):
    # Hand-build a broken trail: decided status, empty audit, no decider.
    client._requests["req-broken"] = {
        "id": "req-broken", "patient_id": "p-001", "practice_id": "practice-harbor",
        "submitted_by_user_id": "office-harbor", "diagnosis_icd10": "M54.5",
        "date_of_service": "2026-12-15", "clinical_note": "x",
        "status": "decided", "outcome": "approved",
        "claimed_by_user_id": None, "decided_by_user_id": None,
        "procedures": [{"id": "proc-x", "code": "72148", "units": 1,
                        "status": "approved", "denial_reason": None}],
    }
    client._audit["req-broken"] = []
    trail = read_audit_trail("req-broken", TOKENS["admin"])
    assert trail["clean"] is False
    codes = {g["code"] for g in trail["gaps"]}
    assert "DECIDED_WITHOUT_AUDIT_EVENT" in codes
    assert "DECIDED_WITHOUT_APPROVER" in codes


def test_appeal_is_recorded_and_changes_nothing(team, client, log):
    result = record_appeal("req-seed-decided", "I think this should be covered.")
    assert result["ok"] is True
    assert "never overturns" in result["message"]
    case = client.get_request("req-seed-decided", TOKENS["reviewer-1"])
    assert case.status == "decided"
    assert case.outcome == "partially_approved"
    assert any(e.action == "appeal_recorded"
               for e in log.for_request("req-seed-decided"))


def test_read_case_for_review_includes_note_for_reviewer(team, client):
    case = read_case_for_review("req-seed-decided", TOKENS["reviewer-1"])
    assert case["ok"] is True
    assert "Sleep study" in (case["clinical_note"] or "")
