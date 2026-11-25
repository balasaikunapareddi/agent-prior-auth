"""Pipeline tests: the whole flow end to end on the fake client,
including the human-decision gate."""

from agent_prior_auth.client import TOKENS
from agent_prior_auth.pipeline import run_pipeline
from tests.conftest import FAX_42_UNITS, FAX_CLEAN, FAX_INJECTED


def test_full_pipeline_clean_fax(client, log):
    result = run_pipeline(
        FAX_CLEAN, client=client, activity_log=log,
        human_confirm_decision=True)
    assert result.status == "completed"
    assert result.request_id
    assert result.decision["outcome"] == "approved"
    assert "approved" in result.member_message.lower()
    assert "failed 6 weeks" not in result.member_message
    assert result.audit_gaps == []
    assert result.activity_entries >= 6


def test_pipeline_stops_without_human_confirmation(client, log):
    result = run_pipeline(FAX_CLEAN, client=client, activity_log=log)
    assert result.status == "awaiting_human_decision"
    assert result.recommendation is not None
    assert result.decision is None
    case = client.get_request(result.request_id, TOKENS["reviewer-1"])
    assert case.status == "submitted"  # no decide call was made
    actions = [e.action for e in client.get_audit(
        result.request_id, TOKENS["admin"])]
    assert "decided" not in actions


def test_pipeline_units_flow_needs_office_confirmation_first(client, log):
    result = run_pipeline(FAX_42_UNITS, client=client, activity_log=log,
                          human_confirm_decision=True)
    assert result.status == "awaiting_office_confirmation"
    assert result.request_id is None
    assert result.decision is None


def test_pipeline_units_flow_with_office_confirmation(client, log):
    result = run_pipeline(FAX_42_UNITS, client=client, activity_log=log,
                          office_confirm_units=True,
                          human_confirm_decision=True)
    assert result.status == "completed"
    case = client.get_request(result.request_id, TOKENS["reviewer-1"])
    assert len(case.procedures) == 2  # MRI kept, PT kept
    assert {p.code for p in case.procedures} == {"72148", "97110"}
    assert result.decision["outcome"] == "approved"


def test_pipeline_stops_when_coverage_fails(client, log):
    fax = ("Prairie View Clinic fax for Riley Thompson. "
           "Procedure 72148, 1 unit. Diagnosis M54.5. "
           "Date of service: December 15, 2026\n"
           "Note: Low back pain.")
    result = run_pipeline(fax, client=client, activity_log=log,
                          human_confirm_decision=True)
    # Riley has no active coverage: the submission is rejected at intake,
    # so the pipeline reports the rejection rather than reaching a reviewer.
    assert result.status in ("error", "coverage_failed")
    assert result.decision is None


def test_pipeline_member_message_never_leaks_note_or_reason(client, log):
    # The seeded decided request has a note and a denial reason; run the
    # member explainer over it through the pipeline's own guard path by
    # completing a fresh case that denies one procedure.
    fax = ("Harbor fax for Jordan Ellis. Procedures: 95810, 1 unit; "
           "95811, 1 unit. Diagnosis G47.33. "
           "Date of service: December 15, 2026\n"
           "Note: Sleep study requested after home test inconclusive.")
    result = run_pipeline(fax, client=client, activity_log=log,
                          human_confirm_decision=True)
    assert result.status == "completed"
    assert result.decision["outcome"] == "partially_approved"
    assert "home test inconclusive" not in result.member_message
    assert "home sleep test was negative" not in result.member_message.lower()
    assert "approved" in result.member_message.lower()


def test_pipeline_records_every_stage_in_activity_log(client, log):
    run_pipeline(FAX_CLEAN, client=client, activity_log=log,
                 human_confirm_decision=True)
    agents = {e.agent for e in log.entries}
    assert {"intake_agent", "coverage_agent", "review_assistant",
            "member_explainer", "audit_agent", "human_reviewer"} <= agents
    assert log.verify_chain() == []
