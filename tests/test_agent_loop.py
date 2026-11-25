"""Agent-loop tests: each specialist runs through the real ADK Runner
on the scripted mock LLM, calls its tools, and returns a final text."""

from agent_prior_auth.client import MemberRequestView, TOKENS
from agent_prior_auth.tools import last_tool_result
from tests.conftest import FAX_42_UNITS, FAX_CLEAN


def test_intake_agent_submits_clean_fax(team):
    reply = team.run_agent("intake_agent", FAX_CLEAN)
    result = last_tool_result("submit_intake_document")
    assert result and result["ok"] is True
    assert result["request_id"] in reply
    assert "Submitted" in reply


def test_intake_agent_reports_api_fix_on_rejection(team):
    reply = team.run_agent("intake_agent", FAX_42_UNITS)
    result = last_tool_result("submit_intake_document")
    assert result and result["ok"] is False
    assert "UNITS_TOO_HIGH" in reply
    assert "units_confirmed" in reply


def test_intake_agent_confirms_units_only_after_office_says_so(team):
    # The intake agent has no resubmit tool at all: a confirmation
    # message to the agent cannot resubmit anything. Resubmission is
    # pipeline-internal and re-verifies the recorded rejection.
    team.run_agent("intake_agent", FAX_42_UNITS)
    tool_names = [t.name for t in team.intake_agent.tools]
    assert "confirm_units_and_resubmit" not in tool_names
    reply = team.run_agent(
        "intake_agent", "Yes, the units are correct — please go ahead.")
    assert last_tool_result("confirm_units_and_resubmit") is None
    assert "pipeline" in reply.lower()  # the agent points at the pipeline step
    from agent_prior_auth.tools import confirm_units_and_resubmit
    result = confirm_units_and_resubmit()
    assert result and result["ok"] is True
    assert result["request_id"]


def test_coverage_agent_verdicts_from_submission_outcome(team):
    team.run_agent("intake_agent", FAX_CLEAN)
    submit = last_tool_result("submit_intake_document")
    import json
    reply = team.run_agent(
        "coverage_agent",
        "Check coverage for patient p-001 on 2026-12-15. "
        f"Submission outcome: {json.dumps(submit)}")
    assert "covered" in reply.lower()
    assert last_tool_result("check_coverage")["covered"] is True


def test_review_assistant_recommends_but_never_decides(team):
    team.run_agent("intake_agent", FAX_CLEAN)
    rid = last_tool_result("submit_intake_document")["request_id"]
    reply = team.run_agent(
        "review_assistant",
        f"Prepare a recommendation for request {rid} as reviewer reviewer-1:reviewer.")
    rec = last_tool_result("recommend_procedures")
    assert rec["recommendations"][0]["recommendation"] == "approve"
    assert "recommendation only" in reply.lower()
    # The review assistant has no decide tool at all.
    tool_names = [t.name for t in team.review_assistant.tools]
    assert "decide" not in " ".join(tool_names).lower()
    assert not any("decide" in name for name in tool_names)


def test_no_agent_has_a_decide_tool(team):
    for name, agent in team.agents.items():
        tool_names = [t.name for t in agent.tools]
        assert "decide" not in tool_names, f"{name} exposes a decide tool: {tool_names}"


def test_member_explainer_never_sees_note_or_reason(team):
    reply = team.run_agent(
        "member_explainer",
        "Explain the decision for request req-seed-decided to the member "
        "(member token member-jordan:member).")
    view = last_tool_result("get_member_view")
    assert view["ok"] is True
    assert "clinical_note" not in view
    assert "denial_reason" not in str(view)
    assert "Sleep study requested" not in reply
    assert "home sleep test was negative" not in reply.lower()
    assert "approved" in reply.lower() and "denied" in reply.lower()


def test_member_explainer_input_type_has_no_note_or_reason_fields():
    assert "clinical_note" not in MemberRequestView.__dataclass_fields__
    assert "denial_reason" not in MemberRequestView.__dataclass_fields__
    assert "decided_by_user_id" not in MemberRequestView.__dataclass_fields__


def test_audit_agent_reports_clean_trail(team):
    reply = team.run_agent(
        "audit_agent", "Check the audit trail for request req-seed-decided.")
    trail = last_tool_result("read_audit_trail")
    assert trail["clean"] is True
    assert "clean" in reply.lower()


def test_coordinator_delegates_to_intake(team):
    reply = team.run_coordinator(FAX_CLEAN)
    result = last_tool_result("submit_intake_document")
    assert result and result["ok"] is True
    assert result["request_id"] in reply or "Submitted" in reply
