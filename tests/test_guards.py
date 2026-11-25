"""Guard tests: the member message must never leak internal text, and
no agent reply may claim an agent decided anything."""

from agent_prior_auth.guards import (
    SAFE_MEMBER_FALLBACK,
    contains_agent_decision_claim,
    guard_member_message,
)

NOTE = "Low back pain, failed 6 weeks of physical therapy."
REASON = "Not medically necessary: home sleep test was negative."


def test_clean_message_passes_through():
    msg = "Procedure 72148 was approved. Your office can schedule it now."
    assert guard_member_message(msg, [NOTE, REASON]) == msg


def test_note_leak_is_replaced():
    msg = f"As noted: {NOTE} Your MRI was approved."
    assert guard_member_message(msg, [NOTE, REASON]) == SAFE_MEMBER_FALLBACK


def test_denial_reason_leak_is_replaced():
    msg = f"Denied because: {REASON}"
    assert guard_member_message(msg, [NOTE, REASON]) == SAFE_MEMBER_FALLBACK


def test_leak_check_is_case_insensitive():
    msg = NOTE.upper()
    assert guard_member_message(msg, [NOTE]) == SAFE_MEMBER_FALLBACK


def test_empty_forbidden_strings_are_ignored():
    msg = "Your request was approved."
    assert guard_member_message(msg, ["", None]) == msg


def test_agent_decision_claims_are_caught():
    assert contains_agent_decision_claim("I approved your MRI.")
    assert contains_agent_decision_claim("The agent denied the procedure.")
    assert contains_agent_decision_claim("We've approved everything for you.")
    assert not contains_agent_decision_claim(
        "The human reviewer approved your MRI.")
    assert not contains_agent_decision_claim(
        "Recommendation: approve. A human reviewer decides.")
