"""Command-line entry point: run one fax through the team.

Usage:
    python -m agent_prior_auth.cli --fax examples/messy-fax.txt
    python -m agent_prior_auth.cli --fax fax.txt --api-url http://localhost:8123
    python -m agent_prior_auth.cli --fax fax.txt --auto-confirm --live

--auto-confirm answers both human questions with "yes": the office
confirms units over 30 are genuinely right, and the human reviewer
confirms the recommendation. Without it the pipeline stops at the
first question it cannot answer itself and says so. The demo passes
--auto-confirm; a real run should not.
"""

from __future__ import annotations

import argparse
import sys

from .activity import AgentActivityLog
from .client import HttpPriorAuthClient, TOKENS
from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fax", required=True,
                        help="Path to the fax/email text file.")
    parser.add_argument("--api-url", default="http://localhost:8123",
                        help="Base URL of the running prior-auth-api.")
    parser.add_argument("--live", action="store_true",
                        help="Use a real model via LiteLLM instead of the mocks.")
    parser.add_argument("--auto-confirm", action="store_true",
                        help="Answer both human questions with yes "
                             "(office units confirmation + reviewer decision).")
    parser.add_argument("--reviewer", default=TOKENS["reviewer-1"],
                        help="Reviewer token, e.g. reviewer-1:reviewer.")
    parser.add_argument("--member", default=TOKENS["member-jordan"],
                        help="Member token, e.g. member-jordan:member.")
    args = parser.parse_args(argv)

    fax_text = open(args.fax, encoding="utf-8").read()
    client = HttpPriorAuthClient(args.api_url)
    try:
        client.health()
    except Exception as exc:
        print(f"Cannot reach the API at {args.api_url}: {exc}")
        print("Start it first (see README), or point --api-url at a running one.")
        return 2
    log = AgentActivityLog()
    result = run_pipeline(
        fax_text, client=client, activity_log=log, live=args.live,
        office_confirm_units=args.auto_confirm or None,
        human_confirm_decision=args.auto_confirm or None,
        reviewer_token=args.reviewer, member_token=args.member)
    print(f"status: {result.status}")
    print(f"request: {result.request_id}")
    print("\n--- intake ---\n" + result.intake_text)
    print("\n--- coverage ---\n" + result.coverage_text)
    print("\n--- review ---\n" + result.review_text)
    if result.decision:
        print(f"\n--- decision (human-confirmed) ---\n{result.decision}")
    if result.member_message:
        print("\n--- member message ---\n" + result.member_message)
    print("\n--- audit ---\n" + result.audit_text)
    if result.note:
        print(f"\nnote: {result.note}")
    print(f"\nactivity entries: {result.activity_entries}")
    return 0 if result.status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
