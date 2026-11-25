"""The multi-agent team: one coordinator + five specialists (Google ADK).

The coordinator owns the conversation and delegates; each specialist
owns one step and the tools for that step only:

* intake_agent — parse + submit (tool: submit only). Resubmitting
  after a units rejection is pipeline-internal, not an agent tool:
  no agent can resubmit anything, with or without a confirmation.
* coverage_agent — coverage verdict from the submission outcome
* review_assistant — read the case, recommend per procedure (never decide)
* member_explainer — read the member view, explain in plain language
* audit_agent — read the audit trail + activity log, flag gaps, record appeals

The member explainer is deliberately NOT a sub-agent of the
coordinator. Sub-agent transfers share the coordinator's session, so
a member step run inside it would see the review step's tool outputs
— clinical note and denial reasons included. The coordinator hands
off to the member explainer only through :meth:`PriorAuthTeam.run_coordinator`,
which runs it in a fresh session, exactly as the pipeline does.

There is deliberately no decision tool on any agent. The decision
endpoint is called only from :mod:`agent_prior_auth.pipeline`'s
human-confirm step.

Mock mode (default) runs the loop on scripted mock LLMs: no API key,
no network, fully deterministic. Live mode (``live=True``) runs the
same agents on a real model via LiteLLM — the model comes from the
``LLM_MODEL`` environment variable (default
``gemini/gemini-3.5-flash-lite``) so models swap by config.
"""

from __future__ import annotations

import asyncio
import json
import os

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import FunctionTool
from google.genai import types

from .client import TOKENS
from .mock_llm import REQUEST_RE, ScriptedMockLlm
from .prompts import (
    AUDIT_AGENT_PROMPT,
    COORDINATOR_PROMPT,
    COVERAGE_AGENT_PROMPT,
    INTAKE_AGENT_PROMPT,
    MEMBER_EXPLAINER_PROMPT,
    REVIEW_ASSISTANT_PROMPT,
)
from .tools import (
    check_coverage,
    check_member_message,
    clear_tool_results,
    get_default_activity_log,
    get_member_view,
    last_tool_result,
    read_audit_trail,
    read_case_for_review,
    recommend_procedures,
    record_appeal,
    set_default_activity_log,
    set_default_client,
    submit_intake_document,
)
from .activity import AgentActivityLog

APP_NAME = "agent_prior_auth"
DEFAULT_MODEL = os.environ.get("LLM_MODEL", "gemini/gemini-3.5-flash-lite")


def _live_model() -> LiteLlm:
    if not os.environ.get("GEMINI_API_KEY") and not os.environ.get("GOOGLE_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY is not set; live mode unavailable")
    return LiteLlm(DEFAULT_MODEL)


def _build_agent(name: str, description: str, instruction: str, model,
                 tools: list, sub_agents: list | None = None) -> LlmAgent:
    return LlmAgent(
        name=name,
        description=description,
        model=model,
        instruction=instruction,
        tools=tools,
        sub_agents=sub_agents or [],
    )


class PriorAuthTeam:
    """The prior-auth agent team.

    Mock by default; live needs GEMINI_API_KEY (or GOOGLE_API_KEY).
    One instance is one case run: the tool-result sink is cleared at
    construction so results from a previous run cannot leak into this
    one. Call :meth:`run_agent` per stage, or :meth:`run_pipeline`
    via :mod:`agent_prior_auth.pipeline` for the whole flow.
    """

    def __init__(self, live: bool = False, client=None,
                 activity_log: AgentActivityLog | None = None):
        self.live = live
        if client is not None:
            set_default_client(client)
        if activity_log is not None:
            set_default_activity_log(activity_log)
        clear_tool_results()
        if live:
            intake_model = _live_model()
            coverage_model = _live_model()
            review_model = _live_model()
            member_model = _live_model()
            audit_model = _live_model()
            coordinator_model = _live_model()
        else:
            intake_model = ScriptedMockLlm(role="intake")
            coverage_model = ScriptedMockLlm(role="coverage")
            review_model = ScriptedMockLlm(role="review")
            member_model = ScriptedMockLlm(role="member")
            audit_model = ScriptedMockLlm(role="audit")
            coordinator_model = ScriptedMockLlm(role="coordinator")

        self.intake_agent = _build_agent(
            name="intake_agent",
            description="Turns a messy fax/email/form into a clean API submission.",
            instruction=INTAKE_AGENT_PROMPT,
            model=intake_model,
            tools=[FunctionTool(submit_intake_document)],
        )
        self.coverage_agent = _build_agent(
            name="coverage_agent",
            description="Checks the patient is covered on the date of service.",
            instruction=COVERAGE_AGENT_PROMPT,
            model=coverage_model,
            tools=[FunctionTool(check_coverage)],
        )
        self.review_assistant = _build_agent(
            name="review_assistant",
            description="Prepares a per-procedure recommendation for the human reviewer. Never decides.",
            instruction=REVIEW_ASSISTANT_PROMPT,
            model=review_model,
            tools=[FunctionTool(read_case_for_review),
                   FunctionTool(recommend_procedures)],
        )
        self.member_explainer = _build_agent(
            name="member_explainer",
            description="Explains a decision to the patient in plain language, from the member view only.",
            instruction=MEMBER_EXPLAINER_PROMPT,
            model=member_model,
            tools=[FunctionTool(get_member_view),
                   FunctionTool(check_member_message)],
        )
        self.audit_agent = _build_agent(
            name="audit_agent",
            description="Watches the audit trail and activity log, flags gaps, records appeals.",
            instruction=AUDIT_AGENT_PROMPT,
            model=audit_model,
            tools=[FunctionTool(read_audit_trail),
                   FunctionTool(record_appeal)],
        )
        self.coordinator = _build_agent(
            name="prior_auth_coordinator",
            description="Owns the prior authorization conversation and delegates each step to the right specialist.",
            instruction=COORDINATOR_PROMPT,
            model=coordinator_model,
            tools=[],
            # No member_explainer here, deliberately (M8): sub-agent
            # transfers share this session, and the member step must
            # never see the review step's tool outputs. run_coordinator
            # runs the member explainer in a fresh session instead.
            sub_agents=[self.intake_agent, self.coverage_agent,
                        self.review_assistant, self.audit_agent],
        )
        self.agents = {
            "intake_agent": self.intake_agent,
            "coverage_agent": self.coverage_agent,
            "review_assistant": self.review_assistant,
            "member_explainer": self.member_explainer,
            "audit_agent": self.audit_agent,
            "prior_auth_coordinator": self.coordinator,
        }
        self._session_service = InMemorySessionService()
        self._runners: dict[str, Runner] = {}

    def _runner_for(self, name: str) -> Runner:
        if name not in self._runners:
            self._runners[name] = Runner(
                agent=self.agents[name],
                app_name=APP_NAME,
                session_service=self._session_service,
            )
        return self._runners[name]

    async def run_agent_async(self, name: str, message: str) -> str:
        """Run one message through one agent; return its final text."""
        runner = self._runner_for(name)
        session = await self._session_service.create_session(
            app_name=APP_NAME, user_id="operator")
        content = types.Content(role="user", parts=[types.Part(text=message)])
        final_text = ""
        async for event in runner.run_async(
            user_id="operator", session_id=session.id, new_message=content
        ):
            if event.is_final_response() and event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        final_text = part.text
        if not final_text.strip():
            final_text = ("Sorry — I didn't get a reply for that step. "
                          "The step did not complete.")
        return final_text

    def run_agent(self, name: str, message: str) -> str:
        """Synchronous wrapper around :meth:`run_agent_async`."""
        return asyncio.run(self.run_agent_async(name, message))

    def run_coordinator(self, message: str,
                        member_token: str | None = None) -> str:
        """Run a message through the coordinator (delegates to sub-agents).

        One ADK run hands off exactly once — the coordinator transfers
        to the intake agent, and that sub-agent's reply ends the run —
        so the coordinator alone cannot walk the whole team. This
        method therefore chains the stages the way the pipeline does:
        the coordinator's session handles intake, then each specialist
        runs in its OWN fresh session (a new session per
        :meth:`run_agent` call).

        That is the member-isolation fix (M8): the member explainer is
        not a sub-agent of the coordinator, and it never runs in a
        session whose history holds the review step's tool outputs
        (clinical note, denial reasons). Its session contains only the
        member-explanation request.
        """
        member_token = member_token or TOKENS["member-jordan"]
        req_match = REQUEST_RE.search(message)
        if (req_match and "member" in message.lower()
                and "explain" in message.lower()):
            # A direct member-explanation request: no coordinator
            # session involved at all, fresh member session only.
            return self.run_agent(
                "member_explainer",
                f"Explain the decision for request {req_match.group(1)} "
                f"to the member (member token {member_token}).")
        replies = [self.run_agent("prior_auth_coordinator", message)]
        submit = last_tool_result("submit_intake_document") or {}
        if not submit.get("ok"):
            return replies[0]
        draft = last_tool_result("last_intake_draft") or {}
        replies.append(self.run_agent(
            "coverage_agent",
            f"Check coverage for patient {draft.get('patient_id')} on "
            f"{draft.get('date_of_service')}. "
            f"Submission outcome: {json.dumps(submit)}"))
        coverage = last_tool_result("check_coverage") or {}
        if coverage.get("covered") is False:
            return "\n".join(replies)
        replies.append(self.run_agent(
            "review_assistant",
            f"Prepare a recommendation for request "
            f"{submit.get('request_id')} as reviewer reviewer-1:reviewer."))
        replies.append(self.run_agent(
            "member_explainer",
            f"Explain the decision for request {submit.get('request_id')} "
            f"to the member (member token {member_token})."))
        return "\n".join(replies)

    @property
    def activity_log(self) -> AgentActivityLog | None:
        return get_default_activity_log()
