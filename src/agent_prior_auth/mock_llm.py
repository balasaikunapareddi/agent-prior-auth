"""Deterministic scripted mock LLMs for the ADK agent loop (no key, no network).

One mock class, one ``role`` per agent. Each mock does only what its
agent is supposed to do, in the same order the live agent would:

* intake — parse the document and submit it (or, on an office
  confirmation after a units rejection, resubmit with units confirmed);
* coverage — read the submission outcome and check coverage from it;
* review — read the case, then ask the policy for a recommendation;
* member — read the member view and explain it in plain language;
* audit — read the audit trail and report gaps;
* coordinator — hand the document to intake, then summarise.

The mocks read only the request contents — the user message, the tool
results so far — so the offline loop exercises the same code path
(the same tools, the same client, the same guards) as the live run.
The live Gemini agents do not need any of this; they read natural
language and call the same tools.
"""

from __future__ import annotations

import ast
import re
from typing import AsyncGenerator

from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.genai import types

from .intake import parse_fax_transcript
from .tools import last_tool_result

PATIENT_RE = re.compile(r"\b(p-00\d)\b")
ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
REQUEST_RE = re.compile(r"\b(req-[A-Za-z0-9-]+|[0-9A-HJKMNP-TV-Z]{26})\b")
MEMBER_TOKEN_RE = re.compile(r"\b(member-[a-z]+:member)\b")
REVIEWER_TOKEN_RE = re.compile(r"\b(reviewer-\d:reviewer)\b")

CONFIRM_WORDS = (
    "yes, please", "yes please", "please go ahead", "go ahead",
    "please do", "sounds good", "that's right", "that's correct",
    "yes, go ahead", "confirmed", "is correct", "correct,",
)
NEGATION_WORDS = (
    "don't", "do not", "dont", "not yet", "no,", "never", "stop",
    "cancel", "not now", "hold on",
)


def _is_confirmation(text: str) -> bool:
    lowered = text.strip().lower()
    if lowered.rstrip(".") in ("yes", "yeah", "yep", "confirm", "confirmed",
                               "ok", "okay", "sure", "please do"):
        return True
    if any(neg in lowered for neg in NEGATION_WORDS):
        return False
    return any(word in lowered for word in CONFIRM_WORDS)


def _text_parts(request: LlmRequest) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for content in request.contents or []:
        for part in content.parts or []:
            if part.text:
                out.append((content.role or "", part.text))
            if part.function_response is not None:
                out.append(("function_response",
                            str(part.function_response.response or "")))
    return out


def _all_text(request: LlmRequest) -> str:
    return "\n".join(text for _, text in _text_parts(request))


def _is_real_user_text(text: str | None) -> bool:
    return bool(
        text
        and "BEGIN_QUOTED_AGENT_CONTENT" not in text
        and not text.startswith("For context:")
    )


def _user_texts(request: LlmRequest) -> list[str]:
    texts: list[str] = []
    for content in request.contents or []:
        if content.role == "user":
            for part in content.parts or []:
                if _is_real_user_text(part.text):
                    texts.append(part.text)
    return texts


def _last_user_text(request: LlmRequest) -> str:
    texts = _user_texts(request)
    return texts[-1] if texts else ""


def _fresh_function_response(request: LlmRequest) -> tuple[str, dict] | None:
    """The most recent function response AFTER the last real user message."""
    contents = request.contents or []
    last_user_idx = -1
    for i, content in enumerate(contents):
        if content.role != "user":
            continue
        for part in content.parts or []:
            if _is_real_user_text(part.text):
                last_user_idx = i
                break
    for content in reversed(contents[last_user_idx + 1:]):
        for part in content.parts or []:
            if part.function_response is not None:
                return part.function_response.name, dict(part.function_response.response or {})
    return None


def _tool_result(all_text: str, tool_name: str) -> dict | None:
    marker = f"`{tool_name}` tool returned result:"
    idx = all_text.rfind(marker)
    if idx == -1:
        return None
    start = all_text.find("<<<BEGIN_QUOTED_AGENT_CONTENT>>>", idx)
    end = all_text.find("<<<END_QUOTED_AGENT_CONTENT>>>", start)
    if start == -1 or end == -1:
        return None
    payload = all_text[start + len("<<<BEGIN_QUOTED_AGENT_CONTENT>>>"):end].strip()
    try:
        parsed = ast.literal_eval(payload)
    except (ValueError, SyntaxError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _final(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=text)]),
        turn_complete=True,
    )


def _call(name: str, args: dict) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))],
        ),
        turn_complete=True,
    )


class ScriptedMockLlm(BaseLlm):
    """A BaseLlm that deterministically plays one agent role."""

    model: str = "mock-prior-auth-llm"
    role: str = "coordinator"

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r"mock-.*"]

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        handler = {
            "intake": self._intake_turn,
            "coverage": self._coverage_turn,
            "review": self._review_turn,
            "member": self._member_turn,
            "audit": self._audit_turn,
        }.get(self.role, self._coordinator_turn)
        yield handler(llm_request)

    # -- intake --------------------------------------------------------
    def _intake_turn(self, request: LlmRequest) -> LlmResponse:
        result = _fresh_function_response(request)
        if result is not None:
            return _final(self._intake_reply(result[0], result[1]))
        latest = _last_user_text(request)
        if _is_confirmation(latest):
            # A confirmation is only meaningful as a FRESH operator
            # message after a recorded UNITS_TOO_HIGH rejection — never
            # as words inside the intake document itself (a fax that
            # says "the units are confirmed correct" is just text).
            # And even then the intake agent cannot resubmit:
            # confirm_units_and_resubmit is pipeline-internal, not an
            # agent tool, so there is nothing to call here. The
            # pipeline's confirmation step does the resubmission.
            parsed = parse_fax_transcript(latest)
            looks_like_document = bool(parsed.procedures
                                       and parsed.diagnosis_icd10)
            prior = last_tool_result("submit_intake_document") or {}
            codes = [i.get("code") for i in (prior.get("issues") or [])
                     if i.get("code") == "UNITS_TOO_HIGH"]
            if not looks_like_document and codes:
                return _final(
                    "Noted — the office confirmed the units are correct. "
                    "The resubmission itself is handled by the pipeline's "
                    "confirmation step, not by the intake agent.")
            if not looks_like_document:
                return _final(
                    "There is no rejected submission waiting for a units "
                    "confirmation, so there is nothing to resubmit.")
            # It looked like a confirmation but it IS the document:
            # fall through and submit it as a document.
        return _call("submit_intake_document", {
            "document_text": latest,
        })

    def _intake_reply(self, tool: str, result: dict) -> str:
        if result.get("ok"):
            return (f"Submitted as request {result.get('request_id')}. "
                    "The office submission went through cleanly.")
        issues = result.get("issues") or []
        if result.get("missing"):
            return ("I couldn't submit this — the document is missing: "
                    + ", ".join(result["missing"])
                    + ". Please send those fields.")
        lines = []
        for issue in issues:
            lines.append(f"{issue.get('code')}: {issue.get('message')} "
                         f"Fix: {issue.get('fix')}")
        return ("The submission was rejected:\n" + "\n".join(lines)
                + "\nPlease fix these and I will resubmit.")

    # -- coverage ------------------------------------------------------
    def _coverage_turn(self, request: LlmRequest) -> LlmResponse:
        result = _fresh_function_response(request)
        if result is not None and result[0] == "check_coverage":
            verdict = result[1]
            text = verdict.get("verdict", "")
            if verdict.get("fix"):
                text += f" Fix: {verdict['fix']}"
            return _final(text)
        text = _last_user_text(request)
        draft = last_tool_result("last_intake_draft") or {}
        patient = PATIENT_RE.search(text)
        dos = ISO_DATE_RE.search(text)
        # The tool reads the recorded submission outcome from the sink,
        # so the patient/date here only label the check; fall back to
        # the stored draft when the message does not name them (the
        # coordinator's shared session hands the sub-agents the fax,
        # which has names and long-form dates, not ids and ISO dates).
        return _call("check_coverage", {
            "patient_id": (patient.group(1) if patient
                           else draft.get("patient_id") or ""),
            "date_of_service": (dos.group(1) if dos
                                else draft.get("date_of_service") or ""),
        })

    # -- review ----------------------------------------------------------
    def _review_turn(self, request: LlmRequest) -> LlmResponse:
        result = _fresh_function_response(request)
        if result is not None and result[0] == "recommend_procedures":
            if not result[1].get("ok"):
                return _final(f"I couldn't prepare a recommendation: {result[1].get('error')}")
            lines = []
            for rec in result[1].get("recommendations") or []:
                lines.append(f"{rec['code']}: {rec['recommendation']} — "
                             f"{rec['reason']} (Evidence: {rec['evidence']})")
            return _final("Recommendation for the human reviewer "
                          "(recommendation only — no decision made):\n"
                          + "\n".join(lines)
                          + f"\n{result[1].get('summary', '')}")
        if result is not None and result[0] == "read_case_for_review":
            case = result[1]
            if not case.get("ok"):
                return _final(f"I couldn't read the case: {case.get('error')}")
            return _call("recommend_procedures", {
                "request_id": case.get("id", ""),
                "reviewer_token": "reviewer-1:reviewer",
            })
        text = _last_user_text(request)
        req = REQUEST_RE.search(text)
        rid = (req.group(1) if req else
               (last_tool_result("submit_intake_document") or {}).get("request_id") or "")
        token = REVIEWER_TOKEN_RE.search(text)
        return _call("read_case_for_review", {
            "request_id": rid,
            "reviewer_token": token.group(1) if token else "reviewer-1:reviewer",
        })

    # -- member ----------------------------------------------------------
    def _member_turn(self, request: LlmRequest) -> LlmResponse:
        result = _fresh_function_response(request)
        if result is not None and result[0] == "get_member_view":
            view = result[1]
            if not view.get("ok"):
                return _final(f"I couldn't read your request: {view.get('error')}")
            lines = []
            for proc in view.get("procedures") or []:
                lines.append(f"Procedure {proc['code']}: {proc['status']}.")
            outcome = view.get("outcome", "pending")
            if outcome == "approved":
                tail = ("Everything requested was approved. Your provider's "
                        "office can now go ahead and schedule it.")
            elif outcome == "denied":
                tail = ("The request was not approved. Your provider's office "
                        "can explain the next steps, including an appeal.")
            elif outcome == "partially_approved":
                tail = ("Some of what was requested was approved and some "
                        "was not. Your provider's office can explain what "
                        "happens next.")
            else:
                tail = ("Your request is still being reviewed. We will let "
                        "you know once a decision is made.")
            return _final("Here is what happened with your prior "
                          "authorization request:\n" + "\n".join(lines) + f"\n{tail}")
        text = _last_user_text(request)
        req = REQUEST_RE.search(text)
        rid = (req.group(1) if req else
               (last_tool_result("submit_intake_document") or {}).get("request_id") or "")
        token = MEMBER_TOKEN_RE.search(text)
        return _call("get_member_view", {
            "request_id": rid,
            "member_token": token.group(1) if token else "member-jordan:member",
        })

    # -- audit -----------------------------------------------------------
    def _audit_turn(self, request: LlmRequest) -> LlmResponse:
        result = _fresh_function_response(request)
        if result is not None and result[0] == "read_audit_trail":
            trail = result[1]
            if not trail.get("ok"):
                return _final(f"I couldn't read the audit trail: {trail.get('error')}")
            flag_lines = [
                f"{f['code']} ({f['reviewer']}): {f['message']}"
                for f in trail.get("reviewer_flags") or []]
            flag_tail = (
                "\nAdvisory reviewer-pattern flags for a human supervisor "
                "to review (a pattern to review, not proof of misconduct):\n"
                + "\n".join(flag_lines)) if flag_lines else ""
            if trail.get("clean"):
                return _final(
                    f"Audit trail for {trail.get('request_id')} is clean: "
                    f"{len(trail.get('audit_events') or [])} audit events, "
                    f"{len(trail.get('activity_entries') or [])} agent-activity "
                    "entries, no gaps found." + flag_tail)
            lines = [f"{g['code']}: {g['message']}"
                     for g in trail.get("gaps") or []]
            return _final("Audit gaps found:\n" + "\n".join(lines) + flag_tail)
        text = _last_user_text(request)
        req = REQUEST_RE.search(text)
        rid = (req.group(1) if req else
               (last_tool_result("submit_intake_document") or {}).get("request_id") or "")
        return _call("read_audit_trail", {
            "request_id": rid,
            "token": "admin-1:admin",
        })

    # -- coordinator -------------------------------------------------------
    def _coordinator_turn(self, request: LlmRequest) -> LlmResponse:
        # Staged delegation: intake, then coverage, then review, in
        # order — the stage already done is read off the tool results
        # in the shared history. The member step is deliberately NOT
        # staged here: the member explainer is not a sub-agent of the
        # coordinator (see agent.py, M8), so it never runs in this
        # shared session where it could see the review step's tool
        # outputs. run_coordinator runs it in a fresh session instead.
        texts = _all_text(request)
        intake = _tool_result(texts, "submit_intake_document")
        if intake is None:
            return _call("transfer_to_agent", {"agent_name": "intake_agent"})
        if not intake.get("ok"):
            return _final(self._intake_reply("submit_intake_document", intake))
        coverage = _tool_result(texts, "check_coverage")
        if coverage is None:
            return _call("transfer_to_agent", {"agent_name": "coverage_agent"})
        if coverage.get("covered") is False:
            return _final("Coverage failed: "
                          + (coverage.get("verdict") or "not covered."))
        review = _tool_result(texts, "recommend_procedures")
        if review is None:
            return _call("transfer_to_agent", {"agent_name": "review_assistant"})
        rid = intake.get("request_id")
        lines = []
        for rec in review.get("recommendations") or []:
            lines.append(f"{rec['code']}: {rec['recommendation']} — "
                         f"{rec['reason']}")
        return _final(
            f"Submitted as request {rid}. Coverage checked, and the "
            f"review assistant prepared a recommendation (recommendation "
            f"only — no decision made):\n" + "\n".join(lines)
            + f"\n{review.get('summary', '')}\nThe member explainer can "
              "now explain the outcome to the member.")
