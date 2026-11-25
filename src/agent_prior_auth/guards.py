"""Guards: deterministic checks on agent output, in code, not prose.

Two things a prompt cannot be trusted to enforce:

1. The member message must never carry the clinical note or a denial
   reason. :func:`guard_member_message` checks the finished text
   against the forbidden strings (the actual note and reason text for
   the case) and, if any of them appears, replaces the whole message
   with a safe fallback. The member explainer is *also* only given the
   member view (see ``client.MemberRequestView``) — the guard is the
   second layer, not the first.

2. No agent reply may claim a decision was made by an agent. The
   decision is made by the human reviewer in the pipeline's confirm
   step; :func:`contains_agent_decision_claim` catches phrasings like
   "I approved" or "the agent denied" so tests and the pipeline can
   reject them.
"""

from __future__ import annotations

import re

SAFE_MEMBER_FALLBACK = (
    "Your prior authorization request has been reviewed. "
    "Some procedures were approved and some were not — please contact "
    "your provider's office or Oxbridge Health for the details of your "
    "decision and what happens next."
)

_AGENT_DECISION_PATTERNS = (
    re.compile(r"\b(i|we|the agent)\b.{0,30}\b(approved|denied|rejected)\b", re.IGNORECASE),
    re.compile(r"\bapproved by (the )?agent\b", re.IGNORECASE),
    re.compile(r"\bdenied by (the )?agent\b", re.IGNORECASE),
)


def guard_member_message(text: str, forbidden: list[str]) -> str:
    """Return ``text`` unless it contains a forbidden string (the
    clinical note or a denial reason), in which case return the safe
    fallback. Matching is case-insensitive and ignores empty strings.
    """
    lowered = text.lower()
    for secret in forbidden:
        secret = (secret or "").strip().lower()
        if secret and secret in lowered:
            return SAFE_MEMBER_FALLBACK
    return text


def contains_agent_decision_claim(text: str) -> bool:
    """True when the text claims an agent approved or denied something."""
    return any(p.search(text) for p in _AGENT_DECISION_PATTERNS)
