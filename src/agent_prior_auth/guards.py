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

    Two layers: a verbatim substring match, plus a near-verbatim
    5-word-shingle match, so lightly rewording the note ("the patient
    has low back pain, failed 6 weeks of physical therapy" sharing a
    5-word run with the note) still trips the guard. LIMIT: a genuine
    paraphrase that shares no 5-word run with the forbidden text
    passes this guard — it is a verbatim/near-verbatim check, not a
    semantic one. The first layer of defence remains the role-scoped
    member view, which never hands the explainer the note at all.
    """
    lowered = text.lower()
    for secret in forbidden:
        secret = (secret or "").strip()
        if not secret:
            continue
        if secret.lower() in lowered:
            return SAFE_MEMBER_FALLBACK
        if _shares_shingle(secret, text):
            return SAFE_MEMBER_FALLBACK
    return text


_WORD_RE = re.compile(r"[a-z0-9]+")
_SHINGLE_N = 5


def _shingles(text: str) -> set[str]:
    words = _WORD_RE.findall(text.lower())
    return {" ".join(words[i:i + _SHINGLE_N])
            for i in range(len(words) - _SHINGLE_N + 1)}


def _shares_shingle(secret: str, text: str) -> bool:
    """True when a 5-word run from the secret appears in the text."""
    if len(_WORD_RE.findall(secret)) < _SHINGLE_N:
        return False
    return bool(_shingles(secret) & _shingles(text))


def contains_agent_decision_claim(text: str) -> bool:
    """True when the text claims an agent approved or denied something."""
    return any(p.search(text) for p in _AGENT_DECISION_PATTERNS)
