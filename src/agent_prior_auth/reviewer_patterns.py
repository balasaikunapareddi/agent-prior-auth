"""Reviewer-pattern (rubber-stamp) detection for the audit agent.

"Humans decide" can quietly become "humans click" if a reviewer
rubber-stamps every recommendation the review assistant makes. This
module is the audit agent's check on that failure mode. It is pure,
deterministic analysis — no LLM, no prompt logic — over the
agent-activity log, which is where both sides of the pattern live:

* ``recommendation_prepared`` entries (agent ``review_assistant``),
  recorded when the review assistant produces its recommendation,
  carrying the per-procedure recommendations;
* ``decision_recorded`` entries (agent ``human_reviewer``), recorded
  by the pipeline's human-confirm step, carrying who decided
  (``decided_by``) and what they decided per procedure.

(The API audit trail cannot supply this: it has decision timestamps
and actors, but no recommendation timestamp to measure latency
against, and no recommendation to measure agreement against.)

Two patterns are flagged, per reviewer:

* ``FAST_DECISION`` — a decision that lands implausibly fast after
  the recommendation for the same request (default: under 60
  seconds). One flag per (reviewer, request): a re-decision of the
  same request (an appeal outcome, a corrected entry) does not
  re-flag it, though each decision event still counts in the
  agreement statistics below.
* ``HIGH_AGREEMENT_RATE`` — the reviewer's decisions agree with the
  recommendation at or above a threshold rate (default: 95%) over a
  meaningful sample (default: at least 5 paired procedure decisions).
  One flag per reviewer. The sample guard exists so a reviewer who
  agreed twice out of two is not flagged on noise.

Flags are ADVISORY oversight signals for a human supervisor. A flag
is a pattern to review, NOT proof of misconduct: a fast decision can
have innocent explanations (the reviewer read the case before the
recommendation landed, the case was trivial, the timestamps come from
an automated demo), and a high agreement rate can simply mean the
recommendations are usually right. Nothing in this module — and
nothing that consumes it — blocks, changes, or overturns any
decision. There is still no decide capability anywhere in this
codebase; this module only reads the log and reports.

Thresholds follow the repo's config style (module-level constants,
overridable by environment variable, in the style of
``agent.DEFAULT_MODEL`` / ``activity.ACTIVITY_LOG_HMAC_KEY``):

* ``REVIEWER_FAST_DECISION_SECONDS`` (default 60)
* ``REVIEWER_PATTERN_MIN_SAMPLE`` (default 5)
* ``REVIEWER_AGREEMENT_RATE_THRESHOLD`` (default 0.95)

Why these defaults: 60 seconds is below any plausible read-the-case
time for a fresh recommendation, so a sub-minute decision is worth a
supervisor's look, while ordinary minutes-long deliberation never
trips it. A minimum sample of 5 paired decisions keeps the agreement
check from firing on one or two cases. 95% agreement is high enough
that a reviewer who disagrees even occasionally (the healthy sign)
stays under it at small samples — at a sample of 5, one disagreement
is 80%.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# Configurable thresholds (see module docstring for the reasoning).
FAST_DECISION_THRESHOLD_SECONDS = _env_float(
    "REVIEWER_FAST_DECISION_SECONDS", 60.0)
MIN_SAMPLE_SIZE = _env_int("REVIEWER_PATTERN_MIN_SAMPLE", 5)
AGREEMENT_RATE_THRESHOLD = _env_float(
    "REVIEWER_AGREEMENT_RATE_THRESHOLD", 0.95)

ADVISORY_NOTE = (
    "Advisory oversight signal only: this flag is a pattern for a "
    "human supervisor to review, not proof of misconduct, and it "
    "never blocks or changes any decision.")

# Recommendation vocabulary -> decision vocabulary. A recommendation
# of "needs_human_review" makes no claim, so it is never counted for
# or against agreement.
_RECOMMENDATION_TO_DECISION = {"approve": "approved", "deny": "denied"}


@dataclass(frozen=True)
class ReviewerPatternThresholds:
    """The three knobs, with the documented defaults."""

    fast_decision_seconds: float = FAST_DECISION_THRESHOLD_SECONDS
    min_sample_size: int = MIN_SAMPLE_SIZE
    agreement_rate_threshold: float = AGREEMENT_RATE_THRESHOLD


@dataclass
class ReviewerStats:
    """Per-reviewer pattern statistics over paired rec/decision data."""

    reviewer: str
    decision_events: int = 0        # decisions paired with a recommendation
    paired_decisions: int = 0       # procedures with an approve/deny rec
    agreements: int = 0
    fast_decisions: int = 0
    min_latency_seconds: float | None = None

    @property
    def agreement_rate(self) -> float | None:
        if not self.paired_decisions:
            return None
        return self.agreements / self.paired_decisions

    def to_dict(self) -> dict:
        return {
            "reviewer": self.reviewer,
            "decision_events": self.decision_events,
            "paired_decisions": self.paired_decisions,
            "agreements": self.agreements,
            "agreement_rate": self.agreement_rate,
            "fast_decisions": self.fast_decisions,
            "min_latency_seconds": self.min_latency_seconds,
        }


@dataclass
class ReviewerFlag:
    """One advisory reviewer-pattern flag. Never a verdict."""

    code: str  # "FAST_DECISION" | "HIGH_AGREEMENT_RATE"
    reviewer: str
    message: str
    request_id: str | None = None
    request_ids: list[str] = field(default_factory=list)
    latency_seconds: float | None = None
    sample_size: int = 0
    agreement_rate: float | None = None
    severity: str = "medium"
    advisory: str = ADVISORY_NOTE

    def to_dict(self) -> dict:
        return {
            "code": self.code, "reviewer": self.reviewer,
            "message": self.message, "request_id": self.request_id,
            "request_ids": list(self.request_ids),
            "latency_seconds": self.latency_seconds,
            "sample_size": self.sample_size,
            "agreement_rate": self.agreement_rate,
            "severity": self.severity, "advisory": self.advisory,
        }


@dataclass
class ReviewerPatternAnalysis:
    stats: list[ReviewerStats] = field(default_factory=list)
    flags: list[ReviewerFlag] = field(default_factory=list)


def _field(entry, name: str):
    """Read a field from an ActivityEntry object or a plain dict."""
    if isinstance(entry, dict):
        return entry.get(name)
    return getattr(entry, name, None)


def _parse_timestamp(value) -> datetime | None:
    parsed: datetime | None = None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if parsed is None:
        return None
    # The activity log's convention is UTC (activity.record writes
    # timezone-aware UTC timestamps). A naive timestamp — possible via
    # record()'s explicit-timestamp parameter or a hand-built entry —
    # is read as UTC. Without this, mixing one naive timestamp with
    # the log's aware ones makes the latency subtraction raise
    # TypeError and poisons every later audit of the log.
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def analyze_reviewer_patterns(
        entries,
        thresholds: ReviewerPatternThresholds | None = None,
) -> ReviewerPatternAnalysis:
    """Compute per-reviewer stats and advisory flags from log entries.

    ``entries`` is an iterable of activity-log entries (ActivityEntry
    objects or dicts of the same shape). Pure and deterministic: the
    same entries and thresholds always produce the same flags, in
    log order for fast decisions, then agreement flags by reviewer.
    """
    thresholds = thresholds or ReviewerPatternThresholds()
    recommendations: dict[str, tuple[datetime | None, dict[str, str]]] = {}
    stats: dict[str, ReviewerStats] = {}
    # Requests that actually contributed to a reviewer's paired
    # sample (at least one procedure with an approve/deny
    # recommendation and a decision). Only these may appear on an
    # agreement flag: a decision with no recommendation behind it
    # contributed nothing to the sample, and naming it on the flag
    # would overstate the evidence — and would churn the flag's
    # request_id (its dedupe key in audit.record_reviewer_flags)
    # without the sample changing.
    request_ids_by_reviewer: dict[str, list[str]] = {}
    fast_flagged: set[tuple[str, str]] = set()
    flags: list[ReviewerFlag] = []

    for entry in entries:
        action = _field(entry, "action")
        request_id = _field(entry, "request_id")
        details = _field(entry, "details") or {}
        if action == "recommendation_prepared" and request_id:
            recs = {}
            for rec in details.get("recommendations") or []:
                pid = rec.get("procedure_id")
                value = rec.get("recommendation")
                if pid and value:
                    recs[pid] = value
            recommendations[request_id] = (
                _parse_timestamp(_field(entry, "timestamp")), recs)
        elif action == "decision_recorded" and request_id:
            reviewer = (details.get("decided_by")
                        or details.get("reviewer") or "unknown")
            reviewer_stats = stats.setdefault(reviewer, ReviewerStats(reviewer))
            request_ids_by_reviewer.setdefault(reviewer, [])
            rec_time, recs = recommendations.get(request_id, (None, {}))
            decision_time = _parse_timestamp(_field(entry, "timestamp"))
            if request_id in recommendations:
                reviewer_stats.decision_events += 1
            if rec_time is not None and decision_time is not None:
                latency = (decision_time - rec_time).total_seconds()
                # A negative latency is clock skew, not speed: ignore it.
                if latency >= 0:
                    if (reviewer_stats.min_latency_seconds is None
                            or latency < reviewer_stats.min_latency_seconds):
                        reviewer_stats.min_latency_seconds = latency
                    if (latency < thresholds.fast_decision_seconds
                            and (reviewer, request_id) not in fast_flagged):
                        fast_flagged.add((reviewer, request_id))
                        reviewer_stats.fast_decisions += 1
                        flags.append(ReviewerFlag(
                            code="FAST_DECISION",
                            reviewer=reviewer,
                            message=(
                                f"Reviewer {reviewer} decided request "
                                f"{request_id} {latency:.0f}s after the "
                                f"review assistant's recommendation "
                                f"(fast-decision threshold: "
                                f"{thresholds.fast_decision_seconds:.0f}s). "
                                f"A decision that fast may not have "
                                f"involved reading the case. "
                                f"{ADVISORY_NOTE}"),
                            request_id=request_id,
                            request_ids=[request_id],
                            latency_seconds=latency))
            contributed = 0
            for decision in details.get("decisions") or []:
                pid = decision.get("procedure_id")
                expected = _RECOMMENDATION_TO_DECISION.get(
                    recs.get(pid) or "")
                if expected is None:
                    continue
                contributed += 1
                reviewer_stats.paired_decisions += 1
                if (decision.get("decision") or "").lower() == expected:
                    reviewer_stats.agreements += 1
            if contributed and request_id not in request_ids_by_reviewer[reviewer]:
                request_ids_by_reviewer[reviewer].append(request_id)

    for reviewer in sorted(stats):
        reviewer_stats = stats[reviewer]
        rate = reviewer_stats.agreement_rate
        if (reviewer_stats.paired_decisions >= thresholds.min_sample_size
                and rate is not None
                and rate >= thresholds.agreement_rate_threshold):
            flags.append(ReviewerFlag(
                code="HIGH_AGREEMENT_RATE",
                reviewer=reviewer,
                message=(
                    f"Reviewer {reviewer} agreed with the review "
                    f"assistant's recommendation on "
                    f"{reviewer_stats.agreements}/"
                    f"{reviewer_stats.paired_decisions} paired procedure "
                    f"decisions ({rate:.0%}), at or above the "
                    f"{thresholds.agreement_rate_threshold:.0%} "
                    f"agreement threshold over a sample of at least "
                    f"{thresholds.min_sample_size}. Near-total agreement "
                    f"over a meaningful sample can mean the human check "
                    f"has become a rubber stamp. {ADVISORY_NOTE}"),
                request_id=(request_ids_by_reviewer[reviewer][-1]
                            if request_ids_by_reviewer[reviewer] else None),
                request_ids=list(request_ids_by_reviewer[reviewer]),
                sample_size=reviewer_stats.paired_decisions,
                agreement_rate=rate))

    return ReviewerPatternAnalysis(
        stats=[stats[r] for r in sorted(stats)], flags=flags)
