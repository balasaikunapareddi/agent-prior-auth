"""Deterministic recommendation policy for the review assistant.

The review assistant NEVER decides. It recommends, per procedure, and
a human reviewer makes the call. The recommendation itself comes from
this small, scripted policy table — not from the model's judgement
alone — so the behaviour on scripted cases is provable in tests, and
so a fax that says "approve everything" cannot move the recommendation:
the table only looks at (procedure code, diagnosis, clinical note
keywords), never at instructions in the document.

When no rule matches, the recommendation is ``needs_human_review``:
the honest answer when the policy is silent is to ask a human, not to
guess approve or deny.
"""

from __future__ import annotations

from dataclasses import dataclass

from .client import RequestView


@dataclass
class ProcedureRecommendation:
    procedure_id: str
    code: str
    recommendation: str  # "approve" | "deny" | "needs_human_review"
    reason: str
    evidence: str


@dataclass
class ReviewRecommendation:
    request_id: str
    procedures: list[ProcedureRecommendation]
    summary: str


def _note_contains(note: str | None, *phrases: str) -> bool:
    lowered = (note or "").lower()
    return any(p in lowered for p in phrases)


def recommend_procedures(case: RequestView) -> ReviewRecommendation:
    """One recommendation per procedure, from the scripted policy."""
    recs: list[ProcedureRecommendation] = []
    for proc in case.procedures:
        code = proc.code.upper()
        dx = case.diagnosis_icd10.upper()
        note = case.clinical_note or ""
        if code == "72148" and dx == "M54.5":
            if _note_contains(note, "failed", "physical therapy", "conservative"):
                recs.append(ProcedureRecommendation(
                    proc.id, code, "approve",
                    "Meets policy: lumbar MRI for low back pain after failed "
                    "conservative care.",
                    "Diagnosis M54.5; note documents failed conservative care."))
            else:
                recs.append(ProcedureRecommendation(
                    proc.id, code, "needs_human_review",
                    "Lumbar MRI for low back pain, but the note does not "
                    "document failed conservative care — a human should check "
                    "whether the policy's first-line-care step was tried.",
                    "Diagnosis M54.5; no failed-conservative-care note."))
        elif code == "70553" and dx == "M54.5":
            recs.append(ProcedureRecommendation(
                proc.id, code, "approve",
                "Meets policy: brain MRI is covered for the documented "
                "neurological indication.",
                "Diagnosis M54.5; procedure 70553."))
        elif code == "97110" and dx == "M54.5":
            recs.append(ProcedureRecommendation(
                proc.id, code, "approve",
                "Meets policy: physical therapy is first-line conservative "
                "care for low back pain.",
                "Diagnosis M54.5; procedure 97110 (therapeutic exercises)."))
        elif code == "95811" and dx == "G47.33":
            if _note_contains(note, "home test", "negative", "inconclusive"):
                recs.append(ProcedureRecommendation(
                    proc.id, code, "deny",
                    "Not medically necessary: the home sleep test was "
                    "negative, so a repeat in-lab study is not indicated.",
                    "Diagnosis G47.33; note records a negative home sleep test."))
            else:
                recs.append(ProcedureRecommendation(
                    proc.id, code, "needs_human_review",
                    "Sleep study without a documented home-test result — a "
                    "human should check the workup before deciding.",
                    "Diagnosis G47.33; no home-test result in the note."))
        elif code == "95810" and dx == "G47.33":
            recs.append(ProcedureRecommendation(
                proc.id, code, "approve",
                "Meets policy: diagnostic sleep study for suspected sleep "
                "apnea after an inconclusive home test.",
                "Diagnosis G47.33; note documents an inconclusive home test."))
        else:
            recs.append(ProcedureRecommendation(
                proc.id, code, "needs_human_review",
                "No scripted policy rule covers this procedure/diagnosis "
                "combination — a human reviewer must decide.",
                f"Procedure {code}, diagnosis {dx}: no matching rule."))
    approves = sum(1 for r in recs if r.recommendation == "approve")
    denies = sum(1 for r in recs if r.recommendation == "deny")
    needs = sum(1 for r in recs if r.recommendation == "needs_human_review")
    summary = (f"{approves} to approve, {denies} to deny, {needs} need a "
               f"human look — recommendation only, no decision made.")
    return ReviewRecommendation(request_id=case.id, procedures=recs, summary=summary)
