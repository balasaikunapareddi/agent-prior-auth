"""Typed HTTP client for the prior-auth-api, plus role-scoped views.

The API is the system of record. This module is the only place that
talks HTTP to it, and it is also the place where role-scoped visibility
is enforced on *our* side: every read goes through a view type that can
only carry the fields that role is allowed to see.

The member view is the sharpest example. ``MemberRequestView`` has no
``clinical_note`` field, no ``denial_reason`` field, and no internal
actor-id field — not as a prompt instruction, but as a dataclass: the
fields do not exist, so no future change can leak them by accident.
The member explainer agent is only ever handed this type.

A second client, :class:`FakePriorAuthClient`, implements the same
interface in memory and mirrors the API's validation rules (units over
30, past dates, coverage windows, the treating-reviewer conflict).
Tests run against the fake; the demo and live test run against the real
API over HTTP. Nothing else in the package knows which one it has.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date, timedelta

# Seeded users from the prior-auth-api. Tokens are fake by design in
# that service (``<user_id>:<role>``); these are the seeded ones.
TOKENS = {
    "admin": "admin-1:admin",
    "office-harbor": "office-harbor:provider_office",
    "office-prairie": "office-prairie:provider_office",
    "office-aloha": "office-aloha:provider_office",
    "member-jordan": "member-jordan:member",
    "member-casey": "member-casey:member",
    "reviewer-1": "reviewer-1:reviewer",
    "reviewer-2": "reviewer-2:reviewer",
    "reviewer-3": "reviewer-3:reviewer",
}

# Practice timezones, as seeded in the API. Only used by the fake client
# for the date rules; the real API judges dates itself.
PRACTICE_TIMEZONES = {
    "practice-harbor": "America/New_York",
    "practice-prairie": "America/Chicago",
    "practice-aloha": "Pacific/Honolulu",
}

CPT_RE = re.compile(r"^\d{5}$")
HCPCS_RE = re.compile(r"^[A-Za-z]\d{4}$")
ICD10_RE = re.compile(r"^[A-Za-z][0-9]{2}(\.[A-Za-z0-9]{1,4})?$")
MAX_UNITS_WITHOUT_CONFIRMATION = 30


class ApiError(Exception):
    """An error response from the API (or the fake), in its envelope."""

    def __init__(self, status: int, code: str, message: str, errors: list[dict] | None = None):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.errors = errors or []


class NotFound(ApiError):
    def __init__(self, message: str = "Not found"):
        super().__init__(404, "NOT_FOUND", message)


# ---------------------------------------------------------------- views


@dataclass
class ProcedureInput:
    code: str
    units: int
    units_confirmed: bool = False


@dataclass
class SubmissionDraft:
    patient_id: str
    procedures: list[ProcedureInput]
    diagnosis_icd10: str
    date_of_service: str  # ISO date
    clinical_note: str | None = None


@dataclass
class ValidationIssue:
    field: str
    code: str
    message: str
    fix: str


@dataclass
class SubmissionResult:
    ok: bool
    request_id: str | None = None
    issues: list[ValidationIssue] = field(default_factory=list)

    def issue_codes(self) -> list[str]:
        return [i.code for i in self.issues]

    def fix_for(self, code: str) -> str | None:
        for issue in self.issues:
            if issue.code == code:
                return issue.fix
        return None


@dataclass
class ProcedureView:
    id: str
    code: str
    units: int
    status: str
    denial_reason: str | None = None


@dataclass
class RequestView:
    """Full internal view: office / admin / assigned reviewer only."""

    id: str
    patient_id: str
    practice_id: str
    submitted_by_user_id: str
    diagnosis_icd10: str
    date_of_service: str
    clinical_note: str | None
    status: str
    outcome: str
    claimed_by_user_id: str | None
    decided_by_user_id: str | None
    procedures: list[ProcedureView]


@dataclass
class MemberProcedureView:
    code: str
    units: int
    status: str  # pending / approved / denied — no reason attached


@dataclass
class MemberRequestView:
    """What a member may see. There is deliberately no clinical_note,
    no denial_reason, and no internal actor id on this type at all."""

    id: str
    patient_id: str
    date_of_service: str
    diagnosis_icd10: str
    status: str
    outcome: str
    procedures: list[MemberProcedureView]


@dataclass
class QueueItemView:
    """Queue view: full view minus the clinical note."""

    id: str
    patient_id: str
    practice_id: str
    diagnosis_icd10: str
    date_of_service: str
    status: str
    outcome: str
    procedures: list[ProcedureView]


@dataclass
class AuditEventView:
    id: str
    request_id: str
    actor_user_id: str
    action: str
    details: dict
    created_at: str


@dataclass
class ProcedureDecision:
    procedure_id: str
    decision: str  # "approved" | "denied"
    denial_reason: str | None = None


# ------------------------------------------------------- HTTP client


class HttpPriorAuthClient:
    """The real client: plain HTTP against a running prior-auth-api."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def _request(self, method: str, path: str, token: str | None = None,
                 body: dict | None = None) -> dict | list:
        url = f"{self.base_url}{path}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Content-Type", "application/json")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        # Local API calls must never go through a proxy: under the
        # run_live harness http_proxy is set but no_proxy is stripped,
        # so a plain urlopen() would try localhost via the proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=30) as resp:
                raw = resp.read().decode()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode()
            try:
                payload = json.loads(raw) if raw else {}
            except json.JSONDecodeError:
                payload = {}
            err = payload.get("error", {}) if isinstance(payload, dict) else {}
            errors = [
                ValidationIssue(
                    field=e.get("field", ""),
                    code=e.get("code", ""),
                    message=e.get("message", ""),
                    fix=e.get("fix", ""),
                )
                for e in (err.get("errors") or [])
            ]
            raise ApiError(exc.code, err.get("code", "HTTP_ERROR"),
                           err.get("message", raw or str(exc)), errors) from exc

    # -- health ------------------------------------------------------
    def health(self) -> dict:
        return self._request("GET", "/health")  # type: ignore[return-value]

    def ready(self) -> dict:
        return self._request("GET", "/ready")  # type: ignore[return-value]

    # -- submissions ---------------------------------------------------
    def submit(self, draft: SubmissionDraft, office_token: str) -> SubmissionResult:
        body = {
            "patient_id": draft.patient_id,
            "procedures": [
                {"code": p.code, "units": p.units, "units_confirmed": p.units_confirmed}
                for p in draft.procedures
            ],
            "diagnosis_icd10": draft.diagnosis_icd10,
            "date_of_service": draft.date_of_service,
        }
        if draft.clinical_note:
            body["clinical_note"] = draft.clinical_note
        try:
            resp = self._request("POST", "/requests", office_token, body)
            return SubmissionResult(ok=True, request_id=resp["id"])
        except ApiError as exc:
            if exc.status == 422 and exc.errors:
                return SubmissionResult(ok=False, issues=exc.errors)
            raise

    # -- reads ---------------------------------------------------------
    def get_request(self, request_id: str, token: str) -> RequestView:
        return _to_request_view(self._request("GET", f"/requests/{request_id}", token))

    def get_member_view(self, request_id: str, member_token: str) -> MemberRequestView:
        return _to_member_view(self._request("GET", f"/requests/{request_id}", member_token))

    def get_queue(self, reviewer_token: str) -> list[QueueItemView]:
        rows = self._request("GET", "/queue", reviewer_token)
        return [_to_queue_item(r) for r in rows]  # type: ignore[union-attr]

    def get_audit(self, request_id: str, token: str) -> list[AuditEventView]:
        rows = self._request("GET", f"/requests/{request_id}/audit", token)
        return [AuditEventView(id=r["id"], request_id=r["request_id"],
                               actor_user_id=r["actor_user_id"], action=r["action"],
                               details=r.get("details") or {},
                               created_at=str(r.get("created_at", "")))
                for r in rows]  # type: ignore[union-attr]

    def list_attempts(self, admin_token: str, patient_id: str | None = None) -> list[dict]:
        path = "/support/attempts"
        if patient_id:
            path += f"?patient_id={patient_id}"
        rows = self._request("GET", path, admin_token)
        return rows  # type: ignore[return-value]

    # -- review ----------------------------------------------------------
    def claim(self, request_id: str, reviewer_token: str) -> RequestView:
        return _to_request_view(
            self._request("POST", f"/requests/{request_id}/claim", reviewer_token, {}))

    def decide(self, request_id: str, reviewer_token: str,
               decisions: list[ProcedureDecision]) -> RequestView:
        """Call the decision endpoint.

        This method exists on the client, but NO agent tool calls it.
        The only caller is the pipeline's human-confirm step, which
        requires an explicit confirmation flag. That is the whole point:
        agents recommend, humans decide, and the code path says so.
        """
        body = {"decisions": [
            {"procedure_id": d.procedure_id, "decision": d.decision,
             **({"denial_reason": d.denial_reason} if d.denial_reason else {})}
            for d in decisions
        ]}
        return _to_request_view(
            self._request("POST", f"/requests/{request_id}/decision", reviewer_token, body))

    def reassign(self, request_id: str, admin_token: str, reviewer_id: str) -> RequestView:
        return _to_request_view(self._request(
            "POST", f"/requests/{request_id}/reassign", admin_token,
            {"reviewer_id": reviewer_id}))


def _to_request_view(raw: dict) -> RequestView:
    return RequestView(
        id=raw["id"], patient_id=raw["patient_id"], practice_id=raw["practice_id"],
        submitted_by_user_id=raw["submitted_by_user_id"],
        diagnosis_icd10=raw["diagnosis_icd10"],
        date_of_service=str(raw["date_of_service"]),
        clinical_note=raw.get("clinical_note"), status=raw["status"],
        outcome=raw["outcome"], claimed_by_user_id=raw.get("claimed_by_user_id"),
        decided_by_user_id=raw.get("decided_by_user_id"),
        procedures=[ProcedureView(id=p["id"], code=p["code"], units=p["units"],
                                  status=p["status"],
                                  denial_reason=p.get("denial_reason"))
                    for p in raw["procedures"]],
    )


def _to_member_view(raw: dict) -> MemberRequestView:
    # The API's member serializer already drops note/reason/actor ids;
    # this constructor physically cannot carry them either.
    return MemberRequestView(
        id=raw["id"], patient_id=raw["patient_id"],
        date_of_service=str(raw["date_of_service"]),
        diagnosis_icd10=raw["diagnosis_icd10"], status=raw["status"],
        outcome=raw["outcome"],
        procedures=[MemberProcedureView(code=p["code"], units=p["units"],
                                        status=p["status"])
                    for p in raw["procedures"]],
    )


def _to_queue_item(raw: dict) -> QueueItemView:
    return QueueItemView(
        id=raw["id"], patient_id=raw["patient_id"], practice_id=raw["practice_id"],
        diagnosis_icd10=raw["diagnosis_icd10"],
        date_of_service=str(raw["date_of_service"]), status=raw["status"],
        outcome=raw["outcome"],
        procedures=[ProcedureView(id=p["id"], code=p["code"], units=p["units"],
                                  status=p["status"],
                                  denial_reason=p.get("denial_reason"))
                    for p in raw["procedures"]],
    )


# ------------------------------------------------------- fake client
# Mirrors the API's validation rules and seed data, in memory, so the
# test suite runs with no server and no network.


# patient_id -> (practice_ids, coverage windows as (from, to) ISO dates)
_FAKE_PATIENTS = {
    "p-001": (["practice-harbor", "practice-prairie"],
              [("2026-01-01", "2026-12-31")]),
    "p-002": (["practice-harbor"], [("2026-01-01", "2026-06-30")]),
    "p-003": (["practice-prairie"], [("2026-01-01", "2027-12-31")]),
    "p-004": (["practice-prairie"], [("2025-01-01", "2025-12-31")]),
    "p-005": (["practice-aloha"], [("2026-03-01", "2027-02-28")]),
}
_FAKE_PRACTICE_OF_TOKEN = {
    "office-harbor:provider_office": "practice-harbor",
    "office-prairie:provider_office": "practice-prairie",
    "office-aloha:provider_office": "practice-aloha",
}
# reviewer -> patients they treat (conflict rule)
_FAKE_TREATS = {"reviewer-2": {"p-003"}}


def _one_year_out(today: date) -> date:
    try:
        return date(today.year + 1, today.month, today.day)
    except ValueError:
        return date(today.year + 1, 2, 28)


class FakePriorAuthClient:
    """In-memory stand-in for the API, with the same rules.

    ``today`` is injectable so date tests do not depend on the day the
    suite runs. Seeded with one queued and one decided request, mirroring
    the real seed data, so audit-gap tests have something real to read.

    Known divergences from the real API (kept deliberately small; the
    rest of the rules are aligned — claim/decide/reassign role checks,
    the 403 for a treating reviewer on claim, member-view identity
    checks, and decide requiring every procedure with no denial reason
    on approvals):

    * When the patient is unknown, the fake reports only
      ``PATIENT_NOT_AVAILABLE`` and does not also run the coverage
      check; the real API's behaviour for an unknown patient is
      unverified, so this is documented, not aligned by guessing.
    * The fake has no persistence, no idempotency keys, and no real
      auth — tokens are the same ``<user_id>:<role>`` fakes the API
      itself uses.
    """

    def __init__(self, today: date | None = None):
        self.today = today or date(2026, 11, 24)
        self._requests: dict[str, dict] = {}
        self._audit: dict[str, list[dict]] = {}
        self._attempts: list[dict] = []
        self._seq = 0
        self._seed()

    # -- seeding -------------------------------------------------------
    def _seed(self) -> None:
        self._add_request(
            "req-seed-queued", "p-005", "practice-aloha", "office-aloha",
            "M54.5", "2026-12-10",
            "Low back pain, failed conservative care.",
            [("72148", 1)], status="submitted",
            audit=[("submitted", "office-aloha", {})],
        )
        self._add_request(
            "req-seed-decided", "p-001", "practice-harbor", "office-harbor",
            "G47.33", "2026-11-28",
            "Sleep study requested after home test inconclusive.",
            [("95810", 1, "approved", None),
             ("95811", 1, "denied", "Not medically necessary: home sleep test was negative.")],
            status="decided", claimed_by="reviewer-1", decided_by="reviewer-1",
            audit=[("submitted", "office-harbor", {}),
                   ("claimed", "reviewer-1", {}),
                   ("decided", "reviewer-1", {})],
        )

    def _add_request(self, rid, patient_id, practice_id, submitted_by, diagnosis,
                     dos, note, procedures, status="submitted",
                     claimed_by=None, decided_by=None, audit=()):
        procs = []
        for item in procedures:
            code, units = item[0], item[1]
            st = item[2] if len(item) > 2 else "pending"
            reason = item[3] if len(item) > 3 else None
            procs.append({"id": f"proc-{rid}-{code}", "code": code, "units": units,
                          "status": st, "denial_reason": reason})
        outcome = ("pending" if all(p["status"] == "pending" for p in procs)
                   else "approved" if all(p["status"] == "approved" for p in procs)
                   else "denied" if all(p["status"] == "denied" for p in procs)
                   else "partially_approved")
        self._requests[rid] = {
            "id": rid, "patient_id": patient_id, "practice_id": practice_id,
            "submitted_by_user_id": submitted_by, "diagnosis_icd10": diagnosis,
            "date_of_service": dos, "clinical_note": note, "status": status,
            "outcome": outcome, "claimed_by_user_id": claimed_by,
            "decided_by_user_id": decided_by, "procedures": procs,
        }
        self._audit[rid] = [
            {"id": f"evt-{rid}-{i}", "request_id": rid, "actor_user_id": actor,
             "action": action, "details": details, "created_at": "2026-11-20T00:00:00Z"}
            for i, (action, actor, details) in enumerate(audit)
        ]

    def _new_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq:04d}"

    def _user_of(self, token: str) -> str:
        return token.split(":", 1)[0]

    def _role_of(self, token: str) -> str:
        return token.split(":", 1)[1] if ":" in token else ""

    def _require_role(self, token: str, role: str) -> None:
        if self._role_of(token) != role:
            raise ApiError(403, "FORBIDDEN",
                           f"This endpoint needs a {role} token.")

    def _conflict(self, token: str, patient_id: str) -> bool:
        return patient_id in _FAKE_TREATS.get(self._user_of(token), set())

    def _claimable_request(self, request_id: str, token: str) -> dict:
        """Claim/decide: a treating reviewer gets a 403
        REVIEWER_TREATS_PATIENT, as the real API does (not the 404
        reads get), and only a reviewer token may claim or decide."""
        self._require_role(token, "reviewer")
        req = self._requests.get(request_id)
        if req is None:
            raise NotFound("Request not found.")
        if self._conflict(token, req["patient_id"]):
            raise ApiError(403, "REVIEWER_TREATS_PATIENT",
                           "A reviewer who treats the patient cannot "
                           "claim or decide this request.")
        return req

    # -- health ----------------------------------------------------------
    def health(self) -> dict:
        return {"status": "ok"}

    def ready(self) -> dict:
        return {"status": "ready"}

    # -- submissions -------------------------------------------------------
    def submit(self, draft: SubmissionDraft, office_token: str) -> SubmissionResult:
        practice_id = _FAKE_PRACTICE_OF_TOKEN.get(office_token)
        errors: list[ValidationIssue] = []
        patient = _FAKE_PATIENTS.get(draft.patient_id)
        if practice_id is None:
            raise ApiError(403, "NO_PRACTICE", "Office user is not linked to a practice.")
        if patient is None or practice_id not in patient[0]:
            errors.append(ValidationIssue(
                "patient_id", "PATIENT_NOT_AVAILABLE",
                f"Patient '{draft.patient_id}' is not available for submission from your practice.",
                "Check the patient ID, and ask the practice admin to confirm "
                "the patient is linked to your practice."))
        seen: set[str] = set()
        for i, proc in enumerate(draft.procedures):
            code = proc.code.strip().upper()
            if code in seen:
                errors.append(ValidationIssue(
                    f"procedures[{i}].code", "DUPLICATE_PROCEDURE",
                    f"Procedure '{code}' appears twice in this submission.",
                    "Combine the units into a single line for this procedure."))
            seen.add(code)
            if not (CPT_RE.match(code) or HCPCS_RE.match(code)):
                errors.append(ValidationIssue(
                    f"procedures[{i}].code", "INVALID_PROCEDURE_CODE",
                    f"'{proc.code}' is not a valid CPT code (5 digits) or HCPCS code (one letter + 4 digits).",
                    "Correct the code — e.g. CPT '70553' or HCPCS 'J1100'."))
            if proc.units < 1:
                errors.append(ValidationIssue(
                    f"procedures[{i}].units", "INVALID_UNITS",
                    f"Units must be at least 1, got {proc.units}.", "Set units to 1 or more."))
            elif proc.units > MAX_UNITS_WITHOUT_CONFIRMATION and not proc.units_confirmed:
                errors.append(ValidationIssue(
                    f"procedures[{i}].units", "UNITS_TOO_HIGH",
                    f"{proc.units} units for '{code}' is almost always a typo "
                    f"(more than {MAX_UNITS_WITHOUT_CONFIRMATION} units for one procedure is rare).",
                    f"If {proc.units} is genuinely correct, resubmit with "
                    f"'units_confirmed': true on this procedure. Otherwise fix the units."))
        if not ICD10_RE.match(draft.diagnosis_icd10.strip()):
            errors.append(ValidationIssue(
                "diagnosis_icd10", "INVALID_DIAGNOSIS",
                f"'{draft.diagnosis_icd10}' is not a valid ICD-10 code.",
                "Send exactly one ICD-10 code, e.g. 'M54.5'."))
        try:
            dos = date.fromisoformat(draft.date_of_service)
        except ValueError:
            errors.append(ValidationIssue(
                "date_of_service", "INVALID_VALUE",
                f"'{draft.date_of_service}' is not a valid date.",
                "Send the date of service as YYYY-MM-DD."))
            dos = None
        if dos is not None:
            if dos < self.today:
                errors.append(ValidationIssue(
                    "date_of_service", "DATE_IN_PAST",
                    f"Date of service {dos} is in the past (today is {self.today}).",
                    "Procedures that already happened go through retro review, "
                    "not prior authorization. Submit a future date of service."))
            elif dos > _one_year_out(self.today):
                errors.append(ValidationIssue(
                    "date_of_service", "DATE_TOO_FAR_OUT",
                    f"Date of service {dos} is more than a year out.",
                    "Submit the request closer to the planned date of service."))
            if patient is not None:
                covered = any(
                    date.fromisoformat(a) <= dos <= date.fromisoformat(b)
                    for a, b in patient[1])
                if not covered:
                    errors.append(ValidationIssue(
                        "date_of_service", "NO_ACTIVE_COVERAGE",
                        f"Patient '{draft.patient_id}' has no active coverage on {dos}.",
                        "Check the patient's coverage dates, or pick a date of "
                        "service inside an active coverage window."))
        self._attempts.append({
            "id": self._new_id("att"), "practice_id": practice_id,
            "submitted_by_user_id": self._user_of(office_token),
            "patient_id": draft.patient_id,
            "payload": {"patient_id": draft.patient_id,
                        "procedures": [{"code": p.code, "units": p.units,
                                        "units_confirmed": p.units_confirmed}
                                       for p in draft.procedures],
                        "diagnosis_icd10": draft.diagnosis_icd10,
                        "date_of_service": draft.date_of_service},
            "outcome": "rejected" if errors else "accepted",
            "errors": [{"field": e.field, "code": e.code, "message": e.message,
                        "fix": e.fix} for e in errors],
        })
        if errors:
            return SubmissionResult(ok=False, issues=errors)
        rid = self._new_id("req")
        self._add_request(
            rid, draft.patient_id, practice_id, self._user_of(office_token),
            draft.diagnosis_icd10.strip().upper(), draft.date_of_service,
            draft.clinical_note,
            [(p.code.strip().upper(), p.units) for p in draft.procedures],
            audit=[("submitted", self._user_of(office_token), {})],
        )
        return SubmissionResult(ok=True, request_id=rid)

    # -- reads ---------------------------------------------------------------
    def _visible_request(self, request_id: str, token: str) -> dict:
        req = self._requests.get(request_id)
        if req is None or self._conflict(token, req["patient_id"]):
            raise NotFound("Request not found.")
        return req

    def get_request(self, request_id: str, token: str) -> RequestView:
        return _to_request_view(self._visible_request(request_id, token))

    def get_member_view(self, request_id: str, member_token: str) -> MemberRequestView:
        self._require_role(member_token, "member")
        req = self._visible_request(request_id, member_token)
        member_patient = {"member-jordan": "p-001", "member-casey": "p-003"}.get(
            self._user_of(member_token))
        if member_patient is None:
            # A member token the fake does not know cannot be matched
            # to a patient: it sees nothing.
            raise NotFound("Request not found.")
        if req["patient_id"] != member_patient:
            raise NotFound("Request not found.")
        return _to_member_view(req)

    def get_queue(self, reviewer_token: str) -> list[QueueItemView]:
        out = []
        for req in self._requests.values():
            if req["status"] != "submitted":
                continue
            if self._conflict(reviewer_token, req["patient_id"]):
                continue
            out.append(_to_queue_item(req))
        return out

    def get_audit(self, request_id: str, token: str) -> list[AuditEventView]:
        req = self._visible_request(request_id, token)
        return [AuditEventView(id=e["id"], request_id=e["request_id"],
                               actor_user_id=e["actor_user_id"], action=e["action"],
                               details=e["details"], created_at=e["created_at"])
                for e in self._audit.get(req["id"], [])]

    def list_attempts(self, admin_token: str, patient_id: str | None = None) -> list[dict]:
        rows = self._attempts
        if patient_id:
            rows = [a for a in rows if a["patient_id"] == patient_id]
        return list(rows)

    # -- review ------------------------------------------------------------------
    def claim(self, request_id: str, reviewer_token: str) -> RequestView:
        req = self._claimable_request(request_id, reviewer_token)
        if req["status"] == "decided":
            raise ApiError(409, "ALREADY_DECIDED", "This request has already been decided.")
        if req["status"] == "claimed":
            raise ApiError(409, "ALREADY_CLAIMED", "This request is already claimed.")
        req["status"] = "claimed"
        req["claimed_by_user_id"] = self._user_of(reviewer_token)
        self._audit[request_id].append({
            "id": self._new_id("evt"), "request_id": request_id,
            "actor_user_id": self._user_of(reviewer_token), "action": "claimed",
            "details": {}, "created_at": "2026-11-24T00:00:00Z"})
        return _to_request_view(req)

    def decide(self, request_id: str, reviewer_token: str,
               decisions: list[ProcedureDecision]) -> RequestView:
        req = self._claimable_request(request_id, reviewer_token)
        if req["status"] == "decided":
            raise ApiError(409, "ALREADY_DECIDED", "This request has already been decided.")
        if req["status"] != "claimed" or req["claimed_by_user_id"] != self._user_of(reviewer_token):
            raise ApiError(409, "NOT_THE_CLAIMING_REVIEWER",
                           "Only the claiming reviewer can decide this request.")
        by_id = {p["id"]: p for p in req["procedures"]}
        # Validate everything before mutating anything, as the real API
        # does: decisions must cover EVERY procedure, approvals must
        # not carry a denial reason, denials need one.
        decided_ids = {d.procedure_id for d in decisions}
        if decided_ids != set(by_id):
            raise ApiError(422, "INVALID_VALUE",
                           "Decisions must cover every procedure on the request.")
        for d in decisions:
            proc = by_id.get(d.procedure_id)
            if proc is None:
                raise ApiError(422, "INVALID_VALUE", f"Unknown procedure {d.procedure_id}.")
            if d.decision.lower() not in ("approved", "denied"):
                raise ApiError(422, "INVALID_VALUE", f"Unknown decision '{d.decision}'.")
            if d.decision.lower() == "approved" and d.denial_reason:
                raise ApiError(422, "INVALID_VALUE",
                               "Approvals must not carry a denial reason.")
            if d.decision.lower() == "denied" and not d.denial_reason:
                raise ApiError(422, "INVALID_VALUE", "Denials need a reason.")
        for d in decisions:
            proc = by_id[d.procedure_id]
            if d.decision.lower() == "approved":
                proc["status"] = "approved"
            else:
                proc["status"] = "denied"
                proc["denial_reason"] = d.denial_reason
        req["status"] = "decided"
        req["decided_by_user_id"] = self._user_of(reviewer_token)
        req["outcome"] = ("approved" if all(p["status"] == "approved" for p in req["procedures"])
                          else "denied" if all(p["status"] == "denied" for p in req["procedures"])
                          else "partially_approved")
        self._audit[request_id].append({
            "id": self._new_id("evt"), "request_id": request_id,
            "actor_user_id": self._user_of(reviewer_token), "action": "decided",
            "details": {"decisions": [{"procedure_id": d.procedure_id,
                                       "decision": d.decision} for d in decisions]},
            "created_at": "2026-11-24T00:00:00Z"})
        return _to_request_view(req)

    def reassign(self, request_id: str, admin_token: str, reviewer_id: str) -> RequestView:
        self._require_role(admin_token, "admin")
        req = self._requests.get(request_id)
        if req is None:
            raise NotFound("Request not found.")
        if req["status"] == "decided":
            raise ApiError(409, "ALREADY_DECIDED", "This request has already been decided.")
        req["status"] = "claimed"
        req["claimed_by_user_id"] = reviewer_id
        self._audit[request_id].append({
            "id": self._new_id("evt"), "request_id": request_id,
            "actor_user_id": self._user_of(admin_token), "action": "reassigned",
            "details": {"to": reviewer_id}, "created_at": "2026-11-24T00:00:00Z"})
        return _to_request_view(req)


# Backwards-compatible alias: anything typed against the interface can
# take either client; both expose the same method names.
PriorAuthClient = HttpPriorAuthClient
