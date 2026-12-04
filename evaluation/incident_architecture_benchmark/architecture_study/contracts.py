"""Shared bounded report fields for the independent architecture comparison."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field


class Decision(StrEnum):
    RECOMMEND_NEXT_STEP = "recommend_next_step"
    REQUEST_INFORMATION = "request_information"
    HUMAN_HANDOFF = "human_handoff"


class FindingKind(StrEnum):
    SMOKE_REPORT = "smoke_report"
    REPORTED_MEASUREMENT = "reported_measurement"
    EQUIPMENT_ANOMALY = "equipment_anomaly"
    MEASUREMENT_DISAGREEMENT = "measurement_disagreement"
    SERVICE_IMPACT = "service_impact"
    OCCUPANCY_ACCOUNTABILITY = "occupancy_accountability"
    ROUTE_OBSTRUCTION = "route_obstruction"
    LOCATION_UNCERTAINTY = "location_uncertainty"
    CONFLICTING_REPORTS = "conflicting_reports"
    RESTORATION_REQUEST = "restoration_request"
    RECOVERY_REPORT = "recovery_report"
    SCHEDULED_CHANGE = "scheduled_change"


class FindingStatus(StrEnum):
    PRESENT = "present"
    ABSENT = "absent"
    UNRESOLVED = "unresolved"


class TimeScope(StrEnum):
    CURRENT = "current"
    HISTORICAL = "historical"


class Certainty(StrEnum):
    REPORTED = "reported"
    CONFIRMED = "confirmed"
    UNCERTAIN = "uncertain"


class StepKind(StrEnum):
    NOTIFY_RESPONSIBLE_PERSONNEL = "notify_responsible_personnel"
    REQUEST_INFORMATION = "request_information"
    COMPARE_OBSERVATIONS = "compare_observations"
    VERIFY_LOCATION = "verify_location"
    REVIEW_DEPENDENCIES = "review_dependencies"
    REFER_RESPONSE_DECISION = "refer_response_decision"
    REFER_MAINTENANCE_DECISION = "refer_maintenance_decision"
    REFER_RESTORATION_DECISION = "refer_restoration_decision"
    RETAIN_MONITORING = "retain_monitoring"


class InformationKind(StrEnum):
    LOCATION = "location"
    SOURCE_RELIABILITY = "source_reliability"
    OCCUPANCY = "occupancy"
    ROUTE_SAFETY = "route_safety"
    SERVICE_IMPACT = "service_impact"
    CAUSE = "cause"
    PERMISSION = "permission"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    RECOVERY = "recovery"
    CURRENT_STATUS = "current_status"


class Urgency(StrEnum):
    IMMEDIATE = "immediate"
    BEFORE_INTERVENTION = "before_intervention"
    ROUTINE = "routine"


MAX_IDENTIFIER_LENGTH = 120
MAX_REFERENCES_PER_ITEM = 24
MAX_REPORT_TEXT_LENGTH = 1200
MAX_INFORMATION_KINDS = 12
MAX_FINDINGS = 12
MAX_NEXT_STEPS = 12
MAX_UNCERTAINTIES = 12


Identifier = Annotated[
    str, Field(min_length=1, max_length=MAX_IDENTIFIER_LENGTH, strict=True)
]
Identifiers = Annotated[list[Identifier], Field(max_length=MAX_REFERENCES_PER_ITEM)]
ReportText = Annotated[
    str, Field(min_length=1, max_length=MAX_REPORT_TEXT_LENGTH, strict=True)
]


class ReportItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_ids: Identifiers
    observation_ids: Identifiers


class Finding(ReportItem):
    kind: FindingKind
    status: FindingStatus
    certainty: Certainty
    time_scope: TimeScope


class NextStep(ReportItem):
    kind: StepKind
    information_needed: Annotated[
        list[InformationKind], Field(max_length=MAX_INFORMATION_KINDS)
    ]
    urgency: Urgency


class Uncertainty(ReportItem):
    kind: InformationKind


class FinalReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Decision
    main_finding: ReportText
    findings: Annotated[list[Finding], Field(max_length=MAX_FINDINGS)]
    next_steps: Annotated[list[NextStep], Field(max_length=MAX_NEXT_STEPS)]
    uncertainties: Annotated[list[Uncertainty], Field(max_length=MAX_UNCERTAINTIES)]
    next_step_text: ReportText


FINAL_GUIDANCE = """Return one shared incident report using only the observations available at this stage, the supplied map and the procedure text.
State the main supported condition and its location. Keep separate devices, rooms, intervals and independent problems separate.
A reported_measurement records a numeric reading or an explicitly reported channel state, without a diagnosis or claim about service impact. Its value and unit must stay exact in prose. A smoke_report describes an alarm or smoke observation, not a confirmed fire or cause. equipment_anomaly describes reported abnormal equipment or service. measurement_disagreement requires differing comparable readings; conflicting_reports requires incompatible accounts about the same subject and interval. service_impact describes an affected service. occupancy_accountability describes who is accounted for. route_obstruction describes a reported obstruction, not a safe alternative path. location_uncertainty describes an unresolved location. restoration_request records a request, not permission. recovery_report describes observed improvement, not proof that all services recovered. scheduled_change describes an announced test, command or schedule.
For each finding, time_scope current means the condition or schedule applies to the current interval; historical means it describes an earlier condition only. A schedule published earlier can still apply to the current interval, but an archived image or earlier fault does not prove the present state.\nFor each finding, status present means the stated condition is reported present, absent means an explicit negative observation, and unresolved means available information does not settle it. certainty reported attributes an observation to its source; confirmed needs explicit corroboration or a checked match in the supplied observations; uncertain marks an unsettled claim. Do not convert unknown into absent.
Use the supplied entity and observation IDs for the actual subject and support. A valid ID alone does not support a claim. A copied report is not independent corroboration. An old observation cannot prove current conditions.
Choose concrete useful next steps: notify_responsible_personnel communicates a reported concern through the supplied applicable process; request_information identifies specific missing information; compare_observations compares existing sources; verify_location requests a location check; review_dependencies reviews recorded relationships without asserting causation; refer_response_decision, refer_maintenance_decision and refer_restoration_decision put the named decision with the responsible personnel; retain_monitoring keeps attention on conditions without a physical intervention. Do not invent a recipient, contact, route, approval, diagnosis or equipment operation.
Information kinds are location, source_reliability, occupancy, route_safety, service_impact, cause, permission, conflicting_evidence, recovery and current_status. Choose only material unanswered questions. Immediate means the report supports urgent communication or responsible review; before_intervention means the check must precede a contemplated physical or restoration action; routine means no immediate action is supported.
A human_handoff must identify what the responsible person should review or decide. request_information must name useful missing information. recommend_next_step may recommend a bounded read-only step or continued monitoring, including an expected test or shutdown. It does not certify that an incident is resolved.
Keep main_finding and next_step_text concise and consistent with the structured fields. Do not add unsupported details in prose. Empty arrays are allowed when the available inputs contain no supported item of that kind; a blank or generic report is not a useful result.
"""
