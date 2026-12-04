"""Names for the model reply fields and the rule that binds incident details."""

from typing import Final, Literal

ACCEPTED_RECOMMENDATION: Final = "accepted_recommendation"
FINAL_RECOMMENDATION: Final = "final_recommendation"


INFORMATION_REQUIRED: Final = "information_required"


HUMAN_HANDOFF: Final = "human_handoff"
POLICY_HANDOFF: Final = "policy_handoff"
INCIDENT_ANSWER_FIELDS: Final = "incident-answer-fields"
ADD_INCIDENT_DETAILS_TO_REPLY: Final = "add-incident-details-to-reply"

RunOutcome = Literal["accepted_recommendation", "information_required", "human_handoff", "policy_handoff"]

AnswerFields = Literal["incident-answer-fields"]
ReplyAdapter = Literal["add-incident-details-to-reply"]
