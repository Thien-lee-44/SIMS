"""Names of the tools that read incident sources and the operations they record."""

from typing import Final

READ_DIGITAL_TWIN: Final = "dt_retrieve"
CHECK_SOP: Final = "sop_evaluate"
CHECK_SOP_MISSING: Final = "sop_missing"
DIGITAL_TWIN_SOURCE_TOOL: Final = "source.dt.retrieve"
SOP_CHECK_TOOL: Final = "source.sop.evaluate"
SOP_MISSING_FACTS_TOOL: Final = "source.sop.missing"
