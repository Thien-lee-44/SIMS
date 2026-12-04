"""The common file list for a saved final result."""

from pathlib import PurePosixPath
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

FINAL_RESULT_NAME = "final-result.json"

ResultKind = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,79}$")]
FileHash = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class FinalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    schema_id: Literal["final_run_result"]
    kind: ResultKind
    entry: str
    hash_algorithm: Literal["sha-256"]
    file_count: Annotated[int, Field(ge=1)]
    files: dict[str, FileHash]

    @model_validator(mode="after")
    def _check_file_list(self) -> Self:
        if self.file_count != len(self.files) or self.entry not in self.files:
            raise ValueError("final result requires its entry file and exact file count")
        folded = {name.casefold() for name in self.files}
        if len(folded) != len(self.files) or FINAL_RESULT_NAME in folded:
            raise ValueError("final result paths repeat or use the reserved record name")
        for name in self.files:
            path = PurePosixPath(name)
            if (not path.parts or path.is_absolute() or path.as_posix() != name
                or ".." in path.parts or any(character in name for character in ("\\", ":", "\x00"))):
                raise ValueError("final result paths must be relative file names")
        return self
