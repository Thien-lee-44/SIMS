"""Record application-level model requests and adapter responses in private files."""

import os
import stat
from asyncio import to_thread
from pathlib import Path

from incident_platform.common.json_bytes import write_model_json
from incident_platform.inference.model import AdapterResponse, InferenceRequest
from incident_platform.inference.openai_responses import OpenAIResponsesAdapter


def private_directory(folder: Path) -> None:
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError("Choose a private recording directory owned by the current process user.")


def write_private_record(path: Path, data: bytes) -> None:
    private_directory(path.parent)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


class RecordedBuildingAdapter:
    def __init__(self, adapter: OpenAIResponsesAdapter, folder: Path) -> None:
        self._adapter = adapter
        self._folder = folder
        private_directory(folder)

    @property
    def provider(self) -> str:
        return self._adapter.provider

    def input_size(self, request: InferenceRequest) -> int:
        return self._adapter.input_size(request)

    async def generate(self, request: InferenceRequest) -> AdapterResponse:
        run_folder = self._folder / request.context.run_id
        folder = run_folder / request.context.trace_id
        await to_thread(private_directory, self._folder)
        await to_thread(private_directory, run_folder)
        await to_thread(private_directory, folder)
        await to_thread(write_private_record, folder / (request.call_id + ".request.json"), write_model_json(request))
        response = await self._adapter.generate(request)
        await to_thread(write_private_record, folder / (request.call_id + ".response.json"), write_model_json(response))
        return response
