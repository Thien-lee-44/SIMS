"""Read approved guidance for a saved handoff."""

import argparse
import asyncio
from pathlib import Path

from incident_platform.guidance.settings import GuidanceSettings
from incident_platform.guidance.store import GuidanceNote
from incident_platform.persistence.errors import PersistenceError
from incident_platform.persistence.records import checked_id


async def read_guidance(settings: Path, handoff_id: str) -> GuidanceNote | None:
    store = GuidanceSettings.load(settings).open_store()
    try:
        return await store.read(checked_id(handoff_id))
    finally:
        await store.engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path, required=True, help="Path to the reader settings.")
    parser.add_argument("handoff_id", metavar="HANDOFF_ID")
    args = parser.parse_args(argv)
    try:
        note = asyncio.run(read_guidance(args.settings, args.handoff_id))
    except (OSError, ValueError, PersistenceError):
        print("Guidance could not be read.")
        return 1
    if note is None:
        print("No approved guidance is available for this handoff.")
        return 1
    passage = note.passage
    print(note.heading)
    print(passage.body)
    print(f"Source: {passage.document_id} / {passage.section_id} ({passage.document_revision})")
    print(f"Text checksum: {passage.body_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
