"""Run all five roles in the declared order."""

from collections.abc import Awaitable, Callable

from incident_platform.agents.role_ids import RoleId
from incident_platform.agents.roles import ROLE_SET


async def drive_fixed_roles(stage: Callable[[RoleId], Awaitable[None]]) -> None:
    for role in ROLE_SET:
        await stage(role.role_id)
