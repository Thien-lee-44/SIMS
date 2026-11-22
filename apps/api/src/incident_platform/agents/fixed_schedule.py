"""One fixed five-role order, shared by legacy and owned execution adapters."""

from collections.abc import Awaitable, Callable

from incident_platform.agents.roles import ROLE_SET, RoleId


async def drive_fixed_roles(stage: Callable[[RoleId], Awaitable[None]]) -> None:
    for role in ROLE_SET:
        await stage(role.role_id)
