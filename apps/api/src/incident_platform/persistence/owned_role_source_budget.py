"""Owned source-call budget projection; this is *not* a source/decision authority."""


def project_role_source_budget(*, role_id: str, max_agent_calls: int,
                               provider_calls: int, max_tool_rounds: int,
                               consumed_tool_rounds: int,
                               retrieval_only: bool) -> dict[str, int]:
    """Expose the immutable owner's counters; never grant new source permission.

    B3's fixed-role workflow delegates source collection to retrieval. B4's
    parent already sets non-retrieval tool budgets to zero in child profiles.
    Actual source admission is still checked by the source tool executor/journal.
    """
    values = (max_agent_calls, provider_calls, max_tool_rounds, consumed_tool_rounds)
    if any(type(v) is not int for v in values):
        raise ValueError("owned counters must be integers")
    if (max_agent_calls < 1 or provider_calls < 0 or provider_calls >= max_agent_calls
            or max_tool_rounds < 0 or consumed_tool_rounds < 0
            or consumed_tool_rounds > max_tool_rounds):
        raise ValueError("owned counter projection is outside admitted bounds")
    exposed_rounds = (max_tool_rounds if not retrieval_only or role_id == "sop_context_retrieval"
                      else 0)
    if exposed_rounds == 0 and consumed_tool_rounds != 0:
        raise ValueError("non-retrieval phase cannot have owned source consumption")
    return {"remaining_model_calls": max_agent_calls - provider_calls,
            "maximum_tool_rounds": exposed_rounds,
            "consumed_tool_rounds": consumed_tool_rounds}
