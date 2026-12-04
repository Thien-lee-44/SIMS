"""Run typed, pure checks in the order set by the caller."""

from collections.abc import Callable, Sequence

type Rule[Value, Context, Issue] = Callable[[Value, Context], Sequence[Issue]]
type RulePipeline[Value, Context, Issue] = Callable[[Value, Context], tuple[Issue, ...]]


def build_rule_pipeline[Value, Context, Issue](
    *rules: Rule[Value, Context, Issue], stop_on_error: bool
) -> RulePipeline[Value, Context, Issue]:
    """Assemble checks that collect issues, or return the first failed rule's issues."""

    def check(value: Value, context: Context) -> tuple[Issue, ...]:
        issues: list[Issue] = []
        for rule in rules:
            found = rule(value, context)
            if found and stop_on_error:
                return tuple(found)
            issues.extend(found)
        return tuple(issues)

    return check
