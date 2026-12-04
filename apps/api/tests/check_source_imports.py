"""Read imports from source without loading the application or its providers."""

import ast
from functools import cache
from importlib.util import resolve_name
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src" / "incident_platform"
PACKAGE = "incident_platform"

CAMPAIGN = "incident_platform.experiments.commands.campaign"
CAMPAIGN_RUN = f"{CAMPAIGN}_run"
CAMPAIGN_REPORTS = f"{CAMPAIGN}_reports"
CAMPAIGN_MODULES = frozenset({CAMPAIGN, CAMPAIGN_RUN, CAMPAIGN_REPORTS,
                              f"{CAMPAIGN}_progress", f"{CAMPAIGN}_setup"})
DT_CASES = "incident_platform.experiments.inputs.digital_twin_cases"
MORE_DT_CASES = "incident_platform.experiments.inputs.more_digital_twin_cases"
DT_COMPARISON = "incident_platform.experiments.commands.compare_digital_twin"
REPORT_IMPORTS = {
    # The command loads reviewed results for its reports, after selecting the run.
    CAMPAIGN: frozenset({"incident_platform.evaluation.case_review_cli"}),
    CAMPAIGN_RUN: frozenset({"incident_platform.evaluation.response_review"}),
    CAMPAIGN_REPORTS: frozenset({
        "incident_platform.evaluation.case_answers",
        "incident_platform.evaluation.score_saved_runs",
        "incident_platform.evaluation.saved_run_coverage",
        "incident_platform.evaluation.metrics",
        "incident_platform.evaluation.review_claim_checks",
    }),
    # Only the Digital Twin comparison command uses this checked question set.
    DT_CASES: frozenset({"incident_platform.evaluation.time_digital_twin_queries"}),
}


@cache
def source_files() -> dict[str, ast.Module]:
    return {
        ".".join((PACKAGE, *path.relative_to(SOURCE_ROOT).with_suffix("").parts)): ast.parse(
            path.read_text(encoding="utf-8"), filename=str(path)
        )
        for path in SOURCE_ROOT.rglob("*.py")
    }


def is_in_package(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


def read_imports(module: str, *, include_type_imports: bool = True) -> set[str]:
    sources = source_files()
    found: set[str] = set()
    nodes = list(ast.walk(sources[module]))
    type_only = {
        nested
        for node in nodes
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"
        for statement in node.body
        for nested in ast.walk(statement)
    } if not include_type_imports else set()
    for node in nodes:
        if node in type_only:
            continue
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parent = node.module or ""
            if node.level:
                parent = resolve_name("." * node.level + parent, module.rpartition(".")[0])
            found.add(parent)
            # Catch `from package import module` as well as direct module imports.
            for alias in node.names:
                target = f"{parent}.{alias.name}"
                if target in sources or f"{target}.__init__" in sources:
                    found.add(target)
    return found


def check_report_imports(module: str) -> None:
    imports = read_imports(module)
    allowed = REPORT_IMPORTS.get(module, frozenset())
    report_imports = {name for name in imports if is_in_package(name, f"{PACKAGE}.evaluation")}
    assert report_imports <= allowed, (module, sorted(report_imports - allowed))
    command_imports = imports & {CAMPAIGN, DT_COMPARISON}
    if module not in CAMPAIGN_MODULES:
        command_imports |= imports & CAMPAIGN_MODULES
    assert not command_imports, (module, sorted(command_imports))
    if module not in {DT_COMPARISON, DT_CASES, MORE_DT_CASES}:
        assert not imports & {DT_CASES, MORE_DT_CASES}, module
