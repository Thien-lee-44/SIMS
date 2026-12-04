"""Check that case answers only reach reports for finished runs."""

import ast

from check_source_imports import (
    CAMPAIGN_RUN,
    PACKAGE,
    check_report_imports,
    is_in_package,
    source_files,
)


def test_run_code_cannot_read_expected_answers_or_import_reports() -> None:
    evaluation = f"{PACKAGE}.evaluation"
    runtime_modules = {
        module: tree
        for module, tree in source_files().items()
        if not is_in_package(module, evaluation)
    }
    assert runtime_modules
    for module, tree in runtime_modules.items():
        check_report_imports(module)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not any(marker in node.value for marker in (
                    "expected_answers", "source_checked_answers",
                )), module


def _calls_named(tree: ast.AST, name: str) -> list[ast.Call]:
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
    ]


def test_campaign_uses_reviewed_answers_for_reports_only() -> None:
    command = source_files()[CAMPAIGN_RUN]
    final_run, = (
        node for node in command.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "run_campaign"
    )
    report, = (
        node for node in ast.walk(final_run)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "on_result"
    )
    run, = _calls_named(final_run, "run_selected_cases")
    callback, = (arg.value for arg in run.keywords if arg.arg == "on_result")
    assert isinstance(callback, ast.Name) and callback.id == report.name
    summary, = _calls_named(final_run, "summarize_baselines")
    score, = _calls_named(report, "decision_agreement_detail")
    assert summary.lineno > run.lineno
    # The checked answers may be loaded early. Only finished results use them.
    allowed_reads = {score.args[1], *(arg.value for arg in summary.keywords if arg.arg == "reviewed_answers")}
    actual_reads = {
        node for node in ast.walk(final_run)
        if isinstance(node, ast.Name) and node.id == "reviewed_answers" and isinstance(node.ctx, ast.Load)
    }
    assert len(allowed_reads) == 2
    assert actual_reads == allowed_reads
    reads_scores = {
        node for node in ast.walk(final_run)
        if isinstance(node, ast.Name) and node.id == "agreements" and isinstance(node.ctx, ast.Load)
    }
    # A score first becomes available when a run finishes.
    report_nodes = set(ast.walk(report))
    assert all(node in report_nodes or node.lineno > run.end_lineno for node in reads_scores)
