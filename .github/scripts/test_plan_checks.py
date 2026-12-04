"""Check that changed paths select the right jobs and that failed work blocks a PR."""

import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from plan_checks import (
    API_TESTS,
    DATABASE_TEST_DIR,
    JOBS,
    SOURCE,
    check_results,
    git,
    read_changed_paths,
    select_checks,
)


def enabled(plan_jobs: dict[str, str]) -> set[str]:
    return {job for job, reason in plan_jobs.items() if reason}


class PlanChecksTest(unittest.TestCase):
    def test_document_changes_skip_runtime_jobs(self) -> None:
        plan = select_checks([("M", "README.md")])
        self.assertEqual(set(), enabled(plan["jobs"]))
        self.assertEqual([], plan["backend_tests"])
        self.assertEqual([], plan["database_tests"])
        results = {job: "skipped" for job in JOBS} | {"plan": "success"}
        self.assertEqual([], check_results(plan, results))

    def test_api_changes_check_startup_and_evidence_in_the_backend_job(self) -> None:
        for path in ("main.py", "ingestion/api_router.py", "evidence/model.py"):
            with self.subTest(path=path):
                plan = select_checks([("M", SOURCE + path)])
                self.assertEqual({"backend", "database"}, enabled(plan["jobs"]))
                self.assertLessEqual(
                    {
                        f"{API_TESTS}api/test_health.py",
                        f"{API_TESTS}evidence/test_evidence_api.py",
                        f"{API_TESTS}evidence/test_evidence_ingestion.py",
                    },
                    set(plan["backend_tests"]),
                )

    def test_web_changes_select_the_web_build(self) -> None:
        plan = select_checks([("M", "apps/web/src/main.tsx")])
        self.assertEqual({"frontend"}, enabled(plan["jobs"]))

    def test_rename_keeps_both_paths_and_deleted_test_is_not_run(self) -> None:
        old_test = f"{API_TESTS}sop/test_old\tname.py"
        new_test = f"{API_TESTS}state/test_new\nname.py"
        deleted_path = f"{API_TESTS}output/test_deleted.py"
        with TemporaryDirectory() as temp, chdir(temp):
            git("init", "-q")
            git("config", "user.name", "CI Test")
            git("config", "user.email", "ci@example.invalid")
            for name in (old_test, deleted_path):
                path = Path(name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name, encoding="utf-8")
            git("add", ".")
            git("commit", "-qm", "Start with tests")
            Path(new_test).parent.mkdir(parents=True)
            git("mv", old_test, new_test)
            git("rm", "-q", deleted_path)
            git("commit", "-qm", "Move and remove tests")
            changes = read_changed_paths("HEAD^", "HEAD")
        self.assertCountEqual(changes, [("D", old_test), ("A", new_test), ("D", deleted_path)])
        plan = select_checks(changes)
        self.assertEqual({"backend", "database"}, enabled(plan["jobs"]))
        self.assertIn(new_test, plan["backend_tests"])
        self.assertIn(f"{API_TESTS}sop/test_sop_evaluator.py", plan["backend_tests"])
        self.assertIn(f"{API_TESTS}state/test_state_transition.py", plan["backend_tests"])
        self.assertNotIn(old_test, plan["backend_tests"])
        self.assertNotIn(deleted_path, plan["backend_tests"])

    def test_build_settings_and_unlisted_paths_select_each_job(self) -> None:
        paths = (".github/workflows/ci.yml", "Makefile", "tests/support/new_setup.py", "unknown")
        for path in paths:
            with self.subTest(path=path):
                plan = select_checks([("M", path)])
                self.assertEqual(set(JOBS), enabled(plan["jobs"]))
                self.assertNotIn(DATABASE_TEST_DIR, plan["database_tests"])

    def test_missing_diff_selects_every_focused_job(self) -> None:
        plan = select_checks([], diff_note="Git diff unavailable.")
        self.assertEqual(set(JOBS), enabled(plan["jobs"]))

    def test_focused_paths_exist_and_do_not_overlap(self) -> None:
        plan = select_checks([], diff_note="Check every focused path.")
        for path in plan["backend_tests"] + plan["database_tests"]:
            with self.subTest(path=path):
                self.assertTrue(Path(path.split("::", 1)[0]).is_file())
        self.assertFalse(set(plan["backend_tests"]) & set(plan["database_tests"]))

    def test_experiment_checks_include_model_paths_without_repeating_a_changed_test(self) -> None:
        modal_test = f"{API_TESTS}experiment_runs/run_settings/test_modal_raw_evidence_settings.py"
        plan = select_checks([("M", modal_test)])
        self.assertIn(modal_test, plan["backend_tests"])
        self.assertFalse(any(path.startswith(modal_test + "::") for path in plan["backend_tests"]))
        self.assertIn(
            f"{API_TESTS}inference/test_transformers_worker.py"
            "::test_model_installation_check_saves_invalid_output_and_unknown_cost",
            plan["backend_tests"],
        )
        self.assertIn(f"{DATABASE_TEST_DIR}test_raw_and_state_model_comparison.py", plan["database_tests"])

    def test_simulation_test_selects_backend(self) -> None:
        path = "tests/simulation/test_fan_commands.py"
        plan = select_checks([("M", path)])
        self.assertEqual(plan["backend_tests"], [path])
        self.assertFalse(plan["jobs"]["database"])
        self.assertFalse(plan["jobs"]["frontend"])

    def test_building_changes_select_focused_simulation_and_database_tests(self) -> None:
        plan = select_checks([
            ("M", "apps/api/src/incident_platform/buildings/simulation/collect_readings.py"),
            ("D", "tests/simulation/test_building_scene.py"),
        ])
        self.assertIn("tests/simulation/test_fan_commands.py", plan["backend_tests"])
        self.assertNotIn("tests/simulation/test_building_scene.py", plan["backend_tests"])
        self.assertEqual(plan["database_tests"], ["tests/database/test_building_observations.py"])
        self.assertFalse(plan["jobs"]["frontend"])

    def test_migration_selects_database_suite_once(self) -> None:
        plan = select_checks([("M", "apps/api/alembic/versions/new_table.py")])
        self.assertIn(DATABASE_TEST_DIR, plan["database_tests"])
        self.assertEqual(1, sum(path.startswith(DATABASE_TEST_DIR) for path in plan["database_tests"]))
        self.assertIn(f"{API_TESTS}persistence/test_migration_tables.py", plan["database_tests"])
        self.assertFalse(set(plan["backend_tests"]) & set(plan["database_tests"]))

    def test_planned_skips_pass_and_missing_or_failed_results_block(self) -> None:
        for path, selected_job in (
            ("apps/web/src/main.tsx", "frontend"),
            (f"{DATABASE_TEST_DIR}test_read_logs_with_access_rules.py", "database"),
        ):
            plan = select_checks([("M", path)])
            self.assertEqual({selected_job}, enabled(plan["jobs"]))
            results = {job: "skipped" for job in JOBS} | {selected_job: "success", "plan": "success"}
            self.assertEqual([], check_results(plan, results))
            for state in ("failure", "cancelled", "skipped", "missing"):
                with self.subTest(selected_job=selected_job, state=state):
                    self.assertTrue(check_results(plan, results | {selected_job: state}))
            self.assertTrue(check_results(plan, results | {"plan": "failure"}))
            del results[selected_job]
            self.assertTrue(check_results(plan, results))


if __name__ == "__main__":
    unittest.main()
