"""Optional observation hooks preserve actual native ingestion and stop on refusal."""

from dataclasses import replace

from test_neutral_benchmark import raw_environment, selected_config

from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_plan import FrozenBenchmarkPlan
from incident_platform.inference import FakeInferenceAdapter


async def test_original_raw_deliveries_reach_observer_before_any_provider(tmp_path):
    config, source = selected_config("B1")
    adapter = FakeInferenceAdapter([])
    installed, _ = raw_environment(config, adapter)
    observed = []

    def observe(context, selected, sink):
        assert selected == source
        assert not adapter.received

        class Observer:
            async def submit(self, submission):
                assert submission.run_id == context.run_id
                result = await sink.submit(submission)
                observed.append((submission, result))
                return result

        return Observer()

    installed = replace(installed, common=replace(installed.common, ingestion_sink=observe))
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    producer = OwnedBenchmarkProducer(
        plan, installed, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="observed-ingestion-fixture",
    )
    completed = await producer.execute()
    assert len(observed) == len(source.events)
    assert completed.verified.attempts[0].planned_scenario == source


async def test_observer_factory_refusal_never_falls_back_to_unobserved_ingestion(tmp_path):
    config, _source = selected_config("B1")
    adapter = FakeInferenceAdapter([])
    installed, _ = raw_environment(config, adapter)

    def refuse(_context, _source, _sink):
        raise ValueError("synthetic-original-case-mismatch")

    installed = replace(installed, common=replace(installed.common, ingestion_sink=refuse))
    plan = FrozenBenchmarkPlan(policy_version="neutral-owned-matrix-r1", configs=(config,))
    producer = OwnedBenchmarkProducer(
        plan, installed, authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles", owner_id="refused-ingestion-fixture",
    )
    # The native lifecycle may retain a failure or raise; neither may dispatch.
    try:
        completed = await producer.execute()
    except ValueError:
        pass
    else:
        assert completed.verified.attempts
        assert all(attempt.record.execution_status != "completed"
                   for attempt in completed.verified.attempts)
    assert not adapter.received
