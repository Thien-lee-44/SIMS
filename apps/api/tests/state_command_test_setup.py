"""Provide in-memory storage for state change tests."""


import rfc8785
from sop_evaluation_test_setup import History, setup
from test_raw_evidence_runs import environment
from test_raw_evidence_workflow import ProcedureSampleReplies
from test_shared_output_acceptance import raw_setup
from test_tool_changes_to_incident_state import SourceCommandTestStore
from tool_call_test_setup import configured

from incident_platform.contracts.baselines import B2
from incident_platform.contracts.source_operations import CHECK_SOP
from incident_platform.evidence.loader import dump_evidence
from incident_platform.experiments.inputs.tool_run_hashes import (
    hash_tool_comparison_settings,
    hash_tool_run_config,
)
from incident_platform.experiments.runs.run_tool_cases import CommonAttemptEnvironment
from incident_platform.experiments.storage.output_run_records import SourceToolRunSettings
from incident_platform.persistence.associations import AcceptedAuditArtifact, artifact_identity
from incident_platform.persistence.errors import SOURCE_READ_RECORD_MISMATCH
from incident_platform.persistence.observation_records import SourceObservationReceipt
from incident_platform.persistence.observation_view import VerifiedObservationView
from incident_platform.persistence.observations import SourceObservationStore
from incident_platform.sop.evaluation_sources import EvaluationInput, EvidenceSourceRef
from incident_platform.sop.evaluator import evaluate_sop, recompute_sop_evaluation
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.json_bytes import incident_state_json_bytes
from incident_platform.tools.select_source_reads import SelectedSourceReads
from incident_platform.tools.state_source_tools import (
    StateToolApplication,
    StateToolSources,
)


def setup_state_commands():
    config, _ = configured(B2)
    document = config.model_dump(mode="json")
    for limits in (document["common_factors"]["inference"]["limits"], document["common_factors"]["resources"]["inference_limits"]):
        limits["max_input_chars"] = 100_000
    config = SourceToolRunSettings.model_validate(document)
    document["config_hash"] = hash_tool_run_config(config).model_dump(mode="json")
    document["comparison_inputs_hash"] = hash_tool_comparison_settings(config).model_dump(mode="json")
    config = SourceToolRunSettings.model_validate(document)
    sources, _state, original_selection = setup([])

    class Store(SourceCommandTestStore):
        async def save_source_tool_change(self, expected, delta, *, observation_receipt_id,
                                                 receipt_id, operation):
            from incident_platform.persistence.tool_commands import (
                apply_tool_state_change,
                tool_change_cause,
            )
            produced = observations.records[observation_receipt_id]
            assert produced.basis == expected
            assert delta.cause == tool_change_cause(produced.receipt_id, operation)
            apply_tool_state_change(await self.state_at(expected), delta, produced.artifact,
                                   operation, reader=sources, context_service=None)
            receipt = await self.commit_delta(expected, delta, receipt_id=receipt_id)
            self.audit[receipt_id] = AcceptedAuditArtifact(receipt, produced.artifact, produced.reference)
            sources.history = History(tuple(a.artifact for a in self.audit.values()))
            if self.loss == "unknown":
                from incident_platform.persistence import CommitOutcomeUnknown
                raise CommitOutcomeUnknown()
            if self.loss == "cancel":
                import asyncio
                raise asyncio.CancelledError()
            return receipt

        async def read_saved_tool_result(self, receipt_id):
            from incident_platform.persistence.tool_commands import _check_saved_tool_result
            receipt = self.receipts[receipt_id]
            audit = self.audit[receipt_id]
            produced = next((r for r in observations.records.values()
                if artifact_identity(r.artifact)[0] == artifact_identity(audit.artifact)[0]), None)
            if produced is None:
                from incident_platform.persistence import PersistenceError
                raise PersistenceError(SOURCE_READ_RECORD_MISMATCH, "the saved source read could not be found")
            return _check_saved_tool_result(receipt, audit.artifact, produced,
                                      await self.state_at(receipt.before), await self.state_at(receipt.after))

    store = Store()

    class Observations(SourceObservationStore):
        def __init__(self):
            self.records = {}
            self.production_error = None

        async def receipt(self, identity):
            return self.records.get(identity)

        async def observe_sop(self, identity, evaluation_id, selection):
            artifact = evaluate_sop(evaluation_id, selection, saved_state=await store.state_at(selection.state),
                                    source_reader=sources)
            _, reference, basis = artifact_identity(artifact)
            receipt = SourceObservationReceipt(identity, basis, reference, artifact, rfc8785.dumps({
                "operation": CHECK_SOP, "evaluation_id": evaluation_id,
                "input": selection.model_dump(mode="json"), "resolver_id": sources.resolver_id,
                "source_rules": sources.source_rules}))
            self.records[identity] = receipt
            if self.production_error is not None:
                raise self.production_error
            return receipt

        async def load_verified_view(self, receipt_ids, basis, *, position):
            if position == "current":
                assert bind_incident_state(await store.current_state(basis.run_id, basis.incident_id)) == basis
            state = await store.state_at(basis)
            receipts = tuple(self.records[i] for i in receipt_ids)
            for receipt in receipts:
                assert receipt.basis == basis
                recompute_sop_evaluation(receipt.artifact, saved_state=state, source_reader=sources)
            return VerifiedObservationView(receipts=receipts, basis=basis, state=incident_state_json_bytes(state),
                map_bytes_by_revision={}, readers=(), position=position, policy=None, clock=lambda: "unused", new_context_id=lambda: "unused")

    observations = Observations()
    adapter = ProcedureSampleReplies()
    base = environment(adapter)
    _raw, _output, _context, acceptance, assessor = raw_setup()
    assessor.status = "uncertain"

    async def factory(context, session, trace):
        async def select(state, contexts):
            records = []
            for ref in state.evidence_refs:
                accepted = await store.evidence(ref.run_id, ref.evidence_id)
                assert accepted is not None
                records.append(accepted.record)
                sources.records[(state.run_id, ref.evidence_id)] = rfc8785.dumps(dump_evidence(accepted.record))
            value = original_selection.model_dump(mode="json")
            value["state"] = bind_incident_state(state).model_dump(mode="json")
            open_ids = {item.missing_information_id for item in state.mandatory_missing_information}
            for item in value["item_bindings"]:
                if item["missing_information_id"] in open_ids:
                    prior = next(audit for audit in reversed(tuple(store.audit.values()))
                        if any(binding.requirement_ref.model_dump(mode="json") == item["requirement_ref"]
                               and binding.missing_information_id == item["missing_information_id"]
                               for binding in audit.artifact.input.item_bindings))
                    item.update(kind="existing", prior_evaluation=prior.reference.model_dump(mode="json"))
            value["evidence_sources"] = [EvidenceSourceRef(schema_id=e.schema_id,
                run_id=state.run_id, evidence_id=e.evidence_id).model_dump(mode="json") for e in records]
            return StateToolSources(sources, {"sop-main": EvaluationInput.model_validate(value)}, None, {}, lambda _: None)
        return StateToolApplication(session=session, sources=select, observations=observations,
            read_selection=SelectedSourceReads(observations), acceptance=acceptance,
            new_id=base.new_id, clock=lambda: base.clock().isoformat(), trace=trace)

    def no_raw(*args):
        raise AssertionError("State path cannot use raw source application")

    env = CommonAttemptEnvironment(base.catalog, lambda: adapter, no_raw, factory, store,
        base.replay_origin, base.new_id, base.clock, base.monotonic)
    return config, env, adapter, store, observations, assessor
