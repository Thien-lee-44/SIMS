"""Pairing must not describe differing or unknown defaults as a matched run."""

from types import SimpleNamespace
from typing import cast

from incident_platform.experiments.dev30_cli import _matched_default_summary
from incident_platform.experiments.observed_native_archive import ObservedNativeAttempt
from incident_platform.inference.model import EffectiveSetting


def test_provider_default_pair_summary_excludes_observed_drift_and_unknowns() -> None:
    def attempt(case: str, condition: str, top_p: float | None) -> ObservedNativeAttempt:
        settings = (
            EffectiveSetting(name="temperature", requested=None, effective=0.2, status="applied", reason=None),
            EffectiveSetting(name="top_p", requested=None, effective=top_p,
                             status="applied" if top_p is not None else "not_requested", reason=None),
        )
        return cast(ObservedNativeAttempt, SimpleNamespace(
            record=SimpleNamespace(configuration="B1", scenario_instance_id=case, scenario_version="r1",
                                   repetition_index=1, dt_condition=condition, run_id=f"{case}-{condition}"),
            calls=(SimpleNamespace(result=SimpleNamespace(adapter_invoked=True, effective_settings=settings)),),
        ))

    attempts = (
        attempt("match", "on", 0.8), attempt("match", "off", 0.8),
        attempt("different", "on", 0.3), attempt("different", "off", 0.8),
        attempt("unknown", "on", None), attempt("unknown", "off", 0.8),
    )
    scores = {a.record.run_id: (float(a.record.dt_condition == "on"), False) for a in attempts}
    b1, *_ = _matched_default_summary(attempts, scores)
    assert b1 == {
        "baseline": "B1", "scored_pairs": 1, "excluded_different_observed_defaults": 1,
        "excluded_unreported_defaults": 1, "dt_on_accuracy": 1.0, "dt_off_accuracy": 0.0,
    }
