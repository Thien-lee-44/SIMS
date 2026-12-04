# Application documentation

## Setup and operation

- [Run SIMS and its checks](operations/run_sims.md): API, web app, operator access, PostgreSQL and CI.
- [Run a building exercise](operations/run_building_demo.md): building demo setup and operation.
- [Configure building analysis](operations/configure_building_analysis.md): environment and checked reading sources.
- [Check a building design and simulation](operations/check_building_simulation.md).
- [Prepare a building catalog](operations/prepare_building_catalog.md).
- [Inspect rooms and the fire demo](operations/inspect_rooms_and_fire_demo.md).
- [Check the building demo on screen](operations/check_building_demo_on_screen.md).
- [Building profiles](operations/vietnam_building_profiles.md).
- [Prepare building evaluation inputs](operations/prepare_building_evaluation.md).

## Technical and execution references

- [Architecture overview](architecture/overview.md).
- [PostgreSQL and operational logs](architecture/save_incident_history.md).
- [Evidence records](architecture/evidence_records.md), [incident state](architecture/incident_state.md), [state changes](architecture/state_changes.md).
- [Digital Twin data](architecture/digital_twin_data.md), [procedure rules](architecture/procedure_rules.md), [structured output](architecture/output_fields.md).
- [Model calls](architecture/model_calls.md).
- [Run guides](run_guides/): configuration and commands for existing executable workflows.
- [Saved-run checks and scoring](evaluation/): offline evaluation commands and references.

## Benchmark execution guides

- [Benchmark quickstart](run_guides/run_benchmarks.md): commands, dependencies, offline checks and external prerequisites.

- [AppleWorm comparisons](run_guides/run_appleworm.md): generate inputs, run methods and planning-depth checks.
- [Digital Twin comparison](run_guides/run_digital_twin.md): setup, offline checks and execution.
- [Native SIMS B1–B3 benchmark](../evaluation/b123_benchmark/README.md): setup and preflight.
- [Independent incident architecture benchmark](../evaluation/incident_architecture_benchmark/README.md): execution and offline tests.
- [Interactive incident benchmark](../evaluation/incident_interaction_benchmark/README.md): fixed-reply checks and study setup.
