"""B3 production source must not depend on experiment-only verifier modules."""


def test_neutral_role_producer_imports_with_base_runtime() -> None:
    from incident_platform.persistence.neutral_role_producer import OwnedNeutralRoleProducer

    assert callable(OwnedNeutralRoleProducer._prepare_request)
