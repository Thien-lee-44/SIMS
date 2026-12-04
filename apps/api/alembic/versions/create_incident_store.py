"""Create the current incident store in an empty PostgreSQL schema."""

from sqlalchemy import text

from alembic import op

revision = "create_incident_store"
down_revision = None
branch_labels = None
depends_on = None

_BASE_FUNCTIONS = (
    """CREATE FUNCTION {schema}.fold_guide_words(source text) RETURNS text
    LANGUAGE sql IMMUTABLE PARALLEL SAFE
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
            SELECT translate(lower(normalize(source)), 'àảãáạăằẳẵắặâầẩẫấậèẻẽéẹêềểễếệìỉĩíịòỏõóọôồổỗốộơờởỡớợùủũúụưừửữứựỳỷỹýỵđ', 'aaaaaaaaaaaaaaaaaeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyyd')
        $$""",
    """CREATE FUNCTION {schema}.hash_guide_body(body text) RETURNS text
    LANGUAGE sql IMMUTABLE PARALLEL SAFE
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
            SELECT encode(sha256(convert_to(body, 'UTF8')), 'hex')
        $$""",
    """CREATE FUNCTION {schema}.reject_immutable_history() RETURNS trigger
    LANGUAGE plpgsql
    AS $$ BEGIN RAISE EXCEPTION 'immutable history cannot be mutated' USING ERRCODE = '55000'; END; $$""",
)


_TABLES = (
    ("accepted_delta_artifacts", """(
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    accepted_state_version bigint NOT NULL,
    input_state_version bigint NOT NULL,
    schema_id character varying(128) NOT NULL,
    native_id character varying(128) NOT NULL,
    hash_value character varying(64) NOT NULL,
    hash_algorithm character varying(128) NOT NULL,
    json_format character varying(128) NOT NULL,
    hash_fields character varying(128) NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT accepted_artifact_family
        CHECK (((schema_id)::text = ANY ((ARRAY['sop_evaluation'::character varying,
        'dt_context'::character varying])::text[]))),
    CONSTRAINT accepted_artifact_position CHECK ((accepted_state_version = (input_state_version + 1)))
)"""),
    ("accepted_sop_item_bindings", """(
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    accepted_state_version bigint NOT NULL,
    schema_id character varying(128) NOT NULL,
    sop_id character varying(128) NOT NULL,
    step_set character varying(128) NOT NULL,
    step_id character varying(128) NOT NULL,
    requirement_id character varying(128) NOT NULL,
    missing_information_id character varying(128) NOT NULL,
    CONSTRAINT sop_binding_family CHECK (((schema_id)::text = 'sop_evaluation'::text))
)"""),
    ("app_log_scope_access", """(
    login_name name NOT NULL,
    scope_id character varying(128) NOT NULL,
    access_kind text NOT NULL,
    CONSTRAINT app_log_scope_access_access_kind_check CHECK ((access_kind = ANY (ARRAY['read'::text, 'write'::text, 'clean'::text]))),
    CONSTRAINT app_log_scope_access_scope_id_check CHECK ((length((scope_id)::text) > 0))
)"""),
    ("app_logs", """(
    event_id uuid NOT NULL,
    scope_id character varying(128) NOT NULL,
    logged_at timestamp with time zone NOT NULL,
    saved_at timestamp with time zone DEFAULT now() NOT NULL,
    level smallint NOT NULL,
    event_name character varying(64) NOT NULL,
    module_name character varying(64) NOT NULL,
    stage character varying(32) NOT NULL,
    run_id character varying(128),
    incident_id character varying(128),
    trace_id character varying(128),
    span_id character varying(128),
    duration_ms bigint,
    error_code character varying(64),
    reason_code character varying(64),
    result character varying(32),
    source_kind character varying(24),
    route_choice character varying(32),
    route_name character varying(32),
    state_version bigint,
    http_status smallint,
    provider_status smallint,
    headers_seen boolean,
    call_count bigint,
    item_count bigint,
    CONSTRAINT app_logs_call_count_check CHECK ((call_count >= 0)),
    CONSTRAINT app_logs_check CHECK (((span_id IS NULL) OR (trace_id IS NOT NULL))),
    CONSTRAINT app_logs_check1 CHECK (((headers_seen IS TRUE) = (provider_status IS NOT NULL))),
    CONSTRAINT app_logs_check2 CHECK (((headers_seen IS NULL) OR ((stage)::text = 'model'::text))),
    CONSTRAINT app_logs_check3 CHECK (((http_status IS NULL) OR ((stage)::text = 'request'::text))),
    CONSTRAINT app_logs_duration_ms_check CHECK ((duration_ms >= 0)),
    CONSTRAINT app_logs_http_status_check CHECK (((http_status >= 100) AND (http_status <= 599))),
    CONSTRAINT app_logs_item_count_check CHECK ((item_count >= 0)),
    CONSTRAINT app_logs_level_check CHECK ((level = ANY (ARRAY[10, 20, 30, 40]))),
    CONSTRAINT app_logs_logged_at_check CHECK (isfinite(logged_at)),
    CONSTRAINT app_logs_provider_status_check CHECK (((provider_status >= 100) AND (provider_status <= 599))),
    CONSTRAINT app_logs_scope_id_check CHECK ((length((scope_id)::text) > 0)),
    CONSTRAINT app_logs_source_kind_check
        CHECK (((source_kind)::text = ANY ((ARRAY['digital_twin'::character varying,
        'sop'::character varying,
        'evidence'::character varying])::text[]))),
    CONSTRAINT app_logs_state_version_check CHECK ((state_version >= 0))
)"""),
    ("stored_evidence", """(
    run_id character varying(128) NOT NULL,
    evidence_id character varying(128) NOT NULL,
    identity text NOT NULL,
    delivery bytea NOT NULL,
    delivery_sha256 character varying(64) NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL
)"""),
    ("commit_receipts", """(
    receipt_id character varying(128) NOT NULL,
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    to_state_version bigint NOT NULL,
    delta_id character varying(128) NOT NULL
)"""),
    ("guidance_access", """(
    login_name name NOT NULL,
    site_id character varying(128) NOT NULL,
    scope_id character varying(128) NOT NULL,
    access_kind text NOT NULL,
    CONSTRAINT guidance_access_access_kind_check CHECK ((access_kind = ANY (ARRAY['read'::text, 'write'::text, 'approve'::text])))
)"""),
    ("guidance_notes", """(
    receipt_id character varying(128) NOT NULL,
    site_id character varying(128) NOT NULL,
    scope_id character varying(128) NOT NULL,
    state_hash character varying(64) NOT NULL,
    policy_id character varying(128) NOT NULL,
    status text NOT NULL,
    passage_id character varying(128),
    document_revision character varying(128),
    body_hash character varying(64),
    document_id character varying(128),
    section_id character varying(128),
    approved_by character varying(128),
    note_format text,
    CONSTRAINT guidance_notes_check
        CHECK ((((status = 'ready'::text)
        AND (passage_id IS NOT NULL)
        AND (document_revision IS NOT NULL)
        AND (body_hash IS NOT NULL)
        AND (note_format IS NOT NULL)
        AND (document_id IS NOT NULL)
        AND (section_id IS NOT NULL)
        AND (approved_by IS NOT NULL))
        OR ((status <> 'ready'::text)
        AND (passage_id IS NULL)
        AND (document_revision IS NULL)
        AND (body_hash IS NULL)
        AND (note_format IS NULL)
        AND (document_id IS NULL)
        AND (section_id IS NULL)
        AND (approved_by IS NULL)))),
    CONSTRAINT guidance_notes_note_format_check CHECK ((note_format = ANY (ARRAY['check_with_staff'::text, 'add_to_review'::text]))),
    CONSTRAINT guidance_notes_status_check CHECK ((status = ANY (ARRAY['reserved'::text, 'ready'::text, 'unavailable'::text])))
)"""),
    ("guidance_service_scopes", """(
    service_id character varying(128) NOT NULL,
    site_id character varying(128) NOT NULL,
    scope_id character varying(128) NOT NULL
)"""),
    ("guidance_passages", """(
    site_id character varying(128) NOT NULL,
    scope_id character varying(128) NOT NULL,
    passage_id character varying(128) NOT NULL,
    document_id character varying(128) NOT NULL,
    section_id character varying(128) NOT NULL,
    document_revision character varying(128) NOT NULL,
    sop_id character varying(128) NOT NULL,
    step_set character varying(128) NOT NULL,
    need text NOT NULL,
    approved_by character varying(128) NOT NULL,
    approved_at timestamp with time zone NOT NULL,
    expires_at timestamp with time zone NOT NULL,
    withdrawn_at timestamp with time zone,
    body text NOT NULL,
    body_hash text GENERATED ALWAYS AS ({schema}.hash_guide_body(body)) STORED,
    search_words tsvector GENERATED ALWAYS AS (to_tsvector('simple'::regconfig, {schema}.fold_guide_words(body))) STORED,
    CONSTRAINT guidance_passages_body_check CHECK (((octet_length(body) >= 1) AND (octet_length(body) <= 4096))),
    CONSTRAINT guidance_passages_check
        CHECK ((isfinite(approved_at)
        AND isfinite(expires_at)
        AND (approved_at < expires_at)
        AND ((withdrawn_at IS NULL)
        OR isfinite(withdrawn_at)))),
    CONSTRAINT guidance_passages_need_check CHECK ((need = ANY (ARRAY['missing-information'::text, 'unverified-claim'::text])))
)"""),
    ("incident_heads", """(
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    state_version bigint NOT NULL
)"""),
    ("operator_decision_refs", """(
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    to_state_version bigint NOT NULL,
    decision_id character varying(128) NOT NULL,
    actor_id character varying(128) NOT NULL
)"""),
    ("retained_artifacts", """(
    artifact_id character varying(128) NOT NULL,
    run_id character varying(128),
    schema_id character varying(128) NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT current_output_kind CHECK (((schema_id)::text <> 'structured_output'::text)),
    CONSTRAINT current_run_formats
        CHECK (((schema_id)::text <> ALL ((ARRAY['experiment_config'::character varying,
        'run_record'::character varying,
        'export_manifest'::character varying])::text[]))),
    CONSTRAINT current_trace_kind CHECK (((schema_id)::text <> 'trace_record'::text))
)"""),
    ("role_episode_events", """(
    execution_id character varying(128) NOT NULL,
    sequence bigint NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT role_episode_sequence_nonnegative CHECK ((sequence >= 0)),
    CONSTRAINT role_record_without_format_number CHECK ((NOT ((convert_from(document, 'UTF8'::name))::jsonb ? 'schema_version'::text)))
)"""),
    ("role_episode_executions", """(
    execution_id character varying(128) NOT NULL,
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    state_version bigint NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT role_record_without_format_number CHECK ((NOT ((convert_from(document, 'UTF8'::name))::jsonb ? 'schema_version'::text)))
)"""),
    ("role_run_events", """(
    execution_id character varying(128) NOT NULL,
    sequence bigint NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT role_run_sequence_nonnegative CHECK ((sequence >= 0))
)"""),
    ("role_runs", """(
    execution_id character varying(128) NOT NULL,
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    state_version bigint NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL
)"""),
    ("role_completion_intents", """(
    command_id character varying(128) NOT NULL,
    execution_id character varying(128) NOT NULL,
    completion_sequence bigint NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT role_completion_execution_identity CHECK (((command_id)::text = (execution_id)::text))
)"""),
    ("saved_incident_states", """(
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    saved_state_id character varying(128) NOT NULL,
    state_version bigint NOT NULL,
    saved_state_hash character varying(64) NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL
)"""),
    ("source_dependency_refresh_events", """(
    refresh_id character varying(128) NOT NULL,
    sequence bigint NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT dependency_refresh_sequence_nonnegative CHECK ((sequence >= 0))
)"""),
    ("source_dependency_refreshes", """(
    refresh_id character varying(128) NOT NULL,
    parent_reader_id character varying(128) NOT NULL,
    parent_id character varying(128) NOT NULL,
    original_sop_receipt_id character varying(128) NOT NULL,
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    state_version bigint NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL
)"""),
    ("source_observations", """(
    receipt_id character varying(128) NOT NULL,
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    state_version bigint NOT NULL,
    state_hash character varying(64) NOT NULL,
    schema_id character varying(128) NOT NULL,
    native_id character varying(128) NOT NULL,
    hash_value character varying(64) NOT NULL,
    hash_algorithm character varying(128) NOT NULL,
    json_format character varying(128) NOT NULL,
    hash_fields character varying(128) NOT NULL,
    request_document bytea NOT NULL,
    request_sha256 character varying(64) NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT source_observation_kind
        CHECK (((schema_id)::text = ANY ((ARRAY['sop_evaluation'::character varying,
        'dt_context'::character varying])::text[])))
)"""),
    ("source_versions", """(
    schema_id character varying(128) NOT NULL,
    source_id character varying(128) NOT NULL,
    data_version character varying(128) NOT NULL,
    artifact_id character varying(128) NOT NULL,
    CONSTRAINT controlled_source_family
        CHECK (((schema_id)::text = ANY ((ARRAY['sop_definition'::character varying,
        'building_map'::character varying])::text[])))
)"""),
    ("state_deltas", """(
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    to_state_version bigint NOT NULL,
    from_state_version bigint NOT NULL,
    delta_id character varying(128) NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT adjacent_delta_versions CHECK (((to_state_version = (from_state_version + 1)) AND (from_state_version >= 0)))
)"""),
    ("state_evidence_refs", """(
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    state_version bigint NOT NULL,
    evidence_id character varying(128) NOT NULL
)"""),
    ("state_source_refs", """(
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    state_version bigint NOT NULL,
    schema_id character varying(128) NOT NULL,
    source_id character varying(128) NOT NULL,
    data_version character varying(128) NOT NULL
)"""),
    ("state_versions", """(
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    state_version bigint NOT NULL,
    producing_delta_id character varying(128),
    state_hash character varying(64) NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT state_version_origin
        CHECK ((((state_version = 0)
        AND (producing_delta_id IS NULL))
        OR ((state_version > 0)
        AND (producing_delta_id IS NOT NULL)))),
    CONSTRAINT state_version_range CHECK (((state_version >= 0) AND (state_version <= '9007199254740991'::bigint)))
)"""),
    ("decision_commands", """(
    command_id character varying(128) NOT NULL,
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    state_version bigint NOT NULL,
    created_at character varying(32) NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT decision_record_kind
        CHECK (COALESCE(convert_from(document, 'UTF8')::jsonb ->> 'schema_id' IN (
            'decision_request', 'run_completion_request',
            'policy_handoff_command', 'policy_operator_request'
        ), false)),
    CONSTRAINT decision_record_without_format_number
        CHECK (NOT (convert_from(document, 'UTF8')::jsonb ? 'schema_version'))
)"""),
    ("decision_outbox", """(
    event_id character varying(128) NOT NULL,
    command_id character varying(128) NOT NULL,
    run_id character varying(128) NOT NULL,
    incident_id character varying(128) NOT NULL,
    state_version bigint NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT decision_record_kind
        CHECK (COALESCE(convert_from(document, 'UTF8')::jsonb ->> 'schema_id' IN (
            'decision_event', 'run_completion_event',
            'policy_handoff_outbox', 'policy_operator_outbox'
        ), false)),
    CONSTRAINT decision_record_without_format_number
        CHECK (NOT (convert_from(document, 'UTF8')::jsonb ? 'schema_version'))
)"""),
    ("decision_outcomes", """(
    command_id character varying(128) NOT NULL,
    disposition character varying(128) NOT NULL,
    receipt_id character varying(128),
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT decision_record_kind
        CHECK (COALESCE(convert_from(document, 'UTF8')::jsonb ->> 'schema_id' IN (
            'decision_result', 'run_completion_result',
            'policy_handoff_outcome', 'policy_operator_outcome'
        ), false)),
    CONSTRAINT decision_record_without_format_number
        CHECK (NOT (convert_from(document, 'UTF8')::jsonb ? 'schema_version')),
    CONSTRAINT decision_outcome_kind
        CHECK (((disposition)::text = ANY ((ARRAY['committed'::character varying,
        'not_finished'::character varying,
        'failed'::character varying,
        'cancelled'::character varying])::text[]))),
    CONSTRAINT decision_outcome_receipt CHECK ((((disposition)::text = 'committed'::text) = (receipt_id IS NOT NULL)))
)"""),
    ("decision_preparations", """(
    command_id character varying(128) NOT NULL,
    document bytea NOT NULL,
    storage_sha256 character varying(64) NOT NULL,
    CONSTRAINT decision_record_kind
        CHECK (COALESCE(convert_from(document, 'UTF8')::jsonb ->> 'schema_id' IN (
            'prepared_decision', 'prepared_run_completion',
            'policy_handoff_preparation', 'policy_operator_preparation'
        ), false)),
    CONSTRAINT decision_record_without_format_number
        CHECK (NOT (convert_from(document, 'UTF8')::jsonb ? 'schema_version'))
)"""),
)


_ACCESS_FUNCTIONS = (
    """CREATE FUNCTION {schema}.can_use_guidance(site text, scope text, kinds text[]) RETURNS boolean
    LANGUAGE sql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
            SELECT EXISTS (
                SELECT 1 FROM {schema}.guidance_access
                WHERE login_name = session_user
                  AND site_id = site AND scope_id = scope AND access_kind = ANY (kinds)
            )
        $$""",
    """CREATE FUNCTION {schema}.can_use_log_scope(request_scope text, request_access text) RETURNS boolean
    LANGUAGE sql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
            SELECT EXISTS (
                SELECT 1 FROM {schema}.app_log_scope_access
                WHERE login_name = session_user
                  AND scope_id = request_scope
                  AND access_kind = request_access
            )
        $$""",
    """CREATE FUNCTION {schema}.read_guidance_handoff(receipt text, site text, scope text)
    RETURNS TABLE (
        service_id text, run_id text, incident_id text, state_version bigint, state_hash text,
        missing_information boolean, unverified_claim boolean
    )
    LANGUAGE sql STABLE SECURITY DEFINER
    SET search_path TO 'pg_catalog', 'pg_temp'
    AS $$
            SELECT g.service_id::text, r.run_id::text, r.incident_id::text, v.state_version,
                v.state_hash::text,
                jsonb_array_length(saved.state->'final_decision'->'mandatory_missing_information_ids') > 0,
                jsonb_array_length(saved.state->'final_decision'->'unverified_claim_ids') > 0
            FROM {schema}.decision_outcomes AS o
            JOIN {schema}.decision_commands AS c ON c.command_id = o.command_id
            JOIN {schema}.commit_receipts AS r ON r.receipt_id = o.receipt_id
                AND r.run_id = c.run_id AND r.incident_id = c.incident_id
                AND r.to_state_version = c.state_version + 1 AND r.delta_id = c.command_id
            JOIN {schema}.incident_heads AS h ON h.run_id = r.run_id AND h.incident_id = r.incident_id
                AND h.state_version = r.to_state_version
            JOIN {schema}.state_versions AS v ON v.run_id = h.run_id AND v.incident_id = h.incident_id
                AND v.state_version = h.state_version
            CROSS JOIN LATERAL (SELECT
                convert_from(c.document, 'UTF8')::jsonb AS command,
                convert_from(o.document, 'UTF8')::jsonb AS outcome,
                convert_from(v.document, 'UTF8')::jsonb AS state
            ) AS saved
            JOIN {schema}.guidance_service_scopes AS g ON g.service_id = saved.command->>'service_id'
            WHERE o.command_id = receipt AND o.disposition = 'committed'
                AND g.site_id = site AND g.scope_id = scope
                AND {schema}.can_use_guidance(site, scope, ARRAY['read', 'write'])
                AND encode(sha256(c.document), 'hex') = c.storage_sha256
                AND encode(sha256(o.document), 'hex') = o.storage_sha256
                AND encode(sha256(v.document), 'hex') = v.state_hash
                AND saved.command->>'schema_id' = 'run_completion_request'
                AND NOT (saved.command ? 'schema_version')
                AND saved.command->>'command_id' = receipt
                AND saved.outcome->>'schema_id' = 'run_completion_result'
                AND NOT (saved.outcome ? 'schema_version')
                AND saved.outcome->>'command_id' = receipt
                AND saved.outcome->>'disposition' = 'committed'
                AND saved.outcome->'request_hash'->>'value' = c.storage_sha256
                AND saved.outcome->'state' = saved.state
                AND saved.state->'active_basis' = saved.command->'before'
                AND saved.state->'final_decision'->>'outcome' = 'human_handoff'
        $$""",
)


_INDEXES = (
    """CREATE INDEX app_logs_problem_time ON {schema}.app_logs USING btree (scope_id, logged_at DESC, event_id DESC) WHERE (level >= 30)""",
    """CREATE INDEX app_logs_run_time ON {schema}.app_logs USING btree (scope_id, run_id, logged_at DESC, event_id DESC) WHERE (run_id IS NOT NULL)""",
    """CREATE INDEX app_logs_saved_time ON {schema}.app_logs USING btree (scope_id, saved_at)""",
    """CREATE INDEX guidance_passage_scope ON {schema}.guidance_passages USING btree (site_id, scope_id, sop_id, step_set, need, expires_at)""",
    """CREATE INDEX guidance_passage_words ON {schema}.guidance_passages USING gin (search_words)""",
    """CREATE INDEX sop_missing_history ON {schema}.accepted_sop_item_bindings
    USING btree (run_id, incident_id, missing_information_id, accepted_state_version)""",
    """CREATE INDEX sop_requirement_history ON {schema}.accepted_sop_item_bindings
    USING btree (run_id, incident_id, sop_id, step_set, step_id, requirement_id, accepted_state_version)""",
)


_CONSTRAINTS = (
    """ALTER TABLE ONLY {schema}.accepted_delta_artifacts
    ADD CONSTRAINT accepted_delta_artifacts_pkey PRIMARY KEY (run_id, incident_id, accepted_state_version)""",
    """ALTER TABLE ONLY {schema}.accepted_delta_artifacts
    ADD CONSTRAINT accepted_family UNIQUE (run_id, incident_id, accepted_state_version, schema_id)""",
    """ALTER TABLE ONLY {schema}.accepted_delta_artifacts
    ADD CONSTRAINT accepted_native_identity UNIQUE (run_id, incident_id, schema_id, native_id)""",
    """ALTER TABLE ONLY {schema}.accepted_sop_item_bindings
    ADD CONSTRAINT accepted_sop_item_bindings_pkey PRIMARY KEY (run_id, incident_id, accepted_state_version, sop_id, step_set, step_id, requirement_id)""",
    """ALTER TABLE ONLY {schema}.accepted_sop_item_bindings
    ADD CONSTRAINT accepted_sop_item_bindings_run_id_incident_id_accepted_stat_key UNIQUE (run_id, incident_id, accepted_state_version, missing_information_id)""",
    """ALTER TABLE ONLY {schema}.app_log_scope_access
    ADD CONSTRAINT app_log_scope_access_pkey PRIMARY KEY (login_name, scope_id, access_kind)""",
    """ALTER TABLE ONLY {schema}.app_logs
    ADD CONSTRAINT app_logs_pkey PRIMARY KEY (event_id)""",
    """ALTER TABLE ONLY {schema}.stored_evidence
    ADD CONSTRAINT stored_evidence_pkey PRIMARY KEY (run_id, evidence_id)""",
    """ALTER TABLE ONLY {schema}.commit_receipts
    ADD CONSTRAINT commit_receipts_pkey PRIMARY KEY (receipt_id)""",
    """ALTER TABLE ONLY {schema}.guidance_access
    ADD CONSTRAINT guidance_access_pkey PRIMARY KEY (login_name, site_id, scope_id, access_kind)""",
    """ALTER TABLE ONLY {schema}.guidance_notes
    ADD CONSTRAINT guidance_notes_pkey PRIMARY KEY (receipt_id, site_id, scope_id, state_hash, policy_id)""",
    """ALTER TABLE ONLY {schema}.guidance_service_scopes
    ADD CONSTRAINT guidance_service_scopes_pkey PRIMARY KEY (service_id)""",
    """ALTER TABLE ONLY {schema}.guidance_passages
    ADD CONSTRAINT guidance_passages_pkey PRIMARY KEY (site_id, scope_id, passage_id, document_revision)""",
    """ALTER TABLE ONLY {schema}.incident_heads
    ADD CONSTRAINT incident_heads_pkey PRIMARY KEY (run_id, incident_id)""",
    """ALTER TABLE ONLY {schema}.source_dependency_refreshes
    ADD CONSTRAINT one_refresh_per_source_check UNIQUE (parent_reader_id, parent_id, original_sop_receipt_id)""",
    """ALTER TABLE ONLY {schema}.commit_receipts
    ADD CONSTRAINT one_receipt_per_transition UNIQUE (run_id, incident_id, to_state_version)""",
    """ALTER TABLE ONLY {schema}.decision_outbox
    ADD CONSTRAINT one_decision_event_per_command UNIQUE (command_id)""",
    """ALTER TABLE ONLY {schema}.operator_decision_refs
    ADD CONSTRAINT operator_decision_refs_pkey PRIMARY KEY (run_id, incident_id, to_state_version, decision_id)""",
    """ALTER TABLE ONLY {schema}.source_observations
    ADD CONSTRAINT source_observation_native_id UNIQUE (run_id, incident_id, schema_id, native_id)""",
    """ALTER TABLE ONLY {schema}.retained_artifacts
    ADD CONSTRAINT retained_artifacts_pkey PRIMARY KEY (artifact_id)""",
    """ALTER TABLE ONLY {schema}.role_episode_events
    ADD CONSTRAINT role_episode_events_pkey PRIMARY KEY (execution_id, sequence)""",
    """ALTER TABLE ONLY {schema}.role_episode_executions
    ADD CONSTRAINT role_episode_executions_pkey PRIMARY KEY (execution_id)""",
    """ALTER TABLE ONLY {schema}.role_run_events
    ADD CONSTRAINT role_run_events_pkey PRIMARY KEY (execution_id, sequence)""",
    """ALTER TABLE ONLY {schema}.role_runs
    ADD CONSTRAINT role_runs_pkey PRIMARY KEY (execution_id)""",
    """ALTER TABLE ONLY {schema}.role_completion_intents
    ADD CONSTRAINT role_completion_intents_pkey PRIMARY KEY (command_id)""",
    """ALTER TABLE ONLY {schema}.state_deltas
    ADD CONSTRAINT scoped_delta_id UNIQUE (run_id, incident_id, delta_id)""",
    """ALTER TABLE ONLY {schema}.source_dependency_refresh_events
    ADD CONSTRAINT source_dependency_refresh_events_pkey PRIMARY KEY (refresh_id, sequence)""",
    """ALTER TABLE ONLY {schema}.source_dependency_refreshes
    ADD CONSTRAINT source_dependency_refreshes_pkey PRIMARY KEY (refresh_id)""",
    """ALTER TABLE ONLY {schema}.source_observations
    ADD CONSTRAINT source_observations_pkey PRIMARY KEY (receipt_id)""",
    """ALTER TABLE ONLY {schema}.source_versions
    ADD CONSTRAINT source_versions_pkey PRIMARY KEY (schema_id, source_id, data_version)""",
    """ALTER TABLE ONLY {schema}.state_deltas
    ADD CONSTRAINT state_deltas_pkey PRIMARY KEY (run_id, incident_id, to_state_version)""",
    """ALTER TABLE ONLY {schema}.state_evidence_refs
    ADD CONSTRAINT state_evidence_refs_pkey PRIMARY KEY (run_id, incident_id, state_version, evidence_id)""",
    """ALTER TABLE ONLY {schema}.saved_incident_states
    ADD CONSTRAINT saved_incident_states_pkey PRIMARY KEY (run_id, incident_id, saved_state_id)""",
    """ALTER TABLE ONLY {schema}.state_source_refs
    ADD CONSTRAINT state_source_refs_pkey PRIMARY KEY (run_id, incident_id, state_version, schema_id, source_id, data_version)""",
    """ALTER TABLE ONLY {schema}.state_versions
    ADD CONSTRAINT state_versions_pkey PRIMARY KEY (run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.decision_commands
    ADD CONSTRAINT decision_commands_pkey PRIMARY KEY (command_id)""",
    """ALTER TABLE ONLY {schema}.decision_outbox
    ADD CONSTRAINT decision_outbox_pkey PRIMARY KEY (event_id)""",
    """ALTER TABLE ONLY {schema}.decision_outcomes
    ADD CONSTRAINT decision_outcomes_pkey PRIMARY KEY (command_id)""",
    """ALTER TABLE ONLY {schema}.decision_preparations
    ADD CONSTRAINT decision_preparations_pkey PRIMARY KEY (command_id)""",
    """ALTER TABLE ONLY {schema}.state_deltas
    ADD CONSTRAINT version_delta_identity UNIQUE (run_id, incident_id, to_state_version, delta_id)""",
    """ALTER TABLE ONLY {schema}.accepted_delta_artifacts
    ADD CONSTRAINT accepted_delta_artifacts_run_id_incident_id_accepted_state_fkey
        FOREIGN KEY (run_id, incident_id, accepted_state_version)
        REFERENCES {schema}.commit_receipts(run_id, incident_id, to_state_version)""",
    """ALTER TABLE ONLY {schema}.accepted_delta_artifacts
    ADD CONSTRAINT accepted_delta_artifacts_run_id_incident_id_input_state_ve_fkey
        FOREIGN KEY (run_id, incident_id, input_state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.accepted_sop_item_bindings
    ADD CONSTRAINT accepted_sop_item_bindings_run_id_incident_id_accepted_sta_fkey
        FOREIGN KEY (run_id, incident_id, accepted_state_version, schema_id)
        REFERENCES {schema}.accepted_delta_artifacts(run_id, incident_id, accepted_state_version, schema_id)""",
    """ALTER TABLE ONLY {schema}.commit_receipts
    ADD CONSTRAINT commit_receipts_run_id_incident_id_to_state_version_delta__fkey
        FOREIGN KEY (run_id, incident_id, to_state_version, delta_id)
        REFERENCES {schema}.state_deltas(run_id, incident_id, to_state_version, delta_id)""",
    """ALTER TABLE ONLY {schema}.state_deltas
    ADD CONSTRAINT delta_has_version
        FOREIGN KEY (run_id, incident_id, to_state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version) DEFERRABLE INITIALLY DEFERRED""",
    """ALTER TABLE ONLY {schema}.guidance_notes
    ADD CONSTRAINT guidance_notes_receipt_id_fkey FOREIGN KEY (receipt_id) REFERENCES {schema}.decision_outcomes(command_id)""",
    """ALTER TABLE ONLY {schema}.guidance_notes
    ADD CONSTRAINT guidance_notes_site_id_scope_id_passage_id_document_revisi_fkey
        FOREIGN KEY (site_id, scope_id, passage_id, document_revision)
        REFERENCES {schema}.guidance_passages(site_id, scope_id, passage_id, document_revision)""",
    """ALTER TABLE ONLY {schema}.incident_heads
    ADD CONSTRAINT incident_heads_run_id_incident_id_state_version_fkey
        FOREIGN KEY (run_id, incident_id, state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.operator_decision_refs
    ADD CONSTRAINT operator_decision_refs_run_id_incident_id_to_state_version_fkey
        FOREIGN KEY (run_id, incident_id, to_state_version)
        REFERENCES {schema}.state_deltas(run_id, incident_id, to_state_version)""",
    """ALTER TABLE ONLY {schema}.role_episode_events
    ADD CONSTRAINT role_episode_events_execution_id_fkey FOREIGN KEY (execution_id) REFERENCES {schema}.role_episode_executions(execution_id)""",
    """ALTER TABLE ONLY {schema}.role_episode_executions
    ADD CONSTRAINT role_episode_executions_run_id_incident_id_state_version_fkey
        FOREIGN KEY (run_id, incident_id, state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.role_run_events
    ADD CONSTRAINT role_run_events_execution_id_fkey FOREIGN KEY (execution_id) REFERENCES {schema}.role_runs(execution_id)""",
    """ALTER TABLE ONLY {schema}.role_runs
    ADD CONSTRAINT role_runs_state_fkey
        FOREIGN KEY (run_id, incident_id, state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.role_completion_intents
    ADD CONSTRAINT role_completion_intents_command_id_fkey FOREIGN KEY (command_id) REFERENCES {schema}.decision_commands(command_id)""",
    """ALTER TABLE ONLY {schema}.role_completion_intents
    ADD CONSTRAINT role_completion_intents_execution_id_completion_sequence_fkey
        FOREIGN KEY (execution_id, completion_sequence)
        REFERENCES {schema}.role_run_events(execution_id, sequence)""",
    """ALTER TABLE ONLY {schema}.source_dependency_refresh_events
    ADD CONSTRAINT source_dependency_refresh_events_refresh_id_fkey
        FOREIGN KEY (refresh_id)
        REFERENCES {schema}.source_dependency_refreshes(refresh_id)""",
    """ALTER TABLE ONLY {schema}.source_dependency_refreshes
    ADD CONSTRAINT source_dependency_refreshes_original_sop_receipt_id_fkey
        FOREIGN KEY (original_sop_receipt_id)
        REFERENCES {schema}.source_observations(receipt_id)""",
    """ALTER TABLE ONLY {schema}.source_dependency_refreshes
    ADD CONSTRAINT source_dependency_refreshes_run_id_incident_id_state_versi_fkey
        FOREIGN KEY (run_id, incident_id, state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.source_observations
    ADD CONSTRAINT source_observations_run_id_incident_id_state_version_fkey
        FOREIGN KEY (run_id, incident_id, state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.source_versions
    ADD CONSTRAINT source_versions_artifact_id_fkey FOREIGN KEY (artifact_id) REFERENCES {schema}.retained_artifacts(artifact_id)""",
    """ALTER TABLE ONLY {schema}.state_deltas
    ADD CONSTRAINT state_deltas_run_id_incident_id_from_state_version_fkey
        FOREIGN KEY (run_id, incident_id, from_state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.state_evidence_refs
    ADD CONSTRAINT state_evidence_refs_run_id_evidence_id_fkey
        FOREIGN KEY (run_id, evidence_id)
        REFERENCES {schema}.stored_evidence(run_id, evidence_id)""",
    """ALTER TABLE ONLY {schema}.state_evidence_refs
    ADD CONSTRAINT state_evidence_refs_run_id_incident_id_state_version_fkey
        FOREIGN KEY (run_id, incident_id, state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.saved_incident_states
    ADD CONSTRAINT saved_incident_states_state_fkey
        FOREIGN KEY (run_id, incident_id, state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.state_source_refs
    ADD CONSTRAINT state_source_refs_run_id_incident_id_state_version_fkey
        FOREIGN KEY (run_id, incident_id, state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.state_source_refs
    ADD CONSTRAINT state_source_refs_schema_id_source_id_data_version_fkey
        FOREIGN KEY (schema_id, source_id, data_version)
        REFERENCES {schema}.source_versions(schema_id, source_id, data_version)""",
    """ALTER TABLE ONLY {schema}.decision_commands
    ADD CONSTRAINT decision_commands_run_id_incident_id_state_version_fkey
        FOREIGN KEY (run_id, incident_id, state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.decision_outbox
    ADD CONSTRAINT decision_outbox_command_id_fkey FOREIGN KEY (command_id) REFERENCES {schema}.decision_outcomes(command_id)""",
    """ALTER TABLE ONLY {schema}.decision_outbox
    ADD CONSTRAINT decision_outbox_run_id_incident_id_state_version_fkey
        FOREIGN KEY (run_id, incident_id, state_version)
        REFERENCES {schema}.state_versions(run_id, incident_id, state_version)""",
    """ALTER TABLE ONLY {schema}.decision_outcomes
    ADD CONSTRAINT decision_outcomes_command_id_fkey FOREIGN KEY (command_id) REFERENCES {schema}.decision_commands(command_id)""",
    """ALTER TABLE ONLY {schema}.decision_outcomes
    ADD CONSTRAINT decision_outcomes_receipt_id_fkey FOREIGN KEY (receipt_id) REFERENCES {schema}.commit_receipts(receipt_id)""",
    """ALTER TABLE ONLY {schema}.decision_preparations
    ADD CONSTRAINT decision_preparations_command_id_fkey FOREIGN KEY (command_id) REFERENCES {schema}.decision_commands(command_id)""",
    """ALTER TABLE ONLY {schema}.state_versions
    ADD CONSTRAINT version_has_delta
        FOREIGN KEY (run_id, incident_id, state_version, producing_delta_id)
        REFERENCES {schema}.state_deltas(run_id, incident_id, to_state_version, delta_id) DEFERRABLE INITIALLY DEFERRED""",
)


_POLICIES = (
    """ALTER TABLE ONLY {schema}.app_logs FORCE ROW LEVEL SECURITY""",
    """ALTER TABLE ONLY {schema}.guidance_notes FORCE ROW LEVEL SECURITY""",
    """ALTER TABLE ONLY {schema}.guidance_passages FORCE ROW LEVEL SECURITY""",
    """CREATE POLICY add_notes ON {schema}.guidance_notes FOR INSERT
        WITH CHECK ({schema}.can_use_guidance((site_id)::text, (scope_id)::text, ARRAY['write'::text]))""",
    """CREATE POLICY add_passages ON {schema}.guidance_passages FOR INSERT
        WITH CHECK (({schema}.can_use_guidance((site_id)::text, (scope_id)::text, ARRAY['approve'::text])
        AND ((approved_by)::text = (SESSION_USER)::text)))""",
    """ALTER TABLE {schema}.app_logs ENABLE ROW LEVEL SECURITY;

--""",
    """CREATE POLICY clean_scoped_logs ON {schema}.app_logs FOR DELETE
        USING (({schema}.can_use_log_scope((scope_id)::text, 'clean'::text)
        AND (((level = 10)
        AND (saved_at < (now() - '3 days'::interval)))
        OR ((level = 20)
        AND (saved_at < (now() - '14 days'::interval)))
        OR ((level >= 30)
        AND (saved_at < (now() - '30 days'::interval))))))""",
    """CREATE POLICY finish_notes ON {schema}.guidance_notes FOR UPDATE
        USING ({schema}.can_use_guidance((site_id)::text, (scope_id)::text, ARRAY['write'::text]))
        WITH CHECK ({schema}.can_use_guidance((site_id)::text, (scope_id)::text, ARRAY['write'::text]))""",
    """ALTER TABLE {schema}.guidance_notes ENABLE ROW LEVEL SECURITY;

--""",
    """ALTER TABLE {schema}.guidance_passages ENABLE ROW LEVEL SECURITY;

--""",
    """CREATE POLICY read_notes ON {schema}.guidance_notes FOR SELECT
        USING ({schema}.can_use_guidance((site_id)::text, (scope_id)::text, ARRAY['read'::text, 'write'::text]))""",
    """CREATE POLICY read_passages ON {schema}.guidance_passages FOR SELECT
        USING ({schema}.can_use_guidance((site_id)::text, (scope_id)::text, ARRAY['read'::text, 'write'::text, 'approve'::text]))""",
    """CREATE POLICY read_scoped_logs ON {schema}.app_logs FOR SELECT
        USING (({schema}.can_use_log_scope((scope_id)::text, 'read'::text)
        OR ({schema}.can_use_log_scope((scope_id)::text, 'clean'::text)
        AND (((level = 10)
        AND (saved_at < (now() - '3 days'::interval)))
        OR ((level = 20)
        AND (saved_at < (now() - '14 days'::interval)))
        OR ((level >= 30)
        AND (saved_at < (now() - '30 days'::interval)))))))""",
    """CREATE POLICY withdraw_passages ON {schema}.guidance_passages FOR UPDATE
        USING ({schema}.can_use_guidance((site_id)::text, (scope_id)::text, ARRAY['approve'::text]))
        WITH CHECK ({schema}.can_use_guidance((site_id)::text, (scope_id)::text, ARRAY['approve'::text]))""",
    """CREATE POLICY write_scoped_logs ON {schema}.app_logs FOR INSERT WITH CHECK ({schema}.can_use_log_scope((scope_id)::text, 'write'::text))""",
)


_ACCESS = (
    """REVOKE ALL ON FUNCTION {schema}.can_use_guidance(site text, scope text, kinds text[]) FROM PUBLIC""",
    """REVOKE ALL ON FUNCTION {schema}.can_use_log_scope(request_scope text, request_access text) FROM PUBLIC""",
    """REVOKE ALL ON FUNCTION {schema}.read_guidance_handoff(receipt text, site text, scope text) FROM PUBLIC""",
    """REVOKE ALL ON TABLE {schema}.app_log_scope_access FROM PUBLIC""",
    """REVOKE ALL ON TABLE {schema}.app_logs FROM PUBLIC""",
    """REVOKE ALL ON TABLE {schema}.guidance_access FROM PUBLIC""",
    """REVOKE ALL ON TABLE {schema}.guidance_service_scopes FROM PUBLIC""",
    """REVOKE ALL ON TABLE {schema}.guidance_passages FROM PUBLIC""",
    """REVOKE ALL ON TABLE {schema}.guidance_notes FROM PUBLIC""",
)


_HISTORY_TABLES = (
    "accepted_delta_artifacts",
    "accepted_sop_item_bindings",
    "stored_evidence",
    "commit_receipts",
    "operator_decision_refs",
    "retained_artifacts",
    "role_episode_events",
    "role_episode_executions",
    "role_run_events",
    "role_runs",
    "role_completion_intents",
    "saved_incident_states",
    "source_dependency_refresh_events",
    "source_dependency_refreshes",
    "source_observations",
    "source_versions",
    "state_deltas",
    "state_evidence_refs",
    "state_source_refs",
    "state_versions",
    "decision_commands",
    "decision_outbox",
    "decision_outcomes",
    "decision_preparations",
)


def _target_schema() -> str:
    if op.get_context().as_sql:
        return '"public"'
    connection = op.get_bind()
    name = connection.scalar(text("SELECT current_schema()"))
    if not isinstance(name, str):
        raise TypeError("the migration needs a target schema name")
    return connection.dialect.identifier_preparer.quote_identifier(name)


def upgrade() -> None:
    schema = _target_schema()
    statements = (
        *_BASE_FUNCTIONS,
        *(f"CREATE TABLE {{schema}}.{name} {body}" for name, body in _TABLES),
        *_ACCESS_FUNCTIONS,
        *_CONSTRAINTS, *_INDEXES, *_POLICIES, *_ACCESS,
    )
    for statement in statements:
        op.execute(statement.replace("{schema}", schema))
    for table in _HISTORY_TABLES:
        op.execute(
            f"CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE "
            f"ON {schema}.{table} FOR EACH STATEMENT EXECUTE FUNCTION "
            f"{schema}.reject_immutable_history()"
        )


def downgrade() -> None:
    schema = _target_schema()
    tables = [f"{schema}.{table}" for table, _ in _TABLES]
    table_list = ", ".join(tables)
    op.execute(f"LOCK TABLE {table_list} IN ACCESS EXCLUSIVE MODE")
    # The migration login must see every row. If a log or guidance policy hides rows,
    # PostgreSQL rejects the check and the transaction stops.
    op.execute("SET LOCAL row_security = off")
    saved_rows = " OR ".join(f"EXISTS (SELECT 1 FROM {table})" for table in tables)
    op.execute(f"""
        DO $$ BEGIN
            IF {saved_rows} THEN
                RAISE EXCEPTION 'The incident store still contains saved data';
            END IF;
        END $$
    """)
    op.execute(f"DROP TABLE {table_list}")
    op.execute(
        f"DROP FUNCTION {schema}.read_guidance_handoff(text, text, text), "
        f"{schema}.can_use_guidance(text, text, text[]), "
        f"{schema}.can_use_log_scope(text, text), "
        f"{schema}.hash_guide_body(text), "
        f"{schema}.fold_guide_words(text), "
        f"{schema}.reject_immutable_history()"
    )
