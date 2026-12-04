"""Finish database work and return connections when a caller stops."""

from asyncio import CancelledError, create_task, wait
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncTransaction

from incident_platform.persistence.errors import (
    COMMIT_OUTCOME_UNKNOWN,
    STORAGE_CLEANUP_FAILED,
    CommitOutcomeUnknown,
    PersistenceError,
)
from incident_platform.tracing.run_logs import (
    LOG_CODE_STORAGE_FAILED,
    LOG_EVENT_STORAGE_FAILED,
    LOG_FAILED,
    LOG_UNRESOLVED,
    write_run_log,
)


async def _return_connection(
    connection: AsyncConnection, transaction: AsyncTransaction | None,
) -> BaseException | None:
    try:
        try:
            if transaction is not None and transaction.is_active:
                await transaction.rollback()
        finally:
            await connection.close()
    # Return the same error to the task that requested the transaction.
    except BaseException as exc:  # noqa: BLE001
        return exc
    return None


async def _wait_for_connection_return(
    connection: AsyncConnection, transaction: AsyncTransaction | None,
) -> tuple[CancelledError | None, BaseException | None]:
    # A shutdown can cancel a request already returning a connection after it stopped.
    cleanup = create_task(_return_connection(connection, transaction))
    interrupted = None
    while not cleanup.done():
        try:
            await wait((cleanup,))
        except CancelledError as exc:
            if interrupted is None:
                interrupted = exc

    try:
        return interrupted, cleanup.result()
    except CancelledError as exc:
        return interrupted, exc


@asynccontextmanager
async def write_transaction(engine: AsyncEngine) -> AsyncIterator[AsyncConnection]:
    connection: AsyncConnection | None = None
    transaction: AsyncTransaction | None = None
    committing = False
    failure: BaseException | None = None
    try:
        connection = await engine.connect()
        await connection.execution_options(isolation_level="READ COMMITTED")
        transaction = await connection.begin()
        yield connection
        committing = True
        await transaction.commit()
    except CancelledError as exc:
        failure = exc
        if committing:
            exc.add_note(COMMIT_OUTCOME_UNKNOWN)
            write_run_log(LOG_EVENT_STORAGE_FAILED, code=LOG_CODE_STORAGE_FAILED, result=LOG_UNRESOLVED)
        raise
    except IntegrityError as exc:
        failure = exc
        raise PersistenceError(
            "PERSISTENCE_CONSTRAINT_REJECTED", "database constraints rejected the transaction"
        ) from exc
    except SQLAlchemyError as exc:
        failure = exc
        write_run_log(LOG_EVENT_STORAGE_FAILED, code=LOG_CODE_STORAGE_FAILED,
                      result=LOG_UNRESOLVED if committing else LOG_FAILED)
        if committing:
            raise CommitOutcomeUnknown() from exc
        raise PersistenceError("STORAGE_OPERATION_FAILED", "database operation failed") from exc
    except Exception as exc:
        failure = exc
        # Drivers can propagate unmapped transport/deadline errors from COMMIT.
        if committing:
            write_run_log(LOG_EVENT_STORAGE_FAILED, code=LOG_CODE_STORAGE_FAILED, result=LOG_UNRESOLVED)
            raise CommitOutcomeUnknown() from exc
        raise
    except BaseException as exc:
        # After cleanup, let the original error or cancellation reach the caller.
        failure = exc
        raise
    finally:
        if connection is not None:
            interrupted, cleanup_error = await _wait_for_connection_return(connection, transaction)
            if cleanup_error is not None and not isinstance(cleanup_error, (Exception, CancelledError)):
                raise cleanup_error
            if failure is not None:
                if cleanup_error is not None and not (committing and isinstance(failure, CancelledError)):
                    failure.add_note(STORAGE_CLEANUP_FAILED)
            else:
                if interrupted is None and isinstance(cleanup_error, CancelledError):
                    interrupted = cleanup_error
                if interrupted is not None:
                    if committing:
                        interrupted.add_note(COMMIT_OUTCOME_UNKNOWN)
                    elif cleanup_error is not None and cleanup_error is not interrupted:
                        interrupted.add_note(STORAGE_CLEANUP_FAILED)
                    raise interrupted
                if cleanup_error is not None:
                    write_run_log(LOG_EVENT_STORAGE_FAILED, code=LOG_CODE_STORAGE_FAILED, result=LOG_UNRESOLVED)
                    raise PersistenceError(
                        STORAGE_CLEANUP_FAILED, "database cleanup failed"
                    ) from cleanup_error


@asynccontextmanager
async def read_transaction(engine: AsyncEngine) -> AsyncIterator[AsyncConnection]:
    try:
        async with engine.connect() as connection:
            await connection.execution_options(isolation_level="REPEATABLE READ")
            async with connection.begin():
                await connection.execute(text("SET TRANSACTION READ ONLY"))
                yield connection
    except SQLAlchemyError as exc:
        write_run_log(LOG_EVENT_STORAGE_FAILED, code=LOG_CODE_STORAGE_FAILED, result=LOG_FAILED)
        raise PersistenceError("STORAGE_UNAVAILABLE", "committed storage is unavailable") from exc
