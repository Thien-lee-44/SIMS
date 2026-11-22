"""Explicit COMMIT uncertainty and cancellation-preserving cleanup."""

from asyncio import CancelledError
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncTransaction

from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError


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
            exc.add_note("COMMIT_OUTCOME_UNKNOWN")
        raise
    except IntegrityError as exc:
        failure = exc
        raise PersistenceError(
            "PERSISTENCE_CONSTRAINT_REJECTED", "database constraints rejected the transaction"
        ) from exc
    except SQLAlchemyError as exc:
        failure = exc
        if committing:
            raise CommitOutcomeUnknown() from exc
        raise PersistenceError("STORAGE_OPERATION_FAILED", "database operation failed") from exc
    except Exception as exc:
        failure = exc
        # Drivers can propagate unmapped transport/deadline errors from COMMIT.
        if committing:
            raise CommitOutcomeUnknown() from exc
        raise
    except BaseException as exc:
        # Cleanup must also preserve domain rejection and interpreter cancellation.
        failure = exc
        raise
    finally:
        try:
            if connection is not None:
                try:
                    if transaction is not None and transaction.is_active:
                        await transaction.rollback()
                finally:
                    await connection.close()
        except (Exception, CancelledError) as cleanup:
            if failure is not None:
                # Uncertain COMMIT cancellation carries only its fixed category.
                if not (committing and isinstance(failure, CancelledError)):
                    failure.add_note("STORAGE_CLEANUP_FAILED")
            elif isinstance(cleanup, CancelledError):
                if committing:
                    cleanup.add_note("COMMIT_OUTCOME_UNKNOWN")
                raise
            else:
                raise PersistenceError(
                    "STORAGE_CLEANUP_FAILED", "database cleanup failed"
                ) from cleanup


@asynccontextmanager
async def read_transaction(engine: AsyncEngine) -> AsyncIterator[AsyncConnection]:
    try:
        async with engine.connect() as connection:
            await connection.execution_options(isolation_level="REPEATABLE READ")
            async with connection.begin():
                await connection.execute(text("SET TRANSACTION READ ONLY"))
                yield connection
    except SQLAlchemyError as exc:
        raise PersistenceError("STORAGE_UNAVAILABLE", "committed storage is unavailable") from exc
