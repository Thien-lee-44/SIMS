"""Show progress while preparing and running a comparison."""

import sys


def show_progress_message(message: str) -> None:
    try:
        print(f"[comparison] {message}", file=sys.stderr, flush=True)
    except OSError:
        # A closed progress stream must not interrupt checkpoint settlement.
        pass


def format_progress_bar(completed: int, total: int) -> str:
    width = 20
    filled = min(width, completed * width // max(total, 1))
    return f"[{'#' * filled}{'.' * (width - filled)}] {completed}/{total}"


def print_plan_progress(phase: str, completed: int, total: int) -> None:
    activity = {
        "catalog": "Reading cases",
        "build_case_settings": "Building case settings",
        "validate-batches": "Checking plans for both Digital Twin settings",
        "validate": "Checking case settings",
        "pair": "Matching cases across Digital Twin settings",
        "read": "Reading saved plans",
    }.get(phase, "Preparing the plan")
    show_progress_message(f"{activity} {format_progress_bar(completed, total)}")


def show_model_http_status(
    transport: str, status: int | None, *, request_number: int | None = None,
) -> None:
    model_api = transport.replace("_", " ")
    number = "" if request_number is None else f" {request_number}"
    if status is None:
        show_progress_message(f"Sending model request{number} ({model_api})")
        return
    hint = {
        401: " Check the API key and access to the model.",
        403: " Check the API key and access to the model.",
        429: " Check the service request limits.",
    }.get(status, "")
    show_progress_message(f"Model reply{number} ({model_api}), HTTP {status}.{hint}")
