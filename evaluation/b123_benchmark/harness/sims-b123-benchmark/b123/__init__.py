"""Run SIMS B1, B2 and B3 against an explicitly selected current source tree."""

import importlib.util
import os
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
NATIVE_SOURCE_ENV = "SIMS_B123_NATIVE_SOURCE_ROOT"
NATIVE_PACKAGE = "incident_platform"

selected_source = os.environ.get(NATIVE_SOURCE_ENV)
if not selected_source:
    raise RuntimeError(f"{NATIVE_SOURCE_ENV} must identify the current native apps/api/src directory")
SOURCE_ROOT = Path(selected_source).resolve(strict=True)
NATIVE_PACKAGE_ROOT = SOURCE_ROOT / NATIVE_PACKAGE
if not (NATIVE_PACKAGE_ROOT / "__init__.py").is_file():
    raise RuntimeError("The selected native source has no incident_platform package")
if SOURCE_ROOT.is_relative_to(PACKAGE_ROOT / "upstream"):
    raise RuntimeError("The packaged upstream copy cannot be used as the current native source")

# A preloaded package must never combine an older tree with the selected source.
for module_name, module in tuple(sys.modules.items()):
    if module_name == NATIVE_PACKAGE or module_name.startswith(NATIVE_PACKAGE + "."):
        location = getattr(module, "__file__", None)
        if location is None or not Path(location).resolve().is_relative_to(NATIVE_PACKAGE_ROOT):
            raise RuntimeError("A different native source was already imported")
sys.path.insert(0, str(SOURCE_ROOT))
native_spec = importlib.util.find_spec(NATIVE_PACKAGE)
if (native_spec is None or native_spec.origin is None
        or Path(native_spec.origin).resolve() != NATIVE_PACKAGE_ROOT / "__init__.py"):
    raise RuntimeError("Native imports do not resolve to the selected source")
