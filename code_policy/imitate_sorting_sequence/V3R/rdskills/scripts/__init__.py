"""Thin scripts: each module registers instruction patterns (ground.script) and calls skills.

Every module of this package whose name does not start with "_" is imported here (that registers its patterns); "_<task>*.py" are private
helper modules of one script. A module that fails to import is reported and skipped: one broken script never takes the others down."""

import importlib
import pkgutil
import traceback

LOADED, FAILED = [], {}
for _m in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
    if _m.name.startswith("_"):
        continue
    try:
        importlib.import_module(f"{__name__}.{_m.name}")
        LOADED.append(_m.name)
    except Exception as _e:  # noqa: BLE001
        FAILED[_m.name] = repr(_e)
        print(f"[rdskills.scripts] {_m.name} failed to import: {_e!r}", flush=True)
        traceback.print_exc()
