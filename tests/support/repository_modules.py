"""Load real repository modules under isolated package names for tests."""

import sys
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import module_from_spec
from pathlib import Path
from uuid import uuid4


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def repository_importer(test_case, source_root=REPOSITORY_ROOT):
    """Return an importer whose module cache is owned by the test case."""
    root = source_root.resolve(strict=True)
    prefix = f"_translategemma_test_{uuid4().hex}"

    def remove_package():
        for name in tuple(sys.modules):
            if name == prefix or name.startswith(f"{prefix}."):
                del sys.modules[name]

    test_case.addCleanup(remove_package)
    # Keep real package search paths without running the node registration or
    # the utils re-export initializer during loader-only tests.
    for suffix in ("", "utils"):
        name = f"{prefix}.{suffix}" if suffix else prefix
        spec = ModuleSpec(name, loader=None, is_package=True)
        spec.submodule_search_locations = [str(root / suffix)]
        sys.modules[name] = module_from_spec(spec)

    def load(relative_name):
        return import_module(f".{relative_name}", package=prefix)

    return load


def load_model_loader(test_case):
    return repository_importer(test_case)("utils.model_loader")
