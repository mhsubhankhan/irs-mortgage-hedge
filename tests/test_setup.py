"""Step 0 check: the environment works and every module imports."""
import importlib

import pytest


@pytest.mark.parametrize("lib", ["numpy", "pandas", "scipy", "matplotlib", "openpyxl"])
def test_libraries_installed(lib):
    importlib.import_module(lib)


@pytest.mark.parametrize("module", ["curve", "swap", "book", "risk", "prepay"])
def test_project_modules_import(module):
    importlib.import_module(f"src.{module}")
