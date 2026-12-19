"""Shared fixtures for the DSP primitive tests.

GPU tests carry `@pytest.mark.gpu` and are skipped when CuPy cannot reach a device, or when NACW_TEST_GPU=0.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nacw.core.backend import free_pools, gpu_available  # noqa: E402


def _gpu_enabled() -> bool:
    return os.environ.get("NACW_TEST_GPU", "1") != "0" and gpu_available()


def pytest_collection_modifyitems(config, items):
    if _gpu_enabled():
        return
    skip = pytest.mark.skip(reason="no usable GPU (or NACW_TEST_GPU=0)")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session", autouse=True)
def _release_gpu_memory():
    yield
    if _gpu_enabled():
        free_pools()


@pytest.fixture(scope="session")
def cp():
    """The CuPy module (only requested by @pytest.mark.gpu tests)."""
    import cupy
    return cupy
