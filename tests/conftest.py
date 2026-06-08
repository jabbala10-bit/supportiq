"""
tests/conftest.py — shared pytest configuration
"""
import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "unit: fast unit tests, no external services")
    config.addinivalue_line("markers", "integration: tests with mock service layer")
    config.addinivalue_line("markers", "e2e: full pipeline tests")


@pytest.fixture(autouse=True)
def reset_settings_cache():
    """Clear lru_cache between tests to prevent settings leaking."""
    from src.utils.config import get_settings
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
