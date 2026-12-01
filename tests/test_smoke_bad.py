import pytest


@pytest.mark.skip(reason="smoke")
def test_skipped() -> None:
    assert True
