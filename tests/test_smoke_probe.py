from chain_of_command.tools._smoke_probe import add_numbers


def test_smoke_add() -> None:
    assert add_numbers(2, 3) == 5
