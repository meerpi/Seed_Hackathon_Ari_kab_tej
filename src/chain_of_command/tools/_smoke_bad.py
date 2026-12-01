def bad_ignore() -> int:
    x: int = "bad"  # type: ignore
    return x
