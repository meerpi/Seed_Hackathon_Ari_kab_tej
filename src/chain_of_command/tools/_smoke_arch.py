"""Temporary import-linter failure probe."""

from __future__ import annotations

import sympy

import chain_of_command.mcp_server as mcp_mod


def probe() -> tuple[str, str | None]:
    return sympy.__version__, mcp_mod.__doc__
