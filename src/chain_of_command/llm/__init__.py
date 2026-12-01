"""Lane 1 (Ari): Async BYOK LLM client, Think-Free parser, hesitation scanner, and MAKER voting."""

from chain_of_command.llm.client import LLMClient
from chain_of_command.llm.parser import extract_thought_and_payload, scan_thought_hesitation
from chain_of_command.llm.voting import first_to_ahead_by_k, is_red_flagged

__all__ = [
    "LLMClient",
    "extract_thought_and_payload",
    "first_to_ahead_by_k",
    "is_red_flagged",
    "scan_thought_hesitation",
]
