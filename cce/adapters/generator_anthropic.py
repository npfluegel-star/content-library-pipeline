"""AnthropicGenerator — deferred stub for the Anthropic API.

This is intentionally a stub.  The Generator protocol surface is declared, but
generate() raises NotImplementedError to signal that the implementation is
deferred until CVC_LLM_BACKEND=anthropic is actively enabled.

To enable:
  1. Set ANTHROPIC_API_KEY in the environment.
  2. Implement generate() using the `anthropic` SDK (do NOT add it as a dep
     until this stub is promoted to a real implementation).

The anthropic package is NOT imported here so that the library stays
dependency-free in the default (Ollama / mock) path.
"""

import os


class AnthropicGenerator:
    """Stub Generator that gates on ANTHROPIC_API_KEY.

    __init__ raises NotImplementedError immediately if the key is absent,
    preventing accidental use of an unconfigured backend.  generate() always
    raises NotImplementedError because the actual API call is deferred.
    """

    def __init__(self) -> None:
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise NotImplementedError(
                "AnthropicGenerator requires ANTHROPIC_API_KEY to be set. "
                "Export ANTHROPIC_API_KEY and implement generate() before using "
                "this backend.  Set CVC_LLM_BACKEND=ollama (or mock) to use a "
                "local generator instead."
            )
        # Key is present but the implementation is still deferred.
        self._api_key = os.environ["ANTHROPIC_API_KEY"]

    def generate(
        self, system: str, messages: list, *, model: str | None = None
    ) -> str:
        """Not implemented — deferred drop-in.

        Raises
        ------
        NotImplementedError
            Always.  Finish implementing this method once the anthropic SDK is
            added and the backend is promoted out of stub status.
        """
        raise NotImplementedError(
            "AnthropicGenerator.generate() is a deferred drop-in stub. "
            "Add the anthropic SDK dependency and implement this method to "
            "enable Anthropic-backed generation."
        )
