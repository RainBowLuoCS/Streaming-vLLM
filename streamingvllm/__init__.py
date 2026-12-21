"""Streaming-vLLM public API. Import the GPU engines only when requested."""

from typing import TYPE_CHECKING

from .engine.streaming import StreamingConfig
from .sampling_params import SamplingParams

if TYPE_CHECKING:
    from .engine.streaming_engine import StreamingLLM
    from .llm import LLM

__all__ = ["LLM", "SamplingParams", "StreamingConfig", "StreamingLLM"]


def __getattr__(name: str):
    if name == "StreamingLLM":
        from .engine.streaming_engine import StreamingLLM

        return StreamingLLM
    if name == "LLM":
        from .llm import LLM

        return LLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
