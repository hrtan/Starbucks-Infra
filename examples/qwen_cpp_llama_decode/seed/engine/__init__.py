"""A llama.cpp-based LLM inference engine, specialised for one fixed target.

Imported by ``qwen_cpp_llama_grader._worker`` as ``engine.LLMEngine`` for the
candidate role, and again by the local harness in ``bench.py``.
"""

from .llm import LLMEngine
from .sampler import SamplingParams

__all__ = ["LLMEngine", "SamplingParams"]