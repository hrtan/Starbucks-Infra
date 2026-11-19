"""Frozen copy of the seed engine wrapped around the bundled llama.cpp build.

This is what the grader compares every candidate against: the same wrapper
code as ``seed/engine`` at the moment the run was frozen, pointing at a
pre-built ``libllama.so`` (plus the ggml group) bundled under ``bin/``.
"""
from .llm import LLMEngine
from .sampler import SamplingParams

__all__ = ["LLMEngine", "SamplingParams"]
