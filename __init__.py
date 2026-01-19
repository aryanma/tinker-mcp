# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tinker MCP Server.

Exposes the Tinker training API for LLM fine-tuning via Dedalus MCP framework.
"""

from .tinker_client import TinkerClient, TinkerError, get_client
from .tinker_types import (
    AdamParams,
    CheckpointInfo,
    ForwardBackwardResult,
    ForwardResult,
    LoadWeightsResult,
    LoraConfig,
    LossFunction,
    ModelInfo,
    OptimStepResult,
    SampledSequence,
    SampleResult,
    SamplingParams,
    SaveWeightsResult,
    ServerCapabilities,
    TrainingRunInfo,
)

__all__ = [
    # Client
    "TinkerClient",
    "TinkerError",
    "get_client",
    # Types
    "AdamParams",
    "CheckpointInfo",
    "ForwardBackwardResult",
    "ForwardResult",
    "LoadWeightsResult",
    "LoraConfig",
    "LossFunction",
    "ModelInfo",
    "OptimStepResult",
    "SampledSequence",
    "SampleResult",
    "SamplingParams",
    "SaveWeightsResult",
    "ServerCapabilities",
    "TrainingRunInfo",
]
