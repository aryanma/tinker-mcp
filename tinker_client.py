# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tinker API client wrapper using official SDK.

This module wraps the official Tinker SDK to provide async-compatible
methods for MCP tools.

API Documentation: https://tinker-docs.thinkingmachines.ai/
"""

from __future__ import annotations

import os
from typing import Any, TYPE_CHECKING

# Lazy import tinker SDK to avoid blocking at module load
tinker_sdk = None
ServiceClient = None


def _ensure_tinker_imported():
    """Lazily import tinker SDK."""
    global tinker_sdk, ServiceClient
    if tinker_sdk is None:
        import tinker as _tinker_sdk
        from tinker import ServiceClient as _ServiceClient
        tinker_sdk = _tinker_sdk
        ServiceClient = _ServiceClient


try:
    from .tinker_types import (
        AdamParams,
        CheckpointArchiveUrl,
        CheckpointInfo,
        CheckpointType,
        ComputeLogprobsResult,
        ForwardBackwardResult,
        ForwardResult,
        LoadWeightsResult,
        LossFunction,
        ModelInfo,
        OptimStepResult,
        PaginatedCheckpoints,
        PaginatedSessions,
        PaginatedTrainingRuns,
        SampledSequence,
        SamplerInfo,
        SampleResult,
        SamplingParams,
        SaveWeightsResult,
        ServerCapabilities,
        SessionInfo,
        TrainingRunInfo,
    )
except ImportError:
    from tinker_types import (
        AdamParams,
        CheckpointArchiveUrl,
        CheckpointInfo,
        CheckpointType,
        ComputeLogprobsResult,
        ForwardBackwardResult,
        ForwardResult,
        LoadWeightsResult,
        LossFunction,
        ModelInfo,
        OptimStepResult,
        PaginatedCheckpoints,
        PaginatedSessions,
        PaginatedTrainingRuns,
        SampledSequence,
        SamplerInfo,
        SampleResult,
        SamplingParams,
        SaveWeightsResult,
        ServerCapabilities,
        SessionInfo,
        TrainingRunInfo,
    )


class TinkerError(Exception):
    """Base exception for Tinker API errors."""

    def __init__(self, message: str, status_code: int | None = None, body: Any = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class TinkerClient:
    """Wrapper around the official Tinker SDK for MCP tools.

    This client wraps the official Tinker Python SDK, providing methods
    that work well with async MCP tools.

    Attributes:
        api_key: Tinker API key for authentication.
    """

    def __init__(self, api_key: str | None = None):
        """Initialize Tinker client.

        Args:
            api_key: Tinker API key. Defaults to TINKER_API_KEY env var.
        """
        _ensure_tinker_imported()

        self.api_key = api_key or os.getenv("TINKER_API_KEY")
        if not self.api_key:
            raise ValueError("TINKER_API_KEY environment variable not set")

        # Set env var for SDK
        os.environ["TINKER_API_KEY"] = self.api_key

        self._service_client = None  # ServiceClient instance
        self._training_clients: dict[str, Any] = {}
        self._sampling_clients: dict[str, Any] = {}

    @property
    def service_client(self):
        """Get or create service client."""
        if self._service_client is None:
            self._service_client = ServiceClient()
        return self._service_client

    async def close(self) -> None:
        """Close the client (no-op for SDK)."""
        pass

    # =========================================================================
    # ServiceClient Methods
    # =========================================================================

    async def get_server_capabilities(self) -> ServerCapabilities:
        """Query server capabilities and supported models."""
        try:
            result = self.service_client.get_server_capabilities()
            models = [m.model_name for m in result.supported_models]
            return ServerCapabilities(models=models, features={}, limits={})
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def create_lora_training_client(
        self,
        base_model: str,
        rank: int = 32,
        seed: int | None = None,
        train_mlp: bool = True,
        train_attn: bool = True,
        train_unembed: bool = False,
        user_metadata: dict[str, Any] | None = None,
    ) -> str:
        """Create a new LoRA training session."""
        try:
            training_client = self.service_client.create_lora_training_client(
                base_model=base_model,
                rank=rank,
                seed=seed,
                train_mlp=train_mlp,
                train_attn=train_attn,
                train_unembed=train_unembed,
                user_metadata=user_metadata,
            )

            # Get training run ID from the client
            info = training_client.get_info()
            training_run_id = getattr(info, 'model_id', None) or getattr(info, 'training_run_id', None) or str(id(training_client))

            # Store the client
            self._training_clients[training_run_id] = training_client

            return training_run_id
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def create_training_client_from_state(
        self,
        tinker_path: str,
        user_metadata: dict[str, Any] | None = None,
    ) -> str:
        """Create training client from saved checkpoint (weights only)."""
        try:
            training_client = self.service_client.create_training_client_from_state(
                model_path=tinker_path,
                user_metadata=user_metadata,
            )
            info = training_client.get_info()
            training_run_id = getattr(info, 'model_id', None) or getattr(info, 'training_run_id', None) or str(id(training_client))
            self._training_clients[training_run_id] = training_client
            return training_run_id
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def create_training_client_from_state_with_optimizer(
        self,
        tinker_path: str,
        user_metadata: dict[str, Any] | None = None,
    ) -> str:
        """Create training client preserving optimizer state."""
        try:
            training_client = self.service_client.create_training_client_from_state_with_optimizer(
                model_path=tinker_path,
                user_metadata=user_metadata,
            )
            info = training_client.get_info()
            training_run_id = getattr(info, 'model_id', None) or getattr(info, 'training_run_id', None) or str(id(training_client))
            self._training_clients[training_run_id] = training_client
            return training_run_id
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    # =========================================================================
    # TrainingClient Methods
    # =========================================================================

    def _get_training_client(self, training_run_id: str):
        """Get training client by ID."""
        if training_run_id not in self._training_clients:
            raise TinkerError(f"Training client not found: {training_run_id}")
        return self._training_clients[training_run_id]

    def _convert_to_datum(self, d: dict[str, Any]) -> Any:
        """Convert JSON dict to SDK Datum object."""
        # Handle model_input - convert tokens list to ModelInput
        model_input_data = d.get("model_input", {})
        if isinstance(model_input_data, dict):
            tokens = model_input_data.get("tokens", [])
            model_input = tinker_sdk.ModelInput.from_ints(tokens)
        else:
            model_input = model_input_data

        # Handle loss_fn_inputs - convert to TensorData objects
        loss_fn_inputs_raw = d.get("loss_fn_inputs", {})
        loss_fn_inputs = {}
        for key, value in loss_fn_inputs_raw.items():
            if isinstance(value, dict):
                loss_fn_inputs[key] = tinker_sdk.TensorData(
                    data=value.get("data", []),
                    dtype=value.get("dtype", "float32"),
                    shape=value.get("shape"),
                )
            elif isinstance(value, list):
                # Infer dtype from data
                dtype = "int64" if value and isinstance(value[0], int) else "float32"
                loss_fn_inputs[key] = tinker_sdk.TensorData(
                    data=value,
                    dtype=dtype,
                    shape=[len(value)],
                )
            else:
                loss_fn_inputs[key] = value

        return tinker_sdk.Datum(
            model_input=model_input,
            loss_fn_inputs=loss_fn_inputs,
        )

    async def forward(
        self,
        training_run_id: str,
        data: list[dict[str, Any]],
        loss_fn: LossFunction | str = LossFunction.CROSS_ENTROPY,
        loss_config: dict[str, Any] | None = None,
    ) -> ForwardResult:
        """Execute forward pass without gradient computation."""
        try:
            client = self._get_training_client(training_run_id)
            loss_fn_str = loss_fn.value if isinstance(loss_fn, LossFunction) else loss_fn

            # Convert data to Datum objects
            data_list = [self._convert_to_datum(d) for d in data]

            result = client.forward(data_list, loss_fn_str, loss_config).result()
            # Extract metrics from result
            metrics = {}
            if hasattr(result, 'metrics'):
                metrics = dict(result.metrics) if result.metrics else {}
            loss_sum = metrics.get("loss:sum", 0.0)
            return ForwardResult(loss_sum=loss_sum, metrics=metrics)
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def forward_backward(
        self,
        training_run_id: str,
        data: list[dict[str, Any]],
        loss_fn: LossFunction | str = LossFunction.CROSS_ENTROPY,
        loss_config: dict[str, Any] | None = None,
    ) -> ForwardBackwardResult:
        """Execute forward-backward pass to compute gradients."""
        try:
            client = self._get_training_client(training_run_id)
            loss_fn_str = loss_fn.value if isinstance(loss_fn, LossFunction) else loss_fn

            data_list = [self._convert_to_datum(d) for d in data]

            result = client.forward_backward(data_list, loss_fn_str, loss_config).result()
            # Extract metrics from result
            metrics = {}
            if hasattr(result, 'metrics'):
                metrics = dict(result.metrics) if result.metrics else {}
            loss_sum = metrics.get("loss:sum", 0.0)
            return ForwardBackwardResult(
                loss_sum=loss_sum,
                logprobs=[],
                metrics=metrics,
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def forward_backward_custom(
        self,
        training_run_id: str,
        data: list[dict[str, Any]],
        loss_fn_code: str,
    ) -> ForwardBackwardResult:
        """Execute forward-backward pass with a custom loss function.

        Args:
            training_run_id: Training session ID
            data: List of training examples
            loss_fn_code: Python code defining the custom loss function

        Returns:
            ForwardBackwardResult with loss and metrics
        """
        try:
            client = self._get_training_client(training_run_id)
            data_list = [self._convert_to_datum(d) for d in data]
            result = client.forward_backward_custom(data_list, loss_fn_code).result()
            metrics = {}
            if hasattr(result, 'metrics'):
                metrics = dict(result.metrics) if result.metrics else {}
            loss_sum = metrics.get("loss:sum", 0.0)
            return ForwardBackwardResult(
                loss_sum=loss_sum,
                logprobs=[],
                metrics=metrics,
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def optim_step(
        self,
        training_run_id: str,
        params: AdamParams | None = None,
    ) -> OptimStepResult:
        """Update model parameters using Adam optimizer."""
        try:
            client = self._get_training_client(training_run_id)
            adam_params = params or AdamParams()

            sdk_params = tinker_sdk.AdamParams(
                learning_rate=adam_params.learning_rate,
                beta1=adam_params.beta1,
                beta2=adam_params.beta2,
                eps=adam_params.eps,
                weight_decay=adam_params.weight_decay,
            )

            result = client.optim_step(sdk_params).result()
            metrics = {}
            if result and hasattr(result, 'metrics') and result.metrics:
                metrics = dict(result.metrics)
            return OptimStepResult(metrics=metrics)
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def save_state(
        self,
        training_run_id: str,
        name: str,
    ) -> SaveWeightsResult:
        """Save model weights and optimizer state."""
        try:
            client = self._get_training_client(training_run_id)
            result = client.save_state(name).result()
            return SaveWeightsResult(
                path=result.path if hasattr(result, 'path') else str(result),
                checkpoint_id=None,
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def load_state(
        self,
        training_run_id: str,
        tinker_path: str,
    ) -> LoadWeightsResult:
        """Load model weights (optimizer state resets)."""
        try:
            client = self._get_training_client(training_run_id)
            client.load_state(tinker_path).result()
            return LoadWeightsResult(success=True, message="Weights loaded successfully")
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def load_state_with_optimizer(
        self,
        training_run_id: str,
        tinker_path: str,
    ) -> LoadWeightsResult:
        """Load model weights and optimizer state."""
        try:
            client = self._get_training_client(training_run_id)
            client.load_state_with_optimizer(tinker_path).result()
            return LoadWeightsResult(success=True, message="Weights and optimizer loaded successfully")
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def save_weights_for_sampler(
        self,
        training_run_id: str,
        name: str,
    ) -> SaveWeightsResult:
        """Save weights optimized for sampling."""
        try:
            client = self._get_training_client(training_run_id)
            result = client.save_weights_for_sampler(name).result()
            return SaveWeightsResult(
                path=result.path if hasattr(result, 'path') else str(result),
                checkpoint_id=None,
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def tokenize(
        self,
        training_run_id: str,
        text: str,
        add_special_tokens: bool = True,
    ) -> list[int]:
        """Tokenize text using the model's tokenizer.

        Args:
            training_run_id: Training session ID (needed to get the right tokenizer)
            text: Text to tokenize
            add_special_tokens: Whether to add special tokens (default: True)

        Returns:
            List of token IDs
        """
        try:
            client = self._get_training_client(training_run_id)
            tokenizer = client.get_tokenizer()
            return tokenizer.encode(text, add_special_tokens=add_special_tokens)
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def decode(
        self,
        training_run_id: str,
        tokens: list[int],
    ) -> str:
        """Decode tokens back to text.

        Args:
            training_run_id: Training session ID
            tokens: Token IDs to decode

        Returns:
            Decoded text string
        """
        try:
            client = self._get_training_client(training_run_id)
            tokenizer = client.get_tokenizer()
            return tokenizer.decode(tokens)
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def prepare_training_example(
        self,
        training_run_id: str,
        prompt: str,
        completion: str,
    ) -> dict[str, Any]:
        """Prepare a training example from prompt/completion text.

        This tokenizes the text and formats it for forward_backward.

        Args:
            training_run_id: Training session ID
            prompt: The input/prompt text
            completion: The desired output/completion text

        Returns:
            Formatted training example dict ready for forward_backward
        """
        try:
            client = self._get_training_client(training_run_id)
            tokenizer = client.get_tokenizer()

            # Tokenize prompt and completion separately
            prompt_tokens = tokenizer.encode(prompt, add_special_tokens=True)
            completion_tokens = tokenizer.encode(completion, add_special_tokens=False)

            # Combine tokens
            all_tokens = prompt_tokens + completion_tokens

            # Input is everything except the last token
            input_tokens = all_tokens[:-1]
            # Target is everything except the first token (shifted by 1)
            target_tokens = all_tokens[1:]

            # Weights: 0 for prompt tokens, 1 for completion tokens
            # We want to learn from completions only
            weights = [0] * len(prompt_tokens) + [1] * len(completion_tokens)
            weights = weights[1:]  # Shift to align with targets

            return {
                "model_input": {"tokens": input_tokens},
                "loss_fn_inputs": {
                    "target_tokens": target_tokens,
                    "weights": weights,
                }
            }
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def prepare_rl_example(
        self,
        training_run_id: str,
        prompt: str,
        completion: str,
        reward: float,
        old_logprobs: list[float] | None = None,
        baseline: float = 0.0,
    ) -> dict[str, Any]:
        """Prepare a training example for RL (PPO, CISPO, DRO).

        This tokenizes the text and formats it for RL training.

        Args:
            training_run_id: Training session ID
            prompt: The input/prompt text
            completion: The generated completion to train on
            reward: The reward for this completion (higher = better)
            old_logprobs: Log probabilities from when completion was sampled
                         (if None, will compute them - requires sampler)
            baseline: Baseline value to subtract from reward for advantage

        Returns:
            Formatted training example dict ready for forward_backward with
            PPO/CISPO/DRO loss functions
        """
        try:
            client = self._get_training_client(training_run_id)
            tokenizer = client.get_tokenizer()

            # Tokenize prompt and completion separately
            prompt_tokens = tokenizer.encode(prompt, add_special_tokens=True)
            completion_tokens = tokenizer.encode(completion, add_special_tokens=False)

            # Combine tokens
            all_tokens = prompt_tokens + completion_tokens

            # Input is everything except the last token
            input_tokens = all_tokens[:-1]
            # Target is everything except the first token (shifted by 1)
            target_tokens = all_tokens[1:]

            # Advantage = reward - baseline (applied to completion tokens only)
            # For prompt tokens, advantage is 0
            num_completion = len(completion_tokens)
            advantage = reward - baseline
            advantages = [0.0] * (len(prompt_tokens) - 1) + [advantage] * num_completion

            # If old_logprobs not provided, use zeros (caller should provide them)
            if old_logprobs is None:
                logprobs = [0.0] * len(target_tokens)
            else:
                # Pad/truncate to match target length
                logprobs = old_logprobs[:len(target_tokens)]
                if len(logprobs) < len(target_tokens):
                    logprobs = logprobs + [0.0] * (len(target_tokens) - len(logprobs))

            return {
                "model_input": {"tokens": input_tokens},
                "loss_fn_inputs": {
                    "target_tokens": target_tokens,
                    "logprobs": logprobs,
                    "advantages": advantages,
                }
            }
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def get_training_info(
        self,
        training_run_id: str,
    ) -> ModelInfo:
        """Get model information for a training run."""
        try:
            client = self._get_training_client(training_run_id)
            info = client.get_info()
            # SDK returns GetInfoResponse with model_data nested object
            model_data = getattr(info, 'model_data', None)
            arch = ''
            model_name = ''
            tokenizer_id = ''
            if model_data:
                arch = getattr(model_data, 'arch', '') or ''
                model_name = getattr(model_data, 'model_name', '') or ''
                tokenizer_id = getattr(model_data, 'tokenizer_id', '') or ''
            return ModelInfo(
                arch=arch,
                model_name=model_name,
                tokenizer_id=tokenizer_id,
                lora_rank=getattr(info, 'lora_rank', None),
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    # =========================================================================
    # SamplingClient Methods
    # =========================================================================

    async def create_sampling_client(
        self,
        model_path: str | None = None,
        base_model: str | None = None,
    ) -> str:
        """Create a sampling client for text generation."""
        try:
            if model_path:
                sampling_client = self.service_client.create_sampling_client(model_path=model_path)
            elif base_model:
                sampling_client = self.service_client.create_sampling_client(base_model=base_model)
            else:
                raise ValueError("Either model_path or base_model must be provided")

            sampler_id = str(id(sampling_client))
            self._sampling_clients[sampler_id] = sampling_client
            return sampler_id
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    def _get_sampling_client(self, sampler_id: str):
        """Get sampling client by ID."""
        if sampler_id not in self._sampling_clients:
            raise TinkerError(f"Sampling client not found: {sampler_id}")
        return self._sampling_clients[sampler_id]

    async def sample(
        self,
        sampler_id: str,
        prompt_tokens: list[int],
        num_samples: int = 1,
        sampling_params: SamplingParams | None = None,
        include_prompt_logprobs: bool = False,
        topk_prompt_logprobs: int = 0,
    ) -> SampleResult:
        """Generate text completions."""
        try:
            client = self._get_sampling_client(sampler_id)
            params = sampling_params or SamplingParams()

            sdk_params = tinker_sdk.SamplingParams(
                max_tokens=params.max_tokens,
                temperature=params.temperature,
                top_p=params.top_p,
                top_k=params.top_k if params.top_k > 0 else -1,
                seed=params.seed,
                stop=params.stop if params.stop else None,
            )

            model_input = tinker_sdk.ModelInput.from_ints(prompt_tokens)
            result = client.sample(
                prompt=model_input,
                num_samples=num_samples,
                sampling_params=sdk_params,
                include_prompt_logprobs=include_prompt_logprobs,
                topk_prompt_logprobs=topk_prompt_logprobs,
            ).result()

            sequences = [
                SampledSequence(
                    token_ids=list(seq.tokens) if hasattr(seq, 'tokens') else [],
                    text=getattr(seq, 'text', None),
                    stop_reason=str(seq.stop_reason) if hasattr(seq, 'stop_reason') else None,
                    logprobs=list(seq.logprobs) if hasattr(seq, 'logprobs') and seq.logprobs else None,
                )
                for seq in result.sequences
            ]

            return SampleResult(
                sequences=sequences,
                prompt_logprobs=list(result.prompt_logprobs) if hasattr(result, 'prompt_logprobs') and result.prompt_logprobs else None,
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def compute_logprobs(
        self,
        sampler_id: str,
        prompt_tokens: list[int],
    ) -> ComputeLogprobsResult:
        """Compute log probabilities for prompt tokens."""
        try:
            client = self._get_sampling_client(sampler_id)
            model_input = tinker_sdk.ModelInput.from_ints(prompt_tokens)
            result = client.compute_logprobs(prompt=model_input).result()
            return ComputeLogprobsResult(logprobs=list(result) if result else [])
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    # =========================================================================
    # RestClient Methods (using service_client.create_rest_client)
    # =========================================================================

    async def get_training_run(self, training_run_id: str) -> TrainingRunInfo:
        """Get training run information."""
        try:
            rest = self.service_client.create_rest_client()
            result = rest.get_training_run(training_run_id).result()
            return TrainingRunInfo(
                training_run_id=result.training_run_id,
                base_model=result.base_model,
                is_lora=getattr(result, 'is_lora', True),
                lora_rank=getattr(result, 'lora_rank', None),
                created_at=getattr(result, 'created_at', None),
                user_metadata=getattr(result, 'user_metadata', None),
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def get_training_run_by_tinker_path(self, tinker_path: str) -> TrainingRunInfo:
        """Get training run info from Tinker path."""
        try:
            rest = self.service_client.create_rest_client()
            result = rest.get_training_run_by_tinker_path(tinker_path).result()
            return TrainingRunInfo(
                training_run_id=result.training_run_id,
                base_model=result.base_model,
                is_lora=getattr(result, 'is_lora', True),
                lora_rank=getattr(result, 'lora_rank', None),
                created_at=getattr(result, 'created_at', None),
                user_metadata=getattr(result, 'user_metadata', None),
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def list_training_runs(self, limit: int = 20, offset: int = 0) -> PaginatedTrainingRuns:
        """List user's training runs."""
        try:
            rest = self.service_client.create_rest_client()
            result = rest.list_training_runs(limit=limit, offset=offset).result()
            runs = [
                TrainingRunInfo(
                    training_run_id=r.training_run_id,
                    base_model=r.base_model,
                    is_lora=getattr(r, 'is_lora', True),
                    lora_rank=getattr(r, 'lora_rank', None),
                    created_at=getattr(r, 'created_at', None),
                    user_metadata=getattr(r, 'user_metadata', None),
                )
                for r in result.training_runs
            ]
            return PaginatedTrainingRuns(
                training_runs=runs,
                total=getattr(result, 'total', len(runs)),
                next_cursor=getattr(result, 'next_cursor', None),
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def list_checkpoints(self, training_run_id: str) -> PaginatedCheckpoints:
        """List checkpoints for a training run."""
        try:
            rest = self.service_client.create_rest_client()
            result = rest.list_checkpoints(training_run_id).result()
            checkpoints = [
                CheckpointInfo(
                    checkpoint_id=c.checkpoint_id,
                    checkpoint_type=CheckpointType(c.checkpoint_type) if hasattr(c, 'checkpoint_type') else CheckpointType.TRAINING,
                    tinker_path=c.tinker_path if hasattr(c, 'tinker_path') else '',
                    created_at=c.created_at if hasattr(c, 'created_at') else '',
                    size_bytes=getattr(c, 'size_bytes', None),
                    is_public=getattr(c, 'is_public', False),
                )
                for c in result.checkpoints
            ]
            return PaginatedCheckpoints(
                checkpoints=checkpoints,
                total=getattr(result, 'total', len(checkpoints)),
                next_cursor=getattr(result, 'next_cursor', None),
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def get_checkpoint_archive_url(
        self, training_run_id: str, checkpoint_id: str
    ) -> CheckpointArchiveUrl:
        """Get signed URL to download checkpoint archive."""
        try:
            rest = self.service_client.create_rest_client()
            result = rest.get_checkpoint_archive_url(training_run_id, checkpoint_id).result()
            return CheckpointArchiveUrl(
                url=result.url,
                expires_at=result.expires_at if hasattr(result, 'expires_at') else '',
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def delete_checkpoint(self, training_run_id: str, checkpoint_id: str) -> None:
        """Delete a checkpoint."""
        try:
            rest = self.service_client.create_rest_client()
            rest.delete_checkpoint(training_run_id, checkpoint_id).result()
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def publish_checkpoint(self, tinker_path: str) -> None:
        """Publish a checkpoint for public access."""
        try:
            rest = self.service_client.create_rest_client()
            rest.publish_checkpoint_from_tinker_path(tinker_path).result()
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def unpublish_checkpoint(self, tinker_path: str) -> None:
        """Revoke public access to a checkpoint."""
        try:
            rest = self.service_client.create_rest_client()
            rest.unpublish_checkpoint_from_tinker_path(tinker_path).result()
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def list_user_checkpoints(self, limit: int = 100, offset: int = 0) -> PaginatedCheckpoints:
        """List all checkpoints for current user."""
        try:
            rest = self.service_client.create_rest_client()
            result = rest.list_user_checkpoints(limit=limit, offset=offset).result()
            checkpoints = [
                CheckpointInfo(
                    checkpoint_id=c.checkpoint_id,
                    checkpoint_type=CheckpointType(c.checkpoint_type) if hasattr(c, 'checkpoint_type') else CheckpointType.TRAINING,
                    tinker_path=c.tinker_path if hasattr(c, 'tinker_path') else '',
                    created_at=c.created_at if hasattr(c, 'created_at') else '',
                    size_bytes=getattr(c, 'size_bytes', None),
                    is_public=getattr(c, 'is_public', False),
                )
                for c in result.checkpoints
            ]
            return PaginatedCheckpoints(
                checkpoints=checkpoints,
                total=getattr(result, 'total', len(checkpoints)),
                next_cursor=getattr(result, 'next_cursor', None),
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def get_session(self, session_id: str) -> SessionInfo:
        """Get session information."""
        try:
            rest = self.service_client.create_rest_client()
            result = rest.get_session(session_id).result()
            return SessionInfo(
                session_id=result.session_id,
                training_run_ids=list(result.training_run_ids) if hasattr(result, 'training_run_ids') else [],
                sampler_ids=list(result.sampler_ids) if hasattr(result, 'sampler_ids') else [],
                created_at=getattr(result, 'created_at', None),
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def list_sessions(self, limit: int = 20, offset: int = 0) -> PaginatedSessions:
        """List user sessions."""
        try:
            rest = self.service_client.create_rest_client()
            result = rest.list_sessions(limit=limit, offset=offset).result()
            # SDK returns sessions as list of session ID strings
            sessions = [
                SessionInfo(
                    session_id=s if isinstance(s, str) else s.session_id,
                    training_run_ids=[],
                    sampler_ids=[],
                    created_at=None,
                )
                for s in result.sessions
            ]
            return PaginatedSessions(
                sessions=sessions,
                total=getattr(result, 'total', len(sessions)),
                next_cursor=getattr(result, 'next_cursor', None),
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    async def get_sampler(self, sampler_id: str) -> SamplerInfo:
        """Get sampler information."""
        try:
            rest = self.service_client.create_rest_client()
            result = rest.get_sampler(sampler_id).result()
            return SamplerInfo(
                sampler_id=result.sampler_id,
                base_model=result.base_model,
                model_path=getattr(result, 'model_path', None),
            )
        except tinker_sdk.TinkerError as e:
            raise TinkerError(str(e)) from e

    # =========================================================================
    # OpenAI-Compatible API
    # =========================================================================

    async def oai_completions(
        self,
        model: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 1.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        """Call OpenAI-compatible completions endpoint."""
        # Note: This would need httpx for direct HTTP calls
        # For now, return error - full implementation requires additional setup
        return {"error": "OpenAI-compatible API not implemented in SDK wrapper"}

    async def oai_chat_completions(
        self,
        model: str,
        messages: list[dict[str, str]],
        max_tokens: int = 256,
        temperature: float = 1.0,
        top_p: float = 1.0,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        """Call OpenAI-compatible chat completions endpoint."""
        return {"error": "OpenAI-compatible API not implemented in SDK wrapper"}


# Module-level singleton for convenience
_default_client: TinkerClient | None = None


def get_client(api_key: str | None = None) -> TinkerClient:
    """Get or create a default Tinker client.

    Args:
        api_key: Optional API key. Uses TINKER_API_KEY env var if not provided.

    Returns:
        TinkerClient instance.
    """
    global _default_client
    if _default_client is None:
        _default_client = TinkerClient(api_key=api_key)
    return _default_client
