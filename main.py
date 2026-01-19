# Copyright (c) 2026 Dedalus Labs, Inc. and its contributors
# SPDX-License-Identifier: MIT

"""Tinker MCP Server.

Exposes the Tinker training API via Dedalus MCP framework for LLM fine-tuning.
API docs: https://tinker-docs.thinkingmachines.ai/

Environment Variables:
    TINKER_API_KEY: Your Tinker API key
    DEDALUS_AS_URL: Optional Dedalus authorization server URL
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from dedalus_mcp import MCPServer, tool
from dedalus_mcp.server import TransportSecuritySettings

try:
    from .tinker_client import TinkerClient, TinkerError, get_client
    from .tinker_types import (
        AdamParams,
        LossFunction,
        SamplingParams,
    )
except ImportError:
    from tinker_client import TinkerClient, TinkerError, get_client
    from tinker_types import (
        AdamParams,
        LossFunction,
        SamplingParams,
    )


AS_URL = os.getenv("DEDALUS_AS_URL")

server = MCPServer(
    name="tinker-training",
    version="1.0.0",
    instructions="""Tinker MCP server for LLM fine-tuning.

Tinker enables distributed GPU training from simple Python scripts on CPU machines.
Use this server to:
- Create and manage LoRA training sessions
- Execute training steps (forward, backward, optimization)
- Sample from trained models
- Manage checkpoints and weights
- Query training run information

Supported models include Qwen3, Llama3, DeepSeek, and more.
See https://tinker-docs.thinkingmachines.ai/ for full documentation.""",
    http_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    streamable_http_stateless=True,
    authorization_server=AS_URL,
)


# =============================================================================
# Helper to get client
# =============================================================================


def _get_tinker_client() -> TinkerClient:
    """Get Tinker client, creating if needed."""
    return get_client()


# =============================================================================
# Server Capabilities Tools
# =============================================================================


@tool(description="Get Tinker server capabilities including supported models and features")
async def get_server_capabilities() -> dict:
    """Query server capabilities and supported models.

    Returns:
        Server capabilities including:
        - models: List of supported base models
        - features: Server feature flags
        - limits: Operational limits (batch sizes, etc.)
    """
    try:
        client = _get_tinker_client()
        result = await client.get_server_capabilities()
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


# =============================================================================
# Training Session Management Tools
# =============================================================================


@tool(description="Create a new LoRA training session for fine-tuning")
async def create_lora_training(
    base_model: str,
    rank: int = 32,
    seed: int | None = None,
    train_mlp: bool = True,
    train_attn: bool = True,
    train_unembed: bool = False,
    user_metadata: dict[str, Any] | None = None,
) -> dict:
    """Create a new LoRA training session.

    Args:
        base_model: Base model identifier (e.g., "Qwen/Qwen3-8B", "meta-llama/Llama-3.1-8B")
        rank: LoRA rank - controls capacity (default: 32)
        seed: Random seed for reproducible initialization
        train_mlp: Apply LoRA to MLP layers (default: True)
        train_attn: Apply LoRA to attention layers (default: True)
        train_unembed: Apply LoRA to unembedding layer (default: False)
        user_metadata: Custom annotations for this training run

    Returns:
        training_run_id: Unique identifier for the training session
    """
    try:
        client = _get_tinker_client()
        training_run_id = await client.create_lora_training_client(
            base_model=base_model,
            rank=rank,
            seed=seed,
            train_mlp=train_mlp,
            train_attn=train_attn,
            train_unembed=train_unembed,
            user_metadata=user_metadata,
        )
        return {"training_run_id": training_run_id, "base_model": base_model, "lora_rank": rank}
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Resume training from a saved checkpoint (weights only, optimizer resets)")
async def create_training_from_checkpoint(
    tinker_path: str,
    user_metadata: dict[str, Any] | None = None,
) -> dict:
    """Create training session from saved checkpoint (weights only).

    The optimizer state will be reset, starting with fresh momentum.

    Args:
        tinker_path: Path to checkpoint (e.g., "tinker://run-id/weights/000")
        user_metadata: Custom annotations

    Returns:
        training_run_id: New training session ID
    """
    try:
        client = _get_tinker_client()
        training_run_id = await client.create_training_client_from_state(
            tinker_path=tinker_path,
            user_metadata=user_metadata,
        )
        return {"training_run_id": training_run_id, "loaded_from": tinker_path}
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Resume training from checkpoint with full optimizer state")
async def create_training_from_checkpoint_with_optimizer(
    tinker_path: str,
    user_metadata: dict[str, Any] | None = None,
) -> dict:
    """Create training session preserving both weights and optimizer state.

    Use this for exact training resumption without momentum loss.

    Args:
        tinker_path: Path to checkpoint
        user_metadata: Custom annotations

    Returns:
        training_run_id: New training session ID
    """
    try:
        client = _get_tinker_client()
        training_run_id = await client.create_training_client_from_state_with_optimizer(
            tinker_path=tinker_path,
            user_metadata=user_metadata,
        )
        return {"training_run_id": training_run_id, "loaded_from": tinker_path, "optimizer_restored": True}
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


# =============================================================================
# Training Operation Tools
# =============================================================================


@tool(description="Execute forward pass to compute loss (no gradients)")
async def training_forward(
    training_run_id: str,
    data: list[dict],
    loss_fn: str = "cross_entropy",
    loss_config: dict[str, Any] | None = None,
) -> dict:
    """Execute forward pass without gradient computation.

    Useful for validation/evaluation during training.

    Args:
        training_run_id: Training session ID
        data: List of training examples with model_input and loss_fn_inputs
        loss_fn: Loss function (cross_entropy, ppo, importance_sampling, cispo, dro)
        loss_config: Optional loss-specific configuration

    Returns:
        loss_sum: Total loss value
        metrics: Additional loss metrics
    """
    try:
        client = _get_tinker_client()
        result = await client.forward(
            training_run_id=training_run_id,
            data=data,
            loss_fn=loss_fn,
            loss_config=loss_config,
        )
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Execute forward-backward pass to compute gradients for training")
async def training_forward_backward(
    training_run_id: str,
    data: list[dict],
    loss_fn: str = "cross_entropy",
    loss_config: dict[str, Any] | None = None,
) -> dict:
    """Execute forward-backward pass to compute gradients.

    This is the primary training operation for computing gradients.

    Args:
        training_run_id: Training session ID
        data: List of training examples with:
            - model_input: Token sequence
            - loss_fn_inputs: Dict with target_tokens, weights, etc.
        loss_fn: Loss function (cross_entropy, ppo, importance_sampling, cispo, dro)
        loss_config: Loss-specific config (e.g., clip thresholds for PPO)

    Returns:
        loss_sum: Total loss value
        logprobs: Log probabilities for each token
        metrics: Additional metrics from loss computation
    """
    try:
        client = _get_tinker_client()
        result = await client.forward_backward(
            training_run_id=training_run_id,
            data=data,
            loss_fn=loss_fn,
            loss_config=loss_config,
        )
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Update model parameters using Adam optimizer")
async def training_optim_step(
    training_run_id: str,
    learning_rate: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    grad_clip_norm: float = 0.0,
) -> dict:
    """Update model parameters using Adam optimizer.

    Call this after forward_backward to apply gradients.

    Args:
        training_run_id: Training session ID
        learning_rate: Learning rate (default: 1e-4)
        beta1: First moment decay (default: 0.9)
        beta2: Second moment decay (default: 0.999)
        eps: Numerical stability constant (default: 1e-8)
        weight_decay: L2 regularization (default: 0.0)
        grad_clip_norm: Gradient clipping (0.0 = disabled)

    Returns:
        metrics: Optimization metrics (grad_norm, etc.)
    """
    try:
        client = _get_tinker_client()
        params = AdamParams(
            learning_rate=learning_rate,
            beta1=beta1,
            beta2=beta2,
            eps=eps,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip_norm,
        )
        result = await client.optim_step(
            training_run_id=training_run_id,
            params=params,
        )
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


# =============================================================================
# Tokenization Tools
# =============================================================================


@tool(description="Tokenize text into token IDs using the model's tokenizer")
async def tokenize(
    training_run_id: str,
    text: str,
    add_special_tokens: bool = True,
) -> dict:
    """Convert text to token IDs.

    You must create a training session first to access the tokenizer.

    Args:
        training_run_id: Training session ID
        text: Text to tokenize
        add_special_tokens: Add BOS/EOS tokens (default: True)

    Returns:
        tokens: List of token IDs
        num_tokens: Number of tokens
    """
    try:
        client = _get_tinker_client()
        tokens = await client.tokenize(
            training_run_id=training_run_id,
            text=text,
            add_special_tokens=add_special_tokens,
        )
        return {"tokens": tokens, "num_tokens": len(tokens)}
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Decode token IDs back to text")
async def decode(
    training_run_id: str,
    tokens: list[int],
) -> dict:
    """Convert token IDs back to text.

    Args:
        training_run_id: Training session ID
        tokens: Token IDs to decode

    Returns:
        text: Decoded text string
    """
    try:
        client = _get_tinker_client()
        text = await client.decode(
            training_run_id=training_run_id,
            tokens=tokens,
        )
        return {"text": text}
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Prepare a training example from prompt and completion text")
async def prepare_training_example(
    training_run_id: str,
    prompt: str,
    completion: str,
) -> dict:
    """Convert prompt/completion text pair into training data format.

    This is the easiest way to create training data:
    1. Provide your input prompt
    2. Provide the desired completion
    3. Get back formatted data ready for training_forward_backward

    Args:
        training_run_id: Training session ID
        prompt: Input text (what the model sees)
        completion: Desired output (what the model should learn to produce)

    Returns:
        Training example dict with model_input and loss_fn_inputs
        ready to pass to training_forward_backward
    """
    try:
        client = _get_tinker_client()
        example = await client.prepare_training_example(
            training_run_id=training_run_id,
            prompt=prompt,
            completion=completion,
        )
        return example
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Prepare a training example for RL (PPO, CISPO, DRO)")
async def prepare_rl_example(
    training_run_id: str,
    prompt: str,
    completion: str,
    reward: float,
    old_logprobs: list[float] | None = None,
    baseline: float = 0.0,
) -> dict:
    """Prepare training data for reinforcement learning.

    Use this for PPO, CISPO, DRO, or importance_sampling loss functions.

    Typical RL workflow:
    1. Sample completions from model
    2. Score them with reward function
    3. Use this tool to format the data
    4. Call training_forward_backward with loss_fn="ppo"

    Args:
        training_run_id: Training session ID
        prompt: The input prompt
        completion: The generated completion (from sampling)
        reward: Reward score (higher = better, e.g., 1.0 for good, -1.0 for bad)
        old_logprobs: Log probs from when completion was sampled (optional)
        baseline: Baseline to subtract from reward (default: 0.0)

    Returns:
        Training example dict ready for forward_backward with RL loss functions
    """
    try:
        client = _get_tinker_client()
        example = await client.prepare_rl_example(
            training_run_id=training_run_id,
            prompt=prompt,
            completion=completion,
            reward=reward,
            old_logprobs=old_logprobs,
            baseline=baseline,
        )
        return example
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


# =============================================================================
# State Management Tools
# =============================================================================


@tool(description="Save model weights and optimizer state to a checkpoint")
async def save_training_state(
    training_run_id: str,
    name: str,
) -> dict:
    """Save model weights and optimizer state.

    Use this for training resumption with exact optimizer state.

    Args:
        training_run_id: Training session ID
        name: Checkpoint name (e.g., "step_1000", "epoch_5")

    Returns:
        path: Tinker path to saved checkpoint
        checkpoint_id: Checkpoint identifier
    """
    try:
        client = _get_tinker_client()
        result = await client.save_state(
            training_run_id=training_run_id,
            name=name,
        )
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Save weights optimized for sampling (faster, smaller)")
async def save_weights_for_sampling(
    training_run_id: str,
    name: str,
) -> dict:
    """Save weights optimized for inference/sampling.

    Faster and uses less storage than full state saves.

    Args:
        training_run_id: Training session ID
        name: Checkpoint name

    Returns:
        path: Tinker path to sampler weights
    """
    try:
        client = _get_tinker_client()
        result = await client.save_weights_for_sampler(
            training_run_id=training_run_id,
            name=name,
        )
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Load weights from a checkpoint (optimizer resets)")
async def load_training_state(
    training_run_id: str,
    tinker_path: str,
) -> dict:
    """Load model weights from a checkpoint.

    Note: Optimizer state will be reset.

    Args:
        training_run_id: Training session ID
        tinker_path: Path to checkpoint

    Returns:
        success: Whether load succeeded
        message: Status message
    """
    try:
        client = _get_tinker_client()
        result = await client.load_state(
            training_run_id=training_run_id,
            tinker_path=tinker_path,
        )
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Load weights and optimizer state from checkpoint")
async def load_training_state_with_optimizer(
    training_run_id: str,
    tinker_path: str,
) -> dict:
    """Load model weights and optimizer state from checkpoint.

    Use for exact training resumption.

    Args:
        training_run_id: Training session ID
        tinker_path: Path to checkpoint

    Returns:
        success: Whether load succeeded
    """
    try:
        client = _get_tinker_client()
        result = await client.load_state_with_optimizer(
            training_run_id=training_run_id,
            tinker_path=tinker_path,
        )
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


# =============================================================================
# Sampling Tools
# =============================================================================


@tool(description="Create a sampling client for text generation")
async def create_sampling_client(
    model_path: str | None = None,
    base_model: str | None = None,
) -> dict:
    """Create a sampling client for text generation.

    Args:
        model_path: Path to saved sampler weights (tinker:// path)
        base_model: Base model identifier (alternative to model_path)

    Returns:
        sampler_id: Sampler session ID for sampling operations
    """
    try:
        client = _get_tinker_client()
        sampler_id = await client.create_sampling_client(
            model_path=model_path,
            base_model=base_model,
        )
        return {"sampler_id": sampler_id, "model_path": model_path, "base_model": base_model}
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Generate text completions from a model")
async def sample_text(
    sampler_id: str,
    prompt_tokens: list[int],
    num_samples: int = 1,
    max_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
    stop: list[str] | None = None,
    include_prompt_logprobs: bool = False,
) -> dict:
    """Generate text completions from a trained model.

    Args:
        sampler_id: Sampler session ID
        prompt_tokens: Input token IDs (use tokenizer to encode)
        num_samples: Number of sequences to generate
        max_tokens: Maximum tokens per sequence
        temperature: Sampling temperature (higher = more random)
        top_p: Nucleus sampling threshold
        top_k: Top-k sampling (0 = disabled)
        seed: Random seed for reproducibility
        stop: Stop sequences to end generation
        include_prompt_logprobs: Include prompt token log probabilities

    Returns:
        sequences: List of generated sequences with token_ids, text, logprobs
        prompt_logprobs: Prompt token logprobs if requested
    """
    try:
        client = _get_tinker_client()
        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stop=stop or [],
        )
        result = await client.sample(
            sampler_id=sampler_id,
            prompt_tokens=prompt_tokens,
            num_samples=num_samples,
            sampling_params=params,
            include_prompt_logprobs=include_prompt_logprobs,
        )
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Compute log probabilities for prompt tokens")
async def compute_logprobs(
    sampler_id: str,
    prompt_tokens: list[int],
) -> dict:
    """Compute log probabilities for each token in a prompt.

    Args:
        sampler_id: Sampler session ID
        prompt_tokens: Input token IDs

    Returns:
        logprobs: List of log probabilities per token
    """
    try:
        client = _get_tinker_client()
        result = await client.compute_logprobs(
            sampler_id=sampler_id,
            prompt_tokens=prompt_tokens,
        )
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


# =============================================================================
# Training Run Management Tools
# =============================================================================


@tool(description="List your training runs")
async def list_training_runs(
    limit: int = 20,
    offset: int = 0,
) -> dict:
    """List your training runs.

    Args:
        limit: Maximum runs to return (default: 20)
        offset: Pagination offset

    Returns:
        training_runs: List of training run info
        total: Total count
    """
    try:
        client = _get_tinker_client()
        result = await client.list_training_runs(limit=limit, offset=offset)
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Get details about a training run")
async def get_training_run(
    training_run_id: str,
) -> dict:
    """Get training run details.

    Args:
        training_run_id: Training run ID

    Returns:
        Training run info including base_model, is_lora, created_at
    """
    try:
        client = _get_tinker_client()
        result = await client.get_training_run(training_run_id)
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Get training run info from a Tinker path")
async def get_training_run_by_path(
    tinker_path: str,
) -> dict:
    """Get training run info from a Tinker path.

    Args:
        tinker_path: Tinker path (e.g., "tinker://run-id/weights/000")

    Returns:
        Training run info
    """
    try:
        client = _get_tinker_client()
        result = await client.get_training_run_by_tinker_path(tinker_path)
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Get model info for a training session")
async def get_training_info(
    training_run_id: str,
) -> dict:
    """Get model architecture information.

    Args:
        training_run_id: Training run ID

    Returns:
        arch: Model architecture
        model_name: Full model name
        tokenizer_id: Tokenizer identifier
        lora_rank: LoRA rank if applicable
    """
    try:
        client = _get_tinker_client()
        result = await client.get_training_info(training_run_id)
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


# =============================================================================
# Checkpoint Management Tools
# =============================================================================


@tool(description="List checkpoints for a training run")
async def list_checkpoints(
    training_run_id: str,
) -> dict:
    """List checkpoints for a training run.

    Args:
        training_run_id: Training run ID

    Returns:
        checkpoints: List of checkpoint info
    """
    try:
        client = _get_tinker_client()
        result = await client.list_checkpoints(training_run_id)
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="List all your checkpoints across training runs")
async def list_user_checkpoints(
    limit: int = 100,
    offset: int = 0,
) -> dict:
    """List all your checkpoints.

    Args:
        limit: Maximum checkpoints to return
        offset: Pagination offset

    Returns:
        checkpoints: List of checkpoint info
    """
    try:
        client = _get_tinker_client()
        result = await client.list_user_checkpoints(limit=limit, offset=offset)
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Get signed URL to download checkpoint weights")
async def get_checkpoint_download_url(
    training_run_id: str,
    checkpoint_id: str,
) -> dict:
    """Get signed URL to download checkpoint archive.

    The archive contains LoRA adapter weights and config.

    Args:
        training_run_id: Training run ID
        checkpoint_id: Checkpoint ID

    Returns:
        url: Signed download URL
        expires_at: URL expiration timestamp
    """
    try:
        client = _get_tinker_client()
        result = await client.get_checkpoint_archive_url(training_run_id, checkpoint_id)
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Delete a checkpoint")
async def delete_checkpoint(
    training_run_id: str,
    checkpoint_id: str,
) -> dict:
    """Delete a checkpoint.

    Args:
        training_run_id: Training run ID
        checkpoint_id: Checkpoint ID

    Returns:
        success: Whether deletion succeeded
    """
    try:
        client = _get_tinker_client()
        await client.delete_checkpoint(training_run_id, checkpoint_id)
        return {"success": True, "deleted": checkpoint_id}
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Publish a checkpoint for public access")
async def publish_checkpoint(
    tinker_path: str,
) -> dict:
    """Publish a checkpoint for public access.

    Others can then load and use your weights.

    Args:
        tinker_path: Tinker path to checkpoint

    Returns:
        success: Whether publish succeeded
    """
    try:
        client = _get_tinker_client()
        await client.publish_checkpoint(tinker_path)
        return {"success": True, "published": tinker_path}
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Revoke public access to a checkpoint")
async def unpublish_checkpoint(
    tinker_path: str,
) -> dict:
    """Revoke public access to a checkpoint.

    Args:
        tinker_path: Tinker path to checkpoint

    Returns:
        success: Whether unpublish succeeded
    """
    try:
        client = _get_tinker_client()
        await client.unpublish_checkpoint(tinker_path)
        return {"success": True, "unpublished": tinker_path}
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


# =============================================================================
# Session Management Tools
# =============================================================================


@tool(description="List your Tinker sessions")
async def list_sessions(
    limit: int = 20,
    offset: int = 0,
) -> dict:
    """List your Tinker sessions.

    Args:
        limit: Maximum sessions to return
        offset: Pagination offset

    Returns:
        sessions: List of session info
    """
    try:
        client = _get_tinker_client()
        result = await client.list_sessions(limit=limit, offset=offset)
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Get session details")
async def get_session(
    session_id: str,
) -> dict:
    """Get session details.

    Args:
        session_id: Session ID

    Returns:
        Session info with training_run_ids and sampler_ids
    """
    try:
        client = _get_tinker_client()
        result = await client.get_session(session_id)
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Get sampler details")
async def get_sampler(
    sampler_id: str,
) -> dict:
    """Get sampler details.

    Args:
        sampler_id: Sampler ID

    Returns:
        Sampler info with base_model and model_path
    """
    try:
        client = _get_tinker_client()
        result = await client.get_sampler(sampler_id)
        return result.model_dump()
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


# =============================================================================
# OpenAI-Compatible API Tools
# =============================================================================


@tool(description="Generate text using OpenAI-compatible completions API")
async def oai_completions(
    model: str,
    prompt: str,
    max_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    stop: list[str] | None = None,
) -> dict:
    """Generate text using OpenAI-compatible completions endpoint.

    Args:
        model: Tinker sampler weight path (tinker://...)
        prompt: Input text prompt
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        stop: Stop sequences

    Returns:
        OpenAI-format completion response
    """
    try:
        client = _get_tinker_client()
        result = await client.oai_completions(
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
        return result
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


@tool(description="Chat with model using OpenAI-compatible chat completions API")
async def oai_chat_completions(
    model: str,
    messages: list[dict],
    max_tokens: int = 256,
    temperature: float = 1.0,
    top_p: float = 1.0,
    stop: list[str] | None = None,
) -> dict:
    """Chat using OpenAI-compatible chat completions endpoint.

    Args:
        model: Tinker sampler weight path (tinker://...)
        messages: Chat messages [{"role": "user", "content": "..."}]
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        stop: Stop sequences

    Returns:
        OpenAI-format chat completion response
    """
    try:
        client = _get_tinker_client()
        result = await client.oai_chat_completions(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
        )
        return result
    except TinkerError as e:
        return {"error": str(e), "status_code": e.status_code}


# =============================================================================
# Collect all tools
# =============================================================================


server.collect(
    # Server capabilities
    get_server_capabilities,
    # Training session management
    create_lora_training,
    create_training_from_checkpoint,
    create_training_from_checkpoint_with_optimizer,
    # Training operations
    training_forward,
    training_forward_backward,
    training_optim_step,
    # Tokenization & data prep
    tokenize,
    decode,
    prepare_training_example,
    prepare_rl_example,
    # State management
    save_training_state,
    save_weights_for_sampling,
    load_training_state,
    load_training_state_with_optimizer,
    # Sampling
    create_sampling_client,
    sample_text,
    compute_logprobs,
    # Training run management
    list_training_runs,
    get_training_run,
    get_training_run_by_path,
    get_training_info,
    # Checkpoint management
    list_checkpoints,
    list_user_checkpoints,
    get_checkpoint_download_url,
    delete_checkpoint,
    publish_checkpoint,
    unpublish_checkpoint,
    # Session management
    list_sessions,
    get_session,
    get_sampler,
    # OpenAI-compatible API
    oai_completions,
    oai_chat_completions,
)


# =============================================================================
# Main entry point
# =============================================================================


async def main() -> None:
    """Start MCP server on port 8080."""
    await server.serve(port=8080)


if __name__ == "__main__":
    asyncio.run(main())
