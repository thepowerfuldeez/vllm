# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only imu_1 model."""

from __future__ import annotations

import math
from collections.abc import Iterable
from itertools import islice
from typing import Any

import torch
from torch import nn

from vllm.attention import Attention
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    DEFAULT_VOCAB_PADDING_SIZE,
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.imu_1 import Imu1Config

from .interfaces import SupportsLoRA, SupportsPP
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    extract_layer_index,
    is_pp_missing_parameter,
    make_layers,
    maybe_prefix,
)


class Imu1RMSNorm(nn.Module):
    """RMSNorm with optional fixed position scaling factor."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        position_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.rms_norm = RMSNorm(hidden_size, eps=eps)
        # Expose the underlying parameter so weight names match HF checkpoints.
        self.weight = self.rms_norm.weight
        self.register_buffer(
            "position_scale",
            torch.tensor(position_scale, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        out = self.rms_norm(x, residual)
        if isinstance(out, tuple):
            hidden_states, residual_out = out
            return hidden_states * self.position_scale, residual_out
        return out * self.position_scale


class Imu1QKNorm(nn.Module):
    """Lightweight Q/K L2 normalization with a learned gain."""

    def __init__(self, context_length: int) -> None:
        super().__init__()
        # Keep the same initialization as the training reference.
        gain_value = math.log2(float(context_length**2 - context_length))
        self.gain = nn.Parameter(torch.tensor([gain_value], dtype=torch.float32))

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_dtype = q.dtype
        k_dtype = k.dtype
        q = q.float()
        k = k.float()

        q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-8)
        k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-8)

        gain = self.gain.to(q)
        q = q * gain
        return q.to(q_dtype), k.to(k_dtype)


class Imu1Attention(nn.Module):
    def __init__(
        self,
        config: Imu1Config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.use_qk_norm = bool(getattr(config, "attn_qknorm", False))
        self.use_value_residual = bool(getattr(config, "attn_val_residual", False))
        gating_cfg = getattr(config, "attn_gating", False)
        if gating_cfg and gating_cfg is True:
            gating_cfg = "per-head"
        self.gating = gating_cfg

        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            max_position=config.max_position_embeddings,
            base=config.rope_theta,
            is_neox_style=False,
        )

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.attn_gate = None
        if self.gating:
            if self.gating in ("per-head", "elementwise"):
                gate_out = (
                    self.total_num_heads
                    if self.gating == "per-head"
                    else config.hidden_size
                )
            elif self.gating == "per-head-hd":
                gate_out = self.total_num_heads
            else:
                raise ValueError(f"Unsupported gating {self.gating}")
            self.attn_gate = ColumnParallelLinear(
                config.hidden_size,
                gate_out,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.attn_gate",
            )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        scaling = 1.0 if self.use_qk_norm else self.head_dim**-0.5
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

        self.qk_norm = Imu1QKNorm(self.head_dim) if self.use_qk_norm else None
        if self.use_value_residual:
            self.alpha1 = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
            self.alpha2 = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
            self.value_scale = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))
        else:
            self.register_buffer("alpha1", torch.tensor([1.0]), persistent=False)
            self.register_buffer("alpha2", torch.tensor([0.0]), persistent=False)
            self.register_buffer("value_scale", torch.tensor([1.0]), persistent=False)
        self.value_norm_eps = 1e-8

    def _mix_values(
        self, v: torch.Tensor, value_residual: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if value_residual is None:
            v1 = v
        else:
            v1 = value_residual.view_as(v)
        denom = torch.rsqrt(
            self.alpha1.square() + self.alpha2.square() + self.value_norm_eps
        ).to(v)
        mixed = (
            self.value_scale.to(v)
            * (self.alpha1.to(v) * v + self.alpha2.to(v) * v1)
            * denom
        )
        return mixed, mixed

    def _apply_gating(
        self, attn_output: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if self.attn_gate is None:
            return attn_output
        gate_input = (
            hidden_states
            if self.gating != "per-head-hd"
            else hidden_states[..., : self.head_dim]
        )
        gate, _ = self.attn_gate(gate_input)
        if self.gating == "elementwise":
            return attn_output * gate.sigmoid()

        gate = gate.view(*hidden_states.shape[:-1], -1, 1).sigmoid()
        attn_output = attn_output.view(-1, self.num_heads, self.head_dim)
        attn_output = gate * attn_output
        return attn_output.view(-1, self.q_size)

    def forward(
        self,
        positions: torch.Tensor,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        value_residual: torch.Tensor | None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)

        q, k = self.rotary_emb(positions, q, k)

        if self.qk_norm is not None:
            q, k = self.qk_norm(q, k)

        mixed_v, value_residual_out = self._mix_values(v, value_residual)
        attn_out = self.attn(
            q.reshape(-1, self.q_size),
            k.reshape(-1, self.kv_size),
            mixed_v.reshape(-1, self.kv_size),
        )
        attn_out = self._apply_gating(attn_out, hidden_states)
        output[:], _ = self.o_proj(attn_out)
        return value_residual_out


class Imu1MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.up_proj = ColumnParallelLinear(
            hidden_size,
            intermediate_size * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation {hidden_act}. Only silu is supported."
            )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.up_proj(x)
        x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x


class Imu1DecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config: Imu1Config = vllm_config.model_config.hf_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config

        position_scale = 1.0
        if getattr(config, "layernorm_scaling", False):
            # Layer positions are 1-indexed in the reference implementation.
            layer_idx = extract_layer_index(prefix)
            position_scale = 1.0 / math.sqrt(float(layer_idx + 1))

        self.self_attn = Imu1Attention(
            config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = Imu1MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = Imu1RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            position_scale=position_scale,
        )
        self.post_attention_layernorm = Imu1RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
            position_scale=position_scale,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        value_residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Follow the HF reference: pre-norm -> attention -> add residual,
        # post-norm -> MLP -> add residual.
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        attn_output = torch.empty_like(hidden_states)
        value_residual = self.self_attn(
            positions=positions,
            output=attn_output,
            hidden_states=hidden_states,
            value_residual=value_residual,
        )
        hidden_states = residual + attn_output

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, value_residual


class Imu1Model(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
    ):
        super().__init__()
        config: Imu1Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        lora_config = vllm_config.lora_config

        self.config = config
        self.quant_config = quant_config
        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank or (
            config.tie_word_embeddings and get_pp_group().is_last_rank
        ):
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "embed_tokens"),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Imu1DecoderLayer(vllm_config=vllm_config, prefix=prefix),
            prefix=f"{prefix}.layers",
        )
        self.norm = (
            Imu1RMSNorm(config.hidden_size, eps=config.rms_norm_eps, position_scale=1.0)
            if get_pp_group().is_last_rank
            else PPMissingLayer()
        )

        self.aux_hidden_state_layers: tuple[int, ...] = tuple()
        # Simplified intermediate tensor scaffolding (PP size is 1 in our runs).
        self.make_empty_intermediate_tensors = (
            lambda batch_size, dtype, device: IntermediateTensors({})
        )
        self.lora_config = lora_config

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)  # type: ignore[arg-type]
            )
            value_residual: torch.Tensor | None = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            value_residual = intermediate_tensors.get("value_residual")

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, new_value_residual = layer(
                positions, hidden_states, value_residual
            )
            if value_residual is None:
                value_residual = new_value_residual

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "value_residual": value_residual,
                }
            )

        hidden_states = self.norm(hidden_states)
        return hidden_states


class Imu1ForCausalLM(nn.Module, SupportsPP, SupportsLoRA):
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
    }
    embedding_modules = {
        "embed_tokens": "input_embeddings",
        "lm_head": "output_embeddings",
    }
    embedding_padding_modules = ["lm_head"]

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config: Imu1Config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        lora_config = vllm_config.lora_config
        self.config = config
        self.lora_config = lora_config

        self.model = Imu1Model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        if get_pp_group().is_last_rank:
            self.unpadded_vocab_size = config.vocab_size
            if lora_config:
                self.unpadded_vocab_size += lora_config.lora_extra_vocab_size
            self.lm_head = ParallelLMHead(
                self.unpadded_vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                padding_size=(
                    DEFAULT_VOCAB_PADDING_SIZE
                    if not lora_config
                    else lora_config.lora_vocab_padding_size
                ),
                quant_config=quant_config,
                prefix=maybe_prefix(prefix, "lm_head"),
            )
            if config.tie_word_embeddings:
                self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
            self.logits_processor = LogitsProcessor(
                self.unpadded_vocab_size, config.vocab_size
            )
        else:
            self.lm_head = PPMissingLayer()

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        hidden_states = self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )
        if not get_pp_group().is_last_rank:
            return hidden_states

        assert isinstance(hidden_states, torch.Tensor)
        return hidden_states

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    _column_parallel_weights = [
        "model.layers.*.self_attn.qkv_proj.weight",
        "model.layers.*.self_attn.attn_gate.weight",
        "model.layers.*.mlp.up_proj.weight",
    ]
    _row_parallel_weights = [
        "model.layers.*.self_attn.o_proj.weight",
        "model.layers.*.mlp.down_proj.weight",
    ]
    _no_split_weights = [
        "embed_tokens.weight",
        "lm_head.weight",
    ]

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> set[str]:
        params_dict = dict(self.named_parameters())
        loaded_params = set()
        for name, loaded_weight in weights:
            if name not in params_dict or is_pp_missing_parameter(name, self):
                continue
            param = params_dict[name]
            weight_loader_fn = getattr(param, "weight_loader", default_weight_loader)
            weight_loader_fn(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params
