import os
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    expert_parallel_size: int = 1
    enforce_eager: bool = False
    is_multimodal: bool = False
    master_port: int = 2333
    shm_name: str = field(default_factory=lambda: f"streamingvllm_{uuid4().hex}", init=False)
    shm_size: int = 2 * 1024 * 1024 * 1024  # 2GB
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    enable_spec_decode: bool = False
    spec_decode_mode: str = "off"
    # Hybrid (Qwen3.5) fields
    is_hybrid: bool = False
    layer_types: tuple = ()
    num_full_layers: int = 0
    num_linear_layers: int = 0

    def __post_init__(self):
        self.model = os.path.expanduser(os.fspath(self.model))
        if not os.path.isdir(self.model):
            raise FileNotFoundError("Expected a local model directory")
        if not any(Path(self.model).glob("*.safetensors")):
            raise FileNotFoundError("The model directory must contain .safetensors weights")
        if not 1 <= self.master_port <= 65535:
            raise ValueError("master_port must be between 1 and 65535")
        if self.kvcache_block_size <= 0 or self.kvcache_block_size % 256:
            raise ValueError("kvcache_block_size must be a positive multiple of 256")
        if min(self.max_num_batched_tokens, self.max_model_len, self.max_num_seqs) < 1:
            raise ValueError("Model length and scheduling budgets must be positive")
        if not 0 < self.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if min(self.tensor_parallel_size, self.expert_parallel_size) < 1 or self.world_size > 8:
            raise ValueError("TP and EP must be positive with TP * EP <= 8")
        if self.spec_decode_mode not in {"off", "graph2"}:
            raise ValueError("spec_decode_mode must be 'off' or 'graph2'")
        if self.spec_decode_mode == "graph2":
            self.enable_spec_decode = True
        if self.enable_spec_decode and self.spec_decode_mode == "off":
            self.spec_decode_mode = "graph2"
        if not self.enable_spec_decode:
            self.spec_decode_mode = "off"
        self.hf_config = AutoConfig.from_pretrained(self.model, local_files_only=True)

        text_config = getattr(self.hf_config, "text_config", self.hf_config)
        kv_heads = text_config.num_key_value_heads
        if kv_heads % self.tensor_parallel_size:
            raise ValueError(
                f"TP={self.tensor_parallel_size} must divide {kv_heads} KV heads; "
                "KV-head replication is not implemented. For MoE, use EP for additional GPUs."
            )

        max_pe = getattr(text_config, "max_position_embeddings", None)
        if max_pe:
            self.max_model_len = min(self.max_model_len, max_pe)

        if hasattr(self.hf_config, "vision_config"):
            self.is_multimodal = True

        # Detect hybrid (Qwen3.5): has layer_types with linear_attention
        lt = getattr(text_config, "layer_types", None)
        if lt and "linear_attention" in lt:
            self.is_hybrid = True
            self.layer_types = tuple(lt)
            self.num_full_layers = sum(1 for t in lt if t == "full_attention")
            self.num_linear_layers = sum(1 for t in lt if t == "linear_attention")

    @property
    def world_size(self):
        return self.tensor_parallel_size * self.expert_parallel_size
