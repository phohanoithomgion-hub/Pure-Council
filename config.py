from dataclasses import dataclass
# backbone gốc 640, thought gốc 1024


@dataclass
class CouncilConfig:
    d_model_backbone: int = 512
    num_layers: int = 1
    blocks_per_layer: int = 12
    delta_layers_per_block: int = 3
    vocab_size: int = 50257

    d_model_thought: int = 768
    ffn_hidden_dim: int = 2048
    moe_num_prototypes: int = 8
    dynamic_hidden: int = 2048
    multidim_base: int = 2048

    engram_table_size: int = 80000
    engram_mem_dim: int = 64

    max_seq_len: int = 512
    pretrain_max_tokens_per_packed_batch: int = 512
    sliding_window: int = 512

    global_num_heads: int = 8
    global_num_kv_heads: int = 2
    head_dim: int = 64

    delta_num_k_heads: int = 8
    delta_num_v_heads: int = 8
    delta_head_dim: int = 64
    delta_conv_size: int = 4
    delta_chunk_size: int = 64
    delta_state_dtype: str = "float32"

    sft_batch_size: int = 16
    sft_grad_accum: int = 8
    sft_lr: float = 1e-4
    sft_warmup: int = 2000
    use_lora: bool = False
    lora_rank: int = 16
    lora_alpha: int = 32
    sft_epochs: int = 1
    sft_max_tokens: int = 50_000_000_000
    sft_total_steps: int = 20000
    save_every_ratio: float = 1

    rezero_alpha_init: float = 1.0
    layerscale_gamma_init: float = 1.0
    deepnorm_alpha: float = 1.0
    gradient_clip_norm: float = 1.0

    backbone_checkpoint: bool = True
    attention_checkpoint: bool = True

    pretrain_batch_size: int = 20
    pretrain_grad_accum: int = 20
    pretrain_lr: float = 5e-4
    pretrain_lr_warmdown_steps: int = 50
    pretrain_warmup: int = 500
    pretrain_max_tokens: int = 30_000_000_000_000
    pretrain_max_steps: int = 10_000_000
    pretrain_save_every_ratio: float = 0.0005
    pretrain_use_packing: bool = False
    pretrain_beta2: float = 0.9871
    pretrain_dataset_configs: list = None
    pretrain_curriculum_phases: list = None
    pretrain_steps_per_phase: list = None

    rl_batch_size: int = 8
    rl_grad_accum: int = 16
    rl_lr: float = 2e-5
    rl_epochs: int = 1
    rl_max_tokens: int = 50_000_000_000
    rl_total_steps: int = 90000
    rl_clip_epsilon: float = 0.2
    rl_beta: float = 0.01
    rl_max_new_tokens: int = 256
    sample_every_n_steps: int = 500
    rl_temperature: float = 0.8
    rl_format_weight: float = 0.3
    rl_accuracy_weight: float = 1.0
    rl_log_every_n_samples: int = 10
    rl_thinking_min_chars: int = 20
    use_cache: bool = True

    max_samples_per_dataset: int = 2_000_000_000
    num_workers: int = 0

    device: str = "cuda"
    dtype: str = "bfloat16"
    seed: int = 42

    inference_repetition_penalty: float = 1.2
    inference_no_repeat_ngram_size: int = 3

    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"


def get_config():
    config = CouncilConfig()
    if config.pretrain_dataset_configs is None:
        config.pretrain_dataset_configs = [
            "xerv_pure",
            "automathtext-v2-ultra",
            "fineweb-edu",
            "fineweb",
            "dclm-baseline",
        ]
    return config