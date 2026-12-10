"""Run the shipped gMLP preset at its original sequence and microbatch sizes."""

import json

import torch
import torch.distributed as dist

from megatron import mpu, training
from megatron.initialize import _initialize_distributed, _set_random_seed
from megatron.neox_arguments import NeoXArgs
from model import train


def main():
    args = NeoXArgs.from_ymls(["configs/gmlp_small.yml"], overwrite_values={
        "global_num_gpus": 1, "num_layers": 1, "hidden_size": 64, "num_attention_heads": 4,
        "train_iters": 3, "warmup": 0.0, "gradient_accumulation_steps": 1,
        "tokenizer_type": "CharLevelTokenizer", "data_path": "synthetic", "user_script": "train.py",
        "optimizer": {"type": "cpu_torch_adam", "params": {"lr": 0.0006}},
        "fp16": {"enabled": True, "loss_scale": 128}, "use_wandb": False,
    })
    args.configure_distributed_args()
    args.build_tokenizer()
    _initialize_distributed(args)
    try:
        _set_random_seed(args.seed)
        engine, optimizer, scheduler, _ = training.setup_model_and_optimizer(args)
        assert args.checkpoint_activations and args.is_pipe_parallel
        assert (args.seq_length, args.train_micro_batch_size_per_gpu) == (2048, 4)
        assert next(engine.module.parameters()).dtype == torch.float16
        result = train(args, engine, optimizer, scheduler)
        print("PRESET", json.dumps(result), flush=True)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
