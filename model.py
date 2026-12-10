"""Exercise native NeoX training and greedy generation on a single GPU."""

import json
import math
import sys
import traceback
from pathlib import Path

import deepspeed
import torch
import torch.distributed as dist
import transformers

from megatron import mpu, training
from megatron.initialize import _initialize_distributed, _set_random_seed
from megatron.model.gmlp import SpatialGatingUnit
from megatron.neox_arguments import NeoXArgs
from megatron.text_generation_utils import stream_tokens
from megatron.utils import Timers


def make_args(layer, *additional_layers, pipe_parallel_size=0):
    layers = [layer, *additional_layers]
    args = NeoXArgs.from_dict(dict(
        global_num_gpus=1, model_parallel_size=1, pipe_parallel_size=pipe_parallel_size,
        num_layers=len(layers), hidden_size=64, num_attention_heads=4, gmlp_attn_dim=16,
        attention_config=layers, seq_length=16, max_position_embeddings=16,
        pos_emb="learned", precision="fp32", norm="layernorm", no_weight_tying=True,
        hidden_dropout=0.0, attention_dropout=0.0, checkpoint_activations=False,
        partition_activations=False, layernorm_fusion=False,
        scaled_upper_triang_masked_softmax_fusion=False, scaled_masked_softmax_fusion=False,
        optimizer={"type": "cpu_torch_adam", "params": {"lr": 0.002}},
        train_micro_batch_size_per_gpu=2, gradient_accumulation_steps=1,
        train_iters=3, lr_decay_iters=3, lr_decay_style="constant", warmup=0.0,
        tokenizer_type="CharLevelTokenizer", user_script="train.py", data_path="synthetic",
        use_wandb=False, return_logits=True, seed=1234,
    ))
    args.configure_distributed_args()
    args.build_tokenizer()
    return args


def train(args, engine, optimizer, scheduler):
    gates = [m for m in engine.module.modules() if isinstance(m, SpatialGatingUnit)]
    assert len(gates) == int(args.attention_config[0] in ("gmlp", "amlp"))
    for gate in gates:
        assert gate.proj.weight.count_nonzero() == 0
    generator = torch.Generator().manual_seed(195)
    shape = (args.train_micro_batch_size_per_gpu, args.seq_length + 1)
    tokens = torch.randint(3, 256, shape, generator=generator)
    losses = []
    for step in range(1, 4):
        args.iteration = step - 1
        metrics, skipped = training.train_step(
            args, Timers(False, None, None), iter([{"text": tokens}]), engine, optimizer, scheduler
        )
        loss = metrics["lm_loss"].item()
        assert math.isfinite(loss) and skipped == 0 and engine.global_steps == step
        losses.append(loss)
    details = {"losses": losses}
    for gate in gates:
        weights = gate.proj.weight.detach()
        assert weights.triu(1).count_nonzero() == 0
        lower = weights.tril(-1).abs().max().item()
        assert math.isfinite(lower) and lower > 0
        details["max_off_diagonal_gate_update"] = lower
    return details


def decode(args, engine, prompt, batch, recompute):
    engine.module.inference_mode(use_cache=not recompute)
    scores, tokens = [], []
    for ids, _, _, logits, _ in stream_tokens(
        args, engine, [prompt.copy() for _ in range(batch)], eos_token_id=-1, maximum_tokens=2,
        recompute=recompute, temperature=0.0,
    ):
        scores.append(logits[-1].detach().cpu().clone())
        tokens.append(ids[0, len(prompt) + len(tokens)].item())
    assert len(scores) == 2 and torch.isfinite(torch.stack(scores)).all()
    return torch.stack(scores), tokens


def compare_decode(args, engine, prompt, revision, layer):
    # On the base, the old gate only accepts a full-length recomputation when
    # the batch is at least that long. The duplicate rows have identical tokens.
    reference_batch = args.seq_length if revision == "base" else 1
    reference, full_tokens = decode(args, engine, prompt, reference_batch, True)
    try:
        cached, cached_tokens = decode(args, engine, prompt, 1, False)
    except RuntimeError as exc:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        if (revision == "base" and layer != "global" and len(prompt) > 1
                and Path(frame.filename).name == "gmlp.py" and "F.linear" in frame.line
                and ("size" in str(exc) or "shapes" in str(exc))):
            return {"prefill_error": str(exc), "projection": frame.line, "recomputed_tokens": full_tokens}
        raise
    torch.testing.assert_close(cached[0], reference[0], rtol=1e-5, atol=2e-5)
    assert cached_tokens[0] == full_tokens[0]
    if layer == "global":
        torch.testing.assert_close(cached, reference, rtol=1e-5, atol=2e-5)
    return {
        "max_abs_logit_difference": (cached - reference).abs().amax(1).tolist(),
        "cached_tokens": cached_tokens, "recomputed_tokens": full_tokens,
        "logits_match": torch.allclose(cached, reference, rtol=1e-5, atol=2e-5),
    }


def compare_greedy_tokens(args, engine, layer):
    generator = torch.Generator().manual_seed(716)
    prompts = torch.randint(3, 256, (512, 4), generator=generator)
    changed = 0
    example = None
    for batch in prompts.split(32):
        outputs = []
        for recompute in (True, False):
            engine.module.inference_mode(use_cache=not recompute)
            for ids, *_ in stream_tokens(args, engine, batch.tolist(), eos_token_id=-1,
                                         maximum_tokens=2, recompute=recompute):
                generated = ids[:, 4:6].cpu().clone()
            outputs.append(generated)
        full, cached = outputs
        assert torch.equal(full[:, 0], cached[:, 0])
        differences = torch.where(full[:, 1] != cached[:, 1])[0]
        changed += len(differences)
        if example is None and len(differences):
            i = differences[0].item()
            example = {"prompt": batch[i].tolist(), "recomputed": full[i].tolist(),
                       "cached": cached[i].tolist()}
    if layer == "global":
        assert changed == 0
    return {"prompts": len(prompts), "different_second_token": changed, "first_example": example}


def main(revision, weights_dir, results_dir, checkout):
    assert Path(training.__file__).resolve().parents[1] == checkout.resolve()
    args = make_args("gmlp")
    _initialize_distributed(args)
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        print("ENV", sys.version, torch.__version__, deepspeed.__version__,
              transformers.__version__, torch.cuda.get_device_name(), training.__file__, flush=True)
        report = {}
        for layer in ("gmlp", "amlp", "global"):
            args = make_args(layer)
            _set_random_seed(args.seed)
            engine, optimizer, scheduler, _ = training.setup_model_and_optimizer(args)
            path = weights_dir / f"{layer}.pt"
            if revision == "branch":
                details = train(args, engine, optimizer, scheduler)
                torch.save(engine.module.state_dict(), path)
            else:
                engine.module.load_state_dict(torch.load(path, weights_only=True))
                details = {}
            for prompt in ([17], [17, 29, 53, 71]):
                details[f"prompt_{len(prompt)}"] = compare_decode(args, engine, prompt, revision, layer)
            if revision == "branch":
                details["greedy_sweep"] = compare_greedy_tokens(args, engine, layer)
            report[layer] = details
            print("RESULT", layer, json.dumps(details), flush=True)
        (results_dir / f"{revision}-model.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1], *(Path(arg) for arg in sys.argv[2:]))
