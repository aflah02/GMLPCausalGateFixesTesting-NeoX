"""Check that spatial gates require recomputation and preserve the full prefix."""

import pytest
import torch
import torch.distributed as dist

from megatron import mpu, training
from megatron.initialize import _initialize_distributed, _set_random_seed
from megatron.model.gmlp import SpatialGatingUnit
from megatron.text_generation_utils import forward_model, get_batch, stream_tokens
from model import make_args


@torch.no_grad()
def check(layers, pipe_size):
    args = make_args(*layers, pipe_parallel_size=pipe_size)
    _set_random_seed(args.seed)
    engine, *_ = training.setup_model_and_optimizer(args, use_cache=True)
    gate, = [m for m in engine.module.modules() if isinstance(m, SpatialGatingUnit)]
    gate.proj.weight.normal_(std=0.2)
    gate.proj.bias.normal_()
    engine.module.inference_mode(use_cache=True)
    prompt = [17, 29, 53, 71]
    with pytest.raises(ValueError, match="recompute: true"):
        next(stream_tokens(args, engine, [prompt], maximum_tokens=1))

    streamed = []
    for ids, _, _, scores, _ in stream_tokens(
        args, engine, [prompt], maximum_tokens=4, eos_token_id=-1, recompute=True
    ):
        length = len(prompt) + len(streamed)
        streamed.append((ids[:, :length].clone(), scores[-1].clone()))
    assert len(streamed) == 4

    engine.module.inference_mode(use_cache=False)
    deltas = []
    for prefix, scores in streamed:
        engine.module.clear_cache()
        tokens, mask, positions = get_batch(args, prefix)
        expected = forward_model(engine, (tokens, positions, mask), args.is_pipe_parallel)[0, -1]
        torch.testing.assert_close(scores, expected, rtol=1e-5, atol=2e-5)
        deltas.append((scores - expected).abs().max().item())
    print(f"PASS layers={layers} pipe={pipe_size} cached=rejected max_abs_per_step={deltas}", flush=True)


if __name__ == "__main__":
    _initialize_distributed(make_args("global"))
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for pipe_size in (0, 1):
            for layers in [("gmlp",), ("amlp",), ("global", "gmlp"), ("global", "amlp")]:
                check(layers, pipe_size)
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()
