# gMLP causal gate sequence length

Reviewed `aflah02:fix_gmlp_gate_seq_len` at `3f8cabc` against its parent and merge base with `upstream/main`, `1a84247`. The training fix is correct. NeoX transposes embedding output to `[sequence, batch, hidden]` before the block, so dimension zero gives the number of active rows and columns in the learned spatial projection. The branch also makes a separate generation issue reachable with ordinary multi-token prompts. [Branch](runs/3f8cabc/commit.txt) · [Parent](runs/3f8cabc/base.txt) · [Input layout](https://github.com/aflah02/gpt-neox/blob/3f8cabc3db4a969b9846603a7d78b59ceaf2cf3d/megatron/model/gpt2_model.py#L101) · [Projection](https://github.com/aflah02/gpt-neox/blob/3f8cabc3db4a969b9846603a7d78b59ceaf2cf3d/megatron/model/gmlp.py#L73)

## P2 fix in the working tree

Generation requires explicit `recompute: true` for a model containing any gMLP or aMLP layer. The shared token generator raises `ValueError` before its first model forward when the setting is false or omitted. With recomputation enabled, each generated token uses a fresh full-context forward. [Tested patch against `3f8cabc`](runs/require-recompute/tested.patch)

All 51 CPU cases passed across the generation suite, the gMLP suite, and the independent gradient checks. The two gate-specific generation cases checked both the exception for explicit false and the scores for explicit true. [CPU results](runs/require-recompute/cpu.log)

On one H100, pure gMLP, pure aMLP, and both combinations with global attention rejected the default setting in sequential and one-stage pipeline execution. With `recompute: true`, all eight configurations matched an independent full-prefix forward exactly at each of four generation steps. [GPU probe](verify_hybrid.py) · [H100 results](runs/require-recompute/hybrid.log)

## Review finding at `3f8cabc`

**P2 — Cached generation loses the gMLP/aMLP prefix after the first generated token.** The default generator processes the prompt once and then sends a single new token on each forward. That makes the gate select `weight[:1, :1]` and `bias[:1]` on every subsequent call. The correct position needs a later weight row, its bias, and the earlier gate activations. In aMLP, tiny attention also constructs its keys and values from the current input alone. Set `recompute: true` when generating with either block. [Decode loop](https://github.com/aflah02/gpt-neox/blob/3f8cabc3db4a969b9846603a7d78b59ceaf2cf3d/megatron/text_generation_utils.py#L311) · [Gate and tiny attention](https://github.com/aflah02/gpt-neox/blob/3f8cabc3db4a969b9846603a7d78b59ceaf2cf3d/megatron/model/gmlp.py#L46) · [Generation entry point](https://github.com/aflah02/gpt-neox/blob/3f8cabc3db4a969b9846603a7d78b59ceaf2cf3d/generate.py#L34)

On one H100, each trained FP32 model processed the same four-token prompt, `[17, 29, 53, 71]`, with both modes. All vocabulary logits agreed exactly at prefill. Both modes picked the same first token, so the second step also had identical token history. [Per-model results](runs/3f8cabc/branch-model.json)

| Layer | Maximum absolute logit difference on step 2 | Different second greedy token across 512 other prompts |
| --- | ---: | ---: |
| gMLP | 0.00252324 | 0/512 |
| aMLP | 0.00464578 | 0/512 |
| Global attention control | 0.00000012 | 0/512 |

The 512 four-token prompts came from a fixed seed and ran in batches of 32. The observed effect was on the returned scores. All three models kept the same greedy tokens across this sweep. [Generation comparison](model.py) · [Parity results](runs/3f8cabc/cached-decode.log)

The parent control loaded the same trained weights. With a one-token prompt and batch size one, both revisions could decode, and both showed the same second-step discrepancy to five decimal places. With the four-token prompt and batch size one, the parent failed during prefill at the spatial projection. The branch now accepts that prompt and returns incorrect scores on the next step. The parent's full-context reference used 16 independent copies of the prompt so its original gate could process all 16 positions. [Parent results](runs/3f8cabc/base-model.json) · [Branch results](runs/3f8cabc/branch-model.json)

## Training and gate correctness

| Check | Result |
| --- | --- |
| Branch regression suite | All 11 CPU cases passed, including shorter runtime sequences, both layer types, the numerical causal gate reference, and future-token isolation. [Branch log](runs/3f8cabc/cpu.log) |
| Same suite against the parent | Nine cases failed in the projection with matrix shape errors. Only the two full-block controls with sequence length and microbatch both 16 passed. [Parent log](runs/3f8cabc/base.log) |
| Independent backward check | All five FP64 cases matched an explicit sum over each token's history for outputs and gradients of the input, projection weight and bias, and normalization parameters. Masked and unused projection entries had zero gradient. Cases include one token and a batch larger than the configured sequence limit. [Test](test_gradients.py) · [Log](runs/3f8cabc/gradients.log) |
| Single-H100 FP32 training | Each one-layer model completed three NeoX Adam updates on a fixed synthetic batch of two 16-token sequences. gMLP loss went from 6.27935 to 5.25096 and aMLP from 6.29928 to 5.25715. Both gates learned nonzero weights below the diagonal and retained zeros above it. [Measurements](runs/3f8cabc/branch-model.json) · [Trainer log](runs/3f8cabc/branch-model.log) |
| Single-H100 FP16 pipeline training | A reduced-width, one-layer version of the shipped gMLP preset retained its 2,048-token sequence, microbatch of four, one pipeline stage, and activation checkpointing. All three optimizer steps completed, with losses of 6.25228, 6.21693, and 6.19350. The probe used hidden size 64, synthetic tokens, PyTorch Adam, static loss scale 128, and zero warmup. [Preset](https://github.com/aflah02/gpt-neox/blob/3f8cabc3db4a969b9846603a7d78b59ceaf2cf3d/configs/gmlp_small.yml) · [Overrides](preset.py) · [Trainer log](runs/3f8cabc/preset.log) |

## Reproduce

Place this testing repository at `logs/fix_gmlp_gate_seq_len_testing/` inside the NeoX checkout. The generation guard tests use the [reviewed patch](runs/require-recompute/tested.patch) on top of `3f8cabc`. Run from the NeoX repository root in an environment with its dependencies and pytest. The GPU profiles use one CUDA device and a local NCCL process group. Set `NEOX_TEST_PYTHON` to select the Python interpreter. The recorded CPU run used PyTorch 2.13.0+cpu and the H100 run used PyTorch 2.5.1+cu121. Both used the pinned DeeperSpeed revision `0c91f204` and Transformers 4.51.3. [CPU versions](runs/3f8cabc/environment-cpu.log) · [GPU versions](runs/3f8cabc/branch-model.log) · [Runner](run.sh)

```bash
bash logs/fix_gmlp_gate_seq_len_testing/run.sh cpu base gradients
CUDA_VISIBLE_DEVICES=0 bash logs/fix_gmlp_gate_seq_len_testing/run.sh preset
CUDA_VISIBLE_DEVICES=0 bash logs/fix_gmlp_gate_seq_len_testing/run.sh hybrid
```

Each invocation creates a directory under `runs/`. The `base` profile copies the branch gate tests into a temporary archive of the parent and verifies all nine expected failures. The `hybrid` profile checks the explicit generation requirement on pure and mixed models. To reproduce the original cached-logit discrepancy on the unmodified commit `3f8cabc`, run the historical `gpu` profile. Its parity check exits 1 at that revision. [Parent assertions](check_base.py) · [Generation guard probe](verify_hybrid.py) · [Historical parity check](check_decode.py)
