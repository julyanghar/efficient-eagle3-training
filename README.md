# Efficient EAGLE-3 Drafter Training

This repository trains EAGLE-3 speculative-decoding drafters with **structure-aware execution**: three changes to how the training step runs that remove recurrent work which cannot affect the loss and reuse projection work shared by several computations. The training objective is unchanged; only the execution changes.

It is built on [SpecForge](https://github.com/sgl-project/SpecForge) (forked at commit `de0ea2f`); the original SpecForge README is kept as [README.specforge.md](README.specforge.md).

| Optimization | What it removes or reuses | Switch |
|---|---|---|
| **C1** Loss-reachable recurrent execution | TTT computations that cannot reach any supervised loss | `trim_backbone_rows`, `trim_backbone_step0` |
| **C2** Fused attention for retained queries | Writing and re-reading public-only attention outputs for a separate merge | `eagle3_attention_mode: fused_eager` |
| **C3** Shared-source projection reuse | Repeated token-side Q/K/V projection of the same source token | `static_token_qkv` |

**One RTX 6000 Ada (48 GB), Qwen3-8B target, one epoch:** on ShareGPT, training is 1.48×–2.59× faster than SpecForge, AngelSpec, TorchSpec and Speculators; on long agent traces (DRAgent) it is 5.26× faster than AngelSpec. Peak memory is the lowest of all five on both datasets. See [Results](#results).

## Contents

- [Where the work goes in EAGLE-3 training](#where-the-work-goes-in-eagle-3-training)
- [C1: Loss-reachable recurrent execution](#c1-loss-reachable-recurrent-execution)
- [C2: Fused attention for retained queries](#c2-fused-attention-for-retained-queries)
- [C3: Shared-source projection reuse](#c3-shared-source-projection-reuse)
- [Quick start](#quick-start)
- [Results](#results)
- [Acknowledgements and license](#acknowledgements-and-license)

## Where the work goes in EAGLE-3 training

An EAGLE-3 drafter is a single decoder layer. Training unrolls it for $k$ steps over the same sequence (training-time test, TTT; $k=7$ here): step 1 reads the target model's features, and each later step at a position reads that position's output from the previous step. Every step runs Q/K/V projections, attention, the MLP, the output head and the loss for every position. Attention at each step reads two kinds of keys: the step-1 K/V of the causal prefix (*public*, shared by all queries) and the query's own K/V from earlier steps (*private*).

The loss, however, is applied only to selected target tokens — typically the assistant's output. System prompts, user turns and tool results stay in the sequence as context but carry no loss. In agent traces this context dominates: in the 1,800 DRAgent training traces used below, the median sample has 6.7% of its tokens supervised.

Existing trainers execute every (position, step) computation densely and project the same token-side input again at every step. C1–C3 remove these two kinds of work.

## C1: Loss-reachable recurrent execution

![C1](docs/figures/c1_loss_reachable_execution.svg)

Let computation $(r, j)$ be start position $r$ at TTT step $j$; it predicts token $r+j+1$. With $S$ the set of supervised target positions and $L$ the sequence length,

$$D_j=\{\,s-j-1 \mid s\in S,\ 1\le s-j-1\le L\,\},\qquad R_j=\bigcup_{u=j}^{k} D_u .$$

$D_j$ holds the computations at step $j$ that produce a supervised loss; $R_j$ holds those that must run because they, or a later step on the same TTT path, produce one. The sets are nested ($R_{j+1}\subseteq R_j$), so every retained computation also keeps its same-path predecessors.

- **TTT steps $\ge 2$:** the whole recurrent cell (Q/K/V, attention, output projection, MLP) runs only on $R_j$.
- **TTT step 1:** K/V are still built for every position, because every retained query attends to the full public prefix; Q, attention, output projection and the MLP run only on $R_1$.
- **Why the result is unchanged:** a computation outside $R_j$ feeds neither a selected loss nor any later computation on a path that does, so dropping it changes neither the loss nor any gradient. The loss is still normalized by the original sequence length.

Switches: `trim_loss_positions` (output head and loss only at supervised positions; prerequisite), `trim_backbone_rows`, `trim_backbone_step0`, `trim_backbone_kernel: flex`.

## C2: Fused attention for retained queries

![C2](docs/figures/c2_fused_retained_attention.svg)

After C1, each step has a compact set of queries whose original positions may be non-contiguous. Each query attends to a causal public prefix of the step-1 K/V plus a few private entries from its own path. A split implementation computes the public part first, writes the public output and its log-sum-exp (LSE) to memory, and merges the private part in a second pass. C2 computes both partitions in one forward kernel with a single online-softmax state,

$$O=\frac{Z_{\mathcal P}O_{\mathcal P}+Z_{\mathcal H}O_{\mathcal H}}{Z_{\mathcal P}+Z_{\mathcal H}},$$

where $Z_{\mathcal X}$ and $O_{\mathcal X}$ are the softmax normalizer and normalized output over the public ($\mathcal P$) or private ($\mathcal H$) keys. Only the final output and LSE are kept for backward, which accumulates gradients from both partitions. This is the same attention, computed in a different order.

Switch: `eagle3_attention_mode: fused_eager` (requires `attention_backend: fa`, batch size 1, one GPU, and the C1 switches above).

## C3: Shared-source projection reuse

![C3](docs/figures/c3_shared_source_projection.svg)

Computation $(r, j)$ reads token embedding $e_{r+j}$, so every computation on one anti-diagonal ($r+j=a$) reads the same token. Splitting each projection $X\in\{Q,K,V\}$ into token-side and hidden-side blocks,

$$z^X_{r,j}=W^X_e e_{r+j}+W^X_h h_{r,j-1}+b^X=t^X_{r+j}+W^X_h h_{r,j-1},\qquad t^X_a=W^X_e e_a+b^X,$$

C3 computes the token-side partial $t^X_a$ once per source position and reuses it; each computation still projects its own hidden state $h_{r,j-1}$. Gradients from every use are summed into the shared partial, so the loss and gradients are unchanged. Q partials are needed only for the source positions read by queries that C1 keeps at step 1; K/V partials cover all positions.

Switch: `static_token_qkv: true` (requires the C1 switches, `attention_backend: fa`, batch size 1).

## Quick start

**Install.** The environment follows SpecForge (`pyproject.toml` pins `torch==2.11.0`). C2 needs FlashAttention:

```bash
pip install -e ".[fa]"
```

The results below were produced with PyTorch 2.11.0+cu130.

**Prepare offline target features** with SpecForge's capture script (Qwen3-8B as the target; adjust `--nproc_per_node` to your GPUs):

```bash
torchrun --standalone --nproc_per_node=4 scripts/prepare_hidden_states.py \
  --target-model-path Qwen/Qwen3-8B --strategy eagle3 \
  --draft-model-config configs/qwen3-8b-eagle3.json --chat-template qwen \
  --data-path /path/to/train.jsonl --num-samples 20000 --max-length 4096 \
  --batch-size 1 --output-path ./cache/hidden_states/qwen3-8b-sharegpt
```

The two input files used in the results (normalized ShareGPT conversations and DRAgent agent traces) and the exact capture settings are published as the Hugging Face dataset [`julyanghar/Effi-Eagle3-Train-Dataset`](https://huggingface.co/datasets/julyanghar/Effi-Eagle3-Train-Dataset).

**Train** with C1 + C2 + C3:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
specforge train -c examples/configs/offline/colocated/qwen3-8b-eagle3-structure-aware-offline.yaml
```

The [example config](examples/configs/offline/colocated/qwen3-8b-eagle3-structure-aware-offline.yaml) is the recipe used in [Results](#results): warm start from `Tengyunw/qwen3_8b_eagle3`, batch size 1, TTT 7, learning rate 2e-5 with cosine decay and 5% warmup, gradient clipping 0.5. It also enables a few runtime options (fused AdamW, MLP activation recomputation, chunked accuracy metric, no FSDP wrapper on one GPU, no per-step `empty_cache`); each is documented in [`specforge/config/schema.py`](specforge/config/schema.py). When warm-starting, leave `model.vocab_mapping_path` unset so the checkpoint's own `d2t/t2d` mapping is kept (see the comment in the config).

The config also turns on memory-saving options (`eagle3_v5_*`): samples with no reachable supervised position return a zero loss without running the unroll, and the MLP and the output head/loss are recomputed in backward for steps with at least 2,048 rows. Removing these six lines shortened a ShareGPT epoch from 4,982.0 s to 4,820.0 s but raised the allocated peak from 11.876 GiB to 14.899 GiB (same GPU, same round).

## Results

Wall time for one training epoch (process launch to exit) and peak GPU memory in GiB. "Ours" is the [example config](examples/configs/offline/colocated/qwen3-8b-eagle3-structure-aware-offline.yaml).

**ShareGPT** (19,500 training conversations, 19,500 optimizer steps)

| | SpecForge | AngelSpec | TorchSpec | Speculators | **Ours** |
|---|---:|---:|---:|---:|---:|
| Training time | 12,916.0 s | 8,537.2 s | 7,360.5 s | 12,234.3 s | **4,982.0 s** |
| Speedup of ours | 2.59× | 1.71× | 1.48× | 2.46× | — |
| PyTorch allocated peak | 17.581 | 12.845 | 13.697 † | 22.073 † | **11.876** |
| PyTorch reserved peak | 26.455 | 15.973 | 19.844 † | 24.428 † | **12.371** |
| GPU memory (NVML) peak | 27.410 | 17.047 | 21.33 † | 26.14 † | **13.326** |

**DRAgent** (1,800 deep-research agent traces, 1,800 optimizer steps)

| | SpecForge | AngelSpec | TorchSpec | Speculators | **Ours** |
|---|---:|---:|---:|---:|---:|
| Training time | — | 3,004.4 s | — | — | **571.6 s** |
| Speedup of ours | — | 5.26× | — | — | — |
| PyTorch allocated peak | 37.533 | 17.740 | 17.722 † | 42.684 † | **12.425** |
| PyTorch reserved peak | 40.342 | 25.363 | 25.424 † | 45.314 † | **12.949** |
| GPU memory (NVML) peak | 41.297 | 26.438 | 26.91 † | 47.03 † | **13.904** |

**DRAgent, all frameworks** (a fixed 100-sample set trained for 20 passes, 2,000 optimizer steps; median of two runs) ‡

| | SpecForge | AngelSpec | TorchSpec | Speculators | **Ours** ‡ |
|---|---:|---:|---:|---:|---:|
| Training time | 3,502.31 s | 3,184.45 s | 2,751.65 s | 4,058.96 s | **935.85 s** |
| Speedup of ours | 3.74× | 3.40× | 2.94× | 4.34× | — |

† Measured on a fixed 100-sample set from the same dataset. — Not measured on this data.

‡ Ours in this table is the earlier build of this code (same C1 and C3, compiled fused attention).

## Acknowledgements and license

This work builds on [SpecForge](https://github.com/sgl-project/SpecForge) by the SGLang team and is released under the same MIT license ([LICENSE](LICENSE)). See [NOTICE](NOTICE) for what was changed.
