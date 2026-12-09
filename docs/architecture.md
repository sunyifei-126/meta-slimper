# Architecture and implementation choices

Let `R` denote requests, `C` padded candidates, `N` padded history length, `K` knowledge-base slots, `d` model width, `H` heads, `q` query slots, and `t` template slots. `d/H` is the width of one head.

```mermaid
flowchart LR
  U[User sparse features] --> S[Sparse tokens]
  E[Historical events] --> T[Event tokenizer]
  I[Candidate sparse features] --> X[Initial knowledge base]
  D[User and candidate dense features] --> R[Refine]
  X --> Q[Queries and templates]
  S --> A[Select]
  T --> A
  Q --> A
  A --> M[Match]
  Q --> M
  M --> R
  R --> K[Updated knowledge base]
  K --> Q
  K --> P[Task embeddings and logits]
```

## Trace the equations

| Paper equation | Operation | Code |
| --- | --- | --- |
| 13, 14 | Slot projection and initialization | `SegmentLinear`, `SlimPer.initialize` |
| 1, 16 | Event fusion and local context | `FeatureTokenizer` |
| 2, 7 | Queries and templates | `SlimPerLayer.query`, `.templates` |
| 4, 5 | Parametric sparse selection | `SparseSelection` |
| 6 | Sequence selection | `SequenceSelection` |
| 8, 9 | Explicit relevance matrices | `SlimPerLayer.forward` |
| 10 | Normalized scores and residual refinement | `SlimPerLayer.refine` |
| 11 | Layerwise task embeddings | `SlimPer.readouts` |

These references correspond to the public paper's method and appendices. [SlimPer PDF](https://arxiv.org/pdf/2607.12281)

## Tensor flow

`SegmentLinear` multiplies the slot dimension with a learned matrix. An input `[..., input_slots, d]` becomes `[..., output_slots, d]`.

The initial knowledge base has shape `[R,C,K,d]`. Each layer obtains queries `[R,C,q,d]` and templates `[R,C,t,d]`. Selection returns `[R,H,C,q,d/H]`. Headwise products produce `[R,H,C,q,t]`, which are rearranged and flattened per candidate before RMS normalization. The refinement MLP combines both matching streams, a projected knowledge base, and user/candidate dense vectors. Its output is reshaped to `[R,C,K,d]` and added residually.

Each task receives a learned embedding from the chosen layers. Embeddings are summed across layers and projected by task-specific weights into binary logits. All task losses use logits directly.

## Choices exposed for reproduction

The implementation uses the equation form of residual refinement, with RMS normalization on matching scores. Head splitting partitions the embedding width and preserves independent matching matrices per head. The paper's head count and several MLP details are unspecified, so presets make these choices explicit.

- Sparse selection compresses query and feature slots separately to one slot each, concatenates their vectors, and emits `H*q*F` weights from a SiLU MLP. The weights are signed and unconstrained.
- Event content uses shared embedding tables where configured. Engagement combines categorical action and bucketed watch time. Temporal information combines learned positions and `floor(log2(1 + seconds))` buckets, clipped to the configured range.
- The local encoder is a left-padded convolution over content embeddings. Events are ordered oldest to newest. This keeps context causal within the available history.
- Dense values are normalized by the data producer, then projected through MLPs. User and candidate dense vectors join every refinement step.
- Default training uses AdamW and gradient clipping at 5. The paper specifies Shampoo with learning rate 0.05 for its industrial experiments. Optimizer and data differences must be recorded in comparisons.

## Request sharing and memory

Sparse user tokens and event tokens are constructed once per request. Sequence attention reshapes candidate queries into `[R,H,C*q,d/H]`, with keys and values `[R,H,N+1,d/H]`. A zero sentinel is valid only when a request has no history, so an all-masked softmax has a defined zero output. Candidates never enter one another's key/value sets.

The code delegates the usual attention path to PyTorch SDPA. Backend selection depends on device, dtype, shape and mask. Its math backend can materialize attention scores with `O(R*H*C*q*N)` storage. `return_details=True` deliberately uses explicit attention to export these weights. Knowledge-base state is `O(R*C*K*d)`, while total training memory also includes tokenization, gradients, MLP activations and the selected attention backend. Measure these separately when studying long histories. [PyTorch SDPA documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)

Attention weights describe the model's retrieval behavior. Causal explanations of recommendations require additional interventions or analyses.
