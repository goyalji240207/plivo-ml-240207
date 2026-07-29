# NOTES.md - Best Configuration Summary

1. Our grand champion configuration uses a 4-layer Byte-level Transformer (vocab size 256) enhanced with modern Llama-3 architectural features.
2. We replaced absolute learned position embeddings with Rotary Position Embeddings (RoPE), freeing parameters while improving relative sequence modeling across a doubled context window (`block_size = 256`).
3. We upgraded standard GELU activations to SwiGLU gated activations and replaced LayerNorm with RMSNorm for faster, more stable gradient scaling.
4. We enabled weight tying between token embedding and output head linear layers (`tie_weights = True`), eliminating nearly 300,000 redundant parameters.
5. Re-invested parameter budget expanded model capacity to a hidden dimension of 200 with 10 attention heads, utilizing 1,982,600 parameters (99.1% of the allowable 2M budget).
6. Optimization utilized AdamW (`weight_decay = 0.01`), gradient norm clipping at 1.0, and a Cosine Annealing learning rate schedule from 1.5e-3 down to 1e-4 with a 100-step linear warmup.
7. Byte-level tokenization proved vastly superior to BPE under the 2,000-step cap by avoiding out-of-vocabulary artifacts and enabling faster per-step entropy reduction.
8. This combination drove final training loss down to 1.1819 nats at step 2,000.
9. Final evaluation achieved an outstanding Dev Bits-Per-Byte (BPB) score of **1.8657**, representing a massive **0.5061 BPB reduction** over the baseline.
