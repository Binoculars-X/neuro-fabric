using Neuro.Attention.Adam.BF16;

namespace Neuro.Attention;

/// <summary>
/// CPU Adam BF16 TransformerBus — ASIC silicon reference for BF16 moment storage.
///
/// Weights: float32 (unchanged from SGD reference).
/// Moments m and v: BF16 (ushort) — halves moment SRAM vs float32 Adam.
///
/// Memory per 100K param chip:
///   float32 Adam:  3 × 400 KB = 1.2 MB
///   BF16 Adam:     400 KB (weights) + 2 × 200 KB (moments) = 800 KB  ← this class
///   SGD:           400 KB (weights only)
///
/// Convergence should match float32 Adam closely — Adam moments are smooth signals,
/// 7 mantissa bits in BF16 is sufficient precision for β₁·m + (1-β₁)·g updates.
/// </summary>
public class CpuAdamBF16TransformerBus : TransformerBus
{
    public CpuAdamBF16TransformerBus(int seqLen, int embedDim, int numHeads, int ffDim,
                                      int numLayers, int vocabSize, Random? rng = null)
        : base(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, rng) { }

    protected override AttentionLayer CreateLayer(int seqLen, int embedDim, int numHeads, int ffDim, Random rng)
        => new AdamBF16AttentionLayer(seqLen, embedDim, numHeads, ffDim, rng);

    protected override EmbeddingLayer CreateEmbedding(int vocabSize, int embedDim, Random rng)
        => new AdamBF16EmbeddingLayer(vocabSize, embedDim, rng);
}
