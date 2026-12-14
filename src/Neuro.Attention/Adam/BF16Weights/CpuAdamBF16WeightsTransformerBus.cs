using Neuro.Attention.Adam;
using Neuro.Attention.Adam.BF16Weights;

namespace Neuro.Attention;

/// <summary>
/// CPU Adam BF16-Weights TransformerBus — correct silicon architecture.
///
/// Design: w=BF16, m=FP32, v=FP32
///
/// Memory per 100K param chip (vs float32 Adam, vs BF16-moments):
///   float32 Adam:      w=FP32 + m=FP32 + v=FP32  → 3 × 400 KB = 1.2 MB
///   BF16 moments:      w=FP32 + m=BF16 + v=BF16  → 400 + 200 + 200 = 800 KB  (convergence gap!)
///   BF16 weights (this): w=BF16 + m=FP32 + v=FP32 → 200 + 400 + 400 = 1.0 MB ← 17% saving, zero penalty
///
/// Key insight (Dettmers 2021 / ICLR 2022):
///   Adam convergence is determined by moment precision, not weight precision.
///   BF16 weights cause only ~0.007 update noise (one BF16 LSB at typical LR).
///   BF16 moments cause systematic gradient underestimation — convergence lag.
///
/// Expected result: convergence curve matches FP32 Adam (GPU/CPU) exactly.
/// Flag: --adam-cpu-bf16w
/// </summary>
public class CpuAdamBF16WeightsTransformerBus : TransformerBus
{
    /// <summary>
    /// Construct from a <see cref="TransformerBusConfig"/>. Preferred — add behaviour
    /// flags to the config instead of modifying constructors.
    /// </summary>
    public CpuAdamBF16WeightsTransformerBus(TransformerBusConfig config) : base(config) { }

    /// <summary>Positional overload — all existing call sites compile unchanged.</summary>
    public CpuAdamBF16WeightsTransformerBus(int seqLen, int embedDim, int numHeads, int ffDim,
                                             int numLayers, int vocabSize, Random? rng = null)
        : this(new TransformerBusConfig(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, rng)) { }

    protected override AttentionLayer CreateLayer(int seqLen, int embedDim, int numHeads, int ffDim, Random rng)
        => new AdamBF16WeightsAttentionLayer(seqLen, embedDim, numHeads, ffDim, rng);

    protected override EmbeddingLayer CreateEmbedding(int vocabSize, int embedDim, Random rng)
        => Config.LazyAdam
            ? new LazyAdamBF16WeightsEmbeddingLayer(vocabSize, embedDim, rng)
            : new AdamBF16WeightsEmbeddingLayer(vocabSize, embedDim, rng);

    /// <summary>
    /// Gradient-accumulation fix (BUG-001): accumulates gradients over the full batch,
    /// then fires a single Adam update at the correct step number.
    /// Mirrors CpuAdamTransformerBus.TrainBatch exactly.
    /// </summary>
    public override float TrainBatch(int[][] tokensBatch, int[][] targetsBatch, float lr)
    {
        int B = tokensBatch.Length;
        if (B == 1) return TrainStep(tokensBatch[0], targetsBatch[0], lr);

        // Enter accumulation mode — UpdateWeights / ApplyUpdate become no-ops
        foreach (var layer in _layers)
            layer.BeginGradAccumulation();
        ((AdamEmbeddingLayer)_embedding).BeginGradAccumulation();

        float totalLoss = 0f;
        int savedStep = GlobalStep;

        for (int i = 0; i < B; i++)
        {
            GlobalStep = savedStep; // prevent GlobalStep from inflating per sample
            totalLoss += TrainStep(tokensBatch[i], targetsBatch[i], lr);
        }

        // Advance GlobalStep exactly once for the whole batch
        GlobalStep = savedStep;
        int step = ++GlobalStep;

        // Flush: scale accumulated grads by 1/B and run single Adam update
        foreach (var layer in _layers)
            layer.FlushGradAccumulation(lr, step, B);
        ((AdamEmbeddingLayer)_embedding).FlushGradAccumulation(lr, B);

        return totalLoss / B;
    }

    public static CpuAdamBF16WeightsTransformerBus Load(string path, bool lazyAdam = false)
    {
        var c = ReadConfig(path);
        var bus = new CpuAdamBF16WeightsTransformerBus(TransformerBusConfig.From(c, new Random(0), lazyAdam));
        var (_, tensors) = NeuroFile.Read(path);
        bus.LoadWeightsFrom(tensors);
        bus.GlobalStep = c.GlobalStep;
        return bus;
    }
}
