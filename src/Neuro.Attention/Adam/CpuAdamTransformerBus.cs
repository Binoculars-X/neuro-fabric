using Neuro.Attention.Adam;

namespace Neuro.Attention;

/// <summary>
/// CPU Adam TransformerBus — pure C# float32 Adam optimizer.
/// FPGA/ASIC prototype: identical algorithm to AdamTransformerBus (GPU/TorchSharp) but
/// runs entirely in managed C# with no framework dependency. This is the silicon reference
/// for BF16 Adam ASIC implementation.
///
/// Each weight matrix maintains float32 first-moment (m) and second-moment (v) arrays.
/// Memory: 3× SGD weight footprint (w + m + v). BF16 variant halves this to 1.5×.
/// </summary>
public class CpuAdamTransformerBus : TransformerBus
{
    /// <summary>
    /// Construct from a <see cref="TransformerBusConfig"/>. Preferred — add behaviour
    /// flags to the config instead of modifying constructors.
    /// <code>
    ///   var bus = new CpuAdamTransformerBus(new TransformerBusConfig(
    ///       SeqLen: 4, EmbedDim: 48, NumHeads: 4, FfDim: 144,
    ///       NumLayers: 4, VocabSize: 256, LazyAdam: true));
    /// </code>
    /// </summary>
    public CpuAdamTransformerBus(TransformerBusConfig config) : base(config) { }

    /// <summary>Positional overload — all existing call sites compile unchanged.</summary>
    public CpuAdamTransformerBus(int seqLen, int embedDim, int numHeads, int ffDim,
                                  int numLayers, int vocabSize, Random? rng = null)
        : this(new TransformerBusConfig(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, rng)) { }

    protected override AttentionLayer CreateLayer(int seqLen, int embedDim, int numHeads, int ffDim, Random rng)
        => new AdamAttentionLayer(seqLen, embedDim, numHeads, ffDim, rng);

    protected override EmbeddingLayer CreateEmbedding(int vocabSize, int embedDim, Random rng)
        => Config.LazyAdam
            ? new LazyAdamEmbeddingLayer(vocabSize, embedDim, rng)
            : new AdamEmbeddingLayer(vocabSize, embedDim, rng);

    /// <summary>
    /// Gradient-accumulation fix (BUG-001): accumulates gradients over the full batch,
    /// then fires a single Adam update at the correct step number.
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

    public static CpuAdamTransformerBus Load(string path, bool lazyAdam = false)    {
        var c = ReadConfig(path);
        var bus = new CpuAdamTransformerBus(TransformerBusConfig.From(c, new Random(0), lazyAdam));
        var (_, tensors) = NeuroFile.Read(path);
        bus.LoadWeightsFrom(tensors);
        bus.GlobalStep = c.GlobalStep;
        return bus;
    }

    /// <summary>
    /// Adam step counter from the embedding layer — advances once per TrainStep call.
    /// With BUG-001 unfixed (CPU path), TrainBatch(B) increments this B times per batch call.
    /// Post-fix it should advance exactly once per TrainBatch call.
    /// </summary>
    public int EmbeddingAdamStep => (_embedding as AdamEmbeddingLayer)?.AdamStep ?? -1;
}
