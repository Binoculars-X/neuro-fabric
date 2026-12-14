using FluentAssertions;
using Neuro.Gpu.Adam;
using Neuro.Infrastructure.Datasets;
using TorchSharp;

namespace Neuro.Gpu.Tests;

/// <summary>
/// BUG-001 GPU smoke test: gradient accumulation with AdamTransformerBus.
///
/// Uses TinyStoriesSubsetLoader (1 % of corpus, ~minutes instead of 19 h) to verify
/// that the fixed AdamTransformerBus.TrainBatch produces meaningful loss reduction
/// in a short run.
///
/// Run conditions:
///   - CUDA must be available (skip otherwise)
///   - TinyStories cache must exist in %TEMP%\neurocore-cache\tinystories\
///     (build the cache by running TinyStoriesLoader once, or running the full training bat)
///
/// Mark as Slow — expected wall time ~2–5 minutes on a modern GPU.
/// </summary>
[Trait("Category", "Slow")]
[Trait("Category", "GPU")]
public class Bug001TinyStoriesSmokeTests
{
    // 700K model config (same as TinyStories production runs)
    private const int SeqLen    = 128;
    private const int EmbedDim  = 128;
    private const int NumHeads  = 4;
    private const int FfDim     = 384;
    private const int NumLayers = 4;
    private const float Lr      = 0.001f;
    private const int BatchSize = 8;
    private const int Steps     = 2_000; // ~16K samples — takes ~2 min on GPU

    private static bool CudaAvailable => torch.cuda.is_available();

    private static bool SubsetCacheExists =>
        File.Exists(Path.Combine(Path.GetTempPath(),
            "neurocore-cache", "tinystories", "tokens.bin"));

    /// <summary>
    /// Smoke test: AdamTransformerBus with batch=8 trains on TinyStories 1% subset.
    /// After 2000 batch steps the loss must decrease by at least 10% from the initial value.
    ///
    /// A 10% floor is conservative — the purpose is to detect NaN/divergence and
    /// confirm that gradient accumulation does not break the training loop.
    /// </summary>
    [SkippableFact]
    public void Bug001_GpuAdam_Batch8_ConvergesOnTinyStoriesSubset()
    {
        Skip.If(!CudaAvailable,    "CUDA not available");
        Skip.If(!SubsetCacheExists,
            "TinyStories cache missing — run 'neuro-train ... --dataset tinystories' once to build it.");

        var loader = new TinyStoriesSubsetLoader(0.01, msg => Console.WriteLine(msg));
        int vocabSize = TinyStoriesSubsetLoader.VocabSize;

        var bus = new AdamTransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                          NumLayers, vocabSize, new Random(42));

        var rng = new Random(0);

        // Warm up — record initial loss over 10 batches
        float initLoss = 0f;
        for (int i = 0; i < 10; i++)
        {
            var batchT = new int[BatchSize][];
            var batchG = new int[BatchSize][];
            for (int b = 0; b < BatchSize; b++)
                (batchT[b], batchG[b]) = loader.GetBatch(SeqLen, rng);
            initLoss += bus.TrainBatch(batchT, batchG, Lr);
        }
        initLoss /= 10f;

        // Main training loop
        float finalLoss = initLoss;
        for (int step = 10; step < Steps; step++)
        {
            var batchT = new int[BatchSize][];
            var batchG = new int[BatchSize][];
            for (int b = 0; b < BatchSize; b++)
                (batchT[b], batchG[b]) = loader.GetBatch(SeqLen, rng);
            finalLoss = bus.TrainBatch(batchT, batchG, Lr);

            if (step % 500 == 0)
                Console.WriteLine($"  step={step:N0}  loss={finalLoss:F4}");
        }

        Console.WriteLine($"BUG-001 smoke: initial={initLoss:F4}  final={finalLoss:F4}");

        float.IsFinite(finalLoss).Should().BeTrue(
            $"loss must not diverge to NaN/Inf (got {finalLoss})");
        finalLoss.Should().BeLessThan(initLoss * 0.90f,
            $"loss must drop ≥10%% in {Steps} steps (initial={initLoss:F4} final={finalLoss:F4})");
    }
}
