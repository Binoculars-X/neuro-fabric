using FluentAssertions;
using Neuro.Attention.Adam.BF16Weights;

namespace Neuro.Attention.Tests.Integration;

/// <summary>
/// BF16-weights counterpart of EmbedLazyAdamVsSoftwareTests: validates that LazyAdam
/// embedding approximation converges to the same loss as standard Adam within
/// documented tolerance, using CpuAdamBF16WeightsTransformerBus (w=BF16, m=FP32, v=FP32).
///
/// LazyAdam skips Adam update for unvisited embedding rows (gradient == 0).
/// For visited rows the update is bit-exact identical to standard BF16-weights Adam.
///
/// Two scenarios:
///   Dense  — all vocab tokens appear every step (cyclic corpus, V=8, T=8).
///             Lazy and standard Adam are bit-exact identical: zero rows skipped.
///   Sparse — only T=4 tokens appear per step out of V=32.
///             Lazy skips 28/32 rows. Unvisited rows always have g=0 AND m=v=0,
///             so standard Adam also computes delta=0 for them -- bit-exact.
/// </summary>
[Trait("Category", "Integration")]
public class EmbedLazyAdamBF16WeightsVsSoftwareTests
{
    private const float Lr    = 0.01f;
    private const int   Steps = 300;

    // ── Dense scenario (all tokens visited every step) ────────────────────────

    private const int DenseSeqLen    = 8;
    private const int DenseEmbedDim  = 32;
    private const int DenseNumHeads  = 2;
    private const int DenseFfDim     = 64;
    private const int DenseNumLayers = 2;
    private const int DenseVocabSize = 8;   // exactly matches seq length → all tokens visited

    [Fact]
    public void Dense_LazyAdam_BitExact_WithStandardAdam()
    {
        int[] tokens  = [1, 2, 3, 4, 5, 6, 7, 0];
        int[] targets = [2, 3, 4, 5, 6, 7, 0, 1];

        var stdConfig  = new TransformerBusConfig(
            DenseSeqLen, DenseEmbedDim, DenseNumHeads, DenseFfDim,
            DenseNumLayers, DenseVocabSize, new Random(42));
        var lazyConfig = new TransformerBusConfig(
            DenseSeqLen, DenseEmbedDim, DenseNumHeads, DenseFfDim,
            DenseNumLayers, DenseVocabSize, new Random(42), LazyAdam: true);

        var stdBus  = new CpuAdamBF16WeightsTransformerBus(stdConfig);
        var lazyBus = new CpuAdamBF16WeightsTransformerBus(lazyConfig);

        var stdLosses  = new float[Steps];
        var lazyLosses = new float[Steps];

        for (int i = 0; i < Steps; i++)
        {
            stdLosses[i]  = stdBus.TrainStep(tokens, targets, Lr);
            lazyLosses[i] = lazyBus.TrainStep(tokens, targets, Lr);
        }

        for (int i = 0; i < Steps; i++)
            lazyLosses[i].Should().Be(stdLosses[i],
                because: $"step {i}: dense-vocab lazy Adam must be bit-exact with standard Adam");
    }

    // ── Sparse scenario (T < V: only a fraction of rows visited per step) ─────

    private const int SparseSeqLen    = 4;
    private const int SparseEmbedDim  = 32;
    private const int SparseNumHeads  = 2;
    private const int SparseFfDim     = 64;
    private const int SparseNumLayers = 2;
    private const int SparseVocabSize = 32;  // 32 tokens, only 4 visited per step

    [Fact]
    public void Sparse_LazyAdam_BitExact_WithStandardAdam_WhenUnvisitedRowsNeverHaveMoments()
    {
        int[] tokens  = [1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1];

        var stdConfig  = new TransformerBusConfig(
            SparseSeqLen, SparseEmbedDim, SparseNumHeads, SparseFfDim,
            SparseNumLayers, SparseVocabSize, new Random(42));
        var lazyConfig = new TransformerBusConfig(
            SparseSeqLen, SparseEmbedDim, SparseNumHeads, SparseFfDim,
            SparseNumLayers, SparseVocabSize, new Random(42), LazyAdam: true);

        var stdBus  = new CpuAdamBF16WeightsTransformerBus(stdConfig);
        var lazyBus = new CpuAdamBF16WeightsTransformerBus(lazyConfig);

        float stdFinal  = 0f, lazyFinal = 0f;
        for (int i = 0; i < Steps; i++)
        {
            stdFinal  = stdBus.TrainStep(tokens, targets, Lr);
            lazyFinal = lazyBus.TrainStep(tokens, targets, Lr);
        }

        float.IsFinite(lazyFinal).Should().BeTrue("lazy Adam must not diverge");
        lazyFinal.Should().Be(stdFinal,
            $"sparse lazy Adam must be bit-exact with standard Adam when unvisited rows " +
            $"never accumulate moments (lazy={lazyFinal:G9} std={stdFinal:G9})");
    }

    /// <summary>
    /// Visited rows in the sparse case must produce identical weight updates to standard
    /// BF16-weights Adam (the visited-row guarantee, not just approximate convergence).
    /// </summary>
    [Fact]
    public void Sparse_LazyAdam_VisitedRows_MatchStandardAdam_AtEveryStep()
    {
        int[] tokens  = [1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1];

        var stdConfig  = new TransformerBusConfig(
            SparseSeqLen, SparseEmbedDim, SparseNumHeads, SparseFfDim,
            SparseNumLayers, SparseVocabSize, new Random(42));
        var lazyConfig = new TransformerBusConfig(
            SparseSeqLen, SparseEmbedDim, SparseNumHeads, SparseFfDim,
            SparseNumLayers, SparseVocabSize, new Random(42), LazyAdam: true);

        var stdBus  = new CpuAdamBF16WeightsTransformerBus(stdConfig);
        var lazyBus = new CpuAdamBF16WeightsTransformerBus(lazyConfig);

        for (int step = 0; step < 20; step++)
        {
            stdBus.TrainStep(tokens, targets, Lr);
            lazyBus.TrainStep(tokens, targets, Lr);

            foreach (int tok in tokens)
                for (int d = 0; d < SparseEmbedDim; d++)
                    lazyBus.Embedding.Weights[tok, d].Should().Be(
                        stdBus.Embedding.Weights[tok, d],
                        because: $"step={step} token={tok} dim={d}: visited row must be bit-exact");
        }
    }
}
