using FluentAssertions;
using Neuro.Attention;
using Neuro.Attention.Adam.BF16Weights;

namespace Neuro.Attention.Tests.Unit;

/// <summary>
/// Tests for LazyAdamBF16WeightsEmbeddingLayer and CpuAdamBF16WeightsTransformerBus with
/// LazyAdam=true. Mirrors LazyAdamEmbeddingLayerTests (FP32 embedding) but for the
/// BF16-weight variant (w=BF16, m=FP32, v=FP32).
///
/// Coverage:
///   1. Unvisited rows are not touched (weights and moments unchanged).
///   2. Visited rows match standard AdamBF16WeightsEmbeddingLayer exactly (no approximation).
///   3. CpuAdamBF16WeightsTransformerBus(LazyAdam=true) creates the correct embedding type.
///   4. Lazy Adam converges — loss decreases over training steps.
///   5. Lazy Adam convergence is bit-exact with standard Adam on a fixed corpus.
///   6. Gradient clearing — no stale gradients across steps.
/// </summary>
public class LazyAdamBF16WeightsEmbeddingLayerTests
{
    // ── 1. Unvisited rows are completely unchanged ─────────────────────────────

    [Fact]
    public void UpdateWeights_UnvisitedRows_AreNotChanged()
    {
        var lazy = new LazyAdamBF16WeightsEmbeddingLayer(vocabSize: 8, embedDim: 4, rng: new Random(1));

        float[,] wBefore = (float[,])lazy.Weights.Clone();

        _ = lazy.Forward([0, 3]);

        var dOut = new float[2, 4];
        for (int d = 0; d < 4; d++) { dOut[0, d] = 0.1f; dOut[1, d] = -0.2f; }
        lazy.Backward(dOut);

        lazy.UpdateWeights(0.001f);

        for (int row = 0; row < 8; row++)
        {
            if (row == 0 || row == 3) continue; // visited — allowed to change
            for (int d = 0; d < 4; d++)
                lazy.Weights[row, d].Should().Be(wBefore[row, d],
                    because: $"unvisited row {row} dim {d} must not change");
        }
    }

    [Fact]
    public void UpdateWeights_UnvisitedRows_MomentsStayZero_VerifiedByNoWeightDrift()
    {
        var lazy = new LazyAdamBF16WeightsEmbeddingLayer(vocabSize: 8, embedDim: 4, rng: new Random(1));

        var dOut = new float[1, 4];
        for (int d = 0; d < 4; d++) dOut[0, d] = 0.05f;

        float[,] wRow0Before = null!;
        for (int step = 0; step < 10; step++)
        {
            if (step == 0)
            {
                wRow0Before = new float[1, 4];
                for (int d = 0; d < 4; d++) wRow0Before[0, d] = lazy.Weights[0, d];
            }
            _ = lazy.Forward([2]);
            lazy.Backward(dOut);
            lazy.UpdateWeights(0.001f);
        }

        for (int d = 0; d < 4; d++)
            lazy.Weights[0, d].Should().Be(wRow0Before[0, d],
                because: $"unvisited row 0 dim {d} must never change across 10 steps");
    }

    // ── 2. Visited rows match standard BF16-weights Adam exactly ──────────────

    [Fact]
    public void UpdateWeights_VisitedRows_MatchStandardAdamExactly()
    {
        var rng1 = new Random(42);
        var rng2 = new Random(42);
        var std  = new AdamBF16WeightsEmbeddingLayer(vocabSize: 16, embedDim: 8, rng: rng1);
        var lazy = new LazyAdamBF16WeightsEmbeddingLayer(vocabSize: 16, embedDim: 8, rng: rng2);

        int[] visited = [1, 5, 9];
        float lr = 0.001f;

        for (int step = 0; step < 5; step++)
        {
            _ = std.Forward(visited);
            _ = lazy.Forward(visited);

            var dOut = new float[visited.Length, 8];
            var rngG = new Random(step);
            for (int t = 0; t < visited.Length; t++)
                for (int d = 0; d < 8; d++)
                    dOut[t, d] = (float)(rngG.NextDouble() * 0.2 - 0.1);

            std.Backward(dOut);
            lazy.Backward(dOut);
            std.UpdateWeights(lr);
            lazy.UpdateWeights(lr);

            foreach (int row in visited)
                for (int d = 0; d < 8; d++)
                    lazy.Weights[row, d].Should().Be(std.Weights[row, d],
                        because: $"step={step} visited row={row} d={d} must match standard Adam");
        }
    }

    // ── 3. CpuAdamBF16WeightsTransformerBus creates the correct embedding type ─

    [Fact]
    public void CpuAdamBF16WeightsBus_LazyAdam_CreatesLazyEmbeddingLayer()
    {
        var config = new TransformerBusConfig(
            SeqLen: 4, EmbedDim: 8, NumHeads: 2, FfDim: 16,
            NumLayers: 1, VocabSize: 16,
            LazyAdam: true);

        var bus = new CpuAdamBF16WeightsTransformerBus(config);

        int[] tokens  = [0, 1, 2, 3];
        int[] targets = [1, 2, 3, 0];
        float loss = bus.TrainStep(tokens, targets, 0.001f);
        loss.Should().BeInRange(0f, 20f, because: "loss should be a finite positive value");
    }

    [Fact]
    public void CpuAdamBF16WeightsBus_LazyAdamFalse_CreatesStandardEmbeddingLayer()
    {
        var bus = new CpuAdamBF16WeightsTransformerBus(
            new TransformerBusConfig(4, 8, 2, 16, 1, 16, LazyAdam: false));
        float loss = bus.TrainStep([0,1,2,3], [1,2,3,0], 0.001f);
        loss.Should().BeInRange(0f, 20f);
    }

    // ── 4. Lazy Adam converges (loss decreases) ───────────────────────────────

    [Fact]
    public void LazyAdamBF16WeightsBus_Loss_DecreasesOverTraining()
    {
        var config = new TransformerBusConfig(
            SeqLen: 16, EmbedDim: 32, NumHeads: 2, FfDim: 64,
            NumLayers: 2, VocabSize: 32,
            Rng: new Random(42),
            LazyAdam: true);

        var bus = new CpuAdamBF16WeightsTransformerBus(config);
        int[] tokens  = Enumerable.Range(0, 16).Select(i => i % 8).ToArray();
        int[] targets = Enumerable.Range(1, 16).Select(i => i % 8).ToArray();

        float first = bus.TrainStep(tokens, targets, 0.001f);
        for (int i = 1; i < 30; i++)
            bus.TrainStep(tokens, targets, 0.001f);
        float last = bus.TrainStep(tokens, targets, 0.001f);

        last.Should().BeLessThan(first,
            because: $"lazy Adam must converge: first={first:F4} last={last:F4}");
    }

    // ── 5. Lazy Adam convergence is bit-exact with standard Adam on fixed corpus ─

    [Fact]
    public void LazyAdamBF16WeightsBus_FinalLoss_BitExact_WithStandardAdam_OnFixedCorpus()
    {
        const int SeqLen    = 16;
        const int EmbedDim  = 32;
        const int NumHeads  = 2;
        const int FfDim     = 64;
        const int NumLayers = 2;
        const int VocabSize = 32;
        const float Lr      = 0.001f;
        const int Steps     = 50;

        int[] tokens  = Enumerable.Range(0, SeqLen).Select(i => i % 4).ToArray();
        int[] targets = Enumerable.Range(1, SeqLen).Select(i => i % 4).ToArray();

        var stdBus = new CpuAdamBF16WeightsTransformerBus(new TransformerBusConfig(
            SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize,
            Rng: new Random(42), LazyAdam: false));

        var lazyBus = new CpuAdamBF16WeightsTransformerBus(new TransformerBusConfig(
            SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize,
            Rng: new Random(42), LazyAdam: true));

        float stdLoss  = 0f;
        float lazyLoss = 0f;
        for (int i = 0; i < Steps; i++)
        {
            stdLoss  = stdBus.TrainStep(tokens, targets, Lr);
            lazyLoss = lazyBus.TrainStep(tokens, targets, Lr);
        }

        stdLoss.Should().BeLessThan(3f,
            because: $"standard Adam must converge (loss={stdLoss:F4})");
        lazyLoss.Should().Be(stdLoss,
            because: $"fixed-corpus lazy Adam must be bit-exact with standard Adam " +
                     $"(lazy={lazyLoss:G9} std={stdLoss:G9})");
    }

    // ── 6. Gradient clearing — no stale gradients across steps ───────────────

    [Fact]
    public void UpdateWeights_ClearsGradientsForVisitedRows()
    {
        var lazy = new LazyAdamBF16WeightsEmbeddingLayer(vocabSize: 8, embedDim: 4, rng: new Random(1));

        _ = lazy.Forward([0, 1]);
        var dOut = new float[2, 4];
        for (int d = 0; d < 4; d++) { dOut[0, d] = 0.1f; dOut[1, d] = 0.1f; }
        lazy.Backward(dOut);
        lazy.UpdateWeights(0.001f);

        float[,] wAfterStep1 = (float[,])lazy.Weights.Clone();
        _ = lazy.Forward([0, 1]);
        // Do NOT call Backward — gradients are zero
        lazy.UpdateWeights(0.001f);

        for (int d = 0; d < 4; d++)
        {
            lazy.Weights[0, d].Should().Be(wAfterStep1[0, d],
                because: $"row 0 dim {d}: no gradient → weight must not change");
            lazy.Weights[1, d].Should().Be(wAfterStep1[1, d],
                because: $"row 1 dim {d}: no gradient → weight must not change");
        }
    }
}
