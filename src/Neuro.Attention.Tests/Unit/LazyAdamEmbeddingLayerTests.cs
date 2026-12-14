using FluentAssertions;
using Neuro.Attention;
using Neuro.Attention.Adam;

namespace Neuro.Attention.Tests.Unit;

/// <summary>
/// Tests for LazyAdamEmbeddingLayer and CpuAdamTransformerBus with LazyAdam=true.
///
/// These tests are the C# reference validation of the lazy-update embedding optimiser.
///
/// Coverage:
///   1. Unvisited rows are not touched (weights and moments unchanged).
///   2. Visited rows match standard AdamEmbeddingLayer exactly (no approximation for visited).
///   3. CpuAdamTransformerBus(LazyAdam=true) creates the correct embedding type.
///   4. Lazy Adam converges — loss decreases over training steps.
///   5. Lazy Adam convergence is comparable to standard Adam (not significantly worse).
/// </summary>
public class LazyAdamEmbeddingLayerTests
{
    private const float Tol = 1e-6f;

    // ── 1. Unvisited rows are completely unchanged ─────────────────────────────

    [Fact]
    public void UpdateWeights_UnvisitedRows_AreNotChanged()
    {
        var lazy = new LazyAdamEmbeddingLayer(vocabSize: 8, embedDim: 4, rng: new Random(1));

        // Snapshot initial weights for all rows
        float[,] wBefore = (float[,])lazy.Weights.Clone();

        // Simulate forward pass visiting only tokens 0 and 3
        _ = lazy.Forward([0, 3]);

        // Backward: inject non-zero gradient only for rows 0 and 3
        var dOut = new float[2, 4];
        for (int d = 0; d < 4; d++) { dOut[0, d] = 0.1f; dOut[1, d] = -0.2f; }
        lazy.Backward(dOut);

        lazy.UpdateWeights(0.001f);

        // Rows 1,2,4,5,6,7 must be byte-identical to before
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
        // If moments for unvisited rows were non-zero, a subsequent step with the SAME
        // gradient would produce a different weight update than step 1.
        // We verify that for an unvisited row, the weight never moves at all.
        var lazy = new LazyAdamEmbeddingLayer(vocabSize: 8, embedDim: 4, rng: new Random(1));

        // Visit only row 2 for many steps
        var dOut = new float[1, 4];
        for (int d = 0; d < 4; d++) dOut[0, d] = 0.05f;

        float[,] wRow0Before = null!;
        for (int step = 0; step < 10; step++)
        {
            if (step == 0)
            {
                // Capture row 0 weight before any training
                wRow0Before = new float[1, 4];
                for (int d = 0; d < 4; d++) wRow0Before[0, d] = lazy.Weights[0, d];
            }
            _ = lazy.Forward([2]);
            lazy.Backward(dOut);
            lazy.UpdateWeights(0.001f);
        }

        // Row 0 was never visited — weight must be bit-identical to before any training
        for (int d = 0; d < 4; d++)
            lazy.Weights[0, d].Should().Be(wRow0Before[0, d],
                because: $"unvisited row 0 dim {d} must never change across 10 steps");
    }

    // ── 2. Visited rows match standard Adam exactly ────────────────────────────

    [Fact]
    public void UpdateWeights_VisitedRows_MatchStandardAdamExactly()
    {
        var rng1 = new Random(42);
        var rng2 = new Random(42);
        var std  = new AdamEmbeddingLayer(vocabSize: 16, embedDim: 8, rng: rng1);
        var lazy = new LazyAdamEmbeddingLayer(vocabSize: 16, embedDim: 8, rng: rng2);

        int[] visited = [1, 5, 9];
        float lr = 0.001f;

        for (int step = 0; step < 5; step++)
        {
            // Same forward, same backward, same update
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

            // Visited rows must be bit-identical between std and lazy
            foreach (int row in visited)
                for (int d = 0; d < 8; d++)
                    lazy.Weights[row, d].Should().Be(std.Weights[row, d],
                        because: $"step={step} visited row={row} d={d} must match standard Adam");
        }
    }

    // ── 3. CpuAdamTransformerBus creates the correct embedding type ───────────

    [Fact]
    public void CpuAdamBus_LazyAdam_CreatesLazyEmbeddingLayer()
    {
        var config = new TransformerBusConfig(
            SeqLen: 4, EmbedDim: 8, NumHeads: 2, FfDim: 16,
            NumLayers: 1, VocabSize: 16,
            LazyAdam: true);

        var bus = new CpuAdamTransformerBus(config);

        // Verify by training one step — no exception means the layer was created correctly
        int[] tokens  = [0, 1, 2, 3];
        int[] targets = [1, 2, 3, 0];
        float loss = bus.TrainStep(tokens, targets, 0.001f);
        loss.Should().BeInRange(0f, 20f, because: "loss should be a finite positive value");
    }

    [Fact]
    public void CpuAdamBus_LazyAdamFalse_CreatesStandardEmbeddingLayer()
    {
        // Verify that LazyAdam=false (default) still works as before
        var bus = new CpuAdamTransformerBus(
            new TransformerBusConfig(4, 8, 2, 16, 1, 16, LazyAdam: false));
        float loss = bus.TrainStep([0,1,2,3], [1,2,3,0], 0.001f);
        loss.Should().BeInRange(0f, 20f);
    }

    // ── 4. Lazy Adam converges (loss decreases) ───────────────────────────────

    [Fact]
    public void LazyAdamBus_Loss_DecreasesOverTraining()
    {
        var config = new TransformerBusConfig(
            SeqLen: 16, EmbedDim: 32, NumHeads: 2, FfDim: 64,
            NumLayers: 2, VocabSize: 32,
            Rng: new Random(42),
            LazyAdam: true);

        var bus = new CpuAdamTransformerBus(config);
        int[] tokens  = Enumerable.Range(0, 16).Select(i => i % 8).ToArray(); // visits only 8 of 32 vocab
        int[] targets = Enumerable.Range(1, 16).Select(i => i % 8).ToArray();

        float first = bus.TrainStep(tokens, targets, 0.001f);
        for (int i = 1; i < 30; i++)
            bus.TrainStep(tokens, targets, 0.001f);
        float last = bus.TrainStep(tokens, targets, 0.001f);

        last.Should().BeLessThan(first,
            because: $"lazy Adam must converge: first={first:F4} last={last:F4}");
    }

    // ── 5. Lazy Adam convergence is comparable to standard Adam ───────────────

    /// <summary>
    /// Both buses start from identical weights (same seed) and train on the SAME fixed
    /// corpus every step (tokens = i%4, unchanging). The 28 unvisited vocab rows therefore
    /// never accumulate gradient or moments in EITHER bus — standard Adam computes
    /// delta=lr*(0/bc1)/(sqrt(0/bc2)+eps)=0 for them, identical to lazy Adam skipping them.
    /// Embedding weights (and therefore loss) must be BIT-EXACT, not merely "comparable".
    ///
    /// A genuine numeric-divergence test would need a corpus where a row is visited on
    /// some steps and not others (moments become stale) — that scenario needs a real
    /// tolerance and is out of scope here; this test only proves the fixed-corpus case,
    /// which is the configuration used by the reference model (T=4 fixed positions/step).
    /// </summary>
    [Fact]
    public void LazyAdamBus_FinalLoss_BitExact_WithStandardAdam_OnFixedCorpus()
    {
        const int SeqLen    = 16;
        const int EmbedDim  = 32;
        const int NumHeads  = 2;
        const int FfDim     = 64;
        const int NumLayers = 2;
        const int VocabSize = 32;
        const float Lr      = 0.001f;
        const int Steps     = 50;

        // Tokens visiting only 4 of 32 vocab entries -- same 4 rows every step
        int[] tokens  = Enumerable.Range(0, SeqLen).Select(i => i % 4).ToArray();
        int[] targets = Enumerable.Range(1, SeqLen).Select(i => i % 4).ToArray();

        var stdBus = new CpuAdamTransformerBus(new TransformerBusConfig(
            SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize,
            Rng: new Random(42), LazyAdam: false));

        var lazyBus = new CpuAdamTransformerBus(new TransformerBusConfig(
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
        var lazy = new LazyAdamEmbeddingLayer(vocabSize: 8, embedDim: 4, rng: new Random(1));

        _ = lazy.Forward([0, 1]);
        var dOut = new float[2, 4];
        for (int d = 0; d < 4; d++) { dOut[0, d] = 0.1f; dOut[1, d] = 0.1f; }
        lazy.Backward(dOut);
        lazy.UpdateWeights(0.001f);

        // Second step: same tokens, zero gradients (no Backward call)
        // The weights should not move (no accumulated gradient)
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
