using FluentAssertions;
using Neuro.Infrastructure.Datasets;

namespace Neuro.Attention.Tests.Integration;

/// <summary>
/// Fast integration test: verifies end-to-end training converges on a tiny synthetic corpus
/// before the Shakespeare dataset is added. Runs in &lt; 5 seconds.
///
/// Uses a 10-sequence repeating pattern: "abcabc..." (token IDs 1–4 cycling).
/// A model this small should memorise 4 distinct bigrams perfectly in ~200 steps.
/// </summary>
[Trait("Category", "Integration")]
public class TrainingIntegrationTests
{
    private const int SeqLen   = 8;
    private const int EmbedDim = 32;
    private const int NumHeads = 2;
    private const int FfDim    = 64;
    private const int NumLayers = 2;
    private const int VocabSize = 8;   // tokens 0–7
    private const float Lr     = 0.01f;
    private const int   Steps  = 300;

    /// <summary>
    /// Cyclic corpus: [1,2,3,4,1,2,3,4] → targets [2,3,4,1,2,3,4,1].
    /// After 300 steps the model must have reduced loss by at least 30%.
    /// </summary>
    [Fact]
    public void Training_ReducesLoss_OnCyclicPattern()
    {
        var bus = new TransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                     NumLayers, VocabSize, new Random(42));

        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        float initialLoss = bus.TrainStep(tokens, targets, Lr);
        float finalLoss   = initialLoss;
        for (int i = 1; i < Steps; i++)
            finalLoss = bus.TrainStep(tokens, targets, Lr);

        float.IsFinite(finalLoss).Should().BeTrue("training must not diverge to NaN/Inf");
        finalLoss.Should().BeLessThan(initialLoss * 0.70f,
            $"loss should drop at least 30%% (initial={initialLoss:F4} final={finalLoss:F4})");
    }

    /// <summary>
    /// After training, the model must predict the correct next token for at least
    /// 3 of the 4 distinct bigrams in the cyclic pattern (75% accuracy).
    /// </summary>
    [Fact]
    public void Training_CorrectNextTokenPrediction_OnCyclicPattern()
    {
        var bus = new TransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                     NumLayers, VocabSize, new Random(42));

        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        for (int i = 0; i < Steps; i++)
            bus.TrainStep(tokens, targets, Lr);

        // Check each position: predicted token should match target
        int correct = 0;
        for (int pos = 0; pos < SeqLen; pos++)
        {
            int predicted = bus.Predict(tokens, pos);
            if (predicted == targets[pos]) correct++;
        }

        correct.Should().BeGreaterThanOrEqualTo(6,
            $"model should predict ≥6/8 positions correctly after {Steps} steps (got {correct}/8)");
    }

    /// <summary>
    /// Signal bus state must return to Idle after a full TrainStep cycle.
    /// Maps to the FPGA inter-chip signal line returning to idle between samples.
    /// </summary>
    [Fact]
    public void Signal_IsIdleAfterTrainStep()
    {
        var bus = new TransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                     NumLayers, VocabSize, new Random(0));

        bus.TrainStep([1, 2, 3, 4, 1, 2, 3, 4], [2, 3, 4, 1, 2, 3, 4, 1], Lr);

        bus.Signal.Should().Be(AttentionSignal.Idle,
            "signal bus must return to Idle after training step completes");
    }

    /// <summary>
    /// End-to-end training on real Shakespeare batches.
    /// Uses vocab=256 (byte-level). Trains 200 steps; loss must drop ≥20%.
    /// A single batch is reused for simplicity — the model should memorise it.
    /// Runs in ~10s on a dev machine (kept out of Slow/ because it uses real data
    /// but a small model and few steps).
    /// </summary>
    [Fact]
    public void Shakespeare_Training_ReducesLossOnRealBatch()
    {
        const int seqLen    = 32;
        const int embedDim  = 32;
        const int numHeads  = 2;
        const int ffDim     = 64;
        const int numLayers = 1;
        const int vocabSize = ShakespeareLoader.VocabSize; // 256
        const float lr      = 0.01f;
        const int steps     = 200;

        var loader  = new ShakespeareLoader();
        var rng     = new Random(42);
        var (tokens, targets) = loader.GetBatch(seqLen, rng);

        var bus = new TransformerBus(seqLen, embedDim, numHeads, ffDim,
                                     numLayers, vocabSize, new Random(42));

        float initialLoss = bus.TrainStep(tokens, targets, lr);
        float finalLoss   = initialLoss;
        for (int i = 1; i < steps; i++)
            finalLoss = bus.TrainStep(tokens, targets, lr);

        float.IsFinite(finalLoss).Should().BeTrue("training on Shakespeare must not produce NaN/Inf");
        finalLoss.Should().BeLessThan(initialLoss * 0.80f,
            $"loss should drop ≥20%% on Shakespeare batch (initial={initialLoss:F4} final={finalLoss:F4})");
    }

    /// <summary>
    /// Evaluate() returns sane values before any training: accuracy in [0,1], loss finite and positive.
    /// </summary>
    [Fact]
    public void Evaluate_BeforeTraining_ReturnsSaneValues()
    {
        var bus = new TransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                     NumLayers, VocabSize, new Random(42));

        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        var (accuracy, loss) = bus.Evaluate(tokens, targets);

        float.IsFinite(loss).Should().BeTrue("loss must be finite before training");
        loss.Should().BeGreaterThan(0f, "cross-entropy loss must be positive");
        // Random-init accuracy should be near 1/vocabSize = 12.5% for vocabSize=8.
        // Allow generous headroom — just confirm it's nowhere near 100% (not memorised yet).
        accuracy.Should().BeLessThan(0.5f,
            $"untrained model must not already have ≥50%% accuracy (got {accuracy:P0})");
        accuracy.Should().BeGreaterThanOrEqualTo(0f, "accuracy cannot be negative");
    }

    /// <summary>
    /// After 300 steps on a cyclic pattern the model should memorise it:
    /// accuracy via Evaluate() must be ≥75% and higher than before training.
    /// Evaluate() must not alter weights (calling it twice returns identical values).
    /// </summary>
    [Fact]
    public void Evaluate_AfterTraining_AccuracyIncreasesAndIsIdempotent()
    {
        var bus = new TransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                     NumLayers, VocabSize, new Random(42));

        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        var (accBefore, lossBefore) = bus.Evaluate(tokens, targets);

        for (int i = 0; i < Steps; i++)
            bus.TrainStep(tokens, targets, Lr);

        var (accAfter, lossAfter) = bus.Evaluate(tokens, targets);

        accAfter.Should().BeGreaterThan(accBefore,
            $"accuracy must increase after training (before={accBefore:P0} after={accAfter:P0})");
        accAfter.Should().BeGreaterThanOrEqualTo(0.99f,
            $"small model should memorise cyclic pattern to ≥99%% accuracy (got {accAfter:P0})");
        lossAfter.Should().BeLessThan(lossBefore,
            "eval loss must decrease after training");

        // Idempotency: calling Evaluate again must return identical values (no weight mutation)
        var (accAgain, lossAgain) = bus.Evaluate(tokens, targets);
        accAgain.Should().Be(accAfter,   "Evaluate must not mutate weights");
        lossAgain.Should().Be(lossAfter, "Evaluate must not mutate weights");
    }

    /// <summary>
    /// TrainBatch with batchSize=4 must reduce loss on the cyclic pattern by at least 30%.
    /// Verifies that gradient accumulation across multiple samples is stable and converges.
    /// </summary>
    [Fact]
    public void TrainBatch_ReducesLoss_OnCyclicPattern()
    {
        const int batchSize = 4;

        var bus = new TransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                     NumLayers, VocabSize, new Random(42));

        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        var batchTokens  = Enumerable.Repeat(tokens,  batchSize).ToArray();
        var batchTargets = Enumerable.Repeat(targets, batchSize).ToArray();

        float initialLoss = bus.TrainBatch(batchTokens, batchTargets, Lr);
        float finalLoss   = initialLoss;
        for (int i = 1; i < Steps; i++)
            finalLoss = bus.TrainBatch(batchTokens, batchTargets, Lr);

        float.IsFinite(finalLoss).Should().BeTrue("TrainBatch must not diverge to NaN/Inf");
        finalLoss.Should().BeLessThan(initialLoss * 0.70f,
            $"TrainBatch loss should drop at least 30%% (initial={initialLoss:F4} final={finalLoss:F4})");
    }

    /// <summary>
    /// CpuAdamTransformerBus with LazyAdam=true must converge on the cyclic pattern.
    /// Lazy Adam skips embedding updates for unvisited rows; on this corpus all 4 tokens
    /// appear every step so behaviour is identical to standard Adam. Verifies the config
    /// flag wires through end-to-end without breaking training.
    /// </summary>
    [Fact]
    public void LazyAdam_Training_ConvergesOnCyclicPattern()
    {
        var config = new TransformerBusConfig(
            SeqLen:    SeqLen,
            EmbedDim:  EmbedDim,
            NumHeads:  NumHeads,
            FfDim:     FfDim,
            NumLayers: NumLayers,
            VocabSize: VocabSize,
            Rng:       new Random(42),
            LazyAdam:  true);

        var bus = new CpuAdamTransformerBus(config);

        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        float initialLoss = bus.TrainStep(tokens, targets, Lr);
        float finalLoss   = initialLoss;
        for (int i = 1; i < Steps; i++)
            finalLoss = bus.TrainStep(tokens, targets, Lr);

        float.IsFinite(finalLoss).Should().BeTrue("LazyAdam training must not diverge to NaN/Inf");
        finalLoss.Should().BeLessThan(initialLoss * 0.70f,
            $"LazyAdam loss should drop at least 30%% (initial={initialLoss:F4} final={finalLoss:F4})");
    }
}
