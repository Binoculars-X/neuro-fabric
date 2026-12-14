using FluentAssertions;
using Neuro.Attention;

namespace Neuro.Attention.Tests.Unit;

/// <summary>
/// BUG-001 regression tests: Adam gradient accumulation.
///
/// The bug: TransformerBus.TrainBatch (base) calls TrainStep B times with lr/B.
/// For Adam this is incorrect — the step counter advances B times and separate moment
/// estimates are computed per sample instead of once for the average gradient.
///
/// The fix (GPU): AdamTransformerBus.TrainBatch overrides to accumulate gradients
/// across B samples with a single optimizer.step().
///
/// These CPU tests verify:
///   1. Convergence — batch training reduces loss on a small corpus
///   2. Step-counter correctness — adam_step in the checkpoint must equal the number
///      of TrainBatch calls, NOT the number of individual samples processed
///      (post-fix expectation; documents the known CPU bug until the CPU fix lands)
/// </summary>
[Trait("Category", "Unit")]
public class Bug001GradientAccumulationTests
{
    // Tiny transformer — fast enough to run in <1s on CPU
    private const int SeqLen    = 8;
    private const int EmbedDim  = 32;
    private const int NumHeads  = 2;
    private const int FfDim     = 64;
    private const int NumLayers = 2;
    private const int VocabSize = 8;
    private const float Lr      = 0.001f;

    /// <summary>
    /// Verifies that CpuAdamTransformerBus.TrainBatch(B=4) converges on a tiny cyclic
    /// corpus in 500 steps. Loss must drop at least 40%.
    /// </summary>
    [Fact]
    public void CpuAdam_TrainBatch_B4_ConvergesOnCyclicCorpus()
    {
        var bus = new CpuAdamTransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                             NumLayers, VocabSize, new Random(42));

        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        var batchT = Enumerable.Repeat(tokens,  4).ToArray();
        var batchG = Enumerable.Repeat(targets, 4).ToArray();

        float initial = bus.TrainBatch(batchT, batchG, Lr);
        float final_  = initial;
        for (int i = 1; i < 500; i++)
            final_ = bus.TrainBatch(batchT, batchG, Lr);

        float.IsFinite(final_).Should().BeTrue("TrainBatch must not diverge");
        final_.Should().BeLessThan(initial * 0.60f,
            $"loss should drop ≥40%% in 500 steps (initial={initial:F4} final={final_:F4})");
    }

    /// <summary>
    /// Verifies that batch=1 and batch=4 converge to comparable loss on the same corpus
    /// within 500 gradient steps.
    /// </summary>
    [Fact]
    public void CpuAdam_TrainBatch_B1_And_B4_ConvergeToComparableLoss()
    {
        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        // Batch=1
        var bus1 = new CpuAdamTransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                              NumLayers, VocabSize, new Random(42));
        float loss1 = 0;
        for (int i = 0; i < 500; i++)
            loss1 = bus1.TrainStep(tokens, targets, Lr);

        // Batch=4
        var bus4 = new CpuAdamTransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                              NumLayers, VocabSize, new Random(42));
        var batchT = Enumerable.Repeat(tokens,  4).ToArray();
        var batchG = Enumerable.Repeat(targets, 4).ToArray();
        float loss4 = 0;
        for (int i = 0; i < 125; i++) // 125 batch steps = 500 gradient steps
            loss4 = bus4.TrainBatch(batchT, batchG, Lr);

        float.IsFinite(loss1).Should().BeTrue();
        float.IsFinite(loss4).Should().BeTrue();
        loss1.Should().BeLessThan(2.0f, $"batch=1 should converge (got {loss1:F4})");
        loss4.Should().BeLessThan(2.0f, $"batch=4 should converge (got {loss4:F4})");
    }

    /// <summary>
    /// Step-counter correctness test.
    ///
    /// After N calls to TrainStep, the serialised adam_step must equal N (one step per call).
    /// After N calls to TrainBatch(B=4), adam_step must also equal N — not N×4.
    ///
    /// Currently documents the BUG-001 CPU defect:
    ///   - TrainStep(×N)     → adam_step = N   ✅ correct
    ///   - TrainBatch(B=4,×N)→ adam_step = N×4 ❌ inflated (BUG-001, CPU path not yet fixed)
    ///
    /// When the CPU fix lands, change the TrainBatch assertion from N*4 → N.
    /// </summary>
    [Fact]
    public void CpuAdam_StepCounter_AdvancesOncePerUpdate()
    {
        const int N = 10;
        const int B = 4;

        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        // ── TrainStep: step counter must equal N ──────────────────────────────
        var bus1 = new CpuAdamTransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                              NumLayers, VocabSize, new Random(1));
        for (int i = 0; i < N; i++)
            bus1.TrainStep(tokens, targets, Lr);

        int step1 = bus1.EmbeddingAdamStep;
        step1.Should().Be(N, $"TrainStep ×{N} must advance adam_step to {N}");

        // ── TrainBatch: documents BUG-001 — step inflated by B ────────────────
        // TODO: change expected value to N once CPU fix is implemented
        var bus4 = new CpuAdamTransformerBus(SeqLen, EmbedDim, NumHeads, FfDim,
                                              NumLayers, VocabSize, new Random(1));
        var batchT = Enumerable.Repeat(tokens, B).ToArray();
        var batchG = Enumerable.Repeat(targets, B).ToArray();
        for (int i = 0; i < N; i++)
            bus4.TrainBatch(batchT, batchG, Lr);

        int step4 = bus4.EmbeddingAdamStep;
        // BUG-001 (CPU not yet fixed): this assertion will FAIL until the CPU TrainBatch
        // override is implemented. When it passes, the fix is verified.
        step4.Should().Be(N,
            $"BUG-001 (CPU): adam_step={step4} but should be {N} — " +
            $"inflated by batch size {B} because TrainBatch calls TrainStep {B} times. " +
            $"Fix: override TrainBatch in CpuAdamTransformerBus to accumulate gradients " +
            $"and advance the step counter once per batch.");
    }

    // ── Helpers ───────────────────────────────────────────────────────────────
}
