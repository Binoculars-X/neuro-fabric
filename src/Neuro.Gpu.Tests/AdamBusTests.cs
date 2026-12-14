using FluentAssertions;
using Neuro.Attention;
using Neuro.Gpu.Adam;
using TorchSharp;

namespace Neuro.Gpu.Tests;

/// <summary>
/// Tests for AdamTransformerBus.
///
/// Adam diverges numerically from the CPU SGD reference after step 1 by design —
/// different optimizer trajectories are expected and correct. Tests focus on:
///   - Forward logits match ref at init (same weights, no optimizer applied)
///   - Loss is finite and decreasing
///   - Adam converges faster than SGD (steeper loss drop)
///   - Save/Load roundtrip preserves weights
/// </summary>
[Trait("Category", "GPU")]
public class AdamBusTests
{
    private const int   SeqLen    = 32;
    private const int   EmbedDim  = 64;
    private const int   NumHeads  = 4;
    private const int   FfDim     = 128;
    private const int   NumLayers = 2;
    private const int   VocabSize = 16;
    private const float Lr        = 0.001f;
    private const float Epsilon   = 1e-3f;

    private static bool CudaAvailable => torch.cuda.is_available();

    private static AdamTransformerBus MakeAdam() =>
        new(SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize, new Random(42));

    private static int[] Tokens()  => Enumerable.Range(0, SeqLen).Select(i => i % VocabSize).ToArray();
    private static int[] Targets() => Enumerable.Range(1, SeqLen).Select(i => i % VocabSize).ToArray();

    // ── Forward at init matches CPU reference ─────────────────────────────────

    [SkippableFact]
    public void Forward_IdenticalLogits_ToRefAtInit()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var refBus  = new TransformerBus(SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize, new Random(42));
        var adamBus = MakeAdam();
        var tokens  = Tokens();

        var refLogits  = refBus.Forward(tokens);
        var adamLogits = adamBus.Forward(tokens);

        int rows = refLogits.GetLength(0), cols = refLogits.GetLength(1);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                adamLogits[i, j].Should().BeApproximately(refLogits[i, j], Epsilon,
                    $"logits[{i},{j}] mismatch at init (ref={refLogits[i,j]:F6} adam={adamLogits[i,j]:F6})");
    }

    // ── First step loss matches ref (same weights, one forward+backward) ──────

    [SkippableFact]
    public void TrainStep_FirstStepLoss_MatchesRef()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var refBus  = new TransformerBus(SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize, new Random(42));
        var adamBus = MakeAdam();
        var tokens  = Tokens();
        var targets = Targets();

        float refLoss  = refBus.TrainStep(tokens, targets, Lr);
        float adamLoss = adamBus.TrainStep(tokens, targets, Lr);

        // Loss is computed before the optimizer step — both should match exactly
        adamLoss.Should().BeApproximately(refLoss, Epsilon,
            $"First-step loss mismatch (ref={refLoss:F6} adam={adamLoss:F6})");
    }

    // ── Loss is always finite ─────────────────────────────────────────────────

    [SkippableFact]
    public void TrainStep_LossIsAlwaysFinite()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var bus     = MakeAdam();
        var tokens  = Tokens();
        var targets = Targets();

        for (int step = 0; step < 50; step++)
        {
            float loss = bus.TrainStep(tokens, targets, Lr);
            float.IsFinite(loss).Should().BeTrue($"loss became non-finite at step {step}: {loss}");
        }
    }

    // ── Adam converges faster than SGD on a cyclic pattern ───────────────────

    [SkippableFact]
    public void Adam_ConvergesFaster_ThanSgd_OnCyclicPattern()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var adamBus = new AdamTransformerBus(8, 32, 2, 64, 2, 8, new Random(42));
        var sgdBus  = new GpuTransformerBus (8, 32, 2, 64, 2, 8, new Random(42));

        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        float adamFinal = adamBus.TrainStep(tokens, targets, Lr);
        float sgdFinal  = sgdBus .TrainStep(tokens, targets, Lr);

        for (int i = 1; i < 200; i++)
        {
            adamFinal = adamBus.TrainStep(tokens, targets, Lr);
            sgdFinal  = sgdBus .TrainStep(tokens, targets, Lr);
        }

        float.IsFinite(adamFinal).Should().BeTrue("Adam must not diverge");
        // Adam should achieve meaningfully lower loss than SGD at same step count
        adamFinal.Should().BeLessThan(sgdFinal,
            $"Adam should converge faster than SGD (adam={adamFinal:F4} sgd={sgdFinal:F4})");
    }

    // ── Convergence: loss drops ≥50% in 300 steps ────────────────────────────

    [SkippableFact]
    public void Adam_Converges_OnCyclicPattern()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var bus     = new AdamTransformerBus(8, 32, 2, 64, 2, 8, new Random(42));
        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        float initial = bus.TrainStep(tokens, targets, Lr);
        float final_  = initial;
        for (int i = 1; i < 300; i++)
            final_ = bus.TrainStep(tokens, targets, Lr);

        float.IsFinite(final_).Should().BeTrue("Adam must not diverge to NaN/Inf");
        final_.Should().BeLessThan(initial * 0.50f,
            $"Adam loss must drop ≥50%% in 300 steps (initial={initial:F4} final={final_:F4})");
    }

    // ── TrainBatch reduces loss ───────────────────────────────────────────────

    [SkippableFact]
    public void Adam_TrainBatch_ReducesLoss()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var bus     = new AdamTransformerBus(8, 32, 2, 64, 2, 8, new Random(42));
        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        var batchT = Enumerable.Repeat(tokens,  4).ToArray();
        var batchG = Enumerable.Repeat(targets, 4).ToArray();

        float initial = bus.TrainBatch(batchT, batchG, Lr);
        float final_  = initial;
        for (int i = 1; i < 200; i++)
            final_ = bus.TrainBatch(batchT, batchG, Lr);

        float.IsFinite(final_).Should().BeTrue();
        final_.Should().BeLessThan(initial * 0.50f,
            $"batch loss must drop ≥50%% (initial={initial:F4} final={final_:F4})");
    }

    // ── Save / Load roundtrip ─────────────────────────────────────────────────

    [SkippableFact]
    public void Adam_SaveLoad_PreservesForwardLogits()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var bus    = MakeAdam();
        var tokens = Tokens();

        // Train briefly to move weights away from init
        var t = Tokens(); var tgt = Targets();
        for (int i = 0; i < 10; i++) bus.TrainStep(t, tgt, Lr);

        var logitsBefore = bus.Forward(tokens);

        var path = Path.Combine(Path.GetTempPath(), $"adam_test_{Guid.NewGuid():N}.neuro");
        try
        {
            bus.Save(path);
            var loaded      = AdamTransformerBus.Load(path);
            var logitsAfter = loaded.Forward(tokens);

            int rows = logitsBefore.GetLength(0), cols = logitsBefore.GetLength(1);
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++)
                    logitsAfter[i, j].Should().BeApproximately(logitsBefore[i, j], Epsilon,
                        $"logits[{i},{j}] changed after Save/Load");
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }
}
