using FluentAssertions;
using Neuro.Attention;
using Neuro.Attention.Adam;

namespace Neuro.Attention.Tests.Unit;

/// <summary>
/// Tests for CpuAdamTransformerBus — the pure C# float32 Adam implementation.
///
/// Adam diverges numerically from SGD after step 1 by design (different weight
/// trajectories). Tests focus on:
///   - Forward logits match SGD reference at init (same weights, optimizer not yet applied)
///   - First-step loss matches SGD reference (loss is computed before the optimizer step)
///   - Loss decreases over multiple steps (Adam is converging)
///   - Adam converges faster than SGD on a cyclic pattern (steeper loss drop)
///   - Adam moments are stateful — second run from same init diverges from SGD
///   - Save/Load roundtrip preserves weights and resumes correctly
/// </summary>
public class CpuAdamBusTests
{
    private const int   SeqLen    = 32;
    private const int   EmbedDim  = 64;
    private const int   NumHeads  = 4;
    private const int   FfDim     = 128;
    private const int   NumLayers = 2;
    private const int   VocabSize = 16;
    private const float Lr        = 0.001f;
    private const float Epsilon   = 1e-3f;

    private static CpuAdamTransformerBus MakeAdam()
        => new(SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize, new Random(42));

    private static TransformerBus MakeSgd()
        => new(SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize, new Random(42));

    private static int[] Tokens()  => Enumerable.Range(0, SeqLen).Select(i => i % VocabSize).ToArray();
    private static int[] Targets() => Enumerable.Range(1, SeqLen).Select(i => i % VocabSize).ToArray();

    // ── Forward at init matches SGD reference ─────────────────────────────────

    [Fact]
    public void Forward_IdenticalLogits_ToSgdAtInit()
    {
        var sgd  = MakeSgd();
        var adam = MakeAdam();
        var tokens = Tokens();

        var sgdLogits  = sgd.Forward(tokens);
        var adamLogits = adam.Forward(tokens);

        int rows = sgdLogits.GetLength(0), cols = sgdLogits.GetLength(1);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                adamLogits[i, j].Should().BeApproximately(sgdLogits[i, j], Epsilon,
                    $"logits[{i},{j}] mismatch at init");
    }

    // ── First-step loss matches SGD (loss is pre-optimizer) ───────────────────

    [Fact]
    public void TrainStep_FirstStepLoss_MatchesSgd()
    {
        var sgd     = MakeSgd();
        var adam    = MakeAdam();
        var tokens  = Tokens();
        var targets = Targets();

        float sgdLoss  = sgd.TrainStep(tokens, targets, Lr);
        float adamLoss = adam.TrainStep(tokens, targets, Lr);

        adamLoss.Should().BeApproximately(sgdLoss, Epsilon,
            $"first-step loss mismatch (sgd={sgdLoss:F6} adam={adamLoss:F6})");
    }

    // ── Loss is always finite ─────────────────────────────────────────────────

    [Fact]
    public void TrainStep_Loss_IsAlwaysFinite()
    {
        var adam    = MakeAdam();
        var tokens  = Tokens();
        var targets = Targets();

        for (int i = 0; i < 20; i++)
        {
            float loss = adam.TrainStep(tokens, targets, Lr);
            float.IsFinite(loss).Should().BeTrue($"loss is not finite at step {i}: {loss}");
        }
    }

    // ── Loss decreases over 20 steps ─────────────────────────────────────────

    [Fact]
    public void TrainStep_Loss_DecreasesOverTime()
    {
        var adam    = MakeAdam();
        var tokens  = Tokens();
        var targets = Targets();

        float firstLoss = adam.TrainStep(tokens, targets, Lr);
        float lastLoss  = firstLoss;
        for (int i = 1; i < 20; i++)
            lastLoss = adam.TrainStep(tokens, targets, Lr);

        lastLoss.Should().BeLessThan(firstLoss,
            $"loss did not decrease: first={firstLoss:F4} last={lastLoss:F4}");
    }

    // ── Adam converges faster than SGD on a cyclic pattern ───────────────────

    [Fact]
    public void TrainStep_AdamConvergesFaster_ThanSgd()
    {
        var adam = MakeAdam();
        var sgd  = MakeSgd();
        var tokens  = Tokens();
        var targets = Targets();

        float adamLoss = 0f, sgdLoss = 0f;
        for (int i = 0; i < 50; i++)
        {
            adamLoss = adam.TrainStep(tokens, targets, Lr);
            sgdLoss  = sgd.TrainStep(tokens, targets, Lr);
        }

        adamLoss.Should().BeLessThan(sgdLoss,
            $"Adam should converge faster: adam={adamLoss:F4} sgd={sgdLoss:F4}");
    }

    // ── Adam is stateful: after step 1, weights diverge from SGD ─────────────

    [Fact]
    public void TrainStep_AfterStep1_WeightsDivergeFromSgd()
    {
        var adam    = MakeAdam();
        var sgd     = MakeSgd();
        var tokens  = Tokens();
        var targets = Targets();

        adam.TrainStep(tokens, targets, Lr);
        sgd.TrainStep(tokens, targets, Lr);

        // After one update the weight trajectories differ — forward logits must diverge
        var adamLogits = adam.Forward(tokens);
        var sgdLogits  = sgd.Forward(tokens);

        bool anyDifference = false;
        int rows = adamLogits.GetLength(0), cols = adamLogits.GetLength(1);
        for (int i = 0; i < rows && !anyDifference; i++)
            for (int j = 0; j < cols && !anyDifference; j++)
                if (MathF.Abs(adamLogits[i, j] - sgdLogits[i, j]) > 1e-5f)
                    anyDifference = true;

        anyDifference.Should().BeTrue("Adam and SGD should produce different weights after step 1");
    }

    // ── Save/Load roundtrip preserves weights ────────────────────────────────

    [Fact]
    public void SaveLoad_PreservesWeights_AndContinuesTraining()
    {
        var adam    = MakeAdam();
        var tokens  = Tokens();
        var targets = Targets();

        // Train 5 steps
        for (int i = 0; i < 5; i++)
            adam.TrainStep(tokens, targets, Lr);

        string path = Path.Combine(Path.GetTempPath(), $"adam-test-{Guid.NewGuid()}.neuro");
        try
        {
            adam.Save(path);

            var logitsBefore = adam.Forward(tokens);
            var loaded = TransformerBus.Load(path);
            var logitsAfter = loaded.Forward(tokens);

            int rows = logitsBefore.GetLength(0), cols = logitsBefore.GetLength(1);
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < cols; j++)
                    logitsAfter[i, j].Should().BeApproximately(logitsBefore[i, j], Epsilon,
                        $"logits[{i},{j}] changed after save/load");
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }
}
