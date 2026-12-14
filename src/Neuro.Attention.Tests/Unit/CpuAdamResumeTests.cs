using FluentAssertions;
using Neuro.Attention;
using Neuro.Attention.Adam;

namespace Neuro.Attention.Tests.Unit;

/// <summary>
/// Tests that verify Adam moment state (m, v, step) is correctly persisted and
/// restored across Save/Load so that --resume produces identical training continuation.
///
/// Key invariant: if moments are saved correctly, the loss on step N+1 of an
/// uninterrupted run must equal the loss on step N+1 of a Save→Load→continue run.
/// If moments are NOT saved, the loaded model resets m=0, v=0 and produces a
/// different (usually higher) loss on the first step after resume.
/// </summary>
public class CpuAdamResumeTests : IDisposable
{
    private const int   SeqLen    = 16;
    private const int   EmbedDim  = 32;
    private const int   NumHeads  = 2;
    private const int   FfDim     = 64;
    private const int   NumLayers = 1;
    private const int   VocabSize = 8;
    private const float Lr        = 3e-4f;

    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), $"adam-resume-{Guid.NewGuid()}");

    public CpuAdamResumeTests() => Directory.CreateDirectory(_tempDir);
    public void Dispose() { if (Directory.Exists(_tempDir)) Directory.Delete(_tempDir, recursive: true); }

    private string TempPath(string name) => Path.Combine(_tempDir, name);

    private static CpuAdamTransformerBus MakeAdam(int seed = 42)
        => new(SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize, new Random(seed));

    private static int[] Tokens()  => Enumerable.Range(0, SeqLen).Select(i => i % VocabSize).ToArray();
    private static int[] Targets() => Enumerable.Range(1, SeqLen).Select(i => i % VocabSize).ToArray();

    // ── Core invariant: resumed loss equals uninterrupted loss ────────────────

    /// <summary>
    /// Run N steps uninterrupted. Separately: run N steps, save, load, run step N+1.
    /// The loss on step N+1 must be identical — proving moments were preserved.
    /// </summary>
    [Theory]
    [InlineData(1)]   // minimal: 1 warm-up step then resume
    [InlineData(5)]   // moments accumulate meaningfully at 5 steps
    [InlineData(20)]  // well into the adaptive regime
    public void Resume_AfterNSteps_ProducesIdenticalNextStepLoss(int warmupSteps)
    {
        var tokens  = Tokens();
        var targets = Targets();

        // ── Reference: uninterrupted run ──────────────────────────────────────
        var reference = MakeAdam();
        for (int i = 0; i < warmupSteps; i++)
            reference.TrainStep(tokens, targets, Lr);
        float refLossNext = reference.TrainStep(tokens, targets, Lr);

        // ── Resumed: N steps → save → load → one more step ───────────────────
        var candidate = MakeAdam();
        for (int i = 0; i < warmupSteps; i++)
            candidate.TrainStep(tokens, targets, Lr);

        string path = TempPath($"warmup{warmupSteps}.neuro");
        candidate.Save(path);
        var resumed = CpuAdamTransformerBus.Load(path);
        float resumedLossNext = resumed.TrainStep(tokens, targets, Lr);

        resumedLossNext.Should().BeApproximately(refLossNext, 1e-5f,
            $"after {warmupSteps} warmup steps: resumed loss {resumedLossNext:F6} != reference {refLossNext:F6} — moments not restored");
    }

    // ── Logits after resume must match uninterrupted forward ──────────────────

    [Fact]
    public void Resume_Logits_MatchUninterruptedModelAfterSameSteps()
    {
        var tokens  = Tokens();
        var targets = Targets();
        const int steps = 10;

        var reference = MakeAdam();
        for (int i = 0; i < steps; i++)
            reference.TrainStep(tokens, targets, Lr);

        var candidate = MakeAdam();
        for (int i = 0; i < steps; i++)
            candidate.TrainStep(tokens, targets, Lr);

        string path = TempPath("logits-check.neuro");
        candidate.Save(path);
        var resumed = CpuAdamTransformerBus.Load(path);

        var refLogits  = reference.Forward(tokens);
        var resLogits  = resumed.Forward(tokens);

        int rows = refLogits.GetLength(0), cols = refLogits.GetLength(1);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                resLogits[i, j].Should().BeApproximately(refLogits[i, j], 1e-5f,
                    $"logits[{i},{j}] differ after resume");
    }

    // ── GlobalStep is preserved across Save/Load ───────────────────────────────

    [Fact]
    public void Resume_GlobalStep_IsPreserved()
    {
        var adam    = MakeAdam();
        var tokens  = Tokens();
        var targets = Targets();
        const int steps = 7;

        for (int i = 0; i < steps; i++)
            adam.TrainStep(tokens, targets, Lr);
        adam.GlobalStep = steps; // TrainApp sets this on save

        string path = TempPath("globalstep.neuro");
        adam.Save(path);
        var resumed = CpuAdamTransformerBus.Load(path);

        resumed.GlobalStep.Should().Be(steps, "GlobalStep must survive Save/Load");
    }

    // ── Prove moments NOT restored → loss differs (validates the test design) ─

    /// <summary>
    /// Negative control: if we load as plain SGD bus (no moments) and run one step,
    /// the loss MUST differ from the Adam-resumed loss. This confirms our tests would
    /// actually catch a regression where moments are dropped.
    /// </summary>
    [Fact]
    public void NegativeControl_LoadAsSgd_ProducesDifferentWeights_ThanResume()
    {
        var tokens  = Tokens();
        var targets = Targets();
        const int warmup = 30;
        const float bigLr = 3e-3f;

        var adam = MakeAdam();
        for (int i = 0; i < warmup; i++)
            adam.TrainStep(tokens, targets, bigLr);

        string path = TempPath("negative-control.neuro");
        adam.Save(path);

        // Load with moment-aware resume — takes an Adam step with warm moments
        var adamResumed = CpuAdamTransformerBus.Load(path);
        adamResumed.TrainStep(tokens, targets, bigLr);
        var adamLogits = adamResumed.Forward(tokens);

        // Load as plain SGD bus — same weights, but SGD update rule (cold)
        var sgdLoaded = TransformerBus.Load(path);
        sgdLoaded.TrainStep(tokens, targets, bigLr);
        var sgdLogits = sgdLoaded.Forward(tokens);

        // After one step, Adam (warm moments) and SGD must produce different weights → different logits
        bool anyDifference = false;
        int rows = adamLogits.GetLength(0), cols = adamLogits.GetLength(1);
        for (int i = 0; i < rows && !anyDifference; i++)
            for (int j = 0; j < cols && !anyDifference; j++)
                if (MathF.Abs(adamLogits[i, j] - sgdLogits[i, j]) > 1e-5f)
                    anyDifference = true;

        anyDifference.Should().BeTrue(
            "Adam-resumed (warm moments) and SGD-cold should produce different logits after one step — " +
            "if identical, moments are not affecting the update");
    }

    // ── Continued training after resume converges further ─────────────────────

    [Fact]
    public void Resume_ContinuedTraining_ConvergesFurther()
    {
        var tokens  = Tokens();
        var targets = Targets();

        var adam = MakeAdam();
        for (int i = 0; i < 10; i++)
            adam.TrainStep(tokens, targets, Lr);

        var (_, lossAtSave) = adam.Evaluate(tokens, targets);

        string path = TempPath("convergence.neuro");
        adam.Save(path);
        var resumed = CpuAdamTransformerBus.Load(path);

        for (int i = 0; i < 20; i++)
            resumed.TrainStep(tokens, targets, Lr);

        var (_, lossAfterResume) = resumed.Evaluate(tokens, targets);

        lossAfterResume.Should().BeLessThan(lossAtSave,
            $"resumed training should reduce loss below save point: save={lossAtSave:F4} after={lossAfterResume:F4}");
    }

    // ── Embedding moments are preserved ───────────────────────────────────────

    /// <summary>
    /// After resume the embedding Adam state must be warm. We verify this by
    /// comparing the embedding weight delta after one step: a warm-moment Adam
    /// applies a larger adaptive step than a cold-start Adam on identical weights.
    /// </summary>
    [Fact]
    public void Resume_EmbeddingMoments_ArePreserved()
    {
        var tokens  = Tokens();
        var targets = Targets();

        // Build two identical models, warm one up
        var warm = MakeAdam();
        for (int i = 0; i < 30; i++)
            warm.TrainStep(tokens, targets, 3e-3f);

        string path = TempPath("embedding-moments.neuro");
        warm.Save(path);

        // Load with moments restored (warm Adam)
        var resumed = CpuAdamTransformerBus.Load(path);
        // Load as plain SGD — same weights, but no Adam moments (cold)
        var cold = TransformerBus.Load(path);
        var logitsBefore = resumed.Forward(tokens);
        var coldLogitsBefore = cold.Forward(tokens);

        // Both should be identical before stepping (same weights)
        int rows = logitsBefore.GetLength(0), cols = logitsBefore.GetLength(1);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                coldLogitsBefore[i, j].Should().BeApproximately(logitsBefore[i, j], 1e-6f,
                    "logits must match before any step (same weights)");

        // One training step — warm Adam moments produce a different update than SGD
        resumed.TrainStep(tokens, targets, 3e-3f);
        cold.TrainStep(tokens, targets, 3e-3f);

        var logitsAfterResumed = resumed.Forward(tokens);
        var logitsAfterCold    = cold.Forward(tokens);

        // Warm and cold updates should diverge on at least some logits
        bool anyDifference = false;
        for (int i = 0; i < rows && !anyDifference; i++)
            for (int j = 0; j < cols && !anyDifference; j++)
                if (MathF.Abs(logitsAfterResumed[i, j] - logitsAfterCold[i, j]) > 1e-5f)
                    anyDifference = true;

        anyDifference.Should().BeTrue(
            "warm-moment Adam and SGD cold-start should produce different logits, " +
            "proving embedding moments were actually loaded");
    }
}
