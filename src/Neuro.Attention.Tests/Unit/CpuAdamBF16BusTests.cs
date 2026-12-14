using FluentAssertions;
using Neuro.Attention;
using Neuro.Attention.Adam;
using Neuro.Attention.Adam.BF16;

namespace Neuro.Attention.Tests.Unit;

/// <summary>
/// Tests for CpuAdamBF16TransformerBus — BF16 moment storage Adam (ASIC silicon target).
///
/// Key invariants vs float32 Adam:
///   - Same weights at init → identical forward logits
///   - First-step loss matches SGD (loss is pre-optimizer)
///   - Loss decreases (BF16 precision is sufficient for Adam moments)
///   - Convergence close to float32 Adam (BF16 moments are smooth; 7 mantissa bits is enough)
///   - Save/Load roundtrip preserves weights
/// </summary>
public class CpuAdamBF16BusTests
{
    private const int   SeqLen    = 32;
    private const int   EmbedDim  = 64;
    private const int   NumHeads  = 4;
    private const int   FfDim     = 128;
    private const int   NumLayers = 2;
    private const int   VocabSize = 16;
    private const float Lr        = 0.001f;
    private const float Epsilon   = 1e-3f;

    private static CpuAdamBF16TransformerBus MakeBF16()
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
        var bf16 = MakeBF16();
        var tokens = Tokens();

        var sgdLogits  = sgd.Forward(tokens);
        var bf16Logits = bf16.Forward(tokens);

        int rows = sgdLogits.GetLength(0), cols = sgdLogits.GetLength(1);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                bf16Logits[i, j].Should().BeApproximately(sgdLogits[i, j], Epsilon,
                    $"logits[{i},{j}] mismatch at init");
    }

    // ── First-step loss matches SGD ───────────────────────────────────────────

    [Fact]
    public void TrainStep_FirstStepLoss_MatchesSgd()
    {
        var sgd     = MakeSgd();
        var bf16    = MakeBF16();
        var tokens  = Tokens();
        var targets = Targets();

        float sgdLoss  = sgd.TrainStep(tokens, targets, Lr);
        float bf16Loss = bf16.TrainStep(tokens, targets, Lr);

        bf16Loss.Should().BeApproximately(sgdLoss, Epsilon,
            $"first-step loss mismatch (sgd={sgdLoss:F6} bf16={bf16Loss:F6})");
    }

    // ── Loss is always finite ─────────────────────────────────────────────────

    [Fact]
    public void TrainStep_Loss_IsAlwaysFinite()
    {
        var bf16    = MakeBF16();
        var tokens  = Tokens();
        var targets = Targets();

        for (int i = 0; i < 20; i++)
        {
            float loss = bf16.TrainStep(tokens, targets, Lr);
            float.IsFinite(loss).Should().BeTrue($"loss is not finite at step {i}: {loss}");
        }
    }

    // ── Loss decreases over 20 steps ─────────────────────────────────────────

    [Fact]
    public void TrainStep_Loss_DecreasesOverTime()
    {
        var bf16    = MakeBF16();
        var tokens  = Tokens();
        var targets = Targets();

        float firstLoss = bf16.TrainStep(tokens, targets, Lr);
        float lastLoss  = firstLoss;
        for (int i = 1; i < 20; i++)
            lastLoss = bf16.TrainStep(tokens, targets, Lr);

        lastLoss.Should().BeLessThan(firstLoss,
            $"loss did not decrease: first={firstLoss:F4} last={lastLoss:F4}");
    }

    // ── BF16 Adam converges close to float32 Adam ────────────────────────────

    [Fact]
    public void TrainStep_BF16ConvergesCloseToFloat32Adam()
    {
        var bf16  = MakeBF16();
        var adam  = new CpuAdamTransformerBus(
                        SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize, new Random(42));
        var tokens  = Tokens();
        var targets = Targets();

        float bf16Loss = 0f, adamLoss = 0f;
        for (int i = 0; i < 50; i++)
        {
            bf16Loss = bf16.TrainStep(tokens, targets, Lr);
            adamLoss = adam.TrainStep(tokens, targets, Lr);
        }

        // BF16 moments lose some precision — allow 10% relative gap
        float gap = MathF.Abs(bf16Loss - adamLoss) / MathF.Max(MathF.Abs(adamLoss), 1e-6f);
        gap.Should().BeLessThan(0.10f,
            $"BF16 Adam diverged too far from float32 Adam: bf16={bf16Loss:F4} adam={adamLoss:F4} gap={gap:P1}");
    }

    // ── BF16 Adam converges faster than SGD ──────────────────────────────────

    [Fact]
    public void TrainStep_BF16AdamConvergesFaster_ThanSgd()
    {
        var bf16 = MakeBF16();
        var sgd  = MakeSgd();
        var tokens  = Tokens();
        var targets = Targets();

        float bf16Loss = 0f, sgdLoss = 0f;
        for (int i = 0; i < 50; i++)
        {
            bf16Loss = bf16.TrainStep(tokens, targets, Lr);
            sgdLoss  = sgd.TrainStep(tokens, targets, Lr);
        }

        bf16Loss.Should().BeLessThan(sgdLoss,
            $"BF16 Adam should converge faster than SGD: bf16={bf16Loss:F4} sgd={sgdLoss:F4}");
    }

    // ── Save/Load roundtrip preserves weights ────────────────────────────────

    [Fact]
    public void SaveLoad_PreservesWeights()
    {
        var bf16    = MakeBF16();
        var tokens  = Tokens();
        var targets = Targets();

        for (int i = 0; i < 5; i++)
            bf16.TrainStep(tokens, targets, Lr);

        string path = Path.Combine(Path.GetTempPath(), $"bf16-test-{Guid.NewGuid()}.neuro");
        try
        {
            bf16.Save(path);
            var logitsBefore = bf16.Forward(tokens);
            var loaded       = TransformerBus.Load(path);
            var logitsAfter  = loaded.Forward(tokens);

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
