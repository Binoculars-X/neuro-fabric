using FluentAssertions;
using Neuro.Attention;
using Neuro.Gpu;
using TorchSharp;

namespace Neuro.Gpu.Tests;

/// <summary>
/// Verifies that GpuTransformerBus produces numerically equivalent results to the
/// reference TransformerBus: same seed → same forward logits, same loss, same convergence.
///
/// All tests are tagged [Trait("Category", "GPU")] and use [SkippableFact] so that
/// CI pipelines without a CUDA device can exclude them with:
///
///   dotnet test --filter "Category!=GPU"
///
/// On a machine with an NVIDIA GPU these tests run fully.
/// </summary>
[Trait("Category", "GPU")]
public class GpuBusCorrectnessTests
{
    private const int   SeqLen    = 32;
    private const int   EmbedDim  = 64;
    private const int   NumHeads  = 4;
    private const int   FfDim     = 128;
    private const int   NumLayers = 2;
    private const int   VocabSize = 16;
    private const float Lr        = 0.005f;
    private const float Epsilon   = 1e-3f; // GPU fp32 may differ slightly from CPU due to fused ops

    private static bool CudaAvailable => torch.cuda.is_available();

    private static (TransformerBus Ref, GpuTransformerBus Gpu) MakePair()
    {
        var refBus = new TransformerBus    (SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize, new Random(42));
        var gpuBus = new GpuTransformerBus (SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize, new Random(42));
        return (refBus, gpuBus);
    }

    private static int[] Tokens()  => Enumerable.Range(0, SeqLen).Select(i => i % VocabSize).ToArray();
    private static int[] Targets() => Enumerable.Range(1, SeqLen).Select(i => i % VocabSize).ToArray();

    // ── Forward pass ──────────────────────────────────────────────────────────

    [SkippableFact]
    public void Forward_IdenticalLogits_BetweenRefAndGpu()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var (refBus, gpuBus) = MakePair();
        var tokens = Tokens();

        var refLogits = refBus.Forward(tokens);
        var gpuLogits = gpuBus.Forward(tokens);

        gpuLogits.GetLength(0).Should().Be(refLogits.GetLength(0));
        gpuLogits.GetLength(1).Should().Be(refLogits.GetLength(1));

        int rows = refLogits.GetLength(0), cols = refLogits.GetLength(1);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                gpuLogits[i, j].Should().BeApproximately(refLogits[i, j], Epsilon,
                    $"logits[{i},{j}] mismatch between reference and GPU bus");
    }

    // ── TrainStep loss ────────────────────────────────────────────────────────

    [SkippableFact]
    public void TrainStep_IdenticalLoss_BetweenRefAndGpu()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var (refBus, gpuBus) = MakePair();
        var tokens  = Tokens();
        var targets = Targets();

        float refLoss = refBus.TrainStep(tokens, targets, Lr);
        float gpuLoss = gpuBus.TrainStep(tokens, targets, Lr);

        gpuLoss.Should().BeApproximately(refLoss, Epsilon,
            $"TrainStep loss mismatch (ref={refLoss:F6} gpu={gpuLoss:F6})");
    }

    [SkippableFact]
    public void TrainStep_50Steps_LossCurvesStayClose()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var (refBus, gpuBus) = MakePair();
        var tokens  = Tokens();
        var targets = Targets();

        for (int step = 0; step < 50; step++)
        {
            float refLoss = refBus.TrainStep(tokens, targets, Lr);
            float gpuLoss = gpuBus.TrainStep(tokens, targets, Lr);

            float tol = Epsilon * (1 + step * 0.1f);
            gpuLoss.Should().BeApproximately(refLoss, tol,
                $"step {step}: loss diverged (ref={refLoss:F6} gpu={gpuLoss:F6})");
        }
    }

    // ── Convergence ───────────────────────────────────────────────────────────

    [SkippableFact]
    public void GpuBus_Converges_OnCyclicPattern()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var bus = new GpuTransformerBus(8, 32, 2, 64, 2, 8, new Random(42));
        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        float initial = bus.TrainStep(tokens, targets, 0.01f);
        float final_  = initial;
        for (int i = 1; i < 300; i++)
            final_ = bus.TrainStep(tokens, targets, 0.01f);

        float.IsFinite(final_).Should().BeTrue("GPU bus must not diverge to NaN/Inf");
        final_.Should().BeLessThan(initial * 0.70f,
            $"loss must drop ≥30%% (initial={initial:F4} final={final_:F4})");
    }

    // ── TrainBatch ────────────────────────────────────────────────────────────

    [SkippableFact]
    public void GpuBus_TrainBatch_ReducesLoss()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var bus = new GpuTransformerBus(8, 32, 2, 64, 2, 8, new Random(42));
        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        var batchT = Enumerable.Repeat(tokens,  4).ToArray();
        var batchG = Enumerable.Repeat(targets, 4).ToArray();

        float initial = bus.TrainBatch(batchT, batchG, 0.01f);
        float final_  = initial;
        for (int i = 1; i < 300; i++)
            final_ = bus.TrainBatch(batchT, batchG, 0.01f);

        float.IsFinite(final_).Should().BeTrue();
        final_.Should().BeLessThan(initial * 0.70f,
            $"batch loss must drop ≥30%% (initial={initial:F4} final={final_:F4})");
    }

    // ── Evaluate ─────────────────────────────────────────────────────────────

    [SkippableFact]
    public void GpuBus_Evaluate_MatchesRef_AfterTraining()
    {
        Skip.If(!CudaAvailable, "CUDA not available");

        var (refBus, gpuBus) = MakePair();
        var tokens  = Tokens();
        var targets = Targets();

        // Run 20 steps to give the model some weight differences
        for (int i = 0; i < 20; i++)
        {
            refBus.TrainStep(tokens, targets, Lr);
            gpuBus.TrainStep(tokens, targets, Lr);
        }

        var (refAcc, refLoss) = refBus.Evaluate(tokens, targets);
        var (gpuAcc, gpuLoss) = gpuBus.Evaluate(tokens, targets);

        gpuLoss.Should().BeApproximately(refLoss, Epsilon,
            $"Evaluate loss mismatch after training (ref={refLoss:F6} gpu={gpuLoss:F6})");
        gpuAcc.Should().BeApproximately(refAcc, 0.01f,
            $"Evaluate accuracy mismatch (ref={refAcc:P2} gpu={gpuAcc:P2})");
    }
}
