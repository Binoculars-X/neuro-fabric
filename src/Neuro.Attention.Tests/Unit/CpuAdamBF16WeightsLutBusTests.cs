using FluentAssertions;
using Neuro.Attention;
using Neuro.Attention.Adam;

namespace Neuro.Attention.Tests.Unit;

/// <summary>
/// Tests for CpuAdamBF16WeightsTransformerBus with the production LUT configuration
/// (exp LUT-256, RecipSqrt ROM-512, set once at startup via ModuleInitializer).
/// </summary>
public class CpuAdamBF16WeightsLutBusTests
{
    private const int   SeqLen    = 32;
    private const int   EmbedDim  = 64;
    private const int   NumHeads  = 4;
    private const int   FfDim     = 128;
    private const int   NumLayers = 2;
    private const int   VocabSize = 16;
    private const float Lr        = 0.001f;

    private static CpuAdamBF16WeightsTransformerBus MakeBF16W()
        => new(SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize, new Random(42));

    private static int[] Tokens()  => Enumerable.Range(0, SeqLen).Select(i => i % VocabSize).ToArray();
    private static int[] Targets() => Enumerable.Range(1, SeqLen).Select(i => i % VocabSize).ToArray();

    [Fact]
    public void LutBus_Converges_OnCyclicPattern()
    {
        var bus = new CpuAdamBF16WeightsTransformerBus(8, 32, 2, 64, 2, 8, new Random(42));
        int[] tokens  = [1, 2, 3, 4, 1, 2, 3, 4];
        int[] targets = [2, 3, 4, 1, 2, 3, 4, 1];

        float initial = bus.TrainStep(tokens, targets, Lr);
        float final_  = initial;
        for (int i = 1; i < 300; i++)
            final_ = bus.TrainStep(tokens, targets, Lr);

        float.IsFinite(final_).Should().BeTrue("LUT bus must not diverge");
        final_.Should().BeLessThan(initial * 0.70f,
            $"Loss must drop >= 30% over 300 steps (initial={initial:F4} final={final_:F4})");
    }

    [Fact]
    public void TrainStep_Loss_IsAlwaysFinite()
    {
        var bus     = MakeBF16W();
        var tokens  = Tokens();
        var targets = Targets();

        for (int i = 0; i < 20; i++)
        {
            float loss = bus.TrainStep(tokens, targets, Lr);
            float.IsFinite(loss).Should().BeTrue($"Loss is not finite at step {i}: {loss}");
        }
    }
}
