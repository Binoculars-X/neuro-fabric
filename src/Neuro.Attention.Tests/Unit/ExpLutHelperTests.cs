using FluentAssertions;

namespace Neuro.Attention.Tests.Unit;

/// <summary>
/// Tests for ExpLutHelper: LUT accuracy, caching, and edge cases.
/// Configure(256) is called once via [ModuleInitializer] in TestAssemblySetup before all tests.
/// </summary>
public class ExpLutHelperTests
{
    // ── LUT build and caching ──────────────────────────────────────────────────

    [Fact]
    public void Get_SameSize_ReturnsSameArrayInstance()
    {
        var lut1 = ExpLutHelper.Get(256);
        var lut2 = ExpLutHelper.Get(256);
        ReferenceEquals(lut1, lut2).Should().BeTrue("LUT must be built only once and cached");
    }

    [Fact]
    public void Get_DifferentSizes_ReturnsDifferentArrays()
    {
        var lut256 = ExpLutHelper.Get(256);
        var lut512 = ExpLutHelper.Get(512);
        ReferenceEquals(lut256, lut512).Should().BeFalse();
        lut256.Length.Should().Be(256);
        lut512.Length.Should().Be(512);
    }

    [Fact]
    public void Get_Boundaries_FirstIs1_LastIs2()
    {
        var lut = ExpLutHelper.Get(256);
        lut[0].Should().BeApproximately(1f, 1e-6f);
        lut[255].Should().BeApproximately(2f, 1e-6f);
    }

    // ── Accuracy over wide range ───────────────────────────────────────────────

    [Theory]
    [InlineData(256, 0.002f)]
    [InlineData(512, 0.001f)]
    public void Exp_WithLut_RelativeErrorWithinTolerance(int lutSize, float maxRelError)
    {
        int steps = 3000;
        for (int i = 0; i <= steps; i++)
        {
            float x      = -30f + i * 30f / steps;
            float approx = ExpLutHelper.Exp(x);
            float exact  = MathF.Exp(x);
            if (exact < 1e-10f) continue;
            float relErr = MathF.Abs(approx - exact) / exact;
            relErr.Should().BeLessThan(maxRelError,
                $"LUT-{lutSize} at x={x:F4}: approx={approx:E4}, exact={exact:E4}");
        }
    }

    // ── NaN safety ────────────────────────────────────────────────────────────

    [Fact]
    public void Exp_NaN_ReturnsZero()
    {
        float result = ExpLutHelper.Exp(float.NaN);
        float.IsNaN(result).Should().BeFalse("NaN input must not propagate");
        result.Should().Be(0f);
    }

    // ── Deep underflow ────────────────────────────────────────────────────────

    [Fact]
    public void Exp_VeryNegativeInput_ReturnsZero()
    {
        ExpLutHelper.Exp(-200f).Should().Be(0f);
        ExpLutHelper.Exp(-1000f).Should().Be(0f);
    }

    // ── Softmax invariant ─────────────────────────────────────────────────────

    [Fact]
    public void Exp_LutSoftmax_SumsToOne()
    {
        float[] logits = [-2.1f, 0.5f, -1.3f, 3.0f, -0.7f];
        float max = logits.Max();

        float sum = 0f;
        var probs = new float[logits.Length];
        for (int i = 0; i < logits.Length; i++)
        {
            probs[i] = ExpLutHelper.Exp(logits[i] - max);
            sum += probs[i];
        }
        for (int i = 0; i < probs.Length; i++)
            probs[i] /= sum;

        probs.Sum().Should().BeApproximately(1f, 1e-5f);
        foreach (var p in probs)
            p.Should().BeInRange(0f, 1f);
    }

    // ── Invalid size ──────────────────────────────────────────────────────────

    [Fact]
    public void Get_SizeLessThan2_Throws()
    {
        var act = () => ExpLutHelper.Get(1);
        act.Should().Throw<ArgumentOutOfRangeException>();
    }

    // ── Tanh: saturation and accuracy ─────────────────────────────────────────

    [Fact]
    public void Tanh_Saturation_ClampsAtPlusMinus1()
    {
        ExpLutHelper.Tanh(4f).Should().Be(1f);
        ExpLutHelper.Tanh(-4f).Should().Be(-1f);
        ExpLutHelper.Tanh(100f).Should().Be(1f);
        ExpLutHelper.Tanh(-100f).Should().Be(-1f);
    }

    [Theory]
    [InlineData(256)]
    public void Tanh_WithLut_RelativeErrorWithinTolerance(int lutSize)
    {
        const double relTol = 0.0001;
        for (int i = -39; i <= 39; i++)
        {
            float x      = i * 0.1f;
            float approx = ExpLutHelper.Tanh(x);
            float exact  = MathF.Tanh(x);
            double relErr = Math.Abs(approx - exact) / (Math.Abs(exact) + 1e-7);
            relErr.Should().BeLessThanOrEqualTo(relTol,
                $"Tanh LUT-{lutSize} at x={x:F2}: approx={approx:G6}, exact={exact:G6}");
        }
    }

    // ── Gelu: accuracy ─────────────────────────────────────────────────────────

    [Theory]
    [InlineData(256)]
    public void Gelu_WithLut_RelativeErrorWithinTolerance(int lutSize)
    {
        const double relTol = 0.0001;
        for (int i = -30; i <= 30; i++)
        {
            float x      = i * 0.1f;
            float approx = ExpLutHelper.Gelu(x);
            float exact  = 0.5f * x * (1f + MathF.Tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
            double relErr = Math.Abs(approx - exact) / (Math.Abs(exact) + 1e-5);
            relErr.Should().BeLessThanOrEqualTo(relTol,
                $"Gelu LUT-{lutSize} at x={x:F2}: approx={approx:G6}, exact={exact:G6}");
        }
    }

    // ── RecipSqrt: convergence ────────────────────────────────────────────────

    [Fact]
    public void RecipSqrt_ConvergesWithinVsSoftwareRelTol()
    {
        const double relTol = 0.0001;
        var rng = new Random(42);
        for (int i = 0; i < 500; i++)
        {
            float x      = (float)(rng.NextDouble() * 99.9 + 1e-3); // positive range
            float approx = ExpLutHelper.RecipSqrt(x);
            float exact  = 1f / MathF.Sqrt(x);
            double relErr = Math.Abs(approx - exact) / (Math.Abs(exact) + 1e-10);
            relErr.Should().BeLessThanOrEqualTo(relTol,
                $"RecipSqrt({x:G6}): approx={approx:G6}, exact={exact:G6}");
        }
    }
}
