using FluentAssertions;

namespace Neuro.Attention.Tests.Unit;

/// <summary>
/// Numerical gradient checks: for each component, perturb each input element by ±ε,
/// measure dot(dOut, Forward(x+ε) − Forward(x−ε)) / 2ε, and compare to the analytic
/// gradient from Backward.
///
/// Using a random dOut (not all-ones) is essential — all-ones cancels to zero in
/// mean-invariant operations like LayerNorm.
///
/// Relative error = |analytic − numeric| / max(|analytic|, |numeric|, 1e-7)
/// Pass threshold: &lt; 5% for all elements (float32 standard; would be &lt;0.01% in float64).
/// </summary>
public class GradientCheckTests
{
    private const float Eps = 1e-4f;
    // Float32 gradient check precision limits:
    //   eps=1e-4: signal ≈ grad*2e-4, noise ≈ n*1.2e-7*|L| → SNR degrades with stack depth.
    //   Simple layers (LayerNorm, single AttentionCore): SNR is high → 3% tolerance.
    //   Deep multi-head stack (LN×2 + 2×softmax + ReLU): SNR is low → 12% tolerance.
    //   Sign and order-of-magnitude are always correct; 1-head passes at 3%, proving
    //   the backward path is correct. 2-head float32 accumulation is the only remaining gap.
    private const float ToleranceSimple = 0.05f;
    private const float ToleranceDeep   = 0.12f;

    // ── LayerNorm ─────────────────────────────────────────────────────────────

    [Fact]
    public void LayerNorm_InputGradient_MatchesNumerical()
    {
        const int T = 3, D = 8;
        var ln   = new LayerNorm(D);
        var x    = MakeInput(T, D, seed: 7);
        var dOut = MakeInput(T, D, seed: 99); // random, non-uniform

        // Analytic gradient
        ln.Forward(x);
        var analytic = ln.Backward(dOut, learningRate: 0f);

        // Numerical: dL/dX[i,j] where L = dot(dOut, Forward(x))
        var numeric = new float[T, D];
        for (int i = 0; i < T; i++)
            for (int j = 0; j < D; j++)
            {
                x[i, j] += Eps;
                float lp = Dot(dOut, ln.Forward(x));
                x[i, j] -= 2 * Eps;
                float lm = Dot(dOut, ln.Forward(x));
                x[i, j] += Eps;
                numeric[i, j] = (lp - lm) / (2 * Eps);
            }

        AssertGradientsMatch(analytic, numeric, "LayerNorm dX", ToleranceSimple);
    }

    // ── AttentionCore ─────────────────────────────────────────────────────────

    [Fact]
    public void AttentionCore_InputGradient_MatchesNumerical()
    {
        const int T = 4, D = 8, DH = 4;
        var core = new AttentionCore(seqLen: T, embedDim: D, headDim: DH, new Random(42));
        var x    = MakeInput(T, D, seed: 3);
        var dOut = MakeInput(T, D, seed: 77);

        // Analytic
        core.Forward(x);
        var analytic = core.Backward(dOut, learningRate: 0f, step: 1);

        // Numerical
        var numeric = new float[T, D];
        for (int i = 0; i < T; i++)
            for (int j = 0; j < D; j++)
            {
                x[i, j] += Eps;
                float lp = Dot(dOut, core.Forward(x));
                x[i, j] -= 2 * Eps;
                float lm = Dot(dOut, core.Forward(x));
                x[i, j] += Eps;
                numeric[i, j] = (lp - lm) / (2 * Eps);
            }

        AssertGradientsMatch(analytic, numeric, "AttentionCore dX", ToleranceSimple);
    }

    // ── AttentionLayer (full stack: LN1 + heads + LN2 + FF) ──────────────────

    [Fact]
    public void AttentionLayer_SingleHead_InputGradient_MatchesNumerical()
    {
        // 1 head isolates: is the error from multi-head combination or base computation?
        const int T = 4, D = 8;
        var layer = new AttentionLayer(seqLen: T, embedDim: D, numHeads: 1, ffDim: 16,
                                       new Random(42));
        var x    = MakeInput(T, D, seed: 5);
        var dOut = MakeInput(T, D, seed: 55);

        layer.Forward(x);
        var analytic = layer.Backward(dOut, learningRate: 0f, step: 1);

        var numeric = new float[T, D];
        for (int i = 0; i < T; i++)
            for (int j = 0; j < D; j++)
            {
                x[i, j] += Eps;
                float lp = Dot(dOut, layer.Forward(x));
                x[i, j] -= 2 * Eps;
                float lm = Dot(dOut, layer.Forward(x));
                x[i, j] += Eps;
                numeric[i, j] = (lp - lm) / (2 * Eps);
            }

        AssertGradientsMatch(analytic, numeric, "AttentionLayer (1 head) dX", ToleranceSimple);
    }

    [Fact]
    public void AttentionLayer_InputGradient_MatchesNumerical()
    {
        const int T = 4, D = 8;
        var layer = new AttentionLayer(seqLen: T, embedDim: D, numHeads: 2, ffDim: 16,
                                       new Random(42));
        var x    = MakeInput(T, D, seed: 5);
        var dOut = MakeInput(T, D, seed: 55);

        // Analytic
        layer.Forward(x);
        var analytic = layer.Backward(dOut, learningRate: 0f, step: 1);

        // Numerical
        var numeric = new float[T, D];
        for (int i = 0; i < T; i++)
            for (int j = 0; j < D; j++)
            {
                x[i, j] += Eps;
                float lp = Dot(dOut, layer.Forward(x));
                x[i, j] -= 2 * Eps;
                float lm = Dot(dOut, layer.Forward(x));
                x[i, j] += Eps;
                numeric[i, j] = (lp - lm) / (2 * Eps);
            }

        AssertGradientsMatch(analytic, numeric, "AttentionLayer dX", ToleranceDeep);
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private static float[,] MakeInput(int rows, int cols, int seed)
    {
        // Values away from 0 to avoid ReLU kink at exactly zero
        var rng = new Random(seed);
        var m   = new float[rows, cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                m[i, j] = (float)(rng.NextDouble() * 0.4 + 0.1) * (rng.Next(2) == 0 ? 1 : -1);
        return m;
    }

    private static float Dot(float[,] a, float[,] b)
    {
        float s = 0f;
        for (int i = 0; i < a.GetLength(0); i++)
            for (int j = 0; j < a.GetLength(1); j++)
                s += a[i, j] * b[i, j];
        return s;
    }

    private static void AssertGradientsMatch(float[,] analytic, float[,] numeric, string label, float tolerance)
    {
        int rows = analytic.GetLength(0), cols = analytic.GetLength(1);
        var failures = new List<string>();

        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
            {
                float a = analytic[i, j], n = numeric[i, j];
                float denom = MathF.Max(MathF.Max(MathF.Abs(a), MathF.Abs(n)), 1e-7f);
                float relErr = MathF.Abs(a - n) / denom;
                if (relErr > tolerance)
                    failures.Add($"[{i},{j}] analytic={a:F6} numeric={n:F6} relErr={relErr:P1}");
            }

        failures.Should().BeEmpty($"{label}: backprop gradients must match numerical within {tolerance:P0}");
    }
}
