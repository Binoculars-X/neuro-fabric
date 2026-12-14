using FluentAssertions;
using Neuro.Attention;

namespace Neuro.Attention.Tests.Slow;

/// <summary>
/// Double-precision numerical gradient check.
///
/// Strategy: initialise a float32 AttentionLayer (for the analytic gradient via Backward)
/// and a double-precision mirror (same seed → identical weights, just in double) for
/// the numerical perturbation. The double forward eliminates float32 cancellation noise,
/// so the numerical gradient is accurate to ~1e-10 relative error.
///
/// If the float32 analytic gradient matches the double numerical gradient within 1%,
/// the backprop is mathematically correct and the previous 10.7% discrepancy was
/// entirely float32 finite-difference noise — not a bug.
/// </summary>
[Trait("Category", "Slow")]
public class DoubleGradientCheckTests
{
    private const double Eps       = 1e-5;
    private const double Tolerance = 0.01; // 1% — achievable with double numerical grad

    [Fact]
    public void AttentionLayer_2Head_AnalyticFloat32_MatchesDoubleNumerical()
    {
        const int T = 4, D = 8, H = 2, FF = 16;

        // Float32 model — for analytic gradient
        var f32 = new AttentionLayer(seqLen: T, embedDim: D, numHeads: H, ffDim: FF,
                                     new Random(42));
        var xF   = MakeInputF(T, D, seed: 5);
        var dOut = MakeInputF(T, D, seed: 55);

        f32.Forward(xF);
        var analytic = f32.Backward(dOut, learningRate: 0f, step: 1); // float32 analytic dX

        // Double model — same seed → same weights in double precision
        var f64  = new DoubleAttentionLayer(T, D, H, FF, new Random(42));
        var xD   = ToDouble(xF);
        var dOutD = ToDouble(dOut);

        // Numerical gradient in double
        var numeric = new double[T, D];
        for (int i = 0; i < T; i++)
            for (int j = 0; j < D; j++)
            {
                xD[i, j] += Eps;
                double lp = DotD(dOutD, f64.Forward(xD));
                xD[i, j] -= 2 * Eps;
                double lm = DotD(dOutD, f64.Forward(xD));
                xD[i, j] += Eps;
                numeric[i, j] = (lp - lm) / (2 * Eps);
            }

        AssertMatch(analytic, numeric, Tolerance);
    }

    [Fact]
    public void LayerNorm_AnalyticFloat32_MatchesDoubleNumerical()
    {
        const int T = 3, D = 8;
        var ln   = new LayerNorm(D);
        var xF   = MakeInputF(T, D, seed: 7);
        var dOut = MakeInputF(T, D, seed: 99);

        ln.Forward(xF);
        var analytic = ln.Backward(dOut, 0f);

        // Double forward: γ=1, β=0 at init — same as float32 LayerNorm
        var xD    = ToDouble(xF);
        var dOutD = ToDouble(dOut);
        var numeric = new double[T, D];
        for (int i = 0; i < T; i++)
            for (int j = 0; j < D; j++)
            {
                xD[i, j] += Eps;
                double lp = DotD(dOutD, LayerNormForwardD(xD));
                xD[i, j] -= 2 * Eps;
                double lm = DotD(dOutD, LayerNormForwardD(xD));
                xD[i, j] += Eps;
                numeric[i, j] = (lp - lm) / (2 * Eps);
            }

        AssertMatch(analytic, numeric, Tolerance);
    }

    // ── Double-precision forward implementations ──────────────────────────────

    private static double[,] LayerNormForwardD(double[,] x, double eps = 1e-5)
    {
        int t = x.GetLength(0), d = x.GetLength(1);
        var out_ = new double[t, d];
        for (int i = 0; i < t; i++)
        {
            double mean = 0;
            for (int j = 0; j < d; j++) mean += x[i, j];
            mean /= d;
            double var_ = 0;
            for (int j = 0; j < d; j++) { double v = x[i, j] - mean; var_ += v * v; }
            var_ /= d;
            double invStd = 1.0 / Math.Sqrt(var_ + eps);
            for (int j = 0; j < d; j++)
                out_[i, j] = (x[i, j] - mean) * invStd; // γ=1, β=0 at init
        }
        return out_;
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private static float[,] MakeInputF(int rows, int cols, int seed)
    {
        var rng = new Random(seed);
        var m = new float[rows, cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                m[i, j] = (float)(rng.NextDouble() * 0.4 + 0.1) * (rng.Next(2) == 0 ? 1 : -1);
        return m;
    }

    private static double[,] ToDouble(float[,] m)
    {
        int r = m.GetLength(0), c = m.GetLength(1);
        var d = new double[r, c];
        for (int i = 0; i < r; i++) for (int j = 0; j < c; j++) d[i, j] = m[i, j];
        return d;
    }

    private static double DotD(double[,] a, double[,] b)
    {
        double s = 0;
        for (int i = 0; i < a.GetLength(0); i++)
            for (int j = 0; j < a.GetLength(1); j++)
                s += a[i, j] * b[i, j];
        return s;
    }

    private static void AssertMatch(float[,] analytic, double[,] numeric, double tol)
    {
        int rows = analytic.GetLength(0), cols = analytic.GetLength(1);
        var failures = new List<string>();
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
            {
                double a = analytic[i, j], n = numeric[i, j];
                double denom = Math.Max(Math.Max(Math.Abs(a), Math.Abs(n)), 1e-7);
                double relErr = Math.Abs(a - n) / denom;
                if (relErr > tol)
                    failures.Add($"[{i},{j}] f32_analytic={a:F6} f64_numeric={n:F6} relErr={relErr:P1}");
            }
        failures.Should().BeEmpty(
            $"float32 analytic gradient must match double numerical within {tol:P0}");
    }
}

// ── Double-precision AttentionLayer mirror (test-only) ────────────────────────

/// <summary>
/// Double-precision forward-only mirror of AttentionLayer.
/// Initialised with the same Random sequence → identical weights in double.
/// Used only to produce accurate numerical gradients.
/// </summary>
internal sealed class DoubleAttentionLayer
{
    private readonly int _t, _d, _h, _ff, _dh;
    private readonly double[][,] _Wq, _Wk, _Wv, _Wo;
    private readonly double[,] _Wff1, _Wff2;

    internal DoubleAttentionLayer(int seqLen, int embedDim, int numHeads, int ffDim, Random rng)
    {
        _t = seqLen; _d = embedDim; _h = numHeads; _ff = ffDim;
        _dh = embedDim / numHeads;

        _Wq = new double[numHeads][,]; _Wk = new double[numHeads][,];
        _Wv = new double[numHeads][,]; _Wo = new double[numHeads][,];

        // Mirror the exact same He-init sequence used by AttentionLayer constructor
        for (int h = 0; h < numHeads; h++)
        {
            _Wq[h] = InitD(embedDim, _dh, rng);
            _Wk[h] = InitD(embedDim, _dh, rng);
            _Wv[h] = InitD(embedDim, _dh, rng);
            _Wo[h] = InitD(_dh, embedDim, rng);
        }
        _Wff1 = InitD(embedDim, ffDim, rng);
        _Wff2 = InitD(ffDim, embedDim, rng);
    }

    private static double[,] InitD(int rows, int cols, Random rng)
    {
        double scale = Math.Sqrt(2.0 / rows);
        var w = new double[rows, cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
            {
                double u1 = 1.0 - rng.NextDouble();
                double u2 = 1.0 - rng.NextDouble();
                w[i, j] = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2) * scale;
            }
        return w;
    }

    internal double[,] Forward(double[,] x)
    {
        // LN1 + attention
        var norm1 = LNForward(x);
        var attnSum = new double[_t, _d];
        for (int h = 0; h < _h; h++)
        {
            var q = MM(norm1, _Wq[h]); var k = MM(norm1, _Wk[h]); var v = MM(norm1, _Wv[h]);
            double scale = 1.0 / Math.Sqrt(_dh);
            var scores = new double[_t, _t];
            for (int i = 0; i < _t; i++)
                for (int j = 0; j < _t; j++)
                {
                    double dot = 0;
                    for (int dd = 0; dd < _dh; dd++) dot += q[i, dd] * k[j, dd];
                    scores[i, j] = j > i ? double.NegativeInfinity : dot * scale;
                }
            var attn = SoftmaxD(scores);
            var av   = MM(attn, v);
            var headOut = MM(av, _Wo[h]);
            for (int i = 0; i < _t; i++)
                for (int j = 0; j < _d; j++)
                    attnSum[i, j] += headOut[i, j] / _h;
        }
        var res1 = Add(x, attnSum);

        // LN2 + feedforward
        var norm2 = LNForward(res1);
        var ff1 = MM(norm2, _Wff1);
        var ff1r = GeluD(ff1);
        var ff2 = MM(ff1r, _Wff2);
        return Add(res1, ff2);
    }

    private static double[,] LNForward(double[,] x, double eps = 1e-5)
    {
        int t = x.GetLength(0), d = x.GetLength(1);
        var out_ = new double[t, d];
        for (int i = 0; i < t; i++)
        {
            double mean = 0;
            for (int j = 0; j < d; j++) mean += x[i, j];
            mean /= d;
            double var_ = 0;
            for (int j = 0; j < d; j++) { double v = x[i, j] - mean; var_ += v * v; }
            double invStd = 1.0 / Math.Sqrt(var_ / d + eps);
            for (int j = 0; j < d; j++) out_[i, j] = (x[i, j] - mean) * invStd;
        }
        return out_;
    }

    private static double[,] SoftmaxD(double[,] x)
    {
        int r = x.GetLength(0), c = x.GetLength(1);
        var out_ = new double[r, c];
        for (int i = 0; i < r; i++)
        {
            double max = double.NegativeInfinity;
            for (int j = 0; j < c; j++) if (x[i, j] > max) max = x[i, j];
            double sum = 0;
            for (int j = 0; j < c; j++) { double v = Math.Exp(x[i, j] - max); out_[i, j] = v; sum += v; }
            for (int j = 0; j < c; j++) out_[i, j] /= sum;
        }
        return out_;
    }

    private static double[,] MM(double[,] a, double[,] b)
    {
        int m = a.GetLength(0), k = a.GetLength(1), n = b.GetLength(1);
        var c = new double[m, n];
        for (int i = 0; i < m; i++)
            for (int l = 0; l < k; l++) { double av = a[i, l]; for (int j = 0; j < n; j++) c[i, j] += av * b[l, j]; }
        return c;
    }

    private static double[,] Add(double[,] a, double[,] b)
    {
        int r = a.GetLength(0), c = a.GetLength(1);
        var out_ = new double[r, c];
        for (int i = 0; i < r; i++) for (int j = 0; j < c; j++) out_[i, j] = a[i, j] + b[i, j];
        return out_;
    }

    private static double[,] GeluD(double[,] x)
    {
        const double c = 0.7978845608;
        int r = x.GetLength(0), cols = x.GetLength(1);
        var out_ = new double[r, cols];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < cols; j++)
            {
                double v = x[i, j];
                out_[i, j] = 0.5 * v * (1.0 + Math.Tanh(c * (v + 0.044715 * v * v * v)));
            }
        return out_;
    }
}
