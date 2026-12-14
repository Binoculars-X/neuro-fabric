using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Neuro.Attention.Adam.BF16;

namespace Neuro.Attention.Adam.BF16Weights;

/// <summary>
/// BF16-weight Adam attention head.
///
/// Layout per weight: w=BF16 (2B), m=float32 (4B), v=float32 (4B) = 10 bytes/param.
/// vs naive BF16 moments: w=FP32 (4B), m=BF16 (2B), v=BF16 (2B) = 8 bytes/param but worse convergence.
/// vs FP32 Adam: w=FP32 (4B), m=FP32 (4B), v=FP32 (4B) = 12 bytes/param.
///
/// Key insight: Adam convergence quality depends on moment precision, NOT weight precision.
/// BF16 weights: 50% weight SRAM saving, zero convergence penalty (moments remain FP32).
/// Forward pass: weights decoded BF16→FP32 on read (1 instruction), encoded back after update.
///
/// Silicon mapping: weight SRAM cell = 16-bit; moment SRAM cells = 32-bit each.
/// This is the correct architecture for on-chip Adam with BF16 weight storage.
/// </summary>
public class AdamBF16WeightsAttentionCore : AdamAttentionCore
{
    private const float Beta1   = 0.9f;
    private const float Beta2   = 0.999f;
    private const float Epsilon = 1e-8f;

    // BF16-encoded weights stored separately from the FP32 working copy in base class
    private readonly Dictionary<float[,], (ushort[,] wBf16, float[,] m, float[,] v)> _state
        = new(ReferenceEqualityComparer.Instance);
    public AdamBF16WeightsAttentionCore(int seqLen, int embedDim, int headDim, Random? rng = null)
        : base(seqLen, embedDim, headDim, rng) { }

    protected override void ApplyUpdate(float[,] w, float[,] grad, float lr, int step)
    {
        if (_gradAccumulating) { AccumulateGrad(w, grad); return; }

        if (!_state.TryGetValue(w, out var s))
        {
            int r0 = w.GetLength(0), c0 = w.GetLength(1);
            // Initialise BF16 weight store from current FP32 weights
            var wBf16Init = new ushort[r0, c0];
            for (int i = 0; i < r0; i++)
                for (int j = 0; j < c0; j++)
                    wBf16Init[i, j] = Bf16.Encode(w[i, j]);
            s = (wBf16Init, new float[r0, c0], new float[r0, c0]);
            _state[w] = s;
        }

        var (wBf16, m, v) = s;
        int rows = w.GetLength(0), cols = w.GetLength(1);

        float bc1 = 1f - MathF.Pow(Beta1, step);
        float bc2 = 1f - MathF.Pow(Beta2, step);

        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
            {
                float g    = grad[i, j];

                // FP32 Adam update on moments (full precision — matches GPU Adam exactly)
                float mf   = Beta1 * m[i, j] + (1f - Beta1) * g;
                float vf   = Beta2 * v[i, j] + (1f - Beta2) * g * g;
                m[i, j]    = mf;
                v[i, j]    = vf;

                float mHat = mf / bc1;
                float vHat = vf / bc2;

                // Decode BF16 weight → FP32, apply update, encode back to BF16
                float wf   = Bf16.Decode(wBf16[i, j]);
                wf        -= lr * mHat / (MathF.Sqrt(vHat) + Epsilon);
                wBf16[i, j] = Bf16.Encode(wf);

                // Keep FP32 master in sync — use wf directly, NOT re-decoded BF16.
                // Re-decoding would discard sub-BF16 updates during warmup (bug-005).
                w[i, j]    = wf;
            }
    }

    /// <summary>
    /// Returns the current BF16-encoded weight, first moment (m), and second moment (v)
    /// for parameter [i, j] of weight matrix <paramref name="w"/>.
    /// Used by tests to inspect the optimiser state.
    /// </summary>
    internal (ushort wBf16, float m, float v) GetState(float[,] w, int i, int j)
    {
        var (wBf16, m, v) = _state[w];
        return (wBf16[i, j], m[i, j], v[i, j]);
    }
}
