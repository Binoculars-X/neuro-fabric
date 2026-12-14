using Neuro.Attention.Adam.BF16;

namespace Neuro.Attention.Adam.BF16Weights;

/// <summary>
/// BF16-weight Adam attention layer.
/// FF weights use the same w=BF16, m=FP32, v=FP32 scheme as the heads.
/// </summary>
public class AdamBF16WeightsAttentionLayer : AdamAttentionLayer
{
    private const float Beta1   = 0.9f;
    private const float Beta2   = 0.999f;
    private const float Epsilon = 1e-8f;

    private readonly Dictionary<float[,], (ushort[,] wBf16, float[,] m, float[,] v)> _state
        = new(ReferenceEqualityComparer.Instance);

    public AdamBF16WeightsAttentionLayer(int seqLen, int embedDim, int numHeads, int ffDim, Random? rng = null)
        : base(seqLen, embedDim, numHeads, ffDim, rng) { }

    protected override Neuro.Attention.AttentionCore CreateHead(int seqLen, int embedDim, int headDim, Random rng)
        => new AdamBF16WeightsAttentionCore(seqLen, embedDim, headDim, rng);

    protected override void ApplyUpdate(float[,] w, float[,] grad, float lr, int step)
    {
        if (_gradAccumulating) { AccumulateGradFF(w, grad); return; }

        if (!_state.TryGetValue(w, out var s))
        {
            int r0 = w.GetLength(0), c0 = w.GetLength(1);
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
                float mf   = Beta1 * m[i, j] + (1f - Beta1) * g;
                float vf   = Beta2 * v[i, j] + (1f - Beta2) * g * g;
                m[i, j]    = mf;
                v[i, j]    = vf;

                float mHat = mf / bc1;
                float vHat = vf / bc2;

                float wf   = Bf16.Decode(wBf16[i, j]);
                wf        -= lr * mHat / (MathF.Sqrt(vHat) + Epsilon);
                wBf16[i, j] = Bf16.Encode(wf);
                w[i, j]    = wf; // use FP32 master directly, not re-decoded BF16 (bug-005)
            }
    }

    /// <summary>
    /// Returns the current BF16-encoded weight, first moment (m), and second moment (v)
    /// for parameter [i, j] of weight matrix <paramref name="w"/>.
    /// Covers all weight matrices in this layer: Wq, Wk, Wv, Wo (via heads) and Wff1, Wff2.
    /// Used by tests to inspect the optimiser state.
    /// </summary>
    internal (ushort wBf16, float m, float v) GetState(float[,] w, int i, int j)
    {
        // Check FF weights first (Wff1 / Wff2 — stored directly in this layer's _state)
        if (_state.TryGetValue(w, out var ffState))
            return (ffState.wBf16[i, j], ffState.m[i, j], ffState.v[i, j]);

        // Otherwise delegate to the appropriate head (Wq / Wk / Wv / Wo)
        foreach (var head in Heads)
        {
            if (head is AdamBF16WeightsAttentionCore core)
            {
                var stateField = typeof(AdamBF16WeightsAttentionCore)
                    .GetField("_state", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
                var state = (Dictionary<float[,], (ushort[,] wBf16, float[,] m, float[,] v)>)stateField!.GetValue(core)!;
                if (state.ContainsKey(w))
                    return core.GetState(w, i, j);
            }
        }

        throw new ArgumentException($"Weight matrix not found in layer state: {w.GetLength(0)}×{w.GetLength(1)}");
    }
}
