namespace Neuro.Attention.Adam.BF16;

/// <summary>
/// BF16-moment Adam attention layer. Overrides ApplyUpdate for Wff1/Wff2,
/// and injects AdamBF16AttentionCore heads via CreateHead factory.
/// </summary>
public class AdamBF16AttentionLayer : AdamAttentionLayer
{
    private const float Beta1   = 0.9f;
    private const float Beta2   = 0.999f;
    private const float Epsilon = 1e-8f;

    private readonly Dictionary<float[,], (ushort[,] m, ushort[,] v)> _bf16Moments
        = new(ReferenceEqualityComparer.Instance);

    public AdamBF16AttentionLayer(int seqLen, int embedDim, int numHeads, int ffDim, Random? rng = null)
        : base(seqLen, embedDim, numHeads, ffDim, rng) { }

    protected override Neuro.Attention.AttentionCore CreateHead(int seqLen, int embedDim, int headDim, Random rng)
        => new AdamBF16AttentionCore(seqLen, embedDim, headDim, rng);

    protected override void ApplyUpdate(float[,] w, float[,] grad, float lr, int step)
    {
        if (_gradAccumulating) { AccumulateGradFF(w, grad); return; }

        if (!_bf16Moments.TryGetValue(w, out var pair))
        {
            pair = (new ushort[w.GetLength(0), w.GetLength(1)],
                    new ushort[w.GetLength(0), w.GetLength(1)]);
            _bf16Moments[w] = pair;
        }

        var (m, v) = pair;
        int r = w.GetLength(0), c = w.GetLength(1);

        float bc1 = 1f - MathF.Pow(Beta1, step);
        float bc2 = 1f - MathF.Pow(Beta2, step);

        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
            {
                float g    = grad[i, j];
                float mf   = Beta1 * Bf16.Decode(m[i, j]) + (1f - Beta1) * g;
                float vf   = Beta2 * Bf16.Decode(v[i, j]) + (1f - Beta2) * g * g;
                m[i, j]    = Bf16.Encode(mf);
                v[i, j]    = Bf16.Encode(vf);
                float mHat = mf / bc1;
                float vHat = vf / bc2;
                w[i, j]   -= lr * mHat / (MathF.Sqrt(vHat) + Epsilon);
            }
    }
}
