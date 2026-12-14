namespace Neuro.Attention.Adam.BF16;

/// <summary>
/// BF16-moment Adam embedding layer. Stores m and v as ushort[,] (BF16).
/// Weights remain float32.
/// </summary>
public class AdamBF16EmbeddingLayer : AdamEmbeddingLayer
{
    // Beta1, Beta2, Epsilon inherited as protected const from AdamEmbeddingLayer.
    // _m and _v shadow the base float[,] intentionally — BF16 moment storage.
    private new readonly ushort[,] _m;
    private new readonly ushort[,] _v;

    public AdamBF16EmbeddingLayer(int vocabSize, int embedDim, Random? rng = null)
        : base(vocabSize, embedDim, rng)
    {
        _m = new ushort[vocabSize, embedDim];
        _v = new ushort[vocabSize, embedDim];
    }

    public override void UpdateWeights(float learningRate)
    {
        if (_gradAccumulating) return;

        _step++;
        float bc1 = 1f - MathF.Pow(Beta1, _step);
        float bc2 = 1f - MathF.Pow(Beta2, _step);

        for (int i = 0; i < VocabSize; i++)
            for (int j = 0; j < EmbedDim; j++)
            {
                float g    = Gradients[i, j];
                float mf   = Beta1 * Bf16.Decode(_m[i, j]) + (1f - Beta1) * g;
                float vf   = Beta2 * Bf16.Decode(_v[i, j]) + (1f - Beta2) * g * g;
                _m[i, j]   = Bf16.Encode(mf);
                _v[i, j]   = Bf16.Encode(vf);
                float mHat = mf / bc1;
                float vHat = vf / bc2;
                Weights[i, j]    -= learningRate * mHat / (MathF.Sqrt(vHat) + Epsilon);
                Gradients[i, j]   = 0f;
            }
    }
}
