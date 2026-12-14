using Neuro.Attention.Adam.BF16;

namespace Neuro.Attention.Adam.BF16Weights;

/// <summary>
/// BF16-weight Adam embedding layer. w=BF16, m=FP32, v=FP32.
/// Embedding weights stored as BF16; FP32 working copy kept in sync for forward pass.
/// </summary>
public class AdamBF16WeightsEmbeddingLayer : AdamEmbeddingLayer
{
    // Beta1, Beta2, Epsilon, _m, _v inherited as protected from AdamEmbeddingLayer.
    // Base constructor allocates _m and _v — no double-allocation here.
    protected readonly ushort[,] _wBf16;

    public AdamBF16WeightsEmbeddingLayer(int vocabSize, int embedDim, Random? rng = null)
        : base(vocabSize, embedDim, rng)
    {
        _wBf16 = new ushort[vocabSize, embedDim];

        // Encode initial FP32 weights to BF16
        for (int i = 0; i < vocabSize; i++)
            for (int j = 0; j < embedDim; j++)
                _wBf16[i, j] = Bf16.Encode(Weights[i, j]);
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
                float g     = Gradients[i, j];
                float mf    = Beta1 * _m[i, j] + (1f - Beta1) * g;
                float vf    = Beta2 * _v[i, j] + (1f - Beta2) * g * g;
                _m[i, j]    = mf;
                _v[i, j]    = vf;
                float mHat  = mf / bc1;
                float vHat  = vf / bc2;

                float wf    = Bf16.Decode(_wBf16[i, j]);
                wf         -= learningRate * mHat / (MathF.Sqrt(vHat) + Epsilon);
                _wBf16[i, j] = Bf16.Encode(wf);
                Weights[i, j] = Bf16.Decode(_wBf16[i, j]);  // keep FP32 copy in sync
                Gradients[i, j] = 0f;
            }
    }

    /// <summary>
    /// Returns the current BF16-encoded weight, first moment (m), and second moment (v)
    /// for parameter [i, j] of the embedding weight matrix.
    /// Used by tests to inspect the optimiser state.
    /// </summary>
    internal (ushort wBf16, float m, float v) GetState(int i, int j)
        => (_wBf16[i, j], _m[i, j], _v[i, j]);

    /// <summary>
    /// Returns a snapshot of all Adam state (BF16 weights + moments) for the embedding matrix.
    /// </summary>
    internal (ushort[,] wBf16, float[,] m, float[,] v) GetAllState()
        => ((ushort[,])_wBf16.Clone(), (float[,])_m.Clone(), (float[,])_v.Clone());
}
