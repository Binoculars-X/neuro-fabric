using Neuro.Attention.Adam.BF16;

namespace Neuro.Attention.Adam.BF16Weights;

/// <summary>
/// Lazy Adam variant of <see cref="AdamBF16WeightsEmbeddingLayer"/>: runs the BF16-weight
/// Adam update only for rows whose gradient is non-zero (visited tokens). Unvisited rows
/// are skipped entirely — weights and moments untouched. Mirrors
/// <see cref="Neuro.Attention.Adam.LazyAdamEmbeddingLayer"/> but keeps w=BF16, m=FP32, v=FP32.
/// </summary>
public sealed class LazyAdamBF16WeightsEmbeddingLayer : AdamBF16WeightsEmbeddingLayer
{
    public LazyAdamBF16WeightsEmbeddingLayer(int vocabSize, int embedDim, Random? rng = null)
        : base(vocabSize, embedDim, rng) { }

    public override void UpdateWeights(float learningRate)
    {
        if (_gradAccumulating) return;

        _step++;
        float bc1 = 1f - MathF.Pow(Beta1, _step);
        float bc2 = 1f - MathF.Pow(Beta2, _step);

        for (int i = 0; i < VocabSize; i++)
        {
            bool hasGrad = false;
            for (int j = 0; j < EmbedDim; j++)
                if (Gradients[i, j] != 0f) { hasGrad = true; break; }

            if (!hasGrad) continue;

            for (int j = 0; j < EmbedDim; j++)
            {
                float g    = Gradients[i, j];
                float mf   = Beta1 * _m[i, j] + (1f - Beta1) * g;
                float vf   = Beta2 * _v[i, j] + (1f - Beta2) * g * g;
                _m[i, j]   = mf;
                _v[i, j]   = vf;
                float mHat = mf / bc1;
                float vHat = vf / bc2;

                float wf = Bf16.Decode(_wBf16[i, j]);
                wf      -= learningRate * mHat / (MathF.Sqrt(vHat) + Epsilon);
                _wBf16[i, j] = Bf16.Encode(wf);
                Weights[i, j] = Bf16.Decode(_wBf16[i, j]);  // keep FP32 copy in sync
                Gradients[i, j] = 0f;
            }
        }
    }

    internal override void FlushGradAccumulation(float lr, int batchSize)
    {
        float scale = 1f / batchSize;
        for (int i = 0; i < VocabSize; i++)
            for (int j = 0; j < EmbedDim; j++)
                Gradients[i, j] *= scale;
        _gradAccumulating = false;
        UpdateWeights(lr);
    }
}
