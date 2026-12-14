using Neuro.Attention;

namespace Neuro.Attention.Adam;

/// <summary>
/// Lazy Adam embedding layer: runs Adam only for rows whose gradient is non-zero.
/// Rows with zero gradient (unvisited tokens) are skipped entirely — their weights
/// and moments are not updated. This is a valid approximation used in TensorFlow
/// and PyTorch sparse optimizers (tf.keras.optimizers.legacy.Adam with
/// lazy_updates=True, PyTorch SparseAdam).
///
/// Cost: T × EmbedDim Adam steps per training step (T = sequence length, unique tokens
/// visited), instead of VocabSize × EmbedDim. For V=256, T=4: 64× cheaper.
///
/// Approximation error: moment decay for unvisited rows is skipped. The moments grow
/// stale for rows that were visited previously but not in the current step. Effect is
/// negligible when V >> T (>98% unvisited). Validated in C# by
/// LazyAdamEmbeddingLayerTests (Step 1c gate).
///
/// Visited row definition: at least one gradient element is non-zero. This naturally
/// includes the output-projection tied gradient (AccumulateTiedGradient) for token ids
/// that appeared in the current step's targets.
/// </summary>
public sealed class LazyAdamEmbeddingLayer : AdamEmbeddingLayer
{
    public LazyAdamEmbeddingLayer(int vocabSize, int embedDim, Random? rng = null)
        : base(vocabSize, embedDim, rng) { }

    /// <summary>
    /// Adam update applied only to rows with at least one non-zero gradient element.
    /// Identical to AdamEmbeddingLayer.UpdateWeights for visited rows; unvisited rows
    /// are not touched (weights unchanged, moments not decayed).
    /// </summary>
    public override void UpdateWeights(float learningRate)
    {
        if (_gradAccumulating) return;

        _step++;
        float bc1 = 1f - MathF.Pow(Beta1, _step);
        float bc2 = 1f - MathF.Pow(Beta2, _step);

        for (int i = 0; i < VocabSize; i++)
        {
            // Fast check: skip row entirely if all gradients are zero (unvisited token)
            bool hasGrad = false;
            for (int j = 0; j < EmbedDim; j++)
                if (Gradients[i, j] != 0f) { hasGrad = true; break; }

            if (!hasGrad) continue;

            // Visited row: apply Adam update identically to standard AdamEmbeddingLayer
            for (int j = 0; j < EmbedDim; j++)
            {
                float g = Gradients[i, j];
                _m[i, j] = Beta1 * _m[i, j] + (1f - Beta1) * g;
                _v[i, j] = Beta2 * _v[i, j] + (1f - Beta2) * g * g;
                float mHat = _m[i, j] / bc1;
                float vHat = _v[i, j] / bc2;
                Weights[i, j] -= learningRate * mHat / (MathF.Sqrt(vHat) + Epsilon);
                Gradients[i, j] = 0f;
            }
        }
    }

    /// <summary>
    /// Batch gradient accumulation flush: scale accumulated gradients by 1/batchSize,
    /// then apply a single lazy Adam update.
    /// </summary>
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
