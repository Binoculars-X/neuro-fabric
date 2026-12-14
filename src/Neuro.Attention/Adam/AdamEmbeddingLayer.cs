using Neuro.Attention;

namespace Neuro.Attention.Adam;

/// <summary>
/// Adam-optimised embedding layer. Overrides UpdateWeights to apply Adam moments.
/// </summary>
public class AdamEmbeddingLayer : EmbeddingLayer
{
    protected const float Beta1   = 0.9f;
    protected const float Beta2   = 0.999f;
    protected const float Epsilon = 1e-8f;

    protected readonly float[,] _m;
    protected readonly float[,] _v;
    protected int _step;

    /// <summary>Current Adam step count. Advances by 1 per weight update call.</summary>
    public int AdamStep => _step;

    // Gradient accumulation state (BUG-001 fix)
    protected bool _gradAccumulating;

    internal override void BeginGradAccumulation()
    {
        _gradAccumulating = true;
    }

    internal override void FlushGradAccumulation(float lr, int batchSize)
    {
        // Scale accumulated gradients by 1/B, then apply a single Adam update
        float scale = 1f / batchSize;
        for (int i = 0; i < VocabSize; i++)
            for (int j = 0; j < EmbedDim; j++)
                Gradients[i, j] *= scale;
        _gradAccumulating = false;
        UpdateWeights(lr);
    }

    public AdamEmbeddingLayer(int vocabSize, int embedDim, Random? rng = null)
        : base(vocabSize, embedDim, rng)
    {
        _m = new float[vocabSize, embedDim];
        _v = new float[vocabSize, embedDim];
    }

    internal override void CollectMoments(List<(string, int[], float[])> tensors, string prefix)
    {
        tensors.Add(($"{prefix}.adam_m", [VocabSize, EmbedDim], NeuroFile.Flatten(_m)));
        tensors.Add(($"{prefix}.adam_v", [VocabSize, EmbedDim], NeuroFile.Flatten(_v)));
        tensors.Add(($"{prefix}.adam_step", [1], [(float)_step]));
    }

    internal override void LoadMoments(Dictionary<string, float[]> tensors, string prefix)
    {
        NeuroFile.TryLoad2D(tensors, $"{prefix}.adam_m", _m);
        NeuroFile.TryLoad2D(tensors, $"{prefix}.adam_v", _v);
        if (tensors.TryGetValue($"{prefix}.adam_step", out var stepArr) && stepArr.Length == 1)
            _step = (int)stepArr[0];
    }

    public override void UpdateWeights(float learningRate)
    {
        if (_gradAccumulating) return; // accumulate mode: skip update, let grads pile up

        _step++;
        float bc1 = 1f - MathF.Pow(Beta1, _step);
        float bc2 = 1f - MathF.Pow(Beta2, _step);

        for (int i = 0; i < VocabSize; i++)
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
