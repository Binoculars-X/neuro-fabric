using Neuro.Attention;

namespace Neuro.Attention.Adam;

/// <summary>
/// Adam-optimised attention layer. Overrides ApplyUpdate for Wff1 and Wff2.
/// Also substitutes AdamAttentionCore heads via CreateHead factory.
/// </summary>
public class AdamAttentionLayer : AttentionLayer
{
    private const float Beta1   = 0.9f;
    private const float Beta2   = 0.999f;
    private const float Epsilon = 1e-8f;

    private readonly Dictionary<float[,], (float[,] m, float[,] v)> _moments = new(ReferenceEqualityComparer.Instance);
    protected int _step;

    // Gradient accumulation state (BUG-001 fix)
    protected bool _gradAccumulating;
    private readonly Dictionary<float[,], float[,]> _gradAccumFF = new(ReferenceEqualityComparer.Instance);

    protected void AccumulateGradFF(float[,] w, float[,] grad)
    {
        if (!_gradAccumFF.TryGetValue(w, out var buf))
        {
            buf = new float[w.GetLength(0), w.GetLength(1)];
            _gradAccumFF[w] = buf;
        }
        int r = grad.GetLength(0), c = grad.GetLength(1);
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                buf[i, j] += grad[i, j];
    }

    internal override void BeginGradAccumulation()
    {
        _gradAccumulating = true;
        foreach (var h in _heads)
            ((AdamAttentionCore)h).BeginAccumulate();
    }

    internal override void FlushGradAccumulation(float lr, int step, int batchSize)
    {
        _gradAccumulating = false;
        float scale = 1f / batchSize;
        foreach (var (w, buf) in _gradAccumFF)
        {
            int r = buf.GetLength(0), c = buf.GetLength(1);
            for (int i = 0; i < r; i++)
                for (int j = 0; j < c; j++)
                    buf[i, j] *= scale;
            ApplyUpdate(w, buf, lr, step);
            for (int i = 0; i < r; i++)
                for (int j = 0; j < c; j++)
                    buf[i, j] = 0f;
        }
        foreach (var h in _heads)
            ((AdamAttentionCore)h).FlushAccumulated(lr, step, batchSize);
    }

    public AdamAttentionLayer(int seqLen, int embedDim, int numHeads, int ffDim, Random? rng = null)
        : base(seqLen, embedDim, numHeads, ffDim, rng) { }

    protected override AttentionCore CreateHead(int seqLen, int embedDim, int headDim, Random rng)
        => new AdamAttentionCore(seqLen, embedDim, headDim, rng);

    internal override void CollectWeights(List<(string, int[], float[])> tensors, string prefix)
    {
        base.CollectWeights(tensors, prefix);
        foreach (var (w, name) in FfWeightNames())
        {
            if (_moments.TryGetValue(w, out var pair))
            {
                tensors.Add(($"{prefix}.{name}.adam_m", [w.GetLength(0), w.GetLength(1)], NeuroFile.Flatten(pair.m)));
                tensors.Add(($"{prefix}.{name}.adam_v", [w.GetLength(0), w.GetLength(1)], NeuroFile.Flatten(pair.v)));
            }
        }
        tensors.Add(($"{prefix}.ff_adam_step", [1], [(float)_step]));
    }

    internal override void LoadWeights(Dictionary<string, float[]> tensors, string prefix)
    {
        base.LoadWeights(tensors, prefix);
        foreach (var (w, name) in FfWeightNames())
        {
            var m = new float[w.GetLength(0), w.GetLength(1)];
            var v = new float[w.GetLength(0), w.GetLength(1)];
            NeuroFile.TryLoad2D(tensors, $"{prefix}.{name}.adam_m", m);
            NeuroFile.TryLoad2D(tensors, $"{prefix}.{name}.adam_v", v);
            _moments[w] = (m, v);
        }
        if (tensors.TryGetValue($"{prefix}.ff_adam_step", out var stepArr) && stepArr.Length == 1)
            _step = (int)stepArr[0];
    }

    private IEnumerable<(float[,] w, string name)> FfWeightNames()
    {
        yield return (_Wff1, "Wff1");
        yield return (_Wff2, "Wff2");
    }

    protected override void ApplyUpdate(float[,] w, float[,] grad, float lr, int step)
    {
        if (_gradAccumulating) { AccumulateGradFF(w, grad); return; }

        if (!_moments.TryGetValue(w, out var pair))
        {
            pair = (new float[w.GetLength(0), w.GetLength(1)],
                    new float[w.GetLength(0), w.GetLength(1)]);
            _moments[w] = pair;
        }

        var (m, v) = pair;
        int r = w.GetLength(0), c = w.GetLength(1);

        float bc1 = 1f - MathF.Pow(Beta1, step);
        float bc2 = 1f - MathF.Pow(Beta2, step);

        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
            {
                float g = grad[i, j];
                m[i, j] = Beta1 * m[i, j] + (1f - Beta1) * g;
                v[i, j] = Beta2 * v[i, j] + (1f - Beta2) * g * g;
                float mHat = m[i, j] / bc1;
                float vHat = v[i, j] / bc2;
                w[i, j] -= lr * mHat / (MathF.Sqrt(vHat) + Epsilon);
            }
    }
}
