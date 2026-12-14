using Neuro.Attention;

namespace Neuro.Attention.Adam;

/// <summary>
/// Adam-optimised attention head. Maintains per-weight float32 first (m) and second (v)
/// moment arrays. Update rule:
///   m = β₁·m + (1-β₁)·g
///   v = β₂·v + (1-β₂)·g²
///   w -= lr · m̂ / (√v̂ + ε)
///
/// FPGA/ASIC note: m and v live in local SRAM alongside w — same address space,
/// 3× the weight SRAM footprint. This is the float32 reference; BF16 variant halves that.
/// </summary>
public class AdamAttentionCore : AttentionCore
{
    private const float Beta1   = 0.9f;
    private const float Beta2   = 0.999f;
    private const float Epsilon = 1e-8f;

    // One (m, v) pair per weight matrix, keyed by array reference identity
    private readonly Dictionary<float[,], (float[,] m, float[,] v)> _moments = new(ReferenceEqualityComparer.Instance);
    protected int _step; // shared step counter across all weight matrices in this head

    /// <summary>Current Adam step count. Advances by 1 per weight update call.</summary>
    public int AdamStep => _step;

    // Gradient accumulation state (BUG-001 fix)
    protected bool _gradAccumulating;
    private readonly Dictionary<float[,], float[,]> _gradAccum = new(ReferenceEqualityComparer.Instance);

    protected void AccumulateGrad(float[,] w, float[,] grad)
    {
        if (!_gradAccum.TryGetValue(w, out var buf))
        {
            buf = new float[w.GetLength(0), w.GetLength(1)];
            _gradAccum[w] = buf;
        }
        int r = grad.GetLength(0), c = grad.GetLength(1);
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                buf[i, j] += grad[i, j];
    }

    internal void BeginAccumulate()
    {
        _gradAccumulating = true;
    }

    internal void FlushAccumulated(float lr, int step, int batchSize)
    {
        _gradAccumulating = false;
        float scale = 1f / batchSize;
        foreach (var (w, buf) in _gradAccum)
        {
            int r = buf.GetLength(0), c = buf.GetLength(1);
            for (int i = 0; i < r; i++)
                for (int j = 0; j < c; j++)
                    buf[i, j] *= scale;
            ApplyUpdate(w, buf, lr, step);
            // Zero buffer for next batch
            for (int i = 0; i < r; i++)
                for (int j = 0; j < c; j++)
                    buf[i, j] = 0f;
        }
    }

    public AdamAttentionCore(int seqLen, int embedDim, int headDim, Random? rng = null)
        : base(seqLen, embedDim, headDim, rng) { }

    internal override void CollectWeights(List<(string, int[], float[])> tensors, string prefix)
    {
        base.CollectWeights(tensors, prefix);
        foreach (var (w, name) in WeightNames())
        {
            if (_moments.TryGetValue(w, out var pair))
            {
                tensors.Add(($"{prefix}.{name}.adam_m", [w.GetLength(0), w.GetLength(1)], NeuroFile.Flatten(pair.m)));
                tensors.Add(($"{prefix}.{name}.adam_v", [w.GetLength(0), w.GetLength(1)], NeuroFile.Flatten(pair.v)));
            }
        }
        tensors.Add(($"{prefix}.adam_step", [1], [(float)_step]));
    }

    internal override void LoadWeights(Dictionary<string, float[]> tensors, string prefix)
    {
        base.LoadWeights(tensors, prefix);
        foreach (var (w, name) in WeightNames())
        {
            var m = new float[w.GetLength(0), w.GetLength(1)];
            var v = new float[w.GetLength(0), w.GetLength(1)];
            NeuroFile.TryLoad2D(tensors, $"{prefix}.{name}.adam_m", m);
            NeuroFile.TryLoad2D(tensors, $"{prefix}.{name}.adam_v", v);
            _moments[w] = (m, v);
        }
        if (tensors.TryGetValue($"{prefix}.adam_step", out var stepArr) && stepArr.Length == 1)
            _step = (int)stepArr[0];
    }

    private IEnumerable<(float[,] w, string name)> WeightNames()
    {
        yield return (_Wq, "Wq");
        yield return (_Wk, "Wk");
        yield return (_Wv, "Wv");
        yield return (_Wo, "Wo");
    }

    protected override void ApplyUpdate(float[,] w, float[,] grad, float lr, int step)
    {
        if (_gradAccumulating) { AccumulateGrad(w, grad); return; }

        if (!_moments.TryGetValue(w, out var pair))
        {
            pair = (new float[w.GetLength(0), w.GetLength(1)],
                    new float[w.GetLength(0), w.GetLength(1)]);
            _moments[w] = pair;
        }

        var (m, v) = pair;
        int r = w.GetLength(0), c = w.GetLength(1);

        // Bias-correction factors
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
