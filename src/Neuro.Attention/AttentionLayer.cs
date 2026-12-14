namespace Neuro.Attention;

/// <summary>
/// Multi-head attention layer: N parallel AttentionCores + feedforward block.
/// Maps to N FPGA attention DSP blocks running in parallel (Parallel.For models the always-blocks).
/// </summary>
public class AttentionLayer
{
    protected readonly AttentionCore[] _heads;
    private readonly int _numHeads;
    private readonly int _seqLen;
    private readonly int _embedDim;
    private readonly int _ffDim;

    // Feedforward weights: [embedDim, ffDim] and [ffDim, embedDim]
    protected readonly float[,] _Wff1, _Wff2;
    // Pre-LN: normalise before attention and before feedforward
    private readonly LayerNorm _ln1, _ln2;
    private float[,]? _lastX;
    private float[,]? _lastAttnOut;
    private float[,]? _lastXNorm2; // LN2 output — input to Wff1
    private float[,]? _lastFf1;  // pre-activation

    public AttentionLayer(int seqLen, int embedDim, int numHeads, int ffDim, Random? rng = null)
    {
        _numHeads   = numHeads;
        _seqLen     = seqLen;
        _embedDim   = embedDim;
        _ffDim      = ffDim;

        int headDim = embedDim / numHeads;
        rng ??= new Random(42);

        _heads = new AttentionCore[numHeads];
        for (int h = 0; h < numHeads; h++)
            _heads[h] = CreateHead(seqLen, embedDim, headDim, rng);

        _Wff1 = InitWeight(embedDim, ffDim, rng);
        _Wff2 = InitWeight(ffDim, embedDim, rng);
        _ln1  = new LayerNorm(embedDim);
        _ln2  = new LayerNorm(embedDim);
    }

    /// <summary>Factory for attention heads. Override to substitute an optimised AttentionCore.</summary>
    // Exposed for test vector generation
    internal AttentionCore[] Heads => _heads;
    internal float[,]        Wff1  => _Wff1;
    internal float[,]        Wff2  => _Wff2;
    internal LayerNorm       Ln1   => _ln1;
    internal LayerNorm       Ln2   => _ln2;

    /// <summary>Called once before accumulating a batch. Subclasses switch to accumulate mode.</summary>
    internal virtual void BeginGradAccumulation() { }

    /// <summary>Called after all batch samples. Apply one Adam update using the averaged gradient.</summary>
    internal virtual void FlushGradAccumulation(float lr, int step, int batchSize) { }

    protected virtual AttentionCore CreateHead(int seqLen, int embedDim, int headDim, Random rng)
        => new AttentionCore(seqLen, embedDim, headDim, rng);

    private static float[,] InitWeight(int rows, int cols, Random rng)
    {
        float scale = MathF.Sqrt(2f / rows);
        var w = new float[rows, cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
            {
                double u1 = 1.0 - rng.NextDouble();
                double u2 = 1.0 - rng.NextDouble();
                w[i, j] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2)) * scale;
            }
        return w;
    }

    /// <summary>Forward. Input [seqLen, embedDim]. Returns [seqLen, embedDim].</summary>
    public float[,] Forward(float[,] x)
    {
        _lastX = x;

        // Pre-LN before attention, then attention, then residual
        var xNorm1 = _ln1.Forward(x);
        var headOutputs = new float[_numHeads][,];
        for (int h = 0; h < _numHeads; h++)
            headOutputs[h] = _heads[h].Forward(xNorm1);

        var attnOut = new float[_seqLen, _embedDim];
        for (int h = 0; h < _numHeads; h++)
            for (int t = 0; t < _seqLen; t++)
                for (int d = 0; d < _embedDim; d++)
                    attnOut[t, d] += headOutputs[h][t, d] / _numHeads;

        // Residual: x + attention(LN1(x))
        _lastAttnOut = Add(x, attnOut);

        // Pre-LN before feedforward
        var xNorm2 = _ln2.Forward(_lastAttnOut);
        _lastXNorm2 = xNorm2;
        var ff1 = MatMul(xNorm2, _Wff1);
        _lastFf1 = ff1;
        var ff1Gelu = Gelu(ff1);
        var ff2 = MatMul(ff1Gelu, _Wff2);

        // Residual: attnOut + ff(LN2(attnOut))
        return Add(_lastAttnOut, ff2);
    }

    /// <summary>Backward. dOutput [seqLen, embedDim]. Returns dX [seqLen, embedDim].</summary>
    public virtual float[,] Backward(float[,] dOutput, float learningRate, int step)
    {
        // --- FF sub-block backward ---

        // FF residual skip: dOutput flows to both dAttnOut and through the FF path
        var dFf2 = dOutput;

        // dFf1Relu = dFf2 · Wff2ᵀ  (pre-update _Wff2)
        var dFf1Relu = MatMulTransposeB(dFf2, _Wff2);
        var dFf1     = GeluBackward(_lastFf1!, dFf1Relu);

        // dNorm2 = dFf1 · Wff1ᵀ  (pre-update _Wff1)
        var dNorm2 = MatMulTransposeB(dFf1, _Wff1);

        // Apply FF weight updates
        var ff1ReLUInput = _lastFf1 is not null ? Gelu(_lastFf1) : new float[_seqLen, _ffDim];
        ApplyUpdate(_Wff2, MatMulTransposeA(ff1ReLUInput, dFf2), learningRate, step);
        ApplyUpdate(_Wff1, MatMulTransposeA(_lastXNorm2!, dFf1), learningRate, step);

        // Backprop through LN2; add FF residual skip
        var dAttnOut = _ln2.Backward(dNorm2, learningRate);
        for (int t = 0; t < _seqLen; t++)
            for (int d = 0; d < _embedDim; d++)
                dAttnOut[t, d] += dOutput[t, d];

        // --- Attention sub-block backward ---

        // Backprop through LN1
        var dNorm1 = new float[_seqLen, _embedDim];
        for (int h = 0; h < _numHeads; h++)
        {
            var dHead = Scale(dAttnOut, 1f / _numHeads);
            var dXh   = _heads[h].Backward(dHead, learningRate, step);
            for (int t = 0; t < _seqLen; t++)
                for (int d = 0; d < _embedDim; d++)
                    dNorm1[t, d] += dXh[t, d];
        }

        var dX = _ln1.Backward(dNorm1, learningRate);

        // Attention residual skip
        for (int t = 0; t < _seqLen; t++)
            for (int d = 0; d < _embedDim; d++)
                dX[t, d] += dAttnOut[t, d];

        return dX;
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    protected virtual float[,] MatMul(float[,] a, float[,] b)
    {
        int m = a.GetLength(0), k = a.GetLength(1), n = b.GetLength(1);
        var c = new float[m, n];
        for (int i = 0; i < m; i++)
            for (int l = 0; l < k; l++)
            {
                float av = a[i, l];
                for (int j = 0; j < n; j++)
                    c[i, j] += av * b[l, j];
            }
        return c;
    }

    // C = Aᵀ · B
    protected virtual float[,] MatMulTransposeA(float[,] a, float[,] b)
    {
        int k = a.GetLength(0), m = a.GetLength(1), n = b.GetLength(1);
        var c = new float[m, n];
        for (int l = 0; l < m; l++)
            for (int i = 0; i < k; i++)
            {
                float av = a[i, l];
                for (int j = 0; j < n; j++)
                    c[l, j] += av * b[i, j];
            }
        return c;
    }

    // ── Serialisation ─────────────────────────────────────────────────────────

    internal virtual void CollectWeights(List<(string, int[], float[])> tensors, string prefix)
    {
        _ln1.CollectWeights(tensors, $"{prefix}.ln1");
        for (int h = 0; h < _numHeads; h++)
            _heads[h].CollectWeights(tensors, $"{prefix}.heads.{h}");
        tensors.Add(($"{prefix}.Wff1", [_embedDim, _ffDim], NeuroFile.Flatten(_Wff1)));
        tensors.Add(($"{prefix}.Wff2", [_ffDim, _embedDim], NeuroFile.Flatten(_Wff2)));
        _ln2.CollectWeights(tensors, $"{prefix}.ln2");
    }

    internal virtual void LoadWeights(Dictionary<string, float[]> tensors, string prefix)
    {
        _ln1.LoadWeights(tensors, $"{prefix}.ln1");
        for (int h = 0; h < _numHeads; h++)
            _heads[h].LoadWeights(tensors, $"{prefix}.heads.{h}");
        NeuroFile.TryLoad2D(tensors, $"{prefix}.Wff1", _Wff1);
        NeuroFile.TryLoad2D(tensors, $"{prefix}.Wff2", _Wff2);
        _ln2.LoadWeights(tensors, $"{prefix}.ln2");
    }

    protected virtual float[,] MatMulTransposeB(float[,] a, float[,] b)
    {
        int m = a.GetLength(0), k = a.GetLength(1), n = b.GetLength(0);
        var c = new float[m, n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                float sum = 0f;
                for (int l = 0; l < k; l++)
                    sum += a[i, l] * b[j, l];
                c[i, j] = sum;
            }
        return c;
    }

    private static float[,] Add(float[,] a, float[,] b)
    {
        int r = a.GetLength(0), c = a.GetLength(1);
        var out_ = new float[r, c];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                out_[i, j] = a[i, j] + b[i, j];
        return out_;
    }

    // GeLU: x * Φ(x) ≈ x * σ(1.702x)  — fast tanh approximation
    // GeLU'(x) = Φ(x) + x * φ(x)  where φ is the standard normal PDF
    private static float Gelu(float x) => ExpLutHelper.Gelu(x);

    private static float[,] Gelu(float[,] x)
    {
        int r = x.GetLength(0), c = x.GetLength(1);
        var out_ = new float[r, c];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                out_[i, j] = Gelu(x[i, j]);
        return out_;
    }

    private static float[,] GeluBackward(float[,] preAct, float[,] dOut)
    {
        const float c = 0.7978845608f;
        const float c2 = 0.1070322244f; // 3 * 0.044715 * √(2/π)
        int r = preAct.GetLength(0), cols = preAct.GetLength(1);
        var d = new float[r, cols];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < cols; j++)
            {
                float x = preAct[i, j];
                float x2 = x * x;
                float inner = c * (x + 0.044715f * x * x2);
                float tanh_ = ExpLutHelper.Tanh(inner);
                float sech2 = 1f - tanh_ * tanh_;
                // d(GeLU)/dx = 0.5*(1+tanh) + 0.5*x*sech²*(c + c2*x²)
                d[i, j] = dOut[i, j] * (0.5f * (1f + tanh_) + 0.5f * x * sech2 * (c + c2 * x2));
            }
        return d;
    }

    private static float[,] Relu(float[,] x)
    {
        int r = x.GetLength(0), c = x.GetLength(1);
        var out_ = new float[r, c];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                out_[i, j] = MathF.Max(0f, x[i, j]);
        return out_;
    }

    private static float[,] ReluBackward(float[,] preAct, float[,] dOut)
    {
        int r = preAct.GetLength(0), c = preAct.GetLength(1);
        var d = new float[r, c];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                d[i, j] = preAct[i, j] > 0f ? dOut[i, j] : 0f;
        return d;
    }

    private static float[,] Scale(float[,] x, float s)
    {
        int r = x.GetLength(0), c = x.GetLength(1);
        var out_ = new float[r, c];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                out_[i, j] = x[i, j] * s;
        return out_;
    }

    /// <summary>
    /// Apply a weight update. Default: SGD  w -= lr * grad.
    /// Override in Adam subclasses to maintain moment arrays.
    /// </summary>
    protected virtual void ApplyUpdate(float[,] w, float[,] grad, float lr, int step)
    {
        int r = w.GetLength(0), c = w.GetLength(1);
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                w[i, j] -= lr * grad[i, j];
    }

    private static void AddInPlace(float[,] w, float[,] grad, float scale)
    {
        int r = w.GetLength(0), c = w.GetLength(1);
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                w[i, j] += scale * grad[i, j];
    }
}
