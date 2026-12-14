namespace Neuro.Attention;

/// <summary>
/// Single attention head: Q/K/V projections + scaled dot-product attention + backprop.
/// Maps to one FPGA attention DSP block with local SRAM weights (Wq, Wk, Wv, Wo).
/// 
/// Forward:  X[T,d] → Q=X·Wq, K=X·Wk, V=X·Wv → scores=QKᵀ/√d_head → softmax → A·V → output
/// Backward: standard attention backprop — gradients flow through softmax, matmuls, projections.
/// </summary>
public class AttentionCore
{
    protected readonly int _seqLen;
    protected readonly int _embedDim;
    protected readonly int _headDim;

    // Projection weights [embedDim, headDim]
    protected readonly float[,] _Wq, _Wk, _Wv;
    // Output projection [headDim, embedDim]
    protected readonly float[,] _Wo;
    // Precomputed attention scale 1/√headDim
    protected readonly float _scale;

    // Cached for backprop
    protected float[,]? _lastX;
    protected float[,]? _lastQ, _lastK, _lastV;
    protected float[,]? _lastScores;  // post-softmax attention weights [T, T]
    protected float[,]? _lastAttnOut; // AV before Wo [T, headDim]

    public AttentionCore(int seqLen, int embedDim, int headDim, Random? rng = null)
    {
        _seqLen   = seqLen;
        _embedDim = embedDim;
        _headDim  = headDim;

        rng ??= new Random(42);
        _Wq = InitWeight(embedDim, headDim, rng);
        _Wk = InitWeight(embedDim, headDim, rng);
        _Wv = InitWeight(embedDim, headDim, rng);
        _Wo = InitWeight(headDim, embedDim, rng);
        _scale = 1f / MathF.Sqrt(headDim);
    }

    // Exposed for test vector generation
    internal float[,] Wq => _Wq;
    internal float[,] Wk => _Wk;
    internal float[,] Wv => _Wv;
    internal float[,] Wo => _Wo;

    /// <summary>
    /// Overwrite weight matrices — used by tests to load externally generated weights.
    /// </summary>
    internal void LoadWeights(float[,] wq, float[,] wk, float[,] wv, float[,] wo)
    {
        Buffer.BlockCopy(wq, 0, _Wq, 0, wq.Length * sizeof(float));
        Buffer.BlockCopy(wk, 0, _Wk, 0, wk.Length * sizeof(float));
        Buffer.BlockCopy(wv, 0, _Wv, 0, wv.Length * sizeof(float));
        Buffer.BlockCopy(wo, 0, _Wo, 0, wo.Length * sizeof(float));
    }

    private static float[,] InitWeight(int rows, int cols, Random rng)
    {
        float scale = MathF.Sqrt(2f / rows); // He init
        var w = new float[rows, cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
            {
                // Box-Muller
                double u1 = 1.0 - rng.NextDouble();
                double u2 = 1.0 - rng.NextDouble();
                w[i, j] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2)) * scale;
            }
        return w;
    }

    /// <summary>Forward pass. Input X [seqLen, embedDim]. Returns output [seqLen, embedDim].</summary>
    public virtual float[,] Forward(float[,] x)
    {
        _lastX = x;

        _lastQ = MatMul(x, _Wq);            // [T, dh]
        _lastK = MatMul(x, _Wk);            // [T, dh]
        _lastV = MatMul(x, _Wv);            // [T, dh]

        float scale = _scale;

        // scores = Q·Kᵀ / √dh  [T, T]
        var scores = new float[_seqLen, _seqLen];
        for (int i = 0; i < _seqLen; i++)
            for (int j = 0; j < _seqLen; j++)
            {
                float dot = 0f;
                for (int d = 0; d < _headDim; d++)
                    dot += _lastQ[i, d] * _lastK[j, d];
                scores[i, j] = dot * scale;
            }

        // Causal mask: future positions set to -∞
        for (int i = 0; i < _seqLen; i++)
            for (int j = i + 1; j < _seqLen; j++)
                scores[i, j] = float.NegativeInfinity;

        // Softmax row-wise
        _lastScores = Softmax(scores);

        // attnOut = A·V  [T, dh]
        _lastAttnOut = MatMul(_lastScores, _lastV);

        // output = attnOut·Wo  [T, embedDim]
        return MatMul(_lastAttnOut, _Wo);
    }

    /// <summary>
    /// Backward pass. dOutput [seqLen, embedDim]. Returns dX [seqLen, embedDim].
    /// Updates weight gradients internally; call UpdateWeights to apply.
    /// </summary>
    public virtual float[,] Backward(float[,] dOutput, float learningRate, int step)
    {
        // --- Compute ALL gradients using pre-update weights, then apply updates ---

        // dAttnOut = dOutput · Woᵀ  [T, dh]
        var dAttnOut = MatMulTransposeB(dOutput, _Wo);

        // dScores (pre-softmax gradient through softmax)  [T, T]
        var dScores = SoftmaxBackward(_lastScores!, dAttnOut, _lastV!);

        // Scale by 1/√dh
        float scale = _scale;
        for (int i = 0; i < _seqLen; i++)
            for (int j = 0; j < _seqLen; j++)
                dScores[i, j] *= scale;

        // dV = Aᵀ · dAttnOut  [T, dh]
        var dV = MatMulTransposeA(_lastScores!, dAttnOut);

        // dQ = dScores · K  [T, dh]
        var dQ = MatMul(dScores, _lastK!);

        // dK = dScoresᵀ · Q  [T, dh]
        var dK = MatMulTransposeA(dScores, _lastQ!);

        // dX = dQ·Wqᵀ + dK·Wkᵀ + dV·Wvᵀ  (uses pre-update weights)
        var dX  = MatMulTransposeB(dQ, _Wq);
        var dXk = MatMulTransposeB(dK, _Wk);
        var dXv = MatMulTransposeB(dV, _Wv);
        for (int i = 0; i < _seqLen; i++)
            for (int j = 0; j < _embedDim; j++)
                dX[i, j] += dXk[i, j] + dXv[i, j];

        // --- Now apply weight updates ---
        var dWo = MatMulTransposeA(_lastAttnOut!, dOutput);
        ApplyUpdate(_Wo, dWo, learningRate, step);

        ApplyUpdate(_Wq, MatMulTransposeA(_lastX!, dQ), learningRate, step);
        ApplyUpdate(_Wk, MatMulTransposeA(_lastX!, dK), learningRate, step);
        ApplyUpdate(_Wv, MatMulTransposeA(_lastX!, dV), learningRate, step);

        return dX;
    }

    // ── Serialisation ─────────────────────────────────────────────────────────

    internal virtual void CollectWeights(List<(string, int[], float[])> tensors, string prefix)
    {
        tensors.Add(($"{prefix}.Wq", [_embedDim, _headDim], NeuroFile.Flatten(_Wq)));
        tensors.Add(($"{prefix}.Wk", [_embedDim, _headDim], NeuroFile.Flatten(_Wk)));
        tensors.Add(($"{prefix}.Wv", [_embedDim, _headDim], NeuroFile.Flatten(_Wv)));
        tensors.Add(($"{prefix}.Wo", [_headDim, _embedDim], NeuroFile.Flatten(_Wo)));
    }

    internal virtual void LoadWeights(Dictionary<string, float[]> tensors, string prefix)
    {
        NeuroFile.TryLoad2D(tensors, $"{prefix}.Wq", _Wq);
        NeuroFile.TryLoad2D(tensors, $"{prefix}.Wk", _Wk);
        NeuroFile.TryLoad2D(tensors, $"{prefix}.Wv", _Wv);
        NeuroFile.TryLoad2D(tensors, $"{prefix}.Wo", _Wo);
    }

    // ── Matrix helpers ────────────────────────────────────────────────────────

    protected virtual float[,] MatMul(float[,] a, float[,] b)
    {
        int m = a.GetLength(0), k = a.GetLength(1), n = b.GetLength(1);
        var c = new float[m, n];
        for (int i = 0; i < m; i++)
            for (int l = 0; l < k; l++)
            {
                float aVal = a[i, l];
                for (int j = 0; j < n; j++)
                    c[i, j] += aVal * b[l, j];
            }
        return c;
    }

    // C = A · Bᵀ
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

    // C = Aᵀ · B
    protected virtual float[,] MatMulTransposeA(float[,] a, float[,] b)
    {
        int k = a.GetLength(0), m = a.GetLength(1), n = b.GetLength(1);
        var c = new float[m, n];
        for (int l = 0; l < m; l++)
            for (int i = 0; i < k; i++)
            {
                float aVal = a[i, l];
                for (int j = 0; j < n; j++)
                    c[l, j] += aVal * b[i, j];
            }
        return c;
    }

    private float[,] Softmax(float[,] x)
    {
        int rows = x.GetLength(0), cols = x.GetLength(1);
        var out_ = new float[rows, cols];
        for (int i = 0; i < rows; i++)
        {
            float max = float.NegativeInfinity;
            for (int j = 0; j < cols; j++)
                if (x[i, j] > max) max = x[i, j];

            float sum = 0f;
            for (int j = 0; j < cols; j++)
            {
                float v = ExpLutHelper.Exp(x[i, j] - max);
                out_[i, j] = v;
                sum += v;
            }
            for (int j = 0; j < cols; j++)
                out_[i, j] /= sum;
        }
        return out_;
    }

    // Gradient through softmax + AV matmul combined: dScores[i,j] = sum_d(dAttnOut[i,d]*V[j,d]) then softmax backprop
    protected static float[,] SoftmaxBackward(float[,] a, float[,] dAttnOut, float[,] v)
    {
        int t = a.GetLength(0), dh = v.GetLength(1);
        // dA[i,j] = sum_d dAttnOut[i,d] * V[j,d]
        var dA = new float[t, t];
        for (int i = 0; i < t; i++)
            for (int j = 0; j < t; j++)
            {
                float sum = 0f;
                for (int d = 0; d < dh; d++)
                    sum += dAttnOut[i, d] * v[j, d];
                dA[i, j] = sum;
            }

        // Softmax backward: dScores[i,j] = a[i,j]*(dA[i,j] - sum_k(a[i,k]*dA[i,k]))
        var dScores = new float[t, t];
        for (int i = 0; i < t; i++)
        {
            float dot = 0f;
            for (int j = 0; j < t; j++)
                dot += a[i, j] * dA[i, j];
            for (int j = 0; j < t; j++)
                dScores[i, j] = a[i, j] * (dA[i, j] - dot);
        }
        return dScores;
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

    protected static void AddInPlace(float[,] w, float[,] grad, float scale)
    {
        int r = w.GetLength(0), c = w.GetLength(1);
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                w[i, j] += scale * grad[i, j];
    }
}
