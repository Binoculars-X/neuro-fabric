namespace Neuro.Attention;

/// <summary>
/// Pre-LN Layer Normalisation — normalises each token's embedding vector independently.
/// Applied *before* attention and *before* the feedforward block (Pre-LN, not Post-LN).
///
/// Forward:  y = (x - μ) / (σ + ε) * γ + β
/// Backward: standard LN gradient with respect to γ, β, and x.
///
/// On FPGA: one LN unit per chip boundary — running mean/variance over d values
/// using a shift-register accumulator. No off-chip memory required.
/// </summary>
public sealed class LayerNorm
{
    private readonly int _dim;
    private readonly float _eps;

    // Learnable scale (γ) and shift (β), both [dim]
    private readonly float[] _gamma;
    private readonly float[] _beta;

    // Cached for backprop
    private float[,]? _lastX;
    private float[,]? _lastXHat;   // normalised x before γ/β
    private float[]?  _lastMean;
    private float[]?  _lastVar;

    // Exposed for test vector generation
    internal float[] Gamma => _gamma;
    internal float[] Beta  => _beta;

    public LayerNorm(int dim, float eps = 1e-5f)
    {
        _dim   = dim;
        _eps   = eps;
        _gamma = new float[dim];
        _beta  = new float[dim];
        // γ=1, β=0 — identity at initialisation
        Array.Fill(_gamma, 1f);
    }

    /// <summary>Forward. x [seqLen, dim]. Returns normalised [seqLen, dim].</summary>
    public float[,] Forward(float[,] x)
    {
        int t = x.GetLength(0);
        _lastX    = x;
        _lastXHat = new float[t, _dim];
        _lastMean = new float[t];
        _lastVar  = new float[t];

        var out_ = new float[t, _dim];

        for (int i = 0; i < t; i++)
        {
            // Mean
            float mean = 0f;
            for (int d = 0; d < _dim; d++) mean += x[i, d];
            mean /= _dim;
            _lastMean[i] = mean;

            // Variance
            float var_ = 0f;
            for (int d = 0; d < _dim; d++) { float v = x[i, d] - mean; var_ += v * v; }
            var_ /= _dim;
            _lastVar[i] = var_;

            float invStd = ExpLutHelper.RecipSqrt(var_ + _eps);

            for (int d = 0; d < _dim; d++)
            {
                float xHat = (x[i, d] - mean) * invStd;
                _lastXHat[i, d] = xHat;
                out_[i, d] = _gamma[d] * xHat + _beta[d];
            }
        }

        return out_;
    }

    /// <summary>
    /// Overwrite γ and β — used by tests to match externally generated per-token parameters.
    /// </summary>
    internal void SetParameters(float[] gamma, float[] beta)
    {
        gamma.CopyTo(_gamma, 0);
        beta.CopyTo(_beta, 0);
    }

    /// <summary>
    /// Backward. dOut [seqLen, dim]. Returns dX [seqLen, dim].
    /// Updates γ and β in-place.
    /// </summary>
    public float[,] Backward(float[,] dOut, float learningRate)
    {
        int t = dOut.GetLength(0);
        var dX = new float[t, _dim];

        var dGamma = new float[_dim];
        var dBeta  = new float[_dim];

        for (int i = 0; i < t; i++)
        {
            float invStd = ExpLutHelper.RecipSqrt(_lastVar![i] + _eps);

            // dGamma, dBeta accumulators
            for (int d = 0; d < _dim; d++)
            {
                dGamma[d] += dOut[i, d] * _lastXHat![i, d];
                dBeta[d]  += dOut[i, d];
            }

            // dXHat = dOut * γ
            // dX = (1/σ) * (dXHat - mean(dXHat) - xHat * mean(dXHat * xHat))
            float sumDxh   = 0f;
            float sumDxhXh = 0f;
            for (int d = 0; d < _dim; d++)
            {
                float dxh = dOut[i, d] * _gamma[d];
                sumDxh   += dxh;
                sumDxhXh += dxh * _lastXHat![i, d];
            }

            for (int d = 0; d < _dim; d++)
            {
                float dxh = dOut[i, d] * _gamma[d];
                dX[i, d] = invStd / _dim * (_dim * dxh - sumDxh - _lastXHat![i, d] * sumDxhXh);
            }
        }

        // Apply γ/β updates
        for (int d = 0; d < _dim; d++)
        {
            _gamma[d] -= learningRate * dGamma[d];
            _beta[d]  -= learningRate * dBeta[d];
        }

        return dX;
    }

    // ── Serialisation ─────────────────────────────────────────────────────────

    internal void CollectWeights(List<(string, int[], float[])> tensors, string prefix)
    {
        tensors.Add(($"{prefix}.gamma", [_dim],        _gamma.ToArray()));
        tensors.Add(($"{prefix}.beta",  [_dim],        _beta.ToArray()));
    }

    internal void LoadWeights(Dictionary<string, float[]> tensors, string prefix)
    {
        NeuroFile.TryLoad1D(tensors, $"{prefix}.gamma", _gamma);
        NeuroFile.TryLoad1D(tensors, $"{prefix}.beta",  _beta);
    }
}
