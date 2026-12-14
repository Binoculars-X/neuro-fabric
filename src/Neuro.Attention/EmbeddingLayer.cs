namespace Neuro.Attention;

/// <summary>
/// Token embedding table: maps integer token ids → dense float vectors.
/// Weights are learnable (updated by backprop).
/// On FPGA: one BRAM block per embedding row, read on Encode signal.
/// </summary>
public class EmbeddingLayer
{
    private readonly float[,] _weights;   // [vocabSize, embedDim]
    private readonly float[,] _gradients; // accumulated gradients
    private int[]? _lastTokens;

    public int VocabSize { get; }
    public int EmbedDim  { get; }

    /// <summary>
    /// Direct access to the weight matrix [vocabSize, embedDim] for weight tying.
    /// TransformerBus uses this as the transposed output projection.
    /// </summary>
    public float[,] Weights => _weights;

    /// <summary>
    /// Accumulates gradient from the tied output projection into the embedding gradient table.
    /// dEmbedding [vocabSize, embedDim] — same shape as _weights.
    /// Called before UpdateWeights so both gradient sources are merged in one update.
    /// </summary>
    public void AccumulateTiedGradient(float[,] dEmbedding, float learningRate)
    {
        for (int v = 0; v < VocabSize; v++)
            for (int d = 0; d < EmbedDim; d++)
                _gradients[v, d] += dEmbedding[v, d];
    }

    public EmbeddingLayer(int vocabSize, int embedDim, Random? rng = null)
    {
        VocabSize = vocabSize;
        EmbedDim  = embedDim;
        _weights   = new float[vocabSize, embedDim];
        _gradients = new float[vocabSize, embedDim];

        rng ??= new Random(42);
        float scale = MathF.Sqrt(1f / embedDim);
        for (int v = 0; v < vocabSize; v++)
            for (int d = 0; d < embedDim; d++)
                _weights[v, d] = (float)(rng.NextDouble() * 2 - 1) * scale;
    }

    /// <summary>Forward: returns [seqLen, embedDim] embedding matrix.</summary>
    public float[,] Forward(int[] tokens)
    {
        _lastTokens = tokens;
        int seqLen = tokens.Length;
        var output = new float[seqLen, EmbedDim];
        for (int t = 0; t < seqLen; t++)
            for (int d = 0; d < EmbedDim; d++)
                output[t, d] = _weights[tokens[t], d];
        return output;
    }

    /// <summary>Backward: accumulates embedding gradients from upstream dOutput [seqLen, embedDim].</summary>
    public void Backward(float[,] dOutput)
    {
        if (_lastTokens is null) return;
        for (int t = 0; t < _lastTokens.Length; t++)
            for (int d = 0; d < EmbedDim; d++)
                _gradients[_lastTokens[t], d] += dOutput[t, d];
    }

    public virtual void UpdateWeights(float learningRate)
    {
        for (int v = 0; v < VocabSize; v++)
            for (int d = 0; d < EmbedDim; d++)
            {
                _weights[v, d]   -= learningRate * _gradients[v, d];
                _gradients[v, d]  = 0f;
            }
    }

    /// <summary>Read-only access to accumulated gradients for Adam subclasses.</summary>
    protected float[,] Gradients => _gradients;

    /// <summary>Collect optimizer state (moments) into the tensor list. No-op in base class.</summary>
    /// <summary>Called once before accumulating a batch. Subclasses switch to accumulate mode.</summary>
    internal virtual void BeginGradAccumulation() { }

    /// <summary>Called after all batch samples. Apply one Adam update using the averaged gradient.</summary>
    internal virtual void FlushGradAccumulation(float lr, int batchSize) { }

    internal virtual void CollectMoments(List<(string, int[], float[])> tensors, string prefix) { }

    /// <summary>Load optimizer state (moments) from a tensor dict. No-op in base class.</summary>
    internal virtual void LoadMoments(Dictionary<string, float[]> tensors, string prefix) { }
}
