namespace Neuro.Attention;

/// <summary>
/// Sinusoidal positional encoding — stateless, no learnable parameters.
/// On FPGA: computed once at startup, stored in a small read-only BRAM (zero weight traffic).
/// PE(pos, 2i)   = sin(pos / 10000^(2i/d))
/// PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
/// </summary>
public static class PositionalEncoding
{
    /// <summary>
    /// Adds positional encoding in-place to embeddings [seqLen, embedDim].
    /// </summary>
    public static void AddInPlace(float[,] embeddings)
    {
        int seqLen   = embeddings.GetLength(0);
        int embedDim = embeddings.GetLength(1);

        for (int pos = 0; pos < seqLen; pos++)
        {
            for (int i = 0; i < embedDim / 2; i++)
            {
                float freq = 1f / MathF.Pow(10000f, 2f * i / embedDim);
                embeddings[pos, 2 * i]     += MathF.Sin(pos * freq);
                if (2 * i + 1 < embedDim)
                    embeddings[pos, 2 * i + 1] += MathF.Cos(pos * freq);
            }
        }
    }

    /// <summary>
    /// Returns a new [seqLen, embedDim] positional encoding matrix (for inspection / tests).
    /// </summary>
    public static float[,] Compute(int seqLen, int embedDim)
    {
        var pe = new float[seqLen, embedDim];
        for (int pos = 0; pos < seqLen; pos++)
        {
            for (int i = 0; i < embedDim / 2; i++)
            {
                float freq = 1f / MathF.Pow(10000f, 2f * i / embedDim);
                pe[pos, 2 * i] = MathF.Sin(pos * freq);
                if (2 * i + 1 < embedDim)
                    pe[pos, 2 * i + 1] = MathF.Cos(pos * freq);
            }
        }
        return pe;
    }
}
