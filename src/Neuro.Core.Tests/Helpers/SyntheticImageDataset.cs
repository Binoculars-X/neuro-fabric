namespace Neuro.Core.Tests.Helpers;

/// <summary>
/// Generates algorithmically-defined 8×8 (64-pixel) synthetic image datasets for training and testing.
///
/// Three classes:
///   Class 0 — "top half bright":  rows 0–3 = 1.0, rows 4–7 = 0.0
///   Class 1 — "left half bright": cols 0–3 = 1.0, cols 4–7 = 0.0
///   Class 2 — "diagonal bright":  pixel(r,c) = 1.0 if r + c &lt; 8, else 0.0
///
/// Gaussian noise (σ=0.15) is added per pixel so the network must generalise.
/// </summary>
internal static class SyntheticImageDataset
{
    public const int ImageSize = 64; // 8×8
    public const int Classes = 3;
    private const float NoiseStdDev = 0.15f;

    // ── Image generators ────────────────────────────────────────────────────

    public static float[] GenerateTopHalf(Random rng) =>
        GenerateWithNoise(rng, (r, _) => r < 4 ? 1f : 0f);

    public static float[] GenerateLeftHalf(Random rng) =>
        GenerateWithNoise(rng, (_, c) => c < 4 ? 1f : 0f);

    public static float[] GenerateDiagonal(Random rng) =>
        GenerateWithNoise(rng, (r, c) => r + c < 8 ? 1f : 0f);

    private static float[] GenerateWithNoise(Random rng, Func<int, int, float> pattern)
    {
        var pixels = new float[ImageSize];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                pixels[r * 8 + c] = Math.Clamp(pattern(r, c) + GaussianNoise(rng, NoiseStdDev), 0f, 1f);
        return pixels;
    }

    // Box–Muller transform
    private static float GaussianNoise(Random rng, float stdDev)
    {
        double u1 = 1.0 - rng.NextDouble();
        double u2 = 1.0 - rng.NextDouble();
        return (float)(stdDev * Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2));
    }

    // ── Dataset builder ──────────────────────────────────────────────────────

    /// <summary>Returns (inputs, one-hot label) pairs for all three classes.</summary>
    public static List<(float[] Input, float[] Label)> Build(int samplesPerClass, int seed)
    {
        var rng = new Random(seed);
        var dataset = new List<(float[], float[])>();

        for (int i = 0; i < samplesPerClass; i++)
        {
            dataset.Add((GenerateTopHalf(rng), OneHot(0)));
            dataset.Add((GenerateLeftHalf(rng), OneHot(1)));
            dataset.Add((GenerateDiagonal(rng), OneHot(2)));
        }
        return dataset;
    }

    public static float[] OneHot(int classIndex)
    {
        var v = new float[Classes];
        v[classIndex] = 1f;
        return v;
    }
}
