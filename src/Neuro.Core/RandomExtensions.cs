namespace Neuro.Core;

/// <summary>Extension methods on <see cref="Random"/> used by the core library.</summary>
internal static class RandomExtensions
{
    /// <summary>
    /// Returns a sample from a standard normal distribution N(0,1) using the Box–Muller transform.
    /// </summary>
    public static double NextGaussian(this Random rng)
    {
        double u1 = 1.0 - rng.NextDouble();
        double u2 = 1.0 - rng.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Sin(2.0 * Math.PI * u2);
    }
}
