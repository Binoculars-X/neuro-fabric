using System.Text;

namespace Neuro.Infrastructure.Datasets;

/// <summary>
/// Smoke-test subset of TinyStories: loads the first <paramref name="fraction"/> of the
/// pre-built byte token cache so a BUG-001 gradient-accumulation fix can be verified in minutes
/// rather than 19+ hours.
///
/// Reuses the same cache files as <see cref="TinyStoriesLoader"/> — no re-download needed.
/// The corpus must have been loaded by <see cref="TinyStoriesLoader"/> at least once.
///
/// Byte-level tokenisation (vocab=256) and sliding-window semantics are identical to
/// <see cref="TinyStoriesLoader"/>: 90 % train / 10 % val split applied to the subset.
/// </summary>
public sealed class TinyStoriesSubsetLoader
{
    private const string CacheSubDir = "tinystories";

    /// <summary>Total vocabulary size (mirrors TinyStoriesLoader).</summary>
    public const int VocabSize = TinyStoriesLoader.VocabSize;

    private readonly int[] _tokens;
    private readonly int   _trainEnd;

    /// <summary>Number of tokens in the subset.</summary>
    public int Length => _tokens.Length;

    /// <summary>Number of tokens in the training split (first 90 % of subset).</summary>
    public int TrainLength => _trainEnd;

    /// <summary>Number of tokens in the validation split (last 10 % of subset).</summary>
    public int ValLength => _tokens.Length - _trainEnd;

    /// <param name="fraction">Fraction of the full corpus to use (default 0.01 = 1 %).</param>
    /// <param name="progress">Optional progress callback.</param>
    public TinyStoriesSubsetLoader(double fraction = 0.01, Action<string>? progress = null)
    {
        if (fraction <= 0 || fraction > 1)
            throw new ArgumentOutOfRangeException(nameof(fraction), "Must be in (0, 1].");

        string cacheDir   = Path.Combine(Path.GetTempPath(), "neurocore-cache", CacheSubDir);
        string tokenCache = Path.Combine(cacheDir, "tokens_bytes.bin");

        if (!File.Exists(tokenCache))
            throw new InvalidOperationException(
                "TinyStories byte cache not found. Run TinyStoriesLoader once to build the cache.");

        progress?.Invoke("TinyStoriesSubset: loading byte token cache (partial read)...");
        int totalCount = PeekTokenCount(tokenCache);
        int subsetLen  = Math.Max((int)(totalCount * fraction), 2048);
        _tokens = ReadTokenCachePartial(tokenCache, subsetLen);

        _trainEnd = (int)(_tokens.Length * 0.9);
        progress?.Invoke(
            $"TinyStoriesSubset: {_tokens.Length:N0} tokens ({fraction*100:F1} % of {totalCount:N0}), " +
            $"train={_trainEnd:N0}, val={_tokens.Length - _trainEnd:N0}");
    }

    /// <summary>Sample a random sliding-window batch from the training split.</summary>
    public (int[] Input, int[] Target) GetBatch(int seqLen, Random rng)
        => SampleFrom(seqLen, rng, 0, _trainEnd);

    /// <summary>Sample a random sliding-window batch from the validation split.</summary>
    public (int[] Input, int[] Target) GetValBatch(int seqLen, Random rng)
        => SampleFrom(seqLen, rng, _trainEnd, _tokens.Length - 1);

    // ── Private helpers ───────────────────────────────────────────────────────

    private (int[] Input, int[] Target) SampleFrom(int seqLen, Random rng, int rangeStart, int rangeEnd)
    {
        if (seqLen < 1)
            throw new ArgumentOutOfRangeException(nameof(seqLen), "seqLen must be >= 1.");
        if (seqLen >= rangeEnd - rangeStart)
            throw new ArgumentOutOfRangeException(nameof(seqLen),
                $"seqLen ({seqLen}) must be less than range length ({rangeEnd - rangeStart}).");

        int offset = rng.Next(rangeStart, rangeEnd - seqLen);
        var input  = new int[seqLen];
        var target = new int[seqLen];
        for (int i = 0; i < seqLen; i++)
        {
            input[i]  = _tokens[offset + i];
            target[i] = _tokens[offset + i + 1];
        }
        return (input, target);
    }

    private static int PeekTokenCount(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read);
        using var br = new BinaryReader(fs);
        return br.ReadInt32();
    }

    private static int[] ReadTokenCachePartial(string path, int count)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read);
        using var br = new BinaryReader(fs);
        int total  = br.ReadInt32();
        int toRead = Math.Min(count, total);
        var tokens = new int[toRead];
        for (int i = 0; i < toRead; i++) tokens[i] = br.ReadInt32();
        return tokens;
    }
}
