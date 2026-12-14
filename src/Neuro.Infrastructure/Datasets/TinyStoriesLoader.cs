using System.Net.Http;
using System.Text;

namespace Neuro.Infrastructure.Datasets;

/// <summary>
/// Byte-level tokeniser over the TinyStories validation corpus.
/// Downloads on first use to %TEMP%\neurocore-cache\tinystories\ and caches locally.
///
/// Vocabulary: 256 byte values (0–255). No UNK token.
/// VocabSize = 256.
///
/// Usage
/// -----
///   var loader = new TinyStoriesLoader();           // blocks until downloaded + tokenised
///   var (input, target) = loader.GetBatch(64, rng);
///   string text = loader.Decode(tokenIds);
///
/// Sliding-window semantics match ShakespeareLoader:
///   input[i]  = tokens[offset + i]
///   target[i] = tokens[offset + i + 1]
/// </summary>
public sealed class TinyStoriesLoader
{
    private const string DownloadUrl =
        "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt";

    private const string CacheSubDir = "tinystories";
    private const string CacheFile   = "valid.txt";

    /// <summary>Total vocabulary size: 256 byte values (0–255). No UNK.</summary>
    public const int VocabSize = 256;

    private readonly int[] _tokens;
    private readonly int   _trainEnd;  // last index of train split (first 90%)

    /// <summary>All corpus tokens as a flat integer array.</summary>
    public int[] Tokens => _tokens;

    /// <summary>Number of tokens in the corpus.</summary>
    public int Length => _tokens.Length;

    /// <summary>Number of tokens in the training split (first 90%).</summary>
    public int TrainLength => _trainEnd;

    /// <summary>Number of tokens in the validation split (last 10%).</summary>
    public int ValLength => _tokens.Length - _trainEnd;

    public TinyStoriesLoader(Action<string>? progress = null)
    {
        string corpusPath = GetOrDownload(progress);
        string cacheDir   = Path.GetDirectoryName(corpusPath)!;
        string tokenCache = Path.Combine(cacheDir, "tokens_bytes.bin");

        if (File.Exists(tokenCache))
        {
            progress?.Invoke("TinyStories byte token cache hit — skipping tokenisation.");
            _tokens = ReadTokenCache(tokenCache);
        }
        else
        {
            progress?.Invoke("Tokenising as bytes (one-time, ~2s)...");
            byte[] bytes = File.ReadAllBytes(corpusPath);
            _tokens = new int[bytes.Length];
            for (int i = 0; i < bytes.Length; i++) _tokens[i] = bytes[i];
            WriteTokenCache(tokenCache, _tokens);
            progress?.Invoke("Byte token cache saved.");
        }

        _trainEnd = (int)(_tokens.Length * 0.9);
        progress?.Invoke($"TinyStories: {_tokens.Length:N0} tokens, vocab={VocabSize} (byte-level)");
    }

    /// <summary>
    /// Sample a random sliding-window batch from the <b>training split</b> (first 90%).
    /// Returns (input, target) where target[i] = input[i+1].
    /// </summary>
    public (int[] Input, int[] Target) GetBatch(int seqLen, Random rng)
        => SampleFrom(seqLen, rng, 0, _trainEnd);

    /// <summary>
    /// Sample a random sliding-window batch from the <b>validation split</b> (last 10%).
    /// Returns (input, target) where target[i] = input[i+1].
    /// </summary>
    public (int[] Input, int[] Target) GetValBatch(int seqLen, Random rng)
        => SampleFrom(seqLen, rng, _trainEnd, _tokens.Length - 1);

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


    /// <summary>Decode byte token ids back to a string (UTF-8).</summary>
    public string Decode(IEnumerable<int> tokenIds)
    {
        var list = tokenIds.ToArray();
        var bytes = new byte[list.Length];
        for (int i = 0; i < list.Length; i++)
            bytes[i] = (byte)(list[i] & 0xFF);
        return Encoding.UTF8.GetString(bytes);
    }

    // ── Private helpers ───────────────────────────────────────────────────────

    private static string GetOrDownload(Action<string>? progress)
    {
        string cacheDir  = Path.Combine(Path.GetTempPath(), "neurocore-cache", CacheSubDir);
        string cachePath = Path.Combine(cacheDir, CacheFile);

        if (File.Exists(cachePath))
        {
            progress?.Invoke($"TinyStories cache hit: {cachePath}");
            return cachePath;
        }

        Directory.CreateDirectory(cacheDir);
        progress?.Invoke($"Downloading TinyStories validation set...");
        progress?.Invoke($"  URL: {DownloadUrl}");
        progress?.Invoke($"  → {cachePath}");

        using var client = new HttpClient { Timeout = TimeSpan.FromMinutes(10) };
        using var response = client.GetAsync(DownloadUrl, HttpCompletionOption.ResponseHeadersRead)
                                   .GetAwaiter().GetResult();
        response.EnsureSuccessStatusCode();

        using var fileStream = new FileStream(cachePath, FileMode.Create, FileAccess.Write);
        response.Content.CopyToAsync(fileStream).GetAwaiter().GetResult();

        progress?.Invoke("Download complete.");
        return cachePath;
    }

    private static void WriteTokenCache(string path, int[] tokens)
    {
        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        using var bw = new BinaryWriter(fs);
        bw.Write(tokens.Length);
        foreach (var t in tokens) bw.Write(t);
    }

    private static int[] ReadTokenCache(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read);
        using var br = new BinaryReader(fs);
        int count = br.ReadInt32();
        var tokens = new int[count];
        for (int i = 0; i < count; i++) tokens[i] = br.ReadInt32();
        return tokens;
    }
}
