using System.Reflection;
using System.Text;

namespace Neuro.Infrastructure.Datasets;

/// <summary>
/// Byte-level tokeniser over the Tiny-Shakespeare corpus (~1 MB, embedded resource).
/// Vocabulary size: 256 (raw UTF-8 bytes). No external tokenizer needed.
///
/// Usage
/// -----
///   var loader = new ShakespeareLoader();
///   // Returns all tokens once. Cache the array and sample batches from it.
///   int[] tokens = loader.Tokens;
///
///   var rng = new Random(42);
///   var (input, target) = loader.GetBatch(seqLen: 64, rng);
///
/// Sliding-window semantics
/// ------------------------
///   input[i]  = tokens[offset + i]
///   target[i] = tokens[offset + i + 1]   (next-token prediction)
/// </summary>
public sealed class ShakespeareLoader
{
    private const string ResourceName = "Neuro.Infrastructure.Datasets.shakespeare.txt";

    /// <summary>256 — raw byte vocabulary; every possible UTF-8 byte is a valid token.</summary>
    public const int VocabSize = 256;

    private readonly int[] _tokens;
    private readonly int    _trainEnd;   // last index of train split (first 90%)

    /// <summary>All corpus tokens as a flat integer array (each value in [0, 255]).</summary>
    public int[] Tokens => _tokens;

    /// <summary>Number of tokens in the corpus.</summary>
    public int Length => _tokens.Length;

    /// <summary>Number of tokens in the training split (first 90%).</summary>
    public int TrainLength => _trainEnd;

    /// <summary>Number of tokens in the validation split (last 10%).</summary>
    public int ValLength => _tokens.Length - _trainEnd;

    public ShakespeareLoader()
    {
        var assembly = Assembly.GetExecutingAssembly();
        using var stream = assembly.GetManifestResourceStream(ResourceName)
            ?? throw new InvalidOperationException(
                $"Embedded resource '{ResourceName}' not found. " +
                "Ensure shakespeare.txt is marked as EmbeddedResource in Neuro.Infrastructure.csproj.");

        // Read raw bytes → token ids (identity mapping: byte value = token id)
        var bytes = new byte[stream.Length];
        stream.ReadExactly(bytes, 0, bytes.Length);

        _tokens = new int[bytes.Length];
        for (int i = 0; i < bytes.Length; i++)
            _tokens[i] = bytes[i];

        _trainEnd = (int)(_tokens.Length * 0.9);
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

    /// <summary>
    /// Decode a sequence of token ids back to a UTF-8 string.
    /// Invalid byte sequences are replaced with the Unicode replacement character.
    /// </summary>
    public static string Decode(IEnumerable<int> tokenIds)
    {
        var bytes = tokenIds.Select(id => (byte)id).ToArray();
        return Encoding.UTF8.GetString(bytes);
    }
}
