using System.Reflection;
using System.Text.RegularExpressions;

namespace Neuro.Infrastructure.Datasets;

/// <summary>
/// Word-level tokeniser over the embedded appointment dialogue corpus (appointment.txt).
/// Corpus was written by GPT under a strict vocabulary constraint — all 4 dialogue types:
/// questions, confirmations, negatives/alternatives, acknowledgements.
///
/// Vocabulary: all unique words extracted from the corpus, sorted by frequency.
///   Token 0 = &lt;UNK&gt;, Token 1 = &lt;EOS&gt; (one per sentence), Tokens 2+ = words.
///
/// Embedding cost: 64 x ~120 words = ~7.7K params — leaves ~86K for transformer layers.
/// </summary>
public sealed class AppointmentCorpusLoader
{
    private const string ResourceName =
        "Neuro.Infrastructure.Datasets.Appointment.appointment.txt";
    private const int EosToken = 1;

    public int   VocabSize => _vocab.Length;
    public int[] Tokens    => _tokens;
    public int   Length    => _tokens.Length;

    private readonly string[] _vocab;
    private readonly int[]    _tokens;

    public AppointmentCorpusLoader(Action<string>? progress = null)
    {
        string text = ReadEmbedded();
        _vocab  = BuildVocab(text);
        _tokens = Tokenise(text, _vocab);
        progress?.Invoke($"Appointment corpus: {_tokens.Length:N0} tokens, vocab={VocabSize}");
    }

    public (int[] Input, int[] Target) GetBatch(int seqLen, Random rng)
    {
        int offset = rng.Next(0, _tokens.Length - seqLen);
        var input  = new int[seqLen];
        var target = new int[seqLen];
        for (int i = 0; i < seqLen; i++)
        {
            input[i]  = _tokens[offset + i];
            target[i] = _tokens[offset + i + 1];
        }
        return (input, target);
    }

    public int[] Encode(string text)
    {
        var words = text.ToLowerInvariant()
                        .Split(' ', StringSplitOptions.RemoveEmptyEntries);
        return words.Select(w =>
        {
            int idx = Array.IndexOf(_vocab, w);
            return idx >= 0 ? idx : 0; // 0 = <UNK>
        }).ToArray();
    }

    public string Decode(IEnumerable<int> ids) =>
        string.Join(" ", ids.Select(id =>
            id == 0 ? "<unk>" :
            id == 1 ? "."     :
            id < _vocab.Length ? _vocab[id] : "<unk>"));

    // ── Internals ─────────────────────────────────────────────────────────────

    private static string ReadEmbedded()
    {
        using var stream = Assembly.GetExecutingAssembly()
            .GetManifestResourceStream(ResourceName)
            ?? throw new InvalidOperationException(
                $"Resource '{ResourceName}' not found. " +
                "Ensure appointment.txt is EmbeddedResource in Neuro.Infrastructure.csproj.");
        return new StreamReader(stream).ReadToEnd();
    }

    private static string[] BuildVocab(string text)
    {
        var freq = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (var w in Words(text)) { freq.TryGetValue(w, out int c); freq[w] = c + 1; }
        var ordered = freq.OrderByDescending(kv => kv.Value).Select(kv => kv.Key).ToArray();
        var vocab   = new string[ordered.Length + 2];
        vocab[0] = "<UNK>"; vocab[1] = "<EOS>";
        for (int i = 0; i < ordered.Length; i++) vocab[i + 2] = ordered[i];
        return vocab;
    }

    private static int[] Tokenise(string text, string[] vocab)
    {
        var wordToId = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (int i = 0; i < vocab.Length; i++) wordToId[vocab[i]] = i;

        var tokens = new List<int>();
        foreach (var line in text.Split('\n'))
        {
            if (line.Trim().Length == 0) continue;
            foreach (var w in Words(line))
                tokens.Add(wordToId.TryGetValue(w, out var id) ? id : 0);
            tokens.Add(EosToken);
        }
        return tokens.ToArray();
    }

    private static IEnumerable<string> Words(string text) =>
        Regex.Matches(text.ToLowerInvariant(), @"[a-z]+").Select(m => m.Value);
}
