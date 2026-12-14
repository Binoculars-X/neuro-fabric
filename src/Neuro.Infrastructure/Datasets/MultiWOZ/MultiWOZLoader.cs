using System.IO.Compression;
using System.Reflection;
using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;

namespace Neuro.Infrastructure.Datasets;

/// <summary>
/// Loads MultiWOZ 2.1 system utterances, builds a top-N word vocab, tokenises.
/// Downloads data.json on first use (~48 MB) to the neuro cache folder.
/// </summary>
public sealed class MultiWOZLoader
{
    // ── Constants ─────────────────────────────────────────────────────────────
    private const string BaseUrl  =
        "https://raw.githubusercontent.com/budzianowski/multiwoz/master/data/MultiWOZ_2.2/train/";
    private static readonly string[] TrainFiles = Enumerable.Range(1, 17)
        .Select(i => $"dialogues_{i:D3}.json").ToArray();
    private const string CacheDir = "multiwoz22";

    private const int UnkToken = 0;
    private const int EosToken = 1;

    // ── State ─────────────────────────────────────────────────────────────────
    private readonly string[] _vocab;   // index → word; 0=<UNK>, 1=<EOS>, 2+=words
    private readonly int[]    _tokens;

    public int    VocabSize => _vocab.Length;
    public int[]  Tokens    => _tokens;
    public int    Length    => _tokens.Length;

    // ── Constructor ───────────────────────────────────────────────────────────
    public MultiWOZLoader(Action<string>? log = null, int topN = 300)
    {
        log ??= _ => { };

        string cacheRoot = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            ".neuro-cache", CacheDir);
        Directory.CreateDirectory(cacheRoot);

        using var http = new HttpClient();
        http.Timeout   = TimeSpan.FromMinutes(5);

        foreach (var file in TrainFiles)
        {
            string dest = Path.Combine(cacheRoot, file);
            if (!File.Exists(dest))
            {
                log($"Downloading {file} ...");
                using var stream = http.GetStreamAsync(BaseUrl + file).GetAwaiter().GetResult();
                using var fs     = File.Create(dest);
                stream.CopyTo(fs);
            }
        }

        log("Parsing system utterances ...");
        var utterances = new List<string>();
        foreach (var file in TrainFiles)
        {
            string dest = Path.Combine(cacheRoot, file);
            utterances.AddRange(ExtractSystemUtterances(dest));
        }
        log($"  {utterances.Count:N0} system turns extracted.");

        // Build vocab from top-N words
        var freq = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (var utt in utterances)
            foreach (var w in Tokenise(utt))
                freq[w] = freq.GetValueOrDefault(w) + 1;

        var topWords = freq
            .OrderByDescending(kv => kv.Value)
            .Take(topN)
            .Select(kv => kv.Key)
            .ToArray();

        // vocab[0]=<UNK>, vocab[1]=<EOS>, vocab[2..]=words
        _vocab = new string[topWords.Length + 2];
        _vocab[0] = "<UNK>";
        _vocab[1] = "<EOS>";
        for (int i = 0; i < topWords.Length; i++)
            _vocab[i + 2] = topWords[i];

        var wordToId = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (int i = 2; i < _vocab.Length; i++)
            wordToId[_vocab[i]] = i;

        // Tokenise all utterances
        var tokens = new List<int>();
        foreach (var utt in utterances)
        {
            foreach (var w in Tokenise(utt))
                tokens.Add(wordToId.TryGetValue(w, out int id) ? id : UnkToken);
            tokens.Add(EosToken);
        }
        _tokens = tokens.ToArray();

        log($"MultiWOZ: {_tokens.Length:N0} tokens, vocab={_vocab.Length} (top-{topN} + UNK + EOS)");
    }

    // ── Public API ────────────────────────────────────────────────────────────

    /// <summary>Returns a (tokens, targets) pair of length seqLen sampled at a random offset.</summary>
    public (int[] tokens, int[] targets) GetBatch(int seqLen, Random rng)
    {
        int maxStart = _tokens.Length - seqLen - 1;
        int start    = rng.Next(0, maxStart);
        var toks     = _tokens[start..(start + seqLen)];
        var tgts     = _tokens[(start + 1)..(start + seqLen + 1)];
        return (toks, tgts);
    }

    /// <summary>Decodes token IDs back to space-separated words.</summary>
    public string Decode(IEnumerable<int> ids) =>
        string.Join(" ", ids.Select(id =>
            id == EosToken ? "." :
            id < _vocab.Length ? _vocab[id] : "<UNK>"));

    /// <summary>Encodes a prompt string to token IDs (for demo app).</summary>
    public int[] Encode(string text)
    {
        var wordToId = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        for (int i = 2; i < _vocab.Length; i++)
            wordToId[_vocab[i]] = i;

        return Tokenise(text)
            .Select(w => wordToId.TryGetValue(w, out int id) ? id : UnkToken)
            .ToArray();
    }

    // ── Internals ─────────────────────────────────────────────────────────────

    private static List<string> ExtractSystemUtterances(string jsonPath)
    {
        var result = new List<string>();
        using var stream = File.OpenRead(jsonPath);
        using var doc    = JsonDocument.Parse(stream);

        // MultiWOZ 2.2: root is an array of dialogue objects
        foreach (var dialogue in doc.RootElement.EnumerateArray())
        {
            if (!dialogue.TryGetProperty("turns", out var turns)) continue;
            foreach (var turn in turns.EnumerateArray())
            {
                if (!turn.TryGetProperty("speaker", out var speaker)) continue;
                if (!speaker.GetString()!.Equals("SYSTEM", StringComparison.OrdinalIgnoreCase)) continue;
                if (!turn.TryGetProperty("utterance", out var utt)) continue;
                string text = utt.GetString() ?? "";
                if (!string.IsNullOrWhiteSpace(text))
                    result.Add(text);
            }
        }

        return result;
    }

    private static IEnumerable<string> Tokenise(string text)
    {
        // Lowercase, strip punctuation except apostrophes, split on whitespace
        string cleaned = Regex.Replace(text.ToLowerInvariant(), @"[^a-z0-9'\s]", " ");
        return cleaned.Split(' ', StringSplitOptions.RemoveEmptyEntries);
    }
}
