using System.Text;
using Neuro.Attention;
using Neuro.Infrastructure.Datasets;
#if !NO_GPU
using Neuro.Gpu.Adam;
#endif
using System.Reflection;

var version = typeof(TransformerBus).Assembly
    .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "?.?.?";
Console.WriteLine($"NeuroFabric Demo v{version}  |  Apache 2.0 License  |  github.com/neuro-fabric");
Console.WriteLine();

// ── Usage ─────────────────────────────────────────────────────────────────────
//
//   neuro-demo <model.neuro> [--temperature 0.8] [--length 200] [--seed 42] [--dataset appointment]
//
//   model.neuro   Path to a checkpoint saved by TransformerBus.Save()
//   --temperature Sampling temperature (default 0.8; 0 = greedy)
//   --length      Tokens to generate per prompt (default 200)
//   --seed        RNG seed for reproducible sampling (default: random)
//   --dataset     appointment = word-level tokeniser; default = byte-level

if (args.Length == 0 || args[0] is "-h" or "--help")
{
    Console.WriteLine("Usage: neuro-demo <model.neuro> [--temperature 0.8] [--length 200] [--seed 42]");
    return;
}

// ── Parse args ────────────────────────────────────────────────────────────────
string modelPath   = args[0];
float  temperature = GetArg(args, "--temperature", 0.8f);
int    genLength   = (int)GetArg(args, "--length",      200);
int?   seedArg     = GetArgInt(args, "--seed");
string dataset     = GetArgStr(args, "--dataset", "shakespeare");
bool   useMoe      = Array.Exists(args, a => a == "--moe");

bool modelExists = useMoe
    ? Directory.Exists(modelPath.EndsWith(".neuro", StringComparison.OrdinalIgnoreCase)
        ? modelPath[..^6] + "_moe" : modelPath + "_moe")
    : File.Exists(modelPath);

if (!modelExists)
{
    string expected = useMoe
        ? modelPath[..^(modelPath.EndsWith(".neuro", StringComparison.OrdinalIgnoreCase) ? 6 : 0)] + "_moe\\"
        : modelPath;
    Console.Error.WriteLine($"Model not found: {expected}");
    return;
}

// ── Load model ────────────────────────────────────────────────────────────────
Console.WriteLine($"Loading {Path.GetFileName(modelPath)} ...");
ITransformerBus bus;
#if !NO_GPU
if (useMoe)
    bus = MoETransformerBus.Load(modelPath);
else
#endif
    bus = TransformerBus.Load(modelPath);

// Configure the exp/LUT helper once — required before any RecipSqrt() call (LayerNorm forward)
ExpLutHelper.Configure();

var rng = seedArg.HasValue ? new Random(seedArg.Value) : new Random();

var savedWith = string.IsNullOrEmpty(bus.AppVersion) ? "unknown" : bus.AppVersion;
Console.WriteLine($"Model ready  seqLen={bus.SeqLen}  vocabSize={bus.VocabSize}  savedWith=v{savedWith}");
Console.WriteLine($"Temperature={temperature}  GenerateLength={genLength}  Dataset={dataset}");
Console.WriteLine();
Console.WriteLine("Type a prompt and press Enter to generate. Empty line = quit.");
Console.WriteLine(new string('-', 60));

// ── Load word-level loader if needed ─────────────────────────────────────────
AppointmentCorpusLoader? apptLoader       = null;
MultiWOZLoader?          mwozLoader       = null;
TinyStoriesLoader?       tinyLoader       = null;
if (dataset.Equals("appointment", StringComparison.OrdinalIgnoreCase))
    apptLoader = new AppointmentCorpusLoader(msg => Console.WriteLine("  " + msg));
else if (dataset.Equals("multiwoz", StringComparison.OrdinalIgnoreCase))
    mwozLoader = new MultiWOZLoader(msg => Console.WriteLine("  " + msg));
else if (dataset.Equals("tinystories", StringComparison.OrdinalIgnoreCase))
    tinyLoader = new TinyStoriesLoader(msg => Console.WriteLine("  " + msg));

// ── Chat loop ─────────────────────────────────────────────────────────────────
bool isWordLevel = apptLoader != null || mwozLoader != null;

while (true)
{
    Console.Write("\n> ");
    string? prompt = Console.ReadLine();
    if (string.IsNullOrEmpty(prompt)) break;

    List<int> window;
    if (apptLoader != null)
    {
        int[] encoded = apptLoader.Encode(prompt);
        window = new List<int>(encoded);
    }
    else if (mwozLoader != null)
    {
        int[] encoded = mwozLoader.Encode(prompt);
        window = new List<int>(encoded);
    }
    else if (tinyLoader != null)
    {
        window = new List<int>(Encoding.UTF8.GetBytes(prompt).Select(b => (int)b));
    }
    else
    {
        // Byte-level tokenisation
        byte[] promptBytes = Encoding.UTF8.GetBytes(prompt);
        window = new List<int>(promptBytes.Select(b => (int)b));
    }

    // Left-pad with 0 or trim to seqLen
    while (window.Count < bus.SeqLen) window.Insert(0, 0);
    if (window.Count > bus.SeqLen) window = window.Skip(window.Count - bus.SeqLen).ToList();

    Console.Write("\n");

    // Reprint the prompt in dim colour so it's distinct from generated text
    Console.ForegroundColor = ConsoleColor.DarkGray;
    Console.Write(prompt);
    Console.ResetColor();

    // Generate tokens autoregressively
    for (int i = 0; i < genLength; i++)
    {
        int[] ctx = window.ToArray();
        int nextToken = bus.Sample(ctx, rng, temperature);

        window.RemoveAt(0);
        window.Add(nextToken);

        if (apptLoader != null)
        {
            Console.Write(" " + apptLoader.Decode([nextToken]));
        }
        else if (mwozLoader != null)
        {
            Console.Write(" " + mwozLoader.Decode([nextToken]));
        }
        else
        {
            byte b = (byte)(nextToken & 0xFF);
            try { Console.Write(Encoding.UTF8.GetString([b])); }
            catch { Console.Write('?'); }
        }
    }

    Console.WriteLine();
    Console.WriteLine(new string('-', 60));
}

Console.WriteLine("Bye.");

// ── Helpers ───────────────────────────────────────────────────────────────────
static float GetArg(string[] args, string name, float defaultVal)
{
    int i = Array.IndexOf(args, name);
    if (i >= 0 && i + 1 < args.Length && float.TryParse(args[i + 1], out float v))
        return v;
    return defaultVal;
}

static int? GetArgInt(string[] args, string name)
{
    int i = Array.IndexOf(args, name);
    if (i >= 0 && i + 1 < args.Length && int.TryParse(args[i + 1], out int v))
        return v;
    return null;
}

static string GetArgStr(string[] args, string name, string defaultVal)
{
    int i = Array.IndexOf(args, name);
    if (i >= 0 && i + 1 < args.Length) return args[i + 1];
    return defaultVal;
}

