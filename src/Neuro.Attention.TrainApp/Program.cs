using Neuro.Attention;
using Neuro.Attention.Adam;
using Neuro.Attention.Adam.BF16;
#if !NO_GPU
using Neuro.Gpu;
using Neuro.Gpu.Adam;
#endif
using Neuro.Infrastructure.Datasets;
using System.Reflection;

var version = typeof(TransformerBus).Assembly
    .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "?.?.?";
Console.WriteLine($"NeuroFabric TrainApp v{version}  |  Apache 2.0 License  |  github.com/neuro-fabric");
Console.WriteLine();

// ── Usage ─────────────────────────────────────────────────────────────────────
//
//   neuro-train <output.neuro> <iterations>
//               [--seq-len 128] [--embed-dim 64] [--num-heads 4]
//               [--ff-dim 128]  [--num-layers 3] [--lr 0.003]
//               [--log-every 500] [--batch-size 1] [--dataset shakespeare|tinystories|tinystories-1pct|appointment|multiwoz]
//               [--no-optimize] [--gpu] [--resume]
//
//   output.neuro   Path to save (and optionally resume) the checkpoint
//   iterations     Total training steps to run
//   --batch-size   Samples per gradient update (default 1 = single-sample SGD)
//   --dataset      shakespeare (default), tinystories, or tinystories-1pct (smoke-test subset)
//   --resume       Load existing checkpoint and continue training
//   --log-every    Print progress every N steps (default 500)
//
// Press Ctrl+C at any time to stop and save the checkpoint.
// ─────────────────────────────────────────────────────────────────────────────

if (args.Length < 2)
{
    Console.WriteLine("Usage: neuro-train <output.neuro> <iterations> [options]");
    Console.WriteLine("  --seq-len    128   sequence length");
    Console.WriteLine("  --embed-dim  64    embedding dimension");
    Console.WriteLine("  --num-heads  4     attention heads");
    Console.WriteLine("  --ff-dim     128   feedforward hidden dim");
    Console.WriteLine("  --num-layers 3     transformer layers");
    Console.WriteLine("  --lr         0.003 learning rate");
    Console.WriteLine("  --log-every  500   print interval");
    Console.WriteLine("  --batch-size 1     samples per gradient update");
    Console.WriteLine("  --no-optimize      use reference TransformerBus (no parallelism)");
    Console.WriteLine("  --lazy-adam        skip Adam update for unvisited embedding rows (requires --adam-cpu or --adam-cpu-bf16w)");
    return 1;
}

string outputPath = args[0];
int    iterations = int.Parse(args[1]);
int    seqLen     = (int)GetArg(args, "--seq-len",    128);
int    embedDim   = (int)GetArg(args, "--embed-dim",  64);
int    numHeads   = (int)GetArg(args, "--num-heads",  4);
int    ffDim      = (int)GetArg(args, "--ff-dim",     128);
int    numLayers  = (int)GetArg(args, "--num-layers", 3);
float  lr         = GetArg(args, "--lr",              0.003f);
int    logEvery   = (int)GetArg(args, "--log-every",  500);
int    batchSize  = (int)GetArg(args, "--batch-size", 1);
bool   resume     = Array.Exists(args, a => a == "--resume");
bool   useGpu     = Array.Exists(args, a => a == "--gpu");
bool   useAdam         = Array.Exists(args, a => a == "--adam");
bool   useAdamCpu   = Array.Exists(args, a => a == "--adam-cpu");
bool   useAdamBF16  = Array.Exists(args, a => a == "--adam-cpu-bf16");
bool   useAdamBF16W    = Array.Exists(args, a => a == "--adam-cpu-bf16w");
bool   useLazyAdam     = Array.Exists(args, a => a == "--lazy-adam");
bool   useMoe          = Array.Exists(args, a => a == "--moe");
if (useLazyAdam && !useAdamCpu && !useAdamBF16W)
{
    Console.WriteLine("[ERROR] --lazy-adam requires --adam-cpu or --adam-cpu-bf16w");
    return 1;
}
if (useLazyAdam) Console.WriteLine("LazyAdam: true");
int    numExperts      = (int)GetArg(args, "--num-experts", 4);
int    topK            = (int)GetArg(args, "--top-k", 2);
ExpLutHelper.Configure(); // configure once — applies globally to all Exp() calls
int    lrPatience  = (int)GetArg(args, "--lr-patience", 0);
int    warmupSteps = (int)GetArg(args, "--warmup-steps", 0);
string lrSchedule  = GetStringArg(args, "--lr-schedule", "constant");
bool   useLinearDecay = lrSchedule.Equals("linear", StringComparison.OrdinalIgnoreCase);
if (useLinearDecay && lrPatience > 0) { Console.WriteLine("[WARN] --lr-schedule linear overrides --lr-patience"); lrPatience = 0; }
string dataset    = GetStringArg(args, "--dataset", "shakespeare");

// ── Select dataset ────────────────────────────────────────────────────────────
int vocabSize;
Func<int, Random, (int[] Input, int[] Target)> getBatch;
Func<int, Random, (int[] Input, int[] Target)> getEvalBatch;
Func<string, int[]> encodePrompt;
Func<int, string>   decodeToken;

TinyStoriesLoader?       tsLoader   = null;
TinyStoriesSubsetLoader? tsSubset   = null;
AppointmentCorpusLoader? apLoader = null;
MultiWOZLoader?          mwLoader = null;

if (dataset.Equals("tinystories", StringComparison.OrdinalIgnoreCase))
{
    Console.WriteLine("Loading TinyStories (downloads on first use)...");
    tsLoader     = new TinyStoriesLoader(msg => Console.WriteLine("  " + msg));
    vocabSize    = TinyStoriesLoader.VocabSize;
    getBatch     = (sl, r) => tsLoader.GetBatch(sl, r);
    getEvalBatch = (sl, r) => tsLoader.GetValBatch(sl, r);
    encodePrompt = s => System.Text.Encoding.UTF8.GetBytes(s).Select(b => (int)b).ToArray();
    decodeToken  = t => System.Text.Encoding.UTF8.GetString([(byte)(t & 0xFF)]);
    Console.WriteLine($"Dataset: TinyStories, vocab={vocabSize}, train={tsLoader.TrainLength:N0}, val={tsLoader.ValLength:N0}");
}
else if (dataset.Equals("tinystories-1pct", StringComparison.OrdinalIgnoreCase))
{
    Console.WriteLine("Loading TinyStories 1 % smoke-test subset...");
    tsSubset     = new TinyStoriesSubsetLoader(0.01, msg => Console.WriteLine("  " + msg));
    vocabSize    = TinyStoriesSubsetLoader.VocabSize;
    getBatch     = (sl, r) => tsSubset.GetBatch(sl, r);
    getEvalBatch = (sl, r) => tsSubset.GetValBatch(sl, r);
    encodePrompt = s => System.Text.Encoding.UTF8.GetBytes(s).Select(b => (int)b).ToArray();
    decodeToken  = t => System.Text.Encoding.UTF8.GetString([(byte)(t & 0xFF)]);
    Console.WriteLine($"Dataset: TinyStories-1pct, vocab={vocabSize}, train={tsSubset.TrainLength:N0}, val={tsSubset.ValLength:N0}");
}
else if (dataset.Equals("appointment", StringComparison.OrdinalIgnoreCase))
{
    Console.WriteLine("Loading appointment corpus (generated on first use)...");
    apLoader     = new AppointmentCorpusLoader(msg => Console.WriteLine("  " + msg));
    vocabSize    = apLoader.VocabSize;
    getBatch     = (sl, r) => apLoader.GetBatch(sl, r);
    getEvalBatch = getBatch;
    encodePrompt = s => apLoader.Encode(s);
    decodeToken  = t => " " + apLoader.Decode([t]);
    Console.WriteLine($"Dataset: Appointment, vocab={vocabSize}, tokens={apLoader.Length:N0}");
}
else if (dataset.Equals("multiwoz", StringComparison.OrdinalIgnoreCase))
{
    mwLoader     = new MultiWOZLoader(msg => Console.WriteLine("  " + msg));
    vocabSize    = mwLoader.VocabSize;
    getBatch     = (sl, r) => mwLoader.GetBatch(sl, r);
    getEvalBatch = getBatch;
    encodePrompt = s => mwLoader.Encode(s);
    decodeToken  = t => " " + mwLoader.Decode([t]);
    Console.WriteLine($"Dataset: MultiWOZ, vocab={vocabSize}, tokens={mwLoader.Length:N0}");
}
else
{
    var shk      = new ShakespeareLoader();
    vocabSize    = ShakespeareLoader.VocabSize;
    getBatch     = (sl, r) => shk.GetBatch(sl, r);
    getEvalBatch = (sl, r) => shk.GetValBatch(sl, r);
    encodePrompt = s => System.Text.Encoding.UTF8.GetBytes(s).Select(b => (int)b).ToArray();
    decodeToken  = t => System.Text.Encoding.UTF8.GetString([(byte)(t & 0xFF)]);
    Console.WriteLine($"Dataset: Shakespeare, vocab={vocabSize}, train={shk.TrainLength:N0}, val={shk.ValLength:N0}");
}

// ── Build or load model ───────────────────────────────────────────────────────
ITransformerBus bus;
if (useMoe)
{
#if !NO_GPU
    if (resume && File.Exists(outputPath))
    {
        bus = MoETransformerBus.Load(outputPath);
        var moeCfg = (MoETransformerBus)bus;
        seqLen = moeCfg.SeqLen;
        Console.WriteLine($"Resumed MoE (experts={moeCfg.NumExperts} topK={moeCfg.TopK}) from: {outputPath}  [seqLen={seqLen}]");
    }
    else
    {
        bus = new MoETransformerBus(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize,
                                    numExperts: numExperts, topK: topK, rng: new Random(42));
        Console.WriteLine($"New MoE model: experts={numExperts} topK={topK} seqLen={seqLen} embedDim={embedDim} heads={numHeads} ff={ffDim} layers={numLayers}");
    }
#else
    Console.WriteLine("[ERROR] --moe requires GPU build (NO_GPU is defined).");
    return 1;
#endif
}
else if (resume && File.Exists(outputPath))
{
    // Read seqLen from checkpoint so batches match the saved model's dimensions
    var cfg = TransformerBus.ReadConfig(outputPath);
    seqLen = cfg.SeqLen;
    bus =
#if !NO_GPU
        useAdam
        ? AdamTransformerBus.Load(outputPath)
        :
#endif
        useAdamCpu
                ? CpuAdamTransformerBus.Load(outputPath, useLazyAdam)
                : useAdamBF16
                    ? CpuAdamBF16TransformerBus.Load(outputPath)
                    : useAdamBF16W
                        ? CpuAdamBF16WeightsTransformerBus.Load(outputPath, useLazyAdam)
#if !NO_GPU
                        : useGpu
                            ? GpuTransformerBus.Load(outputPath)
                            : TransformerBus.Load(outputPath);
#else
                        : TransformerBus.Load(outputPath);
#endif
    string variant = useAdam ? "(GPU Adam FP32)" : useAdamCpu ? (useLazyAdam ? "(CPU Adam, LazyAdam embedding)" : "(CPU Adam)") : useAdamBF16 ? "(CPU Adam BF16)" : useAdamBF16W ? (useLazyAdam ? "(CPU Adam BF16 weights, LazyAdam embedding)" : "(CPU Adam BF16 weights)") : useGpu ? "(GPU)" : "(reference)";
    // Restore lr state from checkpoint if it was saved there
    if (bus.CurrentLr > 0f)
    {
        lr         = bus.CurrentLr;
        lrPatience = bus.LrPatience > 0 ? bus.LrPatience : lrPatience;
        if (!useLinearDecay && bus.LrSchedule == "linear")
        {
            useLinearDecay = true;
            lrSchedule     = "linear";
        }
        if (bus.WarmupSteps > 0) warmupSteps = bus.WarmupSteps;
        Console.WriteLine($"[LR] Restored from checkpoint: lr={lr:F6}, schedule={lrSchedule}, warmup={warmupSteps}");
    }
    var savedWith = string.IsNullOrEmpty(bus.AppVersion) ? "unknown" : bus.AppVersion;
    string expInfoResume = "  exp=LUT-256";
    Console.WriteLine($"Resumed {variant} from: {outputPath}  [seqLen={seqLen}  savedWith=v{savedWith}{expInfoResume}]");
}
else
{
    bus =
#if !NO_GPU
        useAdam
        ? new AdamTransformerBus(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, new Random(42))
        :
#endif
        useAdamCpu
                ? new CpuAdamTransformerBus(new TransformerBusConfig(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, new Random(42), useLazyAdam))
                : useAdamBF16
                    ? new CpuAdamBF16TransformerBus(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, new Random(42))
                    : useAdamBF16W
                        ? new CpuAdamBF16WeightsTransformerBus(new TransformerBusConfig(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, new Random(42), useLazyAdam))
#if !NO_GPU
                        : useGpu
                            ? new GpuTransformerBus(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, new Random(42))
                            : new TransformerBus(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, new Random(42));
#else
                        : new TransformerBus(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, new Random(42));
#endif
    string variant = useAdam ? "(GPU Adam FP32)" : useAdamCpu ? (useLazyAdam ? "(CPU Adam, LazyAdam embedding)" : "(CPU Adam)") : useAdamBF16 ? "(CPU Adam BF16)" : useAdamBF16W ? (useLazyAdam ? "(CPU Adam BF16 weights, LazyAdam embedding)" : "(CPU Adam BF16 weights)") : useGpu ? "(GPU SGD)" : "(reference)";
    string expInfo = "  exp=LUT-256";
    Console.WriteLine($"New model {variant}: seqLen={seqLen} embedDim={embedDim} heads={numHeads} ff={ffDim} layers={numLayers}{expInfo}");
}

var rng     = new Random(Environment.TickCount);

// Pre-sample 64 sequences from the held-out validation split (fixed seed for reproducibility).
// Averaging over 64 × seqLen tokens reduces eval variance from ±0.15 to ~±0.02.
const int evalBatches = 64;
var evalRng  = new Random(999);
var evalSeqs = new (int[] Tokens, int[] Targets)[evalBatches];
for (int i = 0; i < evalBatches; i++)
    evalSeqs[i] = getEvalBatch(seqLen, evalRng);

// ── Ctrl+C: cancel the loop, save before exit ─────────────────────────────────
bool stopping = false;
Console.CancelKeyPress += (_, e) =>
{
    e.Cancel = true;
    stopping  = true;
    Console.WriteLine("\n[Interrupted] Saving checkpoint...");
};

// ── Header ────────────────────────────────────────────────────────────────────
Console.WriteLine();
int samplesPerLog = logEvery;              // --log-every N means N samples, regardless of batch size
int stepsPerLog   = Math.Max(1, logEvery / batchSize);
Console.WriteLine($"Dataset: {dataset}  BatchSize: {batchSize}  (log every {samplesPerLog:N0} samples)");
Console.WriteLine("#DATA");
Console.WriteLine($"{"Samples",-10} {"BPC",-8} {"Train Loss",-14} {"Eval Loss",-14} {"Accuracy",-12} {"ms/sample",-10} {"LR",-10}");
Console.WriteLine(new string('-', 70));

float lastLoss = float.NaN;
float initialLr = lr;   // capture before any plateau decay
int globalStepOffset = bus.GlobalStep;
int lastStep = 0;
int totalSteps = Math.Max(1, iterations / batchSize); // iterations = total samples
// For linear decay: use the saved absoluteTotalSteps from the checkpoint when resuming,
// so the LR schedule continues from the same fixed denominator (not stretched on each resume).
// If extending beyond the original plan, take the max so LR never jumps up.
int absoluteTotalSteps = (resume && bus.TotalSteps > 0)
    ? Math.Max(bus.TotalSteps, globalStepOffset + totalSteps)
    : globalStepOffset + totalSteps;
float intervalLossSum = 0f;
int   intervalLossCount = 0;
// ── LR plateau decay state ────────────────────────────────────────────────────
float bestEvalLoss    = float.MaxValue;
int   patienceCount   = 0;
float lrFloor         = lr / 100f; // never halve below 1% of initial lr
var totalTimer = System.Diagnostics.Stopwatch.StartNew();
var intervalTimer = System.Diagnostics.Stopwatch.StartNew();

try
{
for (int step = 1; step <= totalSteps && !stopping; step++)
{
    int globalStep = globalStepOffset + step;
    lastStep = step;

    // ── Compute effective LR for this step ────────────────────────────────
    float effectiveLr;
    if (useLinearDecay)
    {
        if (warmupSteps > 0 && globalStep <= warmupSteps)
            effectiveLr = initialLr * ((float)globalStep / warmupSteps);
        else
        {
            int decaySteps = absoluteTotalSteps - warmupSteps;
            int stepInDecay = globalStep - warmupSteps;
            float progress  = decaySteps > 0 ? (float)stepInDecay / decaySteps : 1f;
            effectiveLr = initialLr * MathF.Max(1f - progress, 0.01f);
        }
        lr = effectiveLr; // keep lr in sync for logging and checkpoint save
    }
    else
    {
        effectiveLr = lr;
    }
    float stepLoss;
    if (batchSize == 1)
    {
        var (t, tgt) = getBatch(seqLen, rng);
        stepLoss = bus.TrainStep(t, tgt, effectiveLr);
    }
    else
    {
        var batchTokens  = new int[batchSize][];
        var batchTargets = new int[batchSize][];
        for (int b = 0; b < batchSize; b++)
        {
            var (t, tgt) = getBatch(seqLen, rng);
            batchTokens[b]  = t;
            batchTargets[b] = tgt;
        }
        stepLoss = bus.TrainBatch(batchTokens, batchTargets, effectiveLr);
    }
    lastLoss = stepLoss;
    intervalLossSum += stepLoss;
    intervalLossCount++;

    if (step % stepsPerLog == 0 || step == totalSteps)
    {
        int samplesThisInterval = stepsPerLog * batchSize; // actual samples processed this interval
        double msPerSample = intervalTimer.Elapsed.TotalMilliseconds / samplesThisInterval;
        intervalTimer.Restart();
        long totalSamples = (long)(globalStepOffset + step) * batchSize;
        float avgTrainLoss = intervalLossCount > 0 ? intervalLossSum / intervalLossCount : lastLoss;
        intervalLossSum = 0f; intervalLossCount = 0;
        float sumLoss = 0f, sumAcc = 0f;
        for (int e = 0; e < evalBatches; e++)
        {
            var (a, l) = bus.Evaluate(evalSeqs[e].Tokens, evalSeqs[e].Targets);
            sumAcc  += a;
            sumLoss += l;
        }
        float evalLoss = sumLoss / evalBatches;
        float acc      = sumAcc  / evalBatches;
        float bpc = evalLoss / MathF.Log(2f);
        Console.WriteLine($"{totalSamples,-10:N0} {bpc,-8:F4} {avgTrainLoss,-14:F4} {evalLoss,-14:F4} {acc,-12:P2} {msPerSample,-10:F2} {lr,-10:F6}");

        // ── Reduce on plateau ────────────────────────────────────────────────
        if (lrPatience > 0)
        {
            if (evalLoss < bestEvalLoss)
            {
                bestEvalLoss  = evalLoss;
                patienceCount = 0;
            }
            else
            {
                patienceCount++;
                if (patienceCount >= lrPatience)
                {
                    float newLr = MathF.Max(lr * 0.5f, lrFloor);
                    if (newLr < lr)
                    {
                        lr = newLr;
                        Console.WriteLine($"[LR] no improvement for {lrPatience} logs → lr halved to {lr:G4}");
                    }
                    patienceCount = 0;
                }
            }
        }
    }
}
}
catch (Exception ex)
{
    Console.WriteLine($"\n[Error] {ex.Message}");
    Console.WriteLine("[Error] Saving checkpoint before exit...");
}

// ── Save ──────────────────────────────────────────────────────────────────────
Console.WriteLine(new string('-', 62));
long totalSamplesFinal = (long)(globalStepOffset + lastStep) * batchSize;
double msPerSampleAvg = totalTimer.Elapsed.TotalMilliseconds / (lastStep * batchSize);
Console.WriteLine($"Total time: {totalTimer.Elapsed.TotalSeconds:F1}s  ({msPerSampleAvg:F2} ms/sample avg, {totalSamplesFinal:N0} samples)");
var dir = Path.GetDirectoryName(Path.GetFullPath(outputPath));
if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
bus.GlobalStep  = globalStepOffset + lastStep;
bus.InitialLr   = initialLr;
bus.CurrentLr   = lr;
bus.LrPatience  = lrPatience;
bus.LrSchedule  = lrSchedule;
bus.WarmupSteps = warmupSteps;
bus.TotalSteps  = absoluteTotalSteps;
bus.Save(outputPath);
Console.WriteLine($"Checkpoint saved: {outputPath}");

// ── Quality check ─────────────────────────────────────────────────────────────
bool isWordLevel = apLoader != null || mwLoader != null;
bool doQualityCheck = true;
if (doQualityCheck)
{
    string prompt = tsLoader   != null ? "Once upon a time"
                  : apLoader   != null ? "can i book an appointment"
                  : mwLoader   != null ? "I need a hotel"
                  : "To be or not to be";

    Console.WriteLine();
    Console.WriteLine("── Quality check ──");
    var qRng = new Random(42);
    int[] encoded = encodePrompt(prompt);
    var window = new System.Collections.Generic.List<int>(encoded);
    while (window.Count < seqLen) window.Insert(0, 0);
    if (window.Count > seqLen) window = window.Skip(window.Count - seqLen).ToList();

    var sb = new System.Text.StringBuilder();
    for (int gi = 0; gi < 80; gi++)
    {
        int next = bus.Sample(window.ToArray(), qRng, 0.8f);
        window.RemoveAt(0); window.Add(next);
        sb.Append(decodeToken(next));
    }
    string preview = sb.ToString().TrimStart();
    if (preview.Length > 120) preview = preview[..120].TrimEnd() + "...";
    Console.WriteLine($"  \"{preview}\"");
    Console.WriteLine();
}

return 0;

static float GetArg(string[] args, string name, float def)
{
    int i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length ? float.Parse(args[i + 1]) : def;
}

static string GetStringArg(string[] args, string name, string def)
{
    int i = Array.IndexOf(args, name);
    return i >= 0 && i + 1 < args.Length ? args[i + 1] : def;
}
