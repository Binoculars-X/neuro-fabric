using System.Text.Json;
using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Neuro.Gpu.Adam;

/// <summary>
/// Mixture-of-Experts transformer bus.
///
/// Architecture (mirrors FPGA multi-chip topology):
///   - N fully isolated AdamTransformerBus expert chips, each with their own weights + Adam state
///   - Coordinator chip holds: token embedding, router (Linear → softmax), unembedding (Linear)
///   - Per training step, each expert runs forward independently (BeginForwardTrain)
///   - Coordinator aggregates top-K expert outputs via gated weighted sum
///   - loss.backward() on coordinator graph; dloss/d(expert_output) sent to each active expert
///   - Each active expert runs its own backward + Adam step independently (BackwardAndStep)
///
/// The ONLY data crossing chip boundaries:
///   Forward : token embeddings (input) → expert hidden states [seqLen, embedDim] (output)
///   Backward: dloss/d(expert_output) [seqLen, embedDim] (from coordinator to each expert)
///
/// ⚠️ DESIGN CONSTRAINT: experts are NEVER merged into a single TorchSharp model.
/// </summary>
public sealed class MoETransformerBus : Neuro.Attention.ITransformerBus
{
    private readonly AdamTransformerBus[]  _experts;
    private readonly TorchRouterModule     _router;
    private readonly Embedding             _coordEmbed;     // coordinator token embedding for routing
    private readonly Linear                _unembedding;    // coordinator final projection [embedDim→vocabSize]
    private readonly torch.optim.Optimizer _coordOptimizer;

    private readonly int _seqLen, _embedDim, _vocabSize, _numExperts, _topK;

    public int NumExperts => _numExperts;
    public int TopK       => _topK;
    public int SeqLen    => _seqLen;
    public int VocabSize => _vocabSize;

    public int    GlobalStep  { get; set; }
    public float  InitialLr   { get; set; }
    public float  CurrentLr   { get; set; }
    public int    LrPatience  { get; set; }
    public string LrSchedule  { get; set; } = "constant";
    public int    WarmupSteps { get; set; }
    public int    TotalSteps  { get; set; }
    public string AppVersion  { get; set; } = "";

    // ── Constructor ───────────────────────────────────────────────────────────

    /// <param name="seqLen">Sequence length (shared by all experts)</param>
    /// <param name="embedDim">Embedding dimension (shared by all experts)</param>
    /// <param name="numHeads">Attention heads per expert</param>
    /// <param name="ffDim">Feed-forward dimension per expert</param>
    /// <param name="numLayers">Transformer layers per expert</param>
    /// <param name="vocabSize">Vocabulary size</param>
    /// <param name="numExperts">Number of expert chips (default 4)</param>
    /// <param name="topK">Active experts per token per step (default 2)</param>
    /// <param name="rng">Optional RNG seed for weight initialisation</param>
    public MoETransformerBus(
        int seqLen, int embedDim, int numHeads, int ffDim,
        int numLayers, int vocabSize,
        int numExperts = 4, int topK = 2,
        Random? rng = null)
    {
        if (topK < 1 || topK > numExperts)
            throw new ArgumentOutOfRangeException(nameof(topK), "topK must be in [1, numExperts]");

        _seqLen = seqLen; _embedDim = embedDim; _vocabSize = vocabSize;
        _numExperts = numExperts; _topK = topK;

        // Each expert is a fully independent bus
        _experts = new AdamTransformerBus[numExperts];
        for (int e = 0; e < numExperts; e++)
            _experts[e] = new AdamTransformerBus(seqLen, embedDim, numHeads, ffDim,
                                                  numLayers, vocabSize, rng);

        // Coordinator modules (live on coordinator chip)
        _router      = new TorchRouterModule(embedDim, numExperts);
        _coordEmbed  = Embedding(vocabSize, embedDim).to(CUDA);
        _unembedding = Linear(embedDim, vocabSize, hasBias: false).to(CUDA);

        _coordOptimizer = optim.Adam(
            _router.parameters()
                   .Concat(_coordEmbed.parameters())
                   .Concat(_unembedding.parameters()),
            lr: 0.001);
    }

    // ── Training ──────────────────────────────────────────────────────────────

    /// <summary>
    /// One MoE training step.
    ///
    /// Communication model (FPGA-accurate):
    ///   Fwd : coordinator broadcasts token embeddings → each expert returns hidden [seqLen, embedDim]
    ///   Bwd : coordinator sends dloss/d(hidden_e) [seqLen, embedDim] → each active expert
    /// </summary>
    public float TrainStep(int[] tokens, int[] targets, float lr)
    {
        _coordOptimizer.ParamGroups.First().LearningRate = lr;

        using var scope = torch.NewDisposeScope();

        // ── 1. Expert forward passes (isolated, parallel in real FPGA) ─────────
        // Returns detached leaf [seqLen, embedDim] with requires_grad=true per expert.
        // Coordinator aggregates these; autograd tracks grad w.r.t. each leaf.
        var leaves = new Tensor[_numExperts];
        for (int e = 0; e < _numExperts; e++)
            leaves[e] = _experts[e].BeginForwardTrain(tokens, lr);

        // ── 2. Coordinator: route tokens ──────────────────────────────────────
        var tokenTensor = torch.tensor(tokens.Select(x => (long)x).ToArray(),
                                        dtype: ScalarType.Int64, device: CUDA);
        var embedIn = _coordEmbed.forward(tokenTensor);              // [seqLen, embedDim]
        var gates   = _router.forward(embedIn);                      // [seqLen, numExperts]

        // Top-K selection; re-normalise selected gates so they sum to 1 per token
        var (topVals, topIdx) = gates.topk(_topK, dim: -1);          // [seqLen, topK]
        var topGates = functional.softmax(topVals, dim: -1);          // [seqLen, topK]

        // ── 3. Aggregate top-K expert outputs ─────────────────────────────────
        // h[t] = sum_{k=0}^{topK-1}( topGates[t,k] * leaves[topIdx[t,k]][t] )
        // This builds a compute graph: dloss flows back to gates (→ router) and to each leaf[e]
        var h = torch.zeros(new long[] { _seqLen, _embedDim },
                             dtype: ScalarType.Float32, device: CUDA);
        for (int k = 0; k < _topK; k++)
        {
            var gateSlice = topGates[.., k].unsqueeze(1);            // [seqLen, 1]
            for (int e = 0; e < _numExperts; e++)
            {
                // Binary mask: which positions selected expert e as their k-th choice
                var mask = topIdx[.., k].eq(e).to(ScalarType.Float32).unsqueeze(1); // [seqLen,1]
                h = h + gateSlice * mask * leaves[e];
            }
        }

        // ── 4. Unembedding → cross-entropy loss ───────────────────────────────
        var logits  = _unembedding.forward(h);                       // [seqLen, vocabSize]
        var tgtTens = torch.tensor(targets.Select(x => (long)x).ToArray(),
                                    dtype: ScalarType.Int64, device: CUDA);
        var loss = functional.cross_entropy(logits, tgtTens);

        // ── 5. Coordinator backward + optimizer step ──────────────────────────
        _coordOptimizer.zero_grad();
        loss.backward();           // computes grad for router, unembedding, and leaves[e].grad
        _coordOptimizer.step();

        float lossVal = loss.item<float>();

        // ── 6. Send gradients to each expert (FPGA: coordinator → chip broadcast) ─
        for (int e = 0; e < _numExperts; e++)
        {
            var grad = leaves[e].grad;
            if (grad is not null)
                _experts[e].BackwardAndStep(grad);   // expert runs backward + Adam step
            else
                _experts[e].CancelTrain();            // not active this step — clean up only
        }

        return lossVal;
    }

    /// <summary>
    /// Batch training with correct gradient accumulation (fixes BUG-007).
    /// Coordinator: one zero_grad + B scaled backwards + one optimizer.step().
    /// Each expert: one zero_grad + B backward-accum passes + one optimizer.step().
    /// Only one Adam moment update per expert per batch.
    /// </summary>
    public float TrainBatch(int[][] tokensBatch, int[][] targetsBatch, float lr)
    {
        if (tokensBatch.Length == 0) return 0f;
        int B = tokensBatch.Length;

        _coordOptimizer.ParamGroups.First().LearningRate = lr;
        _coordOptimizer.zero_grad();
        for (int e = 0; e < _numExperts; e++) _experts[e].ZeroGrad();

        float totalLoss = 0f;

        for (int b = 0; b < B; b++)
        {
            using var scope = torch.NewDisposeScope();

            // Expert forwards — no zero_grad, gradients accumulate
            var leaves = new Tensor[_numExperts];
            for (int e = 0; e < _numExperts; e++)
                leaves[e] = _experts[e].BeginForwardTrainAccum(tokensBatch[b], lr);

            // Coordinator forward
            var tokenTensor = torch.tensor(tokensBatch[b].Select(x => (long)x).ToArray(),
                                            dtype: ScalarType.Int64, device: CUDA);
            var embedIn  = _coordEmbed.forward(tokenTensor);
            var gates    = _router.forward(embedIn);
            var (topVals, topIdx) = gates.topk(_topK, dim: -1);
            var topGates = functional.softmax(topVals, dim: -1);

            var h = torch.zeros(new long[] { _seqLen, _embedDim },
                                 dtype: ScalarType.Float32, device: CUDA);
            for (int k = 0; k < _topK; k++)
            {
                var gateSlice = topGates[.., k].unsqueeze(1);
                for (int e = 0; e < _numExperts; e++)
                {
                    var mask = topIdx[.., k].eq(e).to(ScalarType.Float32).unsqueeze(1);
                    h = h + gateSlice * mask * leaves[e];
                }
            }

            var logits  = _unembedding.forward(h);
            var tgtTens = torch.tensor(targetsBatch[b].Select(x => (long)x).ToArray(),
                                        dtype: ScalarType.Int64, device: CUDA);
            // Scale loss by 1/B — accumulated gradients equal the mean gradient
            var loss = functional.cross_entropy(logits, tgtTens) / B;
            totalLoss += loss.item<float>();

            // Coordinator backward (accumulates into coord param .grad buffers)
            loss.backward();

            // Send leaf grads to each expert — accumulate into expert param .grad buffers, no step yet
            for (int e = 0; e < _numExperts; e++)
            {
                var g = leaves[e].grad;
                if (g is not null)
                    _experts[e].BackwardAccum(g);  // grad flows into expert weights, no optimizer.step
                else
                    _experts[e].CancelTrain();
            }
        }

        // One Adam step each — correct moment update over the full batch
        _coordOptimizer.step();
        for (int e = 0; e < _numExperts; e++) _experts[e].StepOptimizer();

        return totalLoss;
    }

    // ── Inference ─────────────────────────────────────────────────────────────

    /// <summary>Returns logits [seqLen, vocabSize] via MoE forward pass (no grad).</summary>
    public float[,] Forward(int[] tokens)
    {
        using var scope = torch.NewDisposeScope();
        using var _ng   = torch.no_grad();

        var tokenTensor = torch.tensor(tokens.Select(x => (long)x).ToArray(),
                                        dtype: ScalarType.Int64, device: CUDA);
        var embedIn = _coordEmbed.forward(tokenTensor);
        var gates   = _router.forward(embedIn);
        var (topVals, topIdx) = gates.topk(_topK, dim: -1);
        var topGates = functional.softmax(topVals, dim: -1);

        var h = torch.zeros(new long[] { _seqLen, _embedDim },
                             dtype: ScalarType.Float32, device: CUDA);
        for (int k = 0; k < _topK; k++)
        {
            var gateSlice = topGates[.., k].unsqueeze(1);
            for (int e = 0; e < _numExperts; e++)
            {
                var mask   = topIdx[.., k].eq(e).to(ScalarType.Float32).unsqueeze(1);
                var hidden = _experts[e].ForwardHiddenGpu(tokens);   // [seqLen, embedDim]
                h = h + gateSlice * mask * hidden;
            }
        }

        var logits = _unembedding.forward(h);   // [seqLen, vocabSize]
        var flat   = logits.cpu().data<float>().ToArray();
        var result = new float[_seqLen, _vocabSize];
        for (int t = 0; t < _seqLen; t++)
            for (int v = 0; v < _vocabSize; v++)
                result[t, v] = flat[t * _vocabSize + v];
        return result;
    }

    // ── Evaluate / Sample ─────────────────────────────────────────────────────

    /// <summary>Returns (accuracy, cross-entropy loss) on a single sequence.</summary>
    public (float Accuracy, float Loss) Evaluate(int[] tokens, int[] targets)
    {
        var logits = Forward(tokens);   // [seqLen, vocabSize]
        float totalLoss = 0f;
        int   correct   = 0;
        for (int t = 0; t < _seqLen; t++)
        {
            float max = float.NegativeInfinity;
            for (int v = 0; v < _vocabSize; v++)
                if (logits[t, v] > max) max = logits[t, v];
            float sum = 0f;
            for (int v = 0; v < _vocabSize; v++)
                sum += MathF.Exp(logits[t, v] - max);
            totalLoss -= MathF.Log(MathF.Exp(logits[t, targets[t]] - max) / sum + 1e-10f);
            int   pred    = 0;
            float bestVal = float.NegativeInfinity;
            for (int v = 0; v < _vocabSize; v++)
                if (logits[t, v] > bestVal) { bestVal = logits[t, v]; pred = v; }
            if (pred == targets[t]) correct++;
        }
        return ((float)correct / _seqLen, totalLoss / _seqLen);
    }

    /// <summary>Samples the next token from the last context position.</summary>
    public int Sample(int[] context, Random rng, float temperature = 1.0f, int pos = -1)
    {
        var logits = Forward(context);
        int lastPos = pos < 0 ? _seqLen - 1 : pos;
        if (temperature == 0f)
        {
            int best = 0;
            for (int v = 1; v < _vocabSize; v++)
                if (logits[lastPos, v] > logits[lastPos, best]) best = v;
            return best;
        }
        float max = float.NegativeInfinity;
        for (int v = 0; v < _vocabSize; v++)
            if (logits[lastPos, v] > max) max = logits[lastPos, v];
        var probs = new float[_vocabSize];
        float sum = 0f;
        for (int v = 0; v < _vocabSize; v++) { probs[v] = MathF.Exp((logits[lastPos, v] - max) / temperature); sum += probs[v]; }
        float r = (float)rng.NextDouble() * sum;
        for (int v = 0; v < _vocabSize; v++) { r -= probs[v]; if (r <= 0f) return v; }
        return _vocabSize - 1;
    }

    // ── Checkpoint ────────────────────────────────────────────────────────────

    private record MoEConfig(int NumExperts, int TopK, int SeqLen, int EmbedDim,
                              int NumHeads, int FfDim, int NumLayers, int VocabSize, int GlobalStep);

    /// <summary>
    /// Saves to a folder: expert_N.neuro files + coordinator weights binary.
    /// Folder: {path}_moe/  (created if absent).
    /// </summary>
    public void Save(string path)
    {
        string dir = path.EndsWith(".neuro", StringComparison.OrdinalIgnoreCase)
                     ? path[..^6] + "_moe"
                     : path + "_moe";
        Directory.CreateDirectory(dir);

        // Config
        var cfg = new MoEConfig(_numExperts, _topK, _seqLen, _embedDim,
                                 0, 0, 0, _vocabSize, GlobalStep);
        File.WriteAllText(Path.Combine(dir, "moe_config.json"),
                          JsonSerializer.Serialize(cfg, new JsonSerializerOptions { WriteIndented = true }));

        // Expert checkpoints
        for (int e = 0; e < _numExperts; e++)
            _experts[e].Save(Path.Combine(dir, $"expert_{e}.neuro"));

        // Coordinator weights (embed + router proj + unembedding)
        SaveTensor(_coordEmbed.weight!,  Path.Combine(dir, "coord_embed.bin"));
        SaveTensor(_router.GetParameters().First(), Path.Combine(dir, "coord_router.bin"));
        SaveTensor(_unembedding.weight!, Path.Combine(dir, "coord_unembed.bin"));
    }

    /// <summary>Loads a MoE checkpoint saved by Save().</summary>
    public static MoETransformerBus Load(string path)
    {
        string dir = path.EndsWith(".neuro", StringComparison.OrdinalIgnoreCase)
                     ? path[..^6] + "_moe"
                     : path + "_moe";
        if (!Directory.Exists(dir))
            throw new DirectoryNotFoundException($"MoE checkpoint folder not found: {dir}");

        var cfg = JsonSerializer.Deserialize<MoEConfig>(
                      File.ReadAllText(Path.Combine(dir, "moe_config.json")))!;

        // Load each expert via its own Load (preserves weights + Adam state)
        var tempExperts = new AdamTransformerBus[cfg.NumExperts];
        for (int e = 0; e < cfg.NumExperts; e++)
            tempExperts[e] = AdamTransformerBus.Load(Path.Combine(dir, $"expert_{e}.neuro"));

        var expert0Config = Neuro.Attention.NeuroFile.Read(Path.Combine(dir, "expert_0.neuro")).Manifest.Config;
        var moe = new MoETransformerBus(
            expert0Config.SeqLen, expert0Config.EmbedDim, expert0Config.NumHeads,
            expert0Config.FfDim,  expert0Config.NumLayers, cfg.VocabSize,
            numExperts: cfg.NumExperts, topK: cfg.TopK, rng: new Random(0));

        for (int e = 0; e < cfg.NumExperts; e++)
            moe._experts[e] = tempExperts[e];

        LoadTensor(moe._coordEmbed.weight!,  Path.Combine(dir, "coord_embed.bin"));
        LoadTensor(moe._router.GetParameters().First(), Path.Combine(dir, "coord_router.bin"));
        LoadTensor(moe._unembedding.weight!, Path.Combine(dir, "coord_unembed.bin"));

        moe.GlobalStep = cfg.GlobalStep;
        return moe;
    }

    private static void SaveTensor(Tensor t, string path)
    {
        var data = t.cpu().contiguous().data<float>().ToArray();
        using var fs = File.OpenWrite(path);
        using var bw = new BinaryWriter(fs);
        bw.Write(data.Length);
        foreach (var f in data) bw.Write(f);
    }

    private static void LoadTensor(Tensor param, string path)
    {
        using var fs = File.OpenRead(path);
        using var br = new BinaryReader(fs);
        int len  = br.ReadInt32();
        var data = new float[len];
        for (int i = 0; i < len; i++) data[i] = br.ReadSingle();
        using var _ = torch.no_grad();
        using var src = torch.tensor(data, param.shape, dtype: ScalarType.Float32).to(CUDA);
        param.copy_(src);
    }

    // ── Expert utilisation (for load-balance logging) ─────────────────────────
    /// Used to check for routing collapse (one expert dominating).
    /// </summary>
    public float[] MeasureExpertUtilisation(int[][] tokenBatch)
    {
        var counts = new float[_numExperts];
        int total  = 0;

        using var _ng = torch.no_grad();
        foreach (var tokens in tokenBatch)
        {
            using var scope = torch.NewDisposeScope();
            var tokenTensor = torch.tensor(tokens.Select(x => (long)x).ToArray(),
                                            dtype: ScalarType.Int64, device: CUDA);
            var embedIn = _coordEmbed.forward(tokenTensor);
            var gates   = _router.forward(embedIn);
            var (_, topIdx) = gates.topk(_topK, dim: -1);   // [seqLen, topK]

            var flatIdx = topIdx.cpu().data<long>().ToArray();
            foreach (var idx in flatIdx) counts[idx]++;
            total += flatIdx.Length;
        }

        if (total > 0)
            for (int e = 0; e < _numExperts; e++)
                counts[e] /= total;

        return counts;
    }
}
