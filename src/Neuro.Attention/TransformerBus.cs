using System.Reflection;

namespace Neuro.Attention;

/// <summary>
/// Full transformer encoder/decoder bus — orchestrates the complete forward/backward pass.
/// Pipeline: Embedding → PositionalEncoding → N × AttentionLayer → Output projection (vocab logits)
/// Maps to the inter-chip SPI bus on the PCB: Chip1=Embedding, Chips2–9=Layers, Chip10=Output.
///
/// Weight tying: the output projection reuses the embedding table (transposed).
/// logits[t, v] = layerOut[t] · embedding[v]  — reduces vocab×embedDim params to zero extra cost.
/// </summary>
public class TransformerBus : ITransformerBus
{
    private readonly int _seqLen;
    private readonly int _embedDim;
    private readonly int _vocabSize;
    private readonly int _numHeads;
    private readonly int _ffDim;

    /// <summary>
    /// The config this instance was constructed with. Subclasses read behaviour flags
    /// (e.g. <see cref="TransformerBusConfig.LazyAdam"/>) from here without needing
    /// extra constructor parameters.
    /// </summary>
    protected TransformerBusConfig Config { get; }

    protected readonly EmbeddingLayer _embedding;
    protected readonly AttentionLayer[] _layers;
    private float[,]? _lastLayerOut;

    public AttentionSignal Signal { get; private set; } = AttentionSignal.Idle;

    // Exposed for test vector generation
    internal AttentionLayer[] Layers   => _layers;
    internal EmbeddingLayer  Embedding => _embedding;

    /// <summary>
    /// Total number of learnable parameters in this model.
    /// Formula per layer: 4×embedDim² (attention: Wq,Wk,Wv,Wo each embedDim×headDim × numHeads)
    ///                  + 2×embedDim×ffDim (FF: W1,W2)
    ///                  + 4×embedDim (LN1+LN2: gamma+beta each)
    /// Plus: vocabSize×embedDim (embedding, weight-tied with output projection)
    ///      + 2×embedDim (final LayerNorm gamma+beta)
    /// No bias terms anywhere (hasBias=false throughout).
    /// </summary>
    public int ParameterCount
    {
        get
        {
            int headDim   = _embedDim / _numHeads;
            int attn      = _numHeads * 4 * _embedDim * headDim; // = 4 * embedDim²
            int ff        = 2 * _embedDim * _ffDim;
            int ln        = 4 * _embedDim;                        // ln1 + ln2, gamma+beta each
            int perLayer  = attn + ff + ln;
            int embedding = _vocabSize * _embedDim;
            int finalLn   = 2 * _embedDim;
            return _layers.Length * perLayer + embedding + finalLn;
        }
    }

    /// <summary>
    /// Construct from a <see cref="TransformerBusConfig"/>. Preferred over the positional
    /// overload: add new behaviour flags to the config without touching constructors.
    /// </summary>
    public TransformerBus(TransformerBusConfig config)
    {
        Config     = config;
        _seqLen    = config.SeqLen;
        _embedDim  = config.EmbedDim;
        _vocabSize = config.VocabSize;
        _numHeads  = config.NumHeads;
        _ffDim     = config.FfDim;

        var rng = config.Rng ?? new Random(42);
        _embedding = CreateEmbedding(config.VocabSize, config.EmbedDim, rng);

        _layers = new AttentionLayer[config.NumLayers];
        for (int l = 0; l < config.NumLayers; l++)
            _layers[l] = CreateLayer(config.SeqLen, config.EmbedDim, config.NumHeads, config.FfDim, rng);
    }

    /// <summary>Positional overload — all existing call sites compile unchanged.</summary>
    public TransformerBus(int seqLen, int embedDim, int numHeads, int ffDim,
                          int numLayers, int vocabSize, Random? rng = null)
        : this(new TransformerBusConfig(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, rng)) { }

    /// <summary>Factory for the embedding layer. Override to substitute an Adam embedding.</summary>
    protected virtual EmbeddingLayer CreateEmbedding(int vocabSize, int embedDim, Random rng)
        => new EmbeddingLayer(vocabSize, embedDim, rng);

    /// <summary>Factory for attention layers. Override to substitute an optimised AttentionLayer.</summary>
    protected virtual AttentionLayer CreateLayer(int seqLen, int embedDim, int numHeads, int ffDim, Random rng)
        => new AttentionLayer(seqLen, embedDim, numHeads, ffDim, rng);

    /// <summary>
    /// Forward pass. tokens: int[seqLen]. Returns logits [seqLen, vocabSize].
    /// </summary>
    public virtual float[,] Forward(int[] tokens)
    {
        Signal = AttentionSignal.Forward;

        // Chip 1: Embedding + PE
        var x = _embedding.Forward(tokens);
        PositionalEncoding.AddInPlace(x);

        // Chips 2–9: transformer layers
        foreach (var layer in _layers)
            x = layer.Forward(x);

        _lastLayerOut = x;

        // Chip 10: output projection via tied embedding weights
        // logits[t, v] = x[t] · embedding[v]  (embedding is [vocabSize, embedDim], so multiply x·Eᵀ)
        Signal = AttentionSignal.Idle;
        return MatMulTransposeB(x, _embedding.Weights);
    }

    /// <summary>
    /// Train one step. tokens: input int[seqLen], targets: int[seqLen] (next-token targets).
    /// Returns cross-entropy loss.
    /// </summary>
    public virtual float TrainStep(int[] tokens, int[] targets, float learningRate)
    {
        int step = ++GlobalStep;   // BUG-006 fix: single authoritative step counter for Adam bias correction
        Signal = AttentionSignal.Encode;
        var logits = Forward(tokens);  // [seqLen, vocabSize]

        Signal = AttentionSignal.Backward;

        // Cross-entropy loss + softmax gradient
        float loss = 0f;
        var dLogits = new float[_seqLen, _vocabSize];

        for (int t = 0; t < _seqLen; t++)
        {
            // Numerically stable softmax
            float max = float.NegativeInfinity;
            for (int v = 0; v < _vocabSize; v++)
                if (logits[t, v] > max) max = logits[t, v];

            float sum = 0f;
            for (int v = 0; v < _vocabSize; v++)
                sum += ExpLutHelper.Exp(logits[t, v] - max);

            float logSum = MathF.Log(sum) + max;
            int tgt = targets[t];
            loss += logSum - logits[t, tgt];

            // dL/dLogit = softmax(logit) - 1{v==target}
            for (int v = 0; v < _vocabSize; v++)
                dLogits[t, v] = ExpLutHelper.Exp(logits[t, v] - max) / sum;
            dLogits[t, tgt] -= 1f;
        }
        loss /= _seqLen;

        // Normalise gradients
        for (int t = 0; t < _seqLen; t++)
            for (int v = 0; v < _vocabSize; v++)
                dLogits[t, v] /= _seqLen;

        // Single global gradient clip at the output — no per-layer clipping.
        // Per-layer clipping attenuates gradients through deep stacks and prevents
        // early layers (embedding, layer 0) from updating. One clip here matches
        // PyTorch clip_grad_norm_ semantics and is correct for FPGA/ASIC implementation.
        ClipGradNorm(dLogits, maxNorm: 1.0f);

        // Tied weight gradient: dE += lastLayerOutᵀ · dLogits  [vocabSize, embedDim]
        // (same weights used in embedding lookup AND output projection)
        var dWout = MatMulTransposeA(dLogits, _lastLayerOut!); // [vocabSize, embedDim]
        _embedding.AccumulateTiedGradient(dWout, learningRate);

        // dLastLayer = dLogits · Eᵀ  (through the tied output projection)
        var dX = MatMul(dLogits, _embedding.Weights);

        // Backprop through transformer layers (reverse) — no per-layer clipping
        for (int l = _layers.Length - 1; l >= 0; l--)
            dX = _layers[l].Backward(dX, learningRate, step);

        // Backprop through embedding (also applies tied output projection gradient)
        _embedding.Backward(dX);
        _embedding.UpdateWeights(learningRate);

        Signal = AttentionSignal.Idle;
        return loss;
    }

    /// <summary>
    /// Mini-batch training step. Runs one TrainStep per sample with lr scaled by 1/batchSize,
    /// so the total weight update is the average gradient across the batch.
    ///
    /// Note: updates are applied sequentially (stateful activations prevent true parallelism
    /// without a stateless layer refactor). The effective result is gradient accumulation —
    /// equivalent to true mini-batch SGD for small batch sizes and smooth loss surfaces.
    /// </summary>
    /// <returns>Mean cross-entropy loss across the batch.</returns>
    public virtual float TrainBatch(int[][] tokensBatch, int[][] targetsBatch, float lr)
    {
        if (tokensBatch.Length == 0)
            throw new ArgumentException("Batch must contain at least one sample.", nameof(tokensBatch));
        if (tokensBatch.Length != targetsBatch.Length)
            throw new ArgumentException("tokensBatch and targetsBatch must have the same length.");

        float scaledLr  = lr / tokensBatch.Length;
        float totalLoss = 0f;

        for (int i = 0; i < tokensBatch.Length; i++)
            totalLoss += TrainStep(tokensBatch[i], targetsBatch[i], scaledLr);

        return totalLoss / tokensBatch.Length;
    }

    /// <summary>Greedy next-token prediction for position pos.</summary>
    public int Predict(int[] tokens, int pos = -1)
    {
        if (pos < 0) pos = tokens.Length - 1;
        var logits = Forward(tokens);
        int best = 0;
        for (int v = 1; v < _vocabSize; v++)
            if (logits[pos, v] > logits[pos, best]) best = v;
        return best;
    }

    /// <summary>
    /// Temperature-sampled next-token prediction for position <paramref name="pos"/>.
    /// temperature=1.0 → raw distribution; &lt;1 → sharper (more confident); &gt;1 → flatter (more random).
    /// temperature=0 falls back to greedy argmax.
    /// </summary>
    public int Sample(int[] tokens, Random rng, float temperature = 1.0f, int pos = -1)
    {
        if (pos < 0) pos = tokens.Length - 1;
        var logits = Forward(tokens);

        if (temperature <= 0f) // greedy
        {
            int best = 0;
            for (int v = 1; v < _vocabSize; v++)
                if (logits[pos, v] > logits[pos, best]) best = v;
            return best;
        }

        // Softmax with temperature
        float max = float.NegativeInfinity;
        for (int v = 0; v < _vocabSize; v++)
            if (logits[pos, v] > max) max = logits[pos, v];

        var probs = new float[_vocabSize];
        float sum = 0f;
        for (int v = 0; v < _vocabSize; v++)
        {
            probs[v] = ExpLutHelper.Exp((logits[pos, v] - max) / temperature);
            sum += probs[v];
        }
        for (int v = 0; v < _vocabSize; v++) probs[v] /= sum;

        // Cumulative sampling
        double roll = rng.NextDouble();
        double cumulative = 0;
        for (int v = 0; v < _vocabSize; v++)
        {
            cumulative += probs[v];
            if (roll < cumulative) return v;
        }
        return _vocabSize - 1;
    }

    /// <summary>Context window length this model was trained with.</summary>
    public int SeqLen => _seqLen;

    /// <summary>Total training steps completed across all runs (persisted in checkpoint).</summary>
    public int    GlobalStep  { get; set; }
    public float  InitialLr   { get; set; }
    public float  CurrentLr   { get; set; }
    public int    LrPatience  { get; set; }
    public string LrSchedule  { get; set; } = "constant";
    public int    WarmupSteps { get; set; }
    public int    TotalSteps  { get; set; }
    public string AppVersion  { get; set; } = "";

    /// <summary>Vocabulary size (256 for byte-level models).</summary>
    public int VocabSize => _vocabSize;

    /// <summary>
    /// Evaluate top-1 next-token accuracy and mean cross-entropy loss on a batch
    /// without updating weights (pure inference).
    /// Returns (accuracy, loss) where accuracy ∈ [0,1].
    /// </summary>
    public (float Accuracy, float Loss) Evaluate(int[] tokens, int[] targets)
    {
        var logits = Forward(tokens); // [seqLen, vocabSize] — no gradient tracking

        int correct = 0;
        float loss  = 0f;

        for (int t = 0; t < _seqLen; t++)
        {
            // Numerically stable softmax for loss
            float max = float.NegativeInfinity;
            for (int v = 0; v < _vocabSize; v++)
                if (logits[t, v] > max) max = logits[t, v];

            float sum = 0f;
            for (int v = 0; v < _vocabSize; v++)
                sum += ExpLutHelper.Exp(logits[t, v] - max);

            loss += MathF.Log(sum) + max - logits[t, targets[t]];

            // Top-1 accuracy
            int predicted = 0;
            for (int v = 1; v < _vocabSize; v++)
                if (logits[t, v] > logits[t, predicted]) predicted = v;
            if (predicted == targets[t]) correct++;
        }

        return ((float)correct / _seqLen, loss / _seqLen);
    }

    // ── Matrix helpers ────────────────────────────────────────────────────────

    protected virtual float[,] MatMul(float[,] a, float[,] b)
    {
        int m = a.GetLength(0), k = a.GetLength(1), n = b.GetLength(1);
        var c = new float[m, n];
        for (int i = 0; i < m; i++)
            for (int l = 0; l < k; l++)
            {
                float av = a[i, l];
                for (int j = 0; j < n; j++)
                    c[i, j] += av * b[l, j];
            }
        return c;
    }

    protected virtual float[,] MatMulTransposeA(float[,] a, float[,] b)
    {
        int k = a.GetLength(0), m = a.GetLength(1), n = b.GetLength(1);
        var c = new float[m, n];
        for (int i = 0; i < k; i++)
            for (int l = 0; l < m; l++)
            {
                float av = a[i, l];
                for (int j = 0; j < n; j++)
                    c[l, j] += av * b[i, j];
            }
        return c;
    }

    protected virtual float[,] MatMulTransposeB(float[,] a, float[,] b)
    {
        int m = a.GetLength(0), k = a.GetLength(1), n = b.GetLength(0);
        var c = new float[m, n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                float sum = 0f;
                for (int l = 0; l < k; l++)
                    sum += a[i, l] * b[j, l];
                c[i, j] = sum;
            }
        return c;
    }

    private static void AddInPlace(float[,] w, float[,] grad, float scale)
    {
        int r = w.GetLength(0), c = w.GetLength(1);
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                w[i, j] += scale * grad[i, j];
    }

    private static void ClipGradNorm(float[,] g, float maxNorm)
    {
        int r = g.GetLength(0), c = g.GetLength(1);
        float normSq = 0f;
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                normSq += g[i, j] * g[i, j];
        // Use ExpLutHelper.RecipSqrt (= 1/√normSq) to match the deterministic hardware-style sqrt.
        // Guard on normSq > maxNorm² avoids calling sqrt for the comparison.
        if (normSq > maxNorm * maxNorm)
        {
            float scale = maxNorm * ExpLutHelper.RecipSqrt(normSq);
            for (int i = 0; i < r; i++)
                for (int j = 0; j < c; j++)
                    g[i, j] *= scale;
        }
    }

    // ── Save / Load ───────────────────────────────────────────────────────────

    /// <summary>
    /// Save all model weights to a named-tensor .neuro checkpoint.
    /// The file is forward-compatible: new tensors added in future versions
    /// are ignored by older loaders; missing tensors use fresh init on Load.
    /// </summary>
    public virtual void Save(string path)
    {
        Signal = AttentionSignal.WeightRead;
        var tensors = new List<(string, int[], float[])>();

        tensors.Add(("embedding.weights",
            [_vocabSize, _embedDim],
            NeuroFile.Flatten(_embedding.Weights)));
        _embedding.CollectMoments(tensors, "embedding");

        for (int l = 0; l < _layers.Length; l++)
            _layers[l].CollectWeights(tensors, $"layers.{l}");

        var appVersion = typeof(TransformerBus).Assembly
            .GetCustomAttribute<AssemblyInformationalVersionAttribute>()
            ?.InformationalVersion ?? "";

        var config = new ModelConfig(
            _seqLen, _embedDim, _numHeads, _ffDim, _layers.Length, _vocabSize, GlobalStep,
            InitialLr, CurrentLr, LrPatience, LrSchedule, WarmupSteps, TotalSteps,
            AppVersion: appVersion);

        NeuroFile.Write(path, config, tensors);
        Signal = AttentionSignal.Idle;
    }

    /// <summary>
    /// Load a checkpoint saved by <see cref="Save"/>.
    /// The model is reconstructed from the config embedded in the file;
    /// tensors are matched by name so files survive schema evolution.
    /// </summary>
    public static TransformerBus Load(string path)
    {
        var (manifest, tensors) = NeuroFile.Read(path);
        var c = manifest.Config;
        var bus = new TransformerBus(c.SeqLen, c.EmbedDim, c.NumHeads, c.FfDim,
                                     c.NumLayers, c.VocabSize, new Random(0));
        bus.LoadWeightsFrom(tensors);
        bus.GlobalStep  = c.GlobalStep;
        bus.InitialLr   = c.InitialLr;
        bus.CurrentLr   = c.CurrentLr;
        bus.LrPatience  = c.LrPatience;
        bus.LrSchedule  = c.LrSchedule;
        bus.WarmupSteps = c.WarmupSteps;
        bus.TotalSteps  = c.TotalSteps;
        bus.AppVersion  = c.AppVersion;
        return bus;
    }

    /// <summary>
    /// Read model config from a checkpoint without loading weights.
    /// Used by subclass Load() to construct with correct dimensions before loading weights.
    /// </summary>
    public static ModelConfig ReadConfig(string path)
    {
        var (manifest, _) = NeuroFile.Read(path);
        return manifest.Config;
    }

    /// <summary>
    /// Apply weights from a pre-read tensor dictionary into this instance.
    /// Called by Load() and subclass Load() overrides.
    /// </summary>
    protected void LoadWeightsFrom(Dictionary<string, float[]> tensors)
    {
        Signal = AttentionSignal.WeightWrite;
        NeuroFile.TryLoad2D(tensors, "embedding.weights", _embedding.Weights);
        _embedding.LoadMoments(tensors, "embedding");
        for (int l = 0; l < _layers.Length; l++)
            _layers[l].LoadWeights(tensors, $"layers.{l}");
        Signal = AttentionSignal.Idle;
    }
}
