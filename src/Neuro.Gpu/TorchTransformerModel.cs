// Correct TorchSharp patterns from official MNIST / TextClassification examples:
//   - Declare sub-module fields as Modules.Linear / Modules.LayerNorm etc.
//   - End constructor with RegisterComponents() then this.to(device)
//   - No manual register_module / register_parameter calls
//   - Optimizer stored as torch.optim.Optimizer; lr via ParamGroups.First().LearningRate

using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Neuro.Gpu;

// ── Attention head ────────────────────────────────────────────────────────────

/// <summary>
/// One causal attention head.  All projections are nn.Linear (hasBias=false) so
/// RegisterComponents() finds them automatically — no manual register_parameter.
///
/// Linear(in, out) stores weight as [out, in]; forward(x) = x @ weight.T.
/// That matches the base class mm(x, W) where W is [in, out] — same result.
/// </summary>
internal sealed class TorchAttentionHead : Module<Tensor, Tensor>
{
    private readonly Linear _wq, _wk, _wv, _wo;
    private readonly float  _scale;

    // Exposed for CollectWeights / SyncFrom
    internal Linear Wq => _wq;
    internal Linear Wk => _wk;
    internal Linear Wv => _wv;
    internal Linear Wo => _wo;

    internal TorchAttentionHead(int embedDim, int headDim) : base("head")
    {
        _scale = 1f / MathF.Sqrt(headDim);
        _wq = Linear(embedDim, headDim, hasBias: false);
        _wk = Linear(embedDim, headDim, hasBias: false);
        _wv = Linear(embedDim, headDim, hasBias: false);
        _wo = Linear(headDim, embedDim, hasBias: false);
        RegisterComponents();   // scans all Module<> fields; no manual register needed
    }

    public override Tensor forward(Tensor x) => throw new NotSupportedException("Use Forward(x, mask)");

    internal Tensor Forward(Tensor x, Tensor mask)
    {
        // x: [seqLen, embedDim]
        var q      = _wq.forward(x);                       // [T, headDim]
        var k      = _wk.forward(x);
        var v      = _wv.forward(x);
        var scores = mm(q, k.t()) * _scale + mask;         // [T, T]
        var attn   = functional.softmax(scores, dim: -1);
        var av     = mm(attn, v);                          // [T, headDim]
        return _wo.forward(av);                            // [T, embedDim]
    }
}

// ── Transformer layer ─────────────────────────────────────────────────────────

internal sealed class TorchLayer : Module<Tensor, Tensor>
{
    private readonly int _numHeads;

    private readonly LayerNorm _ln1, _ln2;
    private readonly Linear    _ff1, _ff2;

    // Array registered via ModuleList so RegisterComponents picks it up
    private readonly ModuleList<TorchAttentionHead> _heads;

    internal LayerNorm Ln1 => _ln1;
    internal LayerNorm Ln2 => _ln2;
    internal Linear    Ff1 => _ff1;
    internal Linear    Ff2 => _ff2;
    internal TorchAttentionHead Head(int h) => _heads[h];

    internal TorchLayer(int embedDim, int numHeads, int headDim, int ffDim) : base("layer")
    {
        _numHeads = numHeads;
        _ln1  = LayerNorm(new long[] { embedDim });
        _ln2  = LayerNorm(new long[] { embedDim });
        _ff1  = Linear(embedDim, ffDim,  hasBias: false);
        _ff2  = Linear(ffDim,  embedDim, hasBias: false);

        var headArr = new TorchAttentionHead[numHeads];
        for (int h = 0; h < numHeads; h++)
            headArr[h] = new TorchAttentionHead(embedDim, headDim);
        _heads = ModuleList(headArr);

        RegisterComponents();
    }

    public override Tensor forward(Tensor x) => throw new NotSupportedException("Use Forward(x, mask)");

    internal Tensor Forward(Tensor x, Tensor mask)
    {
        // Pre-LN attention + residual
        var xn   = _ln1.forward(x);
        var attn = zeros_like(x);
        for (int h = 0; h < _numHeads; h++)
            attn = attn + _heads[h].Forward(xn, mask);
        x = x + attn / _numHeads;

        // Pre-LN feedforward (GELU) + residual
        var xn2 = _ln2.forward(x);
        // Tanh-form GELU, identical to the CPU reference (ExpLutHelper.Gelu); functional.gelu is the exact erf form.
        var h1  = _ff1.forward(xn2);
        var ff  = _ff2.forward(0.5f * h1 * (1f + tanh(0.7978845608f * (h1 + 0.044715f * h1 * h1 * h1))));
        return x + ff;
    }
}

// ── Top-level model ───────────────────────────────────────────────────────────

/// <summary>
/// Full transformer as a TorchSharp nn.Module, weights resident on CUDA.
///
/// Pattern follows official MNIST example:
///   private field declarations → RegisterComponents() → this.to(device)
///
/// CollectWeights / SyncFrom use .neuro checkpoint naming for interoperability
/// with CPU TransformerBus checkpoints.
/// </summary>
internal sealed class TorchTransformerModel : Module<Tensor, Tensor>
{
    internal readonly int SeqLen, EmbedDim, NumHeads, FfDim, NumLayers, VocabSize, HeadDim;

    private readonly Embedding                  _embed;
    private readonly Tensor                     _embedWeight;  // non-nullable alias for _embed.weight
    private readonly TorchLayer[]               _layerArr;   // direct non-nullable access
    private readonly ModuleList<TorchLayer>     _layers;     // held for RegisterComponents()

    // Fixed tensors (no grad) — built after to(CUDA)
    private Tensor _pe;
    private Tensor _causalMask;

    internal TorchTransformerModel(int seqLen, int embedDim, int numHeads, int ffDim,
                                    int numLayers, int vocabSize) : base("transformer")
    {
        SeqLen = seqLen; EmbedDim = embedDim; NumHeads = numHeads;
        FfDim  = ffDim;  NumLayers = numLayers; VocabSize = vocabSize;
        HeadDim = embedDim / numHeads;

        _embed = Embedding(vocabSize, embedDim);

        var layerArr = new TorchLayer[numLayers];
        for (int i = 0; i < numLayers; i++)
            layerArr[i] = new TorchLayer(embedDim, numHeads, HeadDim, ffDim);
        _layerArr = layerArr;
        _layers = ModuleList(layerArr);

        RegisterComponents();       // registers _embed and _layers
        this.to(CUDA);              // moves all parameters to GPU

        _embedWeight = _embed.weight ?? throw new InvalidOperationException("Embedding.weight is null after construction");

        // Fixed tensors on CUDA (no requires_grad)
        _pe         = BuildPE(seqLen, embedDim).to(CUDA);
        _causalMask = BuildCausalMask(seqLen).to(CUDA);
    }

    public override Tensor forward(Tensor tokens)
    {
        var x = _embed.forward(tokens) + _pe;   // [seqLen, embedDim]
        var mask = _causalMask;
        for (int i = 0; i < NumLayers; i++)
            x = _layerArr[i].Forward(x, mask);
        return mm(x, _embedWeight.t());         // [seqLen, vocabSize]  weight-tied output
    }

    /// <summary>
    /// Returns transformer body output [seqLen, embedDim] without the final unembedding projection.
    /// Used by MoETransformerBus to aggregate expert hidden states before projecting to vocab.
    /// </summary>
    internal Tensor ForwardHidden(Tensor tokens)
    {
        var x    = _embed.forward(tokens) + _pe;
        var mask = _causalMask;
        for (int i = 0; i < NumLayers; i++)
            x = _layerArr[i].Forward(x, mask);
        return x;   // [seqLen, embedDim]
    }

    // ── Checkpoint ────────────────────────────────────────────────────────────

    /// <summary>
    /// Extract all weights in .neuro naming format.
    /// Linear.weight is [out, in]; we transpose back to [in, out] to match the base class.
    /// LayerNorm.weight/bias are [dim] — no transpose needed.
    /// </summary>
    internal List<(string, int[], float[])> CollectWeights()
    {
        var result = new List<(string, int[], float[])>();

        // embedding: weight is [vocabSize, embedDim] — matches .neuro format
        result.Add(("embedding.weights", [VocabSize, EmbedDim], GetFloats(_embedWeight)));

        for (int l = 0; l < NumLayers; l++)
        {
            var ly = _layerArr[l];
            string p = $"layers.{l}";

            // LayerNorm: weight=gamma, bias=beta
            result.Add(($"{p}.ln1.gamma", [EmbedDim], GetFloats(ly.Ln1.weight!)));
            result.Add(($"{p}.ln1.beta",  [EmbedDim], GetFloats(ly.Ln1.bias!)));

            for (int h = 0; h < NumHeads; h++)
            {
                var head = ly.Head(h);
                string hp = $"{p}.heads.{h}";
                // Linear.weight is [headDim, embedDim]; .neuro expects [embedDim, headDim] → transpose
                result.Add(($"{hp}.Wq", [EmbedDim, HeadDim], GetFloats(head.Wq.weight!.t().contiguous())));
                result.Add(($"{hp}.Wk", [EmbedDim, HeadDim], GetFloats(head.Wk.weight!.t().contiguous())));
                result.Add(($"{hp}.Wv", [EmbedDim, HeadDim], GetFloats(head.Wv.weight!.t().contiguous())));
                // Wo: Linear(headDim, embedDim) → weight [embedDim, headDim]; .neuro expects [headDim, embedDim] → transpose
                result.Add(($"{hp}.Wo", [HeadDim, EmbedDim], GetFloats(head.Wo.weight!.t().contiguous())));
            }

            // Wff1: Linear(embedDim, ffDim) → weight [ffDim, embedDim]; .neuro expects [embedDim, ffDim] → transpose
            result.Add(($"{p}.Wff1", [EmbedDim, FfDim],  GetFloats(ly.Ff1.weight!.t().contiguous())));
            result.Add(($"{p}.Wff2", [FfDim, EmbedDim],  GetFloats(ly.Ff2.weight!.t().contiguous())));

            result.Add(($"{p}.ln2.gamma", [EmbedDim], GetFloats(ly.Ln2.weight!)));
            result.Add(($"{p}.ln2.beta",  [EmbedDim], GetFloats(ly.Ln2.bias!)));
        }

        return result;
    }

    /// <summary>
    /// Load .neuro weights into this model.
    /// .neuro stores weights as [in, out]; Linear.weight is [out, in] → transpose on load.
    /// </summary>
    internal void SyncFrom(Dictionary<string, float[]> tensors)
    {
        CopyDirect(_embedWeight, tensors, "embedding.weights", new long[] { VocabSize, EmbedDim });

        for (int l = 0; l < NumLayers; l++)
        {
            var ly = _layerArr[l];
            string p = $"layers.{l}";

            CopyDirect(ly.Ln1.weight!, tensors, $"{p}.ln1.gamma", new long[] { EmbedDim });
            CopyDirect(ly.Ln1.bias!,   tensors, $"{p}.ln1.beta",  new long[] { EmbedDim });

            for (int h = 0; h < NumHeads; h++)
            {
                var head = ly.Head(h);
                string hp = $"{p}.heads.{h}";
                // .neuro [embedDim, headDim] → Linear.weight [headDim, embedDim]: transpose
                CopyTransposed(head.Wq.weight!, tensors, $"{hp}.Wq", new long[] { EmbedDim, HeadDim });
                CopyTransposed(head.Wk.weight!, tensors, $"{hp}.Wk", new long[] { EmbedDim, HeadDim });
                CopyTransposed(head.Wv.weight!, tensors, $"{hp}.Wv", new long[] { EmbedDim, HeadDim });
                // .neuro [headDim, embedDim] → Linear.weight [embedDim, headDim]: transpose
                CopyTransposed(head.Wo.weight!, tensors, $"{hp}.Wo", new long[] { HeadDim, EmbedDim });
            }

            CopyTransposed(ly.Ff1.weight!, tensors, $"{p}.Wff1", new long[] { EmbedDim, FfDim });
            CopyTransposed(ly.Ff2.weight!, tensors, $"{p}.Wff2", new long[] { FfDim, EmbedDim });

            CopyDirect(ly.Ln2.weight!, tensors, $"{p}.ln2.gamma", new long[] { EmbedDim });
            CopyDirect(ly.Ln2.bias!,   tensors, $"{p}.ln2.beta",  new long[] { EmbedDim });
        }
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private static float[] GetFloats(Tensor t)
        => t.cpu().contiguous().data<float>().ToArray();

    /// <summary>Copy data directly (same shape as param).</summary>
    private static void CopyDirect(Tensor param, Dictionary<string, float[]> dict,
                                    string key, long[] shape)
    {
        if (!dict.TryGetValue(key, out var data)) return;
        using var _ = torch.no_grad();
        using var src = tensor(data, shape, dtype: ScalarType.Float32).to(CUDA);
        param.copy_(src);
    }

    /// <summary>Copy data that is stored transposed vs param shape.</summary>
    private static void CopyTransposed(Tensor param, Dictionary<string, float[]> dict,
                                        string key, long[] neuroShape)
    {
        if (!dict.TryGetValue(key, out var data)) return;
        // neuroShape is [in, out]; param is [out, in] — load as neuroShape then transpose
        using var _ = torch.no_grad();
        using var src = tensor(data, neuroShape, dtype: ScalarType.Float32).to(CUDA);
        param.copy_(src.t().contiguous());
    }

    private static Tensor BuildPE(int seqLen, int embedDim)
    {
        var flat = new float[seqLen * embedDim];
        for (int pos = 0; pos < seqLen; pos++)
            for (int i = 0; i < embedDim / 2; i++)
            {
                float freq = 1f / MathF.Pow(10000f, 2f * i / embedDim);
                flat[pos * embedDim + 2 * i] = MathF.Sin(pos * freq);
                if (2 * i + 1 < embedDim)
                    flat[pos * embedDim + 2 * i + 1] = MathF.Cos(pos * freq);
            }
        return torch.tensor(flat, new long[] { seqLen, embedDim },
                            dtype: ScalarType.Float32, requires_grad: false);
    }

    private static Tensor BuildCausalMask(int seqLen)
    {
        var zeros = torch.zeros(seqLen, seqLen, dtype: ScalarType.Float32);
        var upper = torch.triu(torch.ones(seqLen, seqLen, dtype: ScalarType.Bool), diagonal: 1);
        return zeros.masked_fill(upper, float.NegativeInfinity);
    }
}

