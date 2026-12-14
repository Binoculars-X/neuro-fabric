using Neuro.Attention;
using System.Reflection;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Neuro.Gpu.Adam;

/// <summary>
/// GPU transformer using the Adam optimizer.
/// Identical architecture to GpuTransformerBus (SGD) but uses Adam for faster convergence.
/// Weights start from the same Random(rng) initialization via base class → SyncBaseWeightsToGpu.
/// </summary>
public sealed class AdamTransformerBus : TransformerBus
{
    private readonly TorchTransformerModel  _model;
    private readonly torch.optim.Optimizer  _optimizer;

    // ── Constructor ───────────────────────────────────────────────────────────

    public AdamTransformerBus(int seqLen, int embedDim, int numHeads, int ffDim,
                               int numLayers, int vocabSize, Random? rng = null)
        : base(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, rng)
    {
        _model     = new TorchTransformerModel(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize);
        _optimizer = optim.Adam(_model.parameters(), lr: 0.001);
        SyncBaseWeightsToGpu();
    }

    // ── Static load ───────────────────────────────────────────────────────────

    public new static AdamTransformerBus Load(string path)
    {
        var (manifest, tensors) = NeuroFile.Read(path);
        var c   = manifest.Config;
        var bus = new AdamTransformerBus(c.SeqLen, c.EmbedDim, c.NumHeads, c.FfDim,
                                         c.NumLayers, c.VocabSize, new Random(0));
        bus._model.SyncFrom(tensors);
        bus.GlobalStep = c.GlobalStep;
        return bus;
    }

    // ── Overrides ─────────────────────────────────────────────────────────────

    public override float[,] Forward(int[] tokens)
    {
        _model.eval();
        using var scope = torch.NewDisposeScope();
        var input  = torch.tensor(tokens.Select(x => (long)x).ToArray(),
                                   dtype: ScalarType.Int64, device: CUDA);
        var logits = _model.forward(input);
        var flat   = logits.cpu().data<float>().ToArray();
        int seqLen = _model.SeqLen, vocabSize = _model.VocabSize;
        var result = new float[seqLen, vocabSize];
        for (int t = 0; t < seqLen; t++)
            for (int v = 0; v < vocabSize; v++)
                result[t, v] = flat[t * vocabSize + v];
        return result;
    }

    public override float TrainStep(int[] tokens, int[] targets, float learningRate)
    {
        _model.train();
        _optimizer.ParamGroups.First().LearningRate = learningRate;

        using var scope = torch.NewDisposeScope();

        var input   = torch.tensor(tokens.Select(x => (long)x).ToArray(),
                                    dtype: ScalarType.Int64, device: CUDA);
        var tgtTens = torch.tensor(targets.Select(x => (long)x).ToArray(),
                                    dtype: ScalarType.Int64, device: CUDA);

        var logits = _model.forward(input);
        var loss   = functional.cross_entropy(logits, tgtTens);

        _optimizer.zero_grad();
        loss.backward();
        _optimizer.step();

        float lossVal = loss.item<float>();
        scope.DisposeEverything();
        return lossVal;
    }

    /// <summary>
    /// BUG-001 fix: true gradient accumulation for Adam.
    /// Accumulates gradients from all B samples with a single optimizer.step(),
    /// so Adam's moment estimates and step counter advance exactly once per batch.
    ///
    /// The buggy base-class implementation called TrainStep B times sequentially,
    /// incrementing the Adam step counter B times and computing separate moment
    /// updates per sample — incorrect for adaptive optimizers.
    /// </summary>
    public override float TrainBatch(int[][] tokensBatch, int[][] targetsBatch, float lr)
    {
        if (tokensBatch.Length == 0)
            throw new ArgumentException("Batch must contain at least one sample.", nameof(tokensBatch));
        if (tokensBatch.Length != targetsBatch.Length)
            throw new ArgumentException("tokensBatch and targetsBatch must have the same length.");

        int B = tokensBatch.Length;
        _model.train();
        _optimizer.ParamGroups.First().LearningRate = lr;

        using var scope = torch.NewDisposeScope();

        _optimizer.zero_grad();
        float totalLoss = 0f;

        for (int i = 0; i < B; i++)
        {
            var input  = torch.tensor(tokensBatch[i].Select(x => (long)x).ToArray(),
                                       dtype: ScalarType.Int64, device: CUDA);
            var target = torch.tensor(targetsBatch[i].Select(x => (long)x).ToArray(),
                                       dtype: ScalarType.Int64, device: CUDA);

            var logits    = _model.forward(input);
            // Divide by B before backward so accumulated gradients == mean gradient
            var scaledLoss = functional.cross_entropy(logits, target) / B;
            totalLoss     += scaledLoss.item<float>();
            scaledLoss.backward(); // gradients accumulate in .grad buffers
        }

        _optimizer.step(); // one Adam moment update for the entire batch
        scope.DisposeEverything();
        return totalLoss; // already the mean loss (sum of loss_i/B)
    }

    // ── MoE expert support ────────────────────────────────────────────────────
    // These methods implement the FPGA-accurate isolated-bus protocol:
    //   coordinator calls BeginForwardTrain → aggregates detached leaves →
    //   loss.backward() → coordinator sends leaf.grad to each expert →
    //   BackwardAndStep (or CancelTrain for inactive experts).

    private Tensor?       _moeHidden;   // expert graph output, retained for backward
    private Tensor?       _moeLeaf;     // detached leaf returned to coordinator
    private DisposeScope? _moeScope;

    /// <summary>
    /// Expert forward pass (training).  Runs the transformer body (no unembedding) and
    /// returns a DETACHED leaf tensor [seqLen, embedDim] with requires_grad=true.
    /// The coordinator aggregates these leaves; after loss.backward() the leaf's .grad
    /// field carries dloss/d(expert_output) which must be passed to BackwardAndStep.
    /// Must always be followed by BackwardAndStep or CancelTrain.
    /// </summary>
    internal Tensor BeginForwardTrain(int[] tokens, float lr)
    {
        _moeScope?.Dispose();
        _model.train();
        _optimizer.ParamGroups.First().LearningRate = lr;
        _optimizer.zero_grad();

        _moeScope  = torch.NewDisposeScope();
        var input  = torch.tensor(tokens.Select(x => (long)x).ToArray(),
                                   dtype: ScalarType.Int64, device: CUDA);
        _moeHidden = _model.ForwardHidden(input);              // [seqLen, embedDim], attached to expert graph
        _moeLeaf   = _moeHidden.detach().requires_grad_(true); // leaf for coordinator
        return _moeLeaf;
    }

    /// <summary>
    /// Like BeginForwardTrain but skips zero_grad — used for gradient accumulation
    /// across a batch. Caller must call ZeroGrad() before the first sample and
    /// BackwardAndStep (or CancelTrain) after the last.
    /// </summary>
    internal Tensor BeginForwardTrainAccum(int[] tokens, float lr)
    {
        _moeScope?.Dispose();
        _model.train();
        _optimizer.ParamGroups.First().LearningRate = lr;
        // No zero_grad — caller manages gradient accumulation

        _moeScope  = torch.NewDisposeScope();
        var input  = torch.tensor(tokens.Select(x => (long)x).ToArray(),
                                   dtype: ScalarType.Int64, device: CUDA);
        _moeHidden = _model.ForwardHidden(input);
        _moeLeaf   = _moeHidden.detach().requires_grad_(true);
        return _moeLeaf;
    }

    /// <summary>
    /// Like BackwardAndStep but does NOT call optimizer.step().
    /// Used for gradient accumulation across a batch — call StepOptimizer() once after all samples.
    /// </summary>
    internal void BackwardAccum(Tensor dHidden)
    {
        var scalar = (_moeHidden! * dHidden).sum();
        scalar.backward(); // gradients accumulate in param .grad buffers
        _moeScope?.Dispose();
        _moeScope = null; _moeHidden = null; _moeLeaf = null;
    }

    /// <summary>Steps the optimizer (one Adam moment update). Call once per batch after BackwardAccum.</summary>
    internal void StepOptimizer() => _optimizer.step();

    internal void ZeroGrad() => _optimizer.zero_grad();

    /// <summary>
    /// Flows the coordinator's gradient into this expert's compute graph and steps Adam.
    /// dHidden: dloss/d(expert_output) [seqLen, embedDim] — computed by coordinator
    /// after loss.backward() as leaf.grad.
    /// </summary>
    internal void BackwardAndStep(Tensor dHidden)
    {
        // Equivalent to hidden.backward(dHidden) in PyTorch.
        // Creates a scalar loss surrogate so TorchSharp can backprop through the expert graph.
        var scalar = (_moeHidden! * dHidden).sum();
        scalar.backward();
        _optimizer.step();
        _moeScope?.Dispose();
        _moeScope = null; _moeHidden = null; _moeLeaf = null;
    }

    /// <summary>
    /// Cleans up a pending BeginForwardTrain without stepping (expert was not in top-K
    /// for any token position — no gradient to apply).
    /// </summary>
    internal void CancelTrain()
    {
        _moeScope?.Dispose();
        _moeScope = null; _moeHidden = null; _moeLeaf = null;
    }

    /// <summary>
    /// Inference-mode expert forward returning hidden states [seqLen, embedDim] as a GPU tensor.
    /// Caller is responsible for disposal.
    /// </summary>
    internal Tensor ForwardHiddenGpu(int[] tokens)
    {
        _model.eval();
        using var _ = torch.no_grad();
        var input = torch.tensor(tokens.Select(x => (long)x).ToArray(),
                                  dtype: ScalarType.Int64, device: CUDA);
        return _model.ForwardHidden(input);
    }

    public override void Save(string path)
    {
        _model.eval();
        var weights = _model.CollectWeights()
            .Select(w => (w.Item1, w.Item2, w.Item3));
        var appVersion = typeof(TransformerBus).Assembly
            .GetCustomAttribute<AssemblyInformationalVersionAttribute>()
            ?.InformationalVersion ?? "";
        var config = new ModelConfig(
            _model.SeqLen, _model.EmbedDim, _model.NumHeads, _model.FfDim,
            _model.NumLayers, _model.VocabSize, GlobalStep,
            AppVersion: appVersion);
        NeuroFile.Write(path, config, weights);
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private void SyncBaseWeightsToGpu()
    {
        string tmp = Path.GetTempFileName();
        try
        {
            base.Save(tmp);
            var (_, tensors) = NeuroFile.Read(tmp);
            _model.SyncFrom(tensors);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    ~AdamTransformerBus()
    {
        _optimizer.Dispose();
        _model.Dispose();
    }
}
