using Neuro.Attention;
using System.Reflection;
using TorchSharp;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Neuro.Gpu;

/// <summary>
/// GPU-accelerated transformer: all weights resident on CUDA, no PCIe per step.
/// Uses vanilla SGD (no momentum) to match CPU TransformerBus numerically.
/// For Adam, use AdamTransformerBus. See DEV-JOURNAL.md Day 5.
/// </summary>
public sealed class GpuTransformerBus : TransformerBus
{
    private readonly TorchTransformerModel  _model;
    private readonly torch.optim.Optimizer  _optimizer;   // base type from TextClassification.cs pattern

    // ── Constructor ───────────────────────────────────────────────────────────

    /// <summary>Create a fresh randomly-initialised GPU bus.</summary>
    public GpuTransformerBus(int seqLen, int embedDim, int numHeads, int ffDim,
                              int numLayers, int vocabSize, Random? rng = null)
        : base(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize, rng)
    {
        _model     = new TorchTransformerModel(seqLen, embedDim, numHeads, ffDim, numLayers, vocabSize);
        // Vanilla SGD (no momentum) — numerically matches CPU TransformerBus reference.
        _optimizer = optim.SGD(_model.parameters(), learningRate: 0.001, momentum: 0.0);

        // Sync base-class CPU weights (Random(rng) initialized) into the GPU model,
        // so that Forward/TrainStep are numerically identical to reference TransformerBus.
        SyncBaseWeightsToGpu();
    }

    // ── Static load ───────────────────────────────────────────────────────────

    /// <summary>Load from a .neuro checkpoint; CPU weights migrate to GPU.</summary>
    public new static GpuTransformerBus Load(string path)
    {
        var (manifest, tensors) = NeuroFile.Read(path);
        var c   = manifest.Config;
        var bus = new GpuTransformerBus(c.SeqLen, c.EmbedDim, c.NumHeads, c.FfDim,
                                        c.NumLayers, c.VocabSize, new Random(0));
        bus._model.SyncFrom(tensors);
        bus.GlobalStep = c.GlobalStep;
        return bus;
    }

    // ── Overrides ─────────────────────────────────────────────────────────────

    /// <summary>Returns logits [seqLen, vocabSize] via GPU forward pass.</summary>
    public override float[,] Forward(int[] tokens)
    {
        _model.eval();
        using var scope = torch.NewDisposeScope();
        var input  = torch.tensor(tokens.Select(x => (long)x).ToArray(),
                                   dtype: ScalarType.Int64, device: CUDA);
        var logits = _model.forward(input);   // Tensor [seqLen, vocabSize]
        var flat   = logits.cpu().data<float>().ToArray();
        int seqLen = _model.SeqLen, vocabSize = _model.VocabSize;
        var result = new float[seqLen, vocabSize];
        for (int t = 0; t < seqLen; t++)
            for (int v = 0; v < vocabSize; v++)
                result[t, v] = flat[t * vocabSize + v];
        return result;
    }

    /// <summary>One GPU training step. Returns cross-entropy loss.</summary>
    public override float TrainStep(int[] tokens, int[] targets, float learningRate)
    {
        _model.train();
        _optimizer.ParamGroups.First().LearningRate = learningRate;

        using var scope = torch.NewDisposeScope();

        var input   = torch.tensor(tokens.Select(x => (long)x).ToArray(),
                                    dtype: ScalarType.Int64, device: CUDA);
        var tgtTens = torch.tensor(targets.Select(x => (long)x).ToArray(),
                                    dtype: ScalarType.Int64, device: CUDA);

        var logits = _model.forward(input);                         // [seqLen, vocabSize]
        var loss   = functional.cross_entropy(logits, tgtTens);

        _optimizer.zero_grad();
        loss.backward();
        _optimizer.step();

        float lossVal = loss.item<float>();
        scope.DisposeEverything();
        return lossVal;
    }

    /// <summary>Save weights in .neuro format (weight-compatible with CPU TransformerBus).</summary>
    public override void Save(string path)
    {
        _model.eval();
        var weights = _model.CollectWeights()
            .Select(w => (w.Item1, w.Item2, w.Item3));  // (string Name, int[] Shape, float[] Data)
        var appVersion = typeof(TransformerBus).Assembly
            .GetCustomAttribute<AssemblyInformationalVersionAttribute>()
            ?.InformationalVersion ?? "";
        var config = new ModelConfig(
            _model.SeqLen, _model.EmbedDim, _model.NumHeads, _model.FfDim,
            _model.NumLayers, _model.VocabSize, GlobalStep,
            AppVersion: appVersion);
        NeuroFile.Write(path, config, weights);
    }

    /// <summary>
    /// Copy the base-class CPU weights (Random-initialized) into the GPU TorchSharp model.
    /// Uses a temp .neuro file as the interchange — avoids adding any public API to base class.
    /// </summary>
    private void SyncBaseWeightsToGpu()
    {
        string tmp = Path.GetTempFileName();
        try
        {
            base.Save(tmp);                                     // base class writes CPU weights
            var (_, tensors) = NeuroFile.Read(tmp);
            _model.SyncFrom(tensors);
        }
        finally
        {
            if (File.Exists(tmp)) File.Delete(tmp);
        }
    }

    // TransformerBus does not implement IDisposable; clean up GPU resources here.
    ~GpuTransformerBus()
    {
        _optimizer.Dispose();
        _model.Dispose();
    }
}


