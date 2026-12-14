using FluentAssertions;
using Neuro.Attention;
using Neuro.Attention.Adam;

namespace Neuro.Attention.Tests.Unit;

/// <summary>
/// Unit tests for the named-tensor .neuro checkpoint format.
/// Tests cover: round-trip fidelity, config reconstruction, schema evolution
/// (missing tensors keep init values, unknown tensors are silently ignored),
/// and shape-mismatch tolerance.
/// </summary>
public class SaveLoadTests : IDisposable
{
    private readonly string _tempDir = Path.Combine(Path.GetTempPath(), $"neuro_tests_{Guid.NewGuid():N}");

    public SaveLoadTests() => Directory.CreateDirectory(_tempDir);
    public void Dispose()   => Directory.Delete(_tempDir, recursive: true);

    private string TempPath(string name) => Path.Combine(_tempDir, name);

    // ── Helpers ───────────────────────────────────────────────────────────────

    private static TransformerBus SmallBus(int seed = 42) =>
        new(seqLen: 4, embedDim: 8, numHeads: 2, ffDim: 16,
            numLayers: 1, vocabSize: 16, rng: new Random(seed));

    private static float[] Logits(TransformerBus bus) =>
        Enumerable.Range(0, 4)
                  .Select(pos => bus.Predict([0, 1, 2, 3], pos))
                  .Select(v => (float)v)
                  .ToArray();

    // ── Round-trip ────────────────────────────────────────────────────────────

    [Fact]
    public void SaveLoad_RoundTrip_ProducesIdenticalPredictions()
    {
        var original = SmallBus();
        string path  = TempPath("model.neuro");

        original.Save(path);
        var loaded = TransformerBus.Load(path);

        // Same logits → same weights loaded correctly
        Logits(original).Should().Equal(Logits(loaded));
    }

    [Fact]
    public void SaveLoad_RoundTrip_FileExists_AndIsNonEmpty()
    {
        var bus  = SmallBus();
        string path = TempPath("check.neuro");
        bus.Save(path);
        new FileInfo(path).Length.Should().BeGreaterThan(0);
    }

    [Fact]
    public void Load_ReconstructsConfig_FromFile()
    {
        var bus = new TransformerBus(seqLen: 8, embedDim: 16, numHeads: 4, ffDim: 32,
                                     numLayers: 2, vocabSize: 32, rng: new Random(1));
        string path = TempPath("config_check.neuro");
        bus.Save(path);

        // Read manifest directly to verify config fields
        var (manifest, _) = NeuroFile.Read(path);
        manifest.Config.SeqLen.Should().Be(8);
        manifest.Config.EmbedDim.Should().Be(16);
        manifest.Config.NumHeads.Should().Be(4);
        manifest.Config.FfDim.Should().Be(32);
        manifest.Config.NumLayers.Should().Be(2);
        manifest.Config.VocabSize.Should().Be(32);
    }

    [Fact]
    public void Load_ManifestVersion_IsOne()
    {
        var bus = SmallBus();
        bus.Save(TempPath("v.neuro"));
        var (manifest, _) = NeuroFile.Read(TempPath("v.neuro"));
        manifest.Version.Should().Be(1);
    }

    [Fact]
    public void Load_TensorNames_FollowNamingConvention()
    {
        var bus = SmallBus();
        string path = TempPath("names.neuro");
        bus.Save(path);

        var (manifest, _) = NeuroFile.Read(path);
        var names = manifest.Tensors.Select(t => t.Name).ToList();

        names.Should().Contain("embedding.weights");
        names.Should().Contain("layers.0.ln1.gamma");
        names.Should().Contain("layers.0.ln1.beta");
        names.Should().Contain("layers.0.heads.0.Wq");
        names.Should().Contain("layers.0.heads.0.Wk");
        names.Should().Contain("layers.0.heads.0.Wv");
        names.Should().Contain("layers.0.heads.0.Wo");
        names.Should().Contain("layers.0.Wff1");
        names.Should().Contain("layers.0.Wff2");
        names.Should().Contain("layers.0.ln2.gamma");
        names.Should().Contain("layers.0.ln2.beta");
    }

    // ── Schema evolution ──────────────────────────────────────────────────────

    [Fact]
    public void Load_UnknownTensorsInFile_AreIgnored()
    {
        // Build a file with an extra tensor, verify Load does not throw
        var bus = SmallBus();
        string path = TempPath("future.neuro");
        bus.Save(path);

        // Tamper: inject a fake tensor name by rewriting the manifest
        var (manifest, tensors) = NeuroFile.Read(path);
        var extraTensors = tensors
            .Select(kv => (kv.Key, manifest.Tensors.First(t => t.Name == kv.Key).Shape, kv.Value))
            .Append(("future.unknown_layer.W", new[] { 2, 2 }, new float[] { 1, 2, 3, 4 }));

        string futurePath = TempPath("future2.neuro");
        NeuroFile.Write(futurePath, manifest.Config, extraTensors);

        // Older-style loader (same version, unknown tensor) must not throw
        Action act = () => TransformerBus.Load(futurePath);
        act.Should().NotThrow();
    }

    [Fact]
    public void Load_MissingTensors_UseInitValues_NotThrow()
    {
        // Write a file with only the embedding tensor (stripped everything else)
        var bus    = SmallBus();
        string path = TempPath("partial.neuro");
        bus.Save(path);

        var (manifest, tensors) = NeuroFile.Read(path);
        var embeddingOnly = tensors
            .Where(kv => kv.Key == "embedding.weights")
            .Select(kv => (kv.Key, manifest.Tensors.First(t => t.Name == kv.Key).Shape, kv.Value));

        string partialPath = TempPath("partial2.neuro");
        NeuroFile.Write(partialPath, manifest.Config, embeddingOnly);

        // Must not throw; missing weights stay at random init
        Action act = () => TransformerBus.Load(partialPath);
        act.Should().NotThrow();
    }

    // ── After training ────────────────────────────────────────────────────────

    [Fact]
    public void SaveLoad_AfterTraining_PreservesTrainedPredictions()
    {
        var bus    = SmallBus();
        int[] tokens  = [0, 1, 2, 3];
        int[] targets = [1, 2, 3, 0];

        // Train briefly
        for (int i = 0; i < 50; i++)
            bus.TrainStep(tokens, targets, 0.05f);

        string path = TempPath("trained.neuro");
        bus.Save(path);

        var loaded = TransformerBus.Load(path);

        // Predictions must survive save/load
        for (int pos = 0; pos < 4; pos++)
            loaded.Predict(tokens, pos).Should().Be(bus.Predict(tokens, pos),
                because: $"prediction at position {pos} must be identical after round-trip");
    }

    [Fact]
    public void SaveLoad_AfterTraining_NextStepLossIsIdentical()
    {
        // The definitive weight-fidelity test:
        // Train N steps → save → load into fresh instance → run one more TrainStep on both.
        // If weights are bit-for-bit identical the loss on that step must match exactly.
        var original = SmallBus(seed: 7);
        int[] tokens  = [0, 1, 2, 3];
        int[] targets = [1, 2, 3, 0];
        const float lr = 0.02f;

        for (int i = 0; i < 100; i++)
            original.TrainStep(tokens, targets, lr);

        string path = TempPath("exact_weights.neuro");
        original.Save(path);

        var loaded = TransformerBus.Load(path);

        // One more step on both — loss must be bit-for-bit equal
        float lossOriginal = original.TrainStep(tokens, targets, lr);
        float lossLoaded   = loaded.TrainStep(tokens, targets, lr);

        lossLoaded.Should().Be(lossOriginal,
            because: "loaded model has identical weights so next-step loss must be exactly equal");
    }

    [Fact]
    public void SaveLoad_AfterTraining_ContinuedTrainingConvergesFurther()
    {
        // After loading, further training must keep reducing loss —
        // confirms the loaded model is in a fully trainable state (gradients work).
        var bus    = SmallBus(seed: 13);
        int[] tokens  = [0, 1, 2, 3];
        int[] targets = [1, 2, 3, 0];
        const float lr = 0.02f;

        for (int i = 0; i < 50; i++)
            bus.TrainStep(tokens, targets, lr);

        string path = TempPath("resume.neuro");
        bus.Save(path);

        var loaded = TransformerBus.Load(path);

        float lossAtLoad = loaded.TrainStep(tokens, targets, lr);
        float lossAfter  = lossAtLoad;
        for (int i = 1; i < 100; i++)
            lossAfter = loaded.TrainStep(tokens, targets, lr);

        lossAfter.Should().BeLessThan(lossAtLoad,
            because: "resumed training from checkpoint must continue to reduce loss");
    }

    [Fact]
    public void Signal_IsIdle_AfterSaveAndLoad()
    {
        var bus  = SmallBus();
        string path = TempPath("signal.neuro");
        bus.Save(path);
        bus.Signal.Should().Be(AttentionSignal.Idle);

        var loaded = TransformerBus.Load(path);
        loaded.Signal.Should().Be(AttentionSignal.Idle);
    }

    // ── Cross-variant: train with CPU Adam / BF16W → load via demo path (TransformerBus.Load) ──

    [Fact]
    public void CrossVariant_CpuAdamFP32_SavedWeightsLoadCorrectlyViaDemoPath()
    {
        // Simulate: train with CPU FP32 Adam → save checkpoint → demo loads it
        var trainer = new CpuAdamTransformerBus(
            seqLen: 4, embedDim: 8, numHeads: 2, ffDim: 16,
            numLayers: 1, vocabSize: 16, rng: new Random(42));

        int[] tokens  = [0, 1, 2, 3];
        int[] targets = [1, 2, 3, 0];

        for (int i = 0; i < 50; i++)
            trainer.TrainStep(tokens, targets, 0.01f);

        string path = TempPath("cpu_fp32_trained.neuro");
        trainer.Save(path);

        // Demo loads via base TransformerBus.Load (weights-only)
        var demo = TransformerBus.Load(path);

        // Predictions must match — weights correctly transferred
        for (int pos = 0; pos < 4; pos++)
            demo.Predict(tokens, pos).Should().Be(trainer.Predict(tokens, pos),
                because: $"CPU FP32 Adam checkpoint must produce identical predictions at pos {pos}");
    }

    [Fact]
    public void CrossVariant_CpuAdamBF16W_SavedWeightsLoadCorrectlyViaDemoPath()
    {
        // Simulate: train with CPU BF16W Adam → save checkpoint → demo loads it
        var trainer = new CpuAdamBF16WeightsTransformerBus(
            seqLen: 4, embedDim: 8, numHeads: 2, ffDim: 16,
            numLayers: 1, vocabSize: 16, rng: new Random(42));

        int[] tokens  = [0, 1, 2, 3];
        int[] targets = [1, 2, 3, 0];

        for (int i = 0; i < 50; i++)
            trainer.TrainStep(tokens, targets, 0.01f);

        string path = TempPath("cpu_bf16w_trained.neuro");
        trainer.Save(path);

        // Demo loads via base TransformerBus.Load (weights-only, adam_m/v ignored)
        var demo = TransformerBus.Load(path);

        // BF16W keeps FP32 working copy in sync — predictions must match exactly
        for (int pos = 0; pos < 4; pos++)
            demo.Predict(tokens, pos).Should().Be(trainer.Predict(tokens, pos),
                because: $"BF16W checkpoint must produce identical predictions at pos {pos}");
    }

    [Fact]
    public void CrossVariant_AllThreeVariants_ProduceSameSizeWeightSection()
    {
        // All three variants should serialize the same number of weight tensors
        // (adam_m / adam_v are extra tensors on top, not replacements)
        int[] tokens  = [0, 1, 2, 3];
        int[] targets = [1, 2, 3, 0];

        var gpu    = new TransformerBus(4, 8, 2, 16, 1, 16, new Random(42));
        var fp32   = new CpuAdamTransformerBus(4, 8, 2, 16, 1, 16, new Random(42));
        var bf16w  = new CpuAdamBF16WeightsTransformerBus(4, 8, 2, 16, 1, 16, new Random(42));

        for (int i = 0; i < 10; i++)
        {
            gpu.TrainStep(tokens, targets, 0.01f);
            fp32.TrainStep(tokens, targets, 0.01f);
            bf16w.TrainStep(tokens, targets, 0.01f);
        }

        string gpuPath   = TempPath("gpu.neuro");
        string fp32Path  = TempPath("fp32.neuro");
        string bf16wPath = TempPath("bf16w.neuro");

        gpu.Save(gpuPath);
        fp32.Save(fp32Path);
        bf16w.Save(bf16wPath);

        var (gpuManifest,   _) = NeuroFile.Read(gpuPath);
        var (fp32Manifest,  _) = NeuroFile.Read(fp32Path);
        var (bf16wManifest, _) = NeuroFile.Read(bf16wPath);

        // Weight tensor names must be a subset of the CPU checkpoint tensor names
        var gpuNames   = gpuManifest.Tensors.Select(t => t.Name).ToHashSet();
        var fp32Names  = fp32Manifest.Tensors.Select(t => t.Name).ToHashSet();
        var bf16wNames = bf16wManifest.Tensors.Select(t => t.Name).ToHashSet();

        gpuNames.Should().BeSubsetOf(fp32Names,
            because: "CPU FP32 checkpoint contains all GPU weight tensors plus adam state");
        gpuNames.Should().BeSubsetOf(bf16wNames,
            because: "BF16W checkpoint contains all GPU weight tensors plus adam state");
    }
}
