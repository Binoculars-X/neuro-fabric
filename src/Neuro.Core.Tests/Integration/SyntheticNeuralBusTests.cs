using Neuro.Core.Tests.Helpers;

namespace Neuro.Core.Tests.Integration;

/// <summary>
/// End-to-end tests using a small 3-layer network trained on algorithmically generated 8×8 images.
/// Image generation is handled by <see cref="SyntheticImageDataset"/>.
/// Network: 64 → 32 → 16 → 3 (Softmax)
/// </summary>
public class SyntheticNeuralBusTests
{
    private static int ArgMax(float[] v) => Array.IndexOf(v, v.Max());

    // ── Network factory ─────────────────────────────────────────────────────

    private static NeuralBus BuildNetwork() => new([
        new NeuronLayer(32, SyntheticImageDataset.ImageSize, ActivationType.ReLU),
        new NeuronLayer(16, 32,                              ActivationType.ReLU),
        new NeuronLayer(SyntheticImageDataset.Classes, 16,   ActivationType.Softmax)
    ]);

    // ── Training helper ──────────────────────────────────────────────────────

    private static float TrainEpoch(NeuralBus bus,
                                    List<(float[] Input, float[] Label)> data,
                                    float learningRate)
    {
        float totalLoss = 0f;
        foreach (var (input, label) in data)
        {
            var output = bus.RunForward(input);
            totalLoss += LossFunctions.CrossEntropy(output, label);
            var grad = LossFunctions.SoftmaxCrossEntropyGradient(output, label);
            bus.RunBackward(grad, learningRate);
        }
        return totalLoss / data.Count;
    }

    // ── Tests ────────────────────────────────────────────────────────────────

    [Fact]
    public void Forward_OutputLength_EqualsNumberOfClasses()
    {
        var bus = BuildNetwork();
        var input = Enumerable.Repeat(0.5f, SyntheticImageDataset.ImageSize).ToArray();
        bus.RunForward(input).Should().HaveCount(SyntheticImageDataset.Classes);
    }

    [Fact]
    public void Forward_Softmax_OutputSumsToOne()
    {
        var bus = BuildNetwork();
        var input = Enumerable.Repeat(0.5f, SyntheticImageDataset.ImageSize).ToArray();
        bus.RunForward(input).Sum().Should().BeApproximately(1f, 1e-5f);
    }

    [Fact]
    public void Training_LossDecreases_OverEpochs()
    {
        var bus = BuildNetwork();
        var data = SyntheticImageDataset.Build(samplesPerClass: 20, seed: 0);

        float firstEpochLoss = TrainEpoch(bus, data, learningRate: 0.01f);

        float lastEpochLoss = firstEpochLoss;
        for (int epoch = 1; epoch < 30; epoch++)
            lastEpochLoss = TrainEpoch(bus, data, learningRate: 0.01f);

        lastEpochLoss.Should().BeLessThan(firstEpochLoss,
            because: "loss should decrease as the network learns the image patterns");
    }

    [Fact]
    public void Training_ConvergesToAcceptableAccuracy()
    {
        var bus = BuildNetwork();
        var trainData = SyntheticImageDataset.Build(samplesPerClass: 30, seed: 1);
        var testData = SyntheticImageDataset.Build(samplesPerClass: 10, seed: 2);

        for (int epoch = 0; epoch < 100; epoch++)
            TrainEpoch(bus, trainData, learningRate: 0.01f);

        int correct = testData.Count(sample =>
            ArgMax(bus.RunForward(sample.Input)) == ArgMax(sample.Label));

        float accuracy = (float)correct / testData.Count;
        accuracy.Should().BeGreaterThan(0.70f,
            because: "a 3-class synthetic image task should converge above 70% with 100 epochs");
    }

    [Fact]
    public void ModelSaveLoad_PreservesWeightsAndOutput()
    {
        var bus = BuildNetwork();
        var data = SyntheticImageDataset.Build(samplesPerClass: 10, seed: 5);

        // Train briefly so weights are non-trivial
        for (int epoch = 0; epoch < 10; epoch++)
            TrainEpoch(bus, data, learningRate: 0.01f);

        float[] testInput = data[0].Input;
        var beforeSave = bus.RunForward(testInput);

        // Round-trip through MemoryStream (no filesystem)
        using var ms = new System.IO.MemoryStream();
        bus.SaveModel(ms);
        ms.Position = 0;
        bus.LoadModel(ms);

        var afterLoad = bus.RunForward(testInput);
        afterLoad.Should().BeEquivalentTo(beforeSave,
            options => options.Using<float>(ctx =>
                ctx.Subject.Should().BeApproximately(ctx.Expectation, 1e-5f))
            .WhenTypeIs<float>());
    }

    [Fact]
    public void SyntheticImages_TopHalf_CentreRowsDifferFromEdge()
    {
        var rng = new Random(0);
        var img = SyntheticImageDataset.GenerateTopHalf(rng);

        // Without noise the top half averages ~1, bottom half ~0.
        // With noise the means should still be clearly separated.
        float topMean = img.Take(32).Average();
        float bottomMean = img.Skip(32).Average();
        topMean.Should().BeGreaterThan(bottomMean,
            because: "top-half images are brighter in the upper 4 rows");
    }
}
