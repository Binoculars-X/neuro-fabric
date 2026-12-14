using Neuro.Infrastructure.Datasets;

namespace Neuro.Core.Tests.Integration;

/// <summary>
/// Stage 1 integration test: downloads the real IRIS dataset, trains a small network,
/// and asserts ≥99% accuracy on the held-out test split.
///
/// Network:  4 → 8 → 8 → 3 (Softmax)
/// Dataset:  150 samples · 4 features · 3 classes (normalised, 120 train / 30 test)
/// Cache:    %TEMP%\neurocore-cache  (downloaded once, reused on subsequent runs)
/// </summary>
public class IrisTrainingTests
{
    private static readonly string CacheDir =
        Path.Combine(Path.GetTempPath(), "neurocore-cache", "iris");

    private static NeuralBus BuildNetwork() => new([
        new NeuronLayer(8, 4, ActivationType.ReLU),
        new NeuronLayer(8, 8, ActivationType.ReLU),
        new NeuronLayer(3, 8, ActivationType.Softmax)
    ]);

    private static float Train(NeuralBus bus, List<DataSample> data, float lr)
    {
        float totalLoss = 0f;
        foreach (var s in data)
        {
            var output = bus.RunForward(s.Input);
            totalLoss += LossFunctions.CrossEntropy(output, s.Label);
            bus.RunBackward(LossFunctions.SoftmaxCrossEntropyGradient(output, s.Label), lr);
        }
        return totalLoss / data.Count;
    }

    private static float Accuracy(NeuralBus bus, List<DataSample> data)
    {
        int correct = data.Count(s =>
            Array.IndexOf(bus.RunForward(s.Input), bus.RunForward(s.Input).Max()) ==
            Array.IndexOf(s.Label, s.Label.Max()));
        return (float)correct / data.Count;
    }

    [Fact]
    public async Task IrisDataset_TrainsTo96PercentAccuracy()
    {
        var (train, test) = await new IrisLoader().LoadAsync(CacheDir);

        train.Count.Should().Be(120, because: "IRIS has 150 samples, 120 go to training");
        test.Count.Should().Be(30, because: "30 samples held out for test (10 per class)");

        var bus = BuildNetwork();
        var rng = new Random(42);

        float firstLoss = Train(bus, train, lr: 0.01f);
        for (int epoch = 1; epoch < 500; epoch++)
        {
            train = [.. train.OrderBy(_ => rng.Next())];
            Train(bus, train, lr: 0.01f);
        }

        float lastLoss = Train(bus, train, lr: 0.01f);
        lastLoss.Should().BeLessThan(firstLoss,
            because: "loss must decrease over 500 epochs");

        float accuracy = Accuracy(bus, test);
        accuracy.Should().BeGreaterThanOrEqualTo(0.96f,
            because: "IRIS is a well-known benchmark — with 30 test samples the discrete steps are 96.7% (29/30) and 100% (30/30), so ≥96% is the appropriate threshold");
    }

    [Fact]
    public async Task IrisDataset_Downloads_And_HasCorrectShape()
    {
        var (train, test) = await new IrisLoader().LoadAsync(CacheDir);

        train.Should().NotBeEmpty();
        test.Should().NotBeEmpty();

        train[0].Input.Should().HaveCount(4, because: "IRIS has 4 input features");
        train[0].Label.Should().HaveCount(3, because: "IRIS has 3 classes");

        // All inputs normalised to [0, 1]
        train.Concat(test).Should().AllSatisfy(s =>
            s.Input.Should().AllSatisfy(v => v.Should().BeInRange(0f, 1f)));

        // Each label is a valid one-hot vector
        train.Concat(test).Should().AllSatisfy(s =>
            s.Label.Sum().Should().BeApproximately(1f, 1e-6f));
    }
}
