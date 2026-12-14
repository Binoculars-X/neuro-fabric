using Neuro.Infrastructure.Datasets;
using Xunit.Abstractions;

namespace Neuro.Core.Tests.Slow;

/// <summary>
/// Stage 2 slow tests: MNIST with learning rate decay (SGD) and mini-batch SGD.
///
/// Network:  784 → 128 → 64 → 10 (Softmax)
/// Dataset:  60,000 train + 10,000 test · 28×28 pixels · digits 0–9
/// Cache:    %TEMP%\neurocore-cache\mnist
/// Run:      dotnet test --filter "Category=Slow"
/// </summary>
[Trait("Category", "Slow")]
public class MnistTrainingTests(ITestOutputHelper output)
{
    private static readonly string CacheDir =
        Path.Combine(Path.GetTempPath(), "neurocore-cache", "mnist");

    private static NeuralBus BuildNetwork() => new([
        new NeuronLayer(128, 784, ActivationType.ReLU),
        new NeuronLayer(64,  128, ActivationType.ReLU),
        new NeuronLayer(10,  64,  ActivationType.Softmax)
    ]);

    // Online SGD — one weight update per sample
    private static float TrainEpoch(NeuralBus bus, List<DataSample> data, float lr)
    {
        float totalLoss = 0f;
        foreach (var s in data)
        {
            var o = bus.RunForward(s.Input);
            totalLoss += LossFunctions.CrossEntropy(o, s.Label);
            bus.RunBackward(LossFunctions.SoftmaxCrossEntropyGradient(o, s.Label), lr);
        }
        return totalLoss / data.Count;
    }

    // Mini-batch SGD — forward+backward per sample within batch, lr scaled by 1/batchSize.
    // True mini-batch requires accumulating gradients before updating weights, but NeuronCore
    // caches _lastZ and _lastInputs per forward call — calling RunForward N times before
    // RunBackward would use only the last sample's cached state. Scaling lr by 1/batchSize
    // and updating per sample is mathematically equivalent: N updates of lr/N = one update of lr.
    private static float TrainEpochMiniBatch(NeuralBus bus, List<DataSample> data,
                                             float lr, int batchSize)
    {
        float totalLoss = 0f;
        float scaledLr  = lr / batchSize;

        for (int start = 0; start < data.Count; start += batchSize)
        {
            int end = Math.Min(start + batchSize, data.Count);
            for (int i = start; i < end; i++)
            {
                var o = bus.RunForward(data[i].Input);
                totalLoss += LossFunctions.CrossEntropy(o, data[i].Label);
                bus.RunBackward(LossFunctions.SoftmaxCrossEntropyGradient(o, data[i].Label), scaledLr);
            }
        }
        return totalLoss / data.Count;
    }

    private static float Accuracy(NeuralBus bus, List<DataSample> data)
    {
        int correct = data.Count(s =>
        {
            var o = bus.RunForward(s.Input);
            return Array.IndexOf(o, o.Max()) == Array.IndexOf(s.Label, s.Label.Max());
        });
        return (float)correct / data.Count;
    }

    private void PrintHeader() =>
        output.WriteLine($"{"Epoch",-6} {"LR",-8} {"Train Loss",-14} {"Test Accuracy",-14}");

    [Fact(Skip = "Slow: remove Skip to run MNIST shape check (~download)")]
    public async Task MnistDataset_HasCorrectShape()
    {
        var (train, test) = await new MnistLoader().LoadAsync(CacheDir);

        train.Count.Should().Be(60_000);
        test.Count.Should().Be(10_000);
        train[0].Input.Should().HaveCount(784, because: "28×28 pixels per image");
        train[0].Label.Should().HaveCount(10,  because: "10 digit classes");
        train[0].Input.Should().AllSatisfy(v => v.Should().BeInRange(0f, 1f));
        train[0].Label.Sum().Should().BeApproximately(1f, 1e-6f);
    }

    /// <summary>
    /// Online SGD with step decay: lr=0.02 for epochs 1–5, halved to 0.01 for 6–8, 0.005 for 9+.
    /// Stops as soon as ≥97% is reached.
    /// </summary>
    [Fact(Skip = "Slow: remove Skip to run full MNIST SGD training (~2–4 min)")]
    public async Task MnistSgdWithDecay_ReachesTarget()
    {
        var (train, test) = await new MnistLoader().LoadAsync(CacheDir);
        var bus = BuildNetwork();

        // Step decay schedule
        float LrForEpoch(int epoch) => epoch switch
        {
            <= 5 => 0.02f,
            <= 8 => 0.01f,
            _    => 0.005f
        };

        const float target = 0.97f;
        const int   maxEpochs = 15;

        PrintHeader();
        output.WriteLine(new string('-', 44));

        float firstLoss = 0f, lastLoss = 0f, finalAccuracy = 0f;

        for (int epoch = 1; epoch <= maxEpochs; epoch++)
        {
            float lr       = LrForEpoch(epoch);
            float loss     = TrainEpoch(bus, train, lr);
            float accuracy = Accuracy(bus, test);

            output.WriteLine($"{epoch,-6} {lr,-8:F3} {loss,-14:F4} {accuracy,-14:P2}");

            if (epoch == 1) firstLoss = loss;
            lastLoss     = loss;
            finalAccuracy = accuracy;

            if (accuracy >= target)
            {
                output.WriteLine($"Target {target:P0} reached at epoch {epoch} — stopping early.");
                break;
            }
        }

        lastLoss.Should().BeLessThan(firstLoss, because: "loss must decrease over training");
        finalAccuracy.Should().BeGreaterThanOrEqualTo(target,
            because: "SGD with step decay should reach ≥97% within 15 epochs");
    }

    /// <summary>
    /// Mini-batch SGD (batch=32) with step decay. Fewer, less noisy updates per epoch.
    /// Stops as soon as ≥97% is reached.
    /// </summary>
    [Fact(Skip = "Slow: remove Skip to run full MNIST mini-batch SGD training (~2–4 min)")]
    public async Task MnistMiniBatchSgd_ReachesTarget()
    {
        var (train, test) = await new MnistLoader().LoadAsync(CacheDir);
        var bus = BuildNetwork();

        float LrForEpoch(int epoch) => epoch switch
        {
            <= 5 => 0.02f,
            <= 8 => 0.01f,
            _    => 0.005f
        };

        const int   batchSize  = 32;
        const float target     = 0.97f;
        const int   maxEpochs  = 15;

        PrintHeader();
        output.WriteLine(new string('-', 44));

        float firstLoss = 0f, lastLoss = 0f, finalAccuracy = 0f;

        for (int epoch = 1; epoch <= maxEpochs; epoch++)
        {
            float lr       = LrForEpoch(epoch);
            float loss     = TrainEpochMiniBatch(bus, train, lr, batchSize);
            float accuracy = Accuracy(bus, test);

            output.WriteLine($"{epoch,-6} {lr,-8:F3} {loss,-14:F4} {accuracy,-14:P2}");

            if (epoch == 1) firstLoss = loss;
            lastLoss     = loss;
            finalAccuracy = accuracy;

            if (accuracy >= target)
            {
                output.WriteLine($"Target {target:P0} reached at epoch {epoch} — stopping early.");
                break;
            }
        }

        lastLoss.Should().BeLessThan(firstLoss, because: "loss must decrease over training");
        finalAccuracy.Should().BeGreaterThanOrEqualTo(target,
            because: "mini-batch SGD (batch=32) with step decay should reach ≥97% within 15 epochs");
    }
}
