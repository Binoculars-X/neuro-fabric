namespace Neuro.Core.Tests.Unit;

public class NeuronCoreTests
{
    [Fact]
    public void Forward_DeterministicWithSeed_SameOutputEachTime()
    {
        var core1 = new NeuronCore(4, seed: 42);
        var core2 = new NeuronCore(4, seed: 42);
        float[] input = [1f, 0.5f, -0.3f, 0.8f];

        core1.Forward(input).Should().Be(core2.Forward(input));
    }

    [Fact]
    public void Forward_DifferentSeeds_DifferentWeights()
    {
        var core1 = new NeuronCore(8, seed: 1);
        var core2 = new NeuronCore(8, seed: 2);

        // Different seeds must produce different initial weights
        core1.ReadWeights().Should().NotEqual(core2.ReadWeights());
    }

    [Fact]
    public void Forward_ReLU_NeverNegative()
    {
        var core = new NeuronCore(4, ActivationType.ReLU, seed: 99);
        float[] input = [-1f, -1f, -1f, -1f];
        core.Forward(input).Should().BeGreaterThanOrEqualTo(0f);
    }

    [Fact]
    public void Forward_Sigmoid_OutputBetweenZeroAndOne()
    {
        var core = new NeuronCore(4, ActivationType.Sigmoid, seed: 7);
        float[] input = [10f, 10f, 10f, 10f];
        var output = core.Forward(input);
        output.Should().BeInRange(0f, 1f);
    }

    [Fact]
    public void Backward_BeforeForward_Throws()
    {
        var core = new NeuronCore(4, seed: 1);
        var act = () => core.Backward(1f, 0.01f);
        act.Should().Throw<InvalidOperationException>();
    }

    [Fact]
    public void Backward_ReturnsGradientOfCorrectLength()
    {
        var core = new NeuronCore(4, seed: 5);
        core.Forward([1f, 1f, 1f, 1f]);
        var grad = core.Backward(1f, 0.01f);
        grad.Should().HaveCount(4);
    }

    [Fact]
    public void ReadWriteWeights_RoundTrip_Exact()
    {
        var core = new NeuronCore(4, seed: 10);
        var original = core.ReadWeights();
        float[] newWeights = [0.1f, 0.2f, 0.3f, 0.4f];
        core.WriteWeights(newWeights);
        core.ReadWeights().Should().Equal(newWeights);

        // Restore and verify
        core.WriteWeights(original);
        core.ReadWeights().Should().Equal(original);
    }

    [Fact]
    public void WriteWeights_WrongLength_Throws()
    {
        var core = new NeuronCore(4, seed: 1);
        var act = () => core.WriteWeights([1f, 2f]);
        act.Should().Throw<ArgumentException>();
    }

    [Fact]
    public void Constructor_SoftmaxActivation_Throws()
    {
        var act = () => new NeuronCore(4, ActivationType.Softmax);
        act.Should().Throw<ArgumentException>();
    }

    [Fact]
    public void WeightsUpdate_AfterBackward_WeightsChange()
    {
        // Use Linear activation so the derivative is always 1 — weight update is guaranteed
        // regardless of the random weight initialisation (ReLU can produce _lastZ <= 0 for some seeds).
        var core = new NeuronCore(4, ActivationType.Linear, seed: 3);
        var before = core.ReadWeights().ToArray();
        float[] input = [1f, 1f, 1f, 1f];

        core.Forward(input);
        core.Backward(1f, 0.1f);

        core.ReadWeights().Should().NotEqual(before);
    }
}
