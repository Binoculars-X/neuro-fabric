namespace Neuro.Core.Tests.Unit;

public class ActivationsTests
{
    [Fact]
    public void ReLU_NegativeInput_ReturnsZero()
        => Activations.ReLU(-5f).Should().Be(0f);

    [Fact]
    public void ReLU_PositiveInput_ReturnsInput()
        => Activations.ReLU(3.5f).Should().Be(3.5f);

    [Fact]
    public void ReLU_Zero_ReturnsZero()
        => Activations.ReLU(0f).Should().Be(0f);

    [Fact]
    public void ReLUDerivative_Positive_ReturnsOne()
        => Activations.ReLUDerivative(1f).Should().Be(1f);

    [Fact]
    public void ReLUDerivative_Negative_ReturnsZero()
        => Activations.ReLUDerivative(-1f).Should().Be(0f);

    [Fact]
    public void Sigmoid_Zero_ReturnsHalf()
        => Activations.Sigmoid(0f).Should().BeApproximately(0.5f, 1e-6f);

    [Fact]
    public void Sigmoid_LargePositive_ApproachesOne()
        => Activations.Sigmoid(100f).Should().BeApproximately(1f, 1e-6f);

    [Fact]
    public void Sigmoid_LargeNegative_ApproachesZero()
        => Activations.Sigmoid(-100f).Should().BeApproximately(0f, 1e-6f);

    [Fact]
    public void SigmoidDerivative_Zero_IsQuarterPoint()
        => Activations.SigmoidDerivative(0f).Should().BeApproximately(0.25f, 1e-6f);

    [Fact]
    public void Softmax_OutputSumsToOne()
    {
        var result = Activations.Softmax([1f, 2f, 3f]);
        result.Sum().Should().BeApproximately(1f, 1e-5f);
    }

    [Fact]
    public void Softmax_LargestInputGetsHighestProbability()
    {
        var result = Activations.Softmax([1f, 5f, 2f]);
        result[1].Should().BeGreaterThan(result[0]);
        result[1].Should().BeGreaterThan(result[2]);
    }

    [Fact]
    public void Softmax_NumericallyStable_LargeValues()
    {
        // Should not overflow or produce NaN for large inputs
        var result = Activations.Softmax([1000f, 1001f, 1002f]);
        result.Should().AllSatisfy(v => float.IsNaN(v).Should().BeFalse());
        result.Sum().Should().BeApproximately(1f, 1e-5f);
    }
}
