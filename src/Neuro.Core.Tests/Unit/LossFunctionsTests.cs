namespace Neuro.Core.Tests.Unit;

public class LossFunctionsTests
{
    [Fact]
    public void Mse_PerfectPrediction_ReturnsZero()
        => LossFunctions.Mse([1f, 2f, 3f], [1f, 2f, 3f]).Should().BeApproximately(0f, 1e-6f);

    [Fact]
    public void Mse_KnownValues_ReturnsCorrectLoss()
    {
        // predicted=[0,0], actual=[1,1] => MSE = ((0-1)^2 + (0-1)^2) / 2 = 1.0
        LossFunctions.Mse([0f, 0f], [1f, 1f]).Should().BeApproximately(1f, 1e-6f);
    }

    [Fact]
    public void MseGradient_KnownValues_CorrectDirection()
    {
        // predicted > actual => gradient should be positive
        var grad = LossFunctions.MseGradient([1f, 1f], [0f, 0f]);
        grad.Should().AllSatisfy(g => g.Should().BePositive());
    }

    [Fact]
    public void MseGradient_LengthMatchesPredicted()
    {
        var grad = LossFunctions.MseGradient([1f, 2f, 3f], [0f, 0f, 0f]);
        grad.Should().HaveCount(3);
    }

    [Fact]
    public void CrossEntropy_PerfectPrediction_NearZero()
    {
        // One-hot [0,0,1] predicted with near-certainty
        var loss = LossFunctions.CrossEntropy([0.001f, 0.001f, 0.998f], [0f, 0f, 1f]);
        loss.Should().BeLessThan(0.1f);
    }

    [Fact]
    public void CrossEntropy_WrongPrediction_HigherThanCorrect()
    {
        var correct = LossFunctions.CrossEntropy([0.9f, 0.05f, 0.05f], [1f, 0f, 0f]);
        var wrong = LossFunctions.CrossEntropy([0.05f, 0.9f, 0.05f], [1f, 0f, 0f]);
        wrong.Should().BeGreaterThan(correct);
    }

    [Fact]
    public void SoftmaxCrossEntropyGradient_PerfectPrediction_NearZero()
    {
        // When predicted ≈ actual the gradient should be small
        var grad = LossFunctions.SoftmaxCrossEntropyGradient([1f, 0f, 0f], [1f, 0f, 0f]);
        grad.Should().AllSatisfy(g => MathF.Abs(g).Should().BeApproximately(0f, 1e-6f));
    }

    [Fact]
    public void SoftmaxCrossEntropyGradient_WrongClass_CorrectSign()
    {
        // predicted class 1 high, actual class 0 — gradient for class 1 should be positive
        var grad = LossFunctions.SoftmaxCrossEntropyGradient([0.1f, 0.8f, 0.1f], [1f, 0f, 0f]);
        grad[1].Should().BePositive();  // over-predicted class 1
        grad[0].Should().BeNegative();  // under-predicted class 0
    }
}
