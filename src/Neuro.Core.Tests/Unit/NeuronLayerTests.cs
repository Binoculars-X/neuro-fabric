namespace Neuro.Core.Tests.Unit;

public class NeuronLayerTests
{
    [Fact]
    public void Forward_OutputLengthEqualsNeuronCount()
    {
        var layer = new NeuronLayer(8, 4);
        var output = layer.Dispatch([1f, 0f, -1f, 0.5f], NeuronSignal.Forward);
        output.Should().HaveCount(8);
    }

    [Fact]
    public void Forward_ReLU_NoNegativeOutputs()
    {
        var layer = new NeuronLayer(16, 4, ActivationType.ReLU);
        var output = layer.Dispatch([-1f, -1f, -1f, -1f], NeuronSignal.Forward);
        output.Should().AllSatisfy(v => v.Should().BeGreaterThanOrEqualTo(0f));
    }

    [Fact]
    public void Forward_Softmax_OutputSumsToOne()
    {
        var layer = new NeuronLayer(3, 64, ActivationType.Softmax);
        var input = Enumerable.Repeat(0.5f, 64).ToArray();
        var output = layer.Dispatch(input, NeuronSignal.Forward);

        output.Should().HaveCount(3);
        output.Sum().Should().BeApproximately(1f, 1e-5f);
    }

    [Fact]
    public void Backward_GradientLengthEqualsInputCount()
    {
        var layer = new NeuronLayer(8, 4);
        float[] input = [1f, 1f, 1f, 1f];
        layer.Dispatch(input, NeuronSignal.Forward);
        var grad = layer.Dispatch(null!, NeuronSignal.Backward, [1f, 1f, 1f, 1f, 1f, 1f, 1f, 1f], 0.01f);

        grad.Should().HaveCount(4); // gradient flows back to input dimension
    }

    [Fact]
    public void WeightCount_CorrectTotal()
    {
        // 8 neurons × 4 inputs each = 32 weights
        var layer = new NeuronLayer(8, 4);
        layer.WeightCount.Should().Be(32);
    }

    [Fact]
    public void DumpAndLoadWeights_RoundTrip_Exact()
    {
        var layer = new NeuronLayer(4, 4);
        var original = layer.DumpWeights();

        float[] modified = Enumerable.Range(0, original.Length).Select(i => (float)i).ToArray();
        layer.LoadWeights(modified);
        layer.DumpWeights().Should().Equal(modified);

        layer.LoadWeights(original);
        layer.DumpWeights().Should().Equal(original);
    }

    [Fact]
    public void Dispatch_WeightReadSignal_Throws()
    {
        var layer = new NeuronLayer(4, 4);
        var act = () => layer.Dispatch([], NeuronSignal.WeightRead);
        act.Should().Throw<InvalidOperationException>();
    }
}
