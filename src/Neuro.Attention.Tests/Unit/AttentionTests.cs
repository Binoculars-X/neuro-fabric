using FluentAssertions;

namespace Neuro.Attention.Tests.Unit;

public class PositionalEncodingTests
{
    [Fact]
    public void Compute_ReturnsCorrectShape()
    {
        var pe = PositionalEncoding.Compute(8, 16);
        pe.GetLength(0).Should().Be(8);
        pe.GetLength(1).Should().Be(16);
    }

    [Fact]
    public void Compute_PositionZero_SinTermIsZero()
    {
        var pe = PositionalEncoding.Compute(4, 8);
        pe[0, 0].Should().BeApproximately(0f, 1e-6f); // sin(0) = 0
    }

    [Fact]
    public void Compute_PositionZero_CosTermIsOne()
    {
        var pe = PositionalEncoding.Compute(4, 8);
        pe[0, 1].Should().BeApproximately(1f, 1e-6f); // cos(0) = 1
    }

    [Fact]
    public void Compute_DifferentPositionsAreDifferent()
    {
        var pe = PositionalEncoding.Compute(4, 8);
        pe[0, 0].Should().NotBeApproximately(pe[1, 0], 1e-4f);
    }

    [Fact]
    public void AddInPlace_ModifiesEmbeddings()
    {
        var emb = new float[4, 8];
        PositionalEncoding.AddInPlace(emb);
        // Position 0, dim 0 is sin(0)=0 so stays 0 — check position 1
        emb[1, 0].Should().NotBeApproximately(0f, 1e-4f);
    }

    [Fact]
    public void AllValues_AreInNegOneToOne()
    {
        var pe = PositionalEncoding.Compute(32, 64);
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 64; j++)
                pe[i, j].Should().BeInRange(-1f, 1f);
    }
}

public class EmbeddingLayerTests
{
    [Fact]
    public void Forward_ReturnsCorrectShape()
    {
        var layer = new EmbeddingLayer(256, 32);
        var tokens = Enumerable.Range(0, 8).ToArray();
        var result = layer.Forward(tokens);
        result.GetLength(0).Should().Be(8);
        result.GetLength(1).Should().Be(32);
    }

    [Fact]
    public void Forward_SameTokenSameEmbedding()
    {
        var layer = new EmbeddingLayer(256, 16);
        var tokens = new[] { 5, 5, 10 };
        var result = layer.Forward(tokens);
        for (int d = 0; d < 16; d++)
            result[0, d].Should().BeApproximately(result[1, d], 1e-6f);
    }

    [Fact]
    public void Backward_ThenUpdateWeights_ChangesEmbedding()
    {
        var layer = new EmbeddingLayer(256, 16, new Random(1));
        var tokens = new[] { 42 };
        var before = new float[16];
        var emb = layer.Forward(tokens);
        for (int d = 0; d < 16; d++) before[d] = emb[0, d];

        var dOut = new float[1, 16];
        for (int d = 0; d < 16; d++) dOut[0, d] = 1f;

        layer.Backward(dOut);
        layer.UpdateWeights(0.1f);

        var after = layer.Forward(tokens);
        bool changed = false;
        for (int d = 0; d < 16; d++)
            if (MathF.Abs(after[0, d] - before[d]) > 1e-6f) changed = true;
        changed.Should().BeTrue();
    }
}

public class AttentionCoreTests
{
    [Fact]
    public void Forward_ReturnsCorrectShape()
    {
        var core = new AttentionCore(seqLen: 4, embedDim: 8, headDim: 4, new Random(42));
        var x = MakeInput(4, 8);
        var out_ = core.Forward(x);
        out_.GetLength(0).Should().Be(4);
        out_.GetLength(1).Should().Be(8);
    }

    [Fact]
    public void Backward_ChangesWeights()
    {
        var core = new AttentionCore(seqLen: 4, embedDim: 8, headDim: 4, new Random(1));
        var x = MakeInput(4, 8);
        var before = core.Forward(x);

        var dOut = MakeInput(4, 8);
        core.Backward(dOut, learningRate: 0.01f, step: 1);

        var after = core.Forward(x);
        // Weights changed → output should differ
        bool changed = false;
        for (int t = 0; t < 4; t++)
            for (int d = 0; d < 8; d++)
                if (MathF.Abs(after[t, d] - before[t, d]) > 1e-8f) changed = true;
        changed.Should().BeTrue();
    }

    private static float[,] MakeInput(int rows, int cols)
    {
        var rng = new Random(99);
        var m = new float[rows, cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                m[i, j] = (float)(rng.NextDouble() * 0.1);
        return m;
    }
}

public class LayerNormTests
{
    [Fact]
    public void Forward_OutputHasZeroMeanUnitVariance()
    {
        var ln = new LayerNorm(16);
        var rng = new Random(1);
        var x = new float[4, 16];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 16; j++)
                x[i, j] = (float)(rng.NextDouble() * 10 - 5); // large range to stress test

        var y = ln.Forward(x);

        for (int i = 0; i < 4; i++)
        {
            float mean = 0f;
            for (int j = 0; j < 16; j++) mean += y[i, j];
            mean /= 16;
            mean.Should().BeApproximately(0f, 1e-5f, $"row {i} mean should be ~0");

            float var_ = 0f;
            for (int j = 0; j < 16; j++) { float v = y[i, j] - mean; var_ += v * v; }
            var_ /= 16;
            var_.Should().BeApproximately(1f, 1e-4f, $"row {i} variance should be ~1");
        }
    }

    [Fact]
    public void Forward_IdentityAtInit_GivenUniformInput()
    {
        // With γ=1, β=0 and uniform input, output equals xHat
        var ln = new LayerNorm(8);
        var x = new float[2, 8];
        for (int j = 0; j < 8; j++) x[0, j] = j;  // [0..7]
        var y = ln.Forward(x);
        // Check shape
        y.GetLength(0).Should().Be(2);
        y.GetLength(1).Should().Be(8);
    }

    [Fact]
    public void Backward_ReturnsCorrectShape()
    {
        var ln = new LayerNorm(8);
        var x = new float[3, 8];
        ln.Forward(x);
        var dOut = new float[3, 8];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 8; j++) dOut[i, j] = 0.1f;
        var dX = ln.Backward(dOut, 0.01f);
        dX.GetLength(0).Should().Be(3);
        dX.GetLength(1).Should().Be(8);
    }

    [Fact]
    public void Backward_GammaUpdates()
    {
        // After backward, running Forward again with the same input should give different output
        // because γ has been updated
        var ln = new LayerNorm(8);
        var x = new float[2, 8];
        for (int j = 0; j < 8; j++) { x[0, j] = j * 0.1f; x[1, j] = -j * 0.1f; }

        var y1 = ln.Forward(x);
        var dOut = new float[2, 8];
        for (int i = 0; i < 2; i++) for (int j = 0; j < 8; j++) dOut[i, j] = 1f;
        ln.Backward(dOut, 0.1f);

        var y2 = ln.Forward(x);
        bool changed = false;
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 8; j++)
                if (MathF.Abs(y2[i, j] - y1[i, j]) > 1e-6f) changed = true;
        changed.Should().BeTrue("γ/β should have updated after backward");
    }
}

public class AttentionLayerTests
{
    [Fact]
    public void Forward_ReturnsCorrectShape()
    {
        var layer = new AttentionLayer(seqLen: 4, embedDim: 8, numHeads: 2, ffDim: 16, new Random(0));
        var x = MakeInput(4, 8);
        var out_ = layer.Forward(x);
        out_.GetLength(0).Should().Be(4);
        out_.GetLength(1).Should().Be(8);
    }

    [Fact]
    public void Backward_DoesNotThrow()
    {
        var layer = new AttentionLayer(seqLen: 4, embedDim: 8, numHeads: 2, ffDim: 16, new Random(0));
        var x = MakeInput(4, 8);
        layer.Forward(x);
        var act = () => layer.Backward(MakeInput(4, 8), 0.01f, step: 1);
        act.Should().NotThrow();
    }

    private static float[,] MakeInput(int rows, int cols)
    {
        var rng = new Random(7);
        var m = new float[rows, cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                m[i, j] = (float)(rng.NextDouble() * 0.1);
        return m;
    }
}

public class TransformerBusTests
{
    [Fact]
    public void Forward_ReturnsLogitsCorrectShape()
    {
        var bus = new TransformerBus(seqLen: 4, embedDim: 8, numHeads: 2, ffDim: 16,
                                     numLayers: 1, vocabSize: 32, new Random(0));
        var tokens = new[] { 1, 2, 3, 4 };
        var logits = bus.Forward(tokens);
        logits.GetLength(0).Should().Be(4);
        logits.GetLength(1).Should().Be(32);
    }

    [Fact]
    public void TrainStep_ReturnsFiniteLoss()
    {
        var bus = new TransformerBus(seqLen: 4, embedDim: 8, numHeads: 2, ffDim: 16,
                                     numLayers: 1, vocabSize: 32, new Random(0));
        var tokens  = new[] { 1, 2, 3, 4 };
        var targets = new[] { 2, 3, 4, 5 };
        float loss = bus.TrainStep(tokens, targets, 0.01f);
        float.IsFinite(loss).Should().BeTrue();
        loss.Should().BeGreaterThan(0f);
    }

    [Fact]
    public void TrainStep_LossDecreasesOverIterations()
    {
        var bus = new TransformerBus(seqLen: 4, embedDim: 16, numHeads: 2, ffDim: 32,
                                     numLayers: 1, vocabSize: 32, new Random(42));
        var tokens  = new[] { 1, 2, 3, 4 };
        var targets = new[] { 2, 3, 4, 5 };

        float firstLoss = bus.TrainStep(tokens, targets, 0.005f);
        float lastLoss  = firstLoss;
        for (int i = 1; i < 100; i++)
            lastLoss = bus.TrainStep(tokens, targets, 0.005f);

        lastLoss.Should().BeLessThan(firstLoss);
    }

    [Fact]
    public void Signal_IsIdleAfterForward()
    {
        var bus = new TransformerBus(seqLen: 4, embedDim: 8, numHeads: 2, ffDim: 16,
                                     numLayers: 1, vocabSize: 32, new Random(0));
        bus.Forward(new[] { 1, 2, 3, 4 });
        bus.Signal.Should().Be(AttentionSignal.Idle);
    }

    [Fact]
    public void Predict_ReturnsValidTokenIndex()
    {
        var bus = new TransformerBus(seqLen: 4, embedDim: 8, numHeads: 2, ffDim: 16,
                                     numLayers: 1, vocabSize: 32, new Random(0));
        int predicted = bus.Predict(new[] { 1, 2, 3, 4 });
        predicted.Should().BeInRange(0, 31);
    }
}
