using FluentAssertions;

namespace Neuro.Attention.Tests.Unit;

/// <summary>
/// Verifies that TransformerBus.ParameterCount matches the analytical formula.
///
/// Formula:
///   per_layer = 4×embedDim² + 2×embedDim×ffDim + 4×embedDim
///   total     = numLayers × per_layer + vocabSize×embedDim + 2×embedDim
///
/// No bias terms (hasBias=false throughout). Weight tying means the output
/// projection reuses the embedding table — it does NOT add extra params.
/// </summary>
public class ParameterCountTests
{
    private static int Expected(int embed, int ff, int layers, int vocab)
    {
        int perLayer  = 4 * embed * embed   // attention (Wq,Wk,Wv,Wo combined)
                      + 2 * embed * ff       // feedforward W1,W2
                      + 4 * embed;           // LN1 + LN2 (gamma+beta each)
        int embedding = vocab * embed;
        int finalLn   = 2 * embed;
        return layers * perLayer + embedding + finalLn;
    }

    [Fact]
    public void ParameterCount_TinyConfig_MatchesFormula()
    {
        var bus = new TransformerBus(seqLen: 8, embedDim: 16, numHeads: 2,
                                     ffDim: 32, numLayers: 2, vocabSize: 64);
        bus.ParameterCount.Should().Be(Expected(16, 32, 2, 64));
    }

    [Fact]
    public void ParameterCount_380K_Shakespeare_MatchesFormula()
    {
        // exp001 Shakespeare config: embedDim=80, ff=240, layers=4, vocab=256
        var bus = new TransformerBus(seqLen: 128, embedDim: 80, numHeads: 4,
                                     ffDim: 240, numLayers: 4, vocabSize: 256);
        int expected = Expected(80, 240, 4, 256);
        bus.ParameterCount.Should().Be(expected,
            because: $"embed=80 ff=240 layers=4 vocab=256 should give {expected:N0} params");
    }

    [Fact]
    public void ParameterCount_380K_TinyStories_MatchesFormula()
    {
        // exp001 TinyStories config: embedDim=80, ff=240, layers=4, vocab=1501
        var bus = new TransformerBus(seqLen: 128, embedDim: 80, numHeads: 4,
                                     ffDim: 240, numLayers: 4, vocabSize: 1501);
        int expected = Expected(80, 240, 4, 1501);
        bus.ParameterCount.Should().Be(expected,
            because: $"embed=80 ff=240 layers=4 vocab=1501 should give {expected:N0} params");
    }

    [Fact]
    public void ParameterCount_334K_Config_MatchesFormula()
    {
        // exp002 config: embedDim=88, ff=264, layers=4, vocab=256
        var bus = new TransformerBus(seqLen: 128, embedDim: 88, numHeads: 4,
                                     ffDim: 264, numLayers: 4, vocabSize: 256);
        int expected = Expected(88, 264, 4, 256);
        bus.ParameterCount.Should().Be(expected,
            because: $"embed=88 ff=264 layers=4 vocab=256 should give {expected:N0} params");
    }

    [Theory]
    [InlineData(80, 240, 4, 256,  4)]   // Shakespeare 380K
    [InlineData(80, 240, 4, 1501, 4)]   // TinyStories 380K
    [InlineData(88, 264, 4, 256,  4)]   // Shakespeare 334K
    [InlineData(64, 128, 2, 64,   2)]   // tiny
    [InlineData(128, 384, 4, 1501, 4)]  // ~1M param
    public void ParameterCount_Theory_MatchesFormula(int embed, int ff, int layers, int vocab, int heads)
    {
        var bus = new TransformerBus(seqLen: 16, embedDim: embed, numHeads: heads,
                                     ffDim: ff, numLayers: layers, vocabSize: vocab);
        bus.ParameterCount.Should().Be(Expected(embed, ff, layers, vocab));
    }

    [Fact]
    public void ParameterCount_Print_NamedConfigs()
    {
        // Informational — not a real assertion, just prints for verification
        var configs = new[]
        {
            (name: "380K Shakespeare", embed: 80, ff: 240, layers: 4, vocab: 256,  heads: 4),
            (name: "380K TinyStories", embed: 80, ff: 240, layers: 4, vocab: 1501, heads: 4),
            (name: "334K Shakespeare", embed: 88, ff: 264, layers: 4, vocab: 256,  heads: 4),
            (name: "~1M TinyStories",  embed: 128, ff: 384, layers: 4, vocab: 1501, heads: 4),
        };

        foreach (var (name, embed, ff, layers, vocab, heads) in configs)
        {
            var bus = new TransformerBus(16, embed, heads, ff, layers, vocab);
            int actual   = bus.ParameterCount;
            int expected = Expected(embed, ff, layers, vocab);
            actual.Should().Be(expected);
            Console.WriteLine($"{name,-22}: {actual:N0} params");
        }
    }
}
