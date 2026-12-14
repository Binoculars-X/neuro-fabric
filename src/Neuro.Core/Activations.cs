namespace Neuro.Core;

/// <summary>
/// Activation functions and their derivatives used by <see cref="NeuronCore"/>.
/// ReLU is the default hidden-layer activation; Softmax/Sigmoid are used at the output layer.
/// On FPGA: implemented as combinational logic blocks alongside each DSP slice.
/// </summary>
public static class Activations
{
    /// <summary>ReLU: max(0, x). Default hidden-layer activation — simple derivative, no vanishing gradient in shallow nets.</summary>
    public static float ReLU(float x) => MathF.Max(0f, x);

    /// <summary>ReLU derivative: 1 if x > 0, else 0.</summary>
    public static float ReLUDerivative(float x) => x > 0f ? 1f : 0f;

    /// <summary>Linear (identity): f(x) = x. Used as the per-core activation when the layer applies Softmax on top (logits).</summary>
    public static float Linear(float x) => x;

    /// <summary>Linear derivative: always 1.</summary>
    public static float LinearDerivative(float x) => 1f;

    /// <summary>Sigmoid: 1 / (1 + e^-x). Used at binary output layers.</summary>
    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    /// <summary>Sigmoid derivative: s(x) * (1 - s(x)).</summary>
    public static float SigmoidDerivative(float x)
    {
        var s = Sigmoid(x);
        return s * (1f - s);
    }

    /// <summary>
    /// Softmax: e^xi / sum(e^xj). Used at multi-class output layers.
    /// Numerically stabilised by subtracting max before exponentiation.
    /// </summary>
    public static float[] Softmax(float[] x)
    {
        float max = x.Max();
        var exp = x.Select(v => MathF.Exp(v - max)).ToArray();
        float sum = exp.Sum();
        return exp.Select(v => v / sum).ToArray();
    }
}
