namespace Neuro.Core;

/// <summary>
/// Loss functions and their output-layer gradients used to initiate the backward pass via <see cref="NeuralBus.RunBackward"/>.
/// </summary>
public static class LossFunctions
{
    /// <summary>
    /// Mean Squared Error: (1/N) * sum((predicted - actual)^2).
    /// Used for regression output layers.
    /// </summary>
    public static float Mse(float[] predicted, float[] actual)
    {
        if (predicted.Length != actual.Length)
            throw new ArgumentException("Array length mismatch.");
        return predicted.Zip(actual, (p, a) => (p - a) * (p - a)).Average();
    }

    /// <summary>MSE gradient: 2 * (predicted - actual) / N.</summary>
    public static float[] MseGradient(float[] predicted, float[] actual)
    {
        if (predicted.Length != actual.Length)
            throw new ArgumentException("Array length mismatch.");
        float scale = 2f / predicted.Length;
        return predicted.Zip(actual, (p, a) => scale * (p - a)).ToArray();
    }

    /// <summary>
    /// Cross-Entropy loss: -sum(actual * log(predicted)).
    /// Used with Softmax output for multi-class classification.
    /// </summary>
    public static float CrossEntropy(float[] predicted, float[] actual)
    {
        if (predicted.Length != actual.Length)
            throw new ArgumentException("Array length mismatch.");
        const float epsilon = 1e-7f;
        return -predicted.Zip(actual, (p, a) => a * MathF.Log(p + epsilon)).Sum();
    }

    /// <summary>
    /// Softmax + Cross-Entropy combined gradient: (predicted - actual).
    /// Mathematically the derivative of cross-entropy w.r.t. the logits when Softmax is the output activation.
    /// </summary>
    public static float[] SoftmaxCrossEntropyGradient(float[] predicted, float[] actual)
    {
        if (predicted.Length != actual.Length)
            throw new ArgumentException("Array length mismatch.");
        return predicted.Zip(actual, (p, a) => p - a).ToArray();
    }

    /// <summary>
    /// Binary Cross-Entropy: -(actual * log(p) + (1 - actual) * log(1 - p)).
    /// Used with Sigmoid output for binary classification.
    /// </summary>
    public static float BinaryCrossEntropy(float predicted, float actual)
    {
        const float epsilon = 1e-7f;
        return -(actual * MathF.Log(predicted + epsilon)
               + (1f - actual) * MathF.Log(1f - predicted + epsilon));
    }

    /// <summary>Binary Cross-Entropy gradient: (predicted - actual) / (predicted * (1 - predicted)).</summary>
    public static float BinaryCrossEntropyGradient(float predicted, float actual)
    {
        const float epsilon = 1e-7f;
        return (predicted - actual) / (predicted * (1f - predicted) + epsilon);
    }
}
