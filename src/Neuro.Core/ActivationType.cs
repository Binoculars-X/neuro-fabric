namespace Neuro.Core;

/// <summary>
/// Selects the activation function applied by a neuron core or layer.
/// ReLU and Sigmoid are per-core scalar activations (used in NeuronCore).
/// Softmax is a per-layer vector activation (applied by NeuronLayer after all cores fire).
/// </summary>
public enum ActivationType
{
    /// <summary>max(0, x) — default hidden-layer activation.</summary>
    ReLU,

    /// <summary>Identity / no activation: f(x) = x. Used as the per-core activation when the layer applies Softmax on top.</summary>
    Linear,

    /// <summary>1 / (1 + e^-x) — binary output layer activation.</summary>
    Sigmoid,

    /// <summary>e^xi / sum(e^xj) — multi-class output layer activation. Applied at layer level, not per-core.</summary>
    Softmax
}
