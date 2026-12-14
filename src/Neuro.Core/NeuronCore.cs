namespace Neuro.Core;

/// <summary>
/// Independent parallel execution unit modelling a single FPGA DSP slice group + BRAM block.
/// Each core holds its own weights in local storage (BRAM on FPGA, array in prototype).
/// All cores in a layer fire simultaneously when the bus dispatches a signal.
/// </summary>
public class NeuronCore
{
    private readonly float[] _weights;
    private readonly ActivationType _activation;
    private float _bias;
    private float _lastZ;           // pre-activation, cached for backprop
    private float _lastOutput;      // post-activation, cached for backprop
    private float[] _lastInputs = []; // inputs cached for weight gradient: dL/dw_i = delta * x_i
    private bool _forwardCalled;

    public int InputCount => _weights.Length;

    /// <param name="inputCount">Number of inputs (weights) for this core.</param>
    /// <param name="activation">Per-core scalar activation. Use <see cref="ActivationType.ReLU"/> (hidden) or <see cref="ActivationType.Sigmoid"/> (binary output). Softmax is a layer-level activation and must not be set here.</param>
    /// <param name="seed">Optional RNG seed — provide a fixed value in tests for deterministic weights.</param>
    public NeuronCore(int inputCount, ActivationType activation = ActivationType.ReLU, int? seed = null)
    {
        if (activation == ActivationType.Softmax)
            throw new ArgumentException("Softmax is a layer-level activation. Set it on NeuronLayer, not NeuronCore.", nameof(activation));
        _activation = activation;
        var rng = seed.HasValue ? new Random(seed.Value) : new Random();

        // He initialisation: σ = sqrt(2 / n_in) — correct for ReLU networks.
        // Uniform [-1,1] produces dot products with variance ∝ n_in, saturating ReLU on large inputs (e.g. MNIST 784).
        float std = MathF.Sqrt(2f / inputCount);
        _weights = Enumerable.Range(0, inputCount)
            .Select(_ => (float)(rng.NextGaussian() * std))
            .ToArray();
        _bias = 0f;
    }

    /// <summary>Forward pass: dot(inputs, weights) + bias → activation. Caches z and output for backprop.</summary>
    public float Forward(float[] inputs)
    {
        _lastInputs = inputs;
        _lastZ = inputs.Zip(_weights, (i, w) => i * w).Sum() + _bias;
        _lastOutput = _activation switch
        {
            ActivationType.Sigmoid => Activations.Sigmoid(_lastZ),
            ActivationType.Linear => Activations.Linear(_lastZ),
            _ => Activations.ReLU(_lastZ)
        };
        _forwardCalled = true;
        return _lastOutput;
    }

    /// <summary>
    /// Backward pass: computes delta, updates weights (BRAM write on FPGA),
    /// and returns gradient to the previous layer.
    /// Must be called after at least one <see cref="Forward"/> call.
    /// </summary>
    public float[] Backward(float gradientIn, float learningRate)
    {
        if (!_forwardCalled)
            throw new InvalidOperationException("Backward called before Forward. Run a forward pass first.");
        float delta = gradientIn * _activation switch
        {
            ActivationType.Sigmoid => Activations.SigmoidDerivative(_lastZ),
            ActivationType.Linear => Activations.LinearDerivative(_lastZ),
            _ => Activations.ReLUDerivative(_lastZ)
        };
        float[] gradientOut = _weights.Select(w => w * delta).ToArray();
        for (int i = 0; i < _weights.Length; i++)
            _weights[i] -= learningRate * delta * _lastInputs[i];   // dL/dw_i = delta × x_i  (BRAM write on FPGA)
        _bias -= learningRate * delta;
        return gradientOut;
    }

    /// <summary>WeightRead signal: streams weights onto bus for model export.</summary>
    public float[] ReadWeights() => (float[])_weights.Clone();

    /// <summary>WeightWrite signal: loads a weight slice from the bus into local BRAM.</summary>
    public void WriteWeights(float[] weights)
    {
        if (weights.Length != _weights.Length)
            throw new ArgumentException("Weight count mismatch", nameof(weights));
        weights.CopyTo(_weights, 0);
    }
}
