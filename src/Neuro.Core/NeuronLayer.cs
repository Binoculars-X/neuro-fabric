namespace Neuro.Core;

/// <summary>
/// Contains N <see cref="NeuronCore"/> instances that fire concurrently on a bus signal.
/// <c>Parallel.For</c> models FPGA concurrent <c>always</c> blocks — all cores execute per clock cycle.
/// </summary>
public class NeuronLayer
{
    private readonly NeuronCore[] _cores;
    private readonly ActivationType _activation;

    /// <summary>Total weight count across all cores in this layer.</summary>
    public int WeightCount => _cores.Sum(c => c.InputCount);

    /// <param name="neuronCount">Number of parallel cores (neurons) in this layer.</param>
    /// <param name="inputsPerNeuron">Number of inputs each core receives from the previous layer.</param>
    /// <param name="activation">Activation for this layer. ReLU/Sigmoid are applied per-core; Softmax is applied across all core outputs after the parallel forward pass.</param>
    public NeuronLayer(int neuronCount, int inputsPerNeuron, ActivationType activation = ActivationType.ReLU)
    {
        _activation = activation;
        // Softmax layers: cores compute logits using Linear activation (identity).
        // Stacking ReLU under Softmax is non-standard and hurts convergence.
        var coreActivation = activation == ActivationType.Softmax ? ActivationType.Linear : activation;
        _cores = Enumerable.Range(0, neuronCount)
            .Select(_ => new NeuronCore(inputsPerNeuron, coreActivation))
            .ToArray();
    }

    /// <summary>
    /// Dispatches a bus signal to all cores.
    /// WeightRead / WeightWrite are handled at bus level (<see cref="NeuralBus"/>).
    /// </summary>
    public float[] Dispatch(float[] inputs, NeuronSignal signal,
                            float[]? gradients = null, float learningRate = 0.01f)
    {
        return signal switch
        {
            NeuronSignal.Forward => Forward(inputs),
            NeuronSignal.Backward => Backward(gradients!, learningRate),
            _ => throw new InvalidOperationException($"Signal {signal} is handled at bus level.")
        };
    }

    // All cores fire simultaneously — models FPGA parallel execution
    private float[] Forward(float[] inputs)
    {
        var outputs = new float[_cores.Length];
        Parallel.For(0, _cores.Length, i =>
            outputs[i] = _cores[i].Forward(inputs));

        // Softmax is applied across the full output vector after all cores fire
        return _activation == ActivationType.Softmax
            ? Activations.Softmax(outputs)
            : outputs;
    }

    private float[] Backward(float[] gradients, float learningRate)
    {
        var partials = new float[_cores.Length][];
        Parallel.For(0, _cores.Length, i =>
            partials[i] = _cores[i].Backward(gradients[i], learningRate));

        // Accumulate gradients across cores — pipelined adder tree on FPGA
        var gradientAccum = new float[_cores[0].InputCount];
        for (int i = 0; i < _cores.Length; i++)
            for (int j = 0; j < gradientAccum.Length; j++)
                gradientAccum[j] += partials[i][j];

        return gradientAccum;
    }

    /// <summary>WeightRead: flat dump ordered [core0_w0, core0_w1, ..., coreN_wM].</summary>
    public float[] DumpWeights() =>
        _cores.SelectMany(c => c.ReadWeights()).ToArray();

    /// <summary>WeightWrite: distributes a flat weight array back to all cores.</summary>
    public void LoadWeights(float[] flat)
    {
        int stride = flat.Length / _cores.Length;
        Parallel.For(0, _cores.Length, i =>
            _cores[i].WriteWeights(flat.Skip(i * stride).Take(stride).ToArray()));
    }
}
