namespace Neuro.Core;

/// <summary>
/// Top-level controller that drives the 2-bit broadcast bus to all <see cref="NeuronLayer"/> instances.
/// Responsible for forward inference, backpropagation, and model weight serialization (save/load).
/// Maps to the FPGA bus controller that broadcasts control signals to all cores simultaneously.
/// </summary>
public class NeuralBus
{
    private readonly NeuronLayer[] _layers;

    public NeuralBus(NeuronLayer[] layers) => _layers = layers;

    /// <summary>Forward pass: drives <c>Forward</c> signal through all layers in order.</summary>
    public float[] RunForward(float[] input)
    {
        var signal = input;
        foreach (var layer in _layers)
            signal = layer.Dispatch(signal, NeuronSignal.Forward);
        return signal;
    }

    /// <summary>Backward pass: drives <c>Backward</c> signal from last layer to first.</summary>
    public void RunBackward(float[] lossGradient, float learningRate = 0.01f)
    {
        var grad = lossGradient;
        foreach (var layer in _layers.Reverse())
            grad = layer.Dispatch(null!, NeuronSignal.Backward, grad, learningRate);
    }

    /// <summary>
    /// WeightRead: collects weights from all layers → serializes to <c>byte[]</c>.
    /// On FPGA: DMA burst read from all BRAM blocks addressed by core ID.
    /// </summary>
    public byte[] ExportModel()
    {
        var all = _layers.SelectMany(l => l.DumpWeights()).ToArray();
        var bytes = new byte[all.Length * sizeof(float)];
        Buffer.BlockCopy(all, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    /// <summary>
    /// WeightWrite: deserializes <c>byte[]</c> → distributes weight slices to all layers and cores.
    /// On FPGA: DMA burst write into BRAM blocks addressed by core ID.
    /// </summary>
    public void ImportModel(byte[] data)
    {
        var all = new float[data.Length / sizeof(float)];
        Buffer.BlockCopy(data, 0, all, 0, data.Length);
        int offset = 0;
        foreach (var layer in _layers)
        {
            int count = layer.WeightCount;
            layer.LoadWeights(all.Skip(offset).Take(count).ToArray());
            offset += count;
        }
    }

    /// <summary>Writes the exported model weights to any <see cref="Stream"/> (MemoryStream, FileStream, etc.).</summary>
    public void SaveModel(Stream stream)
    {
        var bytes = ExportModel();
        stream.Write(bytes, 0, bytes.Length);
    }

    /// <summary>Reads model weights from any <see cref="Stream"/>.</summary>
    public void LoadModel(Stream stream)
    {
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        ImportModel(ms.ToArray());
    }

    /// <summary>Saves the trained model weights to a binary file.</summary>
    public void SaveModel(string path)
    {
        using var fs = File.OpenWrite(path);
        SaveModel(fs);
    }

    /// <summary>Loads model weights from a binary file into all cores.</summary>
    public void LoadModel(string path)
    {
        using var fs = File.OpenRead(path);
        LoadModel(fs);
    }
}
