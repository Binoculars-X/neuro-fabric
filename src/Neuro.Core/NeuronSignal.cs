namespace Neuro.Core;

/// <summary>
/// 2-bit control signal broadcast to all neuron cores simultaneously.
/// Maps to a 2-wire bus on FPGA: 00=Fwd, 01=Bwd, 10=WRead, 11=WWrite.
/// </summary>
public enum NeuronSignal
{
    Forward,      // 00 — forward inference pass
    Backward,     // 01 — backpropagation pass
    WeightRead,   // 10 — export weights from all cores
    WeightWrite   // 11 — import weights into all cores
}
