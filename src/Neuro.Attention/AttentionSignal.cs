namespace Neuro.Attention;

/// <summary>
/// 3-bit bus signal for the attention pipeline.
/// Maps directly to the TransformerBus signal lines on FPGA.
/// </summary>
public enum AttentionSignal : byte
{
    Idle        = 0b000,
    Encode      = 0b001,  // embedding + positional encoding pass
    Forward     = 0b010,  // attention forward pass
    Backward    = 0b011,  // backprop pass
    WeightRead  = 0b100,  // export weights to host / Flash
    WeightWrite = 0b101,  // import weights from host / Flash
}
