using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Neuro.Attention.Adam.BF16;

/// <summary>
/// BF16 (Brain Float 16) encode/decode helpers.
///
/// BF16 = top 16 bits of a float32:  [sign(1) | exponent(8) | mantissa(7)]
/// Encode: truncate lower 16 bits (round-to-nearest via +0x8000 before shift).
/// Decode: left-shift by 16 back to float32.
///
/// ASIC note: this is exactly the SRAM layout on the chip — each moment register
/// is a 16-bit cell. No exponent bias change needed vs float16.
/// </summary>
public static class Bf16
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort Encode(float f)
    {
        uint bits = Unsafe.As<float, uint>(ref f);
        // Round-to-nearest: add 0x8000 to round, then shift
        bits += 0x8000u;
        return (ushort)(bits >> 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Decode(ushort bf)
    {
        uint bits = (uint)bf << 16;
        return Unsafe.As<uint, float>(ref bits);
    }
}
