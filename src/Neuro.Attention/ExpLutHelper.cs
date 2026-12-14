namespace Neuro.Attention;

/// <summary>
/// Hardware-accurate LUT approximation (deterministic table lookup).
///
/// Configure(256) must be called once at startup (via [ModuleInitializer] in production).
/// All methods throw InvalidOperationException if called before Configure.
///
/// Exp:       256-entry LUT for 2^f, indexed by fractional part of x*log2e.
/// RecipSqrt: 256-entry ROM for 1/sqrt(x) seed, indexed by top 8 mantissa bits.
///            ROM populated once via Math.Sqrt. Runtime uses only array lookup + multiplies.
/// </summary>
public static class ExpLutHelper
{
    private const float Log2E = 1.44269504088896f; // log2(e)

    private static float[]? _activeLut;
    private static float[]? _recipSqrtRom;

    private static readonly Dictionary<int, float[]> _cache = new();

    /// <summary>
    /// Call once at startup. Configures exp LUT-256 and reciprocal-sqrt ROM-512.
    /// </summary>
    public static void Configure()
    {
        _activeLut    = Get(256);
        _recipSqrtRom = BuildRecipSqrtRom();
    }

    /// <summary>
    /// Returns (or builds and caches) an exp LUT of the given size.
    /// Stores 2^(i/(size-1)) for i=0..size-1. Exposed for table export.
    /// </summary>
    public static float[] Get(int size)
    {
        if (size < 2) throw new ArgumentOutOfRangeException(nameof(size), "LUT size must be >= 2.");
        lock (_cache)
        {
            if (!_cache.TryGetValue(size, out var lut))
            {
                lut = new float[size];
                for (int i = 0; i < size; i++)
                    lut[i] = MathF.Pow(2f, i / (float)(size - 1));
                _cache[size] = lut;
            }
            return lut;
        }
    }

    // Builds the 512-entry reciprocal-sqrt seed ROM once.
    // Index = (unbiasedExp_lsb << 8) | mantissa_top8
    //   lsb=0: value in [1,2)  (biased exp = 127)
    //   lsb=1: value in [2,4)  (biased exp = 128)
    // This ensures the exponent correction is always an exact power of 2.
    // Math.Sqrt called exactly 512 times here, never again at runtime.
    private static float[] BuildRecipSqrtRom()
    {
        var rom = new float[512];
        for (int i = 0; i < 512; i++)
        {
            int  expLsb = i >> 8;   // 0 or 1
            int  mant8  = i & 0xFF;
            uint bits   = (uint)((127 + expLsb) << 23) | ((uint)mant8 << 15);
            float xq    = BitConverter.Int32BitsToSingle((int)bits);
            rom[i]      = (float)(1.0 / Math.Sqrt((double)xq));
        }
        return rom;
    }

    /// <summary>
    /// Approximate exp(x) using the configured LUT.
    /// NaN or -inf input returns 0 (masked causal attention positions).
    /// </summary>
    public static float Exp(float x)
    {
        var lut = _activeLut ?? throw new InvalidOperationException("ExpLutHelper.Configure() must be called before Exp().");

        if (float.IsNaN(x) || float.IsNegativeInfinity(x)) return 0f;

        float y = x * Log2E;
        int   n = (int)MathF.Floor(y);
        float f = y - n;
        if (f < 0f) f = 0f;
        if (f > 1f) f = 1f;

        float t    = f * (lut.Length - 1);
        int   i    = (int)t;
        float frac = t - i;

        float pow2f = i >= lut.Length - 1
            ? lut[lut.Length - 1]
            : lut[i] + frac * (lut[i + 1] - lut[i]);

        return Pow2Int(n) * pow2f;
    }

    private static float Pow2Int(int n)
    {
        if (n < -126) return 0f;
        if (n >  127) return float.MaxValue;
        return BitConverter.Int32BitsToSingle((n + 127) << 23);
    }

    /// <summary>
    /// Approximate tanh(x) = (e^2x - 1)/(e^2x + 1) using the LUT exp.
    /// Clamps at +/-1 for |x| >= 4.
    /// </summary>
    public static float Tanh(float x)
    {
        if (_activeLut is null) throw new InvalidOperationException("ExpLutHelper.Configure() must be called before Tanh().");
        if (x >=  4f) return  1f;
        if (x <= -4f) return -1f;
        float e2x = Exp(2f * x);
        return (e2x - 1f) / (e2x + 1f);
    }

    /// <summary>
    /// GeLU(x) = 0.5*x*(1 + tanh(0.7978845608*(x + 0.044715*x^3)))
    /// Uses LUT tanh.
    /// </summary>
    public static float Gelu(float x)
    {
        const float C = 0.7978845608f;
        return 0.5f * x * (1f + Tanh(C * (x + 0.044715f * x * x * x)));
    }

    /// <summary>
    /// 1/sqrt(x) via 256-entry seed ROM + 2x Newton-Raphson.
    /// Seed: _recipSqrtRom[top 8 mantissa bits of normalised x] scaled for exponent.
    /// No Math.Sqrt at runtime -- only array lookup and multiplies.
    /// Each NR multiply: (float)((double)a * (double)b) -- ReferenceExactHardwareMode.
    /// Deterministic fixed-iteration FP32 square root.
    /// </summary>
    public static float RecipSqrt(float x)
    {
        var rom = _recipSqrtRom ?? throw new InvalidOperationException("ExpLutHelper.Configure() must be called before RecipSqrt().");

        uint xbits   = (uint)BitConverter.SingleToInt32Bits(x);
        int  exp8    = (int)((xbits >> 23) & 0xFF) - 127; // unbiased exponent
        int  expLsb  = exp8 & 1;                          // parity: 0=even, 1=odd
        int  mantTop = (int)((xbits >> 15) & 0xFF);       // top 8 mantissa bits

        // ROM covers [1,2) for expLsb=0 and [2,4) for expLsb=1.
        // Exponent correction: rsqrt(m * 2^e) = rom[(expLsb<<8)|mant] * 2^(-(e-expLsb)/2)
        // (e - expLsb) is always even, so the correction is an exact power of 2.
        int   romIdx  = (expLsb << 8) | mantTop;
        float r       = rom[romIdx];
        int   halfAdj = -((exp8 - expLsb) >> 1);
        r *= BitConverter.Int32BitsToSingle((halfAdj + 127) << 23);

        // 2x Newton-Raphson on original x
        float half_x = (float)(0.5 * (double)x);
        r = (float)((double)r * (1.5 - (double)half_x * (double)r * (double)r));
        r = (float)((double)r * (1.5 - (double)half_x * (double)r * (double)r));
        return r;
    }
}