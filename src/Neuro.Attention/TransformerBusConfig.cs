namespace Neuro.Attention;

/// <summary>
/// Configuration record for constructing a <see cref="TransformerBus"/> or any subclass.
///
/// Use the config overload instead of the positional constructor to avoid
/// signature churn every time a new behaviour flag is added:
/// <code>
///   var bus = new CpuAdamTransformerBus(new TransformerBusConfig(
///       SeqLen:    4,
///       EmbedDim:  48,
///       NumHeads:  4,
///       FfDim:     144,
///       NumLayers: 4,
///       VocabSize: 256,
///       LazyAdam:  true));
/// </code>
///
/// All existing positional constructors continue to work unchanged.
/// </summary>
public sealed record TransformerBusConfig(
    int     SeqLen,
    int     EmbedDim,
    int     NumHeads,
    int     FfDim,
    int     NumLayers,
    int     VocabSize,
    Random? Rng       = null,

    // ── Behaviour flags (extend here, never touch constructors again) ────────

    /// <summary>
    /// Lazy Adam for the embedding layer: skip the Adam update for rows not
    /// visited in the current training step. Cost drops from V×D to T×D per step.
    ///
    /// Validated by <c>EmbedLazyAdamVsSoftwareTests</c> in the C# reference.
    /// Default false — standard dense Adam.
    /// </summary>
    bool LazyAdam = false)
{
    /// <summary>
    /// Build a config from a <see cref="ModelConfig"/> checkpoint record.
    /// Use in <c>Load()</c> overrides so checkpoint loading respects flags.
    /// </summary>
    public static TransformerBusConfig From(ModelConfig c, Random? rng = null,
                                            bool lazyAdam = false)
        => new(c.SeqLen, c.EmbedDim, c.NumHeads, c.FfDim, c.NumLayers, c.VocabSize,
               rng, lazyAdam);
}
