using TorchSharp;
using TorchSharp.Modules;
using static TorchSharp.torch;
using static TorchSharp.torch.nn;

namespace Neuro.Gpu.Adam;

/// <summary>
/// Token-level MoE router.  Linear projection embedDim → numExperts followed by softmax.
/// Lives on the coordinator chip; receives token embeddings and outputs per-token gate weights.
/// Trained jointly with the coordinator unembedding via the coordinator Adam optimizer.
/// </summary>
internal sealed class TorchRouterModule : Module<Tensor, Tensor>
{
    private readonly Linear _proj;

    internal TorchRouterModule(int embedDim, int numExperts) : base("router")
    {
        _proj = Linear(embedDim, numExperts, hasBias: false);
        RegisterComponents();
        this.to(CUDA);
    }

    /// <returns>Gate weights [seqLen, numExperts] (softmax-normalised over all experts)</returns>
    public override Tensor forward(Tensor x) =>
        functional.softmax(_proj.forward(x), dim: -1);

    internal IEnumerable<Parameter> GetParameters() => _proj.parameters();
}
