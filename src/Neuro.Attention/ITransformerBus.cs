namespace Neuro.Attention;

/// <summary>
/// Common contract for all transformer bus implementations (single-model and MoE).
/// Enables TrainApp and DemoApp to handle all variants through one variable.
/// </summary>
public interface ITransformerBus
{
    // ── Core ops ──────────────────────────────────────────────────────────────
    float TrainStep(int[] tokens, int[] targets, float learningRate);
    float TrainBatch(int[][] tokensBatch, int[][] targetsBatch, float lr);
    float[,] Forward(int[] tokens);
    (float Accuracy, float Loss) Evaluate(int[] tokens, int[] targets);
    int Sample(int[] tokens, Random rng, float temperature = 1.0f, int pos = -1);
    void Save(string path);

    // ── Shape ─────────────────────────────────────────────────────────────────
    int SeqLen    { get; }
    int VocabSize { get; }

    // ── Training metadata (persisted in checkpoints) ──────────────────────────
    int    GlobalStep  { get; set; }
    float  InitialLr   { get; set; }
    float  CurrentLr   { get; set; }
    int    LrPatience  { get; set; }
    string LrSchedule  { get; set; }
    int    WarmupSteps { get; set; }
    int    TotalSteps  { get; set; }
    string AppVersion  { get; set; }
}
