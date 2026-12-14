using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Neuro.Attention;

// ── DTOs (serialised to/from the JSON header) ─────────────────────────────────

public sealed record ModelConfig(
    int SeqLen, int EmbedDim, int NumHeads, int FfDim, int NumLayers, int VocabSize,
    int GlobalStep = 0,
    float InitialLr = 0f,
    float CurrentLr = 0f,
    int LrPatience  = 0,
    string LrSchedule  = "constant",
    int WarmupSteps = 0,
    int TotalSteps  = 0,
    string AppVersion = "");

public sealed record TensorEntry(string Name, int[] Shape);

public sealed record ModelManifest(
    int Version,
    ModelConfig Config,
    TensorEntry[] Tensors);

// ── File format ───────────────────────────────────────────────────────────────
//
//  ┌──────────────────────────────────────────────────────────┐
//  │  4 bytes  │  int32 LE  │  byte-length of JSON header    │
//  │  N bytes  │  UTF-8     │  ModelManifest JSON             │
//  │  M bytes  │  float32[] │  tensors in manifest order      │
//  └──────────────────────────────────────────────────────────┘
//
//  Each tensor is stored as flat row-major float32 values.
//  Shape determines how to reconstruct 1-D and 2-D arrays.
//  Loaders match tensors by Name; unknown names are skipped;
//  missing names keep their freshly-initialised values.
//
//  Version history:
//    1 — initial (GeLU feedforward, weight-tying, Pre-LN)

/// <summary>
/// Low-level read/write helpers for the .neuro named-tensor file format.
/// TransformerBus.Save / TransformerBus.Load are the public entry points.
/// </summary>
public static class NeuroFile
{
    private const int CurrentVersion = 1;

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented        = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
    };

    // ── Write ─────────────────────────────────────────────────────────────────

    /// <summary>
    /// Write a named-tensor checkpoint to <paramref name="path"/>.
    /// <paramref name="tensors"/> is a sequence of (name, float[]) pairs
    /// where the float[] is already flattened row-major and the shape
    /// is provided alongside it.
    /// </summary>
    public static void Write(
        string path,
        ModelConfig config,
        IEnumerable<(string Name, int[] Shape, float[] Data)> tensors)
    {
        var tensorList = tensors.ToList();

        var manifest = new ModelManifest(
            Version: CurrentVersion,
            Config: config,
            Tensors: tensorList.Select(t => new TensorEntry(t.Name, t.Shape)).ToArray());

        byte[] jsonBytes = Encoding.UTF8.GetBytes(
            JsonSerializer.Serialize(manifest, JsonOpts));

        using var fs = new FileStream(path, FileMode.Create, FileAccess.Write);
        using var bw = new BinaryWriter(fs, Encoding.UTF8, leaveOpen: true);

        bw.Write(jsonBytes.Length);           // 4-byte header length
        bw.Write(jsonBytes);                   // JSON manifest

        foreach (var (_, _, data) in tensorList)
            foreach (float v in data)
                bw.Write(v);
    }

    // ── Read ──────────────────────────────────────────────────────────────────

    /// <summary>
    /// Read a checkpoint. Returns the manifest and a dictionary mapping
    /// tensor name → flat float[] (row-major). Caller reconstructs arrays.
    /// </summary>
    public static (ModelManifest Manifest, Dictionary<string, float[]> Tensors) Read(string path)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read);
        using var br = new BinaryReader(fs, Encoding.UTF8, leaveOpen: true);

        int jsonLen  = br.ReadInt32();
        byte[] jsonBytes = br.ReadBytes(jsonLen);
        var manifest = JsonSerializer.Deserialize<ModelManifest>(jsonBytes, JsonOpts)
            ?? throw new InvalidDataException("Failed to parse .neuro manifest.");

        var tensors = new Dictionary<string, float[]>(StringComparer.Ordinal);
        foreach (var entry in manifest.Tensors)
        {
            int count = entry.Shape.Aggregate(1, (a, b) => a * b);
            var data  = new float[count];
            for (int i = 0; i < count; i++)
                data[i] = br.ReadSingle();
            tensors[entry.Name] = data;
        }

        return (manifest, tensors);
    }

    // ── Flatten / unflatten helpers ───────────────────────────────────────────

    public static float[] Flatten(float[,] m)
    {
        int r = m.GetLength(0), c = m.GetLength(1);
        var out_ = new float[r * c];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                out_[i * c + j] = m[i, j];
        return out_;
    }

    public static float[,] Unflatten2D(float[] data, int rows, int cols)
    {
        var m = new float[rows, cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                m[i, j] = data[i * cols + j];
        return m;
    }

    /// <summary>Try to load a named tensor into an existing 2-D array in-place.</summary>
    public static void TryLoad2D(Dictionary<string, float[]> tensors, string name, float[,] target)
    {
        if (!tensors.TryGetValue(name, out var data)) return;
        int r = target.GetLength(0), c = target.GetLength(1);
        if (data.Length != r * c) return; // shape mismatch — skip
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                target[i, j] = data[i * c + j];
    }

    /// <summary>Try to load a named tensor into an existing 1-D array in-place.</summary>
    public static void TryLoad1D(Dictionary<string, float[]> tensors, string name, float[] target)
    {
        if (!tensors.TryGetValue(name, out var data)) return;
        if (data.Length != target.Length) return; // shape mismatch — skip
        Array.Copy(data, target, data.Length);
    }
}
