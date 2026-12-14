using System.Globalization;
using System.Reflection;
using CsvHelper;
using CsvHelper.Configuration;

namespace Neuro.Infrastructure.Datasets;

/// <summary>
/// Loads the IRIS dataset from an embedded resource (no network required).
/// 150 samples · 4 float inputs · 3 classes (Setosa, Versicolor, Virginica)
///
/// Split: 120 train / 30 test (stratified — 10 per class in test set).
/// Inputs are min-max normalised per feature across the full dataset.
/// </summary>
public class IrisLoader : IDatasetLoader
{
    private const string ResourceName = "Neuro.Infrastructure.Datasets.iris.data";

    private static readonly string[] Labels =
        ["Iris-setosa", "Iris-versicolor", "Iris-virginica"];

    /// <summary>
    /// Loads the dataset. <paramref name="cacheDir"/> is accepted for interface compatibility
    /// but unused — the data is embedded in the assembly.
    /// </summary>
    public Task<(List<DataSample> Train, List<DataSample> Test)> LoadAsync(
        string cacheDir, CancellationToken ct = default)
    {
        var raw = ParseEmbedded();
        var normalised = Normalise(raw);
        var result = Split(normalised);
        return Task.FromResult(result);
    }

    // ── Parse ────────────────────────────────────────────────────────────────

    private static List<(float[] Features, int Class)> ParseEmbedded()
    {
        var assembly = Assembly.GetExecutingAssembly();
        using var stream = assembly.GetManifestResourceStream(ResourceName)
            ?? throw new InvalidOperationException($"Embedded resource '{ResourceName}' not found.");

        var config = new CsvConfiguration(CultureInfo.InvariantCulture)
        {
            HasHeaderRecord = false,
            MissingFieldFound = null
        };

        var samples = new List<(float[], int)>();
        using var reader = new StreamReader(stream);
        using var csv = new CsvReader(reader, config);

        while (csv.Read())
        {
            if (!csv.TryGetField<string>(4, out var label) || string.IsNullOrWhiteSpace(label))
                continue;

            var features = new float[4];
            for (int i = 0; i < 4; i++)
                features[i] = csv.GetField<float>(i);

            int classIdx = Array.IndexOf(Labels, label.Trim());
            if (classIdx < 0) continue;

            samples.Add((features, classIdx));
        }
        return samples;
    }

    // ── Normalise (min-max per feature) ──────────────────────────────────────

    private static List<(float[] Features, int Class)> Normalise(
        List<(float[] Features, int Class)> raw)
    {
        var mins = new float[4];
        var maxs = new float[4];
        Array.Fill(mins, float.MaxValue);
        Array.Fill(maxs, float.MinValue);

        foreach (var (f, _) in raw)
            for (int i = 0; i < 4; i++)
            {
                if (f[i] < mins[i]) mins[i] = f[i];
                if (f[i] > maxs[i]) maxs[i] = f[i];
            }

        return raw.Select(s =>
        {
            var norm = new float[4];
            for (int i = 0; i < 4; i++)
                norm[i] = (maxs[i] - mins[i]) < 1e-8f
                    ? 0f
                    : (s.Features[i] - mins[i]) / (maxs[i] - mins[i]);
            return (norm, s.Class);
        }).ToList();
    }

    // ── Train / test split (stratified 80/20) ────────────────────────────────

    private static (List<DataSample> Train, List<DataSample> Test) Split(
        List<(float[] Features, int Class)> data)
    {
        var train = new List<DataSample>();
        var test = new List<DataSample>();

        foreach (var group in data.GroupBy(s => s.Class))
        {
            var items = group.ToList();
            foreach (var (f, c) in items.Take(items.Count - 10))
                train.Add(new DataSample(f, OneHot(c, Labels.Length)));
            foreach (var (f, c) in items.TakeLast(10))
                test.Add(new DataSample(f, OneHot(c, Labels.Length)));
        }
        return (train, test);
    }

    private static float[] OneHot(int idx, int total)
    {
        var v = new float[total]; v[idx] = 1f; return v;
    }
}
