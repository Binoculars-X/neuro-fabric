namespace Neuro.Infrastructure.Datasets;

/// <summary>A single labelled sample ready to feed into NeuralBus.RunForward.</summary>
public record DataSample(float[] Input, float[] Label);

/// <summary>Common interface for all dataset loaders.</summary>
public interface IDatasetLoader
{
    /// <summary>
    /// Downloads (if not cached) and loads the dataset.
    /// Returns train and test splits as flat lists of <see cref="DataSample"/>.
    /// </summary>
    Task<(List<DataSample> Train, List<DataSample> Test)> LoadAsync(
        string cacheDir, CancellationToken ct = default);
}
