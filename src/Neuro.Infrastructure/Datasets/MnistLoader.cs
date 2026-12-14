namespace Neuro.Infrastructure.Datasets;

/// <summary>
/// Downloads and parses the MNIST handwritten digit dataset.
/// 60,000 train + 10,000 test samples · 784 float inputs (28×28) · 10 classes (digits 0–9)
///
/// Files are fetched from the mirror at https://github.com/cvdfoundation/mnist
/// (original site yann.lecun.com is unreliable). The classic IDX binary format is used.
///
/// Pixels are normalised to [0, 1] by dividing by 255.
/// </summary>
public class MnistLoader : IDatasetLoader
{
    // Reliable mirror — original yann.lecun.com has TLS issues
    private const string BaseUrl = "https://storage.googleapis.com/cvdf-datasets/mnist/";

    private static readonly (string Images, string Labels, int Count, bool IsTrain)[] Files =
    [
        ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", 60_000, true),
        ("t10k-images-idx3-ubyte.gz",  "t10k-labels-idx1-ubyte.gz",  10_000, false)
    ];

    public async Task<(List<DataSample> Train, List<DataSample> Test)> LoadAsync(
        string cacheDir, CancellationToken ct = default)
    {
        Directory.CreateDirectory(cacheDir);

        var train = new List<DataSample>();
        var test = new List<DataSample>();

        using var http = new HttpClient();

        foreach (var (imgFile, lblFile, count, isTrain) in Files)
        {
            var images = await ReadIdxImagesAsync(http, cacheDir, imgFile, count, ct);
            var labels = await ReadIdxLabelsAsync(http, cacheDir, lblFile, count, ct);

            var samples = images.Zip(labels, (img, lbl) => new DataSample(img, OneHot(lbl, 10)));
            (isTrain ? train : test).AddRange(samples);
        }

        return (train, test);
    }

    // ── IDX image file: magic 0x00000803, count, rows, cols, then raw bytes ─

    private static async Task<List<float[]>> ReadIdxImagesAsync(
        HttpClient http, string cacheDir, string fileName, int expectedCount, CancellationToken ct)
    {
        var bytes = await FetchGzipAsync(http, cacheDir, fileName, ct);

        int magic = ReadInt32BE(bytes, 0);
        if (magic != 0x803) throw new InvalidDataException($"MNIST image magic mismatch: {magic:X}");

        int count = ReadInt32BE(bytes, 4);
        int rows = ReadInt32BE(bytes, 8);
        int cols = ReadInt32BE(bytes, 12);
        int pixelsPerImage = rows * cols;

        var images = new List<float[]>(count);
        int offset = 16;
        for (int i = 0; i < count; i++)
        {
            var img = new float[pixelsPerImage];
            for (int p = 0; p < pixelsPerImage; p++)
                img[p] = bytes[offset++] / 255f;
            images.Add(img);
        }
        return images;
    }

    // ── IDX label file: magic 0x00000801, count, then byte labels ────────────

    private static async Task<List<int>> ReadIdxLabelsAsync(
        HttpClient http, string cacheDir, string fileName, int expectedCount, CancellationToken ct)
    {
        var bytes = await FetchGzipAsync(http, cacheDir, fileName, ct);

        int magic = ReadInt32BE(bytes, 0);
        if (magic != 0x801) throw new InvalidDataException($"MNIST label magic mismatch: {magic:X}");

        int count = ReadInt32BE(bytes, 4);
        var labels = new List<int>(count);
        for (int i = 0; i < count; i++)
            labels.Add(bytes[8 + i]);
        return labels;
    }

    // ── Download + gunzip, cache to disk ─────────────────────────────────────

    private static async Task<byte[]> FetchGzipAsync(
        HttpClient http, string cacheDir, string gzFileName, CancellationToken ct)
    {
        // Cache the decompressed file so we only decompress once
        var cachedPath = Path.Combine(cacheDir, gzFileName.Replace(".gz", ""));
        if (File.Exists(cachedPath))
            return await File.ReadAllBytesAsync(cachedPath, ct);

        var gzPath = Path.Combine(cacheDir, gzFileName);
        if (!File.Exists(gzPath))
        {
            var data = await http.GetByteArrayAsync(BaseUrl + gzFileName, ct);
            await File.WriteAllBytesAsync(gzPath, data, ct);
        }

        // Decompress
        await using var gzStream = new System.IO.Compression.GZipStream(
            File.OpenRead(gzPath), System.IO.Compression.CompressionMode.Decompress);
        using var ms = new MemoryStream();
        await gzStream.CopyToAsync(ms, ct);
        var raw = ms.ToArray();

        await File.WriteAllBytesAsync(cachedPath, raw, ct);
        return raw;
    }

    private static int ReadInt32BE(byte[] buf, int offset) =>
        (buf[offset] << 24) | (buf[offset + 1] << 16) | (buf[offset + 2] << 8) | buf[offset + 3];

    private static float[] OneHot(int idx, int total)
    {
        var v = new float[total]; v[idx] = 1f; return v;
    }
}
