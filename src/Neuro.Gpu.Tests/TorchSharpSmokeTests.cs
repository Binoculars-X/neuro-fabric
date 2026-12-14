using TorchSharp;
using static TorchSharp.torch;

namespace Neuro.Gpu.Tests;

/// <summary>
/// Smoke tests to verify TorchSharp NuGet is functional and CUDA device is accessible.
/// </summary>
public class TorchSharpSmokeTests
{
    [Fact]
    public void TorchSharp_CpuTensor_BasicMatMul()
    {
        // Arrange
        var a = torch.ones(4, 4, dtype: ScalarType.Float32, device: CPU);
        var b = torch.eye(4, dtype: ScalarType.Float32, device: CPU);

        // Act
        var c = torch.matmul(a, b);

        // Assert
        Assert.Equal(new long[] { 4, 4 }, c.shape);
        Assert.Equal(1f, c[0, 0].item<float>(), precision: 5);
    }

    [Fact]
    public void TorchSharp_CudaAvailable_ReportStatus()
    {
        var available = torch.cuda.is_available();
        // Just report — don't fail if CUDA unavailable in CI
        // In your local env with RTX 4090 this should be true
        Assert.True(available, "CUDA is not available. Check NVIDIA driver and TorchSharp-cuda-windows package.");
    }

    [SkippableFact]
    public void TorchSharp_CudaTensor_BasicMatMul()
    {
        Skip.If(!torch.cuda.is_available(), "CUDA not available");

        // Arrange — 4090 has 24GB, 512×512 float32 = 1MB, no problem
        var a = torch.randn(512, 512, dtype: ScalarType.Float32, device: CUDA);
        var b = torch.randn(512, 512, dtype: ScalarType.Float32, device: CUDA);

        // Act
        var c = torch.matmul(a, b);

        // Assert
        Assert.Equal(new long[] { 512, 512 }, c.shape);
        Assert.False(float.IsNaN(c.sum().item<float>()), "Result contains NaN");
    }

    [SkippableFact]
    public void TorchSharp_CudaTensor_IsOnGpu()
    {
        Skip.If(!torch.cuda.is_available(), "CUDA not available");

        var t = torch.zeros(10, device: CUDA);
        Assert.Equal(DeviceType.CUDA, t.device_type);
    }
}
