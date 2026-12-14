using System.Runtime.CompilerServices;
using Neuro.Attention;

namespace Neuro.Gpu.Tests;

internal static class TestAssemblySetup
{
    [ModuleInitializer]
    public static void Initialize() => ExpLutHelper.Configure();
}
