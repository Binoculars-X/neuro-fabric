using System.Runtime.CompilerServices;

namespace Neuro.Attention.Tests;

internal static class TestAssemblySetup
{
    [ModuleInitializer]
    public static void Initialize() => ExpLutHelper.Configure();
}
