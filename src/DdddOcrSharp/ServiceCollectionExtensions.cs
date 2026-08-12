using Microsoft.Extensions.DependencyInjection;

namespace DdddOcrSharp;

/// <summary>
/// ddddocr 识别引擎依赖注入扩展。
/// 内部持有 OnnxRuntime 推理会话，线程安全、模型加载开销大，注册为单例。
/// </summary>
public static class DdddOcrServiceCollectionExtensions
{
    /// <summary>
    /// 注册 <see cref="IDdddOcr"/> 识别引擎为单例，宿主直接 <c>services.AddDdddOcr()</c> 即可使用。
    /// </summary>
    public static IServiceCollection AddDdddOcr(this IServiceCollection services)
    {
        services.Add(ServiceDescriptor.Singleton<IDdddOcr, DdddOcr>());
        return services;
    }
}
