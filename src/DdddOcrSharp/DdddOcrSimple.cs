using System;
using System.Collections.Generic;
using System.IO;

namespace DdddOcrSharp;

/// <summary>
/// ddddocr 便捷包装类，提供开箱即用的验证码识别能力。
/// 内部自动管理模型加载与资源释放，支持 <c>using</c> 语句。
/// </summary>
/// <remarks>
/// <para>默认使用 <c>common.onnx</c>（beta 模型），模型文件需放在 <c>onnxs/</c> 目录下。</para>
/// <para>线程安全，推荐注册为单例或使用 <c>using</c> 局部变量。</para>
/// </remarks>
/// <example>
/// <code>
/// // 方式一：using 自动释放
/// using var ocr = new DdddOcrSimple();
/// string result = ocr.Recognize("captcha.png");
/// Console.WriteLine(result);
///
/// // 方式二：从字节数组识别
/// byte[] imageBytes = File.ReadAllBytes("captcha.png");
/// string result2 = ocr.Recognize(imageBytes);
///
/// // 方式三：带置信度
/// var detail = ocr.RecognizeDetail("captcha.png");
/// Console.WriteLine($"结果: {detail.Predictions}, 置信度: {detail.Probability:P2}");
/// </code>
/// </example>
public sealed class DdddOcrSimple : IDisposable
{
    private readonly DdddOcr _ocr;
    private bool _disposed;

    /// <summary>
    /// 初始化 ddddocr 识别器。
    /// </summary>
    /// <param name="modelDir">模型目录路径，默认 <c>onnxs/</c>（相对于程序基目录）。</param>
    /// <param name="useOldModel">是否使用旧版模型 <c>common_old.onnx</c>。</param>
    public DdddOcrSimple(string? modelDir = null, bool useOldModel = false)
    {
        _ocr = new DdddOcr(ocr: true, det: false, old: useOldModel, modelDir: modelDir);
    }

    /// <summary>
    /// 从图片文件路径识别验证码文本。
    /// </summary>
    /// <param name="imagePath">图片文件路径（支持 png/jpg/bmp 等常见格式）。</param>
    /// <returns>识别出的验证码文本。</returns>
    /// <exception cref="FileNotFoundException">图片文件不存在。</exception>
    public string Recognize(string imagePath)
    {
        if (!File.Exists(imagePath))
            throw new FileNotFoundException($"图片文件不存在: {imagePath}");
        return _ocr.Classification(File.ReadAllBytes(imagePath));
    }

    /// <summary>
    /// 从图片字节数组识别验证码文本。
    /// </summary>
    /// <param name="imageBytes">图片字节数据。</param>
    /// <param name="pngFix">是否修复 PNG 透明背景（透明区域置为白色）。</param>
    /// <returns>识别出的验证码文本。</returns>
    public string Recognize(byte[] imageBytes, bool pngFix = false)
        => _ocr.Classification(imageBytes, pngFix: pngFix);

    /// <summary>
    /// 从图片文件路径识别验证码文本，并返回置信度。
    /// </summary>
    /// <param name="imagePath">图片文件路径。</param>
    /// <returns>包含识别文本和置信度的结果。</returns>
    public DdddOcrEngine.ClassificationResult RecognizeDetail(string imagePath)
    {
        if (!File.Exists(imagePath))
            throw new FileNotFoundException($"图片文件不存在: {imagePath}");
        return _ocr.ClassificationDetail(File.ReadAllBytes(imagePath));
    }

    /// <summary>
    /// 从图片字节数组识别验证码文本，并返回置信度。
    /// </summary>
    /// <param name="imageBytes">图片字节数据。</param>
    /// <param name="pngFix">是否修复 PNG 透明背景。</param>
    /// <returns>包含识别文本和置信度的结果。</returns>
    public DdddOcrEngine.ClassificationResult RecognizeDetail(byte[] imageBytes, bool pngFix = false)
        => _ocr.ClassificationDetail(imageBytes, pngFix: pngFix);

    /// <summary>
    /// 带颜色过滤的识别（适用于干扰线/背景色干扰的验证码）。
    /// </summary>
    /// <param name="imagePath">图片文件路径。</param>
    /// <param name="filterColors">要保留的颜色名称（如 red, blue, black），其余置白。</param>
    /// <returns>识别出的验证码文本。</returns>
    public string RecognizeWithColorFilter(string imagePath, params string[] filterColors)
    {
        if (!File.Exists(imagePath))
            throw new FileNotFoundException($"图片文件不存在: {imagePath}");
        return _ocr.Classification(File.ReadAllBytes(imagePath), colorFilterColors: filterColors);
    }

    /// <summary>
    /// 带颜色过滤的识别（字节数组版本）。
    /// </summary>
    public string RecognizeWithColorFilter(byte[] imageBytes, params string[] filterColors)
        => _ocr.Classification(imageBytes, colorFilterColors: filterColors);

    /// <summary>
    /// 限制识别字符集，只识别指定范围内的字符，提高准确率。
    /// <para>例如：已知验证码只有数字，调用 <c>SetRanges("0123456789")</c>。</para>
    /// </summary>
    public void SetRanges(string range)
        => _ocr.SetRanges(range);

    /// <summary>
    /// 限制识别字符集为字符集前 N 个字符。
    /// </summary>
    public void SetRanges(int index)
        => _ocr.SetRanges(index);

    /// <summary>
    /// 清除字符集限制，恢复识别全部字符。
    /// </summary>
    public void ClearRanges()
        => _ocr.ClearRanges();

    /// <summary>
    /// 释放 OCR 引擎资源。
    /// </summary>
    public void Dispose()
    {
        if (_disposed) return;
        _ocr?.Dispose();
        _disposed = true;
    }
}