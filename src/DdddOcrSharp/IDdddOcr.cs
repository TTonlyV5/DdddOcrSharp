using System;
using System.Collections.Generic;

namespace DdddOcrSharp;

/// <summary>
/// ddddocr 识别引擎抽象（面向接口，便于依赖注入与单元测试 mock）。
/// 默认实现 <see cref="DdddOcr"/> 内部持有 OnnxRuntime 推理会话，线程安全，推荐注册为单例。
/// </summary>
public interface IDdddOcr : IDisposable
{
    /// <summary>识别验证码文本（复刻 ddddocr.classification）。</summary>
    string Classification(byte[] img, bool pngFix = false, bool probability = false,
        string[]? colorFilterColors = null, HsvRange[]? colorFilterCustomRanges = null);

    /// <summary>识别验证码文本并返回置信度。</summary>
    DdddOcrEngine.ClassificationResult ClassificationDetail(byte[] img, bool pngFix = false,
        string[]? colorFilterColors = null, HsvRange[]? colorFilterCustomRanges = null);

    /// <summary>限制识别字符集（复刻 ocr.set_ranges）。</summary>
    void SetRanges(string range);
    /// <summary>限制识别字符集为前 index 个字符。</summary>
    void SetRanges(int index);
    /// <summary>限制识别字符集为指定字符数组。</summary>
    void SetRanges(string[] chars);
    /// <summary>清除字符集限制。</summary>
    void ClearRanges();

    /// <summary>检测目标框（复刻 ddddocr.detection）。</summary>
    List<int[]> Detection(byte[] img);

    /// <summary>滑块匹配（复刻 ddddocr.slide_match）。</summary>
    (int X, int Y) SlideMatch(byte[] target, byte[] background, bool simple = false);

    /// <summary>滑块比对（复刻 ddddocr.slide_comparison）。</summary>
    (int X, int Y) SlideComparison(byte[] target, byte[] background);
}
