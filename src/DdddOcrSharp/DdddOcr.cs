using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;

namespace DdddOcrSharp;

/// <summary>
/// ddddocr 跨平台门面（复刻 Python 的 DdddOcr 公共 API）。
/// 默认模型目录：程序基目录下的 onnxs/。
///   - ocr（默认 true）：classification，beta 模型 common.onnx（old=true 用 common_old.onnx）
///   - det（det=true）：detection，common_det.onnx
///   - slide：slide_match / slide_comparison（无需模型）
/// </summary>
public sealed class DdddOcr : IDdddOcr
{
    private readonly string _modelDir;
    private DdddOcrEngine? _ocr;
    private DdddOcrDetector? _det;
    private readonly DdddOcrSlider _slider = new();

    /// <summary>初始化 ddddocr 门面实例。</summary>
    /// <param name="ocr">启用 OCR 分类识别。</param>
    /// <param name="det">启用目标检测。</param>
    /// <param name="old">使用旧版模型 common_old.onnx。</param>
    /// <param name="beta">保留参数（与 Python ddddocr 兼容）。</param>
    /// <param name="modelDir">模型目录，默认 onnxs/。</param>
    public DdddOcr(bool ocr = true, bool det = false, bool old = false, bool beta = false,
                   string? modelDir = null)
    {
        _modelDir = modelDir ?? Path.Combine(AppContext.BaseDirectory, "onnxs");

        if (ocr)
        {
            string modelName = old ? "common_old.onnx" : "common.onnx";
            string modelPath = Path.Combine(_modelDir, modelName);
            string charsetPath = Path.Combine(_modelDir, Path.GetFileNameWithoutExtension(modelName) + "_charset.json");
            _ocr = new DdddOcrEngine(modelPath, LoadCharset(charsetPath));
        }
        if (det)
        {
            _det = new DdddOcrDetector(Path.Combine(_modelDir, "common_det.onnx"));
        }
    }

    /// <summary>识别验证码文本（复刻 ddddocr.classification）。</summary>
    public string Classification(byte[] img, bool pngFix = false, bool probability = false,
        string[]? colorFilterColors = null, HsvRange[]? colorFilterCustomRanges = null)
        => (_ocr ?? throw new InvalidOperationException("本实例未启用 ocr")).Classification(
            img, pngFix, probability, colorFilterColors, colorFilterCustomRanges).Predictions;

    /// <summary>识别验证码文本并返回置信度。</summary>
    public DdddOcrEngine.ClassificationResult ClassificationDetail(byte[] img, bool pngFix = false,
        string[]? colorFilterColors = null, HsvRange[]? colorFilterCustomRanges = null)
        => (_ocr ?? throw new InvalidOperationException("本实例未启用 ocr")).Classification(
            img, pngFix, true, colorFilterColors, colorFilterCustomRanges);

    /// <summary>限制识别字符集（复刻 ocr.set_ranges）。</summary>
    public void SetRanges(string range)
        => (_ocr ?? throw new InvalidOperationException("本实例未启用 ocr")).SetRanges(range);
    /// <summary>限制识别字符集为前 index 个字符。</summary>
    public void SetRanges(int index)
        => (_ocr ?? throw new InvalidOperationException("本实例未启用 ocr")).SetRanges(index);
    /// <summary>限制识别字符集为指定字符数组。</summary>
    public void SetRanges(string[] chars)
        => (_ocr ?? throw new InvalidOperationException("本实例未启用 ocr")).SetRanges(chars);
    /// <summary>清除字符集限制，恢复识别全部字符。</summary>
    public void ClearRanges()
        => (_ocr ?? throw new InvalidOperationException("本实例未启用 ocr")).ClearRanges();

    /// <summary>检测目标框（复刻 ddddocr.detection）。</summary>
    public List<int[]> Detection(byte[] img)
        => (_det ?? throw new InvalidOperationException("本实例未启用 det")).Detect(img);

    /// <summary>滑块匹配（复刻 ddddocr.slide_match）。</summary>
    public (int X, int Y) SlideMatch(byte[] target, byte[] background, bool simple = false)
        => _slider.SlideMatch(target, background, simple);

    /// <summary>滑块比对（复刻 ddddocr.slide_comparison）。</summary>
    public (int X, int Y) SlideComparison(byte[] target, byte[] background)
        => _slider.SlideComparison(target, background);

    private static string[] LoadCharset(string path)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"字符集文件不存在: {path}");
        using var doc = JsonDocument.Parse(File.ReadAllText(path));
        var list = new List<string>();
        foreach (var el in doc.RootElement.EnumerateArray())
            list.Add(el.GetString()!);
        return list.ToArray();
    }

    /// <summary>释放 OCR 检测引擎资源。</summary>
    public void Dispose()
    {
        _ocr?.Dispose();
        _det?.Dispose();
    }
}
