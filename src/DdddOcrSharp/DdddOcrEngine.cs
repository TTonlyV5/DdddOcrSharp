using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;

namespace DdddOcrSharp;

/// <summary>
/// 跨平台验证码识别引擎（复刻 ddddocr 的 classification）。
/// 预处理：保持比例 resize 到高 64（LANCZOS 插值）→ 转灰度（BT.601）→ 仅 /255 归一化（与 ddddocr 默认模型一致）。
/// 推理：Microsoft.ML.OnnxRuntime（CPU，纯托管，Win/Linux/macOS 通用）。
/// 解码：对输出做 argmax（类别轴）→ CTC 贪婪折叠（去连续重复、去 blank=0）→ 按字符集映射。
/// 字符集来自与模型配套的 charset.json（顺序必须与训练一致，否则解码错位）。
/// </summary>
public sealed class DdddOcrEngine : IDisposable
{
    private readonly InferenceSession _session;
    private readonly string[] _charset;
    private readonly string _inputName;
    // null 表示使用完整字符集；否则仅这些索引参与 argmax/解码（复刻 ocr.set_ranges）
    private HashSet<int>? _validIndices;

    /// <summary>识别结果（含概率）。</summary>
    public sealed record ClassificationResult(string Predictions, double Probability);

    /// <summary>初始化分类识别引擎。</summary>
    /// <param name="modelPath">ONNX 模型文件路径。</param>
    /// <param name="charset">字符集（与模型配套）。</param>
    /// <param name="useGpu">是否启用 CUDA GPU 加速。</param>
    public DdddOcrEngine(string modelPath, string[] charset, bool useGpu = false)
    {
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ddddocr 模型文件不存在: {modelPath}");
        if (charset == null || charset.Length == 0)
            throw new InvalidOperationException(
                "字符集为空。请将 ddddocr charsets.py 的 CHARSET_BETA/CHARSET_OLD 导出为 onnxs/<model>_charset.json（JSON 字符串数组，第 0 项留空表示 blank）。");

        var so = new SessionOptions();
        so.LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR;
        if (useGpu) so.AppendExecutionProvider_CUDA(0);
        else so.AppendExecutionProvider_CPU();
        so.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

        _session = new InferenceSession(File.ReadAllBytes(modelPath), so);
        _inputName = _session.InputNames[0];
        _charset = charset;
    }

    /// <summary>
    /// 识别图片字节流中的验证码文本（复刻 ddddocr.classification）。供 Api 直接调用。
    /// </summary>
    public string Classify(byte[] imageBytes) => Classification(imageBytes).Predictions;

    /// <summary>
    /// 完整版识别：支持 png_fix（透明背景置白）、颜色过滤、概率返回、字符集范围限制。
    /// </summary>
    public ClassificationResult Classification(
        byte[] imageBytes,
        bool pngFix = false,
        bool probability = false,
        string[]? colorFilterColors = null,
        HsvRange[]? colorFilterCustomRanges = null)
    {
        if (imageBytes == null || imageBytes.Length == 0)
            throw new ArgumentException("图片数据为空", nameof(imageBytes));

        // 1) 载入（可选 png_fix：RGBA 透明区域置白，复刻 png_rgba_black_preprocess）
        using var img = LoadImage(imageBytes, pngFix);

        // 2) 可选颜色过滤（复刻 ColorFilter.filter_image）
        SKBitmap work;
        SKBitmap? filtered = null;
        if (colorFilterColors != null || colorFilterCustomRanges != null)
        {
            filtered = ColorFilter.Filter(img, colorFilterColors, colorFilterCustomRanges);
            work = filtered;
        }
        else
        {
            work = img;
        }

        try
        {
            // 3) 预处理：resize((round(w*64/h), 64), LANCZOS) 然后转灰度
            int targetH = 64;
            int targetW = Math.Max(1, (int)Math.Round(work.Width * (64.0 / work.Height)));
            // 复刻 LANCZOS 高质量缩放（SkiaSharp 3.x API）
            using var resized = work.Resize(new SKImageInfo(targetW, targetH),
                new SKSamplingOptions(SKFilterMode.Linear, SKMipmapMode.Linear));
            if (resized == null)
                throw new InvalidOperationException("图片 resize 失败");

            // 4) 张量 [1, 1, 64, W]：灰度(BT.601) + /255 一步完成
            var tensor = new DenseTensor<float>(new[] { 1, 1, targetH, targetW });
            FillTensorGray(resized, tensor, targetH, targetW);

            // 5) 推理
            var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_inputName, tensor) };
            using var outputs = _session.Run(inputs);
            var outVal = outputs[0].Value;

            if (outVal is DenseTensor<long> longTensor)
                return new ClassificationResult(Decode(longTensor.ToArray()), 1.0);

            if (outVal is DenseTensor<float> floatTensor)
                return DecodeWithProbability(floatTensor);

            throw new InvalidOperationException($"不支持的模型输出类型: {outVal?.GetType().Name}");
        }
        finally
        {
            filtered?.Dispose();
        }
    }

    /// <summary>填充灰度张量：SkiaSharp 像素 → BT.601 灰度 → /255（复刻 ddddocr Image.convert("L")）</summary>
    private static unsafe void FillTensorGray(SKBitmap bitmap, DenseTensor<float> tensor, int h, int w)
    {
        byte* ptr = (byte*)bitmap.GetPixels().ToPointer();
        int stride = bitmap.RowBytes;
        int bpp = bitmap.BytesPerPixel;
        // SkiaSharp 跨平台解码格式可能为 BGRA 或 RGBA，根据 ColorType 判断 RGB 偏移
        int rOff, gOff, bOff;
        if (bitmap.ColorType == SKColorType.Bgra8888)
        {
            bOff = 0; gOff = 1; rOff = 2; // BGRA
        }
        else
        {
            rOff = 0; gOff = 1; bOff = 2; // RGBA（Linux 等平台）
        }

        for (int y = 0; y < h; y++)
        {
            int rowOff = y * stride;
            for (int x = 0; x < w; x++)
            {
                int off = rowOff + x * bpp;
                // BT.601 灰度（与 ddddocr PIL Image.convert("L") 一致）
                float gray = 0.299f * ptr[off + rOff] + 0.587f * ptr[off + gOff] + 0.114f * ptr[off + bOff];
                tensor[0, 0, y, x] = gray / 255f;
            }
        }
    }

    /// <summary>
    /// 加载图片，可选 pngFix：将带透明通道的图片合成到白色背景（复刻 ddddocr png_rgba_black_preprocess）。
    /// 对不透明图片直接返回原始 SKBitmap。
    /// </summary>
    private static SKBitmap LoadImage(byte[] imageBytes, bool pngFix)
    {
        var bmp = SKBitmap.Decode(imageBytes)
            ?? throw new InvalidOperationException("无法解码图片数据");
        if (!pngFix || bmp.AlphaType == SKAlphaType.Opaque)
            return bmp;

        // 复刻 ddddocr png_rgba_black_preprocess：透明区域置白
        var white = new SKBitmap(bmp.Width, bmp.Height, SKColorType.Bgra8888, SKAlphaType.Opaque);
        using var canvas = new SKCanvas(white);
        canvas.Clear(SKColors.White);
        canvas.DrawBitmap(bmp, 0, 0);
        canvas.Flush();
        bmp.Dispose();
        return white;
    }

    /// <summary>限制识别字符集（复刻 ocr.set_ranges）。传 null/空清除限制。</summary>
    public void SetRanges(string charsetRange) => ApplyRange(charsetRange);
    /// <summary>限制识别字符集为前 index 个字符。</summary>
    public void SetRanges(int index) => ApplyRange(index);
    /// <summary>限制识别字符集为指定字符数组。</summary>
    public void SetRanges(string[] chars) => ApplyRange(chars);
    /// <summary>清除字符集限制。</summary>
    public void ClearRanges() => _validIndices = null;

    private void ApplyRange(object range)
    {
        var list = new List<string>();
        switch (range)
        {
            case int i:
                if (i < 0 || i >= _charset.Length)
                    throw new ArgumentOutOfRangeException(nameof(range), "索引超出字符集范围");
                foreach (var ch in _charset.Take(i + 1))
                    if (ch != null) list.Add(ch);
                break;
            case string s:
                list.AddRange(s.Where(c => c != '\0').Select(c => c.ToString()));
                break;
            case string[] arr:
                foreach (var ch in arr)
                    if (ch != null) list.Add(ch);
                break;
            default:
                throw new ArgumentException("range 必须是 int / string / string[]", nameof(range));
        }

        // 去重 + 末尾附加空白字符 ""（blank 必须保留，否则 CTC 无法输出 blank）
        list = list.Distinct().ToList();
        list.Add("");
        _validIndices = new HashSet<int>();
        foreach (var ch in list)
            if (ch == "") _validIndices.Add(0);
            else
            {
                int idx = Array.IndexOf(_charset, ch);
                if (idx >= 0) _validIndices.Add(idx);
            }
    }

    private ClassificationResult DecodeWithProbability(DenseTensor<float> tensor)
    {
        int[] dims = tensor.Dimensions.ToArray();
        if (dims.Length != 3)
            throw new InvalidOperationException($"期望输出为 3 维 [seq,*,C]，实际: {string.Join(",", dims)}");

        int cAxis = Array.IndexOf(dims, _charset.Length);
        if (cAxis < 0)
            throw new InvalidOperationException(
                $"字符集长度({_charset.Length})与模型输出类别数({dims[0]}/{dims[1]}/{dims[2]})不一致，" +
                "请使用与模型配套的 charset（common.onnx↔CHARSET_BETA，common_old.onnx↔CHARSET_OLD）。");

        int wAxis = -1, sAxis = -1;
        for (int i = 0; i < 3; i++)
        {
            if (i == cAxis) continue;
            if (dims[i] != 1) wAxis = i;
            else sAxis = i;
        }
        if (wAxis < 0) wAxis = (cAxis + 1) % 3;
        if (sAxis < 0) sAxis = (cAxis + 2) % 3;

        int w = dims[wAxis];
        int c = dims[cAxis];
        var candidates = _validIndices?.ToArray() ?? Enumerable.Range(0, c).ToArray();

        var sb = new StringBuilder(w);
        double probSum = 0;
        long last = -1;
        for (int ti = 0; ti < w; ti++)
        {
            // 取该时间步所有候选类的 logits
            var logits = new float[candidates.Length];
            for (int ci = 0; ci < candidates.Length; ci++)
                logits[ci] = Get(tensor, wAxis, sAxis, cAxis, ti, candidates[ci]);

            // softmax
            float maxL = logits.Max();
            double sum = 0;
            for (int ci = 0; ci < logits.Length; ci++) { logits[ci] = (float)Math.Exp(logits[ci] - maxL); sum += logits[ci]; }
            int best = 0; float bestP = -1;
            for (int ci = 0; ci < logits.Length; ci++)
            {
                float p = logits[ci] / (float)sum;
                if (p > bestP) { bestP = p; best = ci; }
            }

            int idx = candidates[best];
            probSum += bestP;
            if (idx == last) continue;
            last = idx;
            if (idx == 0) continue; // blank
            if (idx >= 0 && idx < _charset.Length) sb.Append(_charset[idx]);
        }

        double avgProb = w > 0 ? probSum / w : 0;
        return new ClassificationResult(sb.ToString(), avgProb);
    }

    private static float Get(DenseTensor<float> t, int wAxis, int sAxis, int cAxis, int ti, int k)
    {
        if (wAxis == 0) return sAxis == 1 ? t[ti, 0, k] : t[ti, k, 0];
        if (wAxis == 1) return sAxis == 0 ? t[0, ti, k] : t[k, ti, 0];
        return sAxis == 0 ? t[0, k, ti] : t[k, 0, ti];
    }

    private string Decode(long[] indices)
    {
        var sb = new StringBuilder(indices.Length);
        long last = -1;
        foreach (var idx in indices)
        {
            if (idx == last) continue;
            last = idx;
            if (idx == 0) continue;
            if (idx < 0 || idx >= _charset.Length) continue;
            sb.Append(_charset[idx]);
        }
        return sb.ToString();
    }

    /// <summary>释放 ONNX 推理会话资源。</summary>
    public void Dispose() => _session?.Dispose();
}
