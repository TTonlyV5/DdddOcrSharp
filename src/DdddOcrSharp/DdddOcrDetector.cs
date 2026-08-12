using System;
using System.Collections.Generic;
using System.IO;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SkiaSharp;

namespace DdddOcrSharp;

/// <summary>
/// 跨平台目标/文本检测引擎（复刻 ddddocr 的 detection，对应 common_det.onnx）。
/// 预处理：letterbox 缩放到 416×416、灰色(114)填充、INTER_LINEAR、CHW、不除以 255（与 cv2 实现一致）。
/// 输入喂 BGR（复刻 cv2.imdecode），CHW 通道顺序 B→G→R。
/// 解码：YOLOX 风格（strides=[8,16,32]）→ xyxy → 除以缩放比 → 多类 NMS(score_thr=0.1, nms_thr=0.45) → 裁剪到原图。
/// </summary>
public sealed class DdddOcrDetector : IDisposable
{
    private readonly InferenceSession _session;
    private readonly string _inputName;
    private const int InputSize = 416;

    /// <summary>初始化目标检测引擎。</summary>
    /// <param name="modelPath">ONNX 检测模型路径（common_det.onnx）。</param>
    /// <param name="useGpu">是否启用 CUDA GPU 加速。</param>
    public DdddOcrDetector(string modelPath, bool useGpu = false)
    {
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"ddddocr 检测模型不存在: {modelPath}");

        var so = new SessionOptions();
        so.LogSeverityLevel = OrtLoggingLevel.ORT_LOGGING_LEVEL_ERROR;
        if (useGpu) so.AppendExecutionProvider_CUDA(0);
        else so.AppendExecutionProvider_CPU();
        so.GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL;

        _session = new InferenceSession(File.ReadAllBytes(modelPath), so);
        _inputName = _session.InputNames[0];
    }

    /// <summary>
    /// 检测图片中的目标框，返回 [x1, y1, x2, y2] 列表（复刻 ddddocr.detection）。
    /// </summary>
    public List<int[]> Detect(byte[] imageBytes)
    {
        if (imageBytes == null || imageBytes.Length == 0)
            throw new ArgumentException("图片数据为空", nameof(imageBytes));

        using var img = SKBitmap.Decode(imageBytes) // 复刻 cv2.imdecode
            ?? throw new InvalidOperationException("无法解码检测图片");
        int H = img.Height, W = img.Width;

        // letterbox
        float r = Math.Min((float)InputSize / H, (float)InputSize / W);
        int newW = (int)(W * r), newH = (int)(H * r);
        using var resized = img.Resize(new SKSizeI(newW, newH),
            new SKSamplingOptions(SKFilterMode.Linear)); // Triangle 双线性 ↔ Medium
        if (resized == null) throw new InvalidOperationException("检测图片 resize 失败");

        // pad 到 416×416，灰色 114
        using var padded = new SKBitmap(InputSize, InputSize, SKColorType.Bgra8888, SKAlphaType.Opaque);
        using (var canvas = new SKCanvas(padded))
        {
            canvas.Clear(new SKColor(114, 114, 114));
            canvas.DrawBitmap(resized, 0, 0);
            canvas.Flush();
        }

        // CHW 张量，不 /255（BGR 通道顺序，复刻 cv2.imdecode）
        var tensor = new DenseTensor<float>(new[] { 1, 3, InputSize, InputSize });
        FillTensorBgr(padded, tensor);

        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(_inputName, tensor) };
        using var outputs = _session.Run(inputs);
        var outVal = outputs[0].Value;
        if (outVal is not DenseTensor<float> ft)
            throw new InvalidOperationException($"检测模型输出类型不支持: {outVal?.GetType().Name}");

        int[] dims = ft.Dimensions.ToArray(); // [1, N, C]
        int n = dims[1];
        int c = dims[2];
        int numClasses = c - 5;
        if (numClasses < 1)
            throw new InvalidOperationException($"检测模型输出通道数异常: {c}");

        // 1) YOLOX demo_postprocess：生成网格与倍率
        int[] strides = { 8, 16, 32 };
        int[] hsize = { InputSize / 8, InputSize / 16, InputSize / 32 };
        int[] wsize = { InputSize / 8, InputSize / 16, InputSize / 32 };
        int total = hsize[0] * wsize[0] + hsize[1] * wsize[1] + hsize[2] * wsize[2];
        float[,] grid = new float[total, 2];
        float[] expStride = new float[total];
        int baseIdx = 0;
        for (int li = 0; li < strides.Length; li++)
        {
            int hs = hsize[li], ws = wsize[li], s = strides[li];
            for (int yy = 0; yy < hs; yy++)
                for (int xx = 0; xx < ws; xx++)
                {
                    grid[baseIdx, 0] = xx;
                    grid[baseIdx, 1] = yy;
                    expStride[baseIdx] = s;
                    baseIdx++;
                }
        }

        // 2) 解码 xywh → xyxy，并算每类分数
        var boxes = new float[n, 4];
        var scores = new float[n, numClasses];
        for (int i = 0; i < n; i++)
        {
            float px = (ft[0, i, 0] + grid[i, 0]) * expStride[i];
            float py = (ft[0, i, 1] + grid[i, 1]) * expStride[i];
            float pw = (float)Math.Exp(ft[0, i, 2]) * expStride[i];
            float ph = (float)Math.Exp(ft[0, i, 3]) * expStride[i];
            boxes[i, 0] = (px - pw / 2) / r;
            boxes[i, 1] = (py - ph / 2) / r;
            boxes[i, 2] = (px + pw / 2) / r;
            boxes[i, 3] = (py + ph / 2) / r;
            float obj = ft[0, i, 4];
            for (int cl = 0; cl < numClasses; cl++)
                scores[i, cl] = obj * ft[0, i, 5 + cl];
        }

        // 3) 多类 NMS（score_thr=0.1, nms_thr=0.45）
        var result = new List<int[]>();
        for (int cl = 0; cl < numClasses; cl++)
        {
            var clsBoxes = new List<float[]>();
            var clsScores = new List<float>();
            for (int i = 0; i < n; i++)
            {
                if (scores[i, cl] > 0.1f)
                {
                    clsBoxes.Add(new[] { boxes[i, 0], boxes[i, 1], boxes[i, 2], boxes[i, 3] });
                    clsScores.Add(scores[i, cl]);
                }
            }
            var keep = Nms(clsBoxes, clsScores, 0.45f);
            foreach (var k in keep)
            {
                var b = clsBoxes[k];
                int x1 = Clamp(b[0], W), y1 = Clamp(b[1], H);
                int x2 = Clamp(b[2], W), y2 = Clamp(b[3], H);
                result.Add(new[] { x1, y1, x2, y2 });
            }
        }
        return result;
    }

    /// <summary>填充 BGR 张量（复刻 cv2.imdecode → BGR 通道顺序）</summary>
    private static unsafe void FillTensorBgr(SKBitmap padded, DenseTensor<float> tensor)
    {
        byte* ptr = (byte*)padded.GetPixels().ToPointer();
        int stride = padded.RowBytes;
        int bpp = padded.BytesPerPixel;
        // BGRA 格式时偏移与 BGR 一致；RGBA 格式时需交换 R/B 偏移
        int bOff, gOff, rOff;
        if (padded.ColorType == SKColorType.Bgra8888)
        {
            bOff = 0; gOff = 1; rOff = 2;
        }
        else
        {
            rOff = 0; gOff = 1; bOff = 2;
        }

        for (int y = 0; y < InputSize; y++)
        {
            int rowOff = y * stride;
            for (int x = 0; x < InputSize; x++)
            {
                int off = rowOff + x * bpp;
                tensor[0, 0, y, x] = ptr[off + bOff];
                tensor[0, 1, y, x] = ptr[off + gOff];
                tensor[0, 2, y, x] = ptr[off + rOff];
            }
        }
    }

    private static int Clamp(float v, int max)
    {
        int x = (int)Math.Round(v);
        return x < 0 ? 0 : x > max ? max : x;
    }

    // 贪婪 NMS（IoU）
    private static List<int> Nms(List<float[]> boxes, List<float> scores, float iouThr)
    {
        int m = boxes.Count;
        var order = new List<int>(m);
        for (int i = 0; i < m; i++) order.Add(i);
        order.Sort((a, b) => scores[b].CompareTo(scores[a])); // 降序

        var keep = new List<int>();
        var suppressed = new bool[m];
        for (int i = 0; i < m; i++)
        {
            int idx = order[i];
            if (suppressed[idx]) continue;
            keep.Add(idx);
            var a = boxes[idx];
            float ax1 = a[0], ay1 = a[1], ax2 = a[2], ay2 = a[3];
            float aw = Math.Max(0, ax2 - ax1), ah = Math.Max(0, ay2 - ay1);
            float aArea = aw * ah;
            for (int j = i + 1; j < m; j++)
            {
                int jdx = order[j];
                if (suppressed[jdx]) continue;
                var b = boxes[jdx];
                float ix1 = Math.Max(ax1, b[0]), iy1 = Math.Max(ay1, b[1]);
                float ix2 = Math.Min(ax2, b[2]), iy2 = Math.Min(ay2, b[3]);
                float iw = Math.Max(0, ix2 - ix1), ih = Math.Max(0, iy2 - iy1);
                float inter = iw * ih;
                float bw = Math.Max(0, b[2] - b[0]), bh = Math.Max(0, b[3] - b[1]);
                float iou = inter / (aArea + bw * bh - inter + 1e-6f);
                if (iou > iouThr) suppressed[jdx] = true;
            }
        }
        return keep;
    }

    /// <summary>释放 ONNX 推理会话资源。</summary>
    public void Dispose() => _session?.Dispose();
}
