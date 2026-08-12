using System;
using System.Collections.Generic;
using SkiaSharp;

namespace DdddOcrSharp;

/// <summary>
/// HSV 颜色范围（采用 OpenCV 8-bit 量纲：H∈[0,180]，S,V∈[0,255]），与 ddddocr 的 ColorFilter 预设一致。
/// </summary>
public readonly struct HsvRange
{
    /// <summary>色调最小值（OpenCV 8-bit 量纲：0-180）。</summary>
    public byte HMin { get; }
    /// <summary>饱和度最小值（0-255）。</summary>
    public byte SMin { get; }
    /// <summary>明度最小值（0-255）。</summary>
    public byte VMin { get; }
    /// <summary>色调最大值（OpenCV 8-bit 量纲：0-180）。</summary>
    public byte HMax { get; }
    /// <summary>饱和度最大值（0-255）。</summary>
    public byte SMax { get; }
    /// <summary>明度最大值（0-255）。</summary>
    public byte VMax { get; }

    /// <summary>构造 HSV 颜色范围。</summary>
    public HsvRange(byte hMin, byte sMin, byte vMin, byte hMax, byte sMax, byte vMax)
    {
        HMin = hMin; SMin = sMin; VMin = vMin;
        HMax = hMax; SMax = sMax; VMax = vMax;
    }
}

/// <summary>
/// 复刻 ddddocr 的 ColorFilter：基于 HSV 颜色空间过滤，把非目标颜色区域置白。
/// 预设颜色取自 ddddocr preprocessing/color_filter.py 的 COLOR_PRESETS。
/// </summary>
public static class ColorFilter
{
    // 内置颜色预设（HSV，OpenCV 8-bit 量纲）
    private static readonly Dictionary<string, HsvRange[]> Presets = new(StringComparer.OrdinalIgnoreCase)
    {
        ["red"]    = new[] { new HsvRange(0, 50, 50, 10, 255, 255), new HsvRange(170, 50, 50, 180, 255, 255) },
        ["blue"]   = new[] { new HsvRange(100, 50, 50, 130, 255, 255) },
        ["green"]  = new[] { new HsvRange(40, 50, 50, 80, 255, 255) },
        ["yellow"] = new[] { new HsvRange(20, 50, 50, 40, 255, 255) },
        ["orange"] = new[] { new HsvRange(10, 50, 50, 20, 255, 255) },
        ["purple"] = new[] { new HsvRange(130, 50, 50, 170, 255, 255) },
        ["cyan"]   = new[] { new HsvRange(80, 50, 50, 100, 255, 255) },
        ["black"]  = new[] { new HsvRange(0, 0, 0, 180, 255, 50) },
        ["white"]  = new[] { new HsvRange(0, 0, 200, 180, 30, 255) },
        ["gray"]   = new[] { new HsvRange(0, 0, 50, 180, 30, 200) },
    };

    /// <summary>获取所有可用的颜色预设名称。</summary>
    public static IReadOnlyCollection<string> AvailableColors => Presets.Keys;

    /// <summary>
    /// 对图片做颜色过滤：仅保留命中的颜色，其余像素置白。返回新 SKBitmap。
    /// </summary>
    public static SKBitmap Filter(
        SKBitmap source,
        string[]? colors = null,
        HsvRange[]? customRanges = null)
    {
        var ranges = new List<HsvRange>();
        if (colors != null)
        {
            foreach (var c in colors)
            {
                if (!Presets.TryGetValue(c, out var r))
                    throw new ArgumentException(
                        $"不支持的颜色预设: {c}。可用: {string.Join(", ", AvailableColors)}");
                if (r != null) ranges.AddRange(r);
            }
        }
        if (customRanges != null) ranges.AddRange(customRanges);

        if (ranges.Count == 0)
            throw new ArgumentException("必须指定 colors 或 customRanges 之一");

        // 复制源图（通过 Canvas 绘制，保证跨平台一致的像素格式）
        var dst = new SKBitmap(source.Width, source.Height, SKColorType.Bgra8888, SKAlphaType.Opaque);
        using (var canvas = new SKCanvas(dst))
        {
            canvas.DrawBitmap(source, 0, 0);
            canvas.Flush();
        }

        unsafe
        {
            byte* ptr = (byte*)dst.GetPixels().ToPointer();
            int stride = dst.RowBytes;
            int bpp = dst.BytesPerPixel; // 已固定为 Bgra8888，bpp=4
            for (int y = 0; y < dst.Height; y++)
            {
                int rowOff = y * stride;
                for (int x = 0; x < dst.Width; x++)
                {
                    int off = rowOff + x * bpp;
                    byte b = ptr[off];     // BGRA
                    byte g = ptr[off + 1];
                    byte r = ptr[off + 2];

                    // 复刻 OpenCV：RGB→BGR 顺序传入 HSV 转换
                    RgbToHsvOpenCv(b, g, r, out byte h, out byte s, out byte v);
                    bool hit = false;
                    foreach (var range in ranges)
                    {
                        if (h >= range.HMin && h <= range.HMax &&
                            s >= range.SMin && s <= range.SMax &&
                            v >= range.VMin && v <= range.VMax) { hit = true; break; }
                    }
                    if (!hit)
                    {
                        ptr[off] = 255;     // B → 白
                        ptr[off + 1] = 255; // G → 白
                        ptr[off + 2] = 255; // R → 白
                    }
                }
            }
        }
        return dst;
    }

    // 复刻 cv2.cvtColor(RGB2BGR)+cv2.cvtColor(BGR2HSV) 的 8-bit 量纲
    private static void RgbToHsvOpenCv(byte b, byte g, byte r, out byte h, out byte s, out byte v)
    {
        float rf = r / 255f, gf = g / 255f, bf = b / 255f;
        float maxc = Math.Max(rf, Math.Max(gf, bf));
        float minc = Math.Min(rf, Math.Min(gf, bf));
        float delta = maxc - minc;

        v = (byte)Math.Round(maxc * 255f);
        s = maxc == 0 ? (byte)0 : (byte)Math.Round(delta / maxc * 255f);

        if (delta == 0)
        {
            h = 0;
            return;
        }

        float hh;
        if (maxc == rf) hh = 60f * (((gf - bf) / delta) % 6f);
        else if (maxc == gf) hh = 60f * ((bf - rf) / delta + 2f);
        else hh = 60f * ((rf - gf) / delta + 4f);
        if (hh < 0) hh += 360f;
        h = (byte)Math.Round(hh / 2f); // OpenCV 把 H 缩放到 [0,180]
    }
}
