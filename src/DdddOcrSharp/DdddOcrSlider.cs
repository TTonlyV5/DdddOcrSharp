using System;
using System.Collections.Generic;
using SkiaSharp;

namespace DdddOcrSharp;

/// <summary>
/// 跨平台滑块验证码匹配引擎（复刻 ddddocr 的 slide：slide_match / slide_comparison）。
/// 该 fork 的 SlideEngine 不依赖模型，使用 OpenCV 的模板匹配 / 边缘匹配 / 差分连通域，
/// 这里用纯托管实现等价逻辑（TM_CCOEFF_NORMED 模板匹配、Canny 边缘、形态学、连通域）。
/// </summary>
public sealed class DdddOcrSlider
{
    /// <summary>
    /// 滑块匹配：在背景图中定位目标块的位置，返回目标块中心 (x, y)。
    /// simple=true：灰度直接模板匹配；false：先 Canny 边缘再做模板匹配（复刻 SlideEngine.slide_match）。
    /// </summary>
    public (int X, int Y) SlideMatch(byte[] target, byte[] background, bool simple = false)
    {
        var tGray = ToGray(target);
        var bGray = ToGray(background);
        float[,] tMap, bMap;
        if (simple)
        {
            tMap = tGray; bMap = bGray;
        }
        else
        {
            tMap = ToFloat(Canny(tGray));
            bMap = ToFloat(Canny(bGray));
        }

        var (x, y) = MatchTemplate(tMap, bMap);
        int tw = tMap.GetLength(1), th = tMap.GetLength(0);
        return (x + tw / 2, y + th / 2);
    }

    /// <summary>
    /// 滑块比对：对目标图与背景图做差分，取最大连通区域中心（复刻 SlideEngine.slide_comparison）。
    /// 复刻流程：absdiff → 灰度 → 阈值(>30) → 形态学(close+open, 3×3) → 最大连通域 → 中心。
    /// </summary>
    public (int X, int Y) SlideComparison(byte[] target, byte[] background)
    {
        using var t = SKBitmap.Decode(target) ?? throw new InvalidOperationException("无法解码 target 图片");
        using var b = SKBitmap.Decode(background) ?? throw new InvalidOperationException("无法解码 background 图片");
        int h = Math.Min(t.Height, b.Height), w = Math.Min(t.Width, b.Width);

        // absdiff → 灰度
        var diff = ComputeAbsDiffGray(t, b, h, w);

        // 阈值 > 30
        var bin = new bool[h, w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                bin[y, x] = diff[y, x] > 30;

        // 形态学：先 close（膨胀+腐蚀）后 open（腐蚀+膨胀），3×3
        bin = Morphology(Morphology(bin, Dilate), Erode);   // close
        bin = Morphology(Morphology(bin, Erode), Dilate);   // open

        // 最大连通域 → 中心
        var bbox = LargestComponent(bin, h, w);
        if (bbox == null) return (w / 2, h / 2);
        return ((bbox.Value.x1 + bbox.Value.x2) / 2, (bbox.Value.y1 + bbox.Value.y2) / 2);
    }

    /// <summary>
    /// 计算两张 SKBitmap 的加权差分灰度图（复刻 cv2.absdiff + BGR2GRAY）。
    /// </summary>
    private static unsafe byte[,] ComputeAbsDiffGray(SKBitmap t, SKBitmap b, int h, int w)
    {
        byte* tPtr = (byte*)t.GetPixels().ToPointer();
        byte* bPtr = (byte*)b.GetPixels().ToPointer();
        int tStride = t.RowBytes, bStride = b.RowBytes;
        int tBpp = t.BytesPerPixel, bBpp = b.BytesPerPixel;

        // 根据 ColorType 判断 RGB 偏移（跨平台兼容 BGRA / RGBA）
        int tROff, tGOff, tBOff, bROff, bGOff, bBOff;
        if (t.ColorType == SKColorType.Bgra8888)
        { tBOff = 0; tGOff = 1; tROff = 2; }
        else
        { tROff = 0; tGOff = 1; tBOff = 2; }
        if (b.ColorType == SKColorType.Bgra8888)
        { bBOff = 0; bGOff = 1; bROff = 2; }
        else
        { bROff = 0; bGOff = 1; bBOff = 2; }

        var diff = new byte[h, w];
        for (int y = 0; y < h; y++)
        {
            int tRowOff = y * tStride, bRowOff = y * bStride;
            for (int x = 0; x < w; x++)
            {
                int tOff = tRowOff + x * tBpp, bOff = bRowOff + x * bBpp;
                int dr = Math.Abs(tPtr[tOff + tROff] - bPtr[bOff + bROff]);
                int dg = Math.Abs(tPtr[tOff + tGOff] - bPtr[bOff + bGOff]);
                int db = Math.Abs(tPtr[tOff + tBOff] - bPtr[bOff + bBOff]);
                diff[y, x] = (byte)Math.Min(255, (int)(0.299 * dr + 0.587 * dg + 0.114 * db));
            }
        }
        return diff;
    }

    // ---- 图像处理辅助 ----

    private static unsafe float[,] ToGray(byte[] imageBytes)
    {
        var bmp = SKBitmap.Decode(imageBytes)
            ?? throw new InvalidOperationException("无法解码图片");
        using (bmp)
        {
            byte* ptr = (byte*)bmp.GetPixels().ToPointer();
            int stride = bmp.RowBytes;
            int bpp = bmp.BytesPerPixel;
            int rOff, gOff, bOff;
            if (bmp.ColorType == SKColorType.Bgra8888)
            { bOff = 0; gOff = 1; rOff = 2; }
            else
            { rOff = 0; gOff = 1; bOff = 2; }

            var g = new float[bmp.Height, bmp.Width];
            for (int y = 0; y < bmp.Height; y++)
            {
                int rowOff = y * stride;
                for (int x = 0; x < bmp.Width; x++)
                {
                    int off = rowOff + x * bpp;
                    g[y, x] = 0.299f * ptr[off + rOff] + 0.587f * ptr[off + gOff] + 0.114f * ptr[off + bOff]; // 等同 OpenCV BGR2GRAY
                }
            }
            return g;
        }
    }

    private static float[,] ToFloat(byte[,] src)
    {
        int h = src.GetLength(0), w = src.GetLength(1);
        var dst = new float[h, w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                dst[y, x] = src[y, x];
        return dst;
    }

    // TM_CCOEFF_NORMED：返回最佳匹配左上角 (x, y)
    private static (int X, int Y) MatchTemplate(float[,] t, float[,] img)
    {
        int th = t.GetLength(0), tw = t.GetLength(1);
        int ih = img.GetLength(0), iw = img.GetLength(1);
        if (tw > iw || th > ih) return (0, 0);

        // 目标均值与方差
        double tSum = 0;
        for (int y = 0; y < th; y++) for (int x = 0; x < tw; x++) tSum += t[y, x];
        double tMean = tSum / (tw * th);
        double tVar = 0;
        for (int y = 0; y < th; y++) for (int x = 0; x < tw; x++) { double d = t[y, x] - tMean; tVar += d * d; }

        float best = float.MinValue;
        int bx = 0, by = 0;
        for (int y = 0; y <= ih - th; y++)
        {
            for (int x = 0; x <= iw - tw; x++)
            {
                double iSum = 0;
                for (int j = 0; j < th; j++) for (int k = 0; k < tw; k++) iSum += img[y + j, x + k];
                double iMean = iSum / (tw * th);
                double iVar = 0, num = 0;
                for (int j = 0; j < th; j++)
                    for (int k = 0; k < tw; k++)
                    {
                        double td = t[j, k] - tMean;
                        double id = img[y + j, x + k] - iMean;
                        num += td * id;
                        iVar += id * id;
                    }
                double denom = Math.Sqrt(tVar * iVar) + 1e-8;
                float r = (float)(num / denom);
                if (r > best) { best = r; bx = x; by = y; }
            }
        }
        return (bx, by);
    }

    // ---- Canny 边缘检测（复刻 cv2.Canny(low=50, high=150)）----
    private static byte[,] Canny(float[,] src)
    {
        int h = src.GetLength(0), w = src.GetLength(1);
        var gx = new float[h, w];
        var gy = new float[h, w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int xm = Math.Max(0, x - 1); int xp = Math.Min(w - 1, x + 1);
                int ym = Math.Max(0, y - 1); int yp = Math.Min(h - 1, y + 1);
                // Sobel x = [-1 0 1; -2 0 2; -1 0 1]
                gx[y, x] = (src[ym, xp] + 2 * src[y, xp] + src[yp, xp])
                         - (src[ym, xm] + 2 * src[y, xm] + src[yp, xm]);
                // Sobel y = [-1 -2 -1; 0 0 0; 1 2 1]
                gy[y, x] = (src[ym, xm] + 2 * src[ym, x] + src[ym, xp])
                         - (src[yp, xm] + 2 * src[yp, x] + src[yp, xp]);
            }

        var mag = new float[h, w];
        var ang = new float[h, w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                mag[y, x] = (float)Math.Sqrt(gx[y, x] * gx[y, x] + gy[y, x] * gy[y, x]);
                ang[y, x] = (float)(Math.Atan2(gy[y, x], gx[y, x]) * 180 / Math.PI);
                if (ang[y, x] < 0) ang[y, x] += 180;
            }

        // 非极大值抑制
        var nms = new float[h, w];
        for (int y = 1; y < h - 1; y++)
            for (int x = 1; x < w - 1; x++)
            {
                float a = ang[y, x];
                float v = mag[y, x];
                float n1, n2;
                if (a < 22.5f || a >= 157.5f) { n1 = mag[y, x - 1]; n2 = mag[y, x + 1]; }
                else if (a < 67.5f) { n1 = mag[y - 1, x + 1]; n2 = mag[y + 1, x - 1]; }
                else if (a < 112.5f) { n1 = mag[y - 1, x]; n2 = mag[y + 1, x]; }
                else { n1 = mag[y - 1, x - 1]; n2 = mag[y + 1, x + 1]; }
                nms[y, x] = (v >= n1 && v >= n2) ? v : 0;
            }

        // 双阈值 + 滞后
        const float low = 50, high = 150;
        var strong = new bool[h, w];
        var weak = new bool[h, w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                if (nms[y, x] >= high) strong[y, x] = true;
                else if (nms[y, x] >= low) weak[y, x] = true;
            }
        Hysteresis(strong, weak, h, w);

        var edge = new byte[h, w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                if (strong[y, x]) edge[y, x] = 255;
        return edge;
    }

    private static void Hysteresis(bool[,] strong, bool[,] weak, int h, int w)
    {
        var visited = new bool[h, w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                if (weak[y, x] && !visited[y, x])
                {
                    // BFS：若连通到 strong，则全部提升为 strong
                    var stack = new Stack<(int, int)>();
                    stack.Push((y, x));
                    var comp = new List<(int, int)>();
                    bool conn = false;
                    while (stack.Count > 0)
                    {
                        var (cy, cx) = stack.Pop();
                        if (visited[cy, cx]) continue;
                        visited[cy, cx] = true;
                        comp.Add((cy, cx));
                        if (strong[cy, cx]) conn = true;
                        for (int dy = -1; dy <= 1; dy++)
                            for (int dx = -1; dx <= 1; dx++)
                            {
                                int ny = cy + dy, nx = cx + dx;
                                if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
                                if (weak[ny, nx] && !visited[ny, nx]) stack.Push((ny, nx));
                            }
                    }
                    if (conn)
                        foreach (var (py, px) in comp) strong[py, px] = true;
                }
    }

    // ---- 形态学（3×3）----
    private static bool[,] Morphology(bool[,] src, Func<bool[,], int, int, bool> op)
    {
        int h = src.GetLength(0), w = src.GetLength(1);
        var dst = new bool[h, w];
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
                dst[y, x] = op(src, y, x);
        return dst;
    }

    private static bool Dilate(bool[,] m, int y, int x)
    {
        int h = m.GetLength(0), w = m.GetLength(1);
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
            {
                int ny = y + dy, nx = x + dx;
                if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
                if (m[ny, nx]) return true;
            }
        return false;
    }

    private static bool Erode(bool[,] m, int y, int x)
    {
        int h = m.GetLength(0), w = m.GetLength(1);
        for (int dy = -1; dy <= 1; dy++)
            for (int dx = -1; dx <= 1; dx++)
            {
                int ny = y + dy, nx = x + dx;
                if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
                if (!m[ny, nx]) return false;
            }
        return true;
    }

    private static (int x1, int y1, int x2, int y2)? LargestComponent(bool[,] bin, int h, int w)
    {
        var visited = new bool[h, w];
        int bestArea = -1;
        (int x1, int y1, int x2, int y2)? best = null;
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                if (!bin[y, x] || visited[y, x]) continue;
                var stack = new Stack<(int, int)>();
                stack.Push((y, x));
                int minX = x, minY = y, maxX = x, maxY = y, area = 0;
                while (stack.Count > 0)
                {
                    var (cy, cx) = stack.Pop();
                    if (visited[cy, cx]) continue;
                    visited[cy, cx] = true;
                    area++;
                    if (cx < minX) minX = cx; if (cx > maxX) maxX = cx;
                    if (cy < minY) minY = cy; if (cy > maxY) maxY = cy;
                    for (int dy = -1; dy <= 1; dy++)
                        for (int dx = -1; dx <= 1; dx++)
                        {
                            int ny = cy + dy, nx = cx + dx;
                            if (ny < 0 || ny >= h || nx < 0 || nx >= w) continue;
                            if (bin[ny, nx] && !visited[ny, nx]) stack.Push((ny, nx));
                        }
                }
                if (area > bestArea) { bestArea = area; best = (minX, minY, maxX, maxY); }
            }
        return best;
    }
}
