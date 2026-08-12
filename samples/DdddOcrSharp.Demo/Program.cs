using System;
using System.IO;
using DdddOcrSharp;

// ============================================================
// DdddOcrSharp Demo — 验证码识别示例
// ============================================================
// 模型文件需放在项目输出目录的 onnxs/ 下
// 运行: dotnet run --project samples/DdddOcrSharp.Demo
// ============================================================

Console.WriteLine("=== DdddOcrSharp Demo ===\n");

string modelDir = Path.Combine(AppContext.BaseDirectory, "onnxs");

// 检查模型文件是否存在
if (!Directory.Exists(modelDir) || !File.Exists(Path.Combine(modelDir, "common.onnx")))
{
    Console.WriteLine($"[警告] 模型目录不存在或缺少模型文件: {modelDir}");
    Console.WriteLine("请将 ddddocr 的 onnx 模型文件放入该目录后重试。");
    Console.WriteLine("需要的文件:");
    Console.WriteLine("  - onnxs/common.onnx          (分类模型)");
    Console.WriteLine("  - onnxs/common_charset.json  (字符集)");
    Console.WriteLine("  - onnxs/common_det.onnx      (检测模型，可选)");
    Console.WriteLine("  - onnxs/common_old.onnx      (旧版模型，可选)");
    Console.WriteLine("  - onnxs/common_old_charset.json (旧版字符集，可选)");
    return;
}

// ============================================================
// 示例 1: 最简使用 — DdddOcrSimple
// ============================================================
Console.WriteLine("--- 示例 1: DdddOcrSimple 最简识别 ---");

// 请将 test.png 替换为你的验证码图片路径
string testImagePath = "test.png";
if (File.Exists(testImagePath))
{
    using var simpleOcr = new DdddOcrSimple();
    string result = simpleOcr.Recognize(testImagePath);
    Console.WriteLine($"  识别结果: {result}");
}
else
{
    Console.WriteLine($"  跳过（请将验证码图片放到 {Path.GetFullPath(testImagePath)}）");
}

// ============================================================
// 示例 2: 带置信度的识别
// ============================================================
Console.WriteLine("\n--- 示例 2: 带置信度识别 ---");

if (File.Exists(testImagePath))
{
    using var simpleOcr = new DdddOcrSimple();
    var detail = simpleOcr.RecognizeDetail(testImagePath);
    Console.WriteLine($"  识别结果: {detail.Predictions}");
    Console.WriteLine($"  置信度:   {detail.Probability:P2}");
}

// ============================================================
// 示例 3: 颜色过滤（适用于彩色干扰验证码）
// ============================================================
Console.WriteLine("\n--- 示例 3: 颜色过滤识别 ---");

if (File.Exists(testImagePath))
{
    using var simpleOcr = new DdddOcrSimple();
    // 只保留红色文字，其余置白
    string result = simpleOcr.RecognizeWithColorFilter(testImagePath, "red");
    Console.WriteLine($"  过滤红色后识别: {result}");

    // 可用颜色: red, blue, green, yellow, orange, purple, cyan, black, white, gray
    Console.WriteLine("  可用颜色预设: red, blue, green, yellow, orange, purple, cyan, black, white, gray");
}

// ============================================================
// 示例 4: 字符集限制（已知验证码只有数字）
// ============================================================
Console.WriteLine("\n--- 示例 4: 字符集限制 ---");

if (File.Exists(testImagePath))
{
    using var simpleOcr = new DdddOcrSimple();
    simpleOcr.SetRanges("0123456789");
    string result = simpleOcr.Recognize(testImagePath);
    Console.WriteLine($"  限制数字集后识别: {result}");
    simpleOcr.ClearRanges();
}

// ============================================================
// 示例 5: 完整 API — 使用 DdddOcr 门面类
// ============================================================
Console.WriteLine("\n--- 示例 5: 完整 DdddOcr API ---");

if (File.Exists(testImagePath))
{
    // 同时启用 OCR + 检测 + 滑块
    using var fullOcr = new DdddOcr(ocr: true, det: true);

    // 5.1 分类识别
    var bytes = File.ReadAllBytes(testImagePath);
    string clsResult = fullOcr.Classification(bytes);
    Console.WriteLine($"  分类识别: {clsResult}");

    // 5.2 目标检测（需要 common_det.onnx）
    try
    {
        var boxes = fullOcr.Detection(bytes);
        Console.WriteLine($"  检测到 {boxes.Count} 个目标框:");
        foreach (var box in boxes)
            Console.WriteLine($"    [{box[0]}, {box[1]}, {box[2]}, {box[3]}]");
    }
    catch (Exception ex)
    {
        Console.WriteLine($"  检测跳过: {ex.Message}");
    }
}

// ============================================================
// 示例 6: 滑块匹配（无需模型）
// ============================================================
Console.WriteLine("\n--- 示例 6: 滑块匹配（无需模型）---");

string targetPath = "target.png";
string bgPath = "background.png";
if (File.Exists(targetPath) && File.Exists(bgPath))
{
    using var slideOcr = new DdddOcr(ocr: false);
    var targetBytes = File.ReadAllBytes(targetPath);
    var bgBytes = File.ReadAllBytes(bgPath);

    // 简单模式（灰度模板匹配）
    var (x1, y1) = slideOcr.SlideMatch(targetBytes, bgBytes, simple: true);
    Console.WriteLine($"  简单匹配: x={x1}, y={y1}");

    // 标准模式（Canny 边缘 + 模板匹配）
    var (x2, y2) = slideOcr.SlideMatch(targetBytes, bgBytes, simple: false);
    Console.WriteLine($"  标准匹配: x={x2}, y={y2}");

    // 差分比对
    var (x3, y3) = slideOcr.SlideComparison(targetBytes, bgBytes);
    Console.WriteLine($"  差分比对: x={x3}, y={y3}");
}
else
{
    Console.WriteLine("  跳过（请将 target.png 和 background.png 放入当前目录）");
}

// ============================================================
// 示例 7: 依赖注入集成
// ============================================================
Console.WriteLine("\n--- 示例 7: 依赖注入（ASP.NET Core）---");
Console.WriteLine(@"
  // Program.cs / Startup.cs
  builder.Services.AddDdddOcr();  // 注册为单例

  // Controller 中使用
  public class CaptchaController : ControllerBase
  {
      private readonly IDdddOcr _ocr;
      public CaptchaController(IDdddOcr ocr) => _ocr = ocr;

      [HttpPost(""recognize"")]
      public IActionResult Recognize([FromForm] IFormFile file)
      {
          using var ms = new MemoryStream();
          file.CopyTo(ms);
          string result = _ocr.Classification(ms.ToArray());
          return Ok(new { text = result });
      }
  }
");

Console.WriteLine("\n=== Demo 完成 ===");