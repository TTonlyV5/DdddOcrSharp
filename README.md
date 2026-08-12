# DdddOcrSharp

[![NuGet](https://img.shields.io/nuget/v/DdddOcrSharp.svg)](https://www.nuget.org/packages/DdddOcrSharp)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![.NET](https://img.shields.io/badge/.NET-10.0-blueviolet.svg)](https://dotnet.microsoft.com/)

**ddddocr 的纯 C# 跨平台移植**，基于 [ONNX Runtime](https://onnxruntime.ai/) + [SkiaSharp](https://github.com/mono/SkiaSharp) 实现验证码识别、目标检测、滑块匹配，无需 Python 环境。

> 与 Python ddddocr 行为对齐，支持 Win / Linux / macOS。

---

## ✨ 功能特性

| 功能 | 对应 ddddocr API | 说明 |
|------|-----------------|------|
| 验证码识别 | `classification` | 基于 CRNN + CTC 的字符识别 |
| 目标检测 | `detection` | YOLOX 风格的目标框检测 |
| 滑块匹配 | `slide_match` | 模板匹配 / Canny 边缘匹配 |
| 滑块比对 | `slide_comparison` | 差分连通域分析 |
| 颜色过滤 | `ColorFilter` | HSV 颜色空间过滤干扰 |
| 字符集限制 | `set_ranges` | 限制识别字符范围提高准确率 |

---

## 📦 安装

```bash
dotnet add package DdddOcrSharp
```

### 依赖项

- **.NET 10.0**（或更高版本）
- **Microsoft.ML.OnnxRuntime** ≥ 1.27.1
- **SkiaSharp** ≥ 3.116.1

---

## 🚀 快速开始

### 1. 准备模型文件

将 ddddocr 的 ONNX 模型文件放入 `onnxs/` 目录：

```
onnxs/
├── common.onnx              # 分类模型（beta）
├── common_charset.json      # 字符集配置
├── common_det.onnx          # 检测模型（可选）
├── common_old.onnx          # 旧版分类模型（可选）
└── common_old_charset.json  # 旧版字符集（可选）
```

> 模型文件可从 [ddddocr](https://github.com/sml2h3/ddddocr) 项目中提取，或使用 `ddddocr` Python 包安装后复制 `*.onnx` 文件。

### 2. 最简识别

```csharp
using DdddOcrSharp;

// 一行代码完成识别
using var ocr = new DdddOcrSimple();
string result = ocr.Recognize("captcha.png");
Console.WriteLine(result);  // "aB3x"
```

### 3. 带置信度识别

```csharp
using var ocr = new DdddOcrSimple();
var detail = ocr.RecognizeDetail("captcha.png");
Console.WriteLine($"文本: {detail.Predictions}");   // "aB3x"
Console.WriteLine($"置信度: {detail.Probability:P2}"); // "87.35%"
```

### 4. 颜色过滤（干扰线/背景色）

```csharp
using var ocr = new DdddOcrSimple();
// 只保留红色文字，其余置白
string result = ocr.RecognizeWithColorFilter("captcha.png", "red");

// 可用颜色: red, blue, green, yellow, orange, purple, cyan, black, white, gray
```

### 5. 字符集限制

```csharp
using var ocr = new DdddOcrSimple();
ocr.SetRanges("0123456789");  // 限制为纯数字
string result = ocr.Recognize("captcha.png");
ocr.ClearRanges();            // 恢复全字符集
```

### 6. 完整 API（门面模式）

```csharp
using var ocr = new DdddOcr(ocr: true, det: true);

// 分类识别
byte[] img = File.ReadAllBytes("captcha.png");
string text = ocr.Classification(img);

// 目标检测
var boxes = ocr.Detection(img);
foreach (var box in boxes)
    Console.WriteLine($"[{box[0]},{box[1]},{box[2]},{box[3]}]");

// 滑块匹配
var (x, y) = ocr.SlideMatch(targetBytes, backgroundBytes, simple: true);
```

### 7. ASP.NET Core 依赖注入

```csharp
// Program.cs
builder.Services.AddDdddOcr();  // 注册为单例

// Controller
public class CaptchaController : ControllerBase
{
    private readonly IDdddOcr _ocr;
    public CaptchaController(IDdddOcr ocr) => _ocr = ocr;

    [HttpPost("recognize")]
    public IActionResult Recognize([FromForm] IFormFile file)
    {
        using var ms = new MemoryStream();
        file.CopyTo(ms);
        return Ok(new { text = _ocr.Classification(ms.ToArray()) });
    }
}
```

---

## 🏗️ 项目结构

```
DdddOcrSharp/
├── src/
│   └── DdddOcrSharp/              # 库项目
│       ├── DdddOcrSharp.csproj
│       ├── IDdddOcr.cs            # 接口定义
│       ├── DdddOcr.cs             # 门面类（组合 OCR/检测/滑块）
│       ├── DdddOcrSimple.cs       # 便捷包装类（开箱即用）
│       ├── DdddOcrEngine.cs       # 分类识别引擎（ONNX CRNN）
│       ├── DdddOcrDetector.cs     # 目标检测引擎（ONNX YOLOX）
│       ├── DdddOcrSlider.cs       # 滑块匹配引擎（纯图像处理）
│       ├── ColorFilter.cs         # 颜色过滤（HSV 空间）
│       ├── ServiceCollectionExtensions.cs # DI 扩展
│       └── onnxs/                 # 模型文件目录
│           ├── common.onnx
│           ├── common_charset.json
│           └── ...
├── samples/
│   └── DdddOcrSharp.Demo/         # 示例控制台程序
├── LICENSE
└── README.md
```

---

## 🔧 编译与运行示例

```bash
# 克隆仓库
git clone https://github.com/your-org/DdddOcrSharp.git
cd DdddOcrSharp

# 构建
dotnet build

# 运行示例
dotnet run --project samples/DdddOcrSharp.Demo
```

---

## 📊 与 Python ddddocr 对比

| 维度 | Python ddddocr | DdddOcrSharp |
|------|---------------|-------------|
| 运行环境 | Python 3.x + onnxruntime | .NET 10 + ONNX Runtime |
| 分类识别 | ✅ | ✅ |
| 目标检测 | ✅ | ✅ |
| 滑块匹配 | ✅ | ✅ |
| 颜色过滤 | ✅ | ✅ |
| 字符集限制 | ✅ | ✅ |
| 部署方式 | pip install | NuGet / 项目引用 |
| 跨平台 | ✅ | ✅ |
| 纯托管 | 否（依赖 Python） | 是（纯 C#） |

---

## ⚠️ 注意事项

1. **模型文件较大**（约 50-90 MB），请勿提交到 Git 仓库（已在 `.gitignore` 中排除 `.onnx` 文件）
2. **字符集文件必须与模型配套**：`common.onnx` ↔ `common_charset.json`，`common_old.onnx` ↔ `common_old_charset.json`
3. **线程安全**：`DdddOcrSimple` / `DdddOcr` 内部线程安全，推荐注册为单例复用
4. **GPU 加速**：构造函数中传入 `useGpu: true` 可启用 CUDA 推理（需安装 CUDA 版 ONNX Runtime）

---

## 📄 许可证

[MIT](LICENSE) © DdddOcrSharp Contributors

---

## 🙏 致谢

- [ddddocr](https://github.com/sml2h3/ddddocr) — 原始 Python 实现
- [ONNX Runtime](https://onnxruntime.ai/) — 跨平台推理引擎
- [SkiaSharp](https://github.com/mono/SkiaSharp) — 跨平台 2D 图形库