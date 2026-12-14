# epdoptimize Python 封装 (`epdoptimize_py`)

通过 Python 直接调用本仓库原本的 JavaScript/WASM 算法（`dist/index.mjs`），将任意图片预处理并转换为适用于墨水屏（E-Paper / E-Ink）显示的图片。

## 特性

- **100% 复用原版 JS/WASM 算法**：通过轻量级 Node.js 二进制帧桥接（`bridge.mjs`）直接调用 `ditherImage`、`replaceColors`、`suggestCanvasProcessingOptions` 等全部原生接口，无需安装原生 `node-canvas`。
- **自定义输出分辨率**：默认 `720x480`（3.7 寸 Spectra 6），支持 `--size WxH` 或 `width`/`height` 任意指定。
- **丰富的调色盘支持**：默认 `aitjcize-spectra6`（支持 `"aitjcize spectra6"` 等别名），内置全部 15+ 种调色盘，同时支持自定义 Hex 列表或 `(color, deviceColor)` 组合调色盘。
- **多种纵横比不符预处理方式**：
  - `cover`（默认）：等比缩放填满目标画布，按 `anchor` 裁切多余部分
  - `contain`：等比缩放完整保留原图，空白区域填充 `pad_color`（支持 Hex/颜色名或 `"auto"` 自动取边缘平均色）
  - `blur_pad`：等比缩放居中保留原图，两侧/上下留白用同图放大高斯模糊填充（适合竖图放横屏相框）
  - `stretch`：直接拉伸到目标分辨率
  - `crop_only`：1:1 像素不缩放，超出裁切、不足补边
  - `fit_inside`：等比缩放到不超过目标分辨率，不添加留白边
  - 另支持 EXIF 自动旋转纠偏、`auto_rotate` 横竖屏自动旋转 90°、手动旋转、透明通道白底/自定义底色合成以及重采样算法选择。
- **双模式输出**：默认输出经 `replaceColors` 映射后的**设备原生色图**（直接用于墨水屏驱动显示），也可同时或单独输出**校准预览图**（模拟真实墨水屏发色效果）。
- **单次 & 批量高速模式**：支持上下文管理器 `with EpdOptimizer() as opt:` 复用同一个 Node.js worker 进程进行批量处理。

## 环境要求

1. **Node.js**（v18+），且已在仓库根目录构建 `dist/index.mjs`：
   ```bash
   npm install
   npm run build
   ```
2. **Python 3.10+** 与 **Pillow**：
   ```bash
   pip install Pillow
   # 或以可编辑模式安装本封装（可选，安装后可直接使用 epdoptimize-py 命令）：
   pip install -e ./python
   ```

## 命令行快速使用

无需安装也可直接运行 `python/convert.py`：

```bash
# 1. 使用默认参数（720x480, aitjcize-spectra6, fit=cover）转换单张图片
python python/convert.py input.jpg output.png

# 2. 查看全部内置调色盘
python python/convert.py --list-palettes

# 3. 指定分辨率、调色盘，并同时保存墨水屏预览图
python python/convert.py input.jpg output.png \
  --size 800x480 \
  --palette spectra6 \
  --preview-output output_preview.png

# 4. 比例不符预处理示例：
# 4a) 完整保留原图，白色留白（contain）
python python/convert.py portrait.jpg out_contain.png --fit contain --pad-color "#FFFFFF"

# 4b) 自动取原图边缘平均色留白
python python/convert.py portrait.jpg out_auto_pad.png --fit contain --pad-color auto

# 4c) 模糊背景填充（竖图适配横屏墨水屏相框）
python python/convert.py portrait.jpg out_blur.png --fit blur_pad --blur-radius 24 --blur-brightness 0.85

# 4d) 靠上裁切（拍人像时避免切掉头部）
python python/convert.py portrait.jpg out_top.png --fit cover --anchor top

# 4e) 横竖屏不符时自动顺时针旋转 90° 后再裁切
python python/convert.py portrait.jpg out_rot.png --auto-rotate cw --fit cover

# 5. 使用原版 JS 的自动推荐参数与文字/图形保护
python python/convert.py poster.png out_poster.png --auto --auto-intent readable --protect-text

# 6. 批量转换整个文件夹（自动复用 Node.js worker）
python python/convert.py ./input_images ./output_images --size 720x480 --palette aitjcize-spectra6 --fit blur_pad
```

## Python API 使用示例

```python
import sys
from pathlib import Path

# 如果未执行 `pip install -e ./python`，可将 python/ 加入 sys.path
sys.path.insert(0, str(Path("python").resolve()))

from epdoptimize_py import EpdOptimizer, convert_image, list_palettes

# 1. 最简用法（默认 720x480, aitjcize-spectra6, fit="cover"）
result = convert_image("input.jpg", "output.png")
print(result.width, result.height, result.device_colors)

# 2. 自定义分辨率、调色盘、比例预处理和 JS 抖动参数
result = convert_image(
    "portrait.jpg",
    "output_device.png",
    size=(720, 480),
    palette="aitjcize spectra6",        # 支持别名或标准名 "aitjcize-spectra6"
    fit="blur_pad",                     # cover / contain / blur_pad / stretch / crop_only / fit_inside
    anchor="center",                    # center / top / bottom / left / right / top-left / (0.5, 0.2)
    pad_color="#FFFFFF",                # contain/crop_only 使用，或传 "auto"
    blur_radius=24,
    auto_rotate="none",                 # none / cw / ccw
    processing_preset="balanced",       # balanced / dynamic / vivid / soft / grayscale / restore / posterScan
    dithering_type="errorDiffusion",    # errorDiffusion / ordered / blueNoise / riemersma / ...
    error_diffusion_matrix="floydSteinberg",
    serpentine=True,
    color_matching="lab",               # rgb / lab / chroma
    output_mode="both",                 # device / preview / both
    preview_output_path="output_preview.png",
)

# 也可以直接操作返回的 PIL.Image 对象
device_img = result.device_image
preview_img = result.preview_image

# 3. 批量转换（长驻 worker 进程，避免重复启动 Node.js）
with EpdOptimizer() as opt:
    for img_path in Path("photos").glob("*.jpg"):
        opt.convert(
            img_path,
            output_path=Path("out") / f"{img_path.stem}.png",
            size=(720, 480),
            palette="aitjcize-spectra6",
            fit="contain",
            pad_color="auto",
            auto=True,
        )

# 4. 使用自定义调色盘
result = convert_image(
    "input.jpg",
    "custom.png",
    palette=[
        {"name": "black", "color": "#111111", "deviceColor": "#000000"},
        {"name": "white", "color": "#E5E5E5", "deviceColor": "#FFFFFF"},
        {"name": "red",   "color": "#991111", "deviceColor": "#FF0000"},
    ],
)
```

## 运行测试

```bash
python -m unittest discover -s python/tests -v
```
