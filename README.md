# NumPy CLIP · 图文跨模态检索

> 用纯 NumPy 从零实现 OpenCLIP ViT-B-32 的图像编码器与文本编码器，并构建可交互的「文字搜图 / 图片搜文字」Web App。

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-only-013243)](https://numpy.org/)
[![Pillow](https://img.shields.io/badge/Pillow-10%2B-green)](https://python-pillow.org/)
[![Offline](https://img.shields.io/badge/runtime-offline-lightgrey)]()

本项目是《Python 程序设计》（深圳大学 · 人工智能学院）最终项目 P4 的完整实现：模型部分依据作业给定的 9 组 Step 注释补全 45 处空位，不依赖 PyTorch / TensorFlow / GPU，仅需 NumPy 与 Pillow 即可离线运行；在此之上搭建了一个图文互搜网站，并提供 LaTeX 实验报告。

---

## ✨ 特性

- **纯 NumPy 实现**：patch 分块、多头注意力、GELU、LayerNorm、Transformer 残差块、因果掩码、CLS / EOT 池化、L2 归一化、对称 CLIP 对比损失。
- **数值对齐教师参考**：图像/文本嵌入与教师 FP32 参考一致，10/10 精选检索案例全部命中。
- **双向检索**：文字搜图（Text → Image）与图片搜文字（Image → Text），支持上传本地图片。
- **结果可视化**：10 个候选的余弦相似度柱状图 + 结果卡片，点击卡片弹出详情窗（大图、标题、caption、分数、可复制原文网址）。
- **零 Web 框架依赖**：后端基于 Python 标准库 `http.server`，前端为原生 HTML / CSS / JS + SVG，完全离线可用。
- **附完整实验报告**：`report.tex`，按深圳大学实验报告模板编写，XeLaTeX 可直接编译。

---

## 📁 项目结构

```text
.
├── image_encoder.py          # 图像塔：patchify、多头注意力、Transformer、CLS 池化（TODO-01~06）
├── text_encoder.py           # 文本塔：因果注意力、EOT 池化（TODO-07）
├── clip.py                   # CLIP：余弦相似度、对称对比损失、排序（TODO-08~09）
├── preprocess_image.py       # 课程给定：图像预处理
├── preprocess_text.py        # 课程给定：BPE 分词
├── helpers.py                # 课程给定：数值辅助
├── test.py                   # 课程给定：自检与命令行检索入口
├── openclip.npz              # 课程给定：微调后的 OpenCLIP 权重与 BPE 词表（约 613 MB）
├── requirements.txt          # 依赖：numpy>=1.24, Pillow>=10
├── demo_data/                # 10 条精选演示案例（图片、CSV、教师参考特征、案例定义）
│   ├── images/               # 10 张演示图片
│   ├── cases.json            # gallery 与 10 个案例
│   ├── data.csv              # 源数据记录
│   └── reference.npz         # 独立教师 FP32 参考特征
├── website/                  # 图文互搜 Web App
│   ├── server.py             # 标准库 HTTP 后端，启动时加载权重并预计算图库特征
│   ├── index.html            # 页面结构
│   ├── style.css             # 样式与详情弹窗
│   └── app.js                # 检索交互、柱状图绘制、详情弹窗
├── report.tex                # 实验报告 LaTeX 源码（XeLaTeX）
├── README-course.md          # 课程原版说明
└── README.md                 # 本文档
```

> 请保持 `openclip.npz`、六个原始模块与 `helpers.py` 位于同一目录，`demo_data/` 不可拆走。

---

## 🚀 快速开始

### 1. 环境准备

需要 Python 3.9+，仅依赖 NumPy 与 Pillow，无需 GPU、无需联网：

```bash
pip install -r requirements.txt
```

### 2. 启动图文互搜网站（推荐）

```bash
cd website
python -B server.py
```

首次启动会加载约 613 MB 权重并预计算 10 张演示图片的特征，约需 3–10 秒。看到 `服务已启动：http://127.0.0.1:8000` 后，在浏览器打开：

```text
http://127.0.0.1:8000
```

服务只监听本机回环地址 `127.0.0.1`，不对外网开放。按 `Ctrl + C` 停止。

**操作示例**

1. 「文字搜图」输入 `a panda` → Top-1 命中成都大熊猫图片，相似度 **0.713**；
2. 「图片搜文字」选中该熊猫图片（或上传本地图片）→ Top-1 命中 *"In Chengdu, Finding Peace in Parks and Heat in Cuisine"*，相似度 **0.812**；
3. 点击结果卡片的图片或标题可弹出详情窗，查看大图、标题、caption、相似度与可复制的原文网址（`Esc` 或点击遮罩关闭）。

### 3. 运行作业自检

在项目根目录执行：

```bash
python -B test.py --check
```

完整输出：

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921941561216954e-05
T2I-01 PASS For Naomi Watts, Art Is Like a Tattoo. She Explains How.
T2I-02 PASS Celebrating America, Scoop by Frosty Scoop
T2I-03 PASS Was Mary Todd Lincoln Driven 'Mad' by a Vitamin Deficiency?
T2I-04 PASS Millennial Moms-to-Be Don't Hide the Bump
T2I-05 PASS Using the Airbnb Model to Protect the Environment
I2T-01 PASS The Athletic Lays Off 8 Percent of Staff
I2T-02 PASS Weekend Auto Calendar: Pebble, Pebble Everywhere
I2T-03 PASS In Chengdu, Finding Peace in Parks and Heat in Cuisine
I2T-04 PASS Met Museum Plans Michelangelo Exhibition
I2T-05 PASS Preserving the Past for Museum Visitors of the Future
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

### 4. 命令行检索

```bash
python -B test.py --text "a panda"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python -B test.py --text "a panda" --output results   # 导出检索图片与 caption
python -B test.py --interactive                        # 交互模式
```

---

## 🧠 实现概要

两侧编码器将输入映射到共享的 512 维单位向量空间，检索即矩阵乘法与排序。

| 练习组 | 关键操作 | 输入形状 | 输出形状 |
| --- | --- | --- | --- |
| TODO-01 | Patchify 分块 | `[B,3,224,224]` | `[B,49,3072]` |
| TODO-02 | 拆分注意力头 | `[B,L,D]` | `[B,H,L,64]` |
| TODO-03 | 多头注意力 | `[B,L,D]` | `[B,L,D]` |
| TODO-04 | Transformer 残差块 | `[B,L,D]` | `[B,L,D]` |
| TODO-05 | Patch 投影 + CLS + 位置 | `[B,49,3072]` | `[B,50,768]` |
| TODO-06 | 图像塔与 CLS 池化 | `[B,3,224,224]` | `[B,512]` |
| TODO-07 | 文本塔与 EOT 池化 | `[B,77]` | `[B,512]` |
| TODO-08 | 图文相似度 | `[N,512]×[512,M]` | `[N,M]` |
| TODO-09 | 对称对比损失 | `[B,B]` | 标量 |

- **图像塔**：12 层 Transformer，宽 768，12 头，无因果掩码，取第 0 个 CLS token。
- **文本塔**：12 层 Transformer，宽 512，8 头，启用因果掩码，取首个 EOT token（id 49407）。
- **相似度**：两塔输出均归一化，故 $S = I T^{\top}$ 即余弦相似度矩阵。
- **损失**：对称 CLIP 对比损失，双向交叉熵取平均，温度系数由 `logit_scale` 学习得到。

完整的维度变化、调试过程与结果分析见 [`report.tex`](report.tex)。

---

## 📊 数据说明

`demo_data/` 仅包含 **10 条精选成功案例**（5 个文搜图 + 5 个图搜文共享 10 张图片），用于离线核对实现正确性，**不代表完整数据集准确率**。课程教师端完整版为 20,000 张图片 / 100,000 条 caption。检索结果中的原文链接指向《纽约时报》，在国内网络下可能无法直接打开，因此网页采用本地详情弹窗展示信息并提供网址复制。

---

## ⚠️ 上传 GitHub 前的重要提示

`openclip.npz` 约 **613 MB**，超过 GitHub 单文件 100 MB 的硬性限制，直接 `git push` 会被拒绝。推荐二选一：

**方案 A：使用 Git LFS（推荐）**

```bash
git lfs install
git lfs track "*.npz"
git add .gitattributes openclip.npz
git commit -m "Add OpenCLIP weights via LFS"
git push
```

**方案 B：权重单独托管**

将 `openclip.npz` 放到 GitHub Release 或网盘，在 README 中给出下载地址，并把 `openclip.npz` 加入 `.gitignore`；克隆后手动下载放到项目根目录即可运行。

建议同时添加 `.gitignore`：

```text
__pycache__/
*.pyc
results/
.edge-*/
```

---

## 📄 实验报告

[`report.tex`](report.tex) 按深圳大学实验报告模板编写，涵盖实验目标、方法概述、九组 TODO 维度变化、完整检查结果、调试过程与改进方向。在 Overleaf 中新建 XeLaTeX 项目，上传该文件即可编译生成 PDF；封面中的专业、姓名、学号、实验时间、提交时间需自行填写。如需在报告中插入网页截图，将图片存为 `figs/website.png` 并取消文件中对应 `figure` 环境的注释。

---

## 🙏 致谢

- 课程：《Python 程序设计》，深圳大学人工智能学院，指导教师：舒婷
- 模型权重与预处理规范：OpenCLIP ViT-B-32（微调版，课程提供）
- 演示数据：N24News / The New York Times 图文数据子集（课程提供）
