# 纯 NumPy 实现 CLIP 图文检索

这个项目是把 OpenCLIP ViT-B-32 的图像塔和文本塔用 NumPy 从头搭了一遍，然后用它做了个「文字搜图 / 图片搜文字」的网页。不依赖 PyTorch，不联网，权重和 BPE 词表都在 `openclip.npz` 里，直接读进来算。

下面按实际动手的顺序记录实现过程。

## 1. 先摸清要填什么

作业给了三个空壳文件，一共 9 组 TODO、45 处空位，每个空位旁边都有 Step 注释说明这一步在算什么、形状是什么：

- `image_encoder.py`：TODO-01 ~ 06，从图片切 patch 一路到输出 512 维向量
- `text_encoder.py`：TODO-07，词向量到文本向量
- `clip.py`：TODO-08 ~ 09，相似度矩阵和对比损失

`preprocess_image.py`、`preprocess_text.py`、`helpers.py`、`test.py` 和 `openclip.npz` 是现成的，不用动。`test.py --check` 会把结果和教师的 FP32 参考逐元素比对，所以实现是否正确有很明确的标尺，不用靠猜。

## 2. 图像塔：把图片变成 50 个 token

**切 patch（TODO-01）**。224×224 的图按 32×32 切成 7×7 = 49 块，每块展平成 3×32×32 = 3072 维。这里最容易写错的是轴顺序：直接 reshape 成 `[B, 3, 7, 32, 7, 32]` 后，要 transpose 成 `(0, 2, 4, 1, 3, 5)`，让行、列排到通道前面，再合并成 `[B, 49, 3072]`。顺序弄反了，后面全对不上。

**拆多头（TODO-02）**。把 `[B, L, D]`  reshape 成 `[B, L, H, head_dim]`，再转置成 `[B, H, L, head_dim]`。图像塔 D=768、H=12，每个头 64 维；文本塔 D=512、H=8，也是 64 维，所以这两个类可以共用。

**多头注意力（TODO-03）**。一次算出 QKV：`x @ W_qkv.T + b_qkv`，沿最后一维切成三份；拆头后对 K 转置做 `Q @ K^T / sqrt(head_dim)` 得到分数；图像塔不加掩码，文本塔要加因果掩码（把 `query+1:` 之后的位置填 `-1e9`）；减最大值后 softmax，乘 V，再拼回头、过输出投影。注意 `in_proj_weight` 存的是已经按 Q/K/V 顺序拼好的矩阵，权重要转置。

**Transformer 块（TODO-04）**。标准 pre-LN 结构：先 `LN → Attention` 加残差，再 `LN → MLP(GELU)` 加残差。GELU 是课程给的精确 erf 版本，照用即可。

**拼 token 和位置编码（TODO-05）**。patch 过线性层投影到 768 维，前面拼一个可学习的 CLS token，变成 `[B, 50, 768]`，再加上位置编码。

**出口（TODO-06）**。过 12 层 Transformer 后取第 0 个 CLS token，做 post-LN、乘 `visual.proj` 映射到 512 维，最后 L2 归一化。归一化时分母加了个 `1e-12` 下限防止除零。

## 3. 文本塔：结构几乎一样，三处不同

`text_encoder.py` 直接复用图像塔里的 `LayerNorm` 和 `TransformerBlock`，只改三点：

- 12 个 block，宽度 512、8 个头，前缀是 `transformer.resblocks.*` 而不是 `visual.transformer.resblocks.*`
- 每个 block 都开 `causal=True`，让模型只能看到当前位置之前的词
- 池化不用 CLS，而是取**第一个 EOT token（id 49407）**对应的向量，过 `ln_final` 和 `text_projection` 后再 L2 归一化

EOT 的位置要按每条样本自己的 token 序列去 `np.where(row == 49407)` 找，不能写死下标，因为短句会被 padding 补齐到 77 个 token。

## 4. 检索与损失

两边的输出都是单位向量，所以 `images @ texts.T` 直接就是余弦相似度矩阵 `[N, M]`（TODO-08），拿来排序就是 Top-K 检索。

对比损失（TODO-09）先把相似度乘 `exp(logit_scale)` 放大成 logits，然后分别在「图找文」和「文找图」两个方向算交叉熵再取平均：

```
row_max = direction.max(axis=1, keepdims=True)   # 减最大值，数值稳定
shifted = direction - row_max
loss_i  = log(sum(exp(shifted))) - shifted[i, i] # 对角线是正确配对
```

减去每行最大值这一步不能省，否则 exp 容易溢出。

## 5. 验证

```bash
python -B test.py --check
```

输出：

```text
PASS: image/text embeddings agree with teacher FP32 reference
PASS: symmetric CLIP loss = 1.2921941561216954e-05
...
Passed 10/10 curated examples; 10 candidates; this is not dataset accuracy.
```

第一次跑通后主要调的就是上面提到的几个点：patch 的 transpose 轴顺序、权重矩阵要不要转置、因果掩码改的是分数而不是注意力输出、EOT  token 的索引按样本找。每次改完直接跑 `--check`，看嵌入是否还和教师参考一致，定位很快。

顺带一提，环境里自带的 Python 3.15 已经有 NumPy 和 Pillow，所以全程没装包；`test.py --text "a panda"` 和 `--image <路径>` 也能直接在命令行看检索结果。

## 6. 搭网页

模型跑通之后再接网站。环境里没有 FastAPI 和 Matplotlib，也没联网装，所以后端用标准库 `http.server` 写了个 `website/server.py`：启动时加载 `openclip.npz`，把 10 张演示图提前编码存好；收到查询后只编码一次输入，再和预计算的特征做矩阵乘法、排序，返回 JSON。前端是原生 HTML/CSS/JS，相似度柱状图直接用 SVG 画，没引任何库。

```bash
cd website && python -B server.py
# 打开 http://127.0.0.1:8000
```

文搜图输入 `a panda`，Top-1 是熊猫图，分数 **0.713**；反过来用这张图搜文字，Top-1 是对应的 caption，分数 **0.812**，和课程 PPT 里的示例一致。

网页部分后来还修了三个小问题：

1. 结果卡片里的 `image` 字段本身已经带 `images/` 前缀，拼 URL 时又加了一次，导致图片 404；
2. 点击标题一开始是跳纽约时报外链，但这个网址在国内网络会超时，改成页面内详情弹窗，展示大图、标题、caption、分数，并提供原文网址复制；
3. 浏览器缓存了旧版 `app.js`，改完看不到变化，于是服务端加了 `Cache-Control: no-store`，静态资源链接带上版本号，并在页面标题旁放了个 `v2` 小徽章方便确认。

## 7. 关于数据

`demo_data/` 里只有 10 张图、10 条案例（5 个文搜图 + 5 个图搜文共用同一批图），这是学生版刻意精简的规模，用来核对实现正确性，不能拿来当全量数据集的准确率。教师端完整版是 20,000 张图 / 100,000 条 caption。

另外 `openclip.npz` 有 613 MB，超过 GitHub 单文件 100 MB 的限制，直接 push 会被拒；要传上去得先 `git lfs track "*.npz"`，或者把权重放到 Release 里、仓库里只留代码，README 里说明怎么放回来。
