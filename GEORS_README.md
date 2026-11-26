# 在 Sample4Geo 上训练 / 评估 GeoRS（UniGeoRS）

这套代码把 **GeoRS / UniGeoRS** 三视角数据集（卫星 satellite + 无人机 drone + 街景 street）接进
Sample4Geo，训练管线、模型、InfoNCE 损失都复用原仓库，只替换了数据读取和评估。

- 训练范式：**卫星图为锚点**（每个地点 1 张卫星图当 query，无人机 / 街景图当 gallery），
  和原仓库 University-1652 的做法一致。
- 评估范式：GeoRS 标准的 **6 个检索方向**，多正样本 `Recall@1/5/10 + AP`。

> 注意：GeoRS 没有官方 Sample4Geo 预训练权重，需要自己训练。timm 的 ImageNet 权重会在首次运行时自动下载。

---

## 1. 新增 / 修改的文件

| 文件 | 作用 |
|---|---|
| `sample4geo/dataset/geors.py` | GeoRS 训练集/评估集、6 个检索方向、数据增强 |
| `sample4geo/evaluate/geors.py` | 多正样本 R@K / AP、分块打分、特征缓存、场景相似度 |
| `train_geors.py` | 训练入口（支持命令行覆盖参数、单/多卡） |
| `eval_geors.py` | 加载 checkpoint，跑 6 个方向并打印表格 |
| `prepare_geors.py` | 数据集结构自检、统计、写 `splits/` 清单（不依赖 torch） |
| `calc_distance_geors.py` | 可选：用虚拟坐标生成 `gps_dict.pkl`（供 `--gps-sample` 使用） |
| `requirements-geors.txt` | 推荐环境版本 |
| `GEORS_README.md` | 本文档 |

原有的 CVUSA / CVACT / VIGOR / U1652 脚本没有改动。

---

## 2. 数据放置

代码期望的目录（和下载的 `GeoRS` / `GeoRS-compact-*` 完全一致，**不需要重新组织图片**）：

```
data/GeoRS/
  train/
    satellite/<scene>/<scene>s.jpg      # 每个地点恰好 1 张
    drone/<scene>/<scene>d*.jpg         # 每个地点约 90 张
    street/<scene>/<scene>t*.jpg        # 每个地点约 32 张
  test/
    query_drone/...      gallery_drone/...
    query_street/...     gallery_street/...
    query_satellite/...  gallery_satellite/...
  virtual_center_coordinates.csv        # 可选
```

在算力机上推荐用软链接，不占额外空间：

```bash
cd ~/Sample4Geo
mkdir -p data
ln -s /path/to/GeoRS-compact-1280-q90 data/GeoRS
```

`compact` 和完整版结构相同，只是卫星图是 512 中心裁剪（完整版 1024）、无人机/街景是 1280 长边。
代码统一 resize，所以**换数据集只需要改软链接指向**：

```bash
ln -sfn /path/to/GeoRS data/GeoRS
```

本 compact 版本的规模：

| split | 地点数 | 卫星 | 无人机 | 街景 |
|---|---|---|---|---|
| train | 823 | 823 | 74,606 | 26,696 |
| test query | 300 | 300 | 27,292 | 9,777 |
| test gallery | 300 | 300 | 27,290 | 9,779 |

---

## 3. 环境

先按 CUDA 版本装 PyTorch，再装其余依赖：

```bash
conda create -n sample4geo python=3.10 -y
conda activate sample4geo
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # 按你的驱动选
pip install -r requirements-geors.txt
```

`requirements-geors.txt` 里钉了 `albumentations<2`、`numpy<2`，是为了让**原仓库其他脚本**也能正常运行；
新写的 GeoRS 代码本身同时兼容 albumentations 1.x / 2.x。

---

## 4. 先做数据自检（几秒钟，不占 GPU）

```bash
python prepare_geors.py --data-folder ./data/GeoRS
```

会检查：目录是否存在、每个视角地点是否对齐、卫星是否每地点恰好 1 张、训练/测试地点有没有重叠，
并打印各视角图片数统计，最后在数据目录写 `splits/train_scenes.txt`、`splits/test_scenes.txt`、
`splits/geors_summary.json`。

如果数据集是只读挂载，加 `--no-write`：

```bash
python prepare_geors.py --data-folder ./data/GeoRS --no-write
```

预期输出（compact 版）：

```
train / satellite              823      823      1      1     1.0
train / drone                  823    74606     31    183   90.65
train / street                 823    26696     15     91   32.44
...
Validation OK.
```

---

## 5. 冒烟测试（强烈建议先跑）

目的不是精度，而是确认「读图 → transform → 训练 → 存盘 → 加载 → 评估」整条链路通。
用 `resnet18` + 224 像素 + 2 个 epoch，单卡几分钟：

```bash
python train_geors.py \
  --data-folder ./data/GeoRS \
  --model resnet18 \
  --img-size 224 \
  --batch-size 64 \
  --epochs 2 \
  --pairs-per-scene 2 \
  --eval-every 1 \
  --eval-max-per-scene 1 \
  --gpus 0 \
  --num-workers 8 \
  --output ./geors_smoke
```

然后评估：

```bash
python eval_geors.py \
  --checkpoint ./geors_smoke/resnet18/<时间>/weights_end.pth \
  --data-folder ./data/GeoRS \
  --model resnet18 \
  --img-size 224 \
  --gpus 0 \
  --batch-size 128
```

冒烟测试只看：**能否正常结束、loss 是否在下降、6 个方向是否都有数字**。此时的 AP 没有参考意义。

---

## 6. 正式训练

四卡、ConvNeXt-B、384 输入：

```bash
python train_geors.py \
  --data-folder ./data/GeoRS \
  --model convnext_base.fb_in22k_ft_in1k_384 \
  --img-size 384 \
  --batch-size 128 \
  --epochs 20 \
  --gpus 0,1,2,3 \
  --train-views drone,street \
  --pairs-per-scene 8 \
  --sim-sample \
  --eval-every 4 \
  --eval-max-per-scene 1 \
  --output ./geors_convnext
```

单卡（显存不够时把 `--batch-size` 降到 32/64）：

```bash
python train_geors.py --data-folder ./data/GeoRS \
  --model convnext_base.fb_in22k_ft_in1k_384 --img-size 384 \
  --batch-size 32 --epochs 20 --gpus 0 --train-views drone,street \
  --pairs-per-scene 8 --eval-every 4 --eval-max-per-scene 1 --output ./geors_single
```

只训「无人机 ↔ 卫星」基线（想复现 D2S / S2D 时用）：

```bash
--train-views drone
```

输出目录结构：

```
geors_convnext/convnext_base.fb_in22k_ft_in1k_384/153012/
  train.py                 # 本次运行的训练脚本副本（可复现）
  log.txt                  # 完整日志
  weights_e4_xx.xx.pth     # 验证集 mean AP 最好的 checkpoint
  last.pth                 # 每个 epoch 覆盖
  weights_end.pth          # 最后一个 epoch
```

### 关键参数说明

| 参数 | 含义 |
|---|---|
| `--batch-size` | **每批不同地点的数量**，不是图片张数；必须 ≤ 训练地点数（823），否则会被自动 clamp |
| `--pairs-per-scene` | 每个 epoch 每个地点抽多少张 gallery 图；一个 epoch 的 batch 数 ≈ `地点数 // batch-size × pairs-per-scene` |
| `--train-views` | `drone` / `street` / `drone,street`；决定哪些方向被训练 |
| `--sim-sample` | 视觉相似度硬负采样（默认开），每轮会先用卫星图算地点相似度，跨 epoch 复用 |
| `--gps-sample` | 用虚拟坐标做硬负采样（默认关；单独开启会自动关掉 `sim_sample`），见第 8 节 |
| `--img-size` | 卫星图边长；无人机 / 街景按 16:9 自动取 `img_size × 9/16` |
| `--eval-max-per-scene` | 训练中周期评估每个地点取几张图，`1` 是快速代理，`0` 是全量 |
| `--eval-every` | 每几个 epoch 评估一次 |
| `--grad-checkpointing` | 省显存（速度略降） |
| `--no-pretrained` | 不下载 ImageNet 权重（离线环境） |

---

## 7. 正式评估（6 个方向）

```bash
python eval_geors.py \
  --checkpoint ./geors_convnext/convnext_base.fb_in22k_ft_in1k_384/<时间>/weights_end.pth \
  --data-folder ./data/GeoRS \
  --model convnext_base.fb_in22k_ft_in1k_384 \
  --img-size 384 \
  --gpus 0 \
  --batch-size 128 \
  --output-json ./geors_eval.json
```

输出示例：

```
==============================================================================
direction                  R@1      R@5     R@10       AP      Q/G
------------------------------------------------------------------------------
drone->satellite          xx.xx    xx.xx    xx.xx    xx.xx   27292/300
satellite->drone          xx.xx    xx.xx    xx.xx    xx.xx   300/27290
street->satellite         xx.xx    xx.xx    xx.xx    xx.xx   9777/300
satellite->street         xx.xx    xx.xx    xx.xx    xx.xx   300/9779
drone->street             xx.xx    xx.xx    xx.xx    xx.xx   27292/9779
street->drone             xx.xx    xx.xx    xx.xx    xx.xx   9777/27290
==============================================================================
```

说明：

- **全量评估**会提约 7.4 万张图的特征（六个方向共用卫星/无人机/街景各一次前向），单卡通常几分钟，
  取决于显卡和图片解码速度。
- 只想快速看个大概：加 `--limit-per-scene 1`，每个地点只取 1 张 query 和 1 张 gallery（几十秒）。
- 只跑某个方向：`--directions "satellite->drone,drone->street"`
  注意 `>` 在 shell 里有特殊含义，**一定要加引号**；也可以写成 `satellite_to_drone` 或 `satellite2drone`。
- 指标是「地点级」的：一张 query 只要任意一张**同地点**的 gallery 图进入 top-K 就算命中。
  `drone->street` / `street->drone` 默认没有被训练，是泛化方向，数字低是正常的。

---

## 8. GPS 采样（支持，默认关闭）

GeoRS 自带 `virtual_center_coordinates.csv`。**这些是合成网格锚点，不是实测 GPS**，但采样机制
和 CVUSA 完全一致：先算两两 haversine 距离取 top-K，训练时用这份最近邻字典做 hard negative。
如果你明确要用它，按下面三步。

### 第 1 步：生成最近邻字典

```bash
python calc_distance_geors.py \
  --data-folder ./data/GeoRS \
  --topk 128 \
  --out ./data/GeoRS/gps_dict.pkl
```

- `--topk` 要 ≥ 训练时的 `--neighbour-range`（默认 128），否则可选的近邻不够；
- 加 `--only-train` 只保留训练地点（推荐，字典更小，实测 823 个地点）；
- 脚本会打印最小 / 中位 / 最大距离，方便先确认坐标结构。

### 第 2 步：训练时打开

```bash
python train_geors.py ... --gps-sample
```

- `--gps-sample` **单独使用时会自动关闭**视觉相似度采样（否则默认的 `--sim-sample` 会盖掉 GPS）；
- 如果同时显式传 `--sim-sample --gps-sample`，会打印警告并**优先使用 GPS**；
- `--gps-dict` 默认 `./data/GeoRS/gps_dict.pkl`，也可以自己指定路径。

### 第 3 步：确认日志

```
------------------------------[GPS Sampling]------------------------------
Loaded GPS dictionary: 823 scenes, 128 neighbours for the first scene
NOTE: GeoRS coordinates are VIRTUAL grid anchors, not surveyed GPS.
```

### 这份坐标的实际结构（实测）

- 训练集 823 个地点，两两距离中位数约 **3,667 km**：地点被任意分到珠海 / 洛杉矶 / 华盛顿 / 邹城
  四个区域，**跨区域距离没有意义**；
- 每个区域内部是约 1 km 间距的网格（最小间距 997.6 m）；
- 洛杉矶 / 华盛顿各 556 个地点，它们的 top-128 近邻都落在本区域内；
- 珠海只有 8 个、邹城 3 个地点，它们的 top-128 会混入 3,000+ km 外的场景。

所以 GPS 采样在这份数据上更接近「按区域分组 + 网格排序」，而不是真实地理邻近。
如果以后拿到真实经纬度，把 CSV 换成真实坐标重新生成字典即可，代码不用改。

> 目前 `--gps-sample` 和 `--sim-sample` 是二选一。CVUSA 原版是「先用 GPS 字典、第一次评估后换成
> 视觉相似度字典」，如果需要这种切换，可以在这个基础上再加。

---

## 9. 快速理解 6 个任务

| 方向 | 查询 | 候选库 | 实际含义 |
|---|---|---|---|
| `drone->satellite` | 无人机 | 300 张卫星 | 空中拍照 → 定位到地图（经典 D2S） |
| `satellite->drone` | 卫星 | ~2.7 万张无人机 | 给定区域 → 找现场空中画面 |
| `street->satellite` | 街景 | 300 张卫星 | 地面拍照 → 定位（经典 G2S） |
| `satellite->street` | 卫星 | ~9.8 千张街景 | 给定区域 → 找地面画面 |
| `drone->street` | 无人机 | ~9.8 千张街景 | 空中 ↔ 地面，跨高度最难 |
| `street->drone` | 街景 | ~2.7 万张无人机 | 地面 → 空中 |

训练默认以卫星为锚点，所以前四个方向是「训练过的」，后两个是「零样本泛化」。

---

## 10. 已做的验证与注意事项

**已在本机验证：**

- 用 12 个训练地点 / 10 个测试地点的小副本（CPU、resnet18）跑通了
  「训练 2 epoch → 保存 → 加载 → 6 个方向评估」，退出码 0；
- AP 计算与仓库原版 `evaluate/university.py` 的 `compute_mAP` 对拍一致（误差 < 1e-6），
  说明指标口径和 U1652 原论文一致；
- 用 `prepare_geors.py` 校验过 compact 全量目录：823 / 300 地点、各视角对齐、训练测试无重叠；
- GPS 路径单独验证过：`--gps-sample` 单独使用会正确关闭视觉采样；823 个地点的字典能正常
  shuffle（每批 128 个地点不重复、每批恰好 64 个 GPS 近邻）；缺字典时会给出明确报错和生成命令；
- 软链接方式、`--sim-sample`、`--gps-sample`、`--train-views drone`、`--limit-per-scene`、
  `--directions` 别名、`--output-json` 都实际跑过。

**注意：**

- 没有在 GPU 上实测吞吐，命令里的耗时只是估计；第一次跑建议先 `--limit-per-scene 1` 看速度。
- compact 版卫星是 512 中心裁剪，用 384 输入时信息损失比完整版大；想要更高精度可换完整版或
  把 `--img-size` 提到 448（显存要够）。
- 论文是 854 / 300 个地点，这份 compact 是 823 / 300，**不要直接和论文表格的数字对比**。
- Windows 本地跑时 `num_workers` 默认 0；Linux 默认 8，按机器 CPU 核数调整。
- 显存不足依次尝试：降 `--batch-size` → 降 `--img-size` → `--grad-checkpointing` → 换更小的 backbone。

---

## 11. 常见报错

| 报错 | 原因 / 处理 |
|---|---|
| `Exclude view folder not found` / `Cannot find view ...` | `--data-folder` 指错，或目录不是 `train/`、`test/` 结构 |
| `query_view='satellite' must contain exactly one image per scene` | 卫星目录里每地点出现了多张图，检查是否有重复文件 |
| `No common scene ids between train views` | 某个视角缺少地点文件夹，先跑 `prepare_geors.py` 看统计 |
| `batch_size exceeds the number of training scenes` | 训练地点太少（冒烟测试常见），脚本会自动 clamp，正常 |
| `torch.load` 报 `Weights only load failed` | 用 `--checkpoint` 加载权重时我们已做兼容；若是自己改的 checkpoint，加 `map_location="cpu"` |
| `CUDA out of memory` | 降 batch / img-size，或加 `--grad-checkpointing` |
| `--directions satellite->drone` 报参数错误 | shell 把 `>` 当重定向了，加引号或写 `satellite_to_drone` |
