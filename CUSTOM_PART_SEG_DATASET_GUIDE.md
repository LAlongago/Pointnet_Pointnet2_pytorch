# PointNet/PointNet++ 自定义部件分割数据集使用说明

这份说明专门对应当前仓库里的部件分割实现：`train_partseg.py` + `data_utils/ShapeNetDataLoader.py`。

先说结论：

- 如果你的数据集可以整理成和 ShapeNet Part 一样的目录结构、类别数也仍然是 `16` 个物体大类，最省事，基本不用改模型结构。
- 如果你的物体大类数不是 `16`，或者全局 part label 总数不是 `50`，这个仓库也能改，但要同时改数据加载、训练脚本、测试脚本和部件分割模型里的类别 one-hot 维度。

## 1. 当前仓库对部件分割数据的硬编码假设

### 1.1 数据根目录

训练脚本默认从这里读数据：

- `train_partseg.py` 第 `101` 行：`root = 'data/shapenetcore_partanno_segmentation_benchmark_v0_normal/'`
- `test_partseg.py` 也写死了同一个目录

也就是说，如果你不改代码，自己的数据集要放到：

```text
Pointnet_Pointnet2_pytorch/
└─ data/
   └─ shapenetcore_partanno_segmentation_benchmark_v0_normal/
```

### 1.2 物体类别数固定为 16

训练时物体类别 one-hot 维度被写死为 `16`：

- `train_partseg.py` 第 `110` 行：`num_classes = 16`
- `models/pointnet2_part_seg_msg.py` 里有 `cls_label.view(B,16,1)`
- `models/pointnet2_part_seg_ssg.py` 里也有 `cls_label.view(B,16,1)`

这意味着每个样本除了点级 part 标签外，还必须有一个“整物体类别标签”，例如 `Chair`、`Table` 这种。

### 1.3 part 标签默认是全局编号 0 到 49

训练脚本默认认为总共有 `50` 个全局 part 标签：

- `train_partseg.py` 第 `111` 行：`num_part = 50`
- `data_utils/ShapeNetDataLoader.py` 第 `76-80` 行定义了每个物体类别对应哪些 part label

例如：

- `Airplane -> [0, 1, 2, 3]`
- `Chair -> [12, 13, 14, 15]`
- `Table -> [47, 48, 49]`

注意这里不是“每个类别内部从 0 开始编号”，而是“整个数据集共享一个全局 part id 空间”。

## 2. 你的数据必须满足的单样本格式

`ShapeNetDataLoader.py` 的读取方式如下：

- 第 `97` 行：`data = np.loadtxt(fn[1]).astype(np.float32)`
- 第 `98-101` 行：如果不开 `--normal`，读取前 3 列；如果开 `--normal`，读取前 6 列
- 第 `102` 行：最后 1 列读取为 part 标签

所以每个样本文件必须是一个纯文本 `.txt` 文件，每行一个点。

### 2.1 不使用法向量时

每行至少 4 列：

```text
x y z part_label
```

示例：

```text
0.123 0.532 -0.200 12
0.115 0.520 -0.195 12
0.300 0.210 0.050 13
```

### 2.2 使用法向量时

每行至少 7 列：

```text
x y z nx ny nz part_label
```

示例：

```text
0.123 0.532 -0.200 0.01 0.93 -0.35 12
0.115 0.520 -0.195 0.02 0.95 -0.31 12
0.300 0.210 0.050 -0.65 0.02 0.76 13
```

### 2.3 额外注意

- 文件分隔符用空格或制表符都可以，只要 `np.loadtxt` 能正常读。
- 最后一列必须是整数型 part 标签。
- 每个文件里的所有点都属于同一个物体实例。
- 每个文件最好至少有几百个点；训练时脚本会随机重采样到 `--npoint`，默认 `2048`。
- 脚本会自动对前 3 维坐标做归一化，不需要你提前归一到单位球。

## 3. 数据目录结构要求

当前加载器强依赖 ShapeNet Part 风格目录结构。

你至少需要准备下面这些内容：

```text
data/
└─ shapenetcore_partanno_segmentation_benchmark_v0_normal/
   ├─ synsetoffset2category.txt
   ├─ train_test_split/
   │  ├─ shuffled_train_file_list.json
   │  ├─ shuffled_val_file_list.json
   │  └─ shuffled_test_file_list.json
   ├─ 02691156/
   │  ├─ 0001.txt
   │  ├─ 0002.txt
   │  └─ ...
   ├─ 03001627/
   │  ├─ 0101.txt
   │  └─ ...
   └─ ...
```

### 3.1 `synsetoffset2category.txt`

这个文件定义“类别名 -> 类别目录名”的映射，每行两个字段：

```text
Airplane 02691156
Chair 03001627
Table 04379243
```

左边是类别名，右边是该类别样本所在子目录名。

### 3.2 类别子目录

每个类别一个目录，目录下放该类别的所有样本 `.txt` 文件。

例如：

```text
03001627/
├─ chair_0001.txt
├─ chair_0002.txt
└─ chair_0003.txt
```

### 3.3 `train_test_split/*.json`

这三个 json 文件决定训练/验证/测试划分。

当前代码会这样取文件 id：

- `data_utils/ShapeNetDataLoader.py` 第 `38/40/42` 行：`d.split('/')[2]`

所以 json 里的每个元素必须长得像：

```json
[
  "shape_data/03001627/chair_0001",
  "shape_data/03001627/chair_0002"
]
```

代码真正拿来匹配的是最后这段文件名，不带 `.txt`：

- `chair_0001`
- `chair_0002`

因此只要 `split('/')[2]` 能取到文件 stem，就可以。

## 4. 最省事的做法：把自己的数据伪装成 ShapeNet Part

如果你想尽快跑通，推荐按下面方式组织数据。

### 4.1 条件

- 你的整物体类别数可以映射到 `16` 类之一，或者你暂时只训练其中若干类。
- 你的 part 标签可以映射到当前代码里的全局标签体系。

### 4.2 做法

1. 选定你的类别名，并写进 `synsetoffset2category.txt`。
2. 每个类别建一个子目录。
3. 每个样本保存成一个 `.txt` 文件。
4. 每个点写成 `x y z part_label` 或 `x y z nx ny nz part_label`。
5. 生成 `train/val/test` 的三个 split json。
6. 把根目录放到 `data/shapenetcore_partanno_segmentation_benchmark_v0_normal/`。
7. 运行训练。

训练命令示例：

```bash
python train_partseg.py --model pointnet2_part_seg_msg --normal --log_dir my_partseg_run
```

如果你的文件没有法向量，就不要加 `--normal`：

```bash
python train_partseg.py --model pointnet2_part_seg_msg --log_dir my_partseg_run
```

测试命令：

```bash
python test_partseg.py --normal --log_dir my_partseg_run
```

## 5. 如果你的类别体系和 ShapeNet 不一样，必须改哪些地方

这是最关键的一部分。

### 5.1 情况 A：物体大类数不是 16

你必须同步修改：

1. `train_partseg.py`
2. `test_partseg.py`
3. `data_utils/ShapeNetDataLoader.py`
4. `models/pointnet2_part_seg_msg.py`
5. `models/pointnet2_part_seg_ssg.py`
6. 如果你用 `pointnet_part_seg.py`，也要一起检查

需要改的内容：

- `num_classes = 16` 改成你的类别数
- `to_categorical(label, num_classes)` 里的 `num_classes` 要和上面一致
- 模型里的 `cls_label.view(B,16,1)` 改成 `cls_label.view(B,num_classes,1)` 或直接写成你的类别数

否则模型会在拼接类别 one-hot 特征时报维度错误。

### 5.2 情况 B：part 总数不是 50

你必须同步修改：

- `train_partseg.py` 里的 `num_part = 50`
- `test_partseg.py` 里的 `num_part = 50`
- `data_utils/ShapeNetDataLoader.py` 里的 `self.seg_classes`
- `train_partseg.py` / `test_partseg.py` 顶部的 `seg_classes`
- 模型初始化时传入的输出通道数

因为模型最后一层输出维度就是 `num_part`。

### 5.3 情况 C：每个物体类别对应的 part 列表变了

你必须改：

- `train_partseg.py` 顶部 `seg_classes = {...}`
- `test_partseg.py` 顶部 `seg_classes = {...}`
- `data_utils/ShapeNetDataLoader.py` 里的 `self.seg_classes`

原因是测试和 mIoU 统计时，会按“当前物体类别只在它自己的合法 part 集合中取 argmax”：

- `train_partseg.py` 第 `232-256` 行
- `test_partseg.py` 也有同样逻辑

如果这个映射不对，评估结果会直接失真，甚至训练出的预测也会被错误约束。

## 6. 推荐你为自定义数据集采用的标签设计

为了最容易接入当前代码，推荐这样设计标签：

### 6.1 整物体类别标签

给每个样本一个类别名，例如：

- `Chair`
- `Table`
- `Cabinet`

这个标签不是写在 `.txt` 文件里的，而是由“该文件位于哪个类别目录下”决定。

### 6.2 part 标签

对整个数据集使用全局唯一的整数标签。

例如你的数据集如果只有 3 个物体类别：

- `Chair` parts: `0, 1, 2, 3`
- `Table` parts: `4, 5, 6`
- `Lamp` parts: `7, 8, 9, 10`

那么每个点最后一列就写这些全局 id，而不是每个类别内部都从 `0` 重新开始。

## 7. 一个可直接照着做的自定义数据集示例

假设你只有两类：

- `Chair`
- `Table`

part 设计如下：

- `Chair`: `0=back`, `1=seat`, `2=leg`, `3=arm`
- `Table`: `4=top`, `5=leg`, `6=base`

那么目录可以写成：

```text
data/shapenetcore_partanno_segmentation_benchmark_v0_normal/
├─ synsetoffset2category.txt
├─ train_test_split/
│  ├─ shuffled_train_file_list.json
│  ├─ shuffled_val_file_list.json
│  └─ shuffled_test_file_list.json
├─ chair/
│  ├─ chair_0001.txt
│  └─ chair_0002.txt
└─ table/
   ├─ table_0001.txt
   └─ table_0002.txt
```

`synsetoffset2category.txt`：

```text
Chair chair
Table table
```

`chair/chair_0001.txt`：

```text
0.1 0.2 0.3 0
0.2 0.3 0.4 1
0.3 0.2 0.1 2
```

`table/table_0001.txt`：

```text
0.4 0.3 0.2 4
0.5 0.3 0.2 5
0.6 0.3 0.2 6
```

对应代码里你需要把：

- 类别数改为 `2`
- part 总数改为 `7`
- `seg_classes` 改为：

```python
seg_classes = {
    'Chair': [0, 1, 2, 3],
    'Table': [4, 5, 6],
}
```

## 8. 实际训练步骤

### 路线 1：你的数据完全兼容当前 ShapeNet 设定

1. 把数据整理成第 3 节的目录结构。
2. 确认每个 `.txt` 最后一列是全局 part label。
3. 有法向量就使用 `x y z nx ny nz part_label`，没有就用 `x y z part_label`。
4. 将数据放到 `data/shapenetcore_partanno_segmentation_benchmark_v0_normal/`。
5. 执行训练：

```bash
python train_partseg.py --model pointnet2_part_seg_msg --normal --log_dir my_partseg_run
```

6. 模型会保存在：

```text
log/part_seg/my_partseg_run/checkpoints/best_model.pth
```

7. 评估：

```bash
python test_partseg.py --normal --log_dir my_partseg_run
```

### 路线 2：你的数据类别数或 part 体系不同

1. 先按第 3 节准备目录和样本文件。
2. 修改 `seg_classes` 映射。
3. 修改 `num_classes` 和 `num_part`。
4. 修改部件分割模型里的类别 one-hot 维度。
5. 再运行训练和测试。

## 9. 训练前检查清单

开始训练前建议逐项确认：

- `synsetoffset2category.txt` 中每个类别目录都真实存在
- `train/val/test` 三个 json 中的文件 stem 能对应到真实 `.txt`
- 每个 `.txt` 的最后一列都是整数 part id
- 如果用了 `--normal`，每行至少有 7 列
- 所有 part id 都在你定义的 `seg_classes` 范围内
- 每个样本只属于一个整物体类别
- `num_classes` 等于你的物体大类数
- `num_part` 等于全局 part 标签总数

## 10. 你现在最该怎么做

如果你只是想“先跑起来”，建议按这个顺序：

1. 先决定你的整物体类别集合
2. 再给全数据集定义一套全局 part id
3. 按本文档把数据整理成 ShapeNet 风格目录
4. 如果类别数不是 16 或 part 数不是 50，再去改代码
5. 最后跑 `train_partseg.py`

如果你愿意，我下一步可以继续直接帮你做两件事里的任意一个：

- 按你的真实类别/part 设计，直接把这个仓库改成适配你自己的数据集
- 给你写一个“把原始点云标注批量转换成这个仓库所需格式”的数据转换脚本

## 补充问答

### 1. 点云里面有些许离散点或噪音，会不会影响训练

会有影响，但影响大小取决于噪音的程度。

- 如果只是少量离散点，通常不会完全毁掉训练。这个仓库训练时本身会做随机采样，模型对少量噪音有一定容忍度。
- 如果噪音点很多，或者噪音点被错误标了 part 标签，就会明显影响训练效果，常见表现是收敛变慢、边界分割变差、mIoU 下降。
- 如果离散点分布在物体外很远的位置，还会破坏归一化后的几何分布，因为加载器会先对整件点云做中心化和缩放。

实操建议：

- 少量孤立噪音可以先不处理，先跑一个基线实验看效果。
- 如果你肉眼就能明显看出有不少飞点，最好先做一次简单清洗，比如半径滤波、统计离群点去除，或者手动删除特别明显的异常点。
- 最重要的是不要让噪音点带着错误 part 标签混进训练集，这种噪音比“纯几何噪音”更伤模型。

### 2. 法向量是什么，会不会影响训练效果

法向量可以理解为“点所在表面的朝向”。

在点云里，每个点除了位置坐标 `x y z`，还可以额外附带一个三维方向：

```text
nx ny nz
```

这三个值表示该点附近表面的法线方向。直观上，它告诉模型这个点所在局部表面是朝哪边“鼓出来”或“面向哪边”的。

是否有用：

- 有时候有用，尤其是在不同部件的几何位置接近、但表面朝向差异明显时，法向量能帮助模型区分局部结构。
- 但如果法向量质量差，比如方向乱、噪音大、不同样本计算方式不一致，反而可能拉低效果。
- 如果你的 `.ply` 里没有稳定可靠的法向量，不建议为了凑格式硬加 `--normal`。

你可以这样判断：

- 如果 `.ply` 本身就带 `nx ny nz`，而且可视化看起来合理，可以试试带法向量训练。
- 如果没有法向量，先直接用 `x y z part_label` 训练，完全没问题。
- 最稳妥的方式通常是各跑一版：一版不用法向量，一版用法向量，然后比较验证集表现。

对当前仓库的影响：

- 不用法向量时，每行写 `x y z part_label`
- 用法向量时，每行写 `x y z nx ny nz part_label`
- 训练命令只有在数据里真的有法向量时才加 `--normal`
