# 卫星降水反演项目

基于双时刻卫星数据、DEM数据和元数据的深度学习降水反演模型。

## 项目简介

本项目实现了一个基于深度学习的卫星降水反演系统，使用双时刻（t0和t1）的FY4A卫星数据、数字高程模型（DEM）和元数据（时间、位置等）进行降水识别和分类。模型支持二分类（有/无降水）和多分类（5个降水等级）任务。

## 项目结构

```
satellite precipitation inversion/
├── data/                    # 数据目录
├── model/                   # 模型定义
│   ├── __init__.py
│   └── DPTNet_model.py     # DPTNet模型架构
├── dataloder/               # 数据加载器
│   ├── __init__.py
│   └── dataloder.py        # 数据加载和样本平衡
├── tools/                   # 工具函数
│   ├── __init__.py
│   ├── losses.py           # 损失函数
│   ├── metrics.py          # 评估指标
│   ├── logger.py           # 日志工具
│   └── data_processing_utils.py  # 数据处理工具（卫星数据读取等）
├── make_dataset.py         # 数据集制作脚本
├── make_traindata.py       # 训练数据制作脚本
├── train.py                # 模型训练脚本
└── README.md              # 本文件
```

## 环境要求

### Python版本
- Python >= 3.7

### 主要依赖包
```
torch >= 1.8.0
numpy >= 1.19.0
tqdm >= 4.60.0
scipy >= 1.6.0
scikit-learn >= 0.24.0
h5py >= 3.0.0
pathlib
```

### 安装依赖
```bash
pip install torch numpy tqdm scipy scikit-learn h5py
```

## 数据准备

### 1. 原始数据要求

#### 自动站数据
- 格式：JSON文件
- 目录结构：`{STATION_DATA_DIR}/YYYY/MM/DD/YYYYMMDDHHMMSS.json`
- 包含字段：站点ID、经纬度、海拔、降水量（PRE_1h）等

#### 卫星数据
- 格式：FY4A HDF文件
- 目录结构：`{SATELLITE_DATA_DIR}/FY4A/AGRI/L1/YYYY/YYYYMMDD/*.HDF`
- 文件名格式：`Z_SATE_C_BAWX_*_P_FY4A-_AGRI--_N_DISK_1047E_L1-_FDI-_MULT_NOM_YYYYMMDDHHMMSS_*_4000M_V0001.HDF`

#### DEM数据
- 格式：NPY文件
- 位置：`tools/china_dem_0.04deg.npy`
- 相关文件：
  - `tools/china_dem_lon_1d_0.04deg.npy`（经度数组）
  - `tools/china_dem_lat_1d_0.04deg.npy`（纬度数组）

### 2. 环境变量设置

在运行脚本前，需要设置以下环境变量：

```bash
# 自动站数据根目录
export STATION_DATA_DIR="/path/to/station/data"

# 卫星数据根目录
export SATELLITE_DATA_DIR="/path/to/satellite/data"

# 数据集保存目录（make_dataset.py输出）
export DATASET_SAVE_DIR="/path/to/dataset/save/dir"

# 数据集目录（make_traindata.py输入）
export DATASET_DIR="/path/to/dataset/dir"

# 训练数据输出目录（make_traindata.py输出，可选，默认data/traindata）
export TRAINDATA_OUTPUT_DIR="data/traindata"
```

## 使用流程

### 步骤1：制作数据集

从原始JSON和HDF文件生成按时刻存储的数据集：

```bash
python make_dataset.py
```

**说明：**
- 脚本会处理2021年全年的数据
- 从每个时刻的自动站数据中提取站点信息
- 提取对应时刻的卫星数据（t0和t1两个时刻）
- 提取DEM数据（3种尺寸：9×9、15×15、21×21）
- 输出文件保存在 `{DATASET_SAVE_DIR}/YYYYMMDDHH.npy`

**输出格式：**
- 每个文件包含一个时刻的所有站点数据
- 文件内容为字典，key为站点ID，value为样本数据

### 步骤2：制作训练数据

从数据集中提取指定站点集合的数据，生成训练/验证集：

```bash
python make_traindata.py
```

**说明：**
- 脚本会处理2021年全年的数据文件
- 从站点信息文件中读取需要提取的站点列表
- 对0降水样本进行50%采样（节省存储空间）
- 对卫星数据进行归一化和通道差计算（14通道→20通道）
- 对DEM数据进行归一化
- 生成元数据向量（7维：月份、小时、经纬度、海拔的编码）

**站点信息文件：**
- 位置：`data/valid_15_3°_station.npy`
- 格式：字典，key为站点ID

**输出格式：**
- 文件保存在 `data/traindata/` 目录
- 文件内容为字典，key为站点ID，value为该站点的所有样本列表

### 步骤3：训练模型

使用训练数据训练DPTNet模型：

```bash
python train.py [参数选项]
```

**主要参数：**
```bash
# 数据配置
--train_data data/traindata/train_data_85_3°_00km.npy  # 训练数据路径
--val_data data/traindata/valid_data_15_3°_50%.npy    # 验证数据路径
--bin_ratio 1,1                                        # 二分类正负样本比例
--cls_ratios 100,40,25,20,15                           # 多分类各类别比例

# 模型配置
--num_classes 5                                         # 多分类类别数

# 训练配置
--epochs 100                                            # 训练轮数
--batch_size 256                                        # 批次大小
--lr 0.00005                                            # 学习率
--optim adamw                                           # 优化器
--scheduler cosine                                      # 学习率调度器
--device cuda:0                                         # 训练设备

# 实验管理
--exp_name precipitation_retrieval                      # 实验名称
--log_dir ./logs                                        # 日志目录
--ckpt_dir ./checkpoint                                 # 模型保存目录
```

**训练输出：**
- 日志文件：`logs/{exp_name}/{timestamp}.log`
- 模型检查点：`checkpoint/{exp_name}/model_{epoch}_weight.pth`
- 最佳模型：`checkpoint/{exp_name}/best_model_{timestamp}.pth`

## 模型架构

### DPTNet (Dual-Time Precipitation Network)

模型主要组件：

1. **卫星编码器（SatEncoder）**：提取双时刻卫星特征
   - 输入：20通道（14个原始通道 + 6个通道差）
   - 输出：64通道特征图
   - 多尺度：9×9、15×15、21×21

2. **跨时刻注意力（CrossTimeAttention）**：融合双时刻信息
   - t0作为Query，t1作为Key和Value
   - 4头注意力机制

3. **DEM编码器（DEMEncoder）**：提取高程特征
   - 输入：1通道DEM数据
   - 输出：32维特征向量

4. **元数据编码器（MetaEncoder）**：处理背景条件
   - 输入：7维元数据向量
   - 输出：16维特征向量

5. **FiLM调制（Feature-wise Linear Modulation）**：条件特征调制
   - 使用DEM和元数据对卫星特征进行调制

6. **尺度评分器（ScaleScorer）**：多尺度融合权重
   - 计算每个尺度的重要性权重
   - 加权融合多尺度特征

7. **双任务头**：
   - 二分类头：判断有/无降水
   - 多分类头：5个降水等级（<0.1mm, 0.1-3mm, 3-8mm, 8-20mm, >20mm）

## 数据格式

### 输入数据格式

每个样本包含：

- **卫星数据**（6组，每组20通道）：
  - `x0_9`, `x1_9`: 9×9窗口，t0和t1时刻
  - `x0_15`, `x1_15`: 15×15窗口，t0和t1时刻
  - `x0_21`, `x1_21`: 21×21窗口，t0和t1时刻

- **DEM数据**（3组，每组1通道）：
  - `dem_9`, `dem_15`, `dem_21`: 对应尺寸的DEM窗口

- **元数据**（7维向量）：
  - `meta_raw`: [月份正弦, 月份余弦, 小时正弦, 小时余弦, 经度归一化, 纬度归一化, 海拔归一化]

- **标签**：
  - `bin_class`: 二分类标签（0/1）
  - `cls_class`: 多分类标签（0-4）
  - `pre_1h`: 原始降水量（mm）

## 评估指标

### 二分类指标
- **POD** (Probability of Detection): 命中率
- **FAR** (False Alarm Rate): 空报率
- **TS** (Threat Score): 威胁评分
- **ACC** (Accuracy): 准确率
- **FNR** (False Negative Rate): 漏报率
- **BIAS**: 偏差
- **CC** (Correlation Coefficient): 相关系数

### 多分类指标
- **总体准确率** (Overall Accuracy)
- **每类准确率** (Per-class Accuracy)
- **Macro-Precision**: 宏平均精确率
- **Macro-Recall**: 宏平均召回率
- **Macro-F1**: 宏平均F1分数
- **混淆矩阵** (Confusion Matrix)

## 注意事项

1. **数据路径**：确保所有环境变量正确设置，数据文件路径正确
2. **内存使用**：数据集制作和训练过程可能占用较大内存，建议使用足够内存的机器
3. **GPU要求**：训练建议使用GPU，CPU训练速度较慢
4. **数据平衡**：训练数据会自动进行样本平衡，验证数据不进行平衡
5. **文件命名**：确保站点信息文件和训练数据文件名匹配

## 常见问题

### Q: 如何修改训练数据路径？
A: 在 `train.py` 中修改 `default_train_data` 和 `default_val_data`，或通过命令行参数 `--train_data` 和 `--val_data` 指定。

### Q: 如何调整样本平衡比例？
A: 通过命令行参数 `--bin_ratio` 和 `--cls_ratios` 调整，例如 `--bin_ratio 1,2` 表示负样本:正样本=1:2。

### Q: 如何恢复训练？
A: 使用 `--resume True --ckpt_path path/to/checkpoint.pth` 参数。

### Q: 如何只加载模型权重？
A: 使用 `--pretrained_weights path/to/weights.pth` 参数。

## 引用

如果使用本项目，请引用相关论文。

## 许可证

本项目采用 MIT 许可证。详见 LICENSE 文件。

## 贡献

欢迎提交 Issue 和 Pull Request。
