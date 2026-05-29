# CIFAR-10 图像分类

本项目使用 PyTorch 搭建卷积神经网络，对 CIFAR-10 数据集进行图像分类训练。

## 项目结构

```text
cifar-10 classification/
├── data/
│   └── cifar-10-batches-py/
│       ├── batches.meta
│       ├── data_batch_1
│       ├── data_batch_2
│       ├── data_batch_3
│       ├── data_batch_4
│       ├── data_batch_5
│       └── test_batch
├── src/
│   └── main.py
├── requirements.txt
└── README.md
```

代码默认从 `data/` 目录读取 CIFAR-10 Python batch 格式的数据集。

## 环境配置

使用 Python 3.10。

```bash
conda create -n cifar python=3.10 -y
conda activate cifar
python -m pip install --no-cache-dir -r requirements.txt
```

## 数据集准备

使用 CIFAR-10 的 Python batch 版本数据集，目录结构如下：

```text
data/
└── cifar-10-batches-py/
    ├── batches.meta
    ├── data_batch_1
    ├── data_batch_2
    ├── data_batch_3
    ├── data_batch_4
    ├── data_batch_5
    └── test_batch
```

代码中默认使用：

```python
DATA_DIR = PROJECT_DIR / "data"
```

如果数据集放在其他位置，可以通过环境变量指定：

```bash
export CIFAR10_DATA_DIR="/path/to/cifar10/data"
python src/main.py
```

## 运行方式

在项目根目录下运行：

```bash
python src/main.py
```

程序默认训练 50 轮。训练过程中会输出 loss 和每轮测试集准确率。

训练得到的模型会保存到：

```text
pth/
```

## 模型结构

模型由三组卷积模块和三层全连接分类器组成：

- `Conv2d(3, 32, kernel_size=3, padding=1)`
- `Conv2d(32, 64, kernel_size=3, padding=1)`
- `Conv2d(64, 128, kernel_size=3, padding=1)`
- `Linear(128 * 4 * 4, 1024)`
- `Linear(1024, 256)`
- `Linear(256, 10)`

最终输出为 10 维，对应 CIFAR-10 的 10 个类别。
