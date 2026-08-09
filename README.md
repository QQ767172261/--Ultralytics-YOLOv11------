航拍森林火灾红外图像目标检测数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/28b290a418bf48b79796f886d797695f.png)

**数据集详情**：
- **数据量**：共1k张图像（.jpg格式、640*640）
- **目标类别（共1类 | nc=1）：
fire → 火焰
（AI翻译结果）
-----------------------------------------
格式支持**：
格式：YOLO (.txt)
- 其他可选格式：VOC (.xml) or COCO (.json)
这份数据集看起来非常适合用于无人机巡检或森林防火监控场景。既然已经有了1000张标注好的640x640图像，我们直接基于最新的 **Ultralytics YOLOv11** 框架来启动训练。

![下面我为你整理了数据集的详细描述表格，以及完整的 Python 训练代码。](https://i-blog.csdnimg.cn/direct/c1b1ad32609f45e79979d4a8b1fe7376.png)


### 数据集详细描述

| 属性 | 详情 |
| :--- | :--- |
| **数据集名称** | 航拍森林火灾红外图像目标检测数据集 |
| **图像总量** | 1,000 张 |
| **图像格式** | `.jpg` |
| **图像分辨率** | 640 x 640 (已预处理) |
| **目标类别数** | 1 类 (nc=1) |
| **类别名称** | `fire` (火焰) |
| **标注格式** | YOLO 格式 (`.txt`)，归一化坐标 |
| **适用场景** | 森林防火、无人机巡检、红外热成像检测 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c497246dd9524702887bf64139308e3c.png)

### YOLOv11 训练代码

为了训练这个模型，你需要安装最新版的 Ultralytics 库：
```bash
pip install ultralytics
```

接下来是完整的训练脚本。这段代码会自动处理数据集配置并开始训练。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/18f19adfe0054768acba262003b2c52e.png)

#### 1. 创建数据集配置文件

首先，你需要创建一个名为 `forest_fire.yaml` 的文件，告诉模型去哪里找图片和标签。

**forest_fire.yaml** 内容如下：

```yaml
# 数据集配置文件: forest_fire.yaml

# 训练集和验证集的图片路径 (请根据你的实际文件夹路径修改)
train: ./dataset/images/train
val: ./dataset/images/val

# 类别数量
nc: 1

# 类别名称列表
names: ['fire']
```

#### 2. Python 训练脚本
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/70223a7d26a745a092911261b3d725fa.png)

你可以直接运行以下 Python 代码来开始训练。这里我使用了 `yolo11n.pt`（Nano版本），因为它在无人机等边缘设备上推理速度最快，非常适合实时火灾监测。

```python
from ultralytics import YOLO
import os

def train_forest_fire_model():
    # 1. 加载预训练模型
    # 这里使用 yolo11n.pt (Nano版本)，适合实时检测和边缘部署
    # 如果需要更高精度，可以改为 'yolo11s.pt' 或 'yolo11m.pt'
    model = YOLO('yolo11n.pt') 

    # 2. 开始训练
    # 参数说明:
    # data: 数据集配置文件路径
    # epochs: 训练轮数，1000张图建议设置为 100-300
    # imgsz: 图像尺寸，你的数据已经是 640，这里保持一致
    # batch: 批大小，根据显存调整，-1 表示自动调整
    # device: 0 表示使用 GPU (CUDA)，'cpu' 表示使用 CPU
    results = model.train(
        data='forest_fire.yaml', 
        epochs=150, 
        imgsz=640, 
        batch=16, 
        device=0,      # 如果没有GPU，请改为 'cpu'
        name='fire_v11_exp',
        patience=20,   # 早停机制，防止过拟合
        project='runs/detect'
    )

    print("训练完成！")

if __name__ == '__main__':
    train_forest_fire_model()
```

### 代码关键点解析

- **模型选择**：我选择了 `yolo11n.pt`。对于森林火灾监控，通常要求**速度快**以便实时预警，Nano版本在保持不错精度的同时，推理速度极快。
- **数据增强**：Ultralytics 框架内置了强大的数据增强（如 Mosaic、MixUp），对于只有 1000 张图片的数据集，这些增强能有效防止过拟合，提高模型在复杂红外背景下的鲁棒性。
- **早停机制**：代码中设置了 `patience=20`。这意味着如果验证集的指标在连续 20 个 epoch 内没有提升，训练会自动停止，这能帮你节省时间并防止模型过拟合。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8b55884e741d4f7281283e934e19b3e5.png)

确保你的文件夹结构如下，代码即可直接运行：

```text
dataset/
├── images/
│   ├── train/  (存放训练图片)
│   └── val/    (存放验证图片)
├── labels/
│   ├── train/  (存放训练标签 .txt)
│   └── val/    (存放验证标签 .txt)
forest_fire.yaml
train.py
```

按照上述结构整理好数据后，直接运行脚本即可开始训练。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3f60ad09164f42babb0c24bd3c17e642.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/313ab0322f7a4830bcf9b6b12c4066ab.png)

