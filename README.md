# PCRC-SFDA

精简后的训练与测试链路。

## 环境安装

安装 [`requirements.txt`](requirements.txt) 中的依赖，PyTorch 根据实际 CUDA 环境安装。

## 代码结构

| 文件 / 目录 | 功能 |
| :--- | :--- |
| [`pre_train.py`](pre_train.py) | 源域预训练 |
| [`main_new.py`](main_new.py) | 完整方法目标域适应 |
| [`test.py`](test.py) | 固定模型定量测试 |
| [`project_config.py`](project_config.py) | 共用路径 |
| [`cmf_dataset.py`](cmf_dataset.py) | 源域、图像专用目标域、验证 / 测试数据读取器 |
| [`dataset.py`](dataset.py) | 源域训练实际使用的增强 |
| [`Seg_E.py`](Seg_E.py) / [`Seg_D.py`](Seg_D.py) | 编码器与解码器 |
| [`res.py`](res.py) | 残差网络模块 |
| [`metrics.py`](metrics.py) | DSC / ASSD 和必要辅助函数 |
| [`train_utils.py`](train_utils.py) | PCG 距离变换 |
| [`param/`](param/) | 去重后的已有模型 / 原型资产 |

## 使用范围

本目录网络固定为 **AMOS**：**14 类（含背景）**、**240 × 320**、**三切片输入**。

不能只更换数据路径就直接用于 PI-CAI。

## 模型权重

| 数据集 | 权重文件 | 说明 |
| :--- | :--- | :--- |
| AMOS | [`best_model3.pth`](param/best_model3.pth) | 性能最佳模型 |
| PI-CAI | [`best_model.pth`](param/best_model.pth) | 性能最佳模型 |
