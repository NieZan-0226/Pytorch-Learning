# PyTorch
import torch
print(torch.cuda.is_available())  # True表示GPU可用
print(torch.cuda.get_device_name(0))  # 顯示 GPU 名稱

# TensorFlow
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))  # 列出可用 GPU
