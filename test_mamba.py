import torch
from mamba_ssm import Mamba

print("--- 准备点火测试 Mamba 引擎 ---")

# 1. 检查显卡是否就绪
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"当前使用的计算设备: {device}")

# 2. 伪造一点测试数据 (模拟一段特征序列)
# 假设 batch_size=2, 序列长度=64, 特征维度=128
B, L, D = 2, 64, 128
x = torch.randn(B, L, D).to(device)
print(f"输入数据的形状: {x.shape}")

# 3. 初始化底层的 Mamba 模型
try:
    print("正在加载底层 Mamba CUDA 算子...")
    model = Mamba(
        d_model=D,  # 模型维度
        d_state=16,  # 状态空间维度
        d_conv=4,  # 局部卷积核大小
        expand=2,  # 扩展因子
    ).to(device)

    # 4. 跑一次前向传播 (点火！)
    y = model(x)
    print(f"输出数据的形状: {y.shape}")

    if x.shape == y.shape:
        print("🎉 点火成功！显卡和 Mamba 引擎完美运转！环境大功告成！")

except Exception as e:
    print(f"❌ 点火失败，遇到了报错:\n {e}")