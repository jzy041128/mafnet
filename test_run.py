import torch
from basicsr.models.archs.mafnet_arch import MAFNet

# 模拟输入
fake_img = torch.randn(2, 3, 256, 256).cuda()
fake_ev = torch.randn(2, 2, 256, 256).cuda()

print("初始化 MAFNet 终极完全体...")
model = MAFNet(img_channels=3, ev_channels=2, base_dim=64).cuda()

print("开始前向传播...")
outputs = model(fake_img, fake_ev)

# 现在的 outputs 是一个列表，我们把它拆开来打印
print(f"🎉 成功！网络输出了一个包含 {len(outputs)} 个阶段结果的列表。")
print(f"👉 第一阶段 (粗复原) 形状: {outputs[0].shape}")
print(f"👉 第二阶段 (精修后) 形状: {outputs[1].shape}")