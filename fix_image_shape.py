import h5py
import numpy as np
from tqdm import tqdm

h5_path = "/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/mafnet_ready_dataset.h5"

print("🚀 开始修复图像形状 (HWC -> CHW) 和色彩 (BGR -> RGB)...")
with h5py.File(h5_path, 'r+') as f:
    img_keys = list(f['images'].keys())
    
    for key in tqdm(img_keys, desc="🔄 翻转维度中"):
        data = f['images'][key][()]
        
        # 检查如果最后维度是 3，说明是 HWC，需要转换
        if data.ndim == 3 and data.shape[2] == 3:
            # 1. 色彩修正: BGR 转 RGB
            data_rgb = data[:, :, ::-1]
            # 2. 维度翻转: HWC 转为 CHW (把第2维挪到最前面)
            data_chw = np.transpose(data_rgb, (2, 0, 1))
            
            # 删掉旧的，原地塞入新的
            del f['images'][key]
            f['images'].create_dataset(key, data=data_chw, compression="lzf")

print("✅ 修复彻底完成！数据形状现在完全符合 PyTorch 的胃口。")
