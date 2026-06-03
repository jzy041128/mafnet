import h5py

h5_path = "/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/mafnet_ready_dataset.h5"

print("🚀 开始极速无损重命名 H5 文件内部键值...")
with h5py.File(h5_path, 'r+') as f:
    # 修复 images 组的名字
    if 'images' in f:
        img_keys = list(f['images'].keys())
        for old_key in img_keys:
            if not old_key.startswith('image'):
                i = int(old_key)
                new_key = f"image{i:09d}"
                f['images'][new_key] = f['images'][old_key] # 创建新链接
                del f['images'][old_key]                    # 删掉旧链接
                
    # 修复 voxels 组的名字
    if 'voxels' in f:
        vox_keys = list(f['voxels'].keys())
        for old_key in vox_keys:
            if not old_key.startswith('voxel'):
                i = int(old_key)
                new_key = f"voxel{i:09d}"
                f['voxels'][new_key] = f['voxels'][old_key]
                del f['voxels'][old_key]

print("✅ 重命名完成！数据毫发无损，现在完全符合 MAFNet 的傲娇格式。")
