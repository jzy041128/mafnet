import h5py
import numpy as np
import cv2
import torch
import os
import glob
from tqdm import tqdm

# ================= 配置路径 =================
# 1. 指向你存放彩色模糊图片的文件夹！
blur_frames_dir = "/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/blur_frames"

# 2. v2e 输出的原视频（我们不读它的黑白画面，只借用它来获取准确的 FPS 时间戳）
video_info_path = "/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/v2e-output/video_orig.avi"

v2e_h5_path = "/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/v2e-output/output_events.h5"
output_h5_path = "/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/mafnet_ready_dataset.h5"

num_bins = 6  # MAFNet 默认通道数


# ============================================

def events_to_voxel_grid(events, num_bins, width, height, t_start, t_end):
    """将散点事件转换为 Voxel Grid (含 PyTorch 类型兼容修复)"""
    voxel_grid = torch.zeros((num_bins, height, width), dtype=torch.float32)
    if len(events) == 0:
        return voxel_grid

    t = torch.from_numpy(events[:, 0].astype(np.float64)).float()
    x = torch.from_numpy(events[:, 1].astype(np.int64)).long()
    y = torch.from_numpy(events[:, 2].astype(np.int64)).long()
    p = torch.from_numpy(events[:, 3].astype(np.float32)).float()

    if p.min() >= 0: p = (p * 2) - 1.0

    dt = t_end - t_start if (t_end - t_start) > 0 else 1e-6
    t_norm = (t - t_start) / dt * (num_bins - 1)

    t0 = torch.floor(t_norm).clamp(0, num_bins - 1)
    t1 = (t0 + 1).clamp(0, num_bins - 1)

    w0 = t1 - t_norm
    w1 = t_norm - t0

    voxel_grid.index_put_((t0.long(), y, x), p * w0, accumulate=True)
    voxel_grid.index_put_((t1.long(), y, x), p * w1, accumulate=True)
    return voxel_grid


def main():
    print("🚀 启动终极打包流水线 (彩色图片直读 + 格式对齐 + 低内存模式)...")

    # 1. 获取准确的 FPS 以计算时间间隔
    cap = cv2.VideoCapture(video_info_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    frame_interval = 1.0 / fps if fps > 0 else 0.033
    print(f"⏱️  获取到基础帧率: {fps} FPS, 帧间隔: {frame_interval * 1000:.2f} ms")

    # 2. 批量读取 blur_frames 文件夹下的所有彩色 PNG 图片
    # glob 结合 sorted 可以保证图片按 000000, 000001 的顺序排列
    frame_files = sorted(glob.glob(os.path.join(blur_frames_dir, "*.png")))
    if not frame_files:
        raise ValueError(f"❌ 在 {blur_frames_dir} 找不到任何 PNG 图片！")

    frames = []
    print("🎨 正在加载彩色原图并转换格式...")
    for f in tqdm(frame_files, desc="读取图片"):
        img = cv2.imread(f)
        if img is None: continue
        # 核心修复：保留原本的 BGR 格式，只做 HWC -> CHW 维度转换
        img_chw = np.transpose(img, (2, 0, 1))
        frames.append(img_chw)

    height, width = frames[0].shape[1], frames[0].shape[2]
    print(f"✅ 成功读取 {len(frames)} 帧彩色图像 (Shape: {frames[0].shape})")

    # 3. 流水线组装
    with h5py.File(v2e_h5_path, 'r') as f_in, h5py.File(output_h5_path, 'w') as f_out:
        events_dataset = f_in['events']
        total_events = len(events_dataset)

        grp_images = f_out.create_group('images')
        grp_voxels = f_out.create_group('voxels')

        current_event_idx = 0
        search_step = 2000000

        for i in tqdm(range(len(frames) - 1), desc="📦 正在合成彩色 H5 数据集"):
            # 使用 MAFNet 标准命名规则 (image000000000)
            idx_str_img = f"image{i:09d}"
            idx_str_vox = f"voxel{i:09d}"

            grp_images.create_dataset(idx_str_img, data=frames[i], compression="lzf")

            # 时间对齐 (v2e 使用微秒)
            t_start, t_end = i * frame_interval * 1e6, (i + 1) * frame_interval * 1e6

            end_idx = current_event_idx
            while end_idx < total_events:
                chunk_end = min(end_idx + search_step, total_events)
                chunk_t = events_dataset[end_idx:chunk_end, 0]
                if chunk_t[-1] >= t_end:
                    end_idx += np.searchsorted(chunk_t, t_end)
                    break
                end_idx = chunk_end

            if end_idx > current_event_idx:
                event_slice = events_dataset[current_event_idx:end_idx]
                voxel_tensor = events_to_voxel_grid(event_slice, num_bins, width, height, t_start, t_end)
            else:
                voxel_tensor = torch.zeros((num_bins, height, width))

            grp_voxels.create_dataset(idx_str_vox, data=voxel_tensor.numpy(), compression="lzf")
            current_event_idx = end_idx

    print(f"\n🎉 完美达成！生成的彩色数据集已就绪：{output_h5_path}")


if __name__ == "__main__":
    main()