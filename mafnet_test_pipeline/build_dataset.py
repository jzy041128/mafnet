import os
import cv2
import glob
import h5py
import torch
import numpy as np
from tqdm import tqdm

# ================= 统一配置中心 =================
VIDEO_FILE = '/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/source_video/my_video.mp4'
V2E_H5_PATH = '/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/v2e-output/output_events.h5'
OUTPUT_H5_PATH = '/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/mafnet_ready_dataset.h5'

CLEAR_DIR = '/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/clear_frames'
BLUR_DIR = '/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/blur_frames'

WINDOW_SIZE = 9
NUM_BINS = 6


# ================================================

def events_to_voxel_grid(events, num_bins, width, height, t_start, t_end):
    voxel_grid = torch.zeros((num_bins, height, width), dtype=torch.float32)
    if len(events) == 0: return voxel_grid

    t = torch.from_numpy(events[:, 0].astype(np.float64)).float()
    x = torch.from_numpy(events[:, 1].astype(np.int64)).long()
    y = torch.from_numpy(events[:, 2].astype(np.int64)).long()
    p = torch.from_numpy(events[:, 3].astype(np.float32)).float()

    if p.min() >= 0: p = (p * 2) - 1.0
    dt = t_end - t_start if (t_end - t_start) > 0 else 1e-6
    t_norm = (t - t_start) / dt * (num_bins - 1)

    t0 = torch.floor(t_norm).clamp(0, num_bins - 1)
    t1 = (t0 + 1).clamp(0, num_bins - 1)

    voxel_grid.index_put_((t0.long(), y, x), p * (t1 - t_norm), accumulate=True)
    voxel_grid.index_put_((t1.long(), y, x), p * (t_norm - t0), accumulate=True)
    return voxel_grid


def step1_extract():
    print("\n正在提取 240fps 高清原帧 (并强制缩放至 720P)")
    os.makedirs(CLEAR_DIR, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO_FILE)
    fps = cap.get(cv2.CAP_PROP_FPS)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret: break

        # 👇 核心修复代码：强制缩放至 1280x720 以匹配 V2E 输出和显存限制
        frame = cv2.resize(frame, (1280, 720))

        cv2.imwrite(os.path.join(CLEAR_DIR, f"{frame_idx:06d}.png"), frame)
        frame_idx += 1
    cap.release()
    print(f"提取完成！共 {frame_idx} 帧，检测到真实帧率: {fps} FPS")
    return fps


def step2_blur():
    print(f"\n正在合成完美丝滑模糊图片 (窗口大小: {WINDOW_SIZE})...")
    os.makedirs(BLUR_DIR, exist_ok=True)
    clear_paths = sorted(glob.glob(os.path.join(CLEAR_DIR, '*.png')))
    num_frames = len(clear_paths)

    blur_count = 0
    for i in tqdm(range(num_frames - WINDOW_SIZE + 1), desc="合成模糊图"):
        blur_accumulator = None
        for j in range(WINDOW_SIZE):
            img = cv2.imread(clear_paths[i + j]).astype(np.float32)
            if blur_accumulator is None:
                blur_accumulator = img
            else:
                blur_accumulator += img

        blur_img = (blur_accumulator / WINDOW_SIZE).astype(np.uint8)
        out_name = f"blur_{i:06d}_to_{i + WINDOW_SIZE - 1:06d}.png"
        cv2.imwrite(os.path.join(BLUR_DIR, out_name), blur_img)
        blur_count += 1
    print(f"模糊图合成完毕！")


def step3_pack(fps):
    print("\n正在打包 H5 ")
    frame_interval = 1.0 / fps if fps > 0 else 0.00416  # 240fps 对应的间隔
    blur_files = sorted(glob.glob(os.path.join(BLUR_DIR, "*.png")))

    sample_img = cv2.imread(blur_files[0])
    height, width = sample_img.shape[0], sample_img.shape[1]

    with h5py.File(V2E_H5_PATH, 'r') as f_in, h5py.File(OUTPUT_H5_PATH, 'w') as f_out:
        events_dataset = f_in['events']
        total_events = len(events_dataset)

        grp_images = f_out.create_group('images')
        grp_voxels = f_out.create_group('voxels')

        current_event_idx = 0
        search_step = 2000000

        for i in tqdm(range(len(blur_files)), desc=" 写入时空对齐的 H5"):
            idx_str = f"image{i:09d}"
            idx_vox = f"voxel{i:09d}"

            # 1. 写入模糊图
            blur_img = cv2.imread(blur_files[i])
            blur_chw = np.transpose(blur_img, (2, 0, 1))
            grp_images.create_dataset(idx_str, data=blur_chw, compression="lzf")

            # 2. 【核心修复】事件时间窗口横跨整整 9 帧！
            t_start = i * frame_interval * 1e6
            t_end = (i + WINDOW_SIZE) * frame_interval * 1e6

            # 动态寻找起点 (因为窗口有重叠，起点必须重新定位)
            chunk_start = events_dataset[current_event_idx: min(current_event_idx + search_step, total_events), 0]
            if len(chunk_start) > 0:
                current_event_idx += np.searchsorted(chunk_start, t_start)

            # 寻找终点
            end_idx = current_event_idx
            while end_idx < total_events:
                chunk_end = min(end_idx + search_step, total_events)
                chunk_t = events_dataset[end_idx:chunk_end, 0]
                if len(chunk_t) == 0: break
                if chunk_t[-1] >= t_end:
                    end_idx += np.searchsorted(chunk_t, t_end)
                    break
                end_idx = chunk_end

            if end_idx > current_event_idx:
                event_slice = events_dataset[current_event_idx:end_idx]
                voxel_tensor = events_to_voxel_grid(event_slice, NUM_BINS, width, height, t_start, t_end)
            else:
                voxel_tensor = torch.zeros((NUM_BINS, height, width))

            grp_voxels.create_dataset(idx_vox, data=voxel_tensor.numpy(), compression="lzf")

    print(f"\nH5数据集已生成：{OUTPUT_H5_PATH}")


if __name__ == "__main__":
    fps = step1_extract()
    step2_blur()
    step3_pack(fps)