import os
import cv2
import glob
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# 你的场外裁判：真正的高清原图
gt_dir = "/mnt/c/Users/Yang/Desktop/mafnet_test_pipeline/clear_frames"
# 你目前的输出路径
restored_dir = "/mnt/c/Users/Yang/Desktop/mafnet/EFNet-main/results/MAFNet_Test_MyVideo/visualization/MAFNet_Test_MyVideo"

def main():
    gt_paths = sorted(glob.glob(os.path.join(gt_dir, "*.png")))
    
    # 核心过滤：只读取生成的清晰图，排除掉结尾是 _lq.png 的模糊输入图
    all_pngs = sorted(glob.glob(os.path.join(restored_dir, "*.png")))
    restored_paths = [f for f in all_pngs if not f.endswith("_lq.png")]

    if not restored_paths:
        print("❌ 还没有找到任何生成好的结果图片，请再等几秒钟...")
        return

    # 因为 v2e 窗口融合，生成的结果图会比原图少几帧，这里自动截取中间对齐的部分
    window_offset = 4 # (9帧窗口的中心)
    
    # 精华所在：不论模型跑出了多少张，我就只测多少张！
    min_len = len(restored_paths)
    
    total_psnr = 0.0
    total_ssim = 0.0

    print(f"📊 正在测评目前已生成的 {min_len} 张图像...")
    
    for i in range(min_len):
        img_gt = cv2.imread(gt_paths[i + window_offset])[:, :, ::-1]
        img_res = cv2.imread(restored_paths[i])[:, :, ::-1]

        # 确保尺寸一致
        if img_gt.shape != img_res.shape:
            img_res = cv2.resize(img_res, (img_gt.shape[1], img_gt.shape[0]))

        total_psnr += psnr(img_gt, img_res, data_range=255)
        total_ssim += ssim(img_gt, img_res, data_range=255, channel_axis=2)

    print("\n" + "="*40)
    print(f"🏆 当前 {min_len} 张图的平均成绩:")
    print(f"PSNR: {total_psnr / min_len:.2f} dB")
    print(f"SSIM: {total_ssim / min_len:.4f}")
    print("="*40)

if __name__ == "__main__":
    main()