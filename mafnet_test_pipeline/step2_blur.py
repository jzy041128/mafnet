import cv2
import numpy as np
import os
import glob

def generate_blur_images(clear_folder, blur_folder, window_size=9):
    os.makedirs(blur_folder, exist_ok=True)
    
    frame_paths = sorted(glob.glob(os.path.join(clear_folder, '*.png')))
    num_frames = len(frame_paths)
    
    if num_frames < window_size:
        print("错误：视频帧数少于窗口大小！")
        return

    print(f"开始合成模糊图，融合窗口大小: {window_size} 帧")
    
    for i in range(num_frames - window_size + 1):
        blur_accumulator = None
        
        for j in range(window_size):
            img = cv2.imread(frame_paths[i + j]).astype(np.float32)
            if blur_accumulator is None:
                blur_accumulator = img
            else:
                blur_accumulator += img
                
        blur_img = (blur_accumulator / window_size).astype(np.uint8)
        
        # 命名极其重要：标明这张模糊图是由哪几帧合成的
        out_name = f"blur_{i:06d}_to_{i+window_size-1:06d}.png"
        cv2.imwrite(os.path.join(blur_folder, out_name), blur_img)
        
        if i % 50 == 0:
            print(f"已生成模糊图: {out_name}")
            
    print("模糊图合成完毕！")

if __name__ == "__main__":
    CLEAR_DIR = './clear_frames'
    BLUR_DIR = './blur_frames'
    generate_blur_images(CLEAR_DIR, BLUR_DIR, window_size=9)