import cv2
import os

def extract_frames(video_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"正在处理视频... FPS: {fps}, 总帧数: {total_frames}")
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        out_path = os.path.join(output_folder, f"{frame_idx:06d}.png")
        cv2.imwrite(out_path, frame)
        
        if frame_idx % 100 == 0:
            print(f"已提取 {frame_idx} 帧...")
        frame_idx += 1
        
    cap.release()
    print(f"提取完成！共保存 {frame_idx} 张高清帧到 {output_folder} 目录。")

if __name__ == "__main__":
    VIDEO_FILE = './source_video/my_video.mp4'
    CLEAR_DIR = './clear_frames'
    extract_frames(VIDEO_FILE, CLEAR_DIR)