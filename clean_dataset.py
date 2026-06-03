import os
import glob

# 👇 请把这里的路径替换为你刚刚下载的新 REVD 序列的路径
base_dir = '/mnt/c/Users/Yang/Desktop/mafnet/EFNet-main/datasets/REVD/test/2023_07_10_15_15_10'

blur_dir = os.path.join(base_dir, 'blur')
sharp_dir = os.path.join(base_dir, 'sharp')
event_dir = os.path.join(base_dir, 'warped_events')

def get_stems(folder, ext):
    if not os.path.exists(folder):
        print(f"[-] 找不到文件夹: {folder}")
        return set()
    files = glob.glob(os.path.join(folder, f'*{ext}'))
    return set([os.path.splitext(os.path.basename(f))[0] for f in files])

# 获取各自的纯文件名（不带后缀）
blur_stems = get_stems(blur_dir, '.png')
sharp_stems = get_stems(sharp_dir, '.png')
event_stems = get_stems(event_dir, '.npz')

# 求三个文件夹的绝对交集
valid_stems = blur_stems & sharp_stems & event_stems

print(f"[+] 发现文件 -> Blur: {len(blur_stems)} | Sharp: {len(sharp_stems)} | Events: {len(event_stems)}")
print(f"[+] 完美对齐的有效交集共有: {len(valid_stems)} 组\n")

# 清理未对齐的文件
def clean_orphans(folder, ext, valid_set):
    count = 0
    for f in glob.glob(os.path.join(folder, f'*{ext}')):
        stem = os.path.splitext(os.path.basename(f))[0]
        if stem not in valid_set:
            os.remove(f)
            count += 1
    return count

if len(valid_stems) > 0:
    print("开始清理未对齐的数据...")
    print(f"删除了 {clean_orphans(blur_dir, '.png', valid_stems)} 个多余的 blur 图片")
    print(f"删除了 {clean_orphans(sharp_dir, '.png', valid_stems)} 个多余的 sharp 图片")
    print(f"删除了 {clean_orphans(event_dir, '.npz', valid_stems)} 个多余的 event 数据")
    print("\n✅ 数据清洗完成！现在这三个文件夹里的文件绝对一一对应。")
else:
    print("❌ 警告：交集数量为 0，请检查文件路径或文件夹命名是否正确！")