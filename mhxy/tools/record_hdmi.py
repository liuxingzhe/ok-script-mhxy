"""在脚本机直接运行，录制 HDMI 中的游戏窗口。关闭窗口或按 Esc 保存退出。"""
import csv
from collections import deque
import shutil
import sys
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import cv2

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT.parent))

from mhxy.config.device import WINDOW
from mhxy.core.vision.detector import Vision, single_window
from mhxy.core.device.camera import Camera

OUTPUT = ROOT / "video/raw"
FPS = 60              # 输出帧率，性能不足可改成 30
SEGMENT = 300         # 每段秒数
MIN_FREE_GB = 2       # 剩余空间不足时停止并保存


def record(camera, stop, folder, preview_frames=None):
    """按采集时间写入恒定帧率视频。缺帧沿用上一帧，CSV 保留真实来源。"""
    folder.mkdir(parents=True, exist_ok=False)
    vision = Vision()
    writer = previous = None
    count = part = seq = 0
    first = None
    try:
        with (folder / "frames.csv").open("w", newline="", encoding="utf8") as log:
            rows = csv.writer(log)
            rows.writerow(["part", "frame", "camera_seq", "capture_ms"])
            while not stop.is_set():
                sample = camera.wait_frame(after=seq, timeout=3 if seq else 10)
                if sample is None:
                    if stop.is_set():
                        break
                    raise RuntimeError("未收到 HDMI 新帧，请检查采集卡、信号及设备占用")
                full, seq, stamp = sample
                _, window = single_window(vision, full)
                frame = window["frame"] if window else None
                if preview_frames is not None:
                    preview_frames.append(frame)
                if frame is None:
                    # 窗口丢失时暂停，不写桌面，也不补录暂停期间的静止帧。
                    previous = None
                    continue
                sample = frame, seq, stamp
                if previous is None:
                    start = stamp - count / FPS
                    if first is None:
                        first = stamp
                slot = round((stamp - start) * FPS)
                if slot - count > FPS * 3:
                    raise RuntimeError("采集或编码中断超过 3 秒，已停止录制")
                while count <= slot:
                    if count % FPS == 0 and shutil.disk_usage(folder).free < MIN_FREE_GB * 1024**3:
                        raise RuntimeError("磁盘剩余空间不足，已停止录制")
                    index = count % (FPS * SEGMENT)
                    if index == 0:
                        if writer is not None:
                            writer.release()
                            log.flush()
                        part += 1
                        path = folder / f"{part:03}.mp4"
                        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, WINDOW)
                        if not writer.isOpened():
                            raise RuntimeError(f"无法创建 MP4 文件：{path}")
                        print("录制中", path, flush=True)
                    image, source, captured = sample if count == slot else previous
                    writer.write(image)
                    rows.writerow([part, index, source, round((captured - first) * 1000, 3)])
                    count += 1
                previous = sample
    finally:
        if writer is not None:
            writer.release()
        camera.close()
    return count


def main():
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.title("HDMI 录制 · Esc 停止并保存")
    preview = tk.Label(root, bg="black")
    preview.pack()
    status = tk.StringVar(value="等待 HDMI 画面…")
    tk.Label(root, textvariable=status).pack()
    camera, stop = Camera(), Event()
    frames = deque(maxlen=1)
    folder = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    def refresh():
        if job.done():
            try:
                count = job.result()
                print(f"录制结束，共 {count / FPS:.1f} 秒：{folder}", flush=True)
            except Exception as exc:
                messagebox.showerror("录制停止", f"{exc}\n请检查目录：{folder}")
            root.destroy()
            return
        root.after(100, refresh)
        if stop.is_set():
            status.set("正在保存，请稍候…")
            return
        if not frames:
            return
        frame = frames[-1]
        if frame is None:
            preview.configure(image="")
            status.set("暂停录制，等待完整的梦幻西游窗口…")
        else:
            preview.image = tk.PhotoImage(data=cv2.imencode(".ppm", frame)[1].tobytes(), format="PPM")
            preview.configure(image=preview.image)
            status.set(f"录制中  |  HDMI {camera.rate.fps:.1f} FPS  |  {folder.name}")

    tk.Button(root, text="停止并保存", command=stop.set, width=30).pack(pady=8)
    root.protocol("WM_DELETE_WINDOW", stop.set)
    root.bind("<Escape>", lambda event: stop.set())
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(record, camera, stop, folder, frames)
        root.after(100, refresh)
        try:
            root.mainloop()
        finally:
            stop.set()


if __name__ == "__main__":
    main()
