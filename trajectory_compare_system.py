# coding=utf-8
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# =========================
# 1. 读取数据
# =========================
def load_csv(path):
    df = pd.read_csv(path)

    df = df.rename(columns={
        'frame_id': 'frame',
        'fish_x': 'x',
        'fish_y': 'y',
        'fish_z': 'z'
    })

    return df[['frame', 'x', 'y', 'z']].values


# =========================
# 2. 插值对齐
# =========================
def interpolate_trajectory(data, target_frames):
    frames = data[:, 0]
    coords = data[:, 1:]

    interp_func = interp1d(frames, coords, axis=0, kind='linear', fill_value="extrapolate")
    return interp_func(target_frames)


# =========================
# 3. 误差计算（升级版）
# =========================
def compute_position_error(gt, pred):
    error = np.linalg.norm(gt - pred, axis=1)
    return error, np.mean(error)


def compute_velocity(traj):
    return np.linalg.norm(np.diff(traj, axis=0), axis=1)


def compute_velocity_error(gt, pred):
    v1 = compute_velocity(gt)
    v2 = compute_velocity(pred)

    min_len = min(len(v1), len(v2))
    error = np.abs(v1[:min_len] - v2[:min_len])

    return error, np.mean(error)


# ⭐ 轨迹尺度（归一化）
def compute_scale(traj):
    min_vals = np.min(traj, axis=0)
    max_vals = np.max(traj, axis=0)
    return np.linalg.norm(max_vals - min_vals)


# ⭐ 相对误差
def compute_relative_error(pos_error, scale):
    rel_error = pos_error / scale * 100
    return rel_error, np.mean(rel_error)


# =========================
# 4. 绘图
# =========================
def plot_error_curve(error, save_path, title):
    plt.figure()
    plt.plot(error)
    plt.title(title)
    plt.xlabel("帧")
    plt.ylabel("误差")
    plt.savefig(save_path)
    plt.close()


def plot_trajectory(gt, pred, save_path):
    from mpl_toolkits.mplot3d import Axes3D

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    ax.plot(gt[:, 0], gt[:, 1], gt[:, 2], label='原视频轨迹')
    ax.plot(pred[:, 0], pred[:, 1], pred[:, 2], label='抽帧轨迹')

    ax.legend()
    plt.savefig(save_path)
    plt.close()


# =========================
# 5. 核心流程
# =========================
def run_compare(gt_path, pred_path, output_dir, log_func=None):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    log_func("读取数据...")
    gt = load_csv(gt_path)
    pred = load_csv(pred_path)

    log_func("时间对齐（插值）...")
    max_frame = int(min(gt[-1, 0], pred[-1, 0]))
    target_frames = np.arange(0, max_frame)

    gt_interp = interpolate_trajectory(gt, target_frames)
    pred_interp = interpolate_trajectory(pred, target_frames)

    log_func("计算误差...")

    # 绝对误差
    pos_error, pos_mean = compute_position_error(gt_interp, pred_interp)

    # 尺度
    scale = compute_scale(gt_interp)

    # 相对误差
    rel_error, rel_mean = compute_relative_error(pos_error, scale)

    # 速度误差
    vel_error, vel_mean = compute_velocity_error(gt_interp, pred_interp)

    log_func("生成图像...")
    plot_error_curve(pos_error, os.path.join(output_dir, "position_error.png"), "绝对误差曲线")
    plot_error_curve(rel_error, os.path.join(output_dir, "relative_error.png"), "相对误差曲线")
    plot_trajectory(gt_interp, pred_interp, os.path.join(output_dir, "trajectory_compare.png"))

    result_text = (
        f"\n===== 误差分析结果 =====\n"
        f"平均绝对误差: {pos_mean:.4f}\n"
        f"平均相对误差: {rel_mean:.2f}%\n"
        f"平均速度误差: {vel_mean:.4f}\n"
        f"归一化尺度: {scale:.4f}\n"
    )

    with open(os.path.join(output_dir, "result.txt"), "w", encoding="utf-8") as f:
        f.write(result_text)

    log_func(result_text)

    return result_text


# =========================
# 6. GUI界面
# =========================
class CompareGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("轨迹误差分析系统")
        self.root.geometry("850x520")

        self.gt_path = ""
        self.pred_path = ""
        self.output_dir = ""

        self.build_ui()

    def build_ui(self):
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)

        left_frame = ttk.LabelFrame(main_frame, text="数据选择")
        left_frame.pack(side="left", fill="y", padx=5)

        right_frame = ttk.LabelFrame(main_frame, text="方法说明")
        right_frame.pack(side="right", fill="both", expand=True, padx=5)

        # 左侧
        ttk.Button(left_frame, text="选择原始CSV", command=self.select_gt).pack(pady=10)
        self.gt_label = ttk.Label(left_frame, text="未选择", wraplength=200)
        self.gt_label.pack()

        ttk.Button(left_frame, text="选择抽帧CSV", command=self.select_pred).pack(pady=10)
        self.pred_label = ttk.Label(left_frame, text="未选择", wraplength=200)
        self.pred_label.pack()

        ttk.Button(left_frame, text="选择输出目录", command=self.select_output).pack(pady=10)
        self.output_label = ttk.Label(left_frame, text="未选择", wraplength=200)
        self.output_label.pack()

        # 右侧说明（升级版）
        info_text = tk.Text(right_frame, wrap="word")
        info_text.pack(fill="both", expand=True)

        info_text.insert("1.0", """【误差分析方法说明】

1. 时间对齐：
采用线性插值（Linear Interpolation），
将不同帧率轨迹映射到统一时间轴。

2. 绝对误差（Absolute Error）：
基于欧氏距离计算空间偏差，
反映真实位置误差（单位同坐标）。

3. 相对误差（Relative Error）：
对绝对误差进行归一化处理：
相对误差 = 误差 / 轨迹尺度 × 100%
用于衡量误差占整体运动范围的比例。

4. 归一化尺度（Scale）：
采用轨迹空间范围（最大值-最小值），
用于统一不同数据的比较标准。

5. 速度误差：
基于帧间差分计算，
反映运动变化偏差。

说明：
降帧会降低时间分辨率，
可能导致轨迹细节与高频运动信息丢失。
""")

        info_text.config(state="disabled")

        # 日志
        self.log_text = tk.Text(self.root, height=10)
        self.log_text.pack(fill="both", expand=True, padx=10)

        ttk.Button(self.root, text="开始分析", command=self.start).pack(pady=10)

    def log(self, msg):
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.root.update()

    def select_gt(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if path:
            self.gt_path = path
            self.gt_label.config(text=path)

    def select_pred(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if path:
            self.pred_path = path
            self.pred_label.config(text=path)

    def select_output(self):
        path = filedialog.askdirectory()
        if path:
            self.output_dir = path
            self.output_label.config(text=path)

    def start(self):
        if not self.gt_path or not self.pred_path:
            messagebox.showwarning("提示", "请选择CSV文件")
            return

        if not self.output_dir:
            messagebox.showwarning("提示", "请选择输出目录")
            return

        try:
            run_compare(self.gt_path, self.pred_path, self.output_dir, self.log)
        except Exception as e:
            messagebox.showerror("错误", str(e))


# =========================
# 7. 运行
# =========================
if __name__ == "__main__":
    root = tk.Tk()
    app = CompareGUI(root)
    root.mainloop()