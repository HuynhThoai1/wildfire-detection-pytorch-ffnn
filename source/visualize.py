# -*- coding: utf-8 -*-
"""
Module: visualize.py
Mô tả: Tự động vẽ và lưu 04 biểu đồ thực nghiệm chất lượng cao (300 DPI) vào thư mục source/outputs/:
       1. 01_augmentation_grid.png       : Lưới ảnh mẫu trước và sau Data Augmentation.
       2. 03_weight_init_convergence.png : So sánh tốc độ hội tụ giữa Random Normal, Xavier và He.
       3. 04_train_val_loss_curve.png    : Đường cong Loss & Accuracy trên tập Train và Validation.
       4. 05_test_confusion_matrix.png   : Ma trận nhầm lẫn (TP, TN, FP, FN) và bảng độ đo trên Test.
"""

import random
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")  # Sử dụng backend không giao diện để xuất file ảnh ổn định
import matplotlib.pyplot as plt
import numpy as np

from dataset import (
    apply_augmentations,
    random_brightness_contrast,
    random_horizontal_flip,
    random_rotation,
)


# Thiết lập font chữ và phong cách hiển thị chung cho toàn bộ biểu đồ
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False


def _ensure_output_dir(output_dir: str) -> Path:
    """Đảm bảo thư mục lưu biểu đồ tồn tại trước khi ghi file."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


# ==============================================================================
# 1. VẼ LƯỚI ẢNH MẪU TRƯỚC VÀ SAU KHI TĂNG CƯỜNG DỮ LIỆU
# ==============================================================================
def plot_augmentation_grid(dataset_pipeline, output_dir: str, seed: int = 42) -> Path:
    """
    Vẽ lưới ảnh so sánh ảnh gốc (Original) của 2 lớp (No Fire / Fire)
    với các biến thể sau khi thực hiện Data Augmentation.
    """
    out_path = _ensure_output_dir(output_dir) / "01_augmentation_grid.png"
    rng = random.Random(seed)

    # Tìm 2 ảnh đại diện cho lớp No Fire (0) và 2 ảnh cho lớp Fire (1)
    y_flat = dataset_pipeline.y_train.reshape(-1).numpy()
    idx_nofire = np.where(y_flat == 0)[0][:2]
    idx_fire = np.where(y_flat == 1)[0][:2]
    sample_indices = list(idx_nofire) + list(idx_fire)
    row_titles = ["No Fire (0) #1", "No Fire (0) #2", "Fire (1) #1", "Fire (1) #2"]

    col_titles = [
        "Original\n(64x64x3)",
        "Horizontal Flip\n(Lật ngang)",
        "Random Rotation\n(Xoay [-15°, +15°])",
        "Brightness/Contrast\n(Sáng & Tương phản)",
        "Combined\n(Tổ hợp Augmentation)",
    ]

    fig, axes = plt.subplots(len(sample_indices), len(col_titles), figsize=(15, 11.5))
    fig.suptitle(
        "Minh họa Tăng cường Dữ liệu (Data Augmentation) trên Tập Train — Wildfire Detection",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )

    for r_idx, sample_idx in enumerate(sample_indices):
        orig = dataset_pipeline.train_imgs[sample_idx]
        # Tạo từng biến thể riêng biệt để dễ quan sát trực quan
        flipped = random_horizontal_flip(orig, p=1.0)
        rotated = random_rotation(orig, max_angle=15.0, p=1.0, rng=rng)
        jittered = random_brightness_contrast(
            orig, alpha_range=(1.12, 1.25), beta_range=(0.06, 0.12), p=1.0, rng=rng
        )
        combined = apply_augmentations(orig, rng=rng)

        variants = [orig, flipped, rotated, jittered, combined]
        for c_idx, img_show in enumerate(variants):
            ax = axes[r_idx, c_idx]
            ax.imshow(np.clip(img_show, 0.0, 1.0))
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=11, fontweight="bold", pad=10)
            if c_idx == 0:
                ax.set_ylabel(
                    row_titles[r_idx],
                    fontsize=11,
                    fontweight="bold",
                    color="#1B5E20" if r_idx < 2 else "#B71C1C",
                    labelpad=10,
                )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ==============================================================================
# 2. VẼ BIỂU ĐỒ SO SÁNH TỐC ĐỘ HỘI TỤ GIỮA CÁC PHƯƠNG PHÁP KHỞI TẠO TRỌNG SỐ
# ==============================================================================
def plot_weight_init_convergence(init_histories: Dict[str, Dict[str, List[float]]], output_dir: str) -> Path:
    """
    Vẽ biểu đồ so sánh Training Loss và Validation Accuracy giữa 3 phương pháp khởi tạo trọng số:
    Random Normal (Baseline), Xavier (Glorot) và He (Kaiming).
    """
    out_path = _ensure_output_dir(output_dir) / "03_weight_init_convergence.png"

    styles = {
        "Random Normal (std=1.0)": {"color": "#D32F2F", "ls": "--", "marker": "o"},
        "Xavier / Glorot": {"color": "#1976D2", "ls": "-.", "marker": "s"},
        "He / Kaiming": {"color": "#2E7D32", "ls": "-", "marker": "^"},
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    fig.suptitle(
        "So sánh Tốc độ Hội tụ theo Phương pháp Khởi tạo Trọng số (Cùng cấu hình huấn luyện)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    for label, hist in init_histories.items():
        epochs = range(1, len(hist["train_loss"]) + 1)
        st = styles.get(label, {"color": None, "ls": "-", "marker": "o"})
        mark_every = max(1, len(hist["train_loss"]) // 10)

        axes[0].plot(
            epochs,
            hist["train_loss"],
            label=f"{label} (cuối: {hist['train_loss'][-1]:.4f})",
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            markevery=mark_every,
            linewidth=2.2,
            markersize=6,
        )
        axes[1].plot(
            epochs,
            hist["val_acc"],
            label=f"{label} (max: {max(hist['val_acc']):.2f}%)",
            color=st["color"],
            linestyle=st["ls"],
            marker=st["marker"],
            markevery=mark_every,
            linewidth=2.2,
            markersize=6,
        )

    axes[0].set_title("Đường cong Hàm mất mát Tập Train (Training Loss)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Binary Cross-Entropy Loss", fontsize=11)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=9.5, frameon=True)

    axes[1].set_title("Độ chính xác Tập Validation (Validation Accuracy %)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Accuracy (%)", fontsize=11)
    axes[1].set_ylim(40, 100)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=9.5, loc="lower right", frameon=True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ==============================================================================
# 3. VẼ ĐƯỜNG CONG LOSS & ACCURACY TRÊN TẬP TRAIN VÀ VALIDATION
# ==============================================================================
def plot_train_val_loss_curve(history: Dict[str, List[float]], output_dir: str, title_suffix: str = "") -> Path:
    """
    Vẽ đường cong hàm mất mát (Loss curve) và độ chính xác (Accuracy curve)
    trên cả hai tập Train và Validation qua các epoch, đánh dấu Best Epoch.
    """
    out_path = _ensure_output_dir(output_dir) / "04_train_val_loss_curve.png"
    epochs = range(1, len(history["train_loss"]) + 1)
    best_ep = history.get("best_epoch", int(np.argmin(history["val_loss"])) + 1)
    best_vl = history["val_loss"][best_ep - 1]
    best_va = history["val_acc"][best_ep - 1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        f"Quá trình Huấn luyện & Kiểm định Mô hình Tốt nhất {title_suffix}".strip(),
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    # Biểu đồ bên trái: Train Loss vs Val Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", color="#1565C0", linewidth=2.3)
    axes[0].plot(epochs, history["val_loss"], label="Validation Loss", color="#E65100", linewidth=2.3)
    axes[0].scatter([best_ep], [best_vl], color="#C62828", s=80, zorder=5, label=f"Best Val Loss (Ep {best_ep}: {best_vl:.4f})")
    axes[0].axvline(best_ep, color="#C62828", linestyle="--", alpha=0.45)
    axes[0].set_title("Đường cong Hàm mất mát (Loss Curve)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("BCE Loss", fontsize=11)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=9.5)

    # Biểu đồ bên phải: Train Acc vs Val Acc
    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy (%)", color="#2E7D32", linewidth=2.3)
    axes[1].plot(epochs, history["val_acc"], label="Validation Accuracy (%)", color="#6A1B9A", linewidth=2.3)
    axes[1].scatter([best_ep], [best_va], color="#C62828", s=80, zorder=5, label=f"Val Acc tại Best Ep: {best_va:.2f}%")
    axes[1].axvline(best_ep, color="#C62828", linestyle="--", alpha=0.45)
    axes[1].set_title("Độ chính xác theo Epoch (Accuracy %)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Accuracy (%)", fontsize=11)
    axes[1].set_ylim(45, 102)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=9.5, loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ==============================================================================
# 4. VẼ MA TRẬN NHẦM LẪN (CONFUSION MATRIX) & TỔNG HỢP ĐỘ ĐO TRÊN TẬP TEST
# ==============================================================================
def plot_test_confusion_matrix(metrics_dict: Dict[str, float], output_dir: str) -> Path:
    """
    Trực quan hóa Ma trận nhầm lẫn (TN, FP, FN, TP) trên tập Test
    kèm biểu đồ cột tổng hợp các độ đo đánh giá tự cài đặt.
    """
    out_path = _ensure_output_dir(output_dir) / "05_test_confusion_matrix.png"

    tn, fp = metrics_dict["TN"], metrics_dict["FP"]
    fn, tp = metrics_dict["FN"], metrics_dict["TP"]
    cm_matrix = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    total = max(metrics_dict["total"], 1)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.suptitle(
        f"Đánh giá Mô hình trên Tập Test (N = {total} ảnh, Ngưỡng = 0.5)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    # Phần 1: Heatmap Ma trận nhầm lẫn
    im = axes[0].imshow(cm_matrix, cmap="Blues", interpolation="nearest")
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    class_names = ["No Fire (0)", "Fire (1)"]
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(class_names, fontsize=10.5, fontweight="bold")
    axes[0].set_yticklabels(class_names, fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Nhãn Dự đoán (Predicted)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Nhãn Thực tế (Actual)", fontsize=11, fontweight="bold")
    axes[0].set_title("Ma trận Nhầm lẫn (Confusion Matrix)", fontsize=12, fontweight="bold")

    cell_tags = [["TN", "FP"], ["FN", "TP"]]
    thresh = cm_matrix.max() / 2.0
    for i in range(2):
        for j in range(2):
            val = cm_matrix[i, j]
            pct = (val / total) * 100.0
            txt_color = "white" if val > thresh else "#111111"
            axes[0].text(
                j,
                i,
                f"{cell_tags[i][j]}\n{val}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=12,
                fontweight="bold",
            )

    # Phần 2: Biểu đồ cột tổng hợp các độ đo (%)
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "Specificity"]
    metric_vals = [
        metrics_dict["accuracy_pct"],
        metrics_dict["precision"] * 100.0,
        metrics_dict["recall"] * 100.0,
        metrics_dict["f1_score"] * 100.0,
        metrics_dict["specificity"] * 100.0,
    ]
    colors = ["#1565C0", "#00838F", "#2E7D32", "#EF6C00", "#6A1B9A"]

    bars = axes[1].bar(metric_names, metric_vals, color=colors, width=0.58, edgecolor="#212121", linewidth=0.8)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Giá trị (%)", fontsize=11)
    axes[1].set_title("Tổng hợp Độ đo Đánh giá trên Tập Test", fontsize=12, fontweight="bold")
    axes[1].grid(axis="y", linestyle=":", alpha=0.6)

    for bar, val in zip(bars, metric_vals):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 2.0,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#212121",
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path
