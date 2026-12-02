# -*- coding: utf-8 -*-
"""
Module: metrics.py
Mô tả: Tự cài đặt các độ đo đánh giá (Evaluation Metrics) cho bài toán phân lớp nhị phân:
       Confusion Matrix (TP, TN, FP, FN), Accuracy (%), Precision, Recall, F1-Score, Specificity.
"""

import torch


def _to_binary_tensors(y_true: torch.Tensor, y_prob: torch.Tensor, threshold: float = 0.5):
    """
    Hàm nội bộ chuẩn hóa nhãn thật và xác suất dự đoán về tensor 1D dạng nhị phân {0, 1}.
    """
    # Đưa về tensor phẳng 1 chiều trên CPU để thống kê an toàn, tránh lệch thiết bị (CPU/CUDA)
    true_flat = y_true.detach().cpu().reshape(-1).to(torch.int64)
    prob_flat = y_prob.detach().cpu().reshape(-1).to(torch.float32)
    # Áp dụng ngưỡng phân loại: >= threshold gán nhãn 1 (fire), ngược lại 0 (nofire)
    pred_flat = (prob_flat >= threshold).to(torch.int64)
    return true_flat, pred_flat


def compute_confusion_matrix(y_true: torch.Tensor, y_prob: torch.Tensor, threshold: float = 0.5) -> dict:
    """
    Tính ma trận nhầm lẫn (Confusion Matrix) gồm 4 thành phần cơ bản:
        - TP (True Positive): Thực tế là 1 (fire), dự đoán là 1 (fire)
        - TN (True Negative): Thực tế là 0 (nofire), dự đoán là 0 (nofire)
        - FP (False Positive): Thực tế là 0 (nofire), dự đoán nhầm là 1 (fire)
        - FN (False Negative): Thực tế là 1 (fire), dự đoán nhầm là 0 (nofire)
    """
    true_labels, pred_labels = _to_binary_tensors(y_true, y_prob, threshold)

    # Đếm từng trường hợp bằng phép so sánh logic trên Tensor
    tp = int(torch.sum((true_labels == 1) & (pred_labels == 1)).item())
    tn = int(torch.sum((true_labels == 0) & (pred_labels == 0)).item())
    fp = int(torch.sum((true_labels == 0) & (pred_labels == 1)).item())
    fn = int(torch.sum((true_labels == 1) & (pred_labels == 0)).item())

    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}


def compute_accuracy(y_true: torch.Tensor, y_prob: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Tính Độ chính xác - Accuracy (%) theo công thức:
        Accuracy (%) = (TP + TN) / (TP + TN + FP + FN) * 100
    """
    cm = compute_confusion_matrix(y_true, y_prob, threshold)
    total = cm["TP"] + cm["TN"] + cm["FP"] + cm["FN"]
    if total == 0:
        return 0.0
    return ((cm["TP"] + cm["TN"]) / total) * 100.0


def compute_precision(y_true: torch.Tensor, y_prob: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Tính Độ chuẩn xác - Precision (tỉ lệ dự đoán dương tính đúng):
        Precision = TP / (TP + FP)
    """
    cm = compute_confusion_matrix(y_true, y_prob, threshold)
    denom = cm["TP"] + cm["FP"]
    # Tránh chia cho 0 khi mô hình không dự đoán mẫu nào thuộc lớp dương
    return cm["TP"] / denom if denom > 0 else 0.0


def compute_recall(y_true: torch.Tensor, y_prob: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Tính Độ nhạy / Độ phủ - Recall (Sensitivity):
        Recall = TP / (TP + FN)
    Đo khả năng phát hiện đúng các ảnh thực sự có cháy (fire).
    """
    cm = compute_confusion_matrix(y_true, y_prob, threshold)
    denom = cm["TP"] + cm["FN"]
    return cm["TP"] / denom if denom > 0 else 0.0


def compute_f1_score(y_true: torch.Tensor, y_prob: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Tính chỉ số F1-Score (trung bình điều hòa giữa Precision và Recall):
        F1 = 2 * (Precision * Recall) / (Precision + Recall)
    """
    precision = compute_precision(y_true, y_prob, threshold)
    recall = compute_recall(y_true, y_prob, threshold)
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0.0 else 0.0


def compute_specificity(y_true: torch.Tensor, y_prob: torch.Tensor, threshold: float = 0.5) -> float:
    """
    Tính Độ đặc hiệu - Specificity (True Negative Rate):
        Specificity = TN / (TN + FP)
    """
    cm = compute_confusion_matrix(y_true, y_prob, threshold)
    denom = cm["TN"] + cm["FP"]
    return cm["TN"] / denom if denom > 0 else 0.0


def evaluate_all_metrics(y_true: torch.Tensor, y_prob: torch.Tensor, threshold: float = 0.5) -> dict:
    """
    Tính toán toàn bộ bộ chỉ số đánh giá cho bài toán phân lớp nhị phân.
    Trả về dictionary gồm Confusion Matrix và các độ đo Accuracy (%), Precision, Recall, F1, Specificity.
    """
    cm = compute_confusion_matrix(y_true, y_prob, threshold)
    tp, tn, fp, fn = cm["TP"], cm["TN"], cm["FP"], cm["FN"]
    total = tp + tn + fp + fn

    accuracy = ((tp + tn) / total) * 100.0 if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "total": total,
        "accuracy_pct": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "specificity": specificity,
    }
