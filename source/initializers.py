# -*- coding: utf-8 -*-
"""
Module: initializers.py
Mô tả: Tự cài đặt các phương pháp khởi tạo trọng số (Weight Initialization)
       thay thế cho khởi tạo ngẫu nhiên phân phối chuẩn mặc định (torch.randn).
"""

import math
import torch


# ==============================================================================
# 1. KHỞI TẠO MẶC ĐỊNH: PHÂN PHỐI CHUẨN NGẪU NHIÊN (RANDOM NORMAL BASELINE)
# ==============================================================================
def init_random_normal(fan_in: int, fan_out: int, std: float = 1.0,
                       device: torch.device = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Khởi tạo ma trận trọng số theo phân phối chuẩn ngẫu nhiên N(0, std^2):
        W = torch.randn(fan_in, fan_out) * std
    Mặc định std = 1.0 tương ứng với cài đặt cơ bản trong tài liệu PyTorch #01.
    """
    # Sinh ma trận ngẫu nhiên phân phối chuẩn tắc N(0, 1) rồi nhân với độ lệch chuẩn std
    weights = torch.randn((fan_in, fan_out), device=device, dtype=dtype) * std
    return weights


# ==============================================================================
# 2. KHỞI TẠO XAVIER / GLOROT NORMAL (PHÙ HỢP VỚI SIGMOID / TANH)
# ==============================================================================
def init_xavier_normal(fan_in: int, fan_out: int,
                       device: torch.device = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Khởi tạo trọng số theo phương pháp Xavier (Glorot Normal):
        Var(W) = 2 / (fan_in + fan_out)
        std = sqrt(2 / (fan_in + fan_out))
    Giúp duy trì phương sai tín hiệu và gradient ổn định qua các tầng với Sigmoid/Tanh.
    """
    # Tính độ lệch chuẩn chuẩn hóa theo tổng số nút vào và ra
    std = math.sqrt(2.0 / (fan_in + fan_out))
    # Nhân tensor phân phối chuẩn N(0, 1) với std vừa tính
    weights = torch.randn((fan_in, fan_out), device=device, dtype=dtype) * std
    return weights


# ==============================================================================
# 3. KHỞI TẠO HE / KAIMING NORMAL (PHÙ HỢP VỚI RELU)
# ==============================================================================
def init_he_normal(fan_in: int, fan_out: int,
                   device: torch.device = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Khởi tạo trọng số theo phương pháp He (Kaiming Normal):
        Var(W) = 2 / fan_in
        std = sqrt(2 / fan_in)
    Bù đắp cho việc hàm ReLU triệt tiêu một nửa không gian âm, tránh tắt nơ-ron (dying ReLU).
    """
    # Tính độ lệch chuẩn dựa trên số chiều đầu vào fan_in
    std = math.sqrt(2.0 / fan_in)
    # Sinh ma trận trọng số theo phân phối N(0, 2 / fan_in)
    weights = torch.randn((fan_in, fan_out), device=device, dtype=dtype) * std
    return weights


# ==============================================================================
# HÀM KHỞI TẠO BIAS VÀ BỘ CHỌN PHƯƠNG PHÁP KHỞI TẠO
# ==============================================================================
def init_zeros_bias(fan_out: int, device: torch.device = None,
                    dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Khởi tạo vector độ lệch (bias) toàn giá trị 0 với kích thước (1, fan_out).
    """
    return torch.zeros((1, fan_out), device=device, dtype=dtype)


INITIALIZER_REGISTRY = {
    "random_normal": init_random_normal,
    "xavier": init_xavier_normal,
    "he": init_he_normal,
}


def initialize_weights(method: str, fan_in: int, fan_out: int,
                       std: float = 1.0, device: torch.device = None,
                       dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """
    Hàm điều phối khởi tạo ma trận trọng số dựa trên tên phương pháp:
    - 'random_normal': Phân phối chuẩn mặc định (có thể truyền std).
    - 'xavier': Khởi tạo Xavier/Glorot Normal.
    - 'he': Khởi tạo He/Kaiming Normal.
    """
    key = method.strip().lower()
    if key not in INITIALIZER_REGISTRY:
        supported = ", ".join(INITIALIZER_REGISTRY.keys())
        raise ValueError(f"Phương pháp khởi tạo '{method}' không hợp lệ. Chọn: {supported}")

    if key == "random_normal":
        return init_random_normal(fan_in, fan_out, std=std, device=device, dtype=dtype)
    return INITIALIZER_REGISTRY[key](fan_in, fan_out, device=device, dtype=dtype)
