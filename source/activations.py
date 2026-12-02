# -*- coding: utf-8 -*-
"""
Module: activations.py
Mô tả: Tự cài đặt các hàm kích hoạt (Activation Functions) và công thức đạo hàm tương ứng
       bằng các phép toán Tensor cơ bản của PyTorch (không sử dụng torch.nn.ReLU, torch.sigmoid,...).
"""

import torch


# ==============================================================================
# 1. HÀM KÍCH HOẠT SIGMOID VÀ ĐẠO HÀM
# ==============================================================================
def sigmoid(z: torch.Tensor) -> torch.Tensor:
    """
    Tính hàm kích hoạt Sigmoid: sigma(z) = 1 / (1 + exp(-z)).
    Áp dụng giới hạn giá trị (clamp) trong đoạn [-60, 60] để tránh tràn số mũ (overflow).
    """
    # Giới hạn biên giá trị đầu vào để exp(-z) không bị vô cực (Inf)
    z_clamped = torch.clamp(z, min=-60.0, max=60.0)
    # Tính giá trị Sigmoid theo công thức toán học
    return 1.0 / (1.0 + torch.exp(-z_clamped))


def sigmoid_derivative(a: torch.Tensor) -> torch.Tensor:
    """
    Tính đạo hàm hàm Sigmoid theo đầu ra đã kích hoạt a = sigmoid(z):
        sigma'(a) = a * (1 - a)
    """
    # Nhân từng phần tử giữa a và (1 - a)
    return a * (1.0 - a)


# ==============================================================================
# 2. HÀM KÍCH HOẠT TANH (HYPERBOLIC TANGENT) VÀ ĐẠO HÀM
# ==============================================================================
def tanh(z: torch.Tensor) -> torch.Tensor:
    """
    Tính hàm kích hoạt Tanh: tanh(z) = (exp(z) - exp(-z)) / (exp(z) + exp(-z)).
    Đưa giá trị đầu ra về khoảng (-1, 1), tâm đối xứng quanh 0.
    """
    # Giới hạn biên để tránh tràn số khi tính hàm mũ e^z và e^-z
    z_clamped = torch.clamp(z, min=-30.0, max=30.0)
    exp_pos = torch.exp(z_clamped)
    exp_neg = torch.exp(-z_clamped)
    # Chia hiệu cho tổng hai lũy thừa cơ số e
    return (exp_pos - exp_neg) / (exp_pos + exp_neg)


def tanh_derivative(a: torch.Tensor) -> torch.Tensor:
    """
    Tính đạo hàm hàm Tanh theo đầu ra đã kích hoạt a = tanh(z):
        tanh'(a) = 1 - a^2
    """
    # Bình phương từng phần tử của đầu ra đã kích hoạt và lấy 1 trừ đi
    return 1.0 - (a * a)


# ==============================================================================
# 3. HÀM KÍCH HOẠT RELU (RECTIFIED LINEAR UNIT) VÀ ĐẠO HÀM
# ==============================================================================
def relu(z: torch.Tensor) -> torch.Tensor:
    """
    Tính hàm kích hoạt ReLU: ReLU(z) = max(0, z).
    Giữ nguyên phần dương và gán bằng 0 cho các giá trị âm.
    """
    # Tạo tensor 0 cùng kích thước và kiểu dữ liệu với z rồi lấy phần tử lớn hơn
    zeros = torch.zeros_like(z)
    return torch.where(z > 0.0, z, zeros)


def relu_derivative(a: torch.Tensor) -> torch.Tensor:
    """
    Tính đạo hàm hàm ReLU theo đầu ra đã kích hoạt a = ReLU(z):
        ReLU'(a) = 1 nếu a > 0, ngược lại = 0.
    """
    # Trả về 1.0 tại các vị trí kích hoạt dương (> 0) và 0.0 tại các vị trí còn lại
    ones = torch.ones_like(a)
    zeros = torch.zeros_like(a)
    return torch.where(a > 0.0, ones, zeros)


# ==============================================================================
# BẢNG ÁNH XẠ (DISPATCHER) CHO PHÉP CHỌN LINH HOẠT TRONG MÔ HÌNH
# ==============================================================================
ACTIVATION_REGISTRY = {
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (tanh, tanh_derivative),
    "relu": (relu, relu_derivative),
}


def get_activation(name: str):
    """
    Trả về cặp (hàm_kích_hoạt, hàm_đạo_hàm) tương ứng với tên truyền vào.
    Hỗ trợ: 'sigmoid', 'tanh', 'relu'.
    """
    # Chuẩn hóa tên về chữ thường để tránh lỗi phân biệt hoa/thường
    key = name.strip().lower()
    if key not in ACTIVATION_REGISTRY:
        supported = ", ".join(ACTIVATION_REGISTRY.keys())
        raise ValueError(f"Hàm kích hoạt '{name}' không được hỗ trợ. Chọn một trong: {supported}")
    return ACTIVATION_REGISTRY[key]
