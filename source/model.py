# -*- coding: utf-8 -*-
"""
Module: model.py
Mô tả: Xây dựng kiến trúc mạng nơ-ron truyền thẳng đa tầng (Multi-Layer Perceptron - BinaryMLP)
       kế thừa từ torch.nn.Module cho bài toán phân lớp ảnh nhị phân.
       - Đầu vào: Vector ảnh 1D đã trải phẳng (D = C * H * W).
       - Cài đặt thủ công hoàn toàn hàm kích hoạt (activations.py), khởi tạo trọng số (initializers.py),
         lan truyền xuôi (forward) và lan truyền ngược (backward) theo phong cách tài liệu PyTorch #01.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from activations import get_activation, sigmoid, sigmoid_derivative
from initializers import init_zeros_bias, initialize_weights
from metrics import compute_accuracy


class BinaryMLP(nn.Module):
    """
    Mạng nơ-ron truyền thẳng (MLP / FFNN) cho bài toán phân loại nhị phân.
    Kiến trúc mặc định: Input (D) -> Hidden 1 (256) -> Hidden 2 (64) -> Output (1).
    """

    def __init__(
        self,
        input_size: int = 12288,
        hidden_sizes: Tuple[int, ...] = (256, 64),
        output_size: int = 1,
        hidden_activation: str = "relu",
        init_method: str = "he",
        random_std: float = 1.0,
        seed: int = 42,
    ):
        """
        Khởi tạo mạng BinaryMLP với hàm kích hoạt và phương pháp khởi tạo trọng số tùy chọn.
        Tham số:
            - input_size: Số chiều vector ảnh 1D sau khi trải phẳng (mặc định 3*64*64 = 12288).
            - hidden_sizes: Số nơ-ron tại các tầng ẩn (mặc định (256, 64)).
            - output_size: Số nơ-ron đầu ra (mặc định 1 cho xác suất phân lớp nhị phân).
            - hidden_activation: Tên hàm kích hoạt tầng ẩn ('relu', 'tanh', 'sigmoid').
            - init_method: Phương pháp khởi tạo trọng số ('random_normal', 'xavier', 'he').
            - random_std: Độ lệch chuẩn khi dùng 'random_normal' (mặc định 1.0 theo PyTorch #01).
            - seed: Hạt giống ngẫu nhiên đảm bảo tính tái lập khi khởi tạo trọng số.
        """
        super(BinaryMLP, self).__init__()

        self.input_size = input_size
        self.hidden_sizes = tuple(hidden_sizes)
        self.output_size = output_size
        self.hidden_activation_name = hidden_activation
        self.init_method = init_method
        self.random_std = random_std

        # Lấy hàm kích hoạt và công thức đạo hàm tự cài đặt cho các tầng ẩn
        self.hidden_act_fn, self.hidden_act_deriv = get_activation(hidden_activation)
        # Lớp đầu ra luôn dùng Sigmoid để ánh xạ về xác suất trong khoảng (0, 1)
        self.out_act_fn = sigmoid
        self.out_act_deriv = sigmoid_derivative

        # Cố định seed trước khi sinh ma trận trọng số
        torch.manual_seed(seed)

        # Xây dựng danh sách kích thước qua tất cả các tầng: [D, 256, 64, 1]
        self.layer_dims = [self.input_size] + list(self.hidden_sizes) + [self.output_size]

        # Khởi tạo trọng số W và độ lệch b cho từng tầng bằng initializers.py (không dùng nn.Linear)
        # Đặt requires_grad=False vì chúng ta tự tính lan truyền ngược thủ công trong backward()
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for idx in range(len(self.layer_dims) - 1):
            fan_in = self.layer_dims[idx]
            fan_out = self.layer_dims[idx + 1]
            w_tensor = initialize_weights(init_method, fan_in, fan_out, std=random_std)
            b_tensor = init_zeros_bias(fan_out)
            self.weights.append(nn.Parameter(w_tensor, requires_grad=False))
            self.biases.append(nn.Parameter(b_tensor, requires_grad=False))

        # Lưu các biến trung gian (cache) trong quá trình lan truyền xuôi để phục vụ backward()
        self.activations_cache: List[torch.Tensor] = []
        self.z_cache: List[torch.Tensor] = []
        # Bộ đệm vận tốc cho SGD Momentum (nếu dùng momentum > 0)
        self.v_weights: List[torch.Tensor] = [torch.zeros_like(w.data) for w in self.weights]
        self.v_biases: List[torch.Tensor] = [torch.zeros_like(b.data) for b in self.biases]

    def count_parameters(self) -> int:
        """Tính tổng số tham số có thể học (trọng số W và độ lệch b) trong mạng."""
        total = 0
        for w, b in zip(self.weights, self.biases):
            total += w.numel() + b.numel()
        return total

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Lan truyền xuôi (Forward Propagation):
        - Nếu đầu vào X là ảnh đa chiều (dim > 2), tự động trải phẳng thành vector 1D.
        - Tính lần lượt Z^(l) = A^(l-1) @ W^(l) + b^(l) và A^(l) = f(Z^(l)) qua từng tầng.
        """
        # Trải phẳng ảnh đa chiều (B, C, H, W) -> (B, C*H*W) nếu cần
        if X.dim() > 2:
            X = X.reshape(X.size(0), -1)

        self.activations_cache = [X]
        self.z_cache = []

        current_a = X
        num_layers = len(self.weights)
        for idx in range(num_layers):
            # Phép nhân ma trận và cộng bias
            z = torch.matmul(current_a, self.weights[idx]) + self.biases[idx]
            self.z_cache.append(z)

            # Tầng ẩn dùng hàm kích hoạt tùy chọn; tầng cuối dùng Sigmoid
            if idx < num_layers - 1:
                current_a = self.hidden_act_fn(z)
            else:
                current_a = self.out_act_fn(z)

            self.activations_cache.append(current_a)

        return current_a

    @staticmethod
    def compute_loss(y_true: torch.Tensor, y_pred: torch.Tensor, loss_type: str = "bce") -> float:
        """
        Tính giá trị hàm mất mát tự cài đặt (Binary Cross-Entropy hoặc MSE).
        """
        eps = 1e-7
        if loss_type == "bce":
            # Kẹp xác suất dự đoán vào [eps, 1 - eps] để tránh log(0)
            y_clamped = torch.clamp(y_pred, min=eps, max=1.0 - eps)
            loss_tensor = -torch.mean(
                y_true * torch.log(y_clamped) + (1.0 - y_true) * torch.log(1.0 - y_clamped)
            )
        elif loss_type == "mse":
            loss_tensor = torch.mean((y_true - y_pred) ** 2)
        else:
            raise ValueError(f"Hàm mất mát '{loss_type}' không được hỗ trợ.")
        return float(loss_tensor.item())

    def backward(
        self,
        y_true: torch.Tensor,
        y_pred: torch.Tensor,
        learning_rate: float = 0.01,
        loss_type: str = "bce",
        weight_decay: float = 1e-4,
        momentum: float = 0.0,
        grad_clip: float = 5.0,
    ) -> None:
        """
        Lan truyền ngược thủ công (Manual Backpropagation) theo quy tắc dây chuyền (Chain Rule):
        Tính sai số delta từng tầng từ đầu ra ngược về đầu vào sử dụng công thức đạo hàm tự cài đặt,
        sau đó cập nhật trực tiếp trọng số W và độ lệch b.
        """
        batch_size = float(y_true.size(0))
        num_layers = len(self.weights)

        # 1. Tính delta tại tầng đầu ra (tầng L)
        if loss_type == "bce":
            # Với BCE + Sigmoid: dL/dZ^(L) = (y_pred - y_true) / N
            delta = (y_pred - y_true) / batch_size
        else:
            # Với MSE + Sigmoid: dL/dZ^(L) = (2 * (y_pred - y_true) / N) * sigmoid'(y_pred)
            out_error = 2.0 * (y_pred - y_true) / batch_size
            delta = out_error * self.out_act_deriv(y_pred)

        # 2. Lan truyền ngược qua từng tầng từ L -> 1
        grad_weights: List[Optional[torch.Tensor]] = [None] * num_layers
        grad_biases: List[Optional[torch.Tensor]] = [None] * num_layers

        for idx in reversed(range(num_layers)):
            # Đầu vào kích hoạt của tầng idx là A^(idx)
            a_prev = self.activations_cache[idx]

            # Gradient theo trọng số W^(idx+1) và độ lệch b^(idx+1)
            dw = torch.matmul(torch.t(a_prev), delta) + weight_decay * self.weights[idx].data
            db = torch.sum(delta, dim=0, keepdim=True)

            # Giới hạn gradient để tránh bùng nổ khi dùng khởi tạo kém (Random Normal std=1.0)
            if grad_clip is not None and grad_clip > 0:
                dw = torch.clamp(dw, min=-grad_clip, max=grad_clip)
                db = torch.clamp(db, min=-grad_clip, max=grad_clip)

            grad_weights[idx] = dw
            grad_biases[idx] = db

            # Nếu chưa tới tầng đầu tiên, tính delta cho tầng ẩn liền trước
            if idx > 0:
                a_hidden = self.activations_cache[idx]
                error_hidden = torch.matmul(delta, torch.t(self.weights[idx].data))
                # Nhân với đạo hàm hàm kích hoạt tầng ẩn tự cài đặt
                delta = error_hidden * self.hidden_act_deriv(a_hidden)

        # 3. Cập nhật trọng số W và độ lệch b theo Gradient Descent (có hỗ trợ Momentum)
        for idx in range(num_layers):
            if momentum > 0.0:
                # Đảm bảo bộ đệm vận tốc nằm cùng thiết bị (CPU/CUDA) với gradient
                if self.v_weights[idx].device != grad_weights[idx].device:
                    self.v_weights[idx] = self.v_weights[idx].to(grad_weights[idx].device)
                    self.v_biases[idx] = self.v_biases[idx].to(grad_biases[idx].device)
                self.v_weights[idx] = momentum * self.v_weights[idx] + learning_rate * grad_weights[idx]
                self.v_biases[idx] = momentum * self.v_biases[idx] + learning_rate * grad_biases[idx]
                self.weights[idx].data -= self.v_weights[idx]
                self.biases[idx].data -= self.v_biases[idx]
            else:
                self.weights[idx].data -= learning_rate * grad_weights[idx]
                self.biases[idx].data -= learning_rate * grad_biases[idx]

    def train_step(
        self,
        X_batch: torch.Tensor,
        y_batch: torch.Tensor,
        learning_rate: float = 0.01,
        loss_type: str = "bce",
        weight_decay: float = 1e-4,
        momentum: float = 0.0,
    ) -> Tuple[float, torch.Tensor]:
        """Thực hiện 1 bước huấn luyện gồm lan truyền xuôi + tính loss + lan truyền ngược."""
        y_pred = self.forward(X_batch)
        loss_val = self.compute_loss(y_batch, y_pred, loss_type=loss_type)
        self.backward(
            y_batch,
            y_pred,
            learning_rate=learning_rate,
            loss_type=loss_type,
            weight_decay=weight_decay,
            momentum=momentum,
        )
        return loss_val, y_pred

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        """Dự đoán xác suất thuộc lớp dương (fire = 1) trong đoạn (0, 1)."""
        with torch.no_grad():
            return self.forward(X)

    def predict(self, X: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Dự đoán nhãn phân lớp nhị phân {0, 1} theo ngưỡng threshold."""
        probs = self.predict_proba(X)
        return (probs >= threshold).to(torch.int64)

    def save_weights(self, path: str) -> None:
        """Lưu bộ trọng số và thông tin cấu hình mạng ra tệp tin."""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        # Lưu state_dict của trọng số cùng siêu tham số kiến trúc
        checkpoint = {
            "state_dict": self.state_dict(),
            "config": {
                "input_size": self.input_size,
                "hidden_sizes": self.hidden_sizes,
                "output_size": self.output_size,
                "hidden_activation": self.hidden_activation_name,
                "init_method": self.init_method,
            },
        }
        torch.save(checkpoint, str(save_path))

    def load_weights(self, path: str, device: torch.device = None) -> None:
        """Nạp lại bộ trọng số đã lưu từ tệp tin vào mô hình hiện tại."""
        map_loc = device if device is not None else torch.device("cpu")
        checkpoint = torch.load(str(path), map_location=map_loc, weights_only=True)
        self.load_state_dict(checkpoint["state_dict"])

    def fit(
        self,
        dataset_pipeline,
        epochs: int = 35,
        batch_size: int = 64,
        learning_rate: float = 0.02,
        loss_type: str = "bce",
        weight_decay: float = 1e-4,
        momentum: float = 0.85,
        augment_train: bool = True,
        save_best_path: Optional[str] = None,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """
        Huấn luyện mạng BinaryMLP qua nhiều epoch trên dataset_pipeline:
        - Ghi nhận lịch sử train_loss, val_loss, train_acc, val_acc.
        - Tự động lưu và khôi phục bộ trọng số có val_loss nhỏ nhất.
        """
        device = self.weights[0].device
        X_val = dataset_pipeline.X_val.to(device)
        y_val = dataset_pipeline.y_val.to(device)
        X_train_clean = dataset_pipeline.X_train_clean.to(device)
        y_train_all = dataset_pipeline.y_train.to(device)

        history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": [],
            "best_epoch": 1,
            "best_val_loss": float("inf"),
        }

        best_state_dict = None
        best_val_loss = float("inf")
        best_epoch = 1

        for epoch in range(1, epochs + 1):
            batch_losses = []
            for X_batch, y_batch in dataset_pipeline.iterate_train_batches(
                batch_size=batch_size, augment=augment_train, shuffle=True
            ):
                X_b = X_batch.to(device)
                y_b = y_batch.to(device)
                b_loss, _ = self.train_step(
                    X_b,
                    y_b,
                    learning_rate=learning_rate,
                    loss_type=loss_type,
                    weight_decay=weight_decay,
                    momentum=momentum,
                )
                batch_losses.append(b_loss)

            # Đánh giá cuối epoch trên tập Train (clean) và Validation
            train_loss = sum(batch_losses) / max(len(batch_losses), 1)
            with torch.no_grad():
                train_probs = self.forward(X_train_clean)
                train_acc = compute_accuracy(y_train_all, train_probs)

                val_probs = self.forward(X_val)
                val_loss = self.compute_loss(y_val, val_probs, loss_type=loss_type)
                val_acc = compute_accuracy(y_val, val_probs)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_acc"].append(train_acc)
            history["val_acc"].append(val_acc)

            # Cập nhật bộ trọng số tốt nhất theo val_loss nhỏ nhất
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state_dict = {k: v.clone() for k, v in self.state_dict().items()}
                if save_best_path is not None:
                    self.save_weights(save_best_path)

            if verbose and (epoch == 1 or epoch % 5 == 0 or epoch == epochs):
                print(
                    f"Epoch [{epoch:02d}/{epochs:02d}] | "
                    f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:6.2f}% | "
                    f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:6.2f}%"
                )

        # Khôi phục bộ trọng số tốt nhất sau khi huấn luyện xong
        if best_state_dict is not None:
            self.load_state_dict(best_state_dict)
        history["best_epoch"] = best_epoch
        history["best_val_loss"] = best_val_loss
        return history
