# -*- coding: utf-8 -*-
"""
Module: dataset.py
Mô tả: Xử lý toàn bộ quy trình dữ liệu ảnh thô cho bài toán phân lớp nhị phân (fire vs nofire):
       - Gom dữ liệu thô từ data/raw (hoặc tạo tập mẫu nếu trống), chia theo tỉ lệ Train/Val/Test
         và lưu trực tiếp vào thư mục source/data/{train,val,test}/{nofire,fire}.
       - Khi chạy huấn luyện/đánh giá, pipeline sẽ đọc dữ liệu từ source/data/{train,val,test}.
       - Tự cài đặt >= 03 kỹ thuật tăng cường dữ liệu (Data Augmentation) trên tập Train.
       - Tiền xử lý: Resize về 64x64, chuẩn hóa giá trị điểm ảnh về [0, 1], trải phẳng (Flatten) thành vector 1D.
"""

import os
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch


# Danh sách phần mở rộng ảnh hợp lệ
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Ánh xạ tên lớp sang nhãn nhị phân: nofire -> 0 (âm tính), fire -> 1 (dương tính)
CLASS_TO_LABEL = {"nofire": 0, "fire": 1}
LABEL_TO_CLASS = {0: "No Fire (0)", 1: "Fire (1)"}


def _read_image_rgb(image_path: Path) -> np.ndarray:
    """
    Đọc ảnh màu từ đường dẫn (hỗ trợ cả đường dẫn có ký tự đặc biệt trên Windows)
    và chuyển từ không gian màu BGR (mặc định của OpenCV) sang RGB.
    """
    # Đọc luồng byte rồi giải mã bằng cv2.imdecode để tránh lỗi đường dẫn Unicode
    raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    img_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Không thể đọc tệp ảnh: {image_path}")
    # Chuyển đổi thứ tự kênh màu BGR -> RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def _generate_synthetic_fallback_dataset(target_dir: Path, samples_per_class: int = 100, seed: int = 42) -> None:
    """
    Cơ chế dự phòng (Fallback): Tự động sinh tập dữ liệu ảnh mẫu 2 lớp (nofire / fire)
    nếu thư mục dữ liệu đang trống để đảm bảo pipeline luôn chạy kiểm thử được ngay.
    """
    rng = np.random.default_rng(seed)
    for class_name in ["nofire", "fire"]:
        class_dir = target_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(samples_per_class):
            img = np.zeros((96, 96, 3), dtype=np.uint8)
            if class_name == "nofire":
                # Mô phỏng cảnh rừng cây xanh tự nhiên (ưu thế kênh Green)
                img[:, :, 0] = rng.integers(20, 70, size=(96, 96))
                img[:, :, 1] = rng.integers(85, 175, size=(96, 96))
                img[:, :, 2] = rng.integers(25, 80, size=(96, 96))
            else:
                # Mô phỏng cảnh cháy rừng (ưu thế kênh Red + ánh vàng cam)
                img[:, :, 0] = rng.integers(180, 255, size=(96, 96))
                img[:, :, 1] = rng.integers(60, 150, size=(96, 96))
                img[:, :, 2] = rng.integers(10, 55, size=(96, 96))
            # Lưu thành file PNG mẫu
            out_path = class_dir / f"{class_name}_sample_{idx:03d}.png"
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            cv2.imencode(".png", img_bgr)[1].tofile(str(out_path))


def _list_valid_images(directory: Path) -> List[Path]:
    """Liệt kê tất cả tệp ảnh hợp lệ trong một thư mục (sắp xếp theo tên để tái lập)."""
    if not directory.exists():
        return []
    return sorted(
        [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS],
        key=lambda p: p.name,
    )


def _is_split_data_ready(source_data_dir: Path) -> bool:
    """
    Kiểm tra thư mục source/data/ đã có đủ 3 tập train, val, test với 2 lớp nofire, fire chưa.
    """
    for split_name in ["train", "val", "test"]:
        for cls_name in ["nofire", "fire"]:
            if len(_list_valid_images(source_data_dir / split_name / cls_name)) == 0:
                return False
    return True


def _discover_raw_class_files(raw_candidates: List[Path]) -> Dict[str, List[Path]]:
    """
    Quét gom toàn bộ ảnh thô của 2 lớp ('nofire', 'fire') từ các thư mục dữ liệu thô ứng viên.
    """
    class_files: Dict[str, List[Path]] = {"nofire": [], "fire": []}
    seen_resolved = set()

    for root in raw_candidates:
        if not root.exists():
            continue
        found_in_root = {"nofire": [], "fire": []}
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS:
                parent_name = path.parent.name.strip().lower()
                if parent_name in found_in_root:
                    resolved = path.resolve()
                    if resolved not in seen_resolved:
                        found_in_root[parent_name].append(path)
                        seen_resolved.add(resolved)
        if len(found_in_root["nofire"]) > 0 and len(found_in_root["fire"]) > 0:
            class_files["nofire"] = sorted(found_in_root["nofire"], key=lambda p: str(p))
            class_files["fire"] = sorted(found_in_root["fire"], key=lambda p: str(p))
            print(f"[Dataset] Đã gom dữ liệu thô từ: {root}")
            break

    return class_files


def prepare_split_directories(
    source_data_dir: Path,
    raw_dir: Path = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> None:
    """
    Chuẩn bị dữ liệu vật lý trong source/data/{train,val,test}/{nofire,fire}:
    - Nếu source/data/ đã chia đủ 3 tập train/val/test thì dùng trực tiếp.
    - Nếu chưa có: gom ảnh thô từ data/raw (hoặc sinh ảnh mẫu fallback nếu trống),
      chia phân tầng 70% / 15% / 15% với seed cố định, rồi sao chép vào source/data/.
    """
    if _is_split_data_ready(source_data_dir):
        print(f"[Dataset] Đọc dữ liệu đã chia sẵn từ: {source_data_dir}")
        return

    source_dir = Path(__file__).resolve().parent
    project_dir = source_dir.parent
    raw_candidates = []
    if raw_dir is not None:
        raw_candidates.append(Path(raw_dir))
    raw_candidates.extend([
        source_data_dir / "raw",
        project_dir / "data" / "raw",
        project_dir / "data",
    ])

    raw_class_files = _discover_raw_class_files(raw_candidates)

    # Nếu chưa có dữ liệu thô bên ngoài, tạo tạm tập mẫu để chia vào source/data/
    temp_fallback_dir = None
    if len(raw_class_files["nofire"]) == 0 or len(raw_class_files["fire"]) == 0:
        temp_fallback_dir = source_data_dir / "_tmp_fallback"
        print(f"[Dataset] Không tìm thấy dữ liệu thô. Đang tạo tập ảnh mẫu để chia vào: {source_data_dir}")
        _generate_synthetic_fallback_dataset(temp_fallback_dir, samples_per_class=100, seed=seed)
        for cls_name in ["nofire", "fire"]:
            raw_class_files[cls_name] = sorted((temp_fallback_dir / cls_name).glob("*.png"))

    # Chia phân tầng 70% Train / 15% Val / 15% Test trước khi chép file vật lý
    splits = stratified_split(
        raw_class_files,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    label_to_folder = {0: "nofire", 1: "fire"}
    copied_counts = {"train": 0, "val": 0, "test": 0}

    for split_name, items in splits.items():
        for cls_folder in ["nofire", "fire"]:
            (source_data_dir / split_name / cls_folder).mkdir(parents=True, exist_ok=True)

        for idx, (src_path, label) in enumerate(items):
            cls_folder = label_to_folder[label]
            dst_dir = source_data_dir / split_name / cls_folder
            dst_path = dst_dir / src_path.name
            # Tránh ghi đè nếu ảnh ở hai thư mục gốc vô tình trùng tên file
            if dst_path.exists():
                dst_path = dst_dir / f"{src_path.stem}_{idx:04d}{src_path.suffix}"
            shutil.copy2(str(src_path), str(dst_path))
            copied_counts[split_name] += 1

    if temp_fallback_dir is not None and temp_fallback_dir.exists():
        shutil.rmtree(str(temp_fallback_dir), ignore_errors=True)

    print(
        f"[Dataset] Đã gom và chia xong dữ liệu vào {source_data_dir} "
        f"(Train: {copied_counts['train']}, Val: {copied_counts['val']}, Test: {copied_counts['test']})"
    )


def load_splits_from_source_data(source_data_dir: Path, seed: int = 42) -> Tuple[Dict[str, List[Tuple[Path, int]]], Dict[str, List[Path]]]:
    """
    Chỉ đọc dữ liệu trực tiếp từ 3 thư mục con train/, val/, test/ nằm trong source/data/.
    """
    rng = random.Random(seed)
    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    class_files: Dict[str, List[Path]] = {"nofire": [], "fire": []}

    for split_name in ["train", "val", "test"]:
        for cls_name in ["nofire", "fire"]:
            label = CLASS_TO_LABEL[cls_name]
            cls_dir = source_data_dir / split_name / cls_name
            paths = _list_valid_images(cls_dir)
            splits[split_name].extend([(p, label) for p in paths])
            class_files[cls_name].extend(paths)
        # Xáo trộn cố định theo seed để thứ tự batch tái lập hoàn toàn
        rng.shuffle(splits[split_name])

    return splits, class_files


# ==============================================================================
# CÁC KỸ THUẬT TĂNG CƯỜNG DỮ LIỆU (DATA AUGMENTATION) TỰ CÀI ĐẶT
# ==============================================================================
def random_horizontal_flip(image: np.ndarray, p: float = 0.5, rng: random.Random = None) -> np.ndarray:
    """
    Kỹ thuật 1: Lật ngang ảnh ngẫu nhiên (Random Horizontal Flip) với xác suất p.
    Giúp mô hình bất biến với hướng nằm ngang của đám cháy hoặc tán rừng.
    """
    rand_val = rng.random() if rng is not None else random.random()
    if rand_val < p:
        # Đảo ngược thứ tự các cột (trục chiều rộng W)
        return np.ascontiguousarray(image[:, ::-1, :])
    return image


def random_rotation(image: np.ndarray, max_angle: float = 15.0, p: float = 0.7,
                    rng: random.Random = None) -> np.ndarray:
    """
    Kỹ thuật 2: Xoay ảnh ngẫu nhiên (Random Rotation) trong góc [-max_angle, +max_angle] độ.
    Sử dụng ma trận biến đổi Affine 2D và nội suy song tuyến với đệm biên phản xạ.
    """
    rand_val = rng.random() if rng is not None else random.random()
    if rand_val >= p:
        return image

    h, w = image.shape[:2]
    angle = (rng.uniform(-max_angle, max_angle) if rng is not None else random.uniform(-max_angle, max_angle))
    # Tính ma trận xoay quanh tâm ảnh (w/2, h/2) với tỉ lệ giữ nguyên 1.0
    center = (w / 2.0, h / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    # Thực hiện phép biến đổi Affine, đệm biên bằng phản xạ đối xứng để không xuất hiện viền đen
    rotated = cv2.warpAffine(
        image,
        rot_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return rotated


def random_brightness_contrast(image: np.ndarray,
                               alpha_range: Tuple[float, float] = (0.85, 1.15),
                               beta_range: Tuple[float, float] = (-0.10, 0.10),
                               p: float = 0.7,
                               rng: random.Random = None) -> np.ndarray:
    """
    Kỹ thuật 3: Thay đổi độ sáng và độ tương phản ngẫu nhiên (Brightness & Contrast Jitter):
        I_out = clip(alpha * I_in + beta, 0.0, 1.0)
    Giúp mô hình thích nghi với các điều kiện ánh sáng ban ngày, khói mù hoặc chạng vạng.
    """
    rand_val = rng.random() if rng is not None else random.random()
    if rand_val >= p:
        return image

    if rng is not None:
        alpha = rng.uniform(alpha_range[0], alpha_range[1])
        beta = rng.uniform(beta_range[0], beta_range[1])
    else:
        alpha = random.uniform(alpha_range[0], alpha_range[1])
        beta = random.uniform(beta_range[0], beta_range[1])

    # Biến đổi tuyến tính trên ảnh đã chuẩn hóa [0, 1] và cắt ngưỡng hợp lệ
    adjusted = np.clip(image * alpha + beta, 0.0, 1.0).astype(np.float32)
    return adjusted


def apply_augmentations(image: np.ndarray, rng: random.Random = None) -> np.ndarray:
    """
    Áp dụng tổ hợp 03 kỹ thuật tăng cường dữ liệu (Lật ngang, Xoay góc, Đổi sáng/tương phản)
    trên ảnh RGB đã chuẩn hóa về đoạn [0, 1].
    """
    aug_img = random_horizontal_flip(image, p=0.5, rng=rng)
    aug_img = random_rotation(aug_img, max_angle=15.0, p=0.6, rng=rng)
    aug_img = random_brightness_contrast(aug_img, p=0.6, rng=rng)
    return aug_img


# ==============================================================================
# TIỀN XỬ LÝ, PHÂN CHIA TRAIN/VAL/TEST (70/15/15) VÀ TRẢI PHẲNG (FLATTEN)
# ==============================================================================
def preprocess_image(image_rgb: np.ndarray, image_size: int = 64) -> np.ndarray:
    """
    Tiền xử lý 1 ảnh RGB:
    1. Chuẩn hóa kích thước (Resize) về (image_size, image_size).
    2. Chuẩn hóa giá trị điểm ảnh từ [0, 255] về đoạn [0.0, 1.0] kiểu float32.
    """
    resized = cv2.resize(image_rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized


def flatten_images_to_tensor(images_nhwc: np.ndarray) -> torch.Tensor:
    """
    Chuyển mảng ảnh (N, H, W, C) -> tensor PyTorch (N, C, H, W)
    sau đó trải phẳng (Flatten) thành vector 1D cho mỗi ảnh: (N, C * H * W).
    """
    # Đảo trục từ (N, H, W, C) sang chuẩn PyTorch (N, C, H, W)
    images_nchw = np.transpose(images_nhwc, (0, 3, 1, 2)).copy()
    tensor_4d = torch.from_numpy(images_nchw).to(torch.float32)
    # Trải phẳng thành ma trận 2D kích thước (N, D) với D = C * H * W
    batch_size = tensor_4d.size(0)
    flattened = tensor_4d.reshape(batch_size, -1)
    return flattened


def stratified_split(class_files: Dict[str, List[Path]],
                     train_ratio: float = 0.70,
                     val_ratio: float = 0.15,
                     test_ratio: float = 0.15,
                     seed: int = 42) -> Dict[str, List[Tuple[Path, int]]]:
    """
    Phân chia tập dữ liệu thành 3 tập độc lập: Train (70%), Validation (15%), Test (15%)
    theo phương pháp phân tầng (giữ nguyên tỉ lệ 2 lớp ở mọi tập) với seed cố định.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6, "Tổng tỉ lệ chia phải bằng 1.0"
    rng = random.Random(seed)

    splits = {"train": [], "val": [], "test": []}
    for class_name, paths in class_files.items():
        label = CLASS_TO_LABEL[class_name]
        shuffled = list(paths)
        rng.shuffle(shuffled)

        n_total = len(shuffled)
        n_train = int(round(n_total * train_ratio))
        n_val = int(round(n_total * val_ratio))
        # Số lượng còn lại đưa vào tập Test để đảm bảo không sót mẫu nào
        train_paths = shuffled[:n_train]
        val_paths = shuffled[n_train:n_train + n_val]
        test_paths = shuffled[n_train + n_val:]

        splits["train"].extend([(p, label) for p in train_paths])
        splits["val"].extend([(p, label) for p in val_paths])
        splits["test"].extend([(p, label) for p in test_paths])

    # Trộn ngẫu nhiên thứ tự mẫu trong từng tập
    for split_name in splits:
        rng.shuffle(splits[split_name])

    return splits


class WildfireDatasetPipeline:
    """
    Lớp quản lý trọn vẹn dữ liệu Wildfire Detection (chuẩn bị source/data/{train,val,test},
    tải ảnh từ source/data, tăng cường dữ liệu và tạo mini-batch).
    """

    def __init__(
        self,
        image_size: int = 64,
        seed: int = 42,
        source_data_dir: Path = None,
        raw_dir: Path = None,
    ):
        self.image_size = image_size
        self.seed = seed
        self.input_dim = 3 * image_size * image_size  # D = C * H * W
        self.rng = random.Random(seed)

        if source_data_dir is None:
            source_data_dir = Path(__file__).resolve().parent / "data"
        self.source_data_dir = Path(source_data_dir)

        # 1. Đảm bảo dữ liệu đã được gom và chia vào source/data/{train,val,test}/{nofire,fire}
        prepare_split_directories(
            self.source_data_dir,
            raw_dir=raw_dir,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=seed,
        )

        # 2. Chỉ đọc dữ liệu trực tiếp từ 3 thư mục con trong source/data/
        self.splits, self.class_files = load_splits_from_source_data(self.source_data_dir, seed=seed)

        # 3. Đọc và tiền xử lý ảnh về bộ nhớ RAM (64x64x3 float32 trong [0, 1])
        self.train_imgs, self.y_train = self._load_split("train")
        self.val_imgs, self.y_val = self._load_split("val")
        self.test_imgs, self.y_test = self._load_split("test")

        # 4. Tạo sẵn phiên bản Tensor đã trải phẳng (Flatten 1D) cho cả 3 tập
        self.X_train_clean = flatten_images_to_tensor(self.train_imgs)
        self.X_val = flatten_images_to_tensor(self.val_imgs)
        self.X_test = flatten_images_to_tensor(self.test_imgs)

    def _load_split(self, split_name: str) -> Tuple[np.ndarray, torch.Tensor]:
        """Đọc danh sách ảnh của một tập (train/val/test), resize và chuẩn hóa [0, 1]."""
        items = self.splits[split_name]
        imgs_list = []
        labels_list = []
        for img_path, label in items:
            rgb = _read_image_rgb(img_path)
            proc = preprocess_image(rgb, image_size=self.image_size)
            imgs_list.append(proc)
            labels_list.append(label)

        imgs_array = np.stack(imgs_list, axis=0)  # (N, H, W, 3)
        labels_tensor = torch.tensor(labels_list, dtype=torch.float32).unsqueeze(1)  # (N, 1)
        return imgs_array, labels_tensor

    def get_statistics(self) -> Dict[str, Dict[str, int]]:
        """Trả về bảng thống kê số lượng ảnh theo từng lớp và từng tập Train/Val/Test."""
        stats = {}
        for split_name, y_tensor in [("train", self.y_train), ("val", self.y_val), ("test", self.y_test)]:
            n_fire = int(torch.sum(y_tensor == 1).item())
            n_nofire = int(torch.sum(y_tensor == 0).item())
            stats[split_name] = {
                "nofire": n_nofire,
                "fire": n_fire,
                "total": n_nofire + n_fire,
            }
        stats["overall"] = {
            "nofire": len(self.class_files["nofire"]),
            "fire": len(self.class_files["fire"]),
            "total": len(self.class_files["nofire"]) + len(self.class_files["fire"]),
        }
        return stats

    def print_statistics(self) -> None:
        """In báo cáo thống kê số lượng ảnh từng lớp và kích thước vector sau trải phẳng."""
        stats = self.get_statistics()
        print("=" * 65)
        print("THỐNG KÊ TẬP DỮ LIỆU ẢNH NHỊ PHÂN (WILDFIRE DETECTION)")
        print("=" * 65)
        print(f"{'Tập dữ liệu':<18} | {'No Fire (0)':>12} | {'Fire (1)':>12} | {'Tổng cộng':>12}")
        print("-" * 65)
        for key, title in [("train", "Train (70%)"), ("val", "Validation (15%)"),
                           ("test", "Test (15%)"), ("overall", "Tổng toàn bộ")]:
            row = stats[key]
            print(f"{title:<18} | {row['nofire']:>12} | {row['fire']:>12} | {row['total']:>12}")
        print("=" * 65)
        print(f"Kích thước ảnh chuẩn: {self.image_size}x{self.image_size}x3 -> Flatten 1D: D = {self.input_dim}")

    def iterate_train_batches(self, batch_size: int = 64, augment: bool = True, shuffle: bool = True):
        """
        Bộ sinh Mini-batch cho tập Train.
        Nếu augment=True, tự động áp dụng Data Augmentation cho ảnh trước khi trải phẳng.
        """
        n_samples = len(self.train_imgs)
        indices = list(range(n_samples))
        if shuffle:
            self.rng.shuffle(indices)

        for start in range(0, n_samples, batch_size):
            batch_idx = indices[start:start + batch_size]
            if augment:
                # Tăng cường trực tiếp trên ảnh gốc [0, 1] rồi trải phẳng thành vector 1D
                aug_batch = np.stack(
                    [apply_augmentations(self.train_imgs[i], rng=self.rng) for i in batch_idx],
                    axis=0,
                )
                X_batch = flatten_images_to_tensor(aug_batch)
            else:
                X_batch = self.X_train_clean[batch_idx]
            y_batch = self.y_train[batch_idx]
            yield X_batch, y_batch
