import os
import cv2
import time
import random
import copy
import torch
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from tqdm import tqdm
import math


# ==========================================
# 配置参数 (Configuration)
# ==========================================
class Config:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    DATA_ROOT = os.path.join(BASE_DIR, 'data')
    TRAIN_IMG_DIR = os.path.join(DATA_ROOT, 'train')
    TEST_IMG_DIR = os.path.join(DATA_ROOT, 'test')
    TRAIN_GT_CSV = os.path.join(DATA_ROOT, 'fovea_localization_train_GT.csv')
    OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

    # === [策略升级 1] 提高分辨率 & 调整超参 ===
    IMG_SIZE = 640  # 提升分辨率以捕捉细微特征 (建议 640 或 768)
    BATCH_SIZE = 8  # 分辨率大了，BatchSize可能需要调小防爆显存
    LEARNING_RATE = 3e-4  # 初始学习率稍大一点，配合余弦退火
    NUM_EPOCHS = 50  # 多训练几轮
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 0
    seed = 2024  # 更换种子试试手气


os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(Config.OUTPUT_DIR, 'models'), exist_ok=True)


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


set_seed(Config.seed)


# ==========================================
# 数据集定义 (Dataset)
# ==========================================
class FoveaDataset(Dataset):
    def __init__(self, csv_file, img_dir, img_size, mode='train'):
        self.mode = mode
        self.img_dir = img_dir
        self.img_size = img_size

        if self.mode == 'train':
            if not os.path.exists(csv_file):
                raise FileNotFoundError(f"CSV file not found: {csv_file}")
            self.data_info = pd.read_csv(csv_file)
            self.data_info['data'] = self.data_info['data'].astype(str).str.strip()

            if not os.path.exists(img_dir):
                raise FileNotFoundError(f"Image directory not found: {img_dir}")

            actual_files = os.listdir(img_dir)
            file_map_by_int = {}
            file_map_by_name = {}

            for f in actual_files:
                if not f.lower().endswith(('.jpg', '.png', '.bmp', '.tif', '.jpeg')):
                    continue
                file_map_by_name[f] = f
                name_stem = os.path.splitext(f)[0]
                if name_stem.isdigit():
                    file_map_by_int[int(name_stem)] = f

            valid_rows = []
            for index, row in self.data_info.iterrows():
                fname_str = row['data']
                if fname_str in file_map_by_name:
                    row['data'] = file_map_by_name[fname_str]
                    valid_rows.append(row)
                    continue
                if fname_str.isdigit():
                    fname_int = int(fname_str)
                    if fname_int in file_map_by_int:
                        row['data'] = file_map_by_int[fname_int]
                        valid_rows.append(row)
                        continue

            self.data_info = pd.DataFrame(valid_rows)
            print(f"Dataset Size: {len(self.data_info)} images.")
        else:
            if not os.path.exists(img_dir):
                raise FileNotFoundError(f"Test directory not found: {img_dir}")
            self.img_names = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png', '.bmp', '.tif'))]
            self.img_names.sort()

        # === [策略升级 2] 更强的颜色增强 ===
        # 眼底图光照差异大，颜色抖动很有用
        self.color_jitter = transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)

        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        if self.mode == 'train':
            return len(self.data_info)
        else:
            return len(self.img_names)

    def __getitem__(self, idx):
        if self.mode == 'train':
            row = self.data_info.iloc[idx]
            img_name = row['data']
            raw_x = float(row['Fovea_X'])
            raw_y = float(row['Fovea_Y'])
        else:
            img_name = self.img_names[idx]
            raw_x, raw_y = 0.0, 0.0

        img_path = os.path.join(self.img_dir, img_name)
        img_bgr = cv2.imread(img_path)

        if img_bgr is None:
            img_bgr = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img_rgb.shape[:2]

        # Resize
        img_resized = cv2.resize(img_rgb, (self.img_size, self.img_size))

        # 坐标缩放到 0 ~ img_size
        scale_x = self.img_size / orig_w
        scale_y = self.img_size / orig_h
        new_x = raw_x * scale_x
        new_y = raw_y * scale_y

        if self.mode == 'train':
            # === [增强] 随机水平翻转 ===
            if random.random() > 0.5:
                img_resized = cv2.flip(img_resized, 1)  # horizontal
                new_x = self.img_size - new_x

            # === [增强] 随机垂直翻转 ===
            if random.random() > 0.5:
                img_resized = cv2.flip(img_resized, 0)  # vertical
                new_y = self.img_size - new_y

            # === [增强] 颜色抖动 ===
            # 需要先转 PIL 再转回 numpy 或者直接用 Tensor transform
            pil_img = Image.fromarray(img_resized)
            pil_img = self.color_jitter(pil_img)
            img_tensor = self.to_tensor(pil_img)
        else:
            img_tensor = self.to_tensor(img_resized)

        if self.mode == 'train':
            norm_x = new_x / self.img_size
            norm_y = new_y / self.img_size
            target = torch.tensor([norm_x, norm_y], dtype=torch.float32)
            return img_tensor, target
        else:
            scale_ratio = torch.tensor([scale_x, scale_y], dtype=torch.float32)
            return img_tensor, img_name, scale_ratio


from PIL import Image


# ==========================================
# 模型定义 (Model) - EfficientNet
# ==========================================
class FoveaNet(nn.Module):
    def __init__(self):
        super(FoveaNet, self).__init__()
        # === [策略升级 3] 使用 EfficientNet-B1 ===
        # 相比 ResNet18，EfficientNet 提取细节特征能力更强
        try:
            from torchvision.models import efficientnet_b1, EfficientNet_B1_Weights
            self.backbone = efficientnet_b1(weights=EfficientNet_B1_Weights.DEFAULT)
            in_features = self.backbone.classifier[1].in_features

            # 重写分类头
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=0.3, inplace=True),
                nn.Linear(in_features, 512),
                nn.SiLU(),  # Swish activation usually works better with EfficientNet
                nn.Dropout(p=0.2),
                nn.Linear(512, 2),
                nn.Sigmoid()
            )
        except ImportError:
            # 如果 torchvision 版本过低，回退到 ResNet50 但加深全连接层
            print("Warning: EfficientNet not found, falling back to ResNet50.")
            self.backbone = models.resnet50(pretrained=True)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(
                nn.Linear(in_features, 1024),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(1024, 256),
                nn.ReLU(),
                nn.Linear(256, 2),
                nn.Sigmoid()
            )

    def forward(self, x):
        return self.backbone(x)


# ==========================================
# 训练与预测
# ==========================================
def train_model():
    print(f"Loading data...")
    full_dataset = FoveaDataset(Config.TRAIN_GT_CSV, Config.TRAIN_IMG_DIR, Config.IMG_SIZE, mode='train')
    train_loader = DataLoader(full_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS)

    model = FoveaNet().to(Config.DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=1e-4)

    # === [策略升级 4] 余弦退火调度器 ===
    # 能够更平滑地下降并跳出局部最优
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)

    print(f"Start training on {Config.DEVICE} with {Config.IMG_SIZE}x{Config.IMG_SIZE}...")
    best_loss = float('inf')

    for epoch in range(Config.NUM_EPOCHS):
        model.train()
        running_loss = 0.0

        for imgs, targets in train_loader:
            imgs = imgs.to(Config.DEVICE)
            targets = targets.to(Config.DEVICE)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)

        # 调度器步进 (CosineAnnealingWarmRestarts 需要每次迭代更新，但这里按epoch更新也可)
        scheduler.step(epoch)

        epoch_loss = running_loss / len(full_dataset)

        if (epoch + 1) % 10 == 0 or epoch_loss < best_loss:
            lr = optimizer.param_groups[0]['lr']
            print(f"Epoch {epoch + 1}/{Config.NUM_EPOCHS} - Loss: {epoch_loss:.7f} - LR: {lr:.6f}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_path = os.path.join(Config.OUTPUT_DIR, 'models', 'best_model.pth')
            torch.save(model.state_dict(), save_path)

    print(f"Training finished. Best Loss: {best_loss:.7f}")
    return model


def predict_and_submit_tta(model_path=None):
    """
    使用 Test Time Augmentation (TTA) 进行预测
    """
    print("\nStarting prediction with TTA (Test Time Augmentation)...")
    test_dataset = FoveaDataset(None, Config.TEST_IMG_DIR, Config.IMG_SIZE, mode='test')
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=Config.NUM_WORKERS)

    model = FoveaNet().to(Config.DEVICE)
    if model_path is None:
        model_path = os.path.join(Config.OUTPUT_DIR, 'models', 'best_model.pth')

    model.load_state_dict(torch.load(model_path, map_location=Config.DEVICE))
    model.eval()

    results = []

    # TTA 逻辑：预测两次
    # 1. 原图 -> 预测
    # 2. 水平翻转图 -> 预测 -> 坐标水平翻转回
    # 3. 取平均

    with torch.no_grad():
        for imgs, img_names, scale_ratios in tqdm(test_loader, desc="Predicting"):
            imgs = imgs.to(Config.DEVICE)

            # --- TTA Step 1: 原图预测 ---
            output_orig = model(imgs).cpu().numpy()[0]  # [x, y]

            # --- TTA Step 2: 翻转预测 ---
            # 这里的 flip 必须是 tensor 操作，dim=3 是宽度维度 [B, C, H, W]
            imgs_flipped = torch.flip(imgs, dims=[3])
            output_flip = model(imgs_flipped).cpu().numpy()[0]  # [x', y']

            # 还原翻转的坐标: x_real = 1.0 - x_flipped
            pred_x_flip_restored = 1.0 - output_flip[0]
            pred_y_flip_restored = output_flip[1]  # Y坐标没变

            # --- TTA Step 3: 平均 ---
            avg_x = (output_orig[0] + pred_x_flip_restored) / 2.0
            avg_y = (output_orig[1] + pred_y_flip_restored) / 2.0

            # --- 还原到原始尺寸 ---
            scale_x = scale_ratios[0][0].item()
            scale_y = scale_ratios[0][1].item()

            pred_x = (avg_x * Config.IMG_SIZE) / scale_x
            pred_y = (avg_y * Config.IMG_SIZE) / scale_y

            img_name = img_names[0]
            name_stem = os.path.splitext(img_name)[0]
            if name_stem.isdigit():
                clean_id = str(int(name_stem))
            else:
                clean_id = name_stem

            results.append({"ImageID": f"{clean_id}_Fovea_X", "value": pred_x})
            results.append({"ImageID": f"{clean_id}_Fovea_Y", "value": pred_y})

    df = pd.DataFrame(results)
    save_csv_path = os.path.join(Config.OUTPUT_DIR, 'submission.csv')
    df.to_csv(save_csv_path, index=False)
    print(f"Submission file saved to: {save_csv_path}")


if __name__ == '__main__':
    model = train_model()
    if model is not None:
        predict_and_submit_tta()