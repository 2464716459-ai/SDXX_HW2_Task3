import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF
import swanlab  
from tqdm import tqdm  

# ==========================================
# 0. 固定随机种子，确保实验可复现
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# ==========================================
# 1. 数据集定义 (Stanford Background Dataset)
# ==========================================
class StanfordBackgroundDataset(Dataset):
    def __init__(self, root_dir, split='train'):
        self.img_dir = os.path.join(root_dir, 'images')
        self.lbl_dir = os.path.join(root_dir, 'labels')
        
        self.img_names = sorted([f for f in os.listdir(self.img_dir) if f.endswith('.jpg')])
        
        split_idx = int(0.8 * len(self.img_names))
        if split == 'train':
            self.img_names = self.img_names[:split_idx]
        else:
            self.img_names = self.img_names[split_idx:]

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        img_name = self.img_names[idx]
        base_name = os.path.splitext(img_name)[0]
        
        img_path = os.path.join(self.img_dir, img_name)
        lbl_path = os.path.join(self.lbl_dir, f"{base_name}.regions.txt")

        image = Image.open(img_path).convert("RGB")
        
        # 读取文本矩阵，处理 -1（未知区域）将其转换为 255 (背景忽略项)
        mask_array = np.loadtxt(lbl_path, dtype=np.int64)
        mask_array[mask_array < 0] = 255  # 修复潜在的负数越界
        mask_array[(mask_array >= 8) & (mask_array != 255)] = 255 # 修复大于类别的异常值
        mask = Image.fromarray(np.uint8(mask_array))

        # 统一缩放至 256x256，掩码用最近邻插值
        image = TF.resize(image, (256, 256), interpolation=Image.BILINEAR)
        mask = TF.resize(mask, (256, 256), interpolation=Image.NEAREST) 

        # 转换为 Tensor
        image = TF.to_tensor(image) 
        mask = torch.as_tensor(np.array(mask), dtype=torch.long) 

        return image, mask

# ==========================================
# 2. 从零搭建 U-Net 网络
# ==========================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=8): 
        super(UNet, self).__init__()
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        
        self.up1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(256, 128)
        
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(128, 64)
        
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        d1 = self.up1(x4)
        d1 = torch.cat([x3, d1], dim=1)
        d1 = self.conv_up1(d1)

        d2 = self.up2(d1)
        d2 = torch.cat([x2, d2], dim=1)
        d2 = self.conv_up2(d2)

        d3 = self.up3(d2)
        d3 = torch.cat([x1, d3], dim=1)
        d3 = self.conv_up3(d3)

        logits = self.outc(d3)
        return logits

# ==========================================
# 3. 手动实现 Dice Loss (带 255 忽略机制)
# ==========================================
class DiceLoss(nn.Module):
    def __init__(self, num_classes=8, smooth=1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = F.softmax(logits, dim=1)
        
        # 建立有效像素掩码，值为 255 的像素将被屏蔽 (忽略)
        valid_mask = (targets != 255).unsqueeze(1).float()
        
        # 将 target 中为 255 的地方暂时替换为 0，防止 F.one_hot 崩溃
        targets_safe = targets.clone()
        targets_safe[targets == 255] = 0
        targets_one_hot = F.one_hot(targets_safe, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        # 将被忽略的区域概率和真实标签均置零
        probs = probs * valid_mask
        targets_one_hot = targets_one_hot * valid_mask

        intersection = (probs * targets_one_hot).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + targets_one_hot.sum(dim=(2, 3))

        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()

# 计算 mIoU 的辅助函数 (忽略 255 区域)
def compute_miou(preds, targets, num_classes=8):
    preds = torch.argmax(preds, dim=1)
    ious = []
    
    # 建立有效掩码
    valid_mask = targets != 255
    
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = targets == cls
        
        # 只在有效像素区域内计算交并集
        intersection = (pred_inds[valid_mask] & target_inds[valid_mask]).sum().item()
        union = (pred_inds[valid_mask] | target_inds[valid_mask]).sum().item()
        
        if union == 0:
            ious.append(float('nan')) 
        else:
            ious.append(intersection / union)
    return np.nanmean(ious)

# ==========================================
# 4. 训练引擎
# ==========================================
def train_model(dataset_path, loss_mode="CE+Dice"):
    swanlab.init(
        project="stanford-unet-segmentation", 
        experiment_name=f"Exp_{loss_mode}",
        mode="local"
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 8
    epochs = 30
    lr = 1e-3

    train_ds = StanfordBackgroundDataset(dataset_path, split='train')
    val_ds = StanfordBackgroundDataset(dataset_path, split='val')
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = UNet(n_channels=3, n_classes=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # 重要修改：CrossEntropyLoss 加上 ignore_index=255
    criterion_ce = nn.CrossEntropyLoss(ignore_index=255)
    criterion_dice = DiceLoss(num_classes=8)

    print(f"\n[{loss_mode}] 开始训练! (使用设备: {device})")
    best_miou = 0.0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        
        pbar_train = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}] Train", leave=False)
        
        for images, masks in pbar_train:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            
            if loss_mode == "CE":
                loss = criterion_ce(outputs, masks)
            elif loss_mode == "Dice":
                loss = criterion_dice(outputs, masks)
            else: # CE+Dice
                loss = criterion_ce(outputs, masks) + criterion_dice(outputs, masks)
                
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
            pbar_train.set_postfix({'loss': f"{loss.item():.4f}"})
            
        train_loss = epoch_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        val_miou = 0.0
        
        pbar_val = tqdm(val_loader, desc=f"Epoch [{epoch+1}/{epochs}] Valid", leave=False)
        with torch.no_grad():
            for images, masks in pbar_val:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                
                if loss_mode == "CE":
                    v_loss = criterion_ce(outputs, masks)
                elif loss_mode == "Dice":
                    v_loss = criterion_dice(outputs, masks)
                else:
                    v_loss = criterion_ce(outputs, masks) + criterion_dice(outputs, masks)
                    
                val_loss += v_loss.item()
                val_miou += compute_miou(outputs, masks)
                
        val_loss = val_loss / len(val_loader)
        val_miou = val_miou / len(val_loader)

        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val mIoU: {val_miou:.4f}")
        
        swanlab.log({
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_mIoU": val_miou
        }, step=epoch)
        
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(model.state_dict(), f"best_unet_{loss_mode}.pth")

    print(f"✅ [{loss_mode}] 实验结束，最高验证集 mIoU: {best_miou:.4f}\n")

    swanlab.finish()
# ==========================================
# 5. 主程序执行入口
# ==========================================
if __name__ == "__main__":
    set_seed(42) 
    
    DATASET_PATH = "./iccv09Data"
    if not os.path.exists(DATASET_PATH):
        print(f"❌ 错误: 找不到数据集文件夹 '{DATASET_PATH}'")
        exit()
    
    train_model(dataset_path=DATASET_PATH, loss_mode="CE")
    train_model(dataset_path=DATASET_PATH, loss_mode="Dice")
    train_model(dataset_path=DATASET_PATH, loss_mode="CE+Dice")