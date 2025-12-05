# ================================================================
#   CNN-JEPA — IMPLEMENTAÇÃO FINAL, ESTÁVEL E CORRIGIDA
# ================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import random
import os


# ================================================================
# 1) Dataset Corel
# ================================================================
class CorelDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.files = []

        for cls in sorted(os.listdir(root)):
            p = os.path.join(root, cls)
            for f in os.listdir(p):
                if f.lower().endswith((".jpg", ".png", ".jpeg")):
                    self.files.append(os.path.join(p, f))

        self.transform = transform or transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        return self.transform(img)


# ================================================================
# 2) Máscara Multi-Block
# ================================================================
def generate_mask(img_size=224, patch=32, num_blocks=4):
    H = W = img_size
    gh = H // patch
    gw = W // patch

    mask = torch.zeros(1, 1, gh, gw)

    for _ in range(num_blocks):
        h = random.randint(0, gh - 1)
        w = random.randint(0, gw - 1)
        mask[0, 0, h, w] = 1

    return mask


# ================================================================
# 3) Sparse Convolution Wrapper
# ================================================================
class SparseConvWrapper(nn.Module):
    def __init__(self, conv):
        super().__init__()
        self.conv = conv

    def forward(self, x, mask=None):
        out = self.conv(x)
        if mask is None:
            return out
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)
        m = F.interpolate(mask.float(), size=out.shape[2:], mode="nearest")
        return out * (1 - m)


# ================================================================
# 4) Sparse ResNet50
# ================================================================
class SparseResNet50(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet50(weights=None)

        # Stem mascarado
        self.conv1 = SparseConvWrapper(base.conv1)
        self.bn1 = base.bn1
        self.relu = base.relu
        self.maxpool = SparseConvWrapper(base.maxpool)

        # Blocos padrão
        self.layer1 = base.layer1
        self.layer2 = base.layer2
        self.layer3 = base.layer3
        self.layer4 = base.layer4

    def forward(self, x, mask):
        x = self.conv1(x, mask)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x, mask)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


# ================================================================
# 5) Predictor (3x Depthwise → Pointwise)
# ================================================================
class Predictor(nn.Module):
    def __init__(self, dim=2048):
        super().__init__()
        layers = []
        for _ in range(3):
            layers += [
                nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
                nn.Conv2d(dim, dim, 1),
                nn.BatchNorm2d(dim),
                nn.ReLU(inplace=True)
            ]
        self.net = nn.Sequential(*layers)

        # Inicialização Kaiming
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


# ================================================================
# 6) EMA Update
# ================================================================
def update_ema(target, source, m):
    with torch.no_grad():
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.mul_(m).add_(sp.data, alpha=(1 - m))


# ================================================================
# 7) CNN-JEPA final (correto)
# ================================================================
class CNNJEPA(nn.Module):
    def __init__(self):
        super().__init__()

        # Context encoder
        self.encoder = SparseResNet50()

        # Target encoder = CÓPIA exata do encoder (sem sparse)
        base = models.resnet50(weights=None)
        self.target = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3, base.layer4
        )

        # Copia os pesos do encoder → target
        tmp = models.resnet50(weights=None)
        tmp.load_state_dict(self.encoder.state_dict(), strict=False)
        self.target.load_state_dict(tmp.state_dict(), strict=False)

        # Predictor
        self.predictor = Predictor(dim=2048)

        # Mask token
        self.mask_token = nn.Parameter(torch.zeros(1, 2048, 1, 1))

    def forward(self, x, mask):

        # Context branch
        ctx_feat = self.encoder(x, mask)

        m = F.interpolate(mask, size=ctx_feat.shape[2:], mode="nearest")
        masked_feat = ctx_feat + m * self.mask_token

        pred = self.predictor(masked_feat)

        # Normalização (ESSENCIAL)
        pred = F.normalize(pred, dim=1)

        with torch.no_grad():
            tgt = self.target(x)
            tgt = F.normalize(tgt, dim=1)

        return pred, tgt


# ================================================================
# 8) JEPA Loss
# ================================================================
def jepa_loss(pred, tgt, mask):
    m = F.interpolate(mask, size=pred.shape[2:], mode="nearest")
    return ((pred - tgt) ** 2 * m).sum() / m.sum().clamp(min=1)


# ================================================================
# 9) Validação usando máscara real
# ================================================================
def validate(model, loader, device="cuda"):
    model.eval()
    total, count = 0, 0
    with torch.no_grad():
        for img in loader:
            img = img.to(device)
            mask = generate_mask().to(device)

            pred, tgt = model(img, mask)
            loss = jepa_loss(pred, tgt, mask)

            total += loss.item() * img.size(0)
            count += img.size(0)

    return total / count


from torch_snippets.torch_loader import Report


# ================================================================
# 10) Treino com Checkpoint
# ================================================================
def train(model, train_loader, val_loader, epochs=100, device="cuda", ckpt="best_jepa.pth"):

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-6)  # LR estável

    ema_m = 0.996
    best_val = float('inf')

    log = Report(epochs)

    for ep in range(1, epochs+1):
        model.train()
        total, count = 0, 0

        for img in train_loader:
            img = img.to(device)
            mask = generate_mask().to(device)

            pred, tgt = model(img, mask)
            loss = jepa_loss(pred, tgt, mask)

            opt.zero_grad()
            loss.backward()
            opt.step()

            update_ema(model.target, model.encoder, ema_m)
            ema_m = min(1.0, ema_m + 0.0002)

            total += loss.item() * img.size(0)
            count += img.size(0)

        train_loss = total / count
        val_loss = validate(model, val_loader, device)

        log.record(pos=ep, trn_loss=train_loss, end='\r')
        log.record(pos=ep, val_loss=val_loss, end='\r')

        print(f"[Epoch {ep}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), ckpt)
            print(f" -> Melhor modelo salvo! (val_loss={val_loss:.4f})")

        log.report_avgs(ep+1)

    torch.save(model.state_dict(), "models/jepa/final_jepa.pth")

    log.plot_epochs(log=True)


# ================================================================
# 11) Execução
# ================================================================
if __name__ == "__main__":
    trainset = CorelDataset("data/corel_split/train")
    valset = CorelDataset("data/corel_split/val")

    trainloader = DataLoader(trainset, batch_size=16, shuffle=True, num_workers=4)
    valloader = DataLoader(valset, batch_size=16, shuffle=False, num_workers=4)

    model = CNNJEPA()
    train(model, trainloader, valloader, epochs=100,
          device="cuda", ckpt="models/jepa/best_jepa_corel.pth")
