# ================================================================
#  DGAE PRO – Diffusion-Guided Autoencoder (Encoder + Decoder PRO)
#  Treinamento completo com validação e best-model checkpoint
# ================================================================

import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torch.utils.data import DataLoader
from datasets import load_dataset
from diffusers import DDPMScheduler
import lpips


# ================================================================
#  1. Sinusoidal Time Embedding
# ================================================================
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            torch.linspace(math.log(1.0), math.log(10000.0), half, device=t.device)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


# ================================================================
#  2. Bloco residual fundamental
# ================================================================
class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.act = nn.SiLU()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)

        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.act(self.norm1(x))
        h = self.conv1(h)
        h = self.act(self.norm2(h))
        h = self.conv2(h)
        return h + self.skip(x)


# ================================================================
#  3. ENCODER PRO (tipo VAE / estilo Stable Diffusion)
# ================================================================
class EncoderPRO(nn.Module):
    def __init__(self, z_dim=32):
        super().__init__()

        self.down1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            ResBlock(64, 64),
            nn.Conv2d(64, 64, 4, 2, 1),  # 128 → 64
        )

        self.down2 = nn.Sequential(
            ResBlock(64, 128),
            nn.Conv2d(128, 128, 4, 2, 1),  # 64 → 32
        )

        self.down3 = nn.Sequential(
            ResBlock(128, 256),
            nn.Conv2d(256, 256, 4, 2, 1),  # 32 → 16
        )

        self.down4 = nn.Sequential(
            ResBlock(256, 256),
            nn.Conv2d(256, 256, 4, 2, 1),  # 16 → 8
        )

        self.out = nn.Conv2d(256, z_dim, 3, padding=1)

    def forward(self, x):
        x = self.down1(x)
        x = self.down2(x)
        x = self.down3(x)
        x = self.down4(x)
        z = self.out(x)
        return z


# ================================================================
#  4. DECODER PRO – U-Net de Difusão Profundo
# ================================================================
class UNetDiffusionPRO(nn.Module):
    def __init__(self, z_dim=32, time_dim=256):
        super().__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )

        self.inp = nn.Conv2d(3 + z_dim, 64, 3, padding=1)

        # encoder
        self.down1 = ResBlock(64, 128)
        self.ds1 = nn.Conv2d(128, 128, 4, 2, 1)

        self.down2 = ResBlock(128, 256)
        self.ds2 = nn.Conv2d(256, 256, 4, 2, 1)

        self.down3 = ResBlock(256, 256)
        self.ds3 = nn.Conv2d(256, 256, 4, 2, 1)

        # middle
        self.mid = ResBlock(256, 256)

        # decoder
        self.us3 = nn.ConvTranspose2d(256, 256, 4, 2, 1)
        self.up3 = ResBlock(256 + 256, 256)

        self.us2 = nn.ConvTranspose2d(256, 128, 4, 2, 1)
        self.up2 = ResBlock(128 + 256, 128)

        self.us1 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.up1 = ResBlock(64 + 128, 64)

        self.out = nn.Conv2d(64, 3, 3, padding=1)

        self.act = nn.SiLU()

    def forward(self, x_t, z_up, t):
        t_emb = self.time_mlp(t)

        h = self.inp(torch.cat([x_t, z_up], dim=1))

        h1 = self.down1(h)
        h2 = self.down2(self.ds1(h1))
        h3 = self.down3(self.ds2(h2))

        mid = self.mid(self.ds3(h3))

        u3 = torch.cat([self.us3(mid), h3], dim=1)
        u3 = self.up3(u3)

        u2 = torch.cat([self.us2(u3), h2], dim=1)
        u2 = self.up2(u2)

        u1 = torch.cat([self.us1(u2), h1], dim=1)
        u1 = self.up1(u1)

        return self.out(u1)


# ================================================================
#  5. Modelo completo DGAE PRO
# ================================================================
class DGAE_PRO(nn.Module):
    def __init__(self, z_dim=32):
        super().__init__()
        self.encoder = EncoderPRO(z_dim)
        self.decoder = UNetDiffusionPRO(z_dim)
        self.lpips = lpips.LPIPS(net="vgg")

    # def forward(self, x, noise_scheduler, alphas_cumprod):
    #     z = self.encoder(x)
    #     z_up = F.interpolate(z, size=x.shape[-2:], mode="nearest")

    #     bsz = x.size(0)
    #     t = torch.randint(
    #         0, noise_scheduler.config.num_train_timesteps, (bsz,), device=x.device
    #     ).long()

    #     noise = torch.randn_like(x)
    #     x_t = noise_scheduler.add_noise(x, noise, t)

    #     eps_pred = self.decoder(x_t, z_up, t)
    #     dsm = F.mse_loss(eps_pred, noise)

    #     kl = (z ** 2).mean()

    #     alpha_bar = alphas_cumprod[t].view(-1, 1, 1, 1)
    #     x0_pred = (x_t - torch.sqrt(1 - alpha_bar) * eps_pred) / torch.sqrt(alpha_bar)
    #     x0_pred = x0_pred.clamp(-1, 1)

    #     lp = self.lpips((x + 1) / 2, (x0_pred + 1) / 2).mean()

    #     loss = dsm + 0.001 * kl + 0.1 * lp
    #     return loss, {"dsm": dsm.item(), "kl": kl.item(), "lp": lp.item()}

    def encode(self, x):
        return self.encoder(x)
    
    def forward(self, x, noise_scheduler, alphas_cumprod):
        # -----------------------------------------
        # 1. Encoder
        # -----------------------------------------
        z = self.encoder(x)

        # Checagens do encoder
        if torch.isnan(z).any() or torch.isinf(z).any():
            print("⚠ [WARN] z contém NaN ou Inf — RESETANDO para valores próximos de zero")
            z = torch.nan_to_num(z, nan=0.0, posinf=1e-3, neginf=-1e-3)

        z_up = F.interpolate(z, size=x.shape[-2:], mode="nearest")

        # -----------------------------------------
        # 2. Amostragem de ruído e x_t
        # -----------------------------------------
        bsz = x.size(0)
        t = torch.randint(
            0, noise_scheduler.config.num_train_timesteps, (bsz,), device=x.device
        ).long()

        noise = torch.randn_like(x)

        # Checagem de ruído
        if torch.isnan(noise).any():
            print("⚠ [WARN] noise virou NaN — regenerando")
            noise = torch.randn_like(x)

        x_t = noise_scheduler.add_noise(x, noise, t)

        # -----------------------------------------
        # 3. Predição de ruído pelo decoder
        # -----------------------------------------
        eps_pred = self.decoder(x_t, z_up, t)

        # Checar eps_pred
        if torch.isnan(eps_pred).any() or torch.isinf(eps_pred).any():
            print("⚠ [WARN] eps_pred contém NaN/Inf — ajustando")
            eps_pred = torch.nan_to_num(eps_pred, nan=0.0, posinf=1e-3, neginf=-1e-3)

        # -----------------------------------------
        # 4. DSM Loss
        # -----------------------------------------
        dsm = F.mse_loss(eps_pred, noise)

        # -----------------------------------------
        # 5. KL (não é KL real, é L2 do z)
        # -----------------------------------------
        kl = (z ** 2).mean()

        # KL nunca deveria ser negativo — checar
        if kl.item() < 0:
            print(f"❗ ERRO: KL NEGATIVO ({kl.item()}) — ajustando para 0")
            kl = torch.abs(kl)

        # -----------------------------------------
        # 6. Reconstrução x₀ estabilizada
        # -----------------------------------------
        alpha_bar = alphas_cumprod[t].view(-1, 1, 1, 1)

        x0_pred = (x_t - torch.sqrt(1 - alpha_bar) * eps_pred) / torch.sqrt(alpha_bar)

        # Clamps severos de segurança
        x0_pred = torch.clamp(x0_pred, -1.0, 1.0)

        if torch.isnan(x0_pred).any():
            print("⚠ [WARN] x0_pred virou NaN — resetando para x")
            x0_pred = x.clone()

        # -----------------------------------------
        # 7. LPIPS
        # -----------------------------------------
        try:
            lp = self.lpips((x + 1) / 2, (x0_pred + 1) / 2).mean()
        except Exception as e:
            print("❗ ERRO no LPIPS:", e)
            lp = torch.tensor(0.0, device=x.device)

        # Caso LPIPS gere algo estranho
        if torch.isnan(lp).any() or lp.item() < 0:
            print(f"⚠ [WARN] LPIPS instável ({lp.item()}) — ajustando")
            lp = torch.abs(lp)

        # -----------------------------------------
        # 8. Loss final
        # -----------------------------------------
        loss = dsm + 0.001 * kl + 0.1 * lp

        # Verificação final
        if torch.isnan(loss).any() or torch.isinf(loss).any():
            print("❌ LOSS QUEBROU (NaN ou Inf). Pulando batch.")
            return torch.tensor(0.0, device=x.device, requires_grad=True), {
                "dsm": dsm.item(),
                "kl": kl.item(),
                "lp": lp.item(),
            }

        return loss, {"dsm": dsm.item(), "kl": kl.item(), "lp": lp.item()}


# ================================================================
#  6. Treinamento com validação + melhor checkpoint
# ================================================================
def train_dgae_pro(
    corel_dir="../../data/corel_split",
    batch_size=8,
    img_size=128,
    z_dim=64,
    num_epochs=10,
    lr=2e-4,
    output_dir="../../models/dgae_pro"
):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
    betas = noise_scheduler.betas.to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    model = DGAE_PRO(z_dim=z_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # -------------------------------
    # Dataset
    # -------------------------------
    T = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    def collate_fn(batch):
        imgs = []
        for ex in batch:
            img = ex["image"].convert("RGB")
            imgs.append(T(img))
        return {"pixel_values": torch.stack(imgs)}

    train_ds = load_dataset("imagefolder", data_dir=f"{corel_dir}/train")["train"]
    val_ds   = load_dataset("imagefolder", data_dir=f"{corel_dir}/val")["train"]

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_dl   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # -------------------------------
    # Treinamento
    # -------------------------------
    os.makedirs(output_dir, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(num_epochs):

        # ------- Treino -------
        model.train()
        for batch in train_dl:
            x = batch["pixel_values"].to(device)
            loss, _ = model(x, noise_scheduler, alphas_cumprod)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        print(f"Epoch {epoch} | Train loss = {loss.item():.4f}")

        # ------- Validação -------
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_dl:
                x = batch["pixel_values"].to(device)
                val_loss, _ = model(x, noise_scheduler, alphas_cumprod)
                val_losses.append(val_loss.item())

        val_loss = sum(val_losses) / len(val_losses)
        print(f"          Val loss = {val_loss:.4f}")

        # Save checkpoint por época
        torch.save(model.state_dict(), f"{output_dir}/dgae_pro_epoch{epoch}.pt")

        # Melhor modelo
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"{output_dir}/best_model.pt")
            print("          ✔ Melhor checkpoint salvo!")

    print("\nTreinamento concluído!")
    print("Melhor validação:", best_val_loss)


# ================================================================
# Execução direta
# ================================================================
if __name__ == "__main__":
    train_dgae_pro()
