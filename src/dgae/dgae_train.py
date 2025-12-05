# ================================================================
#  DGAE – Diffusion-Guided Autoencoder
#  Autor: ChatGPT (adaptado para base Corel)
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
# 1) Sinusoidal Time Embedding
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
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return emb


# ================================================================
# 2) Encoder Convolucional (parte VAE)
# ================================================================
class ConvEncoder(nn.Module):
    def __init__(self, latent_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(256, latent_dim, 3, 1, 1),
        )

    def forward(self, x):
        return self.net(x)


# ================================================================
# 3) UNet de difusão para predição de ruído
# ================================================================
class DiffusionUNet(nn.Module):
    def __init__(self, latent_dim=4, time_dim=256):
        super().__init__()

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
        )

        # Encoder
        self.down1 = nn.Conv2d(latent_dim + 3, 64, 3, 1, 1)
        self.down2 = nn.Conv2d(64, 128, 4, 2, 1)
        self.down3 = nn.Conv2d(128, 256, 4, 2, 1)

        # Middle
        self.mid = nn.Conv2d(256, 256, 3, 1, 1)

        # Decoder
        self.up3 = nn.ConvTranspose2d(256, 128, 4, 2, 1)
        self.up2 = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.out = nn.Conv2d(64, 3, 3, 1, 1)

        self.act = nn.ReLU()

    def forward(self, x_t, z_up, t):
        t_emb = self.time_mlp(t)

        # Primeiro bloco
        h = self.act(self.down1(torch.cat([x_t, z_up], dim=1)))
        h = self.act(self.down2(h))
        h = self.act(self.down3(h))

        # Middle
        h = self.act(self.mid(h))

        # Decoder
        h = self.act(self.up3(h))
        h = self.act(self.up2(h))

        # Output = predição do ruído
        return self.out(h)


# ================================================================
# 4) Modelo DGAE completo
# ================================================================
class DGAE(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.encoder = ConvEncoder(latent_dim)
        self.decoder = DiffusionUNet(latent_dim)
        self.lpips = lpips.LPIPS(net="vgg")
        self.latent_dim = latent_dim

    def forward(self, x, noise_scheduler, alphas_cumprod):
        # ------------------------------
        # 1. Encoder
        # ------------------------------
        z = self.encoder(x)
        z_up = torch.nn.functional.interpolate(
            z, size=x.shape[-2:], mode="nearest"
        )

        # ------------------------------
        # 2. Difusão: gerar x_t
        # ------------------------------
        bsz = x.size(0)
        t = torch.randint(
            0, noise_scheduler.config.num_train_timesteps,
            (bsz,), device=x.device
        ).long()

        noise = torch.randn_like(x)
        x_t = noise_scheduler.add_noise(x, noise, t)

        # ------------------------------
        # 3. Decoder prediz ruído
        # ------------------------------
        eps_pred = self.decoder(x_t, z_up, t)
        dsm = F.mse_loss(eps_pred, noise)

        # ------------------------------
        # 4. KL (regularização)
        # ------------------------------
        kl = (z ** 2).mean()

        # ------------------------------
        # 5. LPIPS pela reconstrução x0
        # ------------------------------
        alpha_bar = alphas_cumprod[t].view(-1, 1, 1, 1)
        x0_pred = (x_t - torch.sqrt(1 - alpha_bar) * eps_pred) / torch.sqrt(alpha_bar)
        x0_pred = x0_pred.clamp(-1, 1)

        lp = self.lpips((x+1)/2, (x0_pred+1)/2).mean()

        # ------------------------------
        # Loss final do DGAE
        # ------------------------------
        loss = dsm + 0.001 * kl + 0.1 * lp

        return loss, {"dsm": dsm.item(), "kl": kl.item(), "lpips": lp.item()}

    def encode(self, x):
        return self.encoder(x)


# ================================================================
# 5) Treinamento
# ================================================================
def train_dgae(
    corel_dir="../../data/corel_split",
    batch_size=8,
    img_size=128,
    num_epochs=100,
    lr=1e-4,
    output_dir="../../models/dgae/dgae_corel_ckpts"
):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # -------------------------
    # Scheduler de difusão
    # -------------------------
    noise_scheduler = DDPMScheduler(num_train_timesteps=1000)
    betas = noise_scheduler.betas.to(device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)

    # -------------------------
    # Modelo
    # -------------------------
    model = DGAE().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # -------------------------
    # Dataset: train + val
    # -------------------------
    # T = transforms.Compose([
    #     transforms.Resize(img_size),
    #     transforms.CenterCrop(img_size),
    #     transforms.ToTensor(),
    #     transforms.Normalize([0.5]*3, [0.5]*3)
    # ])

    # def preprocess(examples):
    #     examples["pixel_values"] = [T(img.convert("RGB")) for img in examples["image"]]
    #     return examples
    # ============================================================
    # Dataset: train + val  (SEM with_transform)
    # ============================================================

    T = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    def collate_fn(batch):
        # batch = [{"image": PIL, ...}, {"image": PIL, ...}, ...]
        imgs = []
        for example in batch:
            img = example["image"].convert("RGB")
            img = T(img)
            imgs.append(img)
        imgs = torch.stack(imgs)
        return {"pixel_values": imgs}

    # Carrega images como PIL
    train_ds = load_dataset(
        "imagefolder", data_dir=f"{corel_dir}/train"
    )["train"]

    val_ds = load_dataset(
        "imagefolder", data_dir=f"{corel_dir}/val"
    )["train"]

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )

    # # Carregar subconjuntos do split
    # train_ds = load_dataset("imagefolder", data_dir=f"{corel_dir}/train")["train"]
    # val_ds   = load_dataset("imagefolder", data_dir=f"{corel_dir}/val")["train"]

    # train_ds = train_ds.with_transform(preprocess)
    # val_ds   = val_ds.with_transform(preprocess)

    # train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    # val_dl   = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # -------------------------
    # Preparar diretórios
    # -------------------------
    os.makedirs(output_dir, exist_ok=True)

    # Controle do melhor modelo
    best_val_loss = float("inf")

    print("\nIniciando treinamento do DGAE...\n")

    for epoch in range(num_epochs):

        # ===========================================
        #                TREINO
        # ===========================================
        model.train()
        for batch in train_dl:
            x = batch["pixel_values"].to(device)

            loss, logs = model(x, noise_scheduler, alphas_cumprod)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        print(f"[Epoch {epoch}] Train loss = {loss.item():.4f}")

        # ===========================================
        #               VALIDAÇÃO
        # ===========================================
        model.eval()
        val_losses = []

        with torch.no_grad():
            for batch in val_dl:
                x = batch["pixel_values"].to(device)
                val_loss, _ = model(x, noise_scheduler, alphas_cumprod)
                val_losses.append(val_loss.item())

        val_loss_mean = sum(val_losses) / len(val_losses)
        print(f"           Val loss   = {val_loss_mean:.4f}")

        # ===========================================
        #             SALVAR MELHOR MODELO
        # ===========================================
        if val_loss_mean < best_val_loss:
            best_val_loss = val_loss_mean

            torch.save(
                model.state_dict(),
                os.path.join(output_dir, "best_model.pt")
            )
            print("           ✔ Melhor checkpoint salvo!")

        # Também salvar por epoch (opcional)
        torch.save(
            model.state_dict(),
            os.path.join(output_dir, f"dgae_epoch{epoch}.pt")
        )

    print("\nTreinamento concluído!")
    print(f"Melhor validação: {best_val_loss:.4f}")



# ================================================================
# 6) Extração de latentes para clustering
# ================================================================
def extract_latents(model_path, corel_dir="./data/corel", img_size=128):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DGAE().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    T = transforms.Compose([
        transforms.Resize(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    ds = load_dataset("imagefolder", data_dir=corel_dir)["train"]
    ds = ds.with_transform(lambda e: {"pixel_values": [T(i.convert("RGB")) for i in e["image"]]})
    dl = DataLoader(ds, batch_size=16)

    latents = []
    labels = []

    with torch.no_grad():
        for batch in dl:
            x = batch["pixel_values"].to(device)
            z = model.encode(x)                   # (B, C, H/4, W/4)
            z_vec = z.mean(dim=(2,3))            # (B, C)
            latents.append(z_vec.cpu())

    latents = torch.cat(latents)
    print("Latentes extraídos com shape:", latents.shape)
    return latents


# ================================================================
# Execução direta
# ================================================================
if __name__ == "__main__":
    train_dgae()
