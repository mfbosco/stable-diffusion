"""
Treinamento LoRA para Stable Diffusion.

1) Carrega o modelo base (Stable Diffusion v1.5) e congela os pesos originais

2) Adiciona camadas LoRA treináveis em:
    - UNet (responsável pela geração de imagens)
    - Text Encoder (opcional, para melhor alinhamento texto-imagem)

3) Treina apenas os pesos LoRA (~1-5% dos parâmetros totais) usando:
    - Dataset customizado de imagens + captions
    - Gradient accumulation (para simular batches maiores)
    - Mixed precision (fp16) para economizar memória
    - VAE movido para CPU quando não está em uso

4) Salva os pesos LoRA (arquivo .safetensors) que podem ser:
    - Carregados sobre o modelo base original
    - Compartilhados facilmente (arquivos pequenos ~5-50MB)
    - Combinados com outros LoRAs

Alterações necessárias para base COREL:
- Carregar dataset COREL
"""

# import packages
import torch
from accelerate import utils
from accelerate import Accelerator
from diffusers import DDPMScheduler,StableDiffusionPipeline
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from datasets import load_dataset
from torchvision import transforms
import math
from diffusers.optimization import get_scheduler
from tqdm.auto import tqdm
import torch.nn.functional as F
from diffusers.utils import convert_state_dict_to_diffusers
import gc

from datetime import datetime
formatted_date = datetime.now().strftime(r'%Y%m%d-%H%M%S')

# filepath: /Users/mabosco/Desktop/mestrado/MO433/Projeto Final/src/pre-trained/code6-train-model-with-lora.py

# train code
def main():
    utils.write_basic_config()

    # Hyperparameters - Compatível com MPS e CUDA
    pretrained_model_name_or_path = "runwayml/stable-diffusion-v1-5"
    lora_rank = 4
    lora_alpha = 4
    text_encoder_lora_rank = 4
    text_encoder_lora_alpha = 4
    train_text_encoder = True
    learning_rate = 1e-4
    text_encoder_lr = 5e-5
    adam_beta1, adam_beta2 = 0.9, 0.999
    adam_weight_decay = 1e-2
    adam_epsilon = 1e-08
    dataset_name = None
    train_data_dir = "./data/corel"  # modificando para o dataset corel
    top_rows = 4
    output_dir = "models/corel_lora" # modificando para o dataset corel
    resolution = 128 # testando com resolução 16x16
    center_crop = True
    random_flip = True
    train_batch_size = 1
    gradient_accumulation_steps = 2 # testando com 2 (antes era 4)
    num_train_epochs = 200 # testando para 100 epocas
    lr_scheduler_name = "constant"
    max_grad_norm = 1.0

    # MUDANÇA 1: Detecção automática de device
    is_mps = torch.backends.mps.is_available()
    is_cuda = torch.cuda.is_available()

    if is_mps:
        print("✓ MPS disponível (Apple Silicon)")
        enable_xformers = False  # Não compatível com MPS
        use_8bit_adam = False    # Não compatível com MPS
        mixed_precision = "no" # Não compatível com MPS
    elif is_cuda:
        print("✓ CUDA disponível")
        enable_xformers = True
        use_8bit_adam = True
        mixed_precision = "fp16"
    else:
        print("⚠️  Nenhuma GPU disponível, usando CPU")
        enable_xformers = False
        use_8bit_adam = False
        mixed_precision = "no"

    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps,
        mixed_precision=mixed_precision
    )
    device = accelerator.device
    print(f"Device em uso: {device}")

    # Load models
    noise_scheduler = DDPMScheduler.from_pretrained(
        pretrained_model_name_or_path,
        subfolder="scheduler"
    )
    weight_dtype = torch.float16

    pipe = StableDiffusionPipeline.from_pretrained(
        pretrained_model_name_or_path,
        torch_dtype=weight_dtype
    ).to(device)

    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    vae = pipe.vae
    unet = pipe.unet

    # Enable optimizations
    unet.enable_gradient_checkpointing()
    if train_text_encoder:
        text_encoder.gradient_checkpointing_enable()

    # MUDANÇA 2: Só ativar xFormers se disponível
    if enable_xformers:
        try:
            unet.enable_xformers_memory_efficient_attention()
            print("✓ xFormers ativado")
        except:
            print("⚠ xFormers não disponível")
    else:
        print("ℹ️  xFormers desabilitado (MPS ou CPU)")


    # freeze parameters initially
    unet.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # Move VAE to CPU (will move to GPU only when encoding)
    #vae.to('cpu')
    #torch.cuda.empty_cache()
    gc.collect()

    # Configure UNet LoRA
    unet_lora_config = LoraConfig(
        r                     = lora_rank
        , lora_alpha          = lora_alpha
        , init_lora_weights   = "gaussian"
        , target_modules      = ["to_k", "to_q", "to_v", "to_out.0"]
    )

    # Add UNet adapter
    unet.add_adapter(unet_lora_config)

    # NEW: Configure and add text encoder LoRA
    if train_text_encoder:
        text_encoder_lora_config = LoraConfig(
            r                     = text_encoder_lora_rank
            , lora_alpha          = text_encoder_lora_alpha
            , init_lora_weights   = "gaussian"
            , target_modules      = ["q_proj", "k_proj", "v_proj", "out_proj"]
        )
        text_encoder.add_adapter(text_encoder_lora_config)
        print("✓ Text encoder LoRA enabled")

    # Upcast trainable parameters to fp32
    for param in unet.parameters():
        if param.requires_grad:
            param.data = param.to(torch.float32)

    if train_text_encoder:
        for param in text_encoder.parameters():
            if param.requires_grad:
                param.data = param.to(torch.float32)

    # Load dataset
    if dataset_name:
        dataset = load_dataset(dataset_name)
    else:
        dataset = load_dataset(
            "imagefolder"
            , data_dir = train_data_dir
        )
 
    train_data = dataset["train"]

    # ✅ MODIFICAR: Selecionar samples_per_class imagens de cada classe
    # baseado no nome do arquivo (formato: XXXX_YYYY.png)
    samples_per_class = 4

    print(f"\n🔍 Dataset original: {len(train_data)} imagens")

    # Extrair classe do nome do arquivo
    from collections import defaultdict
    from pathlib import Path

    class_indices = defaultdict(list)

    for idx in range(len(train_data)):
        # Pegar o caminho da imagem
        img_path = train_data[idx]['image'].filename

        # Extrair nome do arquivo (ex: "0001_0002.png")
        filename = Path(img_path).name

        # Extrair classe (primeiros 4 dígitos antes do "_")
        class_id = filename.split('_')[0]

        # Adicionar até samples_per_class por classe
        if len(class_indices[class_id]) < samples_per_class:
            class_indices[class_id].append(idx)

    # Flatten para lista única e ordenar
    selected_indices = []
    for class_id in sorted(class_indices.keys()):
        selected_indices.extend(class_indices[class_id])
        print(f"  Classe {class_id}: {len(class_indices[class_id])} imagens")

    # Aplicar seleção
    dataset["train"] = train_data.select(selected_indices)

    # train_data = dataset["train"]
    # dataset["train"] = train_data.select(range(top_rows))
    # print(dataset["train"])

    # ✅ MODIFICAR: Selecionar samples_per_class imagens de cada classe
    # baseado no nome do arquivo (formato: XXXX_YYYY.png)
    samples_per_class = 4

    print(f"\n🔍 Dataset original: {len(train_data)} imagens")

    # Extrair classe do nome do arquivo
    from collections import defaultdict
    from pathlib import Path

    class_indices = defaultdict(list)

    for idx in range(len(train_data)):
        # Pegar o caminho da imagem
        img_path = train_data[idx]['image'].filename

        # Extrair nome do arquivo (ex: "0001_0002.png")
        filename = Path(img_path).name

        # Extrair classe (primeiros 4 dígitos antes do "_")
        class_id = filename.split('_')[0]

        # Adicionar até samples_per_class por classe
        if len(class_indices[class_id]) < samples_per_class:
            class_indices[class_id].append(idx)

    # Flatten para lista única e ordenar
    selected_indices = []
    for class_id in sorted(class_indices.keys()):
        selected_indices.extend(class_indices[class_id])
        print(f"  Classe {class_id}: {len(class_indices[class_id])} imagens")

    # Aplicar seleção
    dataset["train"] = train_data.select(selected_indices)

    print(f"\n✓ Dataset filtrado: {len(dataset['train'])} imagens")
    print(f"  ({samples_per_class} imagens × {len(class_indices)} classes)")
    print(dataset["train"])

    # Preprocessing
    dataset_columns = list(dataset["train"].features.keys())

    # Find the indices of the desired columns
    image_idx = dataset_columns.index('image')
    caption_idx = dataset_columns.index('text')

    # Get the actual column names using integer indices
    image_column = dataset_columns[image_idx]
    caption_column = dataset_columns[caption_idx]

    def tokenize_captions(examples, is_train=True):
        captions = []
        for caption in examples[caption_column]:
            if isinstance(caption, str):
                captions.append(caption)
        inputs = tokenizer(
            captions, max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
        )
        return inputs.input_ids

    train_transforms = transforms.Compose(
        [
            transforms.Resize(
                resolution
                , interpolation=transforms.InterpolationMode.BILINEAR
            )
            , transforms.CenterCrop(resolution) if center_crop else transforms.RandomCrop(resolution)
            , transforms.RandomHorizontalFlip() if random_flip else transforms.Lambda(lambda x: x)
            , transforms.ToTensor()
            , transforms.Normalize([0.5], [0.5])
        ]
    )

    def preprocess_train(examples):
        images                      = [image.convert("RGB") for image in examples[image_column]]
        examples["pixel_values"]    = [train_transforms(image) for image in images]
        examples["input_ids"]       = tokenize_captions(examples)
        return examples

    with accelerator.main_process_first():
        train_dataset = dataset["train"].with_transform(preprocess_train)

    def collate_fn(examples):
        pixel_values    = torch.stack([example["pixel_values"] for example in examples])
        pixel_values    = pixel_values.to(memory_format = torch.contiguous_format).float()
        input_ids       = torch.stack([example["input_ids"] for example in examples])
        return {"pixel_values": pixel_values, "input_ids": input_ids}

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset
        , shuffle       = True
        , collate_fn    = collate_fn
        , batch_size    = train_batch_size
        , num_workers   = 0
    )

    print("Data Size:",len(train_dataloader))

    num_update_steps_per_epoch  = math.ceil(len(train_dataloader) / train_batch_size)
    max_train_steps             = num_train_epochs * num_update_steps_per_epoch

    # NEW: Collect trainable parameters from both UNet and text encoder
    unet_lora_layers = list(filter(lambda p: p.requires_grad, unet.parameters()))

    if train_text_encoder:
        text_encoder_lora_layers = list(filter(lambda p: p.requires_grad, text_encoder.parameters()))
        # Use different learning rates for UNet and text encoder
        params_to_optimize = [
            {"params": unet_lora_layers, "lr": learning_rate},
            {"params": text_encoder_lora_layers, "lr": text_encoder_lr}
        ]
    else:
        params_to_optimize = unet_lora_layers

    # MUDANÇA 3: Optimizer sem 8-bit para MPS
    if use_8bit_adam:
        import bitsandbytes as bnb
        optimizer_cls = bnb.optim.AdamW8bit
        print("✓ Usando AdamW 8-bit")
    else:
        optimizer_cls = torch.optim.AdamW
        print("✓ Usando AdamW padrão")

    if train_text_encoder:
        optimizer = optimizer_cls(
            params_to_optimize,
            betas=(adam_beta1, adam_beta2),
            weight_decay=adam_weight_decay,
            eps=adam_epsilon
        )
    else:
        optimizer = optimizer_cls(
            params_to_optimize,
            lr=learning_rate,
            betas=(adam_beta1, adam_beta2),
            weight_decay=adam_weight_decay,
            eps=adam_epsilon
        )

    lr_scheduler = get_scheduler(
        lr_scheduler_name
        , optimizer = optimizer
    )

    # Prepare everything with accelerator
    if train_text_encoder:
        unet, text_encoder, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            unet, text_encoder, optimizer, train_dataloader, lr_scheduler
        )
    else:
        unet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
            unet, optimizer, train_dataloader, lr_scheduler
        )

    max_train_steps = num_train_epochs*len(train_dataloader)
    progress_bar = tqdm(
        range(0, max_train_steps)
        , initial   = 0
        , desc      = "Steps"
        , disable   = not accelerator.is_local_main_process,
    )

    # MUDANÇA 4: Training loop com sync_gradients correto
    import time
    for epoch in range(num_train_epochs):
        unet.train()
        if train_text_encoder:
            text_encoder.train()

        for step, batch in enumerate(train_dataloader):
            step_start = time.time()

            with accelerator.accumulate(unet):
                # Encode images
                # vae.to(device)
                with torch.no_grad():
                    latents = vae.encode(batch["pixel_values"].to(dtype=weight_dtype)).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor
                # vae.to('cpu')
                # gc.collect()

                # Sample noise and timesteps
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=latents.device
                ).long()

                # Get text embeddings
                if train_text_encoder:
                    encoder_hidden_states = text_encoder(batch["input_ids"])[0]
                else:
                    with torch.no_grad():
                        encoder_hidden_states = text_encoder(batch["input_ids"])[0]

                # Add noise and predict
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                else:
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)

                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

                # Backprop
                accelerator.backward(loss)

                # MUDANÇA 5: Só fazer step quando gradientes sincronizarem
                if accelerator.sync_gradients:
                    if train_text_encoder:
                        params_to_clip = unet_lora_layers + text_encoder_lora_layers
                    else:
                        params_to_clip = unet_lora_layers

                    accelerator.clip_grad_norm_(params_to_clip, max_grad_norm)
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()
                    progress_bar.update(1)

            # ✅ ADICIONAR: Logging detalhado
                step_time = time.time() - step_start
                if step % 10 == 0:
                    print(f"\nStep {step}: loss={loss.item():.4f}, time={step_time:.2f}s")
                    if device.type == 'mps':
                        print(f"  MPS allocated: {torch.mps.current_allocated_memory() / 1024**2:.1f} MB")
                    elif device.type == 'cuda':
                        print(f"  CUDA allocated: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")

            # ✅ ADICIONAR: Limpeza de memória periódica
            if step % 10 == 0:
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

            progress_bar.set_postfix({
                "epoch": epoch,
                "loss": f"{loss.item():.4f}",
                "lr": lr_scheduler.get_last_lr()[0]
            })

    # Save LoRA weights
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unet = unet.to(torch.float32)
        if train_text_encoder:
            text_encoder = text_encoder.to(torch.float32)

        unwrapped_unet = accelerator.unwrap_model(unet)
        unet_lora_state_dict = convert_state_dict_to_diffusers(
            get_peft_model_state_dict(unwrapped_unet)
        )

        text_encoder_lora_state_dict = None
        if train_text_encoder:
            unwrapped_text_encoder = accelerator.unwrap_model(text_encoder)
            text_encoder_lora_state_dict = convert_state_dict_to_diffusers(
                get_peft_model_state_dict(unwrapped_text_encoder)
            )

        weight_name = f"lora_sd15_rank{lora_rank}_r{resolution}_{formatted_date}.safetensors"

        StableDiffusionPipeline.save_lora_weights(
            save_directory=output_dir,
            unet_lora_layers=unet_lora_state_dict,
            text_encoder_lora_layers=text_encoder_lora_state_dict,
            safe_serialization=True,
            weight_name=weight_name
        )

        print(f"\n✓ LoRA salvo: {weight_name}")

    accelerator.end_training()

if __name__ == "__main__":
    main()
