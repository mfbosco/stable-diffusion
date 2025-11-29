"""
Geração de Imagens com LoRA Treinado.

1) Carrega o modelo Stable Diffusion v1.5 (base model)

2) Aplica o LoRA treinado (lora_sd15_rank4_r16_20251123-181621.safetensors) sobre o modelo base

3) Gera 4 imagens (256x256) a partir do prompt:
    - Prompt: "a toy bike. macro photo. 3d game asset"
    - Negative prompt: "low quality, blur, watermark..."

4) Salva as imagens:
    - Individualmente (toy_bike_timestamp_1.png, _2.png, etc.)
    - Como grid 2x2 (toy_bike_grid_timestamp.png)
"""
from diffusers import StableDiffusionPipeline
import torch
from diffusers.utils import make_image_grid
from diffusers import EulerDiscreteScheduler
from datetime import datetime
import os
import gc

lora_name = "lora_sd15_rank4_r128_20251126-095953.safetensors"
lora_dir = "./models/corel_lora"

# Configuration
NUM_IMAGES = 4
WIDTH = 128
HEIGHT = 128
SEED = 12

# Create output directory
output_dir = "./models/corel_lora/generated_images"
os.makedirs(output_dir, exist_ok=True)

# MUDANÇA 1: Detecção automática de device
is_mps = torch.backends.mps.is_available()
is_cuda = torch.cuda.is_available()

if is_mps:
    print("✓ MPS disponível (Apple Silicon)")
    enable_xformers = False  # Não compatível com MPS
    use_8bit_adam = False    # Não compatível com MPS
    device = torch.device('mps')
elif is_cuda:
    print("✓ CUDA disponível")
    enable_xformers = True
    use_8bit_adam = True
    device = torch.device('cuda')
else:
    print("⚠️  Nenhuma GPU disponível, usando CPU")
    enable_xformers = False
    use_8bit_adam = False
    device = torch.device('cpu')

print("=" * 50)
print("Loading Stable Diffusion model...")
print("=" * 50)

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None  # Remove safety checker to save VRAM
).to(device)

# Enable memory optimizations
pipe.enable_attention_slicing(slice_size=1)
pipe.enable_vae_tiling()
print("✓ Memory optimizations enabled")

print(f"\nLoading LoRA: {lora_name}")
pipe.load_lora_weights(
    pretrained_model_name_or_path_or_dict=lora_dir,
    weight_name=lora_name,
    adapter_name="az_lora"
)
pipe.set_adapters(["az_lora"], adapter_weights=[1.0])
print("✓ LoRA loaded successfully")

pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)

#prompt = "a toy bike. macro photo. 3d game asset"
#negative_prompt = "low quality, blur, watermark, words, name"

# Mapeamento de classes para prompts
class_to_prompt = {
    "0001": {
        "prompt": "Royal guard in full ceremonial uniform, standing at attention, photorealistic, sharp details.",
        "negative_prompt": "blurry, distorted uniform, wrong colors, extra limbs, cartoon style, incorrect anatomy."
    },
    "0002": {
        "prompt": "Vintage steam locomotive on railway tracks, detailed metal textures, smoke and steam, realistic lighting.",
        "negative_prompt": "low resolution, deformed wheels, missing parts, incorrect perspective, digital artifacts."
    },
    "0003": {
        "prompt": "Assorted gourmet desserts on a plate, vibrant colors, appetizing textures, high detail.",
        "negative_prompt": "unappetizing appearance, melted shapes, dull colors, blurry, distorted food."
    },
    "0004": {
        "prompt": "Fresh mixed vegetables on a wooden surface, crisp textures, natural lighting.",
        "negative_prompt": "bruised vegetables, dull colors, blurry details, unnatural shapes, noise."
    },
    "0005": {
        "prompt": "Expansive icy landscape with snow formations and frozen lakes, crisp cold atmosphere, clear sky.",
        "negative_prompt": "foggy blur, muddy textures, melted ice, incorrect colors, artifacts, distorted terrain."
    },
    "0006": {
        "prompt": "Vibrant sunset with warm gradient sky, glowing horizon, soft natural lighting.",
        "negative_prompt": "washed-out colors, overexposed sun, banding, blurry sky, unnatural hues, noise."
    }
}

print("\n" + "=" * 50)
print("GENERATION SETTINGS")
print("=" * 50)
#print(f"Prompt: {prompt}")
print(f"Resolution: {WIDTH}x{HEIGHT}")
print(f"Number of images: {NUM_IMAGES}")
print(f"Guidance scale: 8.5")
print(f"Seed: {SEED}")
print("=" * 50)

# Generate images ONE AT A TIME for better memory management
images = []
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

for i, class_id in enumerate(class_to_prompt):
    print(f"\n[{i+1}/{NUM_IMAGES}] Generating image... for class {class_id}")

    # MUDANÇA 2: Generator compatível com o device correto
    generator = torch.Generator(device=device).manual_seed(SEED + i)

    image = pipe(
        prompt=class_to_prompt[class_id]["prompt"],
        negative_prompt=class_to_prompt[class_id]["negative_prompt"],
        num_images_per_prompt=1,  # ONE at a time
        generator=generator,
        width=WIDTH,
        height=HEIGHT,
        guidance_scale=8.5
    ).images[0]

    images.append(image)

    # Save individual image immediately
    img_path = os.path.join(output_dir, f"corel_img_{timestamp}_{class_id}.png")
    image.save(img_path)
    print(f"  ✓ Saved: {img_path}")

    # MUDANÇA 3: Clear cache de forma compatível com MPS/CUDA
    if is_cuda:
        torch.cuda.empty_cache()
    elif is_mps:
        torch.mps.empty_cache()  # MPS também tem empty_cache
    gc.collect()

print("\n" + "=" * 50)
print("Creating image grid...")
grid = make_image_grid(images, cols=2, rows=3)
grid_path = os.path.join(output_dir, f"corel_img_grid_{timestamp}.png")
grid.save(grid_path)
print(f"✓ Grid saved: {grid_path}")

# Display in notebook if possible
try:
    from IPython.display import display, Image
    print("\nDisplaying grid in notebook:")
    display(grid)
except ImportError:
    print("\n(Not in Jupyter notebook - check saved files)")
except Exception as e:
    print(f"\n(Could not display: {e})")

# MUDANÇA 4: Cleanup compatível com todos os devices
pipe.to("cpu")
if is_cuda:
    torch.cuda.empty_cache()
elif is_mps:
    torch.mps.empty_cache()
gc.collect()

print("\n" + "=" * 50)
print("✓ GENERATION COMPLETE!")
print("=" * 50)
print(f"Total images generated: {len(images)}")
print(f"Output directory: {output_dir}")
print(f"\nIndividual images:")
for i in range(len(images)):
    print(f"  - corel_img_{timestamp}_{list(class_to_prompt.keys())[i]}.png")
print(f"\nGrid image:")
print(f"  - corel_img_grid_{timestamp}.png")
print("=" * 50)

# %%
