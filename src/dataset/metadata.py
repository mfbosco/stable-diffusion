import os
import json
import pandas as pd
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms
import numpy as np

# Configuração de caminhos
COREL_PATH = Path("./data/corel")  # Ajuste para o seu caminho
METADATA_PATH = Path("./data/corel/corel_metadata.jsonl")

def create_corel_metadata(base_path, include_captions=True):
    """
    Cria metadados para a base COREL

    Estrutura esperada:
    corel/
    ├── 0001_0001.png
    ├── 0001_0002.png
    ├── 0002_0001.png
    ├── 0002_0002.png
    └── 0003_0001.png

    Onde XXXX é a classe e YYYY é o número da imagem na classe
    """

    # Mapeamento de classes COREL para descrições textuais
    class_captions = {
        '0001': "a photorealistic image of the royal guard",
        '0002': "a photorealistic image of a train",
        '0003': "a photorealistic image of sweets",
        '0004': "a photorealistic image of vegetables",
        '0005': "a photorealistic image of snow",
        '0006': "a photorealistic image of the sunsent"
    }

    # Listar todas as imagens .png no diretório
    image_files = sorted(base_path.glob("*.png"))

    print(f"Encontradas {len(image_files)} imagens")

    # Extrair classes únicas a partir dos nomes dos arquivos
    classes_set = set()
    for img_file in image_files:
        # Extrair classe do nome do arquivo (XXXX_YYYY.png)
        class_id = img_file.stem.split('_')[0]
        classes_set.add(class_id)

    classes_list = sorted(classes_set)

    print(f"Encontradas {len(classes_list)} classes: {classes_list}")

    metadata = []

    # Processar cada imagem
    for img_file in image_files:
        try:
            # Extrair classe e número da imagem do nome do arquivo
            parts = img_file.stem.split('_')
            class_id = parts[0]
            image_num = parts[1]

            # Gerar caption para a imagem
            caption = class_captions[class_id] if include_captions else ""

            # Informações da imagem
            image_info = {
                #"image_id": f"{class_id}_{image_num}",
                "file_path": str(img_file.relative_to(base_path.parent)),
                "file_name": img_file.name,
                "text": caption,
                "class_id": class_id
            }

            metadata.append(image_info)

        except Exception as e:
            print(f"Erro ao processar {img_file}: {e}")

    return metadata

def save_metadata(metadata, output_path):
    """Salvar metadados em formato JSONL (uma linha JSON por registro)"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # MUDANÇA: Salvar cada item como uma linha separada
    with open(output_path, 'w') as f:
        for item in metadata:
            json.dump(item, f, ensure_ascii=False)  # ensure_ascii=False para caracteres especiais
            f.write('\n')  # Nova linha após cada objeto JSON

    print(f"Metadados salvos em formato JSONL: {output_path}")
    print(f"Total de linhas: {len(metadata)}")

def load_metadata(metadata_path):
    """Carregar metadados de arquivo JSONL"""
    metadata = []
    with open(metadata_path, 'r') as f:
        for line in f:
            if line.strip():  # Ignorar linhas vazias
                metadata.append(json.loads(line))
    return metadata

def create_metadata_dataframe(metadata):
    """Converter metadados para DataFrame do pandas"""
    df = pd.DataFrame(metadata)
    return df

def print_metadata_summary(metadata):
    """Imprimir resumo dos metadados"""
    print("\n" + "="*50)
    print("RESUMO DOS METADADOS COREL")
    print("="*50)
    print(f"Total de imagens: {len(metadata)}")
    print(f"Número de classes: {len(set(item['class_id'] for item in metadata))}")
    print(f"\nDistribuição por classe:")
    print("-"*50)

    for class_id in sorted(set(item['class_id'] for item in metadata)):
        num_images = sum(1 for item in metadata if item['class_id'] == class_id)
        print(f"Classe {class_id:10s}: {num_images:4d} imagens")

    print("="*50)
