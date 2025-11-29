import torch
from torch.utils.data import Dataset
from PIL import Image
from pathlib import Path
import json

class CorelDataset(Dataset):
    """Dataset customizado para a base COREL"""

    def __init__(self, metadata_path, transform=None, base_path=None):
        """
        Args:
            metadata_path: Caminho para o arquivo de metadados JSON
            transform: Transformações a aplicar nas imagens
        """
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)

        self.images = self.metadata['images']
        self.transform = transform

        # Determinar caminho base
        if base_path is None:
            # Assume que as imagens estão em ../data/corel relativo ao metadata
            metadata_dir = Path(metadata_path).parent
            self.base_path = metadata_dir.parent / 'data' / 'corel'
        else:
            self.base_path = Path(base_path)

        print(f"Base path para imagens: {self.base_path}")
        print(f"Base path existe: {self.base_path.exists()}")


    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_info = self.images[idx]

        # Construir caminho correto da imagem
        # Se file_path já tem o caminho completo relativo
        img_path = Path(img_info['file_path'])

        # Se o caminho não for absoluto, combinar com base_path
        if not img_path.is_absolute():
            # Pegar apenas o nome do arquivo
            img_filename = img_path.name
            img_path = self.base_path / img_filename

        # Carregar imagem
        image = Image.open(img_path).convert('RGB')

        # Aplicar transformações
        if self.transform:
            image = self.transform(image)

        return {
            'image': image,
            'caption': img_info.get('caption', ""),
            'class_id': img_info['class_id'],
            'image_id': img_info['image_id']
        }
