import os
import shutil
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split

def split_corel(
    source_dir,
    output_dir="../../data/corel_split",
    train_size=0.7,
    val_size=0.15,
    test_size=0.15,
):
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6, "Soma das proporções deve ser 1."

    source = Path(source_dir)
    out = Path(output_dir)

    # Criar diretórios finais
    for split in ["train", "val", "test"]:
        for c in range(1, 7):  # classes 1..6
            (out / split / f"{c:04d}").mkdir(parents=True, exist_ok=True)

    # Agrupar arquivos por classe (extraída do prefixo)
    class_to_files = defaultdict(list)

    for file in source.iterdir():
        if file.is_file() and file.suffix.lower() in [".png", ".jpg", ".jpeg"]:
            prefix = file.name.split("_")[0]
            if prefix.isdigit():
                cls = int(prefix)  # 0001 → 1
                class_to_files[cls].append(file)

    print("Arquivos encontrados por classe:")
    for cls, files in class_to_files.items():
        print(f"Classe {cls}: {len(files)} arquivos")

    # Split estratificado manual por classe
    for cls, files in class_to_files.items():
        files = list(files)

        # Primeiro split: treino vs resto
        train_files, temp_files = train_test_split(
            files, train_size=train_size, shuffle=True, random_state=42
        )

        # Agora dividir o "resto" em val/test
        relative_val = val_size / (val_size + test_size)
        val_files, test_files = train_test_split(
            temp_files, train_size=relative_val, shuffle=True, random_state=42
        )

        # Copiar os arquivos
        for f in train_files:
            shutil.copy(f, out / "train" / f"{cls:04d}" / f.name)

        for f in val_files:
            shutil.copy(f, out / "val" / f"{cls:04d}" / f.name)

        for f in test_files:
            shutil.copy(f, out / "test" / f"{cls:04d}" / f.name)

        print(f"\nClasse {cls}:")
        print(f"  Treino: {len(train_files)}")
        print(f"  Validação: {len(val_files)}")
        print(f"  Teste: {len(test_files)}")

    print("\n✔ Split finalizado!")
    print(f"Dados salvos em: {output_dir}")


if __name__ == "__main__":
    split_corel("../../data/corel")
