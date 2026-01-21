# Projeto Final - MO433

## Impacto da Aumentação de Dados por Difusão e Validação via Agrupamento

**Autores:** Gabriel e Maria  
**Disciplina:** MO433 - Aprendizado de Máquina Não-Supervisionado  
**Período:** 2025/2026

---

## 📋 Descrição do Projeto

Este projeto investiga o impacto da aumentação de dados através de modelos de difusão estável (Stable Diffusion) no aprendizado auto-supervisionado de espaços latentes. O foco principal é avaliar como imagens sintéticas geradas por difusão podem melhorar o desempenho de técnicas de agrupamento e extração de características em cenários com poucas amostras.

### Objetivos Principais

1. **Estudo de Modelos de Difusão**: Análise de modelos de difusão estável em cenários com poucas amostras e suas aplicações no aprendizado auto-supervisionado.

2. **Geração de Imagens com Modelos Pré-treinados**: Adaptação e utilização de modelos pré-treinados para gerar imagens sintéticas da base COREL.

3. **Geração de Imagens do Zero**: Treinamento de modelos de difusão do zero especificamente para a base COREL.

4. **Implementação DGAE**: Aplicação da abordagem Diffusion-Guided AutoEncoder (DGAE) para aprendizado de características latentes.

5. **Avaliação de Agrupamento**: Comparação de diferentes técnicas de extração de características para tarefas de agrupamento, com e sem aumentação por difusão.

---

## 🗂️ Estrutura do Projeto

```
projeto_final/
├── 0-projeto-final.ipynb          # Notebook principal: criação de metadados
├── 0.1-train-from-vae.ipynb       # Treinamento de VAE
├── 1-DGAE.ipynb                   # Implementação do DGAE
├── 2-CNN_JEPA.ipynb               # Implementação do CNN-JEPA
├── 2.1-CNN-JEPA-LITE.ipynb        # Versão leve do CNN-JEPA
├── 3-new-BYOL.ipynb               # Implementação BYOL nova
├── 4-adapt-BYOL.ipynb             # Adaptação do BYOL
├── 5-byol-aug-generated.ipynb     # BYOL com augmentação
├── 5-byol-aug-generated_2inf.ipynb # BYOL com augmentação (2 inferências)
├── utils.py                       # Funções utilitárias
├── data/
│   ├── corel/                     # Dataset COREL original
│   └── corel_metadata.csv         # Metadados do dataset
├── src/
│   ├── dataset/                   # Módulos de dataset
│   ├── dgae/                      # Implementação DGAE
│   │   ├── dgae_pro.py
│   │   └── dgae_train.py
│   ├── cnn_jepa/                  # Implementação CNN-JEPA
│   │   └── cnn_jepa.py
│   └── pre-trained/               # Modelos pré-treinados
├── figs/                          # Figuras e visualizações
├── referencias/                   # Documentação e referências
│   └── projeto_final.pdf          # Relatório final
└── README.md                      # Este arquivo
```

---

## 🔬 Metodologias Implementadas

### 1. **DGAE (Diffusion-Guided AutoEncoder)**
- Autoencoder convolucional guiado por modelo de difusão pré-treinado
- Objetivo: aprendizado de características latentes para agrupamento
- Implementação: [`1-DGAE.ipynb`](1-DGAE.ipynb), [`src/dgae/`](src/dgae/)

### 2. **CNN-JEPA (CNN Joint-Embedding Predictive Architecture)**
- Arquitetura preditiva baseada em embeddings conjuntos
- Abordagem auto-supervisionada para extração de características
- Implementação: [`2-CNN_JEPA.ipynb`](2-CNN_JEPA.ipynb), [`src/cnn_jepa/`](src/cnn_jepa/)

### 3. **BYOL (Bootstrap Your Own Latent)**
- Aprendizado auto-supervisionado sem contrastivo negativo
- Múltiplas variações testadas com diferentes estratégias de aumentação
- Implementação: [`3-new-BYOL.ipynb`](3-new-BYOL.ipynb), [`4-adapt-BYOL.ipynb`](4-adapt-BYOL.ipynb)

### 4. **Modelos de Difusão**
- Stable Diffusion para geração de imagens sintéticas
- Treinamento com modelos pré-treinados e do zero
- VAE para aprendizado de representações latentes
- Implementação: [`src/pre-trained/`](src/pre-trained/), [`src/scrach/`](src/scrach/)

---

## 📊 Dataset

### COREL Dataset
- Base de imagens utilizada para todos os experimentos
- Estrutura organizada por classes
- Metadados gerados automaticamente com informações de classe e caminho
- Localização: [`data/corel/`](data/corel/)

---

## 🛠️ Dependências

### Principais Bibliotecas
```bash
torch                    # PyTorch para deep learning
torchvision              # Transformações e modelos de visão
diffusers                # Modelos de difusão (Hugging Face)
lpips                    # Perceptual loss
datasets                 # Carregamento de datasets
```

### Análise e Visualização
```bash
numpy
pandas
matplotlib
seaborn
scikit-learn            # PCA, clustering, métricas
umap-learn              # UMAP para visualização
```

### Instalação
```bash
pip install torch torchvision diffusers lpips datasets
pip install numpy pandas matplotlib seaborn scikit-learn umap-learn
```

---

## 🚀 Como Usar

### 1. Preparação dos Dados
Execute o notebook principal para criar os metadados:
```bash
jupyter notebook 0-projeto-final.ipynb
```

### 2. Treinamento dos Modelos

**DGAE:**
```bash
jupyter notebook 1-DGAE.ipynb
```

**CNN-JEPA:**
```bash
jupyter notebook 2-CNN_JEPA.ipynb
```

**BYOL:**
```bash
jupyter notebook 3-new-BYOL.ipynb
```

### 3. Avaliação
Cada notebook contém seções de avaliação com:
- Visualizações UMAP/t-SNE
- Métricas de clusterização (Silhouette Score, ARI)
- Comparações entre diferentes abordagens

---

## 📈 Métricas de Avaliação

O projeto utiliza diversas métricas para avaliar a qualidade das representações aprendidas:

- **Silhouette Score**: Qualidade dos clusters formados
- **Adjusted Rand Index (ARI)**: Concordância entre clusters e labels verdadeiros
- **UMAP/t-SNE**: Visualização dos espaços latentes
- **PCA**: Análise de componentes principais

---

## 📄 Utilitários

O arquivo [`utils.py`](utils.py) contém funções auxiliares para:
- Extração de dados e características latentes
- Visualização UMAP
- Cálculo de métricas de clustering
- Comparação entre modelos

---

## 📚 Referências

1. **Stable Diffusion**: Modelos de difusão para geração de imagens
2. **CNN-JEPA**: Joint-Embedding Predictive Architecture para CNNs
3. **DGAE**: Diffusion-Guided AutoEncoder para aprendizado de características

Para mais detalhes, consulte o relatório final: [`referencias/projeto_final.pdf`](referencias/projeto_final.pdf) ou [`MO433_Relatorio_Final__Gabriel_e_Maria.pdf`](MO433_Relatorio_Final__Gabriel_e_Maria.pdf)

---

## 👥 Autores

- **Maria Fernanda Bosco** - [@mfbosco](https://github.com/mfbosco)
- **Gabriel Carvalho Freitas** - [@GabrielCFreitas](https://github.com/GabrielCFreitas)

---

## 📝 Licença

Este projeto foi desenvolvido como parte da disciplina MO433 da Unicamp.

---

## 🔗 Links Úteis

- [Documentação PyTorch](https://pytorch.org/docs/)
- [Diffusers Library](https://huggingface.co/docs/diffusers/)
- [UMAP Documentation](https://umap-learn.readthedocs.io/)

---

**Status do Projeto:** ✅ Concluído  
**Última Atualização:** Janeiro 2026
