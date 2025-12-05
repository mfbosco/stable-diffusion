import torch
import numpy as np
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import umap.umap_ as umap
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.cluster import KMeans

# Function to extract raw data, latent features, and labels for UMAP comparison for a given model and dataloader
def extract_data_for_comparison(model, dataloader, max_samples=2000, device='cpu'):
    """Extract raw data, latent features, and labels"""
    model.eval()
    device = device
    raw_data = []
    latent_features = []
    labels = []
    
    print("Extracting data for UMAP comparison...")
    
    with torch.no_grad():
        samples_collected = 0
        for data, label, _ in dataloader:
            if samples_collected >= max_samples:
                break
            
            data = data.to(device)
            
            # Raw pixel data
            raw_pixels = data.view(data.size(0), -1).cpu().numpy()
            raw_data.append(raw_pixels)
            
            # Latent features from encoder (not projection head)
            latent = model.encode_only(data)
            latent_flat = latent.view(latent.size(0), -1).cpu().numpy()
            latent_features.append(latent_flat)
            
            # Labels
            labels.append(label.numpy())
            
            samples_collected += len(data)
    
    raw_data = np.vstack(raw_data)[:max_samples]
    latent_features = np.vstack(latent_features)[:max_samples]
    labels = np.hstack(labels)[:max_samples]
    
    print(f"Extracted {len(raw_data)} samples:")
    print(f"  Raw data shape: {raw_data.shape}")
    print(f"  Latent features shape: {latent_features.shape}")
    
    return raw_data, latent_features, labels



# Function to apply PCA reduction to data
def apply_pca_reduction(data, n_components=50):
    """Apply PCA to reduce dimensionality"""
    print(f"Applying PCA reduction from {data.shape[1]} to {n_components} dimensions...")
    
    # Standardize first
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)
    
    # Apply PCA
    pca = PCA(n_components=n_components, random_state=42)
    data_pca = pca.fit_transform(data_scaled)
    
    explained_variance = pca.explained_variance_ratio_.sum()
    print(f"PCA explained variance ratio: {explained_variance:.3f}, with {n_components} components")
    
    return data_pca



# Function to apply UMAP projection to features
def apply_umap_projection(features, method_name, n_neighbors=15, min_dist=0.1):
    """Apply UMAP to project features to 2D"""
    print(f"Applying UMAP projection for {method_name}...")
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Apply UMAP
    reducer = umap.UMAP(
        n_components=2, 
        n_neighbors=n_neighbors, 
        min_dist=min_dist, 
        random_state=42,
        verbose=False
    )
    
    embedding = reducer.fit_transform(features_scaled)
    
    print(f"UMAP projection completed for {method_name}. Embedding shape: {embedding.shape}")
    return embedding



# Function to calculate clustering quality metrics
def calculate_metrics(embedding, labels, method_name):
    """Calculate clustering quality metrics"""
    # Silhouette score
    silhouette = silhouette_score(embedding, labels)
    
    # K-means clustering and ARI
    kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
    predicted_labels = kmeans.fit_predict(embedding)
    ari = adjusted_rand_score(labels, predicted_labels)
    
    print(f"{method_name}:")
    print(f"  Silhouette Score: {silhouette:.3f}")
    print(f"  Adjusted Rand Index: {ari:.3f}")
    
    return {'silhouette': silhouette, 'ari': ari}



# Function to plot comparison of three UMAP projections
def plot_umap_comparison(
        embeddings_dict, 
        labels, 
        methods = [],
        title = ""
    ):
    """Plot and save comparison of three UMAP projections"""
    # Criar figura com mais espaço para a colorbar
    fig = plt.figure(figsize=(20, 6))
    
    # Criar grid para os subplots (1 linha, 3 colunas)
    gs = plt.GridSpec(1, 4, width_ratios=[1, 1, 1, 0.05])
    
    # Criar os três axes principais para os plots
    axes = [plt.subplot(gs[0]), plt.subplot(gs[1]), plt.subplot(gs[2])]

    # Plot dos dados
    for i, method in enumerate(methods):
        embedding = embeddings_dict[method]
        
        # Create scatter plot
        scatter = axes[i].scatter(
            embedding[:, 0], 
            embedding[:, 1], 
            c=labels, 
            cmap='tab10', 
            alpha=0.7, 
            s=15
        )
        
        # Set title and labels
        axes[i].set_title(method, fontsize=12, fontweight='bold')
        axes[i].set_xlabel('UMAP Component 1')
        axes[i].set_ylabel('UMAP Component 2')
        axes[i].grid(True, alpha=0.3)
        
        # Remove tick labels for cleaner look
        axes[i].set_xticks([])
        axes[i].set_yticks([])
    
    # Adicionar colorbar no quarto subplot
    cbar_ax = plt.subplot(gs[3])
    cbar = plt.colorbar(scatter, cax=cbar_ax, ticks=range(10))
    cbar.set_label('Classes', fontsize=12)
    cbar.set_ticklabels([str(i) for i in range(10)])
    
    # Add main title
    plt.suptitle(title, 
                 fontsize=16, fontweight='bold', y=1.02)
    
    # Ajustar layout
    plt.tight_layout()
    
    return fig