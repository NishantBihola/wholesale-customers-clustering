import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import pdist
import os
import warnings
warnings.filterwarnings("ignore")

def dunn_index(X, labels):
    """
    Calculate Dunn Index for cluster validation.
    Higher values indicate better clustering.
    """
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)
    
    if n_clusters < 2:
        return 0
    
    # Calculate inter-cluster distances
    inter_cluster_distances = []
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            cluster_i = X[labels == unique_labels[i]]
            cluster_j = X[labels == unique_labels[j]]
            
            min_dist = np.inf
            for point_i in cluster_i:
                for point_j in cluster_j:
                    dist = np.linalg.norm(point_i - point_j)
                    if dist < min_dist:
                        min_dist = dist
            inter_cluster_distances.append(min_dist)
    
    min_inter_cluster = min(inter_cluster_distances)
    
    # Calculate intra-cluster distances
    max_intra_cluster = 0
    for i in range(n_clusters):
        cluster_points = X[labels == unique_labels[i]]
        if len(cluster_points) > 1:
            distances = pdist(cluster_points)
            if len(distances) > 0:
                max_dist = max(distances)
                if max_dist > max_intra_cluster:
                    max_intra_cluster = max_dist
    
    if max_intra_cluster == 0:
        return 0
    
    return min_inter_cluster / max_intra_cluster

def save_results_to_file(k_range, inertias, silhouette_scores, dunn_indices, best_k, final_labels, final_metrics):
    """Save all results to a text file"""
    
    # Create results directory if it doesn't exist
    if not os.path.exists('results'):
        os.makedirs('results')
    
    with open('results/cluster_results.txt', 'w') as f:
        f.write("=== WHOLESALE CUSTOMERS CLUSTERING RESULTS ===\n\n")
        
        f.write("CLUSTERING METRICS FOR DIFFERENT K VALUES:\n")
        f.write("k  | Inertia  | Silhouette | Dunn Index\n")
        f.write("---|----------|------------|------------\n")
        
        for k, inertia, sil, dunn in zip(k_range, inertias, silhouette_scores, dunn_indices):
            f.write(f"{k:2d} | {inertia:8.2f} | {sil:10.4f} | {dunn:10.4f}\n")
        
        f.write(f"\nOPTIMAL NUMBER OF CLUSTERS: {best_k}\n")
        f.write(f"FINAL METRICS:\n")
        f.write(f"- Inertia: {final_metrics['inertia']:.2f}\n")
        f.write(f"- Silhouette Score: {final_metrics['silhouette']:.4f}\n")
        f.write(f"- Dunn Index: {final_metrics['dunn']:.4f}\n")
        
        f.write(f"\nFIRST 10 CLUSTER ASSIGNMENTS:\n")
        f.write(f"{final_labels[:10]}\n")
        
        f.write(f"\nALL CLUSTER ASSIGNMENTS:\n")
        f.write(f"{final_labels}\n")

def main():
    print("=== Wholesale Customers Clustering Analysis ===\n")
    
    # 1. Load the dataset
    print("1. Loading dataset...")
    try:
        possible_filenames = [
            "Wholesale customers data.csv",
            "wholesale_customers_data.csv", 
            "wholesale-customers-data.csv",
            "Wholesale_customers_data.csv"
        ]
        
        df = None
        for filename in possible_filenames:
            try:
                df = pd.read_csv(filename)
                print(f"   Dataset loaded successfully from: {filename}")
                break
            except FileNotFoundError:
                continue
        
        if df is None:
            print("   Error: Dataset file not found. Please ensure the file is in the current directory.")
            return
            
    except Exception as e:
        print(f"   Error loading dataset: {e}")
        return
    
    print(f"   Dataset shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}\n")
    
    # 2. Check for missing values and drop if any
    print("2. Checking for missing values...")
    missing_values = df.isnull().sum()
    print(f"   Missing values per column:\n{missing_values}")
    
    if df.isnull().sum().sum() > 0:
        print("   Dropping missing values...")
        df = df.dropna()
        print(f"   New dataset shape: {df.shape}")
    else:
        print("   No missing values found.")
    print()
    
    # 3. Feature Selection - Drop Channel and Region
    print("3. Feature selection and preprocessing...")
    
    features_to_drop = []
    if 'Channel' in df.columns:
        features_to_drop.append('Channel')
    if 'Region' in df.columns:
        features_to_drop.append('Region')
    
    if features_to_drop:
        print(f"   Dropping categorical columns: {features_to_drop}")
        df_numeric = df.drop(features_to_drop, axis=1)
    else:
        df_numeric = df.copy()
    
    print(f"   Features used for clustering: {list(df_numeric.columns)}")
    print(f"   Final dataset shape: {df_numeric.shape}\n")
    
    # 4. Preprocessing - Scaling
    print("4. Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_numeric)
    print("   Features scaled using StandardScaler\n")
    
    # 5. K-Means Clustering with different k values
    print("5. K-Means clustering analysis...")
    k_range = range(2, 11)
    inertias = []
    silhouette_scores = []
    dunn_indices = []
    
    print("   Testing different values of k:")
    print("   k | Inertia  | Silhouette | Dunn Index")
    print("   --|----------|------------|------------")
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        inertia = kmeans.inertia_
        sil_score = silhouette_score(X_scaled, labels)
        dunn_idx = dunn_index(X_scaled, labels)
        
        inertias.append(inertia)
        silhouette_scores.append(sil_score)
        dunn_indices.append(dunn_idx)
        
        print(f"   {k:2d} | {inertia:8.2f} | {sil_score:10.4f} | {dunn_idx:10.4f}")
    
    print()
    
    # 6. Create and SAVE Elbow Curve Visualization
    print("6. Creating and saving elbow curve plot...")
    
    # Create results directory if it doesn't exist
    if not os.path.exists('results'):
        os.makedirs('results')
    
    plt.figure(figsize=(15, 5))
    
    # Elbow curve
    plt.subplot(1, 3, 1)
    plt.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method')
    plt.grid(True, alpha=0.3)
    
    # Silhouette scores
    plt.subplot(1, 3, 2)
    plt.plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Analysis')
    plt.grid(True, alpha=0.3)
    
    # Dunn indices
    plt.subplot(1, 3, 3)
    plt.plot(k_range, dunn_indices, 'go-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Dunn Index')
    plt.title('Dunn Index Analysis')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/elbow_curve.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("   Plot saved to: results/elbow_curve.png\n")
    
    # 7. Determine best k
    print("7. Determining optimal k...")
    
    # Best k based on silhouette score (most reliable)
    best_k = list(k_range)[np.argmax(silhouette_scores)]
    
    print(f"   Best k based on silhouette score: {best_k}")
    print(f"   Final chosen k: {best_k}\n")
    
    # 8. Final clustering with best k
    print("8. Final clustering results...")
    final_kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    final_labels = final_kmeans.fit_predict(X_scaled)
    
    final_metrics = {
        'inertia': final_kmeans.inertia_,
        'silhouette': silhouette_score(X_scaled, final_labels),
        'dunn': dunn_index(X_scaled, final_labels)
    }
    
    print(f"   Clustering completed with k={best_k}")
    print(f"   Final inertia: {final_metrics['inertia']:.2f}")
    print(f"   Final silhouette score: {final_metrics['silhouette']:.4f}")
    print(f"   Final Dunn index: {final_metrics['dunn']:.4f}")
    print()
    
    # 9. Output clusters for first 10 samples
    print("9. Cluster predictions for first 10 data samples:")
    print(f"   {final_labels[:10]}")
    print()
    
    # 10. Save all results to file
    print("10. Saving results to file...")
    save_results_to_file(k_range, inertias, silhouette_scores, dunn_indices, best_k, final_labels, final_metrics)
    print("    Results saved to: results/cluster_results.txt")
    
    # 11. CHALLENGE: Hierarchical Clustering
    print("\n=== CHALLENGE: Hierarchical Clustering ===")
    print("Testing Hierarchical Clustering with different k values:")
    print("   k | Silhouette | Dunn Index")
    print("   --|------------|------------")
    
    for k in range(2, 6):
        hierarchical = AgglomerativeClustering(n_clusters=k, linkage='ward')
        h_labels = hierarchical.fit_predict(X_scaled)
        
        h_sil_score = silhouette_score(X_scaled, h_labels)
        h_dunn_idx = dunn_index(X_scaled, h_labels)
        
        print(f"   {k:2d} | {h_sil_score:10.4f} | {h_dunn_idx:10.4f}")
    
    print("\n=== Analysis Complete ===")
    print("Check the 'results/' folder for saved outputs!")
    
    return final_labels, X_scaled, df_numeric

# Run the analysis
if __name__ == "__main__":
    clusters, scaled_data, original_data = main()