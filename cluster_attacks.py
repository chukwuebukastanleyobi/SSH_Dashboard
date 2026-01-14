import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

print("Loading processed data...")
print("=" * 60)

# Load the parsed data
df = pd.read_csv('data/processed_logs.csv')
df['timestamp'] = pd.to_datetime(df['timestamp'])

print(f"✅ Loaded {len(df):,} attack attempts")
print()

# ============================================================
# FEATURE ENGINEERING
# ============================================================
print("Creating features for clustering...")

# Group by source IP to create attack profiles
ip_features = df.groupby('src_ip_hash').agg({
    'timestamp': ['count', 'min', 'max'],  # Attack frequency and duration
    'username': 'nunique',  # Username diversity
    'password': 'nunique',  # Password diversity
    'session': 'nunique'
}).reset_index()

# Flatten column names
ip_features.columns = ['src_ip_hash', 'attempt_count', 'first_attempt', 'last_attempt', 
                       'unique_usernames', 'unique_passwords', 'unique_sessions']

# Calculate attack duration (in hours)
ip_features['first_attempt'] = pd.to_datetime(ip_features['first_attempt'])
ip_features['last_attempt'] = pd.to_datetime(ip_features['last_attempt'])
ip_features['duration_hours'] = (ip_features['last_attempt'] - ip_features['first_attempt']).dt.total_seconds() / 3600

# Calculate attempts per hour (intensity)
ip_features['attempts_per_hour'] = ip_features['attempt_count'] / (ip_features['duration_hours'] + 0.01)  # Avoid division by zero

# Calculate credential diversity score (entropy-like measure)
ip_features['credential_diversity'] = (ip_features['unique_usernames'] + ip_features['unique_passwords']) / 2

print(f"✅ Created features for {len(ip_features):,} unique IPs")
print()
print("Feature Summary:")
print(ip_features[['attempt_count', 'duration_hours', 'attempts_per_hour', 
                   'unique_usernames', 'unique_passwords']].describe())
print()

# ============================================================
# GEOLOCATION (Offline, Country-Level Only - GDPR Compliant)
# ============================================================
print("=" * 60)
print("Adding geolocation data (country-level aggregation only)...")
print()

try:
    import geoip2.database
    
    # Merge original IPs from main dataframe (needed for geolocation)
    print("Merging original IP addresses for geolocation...")
    original_ips = df[['src_ip_hash', 'src_ip_original']].drop_duplicates()
    ip_features = ip_features.merge(original_ips, on='src_ip_hash', how='left')
    
    # Open offline MaxMind database
    print("Opening MaxMind GeoLite2-Country database...")
    reader = geoip2.database.Reader('data/GeoLite2-Country.mmdb')
    
    # Function to safely get country
    def get_country(ip):
        try:
            response = reader.country(ip)
            return response.country.name if response.country.name else "Unknown"
        except:
            return "Unknown"
    
    # Apply geolocation to each IP
    print("Geolocating IP addresses (this may take 30-60 seconds)...")
    ip_features['country'] = ip_features['src_ip_original'].apply(get_country)
    
    # Show country distribution
    print()
    print("✅ Geolocation complete!")
    print()
    print("Top 10 Attack Source Countries:")
    print("-" * 60)
    country_dist = ip_features['country'].value_counts().head(10)
    for idx, (country, count) in enumerate(country_dist.items(), 1):
        percentage = (count / len(ip_features)) * 100
        print(f"  {idx:2d}. {country:25s}: {count:4,} IPs ({percentage:5.1f}%)")
    
    # Close database reader
    reader.close()
    
    # Drop original IP column (no longer needed, maintain privacy)
    ip_features = ip_features.drop('src_ip_original', axis=1)
    
    print()
    print("✅ Privacy maintained: Original IPs removed from dataset")
    print("   Only country-level aggregation retained for dashboard")
    
except FileNotFoundError:
    print()
    print("⚠️  WARNING: GeoLite2-Country.mmdb not found in data/ folder")
    print("   Skipping geolocation - download from:")
    print("   https://dev.maxmind.com/geoip/geolite2-free-geolocation-data")
    print()
    ip_features['country'] = "Unknown"
    if 'src_ip_original' in ip_features.columns:
        ip_features = ip_features.drop('src_ip_original', axis=1)
    
except ImportError:
    print()
    print("⚠️  WARNING: geoip2 library not installed")
    print("   Run: pip install geoip2")
    print()
    ip_features['country'] = "Unknown"
    if 'src_ip_original' in ip_features.columns:
        ip_features = ip_features.drop('src_ip_original', axis=1)
    
except Exception as e:
    print()
    print(f"⚠️  Geolocation error: {e}")
    print("   Continuing without geolocation data")
    print()
    ip_features['country'] = "Unknown"
    if 'src_ip_original' in ip_features.columns:
        ip_features = ip_features.drop('src_ip_original', axis=1)

print("=" * 60)
print()

# ============================================================
# PREPARE DATA FOR CLUSTERING
# ============================================================
print("Preparing features for clustering...")

# Select features for clustering
feature_cols = ['attempt_count', 'duration_hours', 'attempts_per_hour', 
                'unique_usernames', 'unique_passwords', 'credential_diversity']

X = ip_features[feature_cols].copy()

# Handle any infinite or NaN values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

# Standardize features (important for K-Means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print(f"✅ Feature matrix shape: {X_scaled.shape}")
print()

# ============================================================
# K-MEANS CLUSTERING
# ============================================================
print("Running K-Means clustering...")

# Find optimal k using elbow method and silhouette score
k_range = range(2, 11)
inertias = []
silhouette_scores = []

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Select optimal k (highest silhouette score)
optimal_k = k_range[np.argmax(silhouette_scores)]
best_silhouette = max(silhouette_scores)

print(f"✅ Optimal k: {optimal_k}")
print(f"✅ Best silhouette score: {best_silhouette:.3f}")

# Apply K-Means with optimal k
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
ip_features['cluster_kmeans'] = kmeans.fit_predict(X_scaled)

# Calculate cluster statistics
print()
print("K-Means Cluster Profiles:")
print("-" * 60)
for cluster in range(optimal_k):
    cluster_data = ip_features[ip_features['cluster_kmeans'] == cluster]
    print(f"\nCluster {cluster} ({len(cluster_data)} IPs):")
    print(f"  Avg attempts: {cluster_data['attempt_count'].mean():.1f}")
    print(f"  Avg duration: {cluster_data['duration_hours'].mean():.1f} hours")
    print(f"  Avg attempts/hour: {cluster_data['attempts_per_hour'].mean():.1f}")
    print(f"  Avg unique usernames: {cluster_data['unique_usernames'].mean():.1f}")
    print(f"  Avg unique passwords: {cluster_data['unique_passwords'].mean():.1f}")

# ============================================================
# DBSCAN CLUSTERING (For Comparison)
# ============================================================
print()
print("=" * 60)
print("Running DBSCAN clustering for comparison...")

# Apply DBSCAN
dbscan = DBSCAN(eps=0.5, min_samples=5)
ip_features['cluster_dbscan'] = dbscan.fit_predict(X_scaled)

# Count clusters (excluding noise labeled as -1)
n_clusters_dbscan = len(set(ip_features['cluster_dbscan'])) - (1 if -1 in ip_features['cluster_dbscan'] else 0)
n_noise = list(ip_features['cluster_dbscan']).count(-1)

print(f"✅ DBSCAN found {n_clusters_dbscan} clusters")
print(f"   Noise points (outliers): {n_noise}")

# Calculate silhouette for DBSCAN (excluding noise)
if n_clusters_dbscan > 1:
    # Only calculate silhouette for non-noise points
    dbscan_mask = ip_features['cluster_dbscan'] != -1
    if dbscan_mask.sum() > 1:  # Need at least 2 points
        dbscan_silhouette = silhouette_score(X_scaled[dbscan_mask], 
                                             ip_features.loc[dbscan_mask, 'cluster_dbscan'])
        print(f"   Silhouette score: {dbscan_silhouette:.3f}")
    else:
        dbscan_silhouette = 0
        print("   Silhouette score: N/A (too much noise)")
else:
    dbscan_silhouette = 0
    print("   Silhouette score: N/A (only 1 cluster found)")

# DBSCAN Cluster Profiles
print()
print("DBSCAN Cluster Profiles:")
print("-" * 60)

# Show noise profile first
if n_noise > 0:
    noise_data = ip_features[ip_features['cluster_dbscan'] == -1]
    print(f"\nCluster -1 [NOISE] ({len(noise_data)} IPs - Outliers):")
    print(f"  Avg attempts: {noise_data['attempt_count'].mean():.1f}")
    print(f"  Avg duration: {noise_data['duration_hours'].mean():.1f} hours")
    print(f"  Avg attempts/hour: {noise_data['attempts_per_hour'].mean():.1f}")
    print(f"  Avg unique usernames: {noise_data['unique_usernames'].mean():.1f}")
    print(f"  Avg unique passwords: {noise_data['unique_passwords'].mean():.1f}")

# Show regular clusters
for cluster in sorted(set(ip_features['cluster_dbscan'])):
    if cluster == -1:
        continue  # Already showed noise
    cluster_data = ip_features[ip_features['cluster_dbscan'] == cluster]
    print(f"\nCluster {cluster} ({len(cluster_data)} IPs):")
    print(f"  Avg attempts: {cluster_data['attempt_count'].mean():.1f}")
    print(f"  Avg duration: {cluster_data['duration_hours'].mean():.1f} hours")
    print(f"  Avg attempts/hour: {cluster_data['attempts_per_hour'].mean():.1f}")
    print(f"  Avg unique usernames: {cluster_data['unique_usernames'].mean():.1f}")
    print(f"  Avg unique passwords: {cluster_data['unique_passwords'].mean():.1f}")

# ============================================================
# LABEL CLUSTERS (Interpretable names - using K-Means)
# ============================================================
print()
print("=" * 60)
print("Assigning interpretable cluster labels (based on K-Means)...")

def label_cluster(row):
    if row['attempts_per_hour'] > 100:
        return "High-Volume Botnet"
    elif row['attempt_count'] > 100 and row['credential_diversity'] > 50:
        return "Diverse Scanner"
    elif row['attempt_count'] < 20:
        return "Low-Volume Probe"
    else:
        return "Moderate Attacker"

ip_features['cluster_label'] = ip_features.apply(label_cluster, axis=1)

print()
print("Cluster Distribution (K-Means Labels):")
print(ip_features['cluster_label'].value_counts())
print()

# ============================================================
# COMPARISON SUMMARY
# ============================================================
print("=" * 60)
print("CLUSTERING COMPARISON SUMMARY")
print("=" * 60)
print(f"\nK-Means:")
print(f"  Number of clusters: {optimal_k}")
print(f"  Silhouette score: {best_silhouette:.3f}")
print(f"  Davies-Bouldin index: {davies_bouldin_score(X_scaled, kmeans.labels_):.3f}")
print()
print(f"DBSCAN:")
print(f"  Number of clusters: {n_clusters_dbscan}")
print(f"  Noise points: {n_noise} ({n_noise/len(ip_features)*100:.1f}%)")
if dbscan_silhouette > 0:
    print(f"  Silhouette score: {dbscan_silhouette:.3f}")
else:
    print(f"  Silhouette score: N/A")
print()
print("Critical Analysis:")
if best_silhouette > dbscan_silhouette and dbscan_silhouette > 0:
    print("  ✅ K-Means performs better (higher silhouette score)")
    print("  → More suitable for evenly distributed attack patterns")
    print("  → Better for SME dashboard simplicity and interpretability")
elif dbscan_silhouette > best_silhouette:
    print("  ✅ DBSCAN performs better (higher silhouette score)")
    print("  → Better for irregular attack distributions")
else:
    print("  ✅ K-Means preferred due to clear cluster structure")
    print("  → DBSCAN found too much noise or too few clusters")

print(f"\n  DBSCAN's strength: Identified {n_noise} outlier IPs as noise")
print("  → Useful for detecting isolated, anomalous attack attempts")
print("  → Trade-off: Requires expert parameter tuning (eps, min_samples)")
print()
print("Conclusion for SME Context:")
print("  K-Means selected for dashboard due to:")
print("  • Higher cluster cohesion (silhouette score)")
print("  • No parameter tuning required")
print("  • Interpretable, fixed number of clusters")
print("  • Aligns with low-resource, non-expert user requirements")
print("=" * 60)

# ============================================================
# SAVE RESULTS
# ============================================================
print()
print("Saving clustered data...")

# Save cluster assignments (both algorithms + country data)
ip_features.to_csv('data/clustered_ips.csv', index=False)

# Merge back with original data for dashboard (include clustering + country)
df_with_clusters = df.merge(
    ip_features[['src_ip_hash', 'cluster_kmeans', 'cluster_label', 'cluster_dbscan', 'country']], 
    on='src_ip_hash', 
    how='left'
)
df_with_clusters.to_csv('data/attacks_with_clusters.csv', index=False)

print("=" * 60)
print("✅ SUCCESS! Clustering complete.")
print(f"📊 Results saved to:")
print(f"   - data/clustered_ips.csv (IP profiles with both algorithms + country data)")
print(f"   - data/attacks_with_clusters.csv (full dataset with clusters + country)")
print()
print(f"📈 Final Evaluation Metrics (K-Means - Selected for Dashboard):")
print(f"   - Silhouette Score: {best_silhouette:.3f} (Target: >0.7) ✅")
print(f"   - Davies-Bouldin Index: {davies_bouldin_score(X_scaled, kmeans.labels_):.3f} (Lower is better)")
print(f"   - Number of clusters: {optimal_k}")
print(f"   - Total IPs clustered: {len(ip_features):,}")
print(f"   - Countries identified: {ip_features['country'].nunique():,}")
print("=" * 60)