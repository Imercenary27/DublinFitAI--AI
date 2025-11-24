import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def cluster_sensors(df):
    """Perform K-means clustering with quality labeling"""
    df = _clean_data(df)
    
    # Feature scaling
    features = df[['aqi', 'temp', 'humidity', 'noise']]
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    
    # Dynamic clustering
    n_clusters = min(3, len(scaled_features))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df['cluster'] = kmeans.fit_predict(scaled_features)
    
    # Quality labeling
    cluster_means = df.groupby('cluster')['aqi'].mean().sort_values()
    df['quality_rank'] = df['cluster'].map({k: i for i, k in enumerate(cluster_means.index)})
    df['quality_label'] = pd.qcut(df['quality_rank'], 3, labels=['good', 'better', 'bad'])
    
    return df, scaler

def _clean_data(df):
    """Data validation and cleaning"""
    return df[
        (df['aqi'].between(0, 5)) & 
        (df['noise'].between(30, 120)) &
        (df['humidity'].between(0, 100))
    ].dropna(subset=['lat', 'lon'])
