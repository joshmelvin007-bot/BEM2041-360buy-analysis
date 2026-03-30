import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = pd.read_excel('360buy_SurveyData.xlsx')
print("Dataset shape:", df.shape)
print("\nColumn names:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())
print("\nDescriptive statistics:")
print(df.describe().round(2))

seg_vars = ['CusChoice', 'ConstUp', 'ReplacReminder', 'ProInsuCov', 'ProdReturn']
desc_vars = ['CusAgeYr', 'CusGen', 'LevEdn', 'LevIncome', 'CusAcct']

X = df[seg_vars]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

inertia = []
sil_scores = {}

for k in range(2, 7):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertia.append(km.inertia_)
    sil_scores[k] = silhouette_score(X_scaled, labels)

print("\nSilhouette Scores:")
for k, score in sil_scores.items():
    print(f"  k={k}: {score:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(range(2, 7), inertia, marker='o', color='steelblue', linewidth=2)
axes[0].set_title('Elbow Method - Inertia by Number of Clusters', fontsize=13)
axes[0].set_xlabel('Number of Clusters (k)')
axes[0].set_ylabel('Inertia')
axes[0].set_xticks(range(2, 7))
axes[0].grid(True, alpha=0.3)

axes[1].plot(list(sil_scores.keys()), list(sil_scores.values()),
             marker='o', color='coral', linewidth=2)
axes[1].axvline(x=3, color='gray', linestyle='--', alpha=0.7, label='Selected k=3')
axes[1].set_title('Silhouette Scores by Number of Clusters', fontsize=13)
axes[1].set_xlabel('Number of Clusters (k)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_xticks(range(2, 7))
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('elbow_silhouette_plot.png', dpi=150, bbox_inches='tight')
plt.close()

km_final = KMeans(n_clusters=3, random_state=42, n_init=10)
df['Cluster'] = km_final.fit_predict(X_scaled)

segment_names = {
    0: 'Loyal Assurance Seekers',
    1: 'Tech-Forward Adopters',
    2: 'Passive Price-Conscious Browsers'
}
df['Segment'] = df['Cluster'].map(segment_names)

print("\nCluster sizes:")
print(df['Cluster'].value_counts().sort_index())
print("\nCluster sizes (%):")
print((df['Cluster'].value_counts(normalize=True).sort_index() * 100).round(1))

centroids = df.groupby('Cluster')[seg_vars].mean().round(2)
centroids.index = centroids.index.map(segment_names)
print("\nCluster Centroids (Mean Values):")
print(centroids)

all_vars = seg_vars + desc_vars

print("\n--- CLUSTER PROFILES: MEAN AND MEDIAN ---")
for cluster_id, name in segment_names.items():
    cluster_data = df[df['Cluster'] == cluster_id]
    print(f"\n{name} (n={len(cluster_data)}, {len(cluster_data)/len(df)*100:.1f}%)")
    print(f"  {'Variable':<20} {'Mean':>8} {'Median':>8}")
    print(f"  {'-'*38}")
    for var in all_vars:
        mean_val = cluster_data[var].mean()
        median_val = cluster_data[var].median()
        print(f"  {var:<20} {mean_val:>8.2f} {median_val:>8.2f}")

    female_pct = (cluster_data['CusGen'] == 1).sum() / len(cluster_data) * 100
    print(f"\n  Gender: {female_pct:.1f}% Female, {100-female_pct:.1f}% Male")

    edu_counts = cluster_data['LevEdn'].value_counts(normalize=True) * 100
    print(f"  Education: Undergrad={edu_counts.get(1,0):.1f}%, Masters+={edu_counts.get(2,0):.1f}%, DBA/PhD={edu_counts.get(3,0):.1f}%")

    acct_pct = (cluster_data['CusAcct'] == 1).sum() / len(cluster_data) * 100
    print(f"  Account ownership: {acct_pct:.1f}%")

    high_income_pct = (cluster_data['LevIncome'] == 5).sum() / len(cluster_data) * 100
    print(f"  Earning over £150k: {high_income_pct:.1f}%")

fig, ax = plt.subplots(figsize=(11, 6))

x = np.arange(len(seg_vars))
width = 0.25
colors = ['steelblue', 'coral', 'mediumseagreen']

for i, (cluster_id, name) in enumerate(segment_names.items()):
    means = df[df['Cluster'] == cluster_id][seg_vars].mean()
    ax.bar(x + i * width, means, width, label=name, color=colors[i], alpha=0.85)

ax.set_title('Cluster Centroids - Mean Scores by Segment', fontsize=13)
ax.set_xlabel('Segmentation Variable')
ax.set_ylabel('Mean Score (1-7 Likert Scale)')
ax.set_xticks(x + width)
ax.set_xticklabels(seg_vars, rotation=15)
ax.set_ylim(0, 7)
ax.legend(loc='upper right', fontsize=9)
ax.grid(True, alpha=0.3, axis='y')
ax.axhline(y=4, color='gray', linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig('centroid_bar_chart.png', dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(9, 6))
colors_map = {0: 'steelblue', 1: 'coral', 2: 'mediumseagreen'}

for cluster_id, name in segment_names.items():
    cluster_data = df[df['Cluster'] == cluster_id]
    ax.scatter(cluster_data['CusChoice'], cluster_data['ConstUp'],
               alpha=0.4, s=25, color=colors_map[cluster_id], label=name)

ax.set_title('Cluster Visualisation: CusChoice vs ConstUp', fontsize=13)
ax.set_xlabel('CusChoice (Platform Preference)')
ax.set_ylabel('ConstUp (Constant Updates Preference)')
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('cluster_scatter_plot.png', dpi=150, bbox_inches='tight')
plt.close()

with pd.ExcelWriter('360buy_cluster_results.xlsx', engine='openpyxl') as writer:
    df.to_excel(writer, sheet_name='Full Data with Clusters', index=False)
    centroids.to_excel(writer, sheet_name='Cluster Centroids')

    summary_rows = []
    for cluster_id, name in segment_names.items():
        cluster_data = df[df['Cluster'] == cluster_id]
        row = {'Segment': name, 'n': len(cluster_data),
               'Percentage': f"{len(cluster_data)/len(df)*100:.1f}%"}
        for var in seg_vars:
            row[f'{var}_mean'] = round(cluster_data[var].mean(), 2)
            row[f'{var}_median'] = cluster_data[var].median()
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_excel(writer, sheet_name='Segment Summary', index=False)

print("\nAnalysis complete. All files saved.")
