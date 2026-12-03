"""
Palmer Penguins - Data Cleaning, EDA, K-Means Clustering and Line Fitting
Run:  python analysis.py      (needs penguins.csv in the same folder)
Outputs: figs/*.png , cleaned_penguins.csv , results.json
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sns.set_theme(style="whitegrid")
R = {}                       # results collected for the report
NUM = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]

# ------------------------------------------------------------------ 1. LOAD
raw = pd.read_csv("penguins.csv")
R["raw_shape"] = list(raw.shape)
R["raw_dtypes"] = raw.dtypes.astype(str).to_dict()
R["raw_missing"] = raw.isna().sum().to_dict()
R["raw_duplicates"] = int(raw.duplicated().sum())
R["raw_describe"] = raw[NUM].describe().round(2).to_dict()

# ------------------------------------------------------------------ 2. CLEANING
df = raw.copy()
# (a) duplicates
df = df.drop_duplicates()
# (b) incorrect / invalid values: text columns -> consistent case, valid categories
for c in ["species", "island", "sex"]:
    df[c] = df[c].astype("string").str.strip()
df["sex"] = df["sex"].str.upper()
R["sex_values_before"] = raw["sex"].value_counts(dropna=False).astype(int).to_dict()
df.loc[~df["sex"].isin(["MALE", "FEMALE"]), "sex"] = np.nan
# (c) numeric range check (biologically impossible values)
invalid = ((df[NUM] <= 0).any(axis=1)).sum()
R["invalid_numeric_rows"] = int(invalid)
df.loc[(df[NUM] <= 0).any(axis=1), NUM] = np.nan
# (d) missing values
rows_all_num_missing = df[NUM].isna().all(axis=1)
R["rows_all_numeric_missing"] = int(rows_all_num_missing.sum())
df = df[~rows_all_num_missing].copy()                     # nothing to impute from
for c in NUM:                                              # any remaining numeric NaN -> median
    df[c] = df[c].fillna(df[c].median())
R["sex_missing_filled"] = int(df["sex"].isna().sum())
df["sex"] = df["sex"].fillna("UNKNOWN")                    # keep rows, label unknown
# (e) data types
df["species"] = df["species"].astype("category")
df["island"] = df["island"].astype("category")
df["sex"] = df["sex"].astype("category")
# (f) outliers (IQR rule) - checked, reported, NOT removed (they are real measurements)
out = {}
for c in NUM:
    q1, q3 = df[c].quantile([.25, .75]); i = q3 - q1
    out[c] = int(((df[c] < q1 - 1.5*i) | (df[c] > q3 + 1.5*i)).sum())
R["outliers_iqr"] = out
df = df.reset_index(drop=True)
df.to_csv("cleaned_penguins.csv", index=False)
R["clean_shape"] = list(df.shape)
R["clean_missing"] = df.isna().sum().to_dict()
R["clean_duplicates"] = int(df.duplicated().sum())
R["clean_dtypes"] = df.dtypes.astype(str).to_dict()

# ------------------------------------------------------------------ 3. PREPARATION
X = df[NUM].copy()
scaler = StandardScaler()
Xs = scaler.fit_transform(X)
R["scaled_mean"] = np.round(Xs.mean(axis=0), 3).tolist()
R["scaled_std"] = np.round(Xs.std(axis=0), 3).tolist()

# ------------------------------------------------------------------ 4. EDA
desc = X.describe().T
desc["median"] = X.median()
desc["mode"] = X.mode().iloc[0]
desc = desc[["count","mean","median","mode","min","max","std"]].round(2)
R["eda_table"] = desc.reset_index().rename(columns={"index":"variable"}).to_dict("records")
corr = X.corr().round(3)
R["corr"] = corr.to_dict()
R["species_counts"] = df["species"].value_counts().astype(int).to_dict()
R["island_counts"] = df["island"].value_counts().astype(int).to_dict()
R["sex_counts"] = df["sex"].value_counts().astype(int).to_dict()
R["mass_by_species"] = df.groupby("species", observed=True)["body_mass_g"].agg(["mean","median","std"]).round(1).to_dict("index")
R["mass_by_sex"] = df[df.sex!="UNKNOWN"].groupby("sex", observed=True)["body_mass_g"].mean().round(1).to_dict()

# ---- Graph 1: histogram + bar chart
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
sns.histplot(data=df, x="body_mass_g", hue="species", multiple="stack", bins=20, ax=ax[0])
ax[0].set(title="Distribution of Body Mass by Species", xlabel="Body mass (g)", ylabel="Count")
sns.countplot(data=df, x="species", hue="island", ax=ax[1])
ax[1].set(title="Penguin Count by Species and Island", xlabel="Species", ylabel="Count")
plt.tight_layout(); plt.savefig("figs/fig1_distribution.png", dpi=200); plt.close()

# ---- Graph 3a: correlation heat map
plt.figure(figsize=(6, 4.8))
sns.heatmap(corr, annot=True, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f",
            xticklabels=["Bill len","Bill depth","Flipper len","Body mass"],
            yticklabels=["Bill len","Bill depth","Flipper len","Body mass"])
plt.title("Correlation Heat Map"); plt.tight_layout()
plt.savefig("figs/fig3_heatmap.png", dpi=200); plt.close()

# ---- Extra: box plot
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
sns.boxplot(data=df, x="species", y="body_mass_g", ax=ax[0])
ax[0].set(title="Body Mass by Species", xlabel="Species", ylabel="Body mass (g)")
sns.boxplot(data=df, x="species", y="flipper_length_mm", ax=ax[1])
ax[1].set(title="Flipper Length by Species", xlabel="Species", ylabel="Flipper length (mm)")
plt.tight_layout(); plt.savefig("figs/fig3b_boxplot.png", dpi=200); plt.close()

# ------------------------------------------------------------------ 5. K-MEANS
ks = list(range(2, 9)); inertia, sil = [], []
for k in ks:
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42).fit(Xs)
    inertia.append(float(km.inertia_)); sil.append(float(silhouette_score(Xs, km.labels_)))
R["k_range"] = ks; R["inertia"] = [round(v,1) for v in inertia]; R["silhouette"] = [round(v,3) for v in sil]

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(ks, inertia, "o-"); ax[0].axvline(3, ls="--", c="red")
ax[0].set(title="Elbow Plot (Inertia / WCSS)", xlabel="Number of clusters (k)", ylabel="Inertia")
ax[1].plot(ks, sil, "s-", c="green"); ax[1].axvline(3, ls="--", c="red")
ax[1].set(title="Average Silhouette Score", xlabel="Number of clusters (k)", ylabel="Silhouette")
plt.tight_layout(); plt.savefig("figs/fig4_elbow_silhouette.png", dpi=200); plt.close()

K = 3
km = KMeans(n_clusters=K, init="k-means++", n_init=10, random_state=42).fit(Xs)
df["cluster_raw"] = km.labels_
# rename clusters by mean body mass: Small / Medium / Large
order = df.groupby("cluster_raw")["body_mass_g"].mean().sort_values().index.tolist()
names = {order[0]: "Cluster 1 - Small", order[1]: "Cluster 2 - Medium", order[2]: "Cluster 3 - Large"}
df["cluster"] = df["cluster_raw"].map(names)
R["k"] = K
R["final_inertia"] = round(float(km.inertia_), 1)
R["final_silhouette"] = round(float(silhouette_score(Xs, km.labels_)), 3)
R["n_iter"] = int(km.n_iter_)
R["cluster_sizes"] = df["cluster"].value_counts().sort_index().astype(int).to_dict()
prof = df.groupby("cluster", observed=True)[NUM].mean().round(1)
R["cluster_profile"] = prof.to_dict("index")
R["cluster_vs_species"] = pd.crosstab(df["cluster"], df["species"]).to_dict("index")
R["ARI_vs_species"] = round(float(adjusted_rand_score(df["species"], df["cluster"])), 3)
# purity
ct = pd.crosstab(df["cluster"], df["species"])
R["purity"] = round(float(ct.max(axis=1).sum() / ct.values.sum()), 3)
# centroids in original units
cent = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=NUM)
cent.index = [names[i] for i in range(K)]
R["centroids"] = cent.sort_index().round(1).to_dict("index")

pca = PCA(n_components=2).fit(Xs); P = pca.transform(Xs)
R["pca_var"] = np.round(pca.explained_variance_ratio_, 3).tolist()
plt.figure(figsize=(7.2, 5.2))
sns.scatterplot(x=P[:,0], y=P[:,1], hue=df["cluster"].astype(str), hue_order=sorted(df["cluster"].unique()),
                palette="Set1", s=45, edgecolor="k")
cp = pca.transform(km.cluster_centers_)
plt.scatter(cp[:,0], cp[:,1], c="black", marker="X", s=220, label="Centroids")
plt.title("K-Means Clusters (k=3) in PCA space")
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
plt.legend(); plt.tight_layout(); plt.savefig("figs/fig5_clusters.png", dpi=200); plt.close()

# ------------------------------------------------------------------ 6. LINE FITTING
x = df["flipper_length_mm"].values; y = df["body_mass_g"].values
lr = stats.linregress(x, y)
R["reg"] = {"slope": round(lr.slope,3), "intercept": round(lr.intercept,2), "r": round(lr.rvalue,4),
            "r2": round(lr.rvalue**2,4), "p": float(lr.pvalue), "se_slope": round(lr.stderr,3), "n": int(len(x))}
Xtr, Xte, ytr, yte = train_test_split(x.reshape(-1,1), y, test_size=0.2, random_state=42)
m = LinearRegression().fit(Xtr, ytr); pred = m.predict(Xte)
R["reg_test"] = {"r2": round(r2_score(yte,pred),4), "rmse": round(float(np.sqrt(mean_squared_error(yte,pred))),1),
                 "mae": round(float(mean_absolute_error(yte,pred)),1), "n_train": len(Xtr), "n_test": len(Xte),
                 "slope": round(float(m.coef_[0]),3), "intercept": round(float(m.intercept_),2)}
R["pred_example"] = {str(v): round(lr.intercept + lr.slope*v) for v in (180, 200, 220)}

plt.figure(figsize=(7.2, 5.2))
sns.scatterplot(data=df, x="flipper_length_mm", y="body_mass_g", hue="species", s=40, alpha=.8)
xx = np.linspace(x.min(), x.max(), 100)
plt.plot(xx, lr.intercept + lr.slope*xx, "k-", lw=2.4,
         label=f"y = {lr.slope:.1f}x {lr.intercept:+.0f}  (R² = {lr.rvalue**2:.2f})")
plt.title("Line Fitting: Flipper Length vs Body Mass")
plt.xlabel("Flipper length (mm)  [X, independent]"); plt.ylabel("Body mass (g)  [Y, dependent]")
plt.legend(); plt.tight_layout(); plt.savefig("figs/fig2_regression.png", dpi=200); plt.close()

res = y - (lr.intercept + lr.slope*x)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].scatter(lr.intercept + lr.slope*x, res, alpha=.6); ax[0].axhline(0, c="r")
ax[0].set(title="Residuals vs Fitted", xlabel="Fitted body mass (g)", ylabel="Residual (g)")
sns.histplot(res, kde=True, ax=ax[1]); ax[1].set(title="Residual Distribution", xlabel="Residual (g)")
plt.tight_layout(); plt.savefig("figs/fig6_residuals.png", dpi=200); plt.close()
R["resid_std"] = round(float(res.std()),1)

json.dump(R, open("results.json","w"), indent=2, default=str)
print(json.dumps(R, indent=1, default=str))
