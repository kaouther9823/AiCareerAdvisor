import pandas as pd, json
import numpy as np

df   = pd.read_csv("data/dataset_career_v3.csv")
meta = json.load(open("data/dataset_meta_v3.json"))
SC   = meta["feature_cols_skills"]

# Profil Kaouther simulé
kaouther = {
    "python":3,"git":2,"cicd":2,"docker":2,"sql":3,
    "airflow":1,"bdd":2,"data_viz":2,"dl":2,"es":1,
    "feature_eng":1,"huggingface":1,"ml":3,"mlflow":1,
    "nlp":2,"optim":1,"pytorch":2,"sklearn":2,
    "spark":2,"stats":2,"tableau":2
}

# Construire le vecteur
vec = np.zeros(len(SC))
for i, col in enumerate(SC):
    sid = col.replace("skill_", "")
    vec[i] = kaouther.get(sid, 0) / 3.0

# Chercher les 5 exemples les plus proches dans le dataset
X_sk = df[SC].values.astype(float) / 3.0
from numpy.linalg import norm
sims = X_sk @ vec / (norm(X_sk, axis=1) * norm(vec) + 1e-8)
top5 = np.argsort(sims)[::-1][:5]

print("5 exemples les plus proches de Kaouther dans le dataset :")
for i in top5:
    print(f"  sim={sims[i]:.3f}  profil={df['profil_label'].iloc[i]}")