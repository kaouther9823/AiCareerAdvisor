"""
=============================================================================
 generate_dataset.py
 Genere dataset_career.csv + dataset_meta.json
 depuis data/competences_db.json (v3.0 -- 13 profils, 65 competences)

 Usage :
   python generate_dataset.py

 Sortie :
   data/dataset_career.csv    (22 000 lignes x 74 colonnes)
   data/dataset_meta.json
=============================================================================
"""

import json, random
import numpy as np
import pandas as pd
from pathlib import Path

SEED          = 42
N_PER_PROFILE = 10_769
N_MIXED       = 7_500
NOISE_PROB    = 0.35 #0.15
DATA_DIR      = Path("data")

random.seed(SEED)
np.random.seed(SEED)

DATA_DIR.mkdir(exist_ok=True)
db            = json.load(open(DATA_DIR / "competences_db.json", encoding="utf-8"))
profils       = db["profils"]
ALL_SKILL_IDS = [c["id"] for c in db["competences"]]
SKILL_COLS    = [f"skill_{s}" for s in ALL_SKILL_IDS]
N_SKILLS      = len(ALL_SKILL_IDS)

OBJECTIFS    = ["Identifier mon orientation professionnelle","Valider un choix de specialisation",
                "Preparer un entretien ou une candidature","Construire mon plan de formation"]
NIVEAUX      = ["Etudiant en cours","Jeune diplome (< 1 an)","Junior (1-2 ans)","Junior (2-3 ans)"]
OBJECTIF_ENC = {o:i for i,o in enumerate(OBJECTIFS)}
NIVEAU_ENC   = {n:i for i,n in enumerate(NIVEAUX)}

MIXED_PAIRS  = [
    ("fullstack_dev","backend_dev"),("fullstack_dev","frontend_dev"),
    ("frontend_dev","mobile_dev"),("data_engineer","devops_engineer"),
    ("data_analyst","product_owner"),("data_scientist","nlp_ai_engineer"),
    ("frontend_dev","ux_ui_designer"),("qa_engineer","product_owner"),
]

def gen_example(poids, jitter=0.3):
    vec = {}
    for sid in ALL_SKILL_IDS:
        p = poids.get(sid, 0)
        if   p == 3: vec[sid] = random.choice([1,2]) if random.random()<jitter else random.choice([2,3,3])
        elif p == 2: vec[sid] = random.choice([0,1]) if random.random()<jitter else random.choice([1,2,2])
        elif p == 1: vec[sid] = random.choice([0,0,1,1,2])
        else:        vec[sid] = 1 if random.random()<NOISE_PROB else 0
    return vec

def compute_ctx(vec, obj, niv):
    nb = sum(1 for v in vec.values() if v > 0)
    return {"niveau_enc":NIVEAU_ENC[niv],"objectif_enc":OBJECTIF_ENC[obj],
            "nb_competences":nb,"gap_critique":max(0,8-nb//3),
            "gap_total":max(0,12-nb//2),"gap_partial":max(0,nb//4)}

profil_map = {p["id"]:p for p in profils}
rows = []

print(f"Skills={N_SKILLS} | Profils={len(profils)}")

for p in profils:
    for _ in range(N_PER_PROFILE):
        #sv  = gen_example(p["poids"], random.uniform(0.15,0.45))
        sv = gen_example(p["poids"], random.uniform(0.20, 0.65))
        obj = random.choice(OBJECTIFS); niv = random.choice(NIVEAUX)
        row = {"profil_label": p["id"]}
        for sid in ALL_SKILL_IDS: row[f"skill_{sid}"] = sv[sid]
        row.update(compute_ctx(sv,obj,niv)); row["objectif"]=obj; row["niveau"]=niv
        rows.append(row)
    print(f"  OK {p['id']}")

for pid1,pid2 in MIXED_PAIRS:
    p1=profil_map[pid1]["poids"]; p2=profil_map[pid2]["poids"]
    for _ in range(N_MIXED):
        alpha = float(np.random.beta(0.4,0.4))
        mp  = {s:round(alpha*p1.get(s,0)+(1-alpha)*p2.get(s,0)) for s in set(p1)|set(p2)}
        label = pid1 if alpha>=0.5 else pid2
        sv = {}
        for sid in ALL_SKILL_IDS:
            w=mp.get(sid,0)
            if   w==3: sv[sid]=random.choice([2,3])
            elif w==2: sv[sid]=random.choice([1,2])
            elif w==1: sv[sid]=random.choice([0,1])
            else:      sv[sid]=1 if random.random()<NOISE_PROB else 0
        obj=random.choice(OBJECTIFS); niv=random.choice(NIVEAUX)
        row={"profil_label":label}
        for sid in ALL_SKILL_IDS: row[f"skill_{sid}"]=sv[sid]
        row.update(compute_ctx(sv,obj,niv)); row["objectif"]=obj; row["niveau"]=niv
        rows.append(row)
    print(f"  OK mix {pid1} x {pid2}")

df = pd.DataFrame(rows).sample(frac=1,random_state=SEED).reset_index(drop=True)
assert df[SKILL_COLS].max().max()<=3 and df[SKILL_COLS].min().min()>=0
assert df["profil_label"].nunique()==len(profils)

csv_path = DATA_DIR/"dataset_career.csv"
df.to_csv(csv_path,index=False,encoding="utf-8")

dist = df["profil_label"].value_counts()
CTX_SCALES = [float(len(NIVEAUX)-1),float(len(OBJECTIFS)-1),float(N_SKILLS),15.,15.,15.]
meta = {
    "version":"v3","n_samples":len(df),"n_skills":N_SKILLS,"n_classes":len(profils),
    "feature_cols_skills":SKILL_COLS,
    "extra_features":["niveau_enc","objectif_enc","nb_competences","gap_critique","gap_total","gap_partial"],
    "ctx_scales":CTX_SCALES,"profil_labels":[p["id"] for p in profils],
    "objectifs":OBJECTIFS,"niveaux":NIVEAUX,"objectif_enc":OBJECTIF_ENC,"niveau_enc":NIVEAU_ENC,
    "distribution":{label:int(cnt) for label,cnt in dist.items()},
    "generation_params":{"seed":SEED,"n_per_profile":N_PER_PROFILE,"n_mixed":N_MIXED,
                         "noise_prob":NOISE_PROB,"mixed_pairs":MIXED_PAIRS}
}
json.dump(meta,open(DATA_DIR/"dataset_meta.json","w",encoding="utf-8"),indent=2,ensure_ascii=False)

print(f"\nOK  {len(df):,} lignes x {len(df.columns)} cols  |  {csv_path.stat().st_size/1024:.0f} KB")
print(f"ctx_scales[2] = {N_SKILLS}  (important pour la normalisation)")
print("Relancez : python generate_model_artifacts.py")
