"""
generate_model_artifacts.py  v2
Entraine CareerMLP et sauvegarde les artefacts.
200k exemples | 65 skills | 13 profils | T=1.5

Corrections v2 :
  - Architecture plus grande : 512+256 / fusion 384->256->128
  - Soft labels T_soft 0.12 -> 0.20  (moins concentres)
  - Mixup prob 0.35 -> 0.50
  - Dropout 0.35 -> 0.40
  - Patience 12 -> 20
  - TEMPERATURE inférence : 1.5 (inchangé)

Usage : python generate_model_artifacts.py
"""

import json, math, warnings
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, top_k_accuracy_score
from pathlib import Path
import pandas as pd, joblib
warnings.filterwarnings("ignore")
import onnx

SEED        = 42
TEMPERATURE = 1.5       # inference (inchange)
T_SOFT      = 0.20      # ← soft labels (était 0.12)
DROPOUT     = 0.40      # ← (était 0.35)
MIXUP_PROB  = 0.50      # ← (était 0.35)
PATIENCE    = 20        # ← (était 12)
N_EPOCHS    = 80        # ← (était 60)
BATCH_SIZE  = 1024      # ← augmenté pour 200k (était 512)
LR          = 3e-4      # ← légèrement réduit pour architecture plus grande

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
#  Architecture v2 — plus grande pour exploiter 200k exemples
# =============================================================================
class CareerMLP(nn.Module):
    """
    MLP  — Architecture double branche LARGE.

    skills (65) -> FC(512)+BN+LReLU+Drop -> FC(256)+BN+LReLU+Drop ->|
                                                                       concat(384)
    ctx    (6)  -> FC(128)+BN+LReLU --------------------------------->|
                                                                       |
    concat(384) -> block(256) -> Linear(128) -> LayerNorm -> LReLU+Drop -> FC(13)

    Changements vs v1 :
      - skills_branch : 256+128 -> 512+256
      - ctx_branch    : 32      -> 128
      - fusion input  : 160     -> 384  (256+128)
      - fusion hidden : 128     -> 256
      - classifier    : 64      -> 128
    """

    def __init__(self, n_skills=65, n_ctx=6, n_classes=13, dropout=DROPOUT):
        super().__init__()

        def block(i, o, do=dropout):
            return nn.Sequential(
                nn.Linear(i, o),
                nn.BatchNorm1d(o),
                nn.LeakyReLU(0.1),
                nn.Dropout(do),
            )

        # Branche competences : 65 -> 512 -> 256
        self.skills_branch = nn.Sequential(
            block(n_skills, 512),
            block(512, 256),
        )

        # Branche contexte : 6 -> 128 (plus grande aussi)
        self.ctx_branch = nn.Sequential(
            nn.Linear(n_ctx, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.1),
        )

        # Fusion : concat(256+128=384) -> 256 -> 128
        self.fusion = nn.Sequential(
            block(384, 256),          # index 0
            nn.Linear(256, 128),      # index 1
            nn.LayerNorm(128),        # index 2
            nn.LeakyReLU(0.1),        # index 3
            nn.Dropout(dropout),      # index 4
        )

        # Classifieur : 128 -> n_classes
        self.classifier = nn.Linear(128, n_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
                nn.init.zeros_(m.bias)

    def forward(self, skills, ctx):
        h = torch.cat([self.skills_branch(skills), self.ctx_branch(ctx)], dim=1)
        return self.classifier(self.fusion(h))

    def predict_proba(self, skills, ctx, temperature=TEMPERATURE):
        with torch.no_grad():
            return F.softmax(self.forward(skills, ctx) / temperature, dim=-1)

    @property
    def n_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============================================================================
#  Chargement données
# =============================================================================
def load_data(data_dir="data"):
    d    = Path(data_dir)
    df   = pd.read_csv(d / "dataset_career.csv")
    meta = json.load(open(d / "dataset_meta.json", encoding="utf-8"))
    db   = json.load(open(d / "competences_db.json",  encoding="utf-8"))
    SC   = meta["feature_cols_skills"]
    EC   = meta["extra_features"]
    CTX  = np.array(meta["ctx_scales"], dtype=np.float32)
    X_sk = df[SC].values.astype(np.float32) / 3.0
    X_cx = df[EC].values.astype(np.float32) / CTX
    le   = LabelEncoder()
    y    = le.fit_transform(df["profil_label"].values)
    return X_sk, X_cx, y, le, SC, EC, CTX, meta, db


# =============================================================================
#  Soft labels cosinus  (T_soft=0.20)
# =============================================================================
def compute_soft_labels(X_sk, SC, db, le, temperature=T_SOFT):
    """
    T_soft=0.20 au lieu de 0.12 -> distribution moins concentree
    -> KL loss non triviale -> le modele doit vraiment apprendre
    """
    all_ids   = [c["id"] for c in db["competences"]]
    profils   = db["profils"]
    label_ord = list(le.classes_)

    def cos(u_dict, poids):
        dot = nu = np_ = 0.0
        for cid in all_ids:
            a = u_dict.get(cid, 0); b = poids.get(cid, 0)
            dot += a*b; nu += a*a; np_ += b*b
        return dot / (math.sqrt(nu)*math.sqrt(np_)) if nu and np_ else 0.0

    soft = np.zeros((len(X_sk), len(label_ord)), dtype=np.float32)
    for i in range(len(X_sk)):
        u = {col.replace("skill_",""): round(X_sk[i,j]*3)
             for j, col in enumerate(SC)}
        c_ord = np.array([
            cos(u, next(p["poids"] for p in profils if p["id"]==pid))
            for pid in label_ord
        ], dtype=np.float32)
        c_t  = c_ord / temperature
        c_t -= c_t.max()
        exp_c = np.exp(c_t)
        soft[i] = exp_c / exp_c.sum()
    return soft


# =============================================================================
#  Datasets
# =============================================================================
class CareerDataset(Dataset):
    def __init__(self, X_sk, X_cx, soft_labels, mixup_alpha=0.3, mixup_prob=MIXUP_PROB):
        self.sk    = torch.from_numpy(X_sk)
        self.cx    = torch.from_numpy(X_cx)
        self.soft  = torch.from_numpy(soft_labels)
        self.alpha = mixup_alpha
        self.p     = mixup_prob

    def __len__(self): return len(self.sk)

    def __getitem__(self, i):
        s1, c1, y1 = self.sk[i], self.cx[i], self.soft[i]
        if self.p > 0 and torch.rand(1).item() < self.p:
            j   = int(torch.randint(len(self.sk), (1,)).item())
            lam = float(np.random.beta(self.alpha, self.alpha))
            return lam*s1+(1-lam)*self.sk[j], lam*c1+(1-lam)*self.cx[j], lam*y1+(1-lam)*self.soft[j]
        return s1, c1, y1


class CareerDatasetTest(Dataset):
    def __init__(self, X_sk, X_cx, y_hard):
        self.sk = torch.from_numpy(X_sk)
        self.cx = torch.from_numpy(X_cx)
        self.y  = torch.from_numpy(y_hard).long()
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.sk[i], self.cx[i], self.y[i]


# =============================================================================
#  Entraînement
# =============================================================================
def train(n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
          data_dir="data", models_dir="models"):

    print(f"\n{'='*60}")
    print(f"  generate_model_artifacts.py  v2")
    print(f"{'='*60}")
    print(f"\n  Device      : {DEVICE}")
    print(f"  Architecture: 512+256 | ctx128 | fusion384->256->128")
    print(f"  T_inférence : {TEMPERATURE}  |  T_soft : {T_SOFT}")
    print(f"  Dropout     : {DROPOUT}  |  Mixup  : {MIXUP_PROB}")
    print(f"  Epochs      : {n_epochs}  |  Patience : {PATIENCE}")
    print(f"  Batch       : {batch_size}  |  LR     : {lr}\n")

    X_sk, X_cx, y, le, SC, EC, CTX, meta, db = load_data(data_dir)
    N_CLS = len(le.classes_)
    print(f"Données : {len(X_sk):,} exemples  {len(SC)} skills  {len(EC)} ctx  {N_CLS} classes")

    idx  = np.arange(len(y))
    itr, itmp = train_test_split(idx, test_size=0.25, stratify=y, random_state=SEED)
    ival, ite = train_test_split(itmp, test_size=0.50, stratify=y[itmp], random_state=SEED)
    print(f"Split  : Train={len(itr):,}  Val={len(ival):,}  Test={len(ite):,}")

    print(f"\nSoft labels (T_soft={T_SOFT}) ...")
    soft_all = compute_soft_labels(X_sk, SC, db, le, temperature=T_SOFT)
    print(f"OK — shape {soft_all.shape}  entropie_moy={(-soft_all*np.log(soft_all+1e-9)).sum(1).mean():.3f}")

    tr_ds = CareerDataset(X_sk[itr], X_cx[itr], soft_all[itr], mixup_prob=MIXUP_PROB)
    va_ds = CareerDatasetTest(X_sk[ival], X_cx[ival], y[ival])
    te_ds = CareerDatasetTest(X_sk[ite],  X_cx[ite],  y[ite])
    tr_l  = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,  drop_last=True,  num_workers=0)
    va_l  = DataLoader(va_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    te_l  = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = CareerMLP(len(SC), len(EC), N_CLS, dropout=DROPOUT).to(DEVICE)  # DROPOUT=0.40
    print(f"\nModèle  : {model.n_parameters:,} paramètres")

    opt = AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = CosineAnnealingLR(opt, T_max=n_epochs, eta_min=1e-5)

    def kl_loss(logits, soft_target, label_smoothing=0.10):
        smooth = label_smoothing / N_CLS
        soft_s = soft_target * (1-label_smoothing) + smooth
        return -(soft_s * F.log_softmax(logits, dim=1)).sum(dim=1).mean()

    best_val_acc, best_state, patience_ctr = 0.0, None, 0

    print(f"\n{'Ep':>4}  {'KL Train':>10}  {'Val Acc1':>10}  {'Val Acc3':>16}")
    print("─" * 50)

    for ep in range(1, n_epochs+1):
        # Train
        model.train()
        total_loss = 0
        for sb, cb, yb in tr_l:
            sb, cb, yb = sb.to(DEVICE), cb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = kl_loss(model(sb, cb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total_loss += loss.item()
        sch.step()

        # Validation Acc1
        model.eval()
        ap, al = [], []
        with torch.no_grad():
            for sb, cb, yb in va_l:
                ap.extend(model(sb.to(DEVICE), cb.to(DEVICE)).argmax(1).cpu().numpy())
                al.extend(yb.numpy())
        val_acc = accuracy_score(al, ap)

        mark = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.clone() for k, v in model.state_dict().items()}
            patience_ctr = 0
            mark = " ★"
        else:
            patience_ctr += 1

        # Acc3 toutes les 10 epochs
        if ep % 10 == 0 or ep == 1:
            apr = []
            with torch.no_grad():
                for sb, cb, _ in va_l:
                    apr.extend(F.softmax(model(sb.to(DEVICE), cb.to(DEVICE)) / TEMPERATURE,
                                         dim=1).cpu().numpy())
            acc3 = top_k_accuracy_score(al, np.array(apr), k=3)
            print(f"{ep:>4}  {total_loss/len(tr_l):>10.4f}  {val_acc*100:>9.2f}%  {acc3*100:>14.2f}%{mark}")

        if patience_ctr >= PATIENCE:
            print(f"\nEarly stopping epoch {ep}  (best val={best_val_acc*100:.2f}%)")
            break

    # Evaluation finale
    model.load_state_dict(best_state)
    model.eval()
    ap, al, apr = [], [], []
    with torch.no_grad():
        for sb, cb, yb in te_l:
            lg = model(sb.to(DEVICE), cb.to(DEVICE))
            pr = model.predict_proba(sb.to(DEVICE), cb.to(DEVICE), TEMPERATURE).cpu().numpy()
            ap.extend(lg.argmax(1).cpu().numpy())
            al.extend(yb.numpy())
            apr.extend(pr)

    print(f"\n{'='*55}")
    print(f"  RÉSULTATS FINAUX")
    print(f"{'='*55}")
    print(f"  Top-1 : {accuracy_score(al,ap)*100:.2f}%")
    print(f"  Top-3 : {top_k_accuracy_score(al,np.array(apr),k=3)*100:.2f}%  (T={TEMPERATURE})")

    # Sauvegarde
    Path(models_dir).mkdir(exist_ok=True)

    torch.save(model.state_dict(), f"{models_dir}/mlp_weights.pt")
    print(f"\nOK Poids        : {models_dir}/mlp_weights.pt")

    config = {
        "version":      "v4",
        "n_skills":     len(SC),
        "n_ctx":        len(EC),
        "n_classes":    N_CLS,
        "dropout":      DROPOUT,
        "temperature":  TEMPERATURE,
        "ctx_scales":   meta["ctx_scales"],
        "skill_cols":   SC,
        "extra_cols":   EC,
        "objectifs":    meta["objectifs"],
        "niveaux":      meta["niveaux"],
        "objectif_enc": meta["objectif_enc"],
        "niveau_enc":   meta["niveau_enc"],
        # Architecture v2
        "arch": {
            "skills_branch": "512+256",
            "ctx_branch":    "128",
            "fusion":        "384->256->128",
            "classifier":    "128->n_classes",
        },
    }
    json.dump(config, open(f"{models_dir}/mlp_config.json","w",encoding="utf-8"),
              indent=2, ensure_ascii=False)
    print(f"OK Config       : {models_dir}/mlp_config.json  (T={TEMPERATURE})")

    joblib.dump(le, f"{models_dir}/mlp_label_encoder.pkl")
    print(f"OK LabelEncoder : {models_dir}/mlp_label_encoder.pkl")

    _export_onnx(model, config, f"{models_dir}/mlp.onnx")

    print(f"\n{'='*55}")
    print(f"  Artefacts prets dans {models_dir}/")
    print(f"  Relancez : python mlp_model.py")
    print(f"  Validez  : python test_artifacts.py")
    print(f"{'='*55}\n")

    return model, le, config


# =============================================================================
#  Export ONNX
# =============================================================================
def _export_onnx(model, config, output_path, opset=17):
    model.eval()
    dummy_sk = torch.zeros(1, config["n_skills"])
    dummy_cx = torch.zeros(1, config["n_ctx"])
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model, (dummy_sk, dummy_cx), output_path,
            input_names  = ["skills","ctx"],
            output_names = ["logits"],
            dynamic_axes = {"skills":{0:"batch"},"ctx":{0:"batch"},"logits":{0:"batch"}},
            opset_version=opset, do_constant_folding=True, dynamo=False,
        )
    size_kb = Path(output_path).stat().st_size / 1024
    print(f"OK ONNX         : {output_path}  ({size_kb:.0f} KB)")
    print(f"   JS : softmax(logits / {config['temperature']}) puis applyPostFilter()")


# =============================================================================
#  Point d'entrée
# =============================================================================
if __name__ == "__main__":
    model, le, config = train()

    # Verification
    print("Verification chargement...")
    d   = Path("models")
    cfg = json.load(open(d/"mlp_config.json", encoding="utf-8"))
    net = CareerMLP(cfg["n_skills"], cfg["n_ctx"], cfg["n_classes"], cfg["dropout"])
    net.load_state_dict(torch.load(d/"mlp_weights.pt", map_location="cpu"))
    net.eval()

    sk  = torch.zeros(1, cfg["n_skills"])
    cx  = torch.zeros(1, cfg["n_ctx"])
    out = net(sk, cx)
    prob = net.predict_proba(sk, cx)
    print(f"OK load_state_dict  |  logits {list(out.shape)}  |  sum_proba={prob.sum().item():.4f}")
    print(f"\nArchitecture v2 : {net.n_parameters:,} parametres")
    print("Pret.")