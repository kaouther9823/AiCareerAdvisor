import torch, json, joblib, numpy as np
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F

# from generate_model_artifacts import CareerMLPv3

# from generate_model_artifacts import CareerMLPv3

# Charger
cfg = json.load(open("models/mlp_v3_config.json"))
le = joblib.load("models/mlp_v3_label_encoder.pkl")

# Reconstruire le modèle et charger les poids
# (colle ici ta classe CareerMLPv3)

class CareerMLPv3(nn.Module):
    """
    MLP v3 — Architecture double branche.

    fusion utilise :
      - block(160, 128)          → Linear + BN + LeakyReLU + Dropout
      - Linear(128, 64)          → pas de BN ici (évite la sur-confiance)
      - LayerNorm(64)
      - LeakyReLU(0.1)
      - Dropout(dropout)

    Clés state_dict attendues dans fusion :
      fusion.0.0.weight / .bias  (Linear 160→128)
      fusion.0.1.*               (BN 128)
      fusion.0.3.*               (Dropout — pas de poids, skippé)
      fusion.1.weight / .bias    (Linear 128→64)
      fusion.2.weight / .bias    (LayerNorm 64)
    """

    def __init__(self, n_skills=48, n_ctx=6, n_classes=17, dropout=0.35):
        super().__init__()

        def block(i, o, do=dropout):
            return nn.Sequential(
                nn.Linear(i, o),
                nn.BatchNorm1d(o),
                nn.LeakyReLU(0.1),
                nn.Dropout(do),
            )

        # Branche compétences : 48 → 256 → 128
        self.skills_branch = nn.Sequential(
            block(n_skills, 256),
            block(256, 128),
        )

        # Branche contexte : 6 → 32  (pas de Dropout)
        self.ctx_branch = nn.Sequential(
            nn.Linear(n_ctx, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
        )

        # Fusion : 160 → 128 → 64
        # ⚠️  Pas de second block() ici — LayerNorm à la place de BN
        self.fusion = nn.Sequential(
            block(160, 128),            # index 0 : Linear+BN+LReLU+Dropout
            nn.Linear(128, 64),         # index 1 : Linear seul
            nn.LayerNorm(64),           # index 2 : LayerNorm
            nn.LeakyReLU(0.1),          # index 3
            nn.Dropout(dropout),        # index 4
        )

        # Classifieur final : 64 → n_classes
        self.classifier = nn.Linear(64, n_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
                nn.init.zeros_(m.bias)

    def forward(self, skills, ctx):
        h = torch.cat([self.skills_branch(skills), self.ctx_branch(ctx)], dim=1)
        return self.classifier(self.fusion(h))

    def predict_proba(self, skills, ctx, temperature=3.0):
        with torch.no_grad():
            return F.softmax(self.forward(skills, ctx) / temperature, dim=-1)

    @property
    def n_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)



net = CareerMLPv3(cfg["n_skills"], cfg["n_ctx"], cfg["n_classes"], cfg["dropout"])
net.load_state_dict(torch.load("models/mlp_v3_weights.pt", map_location="cpu"))
net.eval()

# Vecteur Kaouther
SC = cfg["skill_cols"]
# kaouther = {
#     "python": 3, "git": 2, "cicd": 2, "docker": 2, "sql": 3,
#     "airflow": 1, "bdd": 2, "data_viz": 2, "dl": 2, "es": 1,
#     "feature_eng": 1, "huggingface": 1, "ml": 3, "mlflow": 1,
#     "nlp": 2, "optim": 1, "pytorch": 2, "sklearn": 2,
#     "spark": 2, "stats": 2, "tableau": 2
# }

kaouther = {
    "python": 3,
    "spark": 2,
    "sql": 3,
    "docker": 1,
    "git": 2,
    "cicd": 1,
    "bdd": 3,
    "ml": 3,
    "dl": 2,
    "nlp": 1,
    "data_viz": 2,
    "feature_eng": 1,
    "optim": 1,
    "etl": 2,
    "stats": 2,
    "airflow": 1,
    "mlflow": 1,
    "pytorch": 2,
    "sklearn": 2,
    "tableau": 2,
    "huggingface": 1
}
sk = np.zeros(len(SC), dtype=np.float32)
for i, col in enumerate(SC):
    sk[i] = kaouther.get(col.replace("skill_", ""), 0) / 3.0

cx = np.array([0, 0, 21, 1, 2, 5], dtype=np.float32)
cx /= np.array([3, 3, 48, 15, 15, 15], dtype=np.float32)

s = torch.FloatTensor(sk).unsqueeze(0)
c = torch.FloatTensor(cx).unsqueeze(0)

# ── TEST 1 : logits bruts (sans temperature) ──
with torch.no_grad():
    logits = net(s, c)[0]

print("Logits bruts (sans T) :")
ranked = torch.argsort(logits, descending=True)
for i in ranked[:5]:
    print(f"  {le.classes_[i]:<30}  logit={logits[i]:.3f}")

# ── TEST 2 : avec T=1 ──
import torch.nn.functional as F

print("\nSoftmax T=1 :")
p1 = F.softmax(logits, dim=0)
for i in torch.argsort(p1, descending=True)[:5]:
    print(f"  {le.classes_[i]:<30}  {p1[i] * 100:.1f}%")

# ── TEST 3 : avec T=3 (production) ──
print("\nSoftmax T=3 (production actuelle) :")
p3 = F.softmax(logits / 3.0, dim=0)
for i in torch.argsort(p3, descending=True)[:5]:
    print(f"  {le.classes_[i]:<30}  {p3[i] * 100:.1f}%")


print("\nSoftmax T=1.5 :")
p15 = F.softmax(logits/1.5, dim=0)
for i in torch.argsort(p15, descending=True)[:5]:
    print(f"  {le.classes_[i]:<30}  {p15[i]*100:.1f}%")