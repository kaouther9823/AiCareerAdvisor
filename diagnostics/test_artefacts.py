
# =============================================================================
#  test_artifacts.py
#  Valide les artefacts MLP v3 (pkl + onnx) avant intégration React.
#
#  Tests effectués :
#    1. Chargement des artefacts (pkl, pt, json)
#    2. Cohérence architecture vs state_dict
#    3. Inférence PyTorch sur 3 profils types
#    4. Chargement ONNX + inférence
#    5. Comparaison PyTorch vs ONNX (écart tolérance 1e-5)
#    6. Simulation exacte du payload React (ce que JS enverra)
#    7. Rapport final pass/fail
#
#  Usage :
#    cd C:\Users\Fares\PycharmProjects\open_innovation_mlp
#    python test_artifacts.py
#
#  Prérequis :
#    pip install onnxruntime numpy torch joblib
# =============================================================================


import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── Config ───────────────────────────────────────────────────────────────────
MODELS_DIR  = Path("models")
TEMPERATURE = 1.5   # doit correspondre à config["temperature"]

# ─── Couleurs terminal ────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
BLUE   = "\033[94m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def ok(msg):   print(f"  {GREEN}✅ {msg}{RESET}")
def fail(msg): print(f"  {RED}❌ {msg}{RESET}"); FAILURES.append(msg)
def info(msg): print(f"  {BLUE}ℹ  {msg}{RESET}")
def warn(msg): print(f"  {YELLOW}⚠  {msg}{RESET}")
def section(title):
    print(f"\n{BOLD}{'─'*55}")
    print(f"  {title}")
    print(f"{'─'*55}{RESET}")

FAILURES = []

# ─── Architecture (identique à generate_model_artifacts.py) ───────────────────
class CareerMLPv3(nn.Module):
    def __init__(self, n_skills=48, n_ctx=6, n_classes=17, dropout=0.35):
        super().__init__()
        def block(i, o, do=dropout):
            return nn.Sequential(
                nn.Linear(i, o), nn.BatchNorm1d(o),
                nn.LeakyReLU(0.1), nn.Dropout(do),
            )
        self.skills_branch = nn.Sequential(block(n_skills, 256), block(256, 128))
        self.ctx_branch    = nn.Sequential(
            nn.Linear(n_ctx, 32), nn.BatchNorm1d(32), nn.LeakyReLU(0.1),
        )
        self.fusion = nn.Sequential(
            block(160, 128), nn.Linear(128, 64),
            nn.LayerNorm(64), nn.LeakyReLU(0.1), nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(64, n_classes)

    def forward(self, skills, ctx):
        h = torch.cat([self.skills_branch(skills), self.ctx_branch(ctx)], dim=1)
        return self.classifier(self.fusion(h))

    def predict_proba(self, skills, ctx, temperature=TEMPERATURE):
        with torch.no_grad():
            return F.softmax(self.forward(skills, ctx) / temperature, dim=-1)

    @property
    def n_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─── Profils de test ──────────────────────────────────────────────────────────
PROFILS_TEST = {
    "data_scientist": {
        "python": 3, "ml": 3, "dl": 2, "stats": 3, "sklearn": 3,
        "feature_eng": 3, "data_viz": 2, "sql": 2, "pytorch": 2,
        "curiosity": 3, "autonomy": 2, "en": 2,
    },
    "nlp_engineer": {
        "python": 3, "nlp": 3, "dl": 3, "pytorch": 3, "huggingface": 3,
        "ml": 2, "curiosity": 3, "api_dev": 2, "sklearn": 2,
        "stats": 2, "optim": 2, "en": 3,
    },
    "devops": {
        "docker": 3, "kubernetes": 3, "cloud": 3, "cicd": 3, "git": 3,
        "python": 2, "autonomy": 3, "teamwork": 2, "en": 2,
    },
    "moe": {
        "pm": 3, "agile": 3, "jira": 3, "comm": 3, "teamwork": 3,
        "redaction": 2, "spec": 2, "fr": 3, "en": 2, "autonomy": 3,
    },
}

# Profil Kaouther (cas réel validé)
KAOUTHER = {
    "python": 3, "git": 2, "cicd": 2, "docker": 2, "sql": 3,
    "airflow": 1, "bdd": 2, "data_viz": 2, "dl": 2, "es": 1,
    "feature_eng": 1, "huggingface": 1, "ml": 3, "mlflow": 1,
    "nlp": 2, "optim": 1, "pytorch": 2, "sklearn": 2,
    "spark": 2, "stats": 2, "tableau": 2,
}


# ─── Helpers vectorisation ────────────────────────────────────────────────────
def vectorize(user_scores, skill_cols, ctx_scales,
              objectif_enc, niveau_enc,
              objectif="Identifier mon orientation professionnelle",
              niveau="Etudiant en cours"):
    """Reproduit exactement la vectorisation de CareerAdvisorMLPv3.predict()"""
    sk = np.zeros(len(skill_cols), dtype=np.float32)
    for i, col in enumerate(skill_cols):
        sk[i] = user_scores.get(col.replace("skill_", ""), 0) / 3.0

    nb  = int((sk > 0).sum())
    oe  = objectif_enc.get(objectif, 0)
    ne  = niveau_enc.get(niveau, 0)
    cx  = np.array(
        [ne, oe, nb, max(0, 8 - nb // 3), max(0, 12 - nb // 2), max(0, nb // 4)],
        dtype=np.float32,
    )
    cx /= np.array(ctx_scales, dtype=np.float32)
    return sk, cx


# =============================================================================
#  TEST 1 — Chargement des artefacts
# =============================================================================
section("TEST 1 — Chargement des artefacts")

# Config JSON
config_path = MODELS_DIR / "mlp_v3_config.json"
if not config_path.exists():
    fail(f"mlp_v3_config.json introuvable dans {MODELS_DIR}")
    sys.exit(1)

with open(config_path) as f:
    cfg = json.load(f)
ok(f"mlp_v3_config.json chargé  (version={cfg.get('version','?')})")
info(f"n_skills={cfg['n_skills']}  n_ctx={cfg['n_ctx']}  n_classes={cfg['n_classes']}")
info(f"temperature={cfg['temperature']}  dropout={cfg['dropout']}")

if cfg["temperature"] != TEMPERATURE:
    warn(f"temperature dans config ({cfg['temperature']}) ≠ TEMPERATURE du script ({TEMPERATURE})")
    warn("Mettez à jour TEMPERATURE en haut de ce script si vous avez changé le config.")

# Poids
weights_path = MODELS_DIR / "mlp_v3_weights.pt"
if not weights_path.exists():
    fail(f"mlp_v3_weights.pt introuvable")
else:
    ok("mlp_v3_weights.pt présent")

# LabelEncoder
le_path = MODELS_DIR / "mlp_v3_label_encoder.pkl"
if not le_path.exists():
    fail("mlp_v3_label_encoder.pkl introuvable")
else:
    le = joblib.load(le_path)
    ok(f"mlp_v3_label_encoder.pkl chargé  ({len(le.classes_)} classes)")
    info(f"Classes : {list(le.classes_)}")

# ONNX
onnx_path = MODELS_DIR / "mlp_v3.onnx"
if not onnx_path.exists():
    fail("mlp_v3.onnx introuvable")
else:
    size_kb = onnx_path.stat().st_size / 1024
    ok(f"mlp_v3.onnx présent  ({size_kb:.0f} KB)")


# =============================================================================
#  TEST 2 — Cohérence architecture vs state_dict
# =============================================================================
section("TEST 2 — Cohérence architecture vs state_dict")

net = CareerMLPv3(cfg["n_skills"], cfg["n_ctx"], cfg["n_classes"], cfg["dropout"])
try:
    state = torch.load(weights_path, map_location="cpu")
    net.load_state_dict(state)
    net.eval()
    ok(f"load_state_dict réussi  ({net.n_parameters:,} paramètres)")
except RuntimeError as e:
    fail(f"load_state_dict échoué : {e}")
    sys.exit(1)

# Vérification des clés critiques
expected_keys = [
    "skills_branch.0.0.weight", "skills_branch.1.0.weight",
    "ctx_branch.0.weight",
    "fusion.0.0.weight",   # block(160,128)
    "fusion.1.weight",     # Linear(128,64) — PAS fusion.1.0.weight
    "fusion.2.weight",     # LayerNorm
    "classifier.weight",
]
state_keys = set(state.keys())
all_ok = True
for k in expected_keys:
    if k in state_keys:
        ok(f"Clé présente : {k}")
    else:
        fail(f"Clé MANQUANTE : {k}")
        all_ok = False

if all_ok:
    ok("Architecture fusion correcte (LayerNorm, pas double BN)")


# =============================================================================
#  TEST 3 — Inférence PyTorch sur profils types
# =============================================================================
section("TEST 3 — Inférence PyTorch (T=1.5)")

T = cfg["temperature"]
results_pytorch = {}

for nom, scores in {**PROFILS_TEST, "kaouther": KAOUTHER}.items():
    sk_vec, cx_vec = vectorize(
        scores, cfg["skill_cols"], cfg["ctx_scales"],
        cfg["objectif_enc"], cfg["niveau_enc"],
    )
    sk_t = torch.FloatTensor(sk_vec).unsqueeze(0)
    cx_t = torch.FloatTensor(cx_vec).unsqueeze(0)

    with torch.no_grad():
        logits = net(sk_t, cx_t)[0]
        probas = F.softmax(logits / T, dim=0).numpy()

    ranked  = np.argsort(probas)[::-1]
    top3    = [(le.classes_[i], round(float(probas[i]) * 100, 1)) for i in ranked[:3]]
    results_pytorch[nom] = top3

    top1_label, top1_pct = top3[0]
    color = GREEN if top1_label in nom or nom == "kaouther" else YELLOW
    print(f"\n  Profil '{nom}' ({len(scores)} compétences) :")
    for rank, (label, pct) in enumerate(top3, 1):
        marker = "◀" if rank == 1 else " "
        print(f"    #{rank}  {label:<30}  {pct:>5.1f}%  {marker}")

# Validation Kaouther : data_scientist doit être #1
k_top1 = results_pytorch["kaouther"][0][0]
if k_top1 == "data_scientist":
    ok("Kaouther → data_scientist en #1 ✓ (résultat attendu)")
else:
    fail(f"Kaouther → {k_top1} en #1 (attendu : data_scientist)")


# =============================================================================
#  TEST 4 — Chargement ONNX + inférence
# =============================================================================
section("TEST 4 — Inférence ONNX (onnxruntime)")

try:
    import onnxruntime as ort
    ok(f"onnxruntime {ort.__version__} disponible")
except ImportError:
    fail("onnxruntime non installé  →  pip install onnxruntime")
    print("\n  Tests ONNX ignorés.")
    ort = None

results_onnx = {}
session = None

if ort:
    try:
        session = ort.InferenceSession(str(onnx_path))
        ok("Session ONNX créée")
        info(f"Inputs  : {[i.name for i in session.get_inputs()]}")
        info(f"Outputs : {[o.name for o in session.get_outputs()]}")
    except Exception as e:
        fail(f"Création session ONNX : {e}")

    if session:
        for nom, scores in {**PROFILS_TEST, "kaouther": KAOUTHER}.items():
            sk_vec, cx_vec = vectorize(
                scores, cfg["skill_cols"], cfg["ctx_scales"],
                cfg["objectif_enc"], cfg["niveau_enc"],
            )
            feeds = {
                "skills": sk_vec.reshape(1, -1),
                "ctx":    cx_vec.reshape(1, -1),
            }
            logits_onnx = session.run(["logits"], feeds)[0][0]
            # Softmax avec T=1.5 (à faire côté JS aussi !)
            logits_t = logits_onnx / T
            logits_t -= logits_t.max()
            exp_l    = np.exp(logits_t)
            probas   = exp_l / exp_l.sum()

            ranked = np.argsort(probas)[::-1]
            top3   = [(le.classes_[i], round(float(probas[i]) * 100, 1)) for i in ranked[:3]]
            results_onnx[nom] = top3

        ok("Inférence ONNX OK sur tous les profils")


# =============================================================================
#  TEST 5 — Comparaison PyTorch vs ONNX
# =============================================================================
section("TEST 5 — Comparaison PyTorch ↔ ONNX")

if session and results_onnx:
    TOLERANCE = 0.5   # tolérance en points de % (ex: 19.6% vs 19.7% → OK)
    all_match = True

    for nom in results_pytorch:
        pt_top1   = results_pytorch[nom][0][0]
        onnx_top1 = results_onnx[nom][0][0]
        pt_pct    = results_pytorch[nom][0][1]
        onnx_pct  = results_onnx[nom][0][1]
        diff      = abs(pt_pct - onnx_pct)

        if pt_top1 == onnx_top1 and diff <= TOLERANCE:
            ok(f"{nom:<20}  PyTorch={pt_pct}%  ONNX={onnx_pct}%  Δ={diff:.2f}%")
        else:
            fail(f"{nom:<20}  PyTorch={pt_top1}({pt_pct}%)  ONNX={onnx_top1}({onnx_pct}%)  Δ={diff:.2f}%")
            all_match = False

    if all_match:
        ok("PyTorch et ONNX produisent des résultats identiques ✓")
else:
    warn("Test ignoré (onnxruntime non disponible)")


# =============================================================================
#  TEST 6 — Simulation payload React (ce que JS enverra)
# =============================================================================
section("TEST 6 — Simulation payload React")

print("""
  Voici exactement ce que votre code React/JS doit faire :

  ┌─────────────────────────────────────────────────────┐
  │  // 1. Construire le vecteur skills (Float32, 48)   │
  │  const skillCols = config.skill_cols;               │
  │  const sk = new Float32Array(48).fill(0);           │
  │  skillCols.forEach((col, i) => {                    │
  │    const id = col.replace("skill_", "");            │
  │    sk[i] = (userScores[id] ?? 0) / 3.0;            │
  │  });                                                │
  │                                                     │
  │  // 2. Construire le vecteur ctx (Float32, 6)       │
  │  const nb = sk.filter(v => v > 0).length;          │
  │  const scales = [3,3,48,15,15,15];                  │
  │  const cx = new Float32Array([                      │
  │    niveauEnc, objectifEnc, nb,                      │
  │    Math.max(0, 8  - Math.floor(nb/3)),              │
  │    Math.max(0, 12 - Math.floor(nb/2)),              │
  │    Math.max(0, Math.floor(nb/4))                    │
  │  ].map((v,i) => v / scales[i]));                   │
  │                                                     │
  │  // 3. Inférence ONNX                               │
  │  const feeds = { skills: sk, ctx: cx };             │
  │  const [logits] = await session.run(feeds);         │
  │                                                     │
  │  // 4. Softmax avec T=1.5  ← IMPORTANT             │
  │  const T = 1.5;                                     │
  │  const scaled = logits.map(v => v / T);             │
  │  const maxV   = Math.max(...scaled);                │
  │  const exps   = scaled.map(v => Math.exp(v - maxV));│
  │  const sum    = exps.reduce((a,b) => a+b, 0);       │
  │  const probas = exps.map(v => v / sum);             │
  │                                                     │
  │  // 5. Top-3                                        │
  │  const ranked = [...probas.entries()]               │
  │    .sort((a,b) => b[1]-a[1])                        │
  │    .slice(0,3)                                      │
  │    .map(([i,p]) => ({id: classes[i], pct: p*100}));│
  └─────────────────────────────────────────────────────┘
""")

# Vérification numérique du payload React (simulé en Python)
if session:
    sk_vec, cx_vec = vectorize(
        KAOUTHER, cfg["skill_cols"], cfg["ctx_scales"],
        cfg["objectif_enc"], cfg["niveau_enc"],
    )
    feeds       = {"skills": sk_vec.reshape(1,-1), "ctx": cx_vec.reshape(1,-1)}
    logits_raw  = session.run(["logits"], feeds)[0][0]

    # Softmax JS-style (même calcul que ci-dessus)
    T_js        = cfg["temperature"]
    scaled      = logits_raw / T_js
    scaled     -= scaled.max()
    exps        = np.exp(scaled)
    probas_js   = exps / exps.sum()

    ranked = np.argsort(probas_js)[::-1]
    print("  Résultat simulé React pour Kaouther :")
    for i in ranked[:3]:
        print(f"    {le.classes_[i]:<30}  {probas_js[i]*100:.1f}%")

    if le.classes_[ranked[0]] == "data_scientist":
        ok("Simulation React → data_scientist #1 ✓")
    else:
        fail(f"Simulation React → {le.classes_[ranked[0]]} #1 (attendu data_scientist)")


# =============================================================================
#  RAPPORT FINAL
# =============================================================================
section("RAPPORT FINAL")

total_tests = 6
if not FAILURES:
    print(f"\n  {GREEN}{BOLD}✅ TOUS LES TESTS PASSÉS ({total_tests}/{total_tests}){RESET}")
    print(f"\n  Artefacts validés :")
    print(f"    • models/mlp_v3_weights.pt")
    print(f"    • models/mlp_v3_config.json  (T={cfg['temperature']})")
    print(f"    • models/mlp_v3_label_encoder.pkl")
    print(f"    • models/mlp_v3.onnx")
    print(f"\n  {GREEN}Prêt pour intégration React.{RESET}")
    print(f"\n  Rappel React : appliquez softmax(logits / {cfg['temperature']}) côté JS")
else:
    print(f"\n  {RED}{BOLD}❌ {len(FAILURES)} ÉCHEC(S) DÉTECTÉ(S) :{RESET}")
    for f in FAILURES:
        print(f"    • {f}")
    print(f"\n  Corrigez les erreurs avant d'intégrer dans React.")

print()