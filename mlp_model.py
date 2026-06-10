"""
=============================================================================
 mlp_model.py  v4
 Définition de CareerMLPv3 + CareerAdvisorMLPv3 avec post-filtrage contextuel

 Nouveautés v4 :
   - Post-filtrage par objectif / niveau / formation (3 couches de boost)
   - Formation prise en compte (10 types de formations)
   - Temperature = 1.5 (validée empiriquement)
   - Architecture alignée sur generate_model_artifacts.py (LayerNorm fusion)
   - 65 compétences (vs 48 en v2)

 Usage :
   advisor = CareerAdvisorMLPv3.load("models/")
   result  = advisor.predict(
       user_scores = {"python": 3, "ml": 3, "stats": 2},
       objectif    = "Preparer un entretien ou une candidature",
       niveau      = "Jeune diplome (< 1 an)",
       formation   = "Master IA / Data",
   )
   print(result["top3"])
=============================================================================
"""

import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
from pathlib import Path
from typing import Optional


# =============================================================================
#  Architecture
# =============================================================================

class CareerMLPv3(nn.Module):
    """
    MLP v3 — Architecture double branche.

    skills (65) -> FC(256)+BN+LReLU+Drop -> FC(128)+BN+LReLU+Drop ->|
                                                                       concat(160)
    ctx    (6)  -> FC(32)+BN+LReLU --------------------------------->|
                                                                       |
    concat(160) -> block(128) -> Linear(64) -> LayerNorm -> LReLU+Drop -> FC(13)

    IMPORTANT : cette architecture doit rester IDENTIQUE dans
                generate_model_artifacts.py et mlp_career_advisor_v3.py
    """

    def __init__(self, n_skills=65, n_ctx=6, n_classes=13, dropout=0.35):
        super().__init__()

        def block(i, o, do=dropout):
            return nn.Sequential(
                nn.Linear(i, o),
                nn.BatchNorm1d(o),
                nn.LeakyReLU(0.1),
                nn.Dropout(do),
            )

        self.skills_branch = nn.Sequential(block(n_skills, 256), block(256, 128))
        self.ctx_branch    = nn.Sequential(
            nn.Linear(n_ctx, 32), nn.BatchNorm1d(32), nn.LeakyReLU(0.1)
        )
        self.fusion = nn.Sequential(
            block(160, 128),        # index 0
            nn.Linear(128, 64),     # index 1
            nn.LayerNorm(64),       # index 2
            nn.LeakyReLU(0.1),      # index 3
            nn.Dropout(dropout),    # index 4
        )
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

    def predict_proba(self, skills, ctx, temperature=1.5):
        with torch.no_grad():
            return F.softmax(self.forward(skills, ctx) / temperature, dim=-1)

    @property
    def n_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# =============================================================================
#  Règles de post-filtrage contextuel
#  Principe : proba_ajustee = proba_brute * facteur_objectif
#                                         * facteur_niveau
#                                         * facteur_formation
#  Puis renormalisation pour que sum = 1
# =============================================================================

# ── Par objectif ──────────────────────────────────────────────────────────────
_OBJECTIF_BOOST = {
    "Identifier mon orientation professionnelle": {
        # Neutre — laisser le modele decider librement
    },
    "Valider un choix de specialisation": {
        # Renforcer les profils techniques specialises
        "data_scientist":  1.15, "nlp_ai_engineer": 1.15,
        "devops_engineer": 1.10, "soc_analyst":     1.10,
        "mobile_dev":      1.10, "ux_ui_designer":  1.10,
    },
    "Preparer un entretien ou une candidature": {
        # Fort marche junior France 2026
        "fullstack_dev":   1.30, "backend_dev":     1.25,
        "frontend_dev":    1.20, "data_analyst":    1.15,
        "devops_engineer": 1.15, "qa_engineer":     1.10,
        "mobile_dev":      1.10,
    },
    "Construire mon plan de formation": {
        # Profils accessibles avec progression claire
        "frontend_dev":    1.20, "qa_engineer":     1.15,
        "data_analyst":    1.15, "fullstack_dev":   1.10,
        "ux_ui_designer":  1.10,
        # Profils plus difficiles -> penaliser legerement
        "nlp_ai_engineer": 0.90, "soc_analyst":     0.90,
    },
}

# ── Par niveau d'expérience ────────────────────────────────────────────────────
_NIVEAU_BOOST = {
    "Etudiant en cours": {
        "frontend_dev":    1.15, "qa_engineer":     1.10,
        "data_analyst":    1.10, "ux_ui_designer":  1.10,
        # Profils tres techniques
        "nlp_ai_engineer": 0.85, "devops_engineer": 0.90,
        "soc_analyst":     0.90, "data_engineer":   0.90,
    },
    "Jeune diplome (< 1 an)": {
        "fullstack_dev":   1.15, "backend_dev":     1.10,
        "frontend_dev":    1.10, "data_analyst":    1.10,
        "devops_engineer": 1.05,
    },
    "Junior (1-2 ans)": {
        "data_scientist":  1.10, "devops_engineer": 1.10,
        "backend_dev":     1.10, "nlp_ai_engineer": 1.05,
        "soc_analyst":     1.10,
    },
    "Junior (2-3 ans)": {
        "data_scientist":  1.20, "nlp_ai_engineer": 1.15,
        "devops_engineer": 1.15, "soc_analyst":     1.15,
        "data_engineer":   1.10, "mobile_dev":      1.10,
    },
}

# ── Par formation ──────────────────────────────────────────────────────────────
_FORMATION_BOOST = {
    "Master IA / Data": {
        "data_scientist":  1.40, "nlp_ai_engineer": 1.35,
        "data_engineer":   1.20, "data_analyst":    1.15,
        "devops_engineer": 0.85, "ux_ui_designer":  0.80,
        "product_owner":   0.85,
    },
    "Master Informatique": {
        "fullstack_dev":   1.25, "backend_dev":     1.20,
        "data_engineer":   1.15, "devops_engineer": 1.15,
        "data_scientist":  1.10, "soc_analyst":     1.10,
    },
    "Licence / Bachelor Informatique": {
        "fullstack_dev":   1.20, "frontend_dev":    1.15,
        "backend_dev":     1.15, "qa_engineer":     1.15,
        "data_analyst":    1.10,
    },
    "BTS / DUT Informatique": {
        "frontend_dev":    1.25, "qa_engineer":     1.20,
        "fullstack_dev":   1.15, "data_analyst":    1.10,
        "nlp_ai_engineer": 0.80, "data_engineer":   0.85,
    },
    "Ecole d'ingenieur": {
        "data_scientist":  1.20, "devops_engineer": 1.15,
        "backend_dev":     1.15, "nlp_ai_engineer": 1.15,
        "soc_analyst":     1.10, "fullstack_dev":   1.10,
    },
    "Bootcamp / Formation courte": {
        "frontend_dev":    1.30, "fullstack_dev":   1.25,
        "qa_engineer":     1.20, "ux_ui_designer":  1.20,
        "data_analyst":    1.10,
        "nlp_ai_engineer": 0.75, "data_engineer":   0.80,
        "devops_engineer": 0.85,
    },
    "Master Design / UX": {
        "ux_ui_designer":  1.50, "product_owner":   1.20,
        "frontend_dev":    1.10,
        "data_scientist":  0.70, "soc_analyst":     0.70,
        "data_engineer":   0.70,
    },
    "Master Cybersecurite / Reseaux": {
        "soc_analyst":     1.50, "devops_engineer": 1.20,
        "backend_dev":     1.05,
        "data_scientist":  0.80, "ux_ui_designer":  0.70,
        "product_owner":   0.80,
    },
    "Master / Licence Mobile": {
        "mobile_dev":      1.50, "fullstack_dev":   1.15,
        "frontend_dev":    1.10,
        "data_engineer":   0.85, "soc_analyst":     0.80,
    },
    "Autre / Non specifie": {
        # Aucun boost — laisser le modele decider
    },
}

# Listes publiques (pour le frontend / validation)
OBJECTIFS_LIST  = list(_OBJECTIF_BOOST.keys())
NIVEAUX_LIST    = list(_NIVEAU_BOOST.keys())
FORMATIONS_LIST = list(_FORMATION_BOOST.keys())


def apply_post_filter(
    probas_dict: dict,
    objectif:    str,
    niveau:      str,
    formation:   str,
) -> dict:
    """
    Applique les 3 couches de boost sur les probabilités brutes.

    Arguments :
        probas_dict  { profil_id: proba }   somme = 1
        objectif     str  une valeur de OBJECTIFS_LIST
        niveau       str  une valeur de NIVEAUX_LIST
        formation    str  une valeur de FORMATIONS_LIST

    Retourne :
        dict { profil_id: proba_ajustee }   renormalisé (somme = 1)
    """
    adjusted = dict(probas_dict)

    for boost_map in [
        _OBJECTIF_BOOST.get(objectif, {}),
        _NIVEAU_BOOST.get(niveau, {}),
        _FORMATION_BOOST.get(formation, {}),
    ]:
        for pid, factor in boost_map.items():
            if pid in adjusted:
                adjusted[pid] *= factor

    total = sum(adjusted.values())
    if total > 0:
        adjusted = {pid: v / total for pid, v in adjusted.items()}

    return adjusted


# =============================================================================
#  Interface d'inférence
# =============================================================================

class CareerAdvisorMLPv3:
    """
    Interface haut niveau pour l'inférence MLP v3.

    Usage :
        advisor = CareerAdvisorMLPv3.load("models/")
        result  = advisor.predict(
            user_scores = {"python": 3, "ml": 3, "stats": 2},
            objectif    = "Preparer un entretien ou une candidature",
            niveau      = "Jeune diplome (< 1 an)",
            formation   = "Master IA / Data",
            top_n       = 3,
        )
    """

    def __init__(self, model, le, config, device):
        self.model       = model
        self.le          = le
        self.config      = config
        self.device      = device
        self.ctx_scales  = np.array(config["ctx_scales"], dtype=np.float32)
        self.temperature = config.get("temperature", 1.5)

    @classmethod
    def load(cls, model_dir: str = "models/") -> "CareerAdvisorMLPv3":
        """
        Charge les artefacts depuis model_dir.

        Fichiers requis :
            mlp_v3_weights.pt
            mlp_v3_config.json
            mlp_v3_label_encoder.pkl
        """
        d = Path(model_dir)
        required = ["mlp_v3_weights.pt", "mlp_v3_config.json", "mlp_v3_label_encoder.pkl"]
        for f in required:
            if not (d / f).exists():
                raise FileNotFoundError(
                    f"Artefact manquant : {d / f}\n"
                    "Relancez generate_model_artifacts.py"
                )

        cfg    = json.load(open(d / "mlp_v3_config.json", encoding="utf-8"))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        net = CareerMLPv3(
            n_skills  = cfg["n_skills"],
            n_ctx     = cfg["n_ctx"],
            n_classes = cfg["n_classes"],
            dropout   = cfg["dropout"],
        )
        net.load_state_dict(torch.load(d / "mlp_v3_weights.pt", map_location=device))
        net.to(device).eval()

        le = joblib.load(d / "mlp_v3_label_encoder.pkl")

        print(f"[CareerAdvisorMLPv3] Charge sur {device}  T={cfg.get('temperature', 1.5)}")
        print(f"  {cfg['n_skills']} skills  {cfg['n_ctx']} ctx  {cfg['n_classes']} profils")
        print(f"  {net.n_parameters:,} parametres")

        return cls(net, le, cfg, device)

    # ── Vectorisation ──────────────────────────────────────────────────────────

    def _vectorize_skills(self, user_scores: dict) -> np.ndarray:
        """{ competence_id: niveau 0-3 } -> vecteur numpy (n_skills,) normalise [0,1]"""
        cols = self.config["skill_cols"]
        vec  = np.zeros(len(cols), dtype=np.float32)
        for i, col in enumerate(cols):
            sid    = col.replace("skill_", "")
            vec[i] = user_scores.get(sid, 0) / 3.0
        return vec

    def _build_ctx(self, user_scores: dict, objectif: str, niveau: str) -> np.ndarray:
        """Construit le vecteur contextuel normalise (6,)."""
        objectif_enc = self.config["objectif_enc"].get(objectif, 0)
        niveau_enc   = self.config["niveau_enc"].get(niveau, 0)
        nb_comp      = sum(1 for v in user_scores.values() if v > 0)
        gap_critique = max(0, 8  - nb_comp // 3)
        gap_total    = max(0, 12 - nb_comp // 2)
        gap_partial  = max(0, nb_comp // 4)
        ctx_raw = np.array(
            [niveau_enc, objectif_enc, nb_comp, gap_critique, gap_total, gap_partial],
            dtype=np.float32,
        )
        return ctx_raw / self.ctx_scales

    # ── Prédiction ────────────────────────────────────────────────────────────

    def predict(
        self,
        user_scores: dict,
        objectif:    str = "Identifier mon orientation professionnelle",
        niveau:      str = "Etudiant en cours",
        formation:   str = "Autre / Non specifie",
        top_n:       int = 3,
    ) -> dict:
        """
        Predit les profils les plus adaptes avec post-filtrage contextuel.

        Arguments :
            user_scores  { competence_id: niveau (0-3) }
            objectif     str  (voir OBJECTIFS_LIST)
            niveau       str  (voir NIVEAUX_LIST)
            formation    str  (voir FORMATIONS_LIST)
            top_n        int  nombre de profils a retourner

        Retourne :
            {
              "top3": [
                {
                  "rank":           1,
                  "id":             "data_scientist",
                  "probability":    0.2560,   # apres post-filtrage
                  "probability_raw":0.1960,   # avant post-filtrage (brut MLP)
                  "score_pct":      25.6,
                  "score_pct_raw":  19.6,
                  "boost":          "+5.6%",  # delta lisible
                },
                ...
              ],
              "all_scores":     { profil_id: score_pct },
              "all_scores_raw": { profil_id: score_pct_raw },
              "objectif":   "...",
              "niveau":     "...",
              "formation":  "...",
              "nb_competences": 12,
            }
        """
        if not user_scores:
            raise ValueError("user_scores ne peut pas etre vide")

        # 1. Vectorisation
        sk_vec = self._vectorize_skills(user_scores)
        cx_vec = self._build_ctx(user_scores, objectif, niveau)

        # 2. Tenseurs
        sk = torch.FloatTensor(sk_vec).unsqueeze(0).to(self.device)
        cx = torch.FloatTensor(cx_vec).unsqueeze(0).to(self.device)

        # 3. Inférence MLP -> probabilités brutes
        probas_raw = self.model.predict_proba(sk, cx, self.temperature)[0].cpu().numpy()

        # 4. Dict {profil_id: proba_brute}
        probas_raw_dict = {
            self.le.classes_[i]: float(probas_raw[i])
            for i in range(len(self.le.classes_))
        }

        # 5. Post-filtrage contextuel (objectif + niveau + formation)
        probas_adj_dict = apply_post_filter(
            probas_raw_dict, objectif, niveau, formation
        )

        # 6. Tri décroissant sur probas ajustées
        ranked = sorted(probas_adj_dict.items(), key=lambda x: -x[1])

        # 7. Construction résultats
        top_results = []
        all_scores  = {}
        all_scores_raw = {}

        for i, (pid, p_adj) in enumerate(ranked):
            p_raw   = probas_raw_dict[pid]
            delta   = p_adj - p_raw
            delta_s = f"+{delta*100:.1f}%" if delta >= 0 else f"{delta*100:.1f}%"

            all_scores[pid]     = round(p_adj * 100, 1)
            all_scores_raw[pid] = round(p_raw * 100, 1)

            if i < top_n:
                top_results.append({
                    "rank":            i + 1,
                    "id":              pid,
                    "probability":     round(p_adj, 4),
                    "probability_raw": round(p_raw, 4),
                    "score_pct":       round(p_adj * 100, 1),
                    "score_pct_raw":   round(p_raw * 100, 1),
                    "boost":           delta_s,
                })

        return {
            "top3":           top_results,
            "all_scores":     all_scores,
            "all_scores_raw": all_scores_raw,
            "objectif":       objectif,
            "niveau":         niveau,
            "formation":      formation,
            "nb_competences": int(sum(1 for v in user_scores.values() if v > 0)),
        }


# =============================================================================
#  Export ONNX
# =============================================================================

def export_onnx(
    weights_path: str = "models/mlp_v3_weights.pt",
    config_path:  str = "models/mlp_v3_config.json",
    output_path:  str = "models/mlp_v3.onnx",
    opset:        int = 17,
) -> None:
    """
    Convertit le modele PyTorch en ONNX.

    Note : le ONNX exporte les LOGITS BRUTS (sans softmax).
    Cote React/JS, appliquez : softmax(logits / 1.5) puis post-filtrage.
    """
    import warnings
    cfg   = json.load(open(config_path, encoding="utf-8"))
    model = CareerMLPv3(cfg["n_skills"], cfg["n_ctx"], cfg["n_classes"], cfg["dropout"])
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()

    dummy_sk = torch.zeros(1, cfg["n_skills"])
    dummy_cx = torch.zeros(1, cfg["n_ctx"])

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model, (dummy_sk, dummy_cx), output_path,
            input_names  = ["skills", "ctx"],
            output_names = ["logits"],
            dynamic_axes = {"skills":{0:"batch"},"ctx":{0:"batch"},"logits":{0:"batch"}},
            opset_version=opset, do_constant_folding=True, dynamo=False,
        )

    size_kb = Path(output_path).stat().st_size / 1024
    print(f"[OK] ONNX : {output_path}  ({size_kb:.0f} KB)  opset={opset}")
    print(f"     skills({cfg['n_skills']})  ctx({cfg['n_ctx']})  -> logits({cfg['n_classes']})")
    print(f"     Cote JS : softmax(logits / {cfg.get('temperature',1.5)}) puis post-filtrage")


# =============================================================================
#  Test rapide
# =============================================================================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("  Test mlp_model.py v4")
    print("=" * 60)

    # Test 1 : architecture
    model = CareerMLPv3()
    print(f"\nArchitecture OK : {model.n_parameters:,} parametres")
    sk = torch.rand(4, 65); cx = torch.rand(4, 6)
    out = model(sk, cx)
    print(f"Forward pass    : ({sk.shape}, {cx.shape}) -> {out.shape}")

    # Test 2 : listes disponibles
    print(f"\nObjectifs disponibles ({len(OBJECTIFS_LIST)}) :")
    for o in OBJECTIFS_LIST: print(f"  - {o}")
    print(f"\nNiveaux disponibles ({len(NIVEAUX_LIST)}) :")
    for n in NIVEAUX_LIST: print(f"  - {n}")
    print(f"\nFormations disponibles ({len(FORMATIONS_LIST)}) :")
    for f in FORMATIONS_LIST: print(f"  - {f}")

    # Test 3 : post-filtrage seul (sans modele)
    print("\nTest post-filtrage :")
    fake_probas = {
        "data_scientist":0.196,"nlp_ai_engineer":0.114,"data_engineer":0.088,
        "fullstack_dev":0.05,"backend_dev":0.045,"frontend_dev":0.04,
        "qa_engineer":0.035,"data_analyst":0.065,"devops_engineer":0.067,
        "soc_analyst":0.04,"product_owner":0.065,"ux_ui_designer":0.038,
        "mobile_dev":0.04,
    }
    total = sum(fake_probas.values())
    fake_probas = {k:v/total for k,v in fake_probas.items()}

    adj = apply_post_filter(
        fake_probas,
        objectif  = "Preparer un entretien ou une candidature",
        niveau    = "Jeune diplome (< 1 an)",
        formation = "Master IA / Data",
    )
    ranked = sorted(adj.items(), key=lambda x:-x[1])[:3]
    print("  Top-3 apres filtrage (objectif=candidature, niveau=jeune diplome, formation=Master IA) :")
    for i,(pid,p) in enumerate(ranked,1):
        raw = fake_probas[pid]
        print(f"    #{i}  {pid:<25}  {p*100:.1f}%  (brut {raw*100:.1f}%)")

    # Test 4 : chargement complet depuis artefacts
    models_dir = Path(__file__).parent / "models"
    if (models_dir / "mlp_v3_weights.pt").exists():
        print(f"\nChargement depuis {models_dir} ...")
        advisor = CareerAdvisorMLPv3.load(str(models_dir))

        result = advisor.predict(
            user_scores = {
                "python":3,"ml":3,"dl":2,"stats":3,
                "sklearn":2,"pytorch":2,"feature_eng":2,
                "data_viz":2,"sql":2,"git":2,
            },
            objectif  = "Preparer un entretien ou une candidature",
            niveau    = "Jeune diplome (< 1 an)",
            formation = "Master IA / Data",
        )
        print("\nResultat (Data Scientist attendu en #1) :")
        for r in result["top3"]:
            print(f"  #{r['rank']}  {r['id']:<25}  {r['score_pct']:>5.1f}%"
                  f"  (brut={r['score_pct_raw']}%  boost={r['boost']})")

        # Export ONNX
        onnx_path = str(models_dir / "mlp_v3.onnx")
        print(f"\nExport ONNX -> {onnx_path}")
        export_onnx(
            weights_path = str(models_dir / "mlp_v3_weights.pt"),
            config_path  = str(models_dir / "mlp_v3_config.json"),
            output_path  = onnx_path,
        )
    else:
        print(f"\n(Artefacts non trouves dans {models_dir} — tests 4 ignores)")
        print("  Lancez d'abord : python generate_model_artifacts.py")

    print("\nOK mlp_model.py v4")
