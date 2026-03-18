# ColorAI — Intelligent Color Matching for Textiles

Système AI pour prédire les recettes de teinture et atteindre la couleur cible
en minimum d'itérations. Intégré avec Datacolor 500 / TOOLS / MATCH.

Le pipeline combine 4 couches AI : classification du colorant set (XGBoost),
prédiction des concentrations (XGBoost par set), simulation spectrale
(Kubelka-Munk K/S), et optimisation fine (Genetic Algorithm).

## Architecture

```
colorai/
├── app.py                    ← Interface Streamlit (lancer avec: streamlit run app.py)
├── train.py                  ← Entraîner tous les modèles
├── predict.py                ← Prédire en ligne de commande
├── test_pipeline.py          ← Valider XGBoost → Simulateur → GA sur 25 recettes réelles
├── requirements.txt
│
├── models/
│   ├── engine_v2.py          ← XGBoost predictor + KNN similarité + Correction
│   ├── simulator.py          ← Simulateur K/S Kubelka-Munk + Genetic Algorithm
│   ├── recipe_model.pkl      ← Modèle XGBoost entraîné (559 recettes)
│   ├── similarity_model.pkl  ← Index KNN (559 recettes)
│   └── correction_model.pkl  ← Modèle de correction (225 paires QTX)
│
├── utils/
│   ├── qtx_parser.py         ← Parseur de fichiers QTX Datacolor
│   └── db_connector.py       ← Connecteur base dci_itm.db (via CSV)
│
└── data/
    ├── ks_tables_v2.json     ← Tables K/S calibrées (7 colorants, régression linéaire)
    ├── MASTER_training_dataset.csv
    ├── QTX_iteration_dataset.csv
    ├── request_1.csv → request_B.csv  ← Exports SQL Anywhere
    ├── request_C2.csv, C3.csv         ← Données de calibration
    └── test1.QTX                      ← Mesures spectrophotomètre
```

## Installation

```bash
tar xzf colorai_v3_final.tar.gz
cd colorai
pip install -r requirements.txt
```

## Quick start

```bash
# Option A : Interface web (recommandé)
python -m streamlit run app.py 
streamlit run app.py

# Option B : Ligne de commande
python predict.py --lab 55.2 12.3 -8.7

# Option C : Depuis un fichier QTX
python predict.py --qtx-file mesure.QTX
```

## Sélection des colorants (dans Streamlit)

Trois modes, comme dans Datacolor MATCH :

- **Trio standard** — Blue MERS + Red ME4B + Yellow GD-3R uniquement.
  Le GA + simulateur K/S s'activent. Le plus précis pour 62% des couleurs.
- **Tous les colorants** — XGBoost prédit pour les 10 colorants du set.
  Pas de GA. Pour les couleurs spéciales (navy, noir...).
- **Sélection manuelle** — Checkboxes par colorant (comme dans DC MATCH).
  Le GA s'active si les colorants sélectionnés ont des tables K/S.

## Workflow en production

```
┌─────────────────────────────────────────────────────────────┐
│  1. MESURER                                                 │
│     Tu mets le tissu CIBLE dans le Datacolor 500.           │
│     Tu lis les 3 valeurs : L*, a*, b*                       │
│                        ↓                                    │
│  2. PRÉDIRE                                                 │
│     Tu tapes L*, a*, b* dans ColorAI (Streamlit).           │
│     Tu choisis : qualité tissu, colorant set, colorants.    │
│     Le système exécute :                                    │
│       XGBoost → prédit les concentrations initiales         │
│       Simulateur K/S → vérifie le spectre prédit            │
│       GA → affine les concentrations (±50% de XGBoost)      │
│                        ↓                                    │
│  3. RÉSULTAT                                                │
│     Tu reçois la recette :                                  │
│       Corafix Blue MERS 150%    0.2157%                     │
│       Corafix Red ME4B 150%     0.1150%                     │
│       Corafix Yellow GD-3R      0.7456%                     │
│                        ↓                                    │
│  4. TEINDRE                                                 │
│     Tu prépares le bain selon ces concentrations.           │
│                        ↓                                    │
│  5. VÉRIFIER                                                │
│     Tu mesures le résultat au Datacolor 500.                │
│       Si ΔE ≤ 1.0 → C'est bon, terminé.                    │
│       Si ΔE > 1.0 → Étape 6                                │
│                        ↓                                    │
│  6. CORRIGER (onglet Correction)                            │
│     Tu entres :                                             │
│       - L*a*b* cible (ce que tu veux)                       │
│       - L*a*b* obtenu (ce que tu as eu — le mauvais)        │
│       - La recette utilisée (les concentrations %)          │
│     Le GA re-optimise à partir de la recette échouée        │
│     (il ne repart pas de zéro).                             │
│       → Tu reçois une recette corrigée                      │
│       → Retour étape 4 (teindre avec la correction)         │
└─────────────────────────────────────────────────────────────┘
```

Pas besoin de fichier QTX — tu entres L*a*b* directement.
Le QTX est optionnel (plus précis car il contient le spectre complet).

## Les 4 couches AI

### Couche 1 — XGBoost (ESSENTIEL)

Prédit les concentrations des colorants à partir du spectre cible.
Un modèle séparé par colorant set (5 sets). Entraîné sur 559 recettes réelles.

Couvre 5 systèmes : Corafix Reactif 60 (337 recettes), Direct kemantina (119),
Acid Dyes/Polyamide (41), Reactive Warm (36), Direct Bezema (26).

### Couche 2 — KNN Similarité (UTILE)

Cherche les K recettes les plus proches dans la base par distance spectrale.
Ne prédit rien — montre les recettes existantes similaires pour vérification.
Accessible dans l'onglet "Find Similar" de Streamlit.

### Couche 3 — Simulateur K/S Kubelka-Munk (ESSENTIEL)

Simule quel spectre on obtient pour une combinaison de concentrations donnée.
Utilise les tables K/S reconstruites depuis 5002 échantillons de calibration.
Formule : K/S_mix(λ) = K/S_substrat(λ) + c1×k1(λ) + c2×k2(λ) + c3×k3(λ)

Couvre le trio standard (Blue MERS + Red ME4B + Yellow GD-3R) qui représente
62% des recettes Corafix Reactif 60, et 5 colorants supplémentaires.

### Couche 4 — Genetic Algorithm (ESSENTIEL pour Corafix)

Optimise les 3 concentrations du trio standard pour minimiser le ΔE simulé.
Contraint à ±50% de la prédiction XGBoost pour rester réaliste.
100 générations × 60 individus en ~0.3 seconde.

Résultat validé : le GA améliore la prédiction dans 72% des cas,
et réduit l'erreur médiane de 0.31% à 0.13%.

## Interface Streamlit (6 onglets)

Lancer : `streamlit run app.py`

- **Predict Recipe** — Entrer L*a*b* ou uploader un QTX → recette complète.
  Dropdowns : Qualité/Tissu, Colorant Set, Sélection colorants (Trio / Tous / Manuel).
  Le GA s'active automatiquement quand le trio standard est sélectionné avec K/S disponibles.
- **Correction** — Quand le premier essai échoue : entrer L*a*b* cible + L*a*b* obtenu
  + la recette utilisée → le GA re-optimise à partir de la recette échouée (pas de zéro).
- **Find Similar** — KNN : les K recettes passées les plus proches
- **Optimize (GA)** — Affiner les concentrations avec le genetic algorithm
- **Dashboard** — Visualiser toute la base (spectres, recettes, distributions)
- **Train Models** — Ré-entraîner en un clic quand on ajoute des données

## Performances validées

### Par colorant set (XGBoost seul)

| Colorant Set           | Recettes | CV MAE (%) | Top colorants              | R²       |
|------------------------|----------|------------|----------------------------|----------|
| Direct Bezema          | 26       | 0.45       | TUBANTIN RED/JAUNE/GRIS    | > 0.93   |
| Direct (kemantina)     | 119      | 0.59       | Rouge, Bleu, Jaune         | > 0.82   |
| Acid Dyes / Polyamide  | 41       | 0.70       | LEVASET RED/YELLOW/NAVY    | > 0.96   |
| Reactive Warm          | 36       | 1.28       | Corafix + Corazol          | 0.4-0.99 |
| Corafix Reactif 60     | 337      | 1.37       | Red ME4B, Blue MERS, Yellow| 0.4-0.8  |

Classification du colorant set : 100% accuracy.

### Pipeline XGBoost + GA (trio Corafix Reactif 60)

| Métrique                  | XGBoost seul | XGBoost + GA |
|---------------------------|-------------|--------------|
| Erreur conc. médiane      | 0.31%       | 0.13%        |
| Erreur conc. moyenne      | 0.50%       | 0.39%        |
| GA améliore XGBoost       | —           | 72% des cas  |
| Temps par prédiction      | 0.01s       | 0.3s         |

### Validation sur échantillons RUSH réels

| Échantillon  | Erreur totale | Verdict              |
|-------------|---------------|----------------------|
| 937 rush    | 0.01%         | Quasi parfait        |
| 939 RUSH    | 0.01%         | Quasi parfait        |
| 683 RUSH    | 0.17%         | Très bon             |
| 0888 RUSH   | 1.49%         | Navy GDB sous-estimé |

## Observation clé : le trio dominant

62% des recettes Corafix Reactif 60 utilisent toujours le même trio :
Blue MERS 150% + Red ME4B 150% + Yellow GD-3R.

Les 38% restants utilisent des variantes prévisibles :
- 17% : G. Yellow MER remplace Yellow GD-3R
- 11% : Navy GDB remplace Blue MERS
- 10% : sous-ensembles du trio (2 colorants sur 3)

Cela réduit le problème à 3 variables, ce qui est idéal pour le GA + simulateur K/S.

## Améliorer les performances

1. Plus de données Corafix : chaque nouvelle recette réussie améliore le modèle.
   Re-exporter les CSVs depuis SQL Anywhere, puis relancer `python train.py`.
2. Recettes Navy GDB : ajouter plus de couleurs marines/sombres au training
   pour résoudre la confusion Navy GDB / Blue MERS.
3. Tables K/S manquantes : calibrer Navy GDB et G. Yellow MER dans le set
   Corafix Reactif 60 pour étendre le simulateur aux variantes du trio.
4. Calibration croisée : recalibrer les tables K/S périodiquement quand
   les lots de colorants changent.

## Sources de données

- Datacolor 500UV : mesures spectrales (réflectance 360-700nm, 35 points,
  XYZ, L*a*b*, CMC ΔE). Export en .QTX ou lecture directe L*a*b*.
- dci_itm.db (SQL Anywhere) : base Datacolor TOOLS contenant les recettes
  (583), produits (563), calibrations (425), qualités (13), spectres (424 556).
- CalibrationSerie : 5002 échantillons de calibration avec spectres mesurés
  à différentes concentrations → reconstruisent les tables K/S.

## Commandes utiles

```bash
# Lancer l'interface web
streamlit run app.py

# Prédire depuis L*a*b*
python predict.py --lab 55.2 12.3 -8.7

# Prédire depuis un QTX
python predict.py --qtx-file mesure.QTX

# Prédire avec colorant set forcé
python predict.py --lab 45 5 10 --colorantset "Direct"

# Valider le pipeline complet (25 recettes réelles)
python test_pipeline.py

# Ré-entraîner après ajout de données
python train.py
```
