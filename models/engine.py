"""
ColorAI — ML Engine
Trains and runs color matching models:
  - Model 1: Spectrum → Recipe (predict dye concentrations)
  - Model 2: Correction (predict adjustments from spectral error)
"""

import numpy as np
import pickle
import json
import os
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Optional

from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor, XGBClassifier


# ================================================================
# MODEL 1: SPECTRUM → RECIPE
# ================================================================

class RecipePredictor:
    """Predicts dye recipe from target spectrum/color."""

    def __init__(self):
        self.colorantset_classifier = None
        self.per_set_models = {}   # {set_name: {dye_name: model}}
        self.per_set_scalers = {}
        self.per_set_pca = {}
        self.per_set_dyes = {}     # {set_name: [dye_names]}
        self.le_cs = LabelEncoder()
        self.wavelengths = list(range(360, 710, 10))
        self.trained = False
        self.metrics = {}

    def _build_features(self, spectrum: Dict[int, float], L: float, a: float, b: float,
                        liquor_ratio: float = 10.0) -> np.ndarray:
        """Build feature vector from color data."""
        feats = []
        for wl in self.wavelengths:
            R = spectrum.get(wl, 0.0)
            feats.append(R)
            # K/S
            R_clamped = max(0.001, min(0.999, R))
            KS = ((1 - R_clamped) ** 2) / (2 * R_clamped)
            feats.append(KS)
        feats.extend([L, a, b, liquor_ratio])
        return np.array(feats)

    def train(self, records: List[Dict], verbose: bool = True):
        """Train all models from recipe records."""
        if verbose:
            print("=" * 60)
            print("TRAINING RECIPE PREDICTION MODELS")
            print("=" * 60)

        # Group by colorant set
        by_cs = defaultdict(list)
        for r in records:
            if 'spectrum' in r and 'target_L' in r and 'dye1' in r:
                by_cs[r['colorantset']].append(r)

        # ---- Step 1: ColorantSet Classifier ----
        X_all, y_cs_all = [], []
        for cs_name, cs_recs in by_cs.items():
            for r in cs_recs:
                feats = self._build_features(
                    r['spectrum'], r['target_L'], r['target_a'], r['target_b'],
                    float(r.get('liquor_ratio', 10) or 10)
                )
                X_all.append(feats)
                y_cs_all.append(cs_name)

        X_all = np.array(X_all)
        y_cs_enc = self.le_cs.fit_transform(y_cs_all)

        self.colorantset_classifier = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            random_state=42, eval_metric='mlogloss'
        )
        self.colorantset_classifier.fit(X_all, y_cs_enc)
        cs_acc = (self.colorantset_classifier.predict(X_all) == y_cs_enc).mean()

        if verbose:
            print(f"\n[ColorantSet Classifier] Accuracy: {cs_acc:.1%} "
                  f"({len(self.le_cs.classes_)} classes)")

        # ---- Step 2: Per-set dye concentration models ----
        all_metrics = {}

        for cs_name, cs_recs in sorted(by_cs.items(), key=lambda x: -len(x[1])):
            n = len(cs_recs)
            if n < 8:
                if verbose:
                    print(f"\n[{cs_name}] Skipped ({n} samples < 8)")
                continue

            if verbose:
                print(f"\n[{cs_name}] Training with {n} samples...")

            # Identify dyes
            dye_set = set()
            for r in cs_recs:
                for i in range(1, 5):
                    d = r.get(f'dye{i}', {})
                    if d and d.get('conc', 0) > 0:
                        dye_set.add(d['name'])
            dye_list = sorted(dye_set)
            self.per_set_dyes[cs_name] = dye_list

            # Build matrices
            X_list, y_dict = [], {d: [] for d in dye_list}
            for r in cs_recs:
                feats = self._build_features(
                    r['spectrum'], r['target_L'], r['target_a'], r['target_b'],
                    float(r.get('liquor_ratio', 10) or 10)
                )
                X_list.append(feats)

                recipe_dyes = {}
                for i in range(1, 5):
                    d = r.get(f'dye{i}', {})
                    if d and d.get('conc', 0) > 0:
                        recipe_dyes[d['name']] = d['conc']
                for d in dye_list:
                    y_dict[d].append(recipe_dyes.get(d, 0.0))

            X = np.array(X_list)

            # Scale + PCA
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            n_pca = min(15, n - 2, X.shape[1])
            pca = PCA(n_components=n_pca)
            X_pca = pca.fit_transform(X_scaled[:, :70])
            X_final = np.hstack([X_pca, X_scaled[:, 70:]])

            self.per_set_scalers[cs_name] = scaler
            self.per_set_pca[cs_name] = pca
            self.per_set_models[cs_name] = {}

            # Train per-dye models
            set_metrics = {'n': n, 'dyes': {}}
            for d in dye_list:
                y_d = np.array(y_dict[d])
                if (y_d > 0).sum() < 3:
                    continue

                y_log = np.log1p(y_d * 1000)
                model = XGBRegressor(
                    n_estimators=150, max_depth=4, learning_rate=0.08,
                    subsample=0.85, colsample_bytree=0.8,
                    random_state=42, min_child_weight=2, reg_alpha=0.1
                )
                model.fit(X_final, y_log)
                self.per_set_models[cs_name][d] = model

                pred = np.clip(np.expm1(model.predict(X_final)) / 1000, 0, None)
                mask = y_d > 0
                mae = mean_absolute_error(y_d[mask], pred[mask])
                r2 = r2_score(y_d[mask], pred[mask]) if mask.sum() > 1 else 0

                set_metrics['dyes'][d] = {'mae': round(mae, 4), 'r2': round(r2, 3),
                                          'n_used': int(mask.sum())}
                if verbose:
                    print(f"    {d[:40]:42s} MAE={mae:.4f}% R²={r2:.3f}")

            all_metrics[cs_name] = set_metrics

        self.metrics = all_metrics
        self.trained = True

        if verbose:
            total = sum(m['n'] for m in all_metrics.values())
            print(f"\n{'='*60}")
            print(f"Training complete: {total} recipes across "
                  f"{len(all_metrics)} colorant sets")

    def predict(self, spectrum: Dict[int, float], L: float, a: float, b: float,
                liquor_ratio: float = 10.0, colorantset: Optional[str] = None,
                top_n: int = 3) -> List[Dict]:
        """
        Predict recipe from target color.

        Args:
            spectrum: {wavelength: reflectance_fraction} (360-700nm)
            L, a, b: CIE L*a*b* target values
            liquor_ratio: bath ratio
            colorantset: force a specific set, or None to auto-detect
            top_n: number of recipe suggestions

        Returns:
            List of recipe suggestions with dye names and concentrations
        """
        if not self.trained:
            raise RuntimeError("Model not trained. Call train() first.")

        feats = self._build_features(spectrum, L, a, b, liquor_ratio)

        # Step 1: Determine colorant set
        if colorantset is None:
            proba = self.colorantset_classifier.predict_proba(feats.reshape(1, -1))[0]
            top_sets = sorted(zip(self.le_cs.classes_, proba), key=lambda x: -x[1])
            colorantset = top_sets[0][0]
            confidence = top_sets[0][1]
        else:
            confidence = 1.0

        if colorantset not in self.per_set_models:
            return [{'error': f'No model for colorant set: {colorantset}'}]

        # Step 2: Predict concentrations
        scaler = self.per_set_scalers[colorantset]
        pca = self.per_set_pca[colorantset]

        X_scaled = scaler.transform(feats.reshape(1, -1))
        X_pca = pca.transform(X_scaled[:, :70])
        X_final = np.hstack([X_pca, X_scaled[:, 70:]])

        recipe = {
            'colorantset': colorantset,
            'confidence': round(float(confidence), 3),
            'dyes': [],
            'total_conc': 0.0,
        }

        for dye_name, model in self.per_set_models[colorantset].items():
            pred_log = model.predict(X_final)[0]
            conc = max(0, float(np.expm1(pred_log) / 1000))

            if conc > 0.0005:  # Threshold: ignore < 0.0005%
                recipe['dyes'].append({
                    'name': dye_name,
                    'concentration': round(conc, 4),
                })

        # Sort by concentration descending
        recipe['dyes'].sort(key=lambda x: -x['concentration'])
        recipe['total_conc'] = round(sum(d['concentration'] for d in recipe['dyes']), 4)

        return recipe

    def save(self, filepath: str):
        """Save trained models to disk."""
        data = {
            'colorantset_classifier': self.colorantset_classifier,
            'per_set_models': self.per_set_models,
            'per_set_scalers': self.per_set_scalers,
            'per_set_pca': self.per_set_pca,
            'per_set_dyes': self.per_set_dyes,
            'le_cs': self.le_cs,
            'wavelengths': self.wavelengths,
            'metrics': self.metrics,
            'trained': True,
        }
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        print(f"[Model] Saved to {filepath}")

    def load(self, filepath: str):
        """Load trained models from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        for key, val in data.items():
            setattr(self, key, val)
        print(f"[Model] Loaded from {filepath} ({len(self.per_set_models)} sets)")


# ================================================================
# MODEL 2: CORRECTION PREDICTOR
# ================================================================

class CorrectionPredictor:
    """Predicts correction from spectral error (QTX iteration data)."""

    def __init__(self):
        self.model = None
        self.scaler = None
        self.trained = False
        self.metrics = {}

    def train(self, qtx_standards: List[Dict], verbose: bool = True):
        """Train correction model from QTX iteration data."""
        if verbose:
            print("=" * 60)
            print("TRAINING CORRECTION MODEL")
            print("=" * 60)

        wavelengths = [360 + i * 10 for i in range(35)]
        X_list, y_list = [], []

        for s in qtx_standards:
            if len(s['batches']) < 2:
                continue
            if len(s['std_reflectance']) != 35:
                continue

            std_ks = [self._ks(r / 100) for r in s['std_reflectance']]

            for i in range(len(s['batches']) - 1):
                b_before = s['batches'][i]
                b_after = s['batches'][i + 1]

                if len(b_before['bat_reflectance']) != 35:
                    continue
                if len(b_after['bat_reflectance']) != 35:
                    continue

                bat_ks_before = [self._ks(r / 100) for r in b_before['bat_reflectance']]

                # Features: delta K/S (target - measured) + CMC components
                delta_ks = [std_ks[j] - bat_ks_before[j] for j in range(35)]
                cmc_feats = [
                    b_before.get('cmc_DL', 0) or 0,
                    b_before.get('cmc_DC', 0) or 0,
                    b_before.get('cmc_DH', 0) or 0,
                    b_before.get('cmc_DE', 0) or 0,
                ]
                X_list.append(delta_ks + cmc_feats)

                # Target: delta reflectance (what the correction achieved)
                delta_R = [(b_after['bat_reflectance'][j] - b_before['bat_reflectance'][j])
                           for j in range(35)]
                y_list.append(delta_R)

        X = np.array(X_list)
        y = np.array(y_list)

        if verbose:
            print(f"Training samples: {X.shape[0]} correction pairs")
            print(f"Features: {X.shape[1]} (35 delta K/S + 4 CMC)")
            print(f"Targets: {y.shape[1]} (35 delta reflectance)")

        if X.shape[0] < 10:
            print("[WARNING] Not enough correction pairs for training")
            return

        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        self.model = MultiOutputRegressor(
            XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1,
                         random_state=42, min_child_weight=3)
        )
        self.model.fit(X_scaled, y)

        pred = self.model.predict(X_scaled)
        mae = mean_absolute_error(y, pred)

        # Cross-validation
        if X.shape[0] >= 20:
            from sklearn.model_selection import cross_val_score
            cv_model = MultiOutputRegressor(
                XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1,
                             random_state=42, min_child_weight=3)
            )
            cv = KFold(n_splits=min(5, X.shape[0] // 5), shuffle=True, random_state=42)
            fold_maes = []
            for train_idx, test_idx in cv.split(X_scaled):
                cv_model.fit(X_scaled[train_idx], y[train_idx])
                pred_cv = cv_model.predict(X_scaled[test_idx])
                fold_maes.append(mean_absolute_error(y[test_idx], pred_cv))
            cv_mae = np.mean(fold_maes)
        else:
            cv_mae = mae

        self.metrics = {
            'n_pairs': int(X.shape[0]),
            'train_mae': round(float(mae), 4),
            'cv_mae': round(float(cv_mae), 4),
        }
        self.trained = True

        if verbose:
            print(f"Train MAE: {mae:.4f}")
            print(f"CV MAE: {cv_mae:.4f}")

    def predict_correction(self, std_reflectance: List[float],
                           bat_reflectance: List[float],
                           cmc_components: Dict) -> List[float]:
        """
        Predict the correction (delta reflectance) needed.

        Args:
            std_reflectance: target reflectance (35 points, %)
            bat_reflectance: measured reflectance (35 points, %)
            cmc_components: {'DL': x, 'DC': x, 'DH': x, 'DE': x}

        Returns:
            Predicted corrected reflectance (35 points, %)
        """
        if not self.trained:
            raise RuntimeError("Correction model not trained")

        std_ks = [self._ks(r / 100) for r in std_reflectance]
        bat_ks = [self._ks(r / 100) for r in bat_reflectance]
        delta_ks = [std_ks[i] - bat_ks[i] for i in range(35)]

        cmc_feats = [
            cmc_components.get('DL', 0),
            cmc_components.get('DC', 0),
            cmc_components.get('DH', 0),
            cmc_components.get('DE', 0),
        ]

        X = np.array([delta_ks + cmc_feats])
        X_scaled = self.scaler.transform(X)
        delta_pred = self.model.predict(X_scaled)[0]

        corrected = [bat_reflectance[i] + delta_pred[i] for i in range(35)]
        return corrected

    @staticmethod
    def _ks(R):
        R = max(0.001, min(0.999, R))
        return ((1 - R) ** 2) / (2 * R)

    def save(self, filepath: str):
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model, 'scaler': self.scaler,
                'metrics': self.metrics, 'trained': True
            }, f)

    def load(self, filepath: str):
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        for k, v in data.items():
            setattr(self, k, v)
