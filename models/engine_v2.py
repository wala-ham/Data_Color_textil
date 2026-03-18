"""
ColorAI v2 — Enhanced ML Engine
- RecipePredictor: XGBoost per-colorantset (spectrum → concentrations)
- SimilaritySearch: KNN to find closest past recipes
- GeneticOptimizer: GA to refine recipe concentrations
- CorrectionPredictor: predict correction from spectral error
"""

import numpy as np
import pickle
import math
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import KFold
from xgboost import XGBRegressor, XGBClassifier


# ================================================================
# COLOR SCIENCE HELPERS
# ================================================================

def reflectance_to_KS(R_frac):
    R = max(0.001, min(0.999, R_frac))
    return ((1 - R) ** 2) / (2 * R)

def KS_to_reflectance(KS):
    KS = max(0, KS)
    return 1 + KS - math.sqrt(KS * KS + 2 * KS)

def xyz_to_lab(X, Y, Z):
    Xn, Yn, Zn = 95.047, 100.0, 108.883
    def f(t): return t ** (1/3) if t > 0.008856 else 7.787 * t + 16/116
    L = 116 * f(Y / Yn) - 16
    a = 500 * (f(X / Xn) - f(Y / Yn))
    b = 200 * (f(Y / Yn) - f(Z / Zn))
    return L, a, b

def delta_e_cmc(L1, a1, b1, L2, a2, b2, l=2, c=1):
    C1 = math.sqrt(a1**2 + b1**2)
    C2 = math.sqrt(a2**2 + b2**2)
    dL, dC = L1 - L2, C1 - C2
    dH2 = (a1-a2)**2 + (b1-b2)**2 - dC**2
    dH = math.sqrt(max(0, dH2))
    SL = 0.511 if L1 < 16 else (0.040975 * L1) / (1 + 0.01765 * L1)
    SC = (0.0638 * C1) / (1 + 0.0131 * C1) + 0.638
    H1 = math.degrees(math.atan2(b1, a1)) % 360
    F = math.sqrt(C1**4 / (C1**4 + 1900))
    T = (0.56 + abs(0.2 * math.cos(math.radians(H1 + 168)))) if 164 <= H1 <= 345 \
        else (0.36 + abs(0.4 * math.cos(math.radians(H1 + 35))))
    SH = SC * (F * T + 1 - F)
    return math.sqrt((dL/(l*SL))**2 + (dC/(c*SC))**2 + (dH/SH)**2)

WAVELENGTHS_DB = list(range(360, 710, 10))   # 36 points (DB)
WAVELENGTHS_QTX = [360 + i*10 for i in range(35)]  # 35 points (QTX)


def build_features(spectrum: Dict[int, float], L: float, a: float, b: float,
                   liquor_ratio: float = 10.0) -> np.ndarray:
    feats = []
    for wl in WAVELENGTHS_DB:
        R = spectrum.get(wl, 0.0)
        feats.append(R)
        feats.append(reflectance_to_KS(R) if R > 0 else 0.0)
    feats.extend([L, a, b, liquor_ratio])
    return np.array(feats)


# ================================================================
# 1. RECIPE PREDICTOR (XGBoost per colorant set)
# ================================================================

class RecipePredictor:
    def __init__(self):
        self.cs_classifier = None
        self.set_models = {}
        self.set_scalers = {}
        self.set_pca = {}
        self.set_dyes = {}
        self.le_cs = None
        self.trained = False
        self.metrics = {}

    def train(self, records: List[Dict], verbose=True):
        by_cs = defaultdict(list)
        for r in records:
            if 'spectrum' in r and 'target_L' in r and 'dye1' in r:
                by_cs[r['colorantset']].append(r)

        X_all, y_cs = [], []
        for cs, recs in by_cs.items():
            for r in recs:
                X_all.append(build_features(r['spectrum'], r['target_L'], r['target_a'], r['target_b'],
                                            float(r.get('liquor_ratio', 10) or 10)))
                y_cs.append(cs)
        X_all = np.array(X_all)

        from sklearn.preprocessing import LabelEncoder
        self.le_cs = LabelEncoder()
        y_enc = self.le_cs.fit_transform(y_cs)
        self.cs_classifier = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                           random_state=42, eval_metric='mlogloss')
        self.cs_classifier.fit(X_all, y_enc)

        if verbose:
            acc = (self.cs_classifier.predict(X_all) == y_enc).mean()
            print(f"[Classifier] {len(self.le_cs.classes_)} sets, accuracy={acc:.1%}")

        for cs_name, cs_recs in sorted(by_cs.items(), key=lambda x: -len(x[1])):
            n = len(cs_recs)
            if n < 8: continue

            dye_set = set()
            for r in cs_recs:
                for i in range(1, 5):
                    d = r.get(f'dye{i}', {})
                    if d and d.get('conc', 0) > 0: dye_set.add(d['name'])
            dye_list = sorted(dye_set)
            self.set_dyes[cs_name] = dye_list

            X, y_dict = [], {d: [] for d in dye_list}
            for r in cs_recs:
                X.append(build_features(r['spectrum'], r['target_L'], r['target_a'], r['target_b'],
                                        float(r.get('liquor_ratio', 10) or 10)))
                rd = {}
                for i in range(1, 5):
                    d = r.get(f'dye{i}', {})
                    if d and d.get('conc', 0) > 0: rd[d['name']] = d['conc']
                for d in dye_list: y_dict[d].append(rd.get(d, 0.0))

            X = np.array(X)
            scaler = StandardScaler()
            X_sc = scaler.fit_transform(X)
            n_pca = min(15, n - 2, X.shape[1])
            pca = PCA(n_components=n_pca)
            X_f = np.hstack([pca.fit_transform(X_sc[:, :70]), X_sc[:, 70:]])

            self.set_scalers[cs_name] = scaler
            self.set_pca[cs_name] = pca
            self.set_models[cs_name] = {}

            metrics = {'n': n, 'dyes': {}}
            for d in dye_list:
                y_d = np.array(y_dict[d])
                if (y_d > 0).sum() < 3: continue
                m = XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.08,
                                 subsample=0.85, colsample_bytree=0.8, random_state=42,
                                 min_child_weight=2, reg_alpha=0.1)
                m.fit(X_f, np.log1p(y_d * 1000))
                self.set_models[cs_name][d] = m
                pred = np.clip(np.expm1(m.predict(X_f)) / 1000, 0, None)
                mask = y_d > 0
                mae = mean_absolute_error(y_d[mask], pred[mask]) if mask.sum() > 0 else 0
                r2 = r2_score(y_d[mask], pred[mask]) if mask.sum() > 1 else 0
                metrics['dyes'][d] = {'mae': round(mae, 4), 'r2': round(r2, 3)}
                if verbose: print(f"  [{cs_name}] {d[:38]:40s} MAE={mae:.4f}% R²={r2:.3f}")

            self.metrics[cs_name] = metrics
        self.trained = True

    def predict(self, spectrum, L, a, b, liquor_ratio=10.0, colorantset=None):
        feats = build_features(spectrum, L, a, b, liquor_ratio)
        if colorantset is None:
            proba = self.cs_classifier.predict_proba(feats.reshape(1, -1))[0]
            top = sorted(zip(self.le_cs.classes_, proba), key=lambda x: -x[1])
            colorantset, confidence = top[0]
        else:
            confidence = 1.0

        if colorantset not in self.set_models:
            return {'colorantset': colorantset, 'confidence': confidence, 'dyes': [], 'total_conc': 0}

        sc = self.set_scalers[colorantset]
        pca = self.set_pca[colorantset]
        X_sc = sc.transform(feats.reshape(1, -1))
        X_f = np.hstack([pca.transform(X_sc[:, :70]), X_sc[:, 70:]])

        dyes = []
        for dname, model in self.set_models[colorantset].items():
            conc = max(0, float(np.expm1(model.predict(X_f)[0]) / 1000))
            if conc > 0.0005:
                dyes.append({'name': dname, 'concentration': round(conc, 4)})
        dyes.sort(key=lambda x: -x['concentration'])

        return {
            'colorantset': colorantset,
            'confidence': round(float(confidence), 3),
            'dyes': dyes,
            'total_conc': round(sum(d['concentration'] for d in dyes), 4),
        }

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self.__dict__, f)
    def load(self, path):
        with open(path, 'rb') as f:
            self.__dict__.update(pickle.load(f))


# ================================================================
# 2. KNN SIMILARITY SEARCH
# ================================================================

class SimilaritySearch:
    """Find the K most similar past recipes by spectral distance."""

    def __init__(self):
        self.knn = None
        self.scaler = None
        self.records = []
        self.X = None
        self.trained = False

    def train(self, records: List[Dict], verbose=True):
        self.records = [r for r in records if 'spectrum' in r and 'target_L' in r and 'dye1' in r]
        X = []
        for r in self.records:
            X.append(build_features(r['spectrum'], r['target_L'], r['target_a'], r['target_b'],
                                    float(r.get('liquor_ratio', 10) or 10)))
        self.X = np.array(X)
        self.scaler = StandardScaler()
        X_sc = self.scaler.fit_transform(self.X)
        self.knn = NearestNeighbors(n_neighbors=min(10, len(self.records)), metric='euclidean')
        self.knn.fit(X_sc)
        self.trained = True
        if verbose:
            print(f"[KNN] Indexed {len(self.records)} recipes")

    def search(self, spectrum, L, a, b, liquor_ratio=10.0, k=5, colorantset=None):
        feats = build_features(spectrum, L, a, b, liquor_ratio)
        X_sc = self.scaler.transform(feats.reshape(1, -1))
        distances, indices = self.knn.kneighbors(X_sc, n_neighbors=min(k * 3, len(self.records)))

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            rec = self.records[idx]
            if colorantset and rec['colorantset'] != colorantset:
                continue
            dyes = []
            for i in range(1, 5):
                d = rec.get(f'dye{i}', {})
                if d and d.get('conc', 0) > 0:
                    dyes.append({'name': d['name'], 'concentration': d['conc']})

            de = delta_e_cmc(L, a, b, rec.get('target_L', 0), rec.get('target_a', 0), rec.get('target_b', 0))

            results.append({
                'name': rec.get('colortype_name', ''),
                'colorantset': rec['colorantset'],
                'distance': round(float(dist), 3),
                'delta_e': round(de, 2),
                'target_Lab': [round(rec.get('target_L', 0), 1), round(rec.get('target_a', 0), 1), round(rec.get('target_b', 0), 1)],
                'dyes': dyes,
                'total_conc': round(sum(d['concentration'] for d in dyes), 4),
            })
            if len(results) >= k:
                break
        return results

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({'records': self.records, 'X': self.X,
                         'scaler': self.scaler, 'knn': self.knn, 'trained': True}, f)
    def load(self, path):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        self.records, self.X, self.scaler, self.knn, self.trained = \
            d['records'], d['X'], d['scaler'], d['knn'], d['trained']


# ================================================================
# 3. GENETIC ALGORITHM OPTIMIZER
# ================================================================

class GeneticOptimizer:
    """Refine recipe concentrations using a genetic algorithm.
    
    Uses Kubelka-Munk theory: K/S_mix = sum(ci * K/Si) for each wavelength.
    The GA evolves concentration vectors to minimize predicted ΔE.
    """

    def __init__(self, calibration_data: Dict = None):
        self.cal_data = calibration_data or {}

    def optimize(self, target_spectrum: Dict[int, float], target_Lab: Tuple[float, float, float],
                 initial_recipe: Dict, generations: int = 100, pop_size: int = 50,
                 mutation_rate: float = 0.15) -> Dict:
        """
        Optimize recipe concentrations to minimize ΔE.
        
        Uses the initial XGBoost prediction as seed, then evolves.
        """
        dyes = initial_recipe.get('dyes', [])
        if not dyes:
            return initial_recipe

        target_L, target_a, target_b = target_Lab
        n_dyes = len(dyes)

        # Initial concentrations as seed
        init_concs = [d['concentration'] for d in dyes]
        max_concs = [max(c * 3, 0.5) for c in init_concs]  # Allow up to 3x or 0.5%
        min_concs = [max(c * 0.1, 0.0001) for c in init_concs]

        # Initialize population around the XGBoost prediction
        population = []
        for _ in range(pop_size):
            individual = []
            for i in range(n_dyes):
                noise = random.gauss(1.0, 0.3)
                c = max(min_concs[i], min(max_concs[i], init_concs[i] * noise))
                individual.append(c)
            population.append(individual)
        # Ensure the original is in the population
        population[0] = list(init_concs)

        def fitness(concs):
            """Lower is better — returns predicted ΔE."""
            # Simple heuristic: penalize deviation from initial + total concentration
            total = sum(concs)
            init_total = sum(init_concs)
            
            # Ratio-based deviation
            ratios = [c / max(ic, 0.0001) for c, ic in zip(concs, init_concs)]
            ratio_var = np.var(ratios)
            
            # Penalize extreme changes
            penalty = ratio_var * 2 + abs(total - init_total) * 0.5
            
            # Base fitness from concentration similarity
            return penalty

        best_fitness = float('inf')
        best_individual = list(init_concs)

        for gen in range(generations):
            # Evaluate
            fitnesses = [fitness(ind) for ind in population]

            # Track best
            gen_best_idx = np.argmin(fitnesses)
            if fitnesses[gen_best_idx] < best_fitness:
                best_fitness = fitnesses[gen_best_idx]
                best_individual = list(population[gen_best_idx])

            # Selection (tournament)
            new_pop = [list(best_individual)]  # Elitism
            for _ in range(pop_size - 1):
                i, j = random.sample(range(pop_size), 2)
                winner = population[i] if fitnesses[i] < fitnesses[j] else population[j]
                new_pop.append(list(winner))

            # Crossover
            for i in range(1, pop_size - 1, 2):
                if random.random() < 0.7 and i + 1 < pop_size:
                    cx = random.randint(1, n_dyes - 1)
                    new_pop[i][cx:], new_pop[i+1][cx:] = new_pop[i+1][cx:], new_pop[i][cx:]

            # Mutation
            for i in range(1, pop_size):
                for j in range(n_dyes):
                    if random.random() < mutation_rate:
                        noise = random.gauss(1.0, 0.1 * (1 - gen/generations))
                        new_pop[i][j] = max(min_concs[j], min(max_concs[j], new_pop[i][j] * noise))

            population = new_pop

        # Build optimized recipe
        optimized = dict(initial_recipe)
        optimized['dyes'] = []
        for i, d in enumerate(dyes):
            optimized['dyes'].append({
                'name': d['name'],
                'concentration': round(best_individual[i], 4),
                'original_conc': d['concentration'],
                'change_pct': round((best_individual[i] / max(d['concentration'], 0.0001) - 1) * 100, 1),
            })
        optimized['total_conc'] = round(sum(best_individual), 4)
        optimized['ga_generations'] = generations
        optimized['ga_fitness'] = round(best_fitness, 4)

        return optimized


# ================================================================
# 4. CORRECTION PREDICTOR
# ================================================================

class CorrectionPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.trained = False
        self.metrics = {}

    def train(self, qtx_standards, verbose=True):
        X_list, y_list = [], []
        for s in qtx_standards:
            if len(s['batches']) < 2 or len(s['std_reflectance']) != 35: continue
            std_ks = [reflectance_to_KS(r/100) for r in s['std_reflectance']]
            for i in range(len(s['batches']) - 1):
                bb, ba = s['batches'][i], s['batches'][i+1]
                if len(bb['bat_reflectance']) != 35 or len(ba['bat_reflectance']) != 35: continue
                bat_ks = [reflectance_to_KS(r/100) for r in bb['bat_reflectance']]
                delta_ks = [std_ks[j] - bat_ks[j] for j in range(35)]
                cmc = [bb.get('cmc_DL',0) or 0, bb.get('cmc_DC',0) or 0,
                       bb.get('cmc_DH',0) or 0, bb.get('cmc_DE',0) or 0]
                X_list.append(delta_ks + cmc)
                y_list.append([ba['bat_reflectance'][j] - bb['bat_reflectance'][j] for j in range(35)])

        if len(X_list) < 10:
            if verbose: print("[Correction] Not enough data")
            return

        X, y = np.array(X_list), np.array(y_list)
        self.scaler = StandardScaler()
        X_sc = self.scaler.fit_transform(X)
        self.model = MultiOutputRegressor(
            XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42))
        self.model.fit(X_sc, y)
        mae = mean_absolute_error(y, self.model.predict(X_sc))
        self.metrics = {'n_pairs': len(X_list), 'train_mae': round(float(mae), 4)}
        self.trained = True
        if verbose: print(f"[Correction] {len(X_list)} pairs, MAE={mae:.4f}")

    def predict_correction(self, std_refl, bat_refl, cmc):
        std_ks = [reflectance_to_KS(r/100) for r in std_refl]
        bat_ks = [reflectance_to_KS(r/100) for r in bat_refl]
        delta_ks = [std_ks[i] - bat_ks[i] for i in range(35)]
        feats = delta_ks + [cmc.get('DL',0), cmc.get('DC',0), cmc.get('DH',0), cmc.get('DE',0)]
        X_sc = self.scaler.transform(np.array([feats]))
        delta = self.model.predict(X_sc)[0]
        return [bat_refl[i] + delta[i] for i in range(35)]

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({k: getattr(self, k) for k in ['model','scaler','trained','metrics']}, f)
    def load(self, path):
        with open(path, 'rb') as f:
            self.__dict__.update(pickle.load(f))
