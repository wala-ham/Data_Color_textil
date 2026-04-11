"""
ColorAI — Kubelka-Munk Simulator + Genetic Algorithm Optimizer
Uses real K/S calibration data to simulate dye mixtures and optimize concentrations.
"""

import json
import math
import random
import numpy as np
from typing import Dict, List, Tuple, Optional


WAVELENGTHS = list(range(360, 700, 10))  # 34 points


def reflectance_to_ks(R):
    """Reflectance (fraction) → K/S"""
    R = max(0.001, min(0.999, R))
    return ((1 - R) ** 2) / (2 * R)


def ks_to_reflectance(ks):
    """K/S → Reflectance (fraction)"""
    ks = max(0.001, ks)
    return 1 + ks - math.sqrt(ks * ks + 2 * ks)


def xyz_to_lab(X, Y, Z):
    Xn, Yn, Zn = 95.047, 100.0, 108.883
    def f(t): return t ** (1/3) if t > 0.008856 else 7.787 * t + 16/116
    L = 116 * f(Y / Yn) - 16
    a = 500 * (f(X / Xn) - f(Y / Yn))
    b = 200 * (f(Y / Yn) - f(Z / Zn))
    return L, a, b


def delta_e_cie76(L1, a1, b1, L2, a2, b2):
    """Simple CIE76 ΔE — fast for GA fitness."""
    return math.sqrt((L1 - L2)**2 + (a1 - a2)**2 + (b1 - b2)**2)


# D65/10° observer color matching functions (simplified, key wavelengths)
# Full tables at 10nm intervals from 360-690nm
CMF_D65_10 = {
    360: (0.0004, 0.0000, 0.0017), 370: (0.0045, 0.0001, 0.0210),
    380: (0.0304, 0.0008, 0.1514), 390: (0.0890, 0.0021, 0.4508),
    400: (0.2066, 0.0087, 1.0515), 410: (0.3713, 0.0195, 1.9022),
    420: (0.5313, 0.0396, 2.7845), 430: (0.6245, 0.0621, 3.1780),
    440: (0.5765, 0.0895, 2.9196), 450: (0.4342, 0.1282, 2.2311),
    460: (0.2839, 0.1852, 1.5447), 470: (0.1570, 0.2536, 0.8875),
    480: (0.0692, 0.3391, 0.4597), 490: (0.0240, 0.4608, 0.2236),
    500: (0.0045, 0.6067, 0.1117), 510: (0.0294, 0.7618, 0.0572),
    520: (0.1058, 0.9130, 0.0275), 530: (0.2376, 1.0146, 0.0119),
    540: (0.4073, 1.0789, 0.0040), 550: (0.6026, 1.0742, 0.0000),
    560: (0.7932, 1.0173, 0.0000), 570: (0.9620, 0.9163, 0.0000),
    580: (1.0548, 0.7862, 0.0000), 590: (1.0515, 0.6475, 0.0000),
    600: (0.9544, 0.5049, 0.0000), 610: (0.7912, 0.3711, 0.0000),
    620: (0.6046, 0.2564, 0.0000), 630: (0.4185, 0.1602, 0.0000),
    640: (0.2685, 0.0953, 0.0000), 650: (0.1593, 0.0539, 0.0000),
    660: (0.0874, 0.0286, 0.0000), 670: (0.0468, 0.0150, 0.0000),
    680: (0.0227, 0.0072, 0.0000), 690: (0.0114, 0.0035, 0.0000),
}


def spectrum_to_lab(spectrum_R: Dict[int, float]) -> Tuple[float, float, float]:
    """Convert reflectance spectrum to L*a*b* using D65/10°.
    Normalizes each channel against the D65 white point so that
    a perfect white reflector gives L=100, a=0, b=0.
    """
    X, Y, Z = 0.0, 0.0, 0.0
    Xw, Yw, Zw = 0.0, 0.0, 0.0
    for wl in WAVELENGTHS:
        R = spectrum_R.get(wl, 0.5)
        if wl in CMF_D65_10:
            xbar, ybar, zbar = CMF_D65_10[wl]
            X += R * xbar * 10
            Y += R * ybar * 10
            Z += R * zbar * 10
            Xw += xbar * 10  # white reference (R=1 everywhere)
            Yw += ybar * 10
            Zw += zbar * 10
    # Normalize each channel so white reflector maps to D65 white point (95.047, 100, 108.883)
    if Xw > 0 and Yw > 0 and Zw > 0:
        X = X / Xw * 95.047
        Y = Y / Yw * 100.0
        Z = Z / Zw * 108.883
    return xyz_to_lab(X, Y, Z)


class KSSimulator:
    """Kubelka-Munk spectral simulator using calibration K/S tables."""

    def __init__(self, ks_tables_path: str = None):
        self.dyes = {}  # {product_name: {wl: unit_ks}}
        self.substrate_ks = {}  # {wl: ks}
        self.loaded = False

        if ks_tables_path:
            self.load(ks_tables_path)

    def load(self, path: str):
        with open(path) as f:
            data = json.load(f)

        for key, entry in data.items():
            pname = entry['product_name']
            self.dyes[pname] = {
                int(wl): v for wl, v in entry['unit_ks'].items()
            }
            # Use substrate from any entry (they share the same substrate)
            if not self.substrate_ks and 'substrate_ks' in entry:
                self.substrate_ks = {
                    int(wl): v for wl, v in entry['substrate_ks'].items()
                }

        self.loaded = True

    def simulate(self, recipe: Dict[str, float]) -> Dict[int, float]:
        """
        Simulate reflectance spectrum from a dye recipe.

        Args:
            recipe: {dye_name: concentration_%}

        Returns:
            {wavelength: reflectance_fraction}
        """
        spectrum = {}
        for wl in WAVELENGTHS:
            ks = self.substrate_ks.get(wl, 0.5)
            for dye_name, conc in recipe.items():
                if dye_name in self.dyes:
                    ks += conc * self.dyes[dye_name].get(wl, 0)
            ks = max(0.001, ks)
            spectrum[wl] = ks_to_reflectance(ks)
        return spectrum

    def simulate_lab(self, recipe: Dict[str, float]) -> Tuple[float, float, float]:
        """Simulate L*a*b* from recipe."""
        spectrum = self.simulate(recipe)
        return spectrum_to_lab(spectrum)

    def compute_delta_e(self, recipe: Dict[str, float],
                        target_L: float, target_a: float, target_b: float) -> float:
        """Compute ΔE between simulated recipe and target."""
        L, a, b = self.simulate_lab(recipe)
        return delta_e_cie76(L, a, b, target_L, target_a, target_b)

    @property
    def available_dyes(self) -> List[str]:
        return list(self.dyes.keys())


class SmartGA:
    """
    Genetic Algorithm optimized for 3-dye textile recipes.
    Uses KSSimulator for physically accurate fitness evaluation.
    """

    def __init__(self, simulator: KSSimulator):
        self.sim = simulator

    def optimize(self,
                 target_spectrum: Dict[int, float],
                 target_Lab: Tuple[float, float, float],
                 dye_names: List[str],
                 initial_concs: Optional[List[float]] = None,
                 generations: int = 150,
                 pop_size: int = 80,
                 mutation_rate: float = 0.2,
                 conc_min: float = 0.001,
                 conc_max: float = 4.0) -> Dict:
        """
        Optimize dye concentrations to minimize ΔE.

        Args:
            target_spectrum: target reflectance {wl: R_fraction}
            target_Lab: (L*, a*, b*) target
            dye_names: list of dye names to optimize
            initial_concs: starting concentrations (from XGBoost)
            generations: number of GA generations
            pop_size: population size
            mutation_rate: probability of mutation per gene
            conc_min/max: concentration bounds

        Returns:
            Dict with optimized recipe and metadata
        """
        n_dyes = len(dye_names)
        target_L, target_a, target_b = target_Lab

        # Also compute target K/S for spectral fitness
        target_ks = {wl: reflectance_to_ks(target_spectrum.get(wl, 0.5)) for wl in WAVELENGTHS}

        # Initialize population
        population = []
        for _ in range(pop_size):
            if initial_concs:
                # Seed around XGBoost prediction
                ind = [max(conc_min, min(conc_max, c * random.uniform(0.3, 2.5)))
                       for c in initial_concs]
            else:
                ind = [random.uniform(conc_min, min(1.0, conc_max)) for _ in range(n_dyes)]
            population.append(ind)

        # Ensure initial prediction is in population
        if initial_concs:
            population[0] = list(initial_concs)

        def fitness(concs):
            """Combined fitness: ΔE + spectral RMS error."""
            recipe = {dye_names[i]: concs[i] for i in range(n_dyes)}
            sim_spectrum = self.sim.simulate(recipe)
            sim_L, sim_a, sim_b = spectrum_to_lab(sim_spectrum)

            # ΔE component (main)
            de = delta_e_cie76(sim_L, sim_a, sim_b, target_L, target_a, target_b)

            # Spectral RMS component (secondary)
            rms = 0
            n = 0
            for wl in WAVELENGTHS:
                if wl in target_spectrum:
                    diff = sim_spectrum.get(wl, 0) - target_spectrum[wl]
                    rms += diff * diff
                    n += 1
            rms = math.sqrt(rms / max(n, 1)) * 100  # Scale to %

            return de + rms * 0.5  # Weight: ΔE is primary

        # Track best
        best_fitness = float('inf')
        best_individual = initial_concs or [0.1] * n_dyes
        history = []

        for gen in range(generations):
            fitnesses = [fitness(ind) for ind in population]

            # Update best
            gen_best = min(range(pop_size), key=lambda i: fitnesses[i])
            if fitnesses[gen_best] < best_fitness:
                best_fitness = fitnesses[gen_best]
                best_individual = list(population[gen_best])

            if gen % 25 == 0:
                history.append({'gen': gen, 'fitness': round(best_fitness, 4)})

            # Selection (tournament, size 3)
            new_pop = [list(best_individual)]  # Elitism
            for _ in range(pop_size - 1):
                candidates = random.sample(range(pop_size), 3)
                winner = min(candidates, key=lambda i: fitnesses[i])
                new_pop.append(list(population[winner]))

            # Crossover (BLX-α blend)
            for i in range(1, pop_size - 1, 2):
                if random.random() < 0.8 and i + 1 < pop_size:
                    alpha = 0.5
                    for j in range(n_dyes):
                        p1, p2 = new_pop[i][j], new_pop[i + 1][j]
                        low = min(p1, p2) - alpha * abs(p1 - p2)
                        high = max(p1, p2) + alpha * abs(p1 - p2)
                        new_pop[i][j] = max(conc_min, min(conc_max, random.uniform(low, high)))
                        new_pop[i + 1][j] = max(conc_min, min(conc_max, random.uniform(low, high)))

            # Mutation (adaptive: decreases over generations)
            adaptive_rate = mutation_rate * (1 - gen / generations * 0.7)
            for i in range(1, pop_size):
                for j in range(n_dyes):
                    if random.random() < adaptive_rate:
                        sigma = new_pop[i][j] * 0.15 * (1 - gen / generations)
                        new_pop[i][j] = max(conc_min, min(conc_max,
                            new_pop[i][j] + random.gauss(0, max(sigma, 0.001))))

            population = new_pop

        # Final evaluation
        final_recipe = {dye_names[i]: best_individual[i] for i in range(n_dyes)}
        sim_spectrum = self.sim.simulate(final_recipe)
        sim_L, sim_a, sim_b = spectrum_to_lab(sim_spectrum)
        final_de = delta_e_cie76(sim_L, sim_a, sim_b, target_L, target_a, target_b)

        return {
            'dyes': [{'name': dye_names[i], 'concentration': round(best_individual[i], 4)}
                     for i in range(n_dyes)],
            'total_conc': round(sum(best_individual), 4),
            'simulated_Lab': [round(sim_L, 2), round(sim_a, 2), round(sim_b, 2)],
            'target_Lab': [round(target_L, 2), round(target_a, 2), round(target_b, 2)],
            'delta_e': round(final_de, 3),
            'generations': generations,
            'final_fitness': round(best_fitness, 4),
            'history': history,
            'simulated_spectrum': {wl: round(v, 6) for wl, v in sim_spectrum.items()},
        }


def full_pipeline(target_spectrum: Dict[int, float],
                  target_Lab: Tuple[float, float, float],
                  ks_tables_path: str,
                  dye_names: List[str] = None,
                  xgboost_concs: List[float] = None,
                  generations: int = 150,
                  pop_size: int = 80) -> Dict:
    """
    Complete pipeline: XGBoost initial → K/S simulation → GA optimization.

    Args:
        target_spectrum: measured reflectance from DC500
        target_Lab: L*a*b* from DC500
        ks_tables_path: path to ks_tables_v2.json
        dye_names: which dyes to use (default: standard trio)
        xgboost_concs: initial XGBoost prediction (optional)
        generations: GA generations
        pop_size: GA population

    Returns:
        Optimized recipe with simulated spectrum and ΔE
    """
    sim = KSSimulator(ks_tables_path)

    if dye_names is None:
        dye_names = ['Corafix Blue MERS 150%', 'Corafix Red ME4B 150%', 'Corafix Yellow GD-3R']

    # Filter to available dyes
    available = [d for d in dye_names if d in sim.dyes]
    if not available:
        return {'error': f'No K/S data for: {dye_names}', 'available': sim.available_dyes}

    ga = SmartGA(sim)
    result = ga.optimize(
        target_spectrum, target_Lab, available,
        initial_concs=xgboost_concs,
        generations=generations,
        pop_size=pop_size,
    )

    return result
