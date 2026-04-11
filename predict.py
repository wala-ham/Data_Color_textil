#!/usr/bin/env python3
"""
ColorAI — Predict recipes & corrections
Usage:
  # From QTX file (predict recipe for each standard):
  python predict.py --qtx-file measured.QTX

  # From L*a*b* values directly:
  python predict.py --lab 45.2 12.3 -8.7

  # From QTX with correction (batch didn't match):
  python predict.py --qtx-file measured.QTX --correct --standard-index 0 --batch-index 0

  # Specify colorant set:
  python predict.py --lab 65 -5 15 --colorantset "Corafix Reactif 60"
"""

import argparse
import os
import sys
import json
import math

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.qtx_parser import parse_qtx, reflectance_to_KS, xyz_to_lab, delta_e_cmc
from models.engine_v2 import RecipePredictor, CorrectionPredictor


def spectrum_from_reflectance(refl_pct: list, start_wl=360, step=10) -> dict:
    """Convert reflectance list (%) to spectrum dict (fraction)."""
    return {start_wl + i * step: r / 100.0 for i, r in enumerate(refl_pct)}


def lab_from_reflectance(refl_pct: list):
    """Approximate L*a*b* from reflectance using simple integration (D65/10°)."""
    # Simplified — for production, use colour-science library
    # This is a rough estimate from spectral data
    R = [r / 100.0 for r in refl_pct]
    # Very rough approximation based on visible range
    L = sum(R[4:30]) / 26 * 100  # ~400-660nm
    a = (sum(R[20:26]) - sum(R[8:14])) * 200  # red-green
    b = (sum(R[12:18]) - sum(R[0:6])) * 200   # yellow-blue
    return L, a, b


def print_recipe(recipe: dict, name: str = ""):
    """Pretty-print a recipe prediction."""
    if name:
        print(f"\n{'─' * 50}")
        print(f"  Standard: {name}")
    print(f"{'─' * 50}")
    print(f"  Colorant Set: {recipe['colorantset']} "
          f"(confidence: {recipe['confidence']:.0%})")
    print(f"  Total concentration: {recipe['total_conc']:.4f}%")
    print(f"  {'─' * 46}")
    for i, dye in enumerate(recipe['dyes'], 1):
        bar_len = int(min(30, dye['concentration'] / recipe['total_conc'] * 30)) if recipe['total_conc'] > 0 else 0
        bar = '█' * bar_len + '░' * (30 - bar_len)
        print(f"  {i}. {dye['name'][:35]:37s} {dye['concentration']:8.4f}%  {bar}")
    print(f"{'─' * 50}")


def main():
    parser = argparse.ArgumentParser(description='ColorAI Recipe Prediction')
    parser.add_argument('--model-dir', default='./models', help='Directory with trained models')

    # Input modes
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--qtx-file', help='QTX file with measurements')
    group.add_argument('--lab', nargs=3, type=float, metavar=('L', 'a', 'b'),
                       help='Target L*a*b* values')

    # Options
    parser.add_argument('--colorantset', help='Force colorant set (auto-detect if omitted)')
    parser.add_argument('--liquor-ratio', type=float, default=10.0, help='Liquor ratio (default: 10)')
    parser.add_argument('--correct', action='store_true', help='Run correction mode')
    parser.add_argument('--standard-index', type=int, help='Standard index in QTX for correction')
    parser.add_argument('--batch-index', type=int, help='Batch index to correct')
    parser.add_argument('--max-standards', type=int, default=10, help='Max standards to process from QTX')
    parser.add_argument('--output-json', help='Save results to JSON file')

    args = parser.parse_args()

    # ---- Load models ----
    recipe_model = RecipePredictor()
    model1_path = os.path.join(args.model_dir, 'recipe_model.pkl')
    if not os.path.exists(model1_path):
        print(f"ERROR: Model not found at {model1_path}")
        print(f"Run 'python train.py' first to train the models.")
        sys.exit(1)
    recipe_model.load(model1_path)

    corr_model = CorrectionPredictor()
    model2_path = os.path.join(args.model_dir, 'correction_model.pkl')
    has_corr = os.path.exists(model2_path)
    if has_corr:
        corr_model.load(model2_path)

    results = []

    # ---- Mode 1: QTX file ----
    if args.qtx_file:
        if not os.path.exists(args.qtx_file):
            print(f"ERROR: File not found: {args.qtx_file}")
            sys.exit(1)

        standards = parse_qtx(args.qtx_file)
        print(f"\nLoaded {len(standards)} standards from {args.qtx_file}")

        n_process = min(args.max_standards, len(standards))
        print(f"Processing {n_process} standards...\n")

        for i, std in enumerate(standards[:n_process]):
            name = std['std_name']

            if len(std['std_reflectance']) != 35:
                print(f"[{i}] {name}: No reflectance data, skipping")
                continue

            spectrum = spectrum_from_reflectance(std['std_reflectance'])

            # Compute L*a*b* from XYZ
            if std['std_X'] and std['std_Y'] and std['std_Z']:
                L, a, b = xyz_to_lab(std['std_X'], std['std_Y'], std['std_Z'])
            else:
                L, a, b = lab_from_reflectance(std['std_reflectance'])

            recipe = recipe_model.predict(
                spectrum, L, a, b,
                liquor_ratio=args.liquor_ratio,
                colorantset=args.colorantset
            )
            print_recipe(recipe, name=name)

            result = {
                'standard': name,
                'target_Lab': [round(L, 2), round(a, 2), round(b, 2)],
                'recipe': recipe,
            }

            # If batches exist, compute delta E for each
            if std['batches']:
                result['batches'] = []
                for bi, bat in enumerate(std['batches']):
                    if bat['bat_L'] is not None and bat['cmc_DE'] is not None:
                        result['batches'].append({
                            'name': bat['bat_name'],
                            'Lab': [bat['bat_L'], bat['bat_a'], bat['bat_b']],
                            'delta_E': bat['cmc_DE'],
                            'verdict': bat['cmc_PFDesc'],
                        })
                        print(f"    Batch {bi}: '{bat['bat_name']}' "
                              f"ΔE={bat['cmc_DE']:.3f} [{bat['cmc_PFDesc']}]")

            # Correction mode
            if args.correct and has_corr and std['batches']:
                bi = args.batch_index if args.batch_index is not None else len(std['batches']) - 1
                if bi < len(std['batches']):
                    bat = std['batches'][bi]
                    if len(bat['bat_reflectance']) == 35:
                        cmc = {
                            'DL': bat['cmc_DL'] or 0,
                            'DC': bat['cmc_DC'] or 0,
                            'DH': bat['cmc_DH'] or 0,
                            'DE': bat['cmc_DE'] or 0,
                        }
                        corrected = corr_model.predict_correction(
                            std['std_reflectance'], bat['bat_reflectance'], cmc
                        )
                        print(f"    → Correction predicted for batch {bi}")
                        result['correction'] = {
                            'from_batch': bi,
                            'predicted_reflectance': [round(v, 4) for v in corrected],
                        }

            results.append(result)

    # ---- Mode 2: Direct L*a*b* ----
    elif args.lab:
        L, a, b = args.lab
        print(f"\nTarget: L*={L}, a*={a}, b*={b}")

        # Create a synthetic spectrum from L*a*b* (rough approximation)
        # For accurate results, provide a QTX file with real spectral data
        print("[NOTE] Using approximate spectrum from L*a*b*. "
              "For best results, provide a QTX file with measured spectrum.\n")

        # Generate rough spectrum
        spectrum = {}
        for wl in range(360, 710, 10):
            # Very rough — flat spectrum adjusted by L
            base_R = (L / 100) ** 2
            spectrum[wl] = max(0.01, min(0.99, base_R))

        recipe = recipe_model.predict(
            spectrum, L, a, b,
            liquor_ratio=args.liquor_ratio,
            colorantset=args.colorantset
        )
        print_recipe(recipe, name=f"L*={L} a*={a} b*={b}")
        results.append({
            'target_Lab': [L, a, b],
            'recipe': recipe,
            'note': 'Approximate spectrum used. Provide QTX for accurate results.'
        })

    # ---- Save JSON output ----
    if args.output_json:
        with open(args.output_json, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to {args.output_json}")


if __name__ == '__main__':
    main()
