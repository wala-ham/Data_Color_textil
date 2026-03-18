#!/usr/bin/env python3
"""
ColorAI — FULL PIPELINE TEST
Tests: XGBoost prediction → K/S Simulation → GA Optimization
Validates against real recipes from the database.
"""

import sys, os, json, csv, time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.engine_v2 import RecipePredictor, SimilaritySearch, WAVELENGTHS_DB
from models.simulator import KSSimulator, SmartGA, full_pipeline, spectrum_to_lab, delta_e_cie76
from utils.qtx_parser import parse_qtx, xyz_to_lab

KS_PATH = os.path.join(os.path.dirname(__file__), 'data', 'ks_tables_v2.json')
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'recipe_model.pkl')
SIM_PATH = os.path.join(os.path.dirname(__file__), 'models', 'similarity_model.pkl')
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')


def load_test_data():
    """Load spectra and L*a*b* for test samples."""
    spectra = defaultdict(dict)
    with open(os.path.join(DATA_DIR, 'request_A.csv'), 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f, delimiter=';', quotechar='"'):
            mid = row['MeasId'].strip('"')
            wl_s, val_s = row['Wavelength'].strip('"'), row['SpectrumValue'].strip('"')
            if wl_s and val_s:
                try: spectra[mid][int(wl_s)] = float(val_s)
                except: pass

    lab = {}
    with open(os.path.join(DATA_DIR, 'request_B.csv'), 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f, delimiter=';', quotechar='"'):
            mid = row['MeasId'].strip('"')
            if row.get('IlluminantName', '').strip('"') == 'D65':
                lab[mid] = {'L': float(row['L'].strip('"')), 'a': float(row['a'].strip('"')), 'b': float(row['b'].strip('"'))}

    recipes_ctx = {}
    with open(os.path.join(DATA_DIR, 'request_2.csv'), 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f, delimiter=';', quotechar='"'):
            rid = row['Recipe_ID'].strip('"')
            recipes_ctx[rid] = {
                'name': row['ColorType_Name'].strip('"'),
                'sid': row['colortype_sample_id'].strip('"'),
                'quality': row['Quality_Name'].strip('"'),
                'cs': row.get('Quality_ID', '').strip('"'),
            }

    real_recipes = defaultdict(list)
    with open(os.path.join(DATA_DIR, 'request_1.csv'), 'r', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f, delimiter=';', quotechar='"'):
            cs = row['ColorantSet_ID'].strip('"')
            if cs != 'Corafix Reactif 60': continue
            rid = row['Recipe_ID'].strip('"')
            ptype = row['ProductType'].strip('"')
            conc = float(row['conc100'].strip('"') or 0)
            if ptype == '1' and conc > 0:
                real_recipes[rid].append({
                    'name': row['Product_Name'].strip('"'),
                    'conc': conc,
                })

    return spectra, lab, recipes_ctx, real_recipes


def main():
    print("=" * 70)
    print("  ColorAI — FULL PIPELINE VALIDATION")
    print("  XGBoost → K/S Simulator → Genetic Algorithm")
    print("=" * 70)

    # Load models
    print("\n[1] Loading models...")
    rp = RecipePredictor()
    rp.load(MODEL_PATH)
    print(f"    ✓ XGBoost predictor ({len(rp.set_models)} sets)")

    sim = KSSimulator(KS_PATH)
    print(f"    ✓ K/S simulator ({len(sim.dyes)} dyes)")
    print(f"    Available: {', '.join(sim.available_dyes)}")

    ss = SimilaritySearch()
    if os.path.exists(SIM_PATH):
        ss.load(SIM_PATH)
        print(f"    ✓ KNN similarity ({len(ss.records)} recipes)")

    # Load test data
    print("\n[2] Loading test data...")
    spectra, lab, recipes_ctx, real_recipes = load_test_data()

    # Select test cases: Corafix Reactif 60 recipes using the standard trio
    trio = {'Corafix Blue MERS 150%', 'Corafix Red ME4B 150%', 'Corafix Yellow GD-3R'}
    test_cases = []
    for rid, dyes in real_recipes.items():
        dye_names = {d['name'] for d in dyes}
        if dye_names == trio:  # Only standard trio
            ctx = recipes_ctx.get(rid, {})
            sid = ctx.get('sid', '')
            if sid in spectra and sid in lab:
                test_cases.append({
                    'name': ctx['name'],
                    'rid': rid,
                    'sid': sid,
                    'real_dyes': {d['name']: d['conc'] for d in dyes},
                    'real_total': sum(d['conc'] for d in dyes),
                    'spectrum': spectra[sid],
                    'Lab': (lab[sid]['L'], lab[sid]['a'], lab[sid]['b']),
                })

    print(f"    ✓ {len(test_cases)} test cases (Corafix Reactif 60, standard trio)")

    # Run pipeline on each test case
    print(f"\n[3] Running full pipeline on {min(20, len(test_cases))} samples...")
    print(f"\n{'Name':25s} {'Real%':>7s} {'XGB%':>7s} {'GA%':>7s} {'XGB_ΔE':>7s} {'GA_ΔE':>7s} {'Time':>6s}")
    print("─" * 70)

    results = []
    for tc in test_cases[:20]:
        sp = {wl: tc['spectrum'].get(wl, 0) for wl in WAVELENGTHS_DB}
        L, a, b = tc['Lab']

        t0 = time.time()

        # Step 1: XGBoost
        xgb_pred = rp.predict(sp, L, a, b, liquor_ratio=10.0)
        xgb_concs = {}
        for d in xgb_pred['dyes']:
            if d['name'] in trio:
                xgb_concs[d['name']] = d['concentration']

        # XGBoost ΔE (simulated)
        xgb_de = sim.compute_delta_e(xgb_concs, L, a, b)

        # Step 2: GA optimization
        dye_list = list(trio)
        init_concs = [xgb_concs.get(d, 0.05) for d in dye_list]

        ga = SmartGA(sim)
        ga_result = ga.optimize(
            tc['spectrum'], tc['Lab'], dye_list,
            initial_concs=init_concs,
            generations=100, pop_size=60,
        )

        ga_de = ga_result['delta_e']
        ga_concs = {d['name']: d['concentration'] for d in ga_result['dyes']}

        elapsed = time.time() - t0

        # Print comparison
        real_total = tc['real_total']
        xgb_total = sum(xgb_concs.values())
        ga_total = ga_result['total_conc']

        print(f"{tc['name'][:25]:25s} {real_total:6.3f}% {xgb_total:6.3f}% {ga_total:6.3f}% "
              f"{xgb_de:6.2f}  {ga_de:6.2f}  {elapsed:5.2f}s")

        results.append({
            'name': tc['name'],
            'real': tc['real_dyes'],
            'xgb': xgb_concs,
            'ga': ga_concs,
            'xgb_de': xgb_de,
            'ga_de': ga_de,
            'real_total': real_total,
            'xgb_total': xgb_total,
            'ga_total': ga_total,
            'time': elapsed,
        })

    # Summary statistics
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    xgb_des = [r['xgb_de'] for r in results]
    ga_des = [r['ga_de'] for r in results]
    xgb_errs = [abs(r['xgb_total'] - r['real_total']) for r in results]
    ga_errs = [abs(r['ga_total'] - r['real_total']) for r in results]
    times = [r['time'] for r in results]

    import numpy as np
    print(f"\n  {'Metric':35s} {'XGBoost':>12s} {'GA Optimized':>12s}")
    print(f"  {'─'*60}")
    print(f"  {'Simulated ΔE (mean)':35s} {np.mean(xgb_des):11.2f}  {np.mean(ga_des):11.2f}")
    print(f"  {'Simulated ΔE (median)':35s} {np.median(xgb_des):11.2f}  {np.median(ga_des):11.2f}")
    print(f"  {'Simulated ΔE (P90)':35s} {np.percentile(xgb_des, 90):11.2f}  {np.percentile(ga_des, 90):11.2f}")
    print(f"  {'Total conc error vs real (mean)':35s} {np.mean(xgb_errs):10.4f}% {np.mean(ga_errs):10.4f}%")
    print(f"  {'Total conc error vs real (median)':35s} {np.median(xgb_errs):10.4f}% {np.median(ga_errs):10.4f}%")
    print(f"  {'Average time per sample':35s} {'—':>12s} {np.mean(times):10.2f}s")

    ga_better = sum(1 for r in results if r['ga_de'] < r['xgb_de'])
    print(f"\n  GA improved over XGBoost: {ga_better}/{len(results)} samples ({ga_better/len(results)*100:.0f}%)")

    # Per-dye analysis
    print(f"\n  Per-dye concentration error (vs real recipe):")
    for dye in sorted(trio):
        xgb_err = [abs(r['xgb'].get(dye, 0) - r['real'].get(dye, 0)) for r in results]
        ga_err = [abs(r['ga'].get(dye, 0) - r['real'].get(dye, 0)) for r in results]
        short = dye.replace('Corafix ', '').replace(' 150%', '')[:20]
        print(f"    {short:22s} XGB MAE={np.mean(xgb_err):.4f}%  GA MAE={np.mean(ga_err):.4f}%")

    # Detailed per-sample output for best and worst
    print(f"\n  BEST GA predictions (lowest ΔE):")
    for r in sorted(results, key=lambda x: x['ga_de'])[:3]:
        print(f"    {r['name']:25s} GA ΔE={r['ga_de']:.2f}")
        for dye in sorted(trio):
            print(f"      {dye.replace('Corafix ','')[:25]:27s} real={r['real'].get(dye,0):.4f}% ga={r['ga'].get(dye,0):.4f}%")

    print(f"\n  WORST GA predictions (highest ΔE):")
    for r in sorted(results, key=lambda x: -x['ga_de'])[:3]:
        print(f"    {r['name']:25s} GA ΔE={r['ga_de']:.2f}")
        for dye in sorted(trio):
            print(f"      {dye.replace('Corafix ','')[:25]:27s} real={r['real'].get(dye,0):.4f}% ga={r['ga'].get(dye,0):.4f}%")

    # Save results
    with open(os.path.join(DATA_DIR, 'validation_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  ✓ Results saved to data/validation_results.json")

    print(f"\n{'='*70}")
    print(f"  Pipeline test complete. {len(results)} samples validated.")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
