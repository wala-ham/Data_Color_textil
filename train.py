#!/usr/bin/env python3
"""
ColorAI — Train all models
Usage: python train.py [--data-dir ./data] [--qtx-file ./data/test1.QTX]
"""

import argparse
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.db_connector import DatacolorDB
from utils.qtx_parser import parse_qtx
from models.engine_v2 import RecipePredictor, CorrectionPredictor


def main():
    parser = argparse.ArgumentParser(description='Train ColorAI models')
    parser.add_argument('--data-dir', default='./data', help='Directory with CSV exports')
    parser.add_argument('--qtx-file', default='./data/test1.QTX', help='QTX measurement file')
    parser.add_argument('--output-dir', default='./models', help='Directory to save models')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # ---- Load DB data ----
    print("\n" + "=" * 60)
    print("STEP 1: Loading database exports...")
    print("=" * 60)
    db = DatacolorDB(args.data_dir)
    db.load_all()

    records = db.get_recipe_dataset()
    complete = [r for r in records if 'spectrum' in r and 'target_L' in r]
    print(f"Complete recipe records: {len(complete)}/{len(records)}")

    # ---- Load QTX data ----
    print("\n" + "=" * 60)
    print("STEP 2: Loading QTX measurements...")
    print("=" * 60)
    if os.path.exists(args.qtx_file):
        qtx_standards = parse_qtx(args.qtx_file)
        total_batches = sum(len(s['batches']) for s in qtx_standards)
        multi = sum(1 for s in qtx_standards if len(s['batches']) > 1)
        print(f"QTX: {len(qtx_standards)} standards, {total_batches} batches, "
              f"{multi} with corrections")
    else:
        print(f"[WARNING] QTX file not found: {args.qtx_file}")
        qtx_standards = []

    # ---- Train Model 1: Recipe Predictor ----
    print("\n" + "=" * 60)
    print("STEP 3: Training Recipe Predictor (Model 1)...")
    print("=" * 60)
    recipe_model = RecipePredictor()
    recipe_model.train(complete, verbose=True)
    model1_path = os.path.join(args.output_dir, 'recipe_model.pkl')
    recipe_model.save(model1_path)

    # ---- Train Model 2: Correction Predictor ----
    print("\n" + "=" * 60)
    print("STEP 4: Training Correction Predictor (Model 2)...")
    print("=" * 60)
    corr_model = CorrectionPredictor()
    if qtx_standards:
        corr_model.train(qtx_standards, verbose=True)
        model2_path = os.path.join(args.output_dir, 'correction_model.pkl')
        corr_model.save(model2_path)

    # ---- Save summary ----
    summary = {
        'db_recipes': len(complete),
        'qtx_standards': len(qtx_standards),
        'model1_metrics': recipe_model.metrics,
        'model2_metrics': corr_model.metrics if corr_model.trained else {},
    }
    summary_path = os.path.join(args.output_dir, 'training_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("ALL MODELS TRAINED SUCCESSFULLY")
    print("=" * 60)
    print(f"  Recipe model:     {model1_path}")
    if corr_model.trained:
        print(f"  Correction model: {model2_path}")
    print(f"  Summary:          {summary_path}")
    print(f"\nRun predictions with: python predict.py --help")


if __name__ == '__main__':
    main()
