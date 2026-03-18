"""
ColorAI — Database Connector
Loads recipe and spectral data from Datacolor dci_itm.db (SQL Anywhere)
or from pre-exported CSV files.
"""

import csv
import os
from collections import defaultdict
from typing import Dict, List, Tuple, Optional


class DatacolorDB:
    """Interface to Datacolor TOOLS database (CSV export mode)."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.recipes = {}
        self.color_recipes = {}
        self.cr_lines = defaultdict(list)
        self.products = {}
        self.calibrations = {}
        self.qualities = {}
        self.affinities = {}
        self.spectra = defaultdict(dict)
        self.lab_values = {}
        self.standards = {}

    def load_all(self):
        """Load all CSV files exported from SQL Anywhere."""
        self._load_recipes()
        self._load_color_recipes()
        self._load_products()
        self._load_calibrations()
        self._load_qualities()
        self._load_affinities()
        self._load_spectra()
        self._load_lab()
        self._load_standards()

        print(f"[DB] Loaded: {len(self.recipes)} recipes, "
              f"{len(self.products)} products, "
              f"{len(self.spectra)} spectra, "
              f"{len(self.calibrations)} calibrations")

    def _read_csv(self, filename):
        path = os.path.join(self.data_dir, filename)
        if not os.path.exists(path):
            print(f"[DB] WARNING: {filename} not found, skipping")
            return []
        with open(path, 'r', encoding='utf-8-sig') as f:
            return list(csv.DictReader(f, delimiter=';', quotechar='"'))

    def _clean(self, val):
        return val.strip('"').strip() if val else ''

    def _load_recipes(self):
        for row in self._read_csv('request_2.csv'):
            rid = self._clean(row.get('Recipe_ID', ''))
            self.recipes[rid] = {k: self._clean(row[k]) for k in row}

    def _load_color_recipes(self):
        for row in self._read_csv('request_1.csv'):
            ak = self._clean(row.get('ColorRecipe_AK', ''))
            rid = self._clean(row.get('Recipe_ID', ''))
            if ak not in self.color_recipes:
                self.color_recipes[ak] = {
                    'recipe_id': rid,
                    'colorantset_id': self._clean(row.get('ColorantSet_ID', '')),
                    'liquor_ratio': self._clean(row.get('LiquorRatioOrPickUp', '')),
                    'yield': self._clean(row.get('Yield', '')),
                    'dye_process_id': self._clean(row.get('DyeProcess_ID', '')),
                    'unit_id': self._clean(row.get('Unit_ID', '')),
                }
            self.cr_lines[ak].append({
                'line_number': int(self._clean(row.get('LineNumber', '0'))),
                'product_id': self._clean(row.get('Product_ID', '')),
                'product_name': self._clean(row.get('Product_Name', '')),
                'product_type': self._clean(row.get('ProductType', '')),
                'conc100': float(self._clean(row.get('conc100', '0')) or 0),
            })

    def _load_products(self):
        for row in self._read_csv('request_4.csv'):
            pid = self._clean(row.get('Product_ID', ''))
            self.products[pid] = {
                'name': self._clean(row.get('Product_Name', '')),
                'type': self._clean(row.get('ProductType', '')),
                'dye_class': self._clean(row.get('DyeClass_Name', '')),
                'color_index': self._clean(row.get('ColorIndex', '')),
            }

    def _load_calibrations(self):
        for row in self._read_csv('request_6.csv'):
            key = (self._clean(row.get('ColorantSet_ID', '')),
                   self._clean(row.get('Product_ID', '')))
            self.calibrations[key] = {
                'min_conc': float(self._clean(row.get('MinConc', '0')) or 0),
                'max_conc': float(self._clean(row.get('MaxConc', '0')) or 0),
                'strength': float(self._clean(row.get('Calibration_Strength', '0')) or 0),
            }

    def _load_qualities(self):
        for row in self._read_csv('request_3.csv'):
            qid = self._clean(row.get('Quality_ID', ''))
            self.qualities[qid] = {
                'name': self._clean(row.get('Quality_Name', '')),
                'affinity_id': self._clean(row.get('Affinity_ID', '')),
            }

    def _load_affinities(self):
        for row in self._read_csv('request_9.csv'):
            aid = self._clean(row.get('Affinity_ID', ''))
            if aid not in self.affinities:
                self.affinities[aid] = []
            self.affinities[aid].append({
                'fiber': self._clean(row.get('Fiber_Name', '')),
                'part': float(self._clean(row.get('FiberPart', '0')) or 0),
            })

    def _load_spectra(self):
        for row in self._read_csv('request_A.csv'):
            mid = self._clean(row.get('MeasId', ''))
            wl = int(self._clean(row.get('Wavelength', '0')))
            val = float(self._clean(row.get('SpectrumValue', '0')))
            self.spectra[mid][wl] = val

    def _load_lab(self):
        for row in self._read_csv('request_B.csv'):
            mid = self._clean(row.get('MeasId', ''))
            ill = self._clean(row.get('IlluminantName', ''))
            if ill == 'D65':
                self.lab_values[mid] = {
                    'L': float(self._clean(row.get('L', '0'))),
                    'a': float(self._clean(row.get('a', '0'))),
                    'b': float(self._clean(row.get('b', '0'))),
                }

    def _load_standards(self):
        for row in self._read_csv('request_10.csv'):
            sid = self._clean(row.get('SampleId', ''))
            self.standards[sid] = {
                'name': self._clean(row.get('sample_name', '')),
                'guid': self._clean(row.get('GUID', '')),
            }

    def get_recipe_dataset(self) -> List[Dict]:
        """Build complete recipe records for ML training."""
        wavelengths = list(range(360, 710, 10))
        records = []

        for ak, cr in self.color_recipes.items():
            rid = cr['recipe_id']
            rctx = self.recipes.get(rid, {})
            if not rctx:
                continue

            sample_id = rctx.get('colortype_sample_id', '')
            qid = rctx.get('Quality_ID', '')
            quality = self.qualities.get(qid, {})
            aff_id = quality.get('affinity_id', '')
            aff = self.affinities.get(aff_id, [])

            lines = sorted(self.cr_lines[ak], key=lambda x: x['line_number'])
            dyes = sorted([l for l in lines if l['product_type'] == '1' and l['conc100'] > 0],
                          key=lambda x: -x['conc100'])
            if not dyes:
                continue

            rec = {
                'recipe_id': rid,
                'colortype_name': rctx.get('ColorType_Name', ''),
                'sample_id': sample_id,
                'colorantset': cr['colorantset_id'],
                'quality': quality.get('name', ''),
                'fiber': aff[0]['fiber'] if aff else '',
                'fiber_pct': aff[0]['part'] if aff else '',
                'liquor_ratio': cr['liquor_ratio'],
                'num_dyes': len(dyes),
                'total_conc': round(sum(l['conc100'] for l in dyes), 6),
            }

            # L*a*b*
            if sample_id in self.lab_values:
                lab = self.lab_values[sample_id]
                rec['target_L'] = lab['L']
                rec['target_a'] = lab['a']
                rec['target_b'] = lab['b']

            # Spectrum
            if sample_id in self.spectra:
                sp = self.spectra[sample_id]
                rec['spectrum'] = {wl: sp.get(wl, 0) for wl in wavelengths}

            # Dyes (up to 4)
            for i in range(4):
                if i < len(dyes):
                    d = dyes[i]
                    prod = self.products.get(d['product_id'], {})
                    cal = self.calibrations.get((cr['colorantset_id'], d['product_id']), {})
                    rec[f'dye{i+1}'] = {
                        'name': d['product_name'],
                        'conc': d['conc100'],
                        'class': prod.get('dye_class', ''),
                        'cal_max': cal.get('max_conc', 0),
                    }

            records.append(rec)

        return records
