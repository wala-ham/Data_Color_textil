#!/usr/bin/env python3
"""
SCRIPT DE MATCHING — fiches_ahiba_complete.csv → base Datacolor
Usage: python match_fiches.py
Place ce fichier dans colorai/ et lance-le après avoir mis à jour les CSV.
"""
import csv
import os
from collections import defaultdict

DATA_DIR = "data"
FABRIC_WEIGHT = 5.0

# Mapping des noms de colorants fiche → base
DYE_MAP = {
    "Corafix Yellow GD-3R": "Yellow GD",
    "Corafix Red ME4B 150%": "Red ME4B",
    "Corafix Blue MERS 150%": "Blue MERS",
    "Corafix Navy GDB": "Navy GDB",
    "Corafix Black GD-NNX": "Black GD",
    "Corafix Rubine GD-N": "Rubine",
    "kemantina Brun L-AGL/GGL": "kemantina Brun",
    "kemantina Rouge L-BWS/BWS": "kemantina Rouge",
    "kemantina Gris LGBN/ CGLL": "kemantina Gris",
    "kemantina Jaune L-SR/GR": "kemantina Jaune",
    "kemantina Bleu LGL300% / BRR": "kemantina Bleu",
}

def load_recipes():
    """Charge les recettes de la base Datacolor"""
    recipes = {}
    with open(os.path.join(DATA_DIR, "request_2.csv"), "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";", quotechar='"'):
            name = row["ColorType_Name"].strip('"').strip()
            rid = row["Recipe_ID"].strip('"')
            sid = row["colortype_sample_id"].strip('"')
            recipes[rid] = {"name": name, "sid": sid}
    return recipes

def load_lab():
    """Charge les L*a*b* D65"""
    lab = {}
    with open(os.path.join(DATA_DIR, "request_B.csv"), "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";", quotechar='"'):
            mid = row["MeasId"].strip('"')
            if row.get("IlluminantName", "").strip('"') == "D65":
                lab[mid] = {
                    "L": float(row["L"].strip('"')),
                    "a": float(row["a"].strip('"')),
                    "b": float(row["b"].strip('"'))
                }
    return lab

def load_recipe_lines():
    """Charge les lignes de recettes (colorants + concentrations)"""
    lines = defaultdict(list)
    with open(os.path.join(DATA_DIR, "request_1.csv"), "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";", quotechar='"'):
            rid = row["Recipe_ID"].strip('"')
            ptype = row["ProductType"].strip('"')
            conc = float(row["conc100"].strip('"') or 0)
            pname = row["Product_Name"].strip('"')
            if ptype == "1" and conc > 0:
                lines[rid].append({"name": pname, "conc": conc})
    return lines

def load_fiches():
    """Charge les fiches Ahiba extraites"""
    fiches = []
    with open(os.path.join(DATA_DIR, "fiches_ahiba_complete.csv"), "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            dyes = []
            for i in range(1, 5):
                name = row.get(f"dye{i}_name", "")
                g = row.get(f"dye{i}_g", "")
                if name and g:
                    dyes.append({"name": name, "g": float(g), "pct": float(g)/FABRIC_WEIGHT*100})
            fiches.append({
                "page": row["page"],
                "client": row["client"],
                "couleur": row["couleur"],
                "teinture": row["teinture"],
                "n_tests": int(row["n_tests"]),
                "dyes": dyes,
            })
    return fiches

def match_fiche(fiche, recipe_lines, recipes):
    """Cherche la meilleure correspondance dans la base"""
    best_match = None
    best_score = float("inf")
    
    for rid, dyes_db in recipe_lines.items():
        if rid not in recipes:
            continue
        
        matched = 0
        total_diff = 0
        
        for fd in fiche["dyes"]:
            search_key = DYE_MAP.get(fd["name"], fd["name"].split()[-1])
            for dd in dyes_db:
                if search_key.lower() in dd["name"].lower():
                    total_diff += abs(dd["conc"] - fd["pct"])
                    matched += 1
                    break
        
        needed = max(1, len(fiche["dyes"]) - 1)
        if matched >= needed and matched > 0:
            score = total_diff / matched
            if score < best_score:
                best_score = score
                best_match = {"rid": rid, "name": recipes[rid]["name"],
                              "sid": recipes[rid]["sid"], "dyes": dyes_db, "score": score}
    
    return best_match if best_match and best_score < 2.0 else None

def main():
    print("=" * 70)
    print("MATCHING FICHES AHIBA → BASE DATACOLOR")
    print("=" * 70)
    
    recipes = load_recipes()
    lab = load_lab()
    recipe_lines = load_recipe_lines()
    fiches = load_fiches()
    
    print(f"\nBase: {len(recipes)} recettes, {len(lab)} mesures L*a*b*")
    print(f"Fiches: {len(fiches)} à matcher\n")
    
    matched = []
    unmatched = []
    
    for fiche in fiches:
        match = match_fiche(fiche, recipe_lines, recipes)
        if match:
            lab_vals = lab.get(match["sid"])
            fiche["match"] = match
            fiche["lab"] = lab_vals
            if lab_vals:
                matched.append(fiche)
                status = f"✅ L*={lab_vals['L']:.1f} a*={lab_vals['a']:.1f} b*={lab_vals['b']:.1f}"
            else:
                unmatched.append(fiche)
                status = "⚠️ TROUVÉ mais PAS DE L*a*b*"
            print(f"  p{fiche['page']:>2s} {fiche['couleur'][:25]:25s} → {match['name'][:25]:25s} {status}")
        else:
            unmatched.append(fiche)
            print(f"  p{fiche['page']:>2s} {fiche['couleur'][:25]:25s} → ❌ PAS TROUVÉ")
    
    # Export matched fiches with L*a*b*
    if matched:
        outfile = os.path.join(DATA_DIR, "fiches_with_lab.csv")
        with open(outfile, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["page","couleur","client","teinture","n_tests","L","a","b","matched_name",
                        "dye1_name","dye1_pct","dye2_name","dye2_pct","dye3_name","dye3_pct","dye4_name","dye4_pct"])
            for fiche in matched:
                row = [fiche["page"], fiche["couleur"], fiche["client"], fiche["teinture"],
                       fiche["n_tests"], round(fiche["lab"]["L"],2), round(fiche["lab"]["a"],2),
                       round(fiche["lab"]["b"],2), fiche["match"]["name"]]
                for i in range(4):
                    if i < len(fiche["dyes"]):
                        row.extend([fiche["dyes"][i]["name"], round(fiche["dyes"][i]["pct"],4)])
                    else:
                        row.extend(["",""])
                w.writerow(row)
        print(f"\n✅ {len(matched)} fiches avec L*a*b* → {outfile}")
    
    print(f"\n{'='*70}")
    print(f"RÉSUMÉ")
    print(f"{'='*70}")
    print(f"  Fiches matchées AVEC L*a*b*: {len(matched)} → PRÊTES pour le training")
    print(f"  Fiches non matchées ou sans L*a*b*: {len(unmatched)}")
    print(f"\n  Prochaine étape: python train.py")

if __name__ == "__main__":
    main()