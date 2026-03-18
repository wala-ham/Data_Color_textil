"""
ColorAI — QTX File Parser
Parses Datacolor QTX measurement files into structured data.
"""

import re
import math
from typing import List, Dict, Optional


def parse_qtx(filepath: str) -> List[Dict]:
    """Parse a Datacolor QTX file into structured standard/batch records."""
    standards = []
    current_std = None
    current_bat = None
    section = None

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip().replace('\r', '')

            m = re.match(r'\[(STANDARD_DATA|BATCH_DATA)\s+(\d+)\]', line)
            if m:
                stype, idx = m.group(1), int(m.group(2))
                if stype == 'STANDARD_DATA':
                    if current_std is not None:
                        if current_bat is not None:
                            current_std['batches'].append(current_bat)
                        standards.append(current_std)
                    current_std = _empty_standard(idx)
                    current_bat = None
                    section = 'STD'
                elif stype == 'BATCH_DATA':
                    if current_bat is not None and current_std is not None:
                        current_std['batches'].append(current_bat)
                    current_bat = _empty_batch(idx)
                    section = 'BAT'
                continue

            if '=' not in line:
                continue
            key, _, value = line.partition('=')
            value = value.rstrip(',').strip()
            if not value:
                continue

            if section == 'STD' and current_std is not None:
                _parse_std_field(key, value, current_std)
            elif section == 'BAT' and current_bat is not None:
                _parse_bat_field(key, value, current_bat)

    if current_std is not None:
        if current_bat is not None:
            current_std['batches'].append(current_bat)
        standards.append(current_std)

    return standards


def _empty_standard(idx):
    return {
        'std_index': idx, 'std_name': '', 'std_guid': '',
        'std_reflectance': [], 'std_X': None, 'std_Y': None, 'std_Z': None,
        'std_instrument': '', 'std_serial': '', 'std_creation_date': '',
        'std_refl_points': 35, 'std_refl_low': 360, 'std_refl_interval': 10,
        'cmc_l': None, 'cmc_c': None, 'batches': []
    }


def _empty_batch(idx):
    return {
        'bat_index': idx, 'bat_name': '', 'bat_reflectance': [],
        'bat_X': None, 'bat_Y': None, 'bat_Z': None,
        'bat_L': None, 'bat_a': None, 'bat_b': None,
        'bat_instrument': '', 'bat_creation_date': '',
        'cmc_DL': None, 'cmc_DC': None, 'cmc_DH': None,
        'cmc_DE': None, 'cmc_PFDesc': ''
    }


def _parse_float(val):
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def _parse_std_field(key, value, std):
    MAP = {
        'STD_NAME': ('std_name', str), 'STD_GUID': ('std_guid', str),
        'STD_INST_TYPE': ('std_instrument', str),
        'STD_INSTRUMENT_SERIAL_NO': ('std_serial', str),
        'STD_CreationDATE': ('std_creation_date', str),
        'STD_X': ('std_X', float), 'STD_Y': ('std_Y', float),
        'STD_Z': ('std_Z', float),
        'CMC_l': ('cmc_l', float), 'CMC_c': ('cmc_c', float),
    }
    if key in MAP:
        field, conv = MAP[key]
        try:
            std[field] = conv(value)
        except (ValueError, TypeError):
            pass
    elif key == 'STD_R':
        std['std_reflectance'] = [float(x) for x in value.split(',') if x.strip()]


def _parse_bat_field(key, value, bat):
    MAP = {
        'BAT_NAME': ('bat_name', str), 'BAT_INST_TYPE': ('bat_instrument', str),
        'BAT_CreationDATE': ('bat_creation_date', str),
        'BAT_X': ('bat_X', float), 'BAT_Y': ('bat_Y', float),
        'BAT_Z': ('bat_Z', float),
        'BAT_CIEL': ('bat_L', float), 'BAT_CIEa': ('bat_a', float),
        'BAT_CIEb': ('bat_b', float),
        'CMC_DL': ('cmc_DL', float), 'CMC_DC': ('cmc_DC', float),
        'CMC_DH': ('cmc_DH', float), 'CMC_DE': ('cmc_DE', float),
        'CMC_PFDesc': ('cmc_PFDesc', str),
    }
    if key in MAP:
        field, conv = MAP[key]
        try:
            bat[field] = conv(value)
        except (ValueError, TypeError):
            pass
    elif key == 'BAT_R':
        bat['bat_reflectance'] = [float(x) for x in value.split(',') if x.strip()]


# ---- Color science helpers ----

def reflectance_to_KS(R_pct: float) -> float:
    """Convert reflectance (%) to K/S using Kubelka-Munk."""
    R = max(0.001, min(0.999, R_pct / 100.0))
    return ((1 - R) ** 2) / (2 * R)


def xyz_to_lab(X, Y, Z, illuminant='D65'):
    """Convert CIE XYZ to L*a*b* (D65/10° by default)."""
    Xn, Yn, Zn = 95.047, 100.0, 108.883
    def f(t):
        return t ** (1/3) if t > 0.008856 else 7.787 * t + 16/116
    L = 116 * f(Y / Yn) - 16
    a = 500 * (f(X / Xn) - f(Y / Yn))
    b = 200 * (f(Y / Yn) - f(Z / Zn))
    return L, a, b


def delta_e_cmc(L1, a1, b1, L2, a2, b2, l=2, c=1):
    """Compute CMC(l:c) color difference."""
    C1 = math.sqrt(a1**2 + b1**2)
    C2 = math.sqrt(a2**2 + b2**2)
    dL = L1 - L2
    dC = C1 - C2
    da = a1 - a2
    db = b1 - b2
    dH2 = da**2 + db**2 - dC**2
    dH = math.sqrt(max(0, dH2))

    SL = 0.511 if L1 < 16 else (0.040975 * L1) / (1 + 0.01765 * L1)
    SC = (0.0638 * C1) / (1 + 0.0131 * C1) + 0.638
    H1 = math.degrees(math.atan2(b1, a1)) % 360
    F = math.sqrt(C1**4 / (C1**4 + 1900))
    if 164 <= H1 <= 345:
        T = 0.56 + abs(0.2 * math.cos(math.radians(H1 + 168)))
    else:
        T = 0.36 + abs(0.4 * math.cos(math.radians(H1 + 35)))
    SH = SC * (F * T + 1 - F)

    dE = math.sqrt((dL / (l * SL))**2 + (dC / (c * SC))**2 + (dH / SH)**2)
    return dE
