#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract compact RAFT / monomer-radical descriptors, including R-M, Z-M and Z-R interaction potentials,
Gaussian formatted checkpoint (.fchk) and Gaussian output (.log) files.

Input: manifest.csv with columns:
ID,TYPE,SMILES,FCHK,LOG
TYPE is RAFT or MONOMER_RADICAL. For RAFT IDs like Z01-R01, R/Z fragment
SMILES are inferred from the group table embedded below. Optional R_ID, Z_ID,
R_SMILES and Z_SMILES columns can override this mapping.

Outputs:
  molecule_descriptors.csv
  raft_monomer_pair_descriptors.csv

Important: pair hydrogen-bond fields are *structural donor/acceptor matching
capacities*, not observed hydrogen bonds or interaction energies. Actual
R--monomer geometries are not present in separate-molecule calculations.
"""

from __future__ import annotations
import argparse
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

BOHR_TO_ANG = 0.529177210903
HARTREE_TO_EV = 27.211386245988
AU_DIPOLE_TO_DEBYE = 2.541746473


# Connection-point fragments supplied in the user's Z/R group table. They are
# used only to calculate substituent-level SMILES descriptors; the full RAFT
# SMILES remains the source for whole-molecule DFT descriptors.
R_FRAGMENTS = {
    "R1": "[*:1]C", "R2": "[*:1]CC", "R3": "[*:1]COC(=O)C",
    "R4": "[*:1]CC(=O)N", "R5": "[*:1]CCl", "R6": "[*:1]CC(=O)OC",
    "R7": "[*:1]CC(=O)O", "R8": "[*:1]CC#N", "R9": "[*:1]Cc1ccccc1",
    "R10": "[*:1]C(C)C", "R11": "[*:1]C(C)OC(=O)C",
    "R12": "[*:1]C(C)C(=O)N", "R13": "[*:1]C(C)Cl",
    "R14": "[*:1]C(C)C(=O)OC", "R15": "[*:1]C(C)C(=O)O",
    "R16": "[*:1]C(C)C#N", "R17": "[*:1]C(C)c1ccccc1",
    "R18": "[*:1]C(C)(C)C", "R19": "[*:1]C(C)(C)OC(=O)C",
    "R20": "[*:1]C(C)(C)C(=O)N", "R21": "[*:1]C(C)(C)Cl",
    "R22": "[*:1]C(C)(C)C(=O)OC", "R23": "[*:1]C(C)(C)C(=O)O",
    "R24": "[*:1]C(C)(C)C#N", "R25": "[*:1]C(C)(C)c1ccccc1",
    # R26 from the supplied structure: S-C(CH3)(CN)-CH2-CH2-COOH
    "R26": "[*:1]C(C)(C#N)CC(=O)O",
}
Z_FRAGMENTS = {
    "Z1": "[*:1][H]", "Z2": "[*:1]Cl", "Z3": "[*:1]F",
    "Z4": "[*:1]C#N", "Z5": "[*:1]c1ccccc1", "Z6": "[*:1]C(F)(F)F",
    "Z7": "[*:1]C", "Z8": "[*:1]Cc1ccccc1", "Z9": "[*:1]n1ccnc1",
    "Z10": "[*:1]n1cccc1", "Z11": "[*:1]n1nc(C)cc1C",
    "Z12": "[*:1]N", "Z13": "[*:1]N(C)C", "Z14": "[*:1]N(CC)CC",
    "Z15": "[*:1]SCCC(=O)O", "Z16": "[*:1]SC(C)(C)C",
    "Z17": "[*:1]SC(C)C", "Z18": "[*:1]SCC", "Z19": "[*:1]SC",
    "Z20": "[*:1]OCC(F)(F)F", "Z21": "[*:1]OC(C)(C)C",
    "Z22": "[*:1]OC(C)C", "Z23": "[*:1]OCC", "Z24": "[*:1]OC",
    # Z25 from the supplied structure: pyrazol-1-yl (N-linked pyrazole)
    "Z25": "[*:1]n1nccc1",
    # Z26 from the supplied structure: naphthalen-2-yl (beta-linked naphthyl)
    "Z26": "[*:1]c1ccc2ccccc2c1",
}

def _normal_group_id(value: Any, prefix: str) -> str:
    if value is None or str(value).strip() == "":
        return ""
    m = re.search(r"(\d+)", str(value))
    return f"{prefix}{int(m.group(1))}" if m else ""

def infer_group_ids(identifier: str, r_value: Any = "", z_value: Any = "") -> Tuple[str, str]:
    r_id = _normal_group_id(r_value, "R")
    z_id = _normal_group_id(z_value, "Z")
    m = re.search(r"Z0*(\d+)\s*[-_]\s*R0*(\d+)", identifier, flags=re.I)
    if m:
        z_id = z_id or f"Z{int(m.group(1))}"
        r_id = r_id or f"R{int(m.group(2))}"
    return r_id, z_id

FCHK_TARGETS = {
    "Number of atoms", "Charge", "Multiplicity",
    "Number of alpha electrons", "Number of beta electrons",
    "Atomic numbers", "Current cartesian coordinates", "Real atomic weights",
    "SCF Energy", "Total Energy", "S**2",
    "Alpha Orbital Energies", "Beta Orbital Energies",
    "Mulliken Charges", "Dipole Moment",
}

# SMARTS are deliberately explicit: amide N is an H-bond donor, not an acceptor;
# nitrile N, carbonyl O and ether/ester O are counted separately.
SMARTS = {
    "OH": Chem.MolFromSmarts("[OX2H]"),
    "NH": Chem.MolFromSmarts("[NX3;H1,H2]"),
    "carbonyl_O": Chem.MolFromSmarts("[OX1]=[CX3]"),
    "ether_O": Chem.MolFromSmarts("[OD2]([#6])[#6]"),
    "nitrile_N": Chem.MolFromSmarts("[NX1]#[CX2]"),
    # Pyridine-like aromatic N (degree 2); excludes N-substituted pyrrole-like N.
    "heteroaryl_N": Chem.MolFromSmarts("[nX2]"),
    "phenyl": Chem.MolFromSmarts("c1ccccc1"),
}


def _to_number(token: str, kind: str) -> Any:
    token = token.replace("D", "E").replace("d", "E")
    if kind == "I":
        return int(token)
    if kind == "R":
        return float(token)
    return token


def read_fchk(path: Path) -> Tuple[Dict[str, Any], str, str]:
    """Read selected scalar/array records from Gaussian formatted checkpoint."""
    lines = path.read_text(errors="ignore").splitlines()
    title1 = lines[0].strip() if lines else ""
    title2 = lines[1].strip() if len(lines) > 1 else ""
    data: Dict[str, Any] = {}
    i = 2
    while i < len(lines):
        line = lines[i]
        if len(line) >= 45 and line[43] in "IRCL":
            label = line[:43].strip()
            kind = line[43]
            rest = line[44:].strip()
            n_match = re.search(r"N=\s*(\d+)", rest)
            if n_match:
                n = int(n_match.group(1))
                i += 1
                tokens: List[str] = []
                while i < len(lines) and len(tokens) < n:
                    tokens.extend(lines[i].split())
                    i += 1
                if label in FCHK_TARGETS:
                    data[label] = [_to_number(x, kind) for x in tokens[:n]]
                continue
            else:
                vals = rest.split()
                if label in FCHK_TARGETS and vals:
                    data[label] = _to_number(vals[0], kind)
        i += 1
    return data, title1, title2


def _first_float(pattern: str, text: str) -> float:
    m = re.search(pattern, text, flags=re.I | re.M)
    return float(m.group(1).replace("D", "E")) if m else float("nan")


def _last_spin_table(text: str) -> List[Tuple[int, str, float, float]]:
    """Return atom-index, element, Mulliken charge, spin density from last table."""
    blocks = re.findall(
        r"Mulliken charges and spin densities:\s*\n(.*?)(?=\n\s*Sum of Mulliken charges)",
        text, flags=re.S | re.I,
    )
    if not blocks:
        return []
    rows: List[Tuple[int, str, float, float]] = []
    row_re = re.compile(
        r"^\s*(\d+)\s+([A-Z][a-z]?)\s+"
        r"([-+]?(?:\d+\.\d*|\.\d+)(?:[Ee][-+]?\d+)?)\s+"
        r"([-+]?(?:\d+\.\d*|\.\d+)(?:[Ee][-+]?\d+)?)\s*$"
    )
    for line in blocks[-1].splitlines():
        m = row_re.match(line)
        if m:
            rows.append((int(m.group(1)), m.group(2), float(m.group(3)), float(m.group(4))))
    return rows


def read_log(path: Path) -> Dict[str, Any]:
    text = path.read_text(errors="ignore")
    route = ""
    # Find the first actual Gaussian route line (starts with #); do not mistake
    # the Gaussian license-warning dashed box for the route section.
    log_lines = text.splitlines()
    for i, line in enumerate(log_lines):
        if line.lstrip().startswith("#"):
            route_parts = [line.strip()]
            j = i + 1
            while j < len(log_lines) and not re.match(r"^\s*-{5,}\s*$", log_lines[j]):
                if log_lines[j].strip():
                    route_parts.append(log_lines[j].strip())
                j += 1
            route = " ".join(route_parts)
            break

    # These thermochemical values come from the Opt/Freq job (in the example,
    # B3LYP/6-31G(d,p), SMD(toluene)); they are kept separate from the fchk SP energy.
    g_opt = _first_float(r"Sum of electronic and thermal Free Energies=\s*([-+\d.DE]+)", text)
    zpe_opt = _first_float(r"Sum of electronic and zero-point Energies=\s*([-+\d.DE]+)", text)
    thermal_g = _first_float(r"Thermal correction to Gibbs Free Energy=\s*([-+\d.DE]+)", text)

    alpha_values = re.findall(
        r"Isotropic polarizability for W=.*?([-+]?\d+\.\d+)\s+Bohr\*\*3", text,
        flags=re.I,
    )
    alpha_iso = float(alpha_values[0]) if alpha_values else float("nan")

    freq_values: List[float] = []
    for line in text.splitlines():
        if "Frequencies --" in line:
            tail = line.split("Frequencies --", 1)[1]
            freq_values.extend(float(x) for x in re.findall(r"[-+]?\d+\.\d+", tail))

    spin_rows = _last_spin_table(text)
    spin_desc: Dict[str, Any] = {
        "DFT_spin_max_abs": float("nan"),
        "DFT_spin_localization": float("nan"),
        "DFT_spin_C_abs_fraction": float("nan"),
        "DFT_spin_hetero_abs_fraction": float("nan"),
    }
    if spin_rows:
        spins = np.array([r[3] for r in spin_rows], dtype=float)
        elems = [r[1] for r in spin_rows]
        abs_total = float(np.abs(spins).sum())
        if abs_total > 0:
            spin_desc = {
                "DFT_spin_max_abs": float(np.abs(spins).max()),
                "DFT_spin_localization": float(np.abs(spins).max() / abs_total),
                "DFT_spin_C_abs_fraction": float(sum(abs(s) for s, e in zip(spins, elems) if e == "C") / abs_total),
                "DFT_spin_hetero_abs_fraction": float(sum(abs(s) for s, e in zip(spins, elems) if e not in ("C", "H")) / abs_total),
            }

    out: Dict[str, Any] = {
        "LOG_route_first_job": route,
        "LOG_G_optfreq_Ha": g_opt,
        "LOG_ZPE_corrected_E_Ha": zpe_opt,
        "LOG_thermal_G_correction_Ha": thermal_g,
        "LOG_alpha_iso_optfreq_Bohr3": alpha_iso,
        "LOG_freq_min_cm1": min(freq_values) if freq_values else float("nan"),
        "LOG_n_imag_freq_below_minus20": int(sum(v < -20.0 for v in freq_values)),
        "LOG_normal_termination": bool("Normal termination of Gaussian" in text),
    }
    out.update(spin_desc)
    return out


def _count(mol: Chem.Mol, patt: Optional[Chem.Mol]) -> int:
    return len(mol.GetSubstructMatches(patt)) if patt is not None else 0


def _activated_ch_sites(mol: Chem.Mol) -> int:
    """Count distinct C-H-bearing carbon sites alpha to heteroatom, carbonyl,
    nitrile or aromatic carbon. This is a heuristic C-H donor-potential count,
    not a claim that each site forms a hydrogen bond.
    """
    n_sites = 0
    for atom in mol.GetAtoms():
        # Exclude aromatic ring C-H bonds from the activated aliphatic C-H
        # count. Benzylic C-H sites (aliphatic carbon attached to an aromatic
        # atom) are still retained as potentially weak C-H donors.
        if atom.GetAtomicNum() != 6 or atom.GetIsAromatic() or atom.GetTotalNumHs() < 1:
            continue
        activated = False
        for nb in atom.GetNeighbors():
            z = nb.GetAtomicNum()
            if z in (7, 8, 16) or nb.GetIsAromatic():
                activated = True
                break
            if z == 6:
                for b in nb.GetBonds():
                    other = b.GetOtherAtom(nb)
                    if b.GetBondTypeAsDouble() >= 2.8 and other.GetAtomicNum() in (7, 8):
                        activated = True
                        break
            if activated:
                break
        if activated:
            n_sites += 1
    return n_sites


def smiles_descriptors(smiles: str, prefix: str) -> Dict[str, Any]:
    if not isinstance(smiles, str) or not smiles.strip():
        return {}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")

    hbd_oh = _count(mol, SMARTS["OH"])
    hbd_nh = _count(mol, SMARTS["NH"])
    hba_carb = _count(mol, SMARTS["carbonyl_O"])
    hba_ether = _count(mol, SMARTS["ether_O"])
    hba_nitrile = _count(mol, SMARTS["nitrile_N"])
    hba_heteroaryl = _count(mol, SMARTS["heteroaryl_N"])

    out = {
        f"{prefix}Canonical_SMILES": Chem.MolToSmiles(mol, canonical=True),
        f"{prefix}MW": float(Descriptors.MolWt(mol)),
        f"{prefix}TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
        f"{prefix}MolLogP": float(Descriptors.MolLogP(mol)),
        f"{prefix}HBD_OH": int(hbd_oh),
        f"{prefix}HBD_NH": int(hbd_nh),
        f"{prefix}HBD_activated_CH": int(_activated_ch_sites(mol)),
        f"{prefix}HBA_carbonyl_O": int(hba_carb),
        f"{prefix}HBA_ether_O": int(hba_ether),
        f"{prefix}HBA_nitrile_N": int(hba_nitrile),
        f"{prefix}HBA_heteroaryl_N": int(hba_heteroaryl),
        f"{prefix}HBA_O_total": int(hba_carb + hba_ether),
        f"{prefix}RotB": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        f"{prefix}AromaticRings": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        f"{prefix}PhenylRings": int(_count(mol, SMARTS["phenyl"])),
        f"{prefix}FractionCSP3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        f"{prefix}n_S": int(sum(a.GetAtomicNum() == 16 for a in mol.GetAtoms())),
        f"{prefix}n_radical_electrons": int(sum(a.GetNumRadicalElectrons() for a in mol.GetAtoms())),
        f"{prefix}FormalCharge": int(Chem.GetFormalCharge(mol)),
    }
    return out


def fchk_descriptors(data: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    nums = np.asarray(data.get("Atomic numbers", []), dtype=int)
    coords = np.asarray(data.get("Current cartesian coordinates", []), dtype=float)
    charges = np.asarray(data.get("Mulliken Charges", []), dtype=float)

    out["DFT_fchk_SCF_E_Ha"] = float(data.get("SCF Energy", np.nan))
    out["DFT_charge"] = float(data.get("Charge", np.nan))
    out["DFT_multiplicity"] = float(data.get("Multiplicity", np.nan))
    out["DFT_S2"] = float(data.get("S**2", np.nan))

    if len(nums) and len(charges) == len(nums):
        hetero = np.isin(nums, [7, 8, 9, 15, 16, 17, 35, 53])
        out["DFT_Mulliken_q_hetero_sum"] = float(charges[hetero].sum())
        out["DFT_Mulliken_q_abs_sum"] = float(np.abs(charges).sum())
        out["DFT_Mulliken_q_min"] = float(charges.min())
        out["DFT_Mulliken_q_max"] = float(charges.max())
    else:
        for k in ["DFT_Mulliken_q_hetero_sum", "DFT_Mulliken_q_abs_sum", "DFT_Mulliken_q_min", "DFT_Mulliken_q_max"]:
            out[k] = float("nan")

    dip = np.asarray(data.get("Dipole Moment", []), dtype=float)
    if len(dip) == 3:
        out["DFT_dipole_D"] = float(np.linalg.norm(dip) * AU_DIPOLE_TO_DEBYE)
    else:
        out["DFT_dipole_D"] = float("nan")

    if len(nums) and len(coords) == 3 * len(nums):
        xyz = coords.reshape((-1, 3)) * BOHR_TO_ANG
        heavy = xyz[nums > 1]
        if len(heavy) > 0:
            center = heavy.mean(axis=0)
            out["Geom_Rg_heavy_A"] = float(np.sqrt(np.mean(np.sum((heavy - center) ** 2, axis=1))))
        else:
            out["Geom_Rg_heavy_A"] = 0.0
    else:
        out["Geom_Rg_heavy_A"] = float("nan")

    n_alpha = int(data.get("Number of alpha electrons", 0))
    n_beta = int(data.get("Number of beta electrons", 0))
    alpha = np.asarray(data.get("Alpha Orbital Energies", []), dtype=float)
    beta = np.asarray(data.get("Beta Orbital Energies", []), dtype=float)

    def frontier(arr: np.ndarray, n_occ: int, spin: str) -> None:
        homo = arr[n_occ - 1] if len(arr) >= n_occ and n_occ > 0 else np.nan
        lumo = arr[n_occ] if len(arr) > n_occ else np.nan
        out[f"DFT_HOMO_{spin}_eV"] = float(homo * HARTREE_TO_EV) if np.isfinite(homo) else np.nan
        out[f"DFT_LUMO_{spin}_eV"] = float(lumo * HARTREE_TO_EV) if np.isfinite(lumo) else np.nan
        out[f"DFT_gap_{spin}_eV"] = float((lumo - homo) * HARTREE_TO_EV) if np.isfinite(homo) and np.isfinite(lumo) else np.nan

    frontier(alpha, n_alpha, "alpha")
    if len(beta):
        frontier(beta, n_beta, "beta")
    else:
        out["DFT_HOMO_beta_eV"] = np.nan
        out["DFT_LUMO_beta_eV"] = np.nan
        out["DFT_gap_beta_eV"] = np.nan

    multiplicity = int(data.get("Multiplicity", 1))
    out["DFT_SOMO_alpha_eV"] = out.get("DFT_HOMO_alpha_eV", np.nan) if multiplicity > 1 else np.nan
    if multiplicity > 1 and np.isfinite(out.get("DFT_S2", np.nan)):
        s = (multiplicity - 1) / 2.0
        s2_ideal = s * (s + 1.0)
        out["DFT_spin_contamination"] = float(out["DFT_S2"] - s2_ideal)
    else:
        out["DFT_spin_contamination"] = 0.0 if multiplicity == 1 else np.nan
    return out


def _safe_float(row: Dict[str, Any], key: str) -> float:
    try:
        x = float(row.get(key, np.nan))
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _product(a: float, b: float) -> float:
    return float(a * b) if np.isfinite(a) and np.isfinite(b) else np.nan


def make_pair_row(raft: Dict[str, Any], mono: Dict[str, Any]) -> Dict[str, Any]:
    """Build a compact model table. Pair fields are potential matches, not
    geometry-confirmed interactions.
    """
    row: Dict[str, Any] = {
        "RAFT_ID": raft.get("ID"), "MONOMER_ID": mono.get("ID"),
        "R_ID": raft.get("R_ID"), "Z_ID": raft.get("Z_ID"),
        "RAFT_SMILES": raft.get("SMILES"), "MONOMER_SMILES": mono.get("SMILES"),
    }

    # R-fragment descriptors are the main variables for the first series.
    r_keys = [
        "MW", "TPSA", "MolLogP", "HBD_OH", "HBD_NH", "HBD_activated_CH",
        "HBA_carbonyl_O", "HBA_ether_O", "HBA_nitrile_N", "RotB",
        "AromaticRings", "FractionCSP3",
    ]
    z_keys = [
        "MW", "TPSA", "HBD_OH", "HBD_NH", "HBA_carbonyl_O",
        "HBA_ether_O", "HBA_nitrile_N", "RotB", "AromaticRings",
    ]
    m_keys = [
        "MW", "TPSA", "MolLogP", "HBD_OH", "HBD_NH", "HBD_activated_CH",
        "HBA_carbonyl_O", "HBA_ether_O", "HBA_nitrile_N", "RotB",
        "AromaticRings", "FractionCSP3",
    ]
    raft_dft_keys = [
        "DFT_HOMO_alpha_eV", "DFT_LUMO_alpha_eV", "DFT_gap_alpha_eV",
        "DFT_dipole_D", "DFT_Mulliken_q_hetero_sum", "LOG_alpha_iso_optfreq_Bohr3",
        "Geom_Rg_heavy_A",
    ]
    mono_dft_keys = [
        "DFT_SOMO_alpha_eV", "DFT_gap_alpha_eV", "DFT_dipole_D",
        "DFT_spin_localization", "DFT_spin_hetero_abs_fraction",
        "DFT_spin_contamination",
    ]

    for key in r_keys:
        row["R_" + key] = raft.get("R_" + key, np.nan)
    for key in z_keys:
        row["Z_" + key] = raft.get("Z_" + key, np.nan)
    for key in m_keys:
        row["M_" + key] = mono.get("Mol_" + key, np.nan)
    for key in raft_dft_keys:
        row["RAFT_" + key] = raft.get(key, np.nan)
    for key in mono_dft_keys:
        row["M_" + key] = mono.get(key, np.nan)

    r_oh = _safe_float(raft, "R_HBD_OH")
    r_nh = _safe_float(raft, "R_HBD_NH")
    r_ch = _safe_float(raft, "R_HBD_activated_CH")
    r_o = _safe_float(raft, "R_HBA_O_total")
    r_cn = _safe_float(raft, "R_HBA_nitrile_N")
    r_het_n = _safe_float(raft, "R_HBA_heteroaryl_N")
    r_arom = _safe_float(raft, "R_AromaticRings")

    m_oh = _safe_float(mono, "Mol_HBD_OH")
    m_nh = _safe_float(mono, "Mol_HBD_NH")
    m_ch = _safe_float(mono, "Mol_HBD_activated_CH")
    m_o = _safe_float(mono, "Mol_HBA_O_total")
    m_cn = _safe_float(mono, "Mol_HBA_nitrile_N")
    m_het_n = _safe_float(mono, "Mol_HBA_heteroaryl_N")
    m_arom = _safe_float(mono, "Mol_AromaticRings")

    row["Pair_HB_NH_O_capacity"] = (
        _product(r_nh, m_o) + _product(m_nh, r_o)
        if np.isfinite(r_nh) and np.isfinite(m_o) and np.isfinite(m_nh) and np.isfinite(r_o) else np.nan
    )
    row["Pair_HB_OH_O_capacity"] = (
        _product(r_oh, m_o) + _product(m_oh, r_o)
        if np.isfinite(r_oh) and np.isfinite(m_o) and np.isfinite(m_oh) and np.isfinite(r_o) else np.nan
    )
    row["Pair_HB_activated_CH_O_capacity"] = (
        _product(r_ch, m_o) + _product(m_ch, r_o)
        if np.isfinite(r_ch) and np.isfinite(m_o) and np.isfinite(m_ch) and np.isfinite(r_o) else np.nan
    )
    r_donor = r_oh + r_nh + r_ch if all(np.isfinite(x) for x in [r_oh, r_nh, r_ch]) else np.nan
    m_donor = m_oh + m_nh + m_ch if all(np.isfinite(x) for x in [m_oh, m_nh, m_ch]) else np.nan
    row["Pair_XH_nitrile_capacity"] = (
        _product(r_donor, m_cn) + _product(m_donor, r_cn)
        if np.isfinite(r_donor) and np.isfinite(m_cn) and np.isfinite(m_donor) and np.isfinite(r_cn) else np.nan
    )
    row["Pair_XH_heteroaryl_N_capacity"] = (
        _product(r_donor, m_het_n) + _product(m_donor, r_het_n)
        if np.isfinite(r_donor) and np.isfinite(m_het_n) and np.isfinite(m_donor) and np.isfinite(r_het_n) else np.nan
    )
    cap_keys = ["Pair_HB_NH_O_capacity", "Pair_HB_OH_O_capacity",
                "Pair_HB_activated_CH_O_capacity", "Pair_XH_nitrile_capacity",
                "Pair_XH_heteroaryl_N_capacity"]
    row["Pair_HB_total_capacity"] = float(sum(row[k] for k in cap_keys)) if all(np.isfinite(row[k]) for k in cap_keys) else np.nan
    row["Pair_pi_pi_potential"] = _product(r_arom, m_arom)
    row["Pair_CH_pi_potential"] = (
        _product(r_ch, m_arom) + _product(m_ch, r_arom)
        if np.isfinite(r_ch) and np.isfinite(m_arom) and np.isfinite(m_ch) and np.isfinite(r_arom) else np.nan
    )

    # Z--monomer potential interaction descriptors (same definitions as R--monomer).
    z_oh = _safe_float(raft, "Z_HBD_OH")
    z_nh = _safe_float(raft, "Z_HBD_NH")
    z_ch = _safe_float(raft, "Z_HBD_activated_CH")
    z_o = _safe_float(raft, "Z_HBA_O_total")
    z_cn = _safe_float(raft, "Z_HBA_nitrile_N")
    z_het_n = _safe_float(raft, "Z_HBA_heteroaryl_N")
    z_arom = _safe_float(raft, "Z_AromaticRings")

    row["Pair_ZM_HB_NH_O_capacity"] = (
        _product(z_nh, m_o) + _product(m_nh, z_o)
        if np.isfinite(z_nh) and np.isfinite(m_o) and np.isfinite(m_nh) and np.isfinite(z_o) else np.nan
    )
    row["Pair_ZM_HB_OH_O_capacity"] = (
        _product(z_oh, m_o) + _product(m_oh, z_o)
        if np.isfinite(z_oh) and np.isfinite(m_o) and np.isfinite(m_oh) and np.isfinite(z_o) else np.nan
    )
    row["Pair_ZM_HB_activated_CH_O_capacity"] = (
        _product(z_ch, m_o) + _product(m_ch, z_o)
        if np.isfinite(z_ch) and np.isfinite(m_o) and np.isfinite(m_ch) and np.isfinite(z_o) else np.nan
    )
    z_donor = z_oh + z_nh + z_ch if all(np.isfinite(x) for x in [z_oh, z_nh, z_ch]) else np.nan
    row["Pair_ZM_XH_nitrile_capacity"] = (
        _product(z_donor, m_cn) + _product(m_donor, z_cn)
        if np.isfinite(z_donor) and np.isfinite(m_cn) and np.isfinite(m_donor) and np.isfinite(z_cn) else np.nan
    )
    row["Pair_ZM_XH_heteroaryl_N_capacity"] = (
        _product(z_donor, m_het_n) + _product(m_donor, z_het_n)
        if np.isfinite(z_donor) and np.isfinite(m_het_n) and np.isfinite(m_donor) and np.isfinite(z_het_n) else np.nan
    )
    zm_cap_keys = ["Pair_ZM_HB_NH_O_capacity", "Pair_ZM_HB_OH_O_capacity",
                   "Pair_ZM_HB_activated_CH_O_capacity", "Pair_ZM_XH_nitrile_capacity",
                   "Pair_ZM_XH_heteroaryl_N_capacity"]
    row["Pair_ZM_HB_total_capacity"] = (
        float(sum(row[k] for k in zm_cap_keys)) if all(np.isfinite(row[k]) for k in zm_cap_keys) else np.nan
    )
    row["Pair_ZM_pi_pi_potential"] = _product(z_arom, m_arom)
    row["Pair_ZM_CH_pi_potential"] = (
        _product(z_ch, m_arom) + _product(m_ch, z_arom)
        if np.isfinite(z_ch) and np.isfinite(m_arom) and np.isfinite(m_ch) and np.isfinite(z_arom) else np.nan
    )

    # Z--R potential interaction descriptors.
    row["Pair_ZR_HB_NH_O_capacity"] = (
        _product(z_nh, r_o) + _product(r_nh, z_o)
        if np.isfinite(z_nh) and np.isfinite(r_o) and np.isfinite(r_nh) and np.isfinite(z_o) else np.nan
    )
    row["Pair_ZR_HB_OH_O_capacity"] = (
        _product(z_oh, r_o) + _product(r_oh, z_o)
        if np.isfinite(z_oh) and np.isfinite(r_o) and np.isfinite(r_oh) and np.isfinite(z_o) else np.nan
    )
    row["Pair_ZR_HB_activated_CH_O_capacity"] = (
        _product(z_ch, r_o) + _product(r_ch, z_o)
        if np.isfinite(z_ch) and np.isfinite(r_o) and np.isfinite(r_ch) and np.isfinite(z_o) else np.nan
    )
    r_donor = r_oh + r_nh + r_ch if all(np.isfinite(x) for x in [r_oh, r_nh, r_ch]) else np.nan
    row["Pair_ZR_XH_nitrile_capacity"] = (
        _product(z_donor, r_cn) + _product(r_donor, z_cn)
        if np.isfinite(z_donor) and np.isfinite(r_cn) and np.isfinite(r_donor) and np.isfinite(z_cn) else np.nan
    )
    row["Pair_ZR_XH_heteroaryl_N_capacity"] = (
        _product(z_donor, r_het_n) + _product(r_donor, z_het_n)
        if np.isfinite(z_donor) and np.isfinite(r_het_n) and np.isfinite(r_donor) and np.isfinite(z_het_n) else np.nan
    )
    zr_cap_keys = ["Pair_ZR_HB_NH_O_capacity", "Pair_ZR_HB_OH_O_capacity",
                   "Pair_ZR_HB_activated_CH_O_capacity", "Pair_ZR_XH_nitrile_capacity",
                   "Pair_ZR_XH_heteroaryl_N_capacity"]
    row["Pair_ZR_HB_total_capacity"] = (
        float(sum(row[k] for k in zr_cap_keys)) if all(np.isfinite(row[k]) for k in zr_cap_keys) else np.nan
    )
    row["Pair_ZR_pi_pi_potential"] = _product(z_arom, r_arom)
    row["Pair_ZR_CH_pi_potential"] = (
        _product(z_ch, r_arom) + _product(r_ch, z_arom)
        if np.isfinite(z_ch) and np.isfinite(r_arom) and np.isfinite(r_ch) and np.isfinite(z_arom) else np.nan
    )
    return row


def resolve_file(base: Path, value: Any) -> Optional[Path]:
    if value is None or (isinstance(value, float) and np.isnan(value)) or str(value).strip() == "":
        return None
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract compact RAFT / monomer-radical descriptors")
    parser.add_argument("manifest", help="CSV manifest with ID,TYPE,SMILES,FCHK,LOG columns")
    parser.add_argument("--outdir", default="descriptor_output", help="output directory")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).expanduser().resolve()
    base = manifest_path.parent
    df = pd.read_csv(manifest_path).fillna("")
    required = {"ID", "TYPE", "SMILES", "FCHK", "LOG"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"manifest missing required columns: {sorted(missing)}")

    records: List[Dict[str, Any]] = []
    for _, src in df.iterrows():
        rec: Dict[str, Any] = {
            "ID": str(src["ID"]), "TYPE": str(src["TYPE"]).upper().strip(),
            "SMILES": str(src["SMILES"]).strip(),
            "FCHK": str(src["FCHK"]).strip(), "LOG": str(src["LOG"]).strip(),
        }
        if rec["TYPE"] not in {"RAFT", "MONOMER_RADICAL"}:
            raise ValueError(f"{rec['ID']}: TYPE must be RAFT or MONOMER_RADICAL")

        rec.update(smiles_descriptors(rec["SMILES"], "Mol_"))
        r_id, z_id = infer_group_ids(
            rec["ID"], src["R_ID"] if "R_ID" in df.columns else "",
            src["Z_ID"] if "Z_ID" in df.columns else "",
        )
        rec["R_ID"] = r_id
        rec["Z_ID"] = z_id
        r_fragment = str(src["R_SMILES"]).strip() if "R_SMILES" in df.columns else ""
        z_fragment = str(src["Z_SMILES"]).strip() if "Z_SMILES" in df.columns else ""
        if not r_fragment and r_id in R_FRAGMENTS:
            r_fragment = R_FRAGMENTS[r_id]
        if not z_fragment and z_id in Z_FRAGMENTS:
            z_fragment = Z_FRAGMENTS[z_id]
        if r_fragment:
            rec.update(smiles_descriptors(r_fragment, "R_"))
        if z_fragment:
            rec.update(smiles_descriptors(z_fragment, "Z_"))

        fchk_path = resolve_file(base, src["FCHK"])
        log_path = resolve_file(base, src["LOG"])
        if fchk_path is not None:
            if not fchk_path.exists():
                raise FileNotFoundError(f"{rec['ID']}: fchk not found: {fchk_path}")
            fdata, title1, title2 = read_fchk(fchk_path)
            rec["FCHK_title"] = title1
            rec["FCHK_method_basis"] = title2
            rec.update(fchk_descriptors(fdata))
        if log_path is not None:
            if not log_path.exists():
                raise FileNotFoundError(f"{rec['ID']}: log not found: {log_path}")
            rec.update(read_log(log_path))
        records.append(rec)

    outdir = Path(args.outdir).expanduser()
    if not outdir.is_absolute():
        outdir = (Path.cwd() / outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    mol_df = pd.DataFrame(records)
    mol_file = outdir / "molecule_descriptors.csv"
    mol_df.to_csv(mol_file, index=False, encoding="utf-8-sig")

    rafts = [r for r in records if r["TYPE"] == "RAFT"]
    monos = [r for r in records if r["TYPE"] == "MONOMER_RADICAL"]
    pair_rows = [make_pair_row(r, m) for r in rafts for m in monos]
    pair_file = outdir / "raft_monomer_pair_descriptors.csv"
    pd.DataFrame(pair_rows).to_csv(pair_file, index=False, encoding="utf-8-sig")

    print(f"Molecules: {len(mol_df)}")
    print(f"RAFT molecules: {len(rafts)}; monomer radicals: {len(monos)}")
    print(f"Molecule descriptors: {mol_file}")
    print(f"RAFT-monomer pair descriptors: {pair_file}")
    if not rafts or not monos:
        print("Note: pair file is empty because the manifest needs at least one RAFT and one MONOMER_RADICAL row.")


if __name__ == "__main__":
    main()
