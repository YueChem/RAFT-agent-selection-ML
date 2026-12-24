#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simplified predictor for the frozen hierarchical OLS model.

No monomer-radical SMILES or complete-RAFT SMILES is required:
  * Monomer DFT descriptors are read directly from monomer_radical.fchk/.log.
  * The final OLS equation does not use whole-RAFT DFT descriptors.
  * R_HBD_OH and Z_MW are calculated from R/Z fragment SMILES. For known
    training groups, the fragments are automatically loaded from the original
    extractor's R_FRAGMENTS / Z_FRAGMENTS dictionaries.

Fixed DFT reference convention (must match the training data):
  * R-series delta = (Z07-Rnew) - (Z07-R01).
  * Z-series delta = (Znew-R01) - (Z07-R01).

Default Gaussian filenames inside --input-dir:
  monomer_radical.fchk / monomer_radical.log
  z07-r01.fchk / z07-r01.log
  z07-rNN.fchk / z07-rNN.log
  zNN-r01.fchk / zNN-r01.log

Example:
python predict_new_raft_monomer_simple.py ^
  --input-dir "new_system" ^
  --monomer-stem "monomer_radical" ^
  --r-id R27 --z-id Z08 ^
  --r-fragment-smiles "[*:1]CC(=O)O" ^
  --z-fragment-smiles "[*:1]c1ccccc1" ^
  --model-dir "3D_error_ML_results_frag" ^
  --output "prediction_result.csv"

If R27 and Z08 are already present in the original extractor's fragment
dictionaries, --r-fragment-smiles and --z-fragment-smiles can both be omitted.
For genuinely new R/Z groups, provide the corresponding connection-point
fragment SMILES (one [*:1] dummy atom in each fragment).

Required model files:
  04_selected_features.csv
  06_final_model_scaling_parameters.csv
  12_final_OLS_equation.txt

Required Gaussian files:
  monomer radical: .fchk + .log
  common baseline Z07-R01: .fchk + .log
  R reference Z07-Rnew: .fchk + .log
  Z reference Znew-R01: .fchk + .log

Dependencies:
  pip install numpy pandas rdkit
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem


# These are the exact raw descriptors used by the supplied final OLS equation.
# The required list is also derived from the equation at run time and checked.
EXPECTED_RAW_FEATURES = {
    "R_HBD_OH",
    "Z_MW",
    "M_DFT_spin_hetero_abs_fraction",
    "M_DFT_SOMO_alpha_eV",
    "M_DFT_dipole_D",
    "Z_series_delta_DFT_Mulliken_q_hetero_sum",
    "Z_series_delta_DFT_dipole_D",
    "Z_series_delta_LOG_alpha_iso_optfreq_Bohr3",
    "R_series_delta_DFT_HOMO_alpha_eV",
}

DFT_DELTA_KEYS = (
    "DFT_HOMO_alpha_eV",
    "DFT_LUMO_alpha_eV",
    "DFT_gap_alpha_eV",
    "DFT_dipole_D",
    "DFT_Mulliken_q_hetero_sum",
    "LOG_alpha_iso_optfreq_Bohr3",
    "Geom_Rg_heavy_A",
)


def load_extractor(extractor_path: Optional[Path]):
    """Load the original descriptor extractor to preserve exact definitions."""
    if extractor_path is None:
        extractor_path = Path(__file__).resolve().with_name(
            "raft_descriptor_extraction_frag.py"
        )
    extractor_path = extractor_path.expanduser().resolve()
    if not extractor_path.is_file():
        raise FileNotFoundError(
            "Cannot find raft_descriptor_extraction_frag.py.\n"
            f"Expected: {extractor_path}\n"
            "Put this file beside predict_new_raft_monomer.py, or pass "
            "--extractor-script with its full path."
        )

    spec = importlib.util.spec_from_file_location(
        "raft_descriptor_extraction_frag", str(extractor_path)
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load descriptor extractor: {extractor_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def require_file(path_value: str, label: str) -> Path:
    path = Path(path_value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    return path


def parse_and_validate_smiles(smiles: str, label: str, require_dummy: bool = False):
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError(f"{label} SMILES is empty.")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit cannot parse {label} SMILES: {smiles}")
    if require_dummy:
        n_dummy = sum(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms())
        if n_dummy != 1:
            raise ValueError(
                f"{label} fragment SMILES must contain exactly one "
                "connection-point dummy atom (e.g. [*:1]). "
                f"Found {n_dummy}: {smiles}"
            )
    return mol


def read_gaussian_record(fchk_path: Path, log_path: Path, extractor, label: str):
    """Use the same FCHK/LOG parsing functions as the original workflow."""
    fchk_data, title1, title2 = extractor.read_fchk(fchk_path)
    desc = extractor.fchk_descriptors(fchk_data)
    log_desc = extractor.read_log(log_path)
    desc.update(log_desc)
    desc["_FCHK_title"] = title1
    desc["_FCHK_method_basis"] = title2
    desc["_FCHK_path"] = str(fchk_path)
    desc["_LOG_path"] = str(log_path)

    if not desc.get("LOG_normal_termination", False):
        warnings.warn(
            f"{label}: LOG does not report normal Gaussian termination: {log_path}",
            RuntimeWarning,
        )
    return desc


def finite_value(record: Dict[str, Any], key: str, label: str) -> float:
    value = record.get(key, np.nan)
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = np.nan
    if not np.isfinite(value):
        raise ValueError(
            f"Cannot obtain finite descriptor {key!r} from {label}. "
            "Check that the corresponding Gaussian file contains the "
            "required calculation/output section."
        )
    return value


def parse_ols_equation(equation_path: Path) -> Tuple[float, Dict[str, float]]:
    text = equation_path.read_text(encoding="utf-8")
    intercept_match = re.search(
        r"^\s*Intercept:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)",
        text,
        flags=re.MULTILINE,
    )
    if not intercept_match:
        raise ValueError(f"Could not parse OLS intercept from {equation_path}")
    intercept = float(intercept_match.group(1))

    term_pattern = re.compile(
        r"^\s*([+-])\s*"
        r"((?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)"
        r"\s*\*\s*TERM\[([^\]]+)\]",
        flags=re.MULTILINE,
    )
    coefficients: Dict[str, float] = {}
    for sign, magnitude, term in term_pattern.findall(text):
        coef = float(magnitude)
        coefficients[term.strip()] = coef if sign == "+" else -coef

    if not coefficients:
        raise ValueError(f"No OLS terms found in {equation_path}")
    return intercept, coefficients


def term_parents(term_name: str) -> Tuple[str, ...]:
    if term_name.startswith("MAIN::"):
        return (term_name.split("::", 1)[1],)
    if term_name.startswith(("INT_MR::", "INT_MZ::", "INT_ZR::")):
        body = term_name.split("::", 1)[1]
        parts = body.split("__x__")
        if len(parts) != 2:
            raise ValueError(f"Malformed interaction term: {term_name}")
        return parts[0], parts[1]
    raise ValueError(f"Unsupported term in OLS equation: {term_name}")


def load_frozen_model(model_dir: Path):
    selected_path = model_dir / "04_selected_features.csv"
    scaling_path = model_dir / "06_final_model_scaling_parameters.csv"
    equation_path = model_dir / "12_final_OLS_equation.txt"
    metrics_path = model_dir / "13_model_metrics.json"

    missing = [str(p) for p in (selected_path, scaling_path, equation_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "The frozen model folder is incomplete. Missing required file(s):\n  "
            + "\n  ".join(missing)
            + "\nThe scaling CSV is essential; it cannot be reconstructed from "
              "the OLS equation alone."
        )

    selected_df = pd.read_csv(selected_path)
    if "feature" not in selected_df.columns:
        raise ValueError(f"{selected_path} does not contain a 'feature' column.")
    selected_features = set(selected_df["feature"].dropna().astype(str))

    intercept, coefficients = parse_ols_equation(equation_path)
    if selected_features != set(coefficients):
        raise ValueError(
            "04_selected_features.csv and 12_final_OLS_equation.txt do not match.\n"
            f"Only in selected-features file: {sorted(selected_features - set(coefficients))}\n"
            f"Only in equation: {sorted(set(coefficients) - selected_features)}"
        )

    scaling = pd.read_csv(scaling_path)
    required_columns = {
        "parameter_type", "feature", "imputation_median",
        "raw_mean", "raw_scale", "term_mean", "term_scale",
    }
    if not required_columns.issubset(scaling.columns):
        raise ValueError(
            f"{scaling_path} must contain columns {sorted(required_columns)}"
        )

    raw_table = (
        scaling.loc[scaling["parameter_type"] == "raw_descriptor"]
        .drop_duplicates("feature")
        .set_index("feature")
    )
    term_table = (
        scaling.loc[scaling["parameter_type"] == "model_term"]
        .drop_duplicates("feature")
        .set_index("feature")
    )

    required_raw = sorted({
        parent
        for term in coefficients
        for parent in term_parents(term)
    })
    missing_raw = [name for name in required_raw if name not in raw_table.index]
    missing_terms = [name for name in coefficients if name not in term_table.index]
    if missing_raw or missing_terms:
        raise ValueError(
            "Scaling table is missing entries needed by the final OLS model.\n"
            f"Missing raw descriptors: {missing_raw}\n"
            f"Missing model terms: {missing_terms}"
        )

    return {
        "intercept": intercept,
        "coefficients": coefficients,
        "raw_table": raw_table,
        "term_table": term_table,
        "required_raw": required_raw,
        "metrics": json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.is_file() else None,
    }


def parse_group_number(value: str, prefix: str) -> int:
    """Accept IDs such as R27 / 27 or Z08 / 8 and return the integer ID."""
    match = re.fullmatch(rf"{prefix}?0*(\d+)", str(value).strip(), flags=re.I)
    if not match:
        raise ValueError(
            f"Invalid {prefix}-group ID {value!r}; use e.g. {prefix}27 or 27."
        )
    return int(match.group(1))


def find_gaussian_pair(input_dir: Path, stem: str, label: str) -> Tuple[Path, Path]:
    """Find matching <stem>.fchk and <stem>.log files, case-insensitively."""
    found = {}
    for suffix in ("fchk", "log"):
        exact = input_dir / f"{stem}.{suffix}"
        if exact.is_file():
            found[suffix] = exact.resolve()
            continue
        matches = [
            p for p in input_dir.iterdir()
            if p.is_file() and p.name.lower() == f"{stem}.{suffix}".lower()
        ]
        if len(matches) == 1:
            found[suffix] = matches[0].resolve()
        else:
            raise FileNotFoundError(
                f"Cannot find {label} file {stem}.{suffix} in {input_dir}"
            )
    return found["fchk"], found["log"]


def resolve_fragment_smiles(
    supplied: str,
    fragment_dict: Dict[str, str],
    group_id: str,
    label: str,
) -> str:
    """Use user SMILES when supplied; otherwise use the original group dictionary."""
    if supplied and supplied.strip():
        return supplied.strip()
    if group_id in fragment_dict:
        return fragment_dict[group_id]
    raise ValueError(
        f"{group_id} is not in the original {label}-fragment dictionary. "
        f"Please provide --{label.lower()}-fragment-smiles with a connection-point "
        "SMILES containing exactly one [*:1] dummy atom."
    )


def extract_model_raw_features(args, extractor):
    """Calculate the exact raw descriptors required by the current OLS model."""
    input_dir = Path(args.input_dir).expanduser().resolve()
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {input_dir}")

    r_num = parse_group_number(args.r_id, "R")
    z_num = parse_group_number(args.z_id, "Z")
    r_id = f"R{r_num}"
    z_id = f"Z{z_num}"

    r_smiles = resolve_fragment_smiles(
        args.r_fragment_smiles, extractor.R_FRAGMENTS, r_id, "R"
    )
    z_smiles = resolve_fragment_smiles(
        args.z_fragment_smiles, extractor.Z_FRAGMENTS, z_id, "Z"
    )

    # Validate the R/Z fragments. These are the only SMILES needed by the
    # current selected model: R_HBD_OH and Z_MW.
    r_mol = parse_and_validate_smiles(
        r_smiles, "R-fragment", require_dummy=True
    )
    z_mol = parse_and_validate_smiles(
        z_smiles, "Z-fragment", require_dummy=True
    )
    r_desc = extractor.smiles_descriptors(r_smiles, "R_")
    z_desc = extractor.smiles_descriptors(z_smiles, "Z_")

    # Use the original batch-script naming convention:
    # monomer stem, z07-r01, z07-rNN, zNN-r01.
    monomer_fchk, monomer_log = find_gaussian_pair(
        input_dir, args.monomer_stem, "monomer radical"
    )
    baseline_fchk, baseline_log = find_gaussian_pair(
        input_dir, "z07-r01", "Z07-R01 common baseline"
    )
    r_ref_stem = f"z07-r{r_num:02d}"
    r_fchk, r_log = find_gaussian_pair(
        input_dir, r_ref_stem, f"R-series reference Z07-R{r_num:02d}"
    )
    z_ref_stem = f"z{z_num:02d}-r01"
    z_fchk, z_log = find_gaussian_pair(
        input_dir, z_ref_stem, f"Z-series reference Z{z_num:02d}-R01"
    )

    monomer_record = read_gaussian_record(
        monomer_fchk, monomer_log, extractor, "Monomer radical"
    )
    baseline = read_gaussian_record(
        baseline_fchk, baseline_log, extractor, "Z07-R01 baseline"
    )
    r_reference = read_gaussian_record(
        r_fchk, r_log, extractor, "Z07-Rnew R-series reference"
    )
    z_reference = read_gaussian_record(
        z_fchk, z_log, extractor, "Znew-R01 Z-series reference"
    )

    # Keep the original training feature definitions exactly:
    # R-series: Z07-Rnew minus Z07-R01.
    # Z-series: Znew-R01 minus Z07-R01.
    raw = {
        "R_HBD_OH": float(r_desc["R_HBD_OH"]),
        "Z_MW": float(z_desc["Z_MW"]),
        "M_DFT_spin_hetero_abs_fraction": finite_value(
            monomer_record, "DFT_spin_hetero_abs_fraction", "monomer-radical LOG"
        ),
        "M_DFT_SOMO_alpha_eV": finite_value(
            monomer_record, "DFT_SOMO_alpha_eV", "monomer-radical FCHK"
        ),
        "M_DFT_dipole_D": finite_value(
            monomer_record, "DFT_dipole_D", "monomer-radical FCHK"
        ),
        "Z_series_delta_DFT_Mulliken_q_hetero_sum": (
            finite_value(z_reference, "DFT_Mulliken_q_hetero_sum", "Znew-R01 FCHK")
            - finite_value(baseline, "DFT_Mulliken_q_hetero_sum", "Z07-R01 FCHK")
        ),
        "Z_series_delta_DFT_dipole_D": (
            finite_value(z_reference, "DFT_dipole_D", "Znew-R01 FCHK")
            - finite_value(baseline, "DFT_dipole_D", "Z07-R01 FCHK")
        ),
        "Z_series_delta_LOG_alpha_iso_optfreq_Bohr3": (
            finite_value(z_reference, "LOG_alpha_iso_optfreq_Bohr3", "Znew-R01 LOG")
            - finite_value(baseline, "LOG_alpha_iso_optfreq_Bohr3", "Z07-R01 LOG")
        ),
        "R_series_delta_DFT_HOMO_alpha_eV": (
            finite_value(r_reference, "DFT_HOMO_alpha_eV", "Z07-Rnew FCHK")
            - finite_value(baseline, "DFT_HOMO_alpha_eV", "Z07-R01 FCHK")
        ),
    }

    audit = {
        "R_ID": r_id,
        "Z_ID": z_id,
        "monomer_stem": args.monomer_stem,
        "monomer_fchk": str(monomer_fchk),
        "monomer_log": str(monomer_log),
        "baseline_fchk": str(baseline_fchk),
        "baseline_log": str(baseline_log),
        "R_reference_fchk": str(r_fchk),
        "R_reference_log": str(r_log),
        "Z_reference_fchk": str(z_fchk),
        "Z_reference_log": str(z_log),
        "R_fragment_smiles": Chem.MolToSmiles(r_mol, canonical=True),
        "Z_fragment_smiles": Chem.MolToSmiles(z_mol, canonical=True),
        "monomer_fchk_method_basis": monomer_record.get("_FCHK_method_basis", ""),
        "baseline_fchk_method_basis": baseline.get("_FCHK_method_basis", ""),
        "R_reference_fchk_method_basis": r_reference.get("_FCHK_method_basis", ""),
        "Z_reference_fchk_method_basis": z_reference.get("_FCHK_method_basis", ""),
        "monomer_log_normal_termination": monomer_record.get("LOG_normal_termination", False),
        "baseline_log_normal_termination": baseline.get("LOG_normal_termination", False),
        "R_reference_log_normal_termination": r_reference.get("LOG_normal_termination", False),
        "Z_reference_log_normal_termination": z_reference.get("LOG_normal_termination", False),
        "fixed_DFT_baseline": "Z07-R01",
    }

    methods = [
        audit["monomer_fchk_method_basis"],
        audit["baseline_fchk_method_basis"],
        audit["R_reference_fchk_method_basis"],
        audit["Z_reference_fchk_method_basis"],
    ]
    nonempty_methods = [m for m in methods if m]
    # if len(set(nonempty_methods)) > 1:
    #     warnings.warn(
    #         "The FCHK method/basis title lines are not identical across the "
    #         "monomer and reference calculations. Confirm compatible settings.",
    #         RuntimeWarning,
    #     )

    return raw, audit


def apply_frozen_ols(raw_values: Dict[str, float], model, allow_median_imputation: bool):
    """Apply training-only imputation, raw scaling, term construction and OLS."""
    raw_table = model["raw_table"]
    term_table = model["term_table"]
    coefficients = model["coefficients"]
    required_raw = model["required_raw"]

    values = dict(raw_values)
    imputed = []
    for name in required_raw:
        value = values.get(name, np.nan)
        if not np.isfinite(float(value)):
            if not allow_median_imputation:
                raise ValueError(
                    f"Required raw descriptor {name!r} is missing/non-finite. "
                    "Check the Gaussian files, or explicitly enable "
                    "--allow-median-imputation to use the original training median."
                )
            median = raw_table.loc[name, "imputation_median"]
            if pd.isna(median):
                median = 0.0
            values[name] = float(median)
            imputed.append(name)

    z_raw: Dict[str, float] = {}
    for name in required_raw:
        mean = float(raw_table.loc[name, "raw_mean"])
        scale = float(raw_table.loc[name, "raw_scale"])
        if not np.isfinite(scale) or abs(scale) < 1e-12:
            scale = 1.0
        z_raw[name] = (float(values[name]) - mean) / scale

    term_raw: Dict[str, float] = {}
    term_standardized: Dict[str, float] = {}
    contributions: Dict[str, float] = {}

    for term, coefficient in coefficients.items():
        parents = term_parents(term)
        if term.startswith("MAIN::"):
            value = z_raw[parents[0]]
        else:
            # Handles any selected M-R, M-Z or Z-R interaction in the
            # frozen equation. The present equation selects M-Z and Z-R,
            # but no M-R interaction.
            value = z_raw[parents[0]] * z_raw[parents[1]]

        term_raw[term] = float(value)
        mean = float(term_table.loc[term, "term_mean"])
        scale = float(term_table.loc[term, "term_scale"])
        if not np.isfinite(scale) or abs(scale) < 1e-12:
            scale = 1.0
        standardized = (float(value) - mean) / scale
        term_standardized[term] = standardized
        contributions[term] = float(coefficient) * standardized

    prediction = float(model["intercept"] + sum(contributions.values()))
    return {
        "prediction": prediction,
        "raw_values_after_imputation": values,
        "imputed_features": imputed,
        "standardized_raw": z_raw,
        "term_raw": term_raw,
        "term_standardized": term_standardized,
        "contributions": contributions,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Predict a new RAFT/monomer pair using the frozen frag OLS model."
    )
    parser.add_argument("--input-dir", default="new_system",
                        help="Folder containing the four Gaussian FCHK/LOG pairs.")
    parser.add_argument("--monomer-stem", default="monomer_radical",
                        help="Monomer radical file stem; default: monomer_radical.")
    parser.add_argument("--r-id", required=True,
                        help="New R group ID, e.g. R27 or 27.")
    parser.add_argument("--z-id", required=True,
                        help="New Z group ID, e.g. Z08 or 8.")
    parser.add_argument("--r-fragment-smiles", default="",
                        help="Optional R connection-point SMILES; needed for new IDs absent from the original dictionary.")
    parser.add_argument("--z-fragment-smiles", default="",
                        help="Optional Z connection-point SMILES; needed for new IDs absent from the original dictionary.")

    parser.add_argument("--model-dir", default="3D_error_ML_results_frag")
    parser.add_argument("--extractor-script", default="",
                        help="Path to raft_descriptor_extraction_frag.py; defaults to same folder.")
    parser.add_argument("--output", default="prediction_result.csv")
    parser.add_argument("--allow-median-imputation", action="store_true",
                        help="Allow missing selected descriptors to use the original training medians.")
    args = parser.parse_args()

    model_dir = Path(args.model_dir).expanduser().resolve()
    extractor_path = Path(args.extractor_script).expanduser() if args.extractor_script else None
    extractor = load_extractor(extractor_path)
    model = load_frozen_model(model_dir)

    raw_values, audit = extract_model_raw_features(args, extractor)

    # Guard against accidental model changes or a mismatched equation.
    actual_required = set(model["required_raw"])
    if actual_required != EXPECTED_RAW_FEATURES:
        warnings.warn(
            "The loaded OLS equation uses a different raw-feature set from the "
            "equation inspected when this script was prepared. The script will "
            "follow the loaded equation and scaling CSV.",
            RuntimeWarning,
        )

    result = apply_frozen_ols(
        raw_values, model, allow_median_imputation=args.allow_median_imputation
    )

    metrics = model.get("metrics") or {}
    test_metrics = metrics.get("test", {}) if isinstance(metrics, dict) else {}

    output_path = Path(args.output).expanduser()
    if not output_path.is_absolute():
        output_path = (Path.cwd() / output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    row: Dict[str, Any] = {
        "predicted_target": result["prediction"],
        "input_status": (
            "TRAINING_MEDIAN_IMPUTATION_USED"
            if result["imputed_features"] else "ALL_SELECTED_DESCRIPTORS_CALCULATED"
        ),
        "imputed_features": ";".join(result["imputed_features"]),
        "fixed_DFT_baseline": "Z07-R01",
        "R_delta_definition": "Z07-Rnew minus Z07-R01",
        "Z_delta_definition": "Znew-R01 minus Z07-R01",
        "R_ID": audit["R_ID"],
        "Z_ID": audit["Z_ID"],
        "R_fragment_smiles": audit["R_fragment_smiles"],
        "Z_fragment_smiles": audit["Z_fragment_smiles"],
        "training_random_holdout_test_metrics": json.dumps(test_metrics, ensure_ascii=False),
        "model_intercept": model["intercept"],
        "raw_descriptors_json": json.dumps(
            result["raw_values_after_imputation"], ensure_ascii=False
        ),
        "standardized_raw_descriptors_json": json.dumps(
            result["standardized_raw"], ensure_ascii=False
        ),
        "standardized_model_terms_json": json.dumps(
            result["term_standardized"], ensure_ascii=False
        ),
        "term_contributions_json": json.dumps(
            result["contributions"], ensure_ascii=False
        ),
        "audit_json": json.dumps(audit, ensure_ascii=False),
        "validation_note": (
            "Original model test metrics are from a random holdout, not a grouped "
            "test on entirely unseen monomers/R/Z groups."
        ),
    }
    for key, value in result["raw_values_after_imputation"].items():
        row[f"raw_{key}"] = value

    # pd.DataFrame([row]).to_csv(output_path, index=False, encoding="utf-8-sig")
    import os

    df = pd.DataFrame([row])

    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        df.to_csv(output_path, mode='a', index=False, header=False, encoding='utf-8')
    else:
        df.to_csv(output_path, index=False, encoding='utf-8-sig')

    contribution_path = output_path.with_name(
        output_path.stem + "_term_contributions.csv"
    )
    contribution_rows = []
    for term, coefficient in model["coefficients"].items():
        contribution_rows.append({
            "term": term,
            "OLS_coefficient": coefficient,
            "unstandardized_term_value": result["term_raw"][term],
            "standardized_term_value": result["term_standardized"][term],
            "prediction_contribution": result["contributions"][term],
        })
    pd.DataFrame(contribution_rows).to_csv(
        contribution_path, index=False, encoding="utf-8-sig"
    )

    print("\nPrediction completed.")
    print(f"Predicted target: {result['prediction']:.10g}")
    print(f"Input status: {row['input_status']}")
    if result["imputed_features"]:
        print("Median-imputed features:", ", ".join(result["imputed_features"]))
    print("Prediction CSV:", output_path)
    print("Term contribution CSV:", contribution_path)
    if test_metrics:
        print("Original random-holdout test metrics:", test_metrics)
        print("Caution: these metrics are not grouped extrapolation validation.")


if __name__ == "__main__":
    main()
