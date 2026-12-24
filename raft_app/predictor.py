# -*- coding: utf-8 -*-
"""
RAFT validation predictor (refactored).

功能：
1. 手动输入单体、R、Z 对应的 SampleName，不再读取 validation_r.csv / validation_z.csv。
2. 单体描述符从 monomer_descriptor_DFT.csv 和 monomer_descriptor_RDKit.csv 提取。
3. R/Z 的物理有机描述符从 Physical_organic_descriptors.csv 提取。
4. R/Z 的 RDKit 描述符从 RAFT_descriptors_RDkit.csv 提取，并自动添加 _RAFT 后缀，
   以匹配训练模型中的特征名称（源表不需要带 _RAFT）。
5. 四个模型分别使用各自的 StandardScaler。Scaler 首次运行时由训练数据库生成并保存；
   后续运行直接加载，不再重复 fit。
6. 不重新训练模型，不改变原脚本的四组特征名单和预测目标。

目录要求：
本脚本、四张描述符 CSV、r_database.csv、z_database.csv 和四个模型 pkl
默认放在同一目录下。也可以修改 DATA_DIR。
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, RegressorMixin


# ============================================================
# 1. 用户设置区：手动填写三个 SampleName
# ============================================================

# 填写各 CSV 中 SampleName 列对应的准确名称。
# 留空时，运行程序会在控制台依次询问。
MONOMER_SAMPLE_NAME = "1m"
R_SAMPLE_NAME = "z07-r24"
Z_SAMPLE_NAME = "zp26-r01"

# 所有数据文件默认位于本脚本所在目录。
DATA_DIR = Path(__file__).resolve().parent

# SampleName 列名；如果你的源表列名不同，只修改这里。
SAMPLE_NAME_COLUMN = "SampleName"

# 输出结果文件
OUTPUT_FILE = DATA_DIR / "validation_prediction_result.csv"

# scaler 只需首次生成。训练数据库或训练样本筛选规则改变后，将此项改为 True
# 重新生成四个 scaler；确认生成成功后可改回 False。
FORCE_REBUILD_SCALERS = False

SCALER_DIR = DATA_DIR / "scaler_cache"


# ============================================================
# 2. 文件名
# ============================================================

SOURCE_FILES = {
    "monomer_dft": "monomer_descriptor_PhysOrg.csv",
    "monomer_rdkit": "monomer_descriptor_RDKit.csv",
    "physical": "RAFT_descriptor_PhysOrg.csv",
    "raft_rdkit": "RAFT_descriptor_RDkit.csv",
}

DATABASE_FILES = {
    "r": "r_database.csv",
    "z": "z_database.csv",
}

MODEL_FILES = {
    "r_y1": "best_equal_stacking_model_r_y1.pkl",
    "r_y2": "best_equal_stacking_model_r_y22.pkl",
    "z_y1": "best_equal_stacking_model_z_y1.pkl",
    "z_y2": "best_equal_stacking_model_z_y2.pkl",
}

SCALER_FILES = {
    "r_y1": "scaler_r_y1.pkl",
    "r_y2": "scaler_r_y2.pkl",
    "z_y1": "scaler_z_y1.pkl",
    "z_y2": "scaler_z_y2.pkl",
}

# 保留原脚本中从训练数据库排除的行号。
# 注意：这是 CSV 读入后的 DataFrame 行索引（从 0 开始）。
DROP_ROWS = {
    "r": [142, 145, 167],
    "z": [147, 148, 149, 123, 124, 125, 128],
}


# ============================================================
# 3. 原模型的四组特征：保持不变
# ============================================================

R_Y1_FEATURES = [
    'P9', 'B1', 'E3', 'B5', 'E1', 'Q2', 'B7', 'B11', 'E5', 'B2',
    'B12', 'PEOE_VSA9_RAFT', 'VSA_EState3_RAFT', 'MaxAbsEStateIndex',
    'Q8', 'Q12', 'Q14', 'B8', 'BertzCT_RAFT', 'E6', 'Q5',
    'BCUT2D_LOGPLOW', 'B9', 'Q4', 'EState_VSA3_RAFT', 'V9', 'B4',
    'SPS_RAFT', 'V3', 'P5', 'B6', 'FractionCSP3_RAFT',
    'PEOE_VSA4_RAFT', 'BCUT2D_MWLOW', 'VSA_EState5',
    'EState_VSA1_RAFT', 'PEOE_VSA10', 'PEOE_VSA11_RAFT',
    'PEOE_VSA12_RAFT', 'EState_VSA5_RAFT', 'VSA_EState7_RAFT',
    'NumAtomStereoCenters_RAFT', 'Chi3n', 'B3', 'P7', 'Q1', 'AvgIpc',
    'MinAbsEStateIndex_RAFT', 'FpDensityMorgan3_RAFT', 'AvgIpc_RAFT',
    'PEOE_VSA7', 'PEOE_VSA9'
]

R_Y2_FEATURES = [
    'E1', 'B5', 'B12', 'E5', 'B2', 'B3', 'Kappa3_RAFT', 'B1', 'E6',
    'E9', 'BCUT2D_MWLOW_RAFT', 'B8', 'Q12', 'E3', 'B7', 'AvgIpc',
    'MaxAbsEStateIndex', 'P7', 'V4', 'BCUT2D_MWHI_RAFT', 'Q1',
    'BCUT2D_LOGPLOW', 'Q5', 'B6', 'SlogP_VSA2_RAFT',
    'PEOE_VSA8_RAFT', 'B4', 'qed_RAFT', 'B11', 'Q4',
    'VSA_EState3_RAFT', 'B9', 'Q10', 'P6', 'BertzCT_RAFT',
    'EState_VSA2_RAFT', 'PEOE_VSA10_RAFT', 'PEOE_VSA7_RAFT',
    'EState_VSA3_RAFT', 'PEOE_VSA4_RAFT', 'EState_VSA9',
    'FractionCSP3', 'NumAtomStereoCenters_RAFT',
    'MinAbsEStateIndex_RAFT', 'Q8', 'Q14', 'MinEStateIndex_RAFT',
    'PEOE_VSA10'
]

Z_Y1_FEATURES = [
    'E1', 'E7', 'E6', 'E9', 'E3', 'B7', 'SlogP_VSA2_RAFT', 'B1',
    'B2', 'MinAbsEStateIndex_RAFT', 'EState_VSA3_RAFT',
    'PEOE_VSA8_RAFT', 'B5', 'MolLogP_RAFT', 'B12', 'SMR_VSA3',
    'fr_Al_COO_RAFT', 'fr_imidazole_RAFT', 'BCUT2D_CHGHI', 'P6',
    'VSA_EState1_RAFT', 'B8', 'B11', 'PEOE_VSA8', 'Q1',
    'EState_VSA9'
]

Z_Y2_FEATURES = [
    'E3', 'E9', 'E7', 'B1', 'Q2', 'P6', 'E1', 'E6', 'B5',
    'BCUT2D_MWLOW', 'PEOE_VSA10', 'PEOE_VSA7'
]

FEATURE_SETS = {
    "r_y1": R_Y1_FEATURES,
    "r_y2": R_Y2_FEATURES,
    "z_y1": Z_Y1_FEATURES,
    "z_y2": Z_Y2_FEATURES,
}


# ============================================================
# 4. 兼容原模型文件中的自定义回归器
# ============================================================

class AverageRegressor(BaseEstimator, RegressorMixin):
    """原脚本中使用的严格等权回归器，保留类名以兼容 joblib 模型。"""

    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.mean(X, axis=1)


# ============================================================
# 5. 通用工具
# ============================================================

# 这些列属于样本信息，不作为数值描述符提取。
IDENTIFIER_COLUMNS = {
    "SampleName", "RAFT", "ID", "Name", "index", "Index",
    "SMILES", "Canonical_SMILES", "CanonicalSMILES",
    "File", "Filename", "FileName", "Path", "TYPE", "Type",
}


def require_file(path: Path, label: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到{label}：{path}")
    return path


def read_csv(path: Path, label: str) -> pd.DataFrame:
    require_file(path, label)
    # utf-8-sig 可兼容 Excel 导出的 BOM CSV。
    return pd.read_csv(path, encoding="utf-8-sig")


def get_manual_name(configured_value: str, prompt: str) -> str:
    value = str(configured_value).strip()
    if not value:
        value = input(prompt).strip()
    if not value:
        raise ValueError(f"{prompt}不能为空。")
    return value


def find_sample_row(df: pd.DataFrame, sample_name: str, table_label: str) -> pd.Series:
    """按 SampleName 精确查找唯一一行，不使用模糊匹配。"""
    if SAMPLE_NAME_COLUMN not in df.columns:
        raise KeyError(
            f"{table_label} 中没有列 {SAMPLE_NAME_COLUMN!r}；"
            f"实际列名为：{list(df.columns)}"
        )

    names = df[SAMPLE_NAME_COLUMN].astype(str).str.strip()
    matched = df.loc[names == str(sample_name).strip()]

    if matched.empty:
        examples = names.drop_duplicates().head(10).tolist()
        raise KeyError(
            f"在 {table_label} 中找不到 SampleName={sample_name!r}。\n"
            f"表中部分可用名称：{examples}"
        )

    if len(matched) > 1:
        raise ValueError(
            f"{table_label} 中 SampleName={sample_name!r} 对应 {len(matched)} 行，"
            "无法唯一确定描述符。请先检查源表中的重复 SampleName。"
        )

    return matched.iloc[0]


def get_numeric_descriptors(
    df: pd.DataFrame,
    row: pd.Series,
    table_label: str,
) -> dict:
    """提取源表中的数值描述符，排除 SampleName、SMILES 等身份信息列。"""
    descriptors = {}

    for col in df.columns:
        if col in IDENTIFIER_COLUMNS or str(col).startswith("Unnamed:"):
            continue

        # 允许 CSV 中数值列被读成 object；只提取可识别为数值的列。
        whole_column = pd.to_numeric(df[col], errors="coerce")
        is_numeric_column = (
            pd.api.types.is_numeric_dtype(df[col])
            or whole_column.notna().any()
        )
        if not is_numeric_column:
            continue

        value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
        descriptors[str(col)] = float(value) if pd.notna(value) else np.nan

    if not descriptors:
        raise ValueError(f"{table_label} 中没有提取到数值描述符。")

    return descriptors


def merge_descriptors(*descriptor_groups: tuple) -> dict:
    """合并描述符；如不同来源出现同名描述符，明确报错而不静默覆盖。"""
    merged = {}
    for source_label, descriptors in descriptor_groups:
        duplicated = sorted(set(merged).intersection(descriptors))
        if duplicated:
            raise ValueError(
                f"描述符来源之间存在同名列，无法安全合并：{duplicated}\n"
                f"冲突来源：{source_label}。请检查 CSV 列名。"
            )
        merged.update(descriptors)
    return merged


# ============================================================
# 6. 从四张描述符表提取单体、R、Z 描述符
# ============================================================

def load_descriptor_tables() -> dict:
    """每次运行只读取四张已生成的 CSV，不重新计算化学描述符。"""
    return {
        key: read_csv(DATA_DIR / filename, filename)
        for key, filename in SOURCE_FILES.items()
    }


def extract_monomer_descriptors(tables: dict, monomer_sample_name: str) -> dict:
    dft_df = tables["monomer_dft"]
    rdkit_df = tables["monomer_rdkit"]

    dft_row = find_sample_row(
        dft_df, monomer_sample_name, SOURCE_FILES["monomer_dft"]
    )
    rdkit_row = find_sample_row(
        rdkit_df, monomer_sample_name, SOURCE_FILES["monomer_rdkit"]
    )

    dft_desc = get_numeric_descriptors(
        dft_df, dft_row, SOURCE_FILES["monomer_dft"]
    )
    rdkit_desc = get_numeric_descriptors(
        rdkit_df, rdkit_row, SOURCE_FILES["monomer_rdkit"]
    )

    return merge_descriptors(
        ("monomer_descriptor_DFT.csv", dft_desc),
        ("monomer_descriptor_RDKit.csv", rdkit_desc),
    )


def raft_sample_allowed(sample_name: str, group: str) -> bool:
    """R samples contain Z07; Z samples contain R01 (case-insensitive)."""
    return {"r": "z07", "z": "r01"}[group.lower()] in str(sample_name).strip().lower()


def validate_raft_selection(r_name: str, z_name: str) -> None:
    if not raft_sample_allowed(r_name, "r"):
        raise ValueError(f"R sample must contain Z07: {r_name}")
    if not raft_sample_allowed(z_name, "z"):
        raise ValueError(f"Z sample must contain R01: {z_name}")


def extract_raft_descriptors(
    tables: dict,
    raft_sample_name: str,
) -> dict:
    """提取一个 R 或 Z 对应的 RAFT 样本描述符。"""
    physical_df = tables["physical"]
    raft_rdkit_df = tables["raft_rdkit"]

    physical_row = find_sample_row(
        physical_df, raft_sample_name, SOURCE_FILES["physical"]
    )
    raft_rdkit_row = find_sample_row(
        raft_rdkit_df, raft_sample_name, SOURCE_FILES["raft_rdkit"]
    )

    physical_desc = get_numeric_descriptors(
        physical_df, physical_row, SOURCE_FILES["physical"]
    )
    raft_rdkit_desc_raw = get_numeric_descriptors(
        raft_rdkit_df, raft_rdkit_row, SOURCE_FILES["raft_rdkit"]
    )

    # 关键映射：
    # 模型特征名如 PEOE_VSA9_RAFT；
    # RAFT_descriptors_RDkit.csv 源列为 PEOE_VSA9；
    # 提取后自动将源列名改为 PEOE_VSA9_RAFT。
    raft_rdkit_desc = {
        (name if name.endswith("_RAFT") else f"{name}_RAFT"): value
        for name, value in raft_rdkit_desc_raw.items()
    }

    return merge_descriptors(
        ("Physical_organic_descriptors.csv", physical_desc),
        ("RAFT_descriptors_RDkit.csv（自动添加 _RAFT）", raft_rdkit_desc),
    )


def build_validation_row(
    monomer_desc: dict,
    raft_desc: dict,
    monomer_sample_name: str,
    raft_sample_name: str,
    r_sample_name: str,
    z_sample_name: str,
) -> dict:
    row = merge_descriptors(
        ("单体描述符", monomer_desc),
        ("RAFT 描述符", raft_desc),
    )
    # 保留原脚本常用的 SampleName、RAFT 两列，并增加明确的输入记录。
    row["SampleName"] = monomer_sample_name
    row["RAFT"] = raft_sample_name
    row["MONOMER_SampleName"] = monomer_sample_name
    row["R_SampleName"] = r_sample_name
    row["Z_SampleName"] = z_sample_name
    return row


# ============================================================
# 7. 一次性生成并保存四个 StandardScaler
# ============================================================

def training_matrix(database_key: str, features: list) -> pd.DataFrame:
    database_path = DATA_DIR / DATABASE_FILES[database_key]
    df = read_csv(database_path, DATABASE_FILES[database_key])

    # 与原脚本保持一致：剔除原来指定的训练数据行。
    df = df.drop(index=DROP_ROWS[database_key], errors="ignore").reset_index(drop=True)

    missing = [col for col in features if col not in df.columns]
    if missing:
        raise KeyError(
            f"{DATABASE_FILES[database_key]} 缺少训练特征列：{missing}"
        )

    X = df.loc[:, features].apply(pd.to_numeric, errors="coerce")
    bad_columns = X.columns[X.isna().any()].tolist()
    if bad_columns:
        raise ValueError(
            f"{DATABASE_FILES[database_key]} 的训练特征存在非数值或缺失值："
            f"{bad_columns}。请检查训练数据库，不能用验证数据重新拟合 scaler。"
        )
    if len(X) == 0:
        raise ValueError(f"{DATABASE_FILES[database_key]} 没有可用于拟合 scaler 的训练行。")

    return X


def build_and_save_scalers() -> dict:
    """仅在 scaler 缓存不存在，或用户明确要求重建时执行。"""
    SCALER_DIR.mkdir(parents=True, exist_ok=True)

    database_for_model = {
        "r_y1": "r",
        "r_y2": "r",
        "z_y1": "z",
        "z_y2": "z",
    }

    scalers = {}
    for model_key, features in FEATURE_SETS.items():
        X_train = training_matrix(database_for_model[model_key], features)

        scaler = StandardScaler()
        scaler.fit(X_train)

        scaler_path = SCALER_DIR / SCALER_FILES[model_key]
        joblib.dump(scaler, scaler_path)
        scalers[model_key] = scaler

        print(
            f"已生成 scaler：{scaler_path.name} "
            f"（训练样本数={len(X_train)}，特征数={len(features)}）"
        )

    manifest = {
        "description": "One-time StandardScaler cache for the four frozen stacking models.",
        "source_databases": DATABASE_FILES,
        "dropped_training_rows": DROP_ROWS,
        "feature_counts": {
            key: len(value) for key, value in FEATURE_SETS.items()
        },
    }
    with open(SCALER_DIR / "scaler_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return scalers


def load_or_build_scalers() -> dict:
    """缓存齐全时只加载；不重复读取训练数据库，也不重复 fit。"""
    SCALER_DIR.mkdir(parents=True, exist_ok=True)

    scaler_paths = {
        key: SCALER_DIR / filename
        for key, filename in SCALER_FILES.items()
    }

    cache_complete = all(path.is_file() for path in scaler_paths.values())

    if FORCE_REBUILD_SCALERS or not cache_complete:
        if not cache_complete:
            print("未找到完整的 scaler 缓存，首次生成四个 scaler……")
        else:
            print("FORCE_REBUILD_SCALERS=True，重新生成 scaler……")
        return build_and_save_scalers()

    scalers = {
        key: joblib.load(path)
        for key, path in scaler_paths.items()
    }

    # 检查 scaler 的特征数，避免误用其他模型的 scaler。
    for key, scaler in scalers.items():
        expected = len(FEATURE_SETS[key])
        actual = getattr(scaler, "n_features_in_", expected)
        if actual != expected:
            raise ValueError(
                f"{key} 的 scaler 特征数为 {actual}，模型需要 {expected}。"
                "请将 FORCE_REBUILD_SCALERS 改为 True 后重新生成。"
            )

    print("已加载四个缓存 scaler；本次不会重新拟合标准化参数。")
    return scalers


# ============================================================
# 8. 模型加载与预测
# ============================================================

def load_models() -> dict:
    """四个模型各加载一次。"""
    models = {}
    for key, filename in MODEL_FILES.items():
        model_path = require_file(DATA_DIR / filename, f"{key} 模型")
        models[key] = joblib.load(model_path)
    return models


def predict_one(
    model_key: str,
    row: dict,
    model,
    scaler,
) -> float:
    features = FEATURE_SETS[model_key]

    missing = [name for name in features if name not in row]
    if missing:
        raise KeyError(
            f"{model_key} 所需描述符未能从源 CSV 中提取：{missing}\n"
            "请检查 SampleName 是否正确，以及四张描述符表中是否包含对应列。"
        )

    X_valid = pd.DataFrame(
        [[row[name] for name in features]],
        columns=features,
    ).apply(pd.to_numeric, errors="coerce")

    invalid = X_valid.columns[X_valid.isna().any()].tolist()
    if invalid:
        raise ValueError(
            f"{model_key} 的验证描述符存在缺失或非数值：{invalid}\n"
            "请检查对应 SampleName 在源描述符表中的数据。"
        )

    # 只 transform，不 fit；标准化参数来自训练数据库的一次性缓存。
    X_valid_scaled = scaler.transform(X_valid)
    prediction = model.predict(X_valid_scaled)
    return float(np.asarray(prediction).reshape(-1)[0])


# ============================================================
# 9. 主程序
# ============================================================

def main():
    monomer_name = get_manual_name(
        MONOMER_SAMPLE_NAME, "请输入单体 SampleName："
    )
    r_name = get_manual_name(
        R_SAMPLE_NAME, "请输入 R 对应的 SampleName："
    )
    z_name = get_manual_name(
        Z_SAMPLE_NAME, "请输入 Z 对应的 SampleName："
    )

    validate_raft_selection(r_name, z_name)

    print("\n输入信息：")
    print(f"  Monomer: {monomer_name}")
    print(f"  R      : {r_name}")
    print(f"  Z      : {z_name}")

    # 读取四张已生成的描述符表，不运行任何量化计算或 RDKit 描述符计算。
    tables = load_descriptor_tables()

    monomer_desc = extract_monomer_descriptors(tables, monomer_name)
    r_desc = extract_raft_descriptors(tables, r_name)
    z_desc = extract_raft_descriptors(tables, z_name)

    # R 预测行 = 单体描述符 + R 对应 RAFT 描述符。
    valid_r = build_validation_row(
        monomer_desc, r_desc,
        monomer_name, r_name, r_name, z_name
    )

    # Z 预测行 = 单体描述符 + Z 对应 RAFT 描述符。
    valid_z = build_validation_row(
        monomer_desc, z_desc,
        monomer_name, z_name, r_name, z_name
    )

    # scaler 缓存存在时直接加载；仅首次运行时从训练数据库生成。
    scalers = load_or_build_scalers()

    # 每个模型只加载一次。
    models = load_models()

    predictions = {
        "predictions_r_y1": predict_one(
            "r_y1", valid_r, models["r_y1"], scalers["r_y1"]
        ),
        "predictions_r_y2": predict_one(
            "r_y2", valid_r, models["r_y2"], scalers["r_y2"]
        ),
        "predictions_z_y1": predict_one(
            "z_y1", valid_z, models["z_y1"], scalers["z_y1"]
        ),
        "predictions_z_y2": predict_one(
            "z_y2", valid_z, models["z_y2"], scalers["z_y2"]
        ),
    }

    result = pd.DataFrame([{
        "MONOMER_SampleName": monomer_name,
        "R_SampleName": r_name,
        "Z_SampleName": z_name,
        **predictions,
    }])

    # result.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    result.to_csv(OUTPUT_FILE, mode='a', index=False, header=False, encoding='utf-8')

    print("\n预测结果：")
    print(result.to_string(index=False))
    print(f"\n结果已保存：{OUTPUT_FILE}")
    print(f"Scaler 缓存目录：{SCALER_DIR}")
    print("\n完成。")


if __name__ == "__main__":
    main()
