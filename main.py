import argparse
import json
import os
import random
from typing import Dict, List, Tuple

import pandas as pd

# 会用到的特征（可以按需要删减或调整顺序）
FEATURES_ORDERED = [
    "alcohol",
    "volatile acidity",
    "density",
    "pH",
    "sulphates",
    "residual sugar",
    "citric acid",
    "chlorides",
    "fixed acidity",
    "total sulfur dioxide",
]

TARGET_COL = "quality"


# ============ 数据加载与统计 ============

def load_data(csv_path: str) -> pd.DataFrame:
    """读取数据并检查必须的列是否存在。"""
    df = pd.read_csv(csv_path)

    missing_cols = [c for c in FEATURES_ORDERED + [TARGET_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {missing_cols}")

    return df


def compute_feature_stats(df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """
    计算每个特征的最小值和最大值，供后面生成范围提示用。
    返回：
      { feature: { "min": ..., "max": ... }, ... }
    """
    stats: Dict[str, Dict[str, float]] = {}
    for f in FEATURES_ORDERED:
        stats[f] = {
            "min": float(df[f].min()),
            "max": float(df[f].max()),
        }
    return stats


# ============ 生成范围提示 ============

def build_range_hint(
    feature: str,
    value: float,
    stat: Dict[str, float],
    width_ratio: float,
) -> Tuple[str, Dict[str, float]]:
    """
    根据特征值和整个数据集的范围，生成一个数值区间提示。
    例如：
      value = 9.8, 整体范围 8.0~14.0, width_ratio = 0.08
      -> width = 0.48, 区间大约是 [9.56, 10.04]
    返回：
      hint_text: "Alcohol between 9.560 and 10.040"
      condition: { "feature": "alcohol", "low": 9.56, "high": 10.04 }
    """
    fmin = stat["min"]
    fmax = stat["max"]
    full_range = fmax - fmin

    # 极端情况：所有值一样
    if full_range <= 0:
        low = high = value
    else:
        width = full_range * width_ratio
        # 让区间围绕 value 对称
        low = value - width / 2.0
        high = value + width / 2.0
        # 裁剪到全局范围内
        low = max(fmin, low)
        high = min(fmax, high)

    text = f"{feature.replace('_', ' ').capitalize()} between {low:.3f} and {high:.3f}"
    condition = {"feature": feature, "low": low, "high": high}
    return text, condition


def apply_condition(df: pd.DataFrame, cond: Dict[str, float]) -> pd.Series:
    """
    用一个范围条件过滤 DataFrame，返回布尔 mask。
    condition:
      { "feature": f, "low": ..., "high": ... }
    """
    f = cond["feature"]
    low = cond["low"]
    high = cond["high"]
    return (df[f] >= low) & (df[f] <= high)


# ============ 唯一解校验 ============

def ensure_unique_solution(
    df: pd.DataFrame,
    instance_idx: int,
    stats: Dict[str, Dict[str, float]],
    max_hints: int,
    width_ratio: float,
) -> Tuple[List[Dict], List[int]]:
    """
    对一行数据（instance_idx）构建范围提示，逐步过滤 DataFrame，
    直到只剩一个候选或用完 max_hints 条提示。
    返回：
      hints: [{'tier':1,'text':...}, ...]
      candidates_counts: [N_after_hint1, N_after_hint2, ...]
    如果用完 max_hints 仍不唯一，则抛异常。
    """
    row = df.loc[instance_idx]

    conditions: List[Dict] = []
    hints: List[Dict] = []
    candidate_counts: List[int] = []

    current_candidates = df.copy()

    for tier, feature in enumerate(FEATURES_ORDERED, start=1):
        if tier > max_hints:
            break

        value = float(row[feature])
        hint_text, cond = build_range_hint(feature, value, stats[feature], width_ratio)
        conditions.append(cond)

        # 按当前所有条件过滤
        mask = pd.Series(True, index=current_candidates.index)
        for c in conditions:
            mask = mask & apply_condition(current_candidates, c)

        current_candidates = current_candidates[mask]
        candidate_counts.append(int(len(current_candidates)))

        hints.append({"tier": tier, "text": hint_text})

        if len(current_candidates) == 1:
            # 已经唯一
            return hints, candidate_counts

    # 用完 max_hints 仍然不唯一
    raise RuntimeError(
        f"Could not get a unique solution within {max_hints} hints "
        f"(last candidates: {len(current_candidates)})"
    )


# ============ 生成一局题目 ============

def generate_one_challenge(
    df: pd.DataFrame,
    difficulty: str,
    seed: int,
    max_attempts: int = 300,
) -> Dict:
    """
    从数据集中随机选一行，尝试生成一个唯一解的挑战。
    difficulty 决定提示的数量和区间宽度。
    """
    # 难度控制：越难，提示越多、范围越窄
    if difficulty == "easy":
        max_hints = 4
        width_ratio = 0.10   # 区间 = 全局范围的 10%
    elif difficulty == "hard":
        max_hints = 8
        width_ratio = 0.04   # 更窄
    else:  # medium
        max_hints = 6
        width_ratio = 0.06

    stats = compute_feature_stats(df)

    random.seed(seed)
    indices = df.index.tolist()
    random.shuffle(indices)

    attempt = 0
    last_error = None

    for idx in indices:
        attempt += 1
        if attempt > max_attempts:
            break

        try:
            hints, counts = ensure_unique_solution(
                df, idx, stats, max_hints=max_hints, width_ratio=width_ratio
            )
            row = df.loc[idx]

            # 题面展示的特征（可以根据需要改）
            shown_features = []
            if "color" in df.columns:
                shown_features.append("color")
            shown_features += ["alcohol", "volatile acidity", "density"]

            instance_features = {
                f: float(row[f]) for f in FEATURES_ORDERED if f in df.columns
            }
            color = str(row["color"]) if "color" in df.columns else None

            challenge_id = f"wine-{seed}-{idx}"

            challenge = {
                "challenge_id": challenge_id,
                "version": 1,
                "meta": {
                    "dataset": "winequality-combined",
                    "difficulty": difficulty,
                    "seed": seed,
                    "attempt": attempt,
                    "width_ratio": width_ratio,
                    "max_hints": max_hints,
                },
                "instance": {
                    "color": color,
                    "features": instance_features,
                    "shown_features": shown_features,
                },
                "hints": hints,
                "answer": {
                    "quality": int(row[TARGET_COL])
                },
                "validation": {
                    "uniqueness_check": True,
                    "candidates_after_each_tier": counts,
                },
            }
            return challenge
        except RuntimeError as e:
            last_error = e
            continue

    raise RuntimeError(
        f"Failed to generate a unique challenge after {max_attempts} attempts. "
        f"Last error: {last_error}"
    )


# ============ 命令行入口 ============

def main():
    parser = argparse.ArgumentParser(
        description="Generate a wine quality guessing challenge JSON."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="winequality-combined.csv",
        help="Path to winequality-combined.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="out",
        help="Output directory for JSON file",
    )
    parser.add_argument(
        "--difficulty",
        type=str,
        default="medium",
        choices=["easy", "medium", "hard"],
        help="Difficulty level",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = load_data(args.csv)
    challenge = generate_one_challenge(df, args.difficulty, args.seed)

    out_path = os.path.join(args.out_dir, f"{challenge['challenge_id']}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(challenge, f, indent=2)

    print(f"Challenge generated and saved to: {out_path}")


if __name__ == "__main__":
    main()