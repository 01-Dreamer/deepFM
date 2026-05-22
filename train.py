#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Yelp -> DeepFM 训练脚本
任务：用户画像 + 餐厅画像 -> 是否喜欢餐厅，输出 0~1

默认数据目录示例：
  Yelp-JSON/
    yelp_academic_dataset_business.json
    yelp_academic_dataset_review.json
    yelp_academic_dataset_user.json
    yelp_academic_dataset_checkin.json
    yelp_academic_dataset_tip.json

运行示例：
  python train.py --data-dir Yelp-JSON --model-dir artifacts/yelp_deepfm --max-reviews 200000 --epochs 5 --device cpu
"""

import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from deepctr_torch.inputs import SparseFeat, DenseFeat, get_feature_names
from deepctr_torch.models import DeepFM

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    def tqdm(x, **kwargs):
        return x


# ==============================
# 1. 业务一级类目：第一版只用 8 类
# ==============================
LEVEL1_CATEGORIES = [
    "正餐饭菜",      # 0
    "粉面小吃",      # 1
    "茶饮甜品",      # 2
    "西式快餐",      # 3
    "火锅烧烤夜宵",  # 4
    "异国料理",      # 5
    "轻食健康",      # 6
    "即时零售",      # 7
]
LEVEL1_TO_IDX = {c: i for i, c in enumerate(LEVEL1_CATEGORIES)}

# Yelp 原始 category -> 你的业务一级类目
YELP_TO_LEVEL1 = {
    # 正餐饭菜
    "Chinese": "正餐饭菜",
    "Szechuan": "正餐饭菜",
    "Cantonese": "正餐饭菜",
    "Dim Sum": "正餐饭菜",
    "Hunan": "正餐饭菜",
    "Shanghainese": "正餐饭菜",
    "American (Traditional)": "正餐饭菜",
    "American (New)": "正餐饭菜",
    "Southern": "正餐饭菜",
    "Soul Food": "正餐饭菜",

    # 粉面小吃
    "Noodles": "粉面小吃",
    "Ramen": "粉面小吃",
    "Dumplings": "粉面小吃",
    "Soup": "粉面小吃",
    "Bagels": "粉面小吃",
    "Food Stands": "粉面小吃",
    "Food Trucks": "粉面小吃",

    # 茶饮甜品
    "Coffee & Tea": "茶饮甜品",
    "Bubble Tea": "茶饮甜品",
    "Cafes": "茶饮甜品",
    "Desserts": "茶饮甜品",
    "Bakeries": "茶饮甜品",
    "Ice Cream & Frozen Yogurt": "茶饮甜品",
    "Juice Bars & Smoothies": "茶饮甜品",
    "Donuts": "茶饮甜品",
    "Cupcakes": "茶饮甜品",

    # 西式快餐
    "Fast Food": "西式快餐",
    "Burgers": "西式快餐",
    "Chicken Wings": "西式快餐",
    "Chicken Shop": "西式快餐",
    "Pizza": "西式快餐",
    "Italian": "西式快餐",
    "Sandwiches": "西式快餐",
    "Cheesesteaks": "西式快餐",
    "Hot Dogs": "西式快餐",

    # 火锅烧烤夜宵
    "Hot Pot": "火锅烧烤夜宵",
    "Barbeque": "火锅烧烤夜宵",
    "Kebab": "火锅烧烤夜宵",
    "Smokehouse": "火锅烧烤夜宵",
    "Cajun/Creole": "火锅烧烤夜宵",

    # 异国料理
    "Japanese": "异国料理",
    "Sushi Bars": "异国料理",
    "Korean": "异国料理",
    "Thai": "异国料理",
    "Vietnamese": "异国料理",
    "Mexican": "异国料理",
    "Indian": "异国料理",
    "Mediterranean": "异国料理",
    "Greek": "异国料理",
    "Middle Eastern": "异国料理",
    "Latin American": "异国料理",
    "Tex-Mex": "异国料理",
    "Steakhouses": "异国料理",

    # 轻食健康
    "Salad": "轻食健康",
    "Vegetarian": "轻食健康",
    "Vegan": "轻食健康",
    "Health Markets": "轻食健康",
    "Gluten-Free": "轻食健康",
    "Poke": "轻食健康",

    # 即时零售
    "Grocery": "即时零售",
    "Convenience Stores": "即时零售",
    "Fruits & Veggies": "即时零售",
    "Specialty Food": "即时零售",
    "Drugstores": "即时零售",
    "Pharmacy": "即时零售",
    "Flowers & Gifts": "即时零售",
    "Florists": "即时零售",
    "Pet Stores": "即时零售",
}

PRICE_MAP = {
    "1": "0-20",
    "2": "20-40",
    "3": "40-80",
    "4": "80+",
}
PRICE_BUCKETS = ["UNK", "0-20", "20-40", "40-80", "80+"]


def safe_json(line: str):
    try:
        return json.loads(line)
    except Exception:
        return None


def parse_categories(categories: Any) -> List[str]:
    if not categories or not isinstance(categories, str):
        return []
    return [c.strip() for c in categories.split(",") if c.strip()]


def categories_to_level1_vector(categories: Any) -> np.ndarray:
    """把 Yelp categories 映射到 8 维业务一级类目 multi-hot/分布向量。"""
    vec = np.zeros(len(LEVEL1_CATEGORIES), dtype="float32")
    for cat in parse_categories(categories):
        mapped = YELP_TO_LEVEL1.get(cat)
        if mapped is not None:
            vec[LEVEL1_TO_IDX[mapped]] += 1.0
    s = vec.sum()
    if s > 0:
        vec = vec / s
    return vec


def restaurant_main_level1(categories: Any) -> str:
    vec = categories_to_level1_vector(categories)
    if vec.sum() <= 0:
        return "UNK"
    return LEVEL1_CATEGORIES[int(np.argmax(vec))]


def parse_price_bucket(attributes: Any) -> str:
    if not isinstance(attributes, dict):
        return "UNK"
    v = attributes.get("RestaurantsPriceRange2")
    if v is None:
        return "UNK"
    return PRICE_MAP.get(str(v), "UNK")


def rating_weight(stars: float) -> float:
    if stars >= 5:
        return 2.0
    if stars >= 4:
        return 1.0
    if stars <= 1:
        return -2.0
    if stars <= 2:
        return -1.0
    return 0.0


def read_checkin_counts(path: Path) -> Dict[str, int]:
    counts = defaultdict(int)
    if not path.exists():
        return counts
    print(f"读取 checkin: {path}")
    with path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="checkin"):
            obj = safe_json(line)
            if not obj:
                continue
            bid = obj.get("business_id")
            dates = obj.get("date", "")
            if bid and dates:
                counts[bid] = len([x for x in dates.split(",") if x.strip()])
    return counts


def read_tip_counts(path: Path) -> Dict[str, int]:
    counts = defaultdict(int)
    if not path.exists():
        return counts
    print(f"读取 tip: {path}")
    with path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="tip"):
            obj = safe_json(line)
            if not obj:
                continue
            bid = obj.get("business_id")
            if bid:
                counts[bid] += 1
    return counts


def build_business_profile(data_dir: Path, use_checkin_tip: bool) -> pd.DataFrame:
    business_path = data_dir / "yelp_academic_dataset_business.json"
    if not business_path.exists():
        raise FileNotFoundError(f"找不到 {business_path}")

    checkin_counts = read_checkin_counts(data_dir / "yelp_academic_dataset_checkin.json") if use_checkin_tip else defaultdict(int)
    tip_counts = read_tip_counts(data_dir / "yelp_academic_dataset_tip.json") if use_checkin_tip else defaultdict(int)

    rows = []
    print(f"读取 business: {business_path}")
    with business_path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="business"):
            obj = safe_json(line)
            if not obj:
                continue
            bid = obj.get("business_id")
            cats = obj.get("categories")
            vec = categories_to_level1_vector(cats)
            if not bid or vec.sum() <= 0:
                # 无法映射到我们的业务类目，直接过滤
                continue

            rows.append({
                "business_id": bid,
                "name": obj.get("name", ""),
                "city": obj.get("city", ""),
                "state": obj.get("state", ""),
                "categories": cats or "",
                "restaurant_level1": LEVEL1_CATEGORIES[int(np.argmax(vec))],
                "restaurant_price_bucket": parse_price_bucket(obj.get("attributes")),
                "restaurant_stars": float(obj.get("stars") or 0.0),
                "restaurant_review_count_log": math.log1p(float(obj.get("review_count") or 0.0)),
                "restaurant_is_open": float(obj.get("is_open") or 0.0),
                "checkin_count_log": math.log1p(float(checkin_counts.get(bid, 0))),
                "tip_count_log": math.log1p(float(tip_counts.get(bid, 0))),
                # 保存餐厅自身的 8 维类目分布，主要用于构造用户画像
                **{f"restaurant_level1_vec_{i}": float(vec[i]) for i in range(len(LEVEL1_CATEGORIES))},
            })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("没有读到可用的餐饮/即时零售商家，请检查映射规则。")

    print(f"可用商家数: {len(df):,}")
    print(df["restaurant_level1"].value_counts())
    return df


def scan_reviews_and_build_rows(
    data_dir: Path,
    business_df: pd.DataFrame,
    max_reviews: int,
    profile_review_limit: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    review_path = data_dir / "yelp_academic_dataset_review.json"
    if not review_path.exists():
        raise FileNotFoundError(f"找不到 {review_path}")

    random.seed(seed)
    business_map = business_df.set_index("business_id").to_dict(orient="index")
    valid_business_ids = set(business_map.keys())

    # 用户画像累积器
    user_level1_scores = defaultdict(lambda: np.zeros(len(LEVEL1_CATEGORIES), dtype="float32"))
    user_price_scores = defaultdict(Counter)
    user_liked = defaultdict(int)
    user_disliked = defaultdict(int)
    user_review_cnt = defaultdict(int)
    user_dates_min = {}
    user_dates_max = {}

    rows = []
    scanned = 0
    print(f"读取 review: {review_path}")
    with review_path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="review"):
            if profile_review_limit > 0 and scanned >= profile_review_limit:
                break
            scanned += 1

            obj = safe_json(line)
            if not obj:
                continue
            uid = obj.get("user_id")
            bid = obj.get("business_id")
            stars = obj.get("stars")
            if not uid or bid not in valid_business_ids or stars is None:
                continue
            stars = float(stars)

            binfo = business_map[bid]
            bvec = np.array([binfo[f"restaurant_level1_vec_{i}"] for i in range(len(LEVEL1_CATEGORIES))], dtype="float32")
            w = rating_weight(stars)

            # 用户画像：高评分加分，低评分扣分
            user_level1_scores[uid] += w * bvec
            user_review_cnt[uid] += 1
            if stars >= 4:
                user_liked[uid] += 1
                user_price_scores[uid][binfo["restaurant_price_bucket"]] += 1
            elif stars <= 2:
                user_disliked[uid] += 1

            # 活跃天数
            d = obj.get("date")
            if d:
                date_s = d[:10]
                if uid not in user_dates_min or date_s < user_dates_min[uid]:
                    user_dates_min[uid] = date_s
                if uid not in user_dates_max or date_s > user_dates_max[uid]:
                    user_dates_max[uid] = date_s

            # 训练样本：4/5星为正样本，1/2星为负样本，3星丢弃
            if stars >= 4:
                label = 1
            elif stars <= 2:
                label = 0
            else:
                continue

            if len(rows) < max_reviews:
                rows.append({"user_id": uid, "business_id": bid, "label": label})

    sample_df = pd.DataFrame(rows)
    if sample_df.empty:
        raise RuntimeError("没有构造出训练样本。")

    # 轻微平衡正负样本：避免全是高评分
    vc = sample_df["label"].value_counts()
    print("原始样本 label 分布:")
    print(vc)
    if len(vc) == 2:
        pos_df = sample_df[sample_df["label"] == 1]
        neg_df = sample_df[sample_df["label"] == 0]
        max_pos = min(len(pos_df), max(len(neg_df) * 2, 1))
        pos_df = pos_df.sample(n=max_pos, random_state=seed) if len(pos_df) > max_pos else pos_df
        sample_df = pd.concat([pos_df, neg_df], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)

    print("平衡后样本 label 分布:")
    print(sample_df["label"].value_counts())

    # 构造用户画像 DataFrame
    profile_rows = []
    for uid, vec in user_level1_scores.items():
        vec = np.maximum(vec, 0)
        s = float(vec.sum())
        if s > 0:
            vec = vec / s

        price_bucket = "UNK"
        if user_price_scores[uid]:
            price_bucket = user_price_scores[uid].most_common(1)[0][0]

        active_days = 0
        if uid in user_dates_min and uid in user_dates_max:
            try:
                d1 = datetime.strptime(user_dates_min[uid], "%Y-%m-%d")
                d2 = datetime.strptime(user_dates_max[uid], "%Y-%m-%d")
                active_days = max((d2 - d1).days, 0)
            except Exception:
                active_days = 0

        profile_rows.append({
            "user_id": uid,
            "user_price_bucket": price_bucket,
            "user_review_count_log": math.log1p(float(user_review_cnt[uid])),
            # 先占位，后面会用 user.json 的 average_stars 覆盖
            "user_average_stars": 3.8,
            "user_liked_count_log": math.log1p(float(user_liked[uid])),
            "user_disliked_count_log": math.log1p(float(user_disliked[uid])),
            "user_active_days_norm": min(active_days / 3650.0, 1.0),
            **{f"user_level1_pref_{i}": float(vec[i]) for i in range(len(LEVEL1_CATEGORIES))},
        })

    user_profile_df = pd.DataFrame(profile_rows)
    return sample_df, user_profile_df


def enrich_user_profile_from_user_json(data_dir: Path, user_profile_df: pd.DataFrame) -> pd.DataFrame:
    user_path = data_dir / "yelp_academic_dataset_user.json"
    if not user_path.exists():
        print("未找到 user.json，跳过用户基础信息增强。")
        return user_profile_df

    need_users = set(user_profile_df["user_id"].unique())
    found = {}
    print(f"读取 user.json 中相关用户: {user_path}")
    with user_path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="user"):
            obj = safe_json(line)
            if not obj:
                continue
            uid = obj.get("user_id")
            if uid in need_users:
                found[uid] = {
                    "user_id": uid,
                    "user_review_count_log_json": math.log1p(float(obj.get("review_count") or 0.0)),
                    "user_average_stars_json": float(obj.get("average_stars") or 3.8),
                }
                if len(found) >= len(need_users):
                    break

    if not found:
        return user_profile_df

    info_df = pd.DataFrame(found.values())
    out = user_profile_df.merge(info_df, on="user_id", how="left")
    out["user_review_count_log"] = out["user_review_count_log_json"].fillna(out["user_review_count_log"])
    out["user_average_stars"] = out["user_average_stars_json"].fillna(out["user_average_stars"])
    out = out.drop(columns=[c for c in ["user_review_count_log_json", "user_average_stars_json"] if c in out.columns])
    return out


def build_training_table(sample_df: pd.DataFrame, user_profile_df: pd.DataFrame, business_df: pd.DataFrame) -> pd.DataFrame:
    # 只保留模型真正需要的餐厅字段
    business_cols = [
        "business_id", "name", "city", "state", "categories",
        "restaurant_level1", "restaurant_price_bucket",
        "restaurant_stars", "restaurant_review_count_log", "restaurant_is_open",
        "checkin_count_log", "tip_count_log",
    ]
    df = sample_df.merge(user_profile_df, on="user_id", how="left").merge(
        business_df[business_cols], on="business_id", how="left"
    )

    # 缺失值兜底
    for i in range(len(LEVEL1_CATEGORIES)):
        df[f"user_level1_pref_{i}"] = df[f"user_level1_pref_{i}"].fillna(0.0)
    df["user_price_bucket"] = df["user_price_bucket"].fillna("UNK")
    df["user_review_count_log"] = df["user_review_count_log"].fillna(0.0)
    df["user_average_stars"] = df["user_average_stars"].fillna(3.8)
    df["user_liked_count_log"] = df["user_liked_count_log"].fillna(0.0)
    df["user_disliked_count_log"] = df["user_disliked_count_log"].fillna(0.0)
    df["user_active_days_norm"] = df["user_active_days_norm"].fillna(0.0)

    df["restaurant_level1"] = df["restaurant_level1"].fillna("UNK")
    df["restaurant_price_bucket"] = df["restaurant_price_bucket"].fillna("UNK")
    for c in ["restaurant_stars", "restaurant_review_count_log", "restaurant_is_open", "checkin_count_log", "tip_count_log"]:
        df[c] = df[c].fillna(0.0)

    # 用户-餐厅一级类目匹配分：用户对该餐厅一级类目的偏好值
    def match_score(row):
        cat = row["restaurant_level1"]
        idx = LEVEL1_TO_IDX.get(cat)
        if idx is None:
            return 0.0
        return float(row[f"user_level1_pref_{idx}"])

    df["level1_match_score"] = df.apply(match_score, axis=1)
    return df


def fit_sparse_mappings(df: pd.DataFrame, sparse_features: List[str]) -> Dict[str, Dict[str, int]]:
    mappings = {}
    for col in sparse_features:
        values = set(df[col].astype(str).fillna("UNK").unique().tolist())
        values.add("UNK")
        sorted_values = sorted(values)
        mappings[col] = {v: i for i, v in enumerate(sorted_values)}
    return mappings


def apply_sparse_mappings(df: pd.DataFrame, mappings: Dict[str, Dict[str, int]]) -> pd.DataFrame:
    out = df.copy()
    for col, mp in mappings.items():
        out[col] = out[col].astype(str).fillna("UNK").map(lambda x: mp.get(x, mp["UNK"])).astype("int64")
    return out


def make_model(sparse_features: List[str], dense_features: List[str], feature_max_idx: Dict[str, int], embedding_dim: int, device: str) -> DeepFM:
    feature_columns = [
        SparseFeat(feat, vocabulary_size=feature_max_idx[feat] + 1, embedding_dim=embedding_dim)
        for feat in sparse_features
    ] + [
        DenseFeat(feat, 1)
        for feat in dense_features
    ]

    model = DeepFM(
        linear_feature_columns=feature_columns,
        dnn_feature_columns=feature_columns,
        task="binary",
        dnn_hidden_units=(128, 64),
        dnn_dropout=0.2,
        device=device,
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["binary_crossentropy"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="Yelp-JSON")
    parser.add_argument("--model-dir", type=str, default="artifacts/yelp_deepfm")
    parser.add_argument("--max-reviews", type=int, default=200000, help="最多收集多少条训练样本")
    parser.add_argument("--profile-review-limit", type=int, default=1200000, help="最多扫描多少条 review 用于画像统计，0 表示不限制")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--embedding-dim", type=int, default=8)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--use-checkin-tip", action="store_true", help="加入 checkin_count_log/tip_count_log 两个餐厅热度特征")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print("device:", device)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    business_df = build_business_profile(data_dir, use_checkin_tip=args.use_checkin_tip)
    sample_df, user_profile_df = scan_reviews_and_build_rows(
        data_dir=data_dir,
        business_df=business_df,
        max_reviews=args.max_reviews,
        profile_review_limit=args.profile_review_limit,
        seed=args.seed,
    )
    user_profile_df = enrich_user_profile_from_user_json(data_dir, user_profile_df)
    data = build_training_table(sample_df, user_profile_df, business_df)

    # 模型字段
    sparse_features = [
        "user_price_bucket",
        "restaurant_level1",
        "restaurant_price_bucket",
    ]

    dense_features = [f"user_level1_pref_{i}" for i in range(len(LEVEL1_CATEGORIES))] + [
        "user_review_count_log",
        "user_average_stars",
        "user_liked_count_log",
        "user_disliked_count_log",
        "user_active_days_norm",
        "restaurant_stars",
        "restaurant_review_count_log",
        "restaurant_is_open",
        "level1_match_score",
    ]
    if args.use_checkin_tip:
        dense_features += ["checkin_count_log", "tip_count_log"]

    # 保存原始 profile，predict.py 会用
    user_profile_df.to_parquet(model_dir / "user_profiles.parquet", index=False)
    business_df.to_parquet(model_dir / "business_profiles.parquet", index=False)

    # Sparse 编码
    sparse_mappings = fit_sparse_mappings(data, sparse_features)
    data_enc = apply_sparse_mappings(data, sparse_mappings)
    feature_max_idx = {col: max(mp.values()) for col, mp in sparse_mappings.items()}

    # Dense 归一化
    scaler = MinMaxScaler()
    data_enc[dense_features] = scaler.fit_transform(data_enc[dense_features].astype("float32"))

    train_df, val_df = train_test_split(
        data_enc,
        test_size=0.2,
        random_state=args.seed,
        stratify=data_enc["label"] if data_enc["label"].nunique() == 2 else None,
    )

    model = make_model(sparse_features, dense_features, feature_max_idx, args.embedding_dim, device)
    feature_names = sparse_features + dense_features

    train_input = {name: train_df[name].values for name in feature_names}
    val_input = {name: val_df[name].values for name in feature_names}

    print("开始训练 DeepFM...")
    model.fit(
        train_input,
        train_df["label"].values,
        batch_size=args.batch_size,
        epochs=args.epochs,
        verbose=2,
        validation_data=(val_input, val_df["label"].values),
    )

    pred = model.predict(val_input, batch_size=args.batch_size)
    y_true = val_df["label"].values
    try:
        auc = roc_auc_score(y_true, pred)
        ll = log_loss(y_true, pred)
        print(f"Validation AUC: {auc:.4f}")
        print(f"Validation LogLoss: {ll:.4f}")
    except Exception as e:
        print("评估失败:", e)

    # 保存模型和预处理器
    torch.save(model.state_dict(), model_dir / "deepfm_state_dict.pt")
    joblib.dump(scaler, model_dir / "scaler.pkl")

    metadata = {
        "level1_categories": LEVEL1_CATEGORIES,
        "price_buckets": PRICE_BUCKETS,
        "sparse_features": sparse_features,
        "dense_features": dense_features,
        "sparse_mappings": sparse_mappings,
        "feature_max_idx": feature_max_idx,
        "embedding_dim": args.embedding_dim,
        "use_checkin_tip": args.use_checkin_tip,
        "global_user_average_stars": float(data["user_average_stars"].mean()),
        "global_restaurant_stars": float(data["restaurant_stars"].mean()),
    }
    with (model_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"训练完成，产物已保存到: {model_dir}")
    print("下一步示例：")
    print(f"python predict.py --model-dir {model_dir} --user-id <YELP_USER_ID> --business-id <YELP_BUSINESS_ID>")


if __name__ == "__main__":
    main()