#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Yelp DeepFM 预测脚本

单个用户 + 单个餐厅打分：
  python predict.py --model-dir artifacts/yelp_deepfm --user-id xxx --business-id yyy

手动输入新用户 + 新餐厅：
  python predict.py --model-dir artifacts/yelp_deepfm \
    --user-pref "0.1,0.2,0.3,0.05,0.1,0.05,0.1,0.1" \
    --user-price-bucket "20-40" \
    --restaurant-level1 "茶饮甜品" \
    --restaurant-price-bucket "20-40" \
    --restaurant-stars 4.6 \
    --restaurant-review-count 0 \
    --restaurant-is-open 1

给某个用户推荐 TopK Yelp 商家：
  python predict.py --model-dir artifacts/yelp_deepfm --user-id xxx --topk 20
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Any, List

import joblib
import numpy as np
import pandas as pd
import torch

from deepctr_torch.inputs import SparseFeat, DenseFeat
from deepctr_torch.models import DeepFM


PRICE_MAP_REVERSE = {
    "1": "0-20",
    "2": "20-40",
    "3": "40-80",
    "4": "80+",
}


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
        dnn_dropout=0.0,
        device=device,
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["binary_crossentropy"])
    return model


def load_artifacts(model_dir: Path, device: str):
    with (model_dir / "metadata.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    scaler = joblib.load(model_dir / "scaler.pkl")

    model = make_model(
        sparse_features=meta["sparse_features"],
        dense_features=meta["dense_features"],
        feature_max_idx={k: int(v) for k, v in meta["feature_max_idx"].items()},
        embedding_dim=int(meta["embedding_dim"]),
        device=device,
    )
    state = torch.load(model_dir / "deepfm_state_dict.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()
    return meta, scaler, model


def parse_user_pref(s: str, n: int) -> List[float]:
    if not s:
        return [0.0] * n
    vals = [float(x.strip()) for x in s.split(",") if x.strip() != ""]
    if len(vals) != n:
        raise ValueError(f"--user-pref 需要 {n} 个数值，但你传了 {len(vals)} 个")
    total = sum(max(v, 0.0) for v in vals)
    if total > 0:
        vals = [max(v, 0.0) / total for v in vals]
    return vals


def get_user_row(args, meta: Dict[str, Any], user_profiles: pd.DataFrame) -> Dict[str, Any]:
    level1 = meta["level1_categories"]

    # 1. 优先从训练产物中的 Yelp 用户画像读取
    if args.user_id and user_profiles is not None and not user_profiles.empty:
        row = user_profiles[user_profiles["user_id"] == args.user_id]
        if len(row) > 0:
            r = row.iloc[0].to_dict()
            return {
                **{f"user_level1_pref_{i}": float(r.get(f"user_level1_pref_{i}", 0.0)) for i in range(len(level1))},
                "user_price_bucket": r.get("user_price_bucket", "UNK"),
                "user_review_count_log": float(r.get("user_review_count_log", 0.0)),
                "user_average_stars": float(r.get("user_average_stars", meta.get("global_user_average_stars", 3.8))),
                "user_liked_count_log": float(r.get("user_liked_count_log", 0.0)),
                "user_disliked_count_log": float(r.get("user_disliked_count_log", 0.0)),
                "user_active_days_norm": float(r.get("user_active_days_norm", 0.0)),
            }

    # 2. 新用户 / 手动用户画像
    pref = parse_user_pref(args.user_pref, len(level1))
    return {
        **{f"user_level1_pref_{i}": float(pref[i]) for i in range(len(level1))},
        "user_price_bucket": args.user_price_bucket or "UNK",
        "user_review_count_log": float(args.user_review_count_log),
        "user_average_stars": float(args.user_average_stars if args.user_average_stars is not None else meta.get("global_user_average_stars", 3.8)),
        "user_liked_count_log": float(args.user_liked_count_log),
        "user_disliked_count_log": float(args.user_disliked_count_log),
        "user_active_days_norm": float(args.user_active_days_norm),
    }


def get_restaurant_row(args, meta: Dict[str, Any], business_profiles: pd.DataFrame) -> Dict[str, Any]:
    # 1. 优先从训练产物中的 Yelp 商家画像读取
    if args.business_id and business_profiles is not None and not business_profiles.empty:
        row = business_profiles[business_profiles["business_id"] == args.business_id]
        if len(row) > 0:
            r = row.iloc[0].to_dict()
            return {
                "business_id": r.get("business_id", args.business_id),
                "name": r.get("name", ""),
                "city": r.get("city", ""),
                "state": r.get("state", ""),
                "restaurant_level1": r.get("restaurant_level1", "UNK"),
                "restaurant_price_bucket": r.get("restaurant_price_bucket", "UNK"),
                "restaurant_stars": float(r.get("restaurant_stars", 0.0)),
                "restaurant_review_count_log": float(r.get("restaurant_review_count_log", 0.0)),
                "restaurant_is_open": float(r.get("restaurant_is_open", 0.0)),
                "checkin_count_log": float(r.get("checkin_count_log", 0.0)),
                "tip_count_log": float(r.get("tip_count_log", 0.0)),
            }

    # 2. 新餐厅 / 手动餐厅画像
    review_count_log = math.log1p(float(args.restaurant_review_count)) if args.restaurant_review_count is not None else float(args.restaurant_review_count_log)
    return {
        "business_id": args.business_id or "new_business",
        "name": args.restaurant_name or "new_restaurant",
        "city": "",
        "state": "",
        "restaurant_level1": args.restaurant_level1 or "UNK",
        "restaurant_price_bucket": args.restaurant_price_bucket or "UNK",
        "restaurant_stars": float(args.restaurant_stars if args.restaurant_stars is not None else meta.get("global_restaurant_stars", 4.0)),
        "restaurant_review_count_log": review_count_log,
        "restaurant_is_open": float(args.restaurant_is_open),
        "checkin_count_log": float(args.checkin_count_log),
        "tip_count_log": float(args.tip_count_log),
    }


def build_feature_row(user_row: Dict[str, Any], rest_row: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    row = {}
    row.update(user_row)
    row.update(rest_row)

    level1_to_idx = {c: i for i, c in enumerate(meta["level1_categories"])}
    idx = level1_to_idx.get(row.get("restaurant_level1"))
    if idx is None:
        row["level1_match_score"] = 0.0
    else:
        row["level1_match_score"] = float(row.get(f"user_level1_pref_{idx}", 0.0))
    return row


def transform_features(df: pd.DataFrame, meta: Dict[str, Any], scaler) -> pd.DataFrame:
    out = df.copy()

    # sparse encode
    for col in meta["sparse_features"]:
        if col not in out.columns:
            out[col] = "UNK"
        mp = meta["sparse_mappings"][col]
        unk = mp.get("UNK", 0)
        out[col] = out[col].astype(str).fillna("UNK").map(lambda x: mp.get(x, unk)).astype("int64")

    # dense fill + scale
    for col in meta["dense_features"]:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = out[col].astype("float32").fillna(0.0)
    out[meta["dense_features"]] = scaler.transform(out[meta["dense_features"]])
    return out


def predict_df(df: pd.DataFrame, meta: Dict[str, Any], scaler, model, batch_size: int = 1024) -> np.ndarray:
    data = transform_features(df, meta, scaler)
    feature_names = meta["sparse_features"] + meta["dense_features"]
    model_input = {name: data[name].values for name in feature_names}
    pred = model.predict(model_input, batch_size=batch_size)
    return pred.reshape(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default="artifacts/yelp_deepfm")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--batch-size", type=int, default=1024)

    # Yelp 老用户 / 老商家
    parser.add_argument("--user-id", type=str, default=None)
    parser.add_argument("--business-id", type=str, default=None)

    # 新用户画像
    parser.add_argument("--user-pref", type=str, default="", help="8 维一级类目偏好，用逗号分隔，例如 0.1,0.2,...")
    parser.add_argument("--user-price-bucket", type=str, default="UNK", choices=["UNK", "0-20", "20-40", "40-80", "80+"])
    parser.add_argument("--user-review-count-log", type=float, default=0.0)
    parser.add_argument("--user-average-stars", type=float, default=None)
    parser.add_argument("--user-liked-count-log", type=float, default=0.0)
    parser.add_argument("--user-disliked-count-log", type=float, default=0.0)
    parser.add_argument("--user-active-days-norm", type=float, default=0.0)

    # 新餐厅画像
    parser.add_argument("--restaurant-name", type=str, default="")
    parser.add_argument("--restaurant-level1", type=str, default="正餐饭菜")
    parser.add_argument("--restaurant-price-bucket", type=str, default="UNK", choices=["UNK", "0-20", "20-40", "40-80", "80+"])
    parser.add_argument("--restaurant-stars", type=float, default=None)
    parser.add_argument("--restaurant-review-count", type=float, default=None)
    parser.add_argument("--restaurant-review-count-log", type=float, default=0.0)
    parser.add_argument("--restaurant-is-open", type=float, default=1.0)
    parser.add_argument("--checkin-count-log", type=float, default=0.0)
    parser.add_argument("--tip-count-log", type=float, default=0.0)

    # 推荐 TopK：给 user_id 或手动用户画像，对所有保存的 business_profiles 打分
    parser.add_argument("--topk", type=int, default=0)
    parser.add_argument("--max-candidates", type=int, default=50000, help="TopK 模式最多给多少个商家打分")

    args = parser.parse_args()
    model_dir = Path(args.model_dir)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    meta, scaler, model = load_artifacts(model_dir, device)

    user_profiles_path = model_dir / "user_profiles.parquet"
    business_profiles_path = model_dir / "business_profiles.parquet"
    user_profiles = pd.read_parquet(user_profiles_path) if user_profiles_path.exists() else pd.DataFrame()
    business_profiles = pd.read_parquet(business_profiles_path) if business_profiles_path.exists() else pd.DataFrame()

    user_row = get_user_row(args, meta, user_profiles)

    if args.topk and args.topk > 0:
        if business_profiles.empty:
            raise RuntimeError("找不到 business_profiles.parquet，无法 TopK 推荐。")
        cands = business_profiles.head(args.max_candidates).copy()
        rows = []
        for _, r in cands.iterrows():
            rest_row = {
                "business_id": r.get("business_id", ""),
                "name": r.get("name", ""),
                "city": r.get("city", ""),
                "state": r.get("state", ""),
                "restaurant_level1": r.get("restaurant_level1", "UNK"),
                "restaurant_price_bucket": r.get("restaurant_price_bucket", "UNK"),
                "restaurant_stars": float(r.get("restaurant_stars", 0.0)),
                "restaurant_review_count_log": float(r.get("restaurant_review_count_log", 0.0)),
                "restaurant_is_open": float(r.get("restaurant_is_open", 0.0)),
                "checkin_count_log": float(r.get("checkin_count_log", 0.0)),
                "tip_count_log": float(r.get("tip_count_log", 0.0)),
            }
            rows.append(build_feature_row(user_row, rest_row, meta))

        pred = predict_df(pd.DataFrame(rows), meta, scaler, model, batch_size=args.batch_size)
        out = pd.DataFrame(rows)
        out["score"] = pred
        cols = ["score", "business_id", "name", "city", "state", "restaurant_level1", "restaurant_stars", "restaurant_price_bucket"]
        out = out.sort_values("score", ascending=False).head(args.topk)
        pd.set_option("display.max_colwidth", 80)
        print(out[cols].to_string(index=False))
        return

    rest_row = get_restaurant_row(args, meta, business_profiles)
    row = build_feature_row(user_row, rest_row, meta)
    pred = predict_df(pd.DataFrame([row]), meta, scaler, model, batch_size=args.batch_size)[0]

    print("like_score:", round(float(pred), 6))
    print("restaurant:", rest_row.get("name", ""), rest_row.get("business_id", ""))
    print("restaurant_level1:", rest_row.get("restaurant_level1"))
    print("level1_match_score:", round(float(row.get("level1_match_score", 0.0)), 6))


if __name__ == "__main__":
    main()
