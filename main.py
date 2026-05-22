import json
from collections import Counter

business_path = "./Yelp-JSON/yelp_academic_dataset_business.json"

category_counter = Counter()

with open(business_path, "r", encoding="utf-8") as f:
    for line in f:
        obj = json.loads(line)
        cats = obj.get("categories")
        if not cats:
            continue

        for cat in cats.split(","):
            cat = cat.strip()
            category_counter[cat] += 1

print("Yelp 原始唯一 category 数量:", len(category_counter))

print("\nTop 50 categories:")
for cat, cnt in category_counter.most_common(50):
    print(cat, cnt)