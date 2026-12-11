"""ベース → 調整後で、問題ごとの正解（人の多数派の1位を選べたか）がどう変わったかを見る
使い方（pj-5 の一番上で）: python compare_choices.py runs_ft/cv_sw10/cv_questions.csv "votes_*.csv"
"""
import csv, glob, sys
from collections import Counter, defaultdict
import pandas as pd

d = pd.read_csv(sys.argv[1])
tops = defaultdict(list)
for p in sorted(glob.glob(sys.argv[2] if len(sys.argv) > 2 else "votes_*.csv")):
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        if r.get("status", "answered") == "answered" and r["rank"] == "1":
            tops[f"{r['set_id'].split('_')[0]}:{r['question_id']}"].append(r["source"])

def human(key):
    c = Counter(tops[key]).most_common()
    best = [s for s, n in c if n == c[0][1]]
    return "/".join(sorted(best)), " ".join(f"{s}:{n}" for s, n in c)

def mark(x):
    return "○" if x == 1 else ("△" if x > 0 else "×")  # △ = 人の1位が同数で、その片方を選んだ

d["人の1位"], d["人の票"] = zip(*d.key.map(human))
d["ベース"] = d.base_majority.map(mark)
d["調整後"] = d.finetuned_majority.map(mark)

print("===== 正解の変わり方（○ 正解・△ 同数の片方・× 外れ） =====")
print(pd.crosstab(d["ベース"], d["調整後"], rownames=["ベース"], colnames=["調整後"], margins=True, margins_name="計"))

cols = ["key", "genre", "人の1位", "人の票", "base_choice", "ベース", "finetuned_choice", "調整後"]
ch = d[d.base_choice != d.finetuned_choice].sort_values(["ベース", "調整後"])
print(f"\n===== 選び方が変わった問題（{len(ch)}問） =====")
print(ch[cols].to_string(index=False))

print("\n===== 人の1位ごとの正解数（○） =====")
for name, col in [("ベース", "base_majority"), ("調整後", "finetuned_majority"), ("いつもMR1", "always_MR1_majority")]:
    print(name, {h: int((g[col] == 1).sum()) for h, g in d.groupby("人の1位")}, "／ 問題数", d.groupby("人の1位").size().to_dict())
