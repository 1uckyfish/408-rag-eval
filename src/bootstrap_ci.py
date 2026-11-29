# -*- coding: utf-8 -*-
"""对主结论做 bootstrap 置信区间（纯标准库，不需要 pandas/numpy）。

为什么需要：现在所有差值（overlap +2.6pt、1024/64 +7.7pt、dense −8.8pt）都只有点估计，
被问"这是不是噪声"时无法回答。这里对**同一批 query** 做有放回重采样，
给出每个差值的 95% 区间和双侧 p 值。

用法：
    py -3 src/bootstrap_ci.py                # 2000 次重采样，约 20 秒
    py -3 src/bootstrap_ci.py --b 5000       # 更稳，慢一点

输出：
    results/bootstrap_ci.csv   每行一个对比：点估计 / 95% 区间 / p 值
"""
import argparse
import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chunker import chunk
from eval import build_index, drop_empty_gold, load_corpus, load_queries, paragraphs
from metrics import recall_at_k

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "bootstrap_ci.csv")

SIZES = [128, 256, 512, 1024]
OVERLAPS = [0, 64]
K = 5


def bm25_per_query(docs, queries):
    """跑 8 组 BM25 配置，返回 {配置名: {qid: (r5, r1)}}。"""
    out = {}
    for size in SIZES:
        for ov in OVERLAPS:
            chunks, index = build_index(docs, size, ov)
            res = {}
            for q in queries:
                ranked = index.search(q["query"], top_k=K)
                covered = [chunks[i]["covered"] for i, _ in ranked]
                gold = {(g["doc"], g["para"]) for g in q["gold"]}
                res[q["qid"]] = (recall_at_k(covered, gold, 5),
                                 recall_at_k(covered, gold, 1))
            out[f"bm25 {size}/{ov}"] = res
            print(f"  bm25 {size}/{ov}: " +
                  f"r@5={sum(v[0] for v in res.values()) / len(res):.4f}")
    return out


def read_csv_cols(path, cols):
    """把 results/*.csv 读成 {qid: {列名: 值}}。"""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8-sig") as f:
        return {r["qid"]: {c: float(r[c]) for c in cols} for r in csv.DictReader(f)}


def mean(xs):
    return sum(xs) / len(xs)


def percentile(sorted_xs, q):
    """线性插值分位数（q 取 0~1）。"""
    if not sorted_xs:
        return float("nan")
    pos = (len(sorted_xs) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    return sorted_xs[lo] + (sorted_xs[hi] - sorted_xs[lo]) * (pos - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=2000, help="重采样次数")
    ap.add_argument("--seed", type=int, default=20261129)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    docs = load_corpus(os.path.join(ROOT, "data", "corpus"))
    queries = drop_empty_gold(load_queries(os.path.join(ROOT, "data", "queries.jsonl")))[0]
    print(f"语料 {len(docs)} 篇，query {len(queries)} 条（N 与评测一致）")

    per = bm25_per_query(docs, queries)
    dense = read_csv_cols(os.path.join(ROOT, "results", "dense_512_0.csv"),
                          ["recall", "mrr"])
    if dense:
        per["dense 512/0"] = {q: (v["recall"], 0.0) for q, v in dense.items()}
    rr = read_csv_cols(os.path.join(ROOT, "results", "rerank_512_0_top20.csv"),
                       ["base_r5", "rr_r5"])
    if rr:
        per["bm25 512/0 (rerank 前)"] = {q: (v["base_r5"], 0.0) for q, v in rr.items()}
        per["rerank 512/0 top-20"] = {q: (v["rr_r5"], 0.0) for q, v in rr.items()}
    rp = read_csv_cols(os.path.join(ROOT, "results", "rerank_512_0_top20_para.csv"),
                       ["base_r5", "rr_r5"])
    if rp:
        per["rerank(段) 512/0 top-20"] = {q: (v["rr_r5"], 0.0) for q, v in rp.items()}

    # 只保留在所有配置里都出现的 qid，保证配对比较
    qids = sorted(set.intersection(*[set(v) for v in per.values()]))
    n = len(qids)

    # 每个配置的 recall@5 向量
    vec = {name: [per[name][q][0] for q in qids] for name in per}
    vec1 = {name: [per[name][q][1] for q in qids] for name in per}

    # 重采样下标（同一批下标喂给所有配置 => 配对 bootstrap）
    idxs = [[rng.randrange(n) for _ in range(n)] for _ in range(args.b)]

    def boot_diff(a, b):
        """a - b 的 bootstrap 分布。"""
        va, vb = vec[a], vec[b]
        return [mean([va[i] for i in ix]) - mean([vb[i] for i in ix]) for ix in idxs]

    def boot_mean(a):
        va = vec[a]
        return [mean([va[i] for i in ix]) for ix in idxs]

    rows = []

    # 1) 每个配置的绝对区间
    for name in ["bm25 128/0", "bm25 256/0", "bm25 512/0", "bm25 512/64",
                 "bm25 1024/0", "bm25 1024/64", "dense 512/0",
                 "rerank 512/0 top-20", "rerank(段) 512/0 top-20"]:
        if name not in vec:
            continue
        dist = sorted(boot_mean(name))
        rows.append({
            "对比": name, "指标": "recall@5", "点估计": f"{mean(vec[name]):.4f}",
            "下限95": f"{percentile(dist, 0.025):.4f}",
            "上限95": f"{percentile(dist, 0.975):.4f}",
            "p值": "", "解读": "绝对水平",
        })

    # 2) 关键差值
    compares = [
        ("bm25 512/64", "bm25 512/0", "overlap 0->64（512 上）"),
        ("bm25 128/64", "bm25 128/0", "overlap 0->64（128 上）"),
        ("bm25 1024/64", "bm25 512/0", "1024/64 对默认 512/0"),
        ("bm25 512/0", "bm25 128/0", "512/0 对 128/0"),
        ("dense 512/0", "bm25 512/0", "dense 对 BM25（512/0）"),
        ("rerank 512/0 top-20", "bm25 512/0 (rerank 前)", "rerank 对不重排"),
        ("rerank(段) 512/0 top-20", "bm25 512/0 (rerank 前)", "rerank(段) 对不重排"),
    ]
    for a, b, label in compares:
        if a not in vec or b not in vec:
            continue
        dist = sorted(boot_diff(a, b))
        point = mean(vec[a]) - mean(vec[b])
        lo, hi = percentile(dist, 0.025), percentile(dist, 0.975)
        # 双侧 p：重采样里方向相反的比例 ×2
        wrong = sum(1 for d in dist if (d <= 0) == (point > 0))
        p = min(1.0, 2.0 * wrong / len(dist))
        verdict = "不含 0（稳）" if (lo > 0 or hi < 0) else "跨 0（不能下定论）"
        rows.append({
            "对比": label, "指标": "Δrecall@5", "点估计": f"{point:+.4f}",
            "下限95": f"{lo:+.4f}", "上限95": f"{hi:+.4f}",
            "p值": f"{p:.4f}", "解读": verdict,
        })

    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["对比", "指标", "点估计", "下限95", "上限95", "p值", "解读"])
        w.writeheader()
        w.writerows(rows)

    print(f"\nN={n}，B={args.b}，seed={args.seed}\n")
    print(f"{'对比':<28}{'点估计':>9}{'95% 区间':>20}{'p':>8}  解读")
    for r in rows:
        ci = f"[{r['下限95']}, {r['上限95']}]"
        print(f"{r['对比']:<28}{r['点估计']:>9}{ci:>20}{r['p值']:>8}  {r['解读']}")
    print(f"\n已写出 {os.path.relpath(OUT, ROOT)}")


if __name__ == "__main__":
    main()
