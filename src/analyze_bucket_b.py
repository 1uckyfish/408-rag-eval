"""桶 B 上的重排：只看"召回到了但没排第一"的 query。

为什么单独看：全局 159 条里 123 条 BM25 已经 recall@5=1（其中 55 条其实排到了第一），
天花板效应会把重排的效果稀释掉。桶 B 是唯一"有纯排序空间"的子集。

数据来源：results/rerank_512_0_top20.csv 与 _para.csv 里已有逐题的 base_*/rr_*，
重排是逐 query 独立的，所以"先全局重排再取子集"与"只在子集上重排"等价——
这里不需要再跑模型。

用法：
    py -3 src/analyze_bucket_b.py
"""
import csv
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK = os.path.join(ROOT, "results", "rerank_512_0_top20.csv")
PARA = os.path.join(ROOT, "results", "rerank_512_0_top20_para.csv")
OUT = os.path.join(ROOT, "results", "bucket_b_rerank.csv")

B = 2000
SEED = 20261202


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["qid"]: r for r in csv.DictReader(f)}


def bucket_b(rows):
    """base_r5=1 且 base_r1=0：召回到了、但没排第一。"""
    return [q for q, r in rows.items()
            if float(r["base_r5"]) == 1.0 and float(r["base_r1"]) == 0.0]


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def boot_delta(pairs, b=B, seed=SEED):
    """配对 bootstrap：同一组重采样下标同时用到两列上，返回 (点估计, 下限, 上限)。"""
    rnd = random.Random(seed)
    base = [p[0] for p in pairs]
    new = [p[1] for p in pairs]
    d0 = mean(new) - mean(base)
    deltas = []
    n = len(pairs)
    for _ in range(b):
        idx = [rnd.randrange(n) for _ in range(n)]
        deltas.append(mean([new[i] for i in idx]) - mean([base[i] for i in idx]))
    deltas.sort()
    return d0, deltas[int(0.025 * b)], deltas[int(0.975 * b)]


def pct(x, n):
    return f"{x}/{n} = {x / n:.1%}" if n else "—"


def main():
    chunk = read(CHUNK)
    para = read(PARA) if os.path.exists(PARA) else {}
    qids = bucket_b(chunk)
    if not qids:
        print("没有桶 B 的 query")
        return 1

    n = len(qids)
    b1 = [float(chunk[q]["base_r1"]) for q in qids]
    c1 = [float(chunk[q]["rr_r1"]) for q in qids]
    c5 = [float(chunk[q]["rr_r5"]) for q in qids]
    p1 = [float(para[q]["rr_r1"]) for q in qids] if para else []
    p5 = [float(para[q]["rr_r5"]) for q in qids] if para else []

    print(f"桶 B：{n} 条（基线 recall@5 = 1、recall@1 = 0）")
    print("注：docs/06 里的桶 B 是 55 条（放宽到 r@5 ≥ 0.5，含 7 条 gold 多段只命中一部分的），"
          "这里是严格口径 48 条。")
    print()
    print("| 配置 | 桶 B recall@1 | 升到第 1 的条数 | 掉出 top-5 的条数 | 桶 B recall@5 |")
    print("|---|---|---|---|---|")
    print(f"| BM25（基线） | 0.000 | 0 | 0 | 1.000 |")
    print(f"| +rerank（chunk） | {mean(c1):.3f} | {pct(sum(1 for x in c1 if x > 0.5), n)} "
          f"| {sum(1 for x in c5 if x < 0.999)} | {mean(c5):.3f} |")
    if p1:
        print(f"| +rerank（段） | {mean(p1):.3f} | {pct(sum(1 for x in p1 if x > 0.5), n)} "
              f"| {sum(1 for x in p5 if x < 0.999)} | {mean(p5):.3f} |")

    d_chunk = boot_delta(list(zip(b1, c1)))
    print()
    print(f"桶 B 上 recall@1 的增量（配对 bootstrap，B={B}）：")
    print(f"  chunk 级  {d_chunk[0]:+.3f}  [{d_chunk[1]:+.3f}, {d_chunk[2]:+.3f}]")
    if p1:
        d_para = boot_delta(list(zip(b1, p1)))
        print(f"  段级      {d_para[0]:+.3f}  [{d_para[1]:+.3f}, {d_para[2]:+.3f}]")

    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "type", "base_r1", "base_r5", "chunk_r1", "chunk_r5",
                    "para_r1", "para_r5"])
        for q in qids:
            w.writerow([q, chunk[q]["type"], chunk[q]["base_r1"], chunk[q]["base_r5"],
                        chunk[q]["rr_r1"], chunk[q]["rr_r5"],
                        para[q]["rr_r1"] if para else "", para[q]["rr_r5"] if para else ""])
    print()
    print(f"已写出 results/bucket_b_rerank.csv（{n} 行）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
