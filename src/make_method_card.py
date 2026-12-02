"""把 docs/11-方法卡.md 排成一页 A4，输出 PDF + PNG（300dpi）。

不依赖 pandoc / LibreOffice：只读 Markdown 的一级标题、二级标题和 "- " 列表，
用 matplotlib 手动排版（中文字体 Microsoft YaHei）。

用法：
    py -3 src/make_method_card.py
输出：
    results/showcase/method_card.pdf
    results/showcase/method_card.png
"""
import os
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "docs", "11-方法卡.md")
OUT_DIR = os.path.join(ROOT, "results", "showcase")

A4_W, A4_H = 8.27, 11.69          # 英寸
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = 0.62, 0.55, 0.45
BODY_PT = 9.2
LEAD = 0.0153                      # 每行占图高的比例（9.2pt ≈ 1/72 英寸）
WRAP = 48                          # 每行约 48 个汉字宽


def width(s):
    """中文按 1、ASCII 按 0.55 估算宽度，用于折行。"""
    return sum(1.0 if ord(c) > 127 else 0.55 for c in s)


def wrap(text, limit):
    """按行宽折行，但把 "0.8344"、"B=2000"、"p=0.48" 这类英文/数字串当成不可分割的整体。"""
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9.=%/_+:,~\-]*|\s+|.", text)
    out, cur, cur_w = [], "", 0.0
    for tok in tokens:
        w = width(tok)
        if cur and cur_w + w > limit:
            out.append(cur.rstrip())
            cur, cur_w = "", 0.0
            if tok.isspace():
                continue
        cur += tok
        cur_w += w
    if cur:
        out.append(cur.rstrip())
    return out


def parse(md):
    """返回 [(kind, text)]，kind ∈ {title, sub, h2, bullet, plain}。"""
    items = []
    for raw in md.splitlines():
        line = raw.replace("`", "").rstrip()   # 卡片上不显示 Markdown 的反引号
        if not line.strip():
            continue
        if line.startswith("# "):
            items.append(("title", line[2:].strip()))
        elif line.startswith("## "):
            items.append(("h2", line[3:].strip()))
        elif line.startswith("- "):
            items.append(("bullet", line[2:].strip()))
        elif line.startswith("> "):
            items.append(("plain", line[2:].strip()))
        else:
            items.append(("sub", line.strip()))
    return items


def render(pdf_path, png_path):
    items = parse(open(SRC, encoding="utf-8").read())

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(A4_W, A4_H))
    y = 1.0 - MARGIN_TOP / A4_H
    x = MARGIN_X / A4_W

    for kind, text in items:
        if kind == "title":
            fig.text(x, y, text, fontsize=15.5, fontweight="bold", va="top", color="#1a1a1a")
            y -= 0.040
            fig.add_artist(plt.Line2D([x, 1 - x], [y, y], color="#3b6ea5", lw=1.6,
                                      transform=fig.transFigure))
            y -= 0.016
            continue
        if kind == "sub":
            for seg in wrap(text, WRAP + 6):
                fig.text(x, y, seg, fontsize=9.0, va="top", color="#333333")
                y -= LEAD
            y -= 0.006
            continue
        if kind == "h2":
            y -= 0.006
            fig.text(x, y, text, fontsize=10.0, fontweight="bold", va="top", color="#24405e")
            y -= 0.021
            continue
        if kind == "bullet":
            segs = wrap(text, WRAP - 3)
            # 避免标点被挤到下一行单独成行
            merged = []
            for seg in segs:
                if merged and len(seg) <= 2 and all(c in "。，；：、）" for c in seg):
                    merged[-1] += seg
                else:
                    merged.append(seg)
            segs = merged
            for i, seg in enumerate(segs):
                if i == 0:
                    fig.text(x, y, "–", fontsize=BODY_PT, va="top", color="#3b6ea5")
                fig.text(x + 0.018, y, seg, fontsize=BODY_PT, va="top", color="#222222")
                y -= LEAD
            y -= 0.0022
            continue
        for seg in wrap(text, WRAP):
            fig.text(x, y, seg, fontsize=BODY_PT, va="top", color="#222222")
            y -= LEAD

    # 页脚
    fig.add_artist(plt.Line2D([x, 1 - x], [0.045, 0.045], color="#cccccc", lw=0.8,
                              transform=fig.transFigure))
    fig.text(x, 0.030, "github.com/1uckyfish/408-rag-eval    |    数字口径：2026-12-02    |    "
                       "核心链零依赖，画图需 numpy/matplotlib",
             fontsize=6.6, color="#888888", va="top")

    fig.text(1 - x, y, "", fontsize=1)   # 占位，避免 tight 布局报错
    if y < MARGIN_BOTTOM / A4_H:
        print(f"警告：内容超出页底（y={y:.3f}），需要精简文字或缩小字号")

    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    return y


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pdf_path = os.path.join(OUT_DIR, "method_card.pdf")
    png_path = os.path.join(OUT_DIR, "method_card.png")
    y = render(pdf_path, png_path)
    print(f"已写出 results/showcase/method_card.pdf")
    print(f"已写出 results/showcase/method_card.png（页底余量 {y:.3f}）")


if __name__ == "__main__":
    main()
