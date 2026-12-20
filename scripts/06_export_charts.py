"""
步骤 6：生成课程报告与答辩用的高分辨率图表（同时导出 SVG 矢量图与 300 DPI PNG）
输出目录：outputs/charts/
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import networkx as nx
import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEO4J_DIR = os.path.join(ROOT_DIR, "data", "neo4j")
CHART_DIR = os.path.join(ROOT_DIR, "outputs", "charts")

# 全局字体与矢量导出设置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

PALETTE = {
    "navy": "#1E3A5F",
    "blue": "#2B6CB0",
    "teal": "#0D9488",
    "amber": "#D97706",
    "coral": "#E11D48",
    "indigo": "#4F46E5",
    "purple": "#7C3AED",
    "slate": "#64748B",
    "light_gray": "#E2E8F0",
    "bg_soft": "#F8FAFC",
}


def _save(fig, name: str) -> None:
    os.makedirs(CHART_DIR, exist_ok=True)
    for ext in ("png", "svg"):
        path = os.path.join(CHART_DIR, f"{name}.{ext}")
        fig.savefig(path, dpi=300 if ext == "png" else None, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[导出] {name}.png & {name}.svg")


def _clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=10)


def chart_01_publication_growth(pubs: pd.DataFrame) -> None:
    roles_order = ["WorldModel", "VideoFoundationModel", "MethodOrTheory", "Benchmark", "Survey", "Dataset"]
    role_labels = {
        "WorldModel": "世界模型 (WorldModel)",
        "VideoFoundationModel": "视频基座 (VideoFoundation)",
        "MethodOrTheory": "加速/方法/理论 (MethodOrTheory)",
        "Benchmark": "评测基准 (Benchmark)",
        "Survey": "综述 (Survey)",
        "Dataset": "数据集 (Dataset)",
    }
    role_colors = {
        "WorldModel": PALETTE["blue"],
        "VideoFoundationModel": PALETTE["teal"],
        "MethodOrTheory": PALETTE["amber"],
        "Benchmark": PALETTE["coral"],
        "Survey": PALETTE["purple"],
        "Dataset": PALETTE["slate"],
    }

    ct = pd.crosstab(pubs["release_year"], pubs["paper_role"]).reindex(columns=roles_order, fill_value=0).sort_index()
    years = ct.index.astype(str).tolist()
    x = np.arange(len(years))

    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    bottom = np.zeros(len(years))
    for role in roles_order:
        vals = ct[role].values
        ax.bar(x, vals, bottom=bottom, width=0.62, label=role_labels[role], color=role_colors[role], edgecolor="white", linewidth=0.6)
        bottom += vals

    for xi, total in zip(x, bottom):
        ax.text(xi, total + 1.5, f"{int(total)}", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#1E293B")

    ax.set_xticks(x)
    ax.set_xticklabels(years, fontsize=10.5)
    ax.set_ylim(0, max(bottom) * 1.15)
    ax.set_ylabel("论文 / 技术报告数量", fontsize=11, fontweight="bold", color="#1E293B")
    ax.set_title("世界模型领域文献年度增长与角色结构演变 (2016–2026, n=328)", fontsize=14, fontweight="bold", pad=16, color="#0F172A")
    ax.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    _clean_ax(ax)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="upper left", fontsize=9.5)

    _save(fig, "01_publication_growth_by_role")


def chart_02_thought_axes_evolution(models: pd.DataFrame) -> None:
    wm = models[models["paper_role"].isin(["WorldModel", "VideoFoundationModel"])].copy()
    wm["era"] = pd.cut(
        pd.to_numeric(wm["release_year"], errors="coerce"),
        bins=[2015, 2022, 2024, 2027],
        labels=["2016–2022\n(萌芽/MBRL期)", "2023–2024\n(扩散/交互爆发)", "2025–2026\n(3D/实时/通用化)"],
    )

    axes_cfg = [
        ("representation_space", "表征空间迁移 (Representation Space)", [PALETTE["navy"], PALETTE["teal"], PALETTE["amber"], PALETTE["coral"], PALETTE["purple"], PALETTE["slate"]]),
        ("dynamics_mechanism", "动力学建模机制 (Dynamics Mechanism)", [PALETTE["blue"], PALETTE["teal"], PALETTE["coral"], PALETTE["amber"], PALETTE["purple"], PALETTE["slate"]]),
        ("interaction_mode", "交互与控制模式 (Interaction Mode)", [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"], PALETTE["purple"]]),
        ("data_supervision", "训练数据与监督来源 (Data Supervision)", [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"], PALETTE["coral"]]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5))
    fig.suptitle("世界模型四大正交技术思想轴的跨代迁移趋势 (排除 Unknown 样本)", fontsize=15, fontweight="bold", y=0.98, color="#0F172A")

    for ax, (col, title, colors) in zip(axes.flat, axes_cfg):
        sub = wm[~wm[col].isin(["Unknown", "Not Applicable", ""])].copy()
        ct = pd.crosstab(sub["era"], sub[col])
        # 按总频次排序列，只保留前5类其余合并避免太碎
        col_order = ct.sum(axis=0).sort_values(ascending=False).index.tolist()
        if len(col_order) > 5:
            top_cols = col_order[:4]
            ct_plot = ct[top_cols].copy()
            ct_plot["Other"] = ct[col_order[4:]].sum(axis=1)
        else:
            ct_plot = ct[col_order]

        pct = ct_plot.div(ct_plot.sum(axis=1).replace(0, 1), axis=0) * 100
        eras = pct.index.astype(str).tolist()
        x = np.arange(len(eras))
        bottom = np.zeros(len(eras))

        for i, cat in enumerate(pct.columns):
            vals = pct[cat].values
            counts = ct_plot[cat].values
            c = colors[i % len(colors)]
            ax.bar(x, vals, bottom=bottom, width=0.52, label=f"{cat} ({int(ct_plot[cat].sum())})", color=c, edgecolor="white", linewidth=0.8)
            for xi, v, cnt in zip(x, vals, counts):
                if v >= 11:
                    ax.text(xi, bottom[xi] + v / 2, f"{v:.0f}%\n({int(cnt)})", ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
            bottom += vals

        ax.set_xticks(x)
        ax.set_xticklabels(eras, fontsize=9.5)
        ax.set_ylim(0, 105)
        ax.set_ylabel("占比 (%)", fontsize=10, color="#334155")
        ax.set_title(f"{title}  [n={len(sub)}]", fontsize=11.5, fontweight="bold", pad=8, color="#1E293B")
        _clean_ax(ax)
        ax.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.2, loc="upper left", bbox_to_anchor=(1.01, 1.0))

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save(fig, "02_thought_axes_evolution")


def chart_03_challenges_and_ideas(models: pd.DataFrame, chal: pd.DataFrame, idea: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.5))
    fig.suptitle("核心挑战迁移与里程碑设计思想分布 (经 Gemini Decision 2 语义核验)", fontsize=14.5, fontweight="bold", y=0.99, color="#0F172A")

    # 左图：Challenge 按时代分组
    mc = chal.merge(models[["model_id", "release_year"]], on="model_id")
    mc["era"] = pd.cut(pd.to_numeric(mc["release_year"], errors="coerce"), bins=[2015, 2022, 2024, 2027], labels=["2016–2022", "2023–2024", "2025–2026"])
    ct_c = pd.crosstab(mc["challenge_name"], mc["era"])
    ct_c["total"] = ct_c.sum(axis=1)
    ct_c = ct_c.sort_values("total", ascending=True).drop(columns=["total"])

    y = np.arange(len(ct_c))
    era_colors = [PALETTE["slate"], PALETTE["blue"], PALETTE["coral"]]
    left = np.zeros(len(ct_c))
    for era_col, colr in zip(["2016–2022", "2023–2024", "2025–2026"], era_colors):
        vals = ct_c[era_col].values if era_col in ct_c else np.zeros(len(ct_c))
        ax1.barh(y, vals, left=left, height=0.62, label=era_col, color=colr, edgecolor="white", linewidth=0.6)
        left += vals

    for yi, tot in enumerate(left):
        ax1.text(tot + 0.5, yi, f"{int(tot)}", va="center", ha="left", fontsize=9.5, fontweight="bold", color="#1E293B")

    ax1.set_yticks(y)
    ax1.set_yticklabels(ct_c.index.tolist(), fontsize=9.5)
    ax1.set_xlim(0, max(left) * 1.15)
    ax1.set_xlabel("模型数量", fontsize=10.5, fontweight="bold")
    ax1.set_title(f"研究痛点/挑战跨代变化 (n={len(chal)} 条边)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    _clean_ax(ax1)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", loc="lower right", fontsize=9)

    # 右图：CoreIdea 频次
    ic = idea["idea_name"].value_counts().sort_values(ascending=True)
    y2 = np.arange(len(ic))
    ax2.barh(y2, ic.values, height=0.6, color=PALETTE["teal"], edgecolor="white")
    for yi, val in enumerate(ic.values):
        ax2.text(val + 0.3, yi, f"{int(val)}", va="center", ha="left", fontsize=9.5, fontweight="bold", color="#1E293B")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(ic.index.tolist(), fontsize=9.5)
    ax2.set_xlim(0, max(ic.values) * 1.18)
    ax2.set_xlabel("里程碑模型数量", fontsize=10.5, fontweight="bold")
    ax2.set_title(f"Top 45 核心设计思想分布 (n={len(idea)} 条边)", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    _clean_ax(ax2)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "03_challenge_and_idea_landscape")


def chart_04_idea_evolution_graph(ideas_df: pd.DataFrame, shifts_df: pd.DataFrame, embodies_df: pd.DataFrame, models_df: pd.DataFrame) -> None:
    """绘制核心思想演化知识图谱子图（CoreIdea -[EVOLVES_TO]-> CoreIdea + 代表模型）"""
    # 统计每个思想挂接的代表模型
    em = embodies_df.merge(models_df[["model_id", "name", "release_year"]], on="model_id")
    rep_map = {}
    for iname, grp in em.groupby("idea_name"):
        names = grp.sort_values("release_year")["name"].tolist()[:4]
        rep_map[iname] = "代表: " + ", ".join(names)

    # 手工精排无重叠坐标（按思想演化逻辑从左到右布局）
    pos = {
        "Video Generation as World Simulation": (0.5, 2.2),
        "Discrete Tokenized World Modeling": (0.5, 0.7),
        "Action-Conditioned Interactive Rollout": (4.6, 3.0),
        "Non-Generative Embedding Prediction (JEPA)": (4.6, 2.0),
        "Latent Space Imagination & Planning": (4.6, 1.0),
        "Autoregressive + Diffusion Hybrid": (4.6, 0.0),
    }

    fig, ax = plt.subplots(figsize=(15.0, 7.6))
    ax.set_xlim(-0.8, 6.0)
    ax.set_ylim(-0.7, 3.8)
    ax.axis("off")
    ax.set_title("世界模型“思想脉络转变”知识图谱子图 (CoreIdea -[:EVOLVES_TO]-> CoreIdea)", fontsize=14.5, fontweight="bold", pad=12, color="#0F172A")

    # 绘制节点卡片
    box_w, box_h = 2.25, 0.62
    for iname, (cx, cy) in pos.items():
        is_source_only = iname in ("Video Generation as World Simulation", "Discrete Tokenized World Modeling")
        facecolor = "#EFF6FF" if is_source_only else "#ECFDF5"
        edgecolor = PALETTE["blue"] if is_source_only else PALETTE["teal"]
        rect = FancyBboxPatch(
            (cx - box_w / 2, cy - box_h / 2), box_w, box_h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=facecolor, edgecolor=edgecolor, linewidth=2.0, zorder=3,
        )
        ax.add_patch(rect)
        ax.text(cx, cy + 0.11, iname, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0F172A", zorder=4)
        rep = rep_map.get(iname, "")
        if len(rep) > 46:
            rep = rep[:44] + "..."
        ax.text(cx, cy - 0.14, rep, ha="center", va="center", fontsize=8.0, color="#475569", zorder=4)

    # 聚合同一 (from -> to) 对的多条模型转变边，避免文字重叠
    grouped = shifts_df.groupby(["from_idea_name", "to_idea_name"])
    for (f_name, t_name), grp in grouped:
        if f_name not in pos or t_name not in pos:
            continue
        x1, y1 = pos[f_name]
        x2, y2 = pos[t_name]
        start = (x1 + box_w / 2 + 0.06, y1)
        end = (x2 - box_w / 2 - 0.06, y2)
        rad = 0.08 if abs(y1 - y2) > 0.3 else 0.0
        arrow = FancyArrowPatch(
            start, end,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=8,head_width=5",
            color=PALETTE["coral"], linewidth=2.2, zorder=2,
        )
        ax.add_patch(arrow)

        tags = [f"[{r['release_year']}] {r['via_model_name']}" for _, r in grp.sort_values("release_year").iterrows()]
        label_txt = "EVOLVES_TO\n" + " / ".join(tags)
        mx = (start[0] + end[0]) / 2 - 0.06
        my = (start[1] + end[1]) / 2 + (-0.08 if y2 > y1 + 0.5 else (0.04 if y2 >= y1 else -0.06))
        ax.text(
            mx, my, label_txt,
            ha="center", va="center", fontsize=8.2, fontweight="bold", color="#9F1239",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF1F2", edgecolor="#FECDD3", linewidth=1.0),
            zorder=5,
        )

    ax.text(
        0.02, -0.52,
        "注：所有 6 条 EVOLVES_TO 转向边均源自 Top 45 里程碑全文原文证据，并通过 Gemini Decision 2 语义校准（noul >= 0.50）。",
        fontsize=9, color="#64748B",
    )
    _save(fig, "04_idea_evolution_graph")


def chart_05_model_lineage_graph(models_df: pd.DataFrame, rels_df: pd.DataFrame) -> None:
    """绘制模型家族发展谱系知识图谱子图（EVOLVES_FROM / BASED_ON / INSPIRED_BY）"""
    lin = rels_df[rels_df["relation"].isin(["EVOLVES_FROM", "BASED_ON", "INSPIRED_BY"])].copy()
    role_map = dict(zip(models_df["name"], models_df["paper_role"]))
    year_map = dict(zip(models_df["name"], models_df["release_year"].astype(str)))

    G = nx.DiGraph()
    for _, r in lin.iterrows():
        # 边方向画为 祖先 -> 后继，更符合时间演进阅读习惯
        parent = r["target_model_name"]
        child = r["source_model_name"]
        G.add_edge(parent, child, relation=r["relation"])

    # 按弱连通分量分左右两栏排布，长链在左栏，短链分流到右栏，构图紧凑适合PPT/报告
    comps = sorted(nx.weakly_connected_components(G), key=lambda c: (-len(c), sorted(c)[0]))
    pos = {}
    col_y = [0.0, 0.0]
    for ci, comp in enumerate(comps):
        sub = G.subgraph(comp)
        depth = {}
        for node in nx.topological_sort(sub):
            preds = list(sub.predecessors(node))
            depth[node] = max([depth[p] + 1 for p in preds], default=0)
        by_layer = {}
        for n, d in depth.items():
            by_layer.setdefault(d, []).append(n)
        max_h = max(len(v) for v in by_layer.values())
        max_d = max(by_layer.keys())
        # 多代长链（max_d >= 2 或节点 >= 3）放左栏，2节点短链左右交替均衡高度
        col_idx = 0 if (max_d >= 2 or len(comp) >= 3) else (1 if col_y[1] <= col_y[0] else 0)
        x_base = 0.0 if col_idx == 0 else 11.4
        for d, nodes in by_layer.items():
            nodes_sorted = sorted(nodes)
            for idx, n in enumerate(nodes_sorted):
                offset = (idx - (len(nodes_sorted) - 1) / 2.0) * 0.96
                pos[n] = (x_base + d * 2.75, -(col_y[col_idx] + offset))
        col_y[col_idx] += max(max_h * 0.98, 1.05) + 0.48

    fig_h = max(8.8, max(col_y) * 0.74)
    fig, ax = plt.subplots(figsize=(16.5, fig_h))
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 1.2, max(xs) + 1.2)
    ax.set_ylim(min(ys) - 1.75, max(ys) + 0.85)
    ax.axis("off")
    ax.set_title("世界模型家族技术发展谱系图谱 (祖先 → 后继演进关系, n=25 条核验边)", fontsize=14.5, fontweight="bold", pad=12, color="#0F172A")

    rel_styles = {
        "EVOLVES_FROM": (PALETTE["blue"], "-", "EVOLVES_FROM"),
        "BASED_ON": (PALETTE["teal"], "--", "BASED_ON"),
        "INSPIRED_BY": (PALETTE["amber"], ":", "INSPIRED_BY"),
    }

    box_hw = 0.88
    for u, v, edata in G.edges(data=True):
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        color, ls, _ = rel_styles[edata["relation"]]
        arrow = FancyArrowPatch(
            (x1 + box_hw, y1), (x2 - box_hw, y2),
            connectionstyle="arc3,rad=0.06",
            arrowstyle="-|>,head_length=7,head_width=4",
            color=color, linestyle=ls, linewidth=1.8, zorder=2,
        )
        ax.add_patch(arrow)

    for node, (nx_p, ny_p) in pos.items():
        role = role_map.get(node, "ExternalModel")
        if role == "WorldModel":
            fc, ec = "#DBEAFE", PALETTE["blue"]
        elif role == "VideoFoundationModel":
            fc, ec = "#CCFBF1", PALETTE["teal"]
        else:
            fc, ec = "#F1F5F9", PALETTE["slate"]

        yr = year_map.get(node, "")
        if node == "World Models (Ha & Schmidhuber)":
            label = f"World Models ({yr})\n(Ha & Schmidhuber)"
        elif len(node) > 22:
            disp = node.replace("World Model", "World\nModel")
            label = f"{disp} ({yr})" if yr and yr != "nan" and "\n" in disp else (f"{disp}\n({yr})" if yr and yr != "nan" else disp)
        else:
            label = f"{node}\n({yr})" if yr and yr != "nan" else node
        bbox = FancyBboxPatch(
            (nx_p - box_hw, ny_p - 0.31), box_hw * 2, 0.62,
            boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor=fc, edgecolor=ec, linewidth=1.5, zorder=3,
        )
        ax.add_patch(bbox)
        ax.text(nx_p, ny_p, label, ha="center", va="center", fontsize=7.6, fontweight="bold", color="#0F172A", zorder=4)

    legend_handles = [
        mpatches.Patch(facecolor="#DBEAFE", edgecolor=PALETTE["blue"], label="WorldModel (库内)"),
        mpatches.Patch(facecolor="#CCFBF1", edgecolor=PALETTE["teal"], label="VideoFoundationModel (库内)"),
        mpatches.Patch(facecolor="#F1F5F9", edgecolor=PALETTE["slate"], label="ExternalModel (库外基座/前作)"),
        plt.Line2D([0], [0], color=PALETTE["blue"], lw=2, ls="-", label="EVOLVES_FROM (同系演进)"),
        plt.Line2D([0], [0], color=PALETTE["teal"], lw=2, ls="--", label="BASED_ON (基座微调)"),
        plt.Line2D([0], [0], color=PALETTE["amber"], lw=2, ls=":", label="INSPIRED_BY (思想启发)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8, ncol=2)
    _save(fig, "05_model_lineage_graph")


def chart_06_ecosystem_orgs_and_tech(models: pd.DataFrame, orgs: pd.DataFrame, m_org: pd.DataFrame, techs: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.5))
    fig.suptitle("世界模型研发生态：高产机构影响力与高频技术组件 Top 15", fontsize=14.5, fontweight="bold", y=0.99, color="#0F172A")

    # 左图：Top 12 机构
    mo = m_org.merge(models[["model_id", "citation_count"]], on="model_id").merge(orgs, on="org_id")
    org_df = (
        mo.groupby(["org_name", "type"])
        .agg(models=("model_id", "nunique"), cites=("citation_count", "sum"))
        .reset_index()
        .sort_values(["models", "cites"], ascending=[False, False])
        .head(12)
        .iloc[::-1]
    )
    y1 = np.arange(len(org_df))
    bar_colors = [PALETTE["coral"] if t == "company" else PALETTE["blue"] for t in org_df["type"]]
    ax1.barh(y1, org_df["models"].values, height=0.62, color=bar_colors, edgecolor="white")
    for yi, (_, row) in enumerate(org_df.iterrows()):
        ax1.text(row["models"] + 0.4, yi, f"{int(row['models'])} 个 (总被引 {int(row['cites']):,})", va="center", ha="left", fontsize=8.8, color="#1E293B", fontweight="bold")

    ax1.set_yticks(y1)
    ax1.set_yticklabels(org_df["org_name"].tolist(), fontsize=9.2)
    ax1.set_xlim(0, org_df["models"].max() * 1.48)
    ax1.set_xlabel("模型 / 方法数量", fontsize=10.5, fontweight="bold")
    ax1.set_title("核心研发机构 Top 12 (模型数 & 累计被引)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(axis="x", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    _clean_ax(ax1)
    ax1.legend(
        handles=[
            mpatches.Patch(color=PALETTE["blue"], label="高校 / 科研院所"),
            mpatches.Patch(color=PALETTE["coral"], label="企业研发机构"),
        ],
        loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9,
    )

    # 右图：Top 15 高频技术组件
    tc = techs["tech_name"].value_counts().head(15).iloc[::-1]
    y2 = np.arange(len(tc))
    ax2.barh(y2, tc.values, height=0.62, color=PALETTE["indigo"], edgecolor="white")
    for yi, val in enumerate(tc.values):
        ax2.text(val + 0.25, yi, f"{int(val)}", va="center", ha="left", fontsize=9.2, fontweight="bold", color="#1E293B")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(tc.index.tolist(), fontsize=9.2)
    ax2.set_xlim(0, max(tc.values) * 1.18)
    ax2.set_xlabel("采用模型数", fontsize=10.5, fontweight="bold")
    ax2.set_title("归一化后核心架构/技术组件 Top 15", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(axis="x", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    _clean_ax(ax2)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "06_ecosystem_orgs_and_tech")


def main():
    pubs = pd.read_csv(os.path.join(NEO4J_DIR, "nodes_publications.csv"))
    models = pd.read_csv(os.path.join(NEO4J_DIR, "nodes_models.csv"))
    orgs = pd.read_csv(os.path.join(NEO4J_DIR, "nodes_organizations.csv"))
    m_org = pd.read_csv(os.path.join(NEO4J_DIR, "edges_model_developed_by.csv"))
    techs = pd.read_csv(os.path.join(NEO4J_DIR, "edges_adopts_tech.csv"))
    chal = pd.read_csv(os.path.join(NEO4J_DIR, "edges_addresses_challenge.csv"))
    idea = pd.read_csv(os.path.join(NEO4J_DIR, "edges_embodies_idea.csv"))
    ideas_df = pd.read_csv(os.path.join(NEO4J_DIR, "nodes_core_ideas.csv"))
    shifts_df = pd.read_csv(os.path.join(NEO4J_DIR, "edges_idea_evolves_to.csv"))
    rels_df = pd.read_csv(os.path.join(NEO4J_DIR, "edges_model_relations.csv"))

    chart_01_publication_growth(pubs)
    chart_02_thought_axes_evolution(models)
    chart_03_challenges_and_ideas(models, chal, idea)
    chart_04_idea_evolution_graph(ideas_df, shifts_df, idea, models)
    chart_05_model_lineage_graph(models, rels_df)
    chart_06_ecosystem_orgs_and_tech(models, orgs, m_org, techs)
    print(f"\n全部图表已导出至: {CHART_DIR}")


if __name__ == "__main__":
    main()
