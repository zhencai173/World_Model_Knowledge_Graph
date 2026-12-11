import time
import re
from difflib import SequenceMatcher
import requests
import pandas as pd


def clean_text(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", str(s).lower()).strip()


def is_same_title(t1: str, t2: str) -> bool:
    c1, c2 = re.sub(r"\s+", " ", clean_text(t1)), re.sub(r"\s+", " ", clean_text(t2))
    return SequenceMatcher(None, c1, c2).ratio() > 0.88


def patch_missing_papers(email: str = "your_email@example.com"):
    papers_df = pd.read_csv("kg_papers.csv", dtype={"id": str, "openalex_id": str})
    org_df = pd.read_csv("kg_paper_orgs.csv", dtype={"paper_id": str})
    cites_df = pd.read_csv("kg_cites_edges.csv", dtype={"source": str, "target": str})

    # 找出上一轮未匹配到 OpenAlex 的论文
    missing_mask = papers_df["openalex_id"].isna() | (papers_df["openalex_id"] == "")
    missing_df = papers_df[missing_mask].copy()
    print(f"当前已匹配 {len(papers_df) - len(missing_df)} 篇，准备对剩余 {len(missing_df)} 篇进行补全...")

    headers = {"User-Agent": f"mailto:{email}"}
    oa_to_arxiv = {
        f"https://openalex.org/{row['openalex_id']}": row["id"]
        for _, row in papers_df[~missing_mask].iterrows()
    }
    newly_matched_works = []

    # 1. 修复版 OpenAlex 检索：使用 search 参数（避开冒号语法冲突）
    for idx, (_, row) in enumerate(missing_df.iterrows(), 1):
        # 去掉冒号等标点后再搜，命中率大幅提升
        query_title = re.sub(r"[:,\(\)\[\]]", " ", str(row["title"]))
        query_title = re.sub(r"\s+", " ", query_title).strip()

        params = {
            "search": query_title,
            "per_page": 3,
            "select": "id,title,cited_by_count,authorships,referenced_works"
        }
        try:
            resp = requests.get("https://api.openalex.org/works", params=params, headers=headers, timeout=15)
            if resp.status_code == 200:
                for w in resp.json().get("results", []):
                    if is_same_title(row["title"], w.get("title", "")):
                        newly_matched_works.append(w)
                        oa_to_arxiv[w["id"]] = row["id"]
                        break
        except Exception:
            pass

        if idx % 25 == 0 or idx == len(missing_df):
            print(f"OpenAlex 补全进度: {idx}/{len(missing_df)}（新增命中 {len(newly_matched_works)} 篇）")
        time.sleep(0.15)

    # 解析新增命中的 OpenAlex 数据
    valid_oa_ids = set(oa_to_arxiv.keys())
    new_org_rows = []
    new_cites_rows = []
    oa_updates = {}

    for w in newly_matched_works:
        oa_id = w["id"]
        aid = oa_to_arxiv[oa_id]
        seen_orgs = set()
        org_names = []
        for auth in w.get("authorships", []):
            for inst in auth.get("institutions", []):
                inst_id = inst.get("id")
                inst_name = inst.get("display_name")
                if inst_id and inst_id not in seen_orgs:
                    seen_orgs.add(inst_id)
                    org_names.append(inst_name)
                    new_org_rows.append({
                        "paper_id": aid,
                        "org_id": inst_id.replace("https://openalex.org/", ""),
                        "org_name": inst_name,
                        "country": inst.get("country_code", ""),
                        "type": inst.get("type", "")
                    })
        oa_updates[aid] = {
            "openalex_id": oa_id.replace("https://openalex.org/", ""),
            "citation_count": w.get("cited_by_count", 0),
            "organizations": "; ".join(org_names)
        }

    # 重新全量计算所有已匹配 OpenAlex 论文之间的内部 CITES 边（包含新旧交叉引用）
    all_oa_ids_batch = list(oa_to_arxiv.keys())
    for i in range(0, len(all_oa_ids_batch), 50):
        short_ids = "|".join([x.replace("https://openalex.org/", "") for x in all_oa_ids_batch[i : i + 50]])
        resp = requests.get(
            "https://api.openalex.org/works",
            params={"filter": f"openalex:{short_ids}", "per_page": 50, "select": "id,referenced_works"},
            headers=headers,
            timeout=20
        )
        if resp.status_code == 200:
            for w in resp.json().get("results", []):
                src = oa_to_arxiv.get(w["id"])
                for ref in set(w.get("referenced_works", [])).intersection(valid_oa_ids):
                    tgt = oa_to_arxiv[ref]
                    if src and tgt and src != tgt:
                        new_cites_rows.append({"source": src, "target": tgt, "relation": "CITES"})
        time.sleep(0.2)

    # 更新主表
    for aid, info in oa_updates.items():
        idx = papers_df.index[papers_df["id"] == aid]
        papers_df.loc[idx, "openalex_id"] = info["openalex_id"]
        papers_df.loc[idx, "citation_count"] = info["citation_count"]
        papers_df.loc[idx, "organizations"] = info["organizations"]

    # 2. Semantic Scholar 批量 API 兜底（补全极新预印本的被引数和内部引用关系）
    print("\n开始调用 Semantic Scholar 批量接口兜底补全剩余引文数据...")
    all_arxiv_set = set(papers_df["id"].tolist())
    s2_ids = [f"ARXIV:{aid}" for aid in papers_df["id"].tolist()]
    s2_resp = requests.post(
        "https://api.semanticscholar.org/graph/v1/paper/batch",
        params={"fields": "externalIds,citationCount,references.externalIds"},
        json={"ids": s2_ids},
        timeout=30
    )
    if s2_resp.status_code == 200:
        s2_matched = 0
        for item in s2_resp.json():
            if not item or not item.get("externalIds"):
                continue
            src_aid = item["externalIds"].get("ArXiv")
            if not src_aid or src_aid not in all_arxiv_set:
                continue
            s2_matched += 1
            # 取 OpenAlex 和 S2 中较大的被引次数
            s2_cite = item.get("citationCount") or 0
            idx = papers_df.index[papers_df["id"] == src_aid]
            papers_df.loc[idx, "citation_count"] = papers_df.loc[idx, "citation_count"].clip(lower=s2_cite)

            # 补充内部引用边
            for ref in item.get("references") or []:
                ext = ref.get("externalIds") or {}
                tgt_aid = ext.get("ArXiv")
                if tgt_aid and tgt_aid in all_arxiv_set and src_aid != tgt_aid:
                    new_cites_rows.append({"source": src_aid, "target": tgt_aid, "relation": "CITES"})
        print(f"Semantic Scholar 命中 {s2_matched}/320 篇！")
    else:
        print(f"Semantic Scholar 接口限流或异常（状态码 {s2_resp.status_code}），跳过此步。")

    # 合并去重并保存
    final_orgs = pd.concat([org_df, pd.DataFrame(new_org_rows)], ignore_index=True).drop_duplicates(subset=["paper_id", "org_id"])
    final_cites = pd.concat([cites_df, pd.DataFrame(new_cites_rows)], ignore_index=True).drop_duplicates(subset=["source", "target"])

    papers_df.to_csv("kg_papers.csv", index=False, encoding="utf-8-sig")
    final_orgs.to_csv("kg_paper_orgs.csv", index=False, encoding="utf-8-sig")
    final_cites.to_csv("kg_cites_edges.csv", index=False, encoding="utf-8-sig")

    matched_oa_total = (papers_df["openalex_id"].notna() & (papers_df["openalex_id"] != "")).sum()
    print("-" * 40)
    print(f"补全完成！OpenAlex 累计匹配: {matched_oa_total}/320 篇")
    print(f"机构关系边 kg_paper_orgs.csv: {len(final_orgs)} 条")
    print(f"内部引用边 kg_cites_edges.csv: {len(final_cites)} 条")


if __name__ == "__main__":
    patch_missing_papers()