import re
import time
import requests
from bs4 import BeautifulSoup
import pandas as pd


def fill_missing_orgs_from_arxiv():
    papers_df = pd.read_csv("kg_papers.csv", dtype={"id": str})
    org_df = pd.read_csv("kg_paper_orgs.csv", dtype={"paper_id": str})

    # 1. 建立已有规范机构名称的映射词典（小写 -> 标准名 & org_id）
    known_orgs = {}
    for _, row in org_df.dropna(subset=["org_name"]).iterrows():
        name = str(row["org_name"]).strip()
        known_orgs[name.lower()] = (row["org_id"], name, row.get("country", ""), row.get("type", ""))

    # 找出还没有机构记录的论文
    covered_papers = set(org_df["paper_id"].unique())
    missing_papers = papers_df[~papers_df["id"].isin(covered_papers)]["id"].tolist()
    print(f"当前 {len(covered_papers)} 篇已有机构，开始从 arXiv HTML 抓取剩余 {len(missing_papers)} 篇的作者单位...")

    new_org_rows = []
    raw_affil_records = {}

    for idx, aid in enumerate(missing_papers, 1):
        url = f"https://arxiv.org/html/{aid}"
        try:
            resp = requests.get(url, timeout=15)
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                # 只提取作者与单位区块，不解析正文，速度极快
                author_block = soup.find("div", class_="ltx_authors")
                if author_block:
                    affil_text = author_block.get_text(" | ", strip=True)
                    raw_affil_records[aid] = affil_text

                    # 匹配已知规范机构
                    affil_lower = affil_text.lower()
                    matched_names = []
                    for k_lower, (oid, std_name, country, otype) in known_orgs.items():
                        # 避免过短缩写误匹配，长度 >= 5 且作为独立词出现
                        if len(k_lower) >= 5 and re.search(rf"\b{re.escape(k_lower)}\b", affil_lower):
                            new_org_rows.append({
                                "paper_id": aid,
                                "org_id": oid,
                                "org_name": std_name,
                                "country": country,
                                "type": otype
                            })
                            matched_names.append(std_name)

                    if matched_names:
                        p_idx = papers_df.index[papers_df["id"] == aid]
                        papers_df.loc[p_idx, "organizations"] = "; ".join(sorted(set(matched_names)))
        except Exception:
            pass

        if idx % 20 == 0 or idx == len(missing_papers):
            print(f"HTML 抓取进度: {idx}/{len(missing_papers)}（已提取原始单位信息 {len(raw_affil_records)} 篇）")
        time.sleep(3.0)  # 遵守 arXiv 3 秒请求间隔限制

    # 保存更新后的机构边表与主表
    if new_org_rows:
        updated_orgs = pd.concat([org_df, pd.DataFrame(new_org_rows)], ignore_index=True).drop_duplicates(
            subset=["paper_id", "org_id"]
        )
        updated_orgs.to_csv("kg_paper_orgs.csv", index=False, encoding="utf-8-sig")
        papers_df.to_csv("kg_papers.csv", index=False, encoding="utf-8-sig")

    # 导出原始作者单位文本，方便后续用 LLM 批量标准化新出现的机构
    pd.DataFrame(
        [{"id": k, "raw_author_affiliation": v} for k, v in raw_affil_records.items()]
    ).to_csv("raw_affiliations_153.csv", index=False, encoding="utf-8-sig")

    print("-" * 40)
    print(f"完成！更新后 kg_paper_orgs.csv 共 {len(pd.read_csv('kg_paper_orgs.csv'))} 条机构关系")
    print("未匹配的原始单位文本已保存至 raw_affiliations_153.csv")


if __name__ == "__main__":
    fill_missing_orgs_from_arxiv()