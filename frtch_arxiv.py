import re
import requests
import arxiv
import pandas as pd

# 1. 获取仓库 README 原文
raw_url = "https://raw.githubusercontent.com/NeuraLiying/Awesome-World-Models/main/README.md"
md_text = requests.get(raw_url).text

# 2. 解析章节标题与表格中的 arXiv ID、关键词、会议
current_category = "Uncategorized"
seed_records = {}

for line in md_text.splitlines():
    line = line.strip()
    # 记录当前所属的二级或三级目录作为领域分类
    if line.startswith("## ") or line.startswith("### "):
        current_category = line.lstrip("#").strip()
    # 匹配 Markdown 表格行
    elif line.startswith("|") and not line.startswith("| ---") and not line.startswith("| Title"):
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) >= 6:
            # 提取 arXiv ID (如 2605.00080 或 1803.10122)
            id_match = re.search(r"(\d{4}\.\d{4,5})", cols[1])
            if id_match:
                arxiv_id = id_match.group(1)
                seed_records[arxiv_id] = {
                    "category": current_category,
                    "venue": cols[4],
                    "keywords": cols[5],
                    "has_code": "github.com" in cols[2].lower()
                }

print(f"从 GitHub 仓库解析出 {len(seed_records)} 个有效 arXiv ID")

# 3. 通过 id_list 分批向 arXiv 官方 API 拉取摘要和作者（每批 100 个）
client = arxiv.Client(page_size=100, delay_seconds=3.0, num_retries=3)
all_ids = list(seed_records.keys())
final_papers = []

for i in range(0, len(all_ids), 100):
    batch_ids = all_ids[i : i + 100]
    search = arxiv.Search(id_list=batch_ids)
    for result in client.results(search):
        short_id = result.get_short_id().split("v")[0]  # 去掉版本号 v1/v2
        meta = seed_records.get(short_id, {})
        final_papers.append({
            "id": short_id,
            "title": result.title,
            "published": result.published.strftime("%Y-%m-%d"),
            "authors": ", ".join([a.name for a in result.authors]),
            "category": meta.get("category", ""),
            "venue": meta.get("venue", ""),
            "keywords": meta.get("keywords", ""),
            "has_code": meta.get("has_code", False),
            "summary": result.summary.replace("\n", " "),
            "pdf_url": result.pdf_url
        })

df = pd.DataFrame(final_papers)
df.to_csv("seed_world_models.csv", index=False, encoding="utf-8-sig")
print(f"成功补全 {len(df)} 篇核心论文的摘要与作者信息！")