"""
步骤 1：准备基线数据到 data/raw/
默认直接复用 archive/ 中已采集并清洗好的论文元数据、机构、引文及 Top 45 全文切片；
如需检查 Awesome-World-Models 是否有新论文，可加 --check-upstream 参数。
"""

import argparse
import os
import re
import shutil

import arxiv
import pandas as pd
import requests

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARCHIVE_DIR = os.path.join(ROOT_DIR, "archive")
RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")

COPY_FILES = {
    "kg_papers.csv": "papers.csv",
    "kg_paper_orgs.csv": "paper_orgs.csv",
    "kg_cites_edges.csv": "cites_edges.csv",
    "core_candidates_top45.csv": "top45_candidates.csv",
}


def reuse_archived_data() -> None:
    os.makedirs(RAW_DIR, exist_ok=True)
    for src_name, dst_name in COPY_FILES.items():
        src = os.path.join(ARCHIVE_DIR, src_name)
        dst = os.path.join(RAW_DIR, dst_name)
        if not os.path.exists(src):
            raise FileNotFoundError(f"归档文件不存在: {src}")
        shutil.copy2(src, dst)
        rows = len(pd.read_csv(dst))
        print(f"[复用] archive/{src_name} -> data/raw/{dst_name} ({rows} 行)")

    src_sec = os.path.join(ARCHIVE_DIR, "fulltext_top45", "sections")
    dst_sec = os.path.join(RAW_DIR, "fulltext_top45", "sections")
    if os.path.exists(dst_sec):
        shutil.rmtree(dst_sec)
    shutil.copytree(src_sec, dst_sec)
    print(f"[复用] archive/fulltext_top45/sections -> data/raw/fulltext_top45/sections ({len(os.listdir(dst_sec))} 篇)")


def check_upstream_new_papers() -> None:
    """可选：对比 Awesome-World-Models 最新 README，列出尚未收录的新 arXiv ID。"""
    papers_df = pd.read_csv(os.path.join(RAW_DIR, "papers.csv"), dtype={"id": str})
    existing_ids = set(papers_df["id"].astype(str))

    url = "https://raw.githubusercontent.com/knightnemo/Awesome-World-Models/main/README.md"
    resp = requests.get(url, timeout=20)
    if resp.status_code != 200:
        url = "https://raw.githubusercontent.com/NeuraLiying/Awesome-World-Models/main/README.md"
        resp = requests.get(url, timeout=20)
    resp.raise_for_status()

    upstream_ids = set(re.findall(r"\b(\d{4}\.\d{4,5})\b", resp.text))
    new_ids = sorted(upstream_ids - existing_ids)
    print(f"[上游检查] 仓库共发现 {len(upstream_ids)} 个 arXiv ID，本地未收录 {len(new_ids)} 个。")
    if new_ids:
        client = arxiv.Client(page_size=50, delay_seconds=1.5, num_retries=3)
        results = list(client.results(arxiv.Search(id_list=new_ids[:50])))
        for r in results:
            sid = r.get_short_id().split("v")[0]
            print(f"  + {sid} ({r.published.strftime('%Y-%m-%d')}): {r.title}")


def main():
    parser = argparse.ArgumentParser(description="准备 data/raw/ 基线数据")
    parser.add_argument("--check-upstream", action="store_true", help="检查 GitHub 上游是否有新论文")
    args = parser.parse_args()

    reuse_archived_data()
    if args.check_upstream:
        check_upstream_new_papers()


if __name__ == "__main__":
    main()
