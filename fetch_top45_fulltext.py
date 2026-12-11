"""
Top 45 核心世界模型论文与技术报告 — 全文抓取与分章节 Markdown 解析脚本
策略：
1. arXiv 论文：优先请求官方 LaTeXML 网页版 https://arxiv.org/html/{id}（章节树与表格最干净）；
   若无 HTML 版或内容过短，自动回退下载 PDF 至 fulltext_top45/pdfs/ 并用 pymupdf4llm 转为 Markdown。
2. 非 arXiv 官方技术报告（TR-*）：直连技术报告网页提取正文（失败则走 r.jina.ai 兜底）。
3. 输出双份成果：
   - fulltext_top45/markdown/{id}.md：完整洁净全文 Markdown（含表、公式与参考文献）
   - fulltext_top45/sections/{id}.json：已按 intro/related_work/method/experiments/conclusion 路由的轻量 JSON（供下游 LLM 精抽省 Token）
   - fulltext_top45/manifest_top45.csv：45 篇抓取状态、来源方式、字符数与估算 Token 汇总表
"""

import argparse
import json
import os
import re
import time
import warnings

import pandas as pd
import pymupdf  # noqa: F401 - import before pymupdf4llm to avoid deprecation warning
import pymupdf4llm
import requests
from bs4 import BeautifulSoup, NavigableString, Tag

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "fulltext_top45")
MD_DIR = os.path.join(OUT_DIR, "markdown")
SEC_DIR = os.path.join(OUT_DIR, "sections")
PDF_DIR = os.path.join(OUT_DIR, "pdfs")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    )
}


def norm_ws(text: str) -> str:
    return re.sub(r"[ \t\r\f\v]+", " ", text).strip()


def decode_html(resp: requests.Response) -> str:
    """稳妥解码 HTML，避免服务器未显式返回 charset=utf-8 时 requests 默认按 ISO-8859-1 解码导致乱码。"""
    ctype = (resp.headers.get("Content-Type") or "").lower()
    if "charset=" not in ctype and (not resp.encoding or resp.encoding.lower() == "iso-8859-1"):
        resp.encoding = "utf-8"
    return resp.text


def clean_math_tags(soup: BeautifulSoup) -> None:
    """将 LaTeXML 的 <math> 替换为简洁的 $alttext$，避免 MathML 与 annotation 重复拼接。"""
    for math_tag in soup.find_all("math"):
        alt = math_tag.get("alttext")
        if alt:
            clean_alt = re.sub(r"\s+", " ", alt).strip()
            math_tag.replace_with(NavigableString(f" ${clean_alt}$ "))
        else:
            for ann in math_tag.find_all(["annotation", "annotation-xml"]):
                ann.decompose()
            txt = norm_ws(math_tag.get_text(" ", strip=True))
            math_tag.replace_with(NavigableString(f" {txt} "))


def table_to_markdown(table_el: Tag) -> str:
    """将 HTML 数据表格转为标准 Markdown 表格。"""
    rows = []
    for tr in table_el.find_all("tr"):
        if tr.find_parent("table") != table_el:
            continue
        cells = []
        for cell in tr.find_all(["th", "td"], recursive=False):
            colspan = int(cell.get("colspan", 1) or 1) if str(cell.get("colspan", "1")).isdigit() else 1
            txt = norm_ws(cell.get_text(" ", strip=True)).replace("|", "\\|")
            cells.append(txt)
            if colspan > 1:
                cells.extend([""] * min(colspan - 1, 6))
        if any(c for c in cells):
            rows.append(cells)

    if not rows:
        return ""
    max_cols = max(len(r) for r in rows)
    norm_rows = [r + [""] * (max_cols - len(r)) for r in rows]

    lines = [
        "| " + " | ".join(norm_rows[0]) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |",
    ]
    for r in norm_rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _node_to_md_blocks(el: Tag, out_blocks: list, table_counter: list) -> None:
    """递归将 HTML 元素转成紧凑的 Markdown 块。"""
    if not isinstance(el, Tag):
        return

    name = el.name.lower()
    classes = el.get("class") or []

    # 跳过公式排版表、导航/页脚等非正文区域
    if "ltx_eqn_table" in classes or "ltx_equation" in classes:
        eq_txt = norm_ws(el.get_text(" ", strip=True))
        if eq_txt:
            out_blocks.append(eq_txt)
        return

    if name == "table":
        md_tbl = table_to_markdown(el)
        if md_tbl:
            table_counter[0] += 1
            out_blocks.append(md_tbl)
        return

    if name in ("h1", "h2", "h3", "h4", "h5"):
        txt = norm_ws(el.get_text(" ", strip=True))
        if txt:
            level = min(max(int(name[1]), 2), 4)
            out_blocks.append(f"{'#' * level} {txt}")
        return

    if name == "figcaption":
        txt = norm_ws(el.get_text(" ", strip=True))
        if txt:
            out_blocks.append(f"*{txt}*")
        return

    if name in ("ul", "ol"):
        items = []
        for idx, li in enumerate(el.find_all("li", recursive=False), 1):
            for tag_span in li.find_all("span", class_="ltx_tag_item"):
                tag_span.decompose()
            t = norm_ws(li.get_text(" ", strip=True))
            if t:
                prefix = f"{idx}." if name == "ol" else "-"
                items.append(f"{prefix} {t}")
        if items:
            out_blocks.append("\n".join(items))
        return

    if name == "pre":
        code_txt = el.get_text("\n", strip=True)
        if code_txt:
            out_blocks.append(f"```\n{code_txt}\n```")
        return

    if name == "blockquote":
        txt = norm_ws(el.get_text(" ", strip=True))
        if txt:
            out_blocks.append(f"> {txt}")
        return

    if name == "p" or "ltx_p" in classes:
        txt = norm_ws(el.get_text(" ", strip=True))
        if txt:
            out_blocks.append(txt)
        return

    # 容器节点继续向下递归
    for child in el.children:
        if isinstance(child, Tag):
            _node_to_md_blocks(child, out_blocks, table_counter)


def bucket_section_title(title: str) -> str:
    """将论文/技术报告章节标题映射至标准语义槽位，便于下游 LLM 按章节定向抽取。"""
    t = title.lower().strip()
    if any(k in t for k in ["reference", "bibliography"]):
        return "references"
    if any(k in t for k in ["abstract"]):
        return "abstract"
    if any(k in t for k in ["introduction", "overview", "motivation"]):
        return "intro"
    if any(k in t for k in ["related work", "background", "preliminar", "prior work", "literature"]):
        return "related_work"
    if any(
        k in t
        for k in [
            "experiment",
            "result",
            "evaluat",
            "benchmark",
            "ablation",
            "comparison",
            "empirical",
            "quantitative",
            "capability",
            "performance",
        ]
    ):
        return "experiments"
    if any(
        k in t
        for k in [
            "method",
            "approach",
            "model",
            "architecture",
            "framework",
            "training",
            "design",
            "system",
            "formulation",
            "algorithm",
            "inference",
            "data",
            "tokenizer",
            "scaling",
            "simulat",
            "representation",
        ]
    ):
        return "method"
    if any(k in t for k in ["conclusion", "discussion", "future", "limitation", "summary", "broader impact", "ethic"]):
        return "conclusion"
    if any(k in t for k in ["appendix", "supplement", "contributor", "acknowledg"]):
        return "appendix"
    return "other"


def extract_arxiv_html(arxiv_id: str, session: requests.Session) -> dict | None:
    url = f"https://arxiv.org/html/{arxiv_id}"
    try:
        resp = session.get(url, headers=HEADERS, timeout=25)
    except Exception:
        return None
    if resp.status_code != 200:
        return None

    soup = BeautifulSoup(decode_html(resp), "lxml")
    article = soup.find("article", class_="ltx_document")
    if not article:
        return None

    clean_math_tags(article)

    table_counter = [0]
    sections = []

    # Abstract
    abs_div = article.find("div", class_="ltx_abstract")
    if abs_div:
        abs_blocks = []
        _node_to_md_blocks(abs_div, abs_blocks, table_counter)
        abs_text = "\n\n".join(abs_blocks)
        abs_text = re.sub(r"^Abstract\s*", "", abs_text, flags=re.IGNORECASE).strip()
        if abs_text:
            sections.append({"heading": "Abstract", "bucket": "abstract", "content": abs_text})

    # Top-level sections + appendices
    for sec in article.find_all(["section"], recursive=False):
        cls = sec.get("class") or []
        if "ltx_bibliography" in cls:
            continue
        h_tag = sec.find(["h1", "h2", "h3", "h4"], class_="ltx_title", recursive=False)
        heading = norm_ws(h_tag.get_text(" ", strip=True)) if h_tag else "Section"
        # 移除顶部标题标签后递归转换正文块
        if h_tag:
            h_tag.decompose()
        blocks = []
        _node_to_md_blocks(sec, blocks, table_counter)
        content = "\n\n".join(blocks).strip()
        if content:
            bucket = "appendix" if "ltx_appendix" in cls else bucket_section_title(heading)
            sections.append({"heading": heading, "bucket": bucket, "content": content})

    # References (仅保留在全文 md 末尾，不计入轻量精抽 json)
    bib_sec = article.find("section", class_="ltx_bibliography")
    refs_lines = []
    if bib_sec:
        for li in bib_sec.find_all("li", class_="ltx_bibitem"):
            t = norm_ws(li.get_text(" ", strip=True))
            if t:
                refs_lines.append(f"- {t}")

    body_chars = sum(len(s["content"]) for s in sections)
    if body_chars < 2500:
        return None

    return {
        "source_used": "arxiv_html",
        "source_url": url,
        "sections": sections,
        "references": "\n".join(refs_lines),
        "num_tables": table_counter[0],
    }


def split_markdown_into_sections(md_text: str) -> tuple[list, str, int]:
    """将 pymupdf4llm 生成的 Markdown 按标题切分成结构化章节，并分离 References。"""
    # 统计 Markdown 表格数量（按表头分隔符出现次数）
    num_tables = len(re.findall(r"(?m)^\|[\s:-]+\|", md_text))

    # 优先按一级/二级标题切分，避免把 ### 子标题拆散；若全文无 #/## 标题再退回到 ###
    h12 = re.compile(r"(?m)^(#{1,2}\s+.+)$")
    if h12.search(md_text):
        heading_pattern = h12
    else:
        heading_pattern = re.compile(r"(?m)^(#{1,4}\s+.+)$")
    parts = heading_pattern.split(md_text)

    sections = []
    refs_text = ""

    # 处理首个标题前的导语/摘要
    preamble = parts[0].strip()
    if preamble:
        sections.append({"heading": "Header & Abstract", "bucket": "abstract", "content": preamble})

    for i in range(1, len(parts), 2):
        raw_h = parts[i].strip()
        heading = raw_h.lstrip("#").strip("* ").strip()
        body = parts[i + 1].strip() if i + 1 < len(parts) else ""
        if not body and not heading:
            continue
        bucket = bucket_section_title(heading)
        if bucket == "references":
            refs_text = (refs_text + "\n\n" + body).strip()
        else:
            sections.append({"heading": heading, "bucket": bucket, "content": body})

    return sections, refs_text, num_tables


def extract_arxiv_pdf(arxiv_id: str, pdf_url: str, session: requests.Session) -> dict | None:
    pdf_path = os.path.join(PDF_DIR, f"{arxiv_id}.pdf")
    if not os.path.exists(pdf_path) or os.path.getsize(pdf_path) < 10240:
        resp = session.get(pdf_url, headers=HEADERS, timeout=60)
        if resp.status_code != 200 or len(resp.content) < 10240:
            return None
        with open(pdf_path, "wb") as f:
            f.write(resp.content)

    md_text = pymupdf4llm.to_markdown(pdf_path)
    sections, refs_text, num_tables = split_markdown_into_sections(md_text)
    if sum(len(s["content"]) for s in sections) < 1500:
        return None

    return {
        "source_used": "arxiv_pdf",
        "source_url": pdf_url,
        "sections": sections,
        "references": refs_text,
        "num_tables": num_tables,
        "pdf_path": pdf_path,
    }


def extract_tech_report(row: pd.Series, session: requests.Session) -> dict | None:
    url = str(row["pdf_url"]).strip()
    stop_headings = {"related posts", "related articles", "read more", "more from google deepmind"}
    try:
        resp = session.get(url, headers=HEADERS, timeout=25)
        if resp.status_code == 200:
            soup = BeautifulSoup(decode_html(resp), "lxml")
            for t in soup(["script", "style", "nav", "footer", "noscript", "svg"]):
                t.decompose()
            candidates = soup.find_all(["article", "main"])
            container = max(candidates, key=lambda c: len(c.get_text(" ", strip=True))) if candidates else soup.body
            if container:
                blocks = []
                table_counter = [0]
                _node_to_md_blocks(container, blocks, table_counter)
                # 剔除技术博客文末的“相关推荐文章”区块（如后续模型新闻链接），防止跨时期信息污染
                cleaned_blocks = []
                for blk in blocks:
                    if blk.startswith("#") and blk.lstrip("# ").strip().lower() in stop_headings:
                        break
                    cleaned_blocks.append(blk)
                md_body = "\n\n".join(cleaned_blocks).strip()
                if len(md_body) >= 2000:
                    sections, refs_text, _ = split_markdown_into_sections(md_body)
                    return {
                        "source_used": "tech_report_html",
                        "source_url": resp.url,
                        "sections": sections,
                        "references": refs_text,
                        "num_tables": table_counter[0],
                    }
    except Exception:
        pass

    # 兜底：Jina Reader
    try:
        rj = session.get(f"https://r.jina.ai/{url}", headers=HEADERS, timeout=30)
        if rj.status_code == 200 and len(rj.text) >= 1500:
            sections, refs_text, num_tables = split_markdown_into_sections(rj.text)
            return {
                "source_used": "tech_report_jina",
                "source_url": url,
                "sections": sections,
                "references": refs_text,
                "num_tables": num_tables,
            }
    except Exception:
        pass
    return None


def save_outputs(row: pd.Series, parsed: dict) -> dict:
    pid = str(row["id"]).strip()
    title = str(row["title"]).strip()
    doc_type = str(row["doc_type"]).strip()
    published = str(row["published"]).strip()
    orgs = str(row["organizations"]).strip()

    sections = parsed["sections"]
    refs = parsed.get("references", "")

    # 1. 组装完整 Markdown 文件
    md_parts = [
        "---",
        f'id: "{pid}"',
        f'doc_type: "{doc_type}"',
        f'title: "{title.replace(chr(34), chr(39))}"',
        f'published: "{published}"',
        f'organizations: "{orgs}"',
        f'source_used: "{parsed["source_used"]}"',
        f'source_url: "{parsed["source_url"]}"',
        "---",
        "",
        f"# {title}",
        "",
    ]
    for sec in sections:
        md_parts.append(f"## {sec['heading']}")
        md_parts.append("")
        md_parts.append(sec["content"])
        md_parts.append("")

    if refs:
        md_parts.append("## References")
        md_parts.append("")
        md_parts.append(refs)
        md_parts.append("")

    full_md = "\n".join(md_parts)
    md_path = os.path.join(MD_DIR, f"{pid}.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(full_md)

    # 2. 按语义槽位聚合轻量 sections JSON（去掉 References，并对超长附录如千人致谢做截断提示）
    bucketed = {
        "abstract": [],
        "intro": [],
        "related_work": [],
        "method": [],
        "experiments": [],
        "conclusion": [],
        "other": [],
        "appendix": [],
    }
    for sec in sections:
        b = sec["bucket"] if sec["bucket"] in bucketed else "other"
        txt = f"### {sec['heading']}\n{sec['content']}"
        if b == "appendix" and len(txt) > 8000:
            txt = txt[:8000] + "\n\n[...appendix truncated for extraction...]"
        bucketed[b].append(txt)

    sec_payload = {
        "id": pid,
        "doc_type": doc_type,
        "title": title,
        "published": published,
        "organizations": orgs,
        "source_used": parsed["source_used"],
        "source_url": parsed["source_url"],
        "sections_by_role": {k: "\n\n".join(v) for k, v in bucketed.items() if v},
    }
    json_path = os.path.join(SEC_DIR, f"{pid}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sec_payload, f, ensure_ascii=False, indent=2)

    body_chars_no_refs = sum(len(s["content"]) for s in sections)
    return {
        "id": pid,
        "doc_type": doc_type,
        "title": title,
        "source_used": parsed["source_used"],
        "source_url": parsed["source_url"],
        "status": "OK",
        "total_chars": len(full_md),
        "body_chars_no_refs": body_chars_no_refs,
        "est_tokens_no_refs": body_chars_no_refs // 4,
        "num_sections": len(sections),
        "num_tables": parsed.get("num_tables", 0),
        "md_path": os.path.relpath(md_path, ROOT),
        "json_path": os.path.relpath(json_path, ROOT),
        "pdf_path": os.path.relpath(parsed["pdf_path"], ROOT) if parsed.get("pdf_path") else "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="强制重新抓取已缓存的文献")
    parser.add_argument("--limit", type=int, default=0, help="仅抓取前 N 篇用于调试")
    args = parser.parse_args()

    os.makedirs(MD_DIR, exist_ok=True)
    os.makedirs(SEC_DIR, exist_ok=True)
    os.makedirs(PDF_DIR, exist_ok=True)

    df = pd.read_csv(os.path.join(ROOT, "core_candidates_top45.csv"), dtype={"id": str})
    if args.limit > 0:
        df = df.head(args.limit)

    manifest_rows = []
    session = requests.Session()
    total = len(df)

    for idx, (_, row) in enumerate(df.iterrows(), 1):
        pid = str(row["id"]).strip()
        md_path = os.path.join(MD_DIR, f"{pid}.md")
        json_path = os.path.join(SEC_DIR, f"{pid}.json")

        # 断点续跑：已抓取且非强制模式直接读取已有状态
        if not args.force and os.path.exists(md_path) and os.path.exists(json_path):
            with open(json_path, "r", encoding="utf-8") as jf:
                sec_data = json.load(jf)
            with open(md_path, "r", encoding="utf-8") as mf:
                md_text = mf.read()
            body_chars = sum(len(v) for v in sec_data.get("sections_by_role", {}).values())
            manifest_rows.append({
                "id": pid,
                "doc_type": row["doc_type"],
                "title": row["title"],
                "source_used": sec_data.get("source_used", "cached"),
                "source_url": sec_data.get("source_url", row["pdf_url"]),
                "status": "OK (cached)",
                "total_chars": len(md_text),
                "body_chars_no_refs": body_chars,
                "est_tokens_no_refs": body_chars // 4,
                "num_sections": len(sec_data.get("sections_by_role", {})),
                "num_tables": len(re.findall(r"(?m)^\|[\s:-]+\|", md_text)),
                "md_path": os.path.relpath(md_path, ROOT),
                "json_path": os.path.relpath(json_path, ROOT),
                "pdf_path": os.path.relpath(os.path.join(PDF_DIR, f"{pid}.pdf"), ROOT)
                if os.path.exists(os.path.join(PDF_DIR, f"{pid}.pdf"))
                else "",
            })
            print(f"[{idx:02d}/{total}] {pid:14s} -> CACHED")
            continue

        parsed = None
        if pid.startswith("TR-"):
            parsed = extract_tech_report(row, session)
            time.sleep(0.8)
        else:
            parsed = extract_arxiv_html(pid, session)
            if parsed is None:
                parsed = extract_arxiv_pdf(pid, str(row["pdf_url"]).strip(), session)
            time.sleep(1.5)  # 遵守 arXiv 礼貌抓取间隔

        if parsed:
            rec = save_outputs(row, parsed)
            manifest_rows.append(rec)
            print(
                f"[{idx:02d}/{total}] {pid:14s} -> OK ({rec['source_used']:16s}) | "
                f"secs={rec['num_sections']:2d} tables={rec['num_tables']:2d} body_chars={rec['body_chars_no_refs']:,}"
            )
        else:
            manifest_rows.append({
                "id": pid,
                "doc_type": row["doc_type"],
                "title": row["title"],
                "source_used": "NONE",
                "source_url": row["pdf_url"],
                "status": "FAILED",
                "total_chars": 0,
                "body_chars_no_refs": 0,
                "est_tokens_no_refs": 0,
                "num_sections": 0,
                "num_tables": 0,
                "md_path": "",
                "json_path": "",
                "pdf_path": "",
            })
            print(f"[{idx:02d}/{total}] {pid:14s} -> FAILED")

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = os.path.join(OUT_DIR, "manifest_top45.csv")
    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    ok_cnt = manifest_df["status"].str.startswith("OK").sum()
    print("=" * 70)
    print(f"Top 45 全文抓取完成！成功 {ok_cnt}/{total}")
    print("来源方式分布:", manifest_df["source_used"].value_counts().to_dict())
    print(f"正文总字符数（不含参考文献）: {manifest_df['body_chars_no_refs'].sum():,}")
    print(f"清单文件已保存至: {manifest_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
