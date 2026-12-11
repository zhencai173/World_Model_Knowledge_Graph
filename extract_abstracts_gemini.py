"""
世界模型知识图谱 — 工序 A：328 篇论文与技术报告摘要全量结构化抽取脚本
使用 Google AI Studio 官方新版 google-genai SDK (Interactions API) + gemini-3.5-flash-lite。

特性：
1. 严格 Structured Outputs（Pydantic JSON Schema 约束 + 受控词表）
2. 默认 thinking_level="minimal" 且 store=False，兼顾低延迟、高吞吐与最低费用（328 篇全量约 $0.35）
3. 支持并发请求、指数退避重试、JSONL 断点续跑（中断后重跑自动跳过已完成论文）
4. 实时统计 Input / Output / Thought / Cached Tokens 与预估美元/人民币费用
5. 抽取后自动执行实体同义词归一化、同名异义消歧（如 3 个 UniSim）并导出可直接导入 Neo4j 的节点与关系 CSV

用法示例：
  # 1. 离线自检（不调 API，检查输入数据、Prompt 与 Schema 合法性）
  python extract_abstracts_gemini.py --dry-run

  # 2. 先抽 10 篇代表标杆试跑验收（约 $0.01）
  python extract_abstracts_gemini.py --sample-landmarks

  # 3. 全量跑完剩余全部 328 篇（支持断点续跑）
  python extract_abstracts_gemini.py --workers 5

  # 4. 仅基于已有 raw_extractions.jsonl 重新做清洗对齐并导出 Neo4j CSV（0 费用）
  python extract_abstracts_gemini.py --export-only
"""

import argparse
import concurrent.futures
import json
import os
import re
import threading
import time
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from google import genai
from tqdm import tqdm

from kg_schema import (
    HOMONYM_ENTITY_OVERRIDES,
    PaperAbstractExtraction,
    canonicalize_dataset_or_benchmark,
    canonicalize_tech,
    fallback_domain_from_category,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
PAPERS_CSV = os.path.join(ROOT, "kg_papers.csv")
ORGS_CSV = os.path.join(ROOT, "kg_paper_orgs.csv")
CITES_CSV = os.path.join(ROOT, "kg_cites_edges.csv")

OUT_DIR = os.path.join(ROOT, "extraction_abstracts")
RAW_JSONL = os.path.join(OUT_DIR, "raw_extractions.jsonl")
STATS_JSON = os.path.join(OUT_DIR, "run_stats.json")
NEO4J_DIR = os.path.join(OUT_DIR, "neo4j_stage1")

# gemini-3.5-flash-lite 付费层 Standard 官方单价 (USD / 1M tokens)
PRICE_INPUT_PER_M = 0.30
PRICE_OUTPUT_PER_M = 2.50  # 包含 thinking tokens
PRICE_CACHED_PER_M = 0.03
USD_TO_CNY = 7.25

# 试跑验收的 10 篇典型样本（覆盖世界模型、视频基座、评测基准、综述、技术报告与 3 个同名 UniSim）
LANDMARK_SAMPLE_IDS = [
    "2503.20523",  # GAIA-2 (WorldModel, Autonomous Driving)
    "2506.09985",  # V-JEPA 2 (WorldModel, JEPA)
    "2301.04104",  # DreamerV3 (WorldModel, MBRL)
    "2311.15127",  # Stable Video Diffusion (VideoFoundationModel)
    "2504.00983",  # WorldScore (Benchmark)
    "2411.14499",  # Tsinghua World Model Survey (Survey)
    "TR-SORA-2024",  # Sora Technical Report
    "TR-GENIE3-2025",  # Genie 3 Technical Report
    "2308.01898",  # UniSim #1 (Waabi, AD)
    "2310.06114",  # UniSim #2 (DeepMind, Robotics)
]

SYSTEM_INSTRUCTION = """You are an expert AI researcher building a high-precision Knowledge Graph of World Models from academic papers and official technical reports.

Extract structured metadata, technical components, and explicit model-to-model relationships strictly from the provided paper metadata and abstract.

Strict rules:
1. Distinguish paper_role carefully:
   - 'WorldModel': proposes a world model, interactive world simulator, or world-action model.
   - 'VideoFoundationModel': general text/image-to-video generator without explicit action/world-dynamics modeling (e.g., Stable Video Diffusion, Wan, CogVideoX, HunyuanVideo, Make-A-Video).
   - 'Benchmark': introduces an evaluation benchmark/suite (e.g., VBench, WorldScore, WorldLens).
   - 'Dataset': primarily introduces a dataset (e.g., OmniWorld).
   - 'Survey': literature review, survey, or position paper.
   - 'MethodOrTheory': caching/acceleration/distillation technique or theoretical study.
2. NEVER hallucinate relationships or benchmarks. Only emit a ModelRelation if the abstract explicitly names the target model and states evolution, derivation, comparison, or outperformance; always copy a short verbatim quote from the abstract into 'evidence'.
3. Prefer canonical English terminology for architecture_components, datasets_mentioned, and benchmarks_mentioned.
4. Keep entity_name short and clean (e.g. 'GAIA-2', 'DreamerV3', 'HunyuanWorld 1.0'). Return '' for surveys with no named system.
5. Output valid JSON strictly adhering to the provided JSON Schema."""

RESPONSE_JSON_SCHEMA = PaperAbstractExtraction.model_json_schema()


def build_user_prompt(row: pd.Series) -> str:
    return (
        f"Paper ID: {row['id']}\n"
        f"Document Type: {row.get('doc_type', 'arXiv Paper')}\n"
        f"Published: {row.get('published', '')}\n"
        f"Category: {row.get('category', '')}\n"
        f"Venue: {row.get('venue', '')}\n"
        f"Organizations: {row.get('organizations', '')}\n"
        f"Has Open-Source Code Link: {row.get('has_code', False)}\n"
        f"Keywords: {row.get('keywords', '')}\n"
        f"Title: {row['title']}\n"
        f"Abstract:\n{row['summary']}"
    )


def load_completed_records(jsonl_path: str) -> dict:
    completed = {}
    if not os.path.exists(jsonl_path):
        return completed
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("status") == "ok" and obj.get("id"):
                    completed[str(obj["id"])] = obj
            except json.JSONDecodeError:
                continue
    return completed


def extract_single_paper(
    client: genai.Client,
    row: pd.Series,
    model: str,
    thinking_level: str,
    max_retries: int = 4,
) -> dict:
    pid = str(row["id"]).strip()
    user_prompt = build_user_prompt(row)
    last_err = None

    for attempt in range(1, max_retries + 1):
        try:
            interaction = client.interactions.create(
                model=model,
                system_instruction=SYSTEM_INSTRUCTION,
                input=user_prompt,
                store=False,
                generation_config={
                    "thinking_level": thinking_level,
                    "max_output_tokens": 2048,
                },
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": RESPONSE_JSON_SCHEMA,
                },
            )
            raw_text = interaction.output_text
            if not raw_text:
                raise ValueError(f"Empty output_text (status={getattr(interaction, 'status', None)})")

            parsed = PaperAbstractExtraction.model_validate_json(raw_text)
            usage = getattr(interaction, "usage", None)
            usage_dict = {
                "input_tokens": int(getattr(usage, "total_input_tokens", 0) or 0),
                "output_tokens": int(getattr(usage, "total_output_tokens", 0) or 0),
                "thought_tokens": int(getattr(usage, "total_thought_tokens", 0) or 0),
                "cached_tokens": int(getattr(usage, "total_cached_tokens", 0) or 0),
                "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
            }
            return {
                "id": pid,
                "status": "ok",
                "model": model,
                "extracted_at": datetime.now().isoformat(timespec="seconds"),
                "usage": usage_dict,
                "data": parsed.model_dump(),
            }
        except Exception as e:
            last_err = str(e)
            if attempt < max_retries:
                wait_s = min(2.0 * (2 ** (attempt - 1)), 20.0)
                time.sleep(wait_s)

    return {
        "id": pid,
        "status": "error",
        "model": model,
        "extracted_at": datetime.now().isoformat(timespec="seconds"),
        "error": last_err,
        "usage": {},
        "data": None,
    }


def make_slug(prefix: str, text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return f"{prefix}_{slug}" if slug else f"{prefix}_unknown"


def export_neo4j_stage1_csvs(papers_df: pd.DataFrame, completed: dict) -> None:
    """将 raw_extractions.jsonl 与现有元数据/机构/引文融合清洗，导出可直接入库 Neo4j 的 CSV 表。"""
    os.makedirs(NEO4J_DIR, exist_ok=True)
    orgs_df = pd.read_csv(ORGS_CSV, dtype={"paper_id": str, "org_id": str})
    cites_df = pd.read_csv(CITES_CSV, dtype={"source": str, "target": str})

    paper_lookup = papers_df.set_index("id").to_dict("index")

    nodes_models = []
    nodes_pubs = []
    arch_registry = {}  # tech_name -> category
    domain_set = set()
    dataset_set = set()
    benchmark_registry = {}  # bench_name -> source_paper_id (optional)

    edges_documented_in = []
    edges_adopts_tech = []
    edges_applied_to = []
    edges_trained_on = []
    edges_evaluated_on = []
    edges_model_rels = []

    # 1. 所有 328 篇文献先构建 Publication 节点，并对有抽取结果的条目构建实体与关系
    for pid, pinfo in paper_lookup.items():
        rec = completed.get(pid)
        data = rec["data"] if rec and rec.get("status") == "ok" else None

        paper_role = data["paper_role"] if data else "Unextracted"
        one_line_zh = data["one_line_summary_zh"] if data else ""

        nodes_pubs.append({
            "paper_id": pid,
            "doc_type": pinfo.get("doc_type", "arXiv Paper"),
            "paper_role": paper_role,
            "title": pinfo.get("title", ""),
            "published": pinfo.get("published", ""),
            "release_year": str(pinfo.get("published", ""))[:4],
            "venue": pinfo.get("venue", ""),
            "category": pinfo.get("category", ""),
            "citation_count": int(pd.to_numeric(pinfo.get("citation_count", 0), errors="coerce") or 0),
            "has_code": bool(pinfo.get("has_code", False)),
            "url": pinfo.get("pdf_url", ""),
            "one_line_summary_zh": one_line_zh,
        })

        if not data:
            continue

        # 确定实体规范名（优先应用同名消歧覆盖表，如 3 个 UniSim）
        entity_name = HOMONYM_ENTITY_OVERRIDES.get(pid, str(data.get("entity_name") or "").strip())

        # 若该论文自身提出了一个 Benchmark，注册到 Benchmark 节点并绑定来源论文
        if paper_role == "Benchmark" and entity_name:
            bname = canonicalize_dataset_or_benchmark(entity_name)
            benchmark_registry[bname] = pid

        # 若该论文自身提出了一个 Dataset，注册到 Dataset 节点
        if paper_role == "Dataset" and entity_name:
            dataset_set.add(canonicalize_dataset_or_benchmark(entity_name))

        # 仅对模型与方法类论文构建 Model/Method 实体节点（避免把 Survey / Benchmark 混建成 WorldModel）
        if paper_role in ("WorldModel", "VideoFoundationModel", "MethodOrTheory") and entity_name:
            model_id = f"M_{pid}"
            domains = data.get("application_domains") or [fallback_domain_from_category(pinfo.get("category", ""))]

            nodes_models.append({
                "model_id": model_id,
                "name": entity_name,
                "aliases": "; ".join(data.get("entity_aliases") or []),
                "paper_role": paper_role,
                "paradigm": data.get("paradigm", "Not Applicable"),
                "open_status": data.get("open_status", "Unknown"),
                "param_scale": data.get("param_scale") or "",
                "action_control": data.get("action_control", "None"),
                "input_modalities": "; ".join(data.get("input_modalities") or []),
                "output_modalities": "; ".join(data.get("output_modalities") or []),
                "published": pinfo.get("published", ""),
                "release_year": str(pinfo.get("published", ""))[:4],
                "citation_count": int(pd.to_numeric(pinfo.get("citation_count", 0), errors="coerce") or 0),
                "source_paper_id": pid,
                "one_line_summary_zh": one_line_zh,
            })

            edges_documented_in.append({"model_id": model_id, "paper_id": pid, "relation": "DOCUMENTED_IN"})

            for dom in domains:
                dom_clean = str(dom).strip()
                if dom_clean:
                    domain_set.add(dom_clean)
                    edges_applied_to.append({
                        "model_id": model_id,
                        "domain_name": dom_clean,
                        "relation": "APPLIED_TO",
                    })

            for tech in data.get("architecture_components") or []:
                tname = canonicalize_tech(tech.get("name", ""))
                if tname:
                    if tname not in arch_registry:
                        arch_registry[tname] = tech.get("category", "Backbone")
                    edges_adopts_tech.append({
                        "model_id": model_id,
                        "tech_name": tname,
                        "role": str(tech.get("role", "")).strip(),
                        "relation": "ADOPTS_TECH",
                    })

            for ds in data.get("datasets_mentioned") or []:
                dname = canonicalize_dataset_or_benchmark(ds)
                if dname:
                    dataset_set.add(dname)
                    edges_trained_on.append({
                        "model_id": model_id,
                        "dataset_name": dname,
                        "relation": "TRAINED_ON",
                    })

            for bm in data.get("benchmarks_mentioned") or []:
                bname = canonicalize_dataset_or_benchmark(bm)
                if bname:
                    benchmark_registry.setdefault(bname, "")
                    edges_evaluated_on.append({
                        "model_id": model_id,
                        "benchmark_name": bname,
                        "relation": "EVALUATED_ON",
                    })

            for rel in data.get("model_relations") or []:
                tgt = str(rel.get("target_model") or "").strip()
                if tgt and tgt.lower() != entity_name.lower():
                    edges_model_rels.append({
                        "source_model_id": model_id,
                        "source_model_name": entity_name,
                        "relation": rel.get("relation_type", "COMPARED_WITH"),
                        "target_model_name": tgt,
                        "benchmark_or_context": rel.get("benchmark_or_context") or "",
                        "evidence": str(rel.get("evidence") or "").strip(),
                        "source_paper_id": pid,
                    })

    # 2. 保存所有 Neo4j 节点表（显式声明列名，防止局部试跑时某表为空导致 KeyError）
    pd.DataFrame(
        nodes_pubs,
        columns=[
            "paper_id", "doc_type", "paper_role", "title", "published", "release_year",
            "venue", "category", "citation_count", "has_code", "url", "one_line_summary_zh",
        ],
    ).to_csv(os.path.join(NEO4J_DIR, "nodes_publications.csv"), index=False, encoding="utf-8-sig")

    models_df = pd.DataFrame(
        nodes_models,
        columns=[
            "model_id", "name", "aliases", "paper_role", "paradigm", "open_status",
            "param_scale", "action_control", "input_modalities", "output_modalities",
            "published", "release_year", "citation_count", "source_paper_id", "one_line_summary_zh",
        ],
    )
    models_df.to_csv(os.path.join(NEO4J_DIR, "nodes_models.csv"), index=False, encoding="utf-8-sig")

    nodes_orgs = orgs_df[["org_id", "org_name", "country", "type"]].drop_duplicates(subset=["org_id"]).sort_values("org_name")
    nodes_orgs.to_csv(os.path.join(NEO4J_DIR, "nodes_organizations.csv"), index=False, encoding="utf-8-sig")

    nodes_arch = pd.DataFrame(
        [{"tech_id": make_slug("TECH", k), "name": k, "category": v} for k, v in sorted(arch_registry.items())],
        columns=["tech_id", "name", "category"],
    )
    nodes_arch.to_csv(os.path.join(NEO4J_DIR, "nodes_architectures.csv"), index=False, encoding="utf-8-sig")

    nodes_dom = pd.DataFrame(
        [{"domain_id": make_slug("DOM", d), "name": d} for d in sorted(domain_set)],
        columns=["domain_id", "name"],
    )
    nodes_dom.to_csv(os.path.join(NEO4J_DIR, "nodes_domains.csv"), index=False, encoding="utf-8-sig")

    nodes_ds = pd.DataFrame(
        [{"dataset_id": make_slug("DS", d), "name": d} for d in sorted(dataset_set)],
        columns=["dataset_id", "name"],
    )
    nodes_ds.to_csv(os.path.join(NEO4J_DIR, "nodes_datasets.csv"), index=False, encoding="utf-8-sig")

    nodes_bm = pd.DataFrame(
        [{"benchmark_id": make_slug("BM", k), "name": k, "source_paper_id": v} for k, v in sorted(benchmark_registry.items())],
        columns=["benchmark_id", "name", "source_paper_id"],
    )
    nodes_bm.to_csv(os.path.join(NEO4J_DIR, "nodes_benchmarks.csv"), index=False, encoding="utf-8-sig")

    # 3. 保存所有 Neo4j 关系表
    pd.DataFrame(edges_documented_in, columns=["model_id", "paper_id", "relation"]).drop_duplicates().to_csv(
        os.path.join(NEO4J_DIR, "edges_documented_in.csv"), index=False, encoding="utf-8-sig"
    )
    paper_org_edges = orgs_df[["paper_id", "org_id"]].drop_duplicates().assign(relation="DEVELOPED_BY")
    paper_org_edges.to_csv(os.path.join(NEO4J_DIR, "edges_developed_by.csv"), index=False, encoding="utf-8-sig")

    # 同时生成 Model -> Organization 直连边，方便 Neo4j 单跳查询某机构研发的所有世界模型
    model_org_edges = (
        models_df[["model_id", "source_paper_id"]]
        .merge(orgs_df[["paper_id", "org_id"]].drop_duplicates(), left_on="source_paper_id", right_on="paper_id", how="inner")
        [["model_id", "org_id"]]
        .drop_duplicates()
        .assign(relation="DEVELOPED_BY")
    )
    model_org_edges.to_csv(os.path.join(NEO4J_DIR, "edges_model_developed_by.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame(edges_adopts_tech, columns=["model_id", "tech_name", "role", "relation"]).drop_duplicates(
        subset=["model_id", "tech_name"]
    ).to_csv(os.path.join(NEO4J_DIR, "edges_adopts_tech.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame(edges_applied_to, columns=["model_id", "domain_name", "relation"]).drop_duplicates().to_csv(
        os.path.join(NEO4J_DIR, "edges_applied_to.csv"), index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(edges_trained_on, columns=["model_id", "dataset_name", "relation"]).drop_duplicates().to_csv(
        os.path.join(NEO4J_DIR, "edges_trained_on.csv"), index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(edges_evaluated_on, columns=["model_id", "benchmark_name", "relation"]).drop_duplicates().to_csv(
        os.path.join(NEO4J_DIR, "edges_evaluated_on.csv"), index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        edges_model_rels,
        columns=[
            "source_model_id", "source_model_name", "relation", "target_model_name",
            "benchmark_or_context", "evidence", "source_paper_id",
        ],
    ).drop_duplicates(subset=["source_model_id", "relation", "target_model_name"]).to_csv(
        os.path.join(NEO4J_DIR, "edges_model_relations.csv"), index=False, encoding="utf-8-sig"
    )
    cites_df.drop_duplicates(subset=["source", "target"]).to_csv(
        os.path.join(NEO4J_DIR, "edges_cites.csv"), index=False, encoding="utf-8-sig"
    )

    print("\n" + "=" * 68)
    print(f"[Neo4j Stage-1 CSV 导出完成] 目录: {NEO4J_DIR}")
    print(f"  节点 -> Publications: {len(nodes_pubs)} | Models/Methods: {len(nodes_models)} | Orgs: {len(nodes_orgs)}")
    print(f"          Architectures: {len(nodes_arch)} | Domains: {len(nodes_dom)} | Datasets: {len(nodes_ds)} | Benchmarks: {len(nodes_bm)}")
    print(f"  关系 -> DOCUMENTED_IN: {len(edges_documented_in)} | ADOPTS_TECH: {len(edges_adopts_tech)} | APPLIED_TO: {len(edges_applied_to)}")
    print(f"          TRAINED_ON: {len(edges_trained_on)} | EVALUATED_ON: {len(edges_evaluated_on)} | MODEL_RELS: {len(edges_model_rels)} | CITES: {len(cites_df)}")
    print("=" * 68)


def calc_cost_usd(input_tokens: int, output_tokens: int, thought_tokens: int, cached_tokens: int) -> float:
    non_cached_input = max(input_tokens - cached_tokens, 0)
    # Gemini 付费层中 output_tokens 与 thought_tokens 同按输出单价计费（若 SDK 的 total_output_tokens 已不含 thought 则相加）
    billed_output = output_tokens + thought_tokens
    return (
        (non_cached_input / 1_000_000) * PRICE_INPUT_PER_M
        + (cached_tokens / 1_000_000) * PRICE_CACHED_PER_M
        + (billed_output / 1_000_000) * PRICE_OUTPUT_PER_M
    )


def main():
    load_dotenv(os.path.join(ROOT, ".env"))

    parser = argparse.ArgumentParser(description="使用 Google AI Studio gemini-3.5-flash-lite 全量抽取 328 篇世界模型摘要")
    parser.add_argument("--api-key", type=str, default=None, help="AI Studio API Key（也可放在 .env 的 GEMINI_API_KEY）")
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite", help="模型名称，默认 gemini-3.5-flash-lite")
    parser.add_argument(
        "--thinking-level",
        type=str,
        default="minimal",
        choices=["minimal", "low", "medium", "high"],
        help="思考深度，摘要抽取推荐 minimal（最省钱最快）",
    )
    parser.add_argument("--workers", type=int, default=5, help="并发线程数，付费层推荐 5-8")
    parser.add_argument("--limit", type=int, default=0, help="仅处理前 N 篇未抽取论文（调试用）")
    parser.add_argument("--sample-landmarks", action="store_true", help="仅抽取 10 篇代表性标杆论文做试跑验收")
    parser.add_argument("--force", action="store_true", help="忽略已有缓存，强制重抽选中论文")
    parser.add_argument("--dry-run", action="store_true", help="离线自检：不发起 API 请求，检查数据、Schema 与预估费用")
    parser.add_argument("--export-only", action="store_true", help="不调用 API，仅基于现有 raw_extractions.jsonl 导出 Neo4j CSV")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    papers_df = pd.read_csv(PAPERS_CSV, dtype={"id": str})
    completed = {} if args.force else load_completed_records(RAW_JSONL)

    if args.export_only:
        print(f"已读取 {len(completed)} 条抽取结果，开始导出 Neo4j CSV...")
        export_neo4j_stage1_csvs(papers_df, completed)
        return

    if args.sample_landmarks:
        target_df = papers_df[papers_df["id"].isin(LANDMARK_SAMPLE_IDS)].copy()
    else:
        target_df = papers_df.copy()

    pending_df = target_df[~target_df["id"].isin(completed.keys())].copy()
    if args.limit > 0:
        pending_df = pending_df.head(args.limit)

    # 离线自检模式
    if args.dry_run:
        sys_chars = len(SYSTEM_INSTRUCTION)
        schema_chars = len(json.dumps(RESPONSE_JSON_SCHEMA))
        total_user_chars = sum(len(build_user_prompt(r)) for _, r in pending_df.iterrows())
        est_in_tokens = int((total_user_chars + len(pending_df) * (sys_chars + schema_chars * 0.4)) / 4)
        est_out_tokens = len(pending_df) * 320
        est_usd = calc_cost_usd(est_in_tokens, est_out_tokens, 0, 0)
        print("=" * 68)
        print("[DRY-RUN 离线自检通过]")
        print(f"  模型配置       : {args.model} (thinking_level={args.thinking_level})")
        print(f"  待抽取论文数   : {len(pending_df)} 篇（已完成跳过: {len(completed)} 篇）")
        print(f"  Pydantic Schema: 顶层字段 {len(RESPONSE_JSON_SCHEMA.get('properties', {}))} 个，校验合法")
        print(f"  预估输入 Tokens: ~{est_in_tokens:,} | 预估输出 Tokens: ~{est_out_tokens:,}")
        print(f"  预估总费用     : ~${est_usd:.3f} USD (约 ¥{est_usd * USD_TO_CNY:.2f} RMB)")
        print("  示例 Prompt 前 260 字符:")
        if len(pending_df):
            print("  " + build_user_prompt(pending_df.iloc[0])[:260].replace("\n", " | "))
        print("=" * 68)
        return

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key or api_key == "your_aistudio_api_key_here":
        raise SystemExit(
            "未检测到有效的 AI Studio API Key！\n"
            "请任选其一配置后再运行：\n"
            "  1. 在项目目录创建 .env 文件并写入：GEMINI_API_KEY=你的AIStudio密钥\n"
            "  2. PowerShell 临时设置：$env:GEMINI_API_KEY=\"你的AIStudio密钥\"\n"
            "  3. 命令行直接传入：python extract_abstracts_gemini.py --api-key \"你的AIStudio密钥\""
        )

    if len(pending_df) == 0:
        print("选中范围内的论文已全部抽取完成！直接重新导出 Neo4j CSV...")
        export_neo4j_stage1_csvs(papers_df, completed)
        return

    client = genai.Client(api_key=api_key)
    print(f"开始抽取 {len(pending_df)} 篇论文（模型={args.model}, thinking={args.thinking_level}, 并发={args.workers}）...")

    write_lock = threading.Lock()
    stats = {
        "ok": 0,
        "error": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thought_tokens": 0,
        "cached_tokens": 0,
    }
    errors = []

    rows_to_run = [row for _, row in pending_df.iterrows()]
    with open(RAW_JSONL, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_map = {
                executor.submit(extract_single_paper, client, row, args.model, args.thinking_level): str(row["id"])
                for row in rows_to_run
            }
            pbar = tqdm(concurrent.futures.as_completed(future_map), total=len(rows_to_run), desc="Extracting")
            for fut in pbar:
                res = fut.result()
                with write_lock:
                    if res["status"] == "ok":
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fout.flush()
                        completed[res["id"]] = res
                        stats["ok"] += 1
                        u = res["usage"]
                        stats["input_tokens"] += u.get("input_tokens", 0)
                        stats["output_tokens"] += u.get("output_tokens", 0)
                        stats["thought_tokens"] += u.get("thought_tokens", 0)
                        stats["cached_tokens"] += u.get("cached_tokens", 0)
                    else:
                        stats["error"] += 1
                        errors.append({"id": res["id"], "error": res.get("error", "")})

                    cost_usd = calc_cost_usd(
                        stats["input_tokens"], stats["output_tokens"], stats["thought_tokens"], stats["cached_tokens"]
                    )
                    pbar.set_postfix(ok=stats["ok"], err=stats["error"], usd=f"${cost_usd:.3f}")

    final_cost_usd = calc_cost_usd(
        stats["input_tokens"], stats["output_tokens"], stats["thought_tokens"], stats["cached_tokens"]
    )
    run_summary = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "thinking_level": args.thinking_level,
        "run_stats": stats,
        "est_cost_usd": round(final_cost_usd, 4),
        "est_cost_cny": round(final_cost_usd * USD_TO_CNY, 2),
        "total_completed_in_jsonl": len(completed),
        "errors": errors,
    }
    with open(STATS_JSON, "w", encoding="utf-8") as sf:
        json.dump(run_summary, sf, ensure_ascii=False, indent=2)

    print("\n" + "-" * 68)
    print(f"本轮完成: 成功 {stats['ok']} 篇 | 失败 {stats['error']} 篇 | 累计完成 {len(completed)}/{len(papers_df)} 篇")
    print(
        f"Token 消耗: Input={stats['input_tokens']:,} (Cached={stats['cached_tokens']:,}) | "
        f"Output={stats['output_tokens']:,} | Thought={stats['thought_tokens']:,}"
    )
    print(f"实测估算费用: ${final_cost_usd:.4f} USD (约 ¥{final_cost_usd * USD_TO_CNY:.2f} RMB)")
    if errors:
        print(f"失败条目已记录至 {STATS_JSON}，重新运行本脚本即可自动重试失败项。")
    print("-" * 68)

    # 自动融合导出 Neo4j 节点与关系 CSV
    export_neo4j_stage1_csvs(papers_df, completed)


if __name__ == "__main__":
    main()
