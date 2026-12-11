"""
世界模型知识图谱 — 工序 B：Top 45 核心模型全文精抽 + Stage1/2 知识融合导出脚本
使用 Google AI Studio 官方新版 google-genai SDK (Interactions API) + gemini-3.5-flash-lite。

核心功能：
1. 读取 core_candidates_top45.csv 与 fulltext_top45/sections/{id}.json（保留完整的引言、相关工作、方法架构、实验与表格）
2. 单篇整篇喂入 1M 上下文窗口，精确抽取：
   - 精确参数规模 (param_scale)、分辨率/帧率 (resolution_fps)、开源状态
   - 架构组件 (ADOPTS_TECH)、分阶段训练/评测数据集 (TRAINED_ON with stage)
   - 定量评测结果 (EVALUATED_ON with metric / score / setting)
   - 跨模型硬核关系 (EVOLVES_FROM / BASED_ON / INSPIRED_BY / OUTPERFORMS / COMPARED_WITH + 原文证据)
   - 核心创新总结 (key_innovations_zh)
3. 融合 Stage 1 (328 篇摘要) 与 Stage 2 (45 篇全文精抽，覆盖更新核心模型)：
   - 过滤泛化描述噪声（如 "prior methods"、"humans"）
   - 自动对齐内部模型节点（匹配 model_id）与外部知名基线节点 (nodes_external_models.csv)
   - 导出最终全套可直接导入 Neo4j 的 CSV 至 neo4j_final/

用法示例：
  python extract_top45_gemini.py --dry-run
  python extract_top45_gemini.py --limit 2
  python extract_top45_gemini.py --workers 4
  python extract_top45_gemini.py --export-only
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
    PaperFullTextExtraction,
    canonicalize_dataset_or_benchmark,
    canonicalize_target_model_name,
    canonicalize_tech,
    fallback_domain_from_category,
    is_generic_target_model,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
PAPERS_CSV = os.path.join(ROOT, "kg_papers.csv")
CORE_CSV = os.path.join(ROOT, "core_candidates_top45.csv")
ORGS_CSV = os.path.join(ROOT, "kg_paper_orgs.csv")
CITES_CSV = os.path.join(ROOT, "kg_cites_edges.csv")
SECTIONS_DIR = os.path.join(ROOT, "fulltext_top45", "sections")

STAGE1_JSONL = os.path.join(ROOT, "extraction_abstracts", "raw_extractions.jsonl")
OUT_DIR = os.path.join(ROOT, "extraction_fulltext")
RAW_JSONL = os.path.join(OUT_DIR, "raw_top45_extractions.jsonl")
STATS_JSON = os.path.join(OUT_DIR, "run_stats_top45.json")
FINAL_NEO4J_DIR = os.path.join(ROOT, "neo4j_final")

# gemini-3.5-flash-lite 付费层 Standard 官方单价 (USD / 1M tokens)
PRICE_INPUT_PER_M = 0.30
PRICE_OUTPUT_PER_M = 2.50
PRICE_CACHED_PER_M = 0.03
USD_TO_CNY = 7.25

SYSTEM_INSTRUCTION = """You are an expert AI researcher constructing a high-precision Knowledge Graph of World Models from full-text academic papers and official technical reports.

Extract rich, verifiable structured knowledge from the full-text sections (including Markdown experiment tables).

Strict rules:
1. Extract exact parameter counts (e.g. '8.4B (World Model) + 285M (Tokenizer)', '1.3B / 14B'), resolution/FPS (e.g. '720p @ 24fps'), and open-source status directly from the text.
2. Under architecture_components, extract up to 8 technical components ACTUALLY used by this paper's own architecture (Backbone, Tokenizer, Dynamics, ActionModule, 3DRepresentation, TrainingStrategy, Efficiency). Never emit category labels as component names or guess unmentioned architectures (e.g. do not label a U-Net model as DiT).
3. Under datasets_used, list specific named datasets used in pretrain, post-train, finetune, or evaluation.
4. Under evaluations, extract key quantitative benchmark results from the Experiments/Results tables (benchmark name, metric, exact score, setting).
5. Under model_relations, extract up to 20 concrete model-to-model relationships:
   - EVOLVES_FROM: direct ancestor in the same model lineage (e.g., GAIA-2 -> GAIA-1, DreamerV3 -> DreamerV2, V-JEPA 2 -> V-JEPA, Genie 3 -> Genie 2).
   - BASED_ON: pretrained backbone or framework this model builds/finetunes upon (e.g., Stable Diffusion 2.1, CogVideoX, Wan, Diffusion Forcing).
   - INSPIRED_BY: conceptual predecessor explicitly cited as inspiration.
   - OUTPERFORMS: named baseline explicitly outperformed by this model in quantitative experiments/tables (cite benchmark/metric in benchmark_or_context and short verbatim/table quote in evidence).
   - COMPARED_WITH: named model benchmarked alongside this model without clear dominance or in qualitative comparison.
   CRITICAL: target_model MUST be a specific named model/system (e.g., 'DreamerV2', 'Sora', 'SVD', 'MuZero', 'RT-2'). NEVER emit generic phrases like 'prior methods', 'baselines', 'state-of-the-art', or 'humans'.
6. Output valid JSON strictly adhering to the provided JSON Schema."""

RESPONSE_JSON_SCHEMA = PaperFullTextExtraction.model_json_schema()


def build_fulltext_prompt(row: pd.Series) -> str:
    pid = str(row["id"]).strip()
    sec_path = os.path.join(SECTIONS_DIR, f"{pid}.json")
    with open(sec_path, "r", encoding="utf-8") as f:
        sec_data = json.load(f)

    roles = sec_data.get("sections_by_role", {})
    ordered_keys = ["abstract", "intro", "related_work", "method", "experiments", "conclusion", "other"]
    chunks = []
    for k in ordered_keys:
        txt = roles.get(k, "").strip()
        if txt:
            chunks.append(f"## [{k.upper()}]\n{txt}")

    # 仅当正文总长 < 140K 且附录含实验/数据细节（非纯致谢）时附带截断后附录
    body_len = sum(len(c) for c in chunks)
    app_txt = roles.get("appendix", "").strip()
    if app_txt and body_len < 140000:
        if any(kw in app_txt.lower() for kw in ["experiment", "dataset", "ablation", "hyperparameter", "architecture", "benchmark", "table"]):
            chunks.append(f"## [APPENDIX_EXCERPT]\n{app_txt[:12000]}")

    body_text = "\n\n".join(chunks)
    # 安全上限 220K chars (~55K tokens)，远低于 1M 上限
    if len(body_text) > 220000:
        body_text = body_text[:220000] + "\n\n[...truncated...]"

    header = (
        f"Paper ID: {pid}\n"
        f"Document Type: {row.get('doc_type', 'arXiv Paper')}\n"
        f"Published: {row.get('published', '')}\n"
        f"Category: {row.get('category', '')}\n"
        f"Organizations: {row.get('organizations', '')}\n"
        f"Has Open-Source Code: {row.get('has_code', False)}\n"
        f"Title: {row['title']}\n\n"
        f"=== FULL TEXT SECTIONS ===\n"
    )
    return header + body_text


def load_completed_jsonl(jsonl_path: str) -> dict:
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


def extract_single_fulltext(
    client: genai.Client,
    row: pd.Series,
    model: str,
    thinking_level: str,
    max_retries: int = 4,
) -> dict:
    pid = str(row["id"]).strip()
    user_prompt = build_fulltext_prompt(row)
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
                    "max_output_tokens": 4096,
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

            parsed = PaperFullTextExtraction.model_validate_json(raw_text)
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
                time.sleep(min(2.5 * (2 ** (attempt - 1)), 25.0))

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


def merge_and_export_final_neo4j(papers_df: pd.DataFrame, stage1: dict, stage2: dict) -> None:
    """融合 Stage 1 (328 篇摘要) 与 Stage 2 (Top 45 全文精抽)，清洗并导出最终 Neo4j CSV 至 neo4j_final/。"""
    os.makedirs(FINAL_NEO4J_DIR, exist_ok=True)
    orgs_df = pd.read_csv(ORGS_CSV, dtype={"paper_id": str, "org_id": str})
    cites_df = pd.read_csv(CITES_CSV, dtype={"source": str, "target": str})

    paper_lookup = papers_df.set_index("id").to_dict("index")

    nodes_pubs = []
    nodes_models = []
    arch_registry = {}
    domain_set = set()
    dataset_set = set()
    benchmark_registry = {}

    edges_documented_in = []
    edges_adopts_tech = []
    edges_applied_to = []
    edges_trained_on = []
    edges_evaluated_on = []
    raw_model_rels = []

    # 1. 遍历全部 328 篇文献，Top 45 优先采信 Stage 2 全文精抽结果
    for pid, pinfo in paper_lookup.items():
        rec2 = stage2.get(pid)
        rec1 = stage1.get(pid)
        is_fulltext = bool(rec2 and rec2.get("status") == "ok")
        rec = rec2 if is_fulltext else rec1
        data = rec["data"] if rec and rec.get("status") == "ok" else None
        source_stage = "fulltext_top45" if is_fulltext else ("abstract_stage1" if data else "unextracted")

        paper_role = data["paper_role"] if data else "Unextracted"
        one_line_zh = data["one_line_summary_zh"] if data else ""

        nodes_pubs.append({
            "paper_id": pid,
            "doc_type": pinfo.get("doc_type", "arXiv Paper"),
            "paper_role": paper_role,
            "extraction_depth": source_stage,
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

        entity_name = HOMONYM_ENTITY_OVERRIDES.get(pid, str(data.get("entity_name") or "").strip())

        if paper_role == "Benchmark" and entity_name:
            bname = canonicalize_dataset_or_benchmark(entity_name)
            benchmark_registry[bname] = pid

        if paper_role == "Dataset" and entity_name:
            dataset_set.add(canonicalize_dataset_or_benchmark(entity_name))

        if paper_role in ("WorldModel", "VideoFoundationModel", "MethodOrTheory") and entity_name:
            model_id = f"M_{pid}"
            domains = data.get("application_domains") or [fallback_domain_from_category(pinfo.get("category", ""))]
            innovations = data.get("key_innovations_zh") or []

            nodes_models.append({
                "model_id": model_id,
                "name": entity_name,
                "aliases": "; ".join(data.get("entity_aliases") or []),
                "paper_role": paper_role,
                "paradigm": data.get("paradigm", "Not Applicable"),
                "open_status": data.get("open_status", "Unknown"),
                "param_scale": data.get("param_scale") or "",
                "resolution_fps": data.get("resolution_fps") or "",
                "action_control": data.get("action_control", "None"),
                "input_modalities": "; ".join(data.get("input_modalities") or []),
                "output_modalities": "; ".join(data.get("output_modalities") or []),
                "published": pinfo.get("published", ""),
                "release_year": str(pinfo.get("published", ""))[:4],
                "citation_count": int(pd.to_numeric(pinfo.get("citation_count", 0), errors="coerce") or 0),
                "source_paper_id": pid,
                "extraction_depth": source_stage,
                "key_innovations_zh": " | ".join(innovations),
                "one_line_summary_zh": one_line_zh,
            })

            edges_documented_in.append({"model_id": model_id, "paper_id": pid, "relation": "DOCUMENTED_IN"})

            for dom in domains:
                dom_clean = str(dom).strip()
                if dom_clean:
                    domain_set.add(dom_clean)
                    edges_applied_to.append({"model_id": model_id, "domain_name": dom_clean, "relation": "APPLIED_TO"})

            for tech in data.get("architecture_components") or []:
                tname = canonicalize_tech(tech.get("name", ""))
                if tname:
                    arch_registry.setdefault(tname, tech.get("category", "Backbone"))
                    edges_adopts_tech.append({
                        "model_id": model_id,
                        "tech_name": tname,
                        "role": str(tech.get("role", "")).strip(),
                        "relation": "ADOPTS_TECH",
                    })

            # 数据集：Stage 2 有 datasets_used (带 stage)，Stage 1 有 datasets_mentioned
            if is_fulltext:
                for ds_obj in data.get("datasets_used") or []:
                    dname = canonicalize_dataset_or_benchmark(ds_obj.get("dataset_name", ""))
                    if dname:
                        dataset_set.add(dname)
                        edges_trained_on.append({
                            "model_id": model_id,
                            "dataset_name": dname,
                            "stage": ds_obj.get("stage", "unspecified"),
                            "relation": "TRAINED_ON",
                        })
            else:
                for ds in data.get("datasets_mentioned") or []:
                    dname = canonicalize_dataset_or_benchmark(ds)
                    if dname:
                        dataset_set.add(dname)
                        edges_trained_on.append({
                            "model_id": model_id,
                            "dataset_name": dname,
                            "stage": "unspecified",
                            "relation": "TRAINED_ON",
                        })

            # 评测基准：Stage 2 有 evaluations (带 metric/score/setting)，Stage 1 有 benchmarks_mentioned
            if is_fulltext:
                for ev in data.get("evaluations") or []:
                    bname = canonicalize_dataset_or_benchmark(ev.get("benchmark", ""))
                    if bname:
                        benchmark_registry.setdefault(bname, "")
                        edges_evaluated_on.append({
                            "model_id": model_id,
                            "benchmark_name": bname,
                            "metric": ev.get("metric") or "",
                            "score": ev.get("score") or "",
                            "setting": ev.get("setting") or "",
                            "relation": "EVALUATED_ON",
                        })
            else:
                for bm in data.get("benchmarks_mentioned") or []:
                    bname = canonicalize_dataset_or_benchmark(bm)
                    if bname:
                        benchmark_registry.setdefault(bname, "")
                        edges_evaluated_on.append({
                            "model_id": model_id,
                            "benchmark_name": bname,
                            "metric": "",
                            "score": "",
                            "setting": "",
                            "relation": "EVALUATED_ON",
                        })

            for rel in data.get("model_relations") or []:
                raw_tgt = str(rel.get("target_model") or "").strip()
                if is_generic_target_model(raw_tgt):
                    continue
                tgt_norm = canonicalize_target_model_name(raw_tgt)
                if not tgt_norm or tgt_norm.lower() == entity_name.lower():
                    continue
                raw_model_rels.append({
                    "source_model_id": model_id,
                    "source_model_name": entity_name,
                    "relation": rel.get("relation_type", "COMPARED_WITH"),
                    "target_model_name": tgt_norm,
                    "benchmark_or_context": rel.get("benchmark_or_context") or "",
                    "evidence": str(rel.get("evidence") or "").strip(),
                    "source_paper_id": pid,
                    "extraction_depth": source_stage,
                })

    # 2. 跨模型关系实体对齐：将 target_model_name 尽量解析到 nodes_models 中的 model_id
    models_df = pd.DataFrame(
        nodes_models,
        columns=[
            "model_id", "name", "aliases", "paper_role", "paradigm", "open_status",
            "param_scale", "resolution_fps", "action_control", "input_modalities", "output_modalities",
            "published", "release_year", "citation_count", "source_paper_id", "extraction_depth",
            "key_innovations_zh", "one_line_summary_zh",
        ],
    )

    name_to_id = {}
    # 第一轮：优先注册所有规范主名称，防止别名误抢注（例如 DreamerV3 别名 Dreamer 抢占原生 Dreamer）
    for _, mr in models_df.iterrows():
        cname = str(mr["name"]).strip().lower()
        if cname:
            name_to_id[cname] = mr["model_id"]
    # 第二轮：补充注册不冲突的别名
    for _, mr in models_df.iterrows():
        for al in str(mr["aliases"]).split(";"):
            al_c = al.strip().lower()
            if al_c and len(al_c) >= 3 and al_c not in name_to_id:
                name_to_id[al_c] = mr["model_id"]

    resolved_rels = []
    external_models = {}  # ext_name -> ext_id
    for r in raw_model_rels:
        tname = r["target_model_name"]
        tid = name_to_id.get(tname.lower())
        if tid and tid == r["source_model_id"]:
            continue
        if tid:
            in_corpus = True
            final_tid = tid
        else:
            in_corpus = False
            final_tid = make_slug("EXT", tname)
            external_models[tname] = final_tid

        resolved_rels.append({
            **r,
            "target_model_id": final_tid,
            "target_in_corpus": in_corpus,
        })

    rels_df = pd.DataFrame(
        resolved_rels,
        columns=[
            "source_model_id", "source_model_name", "relation", "target_model_id",
            "target_model_name", "target_in_corpus", "benchmark_or_context",
            "evidence", "source_paper_id", "extraction_depth",
        ],
    ).drop_duplicates(subset=["source_model_id", "relation", "target_model_id"])

    # 3. 保存全部最终 Neo4j CSV
    pd.DataFrame(
        nodes_pubs,
        columns=[
            "paper_id", "doc_type", "paper_role", "extraction_depth", "title", "published",
            "release_year", "venue", "category", "citation_count", "has_code", "url", "one_line_summary_zh",
        ],
    ).to_csv(os.path.join(FINAL_NEO4J_DIR, "nodes_publications.csv"), index=False, encoding="utf-8-sig")

    models_df.to_csv(os.path.join(FINAL_NEO4J_DIR, "nodes_models.csv"), index=False, encoding="utf-8-sig")

    ext_df = pd.DataFrame(
        [{"model_id": eid, "name": ename} for ename, eid in sorted(external_models.items())],
        columns=["model_id", "name"],
    )
    ext_df.to_csv(os.path.join(FINAL_NEO4J_DIR, "nodes_external_models.csv"), index=False, encoding="utf-8-sig")

    nodes_orgs = orgs_df[["org_id", "org_name", "country", "type"]].drop_duplicates(subset=["org_id"]).sort_values("org_name")
    nodes_orgs.to_csv(os.path.join(FINAL_NEO4J_DIR, "nodes_organizations.csv"), index=False, encoding="utf-8-sig")

    nodes_arch = pd.DataFrame(
        [{"tech_id": make_slug("TECH", k), "name": k, "category": v} for k, v in sorted(arch_registry.items())],
        columns=["tech_id", "name", "category"],
    )
    nodes_arch.to_csv(os.path.join(FINAL_NEO4J_DIR, "nodes_architectures.csv"), index=False, encoding="utf-8-sig")

    nodes_dom = pd.DataFrame(
        [{"domain_id": make_slug("DOM", d), "name": d} for d in sorted(domain_set)],
        columns=["domain_id", "name"],
    )
    nodes_dom.to_csv(os.path.join(FINAL_NEO4J_DIR, "nodes_domains.csv"), index=False, encoding="utf-8-sig")

    nodes_ds = pd.DataFrame(
        [{"dataset_id": make_slug("DS", d), "name": d} for d in sorted(dataset_set)],
        columns=["dataset_id", "name"],
    )
    nodes_ds.to_csv(os.path.join(FINAL_NEO4J_DIR, "nodes_datasets.csv"), index=False, encoding="utf-8-sig")

    nodes_bm = pd.DataFrame(
        [{"benchmark_id": make_slug("BM", k), "name": k, "source_paper_id": v} for k, v in sorted(benchmark_registry.items())],
        columns=["benchmark_id", "name", "source_paper_id"],
    )
    nodes_bm.to_csv(os.path.join(FINAL_NEO4J_DIR, "nodes_benchmarks.csv"), index=False, encoding="utf-8-sig")

    pd.DataFrame(edges_documented_in, columns=["model_id", "paper_id", "relation"]).drop_duplicates().to_csv(
        os.path.join(FINAL_NEO4J_DIR, "edges_documented_in.csv"), index=False, encoding="utf-8-sig"
    )
    orgs_df[["paper_id", "org_id"]].drop_duplicates().assign(relation="DEVELOPED_BY").to_csv(
        os.path.join(FINAL_NEO4J_DIR, "edges_developed_by.csv"), index=False, encoding="utf-8-sig"
    )
    models_df[["model_id", "source_paper_id"]].merge(
        orgs_df[["paper_id", "org_id"]].drop_duplicates(), left_on="source_paper_id", right_on="paper_id", how="inner"
    )[["model_id", "org_id"]].drop_duplicates().assign(relation="DEVELOPED_BY").to_csv(
        os.path.join(FINAL_NEO4J_DIR, "edges_model_developed_by.csv"), index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(edges_adopts_tech, columns=["model_id", "tech_name", "role", "relation"]).drop_duplicates(
        subset=["model_id", "tech_name"]
    ).to_csv(os.path.join(FINAL_NEO4J_DIR, "edges_adopts_tech.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(edges_applied_to, columns=["model_id", "domain_name", "relation"]).drop_duplicates().to_csv(
        os.path.join(FINAL_NEO4J_DIR, "edges_applied_to.csv"), index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(edges_trained_on, columns=["model_id", "dataset_name", "stage", "relation"]).drop_duplicates(
        subset=["model_id", "dataset_name", "stage"]
    ).to_csv(os.path.join(FINAL_NEO4J_DIR, "edges_trained_on.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame(
        edges_evaluated_on, columns=["model_id", "benchmark_name", "metric", "score", "setting", "relation"]
    ).drop_duplicates(subset=["model_id", "benchmark_name", "metric", "score"]).to_csv(
        os.path.join(FINAL_NEO4J_DIR, "edges_evaluated_on.csv"), index=False, encoding="utf-8-sig"
    )
    rels_df.to_csv(os.path.join(FINAL_NEO4J_DIR, "edges_model_relations.csv"), index=False, encoding="utf-8-sig")
    cites_df.drop_duplicates(subset=["source", "target"]).to_csv(
        os.path.join(FINAL_NEO4J_DIR, "edges_cites.csv"), index=False, encoding="utf-8-sig"
    )

    in_corpus_rels = int(rels_df["target_in_corpus"].sum()) if len(rels_df) else 0
    print("\n" + "=" * 72)
    print(f"[最终 Neo4j KG 融合导出完成] 目录: {FINAL_NEO4J_DIR}")
    print(f"  节点 -> Publications: {len(nodes_pubs)} (全文精抽={sum(1 for p in nodes_pubs if p['extraction_depth']=='fulltext_top45')})")
    print(f"          Models/Methods: {len(models_df)} | ExternalBaselines: {len(ext_df)} | Orgs: {len(nodes_orgs)}")
    print(f"          Architectures: {len(nodes_arch)} | Domains: {len(nodes_dom)} | Datasets: {len(nodes_ds)} | Benchmarks: {len(nodes_bm)}")
    print(f"  关系 -> MODEL_RELS: {len(rels_df)} (库内对齐={in_corpus_rels}, 外部基线={len(rels_df)-in_corpus_rels})")
    print(f"          ADOPTS_TECH: {len(pd.read_csv(os.path.join(FINAL_NEO4J_DIR, 'edges_adopts_tech.csv')))} | "
          f"TRAINED_ON: {len(pd.read_csv(os.path.join(FINAL_NEO4J_DIR, 'edges_trained_on.csv')))} | "
          f"EVALUATED_ON: {len(pd.read_csv(os.path.join(FINAL_NEO4J_DIR, 'edges_evaluated_on.csv')))}")
    print(f"          APPLIED_TO: {len(pd.read_csv(os.path.join(FINAL_NEO4J_DIR, 'edges_applied_to.csv')))} | "
          f"DEVELOPED_BY(Model): {len(pd.read_csv(os.path.join(FINAL_NEO4J_DIR, 'edges_model_developed_by.csv')))} | CITES: {len(cites_df)}")
    print("=" * 72)


def calc_cost_usd(input_tokens: int, output_tokens: int, thought_tokens: int, cached_tokens: int) -> float:
    non_cached_input = max(input_tokens - cached_tokens, 0)
    billed_output = output_tokens + thought_tokens
    return (
        (non_cached_input / 1_000_000) * PRICE_INPUT_PER_M
        + (cached_tokens / 1_000_000) * PRICE_CACHED_PER_M
        + (billed_output / 1_000_000) * PRICE_OUTPUT_PER_M
    )


def main():
    load_dotenv(os.path.join(ROOT, ".env"))

    parser = argparse.ArgumentParser(description="Top 45 核心世界模型全文精抽 + Stage1/2 融合导出 Neo4j CSV")
    parser.add_argument("--api-key", type=str, default=None, help="AI Studio API Key（默认读取 .env 中 GEMINI_API_KEY）")
    parser.add_argument("--model", type=str, default="gemini-3.5-flash-lite", help="模型名称")
    parser.add_argument(
        "--thinking-level",
        type=str,
        default="low",
        choices=["minimal", "low", "medium", "high"],
        help="全文精抽推荐 low（兼顾实验表格推理精度与性价比）",
    )
    parser.add_argument("--workers", type=int, default=4, help="并发线程数")
    parser.add_argument("--limit", type=int, default=0, help="仅抽取前 N 篇未完成论文")
    parser.add_argument("--force", action="store_true", help="忽略已有缓存，强制重抽")
    parser.add_argument("--dry-run", action="store_true", help="离线自检与费用预估")
    parser.add_argument("--export-only", action="store_true", help="仅融合 Stage1 + Stage2 现有结果并导出 neo4j_final/")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    papers_df = pd.read_csv(PAPERS_CSV, dtype={"id": str})
    core_df = pd.read_csv(CORE_CSV, dtype={"id": str})
    # 从 kg_papers 补齐 has_code 等字段
    extra_cols = papers_df[["id", "has_code", "keywords", "venue"]].drop_duplicates("id")
    core_df = core_df.merge(extra_cols, on="id", how="left")

    stage1_done = load_completed_jsonl(STAGE1_JSONL)
    stage2_done = {} if args.force else load_completed_jsonl(RAW_JSONL)

    if args.export_only:
        print(f"加载 Stage 1: {len(stage1_done)} 篇 | Stage 2: {len(stage2_done)} 篇")
        merge_and_export_final_neo4j(papers_df, stage1_done, stage2_done)
        return

    pending_df = core_df[~core_df["id"].isin(stage2_done.keys())].copy()
    if args.limit > 0:
        pending_df = pending_df.head(args.limit)

    if args.dry_run:
        sys_chars = len(SYSTEM_INSTRUCTION)
        schema_chars = len(json.dumps(RESPONSE_JSON_SCHEMA))
        prompt_lens = [len(build_fulltext_prompt(r)) for _, r in pending_df.iterrows()]
        est_in_tokens = int((sum(prompt_lens) + len(pending_df) * (sys_chars + schema_chars * 0.4)) / 4)
        est_out_tokens = len(pending_df) * 1400
        est_usd = calc_cost_usd(est_in_tokens, est_out_tokens, 0, 0)
        print("=" * 72)
        print("[Top 45 全文精抽 DRY-RUN 自检通过]")
        print(f"  模型配置        : {args.model} (thinking_level={args.thinking_level})")
        print(f"  待抽取核心论文数: {len(pending_df)} 篇（已完成跳过: {len(stage2_done)} 篇）")
        print(f"  单篇最大字符数  : {max(prompt_lens) if prompt_lens else 0:,} chars")
        print(f"  预估输入 Tokens : ~{est_in_tokens:,} | 预估输出 Tokens: ~{est_out_tokens:,}")
        print(f"  预估总费用      : ~${est_usd:.3f} USD (约 ¥{est_usd * USD_TO_CNY:.2f} RMB)")
        print("=" * 72)
        return

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key or api_key == "your_aistudio_api_key_here":
        raise SystemExit("未检测到有效的 GEMINI_API_KEY，请检查 .env 配置！")

    if len(pending_df) == 0:
        print("Top 45 全文精抽已全部完成！直接执行融合导出...")
        merge_and_export_final_neo4j(papers_df, stage1_done, stage2_done)
        return

    client = genai.Client(api_key=api_key)
    print(f"开始全文精抽 {len(pending_df)} 篇核心文献（模型={args.model}, thinking={args.thinking_level}, 并发={args.workers}）...")

    write_lock = threading.Lock()
    stats = {"ok": 0, "error": 0, "input_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "cached_tokens": 0}
    errors = []

    rows_to_run = [row for _, row in pending_df.iterrows()]
    with open(RAW_JSONL, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_map = {
                executor.submit(extract_single_fulltext, client, row, args.model, args.thinking_level): str(row["id"])
                for row in rows_to_run
            }
            pbar = tqdm(concurrent.futures.as_completed(future_map), total=len(rows_to_run), desc="Top45 FullText")
            for fut in pbar:
                res = fut.result()
                with write_lock:
                    if res["status"] == "ok":
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fout.flush()
                        stage2_done[res["id"]] = res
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
        "total_completed_in_jsonl": len(stage2_done),
        "errors": errors,
    }
    with open(STATS_JSON, "w", encoding="utf-8") as sf:
        json.dump(run_summary, sf, ensure_ascii=False, indent=2)

    print("\n" + "-" * 72)
    print(f"本轮精抽完成: 成功 {stats['ok']} 篇 | 失败 {stats['error']} 篇 | 累计完成 {len(stage2_done)}/45 篇")
    print(
        f"Token 消耗: Input={stats['input_tokens']:,} (Cached={stats['cached_tokens']:,}) | "
        f"Output={stats['output_tokens']:,} | Thought={stats['thought_tokens']:,}"
    )
    print(f"实测估算费用: ${final_cost_usd:.4f} USD (约 ¥{final_cost_usd * USD_TO_CNY:.2f} RMB)")
    if errors:
        print(f"失败条目: {errors}")
    print("-" * 72)

    merge_and_export_final_neo4j(papers_df, stage1_done, stage2_done)


if __name__ == "__main__":
    main()
