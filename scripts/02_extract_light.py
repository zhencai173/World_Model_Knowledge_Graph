"""
步骤 2：Stage 1 全量摘要轻抽 -> data/extracted/stage1_light.jsonl
原则：只抽原文明确写出的客观事实，不强求深层思想，不明确必须选 Unknown 或留空。
"""

import argparse
import os
import sys

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.gemini_runner import load_completed_jsonl, run_extraction_job
from src.schema import PaperLightExtraction

PAPERS_CSV = os.path.join(ROOT_DIR, "data", "raw", "papers.csv")
OUT_JSONL = os.path.join(ROOT_DIR, "data", "extracted", "stage1_light.jsonl")
STATS_JSON = os.path.join(ROOT_DIR, "data", "extracted", "stage1_stats.json")

LANDMARK_IDS = [
    "1803.10122", "2301.04104", "2311.15127", "2402.15391", "2503.20523",
    "2506.09985", "2504.00983", "TR-SORA-2024", "2308.01898", "2310.06114",
]

SYSTEM_INSTRUCTION = """You are an AI researcher extracting a factual Knowledge Graph from paper metadata and abstracts.
Anti-hallucination & role classification rules (CRITICAL):
1. Classify paper_role accurately:
   - 'WorldModel': proposes a world model, interactive world simulator, or latent dynamics/RL world model (e.g. Dreamer, TD-MPC, PlaNet, TransDreamer, DART, STORM, MuZero, EfficientZero, JEPA, Genie, GAIA, DriveDreamer, Oasis, Marble, Cosmos, HunyuanWorld).
   - 'VideoFoundationModel': general text/image-to-video generator WITHOUT explicit action/planning/world-dynamics control (e.g. SVD, CogVideoX, Wan, HunyuanVideo, Make-A-Video, VideoPoet, LTX-Video, Phenaki).
   - 'Benchmark' / 'Dataset' / 'Survey': benchmark suite, dataset paper, or survey/review.
   - 'MethodOrTheory': ONLY auxiliary plugins/acceleration/distillation/loss/theory papers that do NOT introduce a full world model or video foundation model.
2. NEVER guess from memory. Rely ONLY on the provided title, keywords, and abstract.
3. For representation_space, dynamics_mechanism, interaction_mode, and data_supervision: choose 'Unknown' whenever the abstract does not clearly state it.
4. Only emit model_relations or challenges_addressed if EXPLICITLY stated in the abstract, and copy a verbatim English quote into evidence_quote. Otherwise return [].
5. For entity_name, return '' if this is a survey or introduces no named system."""


def build_prompt(row: dict) -> str:
    return (
        f"Paper ID: {row['id']}\n"
        f"Title: {row['title']}\n"
        f"Published: {row['published']} | Category: {row['category']} | has_code: {row['has_code']}\n"
        f"Keywords: {row.get('keywords', '')}\n"
        f"Abstract:\n{row.get('summary', '')}"
    )


def main():
    parser = argparse.ArgumentParser(description="Stage 1: 全量论文摘要轻抽")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--thinking-level", default="minimal", choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample-landmarks", action="store_true", help="仅抽取 10 篇代表样本试跑")
    parser.add_argument("--reextract-roles", nargs="+", default=None, help="仅重抽指定旧 paper_role 的论文（如 MethodOrTheory）")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()

    df = pd.read_csv(PAPERS_CSV, dtype={"id": str}).fillna("")
    if args.sample_landmarks:
        df = df[df["id"].isin(LANDMARK_IDS)]
    refresh_ids = None
    if args.reextract_roles:
        existing = load_completed_jsonl(OUT_JSONL)
        refresh_ids = {pid for pid, rec in existing.items() if rec["data"].get("paper_role") in set(args.reextract_roles)}
        df = df[df["id"].isin(refresh_ids)]
    if args.limit > 0:
        df = df.head(args.limit)

    run_extraction_job(
        root_dir=ROOT_DIR,
        records=df.to_dict("records"),
        prompt_builder=build_prompt,
        system_instruction=SYSTEM_INSTRUCTION,
        schema_cls=PaperLightExtraction,
        out_jsonl=OUT_JSONL,
        stats_json=STATS_JSON,
        model=args.model,
        thinking_level=args.thinking_level,
        workers=args.workers,
        max_output_tokens=2048,
        force=args.force,
        refresh_ids=refresh_ids,
        dry_run=args.dry_run,
        api_key=args.api_key,
        est_output_per_item=320,
    )


if __name__ == "__main__":
    main()
