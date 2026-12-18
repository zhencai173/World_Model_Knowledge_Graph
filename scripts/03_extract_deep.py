"""
步骤 3：Stage 2 Top 45 里程碑全文精抽 -> data/extracted/stage2_deep.jsonl
从全文章节（重点读取引言、相关工作、方法、实验）抽取：核心痛点、核心设计思想、范式转变与定量指标。
"""

import argparse
import json
import os
import sys

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.gemini_runner import run_extraction_job
from src.schema import MilestoneDeepExtraction

TOP45_CSV = os.path.join(ROOT_DIR, "data", "raw", "top45_candidates.csv")
SECTIONS_DIR = os.path.join(ROOT_DIR, "data", "raw", "fulltext_top45", "sections")
OUT_JSONL = os.path.join(ROOT_DIR, "data", "extracted", "stage2_deep.jsonl")
STATS_JSON = os.path.join(ROOT_DIR, "data", "extracted", "stage2_stats.json")

SYSTEM_INSTRUCTION = """You are an AI researcher building a high-precision Knowledge Graph of World Models and their intellectual evolution.
Anti-hallucination & role classification rules (CRITICAL):
1. Classify paper_role carefully:
   - 'WorldModel': proposes a world model, interactive/action-conditioned world simulator, latent dynamics/RL world model, or persistent 3D world model (e.g. Dreamer, PlaNet, JEPA, Genie, GAIA, DriveDreamer, Oasis, Marble, Cosmos, HunyuanWorld, Matrix-Game, Aether).
   - 'VideoFoundationModel': general text/image-to-video foundation model WITHOUT explicit action/planning/world-dynamics control (e.g. Stable Video Diffusion, Video Diffusion Models, Imagen Video, Make-A-Video, CogVideo, CogVideoX, Open-Sora, HunyuanVideo, Wan, VideoPoet).
   - 'MethodOrTheory': auxiliary training/acceleration/distillation plugin or theory paper (e.g. Self Forcing) rather than a full world/video model.
   - 'Benchmark' / 'Dataset' / 'Survey': evaluation benchmark, dataset, or survey.
2. Ground EVERY entry in challenges_addressed, core_ideas, idea_shifts, and model_relations with a VERBATIM English quote (evidence_quote) copied from the input text.
3. Only emit idea_shifts when the paper explicitly critiques an older paradigm (from_idea) and introduces/adopts a different design principle (to_idea) to replace it; otherwise return [].
4. Use 'Unknown' for any of the 4 technical axes if not clearly evidenced in the text.
5. target_model in model_relations MUST be a specific named model, never generic phrases like 'prior methods'."""


def build_prompt(row: dict) -> str:
    pid = str(row["id"]).strip()
    sec_path = os.path.join(SECTIONS_DIR, f"{pid}.json")
    with open(sec_path, "r", encoding="utf-8") as f:
        sec = json.load(f)

    roles = sec.get("sections_by_role", {})
    parts = []
    for key in ("abstract", "intro", "related_work", "method", "experiments", "conclusion", "other"):
        text = str(roles.get(key, "")).strip()
        if text:
            parts.append(f"## [{key.upper()}]\n{text}")

    full_body = "\n\n".join(parts)[:180_000]
    return (
        f"Paper ID: {pid} | DocType: {row.get('doc_type', '')}\n"
        f"Title: {row.get('title', '')}\n"
        f"Published: {row.get('published', '')} | Category: {row.get('category', '')}\n\n"
        f"{full_body}"
    )


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Top 45 里程碑全文精抽（含思想脉络）")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--thinking-level", default="low", choices=["minimal", "low", "medium", "high"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ids", nargs="+", default=None, help="仅重抽指定 paper_id（会刷新已有缓存）")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()

    df = pd.read_csv(TOP45_CSV, dtype={"id": str}).fillna("")
    refresh_ids = set(args.ids) if args.ids else None
    if refresh_ids:
        df = df[df["id"].isin(refresh_ids)]
    if args.limit > 0:
        df = df.head(args.limit)

    run_extraction_job(
        root_dir=ROOT_DIR,
        records=df.to_dict("records"),
        prompt_builder=build_prompt,
        system_instruction=SYSTEM_INSTRUCTION,
        schema_cls=MilestoneDeepExtraction,
        out_jsonl=OUT_JSONL,
        stats_json=STATS_JSON,
        model=args.model,
        thinking_level=args.thinking_level,
        workers=args.workers,
        max_output_tokens=4096,
        force=args.force,
        refresh_ids=refresh_ids,
        dry_run=args.dry_run,
        api_key=args.api_key,
        est_output_per_item=850,
    )


if __name__ == "__main__":
    main()
