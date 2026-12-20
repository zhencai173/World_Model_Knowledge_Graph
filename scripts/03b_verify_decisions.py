"""
步骤 3b：使用 Google Gemini Decision 2 对全量抽取边进行语义级防幻觉检测
原理：
- 以每篇论文原文作为共享 input，一次前向请求并行打分该论文的所有抽取边（noul 是/否校准概率，0 输出 token）。
- 覆盖全部 8 类抽取边：APPLIED_TO / ADOPTS_TECH / TRAINED_ON / EVALUATED_ON /
  model_relations / ADDRESSES / EMBODIES_IDEA / EVOLVES_TO。
- 输出：
  - data/extracted/decision_audit.jsonl（全量核验明细，支持断点续跑）
  - data/extracted/decision_flagged.csv（所有低于阈值的疑似幻觉边汇总，便于人工复核）
"""

import argparse
import concurrent.futures
import json
import os
import sys
import threading
import time
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from google import genai
from tqdm import tqdm

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.gemini_runner import load_completed_jsonl
from src.rules import canonicalize_tech, load_rules

RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")
SECTIONS_DIR = os.path.join(RAW_DIR, "fulltext_top45", "sections")
STAGE1_JSONL = os.path.join(ROOT_DIR, "data", "extracted", "stage1_light.jsonl")
STAGE2_JSONL = os.path.join(ROOT_DIR, "data", "extracted", "stage2_deep.jsonl")
AUDIT_JSONL = os.path.join(ROOT_DIR, "data", "extracted", "decision_audit.jsonl")
FLAGGED_CSV = os.path.join(ROOT_DIR, "data", "extracted", "decision_flagged.csv")
STATS_JSON = os.path.join(ROOT_DIR, "data", "extracted", "decision_stats.json")

# Gemini Decision 2 输入单价: $0.10 / 1M input tokens, $0 output tokens
PRICE_INPUT_PER_M = 0.10
USD_TO_CNY = 7.25
MAX_SOURCE_CHARS = 450_000


def _load_source_text(pid: str, pinfo: dict, is_fulltext: bool) -> str:
    if is_fulltext:
        sec_path = os.path.join(SECTIONS_DIR, f"{pid}.json")
        if os.path.exists(sec_path):
            with open(sec_path, "r", encoding="utf-8") as f:
                roles = json.load(f).get("sections_by_role", {})
            text = "\n\n".join(f"[{k.upper()}]\n{v}" for k, v in roles.items() if str(v).strip())
            return f"Title: {pinfo.get('title', '')}\n\n{text}"[:MAX_SOURCE_CHARS]
    return f"Title: {pinfo.get('title', '')}\nKeywords: {pinfo.get('keywords', '')}\nAbstract:\n{pinfo.get('summary', '')}"


def _build_questions(pid: str, pinfo: dict, data: dict, is_fulltext: bool, rules: dict) -> tuple[dict, dict]:
    """为单篇论文的所有抽取边构建并行 noul 核验问题。"""
    entity = rules["homonym_entity_overrides"].get(pid, str(data.get("entity_name") or "").strip())
    role = data.get("paper_role", "")
    if role not in ("WorldModel", "VideoFoundationModel", "MethodOrTheory") or not entity:
        return {}, {}

    questions = {}
    meta = {}
    idea_descs = rules.get("core_idea_descriptions", {})
    chal_descs = rules.get("challenge_descriptions", {})

    def add_q(qid: str, edge_type: str, idx: int, label: str, instructions: str, true_desc: str, false_desc: str):
        questions[qid] = {
            "type": "noul",
            "instructions": instructions,
            "criteria": {"true_description": true_desc, "false_description": false_desc},
        }
        meta[qid] = {"edge_type": edge_type, "index": idx, "label": label}

    # 1. APPLIED_TO (domains)
    for idx, dom in enumerate(data.get("application_domains") or []):
        add_q(
            f"domain__{idx}", "domain", idx, dom,
            f"For the proposed model/method '{entity}', does the text explicitly target or apply it to the domain '{dom}'?",
            "The paper explicitly develops, applies, or evaluates this model in this domain.",
            "This domain is unmentioned or only appears as unrelated background.",
        )

    # 2. ADOPTS_TECH (architecture_components)
    for idx, tech in enumerate(data.get("architecture_components") or []):
        raw_t = tech.get("name", "")
        canon_t = canonicalize_tech(raw_t)
        if not canon_t:
            continue
        add_q(
            f"tech__{idx}", "tech", idx, f"{raw_t} -> {canon_t}",
            f"Does '{entity}' itself adopt or use '{raw_t}' (normalized: '{canon_t}') in its own architecture or training?",
            "The paper's own model/method uses this component or technique.",
            "Only used by baselines/prior work, or not actually adopted by this model.",
        )

    # 3. TRAINED_ON (datasets)
    if is_fulltext:
        for idx, ds in enumerate(data.get("datasets_used") or []):
            dname = ds.get("dataset_name", "")
            stage = ds.get("stage", "unspecified")
            if dname:
                add_q(
                    f"dataset__{idx}", "dataset", idx, f"{dname} ({stage})",
                    f"Does the text explicitly state that '{entity}' is trained, finetuned, or evaluated on dataset '{dname}' (stage: '{stage}')?",
                    "The paper explicitly reports using this dataset for its own model.",
                    "Dataset is unmentioned, used only by baselines, or stage clearly contradicts text.",
                )
    else:
        for idx, dname in enumerate(data.get("datasets_mentioned") or []):
            if dname:
                add_q(
                    f"dataset__{idx}", "dataset", idx, dname,
                    f"Does the text explicitly mention using dataset '{dname}' for '{entity}'?",
                    "The abstract explicitly states this dataset is used to train or test this model.",
                    "Unmentioned or only mentioned for unrelated context.",
                )

    # 4. EVALUATED_ON (benchmarks / evaluations)
    if is_fulltext:
        for idx, ev in enumerate(data.get("evaluations") or []):
            bname = ev.get("benchmark", "")
            if not bname:
                continue
            detail = f"metric={ev.get('metric')}, score={ev.get('score')}, setting={ev.get('setting')}"
            add_q(
                f"eval__{idx}", "eval", idx, f"{bname} ({detail})",
                f"Does the text explicitly report evaluating '{entity}' on benchmark '{bname}' ({detail})?",
                "The benchmark and any reported metric/score match the paper text.",
                "Benchmark is not evaluated by this model or the reported metric/score contradicts the text.",
            )
    else:
        for idx, bname in enumerate(data.get("benchmarks_mentioned") or []):
            if bname:
                add_q(
                    f"eval__{idx}", "eval", idx, bname,
                    f"Does the text explicitly state that '{entity}' is evaluated on benchmark '{bname}'?",
                    "The abstract explicitly reports evaluating this model on this benchmark.",
                    "Not evaluated by this model or unmentioned.",
                )

    # 5. ModelRelation
    for idx, rel in enumerate(data.get("model_relations") or []):
        rtype = rel.get("relation_type", "")
        tgt = rel.get("target_model", "")
        ctx = rel.get("benchmark_or_context") or ""
        quote = rel.get("evidence_quote", "")
        add_q(
            f"relation__{idx}", "relation", idx, f"{rtype} -> {tgt}",
            f"Does the text explicitly support the relation '{entity}' {rtype} '{tgt}' (context: '{ctx}') with quoted evidence: \"{quote}\"?",
            "The text clearly states this exact relation and direction between the proposed model and the named target.",
            "Unsupported, reversed direction, wrong relation type, or fabricated quote.",
        )

    # 6. Challenge (ADDRESSES)
    for idx, ch in enumerate(data.get("challenges_addressed") or []):
        cname = ch.get("challenge", "")
        desc = chal_descs.get(cname, "")
        detail = ch.get("detail_zh", "")
        quote = ch.get("evidence_quote", "")
        add_q(
            f"challenge__{idx}", "challenge", idx, cname,
            f"Does '{entity}' genuinely address the challenge '{cname}' ({desc}; note: {detail}), supported by quote: \"{quote}\"?",
            "The paper genuinely identifies and addresses this specific challenge.",
            "Forced/unrelated challenge label or unsupported by the text.",
        )

    # 7. CoreIdea (EMBODIES_IDEA)
    for idx, ci in enumerate(data.get("core_ideas") or []):
        iname = ci.get("idea", "")
        desc = idea_descs.get(iname, "")
        how = ci.get("how_applied_zh", "")
        quote = ci.get("evidence_quote", "")
        add_q(
            f"idea__{idx}", "idea", idx, iname,
            f"Does '{entity}' genuinely embody the modeling idea '{iname}' (definition: {desc}; note: {how}), supported by quote: \"{quote}\"?",
            "The model's actual design clearly matches this core idea definition (e.g., RSSM is NOT Autoregressive + Diffusion Hybrid).",
            "Misclassified or forced idea tag that does not match what the paper actually implements.",
        )

    # 8. IdeaShift (EVOLVES_TO)
    for idx, sh in enumerate(data.get("idea_shifts") or []):
        f_idea, t_idea = sh.get("from_idea", ""), sh.get("to_idea", "")
        f_desc, t_desc = idea_descs.get(f_idea, ""), idea_descs.get(t_idea, "")
        reason = sh.get("shift_reason_zh", "")
        quote = sh.get("evidence_quote", "")
        add_q(
            f"shift__{idx}", "shift", idx, f"{f_idea} -> {t_idea}",
            (
                f"Does the paper explicitly critique or replace '{f_idea}' ({f_desc}) with '{t_idea}' ({t_desc}) "
                f"(reason: {reason}), supported by quote: \"{quote}\"?"
            ),
            "The text genuinely contrasts these two paradigms and shifts from the old idea to the new one.",
            "The cited passage contrasts something else (e.g. training cost) or does not match from_idea -> to_idea.",
        )

    return questions, meta


def _verify_one(
    client: genai.Client,
    item: dict,
    model: str,
    max_retries: int = 4,
) -> dict:
    pid = item["id"]
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.decisions.create(
                model=model,
                input=item["source_text"],
                questions=item["questions"],
            )
            checks = []
            for qid, qmeta in item["meta"].items():
                ans = (resp.answers or {}).get(qid)
                noul_val = float(getattr(ans, "noul", 0.0) or 0.0)
                conf_val = float(getattr(ans, "confidence", 0.0) or 0.0)
                checks.append({
                    "qid": qid,
                    **qmeta,
                    "noul": round(noul_val, 4),
                    "confidence": round(conf_val, 4),
                })
            in_tok = int(getattr(getattr(resp, "usage", None), "total_input_tokens", 0) or 0)
            return {
                "id": pid,
                "status": "ok",
                "entity_name": item["entity_name"],
                "extraction_depth": item["extraction_depth"],
                "model": model,
                "verified_at": datetime.now().isoformat(timespec="seconds"),
                "input_tokens": in_tok,
                "checks": checks,
            }
        except Exception as exc:
            last_err = str(exc)
            if attempt < max_retries:
                time.sleep(min(2.0 * (2 ** (attempt - 1)), 20.0))

    return {
        "id": pid,
        "status": "error",
        "entity_name": item["entity_name"],
        "extraction_depth": item["extraction_depth"],
        "model": model,
        "verified_at": datetime.now().isoformat(timespec="seconds"),
        "error": last_err,
        "input_tokens": 0,
        "checks": [],
    }


def _export_flagged_csv(completed: dict, threshold: float) -> int:
    flagged = []
    for pid, rec in completed.items():
        for chk in rec.get("checks", []):
            if chk["noul"] < threshold:
                flagged.append({
                    "paper_id": pid,
                    "entity_name": rec.get("entity_name", ""),
                    "extraction_depth": rec.get("extraction_depth", ""),
                    "edge_type": chk["edge_type"],
                    "index": chk["index"],
                    "label": chk["label"],
                    "noul_score": chk["noul"],
                    "confidence": chk["confidence"],
                })
    df = pd.DataFrame(
        flagged,
        columns=["paper_id", "entity_name", "extraction_depth", "edge_type", "index", "label", "noul_score", "confidence"],
    )
    if len(df):
        df = df.sort_values(["noul_score", "edge_type"])
    df.to_csv(FLAGGED_CSV, index=False, encoding="utf-8-sig")
    return len(df)


def main():
    load_dotenv(os.path.join(ROOT_DIR, ".env"))

    parser = argparse.ArgumentParser(description="使用 Gemini Decision 2 对全量抽取边做语义防幻觉核验")
    parser.add_argument("--model", default="gemini-decision-2")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threshold", type=float, default=0.70, help="低于此 P(yes) 阈值的边记入 flagged 报告")
    parser.add_argument("--ids", nargs="+", default=None, help="仅检测指定 paper_id（可用于小样本试跑）")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--api-key", default=None)
    args = parser.parse_args()

    rules = load_rules()
    papers_df = pd.read_csv(os.path.join(RAW_DIR, "papers.csv"), dtype={"id": str}).fillna("")
    stage1 = load_completed_jsonl(STAGE1_JSONL)
    stage2 = load_completed_jsonl(STAGE2_JSONL)
    completed = {} if args.force else load_completed_jsonl(AUDIT_JSONL)

    target_ids = set(args.ids) if args.ids else None
    if target_ids:
        for tid in target_ids:
            completed.pop(tid, None)

    items = []
    for _, pinfo in papers_df.iterrows():
        pid = str(pinfo["id"])
        if target_ids and pid not in target_ids:
            continue
        if pid in completed:
            continue
        rec2, rec1 = stage2.get(pid), stage1.get(pid)
        is_fulltext = bool(rec2)
        rec = rec2 if is_fulltext else rec1
        if not rec:
            continue
        data = rec["data"]
        questions, meta = _build_questions(pid, pinfo, data, is_fulltext, rules)
        if not questions:
            continue
        entity_name = rules["homonym_entity_overrides"].get(pid, str(data.get("entity_name") or "").strip())
        items.append({
            "id": pid,
            "entity_name": entity_name,
            "extraction_depth": "fulltext_top45" if is_fulltext else "light_stage1",
            "source_text": _load_source_text(pid, pinfo, is_fulltext),
            "questions": questions,
            "meta": meta,
        })

    if args.limit > 0:
        items = items[: args.limit]

    total_qs = sum(len(x["questions"]) for x in items)
    if args.dry_run:
        est_in = int(sum(len(x["source_text"]) + len(json.dumps(x["questions"])) for x in items) / 4)
        est_usd = (est_in / 1_000_000) * PRICE_INPUT_PER_M
        print("=" * 64)
        print(f"[DRY-RUN 离线自检通过] Model={args.model}")
        print(f"  待核验论文数 : {len(items)} 篇（已完成跳过: {len(completed)} 篇）")
        print(f"  待核验总边数 : {total_qs} 条（每篇 1 次并行决策请求，0 输出 token）")
        print(f"  预估输入Token: ~{est_in:,}")
        print(f"  预估总费用   : ~${est_usd:.4f} USD (约 ¥{est_usd * USD_TO_CNY:.2f})")
        print("=" * 64)
        return

    if not items:
        flagged_cnt = _export_flagged_csv(completed, args.threshold)
        print(f"所有论文均已核验完成（共 {len(completed)} 篇），flagged={flagged_cnt} 条。")
        return

    api_key = args.api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key or api_key == "your_aistudio_api_key_here":
        raise SystemExit("未检测到有效 GEMINI_API_KEY，请在 .env 中配置或通过 --api-key 传入。")

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    print(f"开始用 {args.model} 核验 {len(items)} 篇论文（共 {total_qs} 条边，并发={args.workers}）...")

    lock = threading.Lock()
    stats = {"ok": 0, "error": 0, "input_tokens": 0, "edges_checked": 0}
    errors = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_verify_one, client, it, args.model): it["id"] for it in items}
        pbar = tqdm(concurrent.futures.as_completed(futs), total=len(items), desc="Verifying")
        for fut in pbar:
            res = fut.result()
            with lock:
                if res["status"] == "ok":
                    completed[res["id"]] = res
                    stats["ok"] += 1
                    stats["input_tokens"] += res.get("input_tokens", 0)
                    stats["edges_checked"] += len(res.get("checks", []))
                else:
                    stats["error"] += 1
                    errors.append({"id": res["id"], "error": res.get("error", "")})
                cost = (stats["input_tokens"] / 1_000_000) * PRICE_INPUT_PER_M
                pbar.set_postfix(ok=stats["ok"], err=stats["error"], usd=f"${cost:.4f}")

    # 重写去重审计文件
    os.makedirs(os.path.dirname(AUDIT_JSONL), exist_ok=True)
    with open(AUDIT_JSONL, "w", encoding="utf-8") as f:
        for rec in completed.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    flagged_cnt = _export_flagged_csv(completed, args.threshold)
    cost_usd = (stats["input_tokens"] / 1_000_000) * PRICE_INPUT_PER_M
    summary = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "threshold": args.threshold,
        "stats": stats,
        "est_cost_usd": round(cost_usd, 4),
        "est_cost_cny": round(cost_usd * USD_TO_CNY, 2),
        "total_verified_papers": len(completed),
        "flagged_edges": flagged_cnt,
        "errors": errors,
    }
    with open(STATS_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"核验完成！成功={stats['ok']}, 失败={stats['error']}, 本次检测边={stats['edges_checked']} 条, 疑似幻觉={flagged_cnt} 条, 费用≈¥{summary['est_cost_cny']:.2f}")
    print(f"疑似幻觉明细已导出至: {FLAGGED_CSV}")
    print("下一步可运行: python scripts/04_build_neo4j.py")


if __name__ == "__main__":
    main()
