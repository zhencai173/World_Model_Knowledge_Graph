"""统一的 Gemini API 并发抽取器（支持断点续跑、重试、Token 计费与 Dry-Run）"""

import concurrent.futures
import json
import os
import threading
import time
from datetime import datetime
from typing import Callable, Type

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel
from tqdm import tqdm

# gemini-3.5-flash-lite 付费层参考单价 (USD / 1M tokens)
PRICE_INPUT_PER_M = 0.30
PRICE_OUTPUT_PER_M = 2.50
PRICE_CACHED_PER_M = 0.03
USD_TO_CNY = 7.25


def calc_cost_usd(input_tokens: int, output_tokens: int, thought_tokens: int, cached_tokens: int) -> float:
    non_cached_input = max(input_tokens - cached_tokens, 0)
    billed_output = output_tokens + thought_tokens
    return (
        (non_cached_input / 1_000_000) * PRICE_INPUT_PER_M
        + (cached_tokens / 1_000_000) * PRICE_CACHED_PER_M
        + (billed_output / 1_000_000) * PRICE_OUTPUT_PER_M
    )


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


def _extract_one(
    client: genai.Client,
    item_id: str,
    prompt: str,
    system_instruction: str,
    schema_cls: Type[BaseModel],
    response_schema: dict,
    model: str,
    thinking_level: str,
    max_output_tokens: int,
    max_retries: int = 4,
) -> dict:
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            interaction = client.interactions.create(
                model=model,
                system_instruction=system_instruction,
                input=prompt,
                store=False,
                generation_config={
                    "thinking_level": thinking_level,
                    "max_output_tokens": max_output_tokens,
                },
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": response_schema,
                },
            )
            raw_text = interaction.output_text
            if not raw_text:
                raise ValueError(f"Empty output_text (status={getattr(interaction, 'status', None)})")

            parsed = schema_cls.model_validate_json(raw_text)
            usage = getattr(interaction, "usage", None)
            return {
                "id": item_id,
                "status": "ok",
                "model": model,
                "extracted_at": datetime.now().isoformat(timespec="seconds"),
                "usage": {
                    "input_tokens": int(getattr(usage, "total_input_tokens", 0) or 0),
                    "output_tokens": int(getattr(usage, "total_output_tokens", 0) or 0),
                    "thought_tokens": int(getattr(usage, "total_thought_tokens", 0) or 0),
                    "cached_tokens": int(getattr(usage, "total_cached_tokens", 0) or 0),
                },
                "data": parsed.model_dump(),
            }
        except Exception as exc:
            last_err = str(exc)
            if attempt < max_retries:
                time.sleep(min(2.0 * (2 ** (attempt - 1)), 20.0))

    return {
        "id": item_id,
        "status": "error",
        "model": model,
        "extracted_at": datetime.now().isoformat(timespec="seconds"),
        "error": last_err,
        "usage": {},
        "data": None,
    }


def run_extraction_job(
    *,
    root_dir: str,
    records: list[dict],
    prompt_builder: Callable[[dict], str],
    system_instruction: str,
    schema_cls: Type[BaseModel],
    out_jsonl: str,
    stats_json: str,
    model: str,
    thinking_level: str,
    workers: int,
    max_output_tokens: int,
    force: bool = False,
    refresh_ids: set[str] | None = None,
    dry_run: bool = False,
    api_key: str | None = None,
    est_output_per_item: int = 350,
) -> dict:
    """统一执行 Dry-Run 或并发抽取，自动断点续跑并保存 JSONL + 运行统计。"""
    load_dotenv(os.path.join(root_dir, ".env"))
    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)

    completed = {} if force else load_completed_jsonl(out_jsonl)
    if refresh_ids:
        for rid in refresh_ids:
            completed.pop(rid, None)
    pending = [r for r in records if str(r["id"]) not in completed]
    response_schema = schema_cls.model_json_schema()

    if dry_run:
        total_chars = sum(len(prompt_builder(r)) for r in pending)
        est_in = int((total_chars + len(pending) * (len(system_instruction) + 1200)) / 4)
        est_out = len(pending) * est_output_per_item
        est_usd = calc_cost_usd(est_in, est_out, 0, 0)
        print("=" * 64)
        print(f"[DRY-RUN 离线自检通过] Schema={schema_cls.__name__}")
        print(f"  模型配置     : {model} (thinking_level={thinking_level})")
        print(f"  待抽取数量   : {len(pending)} 篇（已完成跳过: {len(completed)} 篇）")
        print(f"  预估 Tokens  : 输入 ~{est_in:,} | 输出 ~{est_out:,}")
        print(f"  预估费用     : ~${est_usd:.3f} USD (约 ¥{est_usd * USD_TO_CNY:.2f})")
        if pending:
            preview = prompt_builder(pending[0])[:220].replace("\n", " | ")
            print(f"  样本预览     : {preview}...")
        print("=" * 64)
        return completed

    if not pending:
        print(f"全部 {len(records)} 篇均已抽取完成，无需调用 API。")
        return completed

    resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not resolved_key or resolved_key == "your_aistudio_api_key_here":
        raise SystemExit("未检测到有效 GEMINI_API_KEY，请在 .env 中配置或通过 --api-key 传入。")

    client = genai.Client(api_key=resolved_key)
    print(f"开始抽取 {len(pending)} 篇（模型={model}, thinking={thinking_level}, 并发={workers}）...")

    lock = threading.Lock()
    stats = {"ok": 0, "error": 0, "input_tokens": 0, "output_tokens": 0, "thought_tokens": 0, "cached_tokens": 0}
    errors = []

    mode = "w" if force else "a"
    with open(out_jsonl, mode, encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    _extract_one,
                    client,
                    str(r["id"]),
                    prompt_builder(r),
                    system_instruction,
                    schema_cls,
                    response_schema,
                    model,
                    thinking_level,
                    max_output_tokens,
                ): str(r["id"])
                for r in pending
            }
            pbar = tqdm(concurrent.futures.as_completed(futs), total=len(pending), desc="Extracting")
            for fut in pbar:
                res = fut.result()
                with lock:
                    if res["status"] == "ok":
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fout.flush()
                        completed[res["id"]] = res
                        stats["ok"] += 1
                        for k in ("input_tokens", "output_tokens", "thought_tokens", "cached_tokens"):
                            stats[k] += res["usage"].get(k, 0)
                    else:
                        stats["error"] += 1
                        errors.append({"id": res["id"], "error": res.get("error", "")})

                    cost = calc_cost_usd(
                        stats["input_tokens"], stats["output_tokens"], stats["thought_tokens"], stats["cached_tokens"]
                    )
                    pbar.set_postfix(ok=stats["ok"], err=stats["error"], usd=f"${cost:.3f}")

    cost_usd = calc_cost_usd(stats["input_tokens"], stats["output_tokens"], stats["thought_tokens"], stats["cached_tokens"])
    # 压缩去重重写 JSONL，避免同一 ID 残留旧行
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in completed.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "model": model,
        "thinking_level": thinking_level,
        "stats": stats,
        "est_cost_usd": round(cost_usd, 4),
        "est_cost_cny": round(cost_usd * USD_TO_CNY, 2),
        "total_completed": len(completed),
        "errors": errors,
    }
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"完成！成功={stats['ok']}, 失败={stats['error']}, 本次费用≈¥{summary['est_cost_cny']:.2f}")
    return completed
