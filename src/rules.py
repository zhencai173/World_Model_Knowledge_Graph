"""规则加载、实体归一化与防幻觉原文证据校验工具"""

import json
import os
import re
from functools import lru_cache

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES_PATH = os.path.join(ROOT_DIR, "configs", "rules.json")


@lru_cache(maxsize=1)
def load_rules() -> dict:
    with open(RULES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def make_slug(prefix: str, text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")
    return f"{prefix}_{slug}" if slug else f"{prefix}_unknown"


def canonicalize_entity_name(paper_id: str, raw_name: str) -> str:
    rules = load_rules()
    overrides = rules["homonym_entity_overrides"]
    return overrides.get(paper_id, str(raw_name or "").strip())


def canonicalize_tech(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name or "").strip())
    if not cleaned:
        return ""
    return load_rules()["tech_canonical_map"].get(cleaned.lower(), cleaned)


def canonicalize_dataset_or_benchmark(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name or "").strip())
    if not cleaned:
        return ""
    return load_rules()["dataset_benchmark_canonical"].get(cleaned.lower(), cleaned)


def canonicalize_target_model(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name or "").strip())
    if not cleaned:
        return ""
    return load_rules()["model_alias_canonical"].get(cleaned.lower(), cleaned)


def is_generic_target_model(name: str) -> bool:
    rules = load_rules()
    t = re.sub(r"\s+", " ", str(name or "").strip()).lower()
    if not t or len(t) <= 1 or len(t) > 65:
        return True
    if t in set(rules["generic_target_exact"]):
        return True
    return any(sub in t for sub in rules["generic_target_substrings"])


def fallback_domain_from_category(category: str) -> str:
    c = str(category or "").lower()
    if any(k in c for k in ["driving", "occupancy", "lidar", "drivedreamer"]):
        return "Autonomous Driving"
    if any(k in c for k in ["robot", "embodied", "action-conditioned"]):
        return "Embodied AI & Robotics"
    if any(k in c for k in ["game", "interactive", "3d", "4d", "gaussian", "scene"]):
        return "Interactive Gaming & 3D/4D Worlds"
    if any(k in c for k in ["dreamer", "rl", "planning & model-based"]):
        return "Reinforcement Learning & Control"
    if any(k in c for k in ["weather", "climate", "physics", "scientific", "medical"]):
        return "Weather & Scientific Simulation"
    if any(k in c for k in ["llm", "language", "agent"]):
        return "LLM Agent & Reasoning"
    return "General World Simulation"


def _normalize_for_match(text: str) -> str:
    """只保留字母数字和空格并小写化，容忍标点/换行/LaTeX微差。"""
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def verify_evidence_in_source(quote: str, source_text: str) -> bool:
    """
    代码级防幻觉校验：检查模型输出的 evidence_quote 是否真实出自输入原文。
    规则：
    1. 精确归一化子串命中 -> True
    2. 去掉首尾省略号或截断后，至少 60% 连续词窗口或 >= 75% 词袋命中（且词数>=4）-> True
    """
    q_norm = _normalize_for_match(quote)
    s_norm = _normalize_for_match(source_text)
    if len(q_norm) < 12 or not s_norm:
        return False
    if q_norm in s_norm:
        return True

    q_words = q_norm.split()
    if len(q_words) < 4:
        return False

    # 检查是否有连续 4 词锚点命中原文 + 整体词命中率 >= 0.70
    anchors_hit = any(" ".join(q_words[i : i + 4]) in s_norm for i in range(len(q_words) - 3))
    s_word_set = set(s_norm.split())
    overlap = sum(1 for w in q_words if w in s_word_set) / len(q_words)
    return anchors_hit and overlap >= 0.70
