"""
步骤 4：融合 Stage1 + Stage2 抽取结果，执行双层防幻觉校验（字面证据 + Decision 2 语义打分），并导出 Neo4j CSV 到 data/neo4j/
"""

import argparse
import json
import os
import sys

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src.gemini_runner import load_completed_jsonl
from src.rules import (
    canonicalize_dataset_or_benchmark,
    canonicalize_entity_name,
    canonicalize_target_model,
    canonicalize_tech,
    fallback_domain_from_category,
    is_generic_target_model,
    load_rules,
    make_slug,
    verify_evidence_in_source,
)

RAW_DIR = os.path.join(ROOT_DIR, "data", "raw")
SECTIONS_DIR = os.path.join(RAW_DIR, "fulltext_top45", "sections")
STAGE1_JSONL = os.path.join(ROOT_DIR, "data", "extracted", "stage1_light.jsonl")
STAGE2_JSONL = os.path.join(ROOT_DIR, "data", "extracted", "stage2_deep.jsonl")
AUDIT_JSONL = os.path.join(ROOT_DIR, "data", "extracted", "decision_audit.jsonl")
NEO4J_DIR = os.path.join(ROOT_DIR, "data", "neo4j")


def _load_decision_scores(audit_path: str) -> dict[tuple[str, str, int], float]:
    scores = {}
    if not os.path.exists(audit_path):
        return scores
    for pid, rec in load_completed_jsonl(audit_path).items():
        for chk in rec.get("checks", []):
            scores[(pid, chk["edge_type"], int(chk["index"]))] = float(chk["noul"])
    return scores


def _load_source_text(pid: str, pinfo: dict, is_fulltext: bool) -> str:
    if is_fulltext:
        sec_path = os.path.join(SECTIONS_DIR, f"{pid}.json")
        if os.path.exists(sec_path):
            with open(sec_path, "r", encoding="utf-8") as f:
                roles = json.load(f).get("sections_by_role", {})
            return "\n".join(str(v) for v in roles.values())
    return f"{pinfo.get('title', '')}\n{pinfo.get('summary', '')}"


def _save_csv(rows: list[dict], columns: list[str], filename: str, dedup_subset: list[str] | None = None) -> int:
    df = pd.DataFrame(rows, columns=columns)
    if dedup_subset and len(df):
        df = df.drop_duplicates(subset=dedup_subset)
    elif len(df):
        df = df.drop_duplicates()
    df.to_csv(os.path.join(NEO4J_DIR, filename), index=False, encoding="utf-8-sig")
    return len(df)


def main():
    parser = argparse.ArgumentParser(description="融合抽取结果并导出 Neo4j CSV")
    parser.add_argument("--decision-threshold", type=float, default=0.50, help="Decision 2 语义打分过滤阈值（默认 0.50）")
    parser.add_argument("--no-decision-filter", action="store_true", help="忽略 decision_audit.jsonl，仅做字面校验")
    args = parser.parse_args()

    os.makedirs(NEO4J_DIR, exist_ok=True)
    rules = load_rules()

    papers_df = pd.read_csv(os.path.join(RAW_DIR, "papers.csv"), dtype={"id": str}).fillna("")
    orgs_df = pd.read_csv(os.path.join(RAW_DIR, "paper_orgs.csv"), dtype={"paper_id": str, "org_id": str}).fillna("")
    cites_df = pd.read_csv(os.path.join(RAW_DIR, "cites_edges.csv"), dtype={"source": str, "target": str}).fillna("")

    stage1 = load_completed_jsonl(STAGE1_JSONL)
    stage2 = load_completed_jsonl(STAGE2_JSONL)
    decision_scores = {} if args.no_decision_filter else _load_decision_scores(AUDIT_JSONL)
    print(f"[加载] papers={len(papers_df)}, stage1={len(stage1)}, stage2={len(stage2)}, decision2_checks={len(decision_scores)}")

    nodes_pubs, nodes_models = [], []
    arch_reg, bench_reg = {}, {}
    domain_set, dataset_set = set(), set()
    challenge_set, idea_set = set(), set()

    e_doc, e_tech, e_dom, e_train, e_eval = [], [], [], [], []
    e_challenge, e_idea, e_idea_shift, e_introduces = [], [], [], []
    raw_rels = []

    dropped_unverified = {"relation": 0, "challenge": 0, "idea": 0, "shift": 0}
    dropped_decision2 = {"domain": 0, "tech": 0, "dataset": 0, "eval": 0, "relation": 0, "challenge": 0, "idea": 0, "shift": 0}

    def pass_decision2(pid: str, edge_type: str, idx: int) -> bool:
        score = decision_scores.get((pid, edge_type, idx))
        if score is not None and score < args.decision_threshold:
            dropped_decision2[edge_type] += 1
            return False
        return True

    for _, pinfo in papers_df.iterrows():
        pid = str(pinfo["id"])
        rec2, rec1 = stage2.get(pid), stage1.get(pid)
        is_fulltext = bool(rec2)
        rec = rec2 if is_fulltext else rec1
        data = rec["data"] if rec else None
        depth = "fulltext_top45" if is_fulltext else ("light_stage1" if data else "unextracted")
        pub_year = str(pinfo.get("published", ""))[:4]

        nodes_pubs.append({
            "paper_id": pid,
            "doc_type": pinfo.get("doc_type", "arXiv Paper"),
            "paper_role": data["paper_role"] if data else "Unextracted",
            "extraction_depth": depth,
            "title": pinfo.get("title", ""),
            "published": pinfo.get("published", ""),
            "release_year": pub_year,
            "venue": pinfo.get("venue", ""),
            "category": pinfo.get("category", ""),
            "citation_count": int(pd.to_numeric(pinfo.get("citation_count", 0), errors="coerce") or 0),
            "has_code": bool(pinfo.get("has_code", False)),
            "url": pinfo.get("pdf_url", ""),
            "one_line_summary_zh": data.get("one_line_summary_zh", "") if data else "",
        })

        if not data:
            continue

        source_text = _load_source_text(pid, pinfo, is_fulltext)
        entity_name = canonicalize_entity_name(pid, data.get("entity_name", ""))
        role = data["paper_role"]

        if role == "Benchmark" and entity_name:
            bname = canonicalize_dataset_or_benchmark(entity_name)
            bench_reg[bname] = pid
            e_introduces.append({"paper_id": pid, "target_type": "Benchmark", "target_name": bname, "relation": "INTRODUCES"})
        if role == "Dataset" and entity_name:
            dname = canonicalize_dataset_or_benchmark(entity_name)
            dataset_set.add(dname)
            e_introduces.append({"paper_id": pid, "target_type": "Dataset", "target_name": dname, "relation": "INTRODUCES"})

        if role not in ("WorldModel", "VideoFoundationModel", "MethodOrTheory") or not entity_name:
            continue

        model_id = f"M_{pid}"
        nodes_models.append({
            "model_id": model_id,
            "name": entity_name,
            "aliases": "; ".join(data.get("entity_aliases") or []),
            "paper_role": role,
            "open_status": data.get("open_status", "Unknown"),
            "param_scale": data.get("param_scale") or "",
            "resolution_fps": data.get("resolution_fps") or "",
            "representation_space": data.get("representation_space", "Unknown"),
            "dynamics_mechanism": data.get("dynamics_mechanism", "Unknown"),
            "interaction_mode": data.get("interaction_mode", "Unknown"),
            "data_supervision": data.get("data_supervision", "Unknown"),
            "published": pinfo.get("published", ""),
            "release_year": pub_year,
            "citation_count": int(pd.to_numeric(pinfo.get("citation_count", 0), errors="coerce") or 0),
            "source_paper_id": pid,
            "extraction_depth": depth,
            "key_innovations_zh": " | ".join(data.get("key_innovations_zh") or []),
            "one_line_summary_zh": data.get("one_line_summary_zh", ""),
        })
        e_doc.append({"model_id": model_id, "paper_id": pid, "relation": "DOCUMENTED_IN"})

        raw_domains = data.get("application_domains") or []
        if raw_domains:
            for idx, dom in enumerate(raw_domains):
                if dom == "General World Simulation" or pass_decision2(pid, "domain", idx):
                    domain_set.add(dom)
                    e_dom.append({"model_id": model_id, "domain_name": dom, "relation": "APPLIED_TO"})
        else:
            dom = fallback_domain_from_category(pinfo.get("category", ""))
            domain_set.add(dom)
            e_dom.append({"model_id": model_id, "domain_name": dom, "relation": "APPLIED_TO"})

        for idx, tech in enumerate(data.get("architecture_components") or []):
            tname = canonicalize_tech(tech.get("name", ""))
            if tname and pass_decision2(pid, "tech", idx):
                arch_reg.setdefault(tname, tech.get("category", "Backbone"))
                e_tech.append({"model_id": model_id, "tech_name": tname, "role": tech.get("role", ""), "relation": "ADOPTS_TECH"})

        if is_fulltext:
            for idx, ds in enumerate(data.get("datasets_used") or []):
                dname = canonicalize_dataset_or_benchmark(ds.get("dataset_name", ""))
                if dname and pass_decision2(pid, "dataset", idx):
                    dataset_set.add(dname)
                    e_train.append({"model_id": model_id, "dataset_name": dname, "stage": ds.get("stage", "unspecified"), "relation": "TRAINED_ON"})
            for idx, ev in enumerate(data.get("evaluations") or []):
                bname = canonicalize_dataset_or_benchmark(ev.get("benchmark", ""))
                if bname and pass_decision2(pid, "eval", idx):
                    bench_reg.setdefault(bname, "")
                    e_eval.append({
                        "model_id": model_id, "benchmark_name": bname,
                        "metric": ev.get("metric") or "", "score": ev.get("score") or "",
                        "setting": ev.get("setting") or "", "relation": "EVALUATED_ON",
                    })
        else:
            for idx, ds in enumerate(data.get("datasets_mentioned") or []):
                dname = canonicalize_dataset_or_benchmark(ds)
                if dname and pass_decision2(pid, "dataset", idx):
                    dataset_set.add(dname)
                    e_train.append({"model_id": model_id, "dataset_name": dname, "stage": "unspecified", "relation": "TRAINED_ON"})
            for idx, bm in enumerate(data.get("benchmarks_mentioned") or []):
                bname = canonicalize_dataset_or_benchmark(bm)
                if bname and pass_decision2(pid, "eval", idx):
                    bench_reg.setdefault(bname, "")
                    e_eval.append({"model_id": model_id, "benchmark_name": bname, "metric": "", "score": "", "setting": "", "relation": "EVALUATED_ON"})

        # 原文证据校验 1：跨模型关系
        for idx, rel in enumerate(data.get("model_relations") or []):
            raw_tgt = rel.get("target_model", "")
            quote = rel.get("evidence_quote", "")
            if is_generic_target_model(raw_tgt):
                continue
            if not verify_evidence_in_source(quote, source_text):
                dropped_unverified["relation"] += 1
                continue
            if not pass_decision2(pid, "relation", idx):
                continue
            tname = canonicalize_target_model(raw_tgt)
            if tname and tname.lower() != entity_name.lower():
                raw_rels.append({
                    "source_model_id": model_id, "source_model_name": entity_name,
                    "relation": rel["relation_type"], "target_model_name": tname,
                    "benchmark_or_context": rel.get("benchmark_or_context") or "",
                    "evidence_quote": quote, "source_paper_id": pid, "extraction_depth": depth,
                })

        # 原文证据校验 2：Challenge（痛点）
        for idx, ch in enumerate(data.get("challenges_addressed") or []):
            quote = ch.get("evidence_quote", "")
            if not verify_evidence_in_source(quote, source_text):
                dropped_unverified["challenge"] += 1
                continue
            if not pass_decision2(pid, "challenge", idx):
                continue
            cname = ch["challenge"]
            challenge_set.add(cname)
            e_challenge.append({
                "model_id": model_id, "challenge_id": make_slug("CHAL", cname),
                "challenge_name": cname, "detail_zh": ch.get("detail_zh", ""),
                "evidence_quote": quote, "relation": "ADDRESSES",
            })

        # 原文证据校验 3：CoreIdea & IdeaShift（核心思想与脉络转向）
        for idx, ci in enumerate(data.get("core_ideas") or []):
            quote = ci.get("evidence_quote", "")
            if not verify_evidence_in_source(quote, source_text):
                dropped_unverified["idea"] += 1
                continue
            if not pass_decision2(pid, "idea", idx):
                continue
            iname = ci["idea"]
            idea_set.add(iname)
            e_idea.append({
                "model_id": model_id, "idea_id": make_slug("IDEA", iname),
                "idea_name": iname, "how_applied_zh": ci.get("how_applied_zh", ""),
                "evidence_quote": quote, "relation": "EMBODIES_IDEA",
            })

        for idx, sh in enumerate(data.get("idea_shifts") or []):
            quote = sh.get("evidence_quote", "")
            if not verify_evidence_in_source(quote, source_text):
                dropped_unverified["shift"] += 1
                continue
            if not pass_decision2(pid, "shift", idx):
                continue
            f_idea, t_idea = sh["from_idea"], sh["to_idea"]
            if f_idea == t_idea:
                continue
            idea_set.update([f_idea, t_idea])
            e_idea_shift.append({
                "from_idea_id": make_slug("IDEA", f_idea), "from_idea_name": f_idea,
                "to_idea_id": make_slug("IDEA", t_idea), "to_idea_name": t_idea,
                "via_model_id": model_id, "via_model_name": entity_name,
                "release_year": pub_year, "shift_reason_zh": sh.get("shift_reason_zh", ""),
                "evidence_quote": quote, "relation": "EVOLVES_TO",
            })

    # 对齐模型关系目标（库内 Model vs 库外 ExternalModel）
    name_to_id = {}
    for m in nodes_models:
        name_to_id[m["name"].lower()] = m["model_id"]
        for al in [a.strip() for a in m["aliases"].split(";") if a.strip()]:
            name_to_id.setdefault(al.lower(), m["model_id"])

    ext_models, resolved_rels = {}, []
    for r in raw_rels:
        tid = name_to_id.get(r["target_model_name"].lower())
        if tid == r["source_model_id"]:
            continue
        in_corpus = bool(tid)
        final_tid = tid or make_slug("EXT", r["target_model_name"])
        if not in_corpus:
            ext_models[r["target_model_name"]] = final_tid
        resolved_rels.append({**r, "target_model_id": final_tid, "target_in_corpus": in_corpus})

    # 导出所有节点表
    _save_csv(nodes_pubs, ["paper_id", "doc_type", "paper_role", "extraction_depth", "title", "published", "release_year", "venue", "category", "citation_count", "has_code", "url", "one_line_summary_zh"], "nodes_publications.csv")
    _save_csv(nodes_models, ["model_id", "name", "aliases", "paper_role", "open_status", "param_scale", "resolution_fps", "representation_space", "dynamics_mechanism", "interaction_mode", "data_supervision", "published", "release_year", "citation_count", "source_paper_id", "extraction_depth", "key_innovations_zh", "one_line_summary_zh"], "nodes_models.csv")
    _save_csv([{"model_id": eid, "name": en} for en, eid in sorted(ext_models.items())], ["model_id", "name"], "nodes_external_models.csv")
    orgs_df[["org_id", "org_name", "country", "type"]].drop_duplicates(subset=["org_id"]).sort_values("org_name").to_csv(os.path.join(NEO4J_DIR, "nodes_organizations.csv"), index=False, encoding="utf-8-sig")
    _save_csv([{"tech_id": make_slug("TECH", k), "name": k, "category": v} for k, v in sorted(arch_reg.items())], ["tech_id", "name", "category"], "nodes_architectures.csv")
    _save_csv([{"domain_id": make_slug("DOM", d), "name": d} for d in sorted(domain_set)], ["domain_id", "name"], "nodes_domains.csv")
    _save_csv([{"dataset_id": make_slug("DS", d), "name": d} for d in sorted(dataset_set)], ["dataset_id", "name"], "nodes_datasets.csv")
    _save_csv([{"benchmark_id": make_slug("BM", k), "name": k, "source_paper_id": v} for k, v in sorted(bench_reg.items())], ["benchmark_id", "name", "source_paper_id"], "nodes_benchmarks.csv")
    _save_csv([{"challenge_id": make_slug("CHAL", c), "name": c, "description": rules["challenge_descriptions"].get(c, "")} for c in sorted(challenge_set)], ["challenge_id", "name", "description"], "nodes_challenges.csv")
    _save_csv([{"idea_id": make_slug("IDEA", i), "name": i, "description": rules["core_idea_descriptions"].get(i, "")} for i in sorted(idea_set)], ["idea_id", "name", "description"], "nodes_core_ideas.csv")

    # 导出所有关系表
    _save_csv(e_doc, ["model_id", "paper_id", "relation"], "edges_documented_in.csv")
    orgs_df[["paper_id", "org_id"]].drop_duplicates().assign(relation="DEVELOPED_BY").to_csv(os.path.join(NEO4J_DIR, "edges_developed_by.csv"), index=False, encoding="utf-8-sig")
    models_df = pd.DataFrame(nodes_models)
    if len(models_df):
        models_df[["model_id", "source_paper_id"]].merge(orgs_df[["paper_id", "org_id"]].drop_duplicates(), left_on="source_paper_id", right_on="paper_id")[["model_id", "org_id"]].drop_duplicates().assign(relation="DEVELOPED_BY").to_csv(os.path.join(NEO4J_DIR, "edges_model_developed_by.csv"), index=False, encoding="utf-8-sig")
    else:
        _save_csv([], ["model_id", "org_id", "relation"], "edges_model_developed_by.csv")

    cites_df.drop_duplicates(subset=["source", "target"]).to_csv(os.path.join(NEO4J_DIR, "edges_cites.csv"), index=False, encoding="utf-8-sig")
    _save_csv(e_tech, ["model_id", "tech_name", "role", "relation"], "edges_adopts_tech.csv", ["model_id", "tech_name"])
    _save_csv(e_dom, ["model_id", "domain_name", "relation"], "edges_applied_to.csv")
    _save_csv(e_train, ["model_id", "dataset_name", "stage", "relation"], "edges_trained_on.csv", ["model_id", "dataset_name", "stage"])
    _save_csv(e_eval, ["model_id", "benchmark_name", "metric", "score", "setting", "relation"], "edges_evaluated_on.csv", ["model_id", "benchmark_name", "metric", "score"])
    _save_csv(resolved_rels, ["source_model_id", "source_model_name", "relation", "target_model_id", "target_model_name", "target_in_corpus", "benchmark_or_context", "evidence_quote", "source_paper_id", "extraction_depth"], "edges_model_relations.csv", ["source_model_id", "relation", "target_model_id"])
    _save_csv(e_challenge, ["model_id", "challenge_id", "challenge_name", "detail_zh", "evidence_quote", "relation"], "edges_addresses_challenge.csv", ["model_id", "challenge_id"])
    _save_csv(e_idea, ["model_id", "idea_id", "idea_name", "how_applied_zh", "evidence_quote", "relation"], "edges_embodies_idea.csv", ["model_id", "idea_id"])
    _save_csv(e_idea_shift, ["from_idea_id", "from_idea_name", "to_idea_id", "to_idea_name", "via_model_id", "via_model_name", "release_year", "shift_reason_zh", "evidence_quote", "relation"], "edges_idea_evolves_to.csv", ["from_idea_id", "to_idea_id", "via_model_id"])
    _save_csv(e_introduces, ["paper_id", "target_type", "target_name", "relation"], "edges_introduces.csv", ["paper_id", "target_type", "target_name"])

    print(f"[导出完成] Neo4j CSV 已写入 {NEO4J_DIR}")
    print(f"  节点: Pubs={len(nodes_pubs)}, Models={len(nodes_models)}, Challenges={len(challenge_set)}, CoreIdeas={len(idea_set)}")
    print(f"  思想边: ADDRESSES={len(e_challenge)}, EMBODIES_IDEA={len(e_idea)}, EVOLVES_TO={len(e_idea_shift)}")
    print(f"  防幻觉拦截（原文找不到证据）: {dropped_unverified}")
    if decision_scores:
        print(f"  Decision2 语义拦截 (<{args.decision_threshold}): {dropped_decision2}")


if __name__ == "__main__":
    main()
