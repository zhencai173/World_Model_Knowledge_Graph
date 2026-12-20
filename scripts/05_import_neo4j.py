"""
步骤 5：通过 Bolt 协议直接将 data/neo4j/*.csv 导入 Neo4j（无需配置 import 目录或 APOC 插件）
用法：
  python scripts/05_import_neo4j.py --clear
"""

import argparse
import os
import sys

import pandas as pd
from dotenv import load_dotenv

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEO4J_DIR = os.path.join(ROOT_DIR, "data", "neo4j")

CONSTRAINTS = [
    "CREATE CONSTRAINT pub_id IF NOT EXISTS FOR (n:Publication) REQUIRE n.paper_id IS UNIQUE",
    "CREATE CONSTRAINT model_id IF NOT EXISTS FOR (n:Model) REQUIRE n.model_id IS UNIQUE",
    "CREATE CONSTRAINT ext_id IF NOT EXISTS FOR (n:ExternalModel) REQUIRE n.model_id IS UNIQUE",
    "CREATE CONSTRAINT org_id IF NOT EXISTS FOR (n:Organization) REQUIRE n.org_id IS UNIQUE",
    "CREATE CONSTRAINT tech_name IF NOT EXISTS FOR (n:ArchitectureTech) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT dom_name IF NOT EXISTS FOR (n:Domain) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT ds_name IF NOT EXISTS FOR (n:Dataset) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT bm_name IF NOT EXISTS FOR (n:Benchmark) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT chal_id IF NOT EXISTS FOR (n:Challenge) REQUIRE n.challenge_id IS UNIQUE",
    "CREATE CONSTRAINT idea_id IF NOT EXISTS FOR (n:CoreIdea) REQUIRE n.idea_id IS UNIQUE",
]


def _read_records(filename: str) -> list[dict]:
    path = os.path.join(NEO4J_DIR, filename)
    df = pd.read_csv(path, dtype=str).fillna("")
    return df.to_dict("records")


def _run_batch(session, cypher: str, rows: list[dict], batch_size: int = 500) -> None:
    for i in range(0, len(rows), batch_size):
        session.run(cypher, rows=rows[i : i + batch_size])


def main():
    load_dotenv(os.path.join(ROOT_DIR, ".env"))

    parser = argparse.ArgumentParser(description="将 data/neo4j/*.csv 导入 Neo4j")
    parser.add_argument("--uri", default=os.environ.get("NEO4J_URI", "bolt://localhost:7687"))
    parser.add_argument("--user", default=os.environ.get("NEO4J_USER", "neo4j"))
    parser.add_argument("--password", default=os.environ.get("NEO4J_PASSWORD", ""))
    parser.add_argument("--database", default=os.environ.get("NEO4J_DATABASE", "neo4j"))
    parser.add_argument("--clear", action="store_true", help="导入前清空数据库现有节点和关系")
    args = parser.parse_args()

    if not args.password:
        raise SystemExit("请通过 --password 或在 .env 中设置 NEO4J_PASSWORD 后再运行。")

    try:
        from neo4j import GraphDatabase
    except ImportError as exc:
        raise SystemExit("缺少 neo4j 驱动，请先运行: pip install neo4j") from exc

    driver = GraphDatabase.driver(args.uri, auth=(args.user, args.password))
    driver.verify_connectivity()
    print(f"[连接成功] {args.uri} (database={args.database})")

    with driver.session(database=args.database) as session:
        if args.clear:
            session.run("MATCH (n) DETACH DELETE n")
            print("[已清空] 原有图谱数据已清理")

        for stmt in CONSTRAINTS:
            session.run(stmt)

        # 1. 导入 10 类节点
        node_specs = [
            ("nodes_publications.csv", """
                UNWIND $rows AS r
                MERGE (n:Publication {paper_id: r.paper_id})
                SET n.doc_type = r.doc_type, n.paper_role = r.paper_role, n.extraction_depth = r.extraction_depth,
                    n.title = r.title, n.published = r.published, n.release_year = toIntegerOrNull(r.release_year),
                    n.venue = r.venue, n.category = r.category, n.citation_count = toIntegerOrNull(r.citation_count),
                    n.has_code = (r.has_code = 'True'), n.url = r.url, n.one_line_summary_zh = r.one_line_summary_zh
            """),
            ("nodes_models.csv", """
                UNWIND $rows AS r
                MERGE (n:Model {model_id: r.model_id})
                SET n.name = r.name, n.aliases = r.aliases, n.paper_role = r.paper_role, n.open_status = r.open_status,
                    n.param_scale = r.param_scale, n.resolution_fps = r.resolution_fps,
                    n.representation_space = r.representation_space, n.dynamics_mechanism = r.dynamics_mechanism,
                    n.interaction_mode = r.interaction_mode, n.data_supervision = r.data_supervision,
                    n.published = r.published, n.release_year = toIntegerOrNull(r.release_year),
                    n.citation_count = toIntegerOrNull(r.citation_count), n.source_paper_id = r.source_paper_id,
                    n.extraction_depth = r.extraction_depth, n.key_innovations_zh = r.key_innovations_zh,
                    n.one_line_summary_zh = r.one_line_summary_zh
            """),
            ("nodes_external_models.csv", "UNWIND $rows AS r MERGE (n:ExternalModel {model_id: r.model_id}) SET n.name = r.name"),
            ("nodes_organizations.csv", "UNWIND $rows AS r MERGE (n:Organization {org_id: r.org_id}) SET n.name = r.org_name, n.country = r.country, n.type = r.type"),
            ("nodes_architectures.csv", "UNWIND $rows AS r MERGE (n:ArchitectureTech {name: r.name}) SET n.tech_id = r.tech_id, n.category = r.category"),
            ("nodes_domains.csv", "UNWIND $rows AS r MERGE (n:Domain {name: r.name}) SET n.domain_id = r.domain_id"),
            ("nodes_datasets.csv", "UNWIND $rows AS r MERGE (n:Dataset {name: r.name}) SET n.dataset_id = r.dataset_id"),
            ("nodes_benchmarks.csv", "UNWIND $rows AS r MERGE (n:Benchmark {name: r.name}) SET n.benchmark_id = r.benchmark_id, n.source_paper_id = r.source_paper_id"),
            ("nodes_challenges.csv", "UNWIND $rows AS r MERGE (n:Challenge {challenge_id: r.challenge_id}) SET n.name = r.name, n.description = r.description"),
            ("nodes_core_ideas.csv", "UNWIND $rows AS r MERGE (n:CoreIdea {idea_id: r.idea_id}) SET n.name = r.name, n.description = r.description"),
        ]
        for fn, cypher in node_specs:
            rows = _read_records(fn)
            _run_batch(session, cypher, rows)
            print(f"  [节点] {fn:28s} -> {len(rows)} 条")

        # 2. 导入静态关系边
        edge_specs = [
            ("edges_documented_in.csv", "UNWIND $rows AS r MATCH (m:Model {model_id: r.model_id}), (p:Publication {paper_id: r.paper_id}) MERGE (m)-[:DOCUMENTED_IN]->(p)"),
            ("edges_developed_by.csv", "UNWIND $rows AS r MATCH (p:Publication {paper_id: r.paper_id}), (o:Organization {org_id: r.org_id}) MERGE (p)-[:DEVELOPED_BY]->(o)"),
            ("edges_model_developed_by.csv", "UNWIND $rows AS r MATCH (m:Model {model_id: r.model_id}), (o:Organization {org_id: r.org_id}) MERGE (m)-[:DEVELOPED_BY]->(o)"),
            ("edges_cites.csv", "UNWIND $rows AS r MATCH (a:Publication {paper_id: r.source}), (b:Publication {paper_id: r.target}) MERGE (a)-[:CITES]->(b)"),
            ("edges_adopts_tech.csv", "UNWIND $rows AS r MATCH (m:Model {model_id: r.model_id}), (t:ArchitectureTech {name: r.tech_name}) MERGE (m)-[e:ADOPTS_TECH]->(t) SET e.role = r.role"),
            ("edges_applied_to.csv", "UNWIND $rows AS r MATCH (m:Model {model_id: r.model_id}), (d:Domain {name: r.domain_name}) MERGE (m)-[:APPLIED_TO]->(d)"),
            ("edges_trained_on.csv", "UNWIND $rows AS r MATCH (m:Model {model_id: r.model_id}), (d:Dataset {name: r.dataset_name}) MERGE (m)-[e:TRAINED_ON {stage: r.stage}]->(d)"),
            ("edges_evaluated_on.csv", "UNWIND $rows AS r MATCH (m:Model {model_id: r.model_id}), (b:Benchmark {name: r.benchmark_name}) MERGE (m)-[e:EVALUATED_ON {metric: r.metric, score: r.score}]->(b) SET e.setting = r.setting"),
            ("edges_addresses_challenge.csv", "UNWIND $rows AS r MATCH (m:Model {model_id: r.model_id}), (c:Challenge {challenge_id: r.challenge_id}) MERGE (m)-[e:ADDRESSES]->(c) SET e.detail_zh = r.detail_zh, e.evidence_quote = r.evidence_quote"),
            ("edges_embodies_idea.csv", "UNWIND $rows AS r MATCH (m:Model {model_id: r.model_id}), (i:CoreIdea {idea_id: r.idea_id}) MERGE (m)-[e:EMBODIES_IDEA]->(i) SET e.how_applied_zh = r.how_applied_zh, e.evidence_quote = r.evidence_quote"),
            ("edges_idea_evolves_to.csv", "UNWIND $rows AS r MATCH (a:CoreIdea {idea_id: r.from_idea_id}), (b:CoreIdea {idea_id: r.to_idea_id}) MERGE (a)-[e:EVOLVES_TO {via_model_id: r.via_model_id}]->(b) SET e.via_model_name = r.via_model_name, e.release_year = toIntegerOrNull(r.release_year), e.shift_reason_zh = r.shift_reason_zh, e.evidence_quote = r.evidence_quote"),
        ]
        for fn, cypher in edge_specs:
            rows = _read_records(fn)
            _run_batch(session, cypher, rows)
            print(f"  [关系] {fn:28s} -> {len(rows)} 条")

        # 3. 导入动态类型的跨模型关系（EVOLVES_FROM / BASED_ON / INSPIRED_BY / OUTPERFORMS / COMPARED_WITH）
        rel_rows = _read_records("edges_model_relations.csv")
        allowed_rels = {"EVOLVES_FROM", "BASED_ON", "INSPIRED_BY", "OUTPERFORMS", "COMPARED_WITH"}
        for rel_type in allowed_rels:
            in_rows = [r for r in rel_rows if r["relation"] == rel_type and r["target_in_corpus"] == "True"]
            ext_rows = [r for r in rel_rows if r["relation"] == rel_type and r["target_in_corpus"] != "True"]
            if in_rows:
                _run_batch(session, f"""
                    UNWIND $rows AS r
                    MATCH (s:Model {{model_id: r.source_model_id}}), (t:Model {{model_id: r.target_model_id}})
                    MERGE (s)-[e:{rel_type}]->(t)
                    SET e.benchmark_or_context = r.benchmark_or_context, e.evidence_quote = r.evidence_quote, e.extraction_depth = r.extraction_depth
                """, in_rows)
            if ext_rows:
                _run_batch(session, f"""
                    UNWIND $rows AS r
                    MATCH (s:Model {{model_id: r.source_model_id}}), (t:ExternalModel {{model_id: r.target_model_id}})
                    MERGE (s)-[e:{rel_type}]->(t)
                    SET e.benchmark_or_context = r.benchmark_or_context, e.evidence_quote = r.evidence_quote, e.extraction_depth = r.extraction_depth
                """, ext_rows)
        print(f"  [关系] {'edges_model_relations.csv':28s} -> {len(rel_rows)} 条")

        # 3b. 导入 Publication -> INTRODUCES -> Benchmark / Dataset 边
        intro_rows = _read_records("edges_introduces.csv")
        intro_bm = [r for r in intro_rows if r["target_type"] == "Benchmark"]
        intro_ds = [r for r in intro_rows if r["target_type"] == "Dataset"]
        if intro_bm:
            _run_batch(session, "UNWIND $rows AS r MATCH (p:Publication {paper_id: r.paper_id}), (b:Benchmark {name: r.target_name}) MERGE (p)-[:INTRODUCES]->(b)", intro_bm)
        if intro_ds:
            _run_batch(session, "UNWIND $rows AS r MATCH (p:Publication {paper_id: r.paper_id}), (d:Dataset {name: r.target_name}) MERGE (p)-[:INTRODUCES]->(d)", intro_ds)
        print(f"  [关系] {'edges_introduces.csv':28s} -> {len(intro_rows)} 条")

        # 4. 入库后核对库内实数
        node_cnt = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
        edge_cnt = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        print(f"\n[导入完成] Neo4j 当前共有节点 {node_cnt} 个，关系 {edge_cnt} 条。")

    driver.close()


if __name__ == "__main__":
    main()
