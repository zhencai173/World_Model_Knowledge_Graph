# 世界模型知识图谱 (v2)

本项目是“文本数据采集与知识图谱”课程作业，围绕世界模型（World Models）构建包含**技术发展脉络**与**核心思想演进**的知识图谱。

## 项目结构

```text
├── configs/
│   └── rules.json             # 同名消歧、别名归一化、泛化过滤与思想词表说明
├── src/
│   ├── schema.py              # v2 Pydantic Schema（4个正交思想轴 + Challenge / CoreIdea / IdeaShift）
│   ├── rules.py               # 规则加载与原文证据（evidence_quote）防幻觉校验
│   └── gemini_runner.py       # 统一 Gemini 并发抽取器（断点续跑、重试、Token 统计）
├── scripts/
│   ├── 01_prepare_data.py     # 复用 archive/ 基线数据到 data/raw/（支持 --check-upstream）
│   ├── 02_extract_light.py    # Stage 1：全量论文摘要轻抽（允许 Unknown / 空值）
│   ├── 03_extract_deep.py     # Stage 2：Top 45 核心里程碑全文精抽（思想脉络 + 实验指标）
│   ├── 03b_verify_decisions.py # 可选：Gemini Decision 2 全量边语义防幻觉打分（0输出token）
│   ├── 04_build_neo4j.py      # 融合 Stage1/2 + 双层防幻觉校验 + 导出 data/neo4j/*.csv
│   ├── 05_import_neo4j.py     # 通过 Bolt 协议一键导入 Neo4j
│   └── neo4j_queries.cypher   # 课程报告常用 Cypher 查询语句集
├── data/                      # 运行产物（raw / extracted / neo4j）
├── archive/                   # 旧版代码与历史产物归档（只读复用源）
└── requirements.txt
```

## 快速运行流程

1. **安装依赖与配置密钥**：在 `.env` 中填入 `GEMINI_API_KEY`（参考 `.env.example`），安装依赖：
   ```bash
   pip install -r requirements.txt
   ```
2. **准备基线数据**（直接复用 `archive/` 中已清洗的 328 篇论文与 Top 45 全文切片）：
   ```bash
   python scripts/01_prepare_data.py
   ```
3. **Stage 1 全量摘要轻抽**（先离线检查，再抽 10 篇样本验收，最后全量运行）：
   ```bash
   python scripts/02_extract_light.py --dry-run
   python scripts/02_extract_light.py --sample-landmarks
   python scripts/02_extract_light.py --workers 5
   ```
4. **Stage 2 Top 45 里程碑全文精抽**（抽取核心痛点、建模思想与范式转向）：
   ```bash
   python scripts/03_extract_deep.py --dry-run
   python scripts/03_extract_deep.py --limit 3
   python scripts/03_extract_deep.py --workers 4
   ```
5. **（可选）Gemini Decision 2 语义防幻觉检测**（对全量 8 类抽取边并行打分，生成 `decision_audit.jsonl` 与 `decision_flagged.csv`）：
   ```bash
   python scripts/03b_verify_decisions.py --dry-run
   python scripts/03b_verify_decisions.py --ids 2301.04104 2205.15868
   python scripts/03b_verify_decisions.py --workers 6
   ```
6. **防幻觉校验并导出 Neo4j CSV**：
   ```bash
   python scripts/04_build_neo4j.py
   ```
   若存在 `decision_audit.jsonl`，会自动过滤低于阈值（默认 `0.50`，对兜底领域 `General World Simulation` 自动豁免，可用 `--decision-threshold` 调整）的疑似幻觉边。导出文件位于 `data/neo4j/`，其中新增 `nodes_challenges.csv`、`nodes_core_ideas.csv` 及 `edges_addresses_challenge.csv`、`edges_embodies_idea.csv`、`edges_idea_evolves_to.csv`。
7. **导入 Neo4j 图数据库**（在 `.env` 配置 `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` 后运行）：
   ```bash
   python scripts/05_import_neo4j.py --clear
   ```
   导入后可在 Neo4j Browser 中参考 `scripts/neo4j_queries.cypher` 进行谱系与思想脉络可视化。

## 数据来源
- arXiv (`https://arxiv.org`)
- OpenAlex (`https://api.openalex.org/`)
- Semantic Scholar (`https://api.semanticscholar.org/graph/v1`)
- Awesome World Models (`https://github.com/knightnemo/Awesome-World-Models`)
