// 1. 查看完整“思想脉络转变”主图（CoreIdea 之间的演进及支撑模型）
MATCH (a:CoreIdea)-[e:EVOLVES_TO]->(b:CoreIdea)
RETURN a, e, b;

// 2. 查看模型核心谱系树（EVOLVES_FROM / BASED_ON / INSPIRED_BY）
MATCH p=(m:Model)-[:EVOLVES_FROM|BASED_ON|INSPIRED_BY*1..4]->(ancestor)
RETURN p LIMIT 60;

// 3. 查看 Top 45 里程碑模型、核心思想与对应痛点子图
MATCH (m:Model {extraction_depth: 'fulltext_top45'})
OPTIONAL MATCH (m)-[r1:EMBODIES_IDEA]->(i:CoreIdea)
OPTIONAL MATCH (m)-[r2:ADDRESSES]->(c:Challenge)
RETURN m, r1, i, r2, c LIMIT 120;

// 4. 统计 4 个正交思想轴按年份的迁移趋势
MATCH (m:Model)
WHERE m.paper_role IN ['WorldModel', 'VideoFoundationModel'] AND m.release_year IS NOT NULL
RETURN m.release_year AS year, m.interaction_mode AS interaction, count(*) AS cnt
ORDER BY year, cnt DESC;

// 5. 高影响力机构与代表世界模型
MATCH (m:Model)-[:DEVELOPED_BY]->(o:Organization)
RETURN o.name AS org, o.country AS country, count(DISTINCT m) AS model_cnt, sum(m.citation_count) AS total_cites
ORDER BY model_cnt DESC, total_cites DESC LIMIT 15;
