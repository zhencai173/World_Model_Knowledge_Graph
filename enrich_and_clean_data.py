"""
世界模型知识图谱 — 数据补齐、机构归一化与引文增量更新脚本
功能：
1. 自动备份原始 CSV 到 backup_before_enrich/
2. 补齐 3 篇遗漏的 arXiv 标杆世界模型论文（HunyuanWorld 1.0、Aether、V-JEPA 2.1）
3. 补齐 5 篇主流非 arXiv 官方技术报告（Sora、Genie 2、Genie 3、World Labs Marble、Oasis），新增 doc_type 字段区分论文与技术报告
4. 规范化 kg_paper_orgs.csv 中带国家后缀的重复企业名，并补齐此前缺失的 101 篇论文 + 新增文献的机构归属（覆盖率拉升至 100%）
5. 分批调用 OpenAlex / Semantic Scholar 补全新增论文及孤立节点的内部 CITES 引文边
6. 自动生成 Top 45 核心模型精抽候选清单（core_candidates_top45.csv），供下一步正文深抽使用
"""

import os
import shutil
import time
import arxiv
import requests
import pandas as pd


ROOT = os.path.dirname(os.path.abspath(__file__))
BACKUP_DIR = os.path.join(ROOT, "backup_before_enrich")


# ---------------------------------------------------------------------------
# 1. 现有 kg_paper_orgs.csv 中的企业机构名归一化规则（去除国家后缀 & 合并同企多 ID）
#    映射为 (canonical_org_id, canonical_org_name, country, type)
# ---------------------------------------------------------------------------
EXISTING_ORG_NORMALIZATION = {
    "Alibaba Group (China)": ("I45928872", "Alibaba Group", "CN", "company"),
    "Alibaba Group (Cayman Islands)": ("I45928872", "Alibaba Group", "CN", "company"),
    "Amazon (United States)": ("I1311688040", "Amazon", "US", "company"),
    "Ant Group (China)": ("I4405270328", "Ant Group", "CN", "company"),
    "ByteDance (China)": ("I4405256866", "ByteDance", "CN", "company"),
    "China Telecom (China)": ("I4387153335", "China Telecom", "CN", "company"),
    "China Telecom": ("I4387153335", "China Telecom", "CN", "company"),
    "Didi Chuxing (China)": ("I4401726870", "Didi Chuxing", "CN", "company"),
    "Dolby (United States)": ("I4210093996", "Dolby", "US", "company"),
    "Dolby (Netherlands)": ("I4210093996", "Dolby", "US", "company"),
    "Google (United States)": ("I1291425158", "Google", "US", "company"),
    "Google DeepMind (United Kingdom)": ("I4210090411", "Google DeepMind", "GB", "company"),
    "Horizon Robotics (China)": ("I4401726824", "Horizon Robotics", "CN", "company"),
    "Huawei Technologies (China)": ("I2250955327", "Huawei", "CN", "company"),
    "Jingdong (China)": ("I4210103986", "JD.com", "CN", "company"),
    "Megvii (China)": ("I4401726805", "MEGVII", "CN", "company"),
    "Microsoft (United States)": ("I1290206253", "Microsoft", "US", "company"),
    "Microsoft Research (United Kingdom)": ("I1290206253", "Microsoft", "US", "company"),
    "Nvidia (United States)": ("I4210127875", "NVIDIA", "US", "company"),
    "Snap (United States)": ("I4210142583", "Snap", "US", "company"),
    "Sony (Japan)": ("I4210143797", "Sony", "JP", "company"),
    "Tencent (China)": ("I2250653659", "Tencent", "CN", "company"),
}


# ---------------------------------------------------------------------------
# 2. 标准机构注册表（优先复用现有 OpenAlex org_id，新增机构采用规范 ID）
#    name -> (org_id, country, type)
# ---------------------------------------------------------------------------
ORG_REGISTRY = {
    # 复用已有 OpenAlex ID
    "Alibaba Group": ("I45928872", "CN", "company"),
    "Amazon": ("I1311688040", "US", "company"),
    "ByteDance": ("I4405256866", "CN", "company"),
    "Carnegie Mellon University": ("I74973139", "US", "education"),
    "China Telecom": ("I4387153335", "CN", "company"),
    "Chinese University of Hong Kong, Shenzhen": ("I4210116924", "CN", "education"),
    "Cornell University": ("I205783295", "US", "education"),
    "Fudan University": ("I24943067", "CN", "education"),
    "Google": ("I1291425158", "US", "company"),
    "Google DeepMind": ("I4210090411", "GB", "company"),
    "Harvard University": ("I136199984", "US", "education"),
    "Hong Kong Polytechnic University": ("I14243506", "HK", "education"),
    "Hong Kong University of Science and Technology": ("I200769079", "HK", "education"),
    "Horizon Robotics": ("I4401726824", "CN", "company"),
    "Huawei": ("I2250955327", "CN", "company"),
    "Institute of Automation": ("I4210112150", "CN", "facility"),
    "Johns Hopkins University": ("I145311948", "US", "education"),
    "Korea Advanced Institute of Science and Technology": ("I157485424", "KR", "education"),
    "Lehigh University": ("I186143895", "US", "education"),
    "MEGVII": ("I4401726805", "CN", "company"),
    "Massachusetts Institute of Technology": ("I63966007", "US", "education"),
    "Microsoft": ("I1290206253", "US", "company"),
    "Mila - Quebec Artificial Intelligence Institute": ("I4210164802", "CA", "facility"),
    "Mohamed bin Zayed University of Artificial Intelligence": ("I4210113480", "AE", "education"),
    "NVIDIA": ("I4210127875", "US", "company"),
    "Nankai University": ("I205237279", "CN", "education"),
    "Nanyang Technological University": ("I172675005", "SG", "education"),
    "National University of Singapore": ("I165932596", "SG", "education"),
    "Peking University": ("I20231570", "CN", "education"),
    "Shanghai Artificial Intelligence Laboratory": ("I4391012619", "CN", "facility"),
    "Shanghai Jiao Tong University": ("I183067930", "CN", "education"),
    "Singapore University of Technology and Design": ("I152815399", "SG", "education"),
    "Stanford University": ("I97018004", "US", "education"),
    "Technical University of Munich": ("I62916508", "DE", "education"),
    "Tencent": ("I2250653659", "CN", "company"),
    "The University of Texas at Austin": ("I86519309", "US", "education"),
    "Tsinghua University": ("I99065089", "CN", "education"),
    "University of California San Diego": ("I36258959", "US", "education"),
    "University of California, Berkeley": ("I95457486", "US", "education"),
    "University of California, Los Angeles": ("I161318765", "US", "education"),
    "University of Cambridge": ("I241749", "GB", "education"),
    "University of Chinese Academy of Sciences": ("I4210165038", "CN", "education"),
    "University of Hong Kong": ("I889458895", "HK", "education"),
    "University of Macau": ("I204512498", "MO", "education"),
    "University of Oxford": ("I40120149", "GB", "education"),
    "University of Science and Technology of China": ("I126520041", "CN", "education"),
    "University of Toronto": ("I185261750", "CA", "education"),
    "University of Washington": ("I201448701", "US", "education"),
    "Université Gustave Eiffel": ("I4210154111", "FR", "education"),
    "Zhejiang University": ("I76130692", "CN", "education"),
    # 新增企业与研究机构
    "Adobe": ("ORG_ADOBE", "US", "company"),
    "Agency for Science, Technology and Research (A*STAR)": ("ORG_ASTAR", "SG", "facility"),
    "Alaya Lab": ("ORG_ALAYA_LAB", "CN", "facility"),
    "Argonne National Laboratory": ("ORG_ARGONNE", "US", "facility"),
    "BYD": ("ORG_BYD", "CN", "company"),
    "Baidu": ("ORG_BAIDU", "CN", "company"),
    "Basis Research Institute": ("ORG_BASIS", "US", "facility"),
    "Beijing Information Technology College": ("ORG_BITC", "CN", "education"),
    "CSIRO Data61": ("ORG_CSIRO_DATA61", "AU", "facility"),
    "California Institute of Technology": ("ORG_CALTECH", "US", "education"),
    "Cohere": ("ORG_COHERE", "CA", "company"),
    "CreateAI": ("ORG_CREATEAI", "CN", "company"),
    "DFKI": ("ORG_DFKI", "DE", "facility"),
    "Decart": ("ORG_DECART", "IL", "company"),
    "Etched": ("ORG_ETCHED", "US", "company"),
    "Georgia Institute of Technology": ("ORG_GATECH", "US", "education"),
    "Ghent University": ("ORG_GHENT", "BE", "education"),
    "GigaAI": ("ORG_GIGAAI", "CN", "company"),
    "HPC-AI Tech": ("ORG_HPCAI_TECH", "SG", "company"),
    "Hohai University": ("ORG_HOHAI", "CN", "education"),
    "IDSIA (Swiss AI Lab)": ("ORG_IDSIA", "CH", "facility"),
    "InSpatio Team": ("ORG_INSPATIO", "CN", "facility"),
    "Institute of Foundation Models": ("ORG_IFM", "AE", "facility"),
    "Intel": ("ORG_INTEL", "US", "company"),
    "Johannes Kepler University Linz": ("ORG_JKU_LINZ", "AT", "education"),
    "Li Auto": ("ORG_LI_AUTO", "CN", "company"),
    "Lightricks": ("ORG_LIGHTRICKS", "IL", "company"),
    "Maitrix.org": ("ORG_MAITRIX", "US", "facility"),
    "Meta": ("ORG_META", "US", "company"),
    "MiroMind AI": ("ORG_MIROMIND", "CN", "company"),
    "Moxin Technology": ("ORG_MOXIN", "CN", "company"),
    "NAAMII": ("ORG_NAAMII", "NP", "facility"),
    "NNAISENSE": ("ORG_NNAISENSE", "CH", "company"),
    "OpenAI": ("ORG_OPENAI", "US", "company"),
    "Panasonic": ("ORG_PANASONIC", "JP", "company"),
    "Peng Cheng Laboratory": ("ORG_PCL", "CN", "facility"),
    "Pennsylvania State University": ("ORG_PENN_STATE", "US", "education"),
    "Queensland University of Technology": ("ORG_QUT", "AU", "education"),
    "Sand.ai": ("ORG_SAND_AI", "CN", "company"),
    "Scaled Foundations": ("ORG_SCALED_FOUNDATIONS", "US", "company"),
    "Seoul National University": ("ORG_SNU", "KR", "education"),
    "ServiceNow": ("ORG_SERVICENOW", "CA", "company"),
    "Skywork AI": ("ORG_SKYWORK_AI", "SG", "company"),
    "Stability AI": ("ORG_STABILITY_AI", "GB", "company"),
    "StepFun": ("ORG_STEPFUN", "CN", "company"),
    "Stony Brook University": ("ORG_STONY_BROOK", "US", "education"),
    "Tel Aviv University": ("ORG_TAU", "IL", "education"),
    "Texas A&M University": ("ORG_TAMU", "US", "education"),
    "The Ohio State University": ("ORG_OSU", "US", "education"),
    "Tianjin University of Technology": ("ORG_TJUT", "CN", "education"),
    "Turing Inc.": ("ORG_TURING_INC", "JP", "company"),
    "United Kingdom Atomic Energy Authority": ("ORG_UKAEA", "GB", "government"),
    "University of Adelaide": ("ORG_ADELAIDE", "AU", "education"),
    "University of Edinburgh": ("ORG_EDINBURGH", "GB", "education"),
    "University of Electronic Science and Technology of China": ("ORG_UESTC", "CN", "education"),
    "University of Florida": ("ORG_UFL", "US", "education"),
    "University of Freiburg": ("ORG_FREIBURG", "DE", "education"),
    "University of Illinois Urbana-Champaign": ("ORG_UIUC", "US", "education"),
    "University of Notre Dame": ("ORG_NOTRE_DAME", "US", "education"),
    "University of Pennsylvania": ("ORG_UPENN", "US", "education"),
    "University of Pittsburgh": ("ORG_UPITT", "US", "education"),
    "University of Technology Nuremberg": ("ORG_UTN", "DE", "education"),
    "University of Utah": ("ORG_UTAH", "US", "education"),
    "University of Wisconsin-Madison": ("ORG_UW_MADISON", "US", "education"),
    "University of Würzburg": ("ORG_WUERZBURG", "DE", "education"),
    "Université de Montréal": ("ORG_UMONTREAL", "CA", "education"),
    "VERSES AI": ("ORG_VERSES_AI", "US", "company"),
    "Vrije Universiteit Brussel": ("ORG_VUB", "BE", "education"),
    "Waabi": ("ORG_WAABI", "CA", "company"),
    "Wayve": ("ORG_WAYVE", "GB", "company"),
    "World Labs": ("ORG_WORLD_LABS", "US", "company"),
    "Wuhan University": ("ORG_WHU", "CN", "education"),
    "XPeng Motors": ("ORG_XPENG", "CN", "company"),
    "Xiamen University": ("ORG_XMU", "CN", "education"),
    "Xidian University": ("ORG_XIDIAN", "CN", "education"),
    "École des Hautes Études en Sciences Sociales": ("ORG_EHESS", "FR", "education"),
}


# ---------------------------------------------------------------------------
# 3. 101 篇缺失机构 + 7 篇 OpenAlex 漏掉主研发企业的关键标杆 + 新增文献的精准机构映射
# ---------------------------------------------------------------------------
PAPER_ORG_BACKFILL = {
    # --- 97 篇有 arXiv HTML 原始文本的补齐 ---
    "2311.15127": ["Stability AI"],
    "2510.16732": [
        "Nankai University",
        "Tianjin University of Technology",
        "University of Electronic Science and Technology of China",
        "Agency for Science, Technology and Research (A*STAR)",
        "Singapore University of Technology and Design",
    ],
    "2301.04104": ["Google DeepMind", "University of Toronto"],
    "2603.25887": ["Mohamed bin Zayed University of Artificial Intelligence", "Institute of Foundation Models"],
    "2509.12201": ["Shanghai Artificial Intelligence Laboratory", "Zhejiang University"],
    "2512.14014": ["University of California, Los Angeles", "Panasonic", "NVIDIA"],
    "2412.00131": ["Peking University"],
    "2312.05230": ["University of California San Diego", "Johns Hopkins University"],
    "2511.00062": ["NVIDIA"],
    "2512.10958": ["National University of Singapore", "Nanyang Technological University"],
    "1803.10122": ["Google", "NNAISENSE", "IDSIA (Swiss AI Lab)"],
    "2412.20404": ["HPC-AI Tech"],
    "2502.10248": ["StepFun"],
    "2410.13720": ["Meta"],
    "2501.00103": ["Lightricks"],
    "2509.24527": ["Google DeepMind"],
    "2503.09642": ["HPC-AI Tech", "National University of Singapore"],
    "2509.07996": [
        "National University of Singapore",
        "Nanyang Technological University",
        "Zhejiang University",
        "Horizon Robotics",
        "Technical University of Munich",
        "Hong Kong University of Science and Technology",
        "Tsinghua University",
        "Shanghai Artificial Intelligence Laboratory",
        "University of Macau",
    ],
    "2203.04955": ["University of California San Diego"],
    "2204.03458": ["Google"],
    "2412.05337": ["Turing Inc."],
    "2501.03575": ["NVIDIA"],
    "2503.20314": ["Alibaba Group"],
    "2607.06291": ["Alaya Lab"],
    "2602.23376": ["Beijing Information Technology College"],
    "2506.18701": ["Skywork AI"],
    "2209.14792": ["Meta"],
    "2406.09455": ["Maitrix.org", "University of California San Diego", "Mohamed bin Zayed University of Artificial Intelligence"],
    "2512.04040": ["Adobe"],
    "2512.11226": ["Chinese University of Hong Kong, Shenzhen", "MiroMind AI", "Xidian University", "XPeng Motors"],
    "2511.09057": ["Mohamed bin Zayed University of Artificial Intelligence", "Institute of Foundation Models"],
    "2604.07209": ["Zhejiang University", "InSpatio Team"],
    "2211.11018": ["ByteDance"],
    "2407.05679": ["Baidu"],
    "2408.14837": ["Google", "Google DeepMind", "Tel Aviv University"],
    "2503.07418": ["Institute of Automation", "University of Chinese Academy of Sciences", "ByteDance"],
    "2504.08388": ["Microsoft"],
    "2602.02002": ["GigaAI", "Institute of Automation", "BYD"],
    "2603.19979": ["XPeng Motors"],
    "2604.20289": ["XPeng Motors"],
    "2309.17080": ["Wayve"],
    "2402.15391": ["Google DeepMind"],
    "2412.07772": ["Adobe", "Massachusetts Institute of Technology"],
    "2410.18084": [
        "Nanyang Technological University",
        "National University of Singapore",
        "Shanghai Artificial Intelligence Laboratory",
        "Carnegie Mellon University",
    ],
    "2507.00603": [
        "Institute of Automation",
        "Li Auto",
        "Peng Cheng Laboratory",
        "National University of Singapore",
        "Tsinghua University",
    ],
    "2512.19133": ["Institute of Automation", "University of Chinese Academy of Sciences", "Li Auto"],
    "2404.02903": ["NVIDIA", "University of Illinois Urbana-Champaign"],
    "2503.20523": ["Wayve"],
    "2403.19438": [
        "Wuhan University",
        "University of Science and Technology of China",
        "MEGVII",
        "Hong Kong Polytechnic University",
    ],
    "2602.06949": [
        "NVIDIA",
        "Hong Kong University of Science and Technology",
        "University of California, Berkeley",
        "Korea Advanced Institute of Science and Technology",
        "University of Toronto",
        "University of California San Diego",
        "University of Washington",
        "Stanford University",
        "The University of Texas at Austin",
    ],
    "2607.06216": ["Moxin Technology"],
    "2604.08995": ["Skywork AI"],
    "2311.03622": ["University of Oxford"],
    "2211.02556": ["Huawei"],
    "2301.10343": ["University of California, Los Angeles", "Microsoft", "Scaled Foundations"],
    "2411.02397": ["Meta", "Stony Brook University"],
    "2406.10788": ["Queensland University of Technology", "University of Adelaide"],
    "2412.12870": ["University of Florida"],
    "2010.03409": ["Google DeepMind"],
    "2305.16291": [
        "NVIDIA",
        "The University of Texas at Austin",
        "University of Wisconsin-Madison",
        "California Institute of Technology",
        "Stanford University",
    ],
    "2207.05608": ["Google"],
    "2402.08268": ["University of California, Berkeley"],
    "2312.03876": [
        "University of California, Los Angeles",
        "Carnegie Mellon University",
        "Argonne National Laboratory",
        "Pennsylvania State University",
    ],
    "2603.03482": ["University of Edinburgh", "Microsoft"],
    "2412.00596": ["University of Pittsburgh"],
    "2511.08536": ["Lehigh University", "University of Notre Dame", "Texas A&M University"],
    "2411.16800": ["Xiamen University"],
    "2601.00051": ["China Telecom", "Fudan University"],
    "2312.15796": ["Google DeepMind"],
    "2601.21896": ["Xidian University", "Hohai University"],
    "2411.06559": ["The Ohio State University"],
    "2212.02500": ["NVIDIA"],
    "2409.18964": ["University of Illinois Urbana-Champaign"],
    "2506.01103": [
        "Shanghai Jiao Tong University",
        "Shanghai Artificial Intelligence Laboratory",
        "University of Science and Technology of China",
        "Tsinghua University",
        "Nanyang Technological University",
        "Zhejiang University",
        "Fudan University",
    ],
    "2503.02143": ["University of Florida"],
    "2412.07446": ["Intel"],
    "2601.00393": ["Institute of Automation", "CreateAI"],
    "2308.15560": ["Google", "Google DeepMind"],
    "2311.13384": ["Seoul National University"],
    "2502.07469": ["Johannes Kepler University Linz", "United Kingdom Atomic Energy Authority"],
    "2506.02918": ["University of Edinburgh", "Cohere", "Vrije Universiteit Brussel", "Université de Montréal"],
    "2509.20358": ["University of Pennsylvania", "University of Hong Kong", "Hong Kong University of Science and Technology"],
    "2212.12794": ["Google DeepMind"],
    "2603.27469": ["University of California San Diego"],
    "2502.11831": ["Meta", "Université Gustave Eiffel", "École des Hautes Études en Sciences Sociales"],
    "2411.17189": ["University of California, Los Angeles", "University of Utah"],
    "2409.12278": ["Georgia Institute of Technology"],
    "2406.18043": ["Ghent University", "VERSES AI", "Mila - Quebec Artificial Intelligence Institute", "ServiceNow"],
    "2602.10825": ["Xiamen University", "ByteDance"],
    "2508.03645": ["University of Technology Nuremberg", "University of Freiburg"],
    "2305.10626": [
        "University of California San Diego",
        "Carnegie Mellon University",
        "University of Illinois Urbana-Champaign",
        "Massachusetts Institute of Technology",
        "Johns Hopkins University",
    ],
    "2503.02904": ["NAAMII"],
    "1612.00341": ["Massachusetts Institute of Technology"],
    "1612.00222": ["Google DeepMind"],
    "1706.01433": ["Google DeepMind"],
    "2503.04416": ["University of Würzburg"],
    "2505.21020": ["Tsinghua University", "University of Science and Technology of China", "Tencent"],
    # --- 4 篇无 arXiv HTML 论文的补齐 ---
    "2510.19788": [
        "Basis Research Institute",
        "DFKI",
        "Harvard University",
        "Mila - Quebec Artificial Intelligence Institute",
        "University of Cambridge",
        "Massachusetts Institute of Technology",
        "Cornell University",
    ],
    "2505.13211": ["Sand.ai"],
    "2412.03603": ["Tencent"],
    "2307.06135": ["Queensland University of Technology", "University of Adelaide", "CSIRO Data61"],
    # --- 7 篇 OpenAlex 漏掉主研发企业的关键标杆补充 ---
    "2301.08243": ["Meta"],  # I-JEPA
    "2404.08471": ["Meta"],  # V-JEPA
    "2506.09985": ["Meta"],  # V-JEPA 2
    "2310.06114": ["Google DeepMind"],  # UniSim (Robotics)
    "2308.01898": ["Waabi"],  # UniSim (Autonomous Driving)
    "2405.12399": ["Microsoft", "University of Edinburgh"],  # DIAMOND
    "2309.09777": ["GigaAI"],  # DriveDreamer
    # --- 3 篇新增 arXiv 标杆论文 ---
    "2507.21809": ["Tencent"],  # HunyuanWorld 1.0
    "2503.18945": ["Shanghai Artificial Intelligence Laboratory", "Zhejiang University"],  # Aether
    "2603.14482": ["Meta"],  # V-JEPA 2.1
    # --- 5 篇新增非 arXiv 官方技术报告 ---
    "TR-SORA-2024": ["OpenAI"],
    "TR-GENIE2-2024": ["Google DeepMind"],
    "TR-GENIE3-2025": ["Google DeepMind"],
    "TR-MARBLE-2025": ["World Labs"],
    "TR-OASIS-2024": ["Decart", "Etched"],
}


# ---------------------------------------------------------------------------
# 4. 3 篇新增 arXiv 标杆论文元信息配置
# ---------------------------------------------------------------------------
NEW_ARXIV_META = {
    "2507.21809": {
        "category": "11.2 Explorable & Interactive 3D Worlds",
        "venue": "arXiv",
        "keywords": "3D World Generation, Panoramic Diffusion, Layered Mesh",
        "has_code": True,
    },
    "2503.18945": {
        "category": "11.4 4D World Generation & Video-to-3D/4D",
        "venue": "ICCV 2025",
        "keywords": "4D Reconstruction, Action-Conditioned Video Prediction, Visual Planning",
        "has_code": True,
    },
    "2603.14482": {
        "category": "4.3 JEPA / Joint-Embedding Predictive Architecture",
        "venue": "arXiv",
        "keywords": "V-JEPA 2.1, Dense Feature Prediction, Self-Supervised Video Learning",
        "has_code": True,
    },
}


# ---------------------------------------------------------------------------
# 5. 5 篇主流非 arXiv 官方技术报告（紧扣“技术报告 + 公开论文”选题要求）
# ---------------------------------------------------------------------------
OFFICIAL_TECH_REPORTS = [
    {
        "id": "TR-SORA-2024",
        "title": "Video generation models as world simulators (Sora Technical Report)",
        "published": "2024-02-15",
        "authors": "Tim Brooks, Bill Peebles, Connor Holmes, Will DePue, Yufei Guo, Li Jing, David Schnurr, Joe Taylor, Troy Luhman, Eric Luhman, Clarence Ng, Ricky Wang, Aditya Ramesh",
        "category": "5. Video Generation as World Simulators",
        "venue": "OpenAI Technical Report",
        "keywords": "Sora, Diffusion Transformer, Spacetime Patches, World Simulator",
        "has_code": False,
        "summary": "OpenAI technical report introducing Sora, a diffusion transformer (DiT) video generation model trained on spacetime patches of variable durations, resolutions, and aspect ratios. The report argues that scaling video generation models yields general-purpose simulators of the physical world capable of emerging 3D consistency, long-range coherence, object permanence, and simulated interaction with the world.",
        "pdf_url": "https://openai.com/index/video-generation-models-as-world-simulators/",
        "openalex_id": "",
        "citation_count": 0,
        "organizations": "OpenAI",
        "doc_type": "Technical Report",
    },
    {
        "id": "TR-GENIE2-2024",
        "title": "Genie 2: A large-scale foundation world model",
        "published": "2024-12-04",
        "authors": "Jack Parker-Holder, Philip Ball, Jake Bruce, Vibhavari Dasagi, Kristian Holsheimer, Christos Kaplanis, Alexandre Moufarek, Guy Scully, Jeremy Shar, Jimmy Shi, Stephen Spencer, Jessica Yung, Michael Dennis, Sultan Kenjeyev, Shangbang Long, Vlad Mnih, Harris Chan, Maxime Gazeau, Bonnie Li, Fabio Pardo, Luyu Wang, Lei Zhang, Frederic Besse, Tim Harley, Anna Mitenkova, Jane Wang, Jeff Clune, Demis Hassabis, Raia Hadsell, Adrian Bolton, Satinder Singh, Tim Rocktäschel",
        "category": "7.3 Interactive World Simulation",
        "venue": "Google DeepMind Technical Blog",
        "keywords": "Genie 2, Action-Conditioned 3D World Model, Autoregressive Latent Diffusion, Embodied Agents",
        "has_code": False,
        "summary": "Google DeepMind technical release introducing Genie 2, a large-scale autoregressive latent diffusion foundation world model capable of generating an endless variety of action-controllable, playable 3D environments from a single prompt image. Genie 2 simulates complex physical interactions, object permanence, lighting, and NPC behavior for up to a minute at 720p, serving as a general training and evaluation environment for embodied AI agents.",
        "pdf_url": "https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/",
        "openalex_id": "",
        "citation_count": 0,
        "organizations": "Google DeepMind",
        "doc_type": "Technical Report",
    },
    {
        "id": "TR-GENIE3-2025",
        "title": "Genie 3: A new frontier for world models",
        "published": "2025-08-05",
        "authors": "Google DeepMind Genie Team",
        "category": "7.3 Interactive World Simulation",
        "venue": "Google DeepMind Technical Blog",
        "keywords": "Genie 3, Real-Time Interactive World Model, 720p 24fps, Long-Horizon Consistency, Promptable World Events",
        "has_code": False,
        "summary": "Google DeepMind technical release announcing Genie 3, a general-purpose real-time interactive world model that generates dynamic, navigable 3D environments from text prompts at 24 frames per second and 720p resolution. Evolving from Genie and Genie 2, Genie 3 maintains multi-minute physical and visual memory consistency and introduces promptable world events for real-time environmental intervention and embodied agent training.",
        "pdf_url": "https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/",
        "openalex_id": "",
        "citation_count": 0,
        "organizations": "Google DeepMind",
        "doc_type": "Technical Report",
    },
    {
        "id": "TR-MARBLE-2025",
        "title": "Marble: A Multimodal World Model",
        "published": "2025-11-12",
        "authors": "World Labs Team, Fei-Fei Li, Justin Johnson, Christoph Lassner, Ben Mildenhall",
        "category": "11.2 Explorable & Interactive 3D Worlds",
        "venue": "World Labs Technical Release",
        "keywords": "Marble, Spatial Intelligence, Persistent 3D Worlds, 3D Gaussian Splatting, Editable 3D Mesh",
        "has_code": False,
        "summary": "World Labs technical release introducing Marble, a frontier multimodal spatial world model that generates persistent, explorable, and downloadable 3D worlds (3D Gaussian Splats and meshes) from text prompts, images, videos, or rough 3D layouts. Unlike transient pixel-stream video simulators, Marble emphasizes persistent 3D spatial consistency and interactive editing for spatial intelligence applications.",
        "pdf_url": "https://www.worldlabs.ai/blog/marble-world-model",
        "openalex_id": "",
        "citation_count": 0,
        "organizations": "World Labs",
        "doc_type": "Technical Report",
    },
    {
        "id": "TR-OASIS-2024",
        "title": "Oasis: A Universe in a Transformer",
        "published": "2024-10-31",
        "authors": "Decart, Etched",
        "category": "7.2 Game Generation & Neural Game Engines",
        "venue": "Decart & Etched Technical Report",
        "keywords": "Oasis, Interactive Video Diffusion, Spatial-Temporal ViT, Diffusion Forcing, Real-Time Minecraft Simulation",
        "has_code": True,
        "summary": "Technical report by Decart and Etched presenting Oasis, an open-weight real-time interactive world model powered by a spatial-temporal Vision Transformer (DiT) trained with Diffusion Forcing and autoregressive frame generation. Oasis simulates playable open-world gameplay (Minecraft) frame-by-frame in real time conditioned on keyboard and mouse actions without any underlying traditional game engine.",
        "pdf_url": "https://oasis-model.github.io/",
        "openalex_id": "",
        "citation_count": 0,
        "organizations": "Decart; Etched",
        "doc_type": "Technical Report",
    },
]


def backup_originals():
    os.makedirs(BACKUP_DIR, exist_ok=True)
    for fn in ["kg_papers.csv", "kg_paper_orgs.csv", "kg_cites_edges.csv"]:
        src = os.path.join(ROOT, fn)
        dst = os.path.join(BACKUP_DIR, fn)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)
            print(f"[备份] {fn} -> backup_before_enrich/{fn}")


def fetch_missing_arxiv_papers(existing_ids: set) -> list:
    to_fetch = [aid for aid in NEW_ARXIV_META if aid not in existing_ids]
    if not to_fetch:
        return []
    print(f"[arXiv] 正在拉取 {len(to_fetch)} 篇遗漏标杆论文: {to_fetch}")
    client = arxiv.Client(page_size=10, delay_seconds=1.5, num_retries=3)
    search = arxiv.Search(id_list=to_fetch)
    rows = []
    for res in client.results(search):
        aid = res.get_short_id().split("v")[0]
        meta = NEW_ARXIV_META[aid]
        rows.append({
            "id": aid,
            "title": res.title.replace("\n", " ").strip(),
            "published": res.published.strftime("%Y-%m-%d"),
            "authors": ", ".join([a.name for a in res.authors]),
            "category": meta["category"],
            "venue": meta["venue"],
            "keywords": meta["keywords"],
            "has_code": meta["has_code"],
            "summary": res.summary.replace("\n", " ").strip(),
            "pdf_url": res.pdf_url,
            "openalex_id": "",
            "citation_count": 0,
            "organizations": "",
            "doc_type": "arXiv Paper",
        })
    print(f"[arXiv] 成功拉取 {len(rows)} 篇")
    return rows


def update_citations_via_s2(papers_df: pd.DataFrame, cites_df: pd.DataFrame, target_ids: list) -> tuple:
    """分批调用 Semantic Scholar 补齐新增论文和孤立论文的被引数与内部引用边"""
    arxiv_id_set = {x for x in papers_df["id"].tolist() if not x.startswith("TR-")}
    target_arxiv = [x for x in target_ids if x in arxiv_id_set]
    if not target_arxiv:
        return papers_df, cites_df

    print(f"[Semantic Scholar] 分批查询 {len(target_arxiv)} 篇论文的引文与被引数...")
    new_edges = []
    matched = 0

    for i in range(0, len(target_arxiv), 40):
        batch = target_arxiv[i : i + 40]
        s2_ids = [f"ARXIV:{aid}" for aid in batch]
        for attempt in range(3):
            try:
                resp = requests.post(
                    "https://api.semanticscholar.org/graph/v1/paper/batch",
                    params={"fields": "externalIds,citationCount,references.externalIds,citations.externalIds"},
                    json={"ids": s2_ids},
                    timeout=30,
                )
                if resp.status_code == 200:
                    for item in resp.json():
                        if not item or not item.get("externalIds"):
                            continue
                        src = item["externalIds"].get("ArXiv")
                        if not src or src not in arxiv_id_set:
                            continue
                        matched += 1
                        s2_cite = item.get("citationCount") or 0
                        idx = papers_df.index[papers_df["id"] == src]
                        cur_val = int(pd.to_numeric(papers_df.loc[idx, "citation_count"], errors="coerce").fillna(0).iloc[0])
                        papers_df.loc[idx, "citation_count"] = max(cur_val, s2_cite)

                        for ref in item.get("references") or []:
                            tgt = (ref.get("externalIds") or {}).get("ArXiv")
                            if tgt and tgt in arxiv_id_set and src != tgt:
                                new_edges.append({"source": src, "target": tgt, "relation": "CITES"})
                        for cit in item.get("citations") or []:
                            csrc = (cit.get("externalIds") or {}).get("ArXiv")
                            if csrc and csrc in arxiv_id_set and csrc != src:
                                new_edges.append({"source": csrc, "target": src, "relation": "CITES"})
                    break
                elif resp.status_code == 429:
                    time.sleep(3.0 * (attempt + 1))
                else:
                    print(f"  Batch {i} 状态码 {resp.status_code}，跳过")
                    break
            except Exception as e:
                print(f"  Batch {i} 请求异常: {e}")
                time.sleep(2.0)
        time.sleep(1.2)

    before_cnt = len(cites_df)
    if new_edges:
        cites_df = pd.concat([cites_df, pd.DataFrame(new_edges)], ignore_index=True).drop_duplicates(
            subset=["source", "target"]
        )
    print(f"[Semantic Scholar] 命中 {matched}/{len(target_arxiv)} 篇，新增内部引用边 {len(cites_df) - before_cnt} 条")
    return papers_df, cites_df


def normalize_and_backfill_orgs(papers_df: pd.DataFrame, org_df: pd.DataFrame) -> tuple:
    # 1. 对现有 kg_paper_orgs.csv 做企业名称归一化（去除国家后缀 & 合并分裂 ID）
    norm_rows = []
    for _, r in org_df.iterrows():
        oname = str(r["org_name"]).strip()
        if oname in EXISTING_ORG_NORMALIZATION:
            oid, cname, ctry, otype = EXISTING_ORG_NORMALIZATION[oname]
        else:
            oid = str(r["org_id"]).strip()
            cname = oname
            ctry = str(r["country"]).strip() if pd.notna(r["country"]) else ""
            otype = str(r["type"]).strip() if pd.notna(r["type"]) else ""
        norm_rows.append({
            "paper_id": str(r["paper_id"]).strip(),
            "org_id": oid,
            "org_name": cname,
            "country": ctry,
            "type": otype,
        })

    # 2. 注入全部补齐的机构映射
    valid_paper_ids = set(papers_df["id"].tolist())
    for pid, org_names in PAPER_ORG_BACKFILL.items():
        if pid not in valid_paper_ids:
            continue
        for cname in org_names:
            if cname not in ORG_REGISTRY:
                raise ValueError(f"未注册的机构名: {cname}")
            oid, ctry, otype = ORG_REGISTRY[cname]
            norm_rows.append({
                "paper_id": pid,
                "org_id": oid,
                "org_name": cname,
                "country": ctry,
                "type": otype,
            })

    final_orgs = pd.DataFrame(norm_rows).drop_duplicates(subset=["paper_id", "org_id"]).sort_values(
        by=["paper_id", "org_name"]
    ).reset_index(drop=True)

    # 3. 由最终规范化的机构表反写 kg_papers.csv["organizations"]，确保双表 100% 强一致
    org_map = (
        final_orgs.groupby("paper_id")["org_name"]
        .apply(lambda s: "; ".join(sorted(set(s))))
        .to_dict()
    )
    papers_df["organizations"] = papers_df["id"].map(org_map).fillna("")
    return papers_df, final_orgs


def generate_core_candidates(papers_df: pd.DataFrame, cites_df: pd.DataFrame):
    """生成 Top 45 核心模型精抽候选表，供下一阶段正文深抽使用"""
    must_include = {
        "TR-SORA-2024", "TR-GENIE2-2024", "TR-GENIE3-2025", "TR-MARBLE-2025", "TR-OASIS-2024",
        "1803.10122", "1912.01603", "2010.02193", "2301.04104", "2509.24527",  # World Models & Dreamer 1/2/3/4
        "2301.08243", "2404.08471", "2506.09985", "2603.14482",  # JEPA 家族
        "2402.15391", "2408.14837", "2405.12399", "2506.18701", "2604.08995",  # Genie / GameNGen / DIAMOND / Matrix-Game
        "2501.03575", "2511.00062",  # NVIDIA Cosmos
        "2309.17080", "2503.20523", "2309.09777", "2403.06845",  # GAIA-1/2 & DriveDreamer-1/2
        "2310.06114", "2308.01898",  # 双 UniSim（消歧重点）
        "2507.21809", "2503.18945",  # HunyuanWorld 1.0 & Aether
        "2311.15127", "2503.20314", "2408.06072", "2412.03603",  # 核心视频基座 SVD / Wan / CogVideoX / HunyuanVideo
        "2504.00983", "2311.17982",  # 核心评测基准 WorldScore & VBench
    }
    in_deg = cites_df["target"].value_counts().to_dict()
    df = papers_df.copy()
    df["in_degree"] = df["id"].map(in_deg).fillna(0).astype(int)
    df["citation_count"] = pd.to_numeric(df["citation_count"], errors="coerce").fillna(0).astype(int)
    df["is_landmark"] = df["id"].isin(must_include)

    # 排除综述类，按 标杆优先 -> 内部入度 -> 外部被引 排序取 Top 45
    non_survey = df[~df["category"].str.startswith("1. Surveys", na=False)].copy()
    core = non_survey.sort_values(
        by=["is_landmark", "in_degree", "citation_count"], ascending=[False, False, False]
    ).head(45)

    cols = ["id", "doc_type", "title", "published", "category", "organizations", "citation_count", "in_degree", "is_landmark", "pdf_url"]
    out_path = os.path.join(ROOT, "core_candidates_top45.csv")
    core[cols].to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"[候选集] 已生成 Top 45 核心模型精抽清单 -> core_candidates_top45.csv")


def main():
    backup_originals()

    papers_df = pd.read_csv(os.path.join(ROOT, "kg_papers.csv"), dtype={"id": str, "openalex_id": str})
    org_df = pd.read_csv(os.path.join(ROOT, "kg_paper_orgs.csv"), dtype={"paper_id": str, "org_id": str})
    cites_df = pd.read_csv(os.path.join(ROOT, "kg_cites_edges.csv"), dtype={"source": str, "target": str})

    if "doc_type" not in papers_df.columns:
        papers_df["doc_type"] = papers_df["id"].apply(lambda x: "Technical Report" if x.startswith("TR-") else "arXiv Paper")

    existing_ids = set(papers_df["id"].tolist())

    # Step 1: 补齐 3 篇遗漏 arXiv 标杆论文
    new_arxiv_rows = fetch_missing_arxiv_papers(existing_ids)

    # Step 2: 补齐 5 篇官方技术报告
    new_tr_rows = [r for r in OFFICIAL_TECH_REPORTS if r["id"] not in existing_ids]

    if new_arxiv_rows or new_tr_rows:
        papers_df = pd.concat([papers_df, pd.DataFrame(new_arxiv_rows + new_tr_rows)], ignore_index=True)
        papers_df = papers_df.drop_duplicates(subset=["id"]).reset_index(drop=True)
        print(f"[主表更新] 新增 {len(new_arxiv_rows)} 篇 arXiv 论文 + {len(new_tr_rows)} 篇官方技术报告，当前共 {len(papers_df)} 条")

    # Step 3: 补齐新增 arXiv 论文 & 此前孤立论文的 Semantic Scholar 引文边
    connected = set(cites_df["source"]) | set(cites_df["target"])
    iso_ids = [aid for aid in papers_df["id"].tolist() if (not aid.startswith("TR-")) and (aid not in connected)]
    s2_targets = sorted(set(iso_ids) | set(NEW_ARXIV_META.keys()))
    papers_df, cites_df = update_citations_via_s2(papers_df, cites_df, s2_targets)

    # Step 4: 机构归一化与 100% 补齐
    papers_df, final_orgs = normalize_and_backfill_orgs(papers_df, org_df)

    # Step 5: 清理 citation_count 为整数并保存
    papers_df["citation_count"] = pd.to_numeric(papers_df["citation_count"], errors="coerce").fillna(0).astype(int)
    papers_df.to_csv(os.path.join(ROOT, "kg_papers.csv"), index=False, encoding="utf-8-sig")
    final_orgs.to_csv(os.path.join(ROOT, "kg_paper_orgs.csv"), index=False, encoding="utf-8-sig")
    cites_df.to_csv(os.path.join(ROOT, "kg_cites_edges.csv"), index=False, encoding="utf-8-sig")

    # Step 6: 生成 Top 45 核心模型精抽候选清单
    generate_core_candidates(papers_df, cites_df)

    # 打印终检摘要
    org_covered = set(final_orgs["paper_id"]) & set(papers_df["id"])
    conn_final = (set(cites_df["source"]) | set(cites_df["target"])) & set(papers_df["id"])
    print("=" * 60)
    print(f"最终主表 kg_papers.csv      : {len(papers_df)} 条 (arXiv论文={(papers_df['doc_type']=='arXiv Paper').sum()}, 技术报告={(papers_df['doc_type']=='Technical Report').sum()})")
    print(f"最终机构边 kg_paper_orgs.csv : {len(final_orgs)} 条 | 覆盖 {len(org_covered)}/{len(papers_df)} ({len(org_covered)/len(papers_df)*100:.1f}%) | 唯一机构 {final_orgs['org_name'].nunique()} 个")
    print(f"最终引文边 kg_cites_edges.csv: {len(cites_df)} 条 | 连通文献 {len(conn_final)}/{len(papers_df)} 篇")
    print("=" * 60)


if __name__ == "__main__":
    main()
