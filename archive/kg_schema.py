"""
世界模型关系知识图谱 — 统一 Pydantic Schema、受控词表、同义词归一化与同名消歧规则
同时供“工序 A（328 篇摘要轻抽）”与“工序 B（Top 45 正文精抽）”复用。
"""

import re
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 1. 受控词表类型定义（直接驱动 Gemini Structured Outputs JSON Schema）
# ---------------------------------------------------------------------------
PaperRole = Literal[
    "WorldModel",
    "VideoFoundationModel",
    "Benchmark",
    "Dataset",
    "Survey",
    "MethodOrTheory",
]

ParadigmType = Literal[
    "MBRL / Latent Dynamics",
    "Video Generation / World Simulator",
    "Interactive Environment / Game Engine",
    "Latent Prediction (JEPA)",
    "Persistent 3D / 4D World",
    "Multimodal / Language World Model",
    "Physics / Scientific World Model",
    "Not Applicable",
]

ApplicationDomainType = Literal[
    "General World Simulation",
    "Autonomous Driving",
    "Embodied AI & Robotics",
    "Interactive Gaming & 3D/4D Worlds",
    "Reinforcement Learning & Control",
    "Weather & Scientific Simulation",
    "LLM Agent & Reasoning",
]

OpenStatusType = Literal[
    "Open-Weight",
    "Open-Code-Only",
    "Closed-Source",
    "Unknown",
]

ActionControlType = Literal[
    "Explicit Physical Action",
    "Keyboard / Mouse / Game Action",
    "Latent Action",
    "Camera Trajectory",
    "Vehicle Ego-Dynamics / Layout",
    "Text / High-Level Prompt Only",
    "None",
]

TechCategoryType = Literal[
    "Backbone",
    "Tokenizer",
    "Dynamics",
    "ActionModule",
    "3DRepresentation",
    "TrainingStrategy",
    "Efficiency",
]

ModelRelationType = Literal[
    "EVOLVES_FROM",
    "INSPIRED_BY",
    "BASED_ON",
    "OUTPERFORMS",
    "COMPARED_WITH",
]


class ArchitectureTech(BaseModel):
    name: str = Field(
        description=(
            "Canonical architecture or technique explicitly used by THIS model itself (never emit category labels like 'TrainingStrategy' or example names not used in the paper). "
            "Prefer canonical names when applicable: DiT (Diffusion Transformer), 3D U-Net / Video U-Net, "
            "Latent Diffusion Model, Flow Matching, RSSM, JEPA, Autoregressive Transformer, Diffusion Forcing, "
            "3D Gaussian Splatting (3DGS), Spatio-Temporal VAE / Tokenizer, VQ-VAE / Discrete Tokenizer, "
            "Latent Action Model (LAM), NeRF / Neural Field, VLM / LLM Backbone, Graph Neural Network (GNN), "
            "3D Occupancy Network, World-Action Model (WAM), KV Cache / Feature Caching, Distillation / Speculative Decoding."
        )
    )
    category: TechCategoryType = Field(description="Functional category of this technical component.")
    role: str = Field(
        description="Short role phrase (2-4 English words), e.g. 'video_generator', 'latent_dynamics', 'spatial_tokenizer'."
    )


class ModelRelation(BaseModel):
    relation_type: ModelRelationType = Field(
        description=(
            "Relationship from THIS paper's model to target_model: "
            "EVOLVES_FROM (direct next version of same family, e.g. GAIA-2 -> GAIA-1, V-JEPA 2 -> V-JEPA), "
            "BASED_ON (built/finetuned upon a pretrained backbone, e.g. based on Stable Diffusion / Wan), "
            "INSPIRED_BY (conceptual inheritance across families), "
            "OUTPERFORMS (explicitly states better performance than target_model), "
            "COMPARED_WITH (explicitly benchmarked against target_model)."
        )
    )
    target_model: str = Field(
        description="Specific named model or baseline referenced in the abstract (never generic terms like 'prior methods')."
    )
    evidence: str = Field(
        description="Short verbatim English quote from the input abstract supporting this relationship."
    )
    benchmark_or_context: Optional[str] = Field(
        default=None,
        description="Benchmark, dataset, or dimension where the relation applies (e.g. 'Atari 100k', 'real-robot grasping').",
    )


class PaperAbstractExtraction(BaseModel):
    paper_role: PaperRole = Field(
        description=(
            "Primary role of this publication: "
            "'WorldModel' (proposes a world model or interactive world simulator), "
            "'VideoFoundationModel' (general text/image-to-video foundation backbone such as SVD, Wan, CogVideoX, HunyuanVideo), "
            "'Benchmark' (evaluation benchmark/suite such as VBench, WorldScore, WorldLens), "
            "'Dataset' (primarily introduces a dataset such as OmniWorld), "
            "'Survey' (literature survey, review, or position paper), "
            "'MethodOrTheory' (acceleration/caching/distillation plugin, training technique, or theoretical analysis paper)."
        )
    )
    entity_name: str = Field(
        description=(
            "Short canonical name of the model, benchmark, dataset, or method introduced by this paper "
            "(e.g., 'GAIA-2', 'DreamerV3', 'V-JEPA 2', 'WorldScore', 'Self Forcing'). "
            "Return empty string '' if this is a survey or introduces no distinct named system."
        )
    )
    entity_aliases: List[str] = Field(
        default_factory=list,
        description="Short aliases or acronyms explicitly mentioned in the title/abstract (e.g. ['SVD'], ['LWM']).",
    )
    paradigm: ParadigmType = Field(
        description="Core technical paradigm of the model; use 'Not Applicable' for pure surveys/benchmarks."
    )
    application_domains: List[ApplicationDomainType] = Field(
        default_factory=list,
        description="1 to 3 primary application domains for this paper.",
    )
    open_status: OpenStatusType = Field(
        description=(
            "Release openness inferred from abstract + has_code flag: "
            "'Open-Weight' if weights/models are explicitly released, "
            "'Open-Code-Only' if only code is released or has_code=True without weights mention, "
            "'Closed-Source' if explicitly proprietary/closed (e.g. Sora, Genie 2/3, GAIA-2), "
            "'Unknown' otherwise."
        )
    )
    param_scale: Optional[str] = Field(
        default=None,
        description="Explicit parameter count mentioned in abstract (e.g. '8.4B', '11B', '1.3B / 14B'), else null.",
    )
    input_modalities: List[str] = Field(
        default_factory=list,
        description="Input modalities, choosing from: Text, Image, Video, Multi-View Video, Action, Camera Trajectory, 3D Layout / Map, LiDAR / Point Cloud, Proprioception, Audio, State Vector.",
    )
    output_modalities: List[str] = Field(
        default_factory=list,
        description="Output modalities, choosing from: Video, Multi-View Video, Latent State, 3D Mesh / 3DGS, 4D Occupancy / Scene, Action / Policy, Depth / Geometry, LiDAR, Reward / Value, Text.",
    )
    action_control: ActionControlType = Field(
        description="How actions or controls steer the world model; use 'None' if non-interactive or not applicable."
    )
    architecture_components: List[ArchitectureTech] = Field(
        default_factory=list,
        description="Up to 5 core architectural/technical components explicitly described in the title/abstract/keywords.",
    )
    datasets_mentioned: List[str] = Field(
        default_factory=list,
        description="Specific named datasets explicitly mentioned in the abstract (e.g., 'nuScenes', 'Open X-Embodiment', 'Atari 100k', 'Minecraft', 'Ego4D').",
    )
    benchmarks_mentioned: List[str] = Field(
        default_factory=list,
        description="Specific named evaluation benchmarks explicitly mentioned in the abstract (e.g., 'WorldScore', 'VBench', 'DMControl', 'Navsim', 'Atari 100k').",
    )
    model_relations: List[ModelRelation] = Field(
        default_factory=list,
        description="Explicit model-to-model relationships stated in the abstract ONLY. Never guess or hallucinate unstated baselines.",
    )
    one_line_summary_zh: str = Field(
        description="One concise Chinese sentence (<= 45 Chinese characters) summarizing this paper's core contribution."
    )


class DatasetUsage(BaseModel):
    dataset_name: str = Field(
        description="Specific named dataset (e.g. 'nuScenes', 'Open X-Embodiment', 'Atari 100k', 'Something-Something V2', 'Ego4D')."
    )
    stage: Literal["pretrain", "post-train", "finetune", "evaluation", "unspecified"] = Field(
        default="unspecified",
        description="Training or evaluation stage where this dataset is used.",
    )


class BenchmarkResult(BaseModel):
    benchmark: str = Field(
        description="Specific named benchmark or evaluation suite (e.g. 'WorldScore', 'VBench', 'Atari 100k', 'DMControl', 'Navsim', 'nuScenes', 'Ego4D')."
    )
    metric: Optional[str] = Field(
        default=None,
        description="Exact evaluation metric name (e.g. 'FVD', 'FID', 'Mean HNS', 'Top-1 Accuracy', 'WorldScore-Static').",
    )
    score: Optional[str] = Field(
        default=None,
        description="Reported numeric score or percentage for this model (e.g. '84.2%', '114.5', '77.7').",
    )
    setting: Optional[str] = Field(
        default=None,
        description="Evaluation setting if specified (e.g. 'zero-shot', '100k steps', 'linear probe').",
    )


class PaperFullTextExtraction(BaseModel):
    paper_role: PaperRole = Field(
        description=(
            "Primary role of this publication: 'WorldModel', 'VideoFoundationModel', 'Benchmark', 'Dataset', 'Survey', or 'MethodOrTheory'."
        )
    )
    entity_name: str = Field(
        description="Short canonical name of the model, benchmark, or method introduced (e.g. 'GAIA-2', 'NVIDIA Cosmos', 'V-JEPA 2')."
    )
    entity_aliases: List[str] = Field(
        default_factory=list,
        description="Aliases or acronyms explicitly used in the full text (e.g. ['SVD'], ['Cosmos-Predict2.5']).",
    )
    paradigm: ParadigmType = Field(description="Core technical paradigm of the model.")
    application_domains: List[ApplicationDomainType] = Field(
        default_factory=list,
        description="1 to 3 primary application domains.",
    )
    open_status: OpenStatusType = Field(
        description="Release openness verified from full text and code/weight links."
    )
    param_scale: Optional[str] = Field(
        default=None,
        description="Exact parameter count(s) from the architecture/model section (e.g. '8.4B (WM) + 285M (Tokenizer)', '1.3B / 14B', '11B').",
    )
    resolution_fps: Optional[str] = Field(
        default=None,
        description="Output resolution, frame rate, or multi-view config if reported (e.g. '720p @ 24fps', '448x960 x 5 cameras').",
    )
    input_modalities: List[str] = Field(
        default_factory=list,
        description="Input modalities: Text, Image, Video, Multi-View Video, Action, Camera Trajectory, 3D Layout / Map, LiDAR / Point Cloud, Proprioception, Audio, State Vector.",
    )
    output_modalities: List[str] = Field(
        default_factory=list,
        description="Output modalities: Video, Multi-View Video, Latent State, 3D Mesh / 3DGS, 4D Occupancy / Scene, Action / Policy, Depth / Geometry, LiDAR, Reward / Value, Text.",
    )
    action_control: ActionControlType = Field(
        description="Primary action/control mechanism steering future predictions."
    )
    architecture_components: List[ArchitectureTech] = Field(
        default_factory=list,
        description="Up to 8 core architectural/technical components verified from the Method/Architecture section.",
    )
    datasets_used: List[DatasetUsage] = Field(
        default_factory=list,
        description="Specific named datasets used for training or evaluation in the paper (up to 15).",
    )
    evaluations: List[BenchmarkResult] = Field(
        default_factory=list,
        description="Key quantitative evaluation results from Experiments/Results tables (up to 15).",
    )
    model_relations: List[ModelRelation] = Field(
        default_factory=list,
        description=(
            "Up to 20 explicit model-to-model relationships from Intro, Related Work, Method, and Experiments. "
            "ONLY emit concrete NAMED models (e.g., 'DreamerV2', 'Sora', 'CogVideoX', 'SVD', 'MuZero', 'RT-2'). "
            "NEVER emit generic descriptions like 'prior methods', 'baselines', 'SOTA models', or 'humans'."
        ),
    )
    key_innovations_zh: List[str] = Field(
        default_factory=list,
        description="2 to 3 concise Chinese bullet points summarizing core architectural innovations and experimental takeaways.",
    )
    one_line_summary_zh: str = Field(
        description="One concise Chinese sentence (<= 50 Chinese characters) summarizing this work."
    )


# ---------------------------------------------------------------------------
# 2. 实体消歧与后处理规范化词典（知识融合规则）
# ---------------------------------------------------------------------------
# 同名异义消歧覆盖表（核心亮点案例：3 个同名 UniSim 与经典无冒号标题模型）
HOMONYM_ENTITY_OVERRIDES = {
    "2308.01898": "UniSim (Waabi, AD)",
    "2310.06114": "UniSim (DeepMind, Robotics)",
    "2506.03157": "UniSim (Time-Coarsened)",
    "1803.10122": "World Models (Ha & Schmidhuber)",
    "1912.01603": "Dreamer",
    "2010.02193": "DreamerV2",
    "2301.04104": "DreamerV3",
    "2509.24527": "Dreamer 4",
    "1811.04551": "PlaNet",
    "2301.08243": "I-JEPA",
    "2404.08471": "V-JEPA",
    "2506.09985": "V-JEPA 2",
    "2603.14482": "V-JEPA 2.1",
    "2405.12399": "DIAMOND",
    "2408.14837": "GameNGen",
    "2501.03575": "NVIDIA Cosmos",
    "2511.00062": "Cosmos-Predict2.5",
    "TR-SORA-2024": "Sora",
    "TR-GENIE2-2024": "Genie 2",
    "TR-GENIE3-2025": "Genie 3",
    "TR-MARBLE-2025": "Marble",
    "TR-OASIS-2024": "Oasis",
}

# 核心架构同义词归一化表（小写匹配 -> 标准规范名）
TECH_CANONICAL_MAP = {
    "dit": "DiT (Diffusion Transformer)",
    "diffusion transformer": "DiT (Diffusion Transformer)",
    "diffusion transformers": "DiT (Diffusion Transformer)",
    "spatio-temporal diffusion transformer": "DiT (Diffusion Transformer)",
    "spatial-temporal diffusion transformer": "DiT (Diffusion Transformer)",
    "dit (diffusion transformer)": "DiT (Diffusion Transformer)",
    "ldm": "Latent Diffusion Model",
    "latent diffusion": "Latent Diffusion Model",
    "latent diffusion model": "Latent Diffusion Model",
    "latent video diffusion": "Latent Diffusion Model",
    "latent video diffusion model": "Latent Diffusion Model",
    "video diffusion": "Video Diffusion Model",
    "video diffusion model": "Video Diffusion Model",
    "diffusion model": "Diffusion Model",
    "flow matching": "Flow Matching",
    "rectified flow": "Flow Matching",
    "rssm": "RSSM",
    "recurrent state-space model": "RSSM",
    "recurrent state-space model (rssm)": "RSSM",
    "recurrent state space model": "RSSM",
    "3d u-net": "3D U-Net / Video U-Net",
    "video u-net": "3D U-Net / Video U-Net",
    "u-net": "U-Net",
    "vit": "Vision Transformer (ViT)",
    "vision transformer": "Vision Transformer (ViT)",
    "vision transformer (vit)": "Vision Transformer (ViT)",
    "jepa": "JEPA",
    "joint-embedding predictive architecture": "JEPA",
    "joint embedding predictive architecture": "JEPA",
    "3dgs": "3D Gaussian Splatting (3DGS)",
    "gaussian splatting": "3D Gaussian Splatting (3DGS)",
    "3d gaussian splatting": "3D Gaussian Splatting (3DGS)",
    "3d gaussian splatting (3dgs)": "3D Gaussian Splatting (3DGS)",
    "4dgs": "4D Gaussian Splatting (4DGS)",
    "4d gaussian splatting": "4D Gaussian Splatting (4DGS)",
    "vae": "Spatio-Temporal VAE / Tokenizer",
    "3d vae": "Spatio-Temporal VAE / Tokenizer",
    "video vae": "Spatio-Temporal VAE / Tokenizer",
    "video tokenizer": "Spatio-Temporal VAE / Tokenizer",
    "spatio-temporal vae": "Spatio-Temporal VAE / Tokenizer",
    "spatio-temporal vae / tokenizer": "Spatio-Temporal VAE / Tokenizer",
    "vq-vae": "VQ-VAE / Discrete Tokenizer",
    "vqvae": "VQ-VAE / Discrete Tokenizer",
    "discrete tokenizer": "VQ-VAE / Discrete Tokenizer",
    "lam": "Latent Action Model (LAM)",
    "latent action model": "Latent Action Model (LAM)",
    "latent action model (lam)": "Latent Action Model (LAM)",
    "diffusion forcing": "Diffusion Forcing",
    "autoregressive transformer": "Autoregressive Transformer",
    "autoregressive video diffusion": "Autoregressive Diffusion",
    "autoregressive diffusion": "Autoregressive Diffusion",
    "nerf": "NeRF / Neural Field",
    "neural radiance field": "NeRF / Neural Field",
    "neural radiance field (nerf)": "NeRF / Neural Field",
    "neural radiance field (nerf) / neural field": "NeRF / Neural Field",
    "neural field": "NeRF / Neural Field",
    "nerf / neural field": "NeRF / Neural Field",
    "latent dynamics": "Latent Dynamics Model",
    "latent dynamics model": "Latent Dynamics Model",
    "gnn": "Graph Neural Network (GNN)",
    "graph neural network": "Graph Neural Network (GNN)",
    "graph neural network (gnn)": "Graph Neural Network (GNN)",
    "vlm": "VLM / LLM Backbone",
    "llm": "VLM / LLM Backbone",
    "vlm / llm backbone": "VLM / LLM Backbone",
    "mllm": "VLM / LLM Backbone",
    "3d occupancy": "3D Occupancy Network",
    "3d occupancy network": "3D Occupancy Network",
    "kv cache": "KV Cache / Feature Caching",
    "feature caching": "KV Cache / Feature Caching",
    "kv cache / feature caching": "KV Cache / Feature Caching",
    "distillation": "Distillation / Speculative Decoding",
    "step distillation": "Distillation / Speculative Decoding",
    "speculative decoding": "Distillation / Speculative Decoding",
    "distillation / speculative decoding": "Distillation / Speculative Decoding",
    "world-action model": "World-Action Model (WAM)",
    "world-action model (wam)": "World-Action Model (WAM)",
    "wam": "World-Action Model (WAM)",
}

# 常见数据集/基准别名归一化
DATASET_BENCHMARK_CANONICAL = {
    "nuscenes": "nuScenes",
    "nuplan": "nuPlan",
    "navsim": "Navsim",
    "waymo": "Waymo Open Dataset",
    "waymo open dataset": "Waymo Open Dataset",
    "atari": "Atari 100k",
    "atari 100k": "Atari 100k",
    "atari100k": "Atari 100k",
    "dmcontrol": "DMControl",
    "deepmind control suite": "DMControl",
    "minecraft": "Minecraft",
    "ego4d": "Ego4D",
    "epic-kitchens": "EPIC-KITCHENS",
    "epic-kitchens-100": "EPIC-KITCHENS",
    "ssv2": "Something-Something V2",
    "something-something v2": "Something-Something V2",
    "something-something-v2": "Something-Something V2",
    "kinetics": "Kinetics",
    "kinetics-400": "Kinetics-400",
    "open x-embodiment": "Open X-Embodiment",
    "oxe": "Open X-Embodiment",
    "calvin": "CALVIN",
    "libero": "LIBERO",
    "bridge": "BridgeData",
    "bridgedata v2": "BridgeData V2",
    "vbench": "VBench",
    "worldscore": "WorldScore",
    "worldlens": "WorldLens",
    "era5": "ERA5",
    "weatherbench 2": "WeatherBench 2",
}


def canonicalize_tech(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name or "").strip())
    if not cleaned:
        return ""
    return TECH_CANONICAL_MAP.get(cleaned.lower(), cleaned)


def canonicalize_dataset_or_benchmark(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name or "").strip())
    if not cleaned:
        return ""
    return DATASET_BENCHMARK_CANONICAL.get(cleaned.lower(), cleaned)


def fallback_domain_from_category(category: str) -> str:
    """当摘要未明确写出应用领域时，根据 Awesome-World-Models 人工分类兜底映射。"""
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


# ---------------------------------------------------------------------------
# 3. 跨模型关系清洗：过滤泛化描述目标 & 别名对齐
# ---------------------------------------------------------------------------
GENERIC_TARGET_EXACT = {
    "humans", "human", "human players", "prior work", "previous work",
    "prior methods", "previous methods", "existing methods", "existing models",
    "baseline", "baselines", "baseline methods", "state-of-the-art",
    "state-of-the-art methods", "sota", "sota methods", "specialized methods",
    "traditional methods", "conventional methods", "other models", "competitors",
    "current methods", "diffusion based world models", "draft-only generation",
    "operational deterministic systems",
}

GENERIC_TARGET_SUBSTRINGS = [
    "previous ", "prior ", "existing ", "baseline ", "baselines",
    "state-of-the-art", "specialized methods", "end-to-end planners",
    "monolithic ", "model-free ", "approaches", "algorithms", "methods that",
]

MODEL_ALIAS_CANONICAL = {
    "svd": "Stable Video Diffusion",
    "stable video diffusion": "Stable Video Diffusion",
    "lwm": "Large World Model",
    "gaia1": "GAIA-1",
    "gaia 1": "GAIA-1",
    "gaia2": "GAIA-2",
    "gaia 2": "GAIA-2",
    "cosmos": "NVIDIA Cosmos",
    "cosmos-1": "NVIDIA Cosmos",
    "cosmos wfm": "NVIDIA Cosmos",
    "cosmos-predict2": "Cosmos-Predict2.5",
    "openai sora": "Sora",
    "sora": "Sora",
    "genie 1": "Genie",
    "genie1": "Genie",
    "dreamer v1": "Dreamer",
    "dreamerv1": "Dreamer",
    "dreamer-v2": "DreamerV2",
    "dreamer v2": "DreamerV2",
    "dreamer-v3": "DreamerV3",
    "dreamer v3": "DreamerV3",
    "dreamer 3": "DreamerV3",
    "dreamer v4": "Dreamer 4",
    "dreamerv4": "Dreamer 4",
    "self-forcing": "Self Forcing",
    "self forcing": "Self Forcing",
    "wan 2.1": "Wan",
    "wan2.1": "Wan",
    "wan2.1 14b": "Wan",
    "wan2.1-t2v-1.3b-480p": "Wan",
    "wan2.1-t2v-14b-480p": "Wan",
    "wan2.1-t2v-14b-720p": "Wan",
    "cogvideox-5b-i2v": "CogVideoX",
    "cogvideox-2b": "CogVideoX",
    "cogvideox-5b": "CogVideoX",
    "opensora v1.2": "Open-Sora",
    "open-sora 1.2": "Open-Sora",
    "vjepa-2 ac": "V-JEPA 2",
    "v-jepaa 2-ac": "V-JEPA 2",
    "v-jepa 2-ac": "V-JEPA 2",
    "pika": "PikaLabs",
    "gen-3": "Runway Gen-3",
    "hunyuanworld": "HunyuanWorld 1.0",
    "hy-world 1.0": "HunyuanWorld 1.0",
    "world models": "World Models (Ha & Schmidhuber)",
    "ha & schmidhuber": "World Models (Ha & Schmidhuber)",
    "runway gen-3 alpha": "Runway Gen-3",
    "unisim (waabi)": "UniSim (Waabi, AD)",
    "unisim (deepmind)": "UniSim (DeepMind, Robotics)",
}


def is_generic_target_model(name: str) -> bool:
    t = re.sub(r"\s+", " ", str(name or "").strip()).lower()
    if not t or len(t) <= 1 or len(t) > 65:
        return True
    if t in GENERIC_TARGET_EXACT:
        return True
    return any(sub in t for sub in GENERIC_TARGET_SUBSTRINGS)


def canonicalize_target_model_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(name or "").strip())
    if not cleaned:
        return ""
    return MODEL_ALIAS_CANONICAL.get(cleaned.lower(), cleaned)
