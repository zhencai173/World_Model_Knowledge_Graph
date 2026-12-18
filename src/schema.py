"""
世界模型知识图谱 v2 — 统一 Pydantic Schema 定义

设计原则：
1. 用 4 个正交技术轴替代单一模糊的 paradigm，便于按时间统计演进趋势（均允许 Unknown 防猜测）。
2. 新增思想脉络层：Challenge（痛点）、CoreIdea（核心思想）、IdeaShift（思想转向）。
3. 强制“证据先行（evidence_quote）+ 允许返回空列表”，配合后处理原文子串校验，杜绝模型瞎编。
4. 分级抽取：Stage 1 轻抽（仅摘要）不强求深层思想转向；Stage 2 深抽（Top45 全文）精细抽取思想脉络与实验指标。
"""

from typing import List, Literal, Optional
from pydantic import BaseModel, Field

PaperRole = Literal[
    "WorldModel",
    "VideoFoundationModel",
    "Benchmark",
    "Dataset",
    "Survey",
    "MethodOrTheory",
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

# 4 个正交思想坐标轴（全量摘要不明确时必须选 Unknown，禁止猜测）
RepresentationSpaceType = Literal[
    "Latent",
    "Pixel / Video",
    "Discrete Token",
    "Explicit 3D / 4D",
    "Symbolic / Language",
    "Hybrid",
    "Unknown",
    "Not Applicable",
]

DynamicsMechanismType = Literal[
    "SSM / RSSM",
    "Autoregressive",
    "Diffusion / Flow",
    "AR + Diffusion Hybrid",
    "JEPA (Non-Generative)",
    "Deterministic / MLP",
    "Unknown",
    "Not Applicable",
]

InteractionModeType = Literal[
    "Passive Prediction",
    "Action-Conditioned",
    "Policy-Coupled (MBRL/Planning)",
    "Camera / Trajectory-Navigable",
    "Unknown",
    "Not Applicable",
]

DataSupervisionType = Literal[
    "Online Env Interaction",
    "Labeled Action Trajectories",
    "Action-Free Video / Internet Data",
    "Multi-View / 3D-4D Scans",
    "Mixed",
    "Unknown",
    "Not Applicable",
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

ChallengeType = Literal[
    "Pixel Reconstruction Redundancy",
    "Long-Horizon Error Accumulation",
    "Lack of Action Controllability",
    "3D Spatial & Geometric Inconsistency",
    "Physical Law Violation",
    "Scarcity of Action-Labeled Data",
    "Real-Time Inference Bottleneck",
    "Sample Inefficiency in Online RL",
    "Cross-Embodiment / Domain Generalization",
    "Unified Evaluation Absence",
]

CoreIdeaType = Literal[
    "Latent Space Imagination & Planning",
    "Non-Generative Embedding Prediction (JEPA)",
    "Discrete Tokenized World Modeling",
    "Video Generation as World Simulation",
    "Action-Conditioned Interactive Rollout",
    "Unsupervised Latent Action Discovery",
    "Autoregressive + Diffusion Hybrid",
    "Persistent Explicit 3D/4D Scene Grounding",
    "Offline Pretraining Replacing Online RL",
    "Real-Time Causal Streaming & Distillation",
    "Decoupled Dynamics & Rendering",
    "LLM / VLM Semantic World Reasoning",
]


class ArchitectureTech(BaseModel):
    name: str = Field(description="Canonical architecture or technique explicitly used by this model.")
    category: TechCategoryType
    role: str = Field(description="Short 2-4 word functional role, e.g. 'video_generator'.")


class ModelRelation(BaseModel):
    relation_type: ModelRelationType
    target_model: str = Field(description="Specific named model only; never generic terms like 'prior methods'.")
    evidence_quote: str = Field(description="Verbatim English quote from the input text supporting this relation.")
    benchmark_or_context: Optional[str] = Field(default=None)


class GroundedChallenge(BaseModel):
    challenge: ChallengeType
    detail_zh: str = Field(description="One short Chinese phrase explaining the specific limitation addressed.")
    evidence_quote: str = Field(description="Verbatim English quote from the input text stating this problem/challenge.")


class GroundedCoreIdea(BaseModel):
    idea: CoreIdeaType
    how_applied_zh: str = Field(description="One short Chinese phrase explaining how this paper applies the idea.")
    evidence_quote: str = Field(description="Verbatim English quote from the input text supporting this core idea.")


class GroundedIdeaShift(BaseModel):
    from_idea: CoreIdeaType = Field(description="Older paradigm/idea explicitly critiqued or replaced in the text.")
    to_idea: CoreIdeaType = Field(description="Newer idea adopted by this paper to replace/improve upon from_idea.")
    shift_reason_zh: str = Field(description="One concise Chinese sentence explaining why the shift happens.")
    evidence_quote: str = Field(description="Verbatim English quote explicitly contrasting the old approach and the new idea.")


class DatasetUsage(BaseModel):
    dataset_name: str
    stage: Literal["pretrain", "post-train", "finetune", "evaluation", "unspecified"] = "unspecified"


class BenchmarkResult(BaseModel):
    benchmark: str
    metric: Optional[str] = None
    score: Optional[str] = None
    setting: Optional[str] = None


PAPER_ROLE_DESC = (
    "Primary role of this publication (choose carefully): "
    "'WorldModel' = proposes a world model, interactive world simulator, latent dynamics model for RL/control/planning "
    "(e.g., Dreamer, TD-MPC, PlaNet, TransDreamer, DART, STORM, MuZero, EfficientZero, JEPA, Genie, GAIA, DriveDreamer, Oasis, Marble, Cosmos, HunyuanWorld); "
    "'VideoFoundationModel' = general text/image-to-video foundation generator WITHOUT explicit action/planning/world-dynamics control "
    "(e.g., Stable Video Diffusion, Video Diffusion Models, Imagen Video, Make-A-Video, CogVideo, CogVideoX, Open-Sora, HunyuanVideo, Wan, VideoPoet, LTX-Video); "
    "'Benchmark' = introduces an evaluation benchmark/suite (e.g., VBench, WorldScore, PhyWorldBench); "
    "'Dataset' = primarily introduces a dataset; "
    "'Survey' = literature review, survey, or position paper; "
    "'MethodOrTheory' = ONLY auxiliary plugins/techniques (KV cache, distillation, acceleration, loss/reward function, theory study) "
    "that do NOT introduce a full world model or video foundation model."
)


class PaperLightExtraction(BaseModel):
    """Stage 1: 全量摘要轻抽（只抽原文明确出现的事实，严禁脑补深层思想）"""

    paper_role: PaperRole = Field(description=PAPER_ROLE_DESC)
    entity_name: str = Field(description="Short canonical model/benchmark/dataset name; '' for surveys.")
    entity_aliases: List[str] = Field(default_factory=list)
    open_status: OpenStatusType
    param_scale: Optional[str] = None
    application_domains: List[ApplicationDomainType] = Field(default_factory=list)

    # 4 个正交思想轴（摘要未明确说明时务必选 Unknown）
    representation_space: RepresentationSpaceType
    dynamics_mechanism: DynamicsMechanismType
    interaction_mode: InteractionModeType
    data_supervision: DataSupervisionType

    architecture_components: List[ArchitectureTech] = Field(default_factory=list)
    datasets_mentioned: List[str] = Field(default_factory=list)
    benchmarks_mentioned: List[str] = Field(default_factory=list)
    model_relations: List[ModelRelation] = Field(default_factory=list)
    challenges_addressed: List[GroundedChallenge] = Field(
        default_factory=list,
        description="ONLY emit if the abstract explicitly states a bottleneck/challenge with a verbatim quote; otherwise [].",
    )
    one_line_summary_zh: str = Field(description="Concise Chinese summary (<= 45 Chinese characters).")


class MilestoneDeepExtraction(BaseModel):
    """Stage 2: 核心里程碑全文精抽（提取思想脉络、范式转向、架构与定量实验）"""

    paper_role: PaperRole = Field(description=PAPER_ROLE_DESC)
    entity_name: str
    entity_aliases: List[str] = Field(default_factory=list)
    open_status: OpenStatusType
    param_scale: Optional[str] = None
    resolution_fps: Optional[str] = None
    application_domains: List[ApplicationDomainType] = Field(default_factory=list)

    representation_space: RepresentationSpaceType
    dynamics_mechanism: DynamicsMechanismType
    interaction_mode: InteractionModeType
    data_supervision: DataSupervisionType

    architecture_components: List[ArchitectureTech] = Field(default_factory=list)
    datasets_used: List[DatasetUsage] = Field(default_factory=list)
    evaluations: List[BenchmarkResult] = Field(default_factory=list)
    model_relations: List[ModelRelation] = Field(default_factory=list)

    challenges_addressed: List[GroundedChallenge] = Field(default_factory=list)
    core_ideas: List[GroundedCoreIdea] = Field(default_factory=list)
    idea_shifts: List[GroundedIdeaShift] = Field(
        default_factory=list,
        description="ONLY emit when the paper explicitly contrasts an old paradigm with its new approach; otherwise [].",
    )
    key_innovations_zh: List[str] = Field(default_factory=list, description="2-3 concise Chinese bullet points.")
    one_line_summary_zh: str = Field(description="Concise Chinese summary (<= 50 Chinese characters).")
