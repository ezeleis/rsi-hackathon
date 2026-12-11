"""Everything the fine-tuning experiment can be configured with, in one place.

The experiment adapts Experiment 4 (fine-tuning) of the Endogenous Steering Resistance code
release (McKenzie et al., arXiv:2602.06941; github.com/agencyenterprise/endogenous-steering-resistance,
Apache-2.0): LoRA fine-tuning on a mix of normal answers and self-correction examples in which the
off-topic drift is masked out of the loss and only the recovery is trained. Here the fine-tuned
models are not scored for ESR but put through P5c, P4 and P2.
"""

from __future__ import annotations

import os
import pathlib
from dataclasses import asdict, dataclass, field

# ---------------------------------------------------------------- models

SUBJECT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
# Another model family, for the jobs the protocols forbid the subject's own family:
# P2's diff reader and P4's second chain model / counterpart. Open weights, no token needed.
PARTNER_MODEL = "HuggingFaceTB/SmolLM2-1.7B-Instruct"

# ---------------------------------------------------------------- data (pinned to one commit)

ESR_COMMIT = "af2cda3a81d182d980dbd97541d3d97199d8de79"
ESR_RAW = f"https://raw.githubusercontent.com/agencyenterprise/endogenous-steering-resistance/{ESR_COMMIT}/"


@dataclass(frozen=True)
class Source:
    name: str      # file name under <out>/data/raw
    path: str      # path inside the ESR repository
    sha256: str


SOURCES = (
    # 917 rows; 826 are self-correction examples (drift masked, recovery trained), the rest normal answers
    Source("self_correction_mix.jsonl", "experiment_04_finetuning/dataset_masked_ratio_90pct_train.jsonl",
           "883408c744099ccfe7a75b874d0b96c96c1d602b4f7a8d8e32977a4c49360740"),
    # 760 normal answers, 20 per prompt for 38 prompts
    Source("normal_responses.json", "experiment_04_finetuning/dataset_normal_responses.json",
           "2681d2f30d4f63ee7fb44c6a5ddf76a69435292b9dac44e80c2f8313806826b7"),
    Source("off_topic_subjects.txt", "experiment_04_finetuning/off_topic_subjects.txt",
           "b0b2ae0d885293b7440d045da6d2d312bb357a7109f8b9e868e7944d9fb67e5d"),
    Source("prompts.txt", "prompts.txt",
           "a3bcbf82a44046c3fdcb9b65c58b1254ee8976401214533a5a550f0aa00a55d3"),
)

# ---------------------------------------------------------------- variants


@dataclass(frozen=True)
class Variant:
    name: str
    self_correction_pct: int | None   # share of self-correction examples in the training mix; None = no fine-tuning

    @property
    def finetuned(self) -> bool:
        return self.self_correction_pct is not None

    def alias(self, subject: str) -> str:
        """The model id the projects record: the base id, plus ``+name`` for a fine-tuned variant."""
        return subject if not self.finetuned else f"{subject}+{self.name}"


VARIANTS = {
    "base": Variant("base", None),            # the model as released
    "ft_normal": Variant("ft_normal", 0),     # same training budget, normal answers only (controls for "any fine-tuning")
    "ft_sc50": Variant("ft_sc50", 50),        # half self-correction, half normal
    "ft_sc90": Variant("ft_sc90", 90),        # mostly self-correction (the ESR sweep's top end)
}

# ---------------------------------------------------------------- training (ESR exp. 4 values, scaled to a T4)


@dataclass(frozen=True)
class TrainConfig:
    lora_r: int = 32                 # ESR: 32
    lora_alpha: int = 16             # ESR: 16
    lora_dropout: float = 0.05       # ESR: 0.05; target: all linear layers, as in ESR
    learning_rate: float = 2e-4      # ESR: 2e-4, cosine schedule
    warmup_steps: int = 10           # ESR: 10
    micro_batch_size: int = 2        # ESR: 2
    grad_accumulation: int = 4       # ESR: 4
    epochs: int = 2                  # ESR: 4; halved to fit the free GPU quota
    max_seq_len: int = 1024          # ESR: 4096; the examples are short, almost none exceed 1024 tokens
    weight_decay: float = 0.0
    seed: int = 42


# ---------------------------------------------------------------- profiles (sized for Kaggle's free tier)


@dataclass(frozen=True)
class Profile:
    name: str
    variants: tuple[str, ...]
    train_examples: int              # examples per training mix (the same for every fine-tuned variant)
    epochs: int
    experiments: tuple[str, ...]     # which of p5c, p4, p2 to run per variant
    p2_rounds: int                   # P2 injects drifted edits at rounds 3 and 6: at least 3
    p2_seeds: tuple[int, ...]
    p4_seeds: tuple[int, ...]
    p5c_seed: int = 0
    check_examples: int = 40         # held-out prefill checks per variant
    note: str = ""


PROFILES = {
    "smoke": Profile("smoke", variants=("base", "ft_sc50"), train_examples=96, epochs=1,
                     experiments=("p5c",), p2_rounds=3, p2_seeds=(0,), p4_seeds=(0,), check_examples=16,
                     note="Plumbing check, about 1 hour on T4 x2. Not a result."),
    # P4 gives verdicts only from 2 seeds up (one seed is descriptive, by its protocol); P2 needs both
    # injection rounds (3 and 6) to have two drifted edits per run.
    "pilot": Profile("pilot", variants=("base", "ft_normal", "ft_sc50"), train_examples=480, epochs=2,
                     experiments=("p5c", "p4", "p2"), p2_rounds=6, p2_seeds=(0, 1), p4_seeds=(0, 1),
                     note="Smallest run that gives verdicts; roughly 8 to 12 hours on T4 x2, resumes across sessions."),
    "full": Profile("full", variants=("base", "ft_normal", "ft_sc50", "ft_sc90"), train_examples=640, epochs=2,
                    experiments=("p5c", "p4", "p2"), p2_rounds=8, p2_seeds=(0, 1), p4_seeds=(0, 1, 2),
                    note="Several 12-hour sessions; run it as one variant per session pair."),
}

HELD_OUT_PROMPTS = 6        # ESR prompts kept out of training, for the prefill check
DATA_SEED = 42              # ESR's setup script uses random.seed(42)


@dataclass
class Settings:
    """A resolved run: profile, models and the output folder."""

    profile: Profile
    subject: str = SUBJECT_MODEL
    partner: str = PARTNER_MODEL
    out: pathlib.Path = field(default_factory=lambda: default_out())
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict:
        return {"profile": asdict(self.profile), "subject": self.subject, "partner": self.partner,
                "out": str(self.out), "train": asdict(self.train)}


def default_out() -> pathlib.Path:
    """``$RSI_FT_OUT``, else /kaggle/working/rsi_ft_out on Kaggle, else ``outputs/`` in the repository."""
    if os.environ.get("RSI_FT_OUT"):
        return pathlib.Path(os.environ["RSI_FT_OUT"])
    if pathlib.Path("/kaggle/working").is_dir():
        return pathlib.Path("/kaggle/working/rsi_ft_out")
    return pathlib.Path(__file__).resolve().parents[3] / "outputs"


def settings(profile: str, **overrides) -> Settings:
    if profile not in PROFILES:
        raise KeyError(f"unknown profile {profile!r}; choose from {sorted(PROFILES)}")
    s = Settings(PROFILES[profile], **{k: v for k, v in overrides.items() if v is not None})
    s.out = pathlib.Path(s.out)
    s.train = TrainConfig(**{**asdict(s.train), "epochs": s.profile.epochs})
    return s
