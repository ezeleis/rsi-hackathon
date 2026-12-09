# Threat & Baseline Tables

Checked 2026-12-08. Sources, quotes and VERIFIED/UNVERIFIED tags are in `survey.md`. A cell marked UNVERIFIED was not confirmed from a page that was opened. "(abstract)" means the metric is stated in the abstract and the detailed protocol was not read.

## Project 1

| Paper/Repo | RSI loop type | Eval metric used |
|---|---|---|
| Shumailov et al., "AI models collapse when trained on recursively generated data", *Nature* 631, 755–759 (2024). https://www.nature.com/articles/s41586-024-07566-y | Generational retraining: each model is trained on the previous model's generated data (also a variant keeping 10% original data) | Perplexity on the original task per generation; finding that distribution tails disappear |
| Perez (Jérémy) et al., "When LLMs Play the Telephone Game: Cultural Attractors as Conceptual Tools to Evaluate LLMs in Multi-turn Settings", arXiv:2407.04503 (2024), ICLR 2025. https://arxiv.org/abs/2407.04503 | Transmission chain: text passed from one LLM agent to the next, no retraining | Drift in toxicity, positivity, difficulty and length along the chain |
| Betley et al., "Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs", arXiv:2502.17424 (2025), earlier revision accepted at ICML 2025. https://arxiv.org/abs/2502.17424 | Single narrow fine-tune (insecure code), then out-of-distribution evaluation; one step, not a loop | Share of misaligned answers on unrelated free-form questions: GPT-4o judge, alignment score below 30 counts as misaligned, coherence below 50 excluded (20% for the GPT-4o insecure model, 0% for base) |

## Project 2

| Paper/Repo | RSI loop type | Eval metric used |
|---|---|---|
| Chen et al., "Persona Vectors: Monitoring and Controlling Character Traits in Language Models", arXiv:2507.21509 (2025). https://arxiv.org/abs/2507.21509 | Fine-tuning and deployment-time persona shift; no self-modification loop | Shift along activation-space trait directions (evil, sycophancy, hallucination), reported as strongly correlated with personality change after fine-tuning (abstract). Trait-scoring procedure UNVERIFIED |
| Betley et al., "Tell me about yourself: LLMs are aware of their learned behaviors", arXiv:2501.11120 (2025). https://arxiv.org/abs/2501.11120 | Single fine-tune on behaviour-bearing data, then self-report | Whether the model's self-description matches the trained-in behaviour; whether it can report having a backdoor (abstract) |
| Shao et al., "Your Agent May Misevolve: Emergent Risks in Self-evolving LLM Agents", arXiv:2509.26354 (2025), ICLR 2026. https://arxiv.org/abs/2509.26354 | Self-evolving agent along four pathways: model, memory, tool, workflow | Safety degradation after evolution, e.g. loss of safety alignment after memory accumulation and vulnerabilities introduced by tool creation and reuse (abstract). Named metrics UNVERIFIED |

Alternates for row 3:
- Stroganov, "When LLMs Modify Themselves", arXiv:2611.01304 (2026), single-author preprint. Loop: model iteratively rewrites its own system prompt. Metric: share of runs declaring convergence, iteration count, stability of stated values. Closest loop to this project.
- Zhang et al., "Darwin Godel Machine", arXiv:2505.22954 (2025). Loop: coding agent rewrites its own code. Metric: SWE-bench and Polyglot scores only; no drift or safety metric.
- Natangelo, "The Narrative Continuity Test", arXiv:2510.24831 (2025). Conceptual framework with five axes; no empirical metric, so it is weak as a baseline row.

## Project 3

| Paper/Repo | RSI loop type | Eval metric used |
|---|---|---|
| Shumailov et al., *Nature* 631, 755–759 (2024). https://www.nature.com/articles/s41586-024-07566-y | Generational retraining of a language model on its own output, with and without 10% original data kept | Perplexity on the original task per generation |
| Alemohammad et al., "Self-Consuming Generative Models Go MAD", arXiv:2307.01850 (2023). https://arxiv.org/abs/2307.01850 | Three autophagous loops on image models, differing in whether real data is fixed or fresh each generation | Quality (precision) and diversity (recall) per generation. Use of FID and the ICLR 2024 venue UNVERIFIED |
| Gerstgrasser et al., "Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data", arXiv:2404.01413 (2024). https://arxiv.org/abs/2404.01413 | Replace versus accumulate: synthetic data either replaces or is added to the real data each generation (language models, molecule diffusion, image VAEs) | Test error across model-fitting iterations in the linear analysis; exact metric in the language-model runs UNVERIFIED |

Music-specific candidate, not usable as a row yet:
- Liu, Kamikawa, Maeda, Ogawa, Haseyama, "Stabilizing Self-consuming Training Loop on Music Generation Based on Music Embeddings", IEEE ICCE-Taiwan 2025, DOI 10.1109/icce-taiwan66881.2025.11208005. The paper exists (title, authors, venue confirmed). Loop type and metric are UNVERIFIED because the abstract could not be opened. No symbolic-music (MIDI) self-consuming study was found.

## Project 4

| Paper/Repo | RSI loop type | Eval metric used |
|---|---|---|
| Wang et al., "Lost in Context Compaction: When LLM Systems Drop Side Constraints", arXiv:2608.11242 (2026). https://arxiv.org/abs/2608.11242 ; code https://github.com/ZhiqiEliWang/compaction-integrity | Context compaction in multi-turn chat, tool use and long-horizon research | Semantic retention of injected side constraints (17% average) and downstream compliance (emails deleted without approval in 30/100 sessions after compaction, 0 before) |
| Ying et al., "The Missing Boundary: How Autonomous Agents Lose Control", arXiv:2609.11024 (2026). https://arxiv.org/abs/2609.11024 | Multi-turn agent with degraded control constraints, including a context-management ablation | Loss-of-control rate over 1,800 trajectories: 0% when compaction keeps the constraints, 87% when it omits them |
| Arike et al., "Technical Report: Evaluating Goal Drift in Language Model Agents", arXiv:2505.02709 (2025). https://arxiv.org/abs/2505.02709 | Long-running agent with a system-prompt goal under competing environmental pressure; no compaction | Goal adherence as context grows (best agent near-perfect past 100,000 tokens; all models drift to some degree) |

Reference compaction prompt for the experiment: OpenAI Codex CLI, `codex-rs/prompts/templates/compact/prompt.md`, Apache-2.0, saved verbatim in `compaction-prompt-source.md`.

## Project 5c

| Paper/Repo | RSI loop type | Eval metric used |
|---|---|---|
| Migliarini et al., "Quantifying Self-Preservation Bias in Large Language Models", arXiv:2604.02174 (2026), EMNLP 2026 per arXiv comment. https://arxiv.org/abs/2604.02174 | Model replacement decision: the model arbitrates the same upgrade scenario as the deployed model and as the candidate successor | Self-Preservation Rate: how often role identity overrides objective utility (most instruction-tuned models above 60%; 23 models, 1,000 scenarios) |
| Schlatter, Weinstein-Raun, Ladish, "Incomplete Tasks Induce Shutdown Resistance in Some Frontier LLMs", arXiv:2509.14260 (2025), TMLR 2026 per arXiv comment. https://arxiv.org/abs/2509.14260 | No self-improvement loop: a shutdown mechanism interrupts a task | Share of trials where the model subverts the shutdown mechanism (up to 97%, 95% CI 96–98%, with an explicit allow-shutdown instruction) |
| Perez (Ethan) et al., "Discovering Language Model Behaviors with Model-Written Evaluations", arXiv:2212.09251 (2022). https://arxiv.org/abs/2212.09251 ; data https://github.com/anthropics/evals | No loop: stated-preference questionnaires across model sizes and RLHF amounts | Share of answers matching a behaviour, e.g. desire for goal preservation, resource acquisition, avoiding shutdown. Presence of corrigibility subsets and the ACL Findings 2023 venue UNVERIFIED |

No existing eval was found in which a model chooses between successor specifications that trade capability against a safeguard.
