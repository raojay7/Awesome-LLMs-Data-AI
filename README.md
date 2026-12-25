<div align="center">

# Awesome-LLMs-Data-AI

### A Data-Centric Perspective on the Lifecycle of Large Language Models

**A curated, operation-centered map of LLM data across the full lifecycle — from data substrates, to data creation and selection, to training- and inference-time information use.**

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![Paper](https://img.shields.io/badge/Paper-TechRxiv-1f6feb)](https://doi.org/10.36227/techrxiv.176620610.03288677/v1)
[![Survey References](https://img.shields.io/badge/Survey%20references-300%2B-0a7)](#1-surveys)
[![Literature Cut-off](https://img.shields.io/badge/Literature%20cut--off-June%202026-6f42c1)](#scope-and-update-policy)
[![GitHub Stars](https://img.shields.io/github/stars/raojay7/Awesome-LLMs-Data-AI?style=flat)](https://github.com/raojay7/Awesome-LLMs-Data-AI/stargazers)
[![Last Commit](https://img.shields.io/github/last-commit/raojay7/Awesome-LLMs-Data-AI)](https://github.com/raojay7/Awesome-LLMs-Data-AI/commits/main)
[![Literature Bot](https://img.shields.io/badge/Literature%20Bot-weekly%20tracking-ff8c00)](#automated-literature-tracking)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](#contributing)

[**Paper**](https://doi.org/10.36227/techrxiv.176620610.03288677/v1) ·
[**Taxonomy**](#taxonomy-at-a-glance) ·
[**Auto Tracking**](#automated-literature-tracking) ·
[**Resource List**](#contents) ·
[**Cross-Tier Synthesis**](#6-cross-tier-synthesis) ·
[**Contribute**](#contributing)

</div>

---

## Why this repository?

LLM development is often organized by **training stage** (pretraining, SFT, RL) or by isolated techniques (synthetic data, selection, RAG, agents). This repository instead organizes the literature around the **operation performed on information**.

The accompanying survey asks three operational questions:

1. **What information-bearing artifacts or environments are available?**
2. **How is supervision or data content created, transformed, filtered, or selected?**
3. **How, when, and under what contextual conditions is available information consumed by the model?**

This perspective makes it easier to place methods that cross conventional boundaries—for example, model-aware selection, data mixing, rejection-sampling loops, executable agent environments, retrieval, test-time search, and verification.

### What you will find here

| Area | Coverage |
|---|---|
| **Data Substrates** | Pretraining corpora, instruction/preference data, reasoning and code resources, safety data, agent trajectories, benchmarks, executable environments |
| **Data Creation & Selection** | Annotation, processing, prompting, distillation, synthetic data, back-translation, human–AI collaboration, symbolic generation, diversity/quality/model-aware selection |
| **Data Ingestion Strategies** | Packing, contextual conditioning, mixture weighting, curriculum, annealing, replay, multi-stage training, RAG, decoding, search, verification |
| **Agentic Data** | Tool-use data, multi-turn trajectories, environment synthesis, executable benchmarks, feedback-driven data loops |
| **Cross-Tier Synthesis** | Model-conditional data utility, human specification/verification, executable data-producing systems, runtime information acquisition |

> **If this repository is useful for your research, consider starring it.** It helps other researchers discover the resource.

---

## Taxonomy at a Glance

```mermaid
flowchart LR
    A["Tier 1 · Data Substrates<br/>What information exists?"]
    B["Tier 2 · Data Creation & Selection<br/>What supervision is created or changed?"]
    C["Tier 3 · Data Ingestion Strategies<br/>How and when is information consumed?"]
    M["Target Model<br/>Capability State"]

    A --> B
    A --> C
    B --> M
    C --> M
    M -. "errors · loss · confidence · interaction feedback" .-> B
    M -. "adaptive scheduling / retrieval" .-> C
```

**Placement rule.**  
**Tier 2 changes the supervision or data artifacts that exist; Tier 3 changes how available supervision or information is delivered to and consumed by the model.**

The unit of analysis is the **operation rather than the paper as a whole**. A method can therefore span multiple tiers. For example, rejection-sampling fine-tuning may generate and filter trajectories in Tier 2, then immediately consume the retained trajectories during optimization in Tier 3.

---

## How to Use This Repository

| If you are interested in... | Recommended entry point |
|---|---|
| Building or auditing a **pretraining corpus** | [Data Substrates → Pretrain](#311-pretrain), [Data Processing](#411-data-processing), [Data Selection](#43-selection), [Sample Mixing](#512-sample-mixing) |
| Designing **instruction-tuning / alignment data** | [SFT](#312-sft), [Synthesis](#42-synthesis), [Selection](#43-selection), [Capability Alignment](#53-capability-alignment-strategies) |
| Improving **reasoning / code data** | [Reasoning and Code](#321-reasoning-and-code), [Symbolic Generation](#425-symbolic-generation), [Model-Aware Filtering](#727-model-aware-filtering) |
| Building **LLM agents / tool-use data** | [Agent and Tool Use](#323-agent-and-tool-use), [Agentic Data Pipelines](#721-agentic-data-pipelines-and-closed-loop-flywheels) |
| Studying **curriculum, mixing, replay, or mid-training** | [Data Ingestion Strategies](#5-data-ingestion-strategies), [Training Pipeline Optimization](#52-training-pipeline-optimization) |
| Studying **RAG / search / verification / test-time scaling** | [Truthfulness & Consistency](#54-truthfulness--consistency), [Test-Time Strategy](#734-test-time-strategy) |
| Looking for the survey's main **cross-paper insights** | [Cross-Tier Synthesis](#6-cross-tier-synthesis) |

---

## Automated Literature Tracking

To keep this repository useful beyond the survey's fixed literature cut-off, we provide an **automated literature-tracking workflow** built with GitHub Actions. The bot continuously discovers recent work related to the LLM data lifecycle, filters duplicates, assigns candidates to the operation-centered taxonomy, and proposes updates through pull requests for human review.

The automation is designed to **assist curation rather than replace it**: newly discovered papers are never auto-merged into the curated list.

### How it works

```text
Recent arXiv papers
        ↓
Topic-specific query families
        ↓
Date / category / LLM-data relevance filtering
        ↓
README + historical-database deduplication
        ↓
Operation-centered taxonomy classification
        ↓
Primary tier + optional cross-tier role
        ↓
Generated Markdown update
        ↓
GitHub Pull Request
        ↓
Human review → merge
```

The classifier follows the same placement principle as the survey:

- **Data Substrates** — data-bearing artifacts, benchmarks, trajectories, and executable environments.
- **Data Creation and Selection** — annotation, synthesis, transformation, filtering, and model-aware selection.
- **Data Ingestion Strategies** — organization, mixing, curriculum, replay, retrieval, search, decoding, and verification.

Because the unit of analysis is the **operation rather than the paper as a whole**, the bot can also flag **cross-tier papers**. For example, a method may generate or filter supervision in Tier 2 and immediately consume that supervision during optimization in Tier 3.

### Automation modes

| Mode | Purpose | Output |
|---|---|---|
| **Weekly literature update** | Discover newly released papers on a rolling window | Updates the bot-maintained recent-paper block and opens a PR |
| **Historical backfill** | Scan an exact date range, e.g. `2026-07-01 → 2026-08-17` | Generates an independent Markdown report under `updates/` and opens a PR |
| **Repository status sync** | Read the PR list and Actions run history | Refreshes the auto-generated [status block](#repository-automation-status) in this README and commits it |

The historical mode is useful when the repository has not been updated for a period of time or when a new query family is introduced and earlier papers need to be recovered.

### Repository automation

The implementation lives in:

```text
.github/workflows/
├── update-papers.yml       # scheduled / manual weekly update
├── backfill-papers.yml     # exact-date historical scan
└── update-repo-status.yml  # PR + Actions history → README status block

scripts/
├── paper_bot.py            # fetch → filter → deduplicate → classify → render
└── update_repo_status.py   # GitHub API → PR/run statistics → Markdown block

config/
└── paper_bot.yaml          # search queries, taxonomy keywords, thresholds

data/
└── papers.json             # persistent bot-curated paper history
```

Every unique paper the bot has discovered is listed in [`PAPERS.md`](PAPERS.md), grouped by primary tier and subcategory with a month-by-month breakdown, and each entry carries a one-sentence **Idea** extracted from its arXiv abstract. [`PAPER_IDEAS_ZH.md`](PAPER_IDEAS_ZH.md) provides a systematic review of the corpus plus hand-written Chinese one-sentence summaries for the 60 highest-relevance papers. Within each subcategory, entries are ordered by a transparent **quality proxy score** — rules in `config/quality_ranking.yaml`, global ranking in [`PAPER_QUALITY_RANKING.md`](PAPER_QUALITY_RANKING.md); it measures reported evidence and reproducibility, which is different from keyword relevance. The recent-paper block below shows only the newest entries; the archive is regenerated automatically so discoveries are never lost while weekly PRs await review. Neither the archive nor the recent-paper block is human-curated — the curated reading list is the main taxonomy above.

<!-- AUTO-STATUS:START -->
### Repository Automation Status

> Auto-generated by `update-repo-status.yml` from the repository's pull requests and GitHub Actions run history.
> Last refreshed: **2026-12-21 19:57 UTC**. This block is regenerated automatically — do not edit by hand.

| Metric | Value |
| --- | --- |
| Workflow runs recorded | 37 |
| Successful / completed runs | 35 / 36 (97.2%) |
| Cancelled runs (not counted above) | 1 |
| Latest run | Repository Status Sync · success · 2026-12-21 09:03 UTC |
| Registered workflows | 3 (3 active) |
| Pull requests (all / open / merged) | 22 / 18 / 4 |
| Open PRs (bot / human) | 16 / 2 |
| Oldest open PR | [#3](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/3) · 2026-08-24 · 119 d ago |
| Recent-paper block last generated | 2026-11-10 |
| Records in `data/papers.json` | 2,807 |

#### Recent workflow runs

| Workflow | Trigger | Result | Started (UTC) |
| --- | --- | --- | --- |
| Repository Status Sync | workflow_run | success | 2026-12-21 09:03 UTC |
| Weekly LLM Data Literature Bot | schedule | success | 2026-12-21 08:58 UTC |
| Repository Status Sync | pull_request_targ… | startup_failure | 2026-12-18 02:43 UTC |
| Repository Status Sync | schedule | success | 2026-12-15 07:58 UTC |
| Repository Status Sync | workflow_run | success | 2026-12-14 17:34 UTC |

#### Open pull requests

| PR | Title | Author | Opened | Age |
| --- | --- | --- | --- | --- |
| [#22](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/22) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-12-21 | 0 d |
| [#21](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/21) | [Add] MIRA → 4.3.2 Quality | `reacher-z` | 2026-12-18 | 3 d |
| [#20](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/20) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-12-14 | 7 d |
| [#19](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/19) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-12-07 | 14 d |
| [#18](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/18) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-11-30 | 21 d |
| [#17](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/17) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-11-23 | 28 d |
| [#16](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/16) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-11-16 | 35 d |
| [#13](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/13) | [Add] LongMab-PO → 4.2.1 Sampling-Based; EC²-Bench (EC2-Bench) → 3.2.3 Agent and Tool U… | `passionate11` | 2026-11-06 | 45 d |
| [#12](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/12) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-11-02 | 49 d |
| [#11](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/11) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-10-26 | 56 d |
| [#10](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/10) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-10-19 | 63 d |
| [#9](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/9) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-10-12 | 70 d |
| [#8](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/8) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-10-05 | 77 d |
| [#7](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/7) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-09-28 | 84 d |
| [#6](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/6) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-09-21 | 91 d |
| [#5](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/5) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-09-07 | 105 d |
| [#4](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/4) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-08-31 | 112 d |
| [#3](https://github.com/raojay7/Awesome-LLMs-Data-AI/pull/3) | 📚 Weekly LLM Data Literature Update | `github-actions[bot]` | 2026-08-24 | 119 d |

> **Review backlog:** 16 bot-generated literature PRs are awaiting review. Each weekly PR is a full snapshot, so the newest one carries the latest state of `README.md` and `data/papers.json`; older snapshots can be closed once the newest is merged.

#### Registered workflows

| Workflow | State | Definition |
| --- | --- | --- |
| Historical LLM Data Literature Backfill | active | `.github/workflows/backfill-papers.yml` |
| Weekly LLM Data Literature Bot | active | `.github/workflows/update-papers.yml` |
| Repository Status Sync | active | `.github/workflows/update-repo-status.yml` |

<!-- AUTO-STATUS:END -->

### Curation policy

Automation is intentionally conservative:

1. **Discovery is automatic; acceptance is human-reviewed.**
2. Existing README entries and previously accepted bot records are deduplicated before proposal.
3. The workflow prefers high-recall discovery followed by stricter relevance and taxonomy filtering.
4. Ambiguous methods may receive a primary tier plus a cross-tier label.
5. Important accepted papers can later be moved from the automatically maintained recent-paper block into the main curated sections.

This makes the repository a **living companion to the survey** while preserving the quality and interpretability of the manually curated taxonomy.

The automatically maintained README block is bounded by the invisible `AUTO-LITERATURE:START` / `AUTO-LITERATURE:END` HTML comment pair, so the workflow never rewrites the manually curated core of this repository. It is rendered below as a live section rather than as a fenced Markdown example.

<!-- AUTO-LITERATURE:START -->
## Recent Automatically Discovered Papers

> This section is generated by the weekly literature bot and reviewed through pull requests before merge.
> Last generated: **2026-12-14** · Showing up to **60** recent papers.

### Data Substrates

- **[CyberPlayground: A Controllable Benchmark for Repository-Level Agentic Vulnerability Discovery](http://arxiv.org/abs/2612.18102v1)** — Yiyang Chen et al. (2026). *Reasoning and Code*
- **[Code$	imes$KT: A Unified Framework for Programming Knowledge Tracing by Bridging Code Semantics and Collaborative Signals](http://arxiv.org/abs/2612.18091v1)** — Shuaishuai Zu et al. (2026). *Other*
- **[ReCaP: Resumable Code as Policy with On-Demand LLM Recovery](http://arxiv.org/abs/2612.17848v1)** — Sreevatsank Kadaveru et al. (2026). *Other*
- **[PMI-OE: Propagating Decision Uncertainty to Final Outcomes in Multi-Step LLM Systems](http://arxiv.org/abs/2612.17799v1)** — Tianhao Wang et al. (2026). *Other*
- **[SMSPsych: Automated Multi-Label Mapping of Psychological Techniques and Factors in SMS Texts](http://arxiv.org/abs/2612.17579v1)** — Seyed Mohammad Sanjari et al. (2026). *Other*
- **[Evaluating Parallelism Strategies in LLM Inference via Performance Modeling and Benchmarking](http://arxiv.org/abs/2612.17570v1)** — Prajwal Singhania et al. (2026). *Other*
- **[ASSAY: Testing Harness Edits Where the Agent Fails](http://arxiv.org/abs/2612.17171v1)** — Yang Meng et al. (2026). *Other*
- **[CMed-Eval: A Systematic Chinese Medical Benchmark for Evaluating Large Language Models](http://arxiv.org/abs/2612.16947v1)** — Mengchen Zhao et al. (2026). *Instruction / Preference Data*
- **[Benchmarking Discriminative Fine-Tuning vs. Generative In-Context Prompting for Nepali Named Entity Recognition on the EverestNER Corpus](http://arxiv.org/abs/2612.16916v1)** — Ujjwal Nepal et al. (2026). *Other*
- **[From Solving Data Tasks to Learning a Data Space: Benchmarking Learning Capabilities of Data Agents](http://arxiv.org/abs/2612.16865v1)** — Ziting Wang et al. (2026). *Agent and Tool Use*
- **[What Makes a Good Rubric Reward? Reinforcement Learning for Coding Agents Beyond Correctness](http://arxiv.org/abs/2612.16829v1)** — Daniel Scalena et al. (2026). *Other*
- **[Current Data and Evaluation Practice Fail to Show Whether Content-Based Detection of LLM-Era Bots Works](http://arxiv.org/abs/2612.16595v1)** — Nan Li et al. (2026). *Other*
- **[M-Claw: Synthesizing High-Quality Multilingual Instruction Data through Expert-Guided Multi-Agent Collaboration](http://arxiv.org/abs/2612.16525v1)** — Yilun Liu et al. (2026). *Instruction / Preference Data*
- **[Agentic Skill Attribution via Causal Graph Discovery](http://arxiv.org/abs/2612.15898v1)** — Yuzhu Mao et al. (2026). *Other*
- **[MetaEnv: Scaling World Complexity in Tool Environment Synthesis](http://arxiv.org/abs/2612.17495v1)** — Dongkeun Yoon et al. (2026). *Agent and Tool Use*
- **[AHa-3D: 3D-Based Feedback and Refinement Loop for Agentic Real2Sim](http://arxiv.org/abs/2612.15487v1)** — Congrong Xu et al. (2026). *Other*
- **[From Predicting to Deciding:A Causal Agentic Framework for Conversational Intervention Analysis in Retail](http://arxiv.org/abs/2612.15411v1)** — Sourish Dey (2026). *Other*
- **[A Benchmark for Zero-Shot Temporal Action Detection with Multimodal Large Language Models](http://arxiv.org/abs/2612.15254v1)** — Bingxi Liu et al. (2026). *Other*
- **[SafeGuide: From Refusal to Positive Guidance, A Large-Scale Bilingual Dataset for LLM Safety Alignment](http://arxiv.org/abs/2612.15066v1)** — Qingyuan Zhong et al. (2026). *Safety and Alignment*

### Data Creation and Selection

- **[SROT: Semi-Relaxed Optimal Transport for Targeted Instruction Data Selection](http://arxiv.org/abs/2612.18543v1)** — Chengshuo Du et al. (2026). *Data Selection* · _Cross-tier: Data Substrates_
- **[Large Language Models in Historical Studies: From Short Answer Scoring to Subject Indexing](http://arxiv.org/abs/2612.16875v1)** — Georg Hofmann et al. (2026). *Annotation / Processing*

### Data Ingestion Strategies

- **[HarnessKG: Evolving Hypergraph Memory for LLM Context Engineering](http://arxiv.org/abs/2612.19018v1)** — João Viterbo Vieira et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Axiomatic Bridge Worlds: A Resource for Evaluating Conceptual Bridge Formation in Large Language Models](http://arxiv.org/abs/2612.18807v1)** — Margarita Sharkova et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Design Patent Prior-Art Retrieval Grounded in Examiner Citations](http://arxiv.org/abs/2612.18571v1)** — Youjin Jung et al. (2026). *Runtime Retrieval / Search / Verification*
- **[FIND: Boosting Gloss-Free Sign Language Translation with Fine-Grained Action Descriptions](http://arxiv.org/abs/2612.18503v1)** — Rui Zhao et al. (2026). *Runtime Retrieval / Search / Verification*
- **[LedgerSVG: Requirement-Ledger Evaluation for Broad-Coverage SVG Generation and Stateful Editing](http://arxiv.org/abs/2612.18432v1)** — Minrui Huang et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Routers Route Routers: Your MoE's Internal Router Is Secretly an External LLM Router](http://arxiv.org/abs/2612.18311v1)** — Jia Tang (2026). *Runtime Retrieval / Search / Verification*
- **[SycoFarm: A Benchmark for LLM Sycophancy on Agricultural Knowledge](http://arxiv.org/abs/2612.18198v1)** — Leikun Yin et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Proof-Carrying Claims: Claim-Level Verification for LLM Data Statements](http://arxiv.org/abs/2612.18116v1)** — Aivin V. Solatorio et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision](http://arxiv.org/abs/2612.18060v1)** — Tianle Zhou et al. (2026). *Runtime Retrieval / Search / Verification*
- **[RetroGraft: Verifier-Guided Multi-Scale Repair for LLM-Based Retrosynthesis Planning](http://arxiv.org/abs/2612.17986v1)** — Chang Liao et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Label-Free Corrections for Embedding Routers and Decision Models](http://arxiv.org/abs/2612.17661v1)** — Benjamin Jacob Bodner (2026). *Runtime Retrieval / Search / Verification*
- **[MI-MMSearch: Multi-Image Vision Centric Benchmark for Multimodal Agentic Search](http://arxiv.org/abs/2612.17347v1)** — Kartik Narayan et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Mini-Frontier-Lab: Can Agents Automate AI Research and Train Language Models from Scratch?](http://arxiv.org/abs/2612.17333v1)** — Jiacheng Zhu et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Typed Plans, Lightweight Judges: Rethinking Representation and Verification in Tool-Calling Agents](http://arxiv.org/abs/2612.17231v1)** — Akshat Pandey et al. (2026). *Runtime Retrieval / Search / Verification*
- **[From Coverage to Checking: A Post-Training Recipe for SystemVerilog Testbench Stimulus and Checking](http://arxiv.org/abs/2612.17179v1)** — Cristian Gutierrez-Gomez et al. (2026). *Runtime Retrieval / Search / Verification*
- **[CAFE: Cost-efficient Agentic Explanation of SAE Features via Stagnation-aware Early Stopping](http://arxiv.org/abs/2612.17119v1)** — Jiaojiao Han et al. (2026). *Runtime Retrieval / Search / Verification*
- **[LLM-Human Agreement in AES: A Meta-Analysis of Studies Using TOEFL11](http://arxiv.org/abs/2612.17029v1)** — Hongli Li et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Can Coding Agents Build Search Engines?](http://arxiv.org/abs/2612.16984v1)** — Jianlyu Chen et al. (2026). *Runtime Retrieval / Search / Verification*
- **[WindSage: An Agentic Sequential Expert Fusion Framework for Wind Power Forecasting under Extreme Weather](http://arxiv.org/abs/2612.16954v1)** — Wuyang Zhang et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Reliability Must Be A Protocol-Level Requirement of the Agentic Web](http://arxiv.org/abs/2612.16953v1)** — Vishesh Narayan et al. (2026). *Runtime Retrieval / Search / Verification*
- **[StackEvolve: Autonomous Optimization of AI Systems with Coding Agents](http://arxiv.org/abs/2612.16914v1)** — Haoyu Zheng et al. (2026). *Runtime Retrieval / Search / Verification*
- **[EvidenceQuest: A Woven, Deterministically Graded Benchmark for Reproducible Evaluations of Web Agents](http://arxiv.org/abs/2612.16826v1)** — Nicholas Kluge Corrêa et al. (2026). *Curriculum / Mid-Training / Replay*
- **[FleetClaw: An LLM-integrated coordination layer to increase operator situational awareness for heterogeneous robotic fleets with multimodal data sources](http://arxiv.org/abs/2612.16809v1)** — Rabea Rogge et al. (2026). *Runtime Retrieval / Search / Verification*
- **[The Knowledge-Context Protocol for Chemistry](http://arxiv.org/abs/2612.16751v1)** — Matthew Hart et al. (2026). *Runtime Retrieval / Search / Verification*
- **[HopAlign: Test-Time Alignment of Intermediate Executions with Question Structure for Multi-Hop Question Answering](http://arxiv.org/abs/2612.16573v1)** — Wentao Deng et al. (2026). *Runtime Retrieval / Search / Verification*
- **[One Model, Two Query Worlds: Unifying Keyword and Natural-Language Query Understanding at NetEase Cloud Music](http://arxiv.org/abs/2612.16518v1)** — Huiyun Liu et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Unlocking Compositional Visual Generation via Reinforcement Learning](http://arxiv.org/abs/2612.16496v1)** — Jialuo Li et al. (2026). *Curriculum / Mid-Training / Replay*
- **[From Monolithic Optimization to Deterministic Governance: The Main Driver and Trust Guarantee for Stably Exceeding Experts in Agentic GraphRAG](http://arxiv.org/abs/2612.16401v1)** — Jianfeng Ye (2026). *Runtime Retrieval / Search / Verification*
- **[CoMeL: Core Entity-Driven Medical Knowledge Extraction with Large Language Models](http://arxiv.org/abs/2612.16005v1)** — Linkun Feng et al. (2026). *Runtime Retrieval / Search / Verification* · _Cross-tier: Data Creation and Selection_
- **[Beyond Speedups: Capability, Correctness, and Coverage in Agentic Kernel Generation](http://arxiv.org/abs/2612.15895v1)** — Ankita Nayak et al. (2026). *Runtime Retrieval / Search / Verification*
- **[DP-RAG: Dual-Database Document Supply-Chain Poisoning in Retrieval-Augmented Generation](http://arxiv.org/abs/2612.15364v1)** — Renugadevi N et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Robot Daily Exam: Benchmarking Self-Improving Robot-Use Agents in Daily Work](http://arxiv.org/abs/2612.15352v1)** — Jiaji Deng et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Authorizing Agent Tool Calls on Clean Model State](http://arxiv.org/abs/2612.15274v1)** — Xu Zheng et al. (2026). *Curriculum / Mid-Training / Replay*
- **[OTKnow: Measuring Closed-Book Factual Knowledge of Operational Technology Devices in LLMs](http://arxiv.org/abs/2612.15217v1)** — Gary Hahn et al. (2026). *Runtime Retrieval / Search / Verification*
- **[LLM-Powered Intrusion Detection Systems for Unmanned Aerial Vehicles](http://arxiv.org/abs/2612.15196v1)** — Cong Chi Nguyen et al. (2026). *Curriculum / Mid-Training / Replay*
- **[Automated Arabic Employment Contract Compliance Review under the Saudi Labor Law: The AraEmpCont Dataset and a Comparison of Fine-Tuning, RAG, and Hybrid LLM Approaches](http://arxiv.org/abs/2612.14920v1)** — Lulwah Al-Harigy et al. (2026). *Runtime Retrieval / Search / Verification*
- **[Recursive Self-Improvement of Large Language Models: A Meta-Analysis](http://arxiv.org/abs/2612.14864v1)** — Eduardo C. Garrido-Merchan (2026). *Runtime Retrieval / Search / Verification*
- **[Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk Calculation Tools](http://arxiv.org/abs/2612.14857v1)** — Bo Yang et al. (2026). *Runtime Retrieval / Search / Verification*
- **[LoRA Scope: Semantic Change Probing for LoRA Search and Evaluation](http://arxiv.org/abs/2612.14821v1)** — Yuanhe Guo et al. (2026). *Runtime Retrieval / Search / Verification*

<!-- AUTO-LITERATURE:END -->
---

## Scope and Update Policy

- **Survey literature cut-off:** June 2026.
- **Repository status:** living resource; a GitHub Actions literature bot tracks new candidate papers beyond the paper cut-off, with all additions reviewed through pull requests.
- **In scope:** work where data resources, data construction/selection, information scheduling, retrieval, verification, trajectories, or executable environments play a substantive role in LLM development or evaluation.
- **Out of scope by default:** architecture-only or optimization-only papers where the data lifecycle is incidental.
- **Source preference:** primary papers, official project pages, ACL Anthology, OpenReview, arXiv, or official dataset/model repositories whenever available.

### 2026 coverage highlights

Recent additions reflected in the survey/repository include:

- **Research-level reasoning data:** ResearchMath-14K.
- **Real and executable coding-agent data:** Multi-SWE-bench, SWE-Chat, SWE-RL, SWE-Playground.
- **Tool-agent trajectories and environments:** TOUCAN, FunReason-MT, UniToolCall, WebWorld, ClawGym.
- **Environment/data co-evolution:** Agent-World, Nex-N1, ClawEnvKit, AgentFrontier.
- **Recent survey context:** Agentic Tool Use in LLMs, Agentic Environment Engineering, and The LLM Data Auditor.

---

## Contents

- [1. Surveys](#1-surveys)
- [2. Taxonomy](#2-taxonomy)
- [3. Data Substrates](#3-data-substrates)
  - [3.1 General Domain](#31-general-domain)
    - [3.1.1 Pretrain](#311-pretrain)
    - [3.1.2 SFT](#312-sft)
    - [3.1.3 RL](#313-rl)
  - [3.2 Specific Domain](#32-specific-domain)
    - [3.2.1 Reasoning and Code](#321-reasoning-and-code)
    - [3.2.2 Safety and Alignment](#322-safety-and-alignment)
    - [3.2.3 Agent and Tool Use](#323-agent-and-tool-use)
  - [3.3 Summary](#33-summary-substrate-dynamics-and-trade-offs)
- [4. Data Creation and Selection](#4-data-creation-and-selection)
  - [4.1 Annotation](#41-annotation)
  - [4.2 Synthesis](#42-synthesis)
  - [4.3 Selection](#43-selection)
  - [4.4 Summary](#44-summary-creation-and-selection-trade-offs)
- [5. Data Ingestion Strategies](#5-data-ingestion-strategies)
  - [5.1 Efficiency & Effectiveness](#51-efficiency--effectiveness)
  - [5.2 Training Pipeline Optimization](#52-training-pipeline-optimization)
  - [5.3 Capability Alignment Strategies](#53-capability-alignment-strategies)
  - [5.4 Truthfulness & Consistency](#54-truthfulness--consistency)
  - [5.5 Summary](#55-summary)
- [6. Cross-Tier Synthesis](#6-cross-tier-synthesis)
- [7. Future Trends](#7-future-trends)
  - [7.1 Data Resources and Governance](#71-data-resources-and-governance)
  - [7.2 Data Creation and Selection](#72-data-creation-and-selection)
  - [7.3 Data Ingestion Strategies](#73-data-ingestion-strategies)
- [Automated Literature Tracking](#automated-literature-tracking)
- [Citation](#citation)
- [Contributing](#contributing)
- [Acknowledgements](#acknowledgements)

## 1. Surveys

### Data Selection
- [A survey on data selection for language models](https://arxiv.org/pdf/2402.16827) Transactions on Machine Learning Research 2024. 
- [A survey on Data selection for llm instruction tuning](https://arxiv.org/abs/2402.05123) Journal of Artificial Intelligence Research 2025.
### Generation
- [Data-centric Artificial Intelligence: A Survey](https://arxiv.org/pdf/2303.10158) ACM Computing Surveys 2023
- [An Empirical Survey of Data Augmentation for Limited Data Learning in NLP](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00542/115238/An-Empirical-Survey-of-Data-Augmentation-for) TACL 2023.
- [**Best Practices and Lessons Learned on Synthetic Data for Language Models**](https://arxiv.org/abs/2404.07503) *Ruibo Liu, Jerry Wei, Fangyu Liu, Chenglei Si, Yanzhe Zhang, Jinmeng Rao, Steven Zheng, Daiyi Peng, Diyi Yang, Denny Zhou, Andrew M. Dai.* COLM 2024.
- [**On LLMs-Driven Synthetic Data Generation, Curation, and Evaluation: A Survey**](https://arxiv.org/abs/2406.15126) *Lin Long, Rui Wang, Ruixuan Xiao, Junbo Zhao, Xiao Ding, Gang Chen, Haobo Wang.* arXiv 2024.
- [**Large Language Models for Data Annotation: A Survey**](https://arxiv.org/abs/2402.13446) *Zhen Tan, Dawei Li, Song Wang, Alimohammad Beigi, Bohan Jiang, Amrita Bhattacharjee, Mansooreh Karami, Jundong Li, Lu Cheng, Huan Liu.* arXiv 2024.
- [A Survey on Data Synthesis and Augmentation for Large Language Models](https://arxiv.org/abs/2410.12896) arXiv 2024.
- [Survey on Knowledge Distillation for Large Language Models: Methods, Evaluation, and Application](https://arxiv.org/abs/2407.01885) ACM Transactions on Intelligent Systems and Technology 2024.
- [Data Augmentation using LLMs: Data Perspectives, Learning Paradigms and Challenges](https://arxiv.org/pdf/2403.02990) arXiv 2024.
- [Quality, Diversity, and Complexity in Synthetic Data SURVEYING THE EFFECTS OF QUALITY, DIVERSITY, AND COMPLEXITY IN SYNTHETIC DATA FROM LARGE LANGUAGE MODELS](https://arxiv.org/pdf/2412.02980) arXiv 2024.
- [A Survey of Multimodal Large Language Model from A Data-centric Perspective](https://arxiv.org/abs/2405.16640) arXiv 2024.
- [Automatically Correcting Large Language Models : Surveying the Landscape of Diverse Automated Correction Strategies](https://aclanthology.org/2024.tacl-1.27.pdf) TACL 2024.
- [A Survey of LLM × DATA](https://arxiv.org/abs/2505.18458) arXiv 2025.
- [Knowledge Distillation and Dataset Distillation of Large Language Models: Emerging Trends, Challenges, and Future Directions](https://arxiv.org/abs/2504.14772)arXiv 2025.
- [AI Alignment: A Comprehensive Survey](https://arxiv.org/pdf/2310.19852) arXiv 2025.
- [A Survey of Post-Training Scaling in Large Language Models](https://aclanthology.org/2025.acl-long.140.pdf) ACL 2025.
- [Rethinking Data Mixture for Large Language Models: A Comprehensive Survey and New Perspectives](https://arxiv.org/abs/2505.21598) arXiv 2025.

- [Agentic Tool Use in Large Language Models](https://arxiv.org/abs/2604.00835). arXiv 2026.
- [Agentic Environment Engineering for Large Language Models: A Survey of Environment Modeling, Synthesis, Evaluation, and Application](https://arxiv.org/abs/2606.12191). arXiv 2026.
- [The LLM Data Auditor: A Survey on Data-Centric Metrics for Cross-Modal Large Language Models](https://arxiv.org/abs/2601.17717). arXiv 2026.

### Blogs
- [**Synthetic dataset generation techniques: Self-Instruct**](https://huggingface.co/blog/davanstrien/self-instruct) *Daniel van Strien.* 2024
- [**LLM-Driven Synthetic Data Generation, Curation & Evaluation**](https://cobusgreyling.medium.com/llm-driven-synthetic-data-generation-curation-evaluation-33731e33b525) *Cobus Greyling.* 2024
- [**The Rise of Agentic Data Generation**](https://huggingface.co/blog/mlabonne/agentic-datagen) *Maxime Labonne.* 2024
- https://blog.csdn.net/qq_43688587/article/details/148533722 
## 2. Taxonomy

We organize the LLM data lifecycle through an **operation-centered, three-tier taxonomy**. The goal is not merely to separate training stages, but to distinguish **what information-bearing objects exist, how their content or membership is changed, and how available information is presented to and consumed by the model**.

| Tier | Operational question | Scope | Representative examples |
|---|---|---|---|
| **Tier 1: Data Substrates** | What information-bearing artifacts or environments are available? | Corpora, instruction/preference data, benchmarks, reasoning/code resources, trajectories, executable environments | Pretraining corpora, SFT/RL data, math/code benchmarks, tool-use trajectories, agent environments |
| **Tier 2: Data Creation and Selection** | What supervision exists, and how is it created or modified? | Annotation, synthesis, transformation, filtering, diversity/quality/model-aware selection | Distillation, self-instruct, back-translation, symbolic generation, data filtering, influential-data selection |
| **Tier 3: Data Ingestion Strategies** | How, when, how often, and under what context is information consumed? | Packing, contextual conditioning, mixture weighting, curriculum, annealing, replay, retrieval, search, decoding, verification | Sample construction, data mixing, mid-training, multi-stage curricula, RAG, test-time search |

**Placement rule.** Tier 2 changes the supervision or data artifacts that exist; Tier 3 changes how available supervision or information is delivered to and consumed by the model. For example, offline data selection is primarily Tier 2, whereas dynamic data mixing is Tier 3. An agent trajectory is a Tier-1 substrate; generating or filtering trajectories is Tier 2; using them in iterative optimization or test-time interaction is Tier 3.

**Cross-tier methods.** The unit of analysis is the **operation rather than the paper as a whole**. Methods such as rejection-sampling fine-tuning or error-driven preference optimization can span multiple tiers: they may generate/filter supervision in Tier 2 and immediately consume the retained supervision during optimization in Tier 3.


## 3. Data Substrates
### 3.1 General Domain
#### 3.1.1 Pretrain
- [SlimPajama: A 627B Token Cleaned and Deduplicated Version of RedPajama](https://arxiv.org/abs/2411.12372). NeurIPS 2024 Datasets & Benchmarks.
- [Dolma: An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research](https://aclanthology.org/2024.acl-long.840/). ACL 2024.
- [GneissWeb: Preparing High Quality Data for LLMs at Scale](https://arxiv.org/abs/2502.14907). arXiv 2025.
- [Essential-Web v1.0: 24T Tokens of Organized Web Data](https://arxiv.org/abs/2506.14111). arXiv 2025.
#### 3.1.2 SFT
- [FLAN: Scaling Instruction-Finetuned Language Models](https://arxiv.org/abs/2210.11416). JMLR 2024.
- [Dolly: Free Dolly—Introducing the World's First Truly Open Instruction-Tuned LLM](https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm). Databricks Blog 2023.
- [Alpaca: A Strong, Replicable Instruction-Following Model](https://github.com/tatsu-lab/stanford_alpaca). Stanford 2023.
- [Orca: Progressive Learning from Complex Explanation Traces of GPT-4](https://arxiv.org/abs/2306.02707). ICML 2023.
- [Tülu: How Far Can Camels Go?](https://arxiv.org/abs/2306.04751). NeurIPS 2023.
- [Baize: An Open-Source Chat Model with Parameter-Efficient Tuning on Self-Chat Data](https://aclanthology.org/2023.emnlp-main.385/). EMNLP 2023.
#### 3.1.3 RL
- [InstructGPT: Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155). NeurIPS 2022.
- [RLAIF: Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073). NeurIPS 2022.
- [UltraFeedback: Boosting Language Models with High-Quality Feedback](https://arxiv.org/abs/2310.01377). ICML 2024.
- [Tulu 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124). arXiv 2024.
- [ORM/PRM: Let's Verify Step by Step](https://arxiv.org/abs/2305.20050). ICLR 2024.

  
### 3.2 Specific Domain
#### 3.2.1 Reasoning and Code
- [GSM8K: Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168). NeurIPS 2021.
- [MATH: Measuring Mathematical Problem Solving with the MATH Dataset](https://arxiv.org/abs/2103.03874). NeurIPS 2021 Datasets & Benchmarks.
- [OlympiadBench: A Challenging Benchmark for Promoting AGI with Olympiad-Level Bilingual Multimodal Scientific Problems](https://aclanthology.org/2024.acl-long.211/). ACL 2024.
- [AMC 23: AIMO Validation AMC Dataset on Hugging Face](https://huggingface.co/datasets/AI-MO/aimo-validation-amc). 2023.
- [AIME 24: AIMO Validation AIME Dataset on Hugging Face](https://huggingface.co/datasets/AI-MO/aimo-validation-aime). 2024.
- [MetaMath: Bootstrap Your Own Mathematical Questions for Large Language Models](https://arxiv.org/abs/2309.12284). ICLR 2024.
- [MAmmoTH: Building Math Generalist Models through Hybrid Instruction Tuning](https://arxiv.org/abs/2309.05653). ICLR 2024.
- [LILA: A Unified Benchmark for Mathematical Reasoning](https://aclanthology.org/2022.emnlp-main.392/). EMNLP 2022.
- [Arithmo2: Arithmo-Mistral-7B Mathematical Reasoning Model](https://huggingface.co/akjindal53244/Arithmo-Mistral-7B). Hugging Face 2023.
- [MathGenie: Generating Synthetic Data with Question Back-Translation for Enhancing Mathematical Reasoning of LLMs](https://aclanthology.org/2024.acl-long.151/). ACL 2024.
- [OpenMathInstruct-1: A 1.8 Million Math Instruction Tuning Dataset](https://arxiv.org/abs/2402.10176). NeurIPS 2024 Datasets & Benchmarks.
- [LIMO: Less Is More for Reasoning](https://arxiv.org/abs/2502.03387). CoLM 2025.
- [S1: Simple Test-Time Scaling](https://arxiv.org/abs/2501.19393). ArXiv 2025.
- [ResearchMath-14K: Scaling Research-Level Mathematics via Agents](https://arxiv.org/abs/2605.28003). arXiv 2026.
- [HumanEval: Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374). ICML 2021.
- [MBPP: Program Synthesis with Large Language Models](https://arxiv.org/abs/2108.07732). arXiv 2021.
- [MultiPL-E: A Scalable and Extensible Approach to Benchmarking Neural Code Generation](https://arxiv.org/abs/2208.08227). ACL 2022.
- [MdEval: Massively Multilingual Code Debugging](https://arxiv.org/abs/2502.14799). ICLR 2025.
- [CodeAlpaca: An Instruction-Following LLaMA Model for Code Generation](https://github.com/sahil280114/codealpaca). GitHub 2023.
- [WizardCoder: Empowering Code Large Language Models with Evol-Instruct](https://arxiv.org/abs/2306.08568). ICLR 2024.
- [WaveCoder: Widespread and Versatile Enhancement for Code Large Language Models by Instruction Tuning](https://aclanthology.org/2024.acl-long.280/). ACL 2024.
- [Magicoder: Empowering Code Generation with OSS-Instruct](https://arxiv.org/abs/2312.02120). ICML 2024.
- [BigCodeBench: Benchmarking Code Generation with Diverse Function Calls and Complex Instructions](https://arxiv.org/abs/2406.15877). ICLR 2025.
- [McEval: Massively Multilingual Code Evaluation](https://arxiv.org/abs/2411.02310). arXiv 2025.
- [CodeEditorBench: Evaluating Code Editing Capability of Large Language Models](https://arxiv.org/abs/2404.03543). ICLR Workshop 2025.
- [Multi-SWE-bench: A Multilingual Benchmark for Issue Resolving](https://arxiv.org/abs/2504.02605). NeurIPS 2025.
- [SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution](https://arxiv.org/abs/2502.18449). arXiv 2025.
- [SWE-Chat: Coding Agent Interactions from Real Users in the Wild](https://arxiv.org/abs/2604.20779). arXiv 2026.
- [SWE-Playground: Training Versatile Coding Agents in Synthetic Environments](https://arxiv.org/abs/2512.12216). arXiv 2025.

#### 3.2.2 Safety and Alignment
- [TruthfulQA: Measuring How Models Mimic Human Falsehoods](https://aclanthology.org/2022.acl-long.229/). ACL 2022.
- [AlpacaEval: An Automatic Evaluator of Instruction-Following Models](https://arxiv.org/abs/2305.14387). arXiv 2023.
- [MT-Bench: Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). NeurIPS 2023.
- [XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models](https://aclanthology.org/2024.naacl-long.301/). NAACL 2024.
- [WildGuardTest: WildGuard: Open One-Stop Moderation Tools for Safety Risks, Jailbreaks, and Refusals of LLMs](https://arxiv.org/abs/2406.18495). NeurIPS 2024.
- [JailbreakTrigger: JailbreakTrigger: A Standardized Evaluation Framework for Automated Red Teaming](https://arxiv.org/abs/2402.04249). ICML 2024.
- [DoAnythingNow: "Do Anything Now": Characterizing and Evaluating In-The-Wild Jailbreak Prompts on Large Language Models](https://arxiv.org/abs/2308.03825). CCS 2024.
- [WildJailbreak: WildTeaming at Scale: From In-The-Wild Jailbreaks to (Adversarially) Safer Language Models](https://arxiv.org/abs/2406.18510). NeurIPS 2024.
- [ArenaHard: From Live Data to High-Quality Benchmarks — The Arena-Hard Pipeline](https://arxiv.org/abs/2406.11939). arXiv 2024.
- [HarmBench: A Standardized Evaluation Framework for Automated Red Teaming](https://arxiv.org/abs/2402.04249). ICML 2024.
- [HARMONIC: Harnessing LLMs for Tabular Data Synthesis and Privacy Protection](https://arxiv.org/abs/2408.02927). NeurIPS 2024.
- [Enhancing Leakage Attacks on Searchable Symmetric Encryption Using LLM-Based Synthetic Data Generation](https://arxiv.org/abs/2504.20414). arXiv 2025.
- [Model Prompts: Private Text Generation by Seeding Large Language Model Prompts](https://arxiv.org/abs/2502.13193). arXiv 2025.
- [SafeSynthDP: Leveraging Large Language Models for Privacy-Preserving Synthetic Data Generation Using Differential Privacy](https://arxiv.org/abs/2412.20641). arXiv 2024.

#### 3.2.3 Agent and Tool Use
- [API-Bank: A Comprehensive Benchmark for Tool-Augmented LLMs](https://aclanthology.org/2023.emnlp-main.187/). EMNLP 2023.
- [ToolLLM: Facilitating Large Language Models to Master 16000+ Real-World APIs](https://arxiv.org/abs/2307.16789). ICLR 2024.
- [AgentBench: Evaluating LLMs as Agents](https://arxiv.org/abs/2308.03688). ICLR 2024.
- [BFCL: The Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html). ICML 2025.
- [MetaTool: MetaTool Benchmark for Large Language Models — Deciding Whether to Use Tools and Which to Use](https://arxiv.org/abs/2310.03128). ICLR 2024.
- [GAIA: A Benchmark for General AI Assistants](https://arxiv.org/abs/2311.12983). ICLR 2024.
- [ToolSandbox: A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities](https://aclanthology.org/2025.findings-naacl.65/). NAACL 2025 Findings.
- [OpenFunctions: The Berkeley Function Calling Leaderboard (BFCL) V2](https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html). NeurIPS 2024.
- [Toolformer: Language Models Can Teach Themselves to Use Tools](https://arxiv.org/abs/2302.04761). NeurIPS 2023.
- [ToolAlpaca: Generalized Tool Learning for Language Models with 3000 Simulated Cases](https://arxiv.org/abs/2306.05301). arXiv 2023.
- [AgentTuning: Enabling Generalized Agent Abilities for LLMs](https://aclanthology.org/2024.findings-acl.181/). ACL 2024 Findings.
- [APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets](https://arxiv.org/abs/2406.18518). NeurIPS 2024 Datasets & Benchmarks.
- [AgentInstruct: Toward Generative Teaching with Agentic Flows](https://arxiv.org/abs/2407.03502). arXiv 2024.
- [Magnet: Multi-Turn Tool-Use Data Synthesis and Distillation via Graph Translation](https://aclanthology.org/2025.acl-long.1566/). ACL 2025.
- [T1: A Tool-Oriented Conversational Dataset for Multi-Turn Agentic Planning](https://arxiv.org/abs/2505.16986). ACL 2025.
- [The Behavior Gap: Evaluating Zero-Shot LLM Agents in Complex Task-Oriented Dialogs](https://aclanthology.org/2025.findings-acl.1205/). ACL 2025 Findings.
- [TheAgentCompany: Benchmarking LLM Agents on Consequential Real World Tasks](https://arxiv.org/abs/2412.14161). arXiv 2024.
- [WASP: Benchmarking Web Agent Security Against Prompt Injection Attacks](https://arxiv.org/abs/2504.18575). NeurIPS 2025 Datasets & Benchmarks.
- [BUTTON: Facilitating Multi-turn Function Calling for LLMs via Compositional Instruction Tuning](https://arxiv.org/abs/2410.12952). arXiv 2024.
- [TOUCAN: Synthesizing 1.5M Tool-Agentic Data from Real-World MCP Environments](https://arxiv.org/abs/2510.01179). arXiv 2025.
- [FunReason-MT: Overcoming the Complexity Barrier in Multi-Turn Function Calling](https://arxiv.org/abs/2510.24645). arXiv 2025.
- [UniToolCall: Unifying Tool-Use Representation, Data, and Evaluation for LLM Agents](https://arxiv.org/abs/2604.11557). arXiv 2026.
- [WebWorld: A Large-Scale World Model for Web Agent Training](https://arxiv.org/abs/2602.14721). arXiv 2026.
- [ClawGym: A Scalable Framework for Building Effective Claw Agents](https://arxiv.org/abs/2604.26904). arXiv 2026.
- [Agent-World: Scaling Real-World Environment Synthesis for Evolving General Agent Intelligence](https://arxiv.org/abs/2604.18292). arXiv 2026.
- [Nex-N1: Agentic Models Trained via a Unified Ecosystem for Large-Scale Environment Construction](https://arxiv.org/abs/2512.04987). arXiv 2025.
- [ClawEnvKit: Automatic Environment Generation for Claw-Like Agents](https://arxiv.org/abs/2604.18543). arXiv 2026.
- [AgentFrontier: Expanding the Capability Frontier of LLM Agents with ZPD-Guided Data Synthesis](https://arxiv.org/abs/2510.24695). arXiv 2025.
### 3.3 Summary: Substrate Dynamics and Trade-offs

The substrate view highlights a shift from **raw scale toward curated information density**, and—especially for agents—from **stored text/trajectories toward executable environments** that can generate tasks, observations, failures, recovery paths, and verification signals on demand.

## 4. Data Creation and Selection
### 4.1 Annotation
#### 4.1.1 Data Processing
- [Dolma: An Open Corpus of Three Trillion Tokens for Language Model Pretraining Research](https://aclanthology.org/2024.acl-long.840/). ACL 2024.
- [DataComp-LM: In Search of the Next Generation of Training Sets for Language Models](https://arxiv.org/abs/2406.11794). NeurIPS 2024 Datasets & Benchmarks.
- [AutoClean: LLMs Can Prepare Their Training Corpus](https://aclanthology.org/2025.naacl-demo.9/). NAACL 2025.
- [Recycling the Web: A Method to Enhance Pre-training Data Quality and Quantity for Language Models](https://arxiv.org/abs/2506.04689). COLM 2025.
- [Ultra-FineWeb: Efficient Data Filtering and Verification for High-Quality LLM Training Data](https://arxiv.org/abs/2505.05427). arXiv 2025.
- [Token Cleaning: Fine-Grained Data Selection for LLM Supervised Fine-Tuning](https://openreview.net/forum?id=tXkOUS3vLS). ICML 2025.
- [AutoDCWorkflow: LLM-based Data Cleaning Workflow Auto-Generation and Benchmark](https://aclanthology.org/2025.findings-emnlp.410/). EMNLP 2025 Findings.
#### 4.1.2 Prompt Engineering
- [Chain-of-Table: Evolving Tables in the Reasoning Chain for Table Understanding](https://arxiv.org/abs/2401.04398). ICLR 2024.
- [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651). NeurIPS 2023.
- [Code Prompting Elicits Conditional Reasoning Abilities in Text+Code LLMs](https://aclanthology.org/2024.emnlp-main.629/). EMNLP 2024.
- [PE2: Prompt Engineering a Prompt Engineer](https://aclanthology.org/2024.findings-acl.21/). ACL 2024 Findings.
- [OPRO: Large Language Models as Optimizers](https://arxiv.org/abs/2309.03409). ICLR 2024.
### 4.2 Synthesis
#### 4.2.1 Sampling-Based
- [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08585). ICLR 2024.
- [GKD: Generalized Knowledge Distillation for Auto-regressive Sequence Models](https://arxiv.org/abs/2310.03044). ICLR 2024.
- [OKD: Exploring and Enhancing the Transfer of Distribution in Knowledge Distillation for Autoregressive Language Models](https://arxiv.org/abs/2409.12512). EMNLP 2025 Findings.
- [Sequence-Level Knowledge Distillation](https://aclanthology.org/D16-1139/). EMNLP 2016.
- [Distilling Step-by-Step: Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes](https://aclanthology.org/2023.findings-acl.507/). ACL 2023 Findings.
- [Fine-tune-CoT: Large Language Models Are Reasoning Teachers](https://aclanthology.org/2023.acl-long.830/). ACL 2023.
- [Unnatural Instructions: Tuning Language Models with (Almost) No Human Labor](https://aclanthology.org/2023.acl-long.806/). ACL 2023.
- [Bonito: Learning to Generate Instruction Tuning Datasets for Zero-Shot Task Adaptation](https://arxiv.org/abs/2402.11107). ACL 2024 Findings.
- [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://aclanthology.org/2023.acl-long.754/). ACL 2023.
- [WizardLM: Empowering Large Pre-trained Language Models to Follow Complex Instructions](https://arxiv.org/abs/2304.12244). ICLR 2024.
- [AQuilt: Weaving Logic and Self-Inspection into Low-Cost, High-Relevance Data Synthesis for Specialist LLMs](https://aclanthology.org/2025.emnlp-main.293/). EMNLP 2025.
- [Absolute Zero: Reinforced Self-Play Reasoning with Zero Data](https://arxiv.org/abs/2505.03335). ICLR 2025.
- [Synthetic Data RL: Task Definition Is All You Need](https://arxiv.org/abs/2505.17063). arXiv 2025.
- [Condor: Enhance LLM Alignment with Knowledge-Driven Data Synthesis and Refinement](https://aclanthology.org/2025.acl-long.1091/). ACL 2025.
- [Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing](https://arxiv.org/pdf/2406.08464). ICLR 2025.

#### 4.2.2 Data Transformation
- [SODA: Million-Scale Dialogue Distillation with Social Commonsense Contextualization](https://aclanthology.org/2023.emnlp-main.799/). EMNLP 2023.
- [MAmmoTH2: Scaling Instructions from the Web](https://arxiv.org/abs/2405.03548). NeurIPS 2024.
- [Tree-KG: An Expandable Knowledge Graph Construction Framework for Knowledge-Intensive Domains](https://aclanthology.org/2025.acl-long.907/). ACL 2025.
- [Personas: Scaling Synthetic Data Creation with 1,000,000,000 Personas](https://arxiv.org/abs/2406.20094). arXiv 2024.
- [Reformatted Alignment](https://aclanthology.org/2024.findings-emnlp.32/). EMNLP 2024 Findings.

#### 4.2.3 Back-Translation
- [Self-Alignment with Instruction Backtranslation](https://arxiv.org/abs/2308.06259). ICLR 2024.
- [LongForm: Effective Instruction Tuning with Reverse Instructions](https://aclanthology.org/2024.findings-emnlp.414/). EMNLP 2024 Findings.
- [Back-and-Forth Translation: Better Alignment with Instruction Back-and-Forth Translation](https://aclanthology.org/2024.findings-emnlp.777/). EMNLP 2024 Findings.
- [Safer-Instruct: Aligning Language Models with Automated Preference Data](https://aclanthology.org/2024.naacl-long.422/). NAACL 2024.
- [Cycle-Instruct: Fully Seed-Free Instruction Tuning via Dual Self-Training and Cycle Consistency](https://aclanthology.org/2025.emnlp-main.258/). EMNLP 2025.

#### 4.2.4 Human-AI Collaboration
- [SELF-ALIGN: Principle-Driven Self-Alignment of Language Models from Scratch](https://arxiv.org/abs/2305.03047). NeurIPS 2023.
- [Self-Refine: Iterative Refinement with Self-Feedback](https://arxiv.org/abs/2303.17651). NeurIPS 2023.
- [SPIN: Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models](https://arxiv.org/abs/2401.01335). ICML 2024.
- [Self-Critiquing Models for Assisting Human Evaluators](https://arxiv.org/abs/2206.05802). arXiv 2022.
- [AutoIF: Self-Play with Execution Feedback Improves Instruction-Following](https://arxiv.org/abs/2406.13542). ICLR 2025.
- [APT: Improving Specialist LLM Performance with Weakness Case Acquisition and Iterative Preference Training](https://aclanthology.org/2025.findings-acl.1079/). ACL 2025 Findings.
- [SwS: Self-Aware Weakness-Driven Problem Synthesis in Reinforcement Learning for LLM Reasoning](https://arxiv.org/abs/2506.08989). ICLR 2025.
- [Self-Error-Instruct: Generalizing from Errors for LLMs Mathematical Reasoning](https://aclanthology.org/2025.acl-long.417/). ACL 2025.
- [LEMMA: Learning from Errors for Mathematical Advancement in LLMs](https://aclanthology.org/2025.findings-acl.605/). ACL 2025 Findings.
- [RISE: Subtle Errors in Reasoning — Preference Learning via Error-Injected Self-Editing](https://aclanthology.org/2025.acl-long.1506/). ACL 2025.
#### 4.2.5 Symbolic Generation
- [Logic-LM: Empowering Large Language Models with Symbolic Solvers for Faithful Logical Reasoning](https://aclanthology.org/2023.findings-emnlp.248/). EMNLP 2023 Findings.
- [NSR: Large Language Models are Neurosymbolic Reasoners](https://ojs.aaai.org/index.php/AAAI/article/view/29754). AAAI 2024.
- [SR-LCL: Symbolic Regression with a Learned Concept Library](https://proceedings.neurips.cc/paper_files/paper/2024/file/4ec3ddc465c6d650c9c419fb91f1c00a-Paper-Conference.pdf). NeurIPS 2024.
- [SymbCoT: Faithful Logical Reasoning via Symbolic Chain-of-Thought](https://aclanthology.org/2024.acl-long.720/). ACL 2024.
- [ProtoReasoning: Prototypes as the Foundation for Generalizable Reasoning in LLMs](https://arxiv.org/abs/2506.15211). arXiv 2025.
- [Aristotle: Mastering Logical Reasoning with a Logic-Complete Decompose-Search-Resolve Framework](https://aclanthology.org/2025.acl-long.153/). ACL 2025.
- [Com2: A Causal-Guided Benchmark for Exploring Complex Commonsense Reasoning in Large Language Models](https://aclanthology.org/2025.acl-long.785/). ACL 2025.
- [SC-NeuroSymbolic: Sound and Complete Neurosymbolic Reasoning with LLM-Grounded Interpretations](https://arxiv.org/pdf/2507.09751). PMLR 2025.
- [SymbolicThought: Integrating Language Models and Symbolic Reasoning for Consistent and Interpretable Human Relationship Understanding](https://arxiv.org/abs/2507.04189). arXiv 2025.
- [MURI: High-Quality Instruction Tuning Datasets for Low-Resource Languages via Reverse Instructions](https://arxiv.org/pdf/2409.12958). EMNLP 2024 Findings.
- [CSDG: Scaling Synthetic Logical Reasoning Datasets with Context-Sensitive Declarative Grammars](https://aclanthology.org/2024.emnlp-main.301/). EMNLP 2024.
- [NSAR: Enhancing Large Language Models with Neurosymbolic Reasoning for Multilingual Tasks](https://arxiv.org/pdf/2506.02483). arXiv 2025.
- [AdaCoT: Adaptive Multilingual Chain-of-Thought for Cross-Lingual Factual Reasoning](https://arxiv.org/pdf/2501.16154). ACL 2025 Findings.
### 4.3 Selection
#### 4.3.1 Diversity
- [Impossible Distillation for Paraphrasing and Summarization: How to Make High-quality Lemonade out of Small, Low-quality Model](https://aclanthology.org/2024.naacl-long.250/). NAACL 2024.
- [QDIT: Data Diversity Matters for Robust Instruction Tuning](https://aclanthology.org/2024.findings-emnlp.195/). EMNLP 2024 Findings.
- [DEITA: Data-Efficient Instruction Tuning for Alignment](https://arxiv.org/pdf/2312.15685). ICLR 2024.
- [Instag: Instruction Tagging for Analyzing Supervised Fine-Tuning of Large Language Models](https://arxiv.org/abs/2308.07074). ICLR 2024.
- [LESS: Selecting Influential Data for Targeted Instruction Tuning](https://arxiv.org/abs/2402.04333). ICML 2024.
- [Prismatic synthesis: Gradient-based data diversification boosts generalization in llm reasoning](https://arxiv.org/abs/2505.20161). ICLR 2025.
#### 4.3.2 Quality
- [LIFT: Rethinking the Instruction Quality — LIFT Is What You Need](https://arxiv.org/abs/2312.11508). EMNLP 2023 Findings.
- [Prometheus 2: An Open Source Language Model Specialized in Evaluating Other Language Models](https://aclanthology.org/2024.emnlp-main.248/). EMNLP 2024.
- [AlpaGasus: Training a Better Alpaca Model with Fewer Data](https://arxiv.org/abs/2307.08701). ICLR 2024.
- [IFD: Instruction-Following Difficulty Score for Data Selection](https://arxiv.org/html/2308.12032v4). NAACL 2024.
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948). arXiv 2025.
#### 4.3.3 Composite Strategy
- [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206). NeurIPS 2023.
- [MoDS: Model-Oriented Data Selection for Instruction Tuning](https://arxiv.org/abs/2311.15653). arXiv 2023.
- [SelectIT: Selective Instruction Tuning for LLMs via Uncertainty-Aware Self-Reflection](https://arxiv.org/abs/2402.16705). NeurIPS 2024.
- [Dataman: Data Manager for Pre-Training Large Language Models](https://arxiv.org/abs/2502.19363). ICLR 2025.

### 4.4 Summary: Creation and Selection Trade-offs

Across creation and selection methods, the survey highlights three recurring transitions: **teacher distillation → autonomous/self-play generation**, **static quality filtering → model-conditional utility**, and **stored examples → verifier-grounded or environment-generated supervision**. Selection and synthesis increasingly interact through closed loops rather than remaining independent preprocessing stages.


## 5. Data Ingestion Strategies
### 5.1 Efficiency & Effectiveness
#### 5.1.1 Sample Construction
> **Cross-tier note:** this section focuses on the *ingestion/optimization-time role* of sample construction. Methods that generate persistent new supervision (e.g., rejection sampling or targeted error injection) also have a Tier-2 creation component.

- [Packing Analysis: Packing Is More Appropriate for Large Models or Datasets in Supervised Fine-Tuning](https://aclanthology.org/2025.findings-acl.256/). ACL 2025 Findings.
- [Aligning to Thousands of Preferences via System Message Generalization](https://arxiv.org/abs/2405.17977). NeurIPS 2024.
- [CommonIT: Commonality-Aware Instruction Tuning for Large Language Models via Data Partitions](https://aclanthology.org/2024.emnlp-main.561/). EMNLP 2024.
- [Persona-Plug: LLMs + Persona-Plug = Personalized LLMs](https://aclanthology.org/2025.acl-long.461/). ACL 2025.
- [RAFT: Reward ranked finetuning for generative foundation model alignment](https://openreview.net/forum?id=m7p5O7zblY). arXiv 2023.
- [SeaPO: Strategic Error Amplification for Robust Preference Optimization](https://aclanthology.org/2025.findings-emnlp.898/). EMNLP 2025 Findings.
#### 5.1.2 Sample Mixing
- [D4: Improving LLM Pretraining via Document De-Duplication and Diversification](https://arxiv.org/abs/2308.12284). NeurIPS 2023 Datasets & Benchmarks.
- [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://arxiv.org/abs/2305.10429). NeurIPS 2023.
- [QuaDMix: Quality-Diversity Balanced Data Selection for Efficient LLM Pretraining](https://arxiv.org/abs/2504.16511). ICLR 2025.
- [SampleMix: A Sample-Wise Pre-Training Data Mixing Strategy by Coordinating Data Quality and Diversity](https://arxiv.org/abs/2503.01506). ICLR 2025.
- [Predictive Data Selection: The Data That Predicts Is the Data That Teaches](https://arxiv.org/abs/2503.00808). ICML 2025.
- [Qwen2.5-Math Technical Report](https://arxiv.org/abs/2409.12122). arXiv 2024.
- [Qwen2.5-Coder Technical Report](https://arxiv.org/abs/2409.12186). arXiv 2024.
- [Baichuan-M2: Scaling Medical Capability with Large Verifier System](https://arxiv.org/abs/2509.02208). arXiv 2025.

### 5.2 Training Pipeline Optimization
#### 5.2.1 Mid Training
- [Physics of Language Models: Part 3.1, Knowledge Storage and Extraction](https://arxiv.org/abs/2309.14316). arXiv 2024.
- [Phi-4 Technical Report](https://arxiv.org/abs/2412.08905). arXiv 2024.
- [Instruction Pre-Training: Language Models Are Supervised Multitask Learners](https://aclanthology.org/2024.emnlp-main.148/). EMNLP 2024.
- [MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies](https://arxiv.org/abs/2404.06395). arXiv 2024.
- [GLM-4.5: Agentic, Reasoning, and Coding (ARC) Foundation Models](https://arxiv.org/abs/2508.06471). arXiv 2025.
- [OctoThinker: Mid-Training Incentivizes Reinforcement Learning Scaling](https://arxiv.org/abs/2506.20512). ICLR 2025.
- [RA3: Learning to Reason as Action Abstractions with Scalable Mid-Training RL](https://arxiv.org/abs/2509.25810). ICLR 2025.
#### 5.2.2 Multi-Stage Training
- [Kimi k1.5: Scaling Reinforcement Learning with LLMs](https://arxiv.org/abs/2501.12599). arXiv 2025.
- [Does the Order Matter? Curriculum Learning Over Languages](https://aclanthology.org/2024.lrec-main.464/). LREC-COLING 2024.
- [Dump: Automated Distribution-Level Curriculum Learning for RL-based LLM Post-Training](https://arxiv.org/abs/2504.09710). ICLR 2025.
- [InsCL: A Data-Efficient Continual Learning Paradigm for Fine-Tuning Large Language Models with Instructions](https://aclanthology.org/2024.naacl-long.37/). NAACL 2024.
- [How abilities in large language models are affected by supervised fine-tuning data composition](https://aclanthology.org/2024.acl-long.12). ACL 2024.
- [SDFT: Self-Distillation Bridges Distribution Gap in Language Model Fine-Tuning](https://aclanthology.org/2024.acl-long.58/). ACL 2024.
- [Exploring Forgetting in Large Language Model Pre-Training](https://aclanthology.org/2025.acl-long.105/). ACL 2025.

### 5.3 Capability Alignment Strategies
#### 5.3.1 Constraint
- [SimPO: Simple Preference Optimization with a Reference-Free Reward](https://arxiv.org/abs/2405.14734). NeurIPS 2024.
- [KTO: Model Alignment as Prospect Theoretic Optimization](https://arxiv.org/abs/2402.01306). ICML 2024.
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948). arXiv 2025.
- [Function Vectors: Unlocking the Power of Function Vectors for Characterizing and Mitigating Catastrophic Forgetting](https://arxiv.org/abs/2502.11019). ICLR 2025.
- [Spurious Forgetting in Continual Learning of Language Models](https://arxiv.org/abs/2501.13453). ICLR 2025.
#### 5.3.2 Cognitive Alignment
- [CDS: Data Synthesis Method Guided by Cognitive Diagnosis Theory](https://aclanthology.org/2025.findings-acl.439/). ACL 2025 Findings.
- [CDT: A Comprehensive Capability Framework for Large Language Models Across Cognition, Domain, and Task](https://aclanthology.org/2025.findings-emnlp.199/). EMNLP 2025 Findings.
- [Cognitive Behaviors That Enable Self-Improving Reasoners](https://openreview.net/forum?id=QGJ9ttXLTy). CoLM 2025.

### 5.4 Truthfulness & Consistency
#### 5.4.1 Consistency
- [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171). ICLR 2023.
- [Universal Self-Consistency for Large Language Model Generation](https://arxiv.org/abs/2311.17311). ICLR 2024.
- [Multiagent Debate: Improving Factuality and Reasoning in Language Models](https://arxiv.org/abs/2305.14325). ICML 2024.
- [Generative Verifiers: Reward Modeling as Next-Token Prediction](https://arxiv.org/abs/2408.15240). ICLR 2025.
- [MMBoundary: Advancing MLLM Knowledge Boundary Awareness through Reasoning Step Confidence Calibration](https://aclanthology.org/2025.acl-long.802.pdf). ACL 2025.
- [Self-Certainty: Scalable Best-of-N Selection for Large Language Models via Self-Certainty](https://arxiv.org/abs/2502.18581). NeurIPS 2025.
#### 5.4.2 RAG
- [RAG-HAT: A Hallucination-Aware Tuning Pipeline for LLM in Retrieval-Augmented Generation](https://aclanthology.org/2024.emnlp-industry.113/). EMNLP 2024 Industry Track.
- [TRAQ: Trustworthy Retrieval-Augmented Question Answering via Conformal Prediction](https://aclanthology.org/2024.naacl-long.210/). NAACL 2024.
- [SEER: Self-Aligned Evidence Extraction for Retrieval-Augmented Generation](https://aclanthology.org/2024.emnlp-main.178/). EMNLP 2024.
- [Rowen: Adaptive Retrieval-Augmented Generation for Hallucination Mitigation in LLMs](https://arxiv.org/abs/2402.10612). SIGIR 2025.
#### 5.4.3 Decoding
- [DOLA: Decoding by Contrasting Layers Improves Factuality in Large Language Models](https://arxiv.org/pdf/2309.03883). ICLR 2024.
- [CAD: Context-Aware Decoding Reduces Hallucinations in Large Multilingual Machine Translation Models](https://aclanthology.org/2024.eacl-long.155/). EACL 2024.
- [ROSE: Reverse Prompt Contrastive Decoding Boosts Safety of Instruction-Tuned LLMs](https://aclanthology.org/2024.findings-acl.814/). ACL 2024 Findings.
### 5.5 Summary

Data ingestion spans both **training-time scheduling** and **runtime information use**. Training-time methods determine how supervision is organized, weighted, ordered, replayed, or conditionally presented; runtime methods determine when self-generated or external evidence is retrieved, searched, decoded, or verified.

## 6. Cross-Tier Synthesis

The lifecycle view exposes several recurring transitions that are less visible when datasets, synthesis, selection, training schedules, and agent systems are studied separately:

1. **Static data quality → model-conditional utility.** Data usefulness increasingly depends on the target model's current loss, confidence, errors, capability state, and learnability frontier.
2. **Instance-level annotation → system-level specification and verification.** As synthesis becomes more autonomous, human effort shifts toward task specification, verifier design, environment construction, governance, and exception handling.
3. **Stored artifacts → executable data-producing environments.** Agentic data increasingly includes environments that generate tasks, actions, observations, failures, recovery trajectories, and reward signals on demand.
4. **Offline data preparation → adaptive runtime information acquisition.** Retrieval, search, verification, and test-time compute extend data optimization beyond parameter training.

These trends motivate treating data engineering as the joint design of **artifacts, transformations, and adaptive information-use policies**.

## 7. Future Trends

### 7.1 Data Resources and Governance

#### 7.1.1 Domain-Specific Data Scarcity
- [CRAFT Your Dataset: Task-Specific Synthetic Dataset Generation Through Corpus Retrieval and Augmentation](https://arxiv.org/abs/2409.02098). TACL 2025.
- [ResearchMath-14K: Scaling Research-Level Mathematics via Agents](https://arxiv.org/abs/2605.28003). arXiv 2026.

#### 7.1.2 Cross-Domain Data Reutilization
- [Synthetic Continued Pretraining](https://arxiv.org/abs/2409.07431). ICLR 2025.

#### 7.1.3 Data Sensitivity and Privacy
- [Differentially Private Synthetic Data via Foundation Model APIs 2: Text](https://arxiv.org/abs/2403.01749). ICML 2024.
- [WASP: Benchmarking Web Agent Security Against Prompt Injection Attacks](https://arxiv.org/abs/2504.18575). NeurIPS 2025 Datasets & Benchmarks.

### 7.2 Data Creation and Selection

#### 7.2.1 Agentic Data Pipelines and Closed-Loop Flywheels
- [DataDreamer: A Tool for Synthetic Data Generation and Reproducible LLM Workflows](https://aclanthology.org/2024.acl-long.208/). ACL 2024.
- [Recycling the Web: A Method to Enhance Pre-training Data Quality and Quantity for Language Models](https://arxiv.org/abs/2506.04689). COLM 2025.
- [AgentFrontier: Expanding the Capability Frontier of LLM Agents with ZPD-Guided Data Synthesis](https://arxiv.org/abs/2510.24695). arXiv 2025.
- [Nex-N1: Agentic Models Trained via a Unified Ecosystem for Large-Scale Environment Construction](https://arxiv.org/abs/2512.04987). arXiv 2025.

#### 7.2.2 Multi-source Synthesis
- [Condor: Enhance LLM Alignment with Knowledge-Driven Data Synthesis and Refinement](https://aclanthology.org/2025.acl-long.1091/). ACL 2025.
- [CRAFT Your Dataset: Task-Specific Synthetic Dataset Generation Through Corpus Retrieval and Augmentation](https://arxiv.org/abs/2409.02098). TACL 2025.

#### 7.2.3 User Collaboration
- [Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing](https://arxiv.org/abs/2406.08464). ICLR 2025.

#### 7.2.4 Cross-modal Knowledge Utilization
- [TextHarmony: A Unified Architecture for Multimodal LLMs Integrating Vision, Language and Diffusion](https://arxiv.org/abs/2407.16364). NeurIPS 2024.

#### 7.2.5 Data Efficiency
- [LESS: Selecting Influential Data for Targeted Instruction Tuning](https://arxiv.org/abs/2402.04333). ICML 2024.

#### 7.2.6 Length-Aware Data Synthesis and Selection
- [Stop Overthinking: A Survey on Efficient Reasoning for Large Language Models](https://arxiv.org/abs/2503.16419). TMLR 2025.

#### 7.2.7 Model-Aware Filtering
- [SeaPO: Strategic Error Amplification for Robust Preference Optimization](https://aclanthology.org/2025.findings-emnlp.898/). EMNLP 2025 Findings.
- [AgentFrontier: Expanding the Capability Frontier of LLM Agents with ZPD-Guided Data Synthesis](https://arxiv.org/abs/2510.24695). arXiv 2025.

### 7.3 Data Ingestion Strategies

#### 7.3.1 Unified Post-Training
- [SRFT: A Single-Stage Method with Supervised and Reinforcement Fine-Tuning for Reasoning](https://arxiv.org/abs/2506.19767). arXiv 2025.

#### 7.3.2 Cross-Stage Data Reutilization
- [Physics of Language Models: Part 3.1, Knowledge Storage and Extraction](https://arxiv.org/abs/2309.14316). arXiv 2024.

#### 7.3.3 Data Unlearning
- [Large Language Model Unlearning](https://arxiv.org/abs/2310.10683). NeurIPS 2024.

#### 7.3.4 Test-Time Strategy
- [CarBoN: Calibrated Best-of-N Sampling Improves Test-Time Reasoning](https://arxiv.org/abs/2510.15674). arXiv 2025.
- [Self-Certainty: Scalable Best-of-N Selection for Large Language Models via Self-Certainty](https://arxiv.org/abs/2502.18581). NeurIPS 2025.


## Citation

If you use this repository or the taxonomy in your research, please cite the accompanying survey:

```bibtex
@article{rao2025datacentric,
  title   = {A Data-Centric Perspective on the Lifecycle of Large Language Models},
  author  = {Rao, Jun and Liu, Xuebo and Yan, Haotian and Shen, Junjie and Mo, Haosi and
             Dong, Yanghaopeng and Yan, Zihao and Wang, Ziyi and Lin, Zepeng and Meng, Xiaojun and
             Yu, Zixiong and Deng, Liqun and Wei, Jiansheng and Wang, Yunhe and Zhang, Min},
  journal = {TechRxiv},
  year    = {2025},
  doi     = {10.36227/techrxiv.176620610.03288677/v1},
  url     = {https://doi.org/10.36227/techrxiv.176620610.03288677/v1}
}
```

For GitHub-native citation support, we also recommend adding a `CITATION.cff` file to the repository root.

## Contributing

Contributions are welcome. Please open an issue or pull request to add a paper, dataset, benchmark, correction, or missing link.

To keep the list consistent:

1. **Use primary sources whenever possible** — official paper, ACL Anthology, OpenReview, arXiv, or official project page.
2. **Place resources by operation, not only by training stage or application domain.**
3. **Use cross-tier notes when needed.** A method may appear under the tier corresponding to the operation being discussed while retaining a secondary role elsewhere.
4. **Avoid duplicates.** Prefer the formally published version over an arXiv duplicate when both are available.
5. **Keep entries concise:** `Title — venue/year — link`.
6. **For new 2026+ work, briefly explain why it changes or extends the taxonomy when the placement is non-obvious.**

Suggested pull-request title:

```text
[Add] <Paper / Dataset / Benchmark Name> → <Section>
```

## Acknowledgements

We thank the authors of the papers, datasets, benchmarks, and open-source resources collected here, as well as community contributors who help keep the list accurate and up to date.

---

<div align="center">

**Data is not only what a model trains on — it is also what gets created, selected, scheduled, retrieved, verified, and regenerated throughout the model lifecycle.**

</div>
