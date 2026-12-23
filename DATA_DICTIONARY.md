# Data dictionary

## Identifiers

| Column | Meaning |
|---|---|
| `image_id` | DOCCI example identifier of the source image, such as `train_04379` or `qual_dev_00021`. Also called `example_id` or `source_image_id`. |
| `encoder_name` | Describer: `internvl_chat_internvl`, `qwen-vl_chat_qwen-vl`, `openai_responses_gpt-5.4-mini` or `doubao_chat_doubao-seed-2-0-mini-260428`. Also called `describer`. |
| `decoder_name` | Generator: `zimage`, `qwen` (Qwen-Image), `flux` (FLUX.1-schnell) or `ernie` (ERNIE-Image). Also called `generator`. |
| `prompt_level` | Description level `L1` to `L4`; `L5` and `L6` in X11; `P1`, `P2`, ... for cumulative L4 prefixes in X1. Also called `level`. |
| `generation_seed` | Generation seed. The main grid uses 2026; the seed audits add 2027 and 2028. |
| `task_id`, `candidate_id`, `display_label` | Ranking task and the candidate shown to the annotator or judge. |

A trajectory is one source image, describer and generator followed across the levels.

## Scores

| Column | Meaning |
|---|---|
| `clip_I_G_global` | Cosine similarity of the CLIP image embeddings of source and reconstruction |
| `dino_I_G_global` | Cosine similarity of the DINOv2 embeddings |
| `lpips_I_G_global_quality` | LPIPS-Q, one minus the AlexNet LPIPS distance |
| `*_inst`, `*_bg` | The same metrics on the detected foreground and on the mask complement |
| `clip_T_G_*`, `clip_T_I_*` | CLIP similarity of the description with the reconstruction and with the source image |
| `predicted_human_calibrated_score` | Calibrated scorer value (Section 3.3) |

Higher values mean closer resemblance for every score. Rates and agreements are stored as proportions.

## Main tables

| File | Rows | Content |
|---|---|---|
| `metrics/reconstruction_metrics.csv` | 32,000 | Main grid: 500 source images, 4 describers, 4 generators, 4 levels, seed 2026 |
| `metrics/full_benchmark_diagnostic_scores.csv` | 32,000 | Main grid with text-image scores and the calibrated score |
| `metrics/seed_metrics.csv` | 4,800 | L1 and L4 seed audit: 50 source images, 16 model pairs, seeds 2026 to 2028 |
| `metrics/control_scores.csv` | 4,400 | DOCCI and truncation controls (column `condition`) |
| `metrics/pipeline_consistency_differences.csv` | 48 | Rerun minus original scores of the 48 environment-check cells |
| `descriptions/caption_texts.csv` | 8,000 | One row per source image, describer and level, with word count |
| `descriptions/original/*.jsonl` | 500 per file | Full describer responses (L1 to L4, OBJECTS) |
| `descriptions/objects/*.jsonl` | 500 per file | Object lists and background phrases |
| `descriptions/truncation/control_trunc_texts.csv` | 200 | L3, L4 and sentence-truncated L4 texts of the truncation control |
| `annotations/Annotator_A_calibration.csv` | 4,800 | Calibration study: 1,200 tasks of four L4 candidates, ranked by the author |
| `annotations/Annotator_{A,B,C}_crosslevel.csv` | 480 each | Cross-level study: 120 tasks of four candidates, one per level |
| `judges/calibration_results.csv`, `judges/crosslevel_results.csv` | 1,200 and 6,400 | Parsed judge rankings (`ranking_json`), rationale and parse status. In `crosslevel_results.csv`, `ranking_json` uses `display_label` from `judges/crosslevel_tasks.csv`, while letters in `reason` follow the original judge task named in `raw_response_path`. |
| `judges/*_tasks.csv` | | Candidates of each judge task, with the human rank where one exists |

`human_rank` is 1 for the closest reconstruction. Annotator A is the author; B and C are the non-author annotators.

## Revision folders

Each folder under `revision_experiments/` keeps the data an analysis reads and the tables it writes. Column names follow the conventions above. Intervals are stored as `ci_low` and `ci_high` or `low` and `high`, and are 95% percentile intervals from resampling source images unless a file states otherwise. The scripts that write each table are listed in `README.md`.
