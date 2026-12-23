# LADDER: data and analysis code

This archive accompanies the manuscript "LADDER: A level-wise framework for evaluating description detail in image-to-text-to-image reconstruction" and its Supplementary Material. It holds the identifiers of the selected DOCCI images, the describer prompts, the returned descriptions, the generation settings, per-image scores, anonymized human rankings, parsed judge outputs and the analysis scripts. It holds no images and no model weights. Paths that begin with `external_images/` or `external_refs/` name files that are not included. The DOCCI photographs and descriptions are available from the DOCCI release under CC BY 4.0.

## Contents

| Path | Content |
|---|---|
| `source_ids/` | Source images of the main grid (500), the calibration study (100), the cross-level study (30, of which 27 lie outside the calibration study), the length controls of Table 4 (50), the seed audits (50) and the environment check (48 cells) |
| `sampling/` | Selection settings and the 500 selected image-description pairs (Section S4) |
| `prompts/` | Describer instruction prompt (`describer_instruction.md`), request scripts, background-phrase script and settings |
| `descriptions/` | L1 to L4 descriptions and object lists of the four describers, and the truncated L4 texts |
| `generation/` | ComfyUI workflows and generator settings |
| `evaluation/regional/` | Consensus object lists used for detection |
| `metrics/` | Per-image scores of the main grid, the L1 and L4 seed audit, the length controls and the environment check |
| `annotations/` | Human rankings of the calibration and cross-level studies, scorer folds and weights |
| `judges/` | Judge tasks and parsed rankings, QA and text-image results, judge settings |
| `figure_data/` | Plotted values of Fig. 11 and Figs. S6 to S8 |
| `revision_experiments/` | Data and result tables of the analyses listed below |
| `analysis/` | Scripts of the original analyses (`original/`) and the revision analyses (`revision/`) |
| `environment/` | Software versions |

`DATA_DICTIONARY.md` describes the identifiers and the columns of the main tables.

| Folder | Analysis | Location in the paper |
|---|---|---|
| `X1` | Prefix control: L1 to L4 and cumulative L4 prefixes rendered in one run | Section S9, Table S6, Fig. S8 |
| `X1b` | DOCCI and Table 4 renders compared with the prefix-run renders | Section S9 |
| `X2` | DreamSim-Q scores and agreement with human rankings | Section S14, Table S12 |
| `X3` | Agreement with human rankings and paired differences | Tables 7 and 8, Table S5 |
| `X3b` | DreamSim-anchored rankers | Section S14, Table S12 |
| `X4` | Noise simulation | Section S12, Table S8 |
| `X4b` | Four-level seed audit | Section 4.1, Fig. 7, Fig. S3, Tables S7 and S8 |
| `X5` | Clustered factorial tests and mixed models | Section S12, Table S9 |
| `X5b` | Word count within L4 | Section S12, Table S10 |
| `X6` | Environment offsets and DOCCI contrasts | Table 4, Table S11, Fig. S7 |
| `X7` | Automatic audit of the mask complement | Section S10 |
| `X8` | Factual audit of L1 to L4 | Section S15, Table S13, Fig. S11 |
| `X8b` | Visual support for the appended claims | Section S17, Table S15 |
| `X11` | Extensions L5 and L6 | Section S16, Table S14, Fig. S12 |

## Running the checks

From the root of the extracted archive, with Python 3.13, NumPy 2.5 and pandas 3.0 (`environment/software_versions.md` lists all versions):

    sha256sum -c --quiet MANIFEST.sha256
    python -B replay_updates.py

The second command checks the manifest, the X1 level means and the tables of X3b, X4b, X8, X8b and X11 against values recomputed from the archived data. It writes only to a temporary directory.

The revision analyses run from the root and write to `reproduction/`:

    python analysis/revision/x1b_compare.py
    python analysis/revision/x2x3_rankings.py
    python analysis/revision/x4_noise.py
    python analysis/revision/x6_joint_bootstrap.py
    Rscript --vanilla analysis/revision/x5_models.R
    Rscript --vanilla analysis/revision/x5b_wordcount.R

The scripts in `analysis/original/`, `prompts/`, `revision_experiments/X4b/generation/` and `revision_experiments/X3b/training_reference/` record how descriptions, images, scores and rankers were produced. They need the images, model weights or services, which are not included.

## Notes

- Annotator A is the author. Annotators B and C are the two non-author annotators.
- Some raw judge requests and responses could not be recovered. The parsed rankings, rationales and parse status of every task are included.
- A few Qwen-VL and InternVL descriptions switch to Chinese within a sentence. They are kept as returned, since the generators received them in this form.
- The X8 and X8b labels come from an automated evaluator (Gemini 4 Neon, Medium setting), not from human annotators.
- In X11, a continuation request that returned `NO_NEW_DETAIL` reuses the render and score of the preceding level.
