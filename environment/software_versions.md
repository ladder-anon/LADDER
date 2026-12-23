# Software versions

- ComfyUI 0.19.1: main grid (May 2026) and the L1 and L4 seed audit of Section S6 (July 2026). The installation stayed at this version from 2026-04-15 until the update to 0.37.0 on 2026-09-25.
- ComfyUI 0.37.0: DOCCI reconstructions, truncation control, prefix control (X1), four-level seed audit (X4b) and the L5 and L6 extension (X11). `environment/RC1/` lists the custom nodes, checkpoints and their hashes, Python packages and GPU of this installation.
- The generation scripts write each description into the CLIPTextEncode node of the workflow. The ERNIE workflow therefore omits the prompt-enhancer branch, and the description reaches the text encoder unchanged.
- Detection and segmentation (Section S10): torch 2.6.0+cu124, torchvision 0.21.0+cu124, Transformers 5.9.0, Grounding DINO base, SAM ViT-H (`sam_vit_h_4b8939.pth`), on an RTX 3090.
- DreamSim (X2): official `dreamsim` package; `analysis/config/X2/` lists the runtime settings and checkpoint hashes.
- Statistics: Python 3.13.12 with NumPy 2.5.0, pandas 3.0.3, Pillow 12.2.0 and matplotlib 3.11.0 (`pip_freeze.txt`); R 4.5.3 with clubSandwich 0.7.1, lme4 2.0.6, lmerTest 3.2.1, plm 2.6.7 and data.table 1.18.6.
