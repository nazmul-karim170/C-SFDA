<div align="center">

# C-SFDA: A Curriculum Learning Aided Self-Training Framework for Efficient Source Free Domain Adaptation

**Nazmul Karim, Niluthpol Chowdhury Mithun, Abhinav Rajvanshi, Han-pang Chiu, Supun Samarasekera, Nazanin Rahnavard**

[![CVPR 2023](https://img.shields.io/badge/CVPR-2023-1f6feb.svg)](https://openaccess.thecvf.com/content/CVPR2023/html/Karim_C-SFDA_A_Curriculum_Learning_Aided_Self-Training_Framework_for_Efficient_Source_CVPR_2023_paper.html)
[![arXiv](https://img.shields.io/badge/arXiv-2303.17132-b31b1b.svg?logo=arXiv)](https://arxiv.org/abs/2303.17132)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Paper (CVF)](https://openaccess.thecvf.com/content/CVPR2023/papers/Karim_C-SFDA_A_Curriculum_Learning_Aided_Self-Training_Framework_for_Efficient_Source_CVPR_2023_paper.pdf) ·
[arXiv](https://arxiv.org/abs/2303.17132) ·
[Source models](https://drive.google.com/drive/folders/16vTNNzzAt4M1mmeLsOxSFDRzBogaNkJw?usp=sharing) ·
[Citation](#citation)

</div>

## TL;DR

Source-free domain adaptation (SFDA) adapts a source-trained model to an unlabeled target domain without access to the source data. Most SFDA methods self-train on refined pseudo-labels. That approach has two problems: noisy pseudo-labels get memorised early in training, and the refinement step needs a large memory bank. **C-SFDA** replaces refinement with **selection**. An EMA teacher averages its predictions over several augmentations. A pseudo-label counts as reliable only when its confidence is high and its uncertainty across augmentations is low, judged against batch-adaptive thresholds with no per-dataset tuning. A **curriculum** first trains the student only on the reliable labels, then gradually adds the less reliable ones through a label-propagation loss, and a label-free contrastive loss guards against memorisation. C-SFDA improves on the previous state of the art on Office-31, Office-Home, VisDA-C and DomainNet-126, and also extends to semantic segmentation.

## Method

<p align="center">
  <img src="docs/assets/csfda_overview.svg" alt="C-SFDA overview: EMA teacher with augmentation-averaged predictions, confidence/uncertainty-based pseudo-label selection, curriculum-weighted student objective" width="900">
</p>

The total loss is $\mathcal{L}_{tot} = \mu_r \mathcal{L}^R_{ce} + (1-\mu_r)\mathcal{L}_P + \mu_c \mathcal{L}_C$. Here $\mu_r$ starts at 1 and decreases with the batch difficulty $d = \tau_u/\tau_c$, and $\mu_c$ starts at 0.5 and decays exponentially (Sec. 3 of the paper).

## Results

Numbers are copied from the paper (arXiv:2303.17132). "Previous best" is the strongest source-free baseline listed in the same table. See the paper for every baseline and for the segmentation results (Tables 5–7).

**Summary** (average accuracy %)

| Benchmark | Backbone | Paper table | Previous best (source-free) | C-SFDA |
|---|---|---|---|---|
| Office-31 (6 shifts) | ResNet-50 | Table 1 | 90.1 (A²Net, SFDA-DE) | **90.5** |
| Office-Home (12 shifts) | ResNet-50 | Table 2 | 72.9 (SFDA-DE) | **73.5** |
| VisDA-C (per-class avg.) | ResNet-101 | Table 3 | 86.8 (AdaContrast) | **87.8** |
| VisDA-C, online | ResNet-101 | Table 3 | 78.7 (AdaContrast) | **82.1** |
| DomainNet-126 (7 shifts) | ResNet-50 | Table 4 | 67.8 (AdaContrast) | **69.0** |
| DomainNet-126, online | ResNet-50 | Table 4 | 62.6 (AdaContrast) | **63.1** |

**Office-31** (Table 1)

| A→D | A→W | D→A | D→W | W→A | W→D | Avg. |
|---|---|---|---|---|---|---|
| 96.2 | 93.9 | 77.3 | 98.8 | 77.9 | 99.7 | 90.5 |

**Office-Home** (Table 2)

| Ar→Cl | Ar→Pr | Ar→Rw | Cl→Ar | Cl→Pr | Cl→Rw | Pr→Ar | Pr→Cl | Pr→Rw | Rw→Ar | Rw→Cl | Rw→Pr | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 60.3 | 80.2 | 82.9 | 69.3 | 80.1 | 78.8 | 67.3 | 58.1 | 83.4 | 73.6 | 61.3 | 86.3 | 73.5 |

**VisDA-C, train → validation** (per-class accuracy %, Table 3)

| Setting | plane | bike | bus | car | horse | knife | mcycle | person | plant | sktbrd | train | truck | Avg. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C-SFDA | 97.6 | 88.8 | 86.1 | 72.2 | 97.2 | 94.4 | 92.1 | 84.7 | 93.0 | 90.7 | 93.1 | 63.5 | 87.8 |
| C-SFDA (online) | 95.9 | 75.6 | 88.4 | 68.1 | 95.4 | 86.1 | 94.5 | 82.0 | 89.2 | 80.2 | 87.3 | 43.8 | 82.1 |

**DomainNet-126** (Table 4)

| Setting | R→C | R→P | P→C | C→S | S→P | R→S | P→R | Avg. |
|---|---|---|---|---|---|---|---|---|
| C-SFDA | 70.8 | 71.1 | 68.5 | 62.1 | 67.4 | 62.7 | 80.4 | 69.0 |
| C-SFDA (online) | 61.6 | 67.4 | 61.3 | 55.1 | 63.2 | 54.8 | 78.5 | 63.1 |

## Installation

These are the instructions that come with the code. They were not re-tested for this README update.

```bash
conda create -n domain_ada python=3.8
conda activate domain_ada
pip3 install torch==1.8.1+cu111 torchvision==0.9.1+cu111 -f https://download.pytorch.org/whl/torch_stable.html
pip install hydra-core numpy omegaconf scikit-learn tqdm wandb
```

(The original instructions list `sklearn`, a deprecated alias of `scikit-learn` on PyPI.) The experiments were run on 2 NVIDIA RTX A40 GPUs. Runs log to Weights & Biases by default (`use_wandb: true` in `configs/root.yaml`).

## Data preparation

`${DATA_ROOT}` defaults to `./data/` (`configs/data/basic.yaml`). Override it with `data.data_root=${DATA_ROOT}`.

**VisDA-C.** Download from [VisDA 2017](https://github.com/VisionLearningGroup/taskcv-2017-public/tree/master/classification):

```text
${DATA_ROOT}/VISDA-C/
├── train/
├── validation/
├── train_list.txt
└── validation_list.txt
```

**DomainNet-126.** Download the cleaned [DomainNet](http://ai.bu.edu/M3SDA/) and use the 126-class, 4-domain subset of [MME](https://arxiv.org/abs/1904.06487):

```text
${DATA_ROOT}/domainnet-126/
├── real/  sketch/  clipart/  painting/
└── real_list.txt  sketch_list.txt  clipart_list.txt  painting_list.txt
```

The `*_list.txt` image lists are not included in this repository: `data/VisDA-C/` and `data/DomainNet/` only contain placeholder notes. Each line is `<relative image path> <class index>`, parsed by `image_list.py` (the same format as in [AdaContrast](https://github.com/DianCh/AdaContrast)).

**Office-31 / Office-Home.** Download [Office-31](https://drive.google.com/file/d/0B4IapRTv9pJ1WGZVd1VDMmhwdlE/view) and [Office-Home](https://drive.google.com/file/d/0B81rNlvomiwed0V1YUxQdC1uOTg/view). The scripts in `Office/` follow [SHOT](https://github.com/tim-learn/SHOT) and read `./data/<dset>/<domain>_list.txt` relative to `Office/`.

## Reproducing the paper

The configuration system is [Hydra](https://github.com/facebookresearch/hydra). Outputs go to `./output` (`workdir=` to change). The scripts below are the ones provided with the code and were not re-run for this README update.

| Paper table | Stage | Command |
|---|---|---|
| Table 3 (VisDA-C) | source training (seeds 2020–2022) | `bash train_source_VisDA.sh` |
| Table 3 (VisDA-C) | target adaptation | `bash train_target_VisDA.sh` (set `SRC_MODEL_DIR` inside the script) |
| Table 4 (DomainNet-126) | source training | `bash train_source_DomainNet.sh <SOURCE_DOMAIN>` |
| Table 4 (DomainNet-126) | target adaptation | `bash train_target_DomainNet.sh <SOURCE_DOMAIN> <TARGET_DOMAIN> <SRC_MODEL_DIR>` |
| Table 2 (Office-Home) | source / target | `cd Office && bash office-home_source.sh && bash office_home_target.sh` |
| Table 1 (Office-31) | source | `cd Office && bash office_31_source.sh` |

Set `export CUDA_VISIBLE_DEVICES=...` first; the original runs used several GPUs with DDP. The provided `office_home_target.sh` runs the Art → others shift (`--s 0`); change `--s` for the other source domains. There is no Office-31 target script: run `Office/target_office_csfda.py --dset office` in the same way. If a run stops without an error message, set `HYDRA_FULL_ERROR=1`.

## Pretrained checkpoints

Source models for VisDA-C and DomainNet-126 from 3 seeds (2020, 2021, 2022) are available on [Google Drive](https://drive.google.com/drive/folders/16vTNNzzAt4M1mmeLsOxSFDRzBogaNkJw?usp=sharing). Target adaptation loads `best_<src_domain>_<seed>.pth.tar` from `model_tta.src_log_dir`. No adapted (target) checkpoints have been released.

## Repository structure

```text
C-SFDA/
├── main_csfda.py              # Hydra entry point (source training or target adaptation)
├── source.py                  # source-model training
├── target_csfda.py            # C-SFDA target adaptation
├── classifier.py, Model.py    # backbone + bottleneck + classifier
├── Contrastive_loss.py        # contrastive loss
├── image_list.py              # list-file dataset
├── utils_csfda.py, autoaugment.py
├── configs/                   # Hydra configs (data, learn, model_src, model_tta, optim)
├── train_{source,target}_{VisDA,DomainNet}.sh
├── Office/                    # Office-31 / Office-Home pipeline (SHOT-style)
├── data/                      # placeholders for dataset lists
└── docs/assets/               # README diagram
```

## Known issues

These were found by reading the code and scripts; they are documented here but the code itself has not been modified.

- The source scripts (`train_source_VisDA.sh`, `train_source_DomainNet.sh`) set `data.data_root="${PWD}/datasets"`, while the target scripts use `${PWD}/data`. Use one data root for both stages.
- The image lists that the previous README said were provided under `./data/VISDA-C/` are not in the repository.
- `Office/image_source.py:135,168,232,235` and `Office/target_office_csfda.py:221,348,351,459,462,681` call `iterator.next()`, which fails on PyTorch 2.x (use the PyTorch 1.8.1 setup above).
- `Office/moco/__pycache__/*.pyc` compiled files are committed to the repository.

## Citation

```bibtex
@inproceedings{karim2023c,
  title={C-SFDA: A Curriculum Learning Aided Self-Training Framework for Efficient Source Free Domain Adaptation},
  author={Karim, Nazmul and Mithun, Niluthpol Chowdhury and Rajvanshi, Abhinav and Chiu, Han-pang and Samarasekera, Supun and Rahnavard, Nazanin},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={24120--24131},
  year={2023}
}
```

## Acknowledgements

This code builds on [AdaContrast](https://github.com/DianCh/AdaContrast) (VisDA-C / DomainNet pipeline) and [SHOT](https://github.com/tim-learn/SHOT) (Office pipeline). The work was done in part during an internship at SRI International.

## License

Released under the [MIT License](LICENSE).

Questions: nazmul.karim170@gmail.com
