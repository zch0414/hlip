# HLIP
> Official PyTorch implementation of the following paper:\
> Towards Scalable Language-Image Pre-training for 3D Medical Imaging\
> University of Michigan\
> [![TMLR](https://img.shields.io/badge/TMLR-accepted-success.svg)](https://openreview.net/forum?id=WxHf4EcBWA)&nbsp; [![Ablation Blog](https://img.shields.io/badge/Ablation%20Blog-read-blue.svg)](https://zch0414.github.io/hlip_ablation/)&nbsp; [![Benchmark Blog](https://img.shields.io/badge/Benchmark%20Blog-read-blue.svg)](https://zch0414.github.io/hlip_benchmark/)&nbsp; [![huggingface weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-yellow)](https://huggingface.co/collections/zch0414/hlip)&nbsp;



## Overview
<p align="center">
  <img
    src="docs/github.png"
    alt="HLIP overview"
    style="width:96%; max-width:800px; height:auto;"
  />
</p>

Directly leveraging uncurated clinical studies enables scalable language-image pre-training in 3D medical imaging, as the scale is no longer constrained by the manual effort required from clinicians to select a single representative scan or slice from each study. This paradigm could be more effective when equipped with a hierarchical attention mechanism inspired by the natural structure of the data: slice, scan, and study. We name this framework **H**ierarchical attention for **L**anguage-**I**mage **P**re-training (**HLIP**). For real-world clinical use, HLIP can be applied to studies containing either a single scan (e.g., chest CT) or multiple scans (e.g., brain MRI).

## Updates
- **(2026-11)**
  - We build **Neuro-VL**, using HLIP as the visual encoder. Here is the [paper](https://arxiv.org/abs/2611.15094), [code](https://github.com/MLNeurosurg/neuro-vl), and [model](https://huggingface.co/mlinslab/neuro-vl-8b-thinking), along with the proposed [evaluation benchmark](https://huggingface.co/datasets/mlinslab/neurobench) (NeuroBench) and [evaluation tool with LLM judges](https://github.com/MLNeurosurg/neurobench), as well as an [online demo](https://neurovl.mlins.org/). 
  - Thank you for starring HLIP and for your interest in [MLiNS](https://mlins.org/), here an access token allowing you bypass the waitlist of the demo:\
  **<code>nvpub_xJn3vjdG2U2ZPR08BLvxcbL37qIu2RT-rcjatWPpNtI</code>**
  - **NeuroBench** also supports zero-shot classification evaluation. See this [blog](https://zch0414.github.io/hlip_benchmark/) for the full results. The evaluation pipeline has already been implemented in the current repository.
- **(2026-04)**
  - We support **MR-RATE** and train <code>vit_base_scan_study_dualdinotxt1568</code> on the training split using its provided report supervision. This model achieves an AUC of 76.4 on the internal test split, and a balanced ACC of 89.1, 46.7, and 44.6 on the Pub-Brain-5 dataset's anomaly detection, tumor classification and diseases classification, respectively. The training command is provided in the Training section.
  - We test our <code>vit_large_slice_scan_study_dualdinotxt1568</code> [![huggingface weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-yellow)](https://huggingface.co/zch0414/clip-vit_large-slice_scan_study-dualdinotxt1568) on MR-RATE test split and achieve an **AUC of 80.3**. This model achieves a balanced ACC of 91.5, 57.1, and 64.7 on the Pub-Brain-5 dataset's anomaly detection, tumor classification and diseases classification, respectively.
  - We support **distributed evaluation** on all datasets, including CT-RATE, Rad-ChestCT, MR-RATE, Pub-Brain-5/Pub-Brain-5-GT, and RSNA.
  - We train <code>vit_base_slice_scan_dualdinotxt2744</code> on CT-RATE. The resulting model achieves an AUC of 79.8 on the internal CT-RATE evaluation and 71.8 on the external Rad-ChestCT evaluation. The training command is provided in the Training section.
  - If you need instructions for data processing or want to reproduce the results reported in the original paper, please refer to [v1.0](https://github.com/zch0414/hlip/tree/v1.0). We have removed all data processing instructions. We currently support only [itemized](https://github.com/MLNeurosurg/ItemizedCLIP/blob/main/Radiology_Tasks/src/open_ct_rate/itemized.json) supervision for training on the CT-RATE dataset. We have also updated the prompt templates used in all zero-shot evaluations. 
- **(2026-03)** Check out our new [paper](https://arxiv.org/abs/2512.11141), accepted at CVPR 2026. We introduce a new strategy, beyond the dual-loss approach presented in the HLIP blog, for handling itemized text supervision in language-image pre-training. The code and model weights are available [here](https://github.com/MLNeurosurg/ItemizedCLIP).
- **(2026-02)** 
  - HLIP is accepted by TMLR!
  - Assets in **2025-11 (departured)** have been finalized and updated. We apologize for any inconvenience to researchers actively using this repository. This should be our last incremental update to HLIP. We have released four HLIP variants in the Hugging Face collection: [![huggingface weights](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-yellow)](https://huggingface.co/collections/zch0414/hlip). The model released in **2025-11** is also included in this collection and is listed as [hlip-2025_10_08](https://huggingface.co/zch0414/hlip-2025_10_08). Technical details are provided in this [blog](https://zch0414.github.io/hlip-ablation/), and the implementation is based on this [code branch](https://github.com/Zch0414/hlip/tree/hlip-ablation). 
- ~~**(2025-11)** We release our updated model, along with a new code branch focused on uncurated 3D medical datasets. The technical details are described in this blog.~~
- **(2025-06)** Complete the initiation of HLIP repository.
- **(2025-05)** Release HLIP models trained on chest CT and brain MRI, feel free to try our demos.

## Getting Started

### Install 
[open-clip](https://github.com/mlfoundations/open_clip/tree/main)
```bash
python3 -m venv env
source env/bin/activate
pip install -U pip
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
git clone git@github.com:mlfoundations/open_clip.git
cd open_clip
make install
make install-training
```

### Models
Models are released on HuggingFace and announced in the **Updates** section.

### Evaluation (in the paper)
CT-RATE
```bash
torchrun --rdzv_endpoint=localhost:29500 --nproc_per_node 4 zeroshot_ctrate.py \
  --model clip_vit_base_slice_scan_dualdinotxt2744 \
  --resume /path/to/clip_vit_base_slice_scan_dualdinotxt2744.pt \
  --data-root /ct_rate/valid/ \
  --input-file ../../data/ct_rate/valid_labels.csv \
```

Rad-ChestCT
```bash
torchrun --rdzv_endpoint=localhost:29500 --nproc_per_node 4 zeroshot_radchestct.py \
  --model clip_vit_base_slice_scan_dualdinotxt2744 \
  --resume /path/to/clip_vit_base_slice_scan_dualdinotxt2744.pt \
  --data-root /rad_chestct/ \
  --input-file ../../data/rad_chestct/rad_chestct_labels.csv \
```

Pub-Brain-5
```bash
torchrun --rdzv_endpoint=localhost:29500 --nproc_per_node 8 zeroshot_pubbrain5.py \
  --huggingface zch0414/clip-vit_large-scan_study-dualdinotxt1568 \
  --data-root /pub_brain_5/ \
  --input-file ../../data/pub_brain_5/pub_brain_5.csv
```

### Evaluation (NeuroBench)
Download the processed tensor dataset from [![huggingface Datasets](https://img.shields.io/badge/%F0%9F%A4%97%20Datasets-yellow)](https://huggingface.co/datasets/mlinslab/neurobench):
```python
from pathlib import Path
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="mlinslab/neurobench",
    repo_type="dataset",
    allow_patterns="data/tensor/**",
    local_dir="./neurobench",
)

root = Path("./neurobench/data/tensor/rsna")
for batch in root.glob("batch_[0-4]"):
    for patient in batch.iterdir():
        patient.rename(root / patient.name)
    batch.rmdir()
```

MR-RATE
```bash
torchrun --rdzv_endpoint=localhost:29500 --nproc_per_node 8 zeroshot_mrrate.py \
  --huggingface zch0414/clip-vit_large-scan_study-dualdinotxt1568 \
  --data-root /neuro_bench/data/tensor/mr_rate/ \
  --input-file ../../data/neuro_bench/mr_rate/mr_rate_test_74.csv \
  --label-system 74
```

For the original <code>37 label system</code>, try the following commands:
```bash
  --input-file ../../data/neuro_bench/mr_rate/mr_rate_test_37.csv \
  --label-system 37
```

CTRG-Brain-263K
```bash
torchrun --rdzv_endpoint=localhost:29500 --nproc_per_node 8 zeroshot_ctrgbrain.py \
  --huggingface zch0414/clip-vit_large-scan_study-dualdinotxt1568 \
  --data-root /neuro_bench/data/tensor/ctrg_brain_263k/abnormal/ \
  --input-file ../../data/neuro_bench/ctrg_brain_263k/ctrg_brain_263k_abnormal_82.csv \
```

Open-Brain
```bash
torchrun --rdzv_endpoint=localhost:29500 --nproc_per_node 8 zeroshot_openbrain.py \
--huggingface zch0414/clip-vit_large-scan_study-dualdinotxt1568 \
--data-root /neuro_bench/data/tensor/ \
--input-file ../../data/neuro_bench/open_brain/open_brain_large.csv \
```

CQ500
```bash
torchrun --rdzv_endpoint=localhost:29500 --nproc_per_node 8 zeroshot_cq500.py \
  --huggingface zch0414/clip-vit_large-scan_study-dualdinotxt1568 \
  --data-root /neuro_bench/data/tensor/cq500/ \
  --input-file ../../data/neuro_bench/cq500/cq500.csv
```

RSNA
```bash
torchrun --rdzv_endpoint=localhost:29500 --nproc_per_node 8 zeroshot_rsna.py \
  --huggingface zch0414/clip-vit_large-scan_study-dualdinotxt1568 \
  --data-root /neuro_bench/data/tensor/rsna/ \
  --input-file ../../data/neuro_bench/rsna/rsna.csv
```

### Training
CT-RATE
```bash
torchrun --rdzv_endpoint=localhost:29500 --nproc_per_node 4 main.py \
  --benchmark-type ct-rate \
  --logs-dir /path/to/logs/ \
  --zeroshot-frequency 1 \
  --save-frequency 1 \
  --train-data /path/to/ct_rate/train/ \
  --train-file ../../data/ct_rate/ct_rate_train.json \
  --image-process-cfg -1150 350 crop \
  --text-process-cfg "sentence and report" \
  --ct-rate data_root='"/path/to/ct_rate/valid/"' input_file='"../../data/ct_rate/ct_rate_valid.csv"' \
  --rad-chestct data_root='"/path/to/rad_chestct/"' input_file='"../../data/rad_chestct/rad_chestct_labels.csv"' \
  --report-to wandb \
  --wandb-project-name hlip \
  --warmup 100 \
  --batch-size 32 \
  --accum-batch 4 \
  --lr=1e-4 \
  --wd=0.2 \
  --force-patch-dropout 0.0 \
  --epochs=30 \
  --precision amp \
  --workers 4 \
  --local-loss \
  --gather-with-grad \
  --grad-checkpointing \
  --model clip_vit_base_slice_scan_dualdinotxt2744 \
  --use-cxr-bert \
  --lock-text \
  --dist-url "env://localhost:29500"
```
Training for 30 epochs takes approximately 7.5 hours on a single node with 4 A40 GPUs. The best checkpoints come from approximately 15 epochs of training.


MR-RATE
```bash
torchrun --rdzv_endpoint=localhost:29500 --nproc_per_node 8 main.py \
  --benchmark-type mr-rate \
  --logs-dir /path/to/logs/ \
  --zeroshot-frequency 1 \
  --save-frequency 1 \
  --train-data /path/to/mr_rate/ \
  --train-file ../../data/mr_rate/train.json \
  --valid-data /path/to/mr_rate/ \
  --valid-file ../../data/mr_rate/valid.json \
  --num-scans 6 \
  --text-process-cfg "sentence and findings" \
  --report-to wandb \
  --wandb-project-name hlip \
  --warmup 2400 \
  --batch-size 16 \
  --accum-batch 2 \
  --lr=2e-4 \
  --wd=0.2 \
  --force-patch-dropout 0.0 \
  --epochs=40 \
  --precision amp \
  --workers 8 \
  --local-loss \
  --gather-with-grad \
  --grad-checkpointing \
  --model clip_vit_base_scan_study_dualdinotxt1568 \
  --dist-url "env://localhost:29500"
```
Training for 40 epochs takes approximately 16 hours on a single node with 8 L40 GPUs. We evaluate the checkpoint from epoch 30.


Our training implementation is closely aligned with [open-clip](https://github.com/mlfoundations/open_clip/tree/main), allowing us to leverage features such as <code>patch dropout</code> and <code>siglip</code>.

For <code>patch dropout</code>, try the following commands:
```bash
  --force-patch-dropout 0.5 \
  --beta2 0.95
```

For <code>siglip</code>, you can try it using the following commands, but make sure to modify the model configuration beforehand:
```bash
  --beta2 0.95 \
  --siglip
```

## Citation
If you find this repository helpful, please consider citing:
```bib
@article{zhao2026towards,
  title={Towards Scalable Language-Image Pre-training for 3D Medical Imaging},
  author={Chenhui Zhao and Yiwei Lyu and Asadur Zaman Chowdury and Edward S Harake and Akhil Kondepudi and Akshay T Rao and Xinhai Hou and Honglak Lee and Todd C Hollon},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2026},
  url={https://openreview.net/forum?id=WxHf4EcBWA}
}
```
