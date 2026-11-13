import os
import sys
sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('..'))

import json
import random
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import Normalize

from open_clip import create_model_and_transforms, get_tokenizer, get_input_dtype, build_zero_shot_classifier
from open_clip.factory import _MODEL_CONFIGS
from open_clip_train.file_utils import pt_load
from open_clip_train.precision import get_autocast
from open_clip_train.distributed import is_master, init_distributed_device, all_gather_object

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from huggingface_hub import snapshot_download

from hlip import visual_encoder
from hlip.zeroshot_metadata_openbrain import HEADERS, CLASSNAMES, TEMPLATES


# arguments
def get_args_parser():
    parser = argparse.ArgumentParser('Perform Zero-shot', add_help=False)
    parser.add_argument('--model', default='clip-vit_large-scan_study-dualdinotxt1568', type=str)
    parser.add_argument('--resume', default='/pretrained/clip-vit_large-scan_study-dualdinotxt1568.pt', type=str)
    parser.add_argument('--huggingface', default=None, type=str, help='HF model repo id, e.g., zch0414/clip-vit_large-scan_study-dualdinotxt1568')

    parser.add_argument('--data-root', default='/path/to/pub_brain_5')
    parser.add_argument('--input-file', default='../../data/pub_brain_5.csv')
    parser.add_argument('--workers', default=8, type=int)
    parser.add_argument('--save', default='', type=str, help='Output directory for predictions.csv and confusion_matrix.png')

    # hack argument
    parser.add_argument('--horovod', default=False, action='store_true')
    return parser


# random
def random_seed(seed=42, rank=0):
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)


# data
def hard_code_resize_crop(img_tensor):
    """
    Resize to (48, H, W) with nearest-exact interpolation.
    Pad H/W to the longest side.
    Resize to (48, 256, 256) then center crop to (48, 224, 224).
    """
    if img_tensor.dtype != torch.float32:
        img_tensor = img_tensor.float()

    D, H, W = img_tensor.shape
    if D != 48:
        img_tensor = F.interpolate(
            img_tensor[None, None, ...],
            size=(48, H, W),
            mode='nearest-exact',
        ).squeeze(0).squeeze(0)

    if H != W:
        max_side = max(H, W)
        pad_h = max_side - H
        pad_w = max_side - W
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        img_tensor = F.pad(img_tensor, (pad_left, pad_right, pad_top, pad_bottom), value=0)
        H = W = max_side

    img_tensor = F.interpolate(
        img_tensor[:, None, ...],
        size=(256, 256),
        mode='bilinear',
        align_corners=False,
    ).squeeze(1)

    return img_tensor[:, 16:240, 16:240]


def load_image(scans, normalizer):
    image = []
    for scan in scans:
        img = torch.load(scan, weights_only=True)
        img = img.float() / 255.0
        if img.shape != (48, 224, 224):
            spatial_shape = img.shape[1:]
            nonzero_slice_mask = img.reshape(img.shape[0], -1).ne(0).any(dim=1)
            img = img[nonzero_slice_mask]
            if img.shape[0] == 0:
                img = torch.zeros((1, *spatial_shape), dtype=torch.float32)
            img = hard_code_resize_crop(img)
        img = normalizer(img[None, ...]).squeeze()
        image.append(img[None, ...])
    return torch.stack(image, dim=0).to(dtype=torch.float16)


class OpenBrainDataset(Dataset):
    def __init__(
        self,
        data_root,
        input_file,
    ):
        self.data_root = data_root
        self.studies = []
        df = pd.read_csv(input_file)
        for row_index, row in df.iterrows():
            study = str(row['study']).strip()
            dataset = str(row.get('dataset') or 'none').strip()
            patient = str(row.get('patient') or 'none').strip()

            path_parts = [self.data_root]
            if dataset.lower() != 'none':
                path_parts.append(dataset)
            if patient.lower() != 'none':
                path_parts.append(patient)
            path_parts.append(study)

            study_dir = os.path.join(*path_parts)
            if not os.path.isdir(study_dir):
                continue

            scans = [
                os.path.join(entry.path, 'img.pt')
                for entry in os.scandir(study_dir)
                if entry.is_dir() and os.path.isfile(os.path.join(entry.path, 'img.pt'))
            ]
            if scans:
                self.studies.append((row_index, study_dir, row[list(HEADERS)].astype(int).tolist()))

        # debug
        # self.studies = self.studies[: 32]

        self.normalizer = Normalize(torch.as_tensor(IMAGENET_DEFAULT_MEAN).mean(), torch.as_tensor(IMAGENET_DEFAULT_STD).mean())

    def __len__(self):
        return len(self.studies)

    def __getitem__(self, idx):
        row_index, study_dir, target = self.studies[idx]
        scans = sorted(
            os.path.join(entry.path, 'img.pt')
            for entry in os.scandir(study_dir)
            if entry.is_dir() and os.path.isfile(os.path.join(entry.path, 'img.pt'))
        )
        image = load_image(scans=scans, normalizer=self.normalizer)
        
        return {
            'row_index': row_index,
            'image': image,
            'target': torch.as_tensor(target, dtype=torch.long),
        }


def get_data(data_root, input_file, workers, distributed):
    dataset = OpenBrainDataset(data_root, input_file)
    sampler = torch.utils.data.distributed.DistributedSampler(dataset) if distributed else None
    dataloader = DataLoader(
        dataset,
        batch_size=1, # only support 1 during evaluation; the speed bottleneck is data loading
        shuffle=False,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        drop_last=False,
    )
    return dataloader


# metric
def save_confusion_matrix(ground_truth, prediction, label_names, save_path):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    label_prediction_offset = 1
    y_true = torch.argmax(ground_truth, dim=1)
    y_pred = torch.argmax(prediction[:, label_prediction_offset:], dim=1)

    cm = confusion_matrix(
        y_true.cpu().numpy(),
        y_pred.cpu().numpy(),
        labels=np.arange(len(label_names)),
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap='Blues')
    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(label_names)))
    ax.set_xticklabels(label_names, rotation=45, ha='right')
    ax.set_yticks(np.arange(len(label_names)))
    ax.set_yticklabels(label_names)
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_title('OpenBrain: label vs other disease labels')

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha='center', va='center')

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)


def save_predictions(row_indices, prediction, input_file, save_path):
    disease_prediction = prediction[:, 1:]
    if disease_prediction.shape[1] != len(HEADERS):
        raise ValueError(f"Expected {len(HEADERS)} disease prediction columns.")

    input_df = pd.read_csv(input_file, dtype={'study': str})
    output_df = input_df.iloc[row_indices].copy().reset_index(drop=True)
    output_df[list(HEADERS)] = disease_prediction.float().numpy()
    output_df.to_csv(save_path, index=False, lineterminator='\r\n')


def compute_openbrain_metrics(ground_truth, prediction):
    assert ground_truth.ndim == 2 and prediction.ndim == 2, "Expected 2D [N, C] inputs."
    assert ground_truth.shape[0] == prediction.shape[0], "Expected the same number of cases."
    assert ground_truth.shape[1] == len(HEADERS), f"Expected {len(HEADERS)} ground-truth label columns."
    assert prediction.shape[1] == len(CLASSNAMES), f"Expected {len(CLASSNAMES)} prediction class columns."
    assert len(CLASSNAMES) == len(HEADERS) + 1, "Expected one extra prediction class for no significant abnormalities."

    results = {}
    label_names = list(HEADERS)
    normal_col = 0
    label_prediction_offset = 1

    # ---------------- label vs no significant abnormalities ----------------
    # For each disease label, measure sensitivity/recall among positive cases
    # when the only competing class is "no significant abnormalities".
    tprs_vs_normal = []
    for label_idx, label_name in enumerate(label_names):
        pred_col = label_idx + label_prediction_offset
        positive_mask = ground_truth[:, label_idx] == 1
        positive_count = int(positive_mask.sum().item())
        if positive_count == 0:
            tpr = np.nan
        else:
            pair_logits = prediction[positive_mask][:, [normal_col, pred_col]]
            pair_pred = torch.argmax(pair_logits, dim=1)
            tpr = (pair_pred == 1).float().mean().item()

        results[f'tpr_vs_no_significant_abnormalities (openbrain_{label_name})'] = float(tpr)
        tprs_vs_normal.append(tpr)

    results['mean_tpr_vs_no_significant_abnormalities (openbrain)'] = float(np.nanmean(tprs_vs_normal))

    # ---------------- label vs all other disease labels ----------------
    # One-hot disease labels allow direct multiclass recall per class.
    # The mean of these recalls is balanced accuracy.
    y_true = torch.argmax(ground_truth, dim=1)
    y_pred = torch.argmax(prediction[:, label_prediction_offset:], dim=1)

    tprs_vs_other_labels = []
    for label_idx, label_name in enumerate(label_names):
        positive_mask = y_true == label_idx
        positive_count = int(positive_mask.sum().item())
        if positive_count == 0:
            tpr = np.nan
        else:
            tpr = (y_pred[positive_mask] == label_idx).float().mean().item()

        results[f'tpr_vs_other_labels (openbrain_{label_name})'] = float(tpr)
        tprs_vs_other_labels.append(tpr)

    results['mean_tpr_vs_other_labels (openbrain)'] = float(np.nanmean(tprs_vs_other_labels))
    return results


# run
def run(model, tokenizer, dataloader, args):
    device = torch.device(args.device)
    autocast = get_autocast('amp', device_type=device.type)
    input_dtype = get_input_dtype('amp')

    # build classifier
    with autocast():
        classifier = build_zero_shot_classifier(
            model,
            tokenizer=tokenizer,
            classnames=CLASSNAMES,
            templates=TEMPLATES,
            num_classes_per_batch=None, # all
            device=device,
            use_tqdm=False,
        )

    row_indices = []
    prediction = []
    ground_truth = []
    with torch.inference_mode():
        for batch in tqdm(dataloader, total=len(dataloader), disable=not is_master(args)):
            row_indices.extend(batch['row_index'].tolist())
            image = batch['image'].to(device=device, dtype=input_dtype, non_blocking=True)
            ground_truth.append(batch['target'].cpu())

            with autocast():
                model_out = model(image=image)
                logit_scale = model_out['logit_scale']
                image_features = model_out['image_features'][:, 0, :]
                logits_per_image = logit_scale * image_features @ classifier
                prediction.append(logits_per_image.detach().cpu())
            
    return row_indices, torch.cat(ground_truth, dim=0), torch.cat(prediction, dim=0)


# main
def main(args):
    if torch.cuda.is_available():
        # This enables tf32 on Ampere GPUs which is only 8% slower than
        # float16 and almost as accurate as float32
        # This was a default in pytorch until 1.12
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    device = init_distributed_device(args)
    if args.distributed:
        print(
            f'Running in distributed mode with multiple processes. Device: {args.device}.'
            f'Process (global: {args.rank}, local {args.local_rank}), total {args.world_size}.')
    else:
        print(f'Running with a single process. Device {args.device}.')
    random_seed(0, 0)

    # create model
    for _c in os.listdir('../hlip/model_configs/'):
        _m, _e = os.path.splitext(_c)
        if _e.lower() == '.json':
            with open(os.path.join('../hlip/model_configs/', _c), 'r') as f:
                model_cfg = json.load(f)
            _MODEL_CONFIGS[_m] = model_cfg
    model, _, _ = create_model_and_transforms(args.model, device=args.device, precision='amp', output_dict=True)
    
    # load checkpoint
    if args.huggingface is not None:
        local_dir = snapshot_download(repo_id=args.huggingface)
        bin_path = Path(local_dir) / "pytorch_model.bin"
        if not bin_path.is_file():
            raise FileNotFoundError(f"Expected pytorch_model.bin in HF repo {args.huggingface}, but not found at {bin_path}")
        state_dict = torch.load(bin_path, map_location="cpu")
        sd = state_dict["state_dict"] if isinstance(state_dict, dict) and "state_dict" in state_dict else state_dict
    else:
        checkpoint = pt_load(args.resume, map_location='cpu')
        sd = checkpoint['state_dict']
        # sd = {k.replace('module.visual.trunk.series_posemb', 'module.visual.trunk.sequential_posemb'): v for k, v in sd.items()}
        sd = {k[len('module.'):]: v for k, v in sd.items()}
        
    model.load_state_dict(sd)
    tokenizer = get_tokenizer(args.model)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device], static_graph=False)

    # create data
    dataloader = get_data(
        data_root=args.data_root, 
        input_file=args.input_file,
        workers=args.workers, 
        distributed=args.distributed
    )

    # run
    if args.distributed and not args.horovod:
        model = model.module
        
    model.eval()
    row_indices, ground_truth, prediction = run(model, tokenizer, dataloader, args)
    if args.distributed:
        row_indices = all_gather_object(args, row_indices)
        prediction = all_gather_object(args, prediction)
        ground_truth = all_gather_object(args, ground_truth)
    else:
        row_indices = [row_indices]
        prediction = [prediction]
        ground_truth = [ground_truth]

    if is_master(args):
        row_indices = [row_index for rank_indices in row_indices for row_index in rank_indices]
        prediction = torch.cat(prediction, dim=0)
        ground_truth = torch.cat(ground_truth, dim=0)

        # DistributedSampler may pad the dataset with duplicate rows. Remove
        # those duplicates and restore the input CSV order for metrics/output.
        unique_indices = []
        seen_row_indices = set()
        for index, row_index in enumerate(row_indices):
            if row_index not in seen_row_indices:
                seen_row_indices.add(row_index)
                unique_indices.append(index)
        unique_indices.sort(key=lambda index: row_indices[index])
        row_indices = [row_indices[index] for index in unique_indices]
        prediction = prediction[unique_indices]
        ground_truth = ground_truth[unique_indices]

        print(f'Compute metrics on {prediction.shape[0]} cases.')
        results = compute_openbrain_metrics(ground_truth, prediction)
        for k, v in results.items():
            print(f'{k}: {v}')
            
        if args.save:
            save_dir = Path(args.save)
            save_dir.mkdir(parents=True, exist_ok=True)
            save_predictions(row_indices, prediction, args.input_file, save_dir / 'predictions.csv')
            save_confusion_matrix(ground_truth, prediction, list(HEADERS), save_dir / 'confusion_matrix.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Perform Zero-shot', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
