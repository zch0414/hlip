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
from sklearn.metrics import roc_auc_score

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
from hlip import zeroshot_metadata_mrrate_37, zeroshot_metadata_mrrate_74


# arguments
def get_args_parser():
    parser = argparse.ArgumentParser('Perform Zero-shot', add_help=False)
    parser.add_argument('--model', default='model_name', type=str)
    parser.add_argument('--resume', default='/path/to/model.pt', type=str)
    parser.add_argument('--huggingface', default=None, type=str, help='HF model repo id, e.g., zch0414/clip-vit_large-scan_study-dualdinotxt1568')
    
    parser.add_argument('--data-root', default='/path/to/mr_rate')
    parser.add_argument('--input-file', default='/path/to/mr_rate.csv')
    parser.add_argument('--workers', default=8, type=int)
    parser.add_argument('--save', default='', type=str)

    parser.add_argument('--label-system', type=int, choices=(37, 74), default=74)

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


class MRRATEDataset(Dataset):
    def __init__(
        self,
        data_root,
        input_file,
    ):
        self.data_root = data_root
        self.studies = []
        df = pd.read_csv(input_file)
        for _, row in df.iterrows():
            if os.path.exists(os.path.join(self.data_root, str(row['study']))):
                self.studies.append((str(row['study']), row[list(CLASSNAMES)].astype(int).tolist()))

        # debug
        # self.studies = self.studies[: 32]

        self.normalizer = Normalize(torch.as_tensor(IMAGENET_DEFAULT_MEAN).mean(), torch.as_tensor(IMAGENET_DEFAULT_STD).mean())

    def __len__(self):
        return len(self.studies)

    def __getitem__(self, idx):
        study, target = self.studies[idx]

        image = []
        for scan in [
            os.path.join(self.data_root, study, p, "img.pt")
            for p in os.listdir(os.path.join(self.data_root, study))
            if os.path.isfile(os.path.join(self.data_root, study, p, "img.pt"))
        ]:
            # load in img
            img = torch.load(scan, weights_only=True)
            img = img.float() / 255.0
            if img.shape != (48, 224, 224):
                spatial_shape = img.shape[1:]
                nonzero_slice_mask = img.reshape(img.shape[0], -1).ne(0).any(dim=1)
                img = img[nonzero_slice_mask]
                if img.shape[0] == 0:
                    img = torch.zeros((1, *spatial_shape), dtype=torch.float32)
                img = hard_code_resize_crop(img)

            # normalize
            img = self.normalizer(img[None, ...])
            image.append(img)
        
        # NOTE: convert image to torch.float16 by default
        return {
            'study': study,
            'image': torch.stack(image, dim=0).to(dtype=torch.float16),
            'target': torch.as_tensor(target, dtype=torch.long),
        }


def get_data(data_root, input_file, workers, distributed):
    dataset = MRRATEDataset(data_root, input_file)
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
def compute_metrics(ground_truth, prediction):
    assert prediction.shape == ground_truth.shape and prediction.shape[1] == len(CLASSNAMES), f"Expected [N, {len(CLASSNAMES)}] inputs."

    results = {}
    valid_aucs = []
    for i, name in enumerate(CLASSNAMES):
        y_true, y_score = ground_truth[:, i], prediction[:, i]
        if len(np.unique(y_true)) > 1:
            auc = float(roc_auc_score(y_true, y_score))
            valid_aucs.append(auc)
        else:
            auc = np.nan
        results[f"auc ({name})"] = auc

    results["auc (mrrate)"] = float(np.mean(valid_aucs)) if valid_aucs else np.nan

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

    studies = []
    prediction = []
    ground_truth = []
    with torch.inference_mode():
        for batch in tqdm(dataloader, total=len(dataloader), disable=not is_master(args)):
            studies.extend(batch['study'])
            image = batch['image'].to(device=device, dtype=input_dtype, non_blocking=True)
            ground_truth.append(batch['target'].cpu())

            with autocast():
                model_out = model(image=image)
                image_features = model_out['image_features'][:, 0, :]
                logits_per_image = image_features @ classifier
                prediction.append(logits_per_image.detach().cpu())

    return studies, torch.cat(ground_truth, dim=0), torch.cat(prediction, dim=0)


# main
def main(args):
    global CLASSNAMES, TEMPLATES
    metadata = {37: zeroshot_metadata_mrrate_37, 74: zeroshot_metadata_mrrate_74}[args.label_system]
    CLASSNAMES, TEMPLATES = metadata.CLASSNAMES, metadata.TEMPLATES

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
    studies, ground_truth, prediction = run(model, tokenizer, dataloader, args)
    if args.distributed:
        studies = all_gather_object(args, studies)
        prediction = all_gather_object(args, prediction)
        ground_truth = all_gather_object(args, ground_truth)
    else:
        studies = [studies]
        prediction = [prediction]
        ground_truth = [ground_truth]

    if is_master(args):
        studies = [study for rank_studies in studies for study in rank_studies]
        prediction = torch.cat(prediction, dim=0)
        ground_truth = torch.cat(ground_truth, dim=0)

        unique_indices = []
        seen_studies = set()
        for index, study in enumerate(studies):
            if study not in seen_studies:
                seen_studies.add(study)
                unique_indices.append(index)
        studies = [studies[index] for index in unique_indices]
        prediction = prediction[unique_indices]
        ground_truth = ground_truth[unique_indices]

        print(f'Compute metrics on {prediction.shape[0]} cases.')
        results = compute_metrics(ground_truth, prediction)
        for k, v in results.items():
            print(f'{k}: {v:.4f}')
        if args.save:
            p = Path(args.save)
            p.parent.mkdir(parents=True, exist_ok=True)
            prediction_df = pd.DataFrame(
                prediction.float().numpy(),
                index=[str(study) for study in studies],
                columns=CLASSNAMES,
            )
            input_df = pd.read_csv(args.input_file, dtype={'study': str})
            output_df = pd.DataFrame(index=input_df.index, columns=input_df.columns)
            output_df['study'] = input_df['study']
            output_df[list(CLASSNAMES)] = prediction_df.loc[input_df['study']].to_numpy()
            output_df.to_csv(p, index=False, lineterminator='\r\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Perform Zero-shot', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
