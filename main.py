"""
DSD — Dual Stochastic Diversification for Transferable Adversarial Attacks on ViTs.

This file is part of an anonymized supplementary archive for the NeurIPS 2026
double-blind review process. Please do NOT search the web, GitHub, or
arXiv for distinctive strings until reviews are submitted.

Code is built on top of two prior open-source projects (TransferAttack
benchmark and FPR); see README.md for full attribution.

Usage:
  python main.py --attack dsd --model vit_base_patch16_224 \
      --input_dir ./data --output_dir ./adv_data/dsd_vitb
  python main.py --eval --output_dir ./adv_data/dsd_vitb --input_dir ./data
"""

import argparse
import os

import torch
import tqdm

import transferattack
from transferattack.utils import (
    AdvDataset, cnn_model_paper, vit_model_paper,
    load_pretrained_model, save_images, wrap_model,
)


def get_parser():
    p = argparse.ArgumentParser(
        description='DSD — generate / evaluate transferable adversarial examples')
    p.add_argument('-e', '--eval', action='store_true',
                   help='evaluation mode: read adv images from --output_dir '
                        'and report ASR on the 13-target zoo')
    p.add_argument('--attack', default='dsd', type=str,
                   choices=transferattack.attack_zoo.keys(),
                   help='attack algorithm (default: dsd)')
    p.add_argument('--model', default='vit_base_patch16_224', type=str,
                   help='surrogate model (timm name)')
    p.add_argument('--input_dir',  default='./data')
    p.add_argument('--output_dir', default='./adv_data/dsd')
    p.add_argument('--batchsize', default=2, type=int)
    p.add_argument('--epoch', default=10, type=int)
    p.add_argument('--eps',   default=16/255, type=float)
    p.add_argument('--alpha', default=1.6/255, type=float)
    p.add_argument('--targeted', action='store_true')
    p.add_argument('--random_start', default=False, type=bool)
    p.add_argument('--ensemble', action='store_true')
    p.add_argument('--GPU_ID', default='0', type=str)

    p.add_argument('--num_sample',   type=int,   default=11)
    p.add_argument('--num_neighbor', type=int,   default=20)
    p.add_argument('--K',            type=int,   default=10)
    p.add_argument('--radius',       type=float, default=7)
    p.add_argument('--sample_method', type=str,  default='linear')
    p.add_argument('--beta',  type=float, default=3.0)
    p.add_argument('--gamma', type=float, default=0.5)
    p.add_argument('--u',     type=float, default=0.8)

    return p.parse_args()


def main():
    args = get_parser()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.GPU_ID
    os.makedirs(args.output_dir, exist_ok=True)

    dataset = AdvDataset(input_dir=args.input_dir,
                         output_dir=args.output_dir,
                         targeted=args.targeted, eval=args.eval)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batchsize,
                                         shuffle=False, num_workers=4)

    if not args.eval:
        if args.attack not in transferattack.attack_zoo:
            raise ValueError(f"Unsupported attack: {args.attack}")
        if args.ensemble or len(args.model.split(',')) > 1:
            args.model = args.model.split(',')

        attacker = transferattack.attack_zoo[args.attack.lower()](
            model_name=args.model, targeted=args.targeted)

        for images, labels, filenames in tqdm.tqdm(loader):
            delta = attacker(images, labels)
            save_images(args.output_dir, images + delta.cpu(), filenames)

    else:
        asr, line = {}, '|'
        for name, model in load_pretrained_model(cnn_model_paper, vit_model_paper):
            model = wrap_model(model.eval().cuda())
            for p in model.parameters():
                p.requires_grad = False
            correct = total = 0
            for images, labels, _ in loader:
                if args.targeted:
                    labels = labels[1]
                pred = model(images.cuda())
                correct += (labels.numpy() ==
                            pred.argmax(dim=1).detach().cpu().numpy()).sum()
                total += labels.shape[0]
            asr[name] = ((correct / total) if args.targeted
                         else (1 - correct / total)) * 100
            print(f"{name}: ASR = {asr[name]:.2f}%")
            line += f' {asr[name]:.1f} |'
        print('summary', line)


if __name__ == '__main__':
    main()
