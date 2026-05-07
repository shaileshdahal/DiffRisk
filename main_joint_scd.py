"""SCD joint training: L_task + L_diff + λ_miss*L_miss in one stage. Saves checkpoint-joint.pth."""

import argparse
import copy
import json
import logging
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from data.challenge2012 import load_challenge_2012
from data.challenge2019 import load_challenge_2019
from data.mimiciii import (
    load_mimic_iii_mortality, load_mimic_iii_phenotyping,
    load_mimic_iii_decompensation, load_mimic_iii_lengthofstay,
)
from data.dataloader import collate_fn
from models.mnar_encoder import MNARGatedEncoder
from models.intent_masking import IntentMasker
from models.scd_diffusion import (
    SCDScoreNetwork, MNARClassifier,
    get_alpha_bar, compute_scd_diffusion_loss, compute_var_weights,
)
from utils.metrics import (
    print_metrics_binary, print_metrics_multilabel, print_metrics_regression,
)
from utils.utils import set_seed, init_logging


def log(logger, msg):
    if logger is not None:
        logger.info(msg)


def build_dataset(args):
    if args.dataset == 'c12':
        args.input_dim = 37; args.demo_dim = 4
        args.num_class = 2;  args.max_len  = 48
        return load_challenge_2012()
    elif args.dataset == 'mimic_mortality':
        args.input_dim = 17; args.demo_dim = 0
        args.num_class = 2;  args.max_len  = 48
        return load_mimic_iii_mortality()
    elif args.dataset == 'mimic_phenotyping':
        args.input_dim = 17; args.demo_dim = 0
        args.num_class = 25; args.max_len  = 60
        return load_mimic_iii_phenotyping()
    elif args.dataset == 'mimic_decompensation':
        args.input_dim = 17; args.demo_dim = 0
        args.num_class = 2;  args.max_len  = 24
        return load_mimic_iii_decompensation()
    elif args.dataset == 'mimic_lengthofstay':
        args.input_dim = 17; args.demo_dim = 0
        args.num_class = 10; args.max_len  = 24
        return load_mimic_iii_lengthofstay()
    else:
        raise ValueError(f'Unknown dataset: {args.dataset}')


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate(online_enc, classifier, loader, criterion, device, logger=None):
    online_enc.eval()
    classifier.eval()
    val_loss   = 0.0
    preds_all  = []
    labels_all = []
    with torch.no_grad():
        for batch in loader:
            for k in batch:
                batch[k] = batch[k].to(device)
            h, z_i = online_enc(
                x=batch['x'], mask=batch['mask'], lens=batch['lens'])
            preds = classifier(h, z_i)
            val_loss += criterion(preds, batch['labels']).item() * batch['x'].shape[0]
            preds_all.append(preds.cpu())
            labels_all.append(batch['labels'].cpu())
    return val_loss, torch.cat(preds_all), torch.cat(labels_all)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='mimic_mortality',
                        choices=['c12', 'mimic_mortality',
                                 'mimic_phenotyping', 'mimic_decompensation',
                                 'mimic_lengthofstay'])
    parser.add_argument('--epochs',          type=int,   default=50)
    parser.add_argument('--lr',              type=float, default=5e-4)
    parser.add_argument('--d_model',         type=int,   default=32)
    parser.add_argument('--e_layers',        type=int,   default=2)
    parser.add_argument('--n_heads',         type=int,   default=4)
    parser.add_argument('--batch_size',      type=int,   default=128)
    parser.add_argument('--dropout',         type=float, default=0.1)
    parser.add_argument('--min_mask_ratio',  type=float, default=0.0)
    parser.add_argument('--max_mask_ratio',  type=float, default=0.75)
    parser.add_argument('--diff_steps',      type=int,   default=500)
    parser.add_argument('--lambda_miss',     type=float, default=0.01)
    parser.add_argument('--lambda_diff',     type=float, default=0.1)
    parser.add_argument('--intent_weight',   type=float, default=0.5,
                        help='0=MCAR, 1=fully intent-driven MNAR masking')
    parser.add_argument('--seed',            type=int,   default=42)
    parser.add_argument('--save_model',      type=bool,  default=True)
    parser.add_argument('--save_dir',        type=str,   default='./export/')
    parser.add_argument('--local-rank',      type=int,   default=0)
    args = parser.parse_args()

    args.distributed = False
    args.world_size  = 1
    args.rank        = 0
    args.local_rank  = 0

    args.save_dir = os.path.join(args.save_dir, args.dataset, 'scd_joint')
    if args.save_model and not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    logger = logging.getLogger()
    init_logging(logger, args.save_dir if args.save_model else None)
    log(logger, json.dumps(vars(args), indent=4))
    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_ds, val_ds, test_ds = build_dataset(args)
    log(logger, f'Dataset loaded. N={args.input_dim}, T={args.max_len}, C={args.num_class}')

    if args.dataset == 'mimic_phenotyping':
        criterion    = torch.nn.BCEWithLogitsLoss()
        print_metrics = print_metrics_multilabel
        save_metric   = 'auc_macro'
        higher_better = True
    elif args.dataset == 'mimic_lengthofstay':
        criterion    = torch.nn.CrossEntropyLoss()
        print_metrics = print_metrics_multilabel
        save_metric   = 'auc_macro'
        higher_better = True
    else:
        criterion    = torch.nn.CrossEntropyLoss()
        print_metrics = print_metrics_binary
        save_metric   = 'auprc'
        higher_better = True

    n_cls_for_proto = min(args.num_class, 2)
    masker = IntentMasker.from_dataset(
        train_ds, num_classes=n_cls_for_proto,
        intent_weight=args.intent_weight,
    )
    log(logger, f'Prototypes ready. Shape: {masker.delta_proto.shape}')

    var_weights = compute_var_weights(train_ds, n_vars=args.input_dim)
    log(logger, f'Var weights min={var_weights.min():.3f} max={var_weights.max():.3f}')

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size,
        sampler=RandomSampler(train_ds), collate_fn=collate_fn)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size,
        sampler=SequentialSampler(val_ds), collate_fn=collate_fn)
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size,
        sampler=SequentialSampler(test_ds), collate_fn=collate_fn)

    d      = args.d_model
    d_miss = d

    online_enc = MNARGatedEncoder(args).to(device)
    target_enc = copy.deepcopy(online_enc)
    for p in target_enc.parameters():
        p.requires_grad = False

    score_net = SCDScoreNetwork(
        N=args.input_dim, d=d, d_miss=d_miss,
        d_hidden=d * 4, diff_steps=args.diff_steps,
        n_heads=args.n_heads, dropout=args.dropout,
    ).to(device)

    classifier = MNARClassifier(args, d_miss=d_miss).to(device)
    alpha_bar_cpu = get_alpha_bar(args.diff_steps)

    ipe = len(train_loader)
    ema_start, ema_end = 0.996, 1.0
    momentum_scheduler = (
        ema_start + i * (ema_end - ema_start) / (ipe * args.epochs)
        for i in range(ipe * args.epochs + 1)
    )

    optimizer = torch.optim.Adam(
        list(online_enc.parameters())
        + list(score_net.parameters())
        + list(classifier.parameters()),
        lr=args.lr,
    )

    n_enc   = sum(p.numel() for p in online_enc.parameters())
    n_score = sum(p.numel() for p in score_net.parameters())
    n_cls   = sum(p.numel() for p in classifier.parameters())
    log(logger, f'Params — encoder: {n_enc:,}  score_net: {n_score:,}  '
                f'classifier: {n_cls:,}')

    best_metric = -1e9 if higher_better else 1e9

    for epoch in range(1, args.epochs + 1):
        online_enc.train(); score_net.train()
        classifier.train(); target_enc.train()
        train_loss = train_task = train_diff = train_miss = 0.0

        for batch in train_loader:
            for k in batch:
                batch[k] = batch[k].to(device)

            alpha_bar = alpha_bar_cpu.to(device)
            B = batch['x'].shape[0]

            with torch.no_grad():
                h_target, _ = target_enc(
                    x=batch['x'], mask=batch['mask'], lens=batch['lens'])
            ZT = h_target[:, :, 0, :]

            lbl = batch['labels']
            if lbl.dim() > 1:
                lbl = lbl.argmax(dim=1)
            elif lbl.dtype == torch.float32:
                lbl = lbl.long()

            x_m, mask_m, _ = masker.mask(
                batch['x'], batch['mask'], lbl,
                args.min_mask_ratio, args.max_mask_ratio,
            )

            h_online, _ = online_enc(x=x_m, mask=mask_m, lens=batch['lens'])
            delta_orig = batch['mask'].float().mean(dim=1)
            z_i, delta_hat = online_enc.miss_enc(delta_orig)
            Zc = h_online[:, :, 0, :]

            preds  = classifier(h_online, z_i)
            l_task = criterion(preds, batch['labels'])
            l_diff = compute_scd_diffusion_loss(
                ZT, Zc, z_i, score_net, alpha_bar, var_weights)
            l_miss = F.mse_loss(delta_hat, delta_orig)
            loss   = l_task + args.lambda_diff * l_diff + args.lambda_miss * l_miss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                m = next(momentum_scheduler)
                for p_online, p_target in zip(online_enc.parameters(),
                                               target_enc.parameters()):
                    p_target.data.mul_(m).add_((1.0 - m) * p_online.detach().data)

            train_loss += loss.item()   * B
            train_task += l_task.item() * B
            train_diff += l_diff.item() * B
            train_miss += l_miss.item() * B

        n_train = len(train_ds)
        log(logger,
            f'Epoch {epoch:3d} | '
            f'loss={train_loss/n_train:.4f}  '
            f'task={train_task/n_train:.4f}  '
            f'diff={train_diff/n_train:.4f}  '
            f'miss={train_miss/n_train:.4f}')

        val_loss, preds_all, labels_all = evaluate(
            online_enc, classifier, val_loader, criterion, device, logger)

        metrics = print_metrics(labels_all, preds_all, verbose=True)
        log(logger, f'         Val loss={val_loss/len(val_ds):.4f}')

        cur = metrics[save_metric]
        improved = (cur > best_metric) if higher_better else (cur < best_metric)
        if improved:
            best_metric = cur
            if args.save_model:
                state = {
                    'encoder':     online_enc.state_dict(),
                    'classifier':  classifier.state_dict(),
                    'score_net':   score_net.state_dict(),
                    'epoch':       epoch,
                    'val_metric':  best_metric,
                    'args':        vars(args),
                }
                torch.save(state,
                           os.path.join(args.save_dir, 'checkpoint-joint.pth'))
                log(logger, f'  *** Saved best ({save_metric}={best_metric:.4f}) ***')

    log(logger, '\n===== TEST =====')
    ckpt = torch.load(os.path.join(args.save_dir, 'checkpoint-joint.pth'),
                      map_location=device)
    online_enc.load_state_dict(ckpt['encoder'])
    classifier.load_state_dict(ckpt['classifier'])
    log(logger, f"Loaded best checkpoint from epoch {ckpt['epoch']} "
                f"(val {save_metric}={ckpt['val_metric']:.4f})")

    _, preds_all, labels_all = evaluate(
        online_enc, classifier, test_loader, criterion, device, logger)
    print_metrics(labels_all, preds_all, verbose=True)
