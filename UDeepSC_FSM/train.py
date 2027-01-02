"""Two-phase training for the three-task UDeepSC FSM v2 model."""
import argparse
import os
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler
from utils import get_model, sel_criterion_train
from multitask_message import balanced_task_batches

TASKS = ('imgc', 'textc', 'vqa')


def objectives(net, task, batch, snr, criterion):
    features = {}
    if task != 'textc':
        features['img'] = batch[0]
    if task != 'imgc':
        features['text'] = batch[-2]
    logits, masks, ratios, vq = net(**features, ta_perform=task, test_snr=snr)
    terms = {'task': criterion(logits, batch[-1])}
    # Equations 19 and 20. CLS is never part of the sampled masks.
    errors = []
    for key, stages in masks.items():
        for mask, target in zip(stages, ratios[key]):
            actual = mask.mean(dim=(1, 2))
            errors.append((actual - target.reshape(-1)).square().mean())
    terms['fsm'] = torch.stack(errors).mean()
    if net.phase == 2:
        terms['rate'] = torch.stack([r[0].abs().mean() for r in ratios.values()]).mean()
        terms['vq'] = sum(vq.values())
    return terms


def check_gradients(net, task):
    encoders = [net.img_encoder] if task == 'imgc' else [net.text_encoder]
    if task == 'vqa':
        encoders = [net.img_encoder, net.text_encoder]
    for enc in encoders:
        for module, enabled in [(enc.FSM_Dict[task], True), (enc.RHO_Dict[task], net.phase == 2)]:
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            if enabled:
                assert grads and sum(g.abs().sum().item() for g in grads) > 0
            else:
                assert not grads
    for stream in net.last_task_message_symbols:
        grad = net.stream_codebook(stream).embedding.grad
        if net.phase == 1:
            assert grad is None
        else:
            assert grad is not None and grad.abs().sum().item() > 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', default='weights/model.pth')
    p.add_argument('--output', type=Path, default=Path('runs/joint'))
    p.add_argument('--phase1', type=int, default=1)
    p.add_argument('--phase2', type=int, default=1)
    p.add_argument('--steps', type=int, default=200, help='batches per epoch')
    p.add_argument('--batch-size', type=int, default=50)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=100)
    p.add_argument('--data-path', default='../UDeepSC/data')
    p.add_argument('--check', action='store_true', help='one real batch per task per phase, no files saved')
    opt = p.parse_args()
    if opt.check:
        opt.steps, opt.phase1, opt.phase2 = len(TASKS), 1, 1
    if min(opt.phase1,opt.phase2,opt.workers)<0 or min(opt.steps,opt.batch_size,opt.lr,opt.phase1+opt.phase2)<=0:
        p.error('Invalid training dimensions or learning rate')
    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed)
    torch.set_num_threads(4)
    os.environ.setdefault('VQA_DATASET_PATH','/8T2/zhangguangyi/Data_vqa/datasets/vqa')
    os.environ.setdefault('VQA_FEATURE_PATH','/8T2/zhangguangyi/Data_vqa/datasets/coco_extract')
    from datasets import build_dataset_train
    ck = torch.load(opt.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    config = ck['args']
    args = argparse.Namespace(**config)
    args.batch_size, args.num_workers = opt.batch_size, opt.workers
    args.data_path, args.train_interpolation = opt.data_path, 'bicubic'
    net = get_model(args)
    net.load_state_dict(ck.pop('model'), strict=True)
    net.to(opt.device)
    criteria = sel_criterion_train(args, TASKS, opt.device)
    datasets = build_dataset_train(True, TASKS, args)
    loaders = {t:DataLoader(d, batch_size=opt.batch_size, num_workers=opt.workers,
                 sampler=RandomSampler(d, replacement=True, num_samples=opt.steps*opt.batch_size))
               for t,d in datasets.items()}
    if not opt.check:
        opt.output.mkdir(parents=True, exist_ok=True)
    for phase, epochs in enumerate((opt.phase1,opt.phase2), 1):
        if not epochs:
            continue
        net.set_phase(phase)
        optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                                      lr=opt.lr, weight_decay=5e-3)
        for epoch in range(epochs):
            for i,(task,batch) in enumerate(balanced_task_batches(loaders,TASKS),1):
                snr = float(np.random.uniform(-6,12))
                optimizer.zero_grad(set_to_none=True)
                terms = objectives(net, task, [x.to(opt.device) for x in batch], snr, criteria[task])
                loss = sum(terms.values())
                if not torch.isfinite(loss):
                    raise FloatingPointError((task,terms))
                loss.backward()
                if opt.check:
                    check_gradients(net,task)
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                if opt.check or i%20==0 or i==opt.steps:
                    print(f'phase={phase} epoch={epoch+1} step={i} {task} snr={snr:.2f}',
                          {k:round(v.item(),6) for k,v in terms.items()},flush=True)
            if not opt.check:
                dest = opt.output / f'phase{phase}.pth'
                if dest.resolve() in (Path(opt.checkpoint).resolve(), Path('weights/model.pth').resolve()):
                    raise ValueError('Choose an output directory separate from the source')
                tmp = dest.with_suffix('.tmp')
                torch.save({'args':config,'model':net.state_dict()},tmp)
                tmp.replace(dest)
    if opt.check:
        print('PASS: both phases, all three tasks, FSM, RHO and VQ gradients')


if __name__ == '__main__':
    main()
