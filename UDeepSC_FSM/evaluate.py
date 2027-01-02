import argparse
import csv
import gc
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / 'UDeepSC' / 'data'
TASKS = ('imgc', 'textc', 'vqa')
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', type=Path, help='merged v2 checkpoint')
    parser.add_argument('--snrs', nargs='+', type=float, default=list(range(-6, 13, 2)),
                        help='test SNRs in dB, including values between integer values (default: -6,-4,...,12)')
    parser.add_argument('--vq-channel', choices=('match', 'clean', 'zero-noise'), default='match',
                        help='match SNR; clean uses hard codewords; zero-noise keeps soft demodulation but adds no AWGN')
    parser.add_argument('--tasks', nargs='+', choices=TASKS,
                        help='tasks to evaluate (default: tasks trained by the checkpoint)')
    parser.add_argument('--vqa-channel-ablation', action='store_true',
                        help='Compare both-noisy, image-only noise, text-only noise and clean hard VQ')
    parser.add_argument('--vqa-samples', type=int, default=0,
                        help='Use a fixed seeded VQA validation subset (0 uses every question)')
    parser.add_argument('--batch-size', type=int, default=14)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--data-path', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--vqa-dataset-path', type=Path,
                        default=Path(os.environ.get('VQA_DATASET_PATH',
                            '/8T2/zhangguangyi/Data_vqa/datasets/vqa')))
    parser.add_argument('--vqa-feature-path', type=Path,
                        default=Path(os.environ.get('VQA_FEATURE_PATH',
                            '/8T2/zhangguangyi/Data_vqa/datasets/coco_extract')))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--output-dir', type=Path,
                        help='result directory (default: a timestamped directory under history/evaluation)')
    args = parser.parse_args()
    if not args.snrs or any(not np.isfinite(snr) or not -6 <= snr <= 12 for snr in args.snrs):
        parser.error('--snrs must contain finite values between -6 and 12 dB')
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error('--batch-size must be positive and --num-workers cannot be negative')
    if args.vqa_samples < 0:
        parser.error('--vqa-samples cannot be negative')
    if args.vqa_channel_ablation and (args.vq_channel != 'match' or args.tasks not in (None, ['vqa'])):
        parser.error('--vqa-channel-ablation requires VQA and --vq-channel match')
    return args


def save_results(output_dir, metadata, rows):
    # Save after each task so a long VQA sweep retains completed measurements.
    with (output_dir / 'results.json').open('w', encoding='utf-8') as handle:
        json.dump({'metadata': metadata, 'results': rows}, handle, indent=2, ensure_ascii=False)
    with (output_dir / 'results.csv').open('w', newline='', encoding='utf-8') as handle:
        fields = (
            'task', 'snr_db', 'samples', 'image_keep', 'text_keep', 'total_keep',
            'accuracy_percent', 'loss', 'vqa_result_file')
        if metadata.get('vqa_channel_ablation'):
            fields += ('vqa_channel_condition',)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in writer.fieldnames} for row in rows)


def main():
    cli = parse_args()
    # The VQA loader uses project-relative auxiliary files.
    cli.data_path = cli.data_path.expanduser().resolve()
    cli.vqa_dataset_path = cli.vqa_dataset_path.expanduser().resolve()
    cli.vqa_feature_path = cli.vqa_feature_path.expanduser().resolve()
    if cli.output_dir is not None:
        cli.output_dir = cli.output_dir.expanduser().resolve()
    checkpoint_path = (cli.checkpoint or HERE/"weights/model.pth").resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if cli.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; pass --device cpu or select a visible GPU')
    os.chdir(HERE)

    # These imports read the local tokenizer and project modules, so --help stays quick.
    import model as _model_registry  # registers UDeepSC_model with timm
    from datasets import build_dataset_test
    from engine import evaluate, evaluate_vqa
    from utils import get_model, sel_criterion_test

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    saved_args = checkpoint.get('args') if isinstance(checkpoint, dict) else None
    if saved_args is None:
        raise ValueError('Checkpoint has no training arguments; cannot verify model settings')
    if isinstance(saved_args, dict):
        from argparse import Namespace
        saved_args = Namespace(**saved_args)
    cli.tasks = cli.tasks or list(TASKS)
    if cli.vqa_channel_ablation:
        if not (getattr(saved_args, 'multitask_tokenwise', False) and saved_args.use_vq
                and not getattr(saved_args, 'vq_soft_demod', False)):
            raise ValueError('VQA channel ablation requires a multi-task hard VQ checkpoint')
        cli.tasks = ['vqa']

    saved_args.batch_size = cli.batch_size
    saved_args.num_workers = cli.num_workers
    saved_args.data_path = str(cli.data_path)
    os.environ['VQA_DATASET_PATH'] = str(cli.vqa_dataset_path)
    os.environ['VQA_FEATURE_PATH'] = str(cli.vqa_feature_path)

    model = get_model(saved_args)
    for quantizer in model.codebook.values():
        quantizer.soft_demod = getattr(saved_args, 'vq_soft_demod', False)
    state = checkpoint['model']
    model.load_state_dict(state, strict=True)
    del checkpoint, state
    gc.collect()
    device = torch.device(cli.device)
    model.to(device).eval()
    if cli.vq_channel == 'zero-noise':
        # Keep the saved receiver's soft posterior calculation at the chosen
        # SNR, but remove the sampled AWGN for a controlled channel ablation.
        import model_util
        model_util.channel_Awgn = lambda tx_signal, snr, output_power=False: tx_signal
    model.vq_channel_snr = None if cli.vq_channel == 'clean' else 'match'
    print(f'Loaded {checkpoint_path} (VQ: {model.use_vq}, groups: {saved_args.vq_groups}, '
          f'bits: {getattr(saved_args, "vq_bits", 4)})')

    output_dir = cli.output_dir or (HERE / 'history/evaluation' /
                                    f'{checkpoint_path.stem}_{datetime.now():%Y%m%d_%H%M%S}')
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        'checkpoint': str(checkpoint_path),
        'use_vq': bool(model.use_vq), 'vq_groups': saved_args.vq_groups,
        'vq_bits': getattr(saved_args, 'vq_bits', 4),
        'vq_channel': cli.vq_channel,
        'tasks': cli.tasks, 'snrs_db': cli.snrs, 'seed': cli.seed,
        'data_path': saved_args.data_path, 'vqa_dataset_path': os.environ['VQA_DATASET_PATH'],
        'vqa_feature_path': os.environ['VQA_FEATURE_PATH'],
        'image_keep/text_keep': 'include one CLS token per present modality',
    }
    if cli.vqa_channel_ablation:
        metadata['vqa_channel_ablation'] = True
    loaders = {}
    for task in cli.tasks:
        dataset = build_dataset_test(False, saved_args, ta_perform=task)
        if task == 'vqa' and cli.vqa_samples:
            from multitask_message import VQAValidationSubset
            dataset = VQAValidationSubset(dataset, cli.vqa_samples, cli.seed)
        loader = torch.utils.data.DataLoader(
            dataset, sampler=torch.utils.data.SequentialSampler(dataset),
            batch_size=cli.batch_size, num_workers=cli.num_workers,
            pin_memory=device.type == 'cuda', drop_last=False)
        loaders[task] = (dataset, loader, sel_criterion_test(saved_args, device, task))

    from itertools import product

    rows = []
    conditions = (('both_noisy', ()), ('image_noisy', ('vqa_text',)),
                  ('text_noisy', ('vqa_img',)), ('both_clean', ('vqa_img', 'vqa_text')))
    if not cli.vqa_channel_ablation:
        conditions = ((None, ()),)
    for snr in cli.snrs:
        for task, (condition, clean_streams) in product(cli.tasks, conditions):
            model.vq_clean_streams = clean_streams
            torch.manual_seed(cli.seed)
            np.random.seed(cli.seed)
            if device.type == 'cuda':
                torch.cuda.manual_seed_all(cli.seed)
            dataset, loader, criterion = loaders[task]
            result_file = None
            if task == 'vqa':
                suffix = f'_{condition}' if condition else ''
                result_file = output_dir / f'vqa_predictions_{snr:g}dB{suffix}.json'
                metrics = evaluate_vqa(task, model, loader, device, criterion,
                                       test_snr=snr, result_file=result_file, quiet_progress=True)
                accuracy_percent = float(metrics['overall'])
                loss = None
            else:
                metrics = evaluate(task, model, loader, device, criterion,
                                   test_snr=snr, print_freq=max(1, len(loader)),)
                accuracy_percent = float(metrics['acc']) * 100
                loss = float(metrics['loss'])
            counts = model.last_task_message_symbols
            image_keep = counts.get('imgc', counts.get('vqa_img', 0))
            text_keep = counts.get('textc', counts.get('vqa_text', 0))
            row = {
                'task': task, 'snr_db': snr, 'samples': len(dataset),
                'image_keep': image_keep, 'text_keep': text_keep,
                'total_keep': image_keep + text_keep,
                'accuracy_percent': accuracy_percent, 'loss': loss,
                'vqa_result_file': str(result_file) if result_file else None,
                'metrics': metrics,
            }
            if condition:
                row['vqa_channel_condition'] = condition
            rows.append(row)
            save_results(output_dir, metadata, rows)
            print(f'{task} @ {snr:g} dB {condition or ""}: accuracy={accuracy_percent:.3f}% '
                  f'loss={loss if loss is not None else "n/a"}', flush=True)
    print(f'\nResults: {output_dir / "results.csv"} and {output_dir / "results.json"}')


if __name__ == '__main__':
    main()
