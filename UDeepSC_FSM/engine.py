import json
import numpy as np
import torch
from typing import Iterable
from vqa_utils import VQA_Tool, VQA_Eval
from timm.utils import AverageMeter


@torch.no_grad()
def evaluate(ta_perform, net, dataloader, device, criterion, print_freq=10, test_snr=12):
    net.eval()
    accuracy, losses = AverageMeter(), AverageMeter()
    key = {'imgc': 'img', 'textc': 'text'}[ta_perform]
    for step, (inputs, targets) in enumerate(dataloader):
        targets = targets.to(device)
        logits = net(**{key: inputs.to(device)}, ta_perform=ta_perform,
                     test_snr=test_snr)['outputs']
        accuracy.update(logits.argmax(1).eq(targets).float().mean().item(), len(targets))
        losses.update(criterion(logits, targets).item(), len(targets))
        if step % print_freq == 0:
            print(ta_perform, step, net.last_task_message_symbols)
    return dict(loss=losses.avg, acc=accuracy.avg)


@torch.no_grad()
def evaluate_vqa(ta_perform: str, net: torch.nn.Module, dataloader: Iterable, 
                  device: torch.device, criterion: torch.nn.Module, print_freq=500, test_snr=12,
                  result_file=None, quiet_progress=False):
    net.eval()
    dataset = dataloader.dataset
    qid_list = [ques['question_id'] for ques in dataset.ques_list]
    ans_ix_list = []
    i = 0
    for batch_idx, (imgs, texts, targets) in enumerate(dataloader):
        imgs, texts, targets = imgs.to(device), texts.to(device), targets.to(device)
        batch_size = imgs.shape[0]
        i += batch_size
        outputs_dict = net(img=imgs, text=texts, ta_perform=ta_perform, test_snr=test_snr)
        outputs = outputs_dict['outputs']
        pred_np = outputs.cpu().data.numpy()
        pred_argmax = np.argmax(pred_np, axis=1)
        if pred_argmax.shape[0] != dataset.configs.eval_batch_size:
            pred_argmax = np.pad(
                pred_argmax,(0, dataset.configs.eval_batch_size - pred_argmax.shape[0]),
                mode='constant',constant_values=-1)
        ans_ix_list.append(pred_argmax)
        if batch_idx % print_freq == 0:
            print('Test %d/%d:' %(batch_idx*batch_size, 
                        len(dataloader.dataset)))
        
    ans_ix_list = np.array(ans_ix_list).reshape(-1)
    result = [{
        'answer': dataset.ix_to_ans[str(ans_ix_list[qix])],  # ix_to_ans(load with json) keys are type of string
        'question_id': int(qid_list[qix])}for qix in range(qid_list.__len__())]

    result_eval_file = str(result_file) if result_file is not None else (
        'vqaeval_result/result_run_' + dataset.configs.version + '.json')
    from pathlib import Path
    Path(result_eval_file).parent.mkdir(parents=True, exist_ok=True)
    print('Save the result to file: {}'.format(result_eval_file))
    with open(result_eval_file, 'w', encoding='utf-8') as result_handle:
        json.dump(result, result_handle)

    # create vqa object and vqaRes object
    ques_file_path = dataset.configs.question_path['val']
    ans_file_path = dataset.configs.answer_path['val']
    vqa = VQA_Tool(ans_file_path, ques_file_path)
    if getattr(dataset,'evaluation_subset',False):
        selected=set(qid_list)
        vqa.dataset['annotations']=[x for x in vqa.dataset['annotations'] if x['question_id'] in selected]
        vqa.questions['questions']=[x for x in vqa.questions['questions'] if x['question_id'] in selected]
        vqa.createIndex()
        print(f'VQA validation subset: {len(selected)} fixed questions; official scoring',flush=True)
    vqaRes = vqa.loadRes(result_eval_file, ques_file_path)
    vqaEval = VQA_Eval(vqa, vqaRes, n=2)  
    if quiet_progress:
        vqaEval.updateProgress = lambda _progress: None
    vqaEval.evaluate()
    print('Symbols including CLS', net.last_task_message_symbols)
    return vqaEval.accuracy
