"""Strict reload, end-to-end symbol counts, and monotonicity."""
import argparse
from argparse import Namespace
import torch
import numpy as np
import model
from utils import get_model
from multitask_message import STREAMS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',default='weights/model.pth')
    opts = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    np.random.seed(42)
    ck = torch.load(opts.checkpoint, map_location='cpu',weights_only=True,mmap=True)
    print(ck['args'])
    net = get_model(Namespace(**ck['args']))
    print(net.load_state_dict(ck['model'],strict=True))
    assert set(net.codebook) == {'imgc', 'textc'}
    assert net.stream_codebook('imgc') is net.stream_codebook('vqa_img')
    assert net.stream_codebook('textc') is net.stream_codebook('vqa_text')
    assert net.codebook['imgc'] is not net.codebook['textc']
    print('Verified two shared modality codebooks')
    net.eval()
    inputs = dict(imgc=dict(img=torch.randn(1,3,224,224)),
                  textc=dict(text=torch.randint(0,2000,(1,66))),
                  vqa=dict(img=torch.randn(1,100,2048), text=torch.randint(0,2000,(1,16))))
    with torch.no_grad():
        grid = torch.linspace(-6,12,1801)
        for task,mod in STREAMS.values():
            enc=getattr(net,mod+'_encoder')
            ratios=enc.RHO_Dict[task](10**(-grid/20)).flatten()
            assert torch.isfinite(ratios).all() and (ratios.diff()<=1e-6).all()
        print('Monotonic on 1801 SNR points per stream')
        previous = None
        for snr in range(-6,13,2):
            counts={}
            for task,x in inputs.items():
                result=net(**x,ta_perform=task,test_snr=snr)
                assert torch.isfinite(result['outputs']).all()
                counts.update(net.last_task_message_symbols)
            print(snr,counts)
            assert set(counts) == set(STREAMS)
            if previous:
                assert all(0 < counts[k] <= previous[k] for k in counts)
            previous = counts


if __name__ == '__main__':
    main()
