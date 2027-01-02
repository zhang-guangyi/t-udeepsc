import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class TokenwiseMessageAdapter(nn.Module):
    """One shared MLP per token; preserve the token axis exactly."""
    def __init__(self,dimension,max_tokens,hidden=512):
        super().__init__()
        if hidden<1:raise ValueError('MLP hidden dimension must be positive')
        self.dimension=dimension;self.max_tokens=max_tokens
        self.layers=nn.Sequential(nn.Linear(dimension,hidden),nn.GELU(),nn.Linear(hidden,dimension))
        self.register_buffer('initialized',torch.tensor(True))

    def forward(self,tokens):
        if tokens.ndim!=3 or tokens.shape[-1]!=self.dimension:
            raise ValueError('Expected [batch, tokens, dimension]')
        return self.layers(tokens)


def hard_message_quantize(quantizer,source,snr,training,temperature=.1,return_clean=False,counterfactual=False,receiver_centers=None):
    """Exact nearest VQ/AWGN/hard RX forward; same-noise soft backward only.

    No expected vector is used in forward. The sender derivative is biased,
    holding actual batch signal power fixed and linearizing the decoder input.
    Handles any packet length; one VQ index is one physical 16QAM symbol.
    """
    if quantizer.groups!=1 or quantizer.K!=16:raise ValueError('Message mode requires shared 16-entry VQ')
    state=np.random.get_state() if ((training and source.requires_grad) or counterfactual) and torch.is_grad_enabled() else None
    quantizer.last_message_counterfactual=None
    _,vq_loss=quantizer(source,snr=snr)
    batch,count,dimension=source.shape
    tx=quantizer.last_tx_indices[:,0].reshape(batch,count)
    rx=quantizer.last_indices[:,0].reshape(batch,count)
    centers=quantizer.embedding[0]
    receiver=centers if receiver_centers is None else receiver_centers
    if receiver.shape!=centers.shape:raise ValueError('TX/RX books must have identical index/dimension shapes')
    received=F.embedding(rx,receiver)
    clean=F.embedding(tx,receiver) if return_clean else None
    if state is not None:
        fixed_centers=centers.detach()
        fixed_receiver=receiver.detach()
        variance=fixed_centers.var(0,unbiased=False).sum().clamp_min(1e-6)
        scores=(2*source@fixed_centers.T-fixed_centers.square().sum(-1))/(temperature*variance)
        probability=scores.softmax(-1)
        if snr is None:
            soft=probability@fixed_receiver
            alternative_rx=torch.arange(16,device=source.device)[None,None,:].expand(batch,count,-1)
        else:
            from model_util import qam_tables
            from modulator import qam_demapper
            mapping,demapping=qam_tables(4)
            points=np.asarray([mapping[i] for i in range(16)])
            transmitted=tx.detach().cpu().numpy().reshape(-1)
            power=np.mean(np.abs(points[transmitted])**2)
            rng=np.random.RandomState();rng.set_state(state)
            noise=np.sqrt(power*10**(-float(snr)/10)/2)*(rng.randn(len(transmitted))+1j*rng.randn(len(transmitted)))
            bits=qam_demapper((points[None,:]+noise[:,None]).reshape(-1),demapping).reshape(-1,4)
            alternative_rx=(bits*np.asarray([8,4,2,1])).sum(-1).reshape(len(transmitted),16)
            if not np.array_equal(alternative_rx[np.arange(len(transmitted)),transmitted],rx.detach().cpu().numpy().reshape(-1)):
                raise AssertionError('Sender proxy noise does not match actual hard channel')
            alternative_rx=torch.as_tensor(alternative_rx,device=source.device,dtype=torch.long).reshape(batch,count,16)
            soft=(probability.unsqueeze(-1)*F.embedding(alternative_rx,fixed_receiver)).sum(-2)
        if counterfactual:
            quantizer.last_message_counterfactual=dict(message_cf_probability=probability,
                message_cf_rx=alternative_rx,message_actual_rx=rx)
        else:
            received=received+(soft-soft.detach())
        if return_clean:
            clean_soft=probability@fixed_receiver
            clean=clean+(clean_soft-clean_soft.detach())
    return (received,vq_loss,clean) if return_clean else (received,vq_loss)
