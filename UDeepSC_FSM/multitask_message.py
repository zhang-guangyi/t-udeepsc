"""Per-token hard transmission for ImgC, TextC, and both VQA modalities.
"""
import numpy as np
import torch
from torch import nn
from message_adapter import TokenwiseMessageAdapter, hard_message_quantize

STREAMS={'imgc':('imgc','img'),'textc':('textc','text'),
         'vqa_img':('vqa','img'),'vqa_text':('vqa','text')}


class PerImageBCE(nn.Module):
    """Sum answer losses within an image; average over physical batch size."""
    def forward(self,logits,targets):
        return nn.functional.binary_cross_entropy_with_logits(logits,targets,reduction='sum')/logits.shape[0]


class VQAValidationSubset(torch.utils.data.Dataset):
    """Fixed question IDs, official ground truths, and an explicit sample count."""
    evaluation_subset=True
    def __init__(self,dataset,count,seed=100):
        self.dataset=dataset
        self.indices=np.sort(np.random.RandomState(seed).choice(len(dataset),min(count,len(dataset)),replace=False))
        self.ques_list=[dataset.ques_list[int(i)] for i in self.indices]
        self.ix_to_ans=dataset.ix_to_ans;self.configs=dataset.configs
    def __len__(self):return len(self.indices)
    def __getitem__(self,index):return self.dataset[int(self.indices[index])]


class HardIndexResidual(nn.Module):
    """Map an ordered packet of hard indices to receiver memory corrections."""

    def __init__(self, max_tokens, decoder_dim, hidden=32):
        super().__init__()
        self.codes = nn.Embedding(16, hidden)
        self.slots = nn.Embedding(max_tokens, hidden)
        self.local = nn.Linear(hidden, hidden)
        self.packet = nn.Linear(hidden, hidden, bias=False)
        self.output = nn.Linear(hidden, decoder_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, indices):
        slots = self.slots.weight[:indices.shape[1]]
        local = torch.nn.functional.gelu(self.local(self.codes(indices) + slots))
        context = self.packet(local.mean(dim=1, keepdim=True))
        return self.output(torch.nn.functional.gelu(local + context))


class MultiTaskMessages(nn.Module):
    def __init__(self,image_dim,text_dim,decoder_dim,hidden=4096,capacities=None,hard_index_residual=False):
        super().__init__()
        self.adapters=nn.ModuleDict();self.projections=nn.ModuleDict();self.positions=nn.ModuleDict()
        for stream,(task,modality) in STREAMS.items():
            dimension=image_dim if modality=='img' else text_dim
            maximum=capacities[stream]
            self.adapters[stream]=TokenwiseMessageAdapter(dimension,maximum,hidden)
            self.projections[stream]=nn.Linear(dimension,decoder_dim)
            self.positions[stream]=nn.Embedding(maximum,decoder_dim)
            nn.init.normal_(self.positions[stream].weight,std=.2)
        self.hard_index_residuals = nn.ModuleDict()
        if hard_index_residual:
            with torch.random.fork_rng(devices=[]):
                for stream, position in self.positions.items():
                    self.hard_index_residuals[stream] = HardIndexResidual(position.num_embeddings, decoder_dim)

    def encode(self,model,value,task,modality,noise_std,snr):
        cache=getattr(model,'_message_encoder_cache',None) if model.training else None
        key=(task,modality,float(snr))
        if cache is not None and key in cache:return cache[key]
        encoder=model.img_encoder if modality=='img' else model.text_encoder
        result=encoder(value,task,noise_std)
        if cache is not None:cache[key]=result
        return result

    def masked_forward(self, model, img, text, task, noise_std, snr, channel_snr):
        """Keep dense features for masked attention. Only active symbols enter VQ."""
        masks, ratios, losses, counts = {}, {}, {}, {}
        memories, policies = [], []
        for stream, (owner, modality) in STREAMS.items():
            if owner != task:
                continue
            value = img if modality == 'img' else text
            tokens, stages, rho = self.encode(model, value, task, modality, noise_std, snr)
            masks[modality], ratios[modality] = stages, rho
            policy = torch.cat([torch.ones_like(stages[-1][:, :1]), stages[-1]], dim=1)
            policies.append(policy)
            active = policy.detach().squeeze(-1).bool()
            counts[stream] = active.sum(1).float().mean().item()
            if model.phase == 1:
                memory = self.projections[stream](tokens)
            else:
                messages = self.adapters[stream](tokens)
                vectors, losses[modality] = model.stream_codebook(stream)(
                    messages, snr=channel_snr, token_mask=active)
                # Dense inactive entries are suppressed by decoder cross-attention.
                slots = active.long().cumsum(1) - 1
                pos = self.positions[stream]
                memory = self.projections[stream](vectors) + pos(slots.clamp_max(pos.num_embeddings-1))
            memories.append(memory)
        memory = torch.cat(memories, dim=1)
        policy = torch.cat(policies, dim=1)
        queries = model.task_dict[task].weight[None].expand(memory.size(0), -1, -1)
        decoded = model.decoder(queries, memory, policy, None, None)
        model.last_task_message_symbols = counts
        return model.head[task](decoded.mean(1)), masks, ratios, losses

    def forward_task(self,model,img,text,task,noise_std,snr,channel_snr):
        if model.training:
            return self.masked_forward(model, img, text, task, noise_std, snr, channel_snr)
        masks, ratios, counts = {}, {}, {}
        memories = []
        for stream, (owner, modality) in STREAMS.items():
            if task != owner:
                continue
            value = img if modality == 'img' else text
            tokens, masks[modality], ratios[modality] = self.encode(
                model, value, task, modality, noise_std, snr)
            messages = self.adapters[stream](tokens)
            book = model.stream_codebook(stream)
            clean = stream in getattr(model, 'vq_clean_streams', ())
            result = hard_message_quantize(book, messages, channel_snr, False, return_clean=clean)
            vectors = result[2] if clean else result[0]
            counts[stream] = vectors.size(1)
            pos = self.positions[stream]
            slots = torch.arange(vectors.size(1), device=vectors.device)
            memory = self.projections[stream](vectors) + pos(slots.clamp_max(pos.num_embeddings-1))[None]
            if stream in self.hard_index_residuals:
                indices = book.last_tx_indices if clean else book.last_indices
                memory = memory + self.hard_index_residuals[stream](indices.reshape(messages.shape[:2]))
            memories.append(memory)
        memory = torch.cat(memories, dim=1)
        queries = model.task_dict[task].weight[None].expand(memory.size(0), -1, -1)
        logits = model.head[task](model.decoder(queries, memory, None, None, None).mean(1))
        model.last_task_message_symbols = counts
        model.last_task_rate_snr = float(snr)
        model.last_task_channel_snr = channel_snr
        return dict(outputs=logits, mask=masks, rho=ratios)


def balanced_task_batches(loaders, tasks, weights=None):
    """Read only the selected task and shuffle the batches in each task cycle."""
    cycle = [task for task, weight in zip(tasks, weights or [1] * len(tasks))
             for _ in range(weight)]
    total=min(len(loaders[task]) for task in tasks)
    iterators={}
    for step in range(total):
        slot = step % len(cycle)
        if slot == 0:
            order = np.random.permutation(len(cycle))
        task = cycle[order[slot]]
        if task not in iterators:iterators[task]=iter(loaders[task])
        yield task,next(iterators[task])

