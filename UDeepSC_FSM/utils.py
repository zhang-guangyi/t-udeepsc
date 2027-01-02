import torch
from timm.models import create_model
from timm.loss import LabelSmoothingCrossEntropy
from multitask_message import PerImageBCE


def sel_criterion_test(args, device, task):
    if task == 'vqa':
        return torch.nn.BCEWithLogitsLoss(reduction='sum').to(device)
    return LabelSmoothingCrossEntropy(smoothing=args.smoothing).to(device)


def sel_criterion_train(args, tasks, device):
    return {task: PerImageBCE().to(device) if task == 'vqa'
            else sel_criterion_test(args, device, task) for task in tasks}


def get_model(args):
    import model as _registry  # Register UDeepSC_model with timm.
    print(f"Creating model: {args.model}")
    model = create_model(
        args.model,
        pretrained=False, capacities=args.capacities,
        drop_path_rate=args.drop_path,
        drop_block_rate=None,
        use_vq=args.use_vq,
        vq_groups=args.vq_groups,
        vq_bits=getattr(args, 'vq_bits', 4),
        vq_neighbor_weight=getattr(args, 'vq_neighbor_weight', 0.0),
        multitask_tokenwise=getattr(args,'multitask_tokenwise',False),
        multitask_message_hidden=getattr(args,'multitask_message_hidden',4096),
        multitask_hard_index_residual=getattr(args,'multitask_hard_index_residual',False),
    )
 
    if hasattr(args, "rho_width"):
        from rho import RhoMapper
        for encoder in (model.img_encoder, model.text_encoder):
            for task in encoder.RHO_Dict:
                encoder.RHO_Dict[task] = RhoMapper(args.rho_width)
    return model

def batch_index_select(x, idx):
    if len(x.size()) == 3:
        B, N, C = x.size()
        N_new = idx.size(1)
        offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1) * N
        idx = idx + offset
        out = x.reshape(B*N, C)[idx.reshape(-1)].reshape(B, N_new, C)
        return out
    elif len(x.size()) == 2:
        B, N = x.size()
        N_new = idx.size(1)
        offset = torch.arange(B, dtype=torch.long, device=x.device).view(B, 1) * N
        idx = idx + offset
        out = x.reshape(B*N)[idx.reshape(-1)].reshape(B, N_new)
        return out
    else:
        raise NotImplementedError


