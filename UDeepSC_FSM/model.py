import torch
import torch.nn as nn
from functools import partial
from trans_deocer import Decoder
from timm.models.registry import register_model
from model_util import TextEncoder_FSM, VectorQuantizer, ViTEncoder_FSM, _cfg
from base_args import IMGC_NUMCLASS, TEXTC_NUMCLASS, VQA_NUMCLASS

__all__ = [
    'UDeepSC_model']


class UDeepSC(nn.Module):
    def __init__(self,mode='tiny', use_vq=False, vq_groups=1, vq_bits=4,
                 vq_neighbor_weight=0.0,
                 capacities=None,multitask_tokenwise=False,multitask_message_hidden=4096,multitask_hard_index_residual=False,
                 img_size=224, patch_size=16, encoder_in_chans=3, encoder_num_classes=0, 
                 img_embed_dim=384, text_embed_dim=384, speech_embed_dim=128, img_encoder_depth=4, 
                 text_encoder_depth=4, speech_encoder_depth=4, encoder_num_heads=12, decoder_num_classes=768, 
                 decoder_embed_dim=512, decoder_depth=8, decoder_num_heads=8, mlp_ratio=4., 
                 qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0., drop_path_rate=0., 
                 norm_layer=nn.LayerNorm, init_values=0.,use_learnable_pos_emb=False,num_classes=0, 
                 ):

        super().__init__()
        if not (use_vq and multitask_tokenwise and capacities):
            raise ValueError("Load a v2 multi-task checkpoint with decoder slot dimensions")
        self.phase = 2
        self.use_vq = use_vq
        self.vq_selected_tokens_only = False
        self.frozen_encoder_inference_path = False
        self.vqa_full_finetune = False
        self.train_snr = 12.0
        self.vq_channel_snr = 'match'
        self.vq_clean_cls_weight = 0.0
        self.message_temperature=.1
        self.img_encoder = ViTEncoder_FSM(img_size=img_size, patch_size=patch_size, in_chans=encoder_in_chans, 
                                num_classes=encoder_num_classes, embed_dim=img_embed_dim,depth=img_encoder_depth,
                                num_heads=encoder_num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,drop_rate=drop_rate, 
                                drop_path_rate=drop_path_rate,norm_layer=norm_layer, init_values=init_values,
                                use_learnable_pos_emb=use_learnable_pos_emb)
        
        text_embed_dim = 128 if mode == 'tiny' else 512
        
        self.text_encoder = TextEncoder_FSM(in_chans=encoder_in_chans, 
                                num_classes=encoder_num_classes, embed_dim=text_embed_dim,depth=text_encoder_depth,
                                num_heads=2, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,drop_rate=drop_rate, 
                                drop_path_rate=drop_path_rate,norm_layer=norm_layer, init_values=init_values,
                                use_learnable_pos_emb=use_learnable_pos_emb, mode=mode)
        
        self.text_channel_to_decoder = nn.Linear(text_embed_dim, decoder_embed_dim)
        self.img_channel_to_decoder = nn.Linear(img_embed_dim, decoder_embed_dim)
        self.task_dict = nn.ModuleDict({
            task: nn.Embedding(25, decoder_embed_dim)
            for task in ('imgc', 'textc', 'vqa')
        })
        self.head = nn.ModuleDict({
            'imgc': nn.Linear(decoder_embed_dim, IMGC_NUMCLASS),
            'textc': nn.Linear(decoder_embed_dim, TEXTC_NUMCLASS),
            'vqa': nn.Linear(decoder_embed_dim, VQA_NUMCLASS),
        })

        
        self.codebook = nn.ModuleDict()
        self.bit_per_digit = vq_bits
        
        # Checkpoint keys name the shared image and text quantizers.
        for key, dimension in (('imgc', img_embed_dim), ('textc', text_embed_dim)):
            self.codebook[key] = VectorQuantizer(
                num_embeddings=2**self.bit_per_digit,
                embedding_dim=dimension,
                quan_bits=self.bit_per_digit,
                groups=vq_groups,
                qam_neighbor_weight=vq_neighbor_weight,
            )
        self.decoder = Decoder(depth=decoder_depth,embed_dim=decoder_embed_dim, 
                                num_heads=decoder_num_heads, dff=mlp_ratio*decoder_embed_dim, 
                                drop_rate=drop_rate)
        self.multitask_tokenwise=multitask_tokenwise
        self.task_transmission=None
        if multitask_hard_index_residual and not (multitask_tokenwise and use_vq and vq_groups == 1 and vq_bits == 4):
            raise ValueError('Hard index residuals require multi-task 16QAM VQ')
        if multitask_tokenwise:
            from multitask_message import MultiTaskMessages
            self.task_transmission=MultiTaskMessages(img_embed_dim,text_embed_dim,decoder_embed_dim,
                                                     hidden=multitask_message_hidden, capacities=capacities,
                                                     hard_index_residual=multitask_hard_index_residual)
            for layer in (self.img_channel_to_decoder,self.text_channel_to_decoder):
                layer.requires_grad_(False)
            if not use_vq:
                self.task_transmission.adapters.requires_grad_(False)
                self.task_transmission.positions.requires_grad_(False)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_num_layers(self):
        return len(self.img_encoder.blocks)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token', 'mask_token'}

    def stream_codebook(self, stream):
        from multitask_message import STREAMS
        modality = STREAMS[stream][1]
        return self.codebook[{'img': 'imgc', 'text': 'textc'}[modality]]

    def set_phase(self, phase):
        """Algorithm 1. Evaluation always uses the complete digital channel."""
        if phase not in (1, 2):
            raise ValueError("Expected phase 1 or 2")
        self.phase = phase
        for module in (self.img_encoder.RHO_Dict, self.text_encoder.RHO_Dict,
                       self.codebook, self.task_transmission.adapters,
                       self.task_transmission.positions):
            module.requires_grad_(phase == 2)
        return self.train()

    def forward(self, text=None, img=None, speech=None, ta_perform=None, test_snr=None):
        if ta_perform not in self.head:
            raise ValueError(ta_perform)
        snr = float(self.train_snr if test_snr is None else test_snr)
        noise = next(self.parameters()).new_tensor([10 ** (-snr / 20)])
        channel = snr if self.vq_channel_snr == 'match' else self.vq_channel_snr
        return self.task_transmission.forward_task(self, img, text, ta_perform, noise, snr, channel)

@register_model
def UDeepSC_model(pretrained=False, **kwargs):
    kwargs.pop('init_ckpt', None)
    model = UDeepSC(
        mode='medium',
        img_size=224,
        patch_size=32,
        img_embed_dim=768,
        text_embed_dim=384,
        speech_embed_dim=128,
        img_encoder_depth=12,
        text_encoder_depth=4,
        speech_encoder_depth=4,
        encoder_num_heads=12,
        decoder_embed_dim=128,
        decoder_depth=6,
        decoder_num_heads=4,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        use_learnable_pos_emb=True,
        **kwargs)
    model.default_cfg = _cfg()
    return model
