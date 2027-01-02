import math
import os
import numpy as np
from timm.models.registry import register_model
from timm.models.layers import drop_path, to_2tuple, trunc_normal_
from transformers.models.bert.modeling_bert import BertEmbeddings
import torch
import torch.nn as nn
import torch.distributed as dist
from channel import *
from modulator import *
from functools import partial, lru_cache
from scipy.optimize import linear_sum_assignment
import torch.nn.functional as F
from utils import batch_index_select
from rho import RhoMapper
from transformers import BertConfig
from transformers import BertForSequenceClassification, BertModel


def _cfg(url='', **kwargs):
    return {
        'url': url,
        'num_classes': 1000, 'input_size': (3, 224, 224), 'pool_size': None,
        'crop_pct': .9, 'interpolation': 'bicubic',
        'mean': (0.5, 0.5, 0.5), 'std': (0.5, 0.5, 0.5),
        **kwargs
    }

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)
    
    def extra_repr(self) -> str:
        return 'p={}'.format(self.drop_prob)

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def softmax_with_policy(self, attn, policy, eps=1e-6):
        B, N, _ = policy.size()
        B, H, N, N = attn.size()
        attn_policy = policy.reshape(B, 1, 1, N)  # * policy.reshape(B, 1, N, 1)
        eye = torch.eye(N, dtype=attn_policy.dtype, device=attn_policy.device).view(1, 1, N, N)
        attn_policy = attn_policy + (1.0 - attn_policy) * eye
        max_att = torch.max(attn, dim=-1, keepdim=True)[0]
        attn = attn - max_att
        # attn = attn.exp_() * attn_policy
        # return attn / attn.sum(dim=-1, keepdim=True)

        # for stable training
        attn = attn.to(torch.float32).exp_() * attn_policy.to(torch.float32)
        attn = (attn + eps/N) / (attn.sum(dim=-1, keepdim=True) + eps)
        return attn.type_as(max_att)

    def forward(self, x, policy):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if policy is None:
            attn = attn.softmax(dim=-1)
        else:
            attn = self.softmax_with_policy(attn, policy)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x



class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, policy=None):
        x = x + self.drop_path(self.attn(self.norm1(x), policy=policy))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.patch_shape = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x, **kwargs):
        B, C, H, W = x.shape
        # FIXME look at relaxing size constraints
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x
    
def get_sinusoid_encoding_table(n_position, d_hid): 
    ''' Sinusoid position encoding table ''' 
    # TODO: make it with torch instead of numpy 
    def get_position_angle_vec(position): 
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)] 

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)]) 
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2]) # dim 2i 
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2]) # dim 2i+1 

    return torch.FloatTensor(sinusoid_table).unsqueeze(0) 


class ViTEncoder_FSM(nn.Module):
    """ Vision Transformer with FIM
    """
    def __init__(self, img_size=224, patch_size=32, in_chans=3, num_classes=0, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, init_values=None,
                 use_learnable_pos_emb=False,num_FSM=2):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.depth = depth
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        self.linear_embed_vqa = nn.Linear(2048, self.embed_dim)
        self.linear_embed_msa = nn.Linear(35, self.embed_dim)
        num_patches = self.patch_embed.num_patches

        # TODO: Add the cls token
        self.cls_token = nn.ParameterDict()
        self.cls_token['imgr'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_token['imgc'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_token['vqa'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_token['msa'] = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.task_embedd = nn.ParameterDict()
        self.task_embedd['imgr'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.task_embedd['imgc'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.task_embedd['vqa'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.task_embedd['msa'] = nn.Parameter(torch.zeros(1, 1, embed_dim))

        if use_learnable_pos_emb:
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        else:
            # sine-cosine positional embeddings 
            self.pos_embed = get_sinusoid_encoding_table(num_patches + 1, embed_dim)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        self.norm =  norm_layer(embed_dim)
        if use_learnable_pos_emb:
            trunc_normal_(self.pos_embed, std=.02)
        for key in self.cls_token.keys():
            trunc_normal_(self.cls_token[key], std=.02)
            trunc_normal_(self.task_embedd[key], std=.02)
        self.apply(self._init_weights)

        ####  Configurations of FIM
        self.num_FSM = num_FSM
        self.mask_num_imgc = int((img_size/patch_size)**2) + 1
        self.mask_num_vqa = 101
       
         
        self.FSM_Dict = nn.ModuleDict({
            'imgc': nn.ModuleList([FSM(self.mask_num_imgc, embed_dim) for _ in range(self.num_FSM)]),
            'vqa': nn.ModuleList([FSM(self.mask_num_vqa, embed_dim) for _ in range(self.num_FSM)])
        })
        
        self.RHO_Dict = nn.ModuleDict({
            'imgc': RhoMapper(),
            'vqa': RhoMapper()
        })
        self.noise_func = nn.Sequential(nn.Linear(1,16),nn.ReLU(),nn.Linear(16,64),
                        nn.ReLU(), nn.Linear(64, embed_dim//2),nn.ReLU())   
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_num_layers(self):
        return len(self.blocks)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def forward(self, x, ta_perform, noise_std):
        if ta_perform.startswith('vqa'):
            x = self.linear_embed_vqa(x)
            batch_size = x.shape[0]
            cls_tokens = self.cls_token[ta_perform].expand(batch_size, -1, -1).to(x.device) 
            task_embedd = self.task_embedd[ta_perform].expand(batch_size, -1, -1).to(x.device)
            x = torch.cat((cls_tokens, x, task_embedd), dim=1)
        elif ta_perform.startswith('msa'):
            x = self.linear_embed_msa(x)
            batch_size = x.shape[0]
            cls_tokens = self.cls_token[ta_perform].expand(batch_size, -1, -1).to(x.device)
            task_embedd = self.task_embedd[ta_perform].expand(batch_size, -1, -1).to(x.device)
            x = torch.cat((cls_tokens, x, task_embedd), dim=1)
        elif ta_perform.startswith('img'):
            x = self.patch_embed(x)
            batch_size = x.shape[0]
            cls_tokens = self.cls_token[ta_perform].expand(batch_size, -1, -1).to(x.device) 
            task_embedd = self.task_embedd[ta_perform].expand(batch_size, -1, -1).to(x.device) 
            x = torch.cat((cls_tokens, x), dim=1)
            x = x + self.pos_embed.type_as(x).to(x.device).clone().detach()
            x = torch.cat((x, task_embedd), dim=1)
            
        for d in range(self.depth-self.num_FSM):
            x = self.blocks[d](x)
        m_group = []                
        device, batch_size = x.device, x.shape[0]
        mask_num = self.mask_num_imgc if ta_perform.startswith('img') else self.mask_num_vqa
        prev_m = torch.ones(batch_size, mask_num, 1, dtype=x.dtype, device=device)    
        noise_feature = self.noise_func(noise_std)    
          
        rho = self.RHO_Dict[ta_perform](noise_std)
        rho_list = [rho**(i+1) for i in range(self.num_FSM)]
        for d in range(self.depth-self.num_FSM,self.depth):
            index = d-self.depth+self.num_FSM
            x, curr_m = self.FSM_Dict[ta_perform][index](
                x, noise_feature, prev_m, num_skip=1, ratio=rho_list[index])
            if self.training:
                m_group.append(curr_m)
                cls_m = torch.ones(batch_size, 1, 1, dtype=x.dtype, device=x.device)     
                policy = torch.cat([cls_m, curr_m], dim=1)
                x = self.blocks[d](x, policy)
            else:
                x = self.blocks[d](x)
            prev_m = curr_m
        
        x = self.norm(x)     
        return x, m_group, rho_list
    


class TextEncoder_FSM(nn.Module):
    """ text Transformer with FIM
    """
    def __init__(self, in_chans=3, num_classes=0, embed_dim=768, depth=12,num_heads=12, 
                 mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., norm_layer=nn.LayerNorm, init_values=None,
                 use_learnable_pos_emb=False, mode='tiny', num_FSM=2):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        config = BertConfig.from_json_file(os.path.join(os.path.dirname(__file__), "bert_config.json"))
        self.bert = BertModel(config)
        if self.bert.config.hidden_size != embed_dim:
            raise ValueError('BERT hidden size must match text embedding dimension')
        self.depth = depth
        # TODO: Add the cls token
        self.cls_token = nn.ParameterDict()
        self.cls_token['textr'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_token['textc'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_token['vqa'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.cls_token['msa'] = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.task_embedd = nn.ParameterDict()
        self.task_embedd['textr'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.task_embedd['textc'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.task_embedd['vqa'] = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.task_embedd['msa'] = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # BERT supplies positional embeddings for the text tokens.

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer)
            for i in range(depth)])
        self.norm =  norm_layer(embed_dim)
        for key in self.cls_token.keys():
            trunc_normal_(self.cls_token[key], std=.02)
            trunc_normal_(self.task_embedd[key], std=.02)
        # Keep the pretrained BERT weights intact; initialize only new FSM layers.
        self.blocks.apply(self._init_weights)
        self.norm.apply(self._init_weights)

        ####  Configurations of FIM
        self.num_FSM = num_FSM
        self.mask_num_textc = 66
        self.mask_num_vqa = 16
       
        
        self.FSM_Dict = nn.ModuleDict({
            'textc': nn.ModuleList([FSM(self.mask_num_textc, embed_dim) for _ in range(self.num_FSM)]),
            'vqa': nn.ModuleList([FSM(self.mask_num_vqa, embed_dim) for _ in range(self.num_FSM)])
        })
        
        self.RHO_Dict = nn.ModuleDict({
            'textc': RhoMapper(),
            'vqa': RhoMapper()})
        self.noise_func = nn.Sequential(nn.Linear(1,16),nn.ReLU(),nn.Linear(16,64),
                        nn.ReLU(), nn.Linear(64, embed_dim//2),nn.ReLU())   
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_num_layers(self):
        return len(self.blocks)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def forward(self, x, ta_perform, noise_std):
        word_embeddings = self.bert.embeddings.word_embeddings(x)
        batch_size = x.shape[0]
        # cls_tokens = self.cls_token[ta_perform].expand(batch_size, -1, -1).to(x.device) 
        
        # x = torch.cat((cls_tokens, x), dim=1)
        # x = x + self.pos_embed.type_as(x).to(x.device).clone().detach()
        task_embedd = self.task_embedd[ta_perform].expand(batch_size, -1, -1)
        x = self.bert(inputs_embeds=torch.cat((word_embeddings, task_embedd), dim=1),
                      return_dict=False)[0]

        # print(x.shape)
        for d in range(self.depth-self.num_FSM):
            x = self.blocks[d](x)
        m_group = []                
        device, batch_size = x.device, x.shape[0]
        mask_num = self.mask_num_textc if ta_perform.startswith('text') else self.mask_num_vqa
        prev_m = torch.ones(batch_size, mask_num, 1, dtype=x.dtype, device=device)    
        noise_feature = self.noise_func(noise_std)
        
        rho = self.RHO_Dict[ta_perform](noise_std)
        rho_list = [rho**(i+1) for i in range(self.num_FSM)]
        for d in range(self.depth-self.num_FSM,self.depth):
            index = d-self.depth+self.num_FSM
            x, curr_m = self.FSM_Dict[ta_perform][index](
                x, noise_feature, prev_m, num_skip=1, ratio=rho_list[index])
            if self.training:
                m_group.append(curr_m)
                cls_m = torch.ones(batch_size, 1, 1, dtype=x.dtype, device=x.device)     
                policy = torch.cat([cls_m, curr_m], dim=1)
                x = self.blocks[d](x,policy=policy)
            else:
                x = self.blocks[d](x)
            prev_m = curr_m
        
        x = self.norm(x)     
        return x, m_group, rho_list


class mask_gen(nn.Module):
    def __init__(self, embed_dim=384):
        super().__init__()
        self.in_conv = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU()
        )
        self.out_conv = nn.Sequential(
            nn.Linear(embed_dim + embed_dim // 2, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, 2),
            nn.LogSoftmax(dim=-1)
        )

    def forward(self, x, policy, noise_feature):
        x = self.in_conv(x)
        B, N, C = x.size()
        local_x = x[:,:, :C//2]
        # Every token can be dropped by FSM; avoid 0/0 in that case.
        count = policy.sum(dim=1, keepdim=True).clamp_min(1.0)
        global_x = (x[:, :, C//2:] * policy).sum(dim=1, keepdim=True) / count
 
        x = torch.cat([local_x, global_x.expand(B, N, C//2), noise_feature.expand(B,N,C//2)], dim=-1)
        return self.out_conv(x)
    

class FSM(nn.Module):
    def __init__(self, mask_num=64, embed_dim=384):
        super().__init__()
        self.mask_generator = mask_gen(embed_dim)
        self.mask_num = mask_num
        self.topk_straight_through = False
        
    def forward(self, input_feature, 
                noise_feature, 
                prev_m, 
                num_skip=1,
                ratio=1.):
        batch_size = input_feature.shape[0]
        prob = self.mask_generator(input_feature[:,num_skip:,:], prev_m, noise_feature).reshape(batch_size, -1, 2)  # Z^g Z^l Z^c
        if self.training:
            curr_m = F.gumbel_softmax(prob, hard=True)[:, :, 0:1] * prev_m
            return input_feature, curr_m
        else:
          
            prob_kept = prob[:,:,0]    # Obtain the first one
            # prob_kept = torch.randn(prob_kept.shape).cuda()
            num_kept = min(prob_kept.shape[1], max(1, round(self.mask_num * ratio.detach().item())))
            keep_index = torch.argsort(prob_kept, dim=1, descending=True)[:, :num_kept]    
            skip_index = torch.zeros(batch_size, num_skip, dtype=keep_index.dtype, device=keep_index.device)
            full_m = torch.cat([skip_index, keep_index + num_skip], dim=1)
            input_feature = batch_index_select(input_feature, full_m)
            if self.topk_straight_through:
                # Unit forward gates preserve the hard packet. Their backward
                # path trains the scores of the selected tokens.
                scores = prob_kept.gather(1, keep_index).exp()
                gates = 1 + (scores - scores.detach()).unsqueeze(-1)
                input_feature = torch.cat((input_feature[:, :num_skip],
                                           input_feature[:, num_skip:] * gates), dim=1)
            curr_m = batch_index_select(prev_m, keep_index)
          
            return input_feature, curr_m





def array_to_binaryarray(input_array, num_bits):
    binary_matrix = (np.right_shift(input_array[:, None], np.arange(num_bits)[::-1]) & 1).astype(np.int32)
    return binary_matrix

def binaryarray_to_array(binary_array, num_bits):
    powers_of_2 = 2 ** np.arange(num_bits)[::-1]
    return np.sum(binary_array * powers_of_2, axis=1)



# Settings
channel = 'awgn'  # channel type

@lru_cache(maxsize=None)
def qam_tables(quan_bits):
    if quan_bits != 1 and (quan_bits < 2 or quan_bits % 2):
        raise ValueError('Use one bit for BPSK or a positive even number for square QAM')
    return qam_mod(2 ** quan_bits)

def commun_sim(data_dec, snr=18, quan_bits=8):
    """Send one VQ index in exactly one square-QAM symbol."""
    data_bin = array_to_binaryarray(data_dec.cpu().numpy().flatten(), quan_bits)
    mapping_table, demapping_table = qam_tables(quan_bits)
    tx_symbols = qam_mapper(data_bin.reshape(-1), mapping_table)
    rx_symbols = channel_Awgn(tx_symbols, snr=snr)
    rx_bits = qam_demapper(rx_symbols, demapping_table).reshape(data_bin.shape)
    return binaryarray_to_array(rx_bits, quan_bits)


def commun_sim_soft(data_dec, snr=18, quan_bits=4):
    """Return hard QAM indices and soft index posteriors for the same symbols."""
    mapping_table, _ = qam_tables(quan_bits)
    tx_indices = data_dec.detach().cpu().numpy().reshape(-1)
    points = np.asarray([mapping_table[index] for index in range(2 ** quan_bits)])
    tx_symbols = points[tx_indices]
    noise_variance = np.mean(np.abs(tx_symbols) ** 2) * 10 ** (-float(snr) / 10)
    rx_symbols = channel_Awgn(tx_symbols, snr=snr)
    distances = np.abs(rx_symbols[:, None] - points[None, :]) ** 2
    hard_indices = distances.argmin(axis=1)
    log_weights = -distances / max(noise_variance, np.finfo(float).tiny)
    log_weights -= log_weights.max(axis=1, keepdims=True)
    weights = np.exp(log_weights)
    weights /= weights.sum(axis=1, keepdims=True)
    return hard_indices, weights.astype(np.float32)


@lru_cache(maxsize=32)
def qam_soft_transition(quan_bits, snr):
    """Expected soft-demodulator posterior for each transmitted QAM index."""
    if 2 ** quan_bits > 64:
        raise ValueError('Differentiable QAM-index training supports up to 64 points')
    mapping, _ = qam_tables(quan_bits)
    points = np.asarray([mapping[index] for index in range(2 ** quan_bits)])
    noise_variance = np.mean(np.abs(points) ** 2) * 10 ** (-float(snr) / 10)
    nodes, weights = np.polynomial.hermite.hermgauss(7)
    # Hermite quadrature integrates the two independent real AWGN components.
    samples = points[:, None, None] + np.sqrt(noise_variance) * (
        nodes[None, :, None] + 1j * nodes[None, None, :])
    distances = np.abs(samples[..., None] - points[None, None, None, :]) ** 2
    logits = -distances / noise_variance
    logits -= logits.max(axis=-1, keepdims=True)
    posterior = np.exp(logits)
    posterior /= posterior.sum(axis=-1, keepdims=True)
    transition = np.einsum('a,b,iabj->ij', weights, weights, posterior) / np.pi
    return transition.astype(np.float32)


@lru_cache(maxsize=32)
def qam_hard_transition(quan_bits, snr, signal_power=None):
    """Hard AWGN decision probabilities, integrating QAM decision rectangles.

    signal_power matches the actual transmitted batch power used by commun_sim.
    This matrix is held constant when estimating the source-index gradient.
    """
    if 2 ** quan_bits > 64:
        raise ValueError('Differentiable QAM-index training supports up to 64 points')
    mapping, _ = qam_tables(quan_bits)
    points = np.asarray([mapping[index] for index in range(2 ** quan_bits)])
    power = float(np.mean(np.abs(points) ** 2) if signal_power is None else signal_power)
    std = math.sqrt(max(power * 10 ** (-float(snr) / 10), np.finfo(float).tiny) / 2)

    def axis_probability(values):
        levels = np.unique(values)
        boundaries = np.concatenate(([-np.inf], (levels[:-1] + levels[1:]) / 2, [np.inf]))
        slots = np.searchsorted(levels, values)
        probabilities = np.empty((len(values), len(values)), dtype=np.float64)
        for src, mean in enumerate(values):
            cdf = np.asarray([0.5 * (1 + math.erf((edge - mean) / (std * math.sqrt(2))))
                              for edge in boundaries])
            probabilities[src] = np.diff(cdf)[slots]
        return probabilities

    transition = axis_probability(points.real) * axis_probability(points.imag)
    return transition.astype(np.float32)


class VectorQuantizer(nn.Module):
    """Product VQ with data initialized codebooks and optional channel noise."""
    def __init__(self,
                 num_embeddings: int,
                 embedding_dim: int,
                 quan_bits: int = 4,
                 beta: float = 0.25,
                 groups: int = 1,
                 qam_neighbor_weight: float = 0.0):
        super().__init__()
        if embedding_dim % groups != 0:
            raise ValueError(f'VQ dimension {embedding_dim} must be divisible by groups={groups}')
        if num_embeddings != 2 ** quan_bits:
            raise ValueError('VQ codebook size must match the number of index bits')
        if qam_neighbor_weight < 0:
            raise ValueError('QAM neighbor weight must be nonnegative')
        self.K = num_embeddings
        self.D = embedding_dim
        self.groups = groups
        self.group_dim = embedding_dim // groups
        self.beta = beta
        self.quan_bits = quan_bits
        self.qam_neighbor_weight = qam_neighbor_weight
        self.preserve_codebook_order = False
        self.neighbor_scale_invariant = False
        self.receiver_task_gradient = False
        self.soft_demod = False
        self.tx_soft_gradient = False
        self.tx_hard_gradient = False
        self.channel_aware = False
        self.last_channel_aware_loss = None
        self.tx_policy_gradient = False
        self.last_policy_log_prob = None
        self.tx_soft_temperature = 0.1
        self.embedding = nn.Parameter(torch.empty(groups, self.K, self.group_dim))
        nn.init.uniform_(self.embedding, -1 / self.K, 1 / self.K)
        self.register_buffer('initialized', torch.tensor(False))
        if qam_neighbor_weight:
            coordinates = np.empty((self.K, 2), dtype=np.float32)
            pairs = set()
            mapping, demapping = qam_tables(quan_bits)
            for index, point in mapping.items():
                coordinates[index] = (point.real, point.imag)
                for delta in (2, -2, 2j, -2j):
                    neighbor = demapping.get(point + delta)
                    if neighbor is not None:
                        pairs.add((min(index, neighbor), max(index, neighbor)))
            pairs = sorted(pairs)
            self.register_buffer('qam_coordinates', torch.from_numpy(coordinates), persistent=False)
            self.register_buffer('qam_neighbor_src', torch.tensor([a for a, _ in pairs]),
                                 persistent=False)
            self.register_buffer('qam_neighbor_dst', torch.tensor([b for _, b in pairs]),
                                 persistent=False)

    @torch.no_grad()
    def arrange_codebook_for_qam(self, centers):
        """Permute existing codewords so adjacent QAM points have close features.

        A permutation preserves every clean codeword and its nearest-neighbor
        partition. Only its transmitted QAM index changes.
        """
        coordinates = self.qam_coordinates.to(device=centers.device, dtype=centers.dtype)
        coordinate_std = coordinates.std(0, unbiased=False)
        grid = coordinates[:, coordinate_std > 1e-6]
        grid = (grid - grid.mean(0)) / grid.std(0, unbiased=False)
        dimensions = grid.shape[1]
        _, _, directions = torch.pca_lowrank(centers, q=dimensions, center=True, niter=3)
        projected = (centers - centers.mean(0)) @ directions[:, :dimensions]
        projected = projected / projected.std(0, unbiased=False).clamp_min(1e-6)
        cost = torch.cdist(projected, grid).square().cpu().numpy()
        rows, code_indices = linear_sum_assignment(cost)
        ordered = torch.empty_like(centers)
        ordered[torch.as_tensor(code_indices, device=centers.device)] = \
            centers[torch.as_tensor(rows, device=centers.device)]
        # PCA gives a useful first assignment, but it only aligns a projection.
        # Refine the complete feature-space neighbor distance on small QAM grids.
        if self.K <= 64 and self.qam_neighbor_src.numel():
            distances = torch.cdist(centers.float(), centers.float()).square().cpu().numpy()
            edges = np.stack((self.qam_neighbor_src.cpu().numpy(),
                              self.qam_neighbor_dst.cpu().numpy()), axis=1)
            order = np.empty(self.K, dtype=np.int64)
            order[code_indices] = rows

            def neighbor_cost(candidate):
                return distances[candidate[edges[:, 0]], candidate[edges[:, 1]]].mean()

            best = order.copy()
            best_cost = neighbor_cost(best)
            unchanged = np.arange(self.K)
            unchanged_cost = neighbor_cost(unchanged)
            if unchanged_cost < best_cost:
                best, best_cost = unchanged, unchanged_cost
            rng = np.random.default_rng(0)
            scale = max(float(distances.mean()), 1e-8) / max(len(edges), 1)
            for restart in range(8):
                current = best.copy() if restart < 4 else rng.permutation(self.K)
                current_cost = neighbor_cost(current)
                for step in range(3000):
                    first, second = rng.choice(self.K, size=2, replace=False)
                    proposed = current.copy()
                    proposed[first], proposed[second] = proposed[second], proposed[first]
                    proposed_cost = neighbor_cost(proposed)
                    temperature = scale * (0.05 + 0.95 * (1 - step / 3000))
                    if (proposed_cost < current_cost or
                            rng.random() < np.exp((current_cost - proposed_cost) / temperature)):
                        current, current_cost = proposed, proposed_cost
                    if current_cost < best_cost:
                        best, best_cost = current.copy(), current_cost
            ordered = centers[torch.as_tensor(best, device=centers.device)]
        return ordered

    @torch.no_grad()
    def initialize_codebook(self, flat_latents):
        # Use actual encoder features. Stage-one checkpoints contain only unused,
        # randomly initialized VQ weights, so copying those weights is harmful.
        if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
            for group in range(self.groups):
                points = flat_latents[:, group].detach().float()
                if points.shape[0] < self.K:
                    chosen = torch.randint(points.shape[0], (self.K,), device=points.device)
                    centers = points[chosen].clone()
                    # Several codes share a first-batch vector; separate them until
                    # later batches provide enough distinct encoder features.
                    scale = points.std(dim=0, unbiased=False).clamp_min(1e-3)
                    centers += 0.01 * scale * torch.randn_like(centers)
                else:
                    centers = points[torch.randperm(points.shape[0], device=points.device)[:self.K]].clone()
                for _ in range(8):
                    assignment = torch.cdist(points, centers).argmin(dim=1)
                    counts = torch.bincount(assignment, minlength=self.K)
                    sums = torch.zeros_like(centers)
                    sums.index_add_(0, assignment, points)
                    used = counts > 0
                    centers[used] = sums[used] / counts[used, None]
                if self.qam_neighbor_weight and not self.preserve_codebook_order:
                    centers = self.arrange_codebook_for_qam(centers)
                self.embedding.data[group].copy_(centers.to(self.embedding.dtype))
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(self.embedding.data, src=0)
        self.initialized.fill_(True)
        if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
            print(f'Initialized VQ codebook: {self.groups} groups, {self.K} entries/group, '
                  f'{flat_latents.shape[0]} feature vectors')

    def forward(self, latents, snr=None, token_mask=None, return_clean=False):
        latents_shape = latents.shape
        all_latents = latents.reshape(-1, self.groups, self.group_dim)
        active = None
        if token_mask is not None:
            if token_mask.shape != latents.shape[:2]:
                raise ValueError('VQ token mask must match batch and token dimensions')
            active = token_mask.reshape(-1).bool()
            if not active.any():
                raise ValueError('VQ token mask must keep at least one token')
        flat_latents = all_latents if active is None else all_latents[active]
        if self.training and not bool(self.initialized):
            self.initialize_codebook(flat_latents)
        elif not bool(self.initialized):
            raise RuntimeError('VQ codebook has not been initialized; train it before evaluation')

        self.last_channel_aware_loss = None
        self.last_policy_log_prob = None
        policy = None
        if self.training and self.tx_policy_gradient:
            source = flat_latents.float()
            centers = self.embedding.detach().float()
            scores = (2 * torch.einsum('ngd,gkd->ngk', source, centers)
                      - centers.square().sum(-1).unsqueeze(0))
            temperature = (self.tx_soft_temperature * centers.var(
                dim=1, unbiased=False).sum(-1)).clamp_min(1e-6)
            policy = torch.distributions.Categorical(logits=scores / temperature[None, :, None])
            sampled = policy.sample()
            # A batch is one joint action: the physical channel sets its noise
            # power from the entire transmitted batch, coupling its images.
            self.last_policy_log_prob = policy.log_prob(sampled).sum()

        with torch.no_grad():
            points = flat_latents.float()
            centers = self.embedding.float()
            distances = (points.square().sum(-1, keepdim=True)
                         + centers.square().sum(-1).unsqueeze(0)
                         - 2 * torch.einsum('ngd,gkd->ngk', points, centers))
            tx_indices = distances.argmin(dim=-1) if policy is None else sampled
            rx_indices = tx_indices
            soft_weights = None
            if snr is not None:
                if self.soft_demod:
                    received, posterior = commun_sim_soft(
                        tx_indices, snr=float(snr), quan_bits=self.quan_bits)
                    soft_weights = torch.as_tensor(
                        posterior, dtype=self.embedding.dtype, device=latents.device
                    ).reshape(-1, self.groups, self.K)
                else:
                    received = commun_sim(tx_indices, snr=float(snr), quan_bits=self.quan_bits)
                rx_indices = torch.as_tensor(received, dtype=torch.long,
                                             device=latents.device).reshape_as(tx_indices)
            self.last_tx_indices = tx_indices.detach()
            self.last_indices = rx_indices.detach()

        group_index = torch.arange(self.groups, device=latents.device)
        tx_latents = self.embedding[group_index, tx_indices].reshape_as(flat_latents)
        if return_clean:
            # Exact transmitted codewords in forward; task gradients reach both
            # selected codewords and source features through a clean STE path.
            clean_latents = tx_latents + (flat_latents - flat_latents.detach())
        if soft_weights is None:
            rx_latents = self.embedding[group_index, rx_indices].reshape_as(flat_latents)
        else:
            rx_latents = torch.einsum('ngk,gkd->ngd', soft_weights, self.embedding)
            rx_latents = rx_latents.reshape_as(flat_latents)
        # Train the sender's codebook against the chosen source vector. A bit error
        # changes the receiver lookup, but must not pull that wrong code toward the source.
        commitment_loss = F.mse_loss(tx_latents.detach(), flat_latents)
        embedding_loss = F.mse_loss(tx_latents, flat_latents.detach())
        if self.training and self.channel_aware and snr is not None:
            from channel_aware_vq import expected_codebook_loss
            mapping, _ = qam_tables(self.quan_bits)
            constellation = np.asarray([mapping[i] for i in range(self.K)])
            power = float(np.mean(np.abs(constellation[tx_indices.detach().cpu().numpy()])**2))
            transition = torch.as_tensor(qam_hard_transition(self.quan_bits, float(snr), power),
                                         device=flat_latents.device)
            embedding_loss = expected_codebook_loss(flat_latents, self.embedding, tx_indices, transition)
            self.last_channel_aware_loss = embedding_loss.detach()
        vq_loss = commitment_loss * self.beta + embedding_loss
        if self.training and self.qam_neighbor_weight:
            codewords = self.embedding.float()
            variance_source = codewords if self.neighbor_scale_invariant else codewords.detach()
            variance = variance_source.var(dim=1, unbiased=False).mean().clamp_min(1e-6)
            neighbor_loss = (codewords[:, self.qam_neighbor_src]
                             - codewords[:, self.qam_neighbor_dst]).square().mean() / (2 * variance)
            vq_loss = vq_loss + self.qam_neighbor_weight * neighbor_loss
            self.last_neighbor_loss = neighbor_loss.detach()
        if self.training and self.tx_policy_gradient:
            # No noisy-task STE into the source. Only the sampled score function
            # supplies its noisy classification gradient.
            quantized_latents = rx_latents
        elif self.training and (self.tx_soft_gradient or self.tx_hard_gradient) and flat_latents.requires_grad:
            # Hard indices and the real noisy channel remain in the forward pass.
            # Backpropagate through a soft source-index choice and an expected
            # receiver vector, using soft or hard QAM transition probabilities.
            # This is a biased surrogate, not the exact expected task loss.
            source = flat_latents.float().reshape(-1, self.groups, self.group_dim)
            frozen_centers = self.embedding.detach().float()
            source_scores = (2 * torch.einsum('ngd,gkd->ngk', source, frozen_centers)
                             - frozen_centers.square().sum(-1).unsqueeze(0))
            spread = frozen_centers.var(dim=1, unbiased=False).sum(-1)
            temperature = (self.tx_soft_temperature * spread).clamp_min(1e-6)
            source_probabilities = F.softmax(source_scores / temperature[None, :, None], dim=-1)
            self.last_tx_soft_entropy = (-(source_probabilities *
                                           source_probabilities.clamp_min(1e-12).log())
                                         .sum(dim=-1).mean().detach())
            if snr is not None:
                if self.tx_hard_gradient:
                    mapping, _ = qam_tables(self.quan_bits)
                    constellation = np.asarray([mapping[i] for i in range(self.K)])
                    signal_power = float(np.mean(np.abs(
                        constellation[tx_indices.detach().cpu().numpy()]) ** 2))
                    channel_transition = qam_hard_transition(
                        self.quan_bits, float(snr), signal_power)
                else:
                    channel_transition = qam_soft_transition(self.quan_bits, float(snr))
                transition = torch.as_tensor(
                    channel_transition,
                    dtype=source_probabilities.dtype, device=source_probabilities.device)
                source_probabilities = source_probabilities @ transition
            surrogate = torch.einsum('ngk,gkd->ngd', source_probabilities, frozen_centers)
            surrogate = surrogate.reshape_as(flat_latents).to(flat_latents.dtype)
            quantized_latents = rx_latents + (surrogate - surrogate.detach())
        elif self.training and (self.receiver_task_gradient or not flat_latents.requires_grad):
            # With a frozen encoder, the usual straight-through path sends the
            # task gradient into a tensor that cannot be updated. The optional
            # joint path also trains the final encoder block and received code.
            quantized_latents = rx_latents + (flat_latents - flat_latents.detach())
        else:
            quantized_latents = flat_latents + (rx_latents - flat_latents).detach()
        if active is not None:
            all_quantized = all_latents.clone()
            all_quantized[active] = quantized_latents
            quantized_latents = all_quantized
            if return_clean:
                all_clean = all_latents.clone()
                all_clean[active] = clean_latents
                clean_latents = all_clean
        if return_clean:
            return (quantized_latents.reshape(latents_shape).contiguous(), vq_loss,
                    clean_latents.reshape(latents_shape).contiguous())
        return quantized_latents.reshape(latents_shape).contiguous(), vq_loss
    




class Channels():
    def AWGN(self, Tx_sig, n_std):
        device = Tx_sig.device
        noise = torch.normal(0, n_std/math.sqrt(2), size=Tx_sig.shape).to(device)
        Rx_sig = Tx_sig + noise
        return Rx_sig

    def Rayleigh(self, Tx_sig, n_std):
        device = Tx_sig.device
        shape = Tx_sig.shape
        H_real = torch.normal(0, math.sqrt(1/2), size=[1]).to(device)
        H_imag = torch.normal(0, math.sqrt(1/2), size=[1]).to(device)
        H = torch.Tensor([[H_real, -H_imag], [H_imag, H_real]]).to(device)
        Tx_sig = torch.matmul(Tx_sig.view(shape[0], -1, 2), H)
        Rx_sig = self.AWGN(Tx_sig, n_std)
        # Channel estimation
        Rx_sig = torch.matmul(Rx_sig, torch.inverse(H)).view(shape)
        return Rx_sig

    def Rician(self, Tx_sig, n_std, K=1):
        device = Tx_sig.device
        shape = Tx_sig.shape
        mean = math.sqrt(K / (K + 1))
        std = math.sqrt(1 / (K + 1))
        H_real = torch.normal(mean, std, size=[1]).to(device)
        H_imag = torch.normal(mean, std, size=[1]).to(device)
        H = torch.Tensor([[H_real, -H_imag], [H_imag, H_real]]).to(device)
        Tx_sig = torch.matmul(Tx_sig.view(shape[0], -1, 2), H)
        Rx_sig = self.AWGN(Tx_sig, n_std)
        # Channel estimation
        Rx_sig = torch.matmul(Rx_sig, torch.inverse(H)).view(shape)

        return Rx_sig

