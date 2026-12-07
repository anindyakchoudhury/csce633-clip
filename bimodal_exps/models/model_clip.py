"""
CLIP model = image encoder (ResNet-50, timm, ImageNet-pretrained)
           + text encoder (DistilBERT, HuggingFace, pretrained)
           + two linear projection heads into a shared 256-d space
           + a contrastive criterion (the "loss function" we compare).

[CSCE633 PATCH] Changes vs. the official file:
  * fixed NameError: 'rho_init' was undefined for ita_type='isogclr_new_v2'
  * the per-sample state of SogCLR/iSogCLR is sized to the dataset (N) instead
    of a hard-coded 2.9M entries
  * features are cast to fp32 before entering the loss (exp(x / tau) with
    tau ~ 0.01 is numerically fragile in fp16 under AMP)
  * new loss options: 'siglip' (pairwise logistic loss) and the squared-hinge
    surrogate for SogCLR (enable_surrogate)
  * ARCHITECTURE IS UNCHANGED, so checkpoints stay loadable by the official
    evaluation code used by the graders.
"""
from functools import partial

import timm
from transformers import AutoModel, RobertaModel

from models.losses import CLIP_Loss, CyCLIP_Loss, SogCLR_Loss, VICReg_Loss, SigLIP_Loss
from models.losses import iSogCLR_New_v2_Loss, iSogCLR_New_v1_Loss, onlineCLR_Loss, iSogCLR_New_Loss

import torch
from torch import nn
import torch.nn.functional as F


class CLIP(nn.Module):
    def __init__(self,
                 image_encoder=None,
                 text_encoder=None,
                 embed_dim=256,
                 init_model=True,
                 world_size=8,
                 ita_type='clip',
                 sogclr_gamma=0.9,
                 rho_I=0.1,
                 rho_T=0.1,
                 eta_init=0.001,
                 tau_init=0.01,
                 eta_sched=None,
                 eta_exp_gamma=0.8,
                 beta_u=0.9,
                 temp=0.01,
                 learnable_temp=False,
                 personalized_tau=False,
                 bsz=128,
                 vicreg_sim_coeff=25.0,
                 vicreg_std_coeff=25.0,
                 use_temp_net=True,
                 alpha=1.0,
                 distributed=True,
                 N=2900000,                 # [CSCE633] number of training samples
                 enable_surrogate=False,    # [CSCE633] squared-hinge surrogate for SogCLR
                 surrogate_c=1.0,           # [CSCE633] hinge margin c
                 siglip_t_init=10.0,        # [CSCE633] SigLIP initial inverse temperature
                 siglip_b_init=None,        # [CSCE633] SigLIP initial bias (None = -log(B-1))
                 isogclr_tau_lr=1e-5,       # [CSCE633] step size of the iSogCLR temperature update
                 sogclr_eps_mode='official',  # [CSCE633 DIAG] 'official' or 'fixed' epsilon in SogCLR
                 ):
        super().__init__()

        self.temp = temp
        self.learnable_temp = learnable_temp
        self.personalized_tau = personalized_tau
        self.distributed = distributed

        # ---- (optional) learnable global temperature, as in the original CLIP paper ----
        if self.learnable_temp:
            if not personalized_tau:
                self.temp = nn.Parameter(torch.ones([]) * self.temp)
            else:
                self.image_temp = nn.Parameter(torch.ones(N) * self.temp)
                self.text_temp = nn.Parameter(torch.ones(N) * self.temp)

        # ---- encoders (FIXED by the project rules) ----
        self.visual_encoder = timm.create_model(image_encoder, pretrained=init_model)
        self.visual_encoder.reset_classifier(0)   # drop the ImageNet classifier, keep 2048-d features

        if text_encoder == 'roberta-large':
            self.text_encoder = RobertaModel.from_pretrained(text_encoder)
            self.text_proj = nn.Linear(1024, embed_dim)
        else:
            self.text_encoder = AutoModel.from_pretrained(text_encoder)
            self.text_proj = nn.Linear(768, embed_dim)

        if not init_model:
            self.text_encoder.init_weights()

        # ---- projection heads (randomly initialised -> can use a larger LR, see optim_factory) ----
        self.vision_proj = nn.Linear(self.visual_encoder.num_features, embed_dim)

        # ---- criterion = the loss function we are comparing ----
        self.ita_type = ita_type

        if self.ita_type == 'clip':
            if not personalized_tau:
                self.criterion = CLIP_Loss(world_size=world_size, personalized_tau=personalized_tau, temperature=self.temp)
            else:
                self.criterion = CLIP_Loss(world_size=world_size, personalized_tau=personalized_tau, image_tau=self.image_temp, text_tau=self.text_temp)

        elif self.ita_type == 'cyclip':
            self.criterion = CyCLIP_Loss(world_size=world_size, temperature=self.temp)

        elif self.ita_type == 'vicreg':
            self.criterion = VICReg_Loss(world_size=world_size, dim_size=embed_dim, sim_coeff=vicreg_sim_coeff, std_coeff=vicreg_std_coeff)

        elif self.ita_type == 'sogclr':
            self.criterion = SogCLR_Loss(N=N, world_size=world_size, gamma=sogclr_gamma, temperature=self.temp, bsz=bsz,
                                         enable_surrogate=enable_surrogate, surrogate_c=surrogate_c,
                                         eps_mode=sogclr_eps_mode)

        elif self.ita_type == 'isogclr_new_v2':
            # [CSCE633 PATCH] original passed undefined 'rho_init' -> NameError
            self.criterion = iSogCLR_New_v2_Loss(N=N, world_size=world_size, gamma=sogclr_gamma, rho_init=rho_I, tau_init=tau_init, bsz=bsz,
                                                 eta_init=eta_init, beta_u=beta_u)
        elif self.ita_type == 'isogclr_new_v1':
            self.criterion = iSogCLR_New_v1_Loss(N=N, world_size=world_size, gamma=sogclr_gamma, rho_init=rho_I, bsz=bsz)

        elif self.ita_type == 'onlineclr':
            self.criterion = onlineCLR_Loss(world_size=world_size, temperature=self.temp, gamma=sogclr_gamma)

        elif self.ita_type == 'isogclr_new':
            self.criterion = iSogCLR_New_Loss(N=N, world_size=world_size, gamma=sogclr_gamma, rho_I=rho_I, rho_T=rho_T, tau_init=tau_init, bsz=bsz,
                                              use_temp_net=use_temp_net, feature_dim=embed_dim, tau_lr=isogclr_tau_lr)

        elif self.ita_type == 'siglip':
            self.criterion = SigLIP_Loss(world_size=world_size, t_init=siglip_t_init, b_init=siglip_b_init, bsz=bsz)
        else:
            raise NotImplementedError

    # -------------------------------------------------------------------------
    # Embedding helpers (identical math to the official evaluation code)
    # -------------------------------------------------------------------------
    def encode_image(self, image):
        return F.normalize(self.vision_proj(self.visual_encoder(image)), dim=-1)

    def encode_text(self, text):
        out = self.text_encoder(text.input_ids, attention_mask=text.attention_mask, output_hidden_states=False)
        return F.normalize(self.text_proj(out.last_hidden_state[:, 0, :]), dim=-1)

    def forward(self, image, text, idx, text_idx, epoch, max_epoch):
        if self.learnable_temp:
            with torch.no_grad():
                if not self.personalized_tau:
                    self.temp.clamp_(0.001, 0.5)
                else:
                    self.image_temp.clamp_(0.001, 0.5)
                    self.text_temp.clamp_(0.001, 0.5)

        # ---- forward both encoders -> l2-normalised features h_i(w), e_i(w) ----
        image_embeds = self.vision_proj(self.visual_encoder(image))
        text_output = self.text_encoder(text.input_ids, attention_mask=text.attention_mask, output_hidden_states=False)
        text_embeds = self.text_proj(text_output.last_hidden_state[:, 0, :])

        # [CSCE633 PATCH] the loss is always computed in fp32 (AMP-safe)
        image_feat = F.normalize(image_embeds.float(), dim=-1)
        text_feat = F.normalize(text_embeds.float(), dim=-1)

        info_dict = {}

        # ids of the samples in this batch: needed by SogCLR/iSogCLR to index their per-sample memory (u / s, tau)
        if self.distributed and self.ita_type not in ['clip', 'cyclip', 'vicreg', 'onlineclr', 'siglip']:
            image_ids = concat_all_gather(idx)
            text_ids = concat_all_gather(text_idx)
        else:
            image_ids, text_ids = idx, text_idx

        if self.ita_type in ['clip', 'cyclip']:
            if self.personalized_tau:
                loss_ita = self.criterion(image_feat, text_feat, image_ids, text_ids)
                info_dict['avg_image_tau'] = float(self.criterion.image_tau[image_ids].mean())
                info_dict['avg_text_tau'] = float(self.criterion.text_tau[text_ids].mean())
            else:
                loss_ita = self.criterion(image_feat, text_feat)
                avg_tau = float(self.temp) if not self.learnable_temp else float(self.temp.detach())
                info_dict['avg_image_tau'] = avg_tau
                info_dict['avg_text_tau'] = avg_tau

        elif self.ita_type == 'vicreg':
            loss_ita = self.criterion(image_embeds.float(), text_embeds.float())
            info_dict['avg_image_tau'] = 0.0
            info_dict['avg_text_tau'] = 0.0

        elif self.ita_type == 'sogclr':
            loss_ita, avg_image_tau, avg_text_tau = self.criterion(image_feat, text_feat, image_ids, text_ids, epoch)
            info_dict['avg_image_tau'] = avg_image_tau
            info_dict['avg_text_tau'] = avg_text_tau

        elif self.ita_type in ['sogclr_dro', 'isogclr_new']:
            loss_ita, avg_image_tau, avg_text_tau, cur_eta, grad_tau_image, grad_tau_text, b_I, b_T = \
                self.criterion(image_feat, text_feat, image_ids, text_ids, epoch, max_epoch)
            info_dict = {'avg_image_tau': avg_image_tau, 'avg_text_tau': avg_text_tau, 'cur_eta': cur_eta,
                         'grad_tau_image': grad_tau_image, 'grad_tau_text': grad_tau_text}

        elif self.ita_type == 'isogclr_new_v2':
            out = self.criterion(image_feat, text_feat, image_ids, text_ids, epoch, max_epoch)
            loss_ita = out[0]
            info_dict = {'avg_image_tau': out[1], 'avg_text_tau': out[2]}

        elif self.ita_type == 'isogclr_new_v1':
            loss_ita, avg_image_tau, avg_text_tau = self.criterion(image_feat, text_feat, image_ids, text_ids, epoch)
            info_dict = {'avg_image_tau': avg_image_tau, 'avg_text_tau': avg_text_tau}

        elif self.ita_type == 'onlineclr':
            loss_ita = self.criterion(image_feat, text_feat)
            info_dict = {'avg_image_tau': 0.0, 'avg_text_tau': 0.0}

        elif self.ita_type == 'siglip':
            loss_ita = self.criterion(image_feat, text_feat)
            t = self.criterion.avg_tau()
            info_dict = {'avg_image_tau': t, 'avg_text_tau': t}

        else:
            raise NotImplementedError

        # [CSCE633 DIAG] diagnostic statistics computed inside the loss (only when criterion.diag is True)
        if getattr(self.criterion, 'diag', False):
            info_dict.update(getattr(self.criterion, 'diag_last', {}))
        return loss_ita, info_dict


@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor)
                      for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)
    output = torch.cat(tensors_gather, dim=0)
    return output
