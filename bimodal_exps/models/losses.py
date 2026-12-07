"""
    implementation of other two-way contrastive losses
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

# ---------------------------------------------------------------------------
# [CSCE633 PATCH] Device helper.
# The original code called .to(_DEVICE) everywhere, which makes the losses impossible
# to unit-test on a laptop/CPU. On Olympus this still resolves to 'cuda'.
# ---------------------------------------------------------------------------
_DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# https://github.com/Spijkervet/SimCLR/blob/master/simclr/modules/gather.py
class GatherLayer(torch.autograd.Function):
    """Gather tensors from all process, supporting backward propagation."""

    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        output = [torch.zeros_like(input) for _ in range(dist.get_world_size())]
        dist.all_gather(output, input)
        return tuple(output)

    @staticmethod
    def backward(ctx, *grads):
        (input,) = ctx.saved_tensors
        grad_out = torch.zeros_like(input)
        grad_out[:] = grads[dist.get_rank()]
        return grad_out


# ===========================================================================
# LOSS 1: CLIP mini-batch contrastive loss (InfoNCE / softmax cross-entropy).
#   Class link: this is exactly the multi-class logistic (softmax) loss from the
#   "probabilistic discriminative model" lecture / HW3, where the "classes" of an
#   image are the 128 captions in the mini-batch and the correct class is its own
#   caption. Normalizer is estimated ONLY from the mini-batch -> biased gradient
#   for small batches (Jensen: E[1/g_hat] != 1/E[g_hat]).
# ===========================================================================
class CLIP_Loss(nn.Module):

    def __init__(self, world_size=8, temperature=0.01, personalized_tau=False, image_tau=None, text_tau=None):
        super(CLIP_Loss, self).__init__()
        self.world_size = world_size
        self.temperature = temperature
        self.personalized_tau = personalized_tau # if true, then temperatures are learnable
        self.image_tau = image_tau
        self.text_tau = text_tau

    def forward(self, image_features, text_features, image_idx=None, text_idx=None):
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        if self.personalized_tau:
            image_temp = self.image_tau[image_idx]
            text_temp = self.text_tau[text_idx]
            sim = torch.einsum('i d, j d -> i j', text_features, image_features)
            labels = torch.arange(image_features.shape[0], device=image_features.device)
            total_loss = (F.cross_entropy(sim / text_temp, labels) + F.cross_entropy(sim.t() / image_temp, labels)) / 2

        else:
            sim = torch.einsum('i d, j d -> i j', text_features, image_features) / self.temperature
            labels = torch.arange(image_features.shape[0], device=image_features.device)
            total_loss = (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels)) / 2

        return total_loss



# ===========================================================================
# LOSS 2: SogCLR = Global Contrastive Loss (GCL) optimized with moving averages.
#   For every training sample i we keep s_I[i], s_T[i]: an exponential moving
#   average (EMA) of the mini-batch estimate g of the GLOBAL normalizer
#   (average of exp((sim_ij - sim_ii)/tau) over ALL negatives in the dataset).
#       s_i <- (1-gamma) * s_i + gamma * g_hat_i            (eq. 2 of project PDF)
#   The gradient weight 1/s_i replaces the noisy 1/g_hat_i  (eq. 3) -> removes the
#   small-batch bias. b_I/b_T are running maxima used for the log-sum-exp
#   overflow trick (exp(x - b) never overflows).
#   [CSCE633 PATCH] gamma is now changed every epoch by clip.py when a gamma
#   schedule is requested (stochastic-approximation step size that decays).
#   enable_surrogate=True replaces (sim_ij - sim_ii) with the squared hinge
#   max(0, c + sim_ij - sim_ii)^2 (SVM lecture) -> our "sogclr_sqh" variant.
# ===========================================================================
class SogCLR_Loss(nn.Module):
    def __init__(self, N=2900000, gamma=0.1, temperature=0.07, world_size=8, bsz=128, enable_surrogate=False, surrogate_c=1.0,
                lamda_rho=1.0, lamda_init=1.0, eps_mode='official'):
        
        #Inputs:
        #   N is number of samples in training set
        
        super(SogCLR_Loss, self).__init__()
        self.world_size = world_size
        self.s_I = torch.zeros(N).to(_DEVICE)
        self.s_T = torch.zeros(N).to(_DEVICE)
        self.b_I = torch.zeros(N).to(_DEVICE)
        self.b_T = torch.zeros(N).to(_DEVICE)
        self.gamma = gamma
        self.temperature = temperature
        self.eps = 1e-8
        self.bsz = bsz
        self.mask_neg = (1.0 - torch.eye(bsz)).to(_DEVICE)
        self.enable_surrogate = enable_surrogate
        self.c = surrogate_c # margin parameter for the square hinge loss
        # [CSCE633 DIAG] eps_mode='official': weights = exp(x-b)/(s + eps)  -> eps acts like eps*e^{b} in the
        #   original scale, so a large historical max b_i can shrink the gradient of sample i.
        # eps_mode='fixed': weights = exp(x-b)/(s + eps*e^{-b}) -> eps is applied in the ORIGINAL scale,
        #   so b_i cancels exactly, as intended by the log-sum-exp trick.
        assert eps_mode in ('official', 'fixed')
        self.eps_mode = eps_mode
        self.diag = False          # set True by clip.py to log suppression statistics
        self.diag_last = {}

    def _sqh(self, x):
        return torch.max(torch.zeros_like(x), x + self.c) ** 2

    def forward(self, image_features, text_features, image_ids, text_ids, epoch):
        
        #Inputs:
        #    image_features, text_features is l2-normalized tensor
        #    image_features, text_features: [batch_size, emb_dim]
        
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        # compute the logits (similarity between each image-text pair)
        sim = torch.einsum('i d, j d -> i j', image_features, text_features)
        diag_sim = torch.diagonal(sim)

        batch_size = sim.shape[0]

        # E_I(x_i)*E_T(t) - E_I(x_i)*E_T(t_i)
        image_diffs = sim - diag_sim[:, None]
        # E_I(x)*E_T(t_i) - E_I(x_i)*E_T(t_i)
        text_diffs = sim - diag_sim[None, :]

        if self.enable_surrogate:
            image_diffs = self._sqh(image_diffs)
            text_diffs = self._sqh(text_diffs)

        image_diffs_d_temps = (image_diffs / self.temperature).clone().detach_()
        text_diffs_d_temps = (text_diffs / self.temperature).clone().detach_()
        
        # update b
        old_b_I = self.b_I[image_ids]
        new_b_I = torch.max(image_diffs_d_temps, old_b_I[:, None].tile(1, batch_size))
        self.b_I[image_ids] = torch.max(new_b_I, dim=1)[0]

        old_b_T = self.b_T[text_ids]
        new_b_T = torch.max(text_diffs_d_temps, old_b_T[None, :].tile(batch_size, 1))
        self.b_T[text_ids] = torch.max(new_b_T, dim=0)[0]
        
        exp_image_diffs = torch.exp(image_diffs_d_temps - self.b_I[image_ids][:, None]) * self.mask_neg[:batch_size, :batch_size] # -b to avoid exp operation overflow
        exp_text_diffs = torch.exp(text_diffs_d_temps - self.b_T[text_ids][None, :]) * self.mask_neg[:batch_size, :batch_size]

        g_I = torch.sum(exp_image_diffs, dim=1, keepdim=True) / (batch_size-1)
        g_T = torch.sum(exp_text_diffs, dim=0, keepdim=True) / (batch_size-1)

        # print("g_I:", g_I.mean())
        # print("g_T:", g_T.mean())

        if epoch == 0:
            s_I = g_I
            s_T = g_T
        else:
            s_I = (1.0-self.gamma) * self.s_I[image_ids] * torch.exp(old_b_I - self.b_I[image_ids]) + self.gamma * g_I.squeeze()
            s_T = (1.0-self.gamma) * self.s_T[text_ids] * torch.exp(old_b_T - self.b_T[text_ids]) + self.gamma * g_T.squeeze()
            s_I = s_I.reshape(g_I.shape)
            s_T = s_T.reshape(g_T.shape)

        self.s_I[image_ids] = s_I.squeeze()
        self.s_T[text_ids] = s_T.squeeze()
        
        if self.eps_mode == 'fixed':
            den_I = s_I + self.eps * torch.exp(-self.b_I[image_ids])[:, None]
            den_T = s_T + self.eps * torch.exp(-self.b_T[text_ids])[None, :]
        else:
            den_I = s_I + self.eps
            den_T = s_T + self.eps
        weights_image = exp_image_diffs / den_I
        weights_text = exp_text_diffs / den_T

        if self.diag:
            # [CSCE633 DIAG] how much the official "+eps" shrinks each sample's weights: factor = s/(s+eps)
            with torch.no_grad():
                fac = torch.cat([(s_I / (s_I + self.eps)).flatten(), (s_T / (s_T + self.eps)).flatten()]).float()
                fac_used = torch.cat([(s_I / den_I).flatten(), (s_T / den_T).flatten()]).float()
                neg_inf = torch.finfo(image_diffs_d_temps.dtype).min
                eye = torch.eye(batch_size, device=sim.device, dtype=torch.bool)
                xmax_I = image_diffs_d_temps.masked_fill(eye, neg_inf).max(dim=1)[0]
                xmax_T = text_diffs_d_temps.masked_fill(eye, neg_inf).max(dim=0)[0]
                gap = torch.cat([self.b_I[image_ids] - xmax_I, self.b_T[text_ids] - xmax_T]).float()
                wsum = torch.cat([weights_image.sum(1) / (batch_size - 1), weights_text.sum(0) / (batch_size - 1)]).float()
                self.diag_last = {
                    'diag_fac_mean': fac.mean().item(),              # factor of the OFFICIAL "+eps"
                    'diag_fac_used_mean': fac_used.mean().item(),    # factor actually applied in this run
                    'diag_frac_fac_lt_0.5': (fac < 0.5).float().mean().item(),
                    'diag_frac_fac_lt_0.01': (fac < 0.01).float().mean().item(),
                    'diag_gap_median': gap.median().item(),
                    'diag_gap_p90': gap.quantile(0.9).item(),
                    'diag_b_median': torch.cat([self.b_I[image_ids], self.b_T[text_ids]]).float().median().item(),
                    'diag_wsum_mean': wsum.mean().item(),
                }

        if torch.any(torch.isnan(weights_image)):
            assert 0, "weights_image has nan."
        if torch.any(torch.isnan(weights_text)):
            assert 0, "weights_text has nan."

        image_loss = torch.sum(weights_image * image_diffs, dim=1, keepdim=True) / (batch_size-1)
        text_loss = torch.sum(weights_text * text_diffs, dim=0, keepdim=True) / (batch_size-1)

        total_loss = image_loss.mean() + text_loss.mean()

        # [CSCE633 PATCH] report the (fixed) temperature instead of 0.0 for logging
        return total_loss, float(self.temperature), float(self.temperature)



# ===========================================================================
# LOSS 3: iSogCLR = Robust GCL with INDIVIDUAL temperatures tau_I[i], tau_T[i].
#   Derived from KL-regularized distributionally robust optimization (DRO):
#       max_p  sum_j p_j * loss_j - tau * KL(p, uniform)   (HW3 KL problem!)
#   whose closed form is tau * log(mean exp(loss_j / tau)). Each sample learns its
#   own tau by a (momentum) gradient step on  tau*(log g + rho) ; rho controls how
#   "robust" (how close to uniform) the worst-case distribution is.
#   Used with use_temp_net=False (the temperature-network branch is a stub in the
#   official code).
# ===========================================================================
class iSogCLR_New_Loss(nn.Module):
    def __init__(self, N=2900000, gamma=0.8, tau_init=0.01, world_size=8, bsz=128, rho_I=8.0, rho_T=8.0,
                       use_temp_net=True, feature_dim=256, tau_lr=1e-5):  # [CSCE633] tau_lr exposed (was hard-coded 1e-5)
        
        #Inputs:
        #   N is number of samples in training set
        
        super(iSogCLR_New_Loss, self).__init__()
        self.world_size = world_size
        self.s_I = torch.zeros(N).to(_DEVICE)
        self.s_T = torch.zeros(N).to(_DEVICE)
        self.b_I = torch.zeros(N).to(_DEVICE)
        self.b_T = torch.zeros(N).to(_DEVICE)
        self.gamma = gamma
        self.eps = 1e-14
        self.bsz = bsz
        self.mask_neg = (1.0 - torch.eye(bsz)).to(_DEVICE)

        self.tau_min, self.tau_max = 0.005, 0.05

        self.rho_I = rho_I
        self.rho_T = rho_T

        self.use_temp_net = use_temp_net

        # [CSCE633] step size of the per-sample temperature update (official value 1e-5).
        # Gradient of  tau*(log g + rho)  w.r.t. tau equals  rho - KL(p || uniform)  where p is the
        # softmax over the negatives. Since KL <= log(B-1) = 4.84 for B=128, rho=8 makes the gradient
        # always positive -> every tau drifts to tau_min. Use rho < log(B-1) for a real trade-off.
        self.eta_init = tau_lr

        if self.use_temp_net:
            self.image_temp_gen = TempGenerator(feature_dim=feature_dim, M=256, tau_min=self.tau_min, tau_max=self.tau_max).to(_DEVICE)
            self.text_temp_gen = TempGenerator(feature_dim=feature_dim, M=256, tau_min=self.tau_min, tau_max=self.tau_max).to(_DEVICE)
        else:
            self.beta_u = 0.5
            self.grad_clip = 5.0
            self.tau_I = torch.ones(N).to(_DEVICE) * tau_init
            self.tau_T = torch.ones(N).to(_DEVICE) * tau_init
            self.u_I = torch.zeros(N).to(_DEVICE)
            self.u_T = torch.zeros(N).to(_DEVICE)


    def forward(self, image_features, text_features, image_ids, text_ids, epoch, max_epoch):
        
        #Inputs:
        #    image_features, text_features is l2-normalized tensor
        #    image_features, text_features: [batch_size, emb_dim]
        
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        # compute the logits (similarity between each image-text pair)
        sim = torch.einsum('i d, j d -> i j', image_features, text_features)
        diag_sim = torch.diagonal(sim)

        batch_size = sim.shape[0]

        # generate temperatures
        if self.use_temp_net:
            tau_image = self.image_temp_gen(image_features.detach())
            tau_text = self.text_temp_gen(text_features.detach())
        else:
            tau_image = self.tau_I[image_ids]
            tau_text = self.tau_T[text_ids]

        # E_I(x_i)*E_T(t) - E_I(x_i)*E_T(t_i)
        image_diffs = sim - diag_sim[:, None]
        # E_I(x)*E_T(t_i) - E_I(x_i)*E_T(t_i)
        text_diffs = sim - diag_sim[None, :]

        image_diffs_d_temps = (image_diffs / tau_image[:, None]).detach()
        text_diffs_d_temps = (text_diffs / tau_text[None, :]).detach()

        # update b
        old_b_I = self.b_I[image_ids]
        new_b_I = torch.max(image_diffs_d_temps, old_b_I[:, None].tile(1, batch_size))
        self.b_I[image_ids] = torch.max(new_b_I, dim=1)[0]

        old_b_T = self.b_T[text_ids]
        new_b_T = torch.max(text_diffs_d_temps, old_b_T[None, :].tile(batch_size, 1))
        self.b_T[text_ids] = torch.max(new_b_T, dim=0)[0]

        exp_image_diffs = torch.exp(image_diffs_d_temps - self.b_I[image_ids][:, None]) * self.mask_neg[:batch_size, :batch_size] # -b to avoid exp operation overflow
        exp_text_diffs = torch.exp(text_diffs_d_temps - self.b_T[text_ids][None, :]) * self.mask_neg[:batch_size, :batch_size]

        g_I = torch.sum(exp_image_diffs, dim=1, keepdim=True)
        g_T = torch.sum(exp_text_diffs, dim=0, keepdim=True)

        if epoch == 0:
            s_I = g_I
            s_T = g_T
        else:
            s_I = (1.0-self.gamma) * self.s_I[image_ids] * torch.exp(old_b_I - self.b_I[image_ids]) + self.gamma * g_I.squeeze()
            s_T = (1.0-self.gamma) * self.s_T[text_ids] * torch.exp(old_b_T - self.b_T[text_ids]) + self.gamma * g_T.squeeze()
            s_I = s_I.reshape(g_I.shape)
            s_T = s_T.reshape(g_T.shape)

        self.s_I[image_ids] = s_I.squeeze()
        self.s_T[text_ids] = s_T.squeeze()

        if getattr(self, 'diag', False):
            with torch.no_grad():
                raw = torch.cat([s_I.flatten(), s_T.flatten()]).float()
                self.diag_last = {'diag_frac_clamped': (raw < self.eps).float().mean().item()}
        s_I = s_I.clamp(min=self.eps)
        s_T = s_T.clamp(min=self.eps)

        weights_image = exp_image_diffs / s_I
        weights_text = exp_text_diffs / s_T

        image_loss = torch.sum(weights_image * image_diffs, dim=1, keepdim=True)
        text_loss = torch.sum(weights_text * text_diffs, dim=0, keepdim=True)

        total_loss = image_loss.mean() + text_loss.mean()
 
        temp_weight_image = torch.log(s_I / (batch_size-1)) + self.b_I[image_ids][:, None] + self.rho_I - torch.sum(weights_image * image_diffs_d_temps, dim=1, keepdim=True)
        temp_weight_text = torch.log(s_T / (batch_size-1)) + self.b_T[text_ids][None, :] + self.rho_T - torch.sum(weights_text * text_diffs_d_temps, dim=0, keepdim=True)
        if getattr(self, 'diag', False):
            # [CSCE633 DIAG] temp_weight = estimated (rho - KL). Positive -> tau shrinks, negative -> tau grows.
            with torch.no_grad():
                tw = torch.cat([temp_weight_image.flatten(), temp_weight_text.flatten()]).float()
                self.diag_last.update({'diag_tw_mean': tw.mean().item(),
                                       'diag_frac_tw_pos': (tw > 0).float().mean().item(),
                                       'diag_kl_est_median': (self.rho_I - tw).median().item()})

        if self.use_temp_net:
            temp_image_loss = torch.mean(temp_weight_image * tau_image[:, None])
            temp_text_loss = torch.mean(temp_weight_text * tau_text[None, :])

            total_loss += temp_image_loss + temp_text_loss

        else:
            self.u_I[image_ids] = (1.0-self.beta_u) * self.u_I[image_ids] + self.beta_u * temp_weight_image.squeeze().clamp_(min=-self.grad_clip, max=self.grad_clip)
            self.u_T[text_ids] = (1.0-self.beta_u) * self.u_T[text_ids] + self.beta_u * temp_weight_text.squeeze().clamp_(min=-self.grad_clip, max=self.grad_clip)

            self.tau_I[image_ids] = (tau_image - self.eta_init * self.u_I[image_ids]).clamp_(min=self.tau_min, max=self.tau_max)
            self.tau_T[text_ids] = (tau_text - self.eta_init * self.u_T[text_ids]).clamp_(min=self.tau_min, max=self.tau_max)

        return total_loss, tau_image.mean().item(), tau_text.mean().item(), self.eta_init,  \
                temp_weight_image.mean().item(), temp_weight_text.mean().item(), temp_weight_image.max().item(), temp_weight_image.min().item()



"""
    https://github.com/goel-shashank/CyCLIP/blob/52d77af2a5f1a4bff01b4c371d6b98e2d0340137/src/train.py
"""
class CyCLIP_Loss(nn.Module):
    def __init__(self, world_size, temperature, cylambda_1=0.25 , cylambda_2=0.25):
        super(CyCLIP_Loss, self).__init__()

        self.world_size = world_size
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss().to(_DEVICE)
        self.cylambda_1 = cylambda_1
        self.cylambda_2 = cylambda_2


    def forward(self, image_features, text_features):
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        batch_size = len(image_features)

        logits_text_per_image = (image_features @ text_features.t()) / self.temperature
        logits_image_per_text = logits_text_per_image.t()

        target = torch.arange(batch_size).long().to(_DEVICE)

        # contrastive loss, the same as CLIP
        contrastive_loss = (self.criterion(logits_text_per_image, target) + self.criterion(logits_image_per_text, target)) / 2.0 

        # inmodal_cyclic_loss
        logits_image_per_image = (image_features @ image_features.t()) / self.temperature
        logits_text_per_text = (text_features @ text_features.t()) / self.temperature
        inmodal_cyclic_loss = (logits_image_per_image - logits_text_per_text).square().mean() * (self.temperature ** 2) * batch_size

        # crossmodal_cyclic_loss
        crossmodal_cyclic_loss = (logits_text_per_image - logits_image_per_text).square().mean() * (self.temperature ** 2) * batch_size

        loss = contrastive_loss + self.cylambda_1 * inmodal_cyclic_loss + self.cylambda_2 * crossmodal_cyclic_loss

        return loss


"""
    VICReg
    https://github.com/facebookresearch/vicreg/blob/main/main_vicreg.py
"""
def off_diagonal(x):
    # return a flattened view of the off-diagonal elements of a square matrix
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
    

class VICReg_Loss(nn.Module):
    def __init__(self, world_size, dim_size, sim_coeff=25.0, std_coeff=25.0, cov_coeff=1.0):
        super(VICReg_Loss, self).__init__()

        self.world_size = world_size
        self.dim_size = dim_size
        self.sim_coeff = sim_coeff
        self.std_coeff = std_coeff
        self.cov_coeff = cov_coeff


    def forward(self, image_features, text_features):
        x, y = image_features, text_features  # [CSCE633 PATCH] single-GPU path was undefined
        if self.world_size > 1:
            x = torch.cat(GatherLayer.apply(image_features), dim=0)
            y = torch.cat(GatherLayer.apply(text_features), dim=0)

        batch_size = len(x)

        repr_loss = F.mse_loss(x, y) # invariance term

        x = x - x.mean(dim=0)
        y = y - y.mean(dim=0)

        std_x = torch.sqrt(x.var(dim=0) + 0.0001)
        std_y = torch.sqrt(y.var(dim=0) + 0.0001)
        std_loss = torch.mean(F.relu(1 - std_x)) / 2 + torch.mean(F.relu(1 - std_y)) / 2  # variance term

        cov_x = (x.T @ x) / (batch_size - 1)
        cov_y = (y.T @ y) / (batch_size - 1)
        cov_loss = off_diagonal(cov_x).pow_(2).sum().div(
            self.dim_size
        ) + off_diagonal(cov_y).pow_(2).sum().div(self.dim_size)  # covariance term

        loss = (
            self.sim_coeff * repr_loss
            + self.std_coeff * std_loss
            + self.cov_coeff * cov_loss
        )

        return loss


class TempGenerator(torch.nn.Module):
    def __init__(self, feature_dim, M=256, tau_min=0.005, tau_max=1.0, dropout_rate=0.5):
        super(TempGenerator, self).__init__()
        # [CSCE633] the official repo ships this as an empty stub (forward returns None) ->
        # fail immediately instead of crashing later with a confusing error.
        raise NotImplementedError("TempGenerator is a stub in the official code: do not use "
                                  "--isogclr_temp_net or ita_type isogclr_new_v1")

    def forward(self, x):
        pass


# try to use temperature generator in place of individualized temperatures
class iSogCLR_New_v1_Loss(nn.Module):
    def __init__(self, N=2900000, gamma=0.8, tau_min=0.005, tau_max=1.0, rho_init=6.0, 
                 bsz=128, world_size=8, eps=1e-6, M=64, feature_dim=256):
        
        #Inputs:
        #   N is the number of samples in training set
        #   M is the number prototypes in the temperature generator
        
        super(iSogCLR_New_v1_Loss, self).__init__()
        self.world_size = world_size
        self.gamma = gamma

        self.s_I = torch.zeros(N).to(_DEVICE)
        self.s_T = torch.zeros(N).to(_DEVICE)
        self.b_I = torch.zeros(N).to(_DEVICE)
        self.b_T = torch.zeros(N).to(_DEVICE)
        self.rho_I = rho_init
        self.rho_T = rho_init
        self.eps = eps
        self.batch_size = bsz
        self.grad_clip = 5.0
        
        self.image_temp_gen = TempGenerator(feature_dim=feature_dim, M=M, tau_min=tau_min, tau_max=tau_max).to(_DEVICE)
        self.text_temp_gen = TempGenerator(feature_dim=feature_dim, M=M, tau_min=tau_min, tau_max=tau_max).to(_DEVICE)

        self.neg_num = bsz - 1
        self.mask_neg = (1.0 - torch.eye(bsz)).to(_DEVICE)


    def forward(self, image_features, text_features, image_ids, text_ids, epoch):
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        # generate temperatures first
        tau_image = self.image_temp_gen(image_features.detach())
        tau_text = self.text_temp_gen(text_features.detach())

        # compute the logits (similarity between each image-text pair)
        sim = torch.einsum('i d, j d -> i j', image_features, text_features)
        diag_sim = torch.diagonal(sim)

        batch_size = sim.shape[0]

        ####
        # consider the loss function first
        ####
        # the loss for positve pairs
        pos_term_loss = -2 * diag_sim

        # the loss for negative pairs
        image_temp_term = (sim / tau_image[:, None]).detach()
        text_temp_term = (sim / tau_text[None, :]).detach()

        # employ b to avoid exp operation overflow
        old_b_I = self.b_I[image_ids]
        new_b_I = torch.max(image_temp_term, old_b_I[:, None].tile(1, batch_size))
        self.b_I[image_ids] = torch.max(new_b_I, dim=1)[0]

        old_b_T = self.b_T[text_ids]
        new_b_T = torch.max(text_temp_term, old_b_T[None, :].tile(batch_size, 1))
        self.b_T[text_ids] = torch.max(new_b_T, dim=0)[0]

        exp_image_temp_term = torch.exp(image_temp_term - self.b_I[image_ids][:, None]) * self.mask_neg[:batch_size, :batch_size]
        exp_text_temp_term = torch.exp(text_temp_term - self.b_T[text_ids][None, :]) * self.mask_neg[:batch_size, :batch_size]

        g_I = torch.sum(exp_image_temp_term, dim=1, keepdim=True) / self.neg_num
        g_T = torch.sum(exp_text_temp_term, dim=0, keepdim=True) / self.neg_num

        # print("g_I:", g_I.mean())
        # print("g_T:", g_T.mean())

        if epoch == 0:
            s_I = g_I
            s_T = g_T
        else:
            s_I = (1.0-self.gamma) * self.s_I[image_ids] * torch.exp(old_b_I - self.b_I[image_ids]) + self.gamma * g_I.squeeze()
            s_T = (1.0-self.gamma) * self.s_T[text_ids] * torch.exp(old_b_T - self.b_T[text_ids]) + self.gamma * g_T.squeeze()
            s_I = s_I.reshape(g_I.shape)
            s_T = s_T.reshape(g_T.shape)

        self.s_I[image_ids] = s_I.squeeze()
        self.s_T[text_ids] = s_T.squeeze()

        weights_image = exp_image_temp_term / s_I
        weights_text = exp_text_temp_term / s_T

        image_loss = torch.sum(weights_image * sim, dim=1, keepdim=True) / self.neg_num
        text_loss = torch.sum(weights_text * sim, dim=0, keepdim=True) / self.neg_num

        # total loss
        total_loss = image_loss.mean() + text_loss.mean() + pos_term_loss.mean()

        ####
        # compute the loss for temperature generators
        ####
        temp_weight_image = torch.log(s_I) + self.b_I[image_ids][:, None] + self.rho_I - torch.sum(weights_image * image_temp_term, dim=1, keepdim=True) / self.neg_num
        temp_weight_text = torch.log(s_T) + self.b_T[text_ids][None, :] + self.rho_T - torch.sum(weights_text * text_temp_term, dim=0, keepdim=True) / self.neg_num

        temp_image_loss = torch.mean(temp_weight_image * tau_image[:, None])
        temp_text_loss = torch.mean(temp_weight_text * tau_text[None, :])

        total_loss += temp_image_loss + temp_text_loss

        return total_loss, tau_image.mean().item(), tau_text.mean().item()



# try to apply DRO on positive pairs
class iSogCLR_New_v2_Loss(nn.Module):
    def __init__(self, N=2900000, gamma=0.8, tau_init=0.07, tau_min=0.005, tau_max=1.0, 
                 rho_init=6.0, bsz=128, eta_init=0.01, beta_u=0.9, world_size=8, eps=1e-8, lamda_init=1.0):
        
        #Inputs:
        #   N is number of samples in training set
        
        super(iSogCLR_New_v2_Loss, self).__init__()
        self.world_size = world_size
        self.gamma = gamma
        self.tau_min = tau_min
        self.tau_max = tau_max
        self.tau_init = tau_init

        self.s_I = torch.zeros(N).to(_DEVICE)
        self.s_T = torch.zeros(N).to(_DEVICE)
        self.tau_I = torch.ones(N).to(_DEVICE) * self.tau_init
        self.tau_T = torch.ones(N).to(_DEVICE) * self.tau_init
        self.u_I = torch.zeros(N).to(_DEVICE)
        self.u_T = torch.zeros(N).to(_DEVICE)
        self.b_pos = torch.zeros([]).to(_DEVICE)
        self.b_I = torch.zeros(N).to(_DEVICE)
        self.b_T = torch.zeros(N).to(_DEVICE)
        self.lamda = torch.ones([]).to(_DEVICE) * lamda_init # first assume lamda is positive, which is initialized to 1.0
        self.rho_I = rho_init
        self.rho_T = rho_init
        self.eps = eps
        self.eta_init = eta_init
        self.beta_u = beta_u
        self.batch_size = bsz
        self.grad_clip = 5.0
        self.mask_neg = (1.0 - torch.eye(bsz)).to(_DEVICE)


    def forward(self, image_features, text_features, image_ids, text_ids, epoch, max_epoch):
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        # compute the logits (similarity between each image-text pair)
        sim = torch.einsum('i d, j d -> i j', image_features, text_features)
        diag_sim = torch.diagonal(sim)

        batch_size = sim.shape[0]

        # learnable temperature for each image and text
        tau_image = self.tau_I[image_ids]
        tau_text = self.tau_T[text_ids]

        ####
        # consider the loss function first
        ####
        # the loss for positve pairs
        pos_temp_term = (-2*diag_sim / self.lamda).detach()

        # update b, which is used to prevent overflow
        old_b_pos = self.b_pos
        self.b_pos = torch.maximum(old_b_pos, torch.max(pos_temp_term))

        exp_pos_temp_term = torch.exp(pos_temp_term - self.b_pos)

        if epoch == 0:
            r = torch.mean(exp_pos_temp_term)
        else:
            r = (1.0-self.gamma) * self.r * torch.exp(old_b_pos - self.b_pos) + self.gamma * torch.mean(exp_pos_temp_term)

        diag_weights = exp_pos_temp_term / r
        self.r = r

        pos_term_loss = -2 * diag_weights * diag_sim

        # the loss for negative pairs
        image_temp_term = (sim / tau_image[:, None]).detach()
        text_temp_term = (sim / tau_text[None, :]).detach()

        # employ b to avoid exp operation overflow
        old_b_I = self.b_I[image_ids]
        new_b_I = torch.max(image_temp_term, old_b_I[:, None].tile(1, batch_size))
        self.b_I[image_ids] = torch.max(new_b_I, dim=1)[0]

        old_b_T = self.b_T[text_ids]
        new_b_T = torch.max(text_temp_term, old_b_T[None, :].tile(batch_size, 1))
        self.b_T[text_ids] = torch.max(new_b_T, dim=0)[0]

        exp_image_temp_term = torch.exp(image_temp_term - self.b_I[image_ids][:, None]) * self.mask_neg[:batch_size, :batch_size]
        exp_text_temp_term = torch.exp(text_temp_term - self.b_T[text_ids][None, :]) * self.mask_neg[:batch_size, :batch_size]

        g_I = torch.sum(exp_image_temp_term, dim=1, keepdim=True) / (batch_size-1)
        g_T = torch.sum(exp_text_temp_term, dim=0, keepdim=True) / (batch_size-1)

        if epoch == 0:
            s_I = g_I
            s_T = g_T
        else:
            s_I = (1.0-self.gamma) * self.s_I[image_ids] * torch.exp(old_b_I - self.b_I[image_ids]) + self.gamma * g_I.squeeze()
            s_T = (1.0-self.gamma) * self.s_T[text_ids] * torch.exp(old_b_T - self.b_T[text_ids]) + self.gamma * g_T.squeeze()
            s_I = s_I.reshape(g_I.shape)
            s_T = s_T.reshape(g_T.shape)

        self.s_I[image_ids] = s_I.squeeze()
        self.s_T[text_ids] = s_T.squeeze()

        weights_image = exp_image_temp_term / (s_I + self.eps)
        weights_text = exp_text_temp_term / (s_T + self.eps)

        image_loss = torch.sum(weights_image * sim, dim=1, keepdim=True) / (batch_size-1)
        text_loss = torch.sum(weights_text * sim, dim=0, keepdim=True) / (batch_size-1)

        # total loss
        total_loss = image_loss.mean() + text_loss.mean() + pos_term_loss.mean()

        ####
        # compute the gradients of tau_image and tau_text, and update the values of them
        ####
        grad_tau_image = torch.log(s_I) + self.b_I[image_ids][:, None] + self.rho_I - torch.sum(weights_image * image_temp_term, dim=1, keepdim=True) / (batch_size-1)
        grad_tau_text = torch.log(s_T) + self.b_T[text_ids][None, :] + self.rho_T - torch.sum(weights_text * text_temp_term, dim=0, keepdim=True) / (batch_size-1)

        self.u_I[image_ids] = (1.0-self.beta_u) * self.u_I[image_ids] + self.beta_u * grad_tau_image.squeeze()
        self.u_T[text_ids] = (1.0-self.beta_u) * self.u_T[text_ids] + self.beta_u * grad_tau_text.squeeze()

        self.tau_I[image_ids] = (tau_image - self.eta_init * self.u_I[image_ids]).clamp_(min=self.tau_min, max=self.tau_max)
        self.tau_T[text_ids] = (tau_text - self.eta_init * self.u_T[text_ids]).clamp_(min=self.tau_min, max=self.tau_max)

        avg_image_tau = self.tau_I[image_ids].mean().item()
        avg_text_tau = self.tau_T[text_ids].mean().item()

        ####
        # compute the gradient of lamda, and update the value of it
        ####
        """
        grad_lamda = torch.log(self.r) - torch.mean(exp_pos_temp_term * pos_temp_term / self.r)
        self.v = (1.0-self.beta_u) * self.v + self.beta_u * grad_lamda.clamp_(min=-self.grad_clip, max=self.grad_clip)
        self.lamda = (self.lamda - self.eta_init * self.v).clamp_(min=self.lamda_min, max=self.lamda_max)
        """

        #return total_loss, avg_image_tau, avg_text_tau, self.eta_init, grad_tau_image.mean().item(), grad_tau_text.mean().item(), old_b_I.mean().item(), old_b_T.mean().item(), self.v.item(), self.lamda.item()
        return total_loss, avg_image_tau, avg_text_tau, self.eta_init, grad_tau_image.mean().item(), grad_tau_text.mean().item(), old_b_I.mean().item(), old_b_T.mean().item(), 0.0, 0.0


"""
    from dixian
"""
class onlineCLR_Loss(nn.Module):
    def __init__(self, temperature=0.01, world_size=8, gamma=0.5):
        """
        Inputs:
           N is number of samples in training set
        """
        super(onlineCLR_Loss, self).__init__()
        self.world_size = world_size
        self.pT = temperature*10
        self.nT = temperature
        
        self.u_p = torch.zeros(1).to(_DEVICE) 
        self.u_n = torch.zeros(1).to(_DEVICE)
        self.c_p = torch.zeros(1).to(_DEVICE)
        self.c_n = torch.zeros(1).to(_DEVICE) 
             
        self.gamma = gamma

    def forward(self, image_features, text_features):
        hidden1, hidden2 = image_features, text_features  # [CSCE633 PATCH] single-GPU path was undefined
        if self.world_size > 1:
            hidden1 = torch.cat(GatherLayer.apply(image_features), dim=0)
            hidden2 = torch.cat(GatherLayer.apply(text_features), dim=0)

        batch_size = hidden1.shape[0]
        
        labels = torch.eye(batch_size).to(_DEVICE) # identity matrix

        logits_ab = torch.matmul(hidden1, hidden2.T)
        logits_ba = torch.matmul(hidden2, hidden1.T)

        #  online contrastive learning
        neg_mask = 1-labels

        neg_logits1 = logits_ab*neg_mask  
        pos_logits1 = logits_ab*labels   
        neg_logits2 = logits_ba*neg_mask
        pos_logits2 = logits_ba*labels   

        max_neg_logits = torch.maximum(torch.max(neg_logits1), torch.max(neg_logits2)).detach()
        max_pos_logits = torch.maximum(torch.max(-pos_logits1), torch.max(-pos_logits2)).detach()

        neg_logits1_exp = torch.exp((neg_logits1-max_neg_logits)/self.nT)*neg_mask  
        pos_logits1_exp = torch.exp((-pos_logits1-max_pos_logits)/self.pT)*labels   
        neg_logits2_exp = torch.exp((neg_logits2-max_neg_logits)/self.nT)*neg_mask
        pos_logits2_exp = torch.exp((-pos_logits2-max_pos_logits)/self.pT)*labels

        self.u_n = (1 - self.gamma) * self.u_n.to(_DEVICE) * torch.exp((self.c_n-max_neg_logits)/self.nT) + self.gamma * torch.sum(neg_logits1_exp+neg_logits2_exp).detach()
        self.u_p = (1 - self.gamma) * self.u_p.to(_DEVICE) * torch.exp((self.c_p-max_pos_logits)/self.pT) + self.gamma * torch.sum(pos_logits1_exp+pos_logits2_exp).detach()
        self.c_n = max_neg_logits.to(_DEVICE)
        self.c_p = max_pos_logits.to(_DEVICE)

        p_neg_weights1 = (neg_logits1_exp/self.u_n).detach()
        p_pos_weights1 = (pos_logits1_exp/self.u_p).detach()
        p_neg_weights2 = (neg_logits2_exp/self.u_n).detach()
        p_pos_weights2 = (pos_logits2_exp/self.u_p).detach()

        def softmax_cross_entropy_with_logits_v2(pos_logits, pos_weights, neg_logits, neg_weights): 
            expsum_neg_logits = torch.sum(neg_weights*neg_logits)  # loss on negative pairs
            expsum_pos_logits = torch.sum(pos_weights*pos_logits)  # loss on positive pairs
            normalized_logits = expsum_neg_logits - expsum_pos_logits
            return normalized_logits

        loss_a = softmax_cross_entropy_with_logits_v2(pos_logits1, p_pos_weights1, neg_logits1, p_neg_weights1)
        loss_b = softmax_cross_entropy_with_logits_v2(pos_logits2, p_pos_weights2, neg_logits2, p_neg_weights2)
        loss = (loss_a + loss_b).mean()

        return loss






# ===========================================================================
# LOSS 4 [CSCE633 ADDITION]: SigLIP pairwise sigmoid loss (Zhai et al., ICCV 2023).
#   Class link: this is plain BINARY logistic regression (lecture 5) applied to
#   every (image, text) pair in the batch: label +1 for the matching pair, -1 for
#   all others, logit = t * <h_i, e_j> + b.
#       loss = -(1/B) * sum_{i,j} log sigmoid( y_ij * (t*sim_ij + b) )
#   There is NO softmax normalizer over the batch, so the small-batch bias of the
#   CLIP loss does not appear in the same form -> a natural 4th loss to compare
#   with the "global normalizer" idea of SogCLR.
#   t = exp(t_prime) (learnable inverse temperature, init 10 as in the paper) and b
#   (learnable bias) initialised at the prior log-odds of a positive pair, -log(B-1)
#   (the paper's -10 corresponds to batches of ~32k; ours is 128).
# ===========================================================================
class SigLIP_Loss(nn.Module):
    def __init__(self, world_size=1, t_init=10.0, b_init=None, bsz=128):
        super(SigLIP_Loss, self).__init__()
        # [CSCE633] b=-10 in the paper ~ log-odds of a positive for batches of ~32k. For B=128 the
        # prior is -log(B-1) = -4.84; with b=-10 the 16k negatives get ~0.7% of the initial gradient
        # (checked numerically), and Adam moves a scalar only ~lr per step -> start at the prior.
        if b_init is None:
            b_init = -math.log(max(bsz - 1, 1))
        self.world_size = world_size
        # scalar learnable parameters -> they are put in the no-weight-decay group
        self.t_prime = nn.Parameter(torch.ones([]) * math.log(t_init))
        self.bias = nn.Parameter(torch.ones([]) * b_init)

    def forward(self, image_features, text_features):
        if self.world_size > 1:
            image_features = torch.cat(GatherLayer.apply(image_features), dim=0)
            text_features = torch.cat(GatherLayer.apply(text_features), dim=0)

        # compute in fp32 for stability even under AMP
        image_features = image_features.float()
        text_features = text_features.float()

        batch_size = image_features.shape[0]
        logits = image_features @ text_features.t() * self.t_prime.exp() + self.bias
        # labels: +1 on the diagonal (matching pairs), -1 elsewhere
        labels = 2.0 * torch.eye(batch_size, device=logits.device) - 1.0
        loss = -F.logsigmoid(labels * logits).sum() / batch_size
        return loss

    def avg_tau(self):
        # temperature = 1 / t, reported only for logging/plots
        return (1.0 / self.t_prime.exp()).item()
