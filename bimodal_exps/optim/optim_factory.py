""" Optimizer Factory w/ Custom Weight Decay
Hacked together by / Copyright 2020 Ross Wightman
"""
import torch
from torch import optim as optim

from .adafactor import Adafactor
from .adahessian import Adahessian
from .adamp import AdamP
from .lookahead import Lookahead
from .nadam import Nadam
from .novograd import NovoGrad
from .nvnovograd import NvNovoGrad
from .radam import RAdam
from .rmsprop_tf import RMSpropTF
from .sgdp import SGDP

try:
    from apex.optimizers import FusedNovoGrad, FusedAdam, FusedLAMB, FusedSGD
    has_apex = True
except ImportError:
    has_apex = False



def add_weight_decay(model, args, weight_decay=1e-5, skip_list=()):
    """
    Split the parameters into named groups.

    [CSCE633 PATCH]
      * scalars (len(shape)==0, e.g. the learnable CLIP temperature or the SigLIP
        t/b) used to fall into the *decay* group because the original test was
        len(shape)==1 -> weight decay silently pulled the temperature to 0.
        Now every scalar/vector/bias is excluded from weight decay.
      * the two projection heads (vision_proj, text_proj) are randomly
        initialised while the encoders are pretrained. A common fine-tuning
        practice is a larger step size for new layers: lr * head_lr_mult.
      * groups carry a 'name' so the training loop can find them reliably;
        empty groups are dropped.
    The LR scheduler keeps the per-group ratios (it scales each group's
    initial lr), so warmup + cosine decay apply to every group.
    """
    head_mult = float(getattr(args, 'head_lr_mult', 1.0))
    groups = {
        'no_decay':      {'params': [], 'weight_decay': 0.,               'lr': args.lr},
        'decay':         {'params': [], 'weight_decay': weight_decay,     'lr': args.lr},
        'temp_net':      {'params': [], 'weight_decay': args.wd_temp_net, 'lr': args.lr},
        'head_decay':    {'params': [], 'weight_decay': weight_decay,     'lr': args.lr * head_mult},
        'head_no_decay': {'params': [], 'weight_decay': 0.,               'lr': args.lr * head_mult},
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue  # frozen weights
        is_head = name.startswith('vision_proj') or name.startswith('text_proj')
        no_wd = len(param.shape) <= 1 or name.endswith(".bias") or name in skip_list
        if 'temp_gen' in name:
            groups['temp_net']['params'].append(param)
        elif is_head:
            groups['head_no_decay' if no_wd else 'head_decay']['params'].append(param)
        elif no_wd:
            groups['no_decay']['params'].append(param)
        else:
            groups['decay']['params'].append(param)
    out = []
    for gname, g in groups.items():
        if len(g['params']) > 0:
            g['name'] = gname
            out.append(g)
    return out


def create_optimizer(args, model, filter_bias_and_bn=True):
    opt_lower = args.opt.lower()
    weight_decay = args.weight_decay
    if filter_bias_and_bn:  # [CSCE633] always build named groups (even when weight_decay == 0)
        skip = {}
        if hasattr(model, 'no_weight_decay'):
            skip = model.no_weight_decay()
        parameters = add_weight_decay(model, args, weight_decay, skip)
        weight_decay = 0.
    else:
        parameters = model.parameters()

    if 'fused' in opt_lower:
        assert has_apex and torch.cuda.is_available(), 'APEX and CUDA required for fused optimizers'

    opt_args = dict(lr=args.lr, weight_decay=weight_decay)
    if hasattr(args, 'opt_eps') and args.opt_eps is not None:
        opt_args['eps'] = args.opt_eps
    if hasattr(args, 'opt_betas') and args.opt_betas is not None:
        opt_args['betas'] = args.opt_betas
    if hasattr(args, 'opt_args') and args.opt_args is not None:
        opt_args.update(args.opt_args)

    opt_split = opt_lower.split('_')
    opt_lower = opt_split[-1]
    if opt_lower == 'sgd' or opt_lower == 'nesterov':
        opt_args.pop('eps', None)
        optimizer = optim.SGD(parameters, momentum=args.momentum, nesterov=True, **opt_args)
    elif opt_lower == 'momentum':
        opt_args.pop('eps', None)
        optimizer = optim.SGD(parameters, momentum=args.momentum, nesterov=False, **opt_args)
    elif opt_lower == 'adam':
        optimizer = optim.Adam(parameters, **opt_args)
    elif opt_lower == 'adamw':
        optimizer = optim.AdamW(parameters, **opt_args)
    elif opt_lower == 'nadam':
        optimizer = Nadam(parameters, **opt_args)
    elif opt_lower == 'radam':
        optimizer = RAdam(parameters, **opt_args)
    elif opt_lower == 'adamp':        
        optimizer = AdamP(parameters, wd_ratio=0.01, nesterov=True, **opt_args)
    elif opt_lower == 'sgdp':        
        optimizer = SGDP(parameters, momentum=args.momentum, nesterov=True, **opt_args)
    elif opt_lower == 'adadelta':
        optimizer = optim.Adadelta(parameters, **opt_args)
    elif opt_lower == 'adafactor':
        if not args.lr:
            opt_args['lr'] = None
        optimizer = Adafactor(parameters, **opt_args)
    elif opt_lower == 'adahessian':
        optimizer = Adahessian(parameters, **opt_args)
    elif opt_lower == 'rmsprop':
        # [CSCE633] classic RMSProp (lecture 8): v <- a*v + (1-a)*g^2 ; w <- w - lr * g / (sqrt(v)+eps)
        # alpha=0.99 is the PyTorch/Hinton default; momentum only if explicitly requested.
        optimizer = optim.RMSprop(parameters, alpha=0.99, momentum=getattr(args, 'rmsprop_momentum', 0.0), **opt_args)
    elif opt_lower == 'rmsproptf':
        optimizer = RMSpropTF(parameters, alpha=0.9, momentum=args.momentum, **opt_args)
    elif opt_lower == 'novograd':
        optimizer = NovoGrad(parameters, **opt_args)
    elif opt_lower == 'nvnovograd':
        optimizer = NvNovoGrad(parameters, **opt_args)
    elif opt_lower == 'fusedsgd':
        opt_args.pop('eps', None)
        optimizer = FusedSGD(parameters, momentum=args.momentum, nesterov=True, **opt_args)
    elif opt_lower == 'fusedmomentum':
        opt_args.pop('eps', None)
        optimizer = FusedSGD(parameters, momentum=args.momentum, nesterov=False, **opt_args)
    elif opt_lower == 'fusedadam':
        optimizer = FusedAdam(parameters, adam_w_mode=False, **opt_args)
    elif opt_lower == 'fusedadamw':
        optimizer = FusedAdam(parameters, adam_w_mode=True, **opt_args)
    elif opt_lower == 'fusedlamb':
        optimizer = FusedLAMB(parameters, **opt_args)
    elif opt_lower == 'fusednovograd':
        opt_args.setdefault('betas', (0.95, 0.98))
        optimizer = FusedNovoGrad(parameters, **opt_args)
    else:
        assert False and "Invalid optimizer"
        raise ValueError

    if len(opt_split) > 1:
        if opt_split[0] == 'lookahead':
            optimizer = Lookahead(optimizer)

    return optimizer
