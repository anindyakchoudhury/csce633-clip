"""
Fast unit tests (CPU, < 1 min). Run:   PYTHONPATH=bimodal_exps python tests/test_units.py

 1. every loss used in the experiment grid: forward + backward, finite values
 2. gamma schedule shape
 3. our vectorised retrieval metric == the official itm_eval() for R@1/5/10
 4. parameter groups: scalars get no weight decay, heads get lr * head_lr_mult
"""
import math
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "bimodal_exps")
from models.losses import CLIP_Loss, SogCLR_Loss, iSogCLR_New_Loss, SigLIP_Loss  # noqa: E402


def feats(B=16, d=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    h = F.normalize(torch.randn(B, d, generator=g), dim=-1).requires_grad_(True)
    e = F.normalize(torch.randn(B, d, generator=g), dim=-1).requires_grad_(True)
    return h, e


def test_losses():
    B, N = 16, 64
    ids = torch.arange(B)
    cases = {
        "clip": lambda h, e, ep: CLIP_Loss(world_size=1, temperature=0.01)(h, e),
        "sogclr": None, "sogclr_sqh": None, "isogclr": None,
        "siglip": lambda h, e, ep: SigLIP_Loss(world_size=1)(h, e),
    }
    sog = SogCLR_Loss(N=N, world_size=1, gamma=0.8, temperature=0.01, bsz=B)
    sqh = SogCLR_Loss(N=N, world_size=1, gamma=0.8, temperature=0.01, bsz=B, enable_surrogate=True, surrogate_c=1.0)
    iso = iSogCLR_New_Loss(N=N, world_size=1, gamma=0.8, tau_init=0.01, bsz=B, use_temp_net=False)
    cases["sogclr"] = lambda h, e, ep: sog(h, e, ids, ids, ep)[0]
    cases["sogclr_sqh"] = lambda h, e, ep: sqh(h, e, ids, ids, ep)[0]
    cases["isogclr"] = lambda h, e, ep: iso(h, e, ids, ids, ep, 30)[0]
    for name, fn in cases.items():
        for ep in [0, 1, 2]:                       # epoch 0 initialises the moving averages
            h, e = feats(B, seed=ep)
            loss = fn(h, e, ep)
            loss.backward()
            assert torch.isfinite(loss), name
            assert torch.isfinite(h.grad).all() and h.grad.abs().sum() > 0, name
        print(f"  loss {name:<11} ok  (value {loss.item():.4f})")
    # moving average memory really updated
    assert sog.s_I[:B].abs().sum() > 0 and iso.tau_I[:B].ne(0.01).any()


def test_gamma_schedule():
    sys.argv = ["x"]
    import clip as C
    a = types.SimpleNamespace(gamma_schedule="cosine", sogclr_gamma=1.0, gamma_min=0.2, gamma_decay_epochs=15)
    g = [C.gamma_at_epoch(a, e) for e in range(30)]
    assert abs(g[0] - 1.0) < 1e-9 and abs(g[15] - 0.2) < 1e-9 and abs(g[29] - 0.2) < 1e-9
    assert all(g[i] >= g[i + 1] for i in range(29))
    a.gamma_schedule = "constant"; a.sogclr_gamma = 0.8
    assert C.gamma_at_epoch(a, 7) == 0.8
    print("  gamma schedule ok:", [round(x, 2) for x in g[:16:3]])


def official_itm_eval(scores_i2t, scores_t2i, txt2img, img2txt):
    """Verbatim copy of the official metric (bimodal_exps/clip.py, original repo)."""
    ranks = np.zeros(scores_i2t.shape[0])
    for index, score in enumerate(scores_i2t):
        inds = np.argsort(score)[::-1]
        rank = 1e20
        for i in img2txt[index]:
            tmp = np.where(inds == i)[0][0]
            if tmp < rank:
                rank = tmp
        ranks[index] = rank
    tr1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    tr5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    tr10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
    ranks = np.zeros(scores_t2i.shape[0])
    for index, score in enumerate(scores_t2i):
        inds = np.argsort(score)[::-1]
        ranks[index] = np.where(inds == txt2img[index])[0][0]
    ir1 = 100.0 * len(np.where(ranks < 1)[0]) / len(ranks)
    ir5 = 100.0 * len(np.where(ranks < 5)[0]) / len(ranks)
    ir10 = 100.0 * len(np.where(ranks < 10)[0]) / len(ranks)
    return dict(txt_r1=tr1, txt_r5=tr5, txt_r10=tr10, img_r1=ir1, img_r5=ir5, img_r10=ir10)


def test_retrieval_equivalence():
    sys.argv = ["x"]
    import clip as C
    torch.manual_seed(0)
    n_img, d = 60, 16
    img = F.normalize(torch.randn(n_img, d), dim=-1)
    # 5 noisy captions per image -> non-trivial recalls
    txt = F.normalize(img.repeat_interleave(5, 0) + 1.2 * torch.randn(n_img * 5, d), dim=-1)
    txt2img = {t: t // 5 for t in range(n_img * 5)}
    img2txt = {i: list(range(5 * i, 5 * i + 5)) for i in range(n_img)}

    class FakeDS:
        pass
    ds = FakeDS(); ds.text = [str(i) for i in range(n_img * 5)]; ds.txt2img = txt2img

    class FakeModel(torch.nn.Module):
        def encode_text(self, t):
            return txt[t["ids"]]
        def encode_image(self, x):
            return x
    batches = [(img[i:i + 16], None) for i in range(0, n_img, 16)]

    class L:                      # minimal stand-in for the COCO DataLoader
        dataset = ds
        def __iter__(self):
            return iter(batches)
    ours = C.retrieval_eval(FakeModel(), L(), lambda texts, **kw: _Tok(texts), "cpu")
    sims = (img @ txt.t()).numpy()
    off = official_itm_eval(sims, sims.T, txt2img, img2txt)
    for k in off:
        assert abs(off[k] - ours[k]) < 1e-6, (k, off[k], ours[k])
    print("  retrieval metric == official itm_eval:", {k: round(v, 2) for k, v in off.items()})


class _Tok(dict):
    def __init__(self, texts):
        super().__init__(ids=torch.tensor([int(s) for s in texts]))
    def to(self, dev):
        return self


def test_param_groups():
    from optim.optim_factory import add_weight_decay

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.visual_encoder = torch.nn.Linear(4, 4)
            self.vision_proj = torch.nn.Linear(4, 2)
            self.temp = torch.nn.Parameter(torch.ones([]))
    args = types.SimpleNamespace(lr=1e-3, wd_temp_net=1e-3, head_lr_mult=10.0)
    groups = {g["name"]: g for g in add_weight_decay(M(), args, 0.02)}
    assert len(groups["no_decay"]["params"]) == 2          # encoder bias + scalar temperature
    assert groups["head_decay"]["lr"] == 1e-2 and groups["decay"]["lr"] == 1e-3
    print("  param groups ok:", {k: (len(v['params']), v['lr'], v['weight_decay']) for k, v in groups.items()})


if __name__ == "__main__":
    test_losses()
    test_gamma_schedule()
    test_retrieval_equivalence()
    test_param_groups()
    print("ALL UNIT TESTS PASSED")
