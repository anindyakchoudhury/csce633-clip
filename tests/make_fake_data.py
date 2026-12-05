"""
Create a TINY fake dataset with exactly the same folder/JSON layout as the real
course data, plus a tiny randomly-initialised DistilBERT. Used to test the whole
pipeline on a laptop / CPU in a few minutes (no internet, no GPU needed).

    python tests/make_fake_data.py --out /tmp/fake633

Layout produced (same as the official README):
    <out>/clip_train/cc3m_train_subset.json      [{"image", "caption", "image_id"}, ...]
    <out>/clip_train/coco_val.json               [{"image", "caption": [5 captions]}, ...]
    <out>/datasets/cc3m_subset_100k/*.jpg
    <out>/datasets/mscoco_val/mscoco_val2014_subset_5k/*.jpg
    <out>/datasets/imagenet/val/<1000 class folders>/*.jpg
    <out>/tiny_distilbert/   (config + weights + tokenizer, dim=768 like the real one)
"""
import argparse
import json
import os
import random

import numpy as np
from PIL import Image

WORDS = ("a photo of the dog cat car tree house man woman red blue green big small on in with "
         "street beach city park water sky food table room people group playing running sitting").split()


def rand_img(path, size=48):
    arr = (np.random.rand(size, size, 3) * 255).astype(np.uint8)
    Image.fromarray(arr).save(path, quality=70)


def rand_caption(n=8):
    return " ".join(random.choice(WORDS) for _ in range(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_train", type=int, default=96)
    ap.add_argument("--n_coco", type=int, default=24)
    ap.add_argument("--n_imagenet_classes", type=int, default=1000)
    a = ap.parse_args()
    random.seed(0); np.random.seed(0)

    ds = os.path.join(a.out, "datasets"); ann = os.path.join(a.out, "clip_train")
    os.makedirs(ann, exist_ok=True)

    # ---- CC3M-like training pairs ----
    d = os.path.join(ds, "cc3m_subset_100k"); os.makedirs(d, exist_ok=True)
    train = []
    for i in range(a.n_train):
        rand_img(os.path.join(d, f"{i}.jpg"))
        train.append({"image": f"{i}.jpg", "caption": rand_caption(), "image_id": f"cc3m_{i}"})
    json.dump(train, open(os.path.join(ann, "cc3m_train_subset.json"), "w"))

    # ---- COCO-like retrieval set (5 captions per image) ----
    d = os.path.join(ds, "mscoco_val", "mscoco_val2014_subset_5k"); os.makedirs(d, exist_ok=True)
    coco = []
    for i in range(a.n_coco):
        rand_img(os.path.join(d, f"coco_{i}.jpg"))
        coco.append({"image": f"coco_{i}.jpg", "caption": [rand_caption() for _ in range(5)]})
    json.dump(coco, open(os.path.join(ann, "coco_val.json"), "w"))

    # ---- ImageNet-like zero-shot folder (1000 classes, 1 image each) ----
    d = os.path.join(ds, "imagenet", "val")
    for c in range(a.n_imagenet_classes):
        cd = os.path.join(d, f"n{c:08d}"); os.makedirs(cd, exist_ok=True)
        rand_img(os.path.join(cd, "0.jpg"), size=32)

    # ---- tiny DistilBERT with hidden size 768 (the model code hard-codes 768) ----
    from transformers import DistilBertConfig, DistilBertModel, DistilBertTokenizerFast
    tdir = os.path.join(a.out, "tiny_distilbert"); os.makedirs(tdir, exist_ok=True)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(WORDS)) + [chr(c) for c in range(97, 123)]
    with open(os.path.join(tdir, "vocab.txt"), "w") as f:
        f.write("\n".join(vocab) + "\n")
    tok = DistilBertTokenizerFast(vocab_file=os.path.join(tdir, "vocab.txt"))
    tok.save_pretrained(tdir)
    cfg = DistilBertConfig(vocab_size=len(vocab), dim=768, n_layers=1, n_heads=4, hidden_dim=256,
                           max_position_embeddings=64)
    DistilBertModel(cfg).save_pretrained(tdir)
    print("fake data written to", a.out)


if __name__ == "__main__":
    main()
