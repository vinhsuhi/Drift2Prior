"""Shrunk prior from a fitted k-means prior: mu <- alpha * mu, std <- 1, same p(k|y) and assignment.
usage: python scripts/make_shrunk.py --src priors/km1024.pt --alpha 0.1 --out priors/km1024_a0.1.pt"""
import argparse
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--alpha", type=float, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
d = torch.load(a.src, map_location="cpu")
st = dict(d["state"])
st["mu"] = st["mu"] * a.alpha
st["std"] = torch.ones_like(st["std"])
st["shrink"] = torch.tensor(float(a.alpha))
d["state"] = st
d["shrink_alpha"] = a.alpha
torch.save(d, a.out)
print(a.out, "mean |mu|", st["mu"].norm(dim=1).mean().item())
