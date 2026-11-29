"""Where does the MeanFlow loss want the prior scale alpha? Frozen-network gradient sweep.

Prior e = alpha * c_k + eps (k-means centroids c_k, nearest-centroid assignment, unit noise). For a frozen trained
network, estimate g(alpha) = dL_MF/dlog(alpha) (same loss, CFG and weighting as training, stop-grad target) on a
grid of alpha with common random numbers (same x, eps, r, t, dropout per batch for every alpha). A sign change of g
is the fixed point of joint training for that network. Run for the learned-alpha network and for the Gaussian-trained
network (alpha=0 during training) to see whether the attractor is co-adapted or a property of the data/objective.
usage: python scripts/alpha_grad.py --ckpt C [--ckpt C2] --prior_state_from C --out OUT.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from d2p.dit import build  # noqa: E402
from d2p.meanflow import meanflow_loss  # noqa: E402
from scripts.train import SCALE, Latents, load_prior  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--prior", default="/data/horse/ws/vito813i-d2p/priors/km1024_a0.1.pt")
    ap.add_argument("--prior_state_from", required=True, help="ckpt holding the learn_scale prior state (cent, log_a)")
    ap.add_argument("--data", default="/data/horse/ws/vito813i-d2p/data/latents")
    ap.add_argument("--alphas", default="0.01,0.03,0.05,0.08,0.10,0.116,0.13,0.16,0.20,0.30,0.50")
    ap.add_argument("--batches", type=int, default=64)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda"
    alphas = [float(s) for s in a.alphas.split(",")]
    ps = torch.load(a.prior_state_from, map_location="cpu")["prior"]
    prior = load_prior(a.prior, dev, state=ps)
    assert "log_a" in prior._parameters, "prior is not in learn_scale mode"
    a_learned = float(prior._parameters["log_a"].exp())
    data = Latents(a.data)
    res = dict(alphas=alphas, alpha_learned_in_state=a_learned, runs={})
    for ck in a.ckpt:
        d = torch.load(ck, map_location="cpu")
        args = d["args"]
        model = build(args["model"], tscale=args.get("tscale", 1.0)).to(dev).eval().requires_grad_(False)
        model.load_state_dict(d["model"])  # live weights = what the alpha gradient sees during training
        null = model.num_classes
        G = np.zeros((a.batches, len(alphas)))
        L = np.zeros((a.batches, len(alphas)))
        rng = np.random.default_rng(123)
        for b in range(a.batches):
            idx = rng.integers(0, data.N, a.bs)
            mom, y = data.get(idx, np.random.default_rng(b))
            mom = torch.from_numpy(mom).to(dev).float()
            g0 = torch.Generator(device=dev).manual_seed(1000 + b)
            x = (mom[:, :4] + mom[:, 4:] * torch.randn(mom[:, 4:].shape, device=dev, generator=g0)) * SCALE
            y = torch.from_numpy(y).to(dev)
            for j, al in enumerate(alphas):
                with torch.no_grad():
                    prior._parameters["log_a"].fill_(float(np.log(al)))
                prior._parameters["log_a"].grad = None
                torch.manual_seed(10_000 + b)  # same eps, r, t, dropout for every alpha
                torch.cuda.manual_seed(10_000 + b)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, info = meanflow_loss(model, prior, x, y, null, drop=args["drop"], w_cfg=args["w_cfg"],
                                               kappa=args["kappa"], cfg_tmin=args["cfg_tmin"],
                                               cfg_tmax=args["cfg_tmax"], p=args["p"],
                                               ratio_neq=args["ratio_neq"], tmu=args["tmu"], tsig=args["tsig"],
                                               prior_grad="sg")
                loss.backward()
                G[b, j] = float(prior._parameters["log_a"].grad)
                L[b, j] = float(info["mse"])
            if b % 8 == 0:
                print(os.path.basename(ck), b, np.round(G[: b + 1].mean(0), 4).tolist(), flush=True)
        n = a.batches
        gm, gs = G.mean(0), G.std(0, ddof=1) / np.sqrt(n)
        # paired differences make the sign-change location much tighter than the per-alpha SE
        zero = None
        for j in range(len(alphas) - 1):
            if gm[j] < 0 <= gm[j + 1] or gm[j] > 0 >= gm[j + 1]:
                zero = float(np.exp(np.interp(0, [gm[j], gm[j + 1]] if gm[j] < gm[j + 1] else [gm[j + 1], gm[j]],
                                              [np.log(alphas[j]), np.log(alphas[j + 1])] if gm[j] < gm[j + 1]
                                              else [np.log(alphas[j + 1]), np.log(alphas[j])])))
        res["runs"][ck] = dict(step=int(d["step"]), grad_mean=gm.tolist(), grad_se=gs.tolist(),
                               mse_per_dim=L.mean(0).tolist(), zero_crossing_alpha=zero)
        print(json.dumps(res["runs"][ck]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
