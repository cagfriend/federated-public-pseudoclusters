"""Same-local (L4_simclr_vicreg) Hetero-SSFL RAD Linear-CKA control on 2-tier Conv2.

Uses the exact same heterogeneous Conv2 backbone, initialization (seed + 700 + i),
strong digit augmentation, and L4_simclr_vicreg local SSL objective as
`adaptive_k_conv_ssl.py`, replacing only the federated alignment step with
Hetero-SSFL's RAD Linear-CKA alignment (mu=1.0) and CompactWire byte accounting.
"""
import argparse
import csv
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from experiments.mnist_external_comparison.wire import CompactWire
from experiments.public_consensus_kmeans import adaptive_k_conv_ssl as akc
from experiments.public_consensus_kmeans import consensus_study as cs
from experiments.public_consensus_kmeans import unknown_k_baseline as uk

DEFAULT_MU = 1.0


def centered_gram(z: torch.Tensor) -> torch.Tensor:
    z = z - z.mean(dim=0, keepdim=True)
    gram = z @ z.T
    return gram - gram.mean(dim=0, keepdim=True) - gram.mean(dim=1, keepdim=True) + gram.mean()


def kernel_similarity(ka: torch.Tensor, kb: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    ka = ka - ka.mean(dim=0, keepdim=True) - ka.mean(dim=1, keepdim=True) + ka.mean()
    kb = kb - kb.mean(dim=0, keepdim=True) - kb.mean(dim=1, keepdim=True) + kb.mean()
    denom = torch.linalg.vector_norm(ka) * torch.linalg.vector_norm(kb)
    return (ka * kb).sum() / denom.clamp_min(eps)


def train(
    inputs,
    assessment,
    cfg,
    *,
    device: torch.device | str = "auto",
    mu: float = DEFAULT_MU,
    local_lr: float = akc.DEFAULT_LOCAL_LR,
    vicreg_weight: float = akc.DEFAULT_VICREG_WEIGHT,
    private_labels=None,
    evaluation_k: int = 10,
    do_lp: bool = True,
):
    dev = akc.resolve_device(device) if isinstance(device, str) else device
    seed, rounds = cfg["seed"], cfg["rounds"]
    private, public = inputs["private"], inputs["public"]
    priv_dev = [x.to(dev) for x in private]
    pub_dev = public.to(dev)
    test_dev = assessment["test"].to(dev)
    truth = assessment["truth"].numpy()
    pooled_priv_dev = torch.cat(priv_dev, dim=0)
    pooled_priv_y = np.concatenate(private_labels) if private_labels is not None else None
    all_dev = [torch.cat([x_d, pub_dev], dim=0) for x_d in priv_dev]

    clients = []
    for i, w in enumerate(cfg["widths"]):
        torch.manual_seed(seed + 700 + i)
        np.random.seed(seed + 700 + i)
        model = akc.ConvClientModel(w).to(dev)
        proj = nn.Sequential(
            nn.Linear(model.encoder.width, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 64),
        ).to(dev)
        opt = torch.optim.AdamW(list(model.parameters()) + list(proj.parameters()), lr=local_lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=rounds, eta_min=1e-5)
        clients.append(SimpleNamespace(model=model, proj=proj, opt=opt, sched=sched, index=i))

    wire = CompactWire(cfg)

    def public_reps(tag: str):
        reps = []
        for c in clients:
            c.model.eval()
            with torch.no_grad():
                z = c.model.encode(pub_dev)
            reps.append(wire.tensor(z.detach().cpu(), c.index, 0, f"{tag}:repr").to(dev))
        return reps

    def aggregate_kernel(reps):
        return torch.stack([centered_gram(z) for z in reps], dim=0).mean(dim=0)

    target_kernel = aggregate_kernel(public_reps("r1:initial"))
    probe_rounds = {r for r in (50, 100, rounds) if r <= rounds}
    evals = []
    t0 = time.perf_counter()

    for rnd in range(1, rounds + 1):
        pub_batches = list(wire.kernel_ids(f"r{rnd}:target"))
        for c, x_all in zip(clients, all_dev, strict=True):
            recv_target = wire.tensor(target_kernel.detach().cpu(), 0, c.index, f"r{rnd}:target").to(dev)
            c.model.train()
            c.proj.train()
            n = len(x_all)
            g = torch.Generator(device=dev).manual_seed(seed * 10000 + rnd * 31 + c.index)
            perm = torch.randperm(n, generator=g, device=dev)
            step_idx = 0
            for start in range(0, n, 128):
                ids = perm[start:start + 128]
                if len(ids) < 4:
                    continue
                xb = x_all[ids]
                p_ids = torch.as_tensor(pub_batches[step_idx % len(pub_batches)], dtype=torch.long, device=dev)
                step_idx += 1

                c.opt.zero_grad(set_to_none=True)
                v1, v2 = akc.augment_digits_strong(xb), akc.augment_digits_strong(xb)
                h1, h2 = c.model.encoder.encode_raw(v1), c.model.encoder.encode_raw(v2)
                ssl_loss = akc.nt_xent_loss(c.proj(h1), c.proj(h2), temp=akc.DEFAULT_TEMP)
                if vicreg_weight > 0.0:
                    ssl_loss = ssl_loss + vicreg_weight * 0.5 * (
                        akc.vicreg_var_cov_loss(h1) + akc.vicreg_var_cov_loss(h2)
                    )
                z_pub = c.model.encode(pub_dev[p_ids])
                cka = kernel_similarity(centered_gram(z_pub), recv_target[p_ids][:, p_ids])
                loss = ssl_loss + mu * (1.0 - cka)
                loss.backward()
                c.opt.step()
            c.sched.step()

        target_kernel = aggregate_kernel(public_reps(f"r{rnd}:post"))

        if rnd in probe_rounds:
            rec = akc.evaluate_clients(
                clients, priv_dev, pub_dev, test_dev, truth, pooled_priv_dev, pooled_priv_y,
                None, seed, rnd, evaluation_k=evaluation_k, do_lp=(do_lp and rnd == rounds),
            )
            rec["bytes"] = wire.snapshot()["total_bytes"]
            evals.append(rec)

    return dict(
        method="Hetero-L4-CKA",
        backbone="Conv2_2tier",
        local_objective="L4_simclr_vicreg",
        rounds=rounds,
        mu=mu,
        total_bytes=wire.snapshot()["total_bytes"],
        seconds=round(time.perf_counter() - t0, 2),
        evaluations=evals,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Same-local L4_simclr_vicreg Hetero-SSFL Linear-CKA control.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=150)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1501, 1502])
    parser.add_argument("--scenarios", nargs="+", default=["iid", "dirichlet_0.1", "long_tail"])
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--mu", type=float, default=DEFAULT_MU)
    args = parser.parse_args(argv)

    dev = akc.resolve_device(args.device)
    dataset = cs.load_images(args.data_dir, False, False)
    args.output.mkdir(parents=True, exist_ok=True)
    runs_dir = args.output / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for scenario in args.scenarios:
        for seed in args.seeds:
            cfg = dict(cs.cold_config(seed, False), rounds=args.rounds, public_batch=64, public_steps=2)
            _, inputs, assessment, provenance = uk.prepare_case(dataset, cfg, scenario)
            priv_labels = [dataset[1][pids].numpy() for pids in provenance["ids"]["private"]]
            res = train(inputs, assessment, cfg, device=dev, mu=args.mu, private_labels=priv_labels)
            res["scenario"] = scenario
            res["seed"] = seed
            res["inputs_sha256"] = provenance["inputs_sha256"]
            (runs_dir / f"{seed}_{scenario}_Hetero-L4-CKA.json").write_text(
                json.dumps(res, indent=2), encoding="utf-8"
            )
            last = res["evaluations"][-1]
            rows.append(dict(
                scenario=scenario, local_method="L4_simclr_vicreg", mode="Hetero-L4-CKA", seed=seed,
                bytes_mb=round(res["total_bytes"] / 1e6, 2),
                repr_test_acc=last["repr_test"]["acc_pct"],
                repr_test_worst=last["repr_test"]["worst_acc_pct"],
                repr_test_ari=last["repr_test"]["ari"],
                erank=last["erank"],
                lp_acc=last.get("linear_probe", {}).get("acc_pct", ""),
            ))

    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
