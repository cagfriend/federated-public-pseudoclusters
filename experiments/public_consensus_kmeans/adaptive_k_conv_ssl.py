"""Adaptive-K federated relation distillation with 2-tier heterogeneous Conv2 + SimCLR/VICReg (CUDA/CPU).

Combines:
  - 2-tier heterogeneous Conv2 encoders (small: 16-32 d=32, large: 24-48 d=64, k=5, GroupNorm)
  - Local L4_simclr_vicreg objective on private[c] U public (strong affine+cutout augmentation,
    NT-Xent T=0.2 + 0.5 * VICReg var/cov regularization, AdamW 1e-3 -> 1e-5 cosine)
  - Primary Adaptive-K protocol (K-free geometry KL warmup, Top-5 mutual-heavy consensus
    graph with spectral peak>=0.7 selection and Ward clustering at W={40,45,50},
    public-anchored prototypes every 5 rounds, gentle de-backgrounded co-cluster
    modulation co_weight=0.25 with cosine pub_lr 2.5e-4 -> 1.25e-5, rotating coordinator)

Supports --mode adaptive_k (default) and --mode local (zero-communication baseline).
"""
import argparse
import csv
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from torch import nn
from torch.nn import functional as F

from experiments.external_pilot.common import model_digest
from experiments.external_pilot.evaluate import scores
from experiments.external_pilot.prepare import write
from experiments.public_consensus_kmeans import consensus_study as cs
from experiments.public_consensus_kmeans import unknown_k_baseline as uk

DEFAULT_ROUNDS = 150
DEFAULT_SELECT_ROUNDS = (40, 45, 50)
DEFAULT_PEAK_ALPHA = 0.7
DEFAULT_KNN = 5
DEFAULT_MUTUAL_WEIGHT = 0.75
DEFAULT_CO_WEIGHT = 0.25
DEFAULT_PUB_LR = 2.5e-4
DEFAULT_LOCAL_LR = 1e-3
DEFAULT_VICREG_WEIGHT = 0.5
DEFAULT_TEMP = 0.2


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
    return torch.device(device_arg)


def _make_norm(channels: int) -> nn.Module:
    for g in (4, 2, 1):
        if channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


class ConvEncoder(nn.Module):
    """2-tier heterogeneous Conv2 encoder (small: 16-32 d=32, large: 24-48 d=64)."""

    def __init__(self, spec_width: int):
        super().__init__()
        if spec_width <= 64:
            c1, c2, out_dim = (4, 8, 8) if spec_width <= 32 else (8, 16, 16)
        elif spec_width <= 128:
            c1, c2, out_dim = (16, 32, 32)
        else:
            c1, c2, out_dim = (24, 48, 64)
        self.spec_width = int(spec_width)
        self.c1, self.c2, self.width = c1, c2, out_dim
        self.conv = nn.Sequential(
            nn.Conv2d(1, c1, 5, stride=2, padding=2),
            _make_norm(c1),
            nn.ReLU(),
            nn.Conv2d(c1, c2, 5, stride=2, padding=2),
            _make_norm(c2),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc = nn.Linear(c2 * 7 * 7, out_dim)

    def encode_raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x.reshape(-1, 1, 28, 28)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encode_raw(x), dim=1, eps=1e-12)


class ConvClientModel(nn.Module):
    """Client wrapper exposing .encode(x) for protocol compatibility."""

    def __init__(self, spec_width: int):
        super().__init__()
        self.encoder = ConvEncoder(spec_width)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


def augment_digits_strong(x_flat: torch.Tensor) -> torch.Tensor:
    """Batched affine + random cutout + Gaussian noise augmentation for 28x28 digits (no flips)."""
    b = x_flat.shape[0]
    dev = x_flat.device
    imgs = x_flat.reshape(b, 1, 28, 28)
    angles = (torch.rand(b, device=dev) * 2 - 1) * (22.0 * math.pi / 180.0)
    scales = 0.85 + torch.rand(b, device=dev) * 0.30
    tx = (torch.rand(b, device=dev) * 2 - 1) * 0.28
    ty = (torch.rand(b, device=dev) * 2 - 1) * 0.28
    shears = (torch.rand(b, device=dev) * 2 - 1) * (10.0 * math.pi / 180.0)

    cos_a, sin_a, tan_s = torch.cos(angles), torch.sin(angles), torch.tan(shears)
    theta = torch.zeros(b, 2, 3, device=dev, dtype=imgs.dtype)
    theta[:, 0, 0] = cos_a / scales
    theta[:, 0, 1] = (-sin_a + cos_a * tan_s) / scales
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a / scales
    theta[:, 1, 1] = (cos_a + sin_a * tan_s) / scales
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, imgs.size(), align_corners=False)
    out = F.grid_sample(imgs, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    apply_cut = torch.rand(b, device=dev) < 0.3
    if apply_cut.any():
        cy = torch.randint(4, 24, (b,), device=dev)
        cx = torch.randint(4, 24, (b,), device=dev)
        ys = torch.arange(28, device=dev)[None, :]
        xs = torch.arange(28, device=dev)[None, :]
        box = (
            ((ys >= (cy[:, None] - 3)) & (ys <= (cy[:, None] + 3)))[:, :, None]
            & ((xs >= (cx[:, None] - 3)) & (xs <= (cx[:, None] + 3)))[:, None, :]
            & apply_cut[:, None, None]
        )
        out = out.masked_fill(box[:, None, :, :], 0.0)

    out = out + 0.05 * torch.randn_like(out)
    return out.clamp(0.0, 1.0).reshape(b, -1)


def nt_xent_loss(p1: torch.Tensor, p2: torch.Tensor, temp: float = DEFAULT_TEMP) -> torch.Tensor:
    z1, z2 = F.normalize(p1, dim=1), F.normalize(p2, dim=1)
    z = torch.cat([z1, z2], dim=0)
    n = z1.shape[0]
    logits = (z @ z.T) / temp
    logits = logits.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float("-inf"))
    targets = (torch.arange(2 * n, device=z.device) + n) % (2 * n)
    return F.cross_entropy(logits, targets)


def vicreg_var_cov_loss(z: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    zc = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(zc.var(dim=0, unbiased=False) + 1e-4)
    var_loss = F.relu(gamma - std).mean()
    n, d = zc.shape
    cov = (zc.T @ zc) / max(n - 1, 1)
    off_diag = cov.masked_fill(torch.eye(d, dtype=torch.bool, device=z.device), 0.0)
    return var_loss + 0.04 * (off_diag ** 2).sum() / d


@torch.no_grad()
def five_view_topk(model: ConvClientModel, public_dev: torch.Tensor, k_nn: int = DEFAULT_KNN) -> np.ndarray:
    """5-view 1px shift averaged Top-k public neighbor indices on target device."""
    model.eval()
    imgs = public_dev.reshape(-1, 1, 28, 28)
    padded = F.pad(imgs, (1, 1, 1, 1), mode="constant", value=0.0)
    views = (
        imgs,
        padded[:, :, 0:28, 1:29],
        padded[:, :, 2:30, 1:29],
        padded[:, :, 1:29, 0:28],
        padded[:, :, 1:29, 2:30],
    )
    weights = (0.5, 0.125, 0.125, 0.125, 0.125)
    z = sum(w * model.encode(v.reshape(len(public_dev), -1)) for w, v in zip(weights, views))
    z = F.normalize(z, dim=1, eps=1e-12)
    sim = z @ z.T
    sim.fill_diagonal_(-1e9)
    return torch.topk(sim, k=k_nn, dim=1, largest=True, sorted=True).indices.cpu().numpy().astype(np.int64)


def mutual_heavy_consensus_graph(graphs, mut_weight: float = DEFAULT_MUTUAL_WEIGHT) -> np.ndarray:
    """LOO-agreement weighted mutual-heavy kNN consensus affinity graph."""
    count = len(graphs[0])
    num_clients = len(graphs)
    width = graphs[0].shape[1]
    rows = np.arange(count)[:, None]
    rank_weight = np.arange(width, 0, -1, dtype=np.float64)

    client_sym, client_mut, client_bin = [], [], []
    for graph in graphs:
        directed = np.zeros((count, count), dtype=np.float64)
        np.add.at(directed, (rows, graph), 2.0 * rank_weight)
        np.add.at(directed, (graph, rows), rank_weight)
        np.fill_diagonal(directed, 0.0)
        client_sym.append(0.5 * (directed + directed.T))

        rank_mat = np.zeros((count, count), dtype=np.float64)
        rank_mat[rows, graph] = rank_weight
        client_mut.append(np.minimum(rank_mat, rank_mat.T))

        undir = np.zeros((count, count), dtype=np.float64)
        undir[rows, graph] = 1.0
        client_bin.append(np.maximum(undir, undir.T))

    flat_norm = [m.ravel() / max(float(np.linalg.norm(m.ravel())), 1e-12) for m in client_sym]
    total_norm = sum(flat_norm)
    weights = []
    for vec in flat_norm:
        loo = total_norm - vec
        sim = max(float(np.dot(vec, loo) / max(float(np.linalg.norm(loo)), 1e-12)), 0.0)
        weights.append(sim * sim)
    w_sum = sum(weights)
    weights = [w / w_sum for w in weights] if w_sum > 0.0 else [1.0 / num_clients] * num_clients

    support = sum(client_bin)
    min_support = 2.0 if num_clients >= 2 else 1.0
    total_mut = sum(w * mat for w, mat in zip(weights, client_mut))
    total_sym = sum(w * mat for w, mat in zip(weights, client_sym)) * (support >= min_support)

    mut_scale = max(float(total_mut.max()), 1.0)
    sym_scale = max(float(total_sym.max()), 1.0)
    combined = mut_weight * (total_mut / mut_scale) + (1.0 - mut_weight) * (total_sym / sym_scale) + 1e-4
    np.fill_diagonal(combined, 0.0)
    return combined


@torch.no_grad()
def encode_np(model: ConvClientModel, x_dev: torch.Tensor) -> np.ndarray:
    model.eval()
    return model.encode(x_dev).detach().cpu().double().numpy()


def _erank(z: np.ndarray) -> float:
    zc = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = (s ** 2) / max(float((s ** 2).sum()), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def _summarize(metric_list):
    return dict(
        acc_pct=100.0 * float(np.mean([m["acc"] for m in metric_list])),
        worst_acc_pct=100.0 * float(min(m["acc"] for m in metric_list)),
        nmi=float(np.mean([m["nmi"] for m in metric_list])),
        ari=float(np.mean([m["ari"] for m in metric_list])),
    )


def evaluate_clients(
    clients,
    priv_dev,
    pub_dev,
    test_dev,
    truth,
    pooled_priv_dev,
    pooled_priv_y,
    fits,
    seed,
    rnd,
    evaluation_k=10,
    do_lp=False,
):
    rt_list, pp_list, eranks, lp_accs = [], [], [], []
    proto_nmis, proto_aris, proto_accs = [], [], []
    glob_priv_preds = []

    for i, (c, x_d) in enumerate(zip(clients, priv_dev, strict=True)):
        z_priv = encode_np(c.model, x_d)
        z_pub = encode_np(c.model, pub_dev)
        z_test = encode_np(c.model, test_dev)

        km_rt = KMeans(evaluation_k, n_init=20, max_iter=300, random_state=seed + 101 * i)
        rt_list.append(scores(truth, km_rt.fit_predict(z_test), evaluation_k))

        km_pp = KMeans(evaluation_k, n_init=20, max_iter=300, random_state=seed + 101 * i).fit(
            np.vstack([z_priv, z_pub])
        )
        pp_list.append(scores(truth, km_pp.predict(z_test), evaluation_k))

        if fits is not None and fits[i] is not None:
            centers = fits[i][0]
            pred_test = uk.squared_distances(z_test, centers).argmin(axis=1)
            pred_priv = uk.squared_distances(z_priv, centers).argmin(axis=1)
            glob_priv_preds.append(pred_priv)
            proto_nmis.append(float(normalized_mutual_info_score(truth, pred_test)))
            proto_aris.append(float(adjusted_rand_score(truth, pred_test)))
            if len(centers) == evaluation_k:
                proto_accs.append(float(scores(truth, pred_test, evaluation_k)["acc"]))

        eranks.append(_erank(z_test))

        if do_lp and pooled_priv_y is not None:
            z_pool = encode_np(c.model, pooled_priv_dev)
            clf = LogisticRegression(max_iter=1000, C=1.0, random_state=seed + i).fit(z_pool, pooled_priv_y)
            lp_accs.append(float(clf.score(z_test, truth)))

    out = dict(
        round=rnd,
        repr_test=_summarize(rt_list),
        priv_pub_kmeans=_summarize(pp_list),
        erank=float(np.mean(eranks)),
    )
    if proto_nmis:
        out["delivered_proto"] = dict(
            acc_pct=100.0 * float(np.mean(proto_accs)) if proto_accs else None,
            nmi=float(np.mean(proto_nmis)),
            ari=float(np.mean(proto_aris)),
        )
        if pooled_priv_y is not None:
            gp_pred = np.concatenate(glob_priv_preds)
            out["global_private_fits"] = dict(
                nmi=float(normalized_mutual_info_score(pooled_priv_y, gp_pred)),
                ari=float(adjusted_rand_score(pooled_priv_y, gp_pred)),
            )
    if lp_accs:
        out["linear_probe"] = dict(
            acc_pct=100.0 * float(np.mean(lp_accs)),
            worst_acc_pct=100.0 * float(min(lp_accs)),
        )
    return out


def public_relation_update(client, pub_dev, queries, candidates, teacher_np, device):
    client.model.train()
    q_t = torch.from_numpy(queries).long().to(device)
    c_t = torch.from_numpy(candidates).long().to(device)
    t_t = torch.from_numpy(teacher_np).float().to(device)
    for batch in np.array_split(np.arange(len(queries)), 4):
        b_idx = torch.from_numpy(batch).long().to(device)
        with torch.no_grad():
            keys = client.model.encode(pub_dev)
        z = client.model.encode(pub_dev[q_t[b_idx]])
        logits = torch.einsum("id,ijd->ij", z, keys[c_t[b_idx]]) / 0.1
        loss = F.kl_div(logits.log_softmax(1), t_t[b_idx], reduction="batchmean")
        client.public_opt.zero_grad(set_to_none=True)
        loss.backward()
        client.public_opt.step()
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite public loss")


def train(
    inputs,
    assessment,
    cfg,
    *,
    mode: str = "adaptive_k",
    device: torch.device | str = "auto",
    select_rounds: tuple[int, ...] = DEFAULT_SELECT_ROUNDS,
    peak_alpha: float = DEFAULT_PEAK_ALPHA,
    k_nn: int = DEFAULT_KNN,
    mut_weight: float = DEFAULT_MUTUAL_WEIGHT,
    co_weight: float = DEFAULT_CO_WEIGHT,
    pub_lr: float = DEFAULT_PUB_LR,
    local_lr: float = DEFAULT_LOCAL_LR,
    vicreg_weight: float = DEFAULT_VICREG_WEIGHT,
    private_labels=None,
    public_truth=None,
):
    if mode not in ("adaptive_k", "local"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    dev = resolve_device(device) if isinstance(device, str) else device
    seed, rounds = cfg["seed"], cfg["rounds"]
    select_rounds = tuple(sorted(set(select_rounds)))
    if mode == "adaptive_k" and (not select_rounds or select_rounds[0] < 1 or select_rounds[-1] > rounds):
        raise ValueError(f"Invalid select_rounds={select_rounds} for rounds={rounds}")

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
        model = ConvClientModel(w).to(dev)
        proj = nn.Sequential(
            nn.Linear(model.encoder.width, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 64),
        ).to(dev)
        local_opt = torch.optim.AdamW(list(model.parameters()) + list(proj.parameters()), lr=local_lr, weight_decay=1e-4)
        local_sched = torch.optim.lr_scheduler.CosineAnnealingLR(local_opt, T_max=rounds, eta_min=1e-5)
        public_opt = torch.optim.Adam(model.encoder.parameters(), lr=pub_lr)
        public_sched = torch.optim.lr_scheduler.CosineAnnealingLR(public_opt, T_max=rounds, eta_min=pub_lr / 20.0)
        clients.append(SimpleNamespace(
            model=model, proj=proj, local_opt=local_opt, local_sched=local_sched,
            public_opt=public_opt, public_sched=public_sched, index=i,
        ))

    initial_digest = model_digest([c.model.encoder for c in clients])
    ledger = cs.Ledger(10, True)
    wire = cs.ExtendedStatelessWire(ledger)
    spectra, labels_at = [], None
    fits = [None] * len(clients)
    k_est, labels, pub_ari = None, None, None
    probe_rounds = {r for r in (select_rounds[-1] if mode == "adaptive_k" else rounds, 50, 100, rounds) if r <= rounds}
    evals = []
    t0 = time.perf_counter()

    for rnd in range(1, rounds + 1):
        ledger.begin(rnd)
        for c, x_all in zip(clients, all_dev, strict=True):
            c.model.train()
            c.proj.train()
            n = len(x_all)
            g = torch.Generator(device=dev).manual_seed(seed * 10000 + rnd * 31 + c.index)
            perm = torch.randperm(n, generator=g, device=dev)
            for start in range(0, n, 128):
                ids = perm[start:start + 128]
                if len(ids) < 4:
                    continue
                xb = x_all[ids]
                c.local_opt.zero_grad(set_to_none=True)
                v1, v2 = augment_digits_strong(xb), augment_digits_strong(xb)
                h1, h2 = c.model.encoder.encode_raw(v1), c.model.encoder.encode_raw(v2)
                loss = nt_xent_loss(c.proj(h1), c.proj(h2), temp=DEFAULT_TEMP)
                if vicreg_weight > 0.0:
                    loss = loss + vicreg_weight * 0.5 * (vicreg_var_cov_loss(h1) + vicreg_var_cov_loss(h2))
                loss.backward()
                c.local_opt.step()
            c.local_sched.step()

        if mode == "adaptive_k":
            if rnd in select_rounds:
                graphs = []
                for c in clients:
                    g_c = five_view_topk(c.model, pub_dev, k_nn=k_nn)
                    if c.index != ledger.leader:
                        pkt = cs.encode_packet(g_c.astype(np.uint16).view(np.uint8), rnd, c.index, 8)
                        ledger.add(len(pkt), c.index, ledger.leader, "pairs_up")
                    graphs.append(g_c)
                graph = mutual_heavy_consensus_graph(graphs, mut_weight=mut_weight)
                evals_lap, evecs_lap = eigh(laplacian(graph, normed=True), subset_by_index=[0, uk.K_MAX])
                spectra.append(np.diff(evals_lap)[1:uk.K_MAX])
                if rnd == select_rounds[-1]:
                    k_est = uk.select_k_peak(spectra, peak_alpha=peak_alpha)
                    emb = evecs_lap[:, :k_est]
                    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
                    labels = AgglomerativeClustering(n_clusters=k_est, linkage="ward").fit_predict(emb)
                    labels = np.unique(labels, return_inverse=True)[1].astype(np.uint8)
                    if public_truth is not None:
                        pub_ari = float(adjusted_rand_score(public_truth, labels))
                    packet = np.concatenate((np.array([k_est], dtype=np.uint8), labels))[None, :]
                    labels_at = []
                    for i in range(len(clients)):
                        decoded = packet[0].copy() if i == ledger.leader else wire(packet, rnd, i, 11)[0][0]
                        if not np.array_equal(decoded, packet[0]):
                            raise ValueError("Public partition differs after decoding")
                        labels_at.append(decoded[1:])

            queries, candidates = cs.dense.graph(seed, rnd, len(public), 112)
            if labels_at is None:
                geometry = []
                for i, c in enumerate(clients):
                    z = encode_np(c.model, pub_dev)
                    cos = np.einsum("id,ijd->ij", z[queries], z[candidates])
                    code = np.rint(127.5 * (1 + cos.clip(-1, 1))).astype(np.uint8)
                    if i != ledger.leader:
                        code = wire(code, rnd, i, 1)[0]
                    geometry.append(np.exp((code.astype(float) / 127.5 - 2) / 0.1))
                for i, c in enumerate(clients):
                    peers = [j for j in range(len(clients)) if j != i]
                    teacher = np.mean([geometry[j] for j in peers], axis=0)
                    teacher /= teacher.sum(1, keepdims=True)
                    code = np.rint(255 * teacher / teacher.max(1, keepdims=True)).astype(np.uint8)
                    if i != ledger.leader:
                        code = wire(code, rnd, i, 3)[0]
                    public_relation_update(c, pub_dev, queries, candidates, code / code.sum(1, keepdims=True), dev)
            else:
                geometry, evidence = [], []
                for i, (c, x_d) in enumerate(zip(clients, priv_dev, strict=True)):
                    z = encode_np(c.model, pub_dev)
                    if (rnd - select_rounds[-1]) % 5 == 0:
                        fits[i] = uk.fit_public_anchored(encode_np(c.model, x_d), z, labels_at[i])
                    cos = np.einsum("id,ijd->ij", z[queries], z[candidates])
                    code = np.rint(127.5 * (1 + cos.clip(-1, 1))).astype(np.uint8)
                    if i != ledger.leader:
                        code = wire(code, rnd, i, 1)[0]
                    geometry.append(np.exp((code.astype(float) / 127.5 - 2) / 0.1))
                    evidence.append(uk.co_evidence(z, fits[i], queries, candidates, i, rnd, ledger))
                for i, c in enumerate(clients):
                    peers = [j for j in range(len(clients)) if j != i]
                    geom = np.mean([geometry[j] for j in peers], axis=0)
                    mass = sum(evidence[j][0] for j in peers)
                    support = sum(evidence[j][1].astype(int) for j in peers)
                    teacher = geom * (1.0 + co_weight * (mass / np.maximum(1, support)))
                    teacher /= teacher.sum(1, keepdims=True)
                    code = np.rint(255 * teacher / teacher.max(1, keepdims=True)).astype(np.uint8)
                    if i != ledger.leader:
                        code = wire(code, rnd, i, 3)[0]
                    public_relation_update(c, pub_dev, queries, candidates, code / code.sum(1, keepdims=True), dev)

            for c in clients:
                c.public_sched.step()

        if rnd in probe_rounds:
            rec = evaluate_clients(
                clients, priv_dev, pub_dev, test_dev, truth, pooled_priv_dev, pooled_priv_y,
                fits if mode == "adaptive_k" else None, seed, rnd,
                evaluation_k=cfg["classes"], do_lp=(rnd == rounds),
            )
            rec["bytes"] = ledger.snapshot()["total_bytes"]
            evals.append(rec)

    return dict(
        mode=mode,
        device=str(dev),
        rounds=rounds,
        k=k_est,
        select_rounds=list(select_rounds) if mode == "adaptive_k" else None,
        peak_alpha=peak_alpha if mode == "adaptive_k" else None,
        k_nn=k_nn if mode == "adaptive_k" else None,
        mut_weight=mut_weight if mode == "adaptive_k" else None,
        co_weight=co_weight if mode == "adaptive_k" else None,
        pub_lr=pub_lr if mode == "adaptive_k" else None,
        local_lr=local_lr,
        vicreg_weight=vicreg_weight,
        public_ari_at_select=pub_ari,
        pool_sizes=np.bincount(labels).tolist() if labels is not None else None,
        initial_encoder=initial_digest,
        final_encoder=model_digest([c.model.encoder for c in clients]),
        evaluations=evals,
        traffic=ledger.snapshot(),
        network_events=ledger.events,
        seconds=round(time.perf_counter() - t0, 2),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1501, 1502])
    parser.add_argument("--scenarios", nargs="+", choices=uk.SCENARIOS, default=list(uk.SCENARIOS))
    parser.add_argument("--mode", choices=("adaptive_k", "local"), default="adaptive_k")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--select-rounds", type=int, nargs="+", default=list(DEFAULT_SELECT_ROUNDS))
    parser.add_argument("--peak-alpha", type=float, default=DEFAULT_PEAK_ALPHA)
    parser.add_argument("--k-nn", type=int, default=DEFAULT_KNN)
    parser.add_argument("--mut-weight", type=float, default=DEFAULT_MUTUAL_WEIGHT)
    parser.add_argument("--co-weight", type=float, default=DEFAULT_CO_WEIGHT)
    parser.add_argument("--pub-lr", type=float, default=DEFAULT_PUB_LR)
    args = parser.parse_args()

    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    dev = resolve_device(args.device)
    data = cs.load_images(args.data_dir, False, False)
    rows = []
    for scenario in args.scenarios:
        for seed in args.seeds:
            cfg = dict(cs.cold_config(seed, False), rounds=args.rounds)
            _, inputs, assessment, provenance = uk.prepare_case(data, cfg, scenario)
            priv_labels = [data[1][pids].numpy() for pids in provenance["ids"]["private"]]
            public_truth = data[1][provenance["ids"]["public"]].numpy()
            res = train(
                inputs, assessment, cfg,
                mode=args.mode, device=dev,
                select_rounds=tuple(args.select_rounds),
                peak_alpha=args.peak_alpha,
                k_nn=args.k_nn,
                mut_weight=args.mut_weight,
                co_weight=args.co_weight,
                pub_lr=args.pub_lr,
                private_labels=priv_labels,
                public_truth=public_truth,
            )
            res.update(seed=seed, scenario=scenario, inputs_sha256=provenance["inputs_sha256"])
            write(args.output / "runs" / f"{seed}_{scenario}_{args.mode}.json", res)
            last = res["evaluations"][-1]
            dp = last.get("delivered_proto") or {}
            gp = last.get("global_private_fits") or {}
            rows.append(dict(
                scenario=scenario, seed=seed, mode=args.mode, k=res["k"], round=args.rounds,
                repr_test_acc_pct=last["repr_test"]["acc_pct"],
                repr_test_worst_acc_pct=last["repr_test"]["worst_acc_pct"],
                repr_test_nmi=last["repr_test"]["nmi"],
                repr_test_ari=last["repr_test"]["ari"],
                delivered_proto_nmi=dp.get("nmi"),
                delivered_proto_ari=dp.get("ari"),
                priv_pub_acc_pct=last["priv_pub_kmeans"]["acc_pct"],
                global_private_nmi=gp.get("nmi"),
                global_private_ari=gp.get("ari"),
                linear_probe_acc_pct=last.get("linear_probe", {}).get("acc_pct"),
                bytes=res["traffic"]["total_bytes"],
                seconds=res["seconds"],
            ))
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
