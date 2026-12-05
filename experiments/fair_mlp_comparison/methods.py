"""Fair Phase 1 (identical shared local training) + Phase 2 (method-specific collaboration)."""

import copy
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.nn import functional as F

from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.evaluate import scores as cluster_scores
from experiments.mnist_dense_teacher import run as dense
from experiments.mnist_external_comparison.data import augment_digits
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_consensus_kmeans import consensus_study as cs
from experiments.public_scaling.certification import make_matching
from experiments.relation_research.rotating_transport import Ledger, RoutedPairs
from experiments.relation_research.stateless_8bit_study import (
    TEMPERATURE,
    derive_fixed_edge_target_uint8,
    fit_private_clusters,
)

from .local_trainer import clone_client_state, shared_local_epoch
from .models import FairMLPModel

SELF_METHOD = 'Self'
ANCHORED_METHOD = 'anchored_stateless'
ADAPTIVE_V2_METHOD = 'consensus_anchor_adaptive_v2'
HETERO_METHOD = 'Hetero-SSFL'
FEDMKD_METHOD = 'FedMKD'
METHODS = (SELF_METHOD, ANCHORED_METHOD, ADAPTIVE_V2_METHOD, HETERO_METHOD, FEDMKD_METHOD)


class FairClient:
    """Client container compatible with both shared local training and consensus helpers."""

    def __init__(self, model, decoder, priv_opt, top_k, cfg, index):
        self.model = model
        self.decoder = decoder
        self.priv_opt = priv_opt
        self.top_k = top_k
        self.cfg = cfg
        self.index = index

    @torch.no_grad()
    def evaluate(self, private_x, assessment):
        self.model.eval()
        truth = assessment['truth'].numpy()
        features = self.model.encode(private_x).double().numpy()
        test_features = self.model.encode(assessment['test']).double().numpy()
        km = KMeans(
            n_clusters=self.cfg['classes'],
            n_init=3,
            max_iter=100,
            random_state=self.cfg['seed'] + 101 * self.index,
        ).fit(features)
        pred = km.predict(test_features)
        return dict(client=self.index, encoder=cluster_scores(truth, pred, self.cfg['classes']))


def _centered_gram(z: torch.Tensor) -> torch.Tensor:
    z = z - z.mean(dim=0, keepdim=True)
    gram = z @ z.T
    return gram - gram.mean(dim=0, keepdim=True) - gram.mean(dim=1, keepdim=True) + gram.mean()


def _kernel_similarity(ka: torch.Tensor, kb: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    ka = ka - ka.mean(dim=0, keepdim=True) - ka.mean(dim=1, keepdim=True) + ka.mean()
    kb = kb - kb.mean(dim=0, keepdim=True) - kb.mean(dim=1, keepdim=True) + kb.mean()
    denom = torch.linalg.vector_norm(ka) * torch.linalg.vector_norm(kb)
    return (ka * kb).sum() / denom.clamp_min(eps)


def _byol_loss(model, target_encoder, target_projector, x, seed):
    a = augment_digits(x, seed)
    b = augment_digits(x, seed + 1)
    p_a = model.predictor(model(a))
    p_b = model.predictor(model(b))
    with torch.no_grad():
        z_a = target_projector(target_encoder(a))
        z_b = target_projector(target_encoder(b))
    return (
        (2.0 - 2.0 * F.cosine_similarity(p_a, z_b.detach(), dim=-1)).mean()
        + (2.0 - 2.0 * F.cosine_similarity(p_b, z_a.detach(), dim=-1)).mean()
    )


def _nce(student, positive, temperature: float):
    s = F.normalize(student, dim=-1)
    t = F.normalize(positive, dim=-1)
    b = s.shape[0]
    pos = (s * t).sum(dim=-1, keepdim=True)
    neg = (s @ s.T).masked_fill(torch.eye(b, dtype=torch.bool, device=s.device), float('-inf'))
    logits = torch.cat((pos, neg), dim=1) / temperature
    labels = torch.zeros(b, dtype=torch.long, device=s.device)
    return F.cross_entropy(logits, labels)


def _ema(target, online, decay: float):
    with torch.no_grad():
        for tp, op in zip(target.parameters(), online.parameters(), strict=True):
            tp.mul_(decay).add_(op, alpha=1.0 - decay)


def _state_nbytes(state_dict: dict) -> int:
    return 16 + sum(int(t.numel() * t.element_size()) for t in state_dict.values())


def train_case(
    method: str,
    seed: int,
    partition: str,
    cfg: dict,
    initial_models,
    initial_decoders,
    top_ks,
    inputs: dict,
    assessment: dict,
    edges: np.ndarray,
    public_truth: np.ndarray,
    *,
    phase1_hook=None,
):
    """Run one trajectory with identical Phase-1 private updates and method-specific Phase 2."""
    if method not in METHODS:
        raise ValueError(f'Unknown method: {method}')

    private, public = inputs['private'], inputs['public']
    models, decoders, priv_opts = clone_client_state(initial_models, initial_decoders, cfg)
    clients = [
        FairClient(m, d, opt, tk, cfg, idx)
        for idx, (m, d, opt, tk) in enumerate(zip(models, decoders, priv_opts, top_ks, strict=True))
    ]
    initial = dict(
        encoder=model_digest([c.model.encoder for c in clients]),
        decoder=model_digest([c.decoder for c in clients]),
        full_model=model_digest([c.model for c in clients]),
    )

    rotating = method in (ANCHORED_METHOD, ADAPTIVE_V2_METHOD)
    ledger = Ledger(cfg['rotation_period'], rotating)
    wire = cs.ExtendedStatelessWire(ledger) if rotating else None
    extra_pairs = RoutedPairs(ledger) if rotating else None

    # Ours Phase-2 state
    spec = SimpleNamespace(
        config=SimpleNamespace(samples=len(public), degree=1, public_edge_batch=cfg['relation_batch']),
        policy='fixed',
        steps=cfg['public_steps'],
    )
    fits = [None] * len(clients)
    last_consensus = None
    pub_adam = [torch.optim.Adam(c.model.encoder.parameters(), lr=cfg['ours_public_lr']) for c in clients]
    mom_enc = [copy.deepcopy(c.model.encoder).requires_grad_(False) for c in clients]

    # Hetero-SSFL Phase-2 state (persistent Adam, matching 4 public steps/round)
    hetero_opts = [torch.optim.Adam(c.model.parameters(), lr=cfg['ext_public_lr']) for c in clients]

    # FedMKD Phase-2 state (server global model + persistent Adam for server & alignment)
    torch.manual_seed(seed + 9901)
    fedmkd_global = FairMLPModel(max(cfg['widths']), input_dim=public.shape[1])
    fedmkd_target = (
        copy.deepcopy(fedmkd_global.encoder).requires_grad_(False),
        copy.deepcopy(fedmkd_global.projector).requires_grad_(False),
    )
    fedmkd_server_opt = torch.optim.Adam(fedmkd_global.parameters(), lr=cfg['ext_public_lr'])
    fedmkd_align_opts = [torch.optim.Adam(c.model.parameters(), lr=cfg['ext_public_lr']) for c in clients]

    eval_rounds = set(cs.evaluation_rounds(cfg['rounds']))
    rows, evaluations, telemetry, center_choices = [], [], [], []

    def evaluate(rnd, membership_arrays=None):
        diag = (
            cs.diagnose_public_teacher(membership_arrays, last_consensus, public_truth, edges, cfg['classes'])
            if membership_arrays is not None else None
        )
        evaluations.append(dict(
            round=rnd,
            clients=[c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)],
            traffic=ledger.snapshot(),
            public_diag=diag,
        ))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        ledger.begin(rnd)

        # =========================================================================
        # PHASE 1: IDENTICAL LOCAL PRIVATE UPDATE ACROSS ALL METHODS
        # =========================================================================
        local_stats = []
        for c, x in zip(clients, private, strict=True):
            order = batches(
                len(x), cfg['ae_batch_size'],
                np.random.SeedSequence([seed, 1610, c.index, rnd]),
            )
            stats = shared_local_epoch(
                c.model, c.decoder, c.priv_opt, x, c.top_k, order,
                seed=seed, client_idx=c.index, rnd=rnd,
                mask_prob=cfg['mask_prob'], w_pos=cfg['w_pos'], w_rep=cfg['w_rep'],
            )
            local_stats.append(stats)

        if phase1_hook is not None:
            phase1_hook(rnd, clients)

        # =========================================================================
        # PHASE 2: METHOD-SPECIFIC CROSS-CLIENT STEP ON PUBLIC DATA
        # =========================================================================
        membership_arrays = None
        schedule_sig = None

        if method == SELF_METHOD:
            pass

        elif method in (ANCHORED_METHOD, ADAPTIVE_V2_METHOD):
            local_refresh = (rnd - 1) % cs.CENTER_PERIOD == 0
            global_refresh = (rnd - 1) % cfg['global_period'] == 0
            pre_observed_graphs = None

            if method == ANCHORED_METHOD:
                for c, x in zip(clients, private, strict=True):
                    fits[c.index] = fit_private_clusters(c, x, None if local_refresh else fits[c.index])
            else:
                if global_refresh or last_consensus is None:
                    pre_observed_graphs = [
                        extra_pairs.observe(c, public, rnd, bool(i != ledger.leader))[0]
                        for i, c in enumerate(clients)
                    ]
                    consensus_graph = cs.loo_mutual_knn_consensus_graph(pre_observed_graphs)
                    raw_consensus = cs.balanced_spectral(consensus_graph, cfg['classes'], seed, row_norm=True).reshape(1, -1)
                    received_consensus = []
                    for i in range(len(clients)):
                        if i != ledger.leader:
                            msg, _ = wire(raw_consensus, rnd, i, 11)
                        else:
                            msg = raw_consensus.copy()
                        received_consensus.append(msg.ravel())
                    last_consensus = received_consensus[0]
                else:
                    received_consensus = [last_consensus] * len(clients)

                if local_refresh or fits[0] is None:
                    for c, x, y_pub in zip(clients, private, received_consensus, strict=True):
                        distance = cs.client_coverage_distance(c, x, public, y_pub)
                        use_consensus = distance >= cfg['coverage_threshold']
                        center_choices.append(dict(
                            round=rnd, client=c.index, coverage_tv=distance,
                            center_source='consensus' if use_consensus else 'private',
                        ))
                        if not use_consensus:
                            fits[c.index] = fit_private_clusters(c, x, None)
                        else:
                            fits[c.index] = cs.fit_consensus_anchored_clusters(
                                c, x, public, y_pub, anchor_weight=cfg['anchor_weight'], em_steps=5,
                            )

            queries, candidates = dense.graph(seed, rnd, len(public), 112)
            teacher_scores, membership_arrays, public_graphs = [], [], []
            for i, c in enumerate(clients):
                cosine, membership = dense.encode_teacher(c, public, fits[i], queries, candidates)
                if i != ledger.leader:
                    cosine, _ = wire(cosine, rnd, i, 1)
                    membership, _ = wire(membership, rnd, i, 2)
                membership_arrays.append(membership)
                cos_f = cosine.astype(np.float64) / 127.5 - 1.0
                mem_f = membership.astype(np.float64)
                tot = mem_f.sum(axis=1, keepdims=True)
                mem_f = np.divide(mem_f, tot, out=np.full_like(mem_f, 1.0 / mem_f.shape[1]), where=tot != 0)
                co_f = (mem_f[queries, None] * mem_f[candidates]).sum(axis=2)
                teacher_scores.append((np.exp((cos_f - 1.0) / TEMPERATURE), np.exp((co_f - 1.0) / TEMPERATURE)))
                if pre_observed_graphs is not None:
                    graph = pre_observed_graphs[i]
                else:
                    graph, _ = extra_pairs.observe(c, public, rnd, bool(i != ledger.leader))
                public_graphs.append(graph)

            edge_target_u8 = derive_fixed_edge_target_uint8(membership_arrays, edges)
            targets, teachers, pair_teachers = [], [], []
            for i in range(len(clients)):
                if i != ledger.leader:
                    edge_recv, _ = wire(edge_target_u8, rnd, i, 10)
                else:
                    edge_recv = edge_target_u8.copy()
                targets.append(edge_recv.ravel().astype(np.float64) / 255.0)

                sel = [v for j, v in enumerate(teacher_scores) if j != i]
                a = np.mean([v[0] for v in sel], axis=0)
                b = np.mean([v[1] for v in sel], axis=0)
                chosen = 0.5 * a / a.sum(axis=1, keepdims=True) + 0.5 * b / b.sum(axis=1, keepdims=True)

                graphs = [v for j, v in enumerate(public_graphs) if j != i]
                pairs, _ = extra_pairs.choose(
                    graphs, queries, candidates, rnd, i, bool(i != ledger.leader), own_graph=public_graphs[i],
                )
                pair_teachers.append(pairs)

                code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255.0).astype(np.uint8)
                if i != ledger.leader:
                    code, _ = wire(code, rnd, i, 3)
                decoded = code.astype(np.float64)
                dist = decoded / decoded.sum(axis=1, keepdims=True)
                teachers.append(torch.tensor(dist, dtype=torch.float32))

            orders = []
            for c, values, teacher in zip(clients, targets, teachers, strict=True):
                order = selected_edges(spec, seed, c.index, rnd)
                orders.append(order)
                opt = pub_adam[c.index]
                q_splits = np.array_split(np.arange(len(queries)), 4)
                c.model.train()
                for step in range(4):
                    qrows = q_splits[step]
                    ids = order.reshape(-1, cfg['relation_batch'])[step % cfg['public_steps']]
                    vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                    left, right = inverse.reshape(-1, 2).T
                    opt.zero_grad(set_to_none=True)
                    features = c.model.encode(public[vertices])
                    similarity = (features[left] * features[right]).sum(dim=1)
                    target = torch.as_tensor(values[ids], dtype=similarity.dtype)
                    loss = (target * (1 - similarity) + (1 - target) * F.relu(similarity - .5).square()).mean()

                    pairs = pair_teachers[c.index][qrows]
                    all_ids = np.unique(np.concatenate([queries[qrows], candidates[qrows].ravel(), pairs.ravel()]))
                    z = c.model.encode(public[all_ids])
                    qindex = np.searchsorted(all_ids, queries[qrows])
                    cindex = np.searchsorted(all_ids, candidates[qrows])
                    with torch.no_grad():
                        for p_m, p_s in zip(mom_enc[c.index].parameters(), c.model.encoder.parameters(), strict=True):
                            p_m.mul_(0.99).add_(p_s, alpha=0.01)
                        z_k = mom_enc[c.index](public[all_ids])
                    logits = (z[qindex, None] * z_k[cindex]).sum(dim=2) / TEMPERATURE
                    loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                    positive, negative = np.searchsorted(all_ids, pairs).T
                    gap = (z[qindex] * (z_k[negative] - z_k[positive])).sum(dim=1)
                    loss = loss + extra_pairs.weight * F.relu(extra_pairs.margin + gap).mean()
                    loss.backward()
                    opt.step()
            schedule_sig = schedule_digest(orders)

        elif method == HETERO_METHOD:
            # Upload public predictor outputs -> centered Gram consensus -> 4 matched Adam steps on public.
            reps = []
            for c in clients:
                c.model.eval()
                with torch.no_grad():
                    pz = c.model.predictor(c.model(public)).detach()
                if c.index != ledger.leader:
                    ledger.add(16 + int(pz.numel() * pz.element_size()), c.index, ledger.leader, 'repr_up')
                reps.append(pz)
            target_kernel = torch.stack([_centered_gram(r) for r in reps], dim=0).mean(dim=0)
            k_bytes = 16 + int(target_kernel.numel() * target_kernel.element_size())
            pub_orders = batches(len(public), cfg['ext_public_batch'], np.random.SeedSequence([seed, 4099, rnd]))
            for c, opt in zip(clients, hetero_opts, strict=True):
                if c.index != ledger.leader:
                    ledger.add(k_bytes, ledger.leader, c.index, 'kernel_down')
                c.model.train()
                for step in range(4):
                    pids = pub_orders[step % len(pub_orders)]
                    px = public[pids]
                    target_batch = target_kernel[pids][:, pids]
                    opt.zero_grad(set_to_none=True)
                    pz = c.model.predictor(c.model(px))
                    loss = 1.0 - _kernel_similarity(_centered_gram(pz), target_batch)
                    loss.backward()
                    opt.step()

        elif method == FEDMKD_METHOD:
            # Upload online models (encoder+projector+predictor), distill server, align 4 steps each, download.
            for c in clients:
                if c.index != ledger.leader:
                    ledger.add(_state_nbytes(c.model.state_dict()), c.index, ledger.leader, 'model_up')

            pub_orders = batches(len(public), cfg['ext_public_batch'], np.random.SeedSequence([seed, 2003, rnd]))
            fedmkd_global.train()
            for step in range(4):
                pids = pub_orders[step % len(pub_orders)]
                batch = public[pids]
                if len(batch) < 2:
                    continue
                with torch.no_grad():
                    teachers = F.normalize(
                        torch.stack([c.model.projector(c.model.encoder(batch)) for c in clients], dim=1),
                        dim=-1,
                    )
                r_s = F.normalize(fedmkd_global.projector(fedmkd_global.encoder(batch)), dim=-1)
                weights = torch.softmax(
                    torch.einsum('bk,bnk->bn', r_s, teachers) / np.sqrt(teachers.shape[-1]),
                    dim=1,
                )
                positive = torch.einsum('bn,bnk->bk', weights, teachers)
                dloss = _nce(r_s, positive, temperature=0.2)
                self_loss = _byol_loss(
                    fedmkd_global, fedmkd_target[0], fedmkd_target[1], batch,
                    (seed * 10007 + rnd * 97 + step * 2) & 0x7FFFFFFF,
                )
                loss = self_loss + 0.9 * dloss
                fedmkd_server_opt.zero_grad(set_to_none=True)
                loss.backward()
                fedmkd_server_opt.step()
                _ema(fedmkd_target[0], fedmkd_global.encoder, 0.99)
                _ema(fedmkd_target[1], fedmkd_global.projector, 0.99)

            fedmkd_global.eval()
            for c, opt in zip(clients, fedmkd_align_opts, strict=True):
                c.model.train()
                for step in range(4):
                    pids = pub_orders[step % len(pub_orders)]
                    batch = public[pids]
                    if len(batch) < 2:
                        continue
                    loss = _byol_loss(
                        c.model, fedmkd_global.encoder, fedmkd_global.projector, batch,
                        (seed * 13007 + rnd * 101 + c.index * 17 + step * 2) & 0x7FFFFFFF,
                    )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                if c.index != ledger.leader:
                    ledger.add(_state_nbytes(c.model.state_dict()), ledger.leader, c.index, 'model_down')

        rows.append(dict(
            round=rnd,
            schedule=schedule_sig,
            local_loss=float(np.mean([s['total'] for s in local_stats])),
            local_rec=float(np.mean([s['rec'] for s in local_stats])),
            traffic=ledger.snapshot(),
        ))
        if rnd in eval_rounds:
            evaluate(rnd, membership_arrays)
            if evaluations[-1]['public_diag'] is not None:
                telemetry.append(dict(round=rnd, **evaluations[-1]['public_diag']))
        elif rotating and (rnd - 1) % cs.CENTER_PERIOD == 0:
            telemetry.append(dict(
                round=rnd,
                **cs.diagnose_public_teacher(membership_arrays, last_consensus, public_truth, edges, cfg['classes']),
            ))
        if rnd == cfg['rounds'] or rnd % 25 == 0:
            print(f'{seed} {partition} {method} {rnd}/{cfg["rounds"]}', flush=True)

    nodes = ledger.node_rows()
    last_node_round = max(n['round'] for n in nodes) if nodes else 0
    final_nodes = [n for n in nodes if n['round'] == last_node_round]
    return dict(
        case=dict(seed=seed, partition=partition, method=method),
        initial=initial,
        final_encoder=model_digest([c.model.encoder for c in clients]),
        rows=rows,
        evaluations=evaluations,
        telemetry=telemetry,
        center_choices=center_choices,
        traffic=ledger.snapshot(),
        node_traffic=nodes,
        switches=ledger.switches,
        peak_node_cumulative_bytes=max((n['cumulative_total_bytes'] for n in final_nodes), default=0),
        peak_node_round_bytes=max((n['peak_round_total_bytes'] for n in final_nodes), default=0),
    )
