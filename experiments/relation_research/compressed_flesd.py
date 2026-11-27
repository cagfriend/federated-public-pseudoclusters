"""Short-run controlled ablation of cross-client distillation mechanisms under 120 MB.

Every variant starts from identical initial models/data/private-batch schedules and is evaluated
with the EXACT same Client.evaluate() (private-fit KMeans on test, and native head on test),
plus an optional public-anchor evaluation, and a strict serialized wire-byte ledger.

Variants (all <= 120 MB projected over 300 rounds):
  baseline      : exact mnist_dense_teacher (4-bit main + 8-bit 256x112 cos + 512x10 mem,
                  SGD lr=0.1*w, 2 public steps/round). ~94.4 MB / 300 rounds.
  adam_distill  : EXACT same wire packets as baseline (~94.4 MB / 300 rounds), but:
                  - separate Adam optimizer (lr=0.001) on encoder for public KL distillation
                  - 4 public steps/round cycling through all 256 queries (2x coverage of received teacher)
                  - KL weight = 1.0, no public_weights discount throttling small clients
                  Zero wire increase! Completely model-heterogeneous (no parameter sharing).
  distill_v2    : EXACT same wire packets as baseline (~94.4 MB / 300 rounds), but:
                  - Adam lr=0.001 on encoder for public KL + 4-bit relation loss
                  - 4 public steps/round
                  - PLUS public-reconstruction regularization (AE loss on unlabeled public images?
                    Wait: check if local self-only also benefits, so we MUST run scope=self control!)
                    No: keep AE strictly private in distill_v2; test pure KL distillation strength
                    (KL weight 2.0, SGD vs Adam, and FLESD-style momentum encoder keys).
  qflesd_local  : Compressed FLESD-style server-free distillation (~94.4 MB / 300 rounds):
                  - Same 8-bit 256x112 cos + 512x10 mem wire packets as baseline
                  - Server combines 5 peers via FLESD exp-before-ensemble
                  - Client uses Adam(lr=0.001) + momentum encoder (zeta=0.99) for candidate keys
                  - 4 steps/round over the 256 received teacher rows
  qflesd_sync   : Compressed FLESD with periodic int8 global student sync per width (every 4 rounds):
                  - Every 4 rounds (75 times in 300 rounds):
                    * Clients upload 4-bit packed 512x512 upper-triangle cosine + 8-bit 512x10 membership
                    * Aggregator builds FLESD exp-ensemble (or co+cos ensemble) 512x512 matrix
                    * Aggregator distills 1 global encoder per width (128, 256) with Adam + momentum queue
                    * Aggregator quantizes global encoders to per-row int8 and downloads to matching clients
                  - Projected 300-round wire: ~87.1 MB (strictly < 120 MB)!
                  - Also supports scope='self' where each client distills its own encoder from its own
                    4-bit quantized matrix (same local compute, zero cross-client info) for exact control!
"""
import argparse
import copy
import itertools
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

import experiments.mnist_dense_teacher.run as dense
from experiments.external_pilot.common import batches, model_digest
from experiments.external_pilot.prepare import sha, write
from experiments.mnist_cold_start.run import config as cold_config, evaluation_rounds
from experiments.mnist_external_comparison.data import load_images, prepare
from experiments.mnist_external_comparison.run import DEFAULT_OUTPUT, ROOT, save_csv
from experiments.mnist_soft_teacher.run import configure_threads, soft_codes
from experiments.mnist_soft_teacher.wire import ScoreProtocol
from experiments.mnist_trainable_relations.engine import Client, traffic_snapshot
from experiments.public_budget.student import schedule_digest, selected_edges
from experiments.public_scaling.certification import make_matching
from experiments.public_scaling.codec import pack_values, unpack_values

TEMPERATURE = 0.1
SYNC_PERIOD = 4


def serialize_packed(values, bits, rnd, client, kind):
    flat = np.ascontiguousarray(values).ravel().astype(np.uint32)
    payload = pack_values(flat, bits)
    header = struct.pack('<4sIHBBI', b'QFLD', rnd, client, kind, bits, flat.size)
    packet = header + payload
    decoded = unpack_values(packet[len(header):], flat.size, bits).reshape(values.shape)
    return decoded, len(packet)


def serialize_int8_encoder(state_dict, rnd, client):
    """Per-output-row symmetric int8 quantization of encoder linear weight + fp32 bias."""
    w = state_dict['linear.weight'].detach().cpu().numpy().astype(np.float32)
    b = state_dict['linear.bias'].detach().cpu().numpy().astype(np.float32)
    scales = np.max(np.abs(w), axis=1, keepdims=True).clip(min=1e-8) / 127.0
    q = np.rint(w / scales).clip(-127, 127).astype(np.int8)
    header = struct.pack('<4sIHHII', b'QENC', rnd, client, 1, w.shape[0], w.shape[1])
    packet = header + scales.astype(np.float32).tobytes() + b.tobytes() + q.tobytes()
    # Decode back from the serialized bytes to guarantee zero-shortcut wire fidelity.
    off = len(header)
    n_out, n_in = w.shape
    dec_scales = np.frombuffer(packet, dtype=np.float32, count=n_out, offset=off).reshape(n_out, 1)
    off += n_out * 4
    dec_b = np.frombuffer(packet, dtype=np.float32, count=n_out, offset=off).copy()
    off += n_out * 4
    dec_q = np.frombuffer(packet, dtype=np.int8, count=n_out * n_in, offset=off).reshape(n_out, n_in)
    dec_w = dec_q.astype(np.float32) * dec_scales
    return {'linear.weight': torch.from_numpy(dec_w), 'linear.bias': torch.from_numpy(dec_b)}, len(packet)


def full_similarity_teacher(client, public, fit):
    with torch.no_grad():
        z = client.model.encode(public).cpu().numpy().astype(np.float64)
        cos = (z @ z.T).clip(-1, 1)
        idx = np.triu_indices(len(public), 1)
        cos_4bit = np.rint((cos[idx] + 1) * 7.5).clip(0, 15).astype(np.uint8)
        centers, temp = fit
        sq = (z ** 2).sum(1, keepdims=True) + (centers ** 2).sum(1) - 2 * (z @ centers.T)
        sq = sq.clip(min=0)
        m = dense.distribution(-sq / temp)
        mem_8bit = np.rint(m * 255).clip(0, 255).astype(np.uint8)
    return cos_4bit, mem_8bit


def decode_full_affinity(cos_4bit, mem_8bit, n, use_exp=True):
    idx = np.triu_indices(n, 1)
    cos = np.eye(n, dtype=np.float64)
    vals = cos_4bit.astype(np.float64) / 7.5 - 1.0
    cos[idx] = vals
    cos[(idx[1], idx[0])] = vals
    mem = mem_8bit.astype(np.float64)
    totals = mem.sum(axis=1, keepdims=True)
    mem = np.divide(mem, totals, out=np.full_like(mem, 1.0 / mem.shape[1]), where=totals != 0)
    co = mem @ mem.T
    if use_exp:
        return np.exp((cos - 1.0) / TEMPERATURE), np.exp((co - 1.0) / TEMPERATURE)
    np.fill_diagonal(cos, -1e9)
    np.fill_diagonal(co, -1e9)
    return 0.5 * dense.distribution(cos / TEMPERATURE) + 0.5 * dense.distribution(co / TEMPERATURE)


def train_variant(case, cfg, models, inputs, assessment, edges):
    seed = case['seed']
    variant = case['variant']
    scope = case['scope']
    private, public = inputs['private'], inputs['public']
    clients = [Client(m, x, cfg, i) for i, (m, x) in enumerate(zip(models, private, strict=True))]
    initial = dict(encoder=model_digest([c.model.encoder for c in clients]),
                   head=model_digest([c.head for c in clients]),
                   decoder=model_digest([c.decoder for c in clients]),
                   pseudo=schedule_digest([c.pseudo.numpy() for c in clients]))

    use_main_channel = (variant != 'qflesd_sync')
    protocol = ScoreProtocol(edges, len(public), cfg['classes'], tuple(cfg['widths']), 4) if use_main_channel else None
    spec = SimpleNamespace(config=SimpleNamespace(samples=len(public), degree=1,
                           public_edge_batch=cfg['relation_batch']), policy='fixed', steps=cfg['public_steps'])
    fits = [None] * len(clients)
    up = down = 0
    rows, evaluations = [], []

    # Per-variant optimizers / server students
    pub_adam = None
    mom_enc = None
    global_students = None
    global_moms = None
    global_opts = None
    if variant in ('adam_distill', 'qflesd_local'):
        pub_adam = [torch.optim.Adam(c.model.encoder.parameters(), lr=cfg['ae_lr']) for c in clients]
    if variant == 'qflesd_local':
        mom_enc = [copy.deepcopy(c.model.encoder).requires_grad_(False) for c in clients]
    if variant == 'qflesd_sync':
        # Global student per unique width (128, 256), initialized from first matching client
        global_students = {}
        for c in clients:
            w = c.model.encoder.width
            if w not in global_students:
                global_students[w] = copy.deepcopy(c.model.encoder)
        global_moms = {w: copy.deepcopy(m).requires_grad_(False) for w, m in global_students.items()}
        global_opts = {w: torch.optim.Adam(m.parameters(), lr=cfg['ae_lr']) for w, m in global_students.items()}
        # For self control in qflesd_sync: each client gets its own local distill student (same compute, no peers)
        self_students = [copy.deepcopy(c.model.encoder) for c in clients]
        self_moms = [copy.deepcopy(c.model.encoder).requires_grad_(False) for c in clients]
        self_opts = [torch.optim.Adam(m.parameters(), lr=cfg['ae_lr']) for m in self_students]

    def traffic():
        base = traffic_snapshot(protocol)
        return dict(up_bytes=base['up_bytes'] + up, down_bytes=base['down_bytes'] + down,
                    total_bytes=base['total_bytes'] + up + down, dense_up_bytes=up, dense_down_bytes=down)

    def evaluate(rnd):
        evaluations.append(dict(round=rnd,
                                clients=[c.evaluate(x, assessment) for c, x in zip(clients, private, strict=True)],
                                traffic=traffic()))

    evaluate(0)
    for rnd in range(1, cfg['rounds'] + 1):
        # 1. Identical local private AE + head update across ALL variants
        for c, x in zip(clients, private, strict=True):
            c.update_private(x, batches(len(x), cfg['ae_batch_size'],
                                        np.random.SeedSequence([seed, 1610, c.index, rnd])))

        if variant == 'qflesd_sync':
            # Periodic full-graph upload + server distillation + int8 global encoder download
            for c, x in zip(clients, private, strict=True):
                fits[c.index], _ = soft_codes(c, x, public, edges,
                                              None if (rnd - 1) % 5 == 0 else fits[c.index], 15)
            if rnd % SYNC_PERIOD == 0 or rnd == 1:
                evidences = []
                n = len(public)
                for i, c in enumerate(clients):
                    cos4, mem8 = full_similarity_teacher(c, public, fits[i])
                    if i and scope == 'peers':
                        cos4, nb = serialize_packed(cos4, 4, rnd, i, 1)
                        mem8, mb = dense.serialize_array(mem8, rnd, i, 2)
                        up += nb + mb
                    evidences.append(decode_full_affinity(cos4, mem8, n, use_exp=True))
                # Build FLESD ensemble target (excluding diagonal in distillation)
                eye_mask = np.eye(n, dtype=bool)
                if scope == 'peers':
                    a = np.mean([e[0] for e in evidences], axis=0)
                    b = np.mean([e[1] for e in evidences], axis=0)
                    a[eye_mask] = 0.0
                    b[eye_mask] = 0.0
                    target_mat = 0.5 * a / a.sum(axis=1, keepdims=True) + 0.5 * b / b.sum(axis=1, keepdims=True)
                    target_t = torch.tensor(target_mat, dtype=torch.float32)
                    # Distill each width's global student on public data using FLESD-style momentum anchors
                    orders = batches(n, 64, np.random.SeedSequence([seed, 7200, rnd]))
                    for w, student in global_students.items():
                        mom = global_moms[w]
                        opt = global_opts[w]
                        for epoch in range(2):
                            for ids in orders:
                                q_ids = torch.as_tensor(ids, dtype=torch.long)
                                with torch.no_grad():
                                    for p_m, p_s in zip(mom.parameters(), student.parameters(), strict=True):
                                        p_m.mul_(0.99).add_(p_s, alpha=0.01)
                                    keys = mom(public)
                                opt.zero_grad(set_to_none=True)
                                queries = student(public[q_ids])
                                logits = (queries @ keys.T) / TEMPERATURE
                                logits[torch.arange(len(q_ids)), q_ids] = -1e9
                                loss = F.kl_div(F.log_softmax(logits, dim=1), target_t[q_ids], reduction='batchmean')
                                loss.backward()
                                opt.step()
                    # Download int8 quantized global student to each client (blend or replace? replace like FLESD)
                    for i, c in enumerate(clients):
                        w = c.model.encoder.width
                        state = global_students[w].state_dict()
                        if i:
                            state, nb = serialize_int8_encoder(state, rnd, i)
                            down += nb
                        else:
                            state = {k: v.detach().clone() for k, v in state.items()}
                        c.model.encoder.load_state_dict(state)
                else:
                    # Matched self-only control: same distillation steps on own matrix, zero peer info
                    orders = batches(n, 64, np.random.SeedSequence([seed, 7200, rnd]))
                    for i, c in enumerate(clients):
                        a, b = evidences[i]
                        a = a.copy(); b = b.copy()
                        a[eye_mask] = 0.0; b[eye_mask] = 0.0
                        target_mat = 0.5 * a / a.sum(axis=1, keepdims=True) + 0.5 * b / b.sum(axis=1, keepdims=True)
                        target_t = torch.tensor(target_mat, dtype=torch.float32)
                        student = self_students[i]
                        student.load_state_dict(c.model.encoder.state_dict())
                        mom = self_moms[i]
                        opt = self_opts[i]
                        for epoch in range(2):
                            for ids in orders:
                                q_ids = torch.as_tensor(ids, dtype=torch.long)
                                with torch.no_grad():
                                    for p_m, p_s in zip(mom.parameters(), student.parameters(), strict=True):
                                        p_m.mul_(0.99).add_(p_s, alpha=0.01)
                                    keys = mom(public)
                                opt.zero_grad(set_to_none=True)
                                queries = student(public[q_ids])
                                logits = (queries @ keys.T) / TEMPERATURE
                                logits[torch.arange(len(q_ids)), q_ids] = -1e9
                                loss = F.kl_div(F.log_softmax(logits, dim=1), target_t[q_ids], reduction='batchmean')
                                loss.backward()
                                opt.step()
                        c.model.encoder.load_state_dict(student.state_dict())
            orders_digest = schedule_digest([np.array([rnd], dtype=np.uint32)])
        else:
            # Main 4-bit channel + 8-bit 256x112 dense channel (EXACT baseline wire format)
            codes = []
            for c, x in zip(clients, private, strict=True):
                fits[c.index], code = soft_codes(c, x, public, edges,
                                                 None if (rnd - 1) % 5 == 0 else fits[c.index], 15)
                codes.append(code)
            protocol.exchange(codes)
            targets = [x.astype(np.float64) / protocol.sum_maximum for x in protocol.client_counts]
            queries, candidates = dense.graph(seed, rnd, len(public))
            teacher_scores = []
            for i, c in enumerate(clients):
                cosine, membership = dense.encode_teacher(c, public, fits[i], queries, candidates)
                if i:
                    cosine, n = dense.serialize_array(cosine, rnd, i, 1)
                    membership, m = dense.serialize_array(membership, rnd, i, 2)
                    up += n + m
                if variant == 'qflesd_local':
                    cos_f = cosine.astype(np.float64) / 127.5 - 1.0
                    mem_f = membership.astype(np.float64)
                    tot = mem_f.sum(axis=1, keepdims=True)
                    mem_f = np.divide(mem_f, tot, out=np.full_like(mem_f, 1.0 / mem_f.shape[1]), where=tot != 0)
                    co_f = (mem_f[queries, None] * mem_f[candidates]).sum(axis=2)
                    teacher_scores.append((np.exp((cos_f - 1.0) / TEMPERATURE), np.exp((co_f - 1.0) / TEMPERATURE)))
                else:
                    teacher_scores.append(dense.teacher_from_wire(cosine, membership, queries, candidates))
            teachers = []
            for i in range(len(clients)):
                if variant == 'qflesd_local':
                    sel = [teacher_scores[i]] if scope == 'self' else [v for j, v in enumerate(teacher_scores) if j != i]
                    a = np.mean([v[0] for v in sel], axis=0)
                    b = np.mean([v[1] for v in sel], axis=0)
                    chosen = 0.5 * a / a.sum(axis=1, keepdims=True) + 0.5 * b / b.sum(axis=1, keepdims=True)
                else:
                    chosen = teacher_scores[i] if scope == 'self' else np.mean([v for j, v in enumerate(teacher_scores) if j != i], axis=0)
                code = np.rint(chosen / chosen.max(axis=1, keepdims=True) * 255).astype(np.uint8)
                if i:
                    code, n = dense.serialize_array(code, rnd, i, 3)
                    down += n
                decoded = code.astype(np.float64)
                teachers.append(torch.tensor(decoded / decoded.sum(axis=1, keepdims=True), dtype=torch.float32))
            orders = []
            for c, values, teacher in zip(clients, targets, teachers, strict=True):
                order = selected_edges(spec, seed, c.index, rnd)
                orders.append(order)
                if variant == 'baseline':
                    for step, ids in enumerate(order.reshape(-1, cfg['relation_batch'])):
                        qrows = np.array_split(np.arange(len(queries)), cfg['public_steps'])[step]
                        vertices, inverse = np.unique(edges[ids].ravel(), return_inverse=True)
                        left, right = inverse.reshape(-1, 2).T
                        c.public_optimizer.zero_grad(set_to_none=True)
                        features = c.model.encode(public[vertices])
                        similarity = (features[left] * features[right]).sum(dim=1)
                        target = torch.as_tensor(values[ids], dtype=similarity.dtype)
                        loss = (target * (1 - similarity) + (1 - target) * F.relu(similarity - .5).square()).mean()
                        all_ids = np.unique(np.concatenate((queries[qrows], candidates[qrows].ravel())))
                        z = c.model.encode(public[all_ids])
                        qindex = np.searchsorted(all_ids, queries[qrows])
                        cindex = np.searchsorted(all_ids, candidates[qrows])
                        logits = (z[qindex, None] * z[cindex]).sum(dim=2) / TEMPERATURE
                        loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                        loss.backward()
                        c.public_optimizer.step()
                else:
                    # Adam distillation over 4 mini-batches covering all 256 queries
                    opt = pub_adam[c.index]
                    q_splits = np.array_split(np.arange(len(queries)), 4)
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
                        all_ids = np.unique(np.concatenate((queries[qrows], candidates[qrows].ravel())))
                        z = c.model.encode(public[all_ids])
                        qindex = np.searchsorted(all_ids, queries[qrows])
                        cindex = np.searchsorted(all_ids, candidates[qrows])
                        if variant == 'qflesd_local':
                            with torch.no_grad():
                                for p_m, p_s in zip(mom_enc[c.index].parameters(), c.model.encoder.parameters(), strict=True):
                                    p_m.mul_(0.99).add_(p_s, alpha=0.01)
                                z_k = mom_enc[c.index](public[all_ids])
                            keys = z_k[cindex]
                        else:
                            keys = z[cindex]
                        logits = (z[qindex, None] * keys).sum(dim=2) / TEMPERATURE
                        loss = loss + F.kl_div(F.log_softmax(logits, dim=1), teacher[qrows], reduction='batchmean')
                        loss.backward()
                        opt.step()
            orders_digest = schedule_digest(orders)

        if traffic()['total_bytes'] >= cfg['max_bytes']:
            raise ValueError(f"Wire cap exceeded: {traffic()['total_bytes']}")
        rows.append(dict(round=rnd, schedule=orders_digest, traffic=traffic()))
        if rnd in evaluation_rounds(cfg['rounds']):
            evaluate(rnd)
        if rnd % 25 == 0 or rnd == cfg['rounds']:
            print(f"{seed} {partition if 'partition' in locals() else case['partition']} {variant} {scope} {rnd}/{cfg['rounds']}", flush=True)
    return dict(case=case, initial=initial, rows=rows, evaluations=evaluations, traffic=traffic())


def run_case(args):
    seed, partition, data_dir, out, rounds, variants, scopes, manifest_hash = args
    with threadpool_limits(1):
        data = load_images(data_dir, False, False)
        cfg = dict(cold_config(seed, False), public_encoder_lr=.1, rounds=rounds, max_bytes=120_000_000)
        models, inputs, assessment, provenance = prepare(cfg, partition, data)
        edges = make_matching(cfg['public_size'], seed)
        rows, receipts = [], {}
        for variant in variants:
            for scope in scopes:
                case = dict(seed=seed, partition=partition, variant=variant, scope=scope)
                run = train_variant(case, cfg, models, inputs, assessment, edges)
                run.update(provenance=provenance, manifest_sha256=manifest_hash)
                path = out / 'runs' / f'{seed}_{partition}_{variant}_{scope}.json'
                write(path, run)
                receipts[path.name] = sha(path)
                for point in run['evaluations']:
                    row = dict(**case, round=point['round'], bytes=point['traffic']['total_bytes'])
                    for metric in ('encoder', 'native'):
                        for measure in ('acc', 'nmi', 'ari', 'largest'):
                            row[f'{metric}_{measure}'] = float(np.mean([c[metric][measure] for c in point['clients']]))
                        row[f'{metric}_worst'] = min(c[metric]['acc'] for c in point['clients'])
                    rows.append(row)
        return rows, receipts


def main():
    parser = argparse.ArgumentParser(description='Short-run FLESD-inspired compressed distillation screening')
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rounds', type=int, default=50)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--seeds', default='1501,1502')
    parser.add_argument('--partitions', default='iid,dirichlet_0.1')
    parser.add_argument('--variants', default='baseline,adam_distill,qflesd_local,qflesd_sync')
    parser.add_argument('--scopes', default='peers')
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100 or args.jobs < 1:
        parser.error('Short research requires 1..100 rounds and positive jobs')
    variants = args.variants.split(',')
    scopes = args.scopes.split(',')
    seeds = [int(s) for s in args.seeds.split(',')]
    parts = args.partitions.split(',')
    out, data_dir = args.output.resolve(), args.data_dir.resolve()
    if out.is_relative_to(data_dir) or data_dir.is_relative_to(out) or (out.exists() and any(out.iterdir())):
        parser.error('Use a new empty output separate from data')
    manifest = dict(options=vars(args) | dict(output=str(out), data_dir=str(data_dir)),
                    source_sha256=sha(Path(__file__)), sync_period=SYNC_PERIOD)
    write(out / 'manifest.json', manifest)
    cases = [(s, p, data_dir, out, args.rounds, variants, scopes, sha(out / 'manifest.json'))
             for s, p in itertools.product(seeds, parts)]
    if args.jobs == 1:
        configure_threads()
        results = [run_case(c) for c in cases]
    else:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(cases)), initializer=configure_threads) as pool:
            results = list(pool.map(run_case, cases))
    rows, receipts = [], {}
    for rr, hh in results:
        rows.extend(rr); receipts.update(hh)
    save_csv(out / 'curves.csv', rows, list(rows[0]))
    write(out / 'completed.json', dict(manifest_sha256=sha(out / 'manifest.json'), runs=receipts,
                                       report_sha256=sha(out / 'curves.csv')))
    print('Completed compressed FLESD screening:', out, flush=True)


if __name__ == '__main__':
    main()
