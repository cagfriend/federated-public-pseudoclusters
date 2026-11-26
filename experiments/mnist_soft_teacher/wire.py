"""Exchange quantized scores using the hard-relation protocol's packet format."""

import hashlib

import numpy as np

from experiments.public_scaling.codec import (
    COMMIT, DOWN, EMPTY, UNKNOWN, UP, Message, acknowledgement, check_ack,
    decode_vector, encode_vector, validate_context,
)
from experiments.public_scaling.protocol import RelationProtocol


class ScoreProtocol(RelationProtocol):
    def __init__(self, edges, samples, classes, widths, bits):
        # Precision is preconfigured identically at all endpoints for each run.
        super().__init__(edges, samples, classes, widths, adaptive=True)
        self.maximum = (1 << bits) - 1
        self.sum_maximum = self.clients * self.maximum

    def exchange(self, scores):
        if len(scores) != self.clients:
            raise ValueError('Incorrect score vector count')
        base = self.version
        target = 0 if base == UNKNOWN else base + 1
        if target >= UNKNOWN:
            raise ValueError('Version range exhausted')

        def deliver(values, send_base, receive_base, kind, source, destination, maximum):
            context = dict(graph_id=self.graph_id, sender=source, base=base,
                           target=target, maximum=maximum, kind=kind, term=self.term)
            packet = encode_vector(values, send_base, adaptive=self.adaptive, **context)
            self.traffic.add(packet, source, destination)
            decoded, _ = decode_vector(packet, receive_base, length=self.length, **context)
            ack = acknowledgement(packet, destination)
            self.traffic.add(ack, destination, source)
            check_ack(ack, packet, sender=destination)
            return decoded

        for values in scores:
            if (values.shape != (self.length,) or values.dtype.kind != 'u'
                    or np.any(values > self.maximum)):
                raise ValueError('Invalid quantized score vector')
        proposed = [scores[0].copy()]
        for client in range(1, self.clients):
            proposed.append(deliver(scores[client], self.client_relations[client],
                                    self.server_relations[client], UP, client, 0, self.maximum))
        sums = np.sum(proposed, axis=0, dtype=np.uint32)
        if np.any(sums > self.sum_maximum):
            raise ArithmeticError('Aggregate score outside membership bounds')
        dtype = np.uint8 if self.sum_maximum <= 255 else np.uint32
        sums = sums.astype(dtype)
        received = [sums.copy()]
        for client in range(1, self.clients):
            received.append(deliver(sums, self.counts, self.client_counts[client],
                                    DOWN, 0, client, self.sum_maximum))

        digest = hashlib.sha256(sums.tobytes()).digest()[:16]
        packet = Message(COMMIT, EMPTY, 0, self.term, base, target, 0,
                         self.length, 0, self.graph_id, digest).to_bytes()
        for client, values in enumerate(received[1:], 1):
            self.traffic.add(packet, 0, client)
            commit = Message.from_bytes(packet)
            validate_context(commit, graph_id=self.graph_id, term=self.term,
                             base=base, target=target, sender=0, kind=COMMIT)
            if commit.body != hashlib.sha256(values.tobytes()).digest()[:16]:
                raise ValueError('Commit digest mismatch')
            ack = acknowledgement(packet, client)
            self.traffic.add(ack, client, 0)
            check_ack(ack, packet, sender=client)
        self.server_relations = proposed
        self.client_relations = [values.copy() for values in scores]
        self.counts, self.client_counts, self.version = sums, received, target
