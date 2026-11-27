"""Lossless serialization for ESD's dense uint8 messages."""

import struct
import zlib

import numpy as np


HEADER = struct.Struct('<4sIHHI')
RAW, DEFLATE = b'DENS', b'ZENS'


def encode_packet(values, rnd, client, kind):
    payload = values.tobytes(order='C')
    compressed = zlib.compress(payload)
    tag, wire = (DEFLATE, compressed) if len(compressed) < len(payload) else (RAW, payload)
    return HEADER.pack(tag, rnd, client, kind, len(wire)) + wire


def decode_packet(packet, shape, rnd, client, kind):
    tag, wire_round, wire_client, wire_kind, size = HEADER.unpack_from(packet)
    wire = packet[HEADER.size:]
    if (wire_round, wire_client, wire_kind, size) != (rnd, client, kind, len(wire)):
        raise ValueError('Unexpected dense packet header')
    expected = shape[0] * shape[1]
    if tag == DEFLATE:
        inflater = zlib.decompressobj()
        wire = inflater.decompress(wire, expected + 1)
        if not inflater.eof or inflater.unused_data:
            raise ValueError('Invalid compressed dense payload')
    elif tag != RAW:
        raise ValueError('Unknown dense packet codec')
    if len(wire) != expected:
        raise ValueError('Unexpected decoded dense payload size')
    return np.frombuffer(wire, dtype=np.uint8).reshape(shape).copy()


class DenseWire:
    def __init__(self):
        self.bytes_by_kind = dict.fromkeys((1, 2, 3), 0)

    def __call__(self, array, rnd, client, kind):
        packet = encode_packet(array, rnd, client, kind)
        decoded = decode_packet(packet, array.shape, rnd, client, kind)
        self.bytes_by_kind[kind] += len(packet)
        return decoded, len(packet)
