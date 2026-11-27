"""Serialization for ESD's dense cosine, membership and teacher messages."""

import struct
import zlib

import numpy as np


HEADER = struct.Struct('<4sIHHI')
COSINE, MEMBERSHIP, TEACHER = 1, 2, 3
RAW, DEFLATE = b'DENS', b'ZENS'
PACKED, PACKED_DEFLATE = b'PENS', b'QENS'
TEACHER_ENCODE = np.rint(15 * np.sqrt(np.arange(256) / 255)).astype(np.uint8)
TEACHER_DECODE = np.rint(255 * (np.arange(16) / 15) ** 2).astype(np.uint8)


def pack_four_bits(values):
    flat = values.ravel()
    packed = flat[::2].copy()
    packed[:len(flat) // 2] |= flat[1::2] << 4
    return packed.tobytes()


def encode_four_bits(values, kind):
    if kind == TEACHER:
        return pack_four_bits(TEACHER_ENCODE[values])
    low = values.min(axis=1).astype(np.uint16)
    span = values.max(axis=1) - low
    codes = (15 * (values - low[:, None]) + span[:, None] // 2) // np.maximum(span[:, None], 1)
    scales = np.column_stack((low, span)).astype(np.uint8)
    return scales.tobytes() + pack_four_bits(codes.astype(np.uint8))


def encode_packet(values, rnd, client, kind, packed=False):
    if packed and kind in (COSINE, TEACHER):
        payload = encode_four_bits(values, kind)
        raw_tag, deflate_tag = PACKED, PACKED_DEFLATE
    else:
        payload = values.tobytes(order='C')
        raw_tag, deflate_tag = RAW, DEFLATE
    compressed = zlib.compress(payload)
    tag, wire = (deflate_tag, compressed) if len(compressed) < len(payload) else (raw_tag, payload)
    return HEADER.pack(tag, rnd, client, kind, len(wire)) + wire


def decode_packet(packet, shape, rnd, client, kind):
    tag, wire_round, wire_client, wire_kind, size = HEADER.unpack_from(packet)
    wire = packet[HEADER.size:]
    if (wire_round, wire_client, wire_kind, size) != (rnd, client, kind, len(wire)):
        raise ValueError('Unexpected dense packet header')
    if tag not in (RAW, DEFLATE, PACKED, PACKED_DEFLATE):
        raise ValueError('Unknown dense packet codec')
    packed = tag in (PACKED, PACKED_DEFLATE)
    if packed and kind not in (COSINE, TEACHER):
        raise ValueError('Four-bit codec requires a cosine or teacher message')
    count = shape[0] * shape[1]
    scale_size = 2 * shape[0] if packed and kind == COSINE else 0
    expected = scale_size + (count + 1) // 2 if packed else count
    if tag in (DEFLATE, PACKED_DEFLATE):
        inflater = zlib.decompressobj()
        wire = inflater.decompress(wire, expected + 1)
        if not inflater.eof or inflater.unused_data:
            raise ValueError('Invalid compressed dense payload')
    if len(wire) != expected:
        raise ValueError('Unexpected decoded dense payload size')
    data = np.frombuffer(wire, dtype=np.uint8)
    if not packed:
        return data.reshape(shape).copy()
    codes = np.empty(data[scale_size:].size * 2, dtype=np.uint8)
    codes[::2] = data[scale_size:] & 15
    codes[1::2] = data[scale_size:] >> 4
    codes = codes[:count].reshape(shape)
    if kind == TEACHER:
        return TEACHER_DECODE[codes]
    low, span = data[:scale_size].reshape(-1, 2).astype(np.uint16).T
    return (low[:, None] + (codes * span[:, None] + 7) // 15).astype(np.uint8)


class DenseWire:
    def __init__(self, packed=False):
        self.packed = packed
        self.bytes_by_kind = {COSINE: 0, MEMBERSHIP: 0, TEACHER: 0}

    def __call__(self, array, rnd, client, kind):
        packet = encode_packet(array, rnd, client, kind, packed=self.packed)
        decoded = decode_packet(packet, array.shape, rnd, client, kind)
        self.bytes_by_kind[kind] += len(packet)
        return decoded, len(packet)
