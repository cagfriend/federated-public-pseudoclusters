"""Compact lossless application messages for the three external comparisons."""

import copy
import json
import struct

import numpy as np
import torch

from experiments.external_pilot.common import Wire, batches


class CompactWire(Wire):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layouts = {}
        self.triangle = np.triu_indices(config['public_size'])

    def kernel_ids(self, tag):
        round_number = int(tag[1:tag.index(':')])
        cfg = self.config
        for step in range(cfg['public_steps']):
            groups = batches(cfg['public_size'], cfg['public_batch'], cfg['seed'] + round_number * 4099 + step)
            yield groups[step % len(groups)]

    def _roundtrip(self, value, src, dst, tag):
        if src == dst:
            return copy.deepcopy(value)

        is_state = isinstance(value, dict)
        tensors = value if is_state else {'value': value}
        arrays = {name: tensor.contiguous().numpy() for name, tensor in tensors.items()}
        layout, blocks = 'raw', arrays
        if tag.endswith(':target'):
            layout = 'kernel_blocks'
            blocks = {str(i): arrays['value'][np.ix_(ids, ids)] for i, ids in enumerate(self.kernel_ids(tag))}
        elif tag.startswith('flesd_similarity_'):
            matrix = arrays['value']
            if np.array_equal(matrix.view(np.uint32), matrix.T.view(np.uint32)):
                layout, blocks = 'triangle', {'value': matrix[self.triangle]}
            else:
                layout = 'asymmetric_raw'

        header = json.dumps([src, dst, tag, is_state, layout,
                             [(name, block.dtype.str, block.shape) for name, block in blocks.items()]],
                            separators=(',', ':')).encode('utf-8')
        packet = struct.pack('<I', len(header)) + header + b''.join(block.tobytes() for block in blocks.values())
        size, = struct.unpack_from('<I', packet)
        got_src, got_dst, got_tag, got_state, got_layout, fields = json.loads(packet[4:4+size])
        if (got_src, got_dst, got_tag, got_state, got_layout) != (src, dst, tag, is_state, layout):
            raise ValueError('Changed message context')
        decoded = {}
        offset = 4 + size
        for name, dtype, shape in fields:
            items = int(np.prod(shape))
            decoded[name] = np.frombuffer(packet, dtype, items, offset).copy().reshape(shape)
            offset += items * np.dtype(dtype).itemsize
        if offset != len(packet):
            raise ValueError('Incorrect packet length')

        public_size = self.config['public_size']
        if got_layout == 'kernel_blocks':
            matrix = np.zeros((public_size, public_size), dtype=decoded['0'].dtype)
            for i, ids in enumerate(self.kernel_ids(got_tag)):
                matrix[np.ix_(ids, ids)] = decoded[str(i)]
            for ids in self.kernel_ids(tag):
                region = np.ix_(ids, ids)
                if matrix[region].tobytes() != arrays['value'][region].tobytes():
                    raise ValueError('Changed CKA submatrix')
            decoded = {'value': matrix}
        elif got_layout == 'triangle':
            rows, cols = self.triangle
            matrix = np.empty((public_size, public_size), dtype=decoded['value'].dtype)
            matrix[rows, cols] = decoded['value']
            matrix[cols, rows] = decoded['value']
            decoded = {'value': matrix}

        if got_layout != 'kernel_blocks' and any(
            decoded[name].tobytes() != array.tobytes() for name, array in arrays.items()
        ):
            raise ValueError('Changed tensor contents')

        self.total += len(packet)
        self.up += len(packet) if dst == 0 else 0
        self.down += len(packet) if dst != 0 else 0
        self.messages += 1
        self.layouts[layout] = self.layouts.get(layout, 0) + 1
        result = {name: torch.from_numpy(block) for name, block in decoded.items()}
        return result if got_state else result['value']
