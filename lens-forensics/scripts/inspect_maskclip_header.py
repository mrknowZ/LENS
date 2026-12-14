"""Inspect tensor shapes in checkpoint metadata without reading tensor storages."""
import collections
import io
import pickle
import struct
from pathlib import Path
from argparse import Namespace


def tensor(storage, offset, size, stride, *rest):
    return tuple(size)


class Metadata(pickle.Unpickler):
    def persistent_load(self, obj):
        return None

    def find_class(self, module, name):
        if module == 'torch._utils' and name == '_rebuild_tensor_v2':
            return tensor
        if module == 'collections' and name == 'OrderedDict':
            return collections.OrderedDict
        if module == 'argparse' and name == 'Namespace':
            return Namespace
        if module == 'torch' and name.endswith('Storage'):
            return object
        raise ValueError((module, name))


def inspect(path):
    with path.open('rb') as f:
        header=f.read(30)
        n,extra=struct.unpack_from('<HH',header,26)
        name=f.read(n)
        assert name.endswith(b'data.pkl')
        f.read(extra)
        data=f.read(1000000)
    return Metadata(io.BytesIO(data)).load()


if __name__ == '__main__':
    for p in Path('data/weights/maskclip').glob('*.header'):
        d=inspect(p)
        print(p.name,vars(d['args']))
        s=d['model']
        for k in ['aggregator.vit_model.pos_embed','aggregator.text_projection.weight',
                  'prompt_learner.ctx_pos','cls_aggregator.layers.0.multihead_attn.in_proj_weight']:
            print(k,s.get(k))
        print('decoder key count',sum('mask_decoder' in k for k in s))
