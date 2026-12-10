"""Read numeric/struct/cell/string feature cubes from MAT v7 or v7.3 files."""
import numpy as np
from scipy.io import loadmat

def load_features(path,variables=None):
    try:return loadmat(path,simplify_cells=True,variable_names=variables)
    except NotImplementedError:
        import h5py
        with h5py.File(path,'r') as f:
            def read(node):
                if isinstance(node,h5py.Group):
                    keys=list(node.keys())
                    if node.name.endswith('roi_data'):
                        keys=['X_roi','subjIDs','roiNames','featNames','pctHAMD']
                    elif node.name.endswith('channel_data'):
                        keys=['X_chan','subjIDs','chanNames','featNames','pctHAMD']
                    return {k:read(node[k]) for k in keys if not k.startswith('#')}
                a=np.asarray(node)
                kind=node.attrs.get('MATLAB_class',b'')
                if kind==b'string':
                    descriptor=a.reshape(-1)
                    if descriptor.size!=6 or '#subsystem#/MCOS' not in f:
                        raise ValueError('Unsupported MATLAB string object. Export plain cellstr IDs to MAT v7.')
                    refs=np.asarray(f['#subsystem#/MCOS']).reshape(-1)
                    payload=np.asarray(f[refs[int(descriptor[4])+1]],dtype='<u8').reshape(-1)
                    if list(payload[:2])!=[1,2]:raise ValueError('Unsupported MATLAB string payload.')
                    n=int(payload[2]*payload[3]);lengths=payload[4:4+n].astype(int)
                    text=payload[4+n:].astype('<u8').tobytes().decode('utf-16le')
                    values=[];offset=0
                    for length in lengths:
                        values.append(text[offset:offset+length]);offset+=length
                    return np.array(values)
                if kind==b'char':return ''.join(chr(int(x)) for x in a.reshape(-1) if x)
                if h5py.check_dtype(ref=a.dtype) is not None:
                    return np.array([read(f[r]) for r in a.reshape(-1)],dtype=object)
                return np.transpose(a)
            keys=variables if variables else [k for k in f if not k.startswith('#')]
            return {k:read(f[k]) for k in keys if k in f}
