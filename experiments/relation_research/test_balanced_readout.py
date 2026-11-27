"""Static extraction tests for balanced public clustering and readout math."""
import ast
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import spectral_embedding
from scipy.optimize import linear_sum_assignment


def functions():
    p=Path(__file__).with_name('balanced_prototypes.py')
    tree=ast.parse(p.read_text(encoding='utf-8'))
    names={'balanced_partition','balanced_spectral','prototype_predict','neighbor_predict'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    namespace=dict(np=np,KMeans=KMeans,spectral_embedding=spectral_embedding,linear_sum_assignment=linear_sum_assignment)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),namespace)
    return namespace


def test_balanced_public_counts():
    f=functions();rng=np.random.default_rng(3)
    x=rng.normal(size=(32,4))
    labels=f['balanced_partition'](x,3,7)
    np.testing.assert_array_equal(np.bincount(labels),[11,11,10])


def test_euclidean_is_linear_head():
    f=functions();rng=np.random.default_rng(4)
    x=rng.normal(size=(24,5));test=rng.normal(size=(7,5));labels=np.tile([2,7,9],8)
    prediction=f['prototype_predict'](x,test,labels,False)
    centers=np.stack([x[labels==k].mean(axis=0) for k in [2,7,9]])
    scores=2*test@centers.T-(centers**2).sum(axis=1)
    np.testing.assert_array_equal(prediction,np.array([2,7,9])[scores.argmax(axis=1)])


def test_neighbor_label_ids_are_local_and_permutation_equivariant():
    f=functions();rng=np.random.default_rng(5)
    x=rng.normal(size=(30,4));x/=np.linalg.norm(x,axis=1,keepdims=True)
    labels=np.tile([0,1,2],10);test=x[:6]
    p=f['neighbor_predict'](x,test,labels,8)
    mapping=np.array([7,2,9]);mapped=f['neighbor_predict'](x,test,mapping[labels],8)
    np.testing.assert_array_equal(mapped,mapping[p])
