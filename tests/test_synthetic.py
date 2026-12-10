"""Reproducible synthetic checks; no patient inputs or expected study results."""
from pathlib import Path
import os,sys,tempfile,unittest
temporary=tempfile.TemporaryDirectory(prefix='hierarchical_model_test_')
os.environ.setdefault('NUMBA_CACHE_DIR',str(Path(temporary.name)/'cache'))
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
import numpy as np
from numba import set_num_threads
from model_io import synthetic
from pipeline import build_cache,fit
from hierarchical_engine import fit_two_level,permute_two_level

class SyntheticChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_num_threads(2)
        cls.xr,cls.xc,cls.y,cls.ids=synthetic()
        cls.cache=build_cache(cls.xr,cls.xc)
        cls.observed=fit(cls.y,cls.xr,cls.xc,cls.cache)

    def test_heldout_outcome_exclusion(self):
        # Stay on a plausible pctHAMD scale so unrelated outer folds retain
        # eligible models under the deliberately fixed lambda search range.
        changed=self.y.copy();changed[0]+=7.0
        new=fit(changed,self.xr,self.xc,self.cache)
        np.testing.assert_array_equal(new['configuration'][0,:3],self.observed['configuration'][0,:3])
        self.assertAlmostEqual(new['scores'][0],self.observed['scores'][0],places=6)
        np.testing.assert_allclose(new['inner_scores'][0,1:],self.observed['inner_scores'][0,1:],atol=1e-6,rtol=0)
        self.assertAlmostEqual(new['thresholds'][0],self.observed['thresholds'][0],places=6)

    def test_pruning_keeps_selected_model(self):
        direct=fit(self.y,self.xr,self.xc,self.cache,prune=False)
        np.testing.assert_array_equal(direct['configuration'][:,:3],self.observed['configuration'][:,:3])
        np.testing.assert_allclose(direct['scores'],self.observed['scores'],atol=1e-7,rtol=0)

    def test_permutations_repeat_entire_fit(self):
        rng=np.random.default_rng(20261121)
        ys=np.array([self.y[rng.permutation(35)] for _ in range(2)])
        batch=permute_two_level(ys,self.xr,self.xc,*self.cache)
        for k in range(2):
            separate=fit(ys[k],self.xr,self.xc,self.cache)
            np.testing.assert_allclose(batch[0][k],separate['scores'],atol=1e-7,rtol=0)
            np.testing.assert_array_equal(batch[2][k,:,:3],separate['configuration'][:,:3])
            self.assertAlmostEqual(batch[5][k],separate['classification']['Balanced_accuracy'],places=12)
        self.assertGreater(np.max(abs(batch[0][0]-self.observed['scores'])),1e-3)

if __name__=='__main__':
    try:unittest.main(verbosity=2)
    finally:temporary.cleanup()
