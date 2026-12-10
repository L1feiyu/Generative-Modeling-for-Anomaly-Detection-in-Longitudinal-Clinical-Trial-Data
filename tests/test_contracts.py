import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from longad import Detector,make_cohort
from longad.models import TDVAE
from longad.core import seed
from longad.experiment import make_cases
class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=make_cohort(11,sizes={'train':48,'validation':24,'calibration':39,'test':40})
    def fit(self,kind):
        c=self.c;return Detector(kind,budget=2,draws=8).fit(c['train'],c['validation'],c['train_id'],c['validation_id'])
    def test_neural_and_classical_roundtrip(self):
        for kind in ['hvar','tdvae','tabddpm','ddpm','mahalanobis','isolation_forest','lof']:
            with self.subTest(kind=kind):
                m=self.fit(kind).calibrate(self.c['calibration'],self.c['calibration_id']);r=m.evaluate(self.c['test'],self.c['test_id']);self.assertTrue(np.isfinite(r['scores']).all())
                for i,s in enumerate(r['scores']):self.assertEqual(r['pvalues'][i],(1+np.count_nonzero(m.cal>=s))/(len(m.cal)+1))
                with tempfile.TemporaryDirectory() as t:
                    m.save(Path(t)/'checkpoint');clone=Detector.load(Path(t)/'checkpoint');np.testing.assert_allclose(r['scores'],clone.evaluate(self.c['test'],self.c['test_id'])['scores'],rtol=1e-6,atol=1e-6)
                rev=m.evaluate(self.c['test'][::-1].copy(),self.c['test_id'][::-1]);np.testing.assert_allclose(r['scores'],rev['scores'][::-1],rtol=1e-5,atol=1e-5)
    def test_role_leakage_and_stale_calibration(self):
        c=self.c;m=self.fit('hvar')
        with self.assertRaises(ValueError):m.calibrate(c['validation'],c['validation_id'])
        m.calibrate(c['calibration'],c['calibration_id'])
        with self.assertRaises(ValueError):m.evaluate(c['calibration'],c['calibration_id'])
        m.draws=16
        with self.assertRaises(ValueError):m.evaluate(c['test'],c['test_id'])
    def test_target_exclusion_missingness_and_training_scaler(self):
        c=self.c
        for kind in ['hvar','tdvae']:
            m=self.fit(kind);x=c['test'].copy();prediction=m.scores(x)['prediction'];x[:,4,0]+=20
            np.testing.assert_array_equal(prediction,m.scores(x)['prediction'])
            with self.assertRaises(ValueError):m.predict_history(x)
            x[:,4]=np.nan;self.assertFalse(m.scores(x)['eligible'].any());self.assertTrue(np.isnan(m.scores(x)['scores']).all())
            x=c['test'].copy();x[:,:4]=np.nan;self.assertFalse(m.scores(x)['eligible'].any())
            np.testing.assert_allclose(m.mean,c['train'].astype(float).mean((0,1)),rtol=0,atol=1e-12)
    def test_injections_change_only_current_targets(self):
        for case in make_cases(self.c,prevalence=.1).values():
            np.testing.assert_array_equal(case['x'][:,:4],self.c['test'][:,:4]);self.assertEqual(int(case['labels'].sum()),4);self.assertEqual(int(case['cell_mask'].sum()),4)
    def test_td_math_and_causality(self):
        seed(4);m=TDVAE();x=torch.randn(8,5,3);mask=torch.ones_like(x,dtype=torch.bool);loss,parts=m.pair_loss(x,mask,1,4);torch.testing.assert_close(loss,parts.sum());loss.backward();self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        b=m.beliefs(x,mask);x[:,3:]+=100;torch.testing.assert_close(b[:,:3],m.beliefs(x,mask)[:,:3],rtol=0,atol=0)
    def test_tabddpm_missing_history_abstains(self):
        m=self.fit('tabddpm');x=self.c['test'].copy();x[:,1,0]=np.nan;self.assertFalse(m.scores(x)['eligible'].any())
if __name__=='__main__':unittest.main()
