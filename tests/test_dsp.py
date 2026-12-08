import unittest, tempfile
from pathlib import Path
import numpy as np
from dsp import *
class DSP(unittest.TestCase):
    def setUp(self):
        self.sr=48000; t=np.arange(self.sr*2)/self.sr
        self.clean=np.column_stack([.15*np.sin(2*np.pi*167*t),.12*np.sin(2*np.pi*167*t+.2)]).astype('float32'); self.noise=np.random.default_rng(42).normal(0,.01,self.clean.shape).astype('float32'); self.x=self.clean+self.noise
    def test_null(self):
        c,n=split_from_clean(self.x,self.clean); self.assertLess(np.max(np.abs(self.x.astype('float64')-c-n)),1e-8)
    def test_mix_endpoints(self):
        c,n=split_from_clean(self.x,self.clean); np.testing.assert_array_equal(mix_stems(self.x,n,0),self.x); np.testing.assert_allclose(mix_stems(self.x,n,1),c,atol=2e-8)
    def test_compressor(self):
        y,r=compressor(self.x,self.sr); self.assertEqual(y.shape,self.x.shape); self.assertLessEqual(peak(y),.981); self.assertEqual(r['makeup_db'],24)
    def test_quiet_gain(self):
        x=self.x*.0001; y,r=compressor(x,self.sr); self.assertAlmostEqual(db(rms(y)/rms(x)),24,places=4)
    def test_resample_no_change(self):
        work=resample(self.x,self.sr,44100)*.8; c,n=restore_original_bandwidth(self.x,work,work,self.sr,44100,.8); np.testing.assert_array_equal(c,self.x); self.assertEqual(peak(n),0)
    def test_residual_resample(self):
        work=resample(self.x,self.sr,44100); c,n=restore_original_bandwidth(self.x,work,work*.9,self.sr,44100,1); self.assertEqual(c.shape,self.x.shape); self.assertGreater(rms(n),0); self.assertLess(peak(self.x.astype('float64')-c-n),1e-8)
    def test_mono(self):
        x=self.x[:,:1]; work=np.repeat(resample(x,self.sr,44100),2,axis=1); c,n=restore_original_bandwidth(x,work,work,self.sr,44100,1); self.assertEqual(c.shape,x.shape)
    def test_select_clean(self):
        np.testing.assert_array_equal(select_clean({'Dry':self.clean,'Other':self.noise}),self.clean)
        with self.assertRaises(RuntimeError): select_clean({'other':self.noise})
    def test_report(self):
        c,n=split_from_clean(self.x,self.clean); r=report(self.x,c,n,self.sr); self.assertEqual(r['channels'],2); self.assertLess(r['null_peak_dbfs'],-140)
    def test_float_wav(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.wav'; write_audio(p,self.x,self.sr); x,sr=read_audio(p); np.testing.assert_array_equal(x,self.x); self.assertEqual(sr,self.sr)
    def test_bad_output(self):
        with self.assertRaises(ValueError):split_from_clean(self.x,self.clean[:-1])
    def test_invalid_strength(self):
        with self.assertRaises(ValueError):mix_stems(self.x,self.noise,1.1)
if __name__=='__main__':unittest.main()
