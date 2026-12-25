import contextlib,copy,hashlib,io,json,math,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pyedflib
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'gui_release' if (root/'gui_release').is_dir() else root))
import neoant_gui_backend as b
import neoant_gui_v12 as gui


def default_job():
    return dict(recording_type='current_v11',settings={'C':26.0,'min_spike_duration_ms':20.0,
        'max_spike_duration_ms':200.0,'min_spike_amplitude_baseline':1.5,
        'bandpass_low_hz':2.0,'bandpass_high_hz':200.0,'apply_bandpass_filter':True},
        notch=None,channel_name='EEG1',qc_examples=False,custom_events=[],
        sampling=dict(source_mode='edf',source_hz=1000,analysis_mode='legacy_1000',analysis_hz=1000),
        baseline=dict(mode='legacy',window_sec=30,analysis_sec=20,percentile=90,update_sec=5,
                      min_clean_sec=30,initial_search_sec=300,initial_target_sec=60))


def make_edf(path):
    rng=np.random.default_rng(23)
    t=np.arange(250*60)/250;u=np.arange(500*60)/500
    eeg=10*np.sin(2*np.pi*5*t)+rng.normal(0,1,len(t))
    for peak in (15,30,45):eeg+=70*np.exp(-.5*((t-peak)/.025)**2)
    eeg2=12*np.sin(2*np.pi*8*u)+rng.normal(0,1,len(u))
    hs=[dict(label=name,dimension='uV',sample_frequency=fs,physical_min=-1000,physical_max=1000,
             digital_min=-32768,digital_max=32767,transducer='',prefilter='')
        for name,fs in [('EEG1',250),('EEG2',500)]]
    with pyedflib.EdfWriter(str(path),2,file_type=pyedflib.FILETYPE_EDFPLUS) as f:
        f.setSignalHeaders(hs);f.writeSamples([eeg,eeg2])


class AcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.path=Path(cls.temp.name)/'mixed.edf';make_edf(cls.path)
    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_selected_channel_actual_header_rate(self):
        meta=b.channel_metadata(self.path,'EEG1');self.assertEqual(meta['fs_hz'],250)
        self.assertEqual(meta['combined_fs_hz'],500);self.assertEqual(meta['n_samples'],15000)
        self.assertEqual(b.channel_metadata(self.path,'EEG2')['fs_hz'],500)

    def test_default_settings_and_loader_unchanged(self):
        job=default_job();engine,c=gui.configure_detector(job)
        self.assertFalse(engine._gui_advanced)
        self.assertEqual((c.C,c.fs,c.target_fs,c.baseline_window_sec,c.baseline_analysis_sec),(26,1000,1000,30,20))
        self.assertTrue(c.remove_outliers)
        self.assertEqual(engine.load_edf_file.__module__,engine.__name__)
        self.assertEqual(hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest(),
                         'e68264b8796379e306da3509a6949ca648d1421f2c02c7b4d427acb88171a546')

    def test_manual_target_resamples_without_retiming(self):
        job=default_job();job['sampling'].update(analysis_mode='manual',analysis_hz=1000)
        x,fs,meta=b.read_selected_samples(self.path,job)
        self.assertEqual(fs,1000);self.assertEqual(len(x),60000);self.assertEqual(meta['actual_duration_sec'],60)
        self.assertLess(np.max(np.abs(x)),200e-6)

    def test_manual_source_changes_time_scale_explicitly(self):
        job=default_job();job['sampling'].update(source_mode='manual',source_hz=500,analysis_mode='manual',analysis_hz=1000)
        x,fs,meta=b.read_selected_samples(self.path,job)
        self.assertEqual(len(x),30000);self.assertEqual(meta['actual_duration_sec'],30)
        self.assertEqual(meta['fs_hz'],250);self.assertEqual(meta['source_fs_hz'],500)

    def test_native_mode_preserves_selected_samples(self):
        job=default_job();job['sampling']['analysis_mode']='native'
        x,fs,meta=b.read_selected_samples(self.path,job)
        self.assertEqual(fs,250);self.assertEqual(len(x),15000)
        self.assertEqual(meta['actual_duration_sec'],60)

    def test_fractional_manual_source_has_no_integer_truncation(self):
        job=default_job();job['sampling'].update(source_mode='manual',source_hz=250.5,analysis_mode='native')
        x,fs,meta=b.read_selected_samples(self.path,job)
        self.assertEqual(fs,250.5);self.assertEqual(len(x),15000)
        self.assertAlmostEqual(meta['actual_duration_sec'],15000/250.5)

    def test_native_low_rate_invalid_band_has_clear_error(self):
        job=default_job();job['sampling']['analysis_mode']='native'
        engine,c=gui.configure_detector(job)
        with self.assertRaisesRegex(ValueError,'не помещается'):
            b.configure_file_sampling(engine,c,job,self.path)

    def test_legacy_baseline_window_edits_do_not_switch_engine(self):
        job=default_job();job['baseline'].update(window_sec=45,analysis_sec=25)
        engine,c=gui.configure_detector(job)
        self.assertFalse(engine._gui_advanced);self.assertEqual((c.baseline_window_sec,c.baseline_analysis_sec),(45,25))
        self.assertEqual(c.C,26)

    def test_bad_baseline_cannot_be_applied(self):
        job=default_job();job['baseline'].update(window_sec=10,analysis_sec=20)
        with self.assertRaises(ValueError):b.validate_acquisition(job)
        job['baseline'].update(mode='adaptive',window_sec=60,min_clean_sec=70)
        with self.assertRaises(ValueError):b.validate_acquisition(job)

    def test_automatic_sampling_policies_validated(self):
        job=default_job()
        for value in (0,-1,float('nan'),float('inf')):
            job['sampling'].update(source_mode='manual',source_hz=value)
            with self.assertRaises(ValueError):b.validate_acquisition(job)

    def test_adaptive_window_requires_explicit_selection(self):
        job=default_job();job['baseline'].update(mode='adaptive',window_sec=60)
        engine,c=gui.configure_detector(job)
        self.assertTrue(engine._gui_advanced);self.assertEqual(c.C,26)
        self.assertEqual(c.neo_min_crossing_ms,20);self.assertEqual(c.baseline_window_sec,60)
        self.assertIsNone(c.mains_frequency_hz)

    def test_notch_is_not_added_by_switching_background(self):
        job=default_job();job['baseline'].update(mode='adaptive',window_sec=60)
        engine,c=gui.configure_detector(job);self.assertIsNone(c.mains_frequency_hz)

    def test_type_profile_explicitly_changes_profile(self):
        settings,baseline,sampling=b.suggested_settings('scalp_eeg_human')
        settings.pop('min_spike_duration_ms',None);settings.pop('max_spike_duration_ms',None)
        job=default_job();job.update(recording_type='scalp_eeg_human',settings=settings,baseline=baseline,sampling=sampling)
        engine,c=gui.configure_detector(job)
        self.assertTrue(engine._gui_advanced);self.assertEqual(c.profile,'scalp_eeg_human')
        self.assertFalse(c.event_classification_enabled)

    def test_preview_matches_sampling_plan(self):
        job=default_job();job['sampling'].update(source_mode='manual',source_hz=500,analysis_mode='manual',analysis_hz=1000)
        job.update(file=str(self.path),start_sec=10,duration_sec=5,candidates=[26])
        engine,c=gui.configure_detector(job)
        with contextlib.redirect_stdout(io.StringIO()):payload=b.create_preview(engine,c,job,gui.resolve_channel)
        self.assertEqual(payload['fs'],1000);self.assertEqual(len(payload['raw']),5000)
        self.assertEqual(payload['time'][0],10);self.assertAlmostEqual(payload['time'][-1],14.999)

    def test_fresh_engine_does_not_leak_notch_or_settings(self):
        job=default_job();one,c1=gui.configure_detector(job)
        one.ScientificNEODetector='modified'
        two,c2=gui.configure_detector(job)
        self.assertNotEqual(two.ScientificNEODetector,'modified');self.assertEqual(c2.C,26)

class RateFilterTests(unittest.TestCase):
    def test_explicit_new_rate_preserves_iir_time_constant(self):
        results=[]
        for fs in (250,1000):
            engine,c=gui.configure_detector(default_job());c.fs=fs
            klass=b.rate_aware_legacy_class(engine,engine.ScientificNEODetector,fs)
            detector=klass(c)
            x=np.r_[np.zeros(fs),np.ones(fs)]
            y=detector.apply_iir_filter(x,2,510,9)
            results.append(y[fs+round(.24*fs)])
        self.assertAlmostEqual(results[0],results[1],places=10)
    def test_1000_hz_retains_original_class(self):
        engine,c=gui.configure_detector(default_job())
        self.assertIs(b.rate_aware_legacy_class(engine,engine.ScientificNEODetector,1000),engine.ScientificNEODetector)


if __name__=='__main__':unittest.main(verbosity=2)
