import copy,sys,tkinter as tk,unittest
from pathlib import Path
from unittest.mock import patch
rootpath=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(rootpath/'gui_release' if (rootpath/'gui_release').is_dir() else rootpath))
import neoant_gui_v12 as gui

class WindowTests(unittest.TestCase):
    def setUp(self):
        self.root=tk.Tk();self.app=gui.AnalyzerWindow(self.root);self.root.update()
    def tearDown(self):
        for task in self.root.tk.call('after','info'):
            self.root.after_cancel(task)
        self.root.destroy()
    def test_startup_retains_all_current_visible_settings(self):
        job=self.app.analysis_settings()
        self.assertEqual(job['settings']['C'],26)
        self.assertEqual(job['settings']['min_spike_duration_ms'],20)
        self.assertEqual(job['baseline']['window_sec'],30)
        self.assertEqual(job['baseline']['analysis_sec'],20)
        self.assertEqual(job['sampling']['analysis_mode'],'legacy_1000')
        self.assertEqual(job['recording_type'],'current_v11')
        self.assertIsNone(job['notch'])
    def test_cancel_dialogs_changes_nothing(self):
        before=self.app.analysis_settings()
        self.app.show_sampling();self.root.update();self.app._sampling_dialog[0].destroy()
        self.app.show_baseline();self.root.update();self.app._baseline_dialog[0].destroy()
        self.app.show_recording_type();self.root.update();self.app._recording_dialog[0].destroy()
        self.assertEqual(self.app.analysis_settings(),before)
    def test_manual_source_and_target_apply(self):
        self.app.show_sampling();self.root.update()
        window,mode,source,target_mode,target,apply=self.app._sampling_dialog
        mode.set('manual');source.set('512');target_mode.set('manual');target.set('1000');apply()
        job=self.app.analysis_settings()
        self.assertEqual(job['sampling']['source_hz'],512)
        self.assertEqual(job['sampling']['analysis_hz'],1000)
        self.assertIn('512',self.app.sampling_summary.get())
        self.assertEqual(job['settings']['C'],26)
    def test_invalid_sampling_is_rejected_in_dialog(self):
        self.app.show_sampling();self.root.update()
        window,mode,source,target_mode,target,apply=self.app._sampling_dialog
        mode.set('manual');source.set('abc')
        with patch.object(gui.messagebox,'showerror') as error:apply();error.assert_called_once()
        self.assertTrue(window.winfo_exists());self.assertEqual(self.app.sampling_policy['source_mode'],'edf')
    def test_legacy_baseline_size_apply_retains_algorithm(self):
        self.app.show_baseline();self.root.update()
        window,mode,values,apply=self.app._baseline_dialog
        values['window_sec'].set('45');values['analysis_sec'].set('25');apply()
        job=self.app.analysis_settings()
        self.assertEqual(job['baseline']['window_sec'],45)
        self.assertEqual(job['baseline']['analysis_sec'],25)
        self.assertEqual(job['baseline']['mode'],'legacy')
        self.assertEqual(job['recording_type'],'current_v11')
        self.assertEqual(job['settings']['C'],26)
    def test_invalid_baseline_rejected(self):
        self.app.show_baseline();self.root.update()
        window,mode,values,apply=self.app._baseline_dialog
        values['window_sec'].set('10');values['analysis_sec'].set('20')
        with patch.object(gui.messagebox,'showerror') as error:apply();error.assert_called_once()
        self.assertTrue(window.winfo_exists());self.assertEqual(self.app.baseline_policy['window_sec'],30)
    def test_profile_is_only_applied_by_button(self):
        self.app.show_recording_type();self.root.update()
        window,choice,apply=self.app._recording_dialog
        from neoant_gui_backend import PROFILE_LABELS
        choice.set(PROFILE_LABELS['scalp_eeg_human'])
        self.assertEqual(self.app.recording_type,'current_v11')
        apply();job=self.app.analysis_settings()
        self.assertEqual(job['recording_type'],'scalp_eeg_human')
        self.assertEqual(job['baseline']['mode'],'adaptive')
        self.assertEqual(job['settings']['bandpass_high_hz'],70)
        self.assertEqual(job['settings']['min_spike_duration_ms'],3)
        engine,c=gui.configure_detector(job)
        self.assertEqual(c.profile,'scalp_eeg_human')
    def test_sampling_result_queue_is_not_a_done_message(self):
        target=tk.StringVar()
        self.app.messages.put(('sampling_result',(target,[dict(fs_hz=250,error=''),dict(fs_hz=500,error='')])))
        self.app.poll()
        self.assertIn('250',target.get());self.assertIn('500',target.get())
        self.assertFalse(self.app.running)
    def test_advanced_override_baseline_stays_in_sync(self):
        self.app.advanced.update(baseline_window_sec=50,baseline_analysis_sec=25)
        self.app.refresh_recording_labels()
        self.assertIn('50',self.app.baseline_summary.get())
        self.assertEqual(self.app.analysis_settings()['baseline']['window_sec'],50)

class SettingsRoundTripTests(unittest.TestCase):
    def test_advanced_json_restores_actual_duration_and_new_controls(self):
        import tempfile,json
        from neoant_gui_backend import suggested_settings
        r=tk.Tk();a=gui.AnalyzerWindow(r);r.update()
        try:
            settings,baseline,sampling=suggested_settings('scalp_eeg_human')
            job=dict(recording_type='scalp_eeg_human',settings=settings,baseline=baseline,sampling=sampling,notch=None)
            _,c=gui.configure_detector(job)
            c.shpd_criteria.hpd_window_sec=4
            c.shpd_criteria.hpd_min_spikes=20
            from dataclasses import asdict,is_dataclass
            effective={k:asdict(v) if is_dataclass(v) else v for k in dir(c)
                       if not k.startswith('_') and not callable(v:=getattr(c,k))
                       and (is_dataclass(v) or isinstance(v,(int,float,str,bool,tuple)) or v is None)}
            receipt=dict(settings=effective,baseline=baseline,sampling=sampling,recording_type='scalp_eeg_human',notch=None)
            with tempfile.TemporaryDirectory() as temp:
                p=Path(temp)/'settings.json';p.write_text(json.dumps(receipt))
                with patch.object(gui.filedialog,'askopenfilename',return_value=str(p)):
                    a.load_settings()
            actual=a.analysis_settings()
            self.assertEqual(actual['recording_type'],'scalp_eeg_human')
            self.assertEqual(actual['baseline']['window_sec'],60)
            self.assertEqual(actual['sampling']['analysis_mode'],'native')
            self.assertEqual(actual['settings']['min_spike_duration_ms'],3)
            _,c2=gui.configure_detector(actual)
            self.assertEqual(c2.neo_min_crossing_ms,3)
            self.assertEqual(c2.shpd_criteria.hpd_window_sec,4)
            self.assertEqual(c2.shpd_criteria.hpd_min_spikes,20)
        finally:
            for task in r.tk.call('after','info'):r.after_cancel(task)
            r.destroy()


if __name__=='__main__':unittest.main(verbosity=2)
