import copy,json,subprocess,sys
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
release=root/'gui_release' if (root/'gui_release').is_dir() else root
sys.path.insert(0,str(release));sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_gui_backend import default_job,make_edf
import neoant_gui_backend as b
work=Path(__file__).resolve().parent/'integration_work';inp=work/'input';inp.mkdir(parents=True,exist_ok=True)
path=inp/'test.edf';make_edf(path)
base=default_job();base['settings'].update(skip_plots=True,save_event_images=False)
base['qc_examples']=False;base['source']=str(inp)
for label,job in [('default',copy.deepcopy(base)),('manual_target',copy.deepcopy(base)),('manual_source',copy.deepcopy(base)),('adaptive',copy.deepcopy(base)),('human_profile',copy.deepcopy(base))]:
    if label=='manual_target':job['sampling'].update(analysis_mode='manual',analysis_hz=500)
    if label=='manual_source':job['sampling'].update(source_mode='manual',source_hz=500,analysis_mode='manual',analysis_hz=1000)
    if label=='adaptive':job['baseline'].update(mode='adaptive',window_sec=30,min_clean_sec=10,initial_target_sec=20)
    if label=='human_profile':
        settings,baseline,sampling=b.suggested_settings('scalp_eeg_human')
        job.update(recording_type='scalp_eeg_human',settings=settings,baseline=baseline,sampling=sampling)
        job['settings'].update(skip_plots=True,save_event_images=False,review_sample_count=0)
    job['destination']=str(work/label)
    result=subprocess.run([sys.executable,str(release/'neoant_gui_v12.py'),'--worker',json.dumps(job)],capture_output=True,text=True)
    (work/(label+'.log')).write_text(result.stdout+'\n'+result.stderr)
    assert result.returncode==0,(label,result.stdout,result.stderr)
    assert b.summary_path(job).is_file(),label
    manifest=list(Path(job['destination']).glob('analysis_settings*.json'))
    receipt=json.loads(manifest[-1].read_text())
    assert receipt['recording_type']==job['recording_type']
    assert receipt['sampling']==job['sampling']
    assert receipt['baseline']==job['baseline']
    qc=pd.read_csv(Path(job['destination'])/'QC_SUMMARY.csv')
    assert qc.iloc[0].status=='processed',(label,qc.to_dict('records'))
    expected_duration=30 if label=='manual_source' else 60
    assert np.isclose(qc.iloc[0].duration_sec,expected_duration),(label,qc.to_dict('records'))
    expected_fs=500 if label=='manual_target' else 250 if label=='human_profile' else 1000
    assert np.isclose(qc.iloc[0].analysis_fs_hz,expected_fs),(label,qc.to_dict('records'))
    # Preview is executed in its actual isolated GUI subprocess too.
    preview=dict(job,file=str(path),start_sec=0,duration_sec=30,candidates=[26],preview_dir=str(work/label))
    p=subprocess.run([sys.executable,str(release/'neoant_gui_v12.py'),'--preview',json.dumps(preview)],capture_output=True,text=True)
    assert p.returncode==0,(label,p.stdout,p.stderr)
    with np.load(work/label/'preview.npz',allow_pickle=False) as payload:
        assert payload['fs']==expected_fs,(label,payload['fs'])
        assert len(payload['raw'])==round(30*expected_fs)
    print('PASS',label,'duration',expected_duration,'analysis_fs',expected_fs)
print('PASS all GUI worker/preview modes and saved acquisition settings')
# Regression: default new GUI must reproduce the old GUI's core CSV results.
import shutil
reference=work/'reference_launcher';reference.mkdir(exist_ok=True)
shutil.copyfile(Path(__file__).with_name('reference_gui_events.py'),reference/'old_gui.py')
shutil.copyfile(release/'neoantv11_compat.py',reference/'neoantv10.py')
old_job=copy.deepcopy(base);old_job['destination']=str(work/'reference_output')
reference_result=subprocess.run([sys.executable,str(reference/'old_gui.py'),'--worker',json.dumps(old_job)],capture_output=True,text=True)
assert reference_result.returncode==0,(reference_result.stdout,reference_result.stderr)
for name in ('test_spikes.csv','test_metrics.csv','test_events.csv','test_normalized_rates.csv'):
    old=work/'reference_output'/name;new=work/'default'/name
    assert old.exists()==new.exists(),name
    if old.exists():assert old.read_bytes()==new.read_bytes(),f'Default output changed: {name}'
print('PASS default core CSV files byte-identical to previous GUI/v11')
