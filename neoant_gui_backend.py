"""GUI-only acquisition adapter. Default v11 engine is loaded without algorithm edits.
Input EDF files are never rewritten. Source-rate override and target resampling are separate.
"""
from pathlib import Path
from dataclasses import replace, is_dataclass
from fractions import Fraction
import importlib.util
import itertools
import math
import sys
import copy

PROFILE_LABELS = {
    'current_v11': 'Текущая LFP v11 — мои параметры',
    'hippocampal_lfp': 'Гиппокампальный LFP — новый профиль',
    'surface_eeg_rodent': 'Поверхностная ЭЭГ грызуна',
    'scalp_eeg_human': 'Скальповая ЭЭГ человека',
}
_COUNTER = itertools.count()


def legacy_core_path():
    root=Path(__file__).resolve().parent
    for name in ('neoantv10.py','neoantv11.py','neoantv11_compat.py'):
        if (root/name).is_file(): return root/name
    raise FileNotFoundError('Рядом с GUI нужен ваш neoantv10.py / neoantv11.py либо neoantv11_compat.py из архива.')


def fresh_module(path):
    name=f'_neoant_gui_engine_{next(_COUNTER)}'
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    try:spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name,None);raise
    return module


def positive(value,label):
    try: value=float(str(value).replace(',','.'))
    except (ValueError,TypeError): raise ValueError(f'{label}: нужно число.') from None
    if not math.isfinite(value) or value<=0:raise ValueError(f'{label}: нужно положительное конечное число.')
    return value


def validate_acquisition(job):
    profile=job.get('recording_type','current_v11')
    if profile not in PROFILE_LABELS: raise ValueError('Неизвестный тип записи.')
    sample=job.get('sampling',{})
    if sample.get('source_mode','edf') not in ('edf','manual'):raise ValueError('Неизвестный способ определения исходной частоты.')
    if sample.get('analysis_mode','legacy_1000') not in ('legacy_1000','native','manual'):raise ValueError('Неизвестный режим частоты анализа.')
    if sample.get('source_mode')=='manual':positive(sample.get('source_hz'),'Исходная частота')
    if sample.get('analysis_mode')=='manual':positive(sample.get('analysis_hz'),'Частота анализа')
    b=job.get('baseline',{})
    mode=b.get('mode','legacy')
    if mode not in ('legacy','adaptive'):raise ValueError('Неизвестный режим бейзлайна.')
    if profile!='current_v11' and mode!='adaptive':
        raise ValueError('Для нового профиля выберите скользящий бейзлайн; для поиска v11 выберите текущий режим v11.')
    window=positive(b.get('window_sec',30),'Окно бейзлайна')
    pct=positive(b.get('percentile',90),'Перцентиль бейзлайна')
    if pct>=100:raise ValueError('Перцентиль бейзлайна должен быть меньше 100.')
    if mode=='legacy':
        if positive(b.get('analysis_sec',20),'Участок анализа бейзлайна')>window:
            raise ValueError('Участок анализа должен помещаться в окно бейзлайна.')
    else:
        minimum=positive(b.get('min_clean_sec',30),'Минимум чистого фона')
        target=positive(b.get('initial_target_sec',60),'Начальный набор фона')
        if minimum>min(window,target):raise ValueError('Минимум чистого фона не должен превышать окно и начальный набор.')
        positive(b.get('update_sec',5),'Шаг обновления фона')
        positive(b.get('initial_search_sec',300),'Начальная область поиска')
    return job


def create_engine_config(job):
    validate_acquisition(job)
    advanced=(job.get('recording_type','current_v11')!='current_v11' or job.get('baseline',{}).get('mode')=='adaptive')
    path=Path(__file__).with_name('neoantv12_advanced.py') if advanced else legacy_core_path()
    if not path.is_file():raise FileNotFoundError(f'В архиве отсутствует {path.name}; распакуйте весь комплект.')
    engine=fresh_module(path)
    engine._gui_advanced=advanced
    profile=job.get('recording_type','current_v11')
    config=(engine.ScientificConfig(profile if profile!='current_v11' else 'hippocampal_lfp')
            if advanced else engine.ScientificConfig())
    return engine,config


def configure_engine(job,notch_installer):
    engine,c=create_engine_config(job);advanced=engine._gui_advanced
    # Legacy class-level event objects become private only when settings are applied.
    for key in ('spike_train_criteria','hvsw_criteria','shpd_criteria','ihpd_criteria'):
        setattr(c,key,copy.deepcopy(getattr(c,key)))
    for name,value in job.get('settings',{}).items():
        parent,dot,field=name.partition('.')
        if name=='event_group_gap_sec':
            for key in ('spike_train_criteria','hvsw_criteria','shpd_criteria','ihpd_criteria'):
                rule=getattr(c,key);rule.interevent_interval_sec=value
                if advanced:rule.max_interspike_gap_sec=value
        elif dot:
            rule=getattr(c,parent,None)
            if rule is None or not hasattr(rule,field):raise ValueError(f'Неизвестная настройка {name}.')
            setattr(c,parent,replace(rule,**{field:value}))
        elif advanced and name in ('min_spike_duration_ms','max_spike_duration_ms'):
            setattr(c,'neo_min_crossing_ms' if name.startswith('min_') else 'neo_max_crossing_ms',value)
        elif advanced and name in ('hpd_continuous_window_sec','hpd_min_spikes_in_window'):
            key='hpd_window_sec' if name.startswith('hpd_continuous') else 'hpd_min_spikes'
            for attr in ('shpd_criteria','ihpd_criteria'):setattr(getattr(c,attr),key,value)
        elif advanced and name in ('baseline_analysis_sec','C_range','auto_tune_target_rate_hz',
                'adaptive_window_sec','percentile_for_threshold','use_fast_iir','fast_artifact_detection',
                'alpha_filter2_G1','alpha_filter2_G2','alpha_filter2_S','ant_threshold_floor_percentile'):
            continue  # No v12 counterpart; original values retained in input-settings manifest.
        elif advanced and name=='remove_outliers':
            c.remove_outliers=bool(value)
        elif not name.startswith('_') and hasattr(c,name) and not callable(getattr(c,name)):
            current=getattr(c,name)
            if is_dataclass(current) and isinstance(value,dict):
                setattr(c,name,replace(current,**value))
            else:setattr(c,name,value)
        else:raise ValueError(f'Детектор не поддерживает настройку {name}.')
    b=job.get('baseline',{})
    if b:
        c.baseline_window_sec=positive(b['window_sec'],'Окно бейзлайна')
        c.baseline_percentile=positive(b.get('percentile',90),'Перцентиль')
        if advanced:
            c.baseline_update_sec=positive(b.get('update_sec',5),'Шаг обновления')
            c.baseline_min_clean_sec=positive(b.get('min_clean_sec',30),'Минимум чистого фона')
            c.baseline_initial_search_sec=positive(b.get('initial_search_sec',300),'Поиск фона')
            c.baseline_initial_target_sec=positive(b.get('initial_target_sec',60),'Начальный фон')
        else:c.baseline_analysis_sec=positive(b.get('analysis_sec',20),'Участок анализа')
    if c.local_reference_sec<c.local_window_sec:raise ValueError('Окно локального фона меньше окна признаков.')
    # Frequency is resolved per EDF/selected channel, including preview.
    c._gui_sampling=copy.deepcopy(job.get('sampling',{}))
    c._gui_notch=copy.deepcopy(job.get('notch'))
    if advanced:
        # Original GUI notch controls are authoritative. No extra default notch is added.
        notch=job.get('notch');c.mains_frequency_hz=notch['frequency_hz'] if notch else None
        if notch:
            c.notch_q=notch['q'];c.notch_harmonics=10 if notch.get('harmonics') else 1
    else:
        # Install after resolving the file-specific fs, never at stale 1000 Hz.
        engine._gui_notch_installer=notch_installer
        engine._gui_unnotched_class=engine.ScientificNEODetector
    if advanced and c.remove_outliers:
        base=engine.ScientificNEODetector
        class OptionalOutlierDetector(base):
            def preprocess_signal(self,x):
                import numpy as np
                y=np.asarray(x,float).copy()
                for start,end in engine._true_regions(np.isfinite(y)):
                    seg=y[start:end];sd=np.std(seg);med=np.median(seg)
                    outliers=np.abs(seg-med)>self.config.outlier_sigma_threshold*sd
                    seg[outliers]=med
                return super().preprocess_signal(y)
        engine.ScientificNEODetector=OptionalOutlierDetector
    install_sampling_loaders(engine,job)
    return engine,c


def channel_metadata(path,requested_name='',fallback_index=0):
    """MNE include=[channel] avoids hidden upsampling to another channel's EDF rate."""
    import mne
    with mne.io.read_raw_edf(str(path),preload=False,verbose='ERROR') as raw:
        names=list(raw.ch_names);combined_fs=float(raw.info['sfreq'])
    if requested_name:
        matches=[i for i,n in enumerate(names) if n==requested_name]
        if not matches:matches=[i for i,n in enumerate(names) if n.casefold()==requested_name.casefold()]
        if len(matches)!=1:raise ValueError(f'Канал «{requested_name}» отсутствует или неоднозначен.')
        idx=matches[0]
    else:
        idx=int(fallback_index)
        if not 0<=idx<len(names):raise ValueError('Индекс канала отсутствует в EDF.')
    name=names[idx]
    with mne.io.read_raw_edf(str(path),include=[name],preload=False,verbose='ERROR') as raw:
        if len(raw.ch_names)!=1:raise ValueError('Не удалось однозначно выбрать канал EDF.')
        fs=float(raw.info['sfreq']);n=int(raw.n_times)
    return dict(channel=name,channel_index=idx,fs_hz=fs,combined_fs_hz=combined_fs,
                n_samples=n,duration_sec=n/fs,channels=names)


def sampling_plan(job,header_fs):
    s=job.get('sampling',{})
    source=positive(s.get('source_hz'),'Исходная частота') if s.get('source_mode','edf')=='manual' else header_fs
    mode=s.get('analysis_mode','legacy_1000')
    target=(1000.0 if mode=='legacy_1000' else source if mode=='native' else positive(s.get('analysis_hz'),'Частота анализа'))
    return source,target


def is_original_sampling(job):
    s=job.get('sampling',{})
    return s.get('source_mode','edf')=='edf' and s.get('analysis_mode','legacy_1000')=='legacy_1000'


def configure_file_sampling(engine,c,job,path):
    meta=channel_metadata(path,job.get('channel_name',''),getattr(c,'channel_index',0))
    source,target=sampling_plan(job,meta['fs_hz'])
    c.fs=target;c.target_fs=target;c._gui_source_fs=source;c.channel_index=meta['channel_index']
    # Default v11 acquisition remains its exact original loader (mixed-rate included).
    if not engine._gui_advanced and is_original_sampling(job):c.fs=1000;c.target_fs=1000
    if c.apply_bandpass_filter and not 0<c.bandpass_low_hz<c.bandpass_high_hz<c.fs/2:
        raise ValueError(f'Полоса {c.bandpass_low_hz:g}–{c.bandpass_high_hz:g} Гц не помещается при анализе {c.fs:g} Гц. Измените верхнюю границу явно.')
    for key in ('spike_train_criteria','hvsw_criteria','shpd_criteria','ihpd_criteria'):
        rule=getattr(c,key)
        if rule.max_duration_sec is not None and rule.min_duration_sec>rule.max_duration_sec:
            raise ValueError(f'{key}: минимальная длительность больше максимальной.')
    if engine._gui_advanced:
        c.channels=[meta['channel']];c.validate()
    else:
        engine.ScientificNEODetector=rate_aware_legacy_class(engine,engine._gui_unnotched_class,c.fs)
        if job.get('notch'):
            engine._gui_notch_installer(engine,c,job['notch'])
        if c.baseline_analysis_sec>c.baseline_window_sec:raise ValueError('Участок анализа не помещается в окно бейзлайна.')
    print(f'Частота: EDF {meta["fs_hz"]:g} Гц; исходная {source:g} Гц; анализ {c.fs:g} Гц')
    return meta


def rate_aware_legacy_class(engine,base,fs):
    if math.isclose(fs,1000.0,rel_tol=0,abs_tol=1e-12):return base
    class RateAwareDetector(base):
        def apply_iir_filter(self,x,G1,G2,S):
            import numpy as np
            from scipy import signal
            pole=G2/(2.0**S)
            if not 0<=pole<1:raise ValueError('Некорректный IIR-полюс.')
            adjusted=pole**(1000.0/self.fs)
            gain=G1/(2.0**S-G2);b=gain*(1-adjusted)
            y=np.full(len(x),np.nan,dtype=float)
            for start,end in engine._true_regions(np.isfinite(x)):
                y[start:end]=signal.lfilter([0.0,b],[1,-adjusted],x[start:end])
            return y
    return RateAwareDetector


def read_selected_samples(path,job,channel_index=0,start_sec=None,duration_sec=None):
    import mne
    import numpy as np
    from scipy import signal
    meta=channel_metadata(path,job.get('channel_name',''),channel_index)
    source,target=sampling_plan(job,meta['fs_hz'])
    with mne.io.read_raw_edf(str(path),include=[meta['channel']],preload=False,verbose='ERROR') as raw:
        start=0 if start_sec is None else int(round(start_sec*source))
        stop=raw.n_times if duration_sec is None else min(raw.n_times,start+int(round(duration_sec*source)))
        if start<0 or stop<=start or start>=raw.n_times:raise ValueError('Выбранное окно находится за пределами записи.')
        x=raw.get_data(start=start,stop=stop)[0]
    if not np.isclose(source,target,rtol=0,atol=1e-12):
        ratio=Fraction(target/source).limit_denominator(1_000_000)
        x=signal.resample_poly(x,ratio.numerator,ratio.denominator)
        expected=int(round((stop-start)*target/source))
        x=x[:expected]
    meta.update(source_fs_hz=source,analysis_fs_hz=target,actual_start_sec=start/source,
                actual_duration_sec=len(x)/target)
    return np.asarray(x,float),target,meta


def install_sampling_loaders(engine,job):
    if not engine._gui_advanced:
        if is_original_sampling(job):return
        def load(path,channel_index=0,target_fs=1000):
            x,fs,_=read_selected_samples(path,job,channel_index)
            print(f'   Loading: {Path(path).name}');return x,fs
        engine.load_edf_file=load
    else:
        def load(path,c):
            x,fs,meta=read_selected_samples(path,job,c.channel_index)
            info=dict(source_fs_hz=meta['source_fs_hz'],edf_fs_hz=meta['fs_hz'],analysis_fs_hz=fs,
                      channel_names=[meta['channel']],selected_channels=[meta['channel']],eog_channels=[],ecg_channels=[],
                      reference=c.reference,voltage_unit='V',annotations=[],
                      auxiliary_note='GUI analyzes the selected channel; EOG/ECG require the multichannel advanced CLI.')
            return {meta['channel']:x},fs,[meta['channel']],info
        engine.load_recording=load


def suggested_settings(profile):
    if profile=='current_v11':
        engine=fresh_module(legacy_core_path());c=engine.ScientificConfig()
        from dataclasses import asdict,is_dataclass
        settings={name:(asdict(getattr(c,name)) if is_dataclass(getattr(c,name)) else getattr(c,name))
                  for name in dir(c) if not name.startswith('_') and not callable(getattr(c,name))}
        baseline=dict(mode='legacy',window_sec=c.baseline_window_sec,analysis_sec=c.baseline_analysis_sec,
                      percentile=c.baseline_percentile,update_sec=5,min_clean_sec=30,
                      initial_search_sec=300,initial_target_sec=60)
        sampling=dict(source_mode='edf',source_hz=1000,analysis_mode='legacy_1000',analysis_hz=1000)
    else:
        engine=fresh_module(Path(__file__).with_name('neoantv12_advanced.py'));c=engine.ScientificConfig(profile)
        settings=c.to_dict();settings['min_spike_duration_ms']=settings.pop('neo_min_crossing_ms')
        settings['max_spike_duration_ms']=settings.pop('neo_max_crossing_ms')
        baseline=dict(mode='adaptive',window_sec=c.baseline_window_sec,analysis_sec=20,percentile=c.baseline_percentile,
                      update_sec=c.baseline_update_sec,min_clean_sec=c.baseline_min_clean_sec,
                      initial_search_sec=c.baseline_initial_search_sec,initial_target_sec=c.baseline_initial_target_sec)
        sampling=dict(source_mode='edf',source_hz=1000,analysis_mode='native',analysis_hz=1000)
    return settings,baseline,sampling


def create_preview(engine,c,job,resolve_channel):
    import numpy as np
    import mne
    from scipy import signal
    path=Path(job['file']);meta=configure_file_sampling(engine,c,job,path)
    if not engine._gui_advanced and is_original_sampling(job):
        # Preserve old preview resampling exactly in the untouched default mode.
        with mne.io.read_raw_edf(str(path),preload=False,verbose='ERROR') as raw:
            source=float(raw.info['sfreq']);s=round(job['start_sec']*source)
            e=min(raw.n_times,s+round(job['duration_sec']*source))
            if e-s<source:raise ValueError('В окне меньше одной секунды записи.')
            x=raw.get_data(picks=[c.channel_index],start=s,stop=e)[0]
        fs=c.target_fs
        if int(source)!=fs:x=signal.resample(x,int(len(x)*fs/int(source)))
        start=s/source
    else:
        x,fs,meta=read_selected_samples(path,job,c.channel_index,job['start_sec'],job['duration_sec'])
        start=meta['actual_start_sec']
        if len(x)<fs:raise ValueError('В окне меньше одной секунды записи.')
    if not np.isfinite(x).all():raise ValueError('В окне есть NaN/Inf.')
    detector=engine.ScientificNEODetector(c)
    if engine._gui_advanced:arts=engine.detect_channel_artifacts(x,c)
    else:
        kind=engine.RobustArtifactDetector if c.use_improved_artifacts else engine.SmartArtifactDetector
        _,arts=kind(c).detect_artifacts(x,detector.calculate_baseline_amplitude(x))
        arts.extend(engine.AdditionalArtifactDetector(c).detect_artifacts(x))
    mask=engine.build_artifact_mask(len(x),arts);spans=engine._true_regions(mask)
    detections=[];baseline_tables=[]
    for value in job['candidates']:
        local=copy.deepcopy(c);local.C=value
        if engine._gui_advanced:levels=engine.ScientificNEODetector(local).detect_spikes(x,artifact_mask=mask,verbose=False)
        else:levels=engine.ScientificNEODetector(local).detect_spikes(x,verbose=False)
        peaks=levels['spike_times'].astype(int)
        if c.remove_artifact_spikes:peaks=peaks[~mask[peaks]]
        filtered=levels['preprocessed_signal'];detections.append((value,peaks,levels['threshold']))
        if engine._gui_advanced:baseline_tables.append(levels['baseline_df'])
    freq,raw_psd=signal.welch(x*1e6,fs=fs,nperseg=min(len(x),int(4*fs)))
    clean=np.nan_to_num(filtered,nan=0.0)
    _,filtered_psd=signal.welch(clean*1e6,fs=fs,nperseg=min(len(clean),int(4*fs)))
    tiny=np.finfo(float).tiny
    payload=dict(time=start+np.arange(len(x))/fs,raw=x*1e6,filtered=filtered*1e6,frequency=freq,
        raw_db=10*np.log10(np.maximum(raw_psd,tiny)),filtered_db=10*np.log10(np.maximum(filtered_psd,tiny)),
        spans=np.asarray(spans,dtype=int).reshape(-1,2),fs=fs,filename=path.name,channel=meta['channel'],
        values=[v for v,_,_ in detections],thresholds=[v for _,_,v in detections])
    for i,(_,peaks,_) in enumerate(detections):payload[f'spikes_{i}']=peaks
    if engine._gui_advanced:
        unavailable=all((table.status=='unavailable').all() for table in baseline_tables)
        payload['baseline_note']=('Недостаточно чистого фона: увеличьте окно предпросмотра.' if unavailable else
                                  'Скользящий фон рассчитан по фрагменту; на полной записи может отличаться.')
    return payload


def summary_path(job):
    advanced=(job.get('recording_type','current_v11')!='current_v11' or job.get('baseline',{}).get('mode')=='adaptive')
    return Path(job['destination']) / ('SUMMARY_results.xlsx' if advanced else 'SUMMARY.xlsx')
