"""NEO+ANT launcher: exact saved v11 behavior by default, advanced engine opt-in.

Extract the COMPLETE archive: this launcher requires neoantv11_compat.py beside it.
Existing v11/v10 GUI files and their saved settings are not rewritten.
Run python neoantv12.py --help for the two explicit modes.
"""
import argparse
import copy
from dataclasses import asdict, is_dataclass
import importlib
import json
from pathlib import Path
import sys

try:
    import neoantv11_compat as _legacy
except ModuleNotFoundError as exc:
    if exc.name == 'neoantv11_compat':
        raise ModuleNotFoundError('Extract the complete neoantv12_bundle.zip; neoantv11_compat.py must be beside neoantv12.py') from exc
    raise

# The public legacy API is exactly the original implementation. No v12 defaults
# are applied by importing this launcher or constructing ScientificConfig().
ScientificConfig = _legacy.ScientificConfig
ScientificNEODetector = _legacy.ScientificNEODetector
EventTypeCriteria = _legacy.EventTypeCriteria
EventClassifier = _legacy.EventClassifier
SmartArtifactDetector = _legacy.SmartArtifactDetector
RobustArtifactDetector = _legacy.RobustArtifactDetector
AdditionalArtifactDetector = _legacy.AdditionalArtifactDetector
DischargeDetector = _legacy.DischargeDetector
SpikeMetricsCalculator = _legacy.SpikeMetricsCalculator
QuantitativeEEGMetrics = _legacy.QuantitativeEEGMetrics
load_edf_file = _legacy.load_edf_file
process_single_file_scientific = _legacy.process_single_file_scientific
process_folder_scientific = _legacy.process_folder_scientific

MODE = 'legacy_v11'
INPUT_FOLDER = Path('W:/EEG/EDFset7')
OUTPUT_FOLDER = Path('W:/EEG/EDFset7/results_26')


def get_engine(mode='legacy_v11'):
    """Advanced changes require an explicit request; no implicit profile switching."""
    if mode == 'legacy_v11':
        return _legacy
    if mode == 'advanced':
        return importlib.import_module('neoantv12_advanced')
    raise ValueError(f'Unknown engine mode: {mode}')


def legacy_settings_snapshot(config=None):
    config = ScientificConfig() if config is None else config
    result = {}
    for name in dir(config):
        if name.startswith('_'):
            continue
        value = getattr(config, name)
        if callable(value):
            continue
        result[name] = asdict(value) if is_dataclass(value) else copy.deepcopy(value)
    return result


def make_user_config():
    """Current saved v11 settings. Add only your OWN explicit overrides here."""
    return ScientificConfig()


def apply_legacy_overrides(config, overrides):
    """Optional explicit JSON overrides; omitted values remain exactly v11 defaults."""
    known = legacy_settings_snapshot(config)
    for name, value in overrides.items():
        if name not in known:
            raise ValueError(f'Unknown v11 setting: {name}')
        original = getattr(config, name)
        if is_dataclass(original):
            if not isinstance(value, dict) or set(value)-set(asdict(original)):
                raise ValueError(f'Invalid event settings: {name}')
            # Private copy only when explicitly changing an event block.
            private = copy.deepcopy(original)
            for field, field_value in value.items():
                setattr(private, field, field_value)
            setattr(config, name, private)
        else:
            setattr(config, name, value)
    return config


def main(argv=None):
    args_list = list(sys.argv[1:] if argv is None else argv)
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument('--mode', choices=['legacy_v11','advanced'], default=MODE)
    selected, remainder = selector.parse_known_args(args_list)
    if selected.mode == 'advanced':
        # Delegate to the existing advanced CLI after removing --mode.
        advanced = get_engine('advanced')
        old_argv = sys.argv
        try:
            sys.argv = [old_argv[0]] + remainder
            return advanced.main()
        finally:
            sys.argv = old_argv
    parser = argparse.ArgumentParser(
        description='Default: exact saved v11 engine/settings. New behavior: --mode advanced.')
    parser.add_argument('--mode', choices=['legacy_v11','advanced'], default=MODE)
    parser.add_argument('--input', type=Path, default=INPUT_FOLDER)
    parser.add_argument('--output', type=Path, default=OUTPUT_FOLDER)
    parser.add_argument('--config', type=Path, help='Optional explicit v11 JSON overrides')
    parser.add_argument('--export-config', type=Path, help='Export exact saved v11 defaults and exit')
    parser.add_argument('--skip-plots', action='store_true', help='Explicitly turn plots off for this run')
    parser.add_argument('--profile', choices=['hippocampal_lfp','scalp_eeg_human','surface_eeg_rodent'],
                        help='Requires --mode advanced; no profile changes in legacy mode')
    args = parser.parse_args(args_list)
    if args.profile is not None:
        parser.error('Profiles change analysis. Explicitly add --mode advanced to use --profile.')
    config = make_user_config()
    if args.config:
        config = apply_legacy_overrides(config, json.loads(args.config.read_text(encoding='utf-8')))
    if args.skip_plots:
        config.skip_plots = True
    if args.export_config:
        args.export_config.parent.mkdir(parents=True, exist_ok=True)
        args.export_config.write_text(json.dumps(legacy_settings_snapshot(config),ensure_ascii=False,indent=2),encoding='utf-8')
        return
    print('Mode: legacy_v11 — original saved v11 algorithm and defaults; advanced changes OFF.')
    return _legacy.process_folder_scientific(args.input,args.output,config)


if __name__ == '__main__':
    main()
