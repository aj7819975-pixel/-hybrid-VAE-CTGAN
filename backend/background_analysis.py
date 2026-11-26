"""Isolated, low-priority analysis after the requested dataset is ready."""
import copy
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import threading
import time
import uuid

import pandas as pd
import psutil

from src.evaluator import TARGET_PROXY_POLICY_VERSION


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(path)


def read_status(folder):
    """Detect interrupted workers instead of polling a stale running flag forever."""
    folder = Path(folder)
    status_path = folder / 'status.json'
    status = json.loads(status_path.read_text(encoding='utf-8'))
    if status.get('status') != 'running':
        return status
    worker_path = folder / 'worker.json'
    if worker_path.exists():
        worker = json.loads(worker_path.read_text(encoding='utf-8'))
        try:
            process = psutil.Process(worker['pid'])
            if process.is_running() and abs(process.create_time() - worker['created']) < 0.01:
                return status
        except psutil.NoSuchProcess:
            pass
        except psutil.AccessDenied:
            return status
    else:
        if time.time() - status_path.stat().st_mtime < 30:
            return status  # Allow startup time for process metadata to be saved.
        for process in psutil.process_iter(['cmdline']):
            args = process.info.get('cmdline') or []
            if 'backend.background_analysis' in args and str(folder.resolve()) in args:
                return status
    # A worker may have finished while its process identity was checked.
    status = json.loads(status_path.read_text(encoding='utf-8'))
    if status.get('status') == 'running':
        status = {**status, 'status': 'failed', 'error':
                  'Baseline worker stopped before finishing. Click RUN BASELINES to retry this comparison.'}
        write_json(status_path, status)
    return status


def watch_worker(process, folder):
    """Retain and reap the child, including workers that fail during imports."""
    code = process.wait()
    if not isinstance(code, int):
        return
    status_path = Path(folder) / 'status.json'
    status = json.loads(status_path.read_text(encoding='utf-8'))
    if status.get('status') == 'running':
        write_json(status_path, {**status, 'status': 'failed', 'error':
                   f'Baseline worker exited before finishing (exit code {code}). Click RUN BASELINES to retry.'})


def tuning_key(training, validation, config, features):
    digest = hashlib.sha256()
    for frame in (training, validation):
        digest.update(frame.to_csv(index=False).encode())
        digest.update(str(frame.dtypes.to_dict()).encode())
    digest.update(json.dumps({'version': 1, 'target_proxy_policy': TARGET_PROXY_POLICY_VERSION,
                              'model': config['model'],
                              'features': list(features)}, sort_keys=True).encode())
    return digest.hexdigest()


def foreground_config(config, cache_path):
    result = copy.deepcopy(config)
    try:
        cached = json.loads(Path(cache_path).read_text(encoding='utf-8'))
        result['model'].update(cached['settings'])
    except (OSError, ValueError, KeyError):
        pass
    result['model'].update(decoder_conditioning_validation=False,
                           small_data_cross_validation=False,
                           automatic_baseline_comparison=False)
    return result


def make_foreground_engine(config, cache_path, *, device, split_profile):
    """Initialize both the active config and the adaptive-training request.

    Changing an existing engine.config alone is insufficient: fit resolves its
    settings from the request captured by the engine constructor.
    """
    from src.hybrid_engine import HybridNeuralEngine

    engine = HybridNeuralEngine(foreground_config(config, cache_path), device=device)
    engine.split_profile = copy.deepcopy(split_profile)
    return engine


def launch(config, training, validation, test, synthetic, target, features,
           results_folder, cache_path, *, tuning_training=None, tuning_validation=None):
    root = Path(results_folder)
    folder = root / 'background' / uuid.uuid4().hex
    folder.mkdir(parents=True)
    if (root / 'runtime_metrics.json').exists():
        shutil.copyfile(root / 'runtime_metrics.json', folder / 'runtime_metrics.json')
    # Pickle preserves categorical and numeric dtypes across the process boundary.
    for name, frame in [('training', training), ('validation', validation),
                        ('test', test), ('synthetic', synthetic)]:
        frame.to_pickle(folder / f'{name}.pkl')
    if tuning_training is not None and tuning_validation is not None:
        tuning_training.to_pickle(folder / 'tuning_training.pkl')
        tuning_validation.to_pickle(folder / 'tuning_validation.pkl')
    write_json(folder / 'request.json', {'config': config, 'target': target,
               'features': list(features), 'cache_path': str(Path(cache_path).resolve())})
    write_json(folder / 'status.json', {'status': 'running'})
    write_json(root / 'background_analysis.json', {'folder': str(folder.resolve())})
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', HYBRID_CLASSIFIER_JOBS='1')
    flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
             if os.name == 'nt' else 0)
    try:
        with (folder / 'worker.log').open('w', encoding='utf-8') as log:
            process = subprocess.Popen([sys.executable, '-u', '-m', 'backend.background_analysis', str(folder.resolve())],
                             cwd=Path(__file__).resolve().parents[1], env=env,
                             stdout=log, stderr=subprocess.STDOUT, creationflags=flags)
        if isinstance(process.pid, int):
            try:
                write_json(folder / 'worker.json', {'pid': process.pid,
                           'created': psutil.Process(process.pid).create_time()})
            except psutil.NoSuchProcess:
                pass
        threading.Thread(target=watch_worker, args=(process, folder), daemon=True).start()
    except Exception as error:
        write_json(folder / 'status.json', {'status': 'failed', 'error': str(error)})
        raise
    return folder


def run(folder, *, tune=True, baseline_epochs=None, baseline_gan_epochs=None, baseline_ctgan_epochs=None):
    folder = Path(folder)
    comparison_ready = False
    previous_threads = None
    try:
        write_json(folder / 'worker.json', {'pid': os.getpid(),
                   'created': psutil.Process().create_time()})
        write_json(folder / 'status.json', {'status': 'running', 'message': 'Preparing baseline comparison...'})
        import torch
        from backend import train_baselines, evaluate_baselines
        from src.hybrid_engine import HybridNeuralEngine
        from src.calibration_selection import CALIBRATION_CANDIDATES

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        request = json.loads((folder / 'request.json').read_text(encoding='utf-8'))
        config = request['config']
        if baseline_epochs is not None:
            config['model']['epochs'] = int(baseline_epochs)
        if baseline_gan_epochs is not None:
            config['model']['baseline_gan_epochs'] = int(baseline_gan_epochs)
        if baseline_ctgan_epochs is not None:
            config['model']['baseline_ctgan_epochs'] = int(baseline_ctgan_epochs)
        config['model']['hybrid_device'] = 'cpu'
        config['model']['baseline_device'] = 'cpu'
        config['paths'].update(synthetic_data=str(folder), results_dir=str(folder))
        training, validation, test, synthetic = [pd.read_pickle(folder / f'{name}.pkl')
                                                for name in ('training', 'validation', 'test', 'synthetic')]
        cache_path = Path(request['cache_path'])
        synthetic.to_csv(folder / 'synthetic_dataset.csv', index=False)
        def progress(model):
            write_json(folder / 'status.json', {'status': 'running', 'message': f'Training {model}...'})

        train_baselines.main(config, training_df=training, num_samples=len(synthetic),
                             include_gan=True, progress_callback=progress)
        write_json(folder / 'status.json', {'status': 'running', 'message': 'Evaluating baseline results...'})
        dashboard = evaluate_baselines.main(config, training_df=training, evaluation_df=test,
                                target_column=request['target'], tstr_features=request['features'],
                                full_real_df=pd.concat([training, validation, test], ignore_index=True),
                                include_gan=True)
        dashboard['Background analysis'] = {
            'tuning': json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {'status': 'pending' if tune else 'skipped'},
            'settings_apply_to': 'next_matching_training_run',
            'runtime_note': 'Baselines run on low-priority CPU; their timing is not comparable to foreground GPU training.'}
        write_json(folder / 'dashboard_data.json', dashboard)
        comparison_ready = True
        write_json(folder / 'status.json', {'status': 'running', 'comparison_ready': True,
                   'message': 'Comparison ready. Finalizing background analysis...'})
        if tune and not cache_path.exists():
            write_json(folder / 'status.json', {'status': 'running', 'comparison_ready': True, 'message': 'Comparison ready. Optional tuning continues...'})
            engine = HybridNeuralEngine(config, device='cpu')
            tuning_training = (pd.read_pickle(folder / 'tuning_training.pkl')
                               if (folder / 'tuning_training.pkl').exists() else training)
            tuning_validation = (pd.read_pickle(folder / 'tuning_validation.pkl')
                                 if (folder / 'tuning_validation.pkl').exists() else validation)
            engine.fit(tuning_training, validation_df=tuning_validation, tstr_features=request['features'])
            keys = {'hybrid_decoder_conditioning'}
            for _, settings in CALIBRATION_CANDIDATES:
                keys.update(settings)
            write_json(cache_path, {'settings': {key: engine.model_config[key] for key in keys
                                                if key in engine.model_config},
                       'calibration_selection': engine.calibration_selection,
                       'decoder_selection': engine.decoder_conditioning_selection,
                       'test_used_for_selection': False})
            del engine
        if cache_path.exists():
            dashboard['Background analysis']['tuning'] = json.loads(cache_path.read_text(encoding='utf-8'))
            write_json(folder / 'dashboard_data.json', dashboard)
        write_json(folder / 'status.json', {'status': 'completed', 'comparison_ready': True, 'test_used_for_selection': False,
                                           'settings_apply_to': 'next_matching_training_run'})
    except Exception as error:
        write_json(folder / 'status.json', {'status': 'failed', 'comparison_ready': comparison_ready, 'error': str(error)})
        raise
    finally:
        if previous_threads is not None:
            torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    run(sys.argv[1])
