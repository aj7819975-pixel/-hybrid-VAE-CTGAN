"""Read-only study results viewer. Run with python -m backend.results_app."""
from __future__ import annotations
import csv
import json
import math
import hashlib
import base64
import binascii
from io import BytesIO, StringIO
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from flask import Blueprint, Flask, current_app, jsonify, redirect, request, send_file, send_from_directory
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['Hybrid VAE-CTGAN', 'Standard VAE', 'Standard GAN', 'Standard CTGAN']
# id, title, unit, section, comparison key, evaluation CSV key, interpretation
METRICS = [
    ('mean', 'Mean similarity', '%', 'Statistical fidelity', 'Mean', 'Mean Similarity (%)', 'Numeric-column mean similarity to real data. Higher is closer; this is a similarity score, not the raw column mean.'),
    ('variance', 'Variance similarity', '%', 'Statistical fidelity', 'Population Variance', 'Population-Variance Similarity (%)', 'Numeric-column population-variance similarity (ddof=0). Higher is closer to the real data.'),
    ('correlation', 'Correlation similarity', '%', 'Statistical fidelity', 'Correlation', 'Correlation Similarity (%)', 'Similarity of numeric Pearson correlations. Higher indicates better preserved relationships.'),
    ('nnd', 'Nearest neighbor distance', 'distance', 'Diversity', 'Nearest Neighbor Distance', 'NND (Overfit Check)', 'Mean distance from synthetic rows to the nearest real row after numeric standardization. Near zero may indicate copying; larger is not automatically better.'),
    ('accuracy', 'Accuracy', '%', 'Usability', 'Accuracy', 'TSTR Accuracy (%)', 'TSTR: train a classifier on synthetic data and test on held-out real data. Percentage of correct predictions.'),
    ('precision', 'Precision', '%', 'Usability', 'Precision', 'TSTR Precision (%)', 'TSTR weighted precision: correct predictions for each predicted class, weighted by actual class support.'),
    ('recall', 'Recall', '%', 'Usability', 'Recall', 'TSTR Recall (%)', 'TSTR weighted recall: detected class members relative to actual class members, weighted by class support.'),
    ('f1', 'F1-score', '%', 'Usability', 'F1-score', 'TSTR F1-Score (%)', "TSTR weighted F1: the class-support-weighted average of each class's precision-recall harmonic mean."),
    ('execution', 'Execution time', 's', 'Computational performance', 'Execution Time (ms)', None, 'Recorded fit + generate + write time, converted from milliseconds to seconds. Lower is faster under matched conditions.'),
    ('latency', 'Latency', 'ms/row', 'Computational performance', 'Latency (ms)', None, 'Recorded total execution time divided by generated rows. This is amortized time per row, including training.'),
    ('memory', 'Memory usage', 'MB', 'Computational performance', 'Memory Usage (MB)', None, 'Measured peak CPU RAM increase plus peak GPU allocation increase where used. This is incremental memory, not total process memory.'),
]


def number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def read_json(path, since=None):
    if not path.exists() or (since is not None and path.stat().st_mtime < since):
        return {}
    with path.open(encoding='utf-8-sig') as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError(f'Invalid report: {path.name}')
    return data


def read_report(path, since=None):
    if not path.exists() or (since is not None and path.stat().st_mtime < since):
        return {}, {}
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'Metric', 'Score'}.issubset(reader.fieldnames or []):
            raise ValueError(f'Invalid evaluation columns: {path.name}')
        rows = list(reader)
    return ({row['Metric']: number(row['Score']) for row in rows},
            {row['Metric']: row.get('Details', '') for row in rows})


def runtime_value(entry, key):
    # Older reports used three zeroes as placeholders for missing telemetry.
    fields = ['Execution Time (ms)', 'Latency (ms)', 'Memory Usage (MB)']
    if not entry or all(number(entry.get(field)) in (0, None) for field in fields):
        return None
    value = number(entry.get(key))
    if value is None or value < 0:
        return None
    return value / 1000 if key == 'Execution Time (ms)' else value


def snapshot(folder, synthetic_folder=None, since=None):
    """Read saved reports only; never train, re-evaluate, or cross-fill runs."""
    folder = Path(folder).resolve()
    warnings = []
    scores, details = read_report(folder / 'evaluation_report.csv', since=since)
    runtime = read_json(folder / 'runtime_metrics.json', since=since).get(MODELS[0], {})
    comparison_folder = folder
    status = {'status': 'missing', 'message': 'Run the baseline comparison in the training app to populate Objective 3.'}
    marker = read_json(folder / 'background_analysis.json', since=since)
    if marker:
        candidate = Path(marker['folder'])
        comparison_folder = (candidate if candidate.is_absolute() else ROOT / candidate).resolve()
        if not comparison_folder.is_relative_to(folder):
            raise ValueError('The comparison folder must be inside the configured results folder.')
        status = read_json(comparison_folder / 'status.json', since=since) or {
            'status': 'running', 'message': 'Waiting for comparison reports.'}
    stale_marker = (folder / 'background_analysis.json').exists() and not marker
    ready = not stale_marker and (not marker or status.get('comparison_ready') or status.get('status') == 'completed')
    dashboard = read_json(comparison_folder / 'dashboard_data.json', since=since) if ready else {}
    if dashboard and not marker:
        status = {'status': 'completed', 'message': 'Saved baseline comparison loaded.'}
    if dashboard:
        warnings.append('Objective 3 uses one saved comparison snapshot. Its hybrid scores can differ from the latest standalone evaluation in Objective 2.')
    background = dashboard.get('Background analysis', {})
    if background.get('runtime_note'):
        warnings.append(background['runtime_note'])
    filenames = ['synthetic_dataset_comparison_report.csv', 'baseline_vae_comparison_report.csv',
                 'baseline_gan_comparison_report.csv', 'baseline_ctgan_comparison_report.csv']
    comparison_reports = {model: read_report(comparison_folder / name, since=since) for model, name in zip(MODELS, filenames)} if dashboard else {}
    detail_folder = folder if since is None or scores else folder / '.no-current-results'
    chart_data = numeric_charts(detail_folder, synthetic_folder) if since is None or scores else {'available': False}
    baseline_features = baseline_feature_details(
        detail_folder / 'cleaned_dataset.csv', comparison_folder
    ) if dashboard else []
    data_previews = dataset_previews(
        detail_folder / 'cleaned_dataset.csv', synthetic_folder,
        comparison_folder if dashboard else None,
    ) if since is None or scores else {}
    if chart_data.get('available'):
        mean_chart = chart_data.get('charts', {}).get('mean', {})
        mean_scores = [
            max(0.0, min(100.0, 100.0 * (1.0 - abs(real - synthetic) / max(abs(real), 1e-8))))
            for real, synthetic in zip(mean_chart.get('real', []), mean_chart.get('synthetic', []))
            if real is not None and synthetic is not None
        ]
        if mean_scores:
            scores['Mean Similarity (%)'] = round(sum(mean_scores) / len(mean_scores), 2)
        variance_chart = chart_data.get('charts', {}).get('variance', {})
        variance_scores = [
            max(0.0, min(100.0, 100.0 * (1.0 - abs(real - synthetic) / max(abs(real), 1e-8))))
            for real, synthetic in zip(variance_chart.get('real', []), variance_chart.get('synthetic', []))
            if real is not None and synthetic is not None
        ]
        if variance_scores:
            scores['Population-Variance Similarity (%)'] = round(sum(variance_scores) / len(variance_scores), 2)
        correlation_chart = chart_data.get('charts', {}).get('correlation', {})
        correlation_pairs = list(zip(
            correlation_chart.get('real', []),
            correlation_chart.get('synthetic', []),
        ))
        if correlation_chart.get('labels') is not None:
            mean_gap = sum(
                abs((real if real is not None else 0.0) - (synthetic if synthetic is not None else 0.0))
                for real, synthetic in correlation_pairs
            ) / len(correlation_pairs) if correlation_pairs else 0.0
            scores['Correlation Similarity (%)'] = round(max(0.0, min(100.0, 100.0 * (1.0 - mean_gap / 2.0))), 3)
    metric_rows = []
    for ident, title, unit, section, key, report_key, note in METRICS:
        value = runtime_value(runtime, key) if report_key is None else scores.get(report_key)
        if section == 'Usability' and scores.get('TSTR Available') == 0:
            value = None
        entries = {row.get('model'): row for row in dashboard.get(section, {}).get('data', [])}
        values, reasons = {}, {}
        for model in MODELS:
            entry = entries.get(model, {})
            model_scores, model_details = comparison_reports.get(model, ({}, {}))
            if not entry:
                values[model] = None
            elif section == 'Usability' and (entry.get('Available') is False or model_scores.get('TSTR Available') == 0):
                values[model] = None
                reasons[model] = model_details.get('TSTR Available') or entry.get('Reason') or 'Classification evaluation unavailable.'
            elif report_key is None:
                values[model] = runtime_value(entry, key)
            elif report_key in model_scores:
                values[model] = model_scores[report_key]
            else:
                raw = number(entry.get(key))
                values[model] = raw * 100 if raw is not None and unit == '%' else raw
        metric_rows.append({'id': ident, 'title': title, 'unit': unit, 'section': section,
                            'note': note, 'hybrid': value, 'comparison': values, 'reasons': reasons})
    if scores.get('TSTR Available') == 0:
        warnings.append(details.get('TSTR Available') or 'The latest run has no valid TSTR evaluation.')
    elif details.get('TSTR Available'):
        warnings.append(details['TSTR Available'])
    if scores.get('TSTR Excluded Target Proxy Count', 0):
        warnings.append('Primary TSTR excludes detected target proxies: ' + details.get('TSTR Excluded Target Proxy Count', ''))
    trtr = trtr_scores(detail_folder, synthetic_folder)
    reference = dashboard.get('Real-data reference', {})
    reference = {key: number(reference.get(key)) * 100 if number(reference.get(key)) is not None and reference.get('Available') is not False else None
                 for key in ('Accuracy', 'Precision', 'Recall', 'F1-score')}
    return {
        'models': MODELS, 'metrics': metric_rows, 'warnings': warnings,
        'evaluation_cards': evaluation_cards(scores) + [{'label': row['title'], 'value': row['hybrid'], 'unit': '%'} for row in trtr],
        'baseline_feature_details': baseline_features,
        'data_previews': data_previews,
        'trtr_metrics': trtr,
        'numeric_charts': chart_data if since is None or scores else {'available': False, 'reason': 'Generate a dataset to view results.'},
        'comparison_status': status, 'has_comparison': bool(dashboard),
        'has_hybrid': bool(scores), 'reference': reference,
        'sources': {'hybrid': 'evaluation_report.csv', 'comparison': str(comparison_folder.relative_to(folder)).replace('\\', '/') + '/dashboard_data.json'},
        'test_rows': scores.get('TSTR Evaluation Rows'), 'sample_count': runtime.get('Sample Count'),
        'comparison_sample_counts': {row['model']: row.get('Sample Count') for row in dashboard.get('Computational performance', {}).get('data', []) if row.get('model') in MODELS},
    }


viewer = Blueprint('study_results', __name__)


def evaluation_cards(scores):
    fields = [
        ('Mean Similarity', 'Mean Similarity (%)', '%'),
        ('Population-Variance Similarity', 'Population-Variance Similarity (%)', '%'),
        ('Correlation Similarity', 'Correlation Similarity (%)', '%'),
    ]
    cards = []
    for label, key, unit in fields:
        value = scores.get(key)
        if (key.startswith('TSTR ') and scores.get('TSTR Available') == 0) or (key == 'Gower NND Ratio' and scores.get('Gower NND Ratio Available') == 0):
            value = None
        cards.append({'label': label, 'value': value, 'unit': unit})
    return cards



def trtr_scores(folder, synthetic_folder):
    saved = confusion_matrices(folder, synthetic_folder)
    entry = saved.get('real', {})
    values = [None]*4
    if entry.get('available') and entry.get('total', 0) > 0:
        total = entry['total']
        precision = recall = f1 = 0.0
        for counts in entry['per_class'].values():
            tp, fp, fn = counts['tp'], counts['fp'], counts['fn']
            support = tp+fn
            p = tp/(tp+fp) if tp+fp else 0
            r = tp/support if support else 0
            precision += support*p
            recall += support*r
            f1 += support*(2*p*r/(p+r) if p+r else 0)
        values = [entry['correct']/total*100, precision/total*100, recall/total*100, f1/total*100]
    reason = entry.get('reason') or saved.get('reason') or 'No matching real-data predictions are saved.'
    note = 'TRTR: train on real training data, test on held-out real data. Precision, recall and F1 are class-support weighted.'
    return [{'id': 'trtr-'+ident, 'title': 'TRTR '+title, 'unit': '%', 'section': 'Usability',
             'hybrid': value, 'comparison': {}, 'reasons': {}, 'note': note if value is not None else reason}
            for ident, title, value in zip(('accuracy','precision','recall','f1'), ('Accuracy','Precision','Recall','F1-score'), values)]


def confusion_matrices(folder, synthetic_folder):
    """Read exact saved TRTR/TSTR counts only when their source hashes match."""
    unavailable = {'available': False, 'reason': 'Generate and evaluate data to save the real and synthetic confusion matrices.'}
    try:
        payload = read_json(Path(folder) / 'matrix' / 'confusion_matrices.json')
        if not payload or not payload.get('available'):
            return {**unavailable, 'reason': payload.get('reason', unavailable['reason'])}
        if not synthetic_folder:
            return unavailable
        synthetic_folder = Path(synthetic_folder).resolve()
        manifest = read_json(synthetic_folder / 'synthetic_manifest.json')
        synthetic_path = (synthetic_folder / manifest.get('latest_filename', 'synthetic_dataset.csv')).resolve()
        if not synthetic_path.is_relative_to(synthetic_folder):
            return unavailable
        paths = {'synthetic_path': synthetic_path, 'report_path': Path(folder) / 'evaluation_report.csv',
                 'real_path': Path(folder) / 'cleaned_dataset.csv'}
        digests = payload.get('source_digests', {})
        if not {'synthetic_path', 'report_path'}.issubset(digests):
            return {**unavailable, 'reason': 'The saved matrices have no matching evaluation reference. Generate again to refresh them.'}
        for key, digest in digests.items():
            if key not in paths or not paths[key].exists():
                return unavailable
            with paths[key].open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != digest:
                return {**unavailable, 'reason': 'The dataset or evaluation changed. Generate again to refresh the confusion matrices.'}
        result = {'available': True, 'target_column': payload.get('target_column', ''),
                  'source': 'Saved predictions from the matching evaluation. Rows = actual; columns = predicted.'}
        for source in ('real', 'synthetic'):
            entry = payload.get(source, {})
            if not entry.get('available'):
                result[source] = {'available': False, 'reason': entry.get('reason', 'No saved predictions for this evaluation.')}
                continue
            labels, matrix = entry.get('class_names', []), entry.get('matrix', [])
            if not labels or len(matrix) != len(labels) or any(not isinstance(row, list) or len(row) != len(labels) for row in matrix):
                raise ValueError('Invalid confusion matrix dimensions.')
            if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for row in matrix for value in row):
                raise ValueError('Invalid confusion matrix counts.')
            total = sum(sum(row) for row in matrix)
            correct = sum(matrix[i][i] for i in range(len(labels)))
            per_class = {}
            for i, label in enumerate(labels):
                tp = matrix[i][i]
                fp = sum(row[i] for row in matrix) - tp
                fn = sum(matrix[i]) - tp
                per_class[str(label)] = {'tp': tp, 'fp': fp, 'fn': fn, 'tn': total - tp - fp - fn}
            result[source] = {'available': total > 0, 'class_names': list(map(str, labels)), 'matrix': matrix,
                              'total': total, 'correct': correct, 'accuracy': round(correct/total*100, 2) if total else None,
                              'per_class': per_class}
        result['available'] = any(result[key]['available'] for key in ('real', 'synthetic'))
        return result
    except (OSError, ValueError, TypeError, KeyError) as error:
        return {**unavailable, 'reason': f'The saved matrices could not be loaded: {error}'}


def numeric_charts(folder, synthetic_folder):
    """Column statistics for the same real/synthetic preview used by the studio.

    These descriptive plots use the cleaned source, not the private TSTR holdout.
    Scalar similarity cards continue to come from the evaluation report.
    """
    if not synthetic_folder:
        return {'available': False, 'reason': 'No synthetic data folder is configured.'}
    try:
        import pandas as pd
        synthetic_folder = Path(synthetic_folder).resolve()
        manifest = read_json(synthetic_folder / 'synthetic_manifest.json')
        synthetic_path = (synthetic_folder / manifest.get('latest_filename', 'synthetic_dataset.csv')).resolve()
        if not synthetic_path.is_relative_to(synthetic_folder):
            raise ValueError('Invalid synthetic data path.')
        real = pd.read_csv(Path(folder) / 'cleaned_dataset.csv')
        synthetic = pd.read_csv(synthetic_path)
        if list(real.columns) != list(synthetic.columns):
            raise ValueError('The real and synthetic datasets have different columns. Generate again to refresh them.')
        labels = real.select_dtypes(include='number').columns.tolist()
        if not labels:
            return {'available': False, 'reason': 'No numeric columns are available for mean, variance, or correlation plots.'}
        synthetic = synthetic[labels].apply(pd.to_numeric, errors='coerce')
        charts = {}
        for ident, operation, unit in [('mean', 'mean', 'Mean'), ('variance', 'var', 'Population variance')]:
            arguments = {'ddof': 0} if operation == 'var' else {}
            charts[ident] = {'labels': labels, 'real': [number(v) for v in getattr(real[labels], operation)(**arguments)],
                             'synthetic': [number(v) for v in getattr(synthetic, operation)(**arguments)], 'unit': unit}
        real_corr, synth_corr = real[labels].corr(), synthetic.corr()
        pairs = [(a, b) for i, a in enumerate(labels) for b in labels[i+1:]]
        charts['correlation'] = {'labels': [a + ' / ' + b for a, b in pairs],
                                'real': [number(real_corr.loc[a, b]) for a, b in pairs],
                                'synthetic': [number(synth_corr.loc[a, b]) for a, b in pairs], 'unit': 'Pearson correlation'}
        heatmaps = {'labels': labels, 'real': [[number(v) for v in row] for row in real_corr.values],
                    'synthetic': [[number(v) for v in row] for row in synth_corr.values]}
        # Match the studio's descriptive NND preview, capped at 1,000 rows per source.
        import numpy as np
        from sklearn.preprocessing import StandardScaler
        from sklearn.neighbors import NearestNeighbors
        r = real[labels].replace([np.inf, -np.inf], np.nan).fillna(0).iloc[:1000]
        y = synthetic.replace([np.inf, -np.inf], np.nan).fillna(0).iloc[:1000]
        diversity = None
        if len(r) and len(y):
            scaler = StandardScaler().fit(r)
            distances = NearestNeighbors(n_neighbors=1).fit(scaler.transform(r)).kneighbors(scaler.transform(y))[0].ravel()
            counts, edges = np.histogram(distances, bins=20)
            q1, median, q3 = np.percentile(distances, [25, 50, 75])
            iqr = q3-q1
            inside = distances[(distances >= q1-1.5*iqr) & (distances <= q3+1.5*iqr)]
            diversity = {'counts': counts.tolist(), 'edges': edges.tolist(),
                         'q1': float(q1), 'median': float(median), 'q3': float(q3),
                         'low': float(inside.min()), 'high': float(inside.max()),
                         'outliers': distances[(distances < q1-1.5*iqr) | (distances > q3+1.5*iqr)].tolist(),
                         'maximum': float(distances.max()), 'count': len(distances), 'reference_count': len(r),
                         'note': 'Descriptive NND preview: up to the first 1,000 rows per dataset; numeric features standardized using the real reference. This can differ from the held-out NND score.'}
        return {'available': True, 'charts': charts, 'heatmaps': heatmaps, 'diversity': diversity, 'real_rows': len(real), 'synthetic_rows': len(synthetic),
                'source': 'Cleaned real source and latest generated synthetic dataset. These plots are descriptive; TSTR uses held-out real test rows.'}
    except (OSError, ValueError, TypeError, KeyError) as error:
        return {'available': False, 'reason': str(error)}


def dataset_previews(real_path, synthetic_folder, comparison_folder=None):
    """Return edge rows for every feature and full before/after instance counts."""
    import pandas as pd

    try:
        real = pd.read_csv(real_path)
        sources = {}
        if synthetic_folder:
            folder = Path(synthetic_folder).resolve()
            manifest = read_json(folder / 'synthetic_manifest.json')
            latest = (folder / manifest.get('latest_filename', 'synthetic_dataset.csv')).resolve()
            if latest.is_relative_to(folder) and latest.exists():
                sources[MODELS[0]] = latest
        if comparison_folder:
            folder = Path(comparison_folder)
            for model, filename in zip(MODELS, ['synthetic_dataset.csv', 'baseline_vae.csv', 'baseline_gan.csv', 'baseline_ctgan.csv']):
                path = folder / filename
                if path.exists():
                    sources[model] = path

        def safe_rows(frame):
            records = []
            last_index = len(frame) - 1
            indexes = list(range(len(frame))) if len(frame) <= 10 else [*range(5), *range(last_index - 4, last_index + 1)]
            for index in indexes:
                values = frame.iloc[index].tolist()
                row = {}
                for column, value in zip(frame.columns, values):
                    if pd.isna(value) or (isinstance(value, (int, float)) and not math.isfinite(value)):
                        row[str(column)] = None
                    elif hasattr(value, 'item'):
                        row[str(column)] = value.item()
                    else:
                        row[str(column)] = value if isinstance(value, (str, int, float, bool)) else str(value)
                records.append({'row_number': index + 1, 'values': row})
            return records

        result = {}
        for model, path in sources.items():
            synthetic = pd.read_csv(path)
            columns = [str(column) for column in real.columns]
            if not columns:
                continue
            synthetic_view = synthetic.reindex(columns=columns)
            result[model] = {
                'columns': columns,
                'real_rows': int(len(real)),
                'synthetic_rows': int(len(synthetic)),
                'real': safe_rows(real[columns]),
                'synthetic': safe_rows(synthetic_view),
            }
        return result
    except (OSError, ValueError, TypeError, KeyError):
        return {}


def baseline_feature_details(real_path, comparison_folder):
    """Return full-data mean, variance and pairwise correlation by model."""
    try:
        import numpy as np
        import pandas as pd

        real = pd.read_csv(real_path)
        models_and_files = [
            ('Hybrid VAE-CTGAN', 'synthetic_dataset.csv'),
            ('Standard VAE', 'baseline_vae.csv'),
            ('Standard GAN', 'baseline_gan.csv'),
            ('Standard CTGAN', 'baseline_ctgan.csv'),
        ]
        numeric = real.select_dtypes(include='number')
        rows = []
        for model, filename in models_and_files:
            path = Path(comparison_folder) / filename
            if not path.exists():
                continue
            synthetic = pd.read_csv(path)
            columns = [column for column in numeric.columns if column in synthetic.columns]
            if not columns:
                continue
            real_values = numeric[columns]
            synthetic_values = synthetic[columns].apply(pd.to_numeric, errors='coerce')
            for metric, operation in (('Mean', 'mean'), ('Variance', 'variance')):
                real_stats = getattr(real_values, 'mean' if operation == 'mean' else 'var')(
                    **({'ddof': 0} if operation == 'variance' else {})
                )
                synthetic_stats = getattr(synthetic_values, 'mean' if operation == 'mean' else 'var')(
                    **({'ddof': 0} if operation == 'variance' else {})
                )
                for column in columns:
                    real_value = number(real_stats[column])
                    synthetic_value = number(synthetic_stats[column])
                    similarity = None
                    if real_value is not None and synthetic_value is not None:
                        similarity = max(0.0, min(
                            100.0,
                            100.0 * (1.0 - abs(real_value - synthetic_value) / max(abs(real_value), 1e-8)),
                        ))
                    rows.append({
                        'model': model, 'metric': metric, 'feature': str(column),
                        'real': real_value, 'synthetic': synthetic_value,
                        'real_rows': int(len(real_values)), 'synthetic_rows': int(len(synthetic_values)),
                        'similarity': round(similarity, 2) if similarity is not None else None,
                    })
            real_corr, synthetic_corr = real_values.corr(), synthetic_values.corr()
            for index, left in enumerate(columns):
                for right in columns[index + 1:]:
                    real_value = number(real_corr.loc[left, right])
                    synthetic_value = number(synthetic_corr.loc[left, right])
                    real_for_score = real_value if real_value is not None else 0.0
                    synthetic_for_score = synthetic_value if synthetic_value is not None else 0.0
                    similarity = max(0.0, min(
                        100.0,
                        100.0 * (1.0 - abs(real_for_score - synthetic_for_score) / 2.0),
                    ))
                    rows.append({
                        'model': model, 'metric': 'Correlation',
                        'feature': f'{left} × {right}', 'real': real_value,
                        'synthetic': synthetic_value, 'real_rows': int(len(real_values)),
                        'synthetic_rows': int(len(synthetic_values)),
                        'similarity': round(similarity, 2),
                    })
        return rows
    except (OSError, ValueError, TypeError, KeyError):
        return []


@viewer.post('/api/study-results/export')
def export_graph():
    """Return a real file attachment rather than a browser-local blob URL."""
    if request.content_length is not None and request.content_length > 16 * 1024 * 1024:
        return jsonify(error='The graph image is too large.'), 413
    request.max_form_memory_size = 16 * 1024 * 1024
    extension = request.form.get('format', '')
    try:
        content = request.form.get('content', '')
        if extension == 'png':
            raw = base64.b64decode(content, validate=True)
            if len(raw) < 33 or raw[:8] != b'\x89PNG\r\n\x1a\n' or raw[12:16] != b'IHDR':
                raise ValueError('Invalid PNG image.')
            width, height = struct.unpack('>II', raw[16:24])
            if not (0 < width <= 10000 and 0 < height <= 10000):
                raise ValueError('Invalid PNG dimensions.')
            mime = 'image/png'
        elif extension == 'svg':
            if '<!DOCTYPE' in content.upper() or '<!ENTITY' in content.upper():
                raise ValueError('Invalid SVG document.')
            root = ET.fromstring(content)
            if root.tag.split('}')[-1] != 'svg':
                raise ValueError('Invalid SVG image.')
            for node in root.iter():
                if node.tag.split('}')[-1] not in {'svg', 'g', 'rect', 'text', 'line', 'title', 'tspan'}:
                    raise ValueError('Unsupported SVG element.')
                if any(key.lower().startswith('on') or 'href' in key.lower() or 'url(' in value.lower() for key, value in node.attrib.items()):
                    raise ValueError('Unsupported SVG attribute.')
            raw, mime = content.encode('utf-8'), 'image/svg+xml'
        else:
            raise ValueError('Choose PNG or SVG.')
        name = request.form.get('name', 'study-graph')
        name = ''.join(char for char in name if char.isascii() and (char.isalnum() or char in '-_'))[:100] or 'study-graph'
        response = send_file(BytesIO(raw), mimetype=mime, as_attachment=True, download_name=f'{name}.{extension}', max_age=0)
        response.headers['X-Content-Type-Options'] = 'nosniff'
        return response
    except (ValueError, binascii.Error, ET.ParseError) as error:
        return jsonify(error=str(error)), 400



@viewer.get('/study-results')
@viewer.get('/study-results/')
def index():
    return send_from_directory(ROOT / 'frontend' / 'results', 'index.html')


@viewer.get('/study-results/assets/<path:filename>')
def asset(filename):
    return send_from_directory(ROOT / 'frontend' / 'results', filename)


@viewer.get('/api/study-results')
def data():
    try:
        # This page is a saved-results viewer. Keep its reports visible across
        # backend restarts so the preview and full-data exports still work.
        response = jsonify(snapshot(current_app.config['RESULTS_FOLDER'], current_app.config.get('SYNTHETIC_FOLDER')))
        response.headers['Cache-Control'] = 'no-store'
        return response
    except (OSError, ValueError, KeyError, TypeError) as error:
        return jsonify(error=f'Saved reports are unavailable or being updated. Refresh to retry. {error}'), 503


def dataset_download_path(model, side):
    """Resolve an allowlisted full-data CSV for the before/after preview."""
    if model not in MODELS or side not in {'real', 'synthetic'}:
        return None
    results_folder = Path(current_app.config['RESULTS_FOLDER']).resolve()
    if side == 'real':
        path = results_folder / 'cleaned_dataset.csv'
        return path if path.is_file() else None

    comparison_folder = results_folder
    marker = read_json(results_folder / 'background_analysis.json')
    if marker:
        candidate = Path(marker.get('folder', ''))
        comparison_folder = (candidate if candidate.is_absolute() else ROOT / candidate).resolve()
        if not comparison_folder.is_relative_to(results_folder):
            return None
    filenames = {
        'Hybrid VAE-CTGAN': 'synthetic_dataset.csv',
        'Standard VAE': 'baseline_vae.csv',
        'Standard GAN': 'baseline_gan.csv',
        'Standard CTGAN': 'baseline_ctgan.csv',
    }
    comparison_path = comparison_folder / filenames[model]
    dashboard = read_json(comparison_folder / 'dashboard_data.json')
    if dashboard and comparison_path.is_file():
        return comparison_path
    if model == 'Hybrid VAE-CTGAN' and current_app.config.get('SYNTHETIC_FOLDER'):
        synthetic_folder = Path(current_app.config['SYNTHETIC_FOLDER']).resolve()
        manifest = read_json(synthetic_folder / 'synthetic_manifest.json')
        path = (synthetic_folder / manifest.get('latest_filename', 'synthetic_dataset.csv')).resolve()
        if path.is_relative_to(synthetic_folder) and path.is_file():
            return path
    return None


@viewer.get('/api/study-results/download-dataset')
def download_dataset():
    model = request.args.get('model', '')
    side = request.args.get('side', '')
    path = dataset_download_path(model, side)
    if path is None:
        return jsonify(error='The requested dataset is not available.'), 404
    # Add a stable 1-based row number to exported data so records remain easy
    # to count and reference when opened in a spreadsheet.
    with path.open('r', encoding='utf-8-sig', newline='') as source:
        reader = csv.reader(source)
        headers = next(reader, [])
        output = StringIO(newline='')
        writer = csv.writer(output)
        writer.writerow(['#', *headers])
        integer_columns = {
            index for index, header in enumerate(headers)
            if header.strip().casefold() == 'year level' or 'lms' in header.casefold()
        }
        for row_number, row in enumerate(reader, start=1):
            for index in integer_columns:
                if index < len(row):
                    try:
                        year_value = float(row[index])
                        if math.isfinite(year_value) and year_value.is_integer():
                            row[index] = str(int(year_value))
                    except (TypeError, ValueError):
                        pass
            writer.writerow([row_number, *row])
    safe_model = model.lower().replace(' ', '-')
    response = send_file(BytesIO(output.getvalue().encode('utf-8-sig')), mimetype='text/csv', as_attachment=True,
                         download_name=f'{side}-{safe_model}-dataset.csv', max_age=0)
    response.headers['Cache-Control'] = 'no-store'
    response.headers['X-Content-Type-Options'] = 'nosniff'
    return response


def create_app(results_folder=None):
    application = Flask(__name__, static_folder=None)
    if results_folder is None:
        config = yaml.safe_load((ROOT / 'config.yaml').read_text(encoding='utf-8'))
        results_folder = ROOT / config['paths']['results_dir']
    application.config['RESULTS_FOLDER'] = str(results_folder)
    if 'config' in locals():
        application.config['SYNTHETIC_FOLDER'] = str(ROOT / config['paths']['synthetic_data'])
    application.register_blueprint(viewer)
    application.add_url_rule('/', 'home', lambda: redirect('/study-results'))
    return application


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Open the separate, read-only study results website.')
    parser.add_argument('--port', type=int, default=5001)
    args = parser.parse_args()
    create_app().run(host='127.0.0.1', port=args.port, debug=False)
