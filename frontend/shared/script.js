document.addEventListener("DOMContentLoaded", () => {
    // ==========================================
    // 1. UI & CONFIGURATION INITIALIZATION
    // ==========================================
    if (typeof lucide !== 'undefined') lucide.createIcons();

  // --- NAVIGATION TAB LOGIC ---
  const navItems = document.querySelectorAll('.nav-item');
  const menuPanels = document.querySelectorAll('.menu-panel');

  navItems.forEach(item => {
    item.addEventListener('click', () => {
      // 1. Remove the 'active' class from all buttons and panels
      navItems.forEach(nav => nav.classList.remove('active'));
      menuPanels.forEach(panel => panel.classList.remove('active'));

      // 2. Add the 'active' class to the specific button you just clicked
      item.classList.add('active');

      // 3. Find the matching panel using the data-target attribute and make it active
      const targetId = item.getAttribute('data-target');
      const targetPanel = document.getElementById(targetId);
      
      if (targetPanel) {
        targetPanel.classList.add('active');
      }
    });
  });
    
    // TO THIS (Dynamic URL):
    const API_URL = window.location.origin;
    const APP_SCOPE = document.body?.dataset?.appScope || 'admin';
    const HAS_BASELINE_UI = Boolean(document.getElementById('panel-baseline'));
    const visiblePretrainedOptions = options => (options || []).filter(
        option => String(option.category || '').toLowerCase() !== 'cybersecurity'
    );
    const DATA_API_BASE = APP_SCOPE === 'user' ? `${API_URL}/api/user` : `${API_URL}/api`;
    let activeJobId = APP_SCOPE === 'user' ? localStorage.getItem('hybrid-active-job-id') : null;

    function dataApiUrl(endpoint) {
        const base = `${DATA_API_BASE}/${endpoint}`;
        if (APP_SCOPE !== 'user' || !activeJobId) return base;
        const separator = base.includes('?') ? '&' : '?';
        return `${base}${separator}job_id=${encodeURIComponent(activeJobId)}`;
    }

    function statusApiUrl() {
        if (APP_SCOPE === 'user') {
            return activeJobId
                ? `${DATA_API_BASE}/jobs/${encodeURIComponent(activeJobId)}/status`
                : null;
        }
        return `${API_URL}/api/status`;
    }

    function downloadApiUrl() {
        if (APP_SCOPE === 'user' && activeJobId) {
            return `${DATA_API_BASE}/jobs/${encodeURIComponent(activeJobId)}/download`;
        }
        return `${DATA_API_BASE}/download`;
    }
    const colorReal = '#2563eb';
    const colorSynth = '#7c3aed';
    let activeReportId = null;
    const graphInterpretationCategories = [
        "Statistical fidelity",
        "Diversity",
        "Machine learning usability"
    ];
    const graphInterpretationContexts = {
        "Statistical fidelity": "Statistical fidelity shows how closely the generated data matches the real data's averages, spread, category distributions, and feature relationships.",
        "Diversity": "Diversity checks whether generated rows vary naturally instead of being too similar to the real records used to build the model.",
        "Machine learning usability": "Machine learning usability shows whether a model trained on synthetic data can correctly predict the target in real holdout data."
    };
    let currentGraphInterpretationIdx = 0;
    let graphInterpretationData = {};
    
    const config = { responsive: true, displayModeBar: false };
    const layoutBase = {
        paper_bgcolor: 'rgba(0,0,0,0)',
        plot_bgcolor: 'rgba(0,0,0,0)',
        font: { color: '#334155', family: '"JetBrains Mono", monospace', size: 10 },
        margin: { t: 20, b: 20, l: 40, r: 15 },
        xaxis: { gridcolor: '#e5e7eb', zerolinecolor: '#cbd5e1' },
        yaxis: { gridcolor: '#e5e7eb', zerolinecolor: '#cbd5e1' }
    };

    // Initialize layout frameworks
    safeNewPlot('chart-mean', [], { ...layoutBase, barmode: 'group' }, config);
    safeNewPlot('chart-variance', [], { ...layoutBase, barmode: 'group' }, config);
    safeNewPlot('chart-category-distribution', [], { ...layoutBase, yaxis: { ...layoutBase.yaxis, range: [0, 100] } }, config);
    safeNewPlot('chart-categorical-association', [], { ...layoutBase, yaxis: { ...layoutBase.yaxis, range: [0, 100] } }, config);
    safeNewPlot('chart-nnd-hist', [], layoutBase, config);
    safeNewPlot('chart-nnd-box', [], layoutBase, config);
    safeNewPlot('chart-heatmap-real', [], layoutBase, config);
    safeNewPlot('chart-heatmap-synth', [], layoutBase, config);
    function hasElement(id) {
    return Boolean(document.getElementById(id));
}

function setText(id, value) {
    const element = document.getElementById(id);
    if (element) element.textContent = value;
}

function safeNewPlot(id, data = [], layout = {}, plotConfig = {}) {
    const element = document.getElementById(id);
    if (!element || typeof Plotly === 'undefined') return;

    try {
        Plotly.newPlot(element, data, layout, plotConfig);
    } catch (error) {
        console.warn(`Plotly newPlot failed for #${id}:`, error);
    }
}

function safeReact(id, data = [], layout = {}, plotConfig = {}) {
    const element = document.getElementById(id);
    if (!element || typeof Plotly === 'undefined') return;

    try {
        Plotly.react(element, data, layout, plotConfig);
    } catch (error) {
        console.warn(`Plotly react failed for #${id}:`, error);
    }
}

    const miniMetricLayout = { ...layoutBase, margin: {t:25, b:20, l:30, r:10}, showlegend: false };
    safeNewPlot('chart-acc', [], miniMetricLayout, config);
    safeNewPlot('chart-prec', [], miniMetricLayout, config);
    safeNewPlot('chart-rec', [], miniMetricLayout, config);
    safeNewPlot('chart-f1', [], miniMetricLayout, config);
    const fileInput = document.getElementById('file-input');
    const fileNameDisplay = document.getElementById('file-name-display');
    if (fileInput) {
        fileInput.addEventListener('change', (e) => {
            if (fileNameDisplay) fileNameDisplay.textContent = e.target.files?.[0]?.name || 'No file selected';
        });
    }

    const escapeHtml = (value) => String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');

    function renderRunState(state) {
        if (!state || typeof state !== 'object') return;
        renderGenerationProgress(state);
        renderModelActivity(state.model_activity || {});
        renderTrainingLogs(state.logs || []);
        renderReportCenter(state.reports || {});
    }

    function generationProgressView(state, now, fallbackStart) {
        const status = String(state.status || '');
        const failed = state.job?.status === 'failed' || /error|failed/i.test(status);
        const complete = !failed && (state.job?.status === 'completed'
            || (['generation', 'pretrained_evaluation'].includes(state.operation) && state.results_ready === true));
        const steps = Array.isArray(state.steps) ? state.steps : [];
        const starts = steps.map(step => Number(step.started_at)).filter(value => Number.isFinite(value) && value > 0);
        const ends = steps.map(step => Number(step.ended_at)).filter(value => Number.isFinite(value) && value > 0);
        const active = !failed && !complete && (['queued', 'running'].includes(state.job?.status)
            || (['generation', 'pretrained_evaluation'].includes(state.operation) && state.results_ready !== true));
        const start = starts.length ? Math.min(...starts) : (active ? fallbackStart : null);
        const end = complete || failed ? (ends.length ? Math.max(...ends) : start) : now;
        const seconds = start ? Math.max(0, Math.floor((end - start) / 1000)) : 0;
        const numericProgress = Number(state.progress);
        return {
            progress: complete ? 100 : Math.min(100, Math.max(0, Number.isFinite(numericProgress) ? numericProgress : 0)),
            elapsed: `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`,
            label: failed ? (state.job?.error || state.error || status) : complete ? 'Results ready' : active ? (status || 'Preparing generation...') : 'Ready for a dataset',
            badge: failed ? 'FAILED' : complete ? 'ONLINE' : active ? 'PROCESSING' : 'IDLE',
            icon: failed ? 'alert-circle' : complete ? 'check-circle' : active ? 'activity' : 'circle-dot',
            color: failed ? '#dc2626' : active ? '#b45309' : '#15803d',
            background: failed ? '#fee2e2' : active ? '#fef3c7' : '#dcfce7'
        };
    }

    function renderGenerationProgress(state) {
        // Initial page load and polling must paint the same saved run state.
        const view = generationProgressView(state, Date.now(), trainingStartTime);
        if (progressText) progressText.textContent = `${view.progress}%`;
        if (progressFill) progressFill.style.strokeDashoffset = 251.32 * (1 - view.progress / 100);
        setText('lbl-elapsed-time', `Elapsed: ${view.elapsed}`);
        const runStatus = document.getElementById('lbl-run-status');
        if (runStatus) runStatus.innerHTML = `<i data-lucide="${view.icon}" class="icon-small"></i> ${escapeHtml(view.label)}`;
        if (statusBadge) {
            statusBadge.textContent = view.badge;
            statusBadge.style.color = view.color;
            statusBadge.style.background = view.background;
        }
        if (typeof lucide !== 'undefined') lucide.createIcons();
    }

    function resetRunDisplay() {
        renderModelActivity({});
        renderTrainingLogs([]);
        renderConfusionMatrices({ available: false, reason: 'Generate a dataset to view the confusion matrices.' });
        setText('meanSimilarity', '-');
        setText('varianceSimilarity', '-');
        setText('categoryDistributionSimilarity', '-');
        setText('categoricalAssociationSimilarity', '-');
        setText('correlationSimilarity', '-');
        setText('correlation-chart-score', '—');
        setText('mmd', '-');
        setText('gowerNndRatio', '-');
        setText('accuracy', '-');
        setText('precision', '-');
        setText('recall', '-');
        setText('f1', '-');
        setText('tstrProxyNote', 'Target proxy check will appear after evaluation.');
        renderGwaComparison(null);
        setText('trainingSimilarity', '-');
        setText('holdoutSimilarity', '-');
        setText('statisticalFidelityGap', '-');
        setText('trainingTstrF1', '-');
        setText('holdoutTstrF1', '-');
        setText('tstrF1Gap', '-');
        setText('trainingNnd', '-');
        setText('holdoutNnd', '-');
        setText('nndGap', '-');
        setText('fitDiagnosisVerdict', 'Generate a dataset');
        setText('fitDiagnosisDescription', 'The diagnosis will appear after evaluation.');
        const fitInterpretation = document.getElementById('fitDiagnosisInterpretation');
        if (fitInterpretation) fitInterpretation.innerHTML = '<div class="interpretation-item"><strong>How to read this</strong><span>Generate and evaluate data to receive a metric-by-metric interpretation.</span></div>';
        setText('real-preview-count', '-');
        setText('synthetic-preview-count', '-');
        setText('user-generated-count', '-');
        setText('lbl-elapsed-time', 'Elapsed: 00:00');
        setText('val-exec-time', '-');
        setText('val-latency', '-');
        setText('val-memory', '—');
        setText('user-verdict-text', 'READY FOR A DATASET');
        setText('user-verdict-desc', 'Generate a dataset to receive a clear quality assessment and downloadable results.');
        setText('user-explain-mean', 'No deployment session active.');
        setText('user-explain-var', 'No deployment session active.');
        setText('user-explain-categorical', 'No deployment session active.');
        setText('user-explain-categorical-association', 'No deployment session active.');

        if (progressText) progressText.textContent = '0%';
        if (progressFill) progressFill.style.strokeDashoffset = 251.32;
        if (statusBadge) {
            statusBadge.textContent = APP_SCOPE === 'user' ? 'IDLE' : 'ONLINE';
            statusBadge.style.color = APP_SCOPE === 'user' ? '#ffaa00' : '#15803d';
            statusBadge.style.background = APP_SCOPE === 'user' ? '' : '#dcfce7';
        }

        const runStatus = document.getElementById('lbl-run-status');
        if (runStatus) {
            runStatus.innerHTML = `<i data-lucide="circle-dot" class="icon-small"></i> Ready for a dataset`;
            if (typeof lucide !== 'undefined') lucide.createIcons();
        }

        const clearTable = (tableId) => {
            const table = document.getElementById(tableId);
            if (!table) return;
            const thead = table.querySelector('thead tr');
            const tbody = table.querySelector('tbody');
            if (thead) thead.innerHTML = '';
            if (tbody) tbody.innerHTML = '';
        };
        clearTable('real-preview-table');
        clearTable('synthetic-preview-table');
        setDownloadState('empty');

        if (typeof Plotly !== 'undefined') {
            [
                'chart-mean',
                'chart-variance',
                'chart-category-distribution',
                'chart-categorical-association',
                'chart-nnd-hist',
                'chart-nnd-box',
                'chart-heatmap-real',
                'chart-heatmap-synth',
                'chart-acc',
                'chart-prec',
                'chart-rec',
                'chart-f1'
            ].forEach(id => safeReact(id, [], layoutBase, config));
        }

        graphInterpretationData = {};
        currentGraphInterpretationIdx = 0;
        renderGraphInterpretation();
    }

    function renderModelActivity(activity) {
        const vae = activity.vae || {};
        const ctgan = activity.ctgan || {};
        const liveIndicator = document.getElementById('model-activity-live');
        const modelMap = document.getElementById('hybrid-model-map');
        const activeModel = String(vae.status || '').toLowerCase() === 'training'
            ? 'vae'
            : String(ctgan.status || '').toLowerCase() === 'training'
                ? 'ctgan'
                : '';

        if (modelMap) modelMap.dataset.activeModel = activeModel;

        const setModelCard = (prefix, model) => {
            const status = String(model.status || 'Waiting');
            const statusKey = status.toLowerCase().replace(/[^a-z]+/g, '-');
            const card = document.getElementById(`${prefix}-activity-card`);
            const statusElement = document.getElementById(`${prefix}-activity-status`);
            const currentEpoch = Number(model.current_epoch || 0);
            const totalEpochs = Number(model.total_epochs || 0);
            const progress = totalEpochs > 0
                ? Math.min(100, Math.max(0, (currentEpoch / totalEpochs) * 100))
                : 0;

            if (card) card.dataset.state = statusKey;
            if (statusElement) {
                statusElement.textContent = status;
                statusElement.className = `model-status model-status-${statusKey}`;
            }
            setText(`${prefix}-activity-epoch`, totalEpochs ? `${currentEpoch} / ${totalEpochs}` : '—');
            const progressElement = document.getElementById(`${prefix}-activity-progress`);
            if (progressElement) progressElement.style.width = `${progress}%`;
            setText(`${prefix}-activity-message`, model.message || 'Waiting for the training run to begin.');
        };

        const formatLoss = (value) => {
            const numericValue = Number(value);
            return Number.isFinite(numericValue) ? numericValue.toFixed(4) : '—';
        };

        setModelCard('vae', vae);
        setText('vae-activity-loss', formatLoss(vae.current_loss));
        setText('vae-activity-best-loss', formatLoss(vae.best_loss));

        setModelCard('ctgan', ctgan);
        setText('ctgan-activity-generator-loss', formatLoss(ctgan.generator_loss));
        setText('ctgan-activity-discriminator-loss', formatLoss(ctgan.discriminator_loss));

        if (liveIndicator) {
            const states = [vae.status, ctgan.status].map(value => String(value || 'Waiting').toLowerCase());
            let label = 'Waiting for a run';
            let className = 'model-live-indicator';
            if (states.includes('training')) {
                label = activeModel === 'vae'
                    ? 'VAE flow in progress'
                    : 'CTGAN flow in progress';
                className += ' is-live';
            } else if (states.includes('failed')) {
                label = 'Run needs attention';
                className += ' is-error';
            } else if (states.includes('complete')) {
                label = 'Latest run complete';
                className += ' is-complete';
            }
            liveIndicator.className = className;
            liveIndicator.innerHTML = `<i data-lucide="circle-dot"></i> ${label}`;
            if (typeof lucide !== 'undefined') lucide.createIcons();
        }
    }

    function renderTrainingLogs(logs) {
        const panel = document.getElementById('training-log-panel');
        if (!panel) return;

        if (!Array.isArray(logs) || !logs.length) {
            panel.innerHTML = `<div class="log-empty">Waiting for training logs...</div>`;
            return;
        }

        panel.innerHTML = logs.slice(-120).map(log => `
            <div class="log-row">
                <span class="log-time">${escapeHtml(log.time || '')}</span>
                <span class="log-step">${escapeHtml(log.step || 'System')}</span>
                <span>${escapeHtml(log.message || '')}</span>
            </div>
        `).join('');
        panel.scrollTop = panel.scrollHeight;
    }

    function renderReportCenter(reports) {
        const buttonContainer = document.getElementById('report-buttons');
        if (!buttonContainer) return;

        const entries = Object.entries(reports || {});
        if (!entries.length) {
            buttonContainer.innerHTML = `<button class="report-btn" disabled>No reports yet</button>`;
            renderReportViewer(null);
            return;
        }

        if (!activeReportId || !reports[activeReportId]) activeReportId = entries[0][0];

        const groupedReports = entries.reduce((groups, [id, report]) => {
            const objective = report.objective || 'General Reports';
            if (!groups[objective]) groups[objective] = [];
            groups[objective].push([id, report]);
            return groups;
        }, {});

        buttonContainer.innerHTML = Object.entries(groupedReports).map(([objective, groupEntries]) => `
            <div class="report-group">
                <div class="report-group-title">${escapeHtml(objective)}</div>
                <div class="report-group-buttons">
                    ${groupEntries.map(([id, report]) => `
                        <button class="report-btn ${id === activeReportId ? 'active' : ''}" data-report-id="${escapeHtml(id)}">
                            ${escapeHtml(report.title || id)}
                        </button>
                    `).join('')}
                </div>
            </div>
        `).join('');

        buttonContainer.querySelectorAll('.report-btn').forEach(button => {
            button.addEventListener('click', () => {
                activeReportId = button.dataset.reportId;
                renderReportCenter(reports);
            });
        });

        renderReportViewer(reports[activeReportId]);
    }

    function renderReportViewer(report) {
        const viewer = document.getElementById('report-viewer');
        if (!viewer) return;

        if (!report) {
            viewer.innerHTML = `<div class="metric-label">Select a report after generating data.</div>`;
            return;
        }

        const guide = Array.isArray(report.guide) && report.guide.length
            ? `<div class="report-guide"><strong>Interpretation Guide:</strong><br>${report.guide.map(escapeHtml).join('<br>')}</div>`
            : '';
        const details = report.details
            ? `<div class="report-details">${escapeHtml(JSON.stringify(report.details, null, 2))}</div>`
            : '';

        viewer.innerHTML = `
            <h3>${escapeHtml(report.title || 'Report')}</h3>
            <div class="report-objective">${escapeHtml(report.objective || 'General Reports')}</div>
            <div class="report-copy">${escapeHtml(report.description || '')}</div>
            <div class="report-copy" style="margin-top:0.5rem;">${escapeHtml(report.interpretation || '')}</div>
            ${guide}
            ${details}
        `;
    }

    function readMetricValue(data, keywords) {
        if (!data || typeof data !== 'object') return undefined;
        const lowerKeywords = keywords.map(keyword => keyword.toLowerCase());
        const foundKey = Object.keys(data).find(key => {
            const lowerKey = key.toLowerCase();
            return lowerKeywords.every(keyword => lowerKey.includes(keyword));
        });
        if (!foundKey) return undefined;
        const numeric = Number(data[foundKey]);
        return Number.isFinite(numeric) ? numeric : undefined;
    }

    function formatPercentValue(value, decimals = 2) {
        const numeric = Number(value);
        if (!Number.isFinite(numeric)) return "not available";
        return `${numeric.toFixed(decimals)}%`;
    }

    function formatNumberValue(value) {
        const numeric = Number(value);
        if (!Number.isFinite(numeric)) return "not available";
        return numeric.toFixed(Math.abs(numeric) >= 10 ? 2 : 4);
    }

    function scoreBand(value) {
        const numeric = Number(value);
        if (!Number.isFinite(numeric)) return "No score was available yet.";
        if (numeric >= 90) return "Excellent: the synthetic result is very close to the real data.";
        if (numeric >= 80) return "Very good: the result is strongly aligned with the real data.";
        if (numeric >= 70) return "Good: the result is usable, with small differences to review.";
        if (numeric >= 60) return "Acceptable: the result can be used for experimentation, but tuning is recommended.";
        return "Needs improvement: the generated data differs too much from the source data.";
    }

    function meanAbsoluteGap(realValues, synthValues) {
        if (!Array.isArray(realValues) || !Array.isArray(synthValues)) return undefined;
        const pairCount = Math.min(realValues.length, synthValues.length);
        if (!pairCount) return undefined;
        const totalGap = realValues.slice(0, pairCount).reduce((sum, value, index) => {
            const real = Number(value);
            const synth = Number(synthValues[index]);
            return Number.isFinite(real) && Number.isFinite(synth) ? sum + Math.abs(real - synth) : sum;
        }, 0);
        return totalGap / pairCount;
    }

    function averageValue(values) {
        if (!Array.isArray(values) || !values.length) return undefined;
        const numericValues = values.map(Number).filter(Number.isFinite);
        if (!numericValues.length) return undefined;
        return numericValues.reduce((sum, value) => sum + value, 0) / numericValues.length;
    }

    function minValue(values) {
        if (!Array.isArray(values) || !values.length) return undefined;
        const numericValues = values.map(Number).filter(Number.isFinite);
        return numericValues.length ? Math.min(...numericValues) : undefined;
    }

    function maxValue(values) {
        if (!Array.isArray(values) || !values.length) return undefined;
        const numericValues = values.map(Number).filter(Number.isFinite);
        return numericValues.length ? Math.max(...numericValues) : undefined;
    }

    function matrixMeanAbsoluteGap(realMatrix, synthMatrix) {
        if (!Array.isArray(realMatrix) || !Array.isArray(synthMatrix)) return undefined;
        let totalGap = 0;
        let count = 0;
        realMatrix.forEach((row, rowIndex) => {
            if (!Array.isArray(row) || !Array.isArray(synthMatrix[rowIndex])) return;
            row.forEach((value, colIndex) => {
                const real = Number(value);
                const synth = Number(synthMatrix[rowIndex][colIndex]);
                if (Number.isFinite(real) && Number.isFinite(synth)) {
                    totalGap += Math.abs(real - synth);
                    count += 1;
                }
            });
        });
        return count ? totalGap / count : undefined;
    }

    function nndBand(value) {
        const numeric = Number(value);
        if (!Number.isFinite(numeric)) return "No NND result was available yet.";
        if (numeric <= 0.05) return "Very close: check for possible memorization because the synthetic rows may sit almost on top of real rows.";
        if (numeric <= 1.5) return "Close and useful: synthetic rows are near the real data while still showing movement.";
        if (numeric <= 4) return "Moderately diverse: rows have visible variation, so inspect fidelity scores together with this result.";
        return "Very spread out: diversity is high, but the synthetic rows may be drifting away from the real distribution.";
    }

    function updateGraphInterpretations({ distData, metricsData, heatData, nndData }) {
        const meanScore = readMetricValue(metricsData, ["Mean"]);
        const varianceScore = readMetricValue(metricsData, ["Variance"]);
        const categoricalScore = readMetricValue(metricsData, ["Category-Distribution Similarity"]);
        const categoricalAssociationScore = readMetricValue(metricsData, ["Categorical-Association Similarity"]);
        const correlationScore = readMetricValue(metricsData, ["Correlation"]);
        const accuracyScore = readMetricValue(metricsData, ["Accuracy"]);
        const precisionScore = readMetricValue(metricsData, ["Precision"]);
        const recallScore = readMetricValue(metricsData, ["Recall"]);
        const f1Score = readMetricValue(metricsData, ["F1"]);
        const nndScore = readMetricValue(metricsData, ["NND"]);

        const meanGap = meanAbsoluteGap(distData?.real_mean, distData?.synth_mean);
        const varianceGap = meanAbsoluteGap(distData?.real_var, distData?.synth_var);
        const nndAverage = averageValue(nndData?.distances);
        const nndMinimum = minValue(nndData?.distances);
        const nndMaximum = maxValue(nndData?.distances);
        const heatmapGap = matrixMeanAbsoluteGap(heatData?.real_matrix, heatData?.synth_matrix);

        graphInterpretationData = {
            "Statistical fidelity": {
                title: "Statistical Fidelity",
                description: "This evaluates whether generated data preserves real numerical statistics, category distributions, and feature relationships.",
                items: [
                    {
                        label: "Numerical Mean",
                        text: `Numerical mean similarity is ${formatPercentValue(meanScore)}. ${scoreBand(meanScore)} The visible average gap is ${formatNumberValue(meanGap)}.`
                    },
                    {
                        label: "Numerical Variance",
                        text: `Numerical variance similarity is ${formatPercentValue(varianceScore)}. ${scoreBand(varianceScore)} The visible spread gap is ${formatNumberValue(varianceGap)}.`
                    },
                    {
                        label: "Category-Distribution Similarity",
                        text: `Category-distribution similarity is ${formatPercentValue(categoricalScore)}. ${scoreBand(categoricalScore)} It compares real and synthetic category proportions using total variation distance.`
                    },
                    {
                        label: "Categorical-Association Similarity (Optional)",
                        text: `Categorical-association similarity is ${formatPercentValue(categoricalAssociationScore)}. ${scoreBand(categoricalAssociationScore)} It compares pairwise Cramer's V relationships between categorical fields.`
                    },
                    {
                        label: "Numerical Correlation Similarity",
                        text: `Numerical correlation similarity is ${formatPercentValue(correlationScore, 3)}. ${scoreBand(correlationScore)} The real and synthetic heatmaps show the feature relationships; the mean difference between matching cells is ${formatNumberValue(heatmapGap)}.`
                    }
                ]
            },
            "Diversity": {
                title: "Nearest Neighbor Distance Analysis",
                description: "This checks whether synthetic rows are varied while still staying near the real dataset.",
                items: [
                    {
                        label: "NND Distribution",
                        text: `Average NND is ${formatNumberValue(nndScore ?? nndAverage)}. ${nndBand(nndScore ?? nndAverage)} The histogram shows how often synthetic rows land close to or far from real rows.`
                    },
                    {
                        label: "NND Spread",
                        text: `Observed distance range is ${formatNumberValue(nndMinimum)} to ${formatNumberValue(nndMaximum)}. A healthy spread means the model is producing different rows instead of repeating one narrow pattern.`
                    }
                ]
            },
            "Machine learning usability": {
                title: "Downstream ML Efficacy",
                description: "This checks whether synthetic data can support a machine learning classification task after generation.",
                items: [
                    {
                        label: "Accuracy and Precision",
                        text: `Accuracy is ${formatPercentValue(accuracyScore)} and precision is ${formatPercentValue(precisionScore)}. Accuracy measures overall correctness, while precision shows how reliable positive predictions are.`
                    },
                    {
                        label: "Recall and F1-Score",
                        text: `Recall is ${formatPercentValue(recallScore)} and F1-score is ${formatPercentValue(f1Score)}. ${scoreBand(f1Score)} F1 balances precision and recall, making it a useful summary for model usability.`
                    }
                ]
            }
        };

        renderGraphInterpretation();
    }

    function renderGraphInterpretation() {
        const category = graphInterpretationCategories[currentGraphInterpretationIdx];
        setText('graphInterpretationDisplay', category);
        setText('graph-interpretation-context', graphInterpretationContexts[category] || '');
        updateGraphVisuals(category);
        const entry = graphInterpretationData[category];
        if (!entry) return;

        if (category === "Statistical fidelity" && entry.items.length >= 5) {
            setText('text-interp-mean', entry.items[0].text);
            setText('text-interp-variance', entry.items[1].text);
            setText('text-interp-category', entry.items[2].text);
            setText('text-interp-association', entry.items[3].text);
            setText('text-interp-correlation', entry.items[4].text);
        }
    }

    function updateGraphVisuals(activeCategory) {
        const sections = document.querySelectorAll('.graph-visual-section');
        if (!sections.length) return;

        sections.forEach(section => {
            section.classList.toggle('active', section.dataset.graphCategory === activeCategory);
        });

        if (typeof Plotly === 'undefined') return;

        const graphIdsByCategory = {
            "Statistical fidelity": ["chart-mean", "chart-variance", "chart-category-distribution", "chart-categorical-association", "chart-heatmap-real", "chart-heatmap-synth"],
            "Diversity": ["chart-nnd-hist", "chart-nnd-box"],
            "Machine learning usability": ["chart-acc", "chart-prec", "chart-rec", "chart-f1"]
        };

        const resizeActiveCharts = () => {
            (graphIdsByCategory[activeCategory] || []).forEach(id => {
                const chart = document.getElementById(id);
                if (!chart) return;
                chart.style.width = '100%';
                chart.style.maxWidth = '100%';
                Plotly.relayout(chart, { autosize: true });
                Plotly.Plots.resize(chart);
            });
        };

        window.setTimeout(resizeActiveCharts, 0);
        window.setTimeout(resizeActiveCharts, 150);
    }

    window.changeGraphInterpretation = function(direction) {
        currentGraphInterpretationIdx += direction;
        if (currentGraphInterpretationIdx < 0) currentGraphInterpretationIdx = graphInterpretationCategories.length - 1;
        if (currentGraphInterpretationIdx >= graphInterpretationCategories.length) currentGraphInterpretationIdx = 0;
        renderGraphInterpretation();
    };

    // ==========================================
    // 2. DASHBOARD ENGINE (FETCH & RENDER)
    // ==========================================
    async function fetchResults() {
        console.log("Generation complete. Loading results...");
        try {
            const [distData, metricsData, heatData, nndData, previewData, matrixData] = await Promise.all([
                fetch(dataApiUrl('distributions')).then(res => res.json()),
                fetch(dataApiUrl('metrics')).then(res => res.json()),
                fetch(dataApiUrl('heatmaps')).then(res => res.json()),
                fetch(dataApiUrl('nnd_data')).then(res => res.json()),
                fetch(dataApiUrl('preview')).then(res => res.json()),
                fetch(dataApiUrl('confusion-matrices')).then(res => res.json()).catch(() => ({
                    available: false, reason: 'Confusion matrices could not be loaded. Refresh to try again.'
                }))
            ]);

            if ([distData, metricsData, heatData, nndData, previewData].every(data => data?.error)) {
                resetRunDisplay();
                return;
            }
            renderConfusionMatrices(matrixData, metricsData);
            updateSummaryMetricsTable(metricsData);
            // Draw the per-feature charts after the aggregate metric cards so
            // every numerical/categorical field replaces the one-bar fallback.
            updateDistributionCharts(distData);
            updateCorrelationHeatmaps(heatData);
            updateNearestNeighborAnalysis(nndData);
            updatePreviewTable(previewData);
            const syntheticRows = Number(
                previewData?.synthetic?.total_rows ?? previewData?.total_rows ?? 0
            );
            if (APP_SCOPE === 'user') {
                setDownloadState(previewData && !previewData.error && syntheticRows > 0 ? 'ready' : 'unavailable');
            }
            updateGraphInterpretations({ distData, metricsData, heatData, nndData });
            await fetchRuntimeMetrics({
                includeHybrid: true,
                includeBaselines: HAS_BASELINE_UI && hasBaselineComparisonData(),
                updateBaselineCharts: HAS_BASELINE_UI
            });

        } catch (error) {
            console.error("❌ Fault reading API components:", error);
            if (APP_SCOPE === 'user') setDownloadState('unavailable');
        }
    }

    function updateDistributionCharts(data) {
        if (typeof Plotly === 'undefined') return;
        if (!data || data.error) return;
        const numericalLayout = {
            ...layoutBase,
            height: 380,
            barmode: 'group',
            margin: { t: 35, b: 105, l: 85, r: 35 },
            font: { family: 'JetBrains Mono, monospace', size: 12, color: '#334155' },
            legend: { font: { size: 12 }, orientation: 'h', x: 0, y: 1.12 },
            xaxis: { automargin: true, tickangle: -25, tickfont: { size: 12 } },
            yaxis: { automargin: true, tickfont: { size: 12 }, rangemode: 'tozero' },
        };
        const truncateLabel = (label, maxLen = 25) => {
            const str = String(label || '');
            return str.length > maxLen ? str.substring(0, maxLen - 3) + '...' : str;
        };

        const rawLabels = Array.isArray(data.labels) ? data.labels : [];
        const truncatedLabels = rawLabels.map(l => truncateLabel(l, 25));

        Plotly.react('chart-mean', [
            { x: truncatedLabels, y: data.real_mean, name: 'Real Data', type: 'bar', marker: { color: colorReal }, hovertext: rawLabels, hoverinfo: 'x+y+text' },
            { x: truncatedLabels, y: data.synth_mean, name: 'Synthetic Data', type: 'bar', marker: { color: colorSynth }, hovertext: rawLabels, hoverinfo: 'x+y+text' }
        ], numericalLayout, config);

        Plotly.react('chart-variance', [
            { x: truncatedLabels, y: data.real_var, name: 'Real Data', type: 'bar', marker: { color: colorReal }, hovertext: rawLabels, hoverinfo: 'x+y+text' },
            { x: truncatedLabels, y: data.synth_var, name: 'Synthetic Data', type: 'bar', marker: { color: colorSynth }, hovertext: rawLabels, hoverinfo: 'x+y+text' }
        ], numericalLayout, config);

        const categoricalLabels = Array.isArray(data.categorical_labels)
            ? data.categorical_labels
            : [];
        const truncatedCatLabels = categoricalLabels.map(l => truncateLabel(l, 35));
        const categoricalScores = Array.isArray(data.categorical_similarity)
            ? data.categorical_similarity
            : [];
        if (categoricalLabels.length) {
            safeReact('chart-category-distribution', [
                {
                    x: categoricalLabels.map(() => 100),
                    y: truncatedCatLabels,
                    name: 'Real Data (Reference)',
                    type: 'bar',
                    orientation: 'h',
                    text: categoricalLabels.map(() => '100%'),
                    textposition: 'auto',
                    marker: { color: colorReal },
                    hovertext: categoricalLabels,
                    hoverinfo: 'x+y+text'
                },
                {
                    x: categoricalScores,
                    y: truncatedCatLabels,
                    name: 'Synthetic Data',
                    type: 'bar',
                    orientation: 'h',
                    text: categoricalScores.map(value => `${Number(value).toFixed(2)}%`),
                    textposition: 'auto',
                    marker: { color: colorSynth },
                    hovertext: categoricalLabels,
                    hoverinfo: 'x+y+text'
                }
            ], {
                ...layoutBase,
                height: Math.max(280, categoricalLabels.length * 52),
                barmode: 'group',
                margin: { t: 35, b: 45, l: 200, r: 30 },
                xaxis: { range: [0, 100], title: { text: 'Similarity Score (%)' } },
                yaxis: { automargin: true, autorange: 'reversed' },
                legend: { orientation: 'h', x: 0, y: 1.15 },
                showlegend: true,
            }, config);
        }

        const associationLabels = Array.isArray(data.categorical_association_labels)
            ? data.categorical_association_labels
            : [];
        const truncatedAssocLabels = associationLabels.map(l => truncateLabel(l, 35));
        const associationScores = Array.isArray(data.categorical_association_similarity)
            ? data.categorical_association_similarity
            : [];
        if (associationLabels.length) {
            safeReact('chart-categorical-association', [
                {
                    x: associationLabels.map(() => 100),
                    y: truncatedAssocLabels,
                    name: 'Real Data (Reference)',
                    type: 'bar',
                    orientation: 'h',
                    text: associationLabels.map(() => '100%'),
                    textposition: 'auto',
                    marker: { color: colorReal },
                    hovertext: associationLabels,
                    hoverinfo: 'x+y+text'
                },
                {
                    x: associationScores,
                    y: truncatedAssocLabels,
                    name: 'Synthetic Data',
                    type: 'bar',
                    orientation: 'h',
                    text: associationScores.map(value => `${Number(value).toFixed(2)}%`),
                    textposition: 'auto',
                    marker: { color: colorSynth },
                    hovertext: associationLabels,
                    hoverinfo: 'x+y+text'
                }
            ], {
                ...layoutBase,
                height: Math.max(280, associationLabels.length * 48),
                barmode: 'group',
                margin: { t: 35, b: 45, l: 240, r: 30 },
                xaxis: { range: [0, 100], title: { text: 'Association Similarity (%)' } },
                yaxis: { automargin: true, autorange: 'reversed' },
                legend: { orientation: 'h', x: 0, y: 1.15 },
                showlegend: true,
            }, config);
        }
    }

    function updateSummaryMetricsTable(data) {
        if (!data || data.error) return;

        const safeFindKey = (keyword) => {
            const found = Object.keys(data).find(k => k.toLowerCase().includes(keyword.toLowerCase()));
            return found ? data[found] : undefined;
        };

        const meanVal = safeFindKey("Mean");
        const varVal = safeFindKey("Variance");
        const categoricalVal = safeFindKey("Category-Distribution Similarity");
        const categoricalAssociationVal = safeFindKey("Categorical-Association Similarity");
        const corrVal = safeFindKey("Correlation");
        const nndVal = data["NND (Overfit Check)"] ?? safeFindKey("MMD");
        const tstrAvailable = Number(data["TSTR Available"]) !== 0;
        const measuredAccuracy = data["TSTR Accuracy (%)"];
        const accVal = tstrAvailable && measuredAccuracy !== undefined
            && measuredAccuracy !== null && String(measuredAccuracy).trim() !== ''
            && Number.isFinite(Number(measuredAccuracy))
            ? Number(measuredAccuracy) : null;
        const precVal = data["TSTR Precision (%)"];
        const recVal = data["TSTR Recall (%)"];
        const f1Val = data["TSTR F1-Score (%)"];
        const lowerF1Val = data["TSTR Conservative F1-Score (%)"];
        const formatTstr = value => {
            if (value === undefined || value === null || String(value).trim() === '' || !Number.isFinite(Number(value))) return 'Unavailable';
            return `${Number(value).toFixed(2)}%`;
        };
        const excludedProxyCount = Number(data["TSTR Excluded Target Proxy Count"] || 0);
        const excludedProxyFeatures = data["TSTR Excluded Target Proxy Features"] || '';
        const includedGwaCount = Number(data["TSTR Included GWA Feature Count"] || 0);
        const includedGwaFeatures = data["TSTR Included GWA Features"] || 'GWA';
        const includedProxyCount = Number(data["TSTR Included Target Proxy Count"] || 0);
        const tstrRows = Number(data["TSTR Evaluation Rows"] || 0);
        let rawTrainSim = safeFindKey("Training Similarity");
        let trainingSimilarityVal = rawTrainSim !== undefined ? Number(rawTrainSim) : undefined;
        let holdoutSimilarityVal = safeFindKey("Holdout Similarity");
        let statisticalFidelityGapVal = (trainingSimilarityVal !== undefined && holdoutSimilarityVal !== undefined)
            ? Number((Number(trainingSimilarityVal) - Number(holdoutSimilarityVal)).toFixed(2))
            : safeFindKey("Statistical Fidelity Gap");

        let rawTrainF1 = safeFindKey("Training TSTR F1");
        let trainingTstrF1Val = rawTrainF1 !== undefined && rawTrainF1 !== null ? Number(rawTrainF1) : undefined;
        let holdoutTstrF1Val = data["TSTR F1-Score (%)"];
        let tstrF1GapVal = (trainingTstrF1Val !== undefined && holdoutTstrF1Val !== undefined && holdoutTstrF1Val !== null)
            ? Number((Number(trainingTstrF1Val) - Number(holdoutTstrF1Val)).toFixed(2))
            : safeFindKey("TSTR F1 Gap");
        const trainingNndVal = safeFindKey("Training NND");
        const holdoutNndVal = safeFindKey("Holdout NND");
        const rawNndGapVal = safeFindKey("NND Gap");
        const nndGapVal = rawNndGapVal !== undefined ? Math.abs(Number(rawNndGapVal)) : undefined;
        const gowerRatioVal = data["Gower NND Ratio Available"] ? data["Gower NND Ratio"] : undefined;

        setText("meanSimilarity", meanVal !== undefined ? `${meanVal}%` : "-");
        setText("varianceSimilarity", varVal !== undefined ? `${varVal}%` : "-");
        setText("categoryDistributionSimilarity", categoricalVal !== undefined ? `${categoricalVal}%` : "-");
        setText("categoricalAssociationSimilarity", categoricalAssociationVal !== undefined ? `${categoricalAssociationVal}%` : "-");
        setText("correlationSimilarity", corrVal !== undefined && corrVal !== null && Number.isFinite(Number(corrVal))
            ? `${Number(corrVal).toFixed(3)}%` : "-");
        setText("correlation-chart-score", corrVal !== undefined && corrVal !== null && Number.isFinite(Number(corrVal))
            ? `${Number(corrVal).toFixed(3)}%` : "—");
        setText("mmd", nndVal !== undefined ? nndVal : "-");
        setText("gowerNndRatio", gowerRatioVal !== undefined ? Number(gowerRatioVal).toFixed(4) : "-");
        // The card, chart and confusion matrix must use the same measured score.
        setText("accuracy", formatTstr(accVal));
        setText("precision", formatTstr(precVal));
        setText("recall", formatTstr(recVal));
        setText("f1", formatTstr(f1Val));
        const proxyNote = excludedProxyCount > 0
            ? `TSTR excluded ${excludedProxyFeatures || `${excludedProxyCount} target proxy feature(s)`} because training data shows a direct mapping to the target. The feature remains in the synthetic dataset.`
            : 'TSTR used the selected features; no deterministic numeric target proxies were excluded.';
        const gwaNote = includedGwaCount > 0
            ? `Prediction includes ${includedGwaFeatures}.${includedProxyCount > 0 ? ' Training data shows GWA directly maps to the target class, so these scores include that relationship.' : ''} `
            : Number(data['GWA-Assisted Available']) === 1
                ? 'Main TSTR excludes target-derived GWA. GWA remains in the generated data and has a separate assisted prediction comparison. '
                : '';
        renderGwaComparison(data);
        const uncertaintyNote = lowerF1Val !== undefined && tstrRows > 0
            ? `The lower finite-sample F1 estimate is ${Number(lowerF1Val).toFixed(2)}% from ${tstrRows} holdout rows; it is not the measured TSTR score. `
            : '';
        setText("tstrProxyNote", data["TSTR Available"] === 0
            ? `Prediction evaluation unavailable: ${data["TSTR Unavailable Reason"] || 'No valid classification evaluation is available.'}`
            : `${gwaNote}${uncertaintyNote}${proxyNote}`);
        setText("trainingSimilarity", trainingSimilarityVal !== undefined ? `${trainingSimilarityVal}%` : "-");
        setText("holdoutSimilarity", holdoutSimilarityVal !== undefined ? `${holdoutSimilarityVal}%` : "-");
        setText("statisticalFidelityGap", statisticalFidelityGapVal !== undefined ? `${statisticalFidelityGapVal}%` : "-");
        setText("trainingTstrF1", trainingTstrF1Val !== undefined ? `${trainingTstrF1Val}%` : "-");
        setText("holdoutTstrF1", formatTstr(holdoutTstrF1Val));
        setText("tstrF1Gap", tstrF1GapVal !== undefined ? `${tstrF1GapVal}%` : "-");
        setText("trainingNnd", trainingNndVal !== undefined ? Number(trainingNndVal).toFixed(4) : "-");
        setText("holdoutNnd", holdoutNndVal !== undefined ? Number(holdoutNndVal).toFixed(4) : "-");
        setText("nndGap", nndGapVal !== undefined ? Number(nndGapVal).toFixed(4) : "-");
        updateFitDiagnosis({
            trainingSimilarityVal,
            holdoutSimilarityVal,
            statisticalFidelityGapVal,
            trainingTstrF1Val,
            holdoutTstrF1Val,
            tstrF1GapVal,
            gowerRatioVal,
            exactCopyRateVal: data["Adjusted Exact Copy Rate (%)"],
            accVal,
            tstrRows,
            includedProxyCount,
            gwaNote
        });
        updateUserVerdict({ meanVal, varVal, categoricalVal, categoricalAssociationVal, corrVal, accVal, f1Val, lowerF1Val, tstrRows, gwaNote });

        if (typeof Plotly !== 'undefined') {
            const metricLayout = { ...layoutBase, margin: {t:25, b:20, l:30, r:10}, showlegend: false, yaxis: { range: [0, 100] } };
            safeReact('chart-category-distribution', [{
                x: ['Category Distribution'],
                y: [categoricalVal ?? 0],
                type: 'bar',
                text: [categoricalVal !== undefined ? `${categoricalVal}%` : 'N/A'],
                textposition: 'auto',
                marker: { color: colorSynth }
            }], { ...metricLayout, title: { text: 'Similarity Score (%)', font: {color: '#334155', size: 11} } }, config);
            safeReact('chart-categorical-association', [{
                x: ['Categorical Association'],
                y: [categoricalAssociationVal ?? 0],
                type: 'bar',
                text: [categoricalAssociationVal !== undefined ? `${categoricalAssociationVal}%` : 'N/A'],
                textposition: 'auto',
                marker: { color: colorSynth }
            }], { ...metricLayout, title: { text: 'Optional Similarity Score (%)', font: {color: '#334155', size: 11} } }, config);
            Plotly.react('chart-acc', [{ x: ['Measured'], y: [accVal ?? null], type: 'bar', marker: {color: colorSynth} }], { ...metricLayout, title: { text: 'Measured TSTR Accuracy', font: {color: '#334155', size: 11} } }, config);
            Plotly.react('chart-prec', [{ x: ['Prec'], y: [precVal ?? null], type: 'bar', marker: {color: colorSynth} }], { ...metricLayout, title: { text: 'Holdout Precision', font: {color: '#334155', size: 11} } }, config);
            Plotly.react('chart-rec', [{ x: ['Rec'], y: [recVal ?? null], type: 'bar', marker: {color: colorSynth} }], { ...metricLayout, title: { text: 'Holdout Recall', font: {color: '#334155', size: 11} } }, config);
            Plotly.react('chart-f1', [{ x: ['F1'], y: [f1Val ?? null], type: 'bar', marker: {color: colorSynth} }], { ...metricLayout, title: { text: 'Holdout F1-Score', font: {color: '#334155', size: 11} } }, config);
        }
        return;
    }

    function renderGwaComparison(data) {
        const panel = document.getElementById('gwa-comparison-panel');
        if (!panel) return;
        const available = Number(data?.['GWA-Assisted Available']) === 1;
        panel.style.display = available ? '' : 'none';
        if (!available) return;
        const format = value => value !== null && value !== undefined && Number.isFinite(Number(value))
            ? `${Number(value).toFixed(2)}%` : 'Unavailable';
        [['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1-Score']].forEach(([id, metric]) => {
            setText(`gwa-primary-${id}`, format(data[`TSTR ${metric} (%)`]));
            setText(`gwa-assisted-${id}`, format(data[`GWA-Assisted TSTR ${metric} (%)`]));
        });
        const features = data['GWA-Assisted Target Proxy Features'] || 'GWA';
        setText('gwa-comparison-note', `${features} directly maps to the target in training data. Both predictions use the same real test rows. The main TSTR and confusion matrices exclude that shortcut; the GWA-assisted scores include it. These are different prediction tasks, not adjusted versions of one score.`);
    }

    function updateFitDiagnosis(metrics) {
        const numberOrNull = value => {
            if (value === undefined || value === null || value === '') return null;
            const numeric = Number(value);
            return Number.isFinite(numeric) ? numeric : null;
        };
        const trainingSimilarity = numberOrNull(metrics.trainingSimilarityVal);
        const holdoutSimilarity = numberOrNull(metrics.holdoutSimilarityVal);
        const similarityGap = numberOrNull(metrics.statisticalFidelityGapVal);
        const trainingF1 = numberOrNull(metrics.trainingTstrF1Val);
        const holdoutF1 = numberOrNull(metrics.holdoutTstrF1Val);
        const f1Gap = numberOrNull(metrics.tstrF1GapVal);
        const gowerRatio = numberOrNull(metrics.gowerRatioVal);
        const exactCopyRate = numberOrNull(metrics.exactCopyRateVal);
        const accuracy = numberOrNull(metrics.accVal);
        const similarityAvailable = [trainingSimilarity, holdoutSimilarity, similarityGap].every(value => value !== null);
        const tstrAvailable = [trainingF1, holdoutF1, f1Gap].every(value => value !== null);
        const available = similarityAvailable || tstrAvailable;
        const fidelityGap = similarityAvailable && similarityGap >= 10;
        const predictiveGap = tstrAvailable && f1Gap >= 10;
        const closeToTraining = gowerRatio !== null && gowerRatio < 0.5;
        const excessCopies = exactCopyRate !== null && exactCopyRate > 0;
        // A perfect prediction score is not an overfitting test. Distribution
        // gaps and distances need context; retain actual copying warnings.
        const possibleOverfit = predictiveGap || (fidelityGap && (closeToTraining || excessCopies));
        const possibleUnderfit = similarityAvailable && trainingSimilarity < 70 && holdoutSimilarity < 70;

        let verdict = 'NO STRONG OVERFITTING SIGNAL';
        let description = 'The available train-to-holdout comparisons do not show a large gap or a copying warning. These checks cannot prove that overfitting is absent.';
        let color = '#15803d';
        if (!available) {
            verdict = 'DIAGNOSIS UNAVAILABLE';
            description = 'Generate or evaluate the dataset again to calculate the training-versus-holdout comparison.';
            color = '#64748b';
        } else if (possibleOverfit && possibleUnderfit) {
            verdict = 'NEEDS REVIEW';
            description = 'Both a large generalization gap and low fidelity were detected. Review the training data and model settings.';
            color = '#b45309';
        } else if (possibleOverfit) {
            verdict = 'POSSIBLE OVERFITTING';
            description = predictiveGap
                ? `Training TSTR F1 exceeds holdout TSTR F1 by ${f1Gap} points. This prediction gap, rather than a 100% score, is the warning.`
                : `Training statistical similarity exceeds holdout similarity by ${similarityGap} points, together with ${excessCopies ? 'excess exact training copies' : 'synthetic rows much closer to training data'}. This combination warrants an overfitting review.`;
            color = '#b91c1c';
        } else if (possibleUnderfit) {
            verdict = 'POSSIBLE UNDERFITTING';
            description = 'Both training and holdout similarity are below 70%, so the model may not be learning the data distribution well enough.';
            color = '#b45309';
        } else if (closeToTraining || excessCopies) {
            verdict = 'MEMORIZATION REVIEW';
            description = excessCopies
                ? `Adjusted exact training-copy rate is ${exactCopyRate}%. Review copied records even when prediction scores generalize.`
                : 'Synthetic rows are unusually close to training rows. Distance alone does not establish overfitting; review data spacing, repeated categories and copied records.';
            color = '#b45309';
        } else if (fidelityGap) {
            verdict = 'FIDELITY GAP';
            description = `Statistical similarity drops by ${similarityGap} points on holdout data. Review distribution fit and sample size; this gap does not mean a perfect TSTR score is overfitting.`;
            color = '#b45309';
        } else if (Number(metrics.includedProxyCount) > 0) {
            verdict = 'TARGET RELATIONSHIP REVIEW';
            description = 'GWA directly maps to the target class in training data. Prediction scores include that relationship; a high score alone cannot establish generalization beyond it.';
            color = '#b45309';
        }

        setText('fitDiagnosisVerdict', verdict);
        setText('fitDiagnosisDescription', description);
        const verdictElement = document.getElementById('fitDiagnosisVerdict');
        if (verdictElement) verdictElement.style.color = color;

        const similarityText = trainingSimilarity === null || holdoutSimilarity === null || similarityGap === null
            ? 'Similarity comparison is unavailable. Generate or evaluate the dataset again.'
            : `Training similarity is ${trainingSimilarity}% and holdout similarity is ${holdoutSimilarity}% (gap: ${similarityGap} points). A gap below 10 points is preferred; both scores should be at least 70%.`;
        const tstrText = trainingF1 === null || holdoutF1 === null || f1Gap === null
            ? 'TSTR F1 comparison is unavailable. It requires a valid target with at least two classes.'
            : `Raw training TSTR F1 is ${trainingF1}% and raw holdout TSTR F1 is ${holdoutF1}% (gap: ${f1Gap} points). A gap of at least 10 points triggers a prediction generalization review.`;
        const diversityText = (gowerRatio === null
            ? 'The train-to-holdout nearest-neighbor comparison is unavailable.'
            : `Gower NND ratio is ${gowerRatio}. Values below 0.5 trigger a memorization review, but distance alone does not prove overfitting.`)
            + (exactCopyRate === null ? '' : ` Adjusted exact training-copy rate: ${exactCopyRate}%.`);
        const perfectScore = accuracy === 100 || holdoutF1 === 100;
        const predictionContext = `${perfectScore ? 'A measured 100% TSTR score is not, by itself, evidence of overfitting. ' : ''}${metrics.gwaNote || ''}${Number(metrics.tstrRows) > 0 ? `The real holdout contains ${metrics.tstrRows} rows. Small holdouts provide limited evidence. ` : ''}Keep validation and test records separate from fitting; use validation for early stopping and evaluate the final test once.`;

        const panel = document.getElementById('fitDiagnosisInterpretation');
        if (panel) panel.innerHTML = [
            ['Statistical fidelity: training vs holdout', similarityText],
            ['Machine learning usability: training vs holdout', tstrText],
            ['Prediction score context', predictionContext],
            ['Diversity context', diversityText]
        ].map(([title, text]) => `<div class="interpretation-item"><strong>${escapeHtml(title)}</strong><span>${escapeHtml(text)}</span></div>`).join('');
    }

    function updateCorrelationHeatmaps(data) {
        if (typeof Plotly === 'undefined') return;
        if (!data || data.error) return;
        const features = Array.isArray(data.features) ? data.features : [];
        const truncateLabel = (label, maxLen = 18) => {
            const str = String(label || '');
            return str.length > maxLen ? str.substring(0, maxLen - 3) + '...' : str;
        };
        const truncatedFeatures = features.map(f => truncateLabel(f, 18));
        const cellAnnotations = (matrix) => features.flatMap((_, rowIndex) =>
            features.flatMap((_, colIndex) => {
                const value = matrix?.[rowIndex]?.[colIndex];
                if (value === null || value === undefined || !Number.isFinite(Number(value))) return [];
                const numeric = Number(value);
                return [{
                    x: truncatedFeatures[colIndex],
                    y: truncatedFeatures[rowIndex],
                    text: numeric.toFixed(3),
                    showarrow: false,
                    font: { size: features.length > 7 ? 8 : 10, color: numeric > 0.3 ? '#ffffff' : '#0f172a' }
                }];
            })
        );

        const hmLayout = { 
            ...layoutBase, 
            margin: { t: 20, b: 60, l: 130, r: 10 },
            xaxis: { ...layoutBase.xaxis, type: 'category', tickangle: -30, tickfont: { size: 10 } },
            yaxis: { ...layoutBase.yaxis, type: 'category', tickfont: { size: 10 } }
        };
        Plotly.react('chart-heatmap-real', [{ 
            z: data.real_matrix, 
            x: truncatedFeatures, 
            y: truncatedFeatures, 
            type: 'heatmap', 
            colorscale: 'Blues', 
            showscale: true, 
            hovertemplate: '%{y} × %{x}<br>r=%{z:.3f}<extra></extra>',
            zmin: -1, 
            zmax: 1 
        }], { ...hmLayout, annotations: cellAnnotations(data.real_matrix) }, config);
        Plotly.react('chart-heatmap-synth', [{ 
            z: data.synth_matrix, 
            x: truncatedFeatures, 
            y: truncatedFeatures, 
            type: 'heatmap', 
            colorscale: 'Purples', 
            showscale: true, 
            hovertemplate: '%{y} × %{x}<br>r=%{z:.3f}<extra></extra>',
            zmin: -1, 
            zmax: 1 
        }], { ...hmLayout, annotations: cellAnnotations(data.synth_matrix) }, config);
    }

    function updateNearestNeighborAnalysis(data) {
        if (typeof Plotly === 'undefined') return;
        if (!data || data.error) return;
        Plotly.react('chart-nnd-hist', [{ x: data.distances, type: 'histogram', name: 'NND Dist', marker: { color: colorReal, opacity: 0.7 } }], layoutBase, config);
        Plotly.react('chart-nnd-box', [{ y: data.distances, type: 'box', name: 'NND Spread', marker: { color: colorSynth } }], layoutBase, config);
    }

    function renderConfusionMatrices(data, metrics = {}) {
        const available = Boolean(data?.available && !data.error);
        const reason = data?.error || data?.reason || 'No classification evaluation is available.';
        const excluded = data?.excluded_proxy_features || [];
        const includedGwa = data?.included_gwa_features || [];
        const includedProxies = data?.included_proxy_features || [];
        setText('confusion-matrix-status', available
            ? `Target: ${data.target_column}. ${data.feature_columns.length} prediction features. Both matrices use the same class order.${includedGwa.length ? ` Includes GWA: ${includedGwa.join(', ')}.` : ''}${includedProxies.length ? ' Training data shows GWA directly maps to the target class; both scores include that relationship.' : ''}${excluded.length ? ` Excluded target proxies: ${excluded.join(', ')}.` : ''}`
            : reason);
        const allCounts = ['real', 'synthetic'].flatMap(source => data?.[source]?.matrix?.flat() || []);
        const maximum = allCounts.reduce((current, count) => Math.max(current, count), 1);
        renderTstrTrtrComparison(data, metrics);

        ['real', 'synthetic'].forEach(source => {
            const container = document.getElementById(`${source}-confusion-matrix`);
            if (!container) return;
            container.replaceChildren();
            const summary = data?.[source];
            if (!available || !summary?.available) {
                const empty = document.createElement('p');
                empty.className = 'confusion-empty';
                empty.textContent = available ? summary?.reason || reason : reason;
                container.appendChild(empty);
                return;
            }
            const heading = document.createElement('p');
            heading.className = 'confusion-summary';
            heading.textContent = `${summary.correct.toLocaleString()} / ${summary.total.toLocaleString()} correct · Accuracy: ${Number(summary.accuracy).toFixed(2)}%`;
            container.appendChild(heading);

            const wrapper = document.createElement('div');
            wrapper.className = 'table-wrapper confusion-scroll';
            const table = document.createElement('table');
            table.className = 'confusion-table';
            table.setAttribute('aria-label', `${source === 'real' ? 'TRTR' : 'TSTR'} confusion matrix`);
            const caption = table.createCaption();
            caption.textContent = 'Rows: actual class · Columns: predicted class · Values: row counts';
            const header = table.createTHead().insertRow();
            ['Actual / Predicted', ...summary.class_names].forEach(label => {
                const cell = document.createElement('th');
                cell.scope = 'col';
                cell.textContent = label;
                header.appendChild(cell);
            });
            const body = table.createTBody();
            summary.class_names.forEach((label, rowIndex) => {
                const row = body.insertRow();
                const rowHeading = document.createElement('th');
                rowHeading.scope = 'row';
                rowHeading.textContent = label;
                row.appendChild(rowHeading);
                summary.matrix[rowIndex].forEach((count, columnIndex) => {
                    const cell = row.insertCell();
                    const diagonal = rowIndex === columnIndex;
                    cell.textContent = count.toLocaleString();
                    cell.classList.toggle('confusion-correct', diagonal);
                    const color = source === 'real' ? '37, 99, 235' : '124, 58, 237';
                    cell.style.backgroundColor = `rgba(${color}, ${0.04 + 0.24 * count / maximum})`;
                    cell.title = `Actual: ${label}; Predicted: ${summary.class_names[columnIndex]}; Count: ${count}${diagonal ? ' (correct)' : ' (incorrect)'}`;
                });
            });
            wrapper.appendChild(table);
            container.appendChild(wrapper);

            const key = document.createElement('p');
            key.className = 'confusion-key';
            key.textContent = 'Per-class counts treat each class as positive and all other classes as negative. TN: true negative · FP: false positive · FN: false negative · TP: true positive.';
            container.appendChild(key);
            const countsWrapper = document.createElement('div');
            countsWrapper.className = 'table-wrapper confusion-scroll';
            const countsTable = document.createElement('table');
            countsTable.className = 'confusion-counts';
            countsTable.setAttribute('aria-label', `${source === 'real' ? 'TRTR' : 'TSTR'} per-class counts`);
            const countsHeader = countsTable.createTHead().insertRow();
            ['Class', 'TN', 'FP', 'FN', 'TP'].forEach(label => {
                const cell = document.createElement('th');
                cell.scope = 'col';
                cell.textContent = label;
                countsHeader.appendChild(cell);
            });
            const countsBody = countsTable.createTBody();
            summary.class_names.forEach(label => {
                const row = countsBody.insertRow();
                const counts = summary.per_class[label];
                [label, counts.tn, counts.fp, counts.fn, counts.tp].forEach(value => {
                    row.insertCell().textContent = typeof value === 'number' ? value.toLocaleString() : value;
                });
            });
            countsWrapper.appendChild(countsTable);
            container.appendChild(countsWrapper);
        });
    }

    function renderTstrTrtrComparison(data, metrics) {
        const chart = document.getElementById('tstr-trtr-comparison');
        if (!chart) return;
        chart.replaceChildren();
        const real = data?.real;
        const synthetic = data?.synthetic;
        if (!data?.available || !real?.available || !synthetic?.available) {
            chart.hidden = true;
            return;
        }
        chart.hidden = false;
        const rows = [
            ['Accuracy', real.accuracy, metrics['TSTR Accuracy (%)']],
            ['Precision', weightedClassScore(real, 'precision'), metrics['TSTR Precision (%)']],
            ['Recall', weightedClassScore(real, 'recall'), metrics['TSTR Recall (%)']],
            ['F1-score', weightedClassScore(real, 'f1'), metrics['TSTR F1-Score (%)']]
        ];
        if (typeof Plotly === 'undefined') {
            chart.textContent = 'TSTR and TRTR scores are compared by Accuracy, Precision, Recall, and F1-score.';
            return;
        }
        const plotted = value => value === null || value === undefined || !Number.isFinite(Number(value))
            ? null : Number(value);
        Plotly.react(chart, [
            { x: rows.map(row => row[0]), y: rows.map(row => plotted(row[1])), type: 'bar', name: 'TRTR (Real)', marker: { color: '#2563eb' } },
            { x: rows.map(row => row[0]), y: rows.map(row => plotted(row[2])), type: 'bar', name: 'TSTR (Synthetic)', marker: { color: '#7c3aed' } }
        ], {
            barmode: 'group', height: 300,
            margin: { t: 35, r: 16, b: 55, l: 48 },
            yaxis: { title: 'Score (%)', range: [0, 100], ticksuffix: '%' },
            xaxis: { title: 'Metric' },
            legend: { orientation: 'h', y: 1.18, x: 0 },
            paper_bgcolor: 'transparent', plot_bgcolor: 'transparent'
        }, { responsive: true, displayModeBar: false });
    }

    function weightedClassScore(summary, metric) {
        const classes = Object.values(summary?.per_class || {});
        const total = Number(summary?.total) || 0;
        if (!total) return null;
        return classes.reduce((sum, counts) => {
            const tp = Number(counts.tp) || 0;
            const fp = Number(counts.fp) || 0;
            const fn = Number(counts.fn) || 0;
            const support = tp + fn;
            const precision = tp + fp ? tp / (tp + fp) : 0;
            const recall = support ? tp / support : 0;
            const score = metric === 'precision' ? precision : metric === 'recall' ? recall
                : (precision + recall ? 2 * precision * recall / (precision + recall) : 0);
            return sum + support * score;
        }, 0) / total * 100;
    }

    function updatePreviewTable(data) {
        if (!data || data.error) return;

        const realData = data.real;
        const syntheticData = data.synthetic || {
            columns: data.columns || [],
            rows: data.rows || [],
            total_rows: data.total_rows || 0
        };

        // NOTE: val-rows is intentionally NOT updated here.
        // It should only reflect the currently uploaded dataset (set by
        // inspectSelectedDataset or beginQueuedRun), not stale preview data
        // loaded from a previous run.

        updatePreviewCount('real-preview-count', realData?.total_rows || 0);
        updatePreviewCount('synthetic-preview-count', syntheticData.total_rows || 0);
        setText('user-generated-count', syntheticData.total_rows || 0);
        renderPreviewDataset('real-preview-table', realData);
        renderPreviewDataset('synthetic-preview-table', syntheticData);
    }

    function updatePreviewCount(elementId, totalRows) {
        const element = document.getElementById(elementId);
        if (element) element.textContent = `${totalRows} rows`;
    }

    function renderPreviewDataset(tableId, dataset) {
        const table = document.getElementById(tableId);
        if (!table || !dataset) return;

        const thead = table.querySelector('thead tr');
        const tbody = table.querySelector('tbody');
        if (!thead || !tbody) return;
        thead.innerHTML = '';
        tbody.innerHTML = '';

        dataset.columns.forEach(col => {
            const th = document.createElement('th');
            th.textContent = col;
            thead.appendChild(th);
        });

        dataset.rows.forEach(row => {
            const tr = document.createElement('tr');
            row.forEach(val => {
                const td = document.createElement('td');
                td.textContent = formatPreviewValue(val);
                tr.appendChild(td);
            });
            tbody.appendChild(tr);
        });
    }

    function formatPreviewValue(value) {
        if (typeof value === 'number') return Number.isInteger(value) ? value : value.toFixed(4);
        if (value === null || value === undefined) return '';
        return value;
    }

    function toMetricNumber(value) {
        const numeric = Number(value);
        return Number.isFinite(numeric) ? numeric : 0;
    }

    function formatExecutionTime(ms) {
        const numeric = toMetricNumber(ms);
        if (numeric >= 1000) return `${(numeric / 1000).toFixed(numeric >= 10000 ? 1 : 2)}s`;
        return `${Math.round(numeric)}ms`;
    }

    function formatLatency(ms) {
        const numeric = toMetricNumber(ms);
        if (numeric === 0) return '0ms';
        return `${numeric.toFixed(numeric >= 10 ? 1 : 2)}ms`;
    }

    function formatMemory(mb) {
        const numeric = toMetricNumber(mb);
        if (numeric === 0) return '0 MB';
        return `${numeric.toFixed(numeric >= 10 ? 1 : 2)} MB`;
    }

    function renderSystemPerformance(metrics, options = {}) {
        if (!metrics || typeof metrics !== 'object') return;
        const { includeHybrid = false, includeBaselines = false } = options;

        const hybridMetrics = metrics["Hybrid VAE-CTGAN"];
        if (includeHybrid && hybridMetrics && toMetricNumber(hybridMetrics["Execution Time (ms)"]) > 0) {
            setText('val-exec-time', formatExecutionTime(hybridMetrics["Execution Time (ms)"]));
            setText('val-latency', formatLatency(hybridMetrics["Latency (ms)"]));
            setText('val-memory', formatMemory(hybridMetrics["Memory Usage (MB)"]));
        }

        if (includeBaselines) {
            renderBaseRuntimeList(metrics);
        }
    }

    function renderBaseRuntimeList(metrics) {
        const container = document.getElementById('base-runtime-list');
        if (!container) return;

        const modelOrder = ["Standard VAE", "Standard GAN", "Standard CTGAN"];
        const modelColors = {
            "Standard VAE": "#64748b",
            "Standard GAN": "#0f766e",
            "Standard CTGAN": "#d97706"
        };

        const rows = modelOrder
            .map(model => ({ model, metrics: metrics[model] }))
            .filter(row => row.metrics);

        if (!rows.length) {
            container.innerHTML = `<div class="model-runtime-empty">No baseline metrics loaded</div>`;
            return;
        }

        container.innerHTML = rows.map(({ model, metrics: modelMetrics }) => `
            <div class="model-runtime-card">
                <div class="model-runtime-name">
                    <span>${model.replace("Standard ", "")}</span>
                    <span class="model-runtime-chip" style="background:${modelColors[model]};"></span>
                </div>
                <div class="model-runtime-grid">
                    <div class="model-runtime-stat">
                        <span class="model-runtime-label">Time</span>
                        <span class="model-runtime-value">${formatExecutionTime(modelMetrics["Execution Time (ms)"])}</span>
                    </div>
                    <div class="model-runtime-stat">
                        <span class="model-runtime-label">Latency</span>
                        <span class="model-runtime-value">${formatLatency(modelMetrics["Latency (ms)"])}</span>
                    </div>
                    <div class="model-runtime-stat">
                        <span class="model-runtime-label">Memory</span>
                        <span class="model-runtime-value">${formatMemory(modelMetrics["Memory Usage (MB)"])}</span>
                    </div>
                </div>
            </div>
        `).join('');
    }

    function runtimeMetricsFromDashboard(data) {
        const rows = data?.["Computational performance"]?.data;
        if (!Array.isArray(rows)) return {};

        return rows.reduce((metrics, row) => {
            if (row?.model) {
                metrics[row.model] = {
                    "Execution Time (ms)": row["Execution Time (ms)"],
                    "Latency (ms)": row["Latency (ms)"],
                    "Memory Usage (MB)": row["Memory Usage (MB)"]
                };
            }
            return metrics;
        }, {});
    }

    function hasBaselineComparisonData() {
        return Array.isArray(baselineData?.["Computational performance"]?.data)
            && baselineData["Computational performance"].data.length > 0;
    }

    function applyRuntimeMetricsToBaselineData(metrics) {
        if (!hasBaselineComparisonData()) return;

        const performance = baselineData["Computational performance"];
        const rowsByModel = performance.data.reduce((rows, row) => {
            if (row?.model) rows[row.model] = row;
            return rows;
        }, {});

        Object.entries(metrics).forEach(([model, modelMetrics]) => {
            rowsByModel[model] = { model, ...modelMetrics };
        });

        const modelOrder = ["Standard VAE", "Standard GAN", "Standard CTGAN", "Hybrid VAE-CTGAN"];
        performance.data = modelOrder
            .filter(model => rowsByModel[model])
            .map(model => rowsByModel[model]);

        window.updateBaselineView();
    }

    async function fetchRuntimeMetrics(options = {}) {
        try {
            const { updateBaselineCharts = false } = options;
            const response = await fetch(dataApiUrl('runtime-metrics'));
            if (!response.ok) return;
            const metrics = await response.json();
            renderSystemPerformance(metrics, options);
            if (updateBaselineCharts) {
                applyRuntimeMetricsToBaselineData(metrics);
            }
        } catch (error) {
            console.warn("Runtime metrics unavailable.", error);
        }
    }

    function updateUserVerdict(metrics) {
        const availableScores = [metrics.meanVal, metrics.varVal, metrics.categoricalVal, metrics.categoricalAssociationVal, metrics.corrVal, metrics.f1Val]
            .filter(value => typeof value === 'number' && Number.isFinite(value));
        if (!availableScores.length && !hasElement('user-verdict-text')) return;

        const qualityScore = availableScores.length
            ? availableScores.reduce((sum, value) => sum + value, 0) / availableScores.length
            : 0;

        let verdict = "NEEDS REVIEW";
        let color = "#b45309";
        let description = "The generated data completed, but at least one quality signal is weak. Review the detailed dashboard before using it for modeling.";

        if (qualityScore >= 85) {
            verdict = "READY FOR ANALYSIS";
            color = "#15803d";
            description = "The generated data is closely aligned with the source dataset across the main fidelity and utility checks.";
        } else if (qualityScore >= 70) {
            verdict = "USABLE WITH CAUTION";
            color = "#2563eb";
            description = "The generated data is broadly useful, but you should inspect lower-scoring metrics before downstream use.";
        }

        setText('user-verdict-text', verdict);
        setText('user-verdict-desc', description);
        setText('user-explain-mean', metrics.meanVal !== undefined ? `Numerical averages match the source data at ${metrics.meanVal}%.` : "Numerical mean similarity was not available.");
        setText('user-explain-var', metrics.varVal !== undefined ? `Numerical spread matches the source data at ${metrics.varVal}%.` : "Numerical variance similarity was not available.");
        setText('user-explain-categorical', metrics.categoricalVal !== undefined ? `Category distributions match the source data at ${metrics.categoricalVal}%.` : "Category-distribution similarity was not available.");
        setText('user-explain-categorical-association', metrics.categoricalAssociationVal !== undefined ? `Categorical relationships match the source data at ${metrics.categoricalAssociationVal}%.` : "Categorical-association similarity was not available.");


        const verdictText = document.getElementById('user-verdict-text');
        const verdictIcon = document.getElementById('user-verdict-icon');
        if (verdictText) verdictText.style.color = color;
        if (verdictIcon) {
            verdictIcon.style.color = color;
            verdictIcon.style.borderColor = color;
            verdictIcon.innerHTML = `<i data-lucide="${qualityScore >= 85 ? 'check-circle-2' : 'alert-circle'}" style="width: 2rem; height: 2rem;"></i>`;
            if (typeof lucide !== 'undefined') lucide.createIcons();
        }
    }

    // ==========================================
    // 3. GENERATION CONTROLS
    // ==========================================
    const generateBtn = document.getElementById('btn-generate-data'); 
    const pretrainedBtn = document.getElementById('btn-pretrained-evaluate');
    const generationModeInputs = document.querySelectorAll('input[name="admin-generation-mode"]');
    const uploadTrainingPanel = document.getElementById('upload-training-panel');
    const pretrainedSourcePanel = document.getElementById('pretrained-source-panel');
    const noDataSingleTab = document.getElementById('no-data-single-tab');
    const noDataCombineTab = document.getElementById('no-data-combine-tab');
    const noDataCombinePanel = document.getElementById('no-data-combine-panel');
    const pretrainedDatasetSelect = document.getElementById('pretrained-dataset-select');
    const pretrainedStats = document.getElementById('pretrained-dataset-stats');
    const pretrainedPreviewHead = document.getElementById('pretrained-preview-head');
    const pretrainedPreviewBody = document.getElementById('pretrained-preview-body');
    const pretrainedFieldRoleBody = document.getElementById('pretrained-field-role-body');

    function setNoDataView(view) {
        if (!pretrainedSourcePanel || !noDataCombinePanel) return;
        const combine = view === 'combine';
        pretrainedSourcePanel.dataset.noDataView = combine ? 'combine' : 'single';
        noDataCombinePanel.hidden = !combine;
        [noDataSingleTab, noDataCombineTab].forEach((tab, index) => {
            if (!tab) return;
            const active = combine === (index === 1);
            tab.classList.toggle('active', active);
            tab.setAttribute('aria-pressed', String(active));
        });
    }

    noDataSingleTab?.addEventListener('click', () => setNoDataView('single'));
    noDataCombineTab?.addEventListener('click', () => setNoDataView('combine'));
    setNoDataView('single');

    // Function to toggle panels based on generation mode
    function updateGenerationModeUI() {
        const selected = Array.from(generationModeInputs).find(i => i.checked);
        const isNoData = selected && selected.value === 'no-data';
        // Hide or show upload training panel
        if (uploadTrainingPanel) {
            uploadTrainingPanel.hidden = isNoData;
            uploadTrainingPanel.style.display = isNoData ? 'none' : '';
        }
        // Show or hide pretrained source panel
        if (pretrainedSourcePanel) {
            pretrainedSourcePanel.hidden = !isNoData;
            pretrainedSourcePanel.style.display = isNoData ? '' : 'none';
        }
    }

    // Attach listeners to generation mode radio buttons
    generationModeInputs.forEach(input => {
        input.addEventListener('change', () => {
            if (input.checked) {
                updateGenerationModeUI();
            }
        });
    });

    // Initialize UI on page load
    updateGenerationModeUI();

    const pretrainedCountStatus = document.getElementById('pretrained-count-status');
    const pretrainedSampleCount = document.getElementById('pretrained-sample-count');
    const pretrainedSampleLimit = document.getElementById('pretrained-sample-limit');
    const adminPretrainedResults = document.getElementById('admin-pretrained-results');
    const pretrainedSelectedSummary = document.getElementById('pretrained-selected-summary');
    const pretrainedSelectedContext = document.getElementById('pretrained-selected-context');
    const userUploadSourcePanel = document.getElementById('user-upload-source-panel');
    const userSchemaSourcePanel = document.getElementById('user-schema-source-panel');
    const userCombineSourcePanel = document.getElementById('user-combine-source-panel');
    const schemaMatchButton = document.getElementById('btn-find-schema-match');
    const schemaMatchResults = document.getElementById('schema-match-results');
    const fieldRolePanel = document.getElementById('field-role-panel');
    const fieldRoleBody = document.getElementById('field-role-body');
    const uploadFieldStatus = document.getElementById('upload-field-status');
    const uploadTargetSelect = document.getElementById('upload-target-select');
    const uploadInspectionStatus = document.getElementById('upload-inspection-status');
    const uploadSampleCount = document.getElementById('upload-sample-count');
    const uploadSampleLimit = document.getElementById('upload-sample-limit');
    const crossDomain = document.getElementById('cross-domain');
    const crossTopic = document.getElementById('cross-topic');
    const crossBase = document.getElementById('cross-base');
    const crossSearch = document.getElementById('cross-search');
    const crossFields = document.getElementById('cross-fields');
    const crossSelectedFields = document.getElementById('cross-selected-fields');
    const crossCatalogCount = document.getElementById('cross-catalog-count');
    const crossCount = document.getElementById('cross-count');
    const crossRun = document.getElementById('cross-run');
    const crossAllowIndependent = document.getElementById('cross-allow-independent');
    const crossStatus = document.getElementById('cross-status');
    const crossTargetSummary = document.getElementById('cross-target-summary');
    const crossBridgeSummary = document.getElementById('cross-bridge-summary');
    let crossOptions = [];
    const crossSelected = new Map();
    let selectedColumnRoles = {};
    let uploadedDatasetFields = [];
    let selectedUploadTarget = '';
    let selectedUploadFeatures = new Set();
    let inspectionRequestId = 0;
    let inspectionInProgress = false;
    let runInProgress = false;
    let selectedPretrainedRoles = {};
    let pretrainedRoleSelects = {};
    let pretrainedFeatureDefaults = {};
    let selectedPretrainedFeatures = new Set();
    let pretrainedFeatureChecks = {};
    let pretrainedOptions = [];
    const uncheckedPretrainedFieldKeys = new Set();

    function setupSyntheticRowCountInput(input) {
        if (!input) return;
        input.addEventListener('input', () => {
            input.setCustomValidity('');
            setRunButtonsDisabled(false);
        });
    }

    function isValidSyntheticRowCount(input) {
        if (!input || input.disabled || input.value.trim() === '') return false;
        const value = Number(input.value);
        return Number.isSafeInteger(value) && value >= 1
            && input.checkValidity();
    }

    setupSyntheticRowCountInput(uploadSampleCount);
    setupSyntheticRowCountInput(pretrainedSampleCount);
    const runButtons = [generateBtn, pretrainedBtn, crossRun].filter(Boolean);
    const downloadBtn = document.getElementById('btn-download-dataframe') || document.querySelector('a[href="/download-synthetic"]');
    const downloadReadyNote = document.getElementById('download-ready-note');
    const statusBadge = document.getElementById('lbl-model-status');
    const progressText = document.querySelector('.progress-text');
    const progressFill = document.querySelector('.circular-progress .fill');

    function setDownloadState(state) {
        if (APP_SCOPE !== 'user' || !downloadBtn) return;
        const states = {
            empty: {
                disabled: true,
                icon: "clock",
                label: "WAITING FOR RESULTS",
                note: "The CSV download unlocks after generation reaches 100%."
            },
            running: {
                disabled: true,
                icon: "loader",
                label: "GENERATING DATA",
                note: "Please wait. The CSV will be available when the status shows Results ready."
            },
            ready: {
                disabled: false,
                icon: "download",
                label: "DOWNLOAD SYNTHETIC DATASET (CSV)",
                note: "Generation is complete. Your CSV is ready to download."
            },
            downloading: {
                disabled: true,
                icon: "loader",
                label: "PREPARING DOWNLOAD",
                note: "Preparing the generated CSV file."
            },
            unavailable: {
                disabled: true,
                icon: "alert-circle",
                label: "DOWNLOAD UNAVAILABLE",
                note: "Generate a new dataset to create a downloadable CSV."
            }
        };
        const next = states[state] || states.empty;
        downloadBtn.disabled = next.disabled;
        downloadBtn.innerHTML = `<i data-lucide="${next.icon}"></i> ${next.label}`;
        if (downloadReadyNote) downloadReadyNote.textContent = next.note;
        if (typeof lucide !== 'undefined') lucide.createIcons();
    }

    document.querySelectorAll('input[name="user-data-source"]').forEach(input => {
        input.addEventListener('change', () => {
            if (!input.checked) return;
            const useUpload = input.value === 'upload';
            if (userUploadSourcePanel) userUploadSourcePanel.hidden = !useUpload;
            if (userSchemaSourcePanel) userSchemaSourcePanel.hidden = input.value !== 'schema';
            if (userCombineSourcePanel) userCombineSourcePanel.hidden = input.value !== 'combine';
            document.querySelectorAll('.user-generation-output').forEach(panel => {
                panel.hidden = !useUpload;
            });
        });
    });

    let templateMetadataPromise;

    function loadTemplateMetadata() {
        if (!templateMetadataPromise) {
            templateMetadataPromise = fetch('/shared/pretrained_dataset_metadata.json?v=1')
                .then(response => {
                    if (!response.ok) throw new Error('Dataset descriptions are unavailable.');
                    return response.json();
                })
                .then(document => new Map((document.datasets || []).flatMap(dataset =>
                    (dataset.template_ids || []).map(templateId => [templateId, {
                        description: dataset.description,
                        rural_urban_classification: dataset.rural_urban_classification,
                        rural_urban_basis: dataset.rural_urban_basis
                    }])
                )))
                .catch(() => new Map());
        }
        return templateMetadataPromise;
    }

    async function enrichTemplateOptions(options) {
        const metadata = await loadTemplateMetadata();
        return visiblePretrainedOptions(options).map(option => ({ ...option, ...(metadata.get(option.id) || {}) }));
    }

    function makeDatasetContext(option, showClassification = true) {
        if (!option.description && !(showClassification && option.rural_urban_classification)) return null;
        const context = document.createElement('div');
        context.className = 'dataset-context';
        if (showClassification && option.rural_urban_classification) {
            const geography = document.createElement('p');
            const label = document.createElement('strong');
            label.textContent = `Rural/urban: ${option.rural_urban_classification}`;
            geography.appendChild(label);
            context.appendChild(geography);
        }
        if (option.description) {
            const description = document.createElement('p');
            description.textContent = option.description;
            context.appendChild(description);
        }
        return context;
    }

    function makeCatalogMatchCard(option) {
        const card = document.createElement('article');
        card.className = 'schema-match-result catalog-result-card';
        const heading = document.createElement('div');
        heading.className = 'schema-match-heading';
        const title = document.createElement('div');
        const kicker = document.createElement('span');
        kicker.className = 'workflow-kicker';
        kicker.textContent = formatDomainLabel(option.category);
        const name = document.createElement('h3');
        name.textContent = option.name;
        title.append(kicker, name);
        const facts = document.createElement('div');
        facts.className = 'workflow-facts';
        const stats = option.stats || {};
        [`${stats.rows ?? 0} rows`, `${stats.columns ?? 0} columns`, `${stats.numerical ?? 0} numerical`, `${stats.categorical ?? 0} categorical`, `${stats.targets ?? 0} target${stats.targets === 1 ? '' : 's'}`].forEach(label => {
            const fact = document.createElement('span');
            fact.textContent = label;
            facts.appendChild(fact);
        });
        heading.append(title, facts);

        const roles = document.createElement('div');
        roles.className = 'schema-role-summary';
        [
            ['Numerical', option.numerical_fields],
            ['Categorical', option.categorical_fields],
            ['Target', option.target_fields || [option.target_column]]
        ].forEach(([label, fields]) => {
            const group = document.createElement('p');
            const strong = document.createElement('strong');
            strong.textContent = label;
            const value = document.createElement('span');
            value.textContent = (fields || []).join(', ') || 'None';
            group.append(strong, value);
            roles.appendChild(group);
        });

        const note = document.createElement('p');
        note.className = 'schema-sample-note';
        note.textContent = 'Sample training rows for visualization only. Searching does not start generation or model training.';
        const sourceRows = Math.max(1, Number(option.stats?.rows || 0));
        const batchSize = sourceRows * 5;
        const rowCountLabel = document.createElement('label');
        rowCountLabel.className = 'pretrained-row-count catalog-row-count';
        rowCountLabel.textContent = 'Total synthetic rows to generate';
        const rowCountInput = document.createElement('input');
        rowCountInput.type = 'number';
        rowCountInput.min = '1';
        rowCountInput.step = '1';
        rowCountInput.inputMode = 'numeric';
        rowCountInput.placeholder = 'Enter row count';
        rowCountInput.value = '100';
        rowCountInput.required = true;
        rowCountInput.addEventListener('input', () => rowCountInput.setCustomValidity(''));
        const rowCountHint = document.createElement('small');
        rowCountHint.textContent = `Up to ${batchSize.toLocaleString()} rows per batch (source rows × 5). Larger requests run in batches.`;
        rowCountLabel.append(rowCountInput, rowCountHint);
        const useButton = document.createElement('button');
        useButton.type = 'button';
        useButton.className = 'pretrained-use-button schema-use-button';
        useButton.textContent = 'USE DATASET';
        useButton.addEventListener('click', () => {
            const targetFields = option.target_fields || [option.target_column].filter(Boolean);
            const targetColumn = targetFields[0];
            const selectedFeatures = [
                ...(option.numerical_fields || []),
                ...(option.categorical_fields || [])
            ].filter(field => field !== targetColumn);
            if (!option.id || !targetColumn || !selectedFeatures.length) {
                alert('This pre-trained dataset cannot be used because its field roles are incomplete.');
                return;
            }
            const sampleCount = Number(rowCountInput.value);
            if (!Number.isSafeInteger(sampleCount) || sampleCount < 1) {
                rowCountInput.setCustomValidity('Enter a positive whole number of rows.');
                rowCountInput.reportValidity();
                return;
            }
            const columnRoles = {};
            selectedFeatures.forEach(field => {
                columnRoles[field] = (option.numerical_fields || []).includes(field)
                    ? 'numerical'
                    : 'categorical';
            });
            columnRoles[targetColumn] = 'target';
            useButton.disabled = true;
            useButton.textContent = 'LOADING';
            document.querySelectorAll('.user-generation-output').forEach(panel => {
                panel.hidden = false;
            });
            beginQueuedRun(`${DATA_API_BASE}/pretrained/generate-evaluate`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    template_id: option.id,
                    column_roles: columnRoles,
                    selected_features: selectedFeatures,
                    sample_count: sampleCount
                })
            }).finally(() => {
                useButton.disabled = false;
                useButton.textContent = 'USE DATASET';
            });
        });
        const wrap = document.createElement('div');
        wrap.className = 'pretrained-preview-wrap';
        const table = document.createElement('table');
        table.className = 'pretrained-preview-table';
        const head = document.createElement('thead');
        const headerRow = document.createElement('tr');
        (option.columns || []).forEach(column => {
            const cell = document.createElement('th');
            cell.textContent = column;
            headerRow.appendChild(cell);
        });
        head.appendChild(headerRow);
        const body = document.createElement('tbody');
        (option.preview || []).forEach(row => {
            const tableRow = document.createElement('tr');
            (option.columns || []).forEach(column => {
                const cell = document.createElement('td');
                cell.textContent = row[column] ?? '—';
                tableRow.appendChild(cell);
            });
            body.appendChild(tableRow);
        });
        table.append(head, body);
        wrap.appendChild(table);
        card.append(heading);
        const context = makeDatasetContext(option);
        if (context) card.appendChild(context);
        card.append(roles, note, rowCountLabel, useButton, wrap);
        return card;
    }

    function renderSchemaMatches(matches) {
        if (!schemaMatchResults) return;
        schemaMatchResults.replaceChildren(...matches.map(makeCatalogMatchCard));
        schemaMatchResults.hidden = matches.length === 0;
    }

    function setupSchemaSearch({ buttonId, inputPrefix, onMatches = renderSchemaMatches, automatic = false }) {
        const button = document.getElementById(buttonId);
        if (!button && !automatic) return null;
        let requestNumber = 0;
        let debounceTimer = null;
        const runSearch = async () => {
            const activeRequest = ++requestNumber;
            const payload = {
                category: document.getElementById(`${inputPrefix}-category`)?.value,
                numerical: Number(document.getElementById(`${inputPrefix}-numerical`)?.value),
                categorical: Number(document.getElementById(`${inputPrefix}-categorical`)?.value),
                targets: Number(document.getElementById(`${inputPrefix}-targets`)?.value)
            };
            if (button) button.disabled = true;
            const statusId = inputPrefix === 'admin-schema' ? 'admin-schema-match-status' : 'schema-match-status';
            setText(statusId, automatic ? 'Updating matching datasets...' : 'Searching the dataset catalog...');
            try {
                let response = await fetch(`${DATA_API_BASE}/schema-match`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                let data = await response.json();
                let filterDomainLocally = false;
                if (
                    !response.ok
                    && response.status === 400
                    && payload.category !== 'all'
                    && data.error === 'Choose a valid dataset category.'
                ) {
                    setText(statusId, 'Refreshing the domain catalog...');
                    response = await fetch(`${DATA_API_BASE}/schema-match`, {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ ...payload, category: 'all' })
                    });
                    data = await response.json();
                    filterDomainLocally = response.ok;
                }
                if (!response.ok) throw new Error(data.error || 'The catalog could not be searched.');
                if (activeRequest !== requestNumber) return;
                let matches = data.matches || (data.match ? [data.match] : []);
                if (filterDomainLocally) {
                    matches = matches.filter(option => option.category === payload.category);
                }
                matches = await enrichTemplateOptions(matches);
                if (activeRequest !== requestNumber) return;
                onMatches(matches);
                if (!matches.length) {
                    setText(statusId, 'No dataset meets those minimums.');
                    return;
                }
                const selectionNote = inputPrefix === 'admin-schema'
                    ? ' The numerical and categorical values also limit TSTR selections.'
                    : '';
                setText(statusId, `${matches.length} dataset${matches.length === 1 ? ' meets' : 's meet'} all minimum requirements.${selectionNote}`);
            } catch (error) {
                if (activeRequest !== requestNumber) return;
                setText(statusId, error.message || 'The catalog could not be searched.');
            } finally {
                if (button) button.disabled = false;
            }
        };
        if (button) button.addEventListener('click', runSearch);
        if (automatic) {
            const inputs = [
                document.getElementById(`${inputPrefix}-category`),
                document.getElementById(`${inputPrefix}-numerical`),
                document.getElementById(`${inputPrefix}-categorical`),
                document.getElementById(`${inputPrefix}-targets`)
            ].filter(Boolean);
            inputs.forEach(input => {
                const eventName = input.tagName === 'SELECT' ? 'change' : 'input';
                input.addEventListener(eventName, () => {
                    window.clearTimeout(debounceTimer);
                    debounceTimer = window.setTimeout(runSearch, eventName === 'change' ? 0 : 300);
                });
            });
        }
        return runSearch;
    }

    setupSchemaSearch({ buttonId: 'btn-find-schema-match', inputPrefix: 'user-schema' });

    function crossFieldKey(name, studentPerformance = false) {
        const key = String(name).toLowerCase().replace(/[^a-z0-9]/g, '');
        if (!studentPerformance) return key;
        const aliases = {
            sex: 'gender',
            internet: 'internetaccess',
            attendancerate: 'attendancepercentage',
            attendancepercent: 'attendancepercentage',
            attendance: 'attendancepercentage',
            extracurricular: 'extracurricularactivities',
            parenteducation: 'parentaleducation'
        };
        return aliases[key] || key;
    }

    function crossBridgeFields(base, source) {
        if (!base || !source || base.category !== source.category) {
            return { numeric: [], categorical: [], count: 0 };
        }
        const studentPerformance = base.category === 'education'
            && base.topic === 'Student performance' && source.topic === 'Student performance';
        const key = field => crossFieldKey(field, studentPerformance);
        const numericKeys = new Set((source?.numerical_fields || []).map(key));
        const categoricalKeys = new Set((source?.categorical_fields || []).map(key));
        const numeric = (base?.numerical_fields || []).filter(field => numericKeys.has(key(field)));
        const categorical = (base?.categorical_fields || []).filter(field => categoricalKeys.has(key(field)));
        return { numeric, categorical, count: numeric.length + categorical.length };
    }

    const ALL_CROSS_TOPICS = '__all__';
    const ALL_CROSS_DOMAINS = '__all__';

    function crossVisibleOptions() {
        return crossOptions.filter(option => (crossDomain?.value === ALL_CROSS_DOMAINS || option.category === crossDomain?.value) &&
            (crossTopic?.value === ALL_CROSS_TOPICS || (option.topic || 'Other datasets') === crossTopic?.value));
    }

    function populateCrossTopicOptions() {
        if (!crossTopic || !crossDomain) return;
        const counts = new Map();
        crossOptions.filter(option => crossDomain.value === ALL_CROSS_DOMAINS || option.category === crossDomain.value).forEach(option => {
            const topic = option.topic || 'Other datasets';
            counts.set(topic, (counts.get(topic) || 0) + 1);
        });
        const previous = crossTopic.value;
        const topics = [...counts].sort((left, right) => right[1] - left[1] || left[0].localeCompare(right[0]));
        const all = document.createElement('option');
        all.value = ALL_CROSS_TOPICS;
        all.textContent = `All dataset types (${[...counts.values()].reduce((sum, count) => sum + count, 0)})`;
        crossTopic.replaceChildren(all, ...topics.map(([topic, count]) => {
            const item = document.createElement('option');
            item.value = topic;
            item.textContent = `${topic} (${count})`;
            return item;
        }));
        if (previous === ALL_CROSS_TOPICS || counts.has(previous)) crossTopic.value = previous;
        populateCrossBaseOptions();
    }

    function populateCrossBaseOptions() {
        if (!crossBase || !crossDomain || !crossTopic) return;
        const topicOptions = crossVisibleOptions();
        const available = topicOptions.filter(option => option.target_column);
        const compatibleCount = candidate => topicOptions.filter(other =>
            other.id !== candidate.id && crossBridgeFields(candidate, other).count >= 2
        ).length;
        available.sort((left, right) => compatibleCount(right) - compatibleCount(left) || left.name.localeCompare(right.name));
        const previous = crossBase.value;
        crossBase.replaceChildren(...available.map(option => {
            const item = document.createElement('option');
            item.value = option.id;
            item.textContent = `${option.name} · Target: ${option.target_column}`;
            return item;
        }));
        if (available.some(option => option.id === previous)) crossBase.value = previous;
        renderCrossBuilder();
    }

    function renderCrossSelectedFields(base) {
        if (!crossSelectedFields) return;
        crossSelectedFields.replaceChildren();
        if (!crossSelected.size) {
            const empty = document.createElement('span');
            empty.className = 'cross-selection-empty';
            empty.textContent = 'No features selected yet.';
            crossSelectedFields.appendChild(empty);
            return;
        }
        [...crossSelected.entries()].forEach(([key, item]) => {
            const source = crossOptions.find(option => option.id === item.template_id);
            const chip = document.createElement('button');
            chip.type = 'button';
            chip.className = 'cross-selected-chip';
            chip.setAttribute('aria-label', `Remove ${item.field} from ${source?.name || 'selected dataset'}`);
            chip.textContent = `${item.field} · ${item.template_id === base.id ? 'outcome dataset' : source?.name || 'another dataset'} ×`;
            chip.addEventListener('click', () => {
                crossSelected.delete(key);
                refreshCrossSelection();
            });
            crossSelectedFields.appendChild(chip);
        });
    }

    function refreshCrossSelection() {
        crossFields?.querySelectorAll('input[data-field-key]').forEach(check => {
            check.checked = crossSelected.has(check.dataset.selectionKey);
        });
        const base = crossOptions.find(option => option.id === crossBase?.value);
        if (base) renderCrossSelectedFields(base);
        updateCrossStatus();
    }

    function makeCrossDatasetCard(option, base, search) {
        const isBase = option.id === base.id;
        const shared = crossBridgeFields(base, option);
        const compatible = isBase || shared.count >= 2;
        const section = document.createElement('section');
        section.className = `cross-field-section${compatible ? '' : ' cross-field-section-independent'}`;
        section.dataset.templateId = option.id;
        const heading = document.createElement('div');
        heading.className = 'cross-card-heading';
        const title = document.createElement('h4');
        title.textContent = `${option.name} · ${option.topic || 'Other datasets'} · ${option.category}`;
        const badge = document.createElement('span');
        badge.className = 'cross-card-badge';
        badge.textContent = isBase ? 'Outcome dataset' : compatible ? `${shared.count} shared fields` : 'Independent';
        heading.append(title, badge);
        section.appendChild(heading);
        const context = makeDatasetContext(option);
        if (context) section.appendChild(context);
        const note = document.createElement('p');
        note.className = 'cross-card-note';
        note.textContent = isBase
            ? `Outcome: ${base.target_column}`
            : compatible
                ? `Matching through ${[...shared.numeric, ...shared.categorical].join(', ')} is attempted. This does not verify how this source's fields relate to ${base.target_column}. Incompatible or sparse optional fields are excluded; the run stops if too few usable fields remain.`
                : 'This source has no reliable shared-field match. Select independent sampling below to include it without an inferred outcome relationship.';
        section.appendChild(note);
        const matchesDataset = `${option.name} ${option.topic || ''} ${option.category}`.toLowerCase().includes(search);
        const fields = [
            ...(option.numerical_fields || []).map(field => ({ field, role: 'Numerical' })),
            ...(option.categorical_fields || []).map(field => ({ field, role: 'Categorical' }))
        ].filter(item => matchesDataset || item.field.toLowerCase().includes(search));
        fields.sort((left, right) => left.field.localeCompare(right.field));
        if (search && !matchesDataset && !fields.length) return null;
        const fieldList = document.createElement('div');
        fieldList.className = 'cross-card-fields';
        fields.forEach(({ field, role }) => {
            const key = `${option.id}::${field}`;
            const row = document.createElement('label');
            row.className = 'cross-field-row';
            const check = document.createElement('input');
            check.type = 'checkbox';
            check.dataset.selectionKey = key;
            check.dataset.templateId = option.id;
            check.dataset.fieldName = field;
            check.checked = crossSelected.has(key);
            const name = document.createElement('span');
            name.textContent = field;
            const type = document.createElement('small');
            type.textContent = role;
            row.append(check, name, type);
            check.addEventListener('change', () => {
                if (check.checked) crossSelected.set(key, { template_id: option.id, field });
                else crossSelected.delete(key);
                refreshCrossSelection();
            });
            fieldList.appendChild(row);
        });
        if (!fields.length) {
            const empty = document.createElement('p');
            empty.className = 'cross-selection-empty';
            empty.textContent = 'No features are available.';
            fieldList.appendChild(empty);
        }
        section.appendChild(fieldList);
        return section;
    }

    function renderCrossBuilder() {
        if (!crossFields || !crossBase || !crossDomain || !crossTopic) return;
        const topicOptions = crossVisibleOptions();
        const base = topicOptions.find(option => option.id === crossBase.value);
        if (!base) {
            crossFields.replaceChildren();
            if (crossTargetSummary) crossTargetSummary.textContent = 'No outcome dataset is available in this selection.';
            if (crossBridgeSummary) crossBridgeSummary.textContent = 'Choose another dataset type or domain.';
            if (crossCatalogCount) crossCatalogCount.textContent = '';
            crossSelectedFields?.replaceChildren();
            updateCrossStatus();
            return;
        }
        if (crossTargetSummary) crossTargetSummary.textContent = `Your outcome is ${base.target_column} from ${base.name}.`;
        if (crossBridgeSummary) crossBridgeSummary.textContent = 'Choose sources with at least two compatible shared fields for matched rows. Independent sampling requires an explicit choice.';
        const search = crossSearch?.value.trim().toLowerCase() || '';
        const ordered = [...topicOptions].sort((left, right) => {
            if (left.id === base.id) return -1;
            if (right.id === base.id) return 1;
            const bridgeDifference = crossBridgeFields(base, right).count - crossBridgeFields(base, left).count;
            return bridgeDifference || left.name.localeCompare(right.name);
        });
        const sections = ordered.map(option => makeCrossDatasetCard(option, base, search)).filter(Boolean);
        crossFields.replaceChildren(...sections);
        if (crossCatalogCount) crossCatalogCount.textContent = `${sections.length} of ${topicOptions.length} datasets shown · ${topicOptions.filter(option => option.id !== base.id && crossBridgeFields(base, option).count >= 2).length} have shared fields for matching`;
        renderCrossSelectedFields(base);
        updateCrossStatus();
    }

    function crossIndependentCount() {
        const base = crossOptions.find(option => option.id === crossBase?.value);
        if (!base) return 0;
        const donorIds = new Set([...crossSelected.values()]
            .filter(item => item.template_id !== base.id).map(item => item.template_id));
        return [...donorIds].filter(sourceId => {
            const source = crossOptions.find(option => option.id === sourceId);
            return source && crossBridgeFields(base, source).count < 2;
        }).length;
    }

    function updateCrossStatus() {
        if (!crossRun || !crossStatus || !crossBase) return;
        const baseId = crossBase.value;
        const selected = [...crossSelected.values()];
        const donorIds = new Set(selected.filter(item => item.template_id !== baseId).map(item => item.template_id));
        const count = Number(crossCount?.value);
        const validCount = Number.isSafeInteger(count) && count > 0;
        const independentCount = crossIndependentCount();
        const needsIndependentConsent = independentCount > 0 && !crossAllowIndependent?.checked;
        crossRun.disabled = runInProgress || !validCount || !selected.length || !donorIds.size || needsIndependentConsent;
        crossStatus.textContent = !baseId
            ? 'Choose a dataset type with an outcome dataset.'
            : !selected.length
                ? 'Choose at least one feature from a dataset other than the outcome dataset.'
                : !donorIds.size
                    ? 'Add a feature from another dataset to combine sources.'
                    : !validCount
                        ? 'Enter a positive whole number of rows.'
                        : needsIndependentConsent
                            ? `${independentCount} source${independentCount === 1 ? '' : 's'} cannot be matched by shared fields. Choose other sources or explicitly allow independent sampling.`
                            : `${selected.length} feature${selected.length === 1 ? '' : 's'} selected from ${donorIds.size + 1} datasets. ${independentCount ? `${independentCount} source${independentCount === 1 ? '' : 's'} will be sampled independently. ` : 'Sources will be matched by shared fields. '}Relationships between donor fields and the outcome are unverified unless a source shares an equivalent outcome. Full TSTR is unavailable.`;
    }

    async function loadCrossOptions() {
        if (!crossDomain) return;
        try {
            const response = await fetch(`${DATA_API_BASE}/pretrained/options`);
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || 'Feature library could not be loaded.');
            crossOptions = await enrichTemplateOptions(data.options || []);
            populateCrossTopicOptions();
        } catch (error) {
            if (crossStatus) crossStatus.textContent = error.message || 'Feature library could not be loaded.';
        }
    }

    crossDomain?.addEventListener('change', () => {
        crossSelected.clear();
        if (crossSearch) crossSearch.value = '';
        populateCrossTopicOptions();
    });
    crossTopic?.addEventListener('change', () => {
        const visibleIds = new Set(crossVisibleOptions().map(option => option.id));
        if (!visibleIds.has(crossBase?.value)) crossSelected.clear();
        else for (const [key, item] of crossSelected) {
            if (!visibleIds.has(item.template_id)) crossSelected.delete(key);
        }
        if (crossSearch) crossSearch.value = '';
        populateCrossBaseOptions();
    });
    crossBase?.addEventListener('change', () => {
        crossSelected.clear();
        if (crossSearch) crossSearch.value = '';
        renderCrossBuilder();
    });
    crossSearch?.addEventListener('input', renderCrossBuilder);
    crossCount?.addEventListener('input', updateCrossStatus);
    crossAllowIndependent?.addEventListener('change', updateCrossStatus);
    crossRun?.addEventListener('click', () => {
        if (crossRun.disabled) return;
        if (APP_SCOPE === 'user') {
            document.querySelectorAll('.user-generation-output').forEach(panel => { panel.hidden = false; });
        }
        beginQueuedRun(`${DATA_API_BASE}/pretrained/compose`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                base_template_id: crossBase.value,
                fields: [...crossSelected.values()],
                sample_count: Number(crossCount.value),
                allow_independent: Boolean(crossAllowIndependent?.checked)
            })
        });
    });
    loadCrossOptions();

    function setRunButtonsDisabled(disabled) {
        runButtons.forEach(button => {
            const needsUpload = button === generateBtn
                && (inspectionInProgress || !fileInput?.files?.length || !selectedUploadTarget
                    || !selectedUploadFeatures.size || !isValidSyntheticRowCount(uploadSampleCount));
            const needsTemplate = APP_SCOPE === 'admin' && button === pretrainedBtn
                && (!pretrainedDatasetSelect?.value || !selectedPretrainedFeatures.size
                    || !isValidSyntheticRowCount(pretrainedSampleCount));
            const needsCross = button === crossRun && (!crossBase?.value || !crossSelected.size ||
                ![...crossSelected.values()].some(item => item.template_id !== crossBase.value) ||
                !isValidSyntheticRowCount(crossCount) ||
                (crossIndependentCount() > 0 && !crossAllowIndependent?.checked));
            button.disabled = disabled || runInProgress || needsUpload || needsTemplate || needsCross;
        });
    }

    setRunButtonsDisabled(false);

    function setUploadFeedback(message, state = '') {
        if (!uploadInspectionStatus) return;
        uploadInspectionStatus.textContent = message;
        uploadInspectionStatus.dataset.state = state;
    }

    async function beginQueuedRun(url, options) {
        runInProgress = true;
        resetRunDisplay();
        setDownloadState('running');
        setRunButtonsDisabled(true);
        if (statusBadge) {
            statusBadge.textContent = "PROCESSING";
            statusBadge.style.color = "#b45309";
            statusBadge.style.background = "#fef3c7";
        }
        try {
            const response = await fetch(url, options);
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || "Generation could not start");
            if (APP_SCOPE === 'user' && data.job_id) {
                activeJobId = data.job_id;
                localStorage.setItem('hybrid-active-job-id', activeJobId);
                if (statusBadge && data.queue_position) statusBadge.textContent = `QUEUED #${data.queue_position}`;
            }
            const stats = data.stats || data.dataset_stats || {};
            setText('val-rows', stats.rows ?? 'Private');
            setText('val-cols', stats.columns ?? '0');
            setText('val-num', stats.numerical ?? stats.numeric ?? '0');
            setText('val-cat', stats.categorical ?? '0');
            setText('val-ordinal', stats.ordinal ?? '0');
            startProgressPolling();
        } catch (error) {
            runInProgress = false;
            console.error("Generation could not start:", error);
            if (statusBadge) {
                statusBadge.textContent = "ERROR";
                statusBadge.style.color = "#dc2626";
                statusBadge.style.background = "#fee2e2";
            }
            alert(error.message || "Execution failed.");
            setRunButtonsDisabled(false);
            setDownloadState('unavailable');
        }
    }

    function formatDomainLabel(category) {
        const labels = {
            agriculture: 'Agriculture',
            cybersecurity: 'Cybersecurity',
            ecommerce: 'E-commerce',
            education: 'Education',
            entertainment: 'Entertainment',
            finance: 'Finance & Lending',
            government_legal: 'Government & Legal',
            healthcare: 'Healthcare',
            socioeconomic: 'Socioeconomic Development',
            weather_environment: 'Weather & Environment'
        };
        return labels[category] || 'Other';
    }

    function renderPretrainedOption(option) {
        if (!option) {
            selectedPretrainedRoles = {};
            pretrainedRoleSelects = {};
            pretrainedFeatureDefaults = {};
            selectedPretrainedFeatures = new Set();
            pretrainedFeatureChecks = {};
            if (pretrainedStats) pretrainedStats.replaceChildren();
            if (pretrainedPreviewHead) pretrainedPreviewHead.replaceChildren();
            if (pretrainedPreviewBody) pretrainedPreviewBody.replaceChildren();
            if (pretrainedFieldRoleBody) pretrainedFieldRoleBody.replaceChildren();
            return;
        }
        const stats = option.stats || {};
        if (pretrainedStats) {
            pretrainedStats.replaceChildren();
            [
                `${formatDomainLabel(option.category)} domain`,
                `${stats.rows ?? 0} training rows`,
                `${stats.columns ?? 0} available columns`,
                `${stats.numerical ?? 0} numerical`,
                `${stats.categorical ?? 0} categorical`
            ].forEach(label => {
                const item = document.createElement('span');
                item.textContent = label;
                pretrainedStats.appendChild(item);
            });
        }

        if (pretrainedPreviewHead && pretrainedPreviewBody) {
            pretrainedPreviewHead.replaceChildren();
            pretrainedPreviewBody.replaceChildren();
            const headerRow = document.createElement('tr');
            (option.columns || []).forEach(column => {
                const cell = document.createElement('th');
                cell.textContent = column;
                cell.dataset.pretrainedField = column;
                headerRow.appendChild(cell);
            });
            pretrainedPreviewHead.appendChild(headerRow);
            (option.preview || []).forEach(row => {
                const tableRow = document.createElement('tr');
                (option.columns || []).forEach(column => {
                    const cell = document.createElement('td');
                    cell.textContent = row[column] ?? '—';
                    cell.dataset.pretrainedField = column;
                    tableRow.appendChild(cell);
                });
                pretrainedPreviewBody.appendChild(tableRow);
            });
        }
        const fields = option.fields?.length
            ? option.fields
            : (option.columns || []).map(column => {
                const values = (option.preview || [])
                    .map(row => row[column])
                    .filter(value => value !== null && value !== undefined && value !== '');
                return {
                    name: column,
                    inferred_role: values.length && values.every(value => typeof value === 'number')
                        ? 'numerical'
                        : 'categorical',
                    unique_values: new Set(values.map(value => String(value))).size
                };
            });
        renderPretrainedFieldRoles(fields, option);
    }

    function updatePretrainedPreviewColumns() {
        document.querySelectorAll('[data-pretrained-field]').forEach(cell => {
            cell.hidden = false;
        });
    }

    function updatePretrainedRoleCounts(option) {
        const counts = { numerical: 0, categorical: 0, target: 0 };
        Object.entries(selectedPretrainedRoles).forEach(([name, role]) => {
            if (role === 'target') counts.target += 1;
            else if (selectedPretrainedFeatures.has(name) && counts[role] !== undefined) counts[role] += 1;
        });
        Object.entries(counts).forEach(([role, count]) => {
            setText(`pretrained-field-count-${role}`, count);
        });
        const featureCount = counts.numerical + counts.categorical;
        setText('pretrained-field-count-feature', featureCount);
        if (pretrainedStats) {
            pretrainedStats.replaceChildren();
            [
                `${formatDomainLabel(option?.category)} domain`,
                `${option?.stats?.rows ?? 0} training rows`,
                `${option?.stats?.columns ?? 0} columns`,
                `${counts.numerical} numerical`,
                `${counts.categorical} categorical`,
                `${featureCount} X features`,
                `${counts.target} target`
            ].forEach(label => {
                const item = document.createElement('span');
                item.textContent = label;
                pretrainedStats.appendChild(item);
            });
        }
    }

    function renderPretrainedFieldRoles(fields, option) {
        if (!pretrainedFieldRoleBody) return;
        selectedPretrainedRoles = {};
        pretrainedRoleSelects = {};
        pretrainedFeatureDefaults = {};
        selectedPretrainedFeatures = new Set();
        pretrainedFeatureChecks = {};
        pretrainedFieldRoleBody.replaceChildren();
        fields.forEach(field => {
            selectedPretrainedRoles[field.name] = field.inferred_role;
            pretrainedFeatureDefaults[field.name] = field.feature_role
                || (field.inferred_role === 'numerical' ? 'numerical' : 'categorical');
            const row = document.createElement('tr');
            const includeCell = document.createElement('td');
            const include = document.createElement('input');
            include.type = 'checkbox';
            include.checked = true;
            include.disabled = field.inferred_role === 'target';
            include.setAttribute('aria-label', `Include ${field.name} in TSTR evaluation`);
            if (field.inferred_role !== 'target') selectedPretrainedFeatures.add(field.name);
            include.addEventListener('change', () => {
                if (include.checked) selectedPretrainedFeatures.add(field.name);
                else selectedPretrainedFeatures.delete(field.name);
                row.classList.toggle('feature-removed', !include.checked && !include.disabled);
                updatePretrainedRoleCounts(option);
                updatePretrainedPreviewColumns();
                if (pretrainedCountStatus) {
                    pretrainedCountStatus.textContent = `${selectedPretrainedFeatures.size} X feature${selectedPretrainedFeatures.size === 1 ? '' : 's'} selected for output and TSTR. Unchecked X fields will be removed.`;
                    pretrainedCountStatus.className = selectedPretrainedFeatures.size
                        ? 'pretrained-count-status success'
                        : 'pretrained-count-status error';
                }
            });
            pretrainedFeatureChecks[field.name] = include;
            includeCell.appendChild(include);
            const nameCell = document.createElement('td');
            nameCell.textContent = field.name;
            const valuesCell = document.createElement('td');
            valuesCell.textContent = `${field.unique_values} unique`;
            const roleCell = document.createElement('td');
            const select = document.createElement('select');
            select.setAttribute('aria-label', `Pretrained type for ${field.name}`);
            [
                ['numerical', 'Numerical'],
                ['categorical', 'Categorical'],
                ['target', 'Target']
            ].forEach(([value, label]) => {
                const item = document.createElement('option');
                item.value = value;
                item.textContent = label;
                item.selected = value === field.inferred_role;
                select.appendChild(item);
            });
            select.addEventListener('change', () => {
                if (select.value === 'target') {
                    Object.entries(selectedPretrainedRoles).forEach(([name, role]) => {
                        if (name !== field.name && role === 'target') {
                            const featureRole = pretrainedFeatureDefaults[name] || 'categorical';
                            selectedPretrainedRoles[name] = featureRole;
                            selectedPretrainedFeatures.add(name);
                            if (pretrainedRoleSelects[name]) {
                                pretrainedRoleSelects[name].value = featureRole;
                            }
                            if (pretrainedFeatureChecks[name]) {
                                pretrainedFeatureChecks[name].disabled = false;
                                pretrainedFeatureChecks[name].checked = true;
                                pretrainedFeatureChecks[name].closest('tr')?.classList.remove('feature-removed');
                            }
                        }
                    });
                    selectedPretrainedFeatures.delete(field.name);
                    include.checked = true;
                    include.disabled = true;
                    row.classList.remove('feature-removed');
                } else {
                    include.disabled = false;
                    if (!selectedPretrainedFeatures.has(field.name)) {
                        selectedPretrainedFeatures.add(field.name);
                        include.checked = true;
                    }
                }
                selectedPretrainedRoles[field.name] = select.value;
                updatePretrainedRoleCounts(option);
                updatePretrainedPreviewColumns();
                if (pretrainedCountStatus) {
                    const targetName = Object.keys(selectedPretrainedRoles).find(
                        name => selectedPretrainedRoles[name] === 'target'
                    );
                    const featureCount = Object.values(selectedPretrainedRoles).filter(
                        role => role === 'numerical' || role === 'categorical'
                    ).length;
                    pretrainedCountStatus.textContent = targetName
                        ? `Target: ${targetName}. ${featureCount} X features are selected for output and TSTR; unchecked X fields will be removed.`
                        : 'Choose exactly one target. Numerical and categorical fields are available as TSTR X features.';
                    pretrainedCountStatus.className = 'pretrained-count-status';
                }
            });
            pretrainedRoleSelects[field.name] = select;
            roleCell.appendChild(select);
            row.append(includeCell, nameCell, valuesCell, roleCell);
            pretrainedFieldRoleBody.appendChild(row);
        });
        updatePretrainedRoleCounts(option);
        updatePretrainedPreviewColumns();
        if (pretrainedCountStatus) {
            const targetName = Object.keys(selectedPretrainedRoles).find(
                name => selectedPretrainedRoles[name] === 'target'
            );
            const featureCount = selectedPretrainedFeatures.size;
            pretrainedCountStatus.textContent = targetName
                ? `Target: ${targetName}. ${featureCount} X features are selected for output and TSTR; unchecked X fields will be removed.`
                : `${fields.length} fields are ready; choose exactly one target.`;
            pretrainedCountStatus.className = 'pretrained-count-status';
        }
    }

    function updateFieldRoleCounts() {
        const counts = { numerical: 0, categorical: 0, ordinal: 0, ignore: 0 };
        Object.entries(selectedColumnRoles).forEach(([name, role]) => {
            if (counts[role] !== undefined) counts[role] += 1;
        });
        Object.entries(counts).forEach(([role, count]) => setText(`field-count-${role}`, count));
        setText('val-num', counts.numerical);
        setText('val-cat', counts.categorical);
        setText('val-ordinal', counts.ordinal);
        if (uploadFieldStatus) {
            const featureCount = selectedUploadFeatures.size;
            uploadFieldStatus.textContent = selectedUploadTarget
                ? `${selectedUploadTarget} is Y. ${featureCount} X feature${featureCount === 1 ? '' : 's'} selected for TSTR; all fields will be generated.`
                : 'Choose one required Y target.';
        }
        setRunButtonsDisabled(false);
    }

    function chooseDefaultUploadTarget(fields) {
        const preferred = ['target', 'label', 'class', 'outcome', 'result', 'g3',
            'finalgrade', 'studentperformance', 'status', 'quality', 'grade',
            'risk', 'diagnosis', 'churn', 'state'];
        for (const name of preferred) {
            const match = fields.find(field =>
                String(field.name).toLowerCase().replace(/[^a-z0-9]/g, '') === name);
            if (match) return match.name;
        }
        // Numeric outcomes are valid targets too. Choosing the last categorical
        // field silently selected "romantic" for student-mat instead of G3.
        return fields.at(-1)?.name || '';
    }

    function makeUploadFeatureGroup(title, fields, role) {
        const group = document.createElement('div');
        group.className = `pretrained-format-cell pretrained-format-role ${role}`;
        const heading = document.createElement('h4');
        heading.textContent = title;
        group.appendChild(heading);
        fields.forEach(field => {
            const label = document.createElement('label');
            const input = document.createElement('input');
            input.type = 'checkbox';
            input.checked = selectedUploadFeatures.has(field.name);
            input.dataset.fieldName = field.name;
            input.dataset.fieldRole = role;
            input.addEventListener('change', () => {
                if (input.checked) selectedUploadFeatures.add(field.name);
                else selectedUploadFeatures.delete(field.name);
                updateFieldRoleCounts();
            });
            const name = document.createElement('span');
            name.textContent = field.name;
            label.append(input, name);
            group.appendChild(label);
        });
        if (!fields.length) {
            const empty = document.createElement('small');
            empty.textContent = 'None';
            group.appendChild(empty);
        }
        return group;
    }

    function renderFieldRoles(fields, fileName = '', rowCount = 0, preserveSelection = false) {
        if (!fieldRoleBody || !fieldRolePanel) return;
        uploadedDatasetFields = fields;
        if (!preserveSelection) {
            selectedColumnRoles = {};
            fields.forEach(field => {
                selectedColumnRoles[field.name] = field.inferred_role === 'numerical' ? 'numerical' : 'categorical';
            });
            selectedUploadTarget = chooseDefaultUploadTarget(fields);
            selectedUploadFeatures = new Set(
                fields.filter(field => field.name !== selectedUploadTarget).map(field => field.name)
            );
        }
        fieldRoleBody.replaceChildren();

        if (uploadTargetSelect) {
            uploadTargetSelect.replaceChildren(...fields.map(field => {
                const option = document.createElement('option');
                option.value = field.name;
                option.textContent = field.name;
                return option;
            }));
            uploadTargetSelect.value = selectedUploadTarget;
        }

        const card = document.createElement('article');
        card.className = 'pretrained-format-card selected';
        const title = document.createElement('div');
        title.className = 'pretrained-format-cell pretrained-format-title';
        const name = document.createElement('strong');
        name.textContent = String(fileName || 'Uploaded dataset').replace(/\.csv$/i, '').replaceAll('_', ' ');
        const facts = document.createElement('small');
        facts.textContent = `${rowCount} rows · Uploaded CSV`;
        title.append(name, facts);

        const featureFields = fields.filter(field => field.name !== selectedUploadTarget);
        const numericalFields = featureFields.filter(field => field.inferred_role === 'numerical');
        const categoricalFields = featureFields.filter(field => field.inferred_role !== 'numerical');

        const targetGroup = document.createElement('div');
        targetGroup.className = 'pretrained-format-cell pretrained-format-role target';
        const targetHeading = document.createElement('h4');
        targetHeading.textContent = 'Target';
        const lockedLabel = document.createElement('p');
        lockedLabel.className = 'fixed-target-field';
        const lockedName = document.createElement('span');
        lockedName.textContent = selectedUploadTarget;
        lockedLabel.append('Target: ', lockedName);
        targetGroup.append(targetHeading, lockedLabel);

        card.append(
            title,
            makeUploadFeatureGroup('Numerical', numericalFields, 'numerical'),
            makeUploadFeatureGroup('Categorical', categoricalFields, 'categorical'),
            targetGroup
        );
        fieldRoleBody.appendChild(card);
        fieldRolePanel.hidden = false;
        updateFieldRoleCounts();
        if (typeof lucide !== 'undefined') lucide.createIcons();
    }

    async function inspectSelectedDataset(file) {
        if (!['admin', 'user'].includes(APP_SCOPE) || !fieldRolePanel) return;
        const requestId = ++inspectionRequestId;
        inspectionInProgress = true;
        selectedColumnRoles = {};
        selectedUploadTarget = '';
        selectedUploadFeatures = new Set();
        uploadedDatasetFields = [];
        fieldRolePanel.hidden = true;
        fieldRoleBody?.replaceChildren();
        if (uploadSampleCount) uploadSampleCount.disabled = true;
        setText('val-rows', '0');
        setText('val-cols', '0');
        setText('val-num', '0');
        setText('val-cat', '0');
        setUploadFeedback(`Checking ${file.name}…`);
        setRunButtonsDisabled(false);
        const formData = new FormData();
        formData.append('file', file);
        try {
            const response = await fetch(`${DATA_API_BASE}/inspect-dataset`, {
                method: 'POST',
                body: formData
            });
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || 'Dataset fields could not be inspected');
            if (requestId !== inspectionRequestId) return;
            if (!Array.isArray(data.fields) || data.fields.length < 2) {
                throw new Error('The CSV needs at least two usable columns: one target and one feature.');
            }
            renderFieldRoles(data.fields || [], file.name, data.rows ?? 0);
            setText('val-rows', data.rows ?? 0);
            setText('val-cols', data.columns ?? 0);
            const batchSize = Math.max(1, Number(data.rows || 0) * 5);
            if (uploadSampleCount) {
                uploadSampleCount.removeAttribute('max');
                uploadSampleCount.value = '';
                uploadSampleCount.disabled = false;
            }
            if (uploadSampleLimit) {
                uploadSampleLimit.textContent = `Enter the total rows you want. Each batch generates up to ${batchSize.toLocaleString()} rows (source rows × 5).`;
            }
            setUploadFeedback(`${file.name} is ready. Review the target and features below.`, 'success');
        } catch (error) {
            if (requestId !== inspectionRequestId) return;
            console.error('Dataset field inspection failed:', error);
            setUploadFeedback(error.message || 'Dataset fields could not be inspected.', 'error');
        } finally {
            if (requestId === inspectionRequestId) {
                inspectionInProgress = false;
                setRunButtonsDisabled(false);
            }
        }
    }

    if (uploadTargetSelect) {
        uploadTargetSelect.addEventListener('change', () => {
            const nextTarget = uploadTargetSelect.value;
            if (!uploadedDatasetFields.some(field => field.name === nextTarget)) return;
            if (selectedUploadTarget) selectedUploadFeatures.add(selectedUploadTarget);
            selectedUploadFeatures.delete(nextTarget);
            selectedUploadTarget = nextTarget;
            renderFieldRoles(uploadedDatasetFields, fileInput?.files?.[0]?.name || '', Number(document.getElementById('val-rows')?.textContent || 0), true);
        });
    }

    if (fileInput && ['admin', 'user'].includes(APP_SCOPE)) {
        fileInput.addEventListener('change', event => {
            const file = event.target.files?.[0];
            if (file) inspectSelectedDataset(file);
            else {
                ++inspectionRequestId;
                inspectionInProgress = false;
                selectedUploadTarget = '';
                selectedUploadFeatures = new Set();
                fieldRolePanel.hidden = true;
                if (uploadSampleCount) {
                    uploadSampleCount.value = '';
                    uploadSampleCount.disabled = true;
                }
                setUploadFeedback('Choose a CSV file to begin.');
                setRunButtonsDisabled(false);
            }
        });
    }

    async function loadPretrainedOptions() {
        if (APP_SCOPE !== 'admin' || !pretrainedDatasetSelect) return;
        try {
            const response = await fetch(`${DATA_API_BASE}/pretrained/options`);
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || 'Pretrained datasets could not be loaded');
            setPretrainedOptions(visiblePretrainedOptions(data.options));
        } catch (error) {
            console.error('Pretrained datasets could not be loaded:', error);
            const item = document.createElement('option');
            item.textContent = 'Pretrained dataset unavailable';
            item.disabled = true;
            pretrainedDatasetSelect.replaceChildren(item);
            if (pretrainedBtn) pretrainedBtn.disabled = true;
        }
    }

    async function loadPretrainedOptionDetail(templateId) {
        if (!templateId) {
            renderPretrainedOption(null);
            return;
        }
        if (pretrainedBtn) pretrainedBtn.disabled = true;
        if (pretrainedCountStatus) {
            pretrainedCountStatus.textContent = 'Loading the selected template features...';
            pretrainedCountStatus.className = 'pretrained-count-status';
        }
        try {
            const response = await fetch(
                `${DATA_API_BASE}/pretrained/options/${encodeURIComponent(templateId)}`
            );
            const detail = await response.json();
            if (!response.ok) throw new Error(detail.error || 'Template features could not be loaded.');
            const [enrichedDetail] = await enrichTemplateOptions([detail]);
            const optionIndex = pretrainedOptions.findIndex(option => option.id === templateId);
            if (optionIndex >= 0) pretrainedOptions[optionIndex] = enrichedDetail;
            if (pretrainedDatasetSelect?.value === templateId) {
                renderPretrainedOption(enrichedDetail);
                setRunButtonsDisabled(false);
            }
        } catch (error) {
            console.error('Template features could not be loaded:', error);
            renderPretrainedOption(null);
            if (pretrainedCountStatus) {
                pretrainedCountStatus.textContent = error.message || 'Template features could not be loaded.';
                pretrainedCountStatus.className = 'pretrained-count-status error';
            }
        }
    }

    function pretrainedSelectionLimit(role) {
        const input = document.getElementById(`admin-schema-${role}`);
        const requested = Number(input?.value || 0);
        return Number.isInteger(requested) && requested > 0 ? requested : Infinity;
    }

    function pretrainedFieldKey(name) {
        const key = String(name || '').toLowerCase().replace(/[^a-z0-9]+/g, '');
        const aliases = {
            transactionno: 'transaction',
            transactionnumber: 'transaction',
            transactionid: 'transaction',
            periodday: 'daypart',
            temparature: 'temperature',
            tempreature: 'temperature',
            phosphorous: 'phosphorus',
            humdity: 'humidity'
        };
        const canonical = aliases[key] || key;
        if (canonical.endsWith('ies') && canonical.length > 4) {
            return `${canonical.slice(0, -3)}y`;
        }
        if (canonical.endsWith('s') && !/(ss|us|is)$/.test(canonical) && canonical.length > 3) {
            return canonical.slice(0, -1);
        }
        return canonical;
    }

    function refreshSelectedPretrainedCard() {
        const selectedCard = adminPretrainedResults?.querySelector('.pretrained-format-card.selected');
        if (!selectedCard) return;
        selectedPretrainedFeatures = new Set(
            [...selectedCard.querySelectorAll('input[data-field-role]:checked')]
                .map(input => input.dataset.fieldName)
        );
        if (pretrainedSelectedSummary) {
            pretrainedSelectedSummary.textContent = selectedPretrainedFeatures.size
                ? `${selectedPretrainedFeatures.size} X feature${selectedPretrainedFeatures.size === 1 ? '' : 's'} selected for output and TSTR.`
                : 'Select at least one X feature to generate data.';
        }
        setRunButtonsDisabled(false);
    }

    function makePretrainedFormatRole(title, fields, role, locked = false) {
        const group = document.createElement('div');
        group.className = `pretrained-format-cell pretrained-format-role ${role}`;
        const heading = document.createElement('h4');
        heading.textContent = title;
        group.appendChild(heading);
        const selectionLimit = locked ? 0 : pretrainedSelectionLimit(role);
        (fields || []).forEach((field, index) => {
            if (locked) {
                const fixed = document.createElement('p');
                fixed.className = 'fixed-target-field';
                fixed.textContent = `Target: ${field}`;
                group.appendChild(fixed);
            } else {
                const label = document.createElement('label');
                const input = document.createElement('input');
                input.type = 'checkbox';
                input.checked = index < selectionLimit && !uncheckedPretrainedFieldKeys.has(pretrainedFieldKey(field));
                input.dataset.fieldName = field;
                input.dataset.fieldRole = role;
                input.addEventListener('change', () => {
                    const checked = group.querySelectorAll('input[data-field-role]:checked');
                    if (checked.length > selectionLimit) {
                        input.checked = false;
                        return;
                    }
                    const key = pretrainedFieldKey(field);
                    if (input.checked) uncheckedPretrainedFieldKeys.delete(key);
                    else uncheckedPretrainedFieldKeys.add(key);
                    adminPretrainedResults?.querySelectorAll('input[data-field-role]').forEach(peer => {
                        if (peer === input || pretrainedFieldKey(peer.dataset.fieldName) !== key) return;
                        if (!input.checked) {
                            peer.checked = false;
                        } else {
                            const peerGroup = peer.closest('.pretrained-format-role');
                            const peerLimit = pretrainedSelectionLimit(peer.dataset.fieldRole);
                            if (peerGroup?.querySelectorAll('input[data-field-role]:checked').length < peerLimit) {
                                peer.checked = true;
                            }
                        }
                    });
                    refreshSelectedPretrainedCard();
                });
                const name = document.createElement('span');
                name.textContent = field;
                label.append(input, name);
                group.appendChild(label);
            }
        });
        if (!(fields || []).length) {
            const empty = document.createElement('small');
            empty.textContent = 'None';
            group.appendChild(empty);
        }
        return group;
    }

    function selectPretrainedFormatCard(option, card) {
        const selectedInputs = card.querySelectorAll(
            'input[data-field-role]:checked:not(:disabled)'
        );
        const selectedFeatures = [...selectedInputs].map(input => input.dataset.fieldName);
        if (!selectedFeatures.length) {
            alert('Keep at least one numerical or categorical X feature.');
            return;
        }
        selectedPretrainedRoles = {};
        (option.numerical_fields || []).forEach(field => {
            selectedPretrainedRoles[field] = 'numerical';
        });
        (option.categorical_fields || []).forEach(field => {
            selectedPretrainedRoles[field] = 'categorical';
        });
        (option.target_fields || [option.target_column]).filter(Boolean).forEach(field => {
            selectedPretrainedRoles[field] = 'target';
        });
        selectedPretrainedFeatures = new Set(selectedFeatures);
        const sourceRows = Number(option.stats?.rows || 0);
        const batchSize = Math.max(1, sourceRows * 5);
        if (pretrainedSampleCount) {
            pretrainedSampleCount.removeAttribute('max');
            pretrainedSampleCount.value = '100';
            pretrainedSampleCount.disabled = false;
        }
        if (pretrainedSampleLimit) {
            pretrainedSampleLimit.textContent = `Enter the total rows you want. Each batch generates up to ${batchSize.toLocaleString()} rows (training rows × 5).`;
        }
        if (pretrainedDatasetSelect) pretrainedDatasetSelect.value = option.id;
        adminPretrainedResults?.querySelectorAll('.pretrained-format-card').forEach(result => {
            const isSelected = result === card;
            result.classList.toggle('selected', isSelected);
            const button = result.querySelector('.pretrained-use-button');
            if (button) button.textContent = isSelected ? 'SELECTED' : 'USE';
        });
        if (pretrainedSelectedSummary) {
            pretrainedSelectedSummary.textContent = `${option.name}: ${selectedFeatures.length} X feature${selectedFeatures.length === 1 ? '' : 's'} selected for output and TSTR; Target: ${(option.target_fields || [option.target_column]).filter(Boolean).join(', ')} is always included.`;
        }
        if (pretrainedSelectedContext) {
            const context = makeDatasetContext(option);
            pretrainedSelectedContext.replaceChildren(...(context ? [...context.childNodes] : []));
            pretrainedSelectedContext.hidden = !context;
        }
        setRunButtonsDisabled(false);
        pretrainedBtn?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    function makePretrainedFormatCard(option) {
        const card = document.createElement('article');
        card.className = 'pretrained-format-card pretrained-template-card';
        card.dataset.templateId = option.id;

        const title = document.createElement('div');
        title.className = 'pretrained-format-cell pretrained-format-title';
        const heading = document.createElement('div');
        heading.className = 'pretrained-template-heading';
        const name = document.createElement('strong');
        name.textContent = option.name;
        heading.appendChild(name);
        if (option.rural_urban_classification) {
            const area = document.createElement('span');
            area.className = 'dataset-area-badge';
            area.textContent = option.rural_urban_classification;
            heading.appendChild(area);
        }
        const facts = document.createElement('small');
        facts.textContent = formatDomainLabel(option.category);
        title.append(heading, facts);
        const context = makeDatasetContext(option, false);
        if (context) title.appendChild(context);

        const useCell = document.createElement('div');
        useCell.className = 'pretrained-format-use';
        const useButton = document.createElement('button');
        useButton.type = 'button';
        useButton.className = 'pretrained-use-button';
        useButton.textContent = 'USE';
        useButton.addEventListener('click', () => selectPretrainedFormatCard(option, card));
        useCell.appendChild(useButton);

        card.append(
            title,
            makePretrainedFormatRole('Numerical', option.numerical_fields, 'numerical'),
            makePretrainedFormatRole('Categorical', option.categorical_fields, 'categorical'),
            makePretrainedFormatRole(
                'Target',
                option.target_fields || [option.target_column].filter(Boolean),
                'target',
                true
            ),
            useCell
        );
        return card;
    }

    function setPretrainedOptions(options) {
        pretrainedOptions = options;
        if (!pretrainedDatasetSelect) return;
        pretrainedDatasetSelect.replaceChildren();
        options.forEach(option => {
            const item = document.createElement('option');
            item.value = option.id;
            item.textContent = `${option.name} · ${option.category}`;
            pretrainedDatasetSelect.appendChild(item);
        });
        if (!options.length) {
            const item = document.createElement('option');
            item.textContent = 'No matching templates';
            item.disabled = true;
            pretrainedDatasetSelect.appendChild(item);
        }
        if (pretrainedBtn) pretrainedBtn.disabled = true;
        if (pretrainedSampleCount) {
            pretrainedSampleCount.value = '';
            pretrainedSampleCount.disabled = true;
        }
        if (pretrainedSampleLimit) {
            pretrainedSampleLimit.textContent = 'Select a dataset to see its 5× per-batch size, then enter the total rows you want.';
        }
        renderPretrainedOption(null);
        if (adminPretrainedResults) {
            adminPretrainedResults.replaceChildren(...options.map(makePretrainedFormatCard));
            adminPretrainedResults.hidden = options.length === 0;
        }
        if (pretrainedSelectedSummary) {
            pretrainedSelectedSummary.textContent = options.length
                ? 'Choose up to the requested number of numerical and categorical fields for TSTR, then select USE for one dataset.'
                : 'No dataset matches the selected minimum requirements.';
        }
        if (pretrainedSelectedContext) {
            pretrainedSelectedContext.replaceChildren();
            pretrainedSelectedContext.hidden = true;
        }
    }

    const runAdminSchemaSearch = setupSchemaSearch({
        buttonId: 'btn-filter-pretrained',
        inputPrefix: 'admin-schema',
        onMatches: setPretrainedOptions,
        automatic: true
    });

    generationModeInputs.forEach(input => {
        input.addEventListener('change', () => {
            if (!input.checked) return;
            const generateWithoutData = input.value === 'no-data';
            if (uploadTrainingPanel) uploadTrainingPanel.hidden = generateWithoutData;
            if (pretrainedSourcePanel) pretrainedSourcePanel.hidden = !generateWithoutData;
            if (generateWithoutData) {
                runAdminSchemaSearch?.();
            }
        });
    });

    if (pretrainedDatasetSelect) {
        pretrainedDatasetSelect.addEventListener('change', () => {
            const selected = pretrainedOptions.find(
                option => option.id === pretrainedDatasetSelect.value
            );
            if (selected?.detail_loaded) renderPretrainedOption(selected);
            else loadPretrainedOptionDetail(pretrainedDatasetSelect.value);
        });
    }

    if (pretrainedBtn) {
        pretrainedBtn.addEventListener('click', () => {
            const targetName = Object.keys(selectedPretrainedRoles).find(
                name => selectedPretrainedRoles[name] === 'target'
            );
            if (!targetName) return alert('Choose exactly one Y target.');
            if (!selectedPretrainedFeatures.size) return alert('Select at least one X feature.');
            const sampleCount = Number(pretrainedSampleCount?.value || 0);
            if (!Number.isSafeInteger(sampleCount) || sampleCount < 1) {
                return alert('Enter a positive whole number of synthetic rows.');
            }
            return beginQueuedRun(`${DATA_API_BASE}/pretrained/generate-evaluate`, {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    template_id: pretrainedDatasetSelect?.value,
                    column_roles: selectedPretrainedRoles,
                    selected_features: [...selectedPretrainedFeatures],
                    sample_count: sampleCount
                })
            });
        });
    }

    if (generateBtn) {
        generateBtn.addEventListener('click', async () => {
            const file = fileInput.files[0];
            if (!file) return alert("Please upload a file first.");
            if (!selectedUploadTarget) return alert('Choose one target variable Y.');
            const featureCount = selectedUploadFeatures.size;
            if (!featureCount) return alert('Keep at least one numerical or categorical X feature.');
            const sampleCount = Number(uploadSampleCount?.value || 0);
            if (!Number.isSafeInteger(sampleCount) || sampleCount < 1) {
                return alert('Enter a positive whole number of synthetic rows.');
            }
            const formData = new FormData();
            formData.append("file", file);
            formData.append("column_roles", JSON.stringify(selectedColumnRoles));
            formData.append("target_column", selectedUploadTarget);
            formData.append("selected_features", JSON.stringify([...selectedUploadFeatures]));
            formData.append(
                "cleaning_mode",
                document.querySelector('input[name="upload-cleaning-mode"]:checked')?.value || "cleaned"
            );
            formData.append("sample_count", String(sampleCount));
            beginQueuedRun(`${DATA_API_BASE}/upload_and_run`, { method: "POST", body: formData });
        });
    }

    if (downloadBtn) {
        downloadBtn.addEventListener('click', async event => {
            event.preventDefault();
            if (downloadBtn.disabled) return;
            if (APP_SCOPE === 'user' && !activeJobId) {
                alert("Generate a dataset before downloading.");
                return;
            }
            try {
                downloadBtn.setAttribute('aria-busy', 'true');
                setDownloadState('downloading');
                const response = await fetch(downloadApiUrl());
                if (!response.ok) {
                    const contentType = response.headers.get('content-type') || '';
                    const errorPayload = contentType.includes('application/json')
                        ? await response.json()
                        : { error: await response.text() };
                    throw new Error(errorPayload.error || 'The generated dataset is unavailable.');
                }
                const blob = await response.blob();
                const objectUrl = URL.createObjectURL(blob);
                const link = document.createElement('a');
                link.href = objectUrl;
                link.download = 'synthetic_dataset.csv';
                document.body.appendChild(link);
                link.click();
                link.remove();
                window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
            } catch (error) {
                alert(error.message || 'The generated dataset could not be downloaded.');
            } finally {
                downloadBtn.removeAttribute('aria-busy');
                setDownloadState(APP_SCOPE === 'user' && !activeJobId ? 'empty' : 'ready');
            }
        });
    }

    let pollingInterval;
    let trainingStartTime = null;

    function startProgressPolling() {
        clearInterval(pollingInterval);
        trainingStartTime = Date.now();
        
        const runStatus = document.getElementById('lbl-run-status');
        const execTimeValue = document.getElementById('val-exec-time');
        const latencyValue = document.getElementById('val-latency');

        pollingInterval = setInterval(async () => {
            const pollStart = Date.now();
            try {
                const statusUrl = statusApiUrl();
                if (!statusUrl) return;
                const res = await fetch(statusUrl);
                const data = await res.json();
                if (!res.ok) {
                    if (APP_SCOPE === 'user' && res.status === 404) {
                        activeJobId = null;
                        localStorage.removeItem('hybrid-active-job-id');
                        clearInterval(pollingInterval);
                        resetRunDisplay();
                        runInProgress = false;
                        setRunButtonsDisabled(false);
                    }
                    throw new Error(data.error || 'Status is unavailable.');
                }
                renderRunState(data);
                
                const networkLatency = Date.now() - pollStart;
                if (latencyValue) latencyValue.textContent = `${networkLatency}ms`;
                
                const secondsElapsed = Math.floor((Date.now() - trainingStartTime) / 1000);
                if (execTimeValue) execTimeValue.textContent = `${secondsElapsed}.00s`;

                const jobStatus = data.job?.status;
                if (jobStatus === 'failed' || (data.status && data.status.toLowerCase().includes("error"))) {
                    clearInterval(pollingInterval);
                    runInProgress = false;
                    if (statusBadge) {
                        statusBadge.textContent = "FAILED";
                        statusBadge.style.color = "#dc2626";
                        statusBadge.style.background = "#fee2e2";
                    }
                    if (runStatus) runStatus.textContent = data.job?.error || data.error || data.status || 'Generation failed. Check the status for details.';
                    setRunButtonsDisabled(false);
                    return;
                }

                const generationComplete = jobStatus === 'completed'
                    || (APP_SCOPE === 'admin'
                        && ['generation', 'pretrained_evaluation'].includes(data.operation)
                        && data.results_ready === true);
                if (generationComplete) {
                    clearInterval(pollingInterval);
                    runInProgress = false;
                    if (statusBadge) {
                        statusBadge.textContent = "ONLINE";
                        statusBadge.style.color = "#15803d";
                        statusBadge.style.background = "#dcfce7";
                    }
                    if (runStatus) {
                        runStatus.innerHTML = `<i data-lucide="check-circle" class="icon-small cyan-text"></i> Results ready`;
                        if (typeof lucide !== 'undefined') lucide.createIcons();
                    }
                    
                    setRunButtonsDisabled(false);
                    if (APP_SCOPE === 'user') setDownloadState('running');
                    
                    fetchResults();
                    if (HAS_BASELINE_UI) fetchDashboardData();
                }
            } catch (e) { 
                console.warn("Polling communication drop...", e); 
            }
        }, 2000);
    }

// ==========================================
    // 4. OBJECTIVE 3: BASELINE COMPARISON PLOTLY GRAPHS
    // ==========================================

    let baselineData = {};
    const objCategories = ["Statistical fidelity", "Diversity", "Usability", "Computational performance"];
    let currentCatIdx = 0;

    // Scientific thesis color mapping matching your CSS variables
    const baselineColors = {
        "Standard VAE": "#64748b",
        "Standard GAN": "#0f766e",
        "Standard CTGAN": "#d97706",
        "Hybrid VAE-CTGAN": "#7c3aed"
    };
    const baselineDisplayLabels = {
        "Standard VAE": "Standard VAE",
        "Standard GAN": "Standard GAN",
        "Standard CTGAN": "Standard CTGAN",
        "Hybrid VAE-CTGAN": "Enhanced Hybrid VAE-CTGAN"
    };
    const baselineShortLabels = {
        "Standard VAE": "VAE",
        "Standard GAN": "GAN",
        "Standard CTGAN": "CTGAN",
        "Hybrid VAE-CTGAN": "Hybrid"
    };
    const baselineCategoryDescriptions = {
        "Statistical fidelity": "Statistical fidelity compares how closely each model preserves real averages, spread, category distributions, categorical associations, and numerical correlations.",
        "Diversity": "Diversity uses Nearest Neighbor Distance to show whether each model generates varied rows instead of records that are too close to the real data.",
        "Usability": "Prediction scores on the same real test data. Higher scores are better.",
        "Computational performance": "Computational performance measures the same fit-generate-write workload for every model. Memory combines peak CPU RAM and GPU VRAM increases."
    };
    const baselineCategoryMetrics = {
        "Statistical fidelity": ["Mean", "Population Variance", "Correlation", "Category Distribution", "Categorical Association"],
        "Diversity": ["Nearest Neighbor Distance"],
        "Usability": ["Accuracy", "Precision", "Recall", "F1-score"],
        "Computational performance": ["Execution Time (ms)", "Latency (ms)", "Memory Usage (MB)"]
    };

    // Make functions globally available if needed by the HTML UI (like toggles/carousel)
    window.changeCategory = function(direction) {
        currentCatIdx += direction;
        if (currentCatIdx < 0) currentCatIdx = objCategories.length - 1;
        if (currentCatIdx >= objCategories.length) currentCatIdx = 0;
        
        setText('categoryDisplay', objCategories[currentCatIdx]);
        setText('baselineCategoryDescription', baselineCategoryDescriptions[objCategories[currentCatIdx]]);
        updateBaselineView();
    };

    window.updateBaselineView = function() {
        const currentCatName = objCategories[currentCatIdx];
        const realReference = baselineData?.['Real-data reference'];
        const referenceNote = currentCatName === 'Usability' && realReference?.Available
            ? ` Real-data reference on the same test rows: accuracy ${(100 * realReference.Accuracy).toFixed(2)}%, F1 ${(100 * realReference['F1-score']).toFixed(2)}%.`
            : '';
        setText('baselineCategoryDescription', baselineCategoryDescriptions[currentCatName] + referenceNote);

        if (!baselineData || Object.keys(baselineData).length === 0) {
            renderEmptyBaselineGraphs();
            return;
        }

        const currentData = baselineData[currentCatName];
        if (!currentData || !Array.isArray(currentData.data)) {
            renderEmptyBaselineGraphs();
            return;
        }
        
        const activeModels = {
            "Standard VAE": document.getElementById('toggle-VAE')?.checked ?? true,
            "Standard GAN": document.getElementById('toggle-GAN')?.checked ?? true,
            "Standard CTGAN": document.getElementById('toggle-CTGAN')?.checked ?? true,
            "Hybrid VAE-CTGAN": document.getElementById('toggle-Hybrid')?.checked ?? true,
        };

        const filteredData = currentData.data.filter(row => activeModels[row.model]);

        renderBaselineMetricCharts(currentCatName, currentData, filteredData);
        renderBaselineResultsTable(currentCatName, currentData, filteredData);
    };

    function baselineMetricSlug(metric) {
        return String(metric || 'metric').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/(^-|-$)/g, '');
    }

    function describeBaselineMetric(categoryName, metric) {
        const descriptions = {
            "Mean": "Compares the average feature values produced by each model.",
            "Population Variance": "Compares how well each model preserves numerical spread using population variance.",
            "Correlation": "Compares how well each model preserves relationships between numerical columns.",
            "Category Distribution": "Compares category proportions between real and synthetic categorical columns.",
            "Categorical Association": "Optionally compares relationships between pairs of categorical columns.",
            "Nearest Neighbor Distance": "Compares diversity by measuring how close generated rows are to real rows.",
            "Accuracy": "Compares only the overall prediction correctness of each model's synthetic data.",
            "Precision": "Compares only how many positive predictions are correct.",
            "Recall": "Compares only how many actual positive cases are captured.",
            "F1-Score": "Compares only the balance between precision and recall.",
            "F1-score": "Compares only the balance between precision and recall.",
            "Execution Time (ms)": "Compares only the total execution time used by each model.",
            "Latency (ms)": "Compares only response time per generated sample.",
            "Memory Usage (MB)": "Compares only memory consumed during model execution."
        };
        return descriptions[metric] || `${metric} comparison for ${categoryName}.`;
    }

    function baselineGraphInterpretation(metric, rows) {
        if (!Array.isArray(rows) || !rows.length) return "No graph values are available yet.";

        const enhanced = rows.find(row => row.model === "Hybrid VAE-CTGAN");
        const baselines = rows.filter(row => row.model !== "Hybrid VAE-CTGAN" && Number.isFinite(row.value));
        if (!enhanced || !Number.isFinite(enhanced.value)) return "The enhanced model is not shown in this graph yet.";
        if (!baselines.length) return `Enhanced result: ${formatBaselineTableValue(metric, enhanced.value)}.`;

        const baselineAverage = baselines.reduce((sum, row) => sum + row.value, 0) / baselines.length;
        const gap = enhanced.value - baselineAverage;
        const absGap = Math.abs(gap);
        const formattedEnhanced = formatBaselineTableValue(metric, enhanced.value);
        const formattedAverage = formatBaselineTableValue(metric, baselineAverage);
        const formattedGap = formatBaselineTableValue(metric, absGap);
        const isPerformanceMetric = ["Execution Time (ms)", "Latency (ms)", "Memory Usage (MB)"].includes(metric);
        const metricContext = {
            "Mean": "statistical average",
            "Population Variance": "numerical population spread",
            "Correlation": "numerical-column relationship",
            "Category Distribution": "categorical distribution",
            "Categorical Association": "categorical relationship",
            "Accuracy": "overall prediction correctness",
            "Precision": "correct positive predictions",
            "Recall": "captured positive cases",
            "F1-Score": "balance of precision and recall"
        };

        if (Math.abs(gap) < 0.0001) {
            return `Enhanced result is ${formattedEnhanced}, almost the same as the baseline average of ${formattedAverage}. This means the hybrid model performs similarly for this graph.`;
        }

        if (isPerformanceMetric) {
            return gap < 0
                ? `Enhanced result is ${formattedEnhanced}, below the baseline average of ${formattedAverage}. This means the hybrid model is more efficient for this graph.`
                : `Enhanced result is ${formattedEnhanced}, above the baseline average of ${formattedAverage}. This means the hybrid model needs more computing cost for this graph.`;
        }

        if (metric === "Nearest Neighbor Distance") {
            return gap > 0
                ? `Enhanced NND is ${formattedEnhanced}, higher than the baseline average of ${formattedAverage}. This means the synthetic rows are more spread out and less copied.`
                : `Enhanced NND is ${formattedEnhanced}, lower than the baseline average of ${formattedAverage}. This means the synthetic rows stay closer to the original data.`;
        }

        return gap > 0
            ? `Enhanced result is ${formattedEnhanced}, higher than the baseline average of ${formattedAverage}. This means the hybrid model gives better ${metricContext[metric] || metric.toLowerCase()} by ${formattedGap}.`
            : `Enhanced result is ${formattedEnhanced}, lower than the baseline average of ${formattedAverage}. This means the hybrid model is weaker in ${metricContext[metric] || metric.toLowerCase()} by ${formattedGap}.`;
    }

    function renderBaselineMetricCharts(categoryName, currentData, filteredData) {
        const container = document.getElementById('baseline-metric-panels');
        if (!container) return;
        const metrics = getBaselineTableMetrics(categoryName, currentData);
        const percentage = ['Statistical fidelity', 'Usability'].includes(categoryName);
        container.innerHTML = metrics.map(metric => {
            const rows = filteredData.map(row => {
                const value = row[metric] === null || row[metric] === undefined ? null : Number(row[metric]);
                return { ...row, value: Number.isFinite(value) ? value : null };
            });
            const measured = rows.filter(row => row.value !== null);
            const max = percentage ? 1 : Math.max(...measured.map(row => row.value), 0) || 1;
            const unit = percentage ? '0–100%' : metric.includes('(ms)') ? 'ms' : metric.includes('(MB)') ? 'MB' : 'Distance';
            const title = metric.replace(/ \((ms|MB)\)$/, '');
            const bars = rows.map(row => {
                const label = row.model === 'Hybrid VAE-CTGAN' ? 'Hybrid' : baselineShortLabels[row.model] || row.model;
                const value = row.value === null ? 'N/A' : formatBaselineTableValue(metric, row.value);
                const width = row.value === null ? 0 : Math.max(0, Math.min(100, row.value / max * 100));
                const color = baselineColors[row.model] || '#64748b';
                return `<div class="baseline-bar-row${row.model === 'Hybrid VAE-CTGAN' ? ' is-hybrid' : ''}" role="img" aria-label="${escapeHtml(label + ': ' + value + (percentage ? '' : ' ' + unit))}">
                    <span class="baseline-bar-label">${escapeHtml(label)}</span>
                    <div class="baseline-bar-track" aria-hidden="true"><span class="baseline-bar-fill" style="width:${width}%;background:${color}"></span></div>
                    <span class="baseline-bar-value">${escapeHtml(value)}</span>
                </div>`;
            }).join('');
            const reasons = rows.filter(row => row.Reason).map(row => `${baselineShortLabels[row.model] || row.model}: ${row.Reason}`).join(' ');
            const explanation = measured.length ? baselineGraphInterpretation(metric, measured) : 'No measured results are available.';
            const scale = percentage ? ['0%', '50%', '100%'] : ['0', formatBaselineTableValue(metric, max / 2), formatBaselineTableValue(metric, max)];
            return `<section class="baseline-metric-card">
                <div class="baseline-metric-header"><h3 class="baseline-metric-name">${escapeHtml(title)}</h3><span class="baseline-metric-unit">${unit}</span></div>
                <div class="baseline-bar-chart">${bars || '<p class="baseline-empty-state">No models selected or results available.</p>'}</div>
                ${rows.length ? `<div class="baseline-bar-axis" aria-hidden="true"><span>${escapeHtml(scale[0])}</span><span>${escapeHtml(scale[1])}</span><span>${escapeHtml(scale[2])}</span></div>` : ''}
                <details class="baseline-chart-details"><summary>Details</summary><p>${escapeHtml(describeBaselineMetric(categoryName, metric))}</p><p>${escapeHtml(explanation + ' ' + reasons)}</p></details>
            </section>`;
        }).join('');
    }

    function getBaselineTableMetrics(categoryName, currentData) {
        const metrics = Array.isArray(currentData?.metrics) ? currentData.metrics : [];
        const expectedMetrics = baselineCategoryMetrics[categoryName] || [];
        if (!metrics.length) return expectedMetrics;

        const orderedMetrics = expectedMetrics.filter(metric => metrics.includes(metric));
        return orderedMetrics.concat(metrics.filter(metric => !orderedMetrics.includes(metric)));
    }

    function formatBaselineTableValue(metric, value) {
        if (value === null || value === undefined) return "Unavailable";
        const numeric = Number(value);
        if (!Number.isFinite(numeric)) return "-";

        if (metric === "Execution Time (ms)") return Math.round(numeric).toLocaleString();
        if (metric === "Latency (ms)") return numeric.toFixed(3);
        if (metric === "Memory Usage (MB)") return numeric.toFixed(2);
        if (metric === "Nearest Neighbor Distance") return numeric.toFixed(4);
        if (["Accuracy", "Precision", "Recall", "F1-score", "Mean", "Population Variance", "Correlation", "Category Distribution", "Categorical Association"].includes(metric)) {
            const percent = numeric * 100;
            const decimals = metric === "Correlation" ? 3 : 2;
            return numeric < 1 && percent.toFixed(decimals) === (100).toFixed(decimals)
                ? "<100%" : `${percent.toFixed(decimals)}%`;
        }
        return numeric.toFixed(3);
    }

    function renderBaselineResultsTable(categoryName, currentData, filteredData) {
        const table = document.getElementById('baseline-results-table');
        if (!table) return;

        const thead = table.querySelector('thead tr');
        const tbody = table.querySelector('tbody');
        if (!thead || !tbody) return;

        const metrics = getBaselineTableMetrics(categoryName, currentData);
        thead.innerHTML = '';
        tbody.innerHTML = '';

        ["Model", ...metrics].forEach(label => {
            const th = document.createElement('th');
            th.textContent = label;
            thead.appendChild(th);
        });

        if (!filteredData.length || !metrics.length) {
            const row = document.createElement('tr');
            const cell = document.createElement('td');
            cell.colSpan = Math.max(1, metrics.length + 1);
            cell.textContent = 'No comparison results loaded';
            row.appendChild(cell);
            tbody.appendChild(row);
            return;
        }

        filteredData.forEach(modelRow => {
            const tr = document.createElement('tr');
            if (modelRow.model === "Hybrid VAE-CTGAN") {
                tr.classList.add('baseline-enhanced-row');
            }
            const modelCell = document.createElement('td');
            modelCell.className = 'baseline-model-cell';
            const enhancedBadge = modelRow.model === "Hybrid VAE-CTGAN"
                ? `<span class="baseline-table-badge">Enhanced</span>`
                : '';
            modelCell.innerHTML = `<span class="baseline-table-chip" style="background:${baselineColors[modelRow.model] || '#64748b'};"></span><span>${baselineDisplayLabels[modelRow.model] || modelRow.model}</span>${enhancedBadge}`;
            tr.appendChild(modelCell);

            metrics.forEach(metric => {
                const td = document.createElement('td');
                td.textContent = formatBaselineTableValue(metric, modelRow[metric]);
                if (modelRow.Reason) td.title = modelRow.Reason;
                tr.appendChild(td);
            });

            tbody.appendChild(tr);
        });
    }

    let backgroundComparisonTimer = null;
    async function fetchDashboardData(options = {}) {
        clearTimeout(backgroundComparisonTimer);
        try {
            const { renderPerformance = false } = options;
            // Ensure API_URL is defined; fallback to empty string (relative path) if not
            const apiUrl = typeof API_URL !== 'undefined' ? API_URL : '';
            const response = await fetch(dataApiUrl('dashboard-data'));
            if (response.status === 202) {
                const pending = await response.json();
                setText('systemStatusObj3', pending.message || 'Baseline comparison is running...');
                backgroundComparisonTimer = setTimeout(() => fetchDashboardData(options), 10000);
                return;
            }
            if (!response.ok) {
                const failure = await response.json();
                throw new Error(failure.error || 'Unable to load baseline results.');
            }
            baselineData = await response.json();
            setText('systemStatusObj3', 'Comparison complete. Saved results loaded.');
            if (renderPerformance) {
                renderSystemPerformance(runtimeMetricsFromDashboard(baselineData), { includeBaselines: true });
            }
            window.updateBaselineView();
            return true;
        } catch (error) {
            baselineData = {};
            renderEmptyBaselineGraphs();
            setText('systemStatusObj3', error.message || 'Unable to load baseline results.');
            return false;
        }
    }

    function renderEmptyBaselineGraphs() {
        renderBaselineMetricCharts(objCategories[currentCatIdx], { metrics: [] }, []);
        renderBaselineResultsTable(objCategories[currentCatIdx], { metrics: [] }, []);
    }

    // ==========================================
    // 5. Baseline comparison controls
    // ==========================================
    const baselineBtn = document.getElementById('baselineBtn');
    let obj3Interval;

    // Properly attach the event listener instead of using inline HTML onclick
    if (baselineBtn) {
        baselineBtn.addEventListener('click', triggerBaselineTraining);
    }

    async function triggerBaselineTraining() {
        const statusText = document.getElementById('systemStatusObj3');

        baselineData = {};
        renderEmptyBaselineGraphs();
        renderBaseRuntimeList({});
        
        baselineBtn.innerHTML = `<i data-lucide="loader" class="icon-inline"></i> PROCESSING`;
        baselineBtn.disabled = true;
        baselineBtn.style.opacity = "0.5";
        
        try {
            const apiUrl = typeof API_URL !== 'undefined' ? API_URL : '';
            const response = await fetch(`${apiUrl}/api/run_baselines`, { method: 'POST' });
            if (response.ok) {
                obj3Interval = setInterval(pollBaselineStatus, 2000);
            } else {
                const err = await response.json();
                alert("Error: " + err.error);
                resetObj3Btn();
            }
        } catch (error) {
            alert("Failed to connect to the server.");
            resetObj3Btn();
        }
    }

    async function pollBaselineStatus() {
        const statusText = document.getElementById('systemStatusObj3');
        try {
            const apiUrl = typeof API_URL !== 'undefined' ? API_URL : '';
            const res = await fetch(`${apiUrl}/api/status`);
            const state = await res.json();
            
            if (statusText) statusText.innerText = state.status;
            
            if (state.progress === 100 && state.status.includes("Complete")) {
                clearInterval(obj3Interval);
                await fetchDashboardData({ renderPerformance: true });
                await fetchRuntimeMetrics({ includeBaselines: true });
                resetObj3Btn();
            } else if (state.status.includes("Error")) {
                clearInterval(obj3Interval);
                resetObj3Btn();
            }
        } catch (error) {
            console.warn("Polling error...", error);
        }
    }

    function resetObj3Btn() {
        if (baselineBtn) {
            baselineBtn.innerHTML = `<i data-lucide="play-circle"></i> RUN BASELINES`;
            baselineBtn.disabled = false;
            baselineBtn.style.opacity = "1";
            if (typeof lucide !== 'undefined') lucide.createIcons(); // Re-render the play icon
        }
    }

    async function fetchInitialRunState() {
        try {
            const initialStatusUrl = statusApiUrl();
            if (!initialStatusUrl) {
                resetRunDisplay();
                return;
            }
            const response = await fetch(initialStatusUrl);
            if (!response.ok) {
                if (APP_SCOPE === 'user' && response.status === 404) {
                    activeJobId = null;
                    localStorage.removeItem('hybrid-active-job-id');
                }
                resetRunDisplay();
                return;
            }
            const state = await response.json();
            const progress = Number(state.progress || 0);
            const status = String(state.status || '').toLowerCase();
            const jobStatus = state.job?.status;
            const operation = String(state.operation || '');
            const isActiveRun = jobStatus
                ? ['queued', 'running'].includes(jobStatus)
                : (progress > 0 || ['generation', 'pretrained_evaluation'].includes(operation))
                    && !status.includes('complete')
                    && !status.includes('online')
                    && !status.includes('error')
                    && (progress < 100 || state.results_ready !== true);

            if (APP_SCOPE === 'admin' && operation === 'baseline' && isActiveRun) {
                renderRunState(state);
                if (baselineBtn) {
                    baselineBtn.innerHTML = `<i data-lucide="loader" class="icon-inline"></i> PROCESSING`;
                    baselineBtn.disabled = true;
                    baselineBtn.style.opacity = "0.5";
                    if (typeof lucide !== 'undefined') lucide.createIcons();
                }
                clearInterval(obj3Interval);
                obj3Interval = setInterval(pollBaselineStatus, 2000);
            } else if (isActiveRun) {
                runInProgress = true;
                renderRunState(state);
                setRunButtonsDisabled(true);
                startProgressPolling();
            } else if (
                APP_SCOPE === 'admin'
                && ['generation', 'pretrained_evaluation'].includes(operation)
                && state.results_ready === true
            ) {
                renderRunState(state);
                fetchResults();
            } else if (APP_SCOPE === 'user' && jobStatus === 'completed') {
                renderRunState(state);
                fetchResults();
            } else if (jobStatus === 'failed' || /error|failed/.test(status)) {
                renderRunState(state);
            } else {
                resetRunDisplay();
                if (APP_SCOPE === 'admin') {
                    fetchResults();
                }
            }
        } catch (error) {
            console.warn("Initial run state unavailable.", error);
            resetRunDisplay();
        } finally {
            if (HAS_BASELINE_UI) fetchDashboardData();
        }
    }

    // Initialization Call
    renderGraphInterpretation();
    if (HAS_BASELINE_UI) renderEmptyBaselineGraphs();
    fetchInitialRunState();
});
