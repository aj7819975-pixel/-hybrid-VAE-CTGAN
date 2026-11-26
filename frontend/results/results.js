/* Local SVG charts: no CDN, no chart-library dependency, no training requests. */
'use strict';
const StudyCharts = (() => {
    const colors = ['#ea580c', '#7962b5', '#087f75', '#447fb4'];
    const escape = value => String(value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
    const valid = value => typeof value === 'number' && Number.isFinite(value);
    const format = (value, unit = '', decimals = unit === 'distance' ? 4 : 2) => valid(value) ? `${value.toLocaleString('en-US', {minimumFractionDigits: decimals, maximumFractionDigits: decimals})}${unit === '%' ? '%' : ''}` : 'Not available';
    function wrap(text, limit = 95) {
        const lines = [''];
        for (const word of text.split(/\s+/)) {
            const i = lines.length - 1;
            if ((lines[i] + ' ' + word).trim().length > limit && lines[i]) lines.push(word);
            else lines[i] = (lines[i] + ' ' + word).trim();
        }
        return lines;
    }
    function svg(metric, models, mode, source, runtimeNote = '') {
        const names = mode === 'hybrid' ? [models[0]] : models;
        const values = names.map(name => mode === 'hybrid' ? metric.hybrid : metric.comparison[name]);
        const available = values.filter(valid);
        if (mode === 'comparison') {
            const width=760,left=78,right=710,top=108,bottom=315;
            const maximum=metric.unit==='%'?100:Math.max(...available,0)*1.15||1;
            const caption=wrap(metric.note+(metric.section==='Computational performance'&&runtimeNote?' '+runtimeNote:''));
            const sourceLines=wrap('Source: '+source,100);
            const labelLines=names.map(name=>wrap(name,17));
            const labelHeight=Math.max(1,...labelLines.map(lines=>lines.length))*15;
            const footerY=bottom+48+labelHeight;
            const height=footerY+caption.length*17+sourceLines.length*16+28;
            const y=value=>bottom-(value/maximum)*(bottom-top);
            let out=`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escape(metric.title)}"><rect width="${width}" height="${height}" fill="white"/><g font-family="Arial, sans-serif"><text x="26" y="35" fill="#172c39" font-size="20" font-weight="bold">${escape(metric.title)}</text><text x="26" y="58" fill="#617480" font-size="12">Objective 3 · Baseline comparison · ${escape(metric.unit)}</text>`;
            for(let tick=0;tick<=4;tick++) {
                const value=maximum*tick/4,yy=y(value);
                out+=`<line x1="${left}" x2="${right}" y1="${yy}" y2="${yy}" stroke="#e6ecef"/><text x="${left-12}" y="${yy+4}" text-anchor="end" font-size="11" fill="#617480">${escape(Number(value.toPrecision(3)))}</text>`;
            }
            out+=`<line x1="${left}" x2="${right}" y1="${bottom}" y2="${bottom}" stroke="#64748b"/>`;
            const slot=(right-left)/names.length,barWidth=Math.min(76,slot*.52);
            names.forEach((name,index)=>{
                const value=values[index],center=left+slot*(index+.5);
                if(valid(value)) {
                    const barY=y(value),barHeight=Math.max(0,bottom-barY);
                    out+=`<rect x="${center-barWidth/2}" y="${barY}" width="${barWidth}" height="${barHeight}" rx="3" fill="${colors[index%colors.length]}"/><text x="${center}" y="${Math.max(top-8,barY-8)}" text-anchor="middle" font-size="12" fill="#172c39" font-weight="bold">${escape(format(value,metric.unit,metric.id==='correlation'?3:undefined))}</text>`;
                } else out+=`<text x="${center}" y="${bottom-12}" text-anchor="middle" font-size="11" fill="#7d8991">N/A</text>`;
                labelLines[index].forEach((line,lineIndex)=>{out+=`<text x="${center}" y="${bottom+22+lineIndex*15}" text-anchor="middle" font-size="11" fill="#344e5c">${escape(line)}</text>`;});
            });
            caption.forEach((line,index)=>{out+=`<text x="26" y="${footerY+index*17}" font-size="11" fill="#617480">${escape(line)}</text>`;});
            sourceLines.forEach((line,index)=>{out+=`<text x="26" y="${footerY+caption.length*17+index*16}" font-size="10" fill="#738590">${escape(line)}</text>`;});
            return out+'</g></svg>';
        }
        const maximum = metric.unit === '%' ? 100 : Math.max(...available, 0) * 1.15 || 1;
        const left = 208, right = 634, top = 105, row = 55;
        const bottom = top + names.length * row;
        const caption = wrap(metric.note + (metric.section === 'Computational performance' && runtimeNote ? ' ' + runtimeNote : ''));
        const sourceLines = wrap('Source: ' + source, 100);
        const height = bottom + 67 + (caption.length + sourceLines.length) * 17;
        let out = `<svg xmlns="http://www.w3.org/2000/svg" width="760" height="${height}" viewBox="0 0 760 ${height}" role="img" aria-label="${escape(metric.title)}"><rect width="760" height="${height}" fill="white"/><g font-family="Arial, sans-serif"><text x="26" y="35" fill="#172c39" font-size="20" font-weight="bold">${escape(metric.title)}</text><text x="26" y="58" fill="#617480" font-size="12">${mode === 'hybrid' ? 'Objective 2 · Hybrid evaluation' : 'Objective 3 · Baseline comparison'} · ${escape(metric.unit)}</text>`;
        for (let tick = 0; tick <= 4; tick++) {
            const x = left + (right - left) * tick / 4;
            out += `<line x1="${x}" x2="${x}" y1="${top-17}" y2="${bottom-14}" stroke="#e6ecef"/><text x="${x}" y="${bottom+6}" text-anchor="middle" font-size="11" fill="#617480">${escape(Number((maximum*tick/4).toPrecision(3)))}</text>`;
        }
        names.forEach((name, i) => {
            const y = top + i * row;
            const value = values[i];
            out += `<text x="${left-15}" y="${y+6}" text-anchor="end" font-size="14" fill="#344e5c">${escape(name)}</text>`;
            if (valid(value)) {
                const width = Math.max(0, Math.min(1, value / maximum)) * (right - left);
                out += `<rect x="${left}" y="${y-14}" width="${width}" height="28" rx="4" fill="${colors[models.indexOf(name)]}"/><text x="${Math.min(right+12, left+width+10)}" y="${y+5}" font-size="14" fill="#172c39" font-weight="bold">${escape(format(value, metric.unit, metric.id === 'correlation' ? 3 : undefined))}</text>`;
            } else out += `<text x="${left+10}" y="${y+5}" font-size="13" fill="#7d8991">Not available</text>`;
        });
        caption.forEach((line, i) => { out += `<text x="26" y="${bottom+40+i*17}" font-size="11" fill="#617480">${escape(line)}</text>`; });
        sourceLines.forEach((line, i) => { out += `<text x="26" y="${bottom+49+(caption.length+i)*17}" font-size="10" fill="#738590">${escape(line)}</text>`; });
        return out + '</g></svg>';
    }

    function pairedSVG(metric, data, page = 0) {
        const start = page * 3;
        const labels = data.labels.slice(start, start + 3);
        const real = data.real.slice(start, start + 3), synthetic = data.synthetic.slice(start, start + 3);
        const values = [...real, ...synthetic].filter(valid);
        const lower = Math.min(0, ...values), upper = Math.max(0, ...values);
        const minimum = lower < 0 ? lower * 1.12 : 0;
        const maximum = upper > 0 ? upper * 1.12 : (lower < 0 ? 0 : 1);
        const left = 78, right = 870, top = 110, bottom = 380;
        const map = value => bottom - (value - minimum) / (maximum - minimum) * (bottom - top);
        const zero = map(0), slot = (right-left) / Math.max(1, labels.length);
        const lines = labels.map(label => wrap(label, 30));
        const rows = Math.max(1, ...lines.map(line => line.length));
        const height = bottom + 110 + rows * 16;
        const title = metric.id === 'mean' ? 'MEAN SIMILARITY' : metric.id === 'variance' ? 'POPULATION-VARIANCE SIMILARITY' : 'CORRELATION SIMILARITY';
        let out = `<svg xmlns="http://www.w3.org/2000/svg" width="920" height="${height}" viewBox="0 0 920 ${height}" role="img" aria-label="${escape(title)}"><rect width="920" height="${height}" fill="white"/><g font-family="Arial, sans-serif"><text x="26" y="33" font-size="16" font-weight="bold" fill="#2563eb">${title}</text><text x="26" y="56" font-size="13" fill="#617480">${escape(data.unit)} by ${metric.id === 'correlation' ? 'feature pair' : 'feature'} - before (real) compared with after (synthetic)</text><rect x="210" y="76" width="13" height="13" fill="#2563eb"/><text x="231" y="87" font-size="13" fill="#344e5c">Before · Real Data (n=${Number.isFinite(data.real_rows) ? data.real_rows.toLocaleString() : 'n/a'})</text><rect x="492" y="76" width="13" height="13" fill="#ea580c"/><text x="513" y="87" font-size="13" fill="#344e5c">After · Synthetic Data (n=${Number.isFinite(data.synthetic_rows) ? data.synthetic_rows.toLocaleString() : 'n/a'})</text>`;
        for (let i=0; i<=5; i++) {
            const value = minimum + (maximum-minimum)*i/5, y = map(value);
            out += `<line x1="${left}" x2="${right}" y1="${y}" y2="${y}" stroke="#e5e7eb"/><text x="${left-12}" y="${y+4}" text-anchor="end" font-size="12" fill="#526773">${Number(value.toPrecision(3))}</text>`;
        }
        out += `<line x1="${left}" x2="${right}" y1="${zero}" y2="${zero}" stroke="#526773"/>`;
        labels.forEach((label, i) => {
            const center = left + slot * (i+.5), width = Math.min(84, slot*.29);
            [real[i], synthetic[i]].forEach((value, series) => {
                const x = center + (series === 0 ? -width : 0);
                if (valid(value)) {
                    const y = Math.min(zero, map(value)), h = Math.abs(zero-map(value));
                    out += `<rect x="${x}" y="${y}" width="${width}" height="${h}" fill="${series === 0 ? '#2563eb' : '#ea580c'}"/><text x="${x+width/2}" y="${value >= 0 ? y-7 : y+h+15}" text-anchor="middle" font-size="12" fill="#344e5c">${Number(value.toFixed(4))}</text>`;
                } else out += `<text x="${x+width/2}" y="${zero-8}" text-anchor="middle" font-size="11" fill="#617480">N/A</text>`;
            });
            lines[i].forEach((line, j) => {out += `<text x="${center}" y="${bottom+29+j*16}" text-anchor="middle" font-size="12" fill="#526773">${escape(line)}</text>`;});
        });
        if (!labels.length) out += '<text x="460" y="240" text-anchor="middle" font-size="15" fill="#617480">No applicable feature pairs</text>';
        out += `<text x="26" y="${height-47}" font-size="12" fill="#617480">Features ${labels.length ? start+1 : 0}-${start+labels.length} of ${data.labels.length}. Actual values are shown; similarity percentages are in the metric cards.</text><text x="26" y="${height-26}" font-size="11" fill="#738590">Source: cleaned real dataset and current generated synthetic dataset. This is a descriptive comparison.</text></g></svg>`;
        return out;
    }


    function matrixSVG(entry, source, sharedMaximum = null) {
        const labels = entry.class_names, matrix = entry.matrix;
        const size = labels.length, cell = Math.max(42, Math.min(100, 420/size));
        const grid = size*cell, left = 155, top = 108;
        const labelLines = labels.map(label => wrap(label, Math.max(9, Math.floor(cell/7))));
        const rowCount = Math.max(1, ...labelLines.map(lines => lines.length));
        const bottom = top+grid, width = Math.max(620, left+grid+40);
        const tableTop = bottom + rowCount*14 + 108, height = tableTop + 34 + size*28 + 70;
        const maximum = sharedMaximum ?? Math.max(1, ...matrix.flat());
        const real = source === 'real', name = real ? 'Real Data (TRTR)' : 'Synthetic Data (TSTR)';
        const base = real ? [29,78,216] : [194,65,12];
        let out = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${name} confusion matrix"><rect width="${width}" height="${height}" fill="white"/><g font-family="Arial, sans-serif"><text x="24" y="32" font-size="19" font-weight="bold" fill="${real ? '#1d4ed8' : '#c2410c'}">${name}</text><text x="24" y="57" font-size="13" fill="#526773">${entry.correct} / ${entry.total} correct | Accuracy: ${format(entry.accuracy, '%')}</text><text x="${left+grid/2}" y="89" text-anchor="middle" font-size="14" font-weight="bold" fill="#172c39">Predicted class</text><text x="24" y="89" font-size="13" font-weight="bold" fill="#172c39">Actual class</text>`;
        matrix.forEach((row, i) => {
            const rowLines = wrap(labels[i], 17);
            rowLines.forEach((line, index) => {out += `<text x="${left-13}" y="${top+i*cell+cell/2+4+(index-(rowLines.length-1)/2)*14}" text-anchor="end" font-size="12" fill="#344e5c">${escape(line)}</text>`;});
            row.forEach((count, j) => {
                const intensity = maximum > 0 ? count/maximum : 0;
                const fill = `rgb(${base.map(channel => Math.round(248+(channel-248)*intensity)).join(',')})`;
                out += `<rect x="${left+j*cell+1}" y="${top+i*cell+1}" width="${cell-2}" height="${cell-2}" fill="${fill}"/><text x="${left+(j+.5)*cell}" y="${top+(i+.5)*cell+6}" text-anchor="middle" font-size="19" font-weight="bold" fill="${intensity > .55 ? '#ffffff' : '#172c39'}">${count}</text>`;
            });
        });
        labelLines.forEach((lines, i) => lines.forEach((line,j) => {out += `<text x="${left+(i+.5)*cell}" y="${bottom+24+j*14}" text-anchor="middle" font-size="12" fill="#344e5c">${escape(line)}</text>`;}));
        out += `<text x="24" y="${tableTop-40}" font-size="12" fill="#526773">Rows = actual; columns = predicted. Diagonal cells are correct predictions.</text><text x="24" y="${tableTop-21}" font-size="12" fill="#526773">Darker cells = more records. Both matrices use the same color scale (0-${maximum}).</text>`;
        const tableWidth = width-48, firstWidth = tableWidth*.42, columnWidth = (tableWidth-firstWidth)/4;
        out += `<rect x="24" y="${tableTop}" width="${tableWidth}" height="28" fill="#edf3f8"/><text x="34" y="${tableTop+19}" font-size="12" font-weight="bold" fill="#172c39">Class (one vs rest)</text>`;
        ['TP','FP','FN','TN'].forEach((label,i)=>{out += `<text x="${24+firstWidth+columnWidth*(i+.5)}" y="${tableTop+19}" font-size="12" text-anchor="middle" font-weight="bold" fill="#172c39">${label}</text>`;});
        labels.forEach((label,i)=>{
            const y = tableTop+28+i*28, counts = entry.per_class[label];
            out += `<rect x="24" y="${y}" width="${tableWidth}" height="28" fill="${i%2 ? '#f7f9fc' : '#ffffff'}"/><text x="34" y="${y+19}" font-size="12" fill="#344e5c">${escape(label.length > 27 ? label.slice(0,24)+'...' : label)}</text>`;
            ['tp','fp','fn','tn'].forEach((key,j)=>{out+=`<text x="${24+firstWidth+columnWidth*(j+.5)}" y="${y+19}" font-size="12" text-anchor="middle" fill="#172c39">${counts[key]}</text>`;});
        });
        out += `<text x="24" y="${height-32}" font-size="11" fill="#617480">Source: matching saved evaluation predictions. Counts are not recalculated by training.</text></g></svg>`;
        return out;
    }

    // Draw our own limited SVG primitives directly. This avoids Image/blob SVG
    // decoding, tainted canvases and asynchronous loss of the download gesture.
    function pngData(markup, documentRef = document, Parser = DOMParser) {
        const root = new Parser().parseFromString(markup, 'image/svg+xml');
        if (root.querySelector('parsererror')) throw new Error('The graph could not be read.');
        const svgRoot = root.documentElement;
        const canvas = documentRef.createElement('canvas');
        canvas.width = Number(svgRoot.getAttribute('width')) * 3;
        canvas.height = Number(svgRoot.getAttribute('height')) * 3;
        const context = canvas.getContext('2d');
        if (!context) throw new Error('Image export is unavailable in this browser.');
        context.scale(3, 3);
        root.querySelectorAll('rect, line, text').forEach(element => {
            const attr = (key, fallback = '') => element.getAttribute(key) ?? fallback;
            const num = key => Number(attr(key, 0));
            context.fillStyle = attr('fill', '#172c39');
            context.strokeStyle = attr('stroke', '#e6ecef');
            if (element.localName === 'rect') context.fillRect(num('x'), num('y'), num('width'), num('height'));
            else if (element.localName === 'line') {
                context.beginPath(); context.moveTo(num('x1'), num('y1')); context.lineTo(num('x2'), num('y2')); context.stroke();
            } else {
                context.font = `${attr('font-weight', 'normal')} ${attr('font-size', 12)}px Arial`;
                context.textAlign = ({middle:'center', end:'right'})[attr('text-anchor')] || 'left';
                context.textBaseline = 'alphabetic';
                const rotation = attr('transform').match(/^rotate\((-?[\d.]+) ([\d.]+) ([\d.]+)\)$/);
                if (rotation) {
                    context.save(); context.translate(Number(rotation[2]),Number(rotation[3]));
                    context.rotate(Number(rotation[1])*Math.PI/180);
                    context.fillText(element.textContent,0,0); context.restore();
                } else context.fillText(element.textContent, num('x'), num('y'));
            }
        });
        const dataURL = canvas.toDataURL('image/png');
        if (!dataURL.startsWith('data:image/png;base64,') || dataURL.length <= 22) {
            throw new Error('The browser could not create this PNG image. Try SVG.');
        }
        return dataURL.slice(22);
    }

    const evaluationCards = cards => (cards || []).filter(card => !['Overall Similarity', 'Overall similarity', 'Gower NND Ratio', 'Distribution Similarity', 'Association Similarity'].includes(card.label));
    function baselineFeatureTableSVG(rows) {
        const columns = [
            {title:'Model', left:24, width:190},
            {title:'Metric', left:214, width:140},
            {title:'Feature / pair', left:354, width:470},
            {title:'Real value', left:824, width:160, numeric:true},
            {title:'Synthetic value', left:984, width:180, numeric:true},
            {title:'Similarity', left:1164, width:150, numeric:true},
        ];
        const width = 1340, top = 70, headerHeight = 32, rowHeight = 24;
        const height = top + headerHeight + rows.length * rowHeight + 24;
        let body = `<rect width="${width}" height="${height}" fill="white"/><text x="24" y="38" font-size="20" font-weight="bold" fill="#172c39">Per-feature baseline statistics</text>`;
        body += `<rect x="24" y="${top}" width="1290" height="${headerHeight}" fill="#edf3f4"/>`;
        const text = (x,y,value,anchor='start',size=12,fill='#172c39',bold=false) => `<text x="${x}" y="${y}" text-anchor="${anchor}" font-family="Arial, sans-serif" font-size="${size}" font-weight="${bold ? 'bold' : 'normal'}" fill="${fill}">${escape(value)}</text>`;
        columns.forEach(column => body += text(
            column.numeric ? column.left + column.width - 10 : column.left + 10,
            top + 21, column.title, column.numeric ? 'end' : 'start', 12, '#4e6470', true,
        ));
        rows.forEach((row,index) => {
            const y = top + headerHeight + index * rowHeight;
            body += `<rect x="24" y="${y}" width="1290" height="${rowHeight}" fill="${index % 2 ? '#f7f9fc' : '#ffffff'}"/>`;
            const values = [row.model, row.metric, row.feature,
                valid(row.real) ? row.real.toFixed(4) : 'Not available',
                valid(row.synthetic) ? row.synthetic.toFixed(4) : 'Not available',
                valid(row.similarity) ? `${row.similarity.toFixed(2)}%` : 'Not available'];
            columns.forEach((column,index) => body += text(
                column.numeric ? column.left + column.width - 10 : column.left + 10,
                y + 16, values[index], column.numeric ? 'end' : 'start', 11,
            ));
            body += `<line x1="24" x2="1314" y1="${y+rowHeight}" y2="${y+rowHeight}" stroke="#e7edf0"/>`;
        });
        return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="Per-feature baseline statistics"><g>${body}</g></svg>`;
    }

    function previewCellValue(column, value) {
        if (value == null) return '—';
        const feature = String(column).trim().toLowerCase();
        if ((feature === 'year level' || feature.includes('lms')) && Number.isFinite(Number(value))) {
            const numeric = Number(value);
            if (Number.isInteger(numeric)) return String(numeric);
        }
        if (feature.includes('gwa') && Number.isFinite(Number(value))) return Number(value).toFixed(2);
        return value;
    }

    function previewTableSVG(data, side) {
        const rows = data?.[side] || [];
        const columns = data?.columns || [];
        const indexWidth = 72;
        const width = Math.max(1320, indexWidth + columns.length * 150);
        const cellWidth = (width - indexWidth) / Math.max(columns.length, 1);
        const chars = Math.max(9, Math.floor(cellWidth / 7.5));
        const cellLines = value => {
            const lines = [''];
            for (const word of String(value ?? '—').split(/\s+/)) {
                const parts = word.length > chars ? word.match(new RegExp(`.{1,${chars}}`, 'g')) : [word];
                for (const part of parts) {
                    const i = lines.length - 1;
                    if (lines[i] && (lines[i] + ' ' + part).length > chars) lines.push(part);
                    else lines[i] = (lines[i] + ' ' + part).trim();
                }
            }
            return lines;
        };
        const dataRows = [];
        rows.forEach((row, index) => {
            const rowNumber = Number.isInteger(row.row_number) ? row.row_number : index + 1;
            if (index && rowNumber > dataRows[dataRows.length - 1].number + 1) dataRows.push({ellipsis:true});
            dataRows.push({number:rowNumber, values:row.values || row});
        });
        const headerLines = columns.map(cellLines);
        const headerHeight = Math.max(42, Math.max(1, ...headerLines.map(lines => lines.length)) * 17 + 16);
        const preparedRows = dataRows.map(row => row.ellipsis ? {...row, height:28} : {
            ...row,
            lines: [String(row.number), ...columns.map(column => cellLines(previewCellValue(column, row.values[column])))],
            height: Math.max(30, Math.max(1, ...columns.map(column => cellLines(previewCellValue(column, row.values[column])).length)) * 16 + 12),
        });
        const top = 82, height = top + headerHeight + preparedRows.reduce((sum,row) => sum + row.height, 0) + 28;
        const title = side === 'real' ? 'Before · Real data' : 'After · Synthetic data';
        let body = `<rect width="${width}" height="${height}" fill="#fff"/><text x="24" y="34" font-size="20" font-weight="bold" fill="#172c39">${escape(title)}</text><text x="24" y="57" font-size="12" fill="#617480">${Number(data[`${side}_rows`] || 0).toLocaleString()} instances · ${columns.length} features · first 5 and last 5 rows shown</text><rect x="24" y="${top}" width="${width-48}" height="${headerHeight}" fill="#edf3f4"/>`;
        const text = (x,y,value,size=11,fill='#172c39',bold=false,anchor='start') => `<text x="${x}" y="${y}" text-anchor="${anchor}" font-family="Arial, sans-serif" font-size="${size}" font-weight="${bold?'bold':'normal'}" fill="${fill}">${escape(value)}</text>`;
        body += text(24 + 14, top + 22, '#', 13, '#344e5c', true);
        headerLines.forEach((lines,index) => lines.forEach((line,lineIndex) => body += text(24+indexWidth+index*cellWidth+7, top+20+lineIndex*17, line, 11, '#4e6470', true)));
        let y = top + headerHeight;
        preparedRows.forEach((row,index) => {
            body += `<rect x="24" y="${y}" width="${width-48}" height="${row.height}" fill="${row.ellipsis ? '#f1f4f5' : index%2 ? '#f7f9fc' : '#fff'}"/>`;
            if (row.ellipsis) {
                body += text(24 + 14, y + 19, '…', 12, '#788a91');
                columns.forEach((_,columnIndex) => text(24 + indexWidth + columnIndex * cellWidth + 7, y + 19, '…', 12, '#788a91'));
            } else {
                body += text(24 + 14, y + 19, row.number, 12, '#344e5c', true);
                row.lines.slice(1).forEach((lines,columnIndex) => lines.forEach((line,lineIndex) => body += text(24+indexWidth+columnIndex*cellWidth+7, y+17+lineIndex*16, line, 10)));
            }
            body += `<line x1="24" x2="${width-24}" y1="${y+row.height}" y2="${y+row.height}" stroke="#e7edf0"/>`;
            y += row.height;
        });
        return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escape(title)} data preview"><g>${body}</g></svg>`;
    }

    function evaluationSVG(cards) {
        const visible = evaluationCards(cards), columns = 4, cardWidth = 210, cardHeight = 108, gap = 16, padding = 16;
        const width = padding*2+columns*cardWidth+(columns-1)*gap;
        const rows = Math.max(1,Math.ceil(visible.length/columns));
        const height = padding*2+rows*cardHeight+(rows-1)*gap;
        let body = `<rect width="${width}" height="${height}" fill="white"/>`;
        visible.forEach((card,i) => {
            const x=padding+(i%columns)*(cardWidth+gap),y=padding+Math.floor(i/columns)*(cardHeight+gap);
            body+=`<rect x="${x}" y="${y}" width="${cardWidth}" height="${cardHeight}" rx="8" fill="#d5e2f6"/><rect x="${x+1}" y="${y+1}" width="${cardWidth-2}" height="${cardHeight-2}" rx="7" fill="#f7f9fc"/>`;
            wrap(card.label,24).forEach((label,j)=>{body+=`<text x="${x+16}" y="${y+27+j*17}" font-size="13" fill="#687d9d">${escape(label)}</text>`;});
            body+=`<text x="${x+16}" y="${y+83}" font-size="17" fill="#172c39">${escape(format(card.value,card.unit,card.label === 'Correlation Similarity' ? 3 : undefined))}</text>`;
        });
        return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="Evaluation metric cards"><g font-family="Arial, sans-serif">${body}</g></svg>`;
    }

    function tableSVG(metrics, models, mode) {
        const names = mode === 'hybrid' ? [models[0]] : models;
        const labelWidth = 270, valueWidth = 185, unitWidth = 100;
        const width = 40+labelWidth+names.length*valueWidth+unitWidth;
        let y = 94;
        const text = (x,y,value,anchor='start',fill='#172c39',bold=false) => `<text x="${x}" y="${y}" text-anchor="${anchor}" font-size="13" font-weight="${bold ? 'bold' : 'normal'}" fill="${fill}">${escape(value)}</text>`;
        let body = text(20,30,'Metric values','start','#172c39',true);
        body += `<rect x="20" y="48" width="${width-40}" height="38" fill="#edf3f4"/>`;
        body += text(32,72,'Metric');
        names.forEach((name,i)=>{body+=text(20+labelWidth+(i+1)*valueWidth-12,72,name,'end');});
        body += text(width-32,72,'Unit','end');
        metrics.forEach(metric => {
            const labels = wrap(metric.title,32), rowHeight = Math.max(42,labels.length*18+16);
            labels.forEach((label,i)=>{body+=text(32,y+22+i*18,label);});
            names.forEach((name,i)=>{
                const value = mode === 'hybrid' ? metric.hybrid : metric.comparison[name];
                body+=text(20+labelWidth+(i+1)*valueWidth-12,y+22,format(value,metric.unit,metric.id === 'correlation' ? 3 : undefined),'end',i===0?'#087f75':'#172c39',i===0);
            });
            body+=text(width-32,y+22,metric.unit,'end','#617480');
            y+=rowHeight;
            body+=`<line x1="20" x2="${width-20}" y1="${y}" y2="${y}" stroke="#dce5e8"/>`;
        });
        const height = y+20;
        return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="Metric values"><rect width="${width}" height="${height}" fill="white"/><g font-family="Arial, sans-serif">${body}</g></svg>`;
    }

    function performanceSVG(metrics) {
        let body = '<rect width="440" height="200" fill="white"/><text x="24" y="32" font-size="14" font-weight="bold" fill="#2563eb">SYSTEM PERFORMANCE</text>';
        [['execution','EXECUTION TIME','s'],['latency','LATENCY','ms/row'],['memory','MEMORY USAGE','MB']].forEach(([id,label,unit],i) => {
            const value = metrics.find(metric => metric.id === id)?.hybrid;
            const display = valid(value) ? `${value.toFixed(1)} ${unit}` : 'Not available';
            const y = 78+i*43;
            body += `<text x="24" y="${y}" font-size="12" fill="#687d9d">${label}</text><text x="416" y="${y}" text-anchor="end" font-size="15" font-weight="bold" fill="#172c39">${escape(display)}</text>`;
        });
        return `<svg xmlns="http://www.w3.org/2000/svg" width="440" height="200" viewBox="0 0 440 200" role="img" aria-label="System performance"><g font-family="Arial, sans-serif">${body}</g></svg>`;
    }

    async function saveDownload(content, extension, name, browser = window) {
        // Prepare and check the data BEFORE the picker creates a destination file.
        // Failed decoding or encoding must never leave an empty image behind.
        if (!['png', 'svg'].includes(extension) || typeof content !== 'string' || !content.trim()) {
            throw new Error('The image is empty or its format is unsupported.');
        }
        const mime = extension === 'png' ? 'image/png' : 'image/svg+xml';
        const bytes = extension === 'png' ? Uint8Array.from(atob(content), char => char.charCodeAt(0)) : content;
        if (extension === 'png' && (bytes.length < 33 ||
            ![137,80,78,71,13,10,26,10].every((value, i) => bytes[i] === value))) {
            throw new Error('The browser did not create a valid PNG image.');
        }
        const blob = new Blob([bytes], {type:mime});
        if (typeof browser.showSaveFilePicker === 'function') {
            let handle;
            try {
                handle = await browser.showSaveFilePicker({
                    suggestedName: `${name.replace(/[<>:"/\\|?*]/g,'-')}.${extension}`,
                    types: [{description: extension.toUpperCase()+' file', accept: {[mime]: ['.'+extension]}}]
                });
            } catch (error) {
                if (error.name === 'AbortError') return;
                if (error.name !== 'SecurityError' && error.name !== 'NotAllowedError') throw error;
            }
            if (handle) {
                let writable;
                try {
                    writable = await handle.createWritable();
                    await writable.write(blob);
                    await writable.close();
                    const saved = await handle.getFile();
                    if (saved.size !== blob.size) throw new Error('The image file was not completely saved.');
                    return;
                } catch (_) {
                    // Some browsers expose the picker but cannot finish writing.
                    // Use the HTTP attachment path instead of leaving the user
                    // with only the empty file created by the picker.
                    if (writable) { try { await writable.abort(); } catch (_) {} }
                    browser.document.dispatchEvent(new CustomEvent('graph-save-fallback', {
                        detail: 'Save As could not finish writing the image. Retrying with a normal browser download; use the new downloaded file instead of the empty file.'
                    }));
                    submitDownload(content, extension, name, browser.document);
                    return;
                }
            }
        }
        browser.document.dispatchEvent(new CustomEvent('graph-save-fallback'));
        submitDownload(content, extension, name, browser.document);
    }

    function submitDownload(content, extension, name, documentRef = document) {
        let target = documentRef.getElementById('graph-download-target');
        if (!target) {
            target = documentRef.createElement('iframe');
            target.id = 'graph-download-target'; target.name = 'graph-download-target'; target.hidden = true;
            target.title = 'Graph file download';
            target.addEventListener('load', () => {
                try {
                    const text = target.contentDocument?.body?.textContent?.trim();
                    if (!text) return;
                    let message = 'The server could not download this graph. Restart the server and refresh this page.';
                    try { message = JSON.parse(text).error || message; } catch (_) {}
                    documentRef.dispatchEvent(new CustomEvent('graph-download-error', {detail: message}));
                } catch (_) { /* File attachments do not expose a response document. */ }
            });
            documentRef.body.append(target);
        }
        const form = documentRef.createElement('form');
        form.method = 'POST'; form.action = '/api/study-results/export';
        form.target = 'graph-download-target'; form.hidden = true;
        for (const [key, value] of Object.entries({content, format:extension, name})) {
            const input = documentRef.createElement('input'); input.type = 'hidden'; input.name = key; input.value = value; form.append(input);
        }
        documentRef.body.append(form); form.submit(); form.remove();
    }


    function detailSVG(metric, data, models, mode) {
        if (metric.section === 'Usability' && !metric.kind) metric = {...metric, kind: 'utility'};
        const title = metric.title, width = 760;
        let body = '', height = 510;
        const txt = (x,y,text,size=13,anchor='start',fill='#526773') => `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${anchor}" fill="${fill}">${escape(text)}</text>`;
        const rect = (x,y,w,h,fill) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}"/>`;
        const line = (x1,y1,x2,y2,color='#e2e8f0') => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}"/>`;
        if (metric.kind === 'utility-comparison') {
            const left=90,right=710,top=120,bottom=390;
            const y=value=>bottom-(value/100)*(bottom-top);
            for(let tick=0;tick<=5;tick++) {
                const value=tick*20, yy=y(value);
                body+=line(left,yy,right,yy)+txt(left-12,yy+4,`${value}%`,12,'end');
            }
            const categories=['Accuracy','Precision','Recall','F1-score'];
            const slot=(right-left)/categories.length, barWidth=38, gap=7;
            categories.forEach((label,index)=>{
                const item=metric.items[index], center=left+slot*(index+.5);
                [[item.trtr,'#2563eb'],[item.tstr,'#ea580c']].forEach(([value,color],series)=>{
                    if(valid(value)) {
                        const x=center+(series===0?-1:1)*(barWidth+gap)/2-barWidth/2;
                        body+=rect(x,y(value),barWidth,bottom-y(value),color);
                        body+=txt(x+barWidth/2,y(value)-8,`${value.toFixed(1)}%`,11,'middle','#172c39');
                    }
                });
                body+=txt(center,bottom+24,label,12,'middle');
            });
            body+=rect(210,76,13,13,'#2563eb')+txt(231,87,'TRTR · train on real data',12);
            body+=rect(440,76,13,13,'#ea580c')+txt(461,87,'TSTR · train on synthetic data',12);
            body+=txt(24,465,'Both scores are measured on the same held-out real test data. Bars use a 0–100% scale.',12);
            height=510;
        } else if (metric.kind === 'heatmap') {
            const heatmap = data.heatmaps, labels = heatmap.labels, n = labels.length;
            const cells = heatmap[metric.source], left = 190, top = 110, gridWidth = 390, gridHeight = 240;
            const cw = gridWidth/n, ch = gridHeight/n;
            const synthetic = metric.source === 'synthetic';
            const color = value => {
                if (!valid(value)) return '#e5e7eb';
                const v = Math.max(-1,Math.min(1,value));
                const stops = synthetic ? [[20,16,170],[185,190,205],[180,4,38]] : [[20,16,170],[75,103,245],[220,220,220]];
                const t = v < 0 ? v+1 : v, lo = v < 0 ? stops[0] : stops[1], hi = v < 0 ? stops[1] : stops[2];
                return `rgb(${lo.map((c,i)=>Math.round(c+(hi[i]-c)*t)).join(',')})`;
            };
            const short = label => label.length>19 ? label.slice(0,16)+'...' : label;
            labels.forEach((label,i) => {
                body += txt(left-12,top+(n-i-.5)*ch+4,short(label),11,'end');
                const x=left+(i+.5)*cw,y=top+gridHeight+24;
                body += `<text x="${x}" y="${y}" transform="rotate(-32 ${x} ${y})" font-size="11" text-anchor="end" fill="#526773">${escape(short(label))}</text>`;
            });
            cells.forEach((row,i)=>row.forEach((value,j)=>{
                body += rect(left+j*cw,top+(n-1-i)*ch,cw,ch,color(value));
                body += `<title>${escape(labels[i])} / ${escape(labels[j])}: ${valid(value)?value.toFixed(3):'N/A'}</title>`;
                if (valid(value)) {
                    const textColor = synthetic ? (value < -0.5 || value > 0.45 ? '#ffffff' : '#172c39') : (value < 0.45 ? '#ffffff' : '#172c39');
                    body += txt(left+(j+.5)*cw,top+(n-i-.5)*ch+4,value.toFixed(3),n > 8 ? 8 : 11,'middle',textColor);
                }
            }));
            for(let i=0;i<120;i++) body += rect(602,top+i*2,25,2.1,color(1-2*i/119));
            [1,.5,0,-.5,-1].forEach(v=>{body+=txt(635,top+(1-v)*gridHeight/2+4,v,11);});
            let footerY = 465;
            body+=txt(24,footerY,'Pearson correlation (-1 to +1). Gray cells without a value are unavailable.',11); footerY+=23;
            labels.forEach((label,i)=>wrap(`${i+1}. ${label}`,100).forEach(text=>{body+=txt(24,footerY,text,11);footerY+=16;}));
            height=footerY+30;
        } else {
            const left=80,right=710,top=100,bottom=390;
            const d=data.diversity;
            const isUtility=metric.kind==='utility';
            const trtr = metric.id?.startsWith('trtr-');
            const names=isUtility?(mode==='hybrid'?[trtr ? 'Real data (TRTR)' : 'Hybrid (TSTR)']:models):[];
            const values=isUtility?(mode==='hybrid'?[metric.hybrid]:models.map(name=>metric.comparison[name])):[];
            const maximum=isUtility?100:metric.kind==='histogram'?Math.max(1,...d.counts)*1.1:Math.max(.01,d.maximum)*1.1;
            const y=v=>bottom-v/maximum*(bottom-top);
            for(let i=0;i<=5;i++){const value=maximum*i/5;body+=line(left,y(value),right,y(value))+txt(left-12,y(value)+4,Number(value.toPrecision(3)),12,'end');}
            body+=line(left,bottom,right,bottom,'#64748b');
            if(isUtility) {
                const slot=(right-left)/names.length,bw=Math.min(120,slot*.55);
                names.forEach((name,i)=>{
                    const cx=left+slot*(i+.5),v=values[i];
                    if(valid(v)){body+=rect(cx-bw/2,y(v),bw,bottom-y(v),mode==='hybrid'?(trtr ? '#2563eb' : colors[0]):colors[i]);body+=txt(cx,y(v)-10,format(v,'%'),15,'middle','#172c39');}
                    else body+=txt(cx,bottom-20,'Not available',12,'middle');
                    wrap(name,20).forEach((text,j)=>{body+=txt(cx,bottom+25+j*15,text,12,'middle');});
                });
                body+=txt(24,475,trtr ? 'Train on real training data, test on held-out real data. Scores use a 0-100% scale.' : 'Train on synthetic data, test on held-out real data. Scores use a 0-100% scale.',12);
            } else if(metric.kind==='histogram') {
                const slot=(right-left)/d.counts.length;
                for(let i=0;i<=d.counts.length;i++) body+=line(left+i*slot,top,left+i*slot,bottom,'#e2e8f0');
                d.counts.forEach((count,i)=>{body+=rect(left+i*slot+1,y(count),slot-2,bottom-y(count),'#2563eb');});
                for(let i=0;i<=5;i++){const v=d.edges[0]+(d.edges.at(-1)-d.edges[0])*i/5;body+=txt(left+(right-left)*i/5,bottom+24,Number(v.toPrecision(3)),12,'middle');}
                body+=txt((left+right)/2,440,'Nearest neighbor distance',13,'middle')+txt(24,78,'Count',12);
            } else {
                const cx=(left+right)/2;
                body+=line(cx,y(d.high),cx,y(d.low),'#7c3aed');
                body+=line(cx-45,y(d.low),cx+45,y(d.low),'#7c3aed')+line(cx-45,y(d.high),cx+45,y(d.high),'#7c3aed');
                body+=rect(cx-110,y(d.q3),220,Math.max(1,y(d.q1)-y(d.q3)),'#c4b5fd');
                body+=line(cx-110,y(d.q3),cx+110,y(d.q3),'#7c3aed')+line(cx-110,y(d.q1),cx+110,y(d.q1),'#7c3aed')+line(cx-110,y(d.q3),cx-110,y(d.q1),'#7c3aed')+line(cx+110,y(d.q3),cx+110,y(d.q1),'#7c3aed');
                body+=line(cx-110,y(d.median),cx+110,y(d.median),'#6d28d9');
                d.outliers.forEach((value,i)=>{body+=rect(cx-2+(i%5-2)*3,y(value)-2,4,4,'#7c3aed');});
                body+=txt(cx,425,'NND spread',13,'middle');
                body+=txt(24,455,`Q1 ${d.q1.toFixed(4)} | Median ${d.median.toFixed(4)} | Q3 ${d.q3.toFixed(4)}. Whiskers: 1.5 x IQR.`,11);
            }
            if(!isUtility){body+=txt(24,480,`Preview: ${d.count} synthetic rows against ${d.reference_count} real rows. Standardized numeric distance.`,11);}
        }
        return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escape(title)}">${rect(0,0,width,height,metric.kind === 'heatmap' && metric.source === 'synthetic' ? '#faf5ff' : 'white')}<g font-family="Arial, sans-serif">${txt(24,34,title.toUpperCase(),16,'start','#2563eb')}${txt(24,60,metric.description || '',12)}${body}</g></svg>`;
    }

    function csvCell(value) {
        let text = value == null ? '' : String(value);
        if (/^[=+@\-]/.test(text)) text = "'" + text;
        return '"' + text.replace(/"/g, '""') + '"';
    }
    function csv(metrics, models, mode, source) {
        const names = mode === 'hybrid' ? [models[0]] : models;
        const rows = [['Objective', 'Category', 'Metric', 'Unit', ...names, 'Interpretation', 'Source']];
        for (const metric of metrics) rows.push([mode === 'hybrid' ? 2 : 3, metric.section, metric.title, metric.unit,
            ...names.map(name => mode === 'hybrid' ? metric.hybrid : metric.comparison[name]), metric.note, source]);
        return '\ufeff' + rows.map(row => row.map(csvCell).join(',')).join('\r\n');
    }
    return {svg, detailSVG, pairedSVG, matrixSVG, performanceSVG, tableSVG, baselineFeatureTableSVG, previewCellValue, previewTableSVG, evaluationCards, evaluationSVG, pngData, saveDownload, submitDownload, csv, escape, valid, format};
})();
if (typeof module !== 'undefined') module.exports = StudyCharts;

if (typeof document !== 'undefined') {
    let payload = null, mode = 'hybrid', filter = 'all', timer = null, busy = false;
    const $ = id => document.getElementById(id);
    const groups = ['Statistical fidelity', 'Diversity', 'Usability', 'Computational performance'];
    const subtitles = ['Numeric similarity to the original data', 'Spacing of synthetic records', 'Train on synthetic · test on real', 'Recorded execution measurements'];
    const visible = () => [...payload.metrics, ...(mode === 'hybrid' ? payload.trtr_metrics || [] : [])].filter(metric => metric.id !== 'overall' && metric.title?.toLowerCase() !== 'overall similarity' && (filter === 'all' || metric.section === filter));
    const source = () => payload.sources[mode];
    const runtimeNote = () => payload.warnings.find(note => note.includes('timing is not comparable')) || '';
    function download(blob, filename) {
        const url = URL.createObjectURL(blob), a = document.createElement('a');
        a.href = url; a.download = filename; document.body.append(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }
    const featurePages = {};
    function chartMarkup(metric) {
        if (metric.kind) return StudyCharts.detailSVG(metric, payload.numeric_charts, payload.models, mode);
        const paired = mode === 'hybrid' && payload.numeric_charts?.available ? payload.numeric_charts.charts[metric.id] : null;
        if (paired) featurePages[metric.id] = Math.max(0, Math.min(featurePages[metric.id] || 0, Math.ceil(paired.labels.length/3)-1));
        if (paired) {
            paired.real_rows = payload.numeric_charts.real_rows;
            paired.synthetic_rows = payload.numeric_charts.synthetic_rows;
        }
        return paired ? StudyCharts.pairedSVG(metric, paired, featurePages[metric.id] || 0)
            : StudyCharts.svg(metric, payload.models, mode, source(), mode === 'comparison' ? runtimeNote() : '');
    }
    function graphOnly(markup, metric) {
        const root = new DOMParser().parseFromString(markup, 'image/svg+xml').documentElement;
        const width = Number(root.getAttribute('width')), originalHeight = Number(root.getAttribute('height'));
        const paired = !metric.kind && mode === 'hybrid' && payload.numeric_charts?.available && payload.numeric_charts.charts[metric.id];
        const top = metric.kind === 'heatmap' ? 90 : 70;
        const bottom = paired ? originalHeight-65 : metric.kind === 'heatmap' ? 450 : metric.kind === 'boxplot' ? 440 : metric.kind ? 450 : mode === 'comparison' ? 390 : 105+(mode === 'hybrid' ? 1 : payload.models.length)*55+20;
        const shift = top-15, height = bottom-top+30;
        root.querySelectorAll('text').forEach(node => {
            const y = Number(node.getAttribute('y'));
            if(y < top || y > bottom) node.remove();
        });
        root.querySelectorAll('rect,line,text').forEach(node => {
            if(node.localName === 'rect' && Number(node.getAttribute('width')) === width && Number(node.getAttribute('height')) === originalHeight) {
                node.setAttribute('height',height); node.setAttribute('fill','white'); return;
            }
            for(const attr of ['y','y1','y2']) if(node.hasAttribute(attr)) node.setAttribute(attr,Number(node.getAttribute(attr))-shift);
            const rotation = node.getAttribute('transform')?.match(/^rotate\((-?[\d.]+) ([\d.]+) ([\d.]+)\)$/);
            if(rotation) node.setAttribute('transform',`rotate(${rotation[1]} ${rotation[2]} ${Number(rotation[3])-shift})`);
        });
        root.setAttribute('height',height); root.setAttribute('viewBox',`0 0 ${width} ${height}`);
        return new XMLSerializer().serializeToString(root);
    }
    async function exportChart(metric, extension) {
        const markup = graphOnly(chartMarkup(metric), metric);
        const suffix = mode === 'hybrid' && payload.numeric_charts?.charts?.[metric.id] ? `-page-${(featurePages[metric.id] || 0)+1}` : '';
        const name = `objective-${mode === 'hybrid' ? 2 : 3}-${metric.id}${suffix}`;
        await StudyCharts.saveDownload(extension === 'png' ? StudyCharts.pngData(markup) : markup, extension, name);
    }
    function setStatus(message, error = false) {
        $('status').textContent = message; $('status').classList.toggle('error', error);
    }

    function renderDatasetPreview() {
        const previews = payload?.data_previews || {};
        const section = $('dataset-preview');
        const availableModels = mode === 'comparison'
            ? payload.models.filter(name => previews[name])
            : previews['Hybrid VAE-CTGAN'] ? ['Hybrid VAE-CTGAN'] : [];
        section.hidden = availableModels.length === 0;
        if (section.hidden) return;
        const select = $('preview-model');
        const previous = select.value;
        select.innerHTML = availableModels.map(name => `<option value="${StudyCharts.escape(name)}">${StudyCharts.escape(name)}</option>`).join('');
        select.value = availableModels.includes(previous) ? previous : availableModels[0];
        select.parentElement.hidden = mode !== 'comparison' || availableModels.length < 2;
        const data = previews[select.value];
        $('preview-real-count').textContent = Number(data.real_rows).toLocaleString();
        $('preview-synthetic-count').textContent = Number(data.synthetic_rows).toLocaleString();
        for (const [side, rows] of [['real', data.real], ['synthetic', data.synthetic]]) {
            const table = $(`preview-${side}-table`);
            table.querySelector('thead').innerHTML = `<tr><th>#</th>${data.columns.map(column => `<th>${StudyCharts.escape(column)}</th>`).join('')}</tr>`;
            const body = [];
            rows.forEach((row, index) => {
                const hasSourceRowNumber = Number.isInteger(row.row_number);
                if (hasSourceRowNumber && rows.length === 10 && index === 5 && Number(rows[rows.length - 1].row_number) > 10) {
                    body.push(`<tr class="preview-ellipsis"><td>…</td>${data.columns.map(() => '<td>…</td>').join('')}</tr>`);
                }
                const rowNumber = hasSourceRowNumber ? row.row_number : index + 1;
                const values = row.values || row;
                body.push(`<tr${index === rows.length - 1 ? ` id="preview-${side}-last-row"` : ''}><td>${rowNumber}</td>${data.columns.map(column => {
                    const value = StudyCharts.previewCellValue(column, values[column]);
                    return `<td>${StudyCharts.escape(value == null ? '—' : typeof value === 'number' ? StudyCharts.format(value, '', 4) : value)}</td>`;
                }).join('')}</tr>`);
            });
            table.querySelector('tbody').innerHTML = body.join('');
            const lastRowNumber = rows.length ? (Number.isInteger(rows[rows.length - 1].row_number) ? rows[rows.length - 1].row_number : rows.length) : 0;
            const lastButton = document.querySelector(`[data-last-row="${side}"]`);
            lastButton.hidden = lastRowNumber !== Number(data[`${side}_rows`]);
        }
    }

    const baselineFeaturePages = {mean: 0, variance: 0, correlation: 0};
    function renderBaselineFeatureCharts() {
        const section = $('baseline-feature-charts');
        const comparison = mode === 'comparison';
        const rows = payload?.baseline_feature_details || [];
        section.hidden = !comparison || rows.length === 0;
        if (section.hidden) return;
        const model = $('baseline-feature-model').value;
        const grid = $('baseline-feature-chart-grid');
        grid.replaceChildren();
        for (const [id, title, metricName, unit] of [
            ['mean', 'Mean by feature', 'Mean', 'Mean'],
            ['variance', 'Population variance by feature', 'Variance', 'Population variance'],
            ['correlation', 'Correlation by feature pair', 'Correlation', 'Pearson correlation'],
        ]) {
            const selected = rows.filter(row => row.model === model && row.metric === metricName);
            if (!selected.length) continue;
            const data = {
                labels: selected.map(row => row.feature),
                real: selected.map(row => row.real),
                synthetic: selected.map(row => row.synthetic),
                real_rows: selected[0].real_rows,
                synthetic_rows: selected[0].synthetic_rows,
                unit,
            };
            const metric = {id, title, unit};
            const pageCount = Math.max(1, Math.ceil(data.labels.length / 3));
            baselineFeaturePages[id] = Math.min(baselineFeaturePages[id] || 0, pageCount - 1);
            const page = baselineFeaturePages[id];
            const card = document.createElement('article');
            card.className = 'chart-card paired-card';
            card.innerHTML = `<div class="card-head"><div><h3>${StudyCharts.escape(title)}</h3><p>${StudyCharts.escape(unit)} | Real Data vs ${StudyCharts.escape(model)}</p></div><div class="download-buttons"><button data-baseline-export="png">↓ PNG</button><button data-baseline-export="svg">↓ SVG</button></div></div><div class="plot">${StudyCharts.pairedSVG(metric, data, page)}</div>`;
            if (pageCount > 1) {
                const paging = document.createElement('div');
                paging.className = 'feature-paging';
                paging.innerHTML = `<button ${page === 0 ? 'disabled' : ''}>Previous</button><span>Page ${page + 1} of ${pageCount}</span><button ${page + 1 >= pageCount ? 'disabled' : ''}>Next</button>`;
                paging.children[0].addEventListener('click', () => { baselineFeaturePages[id]--; renderBaselineFeatureCharts(); });
                paging.children[2].addEventListener('click', () => { baselineFeaturePages[id]++; renderBaselineFeatureCharts(); });
                card.append(paging);
            }
            card.querySelectorAll('[data-baseline-export]').forEach(button => button.addEventListener('click', async () => {
                button.disabled = true;
                try {
                    const extension = button.dataset.baselineExport;
                    const markup = StudyCharts.pairedSVG(metric, data, page);
                    await StudyCharts.saveDownload(extension === 'png' ? StudyCharts.pngData(markup) : markup, extension, `baseline-${id}-${model.toLowerCase().replace(/\s+/g, '-')}-page-${page + 1}`);
                } catch (_) { setStatus('The per-feature baseline chart could not be downloaded. Try SVG.', true); }
                finally { button.disabled = false; }
            }));
            grid.append(card);
        }
    }

    function render() {
        const comparison = mode === 'comparison';
        $('eyebrow').textContent = comparison ? 'OBJECTIVE 3 · BASELINE COMPARISON' : 'OBJECTIVE 2 · MODEL EVALUATION';
        $('view-title').textContent = comparison ? 'How does the hybrid compare?' : 'How does the hybrid perform?';
        $('view-description').textContent = comparison ? 'Hybrid VAE–CTGAN alongside standard VAE, GAN, and CTGAN. One metric per graph, with consistent model colors.' : 'Statistical fidelity, diversity, machine learning usability, and computational performance.';
        if (!payload) return;
        const evaluation = $('hybrid-evaluation');
        evaluation.hidden = comparison;
        renderDatasetPreview();
        $('evaluation-cards').innerHTML = StudyCharts.evaluationCards(payload.evaluation_cards).map(card => `<div class="evaluation-card"><span>${StudyCharts.escape(card.label)}</span><strong>${StudyCharts.format(card.value, card.unit, card.label === 'Correlation Similarity' ? 3 : undefined)}</strong></div>`).join('');
        const featureSection = $('baseline-feature-details');
        const featureRows = payload.baseline_feature_details || [];
        featureSection.hidden = !comparison || featureRows.length === 0;
        for (const id of ['download-baseline-feature-csv', 'download-baseline-feature-png', 'download-baseline-feature-svg']) {
            $(id).disabled = featureRows.length === 0;
        }
        if (!featureSection.hidden) {
            featureSection.querySelector('thead').innerHTML = '<tr><th>Model</th><th>Metric</th><th>Feature / pair</th><th>Real value</th><th>Synthetic value</th><th>Similarity</th></tr>';
            featureSection.querySelector('tbody').innerHTML = featureRows.map(row => `<tr><td>${StudyCharts.escape(row.model)}</td><td>${StudyCharts.escape(row.metric)}</td><td>${StudyCharts.escape(row.feature)}</td><td>${StudyCharts.format(row.real, '', 4)}</td><td>${StudyCharts.format(row.synthetic, '', 4)}</td><td>${StudyCharts.format(row.similarity, '%', 2)}</td></tr>`).join('');
        }
        renderBaselineFeatureCharts();
        document.querySelectorAll('[data-evaluation-export]').forEach(button => { button.disabled = StudyCharts.evaluationCards(payload.evaluation_cards).length === 0; });
        const names = comparison ? payload.models : [payload.models[0]];
        const count = payload.metrics.reduce((total, metric) => total + names.filter(name => StudyCharts.valid(comparison ? metric.comparison[name] : metric.hybrid)).length, 0);
        $('summary-model-label').textContent = comparison ? 'Models compared' : 'Model evaluated';
        $('summary-model').textContent = comparison ? 'Hybrid + 3 baselines' : 'Hybrid VAE–CTGAN';
        $('summary-count').textContent = `${count} / ${payload.metrics.length * names.length}`;
        $('summary-rows-label').textContent = comparison ? 'Comparison snapshot' : 'Real TSTR test rows';
        $('summary-rows').textContent = comparison ? (payload.has_comparison ? 'Available' : 'Not ready') : (payload.test_rows ?? 'Not recorded');
        const status = payload.comparison_status;
        if (comparison && !payload.has_comparison) setStatus(status.error || status.message || 'Baseline results are not ready.', status.status === 'failed');
        else if (!comparison && !payload.has_hybrid) setStatus('No hybrid evaluation saved yet. Generate and evaluate data in the training studio.');
        else setStatus(comparison ? 'Saved comparison loaded. PNG exports use a white background at 3× resolution; SVG stays sharp at any size.' : 'Saved hybrid evaluation loaded. Choose a category or download any graph below.');
        const charts = $('charts'); charts.replaceChildren();
        groups.forEach((group, index) => {
            if (filter !== 'all' && filter !== group) return;
            let metrics = visible().filter(metric => metric.section === group);
            if (!comparison && group === 'Statistical fidelity' && payload.numeric_charts?.heatmaps) {
                metrics = metrics.filter(metric => metric.id !== 'correlation');
                for (const source of ['real','synthetic']) metrics.push({id:`${source}-correlation`, title:`${source === 'real' ? 'Real' : 'Synthetic'} correlation`,kind:'heatmap',source,section:group,unit:'Pearson r',reasons:{},note:'Numeric feature correlations. Both heatmaps use -1 to +1 limits. Real: blue to gray; synthetic: blue to red.',description:source === 'real' ? 'Numerical relationships in the original dataset.' : 'Numerical relationships in the generated dataset.'});
            }
            if (!comparison && group === 'Diversity' && payload.numeric_charts?.diversity) {
                metrics = [{id:'nnd-histogram',title:'NND distribution (histogram)',kind:'histogram',description:'Distances from synthetic rows to their nearest real-data neighbors.'},
                    {id:'nnd-boxplot',title:'NND spread (boxplot)',kind:'boxplot',description:'Diversity spread with median, quartiles, whiskers and outliers.'}].map(metric=>({...metric,section:group,unit:'distance',reasons:{},note:payload.numeric_charts.diversity.note}));
            }
            if (!comparison && group === 'Usability') {
                const findScore = id => metrics.find(metric => metric.id === id)?.hybrid ?? null;
                metrics = [{
                    id:'tstr-trtr-metrics', title:'TSTR and TRTR score comparison', unit:'%', section:group,
                    kind:'utility-comparison', description:'Grouped comparison of all four measured classification scores.',
                    note:'TSTR trains on synthetic data; TRTR trains on real data. Both are tested on the same held-out real rows.',
                    items:[
                        {trtr:findScore('trtr-accuracy'),tstr:findScore('accuracy')},
                        {trtr:findScore('trtr-precision'),tstr:findScore('precision')},
                        {trtr:findScore('trtr-recall'),tstr:findScore('recall')},
                        {trtr:findScore('trtr-f1'),tstr:findScore('f1')}
                    ]
                }];
            } else if (group === 'Usability') metrics = metrics.map(metric=>({...metric,kind:'utility',description:`Measured ${metric.id.startsWith('trtr-') ? 'TRTR' : 'TSTR'} classification score (%) on held-out real data.`}));
            if (!metrics.length) return;
            const section = document.createElement('section');
            section.classList.toggle('hybrid-section', !comparison);
            section.innerHTML = `<div class="section-heading"><h2><small>${comparison ? 3 : 2}.${index+1}</small>${group}</h2><span>${subtitles[index]}</span></div><div class="chart-grid"></div>`;
            if (!comparison && group === 'Computational performance') {
                const performance = $('performance-template').content.firstElementChild.cloneNode(true);
                for (const [id,unit] of [['execution','s'],['latency','ms/row'],['memory','MB']]) {
                    const value = payload.metrics.find(metric => metric.id === id)?.hybrid;
                    performance.querySelector(`#perf-${id}`).textContent = StudyCharts.valid(value) ? `${value.toFixed(1)} ${unit}` : 'Not available';
                }
                performance.querySelectorAll('[data-performance-export]').forEach(button => {
                    button.disabled = !metrics.some(metric => StudyCharts.valid(metric.hybrid));
                    button.addEventListener('click', async () => {
                        button.disabled = true;
                        try {
                            const extension = button.dataset.performanceExport;
                            const markup = StudyCharts.performanceSVG(payload.metrics);
                            await StudyCharts.saveDownload(extension === 'png' ? StudyCharts.pngData(markup) : markup, extension, 'system-performance');
                        } catch (_) { setStatus('The performance card could not be downloaded. Try SVG.', true); }
                        finally { button.disabled = false; }
                    });
                });
                section.querySelector('.chart-grid').replaceWith(performance);
                charts.append(section);
                return;
            }
            metrics.forEach(metric => {
                const card = document.createElement('article'); card.className = 'chart-card';
                card.classList.toggle('synthetic-heatmap', metric.kind === 'heatmap' && metric.source === 'synthetic');
                const paired = !comparison && payload.numeric_charts?.available ? payload.numeric_charts.charts[metric.id] : null;
                const hasValue = metric.kind && metric.kind !== 'utility' ? true : paired ? [...paired.real, ...paired.synthetic].some(StudyCharts.valid) : names.some(name => StudyCharts.valid(comparison ? metric.comparison[name] : metric.hybrid));
                card.classList.toggle('paired-card', !!paired);
                const unavailable = comparison ? Object.entries(metric.reasons).map(([name, reason]) => `${name}: ${reason}`).join(' ') : '';
                card.innerHTML = `<div class="card-head"><div><h3>${StudyCharts.escape(metric.title)}</h3><p>${StudyCharts.escape(paired ? paired.unit : metric.unit)} | ${comparison ? 'Four-model comparison' : paired ? 'Real Data vs Synthetic Data' : 'Hybrid VAE-CTGAN'}</p></div><div class="download-buttons"><button data-export="png" ${hasValue ? '' : 'disabled'} aria-label="Download ${StudyCharts.escape(metric.title)} as PNG">↓ PNG</button><button data-export="svg" ${hasValue ? '' : 'disabled'} aria-label="Download ${StudyCharts.escape(metric.title)} as SVG">↓ SVG</button></div></div><div class="plot">${chartMarkup(metric)}</div><p class="card-note">${StudyCharts.escape(unavailable || (paired ? 'Blue = real data. Orange = synthetic data. Values come from the current saved datasets; similarity scores appear in the cards above.' : metric.note))}</p>`;
                if (paired && paired.labels.length > 3) {
                    const page = Math.min(featurePages[metric.id] || 0, Math.ceil(paired.labels.length/3)-1);
                    featurePages[metric.id] = page;
                    const paging = document.createElement('div'); paging.className = 'feature-paging';
                    paging.innerHTML = `<button ${page === 0 ? 'disabled' : ''} aria-label="Previous ${metric.id} features">Previous</button><span>Features ${page*3+1}-${Math.min(page*3+3,paired.labels.length)} of ${paired.labels.length}</span><button ${page*3+3 >= paired.labels.length ? 'disabled' : ''} aria-label="Next ${metric.id} features">Next</button>`;
                    const buttons = paging.querySelectorAll('button');
                    buttons[0].addEventListener('click', () => {featurePages[metric.id] = page-1; render();});
                    buttons[1].addEventListener('click', () => {featurePages[metric.id] = page+1; render();});
                    card.append(paging);
                }
                card.querySelectorAll('[data-export]').forEach(button => button.addEventListener('click', async () => {
                    button.disabled = true;
                    try { await exportChart(metric, button.dataset.export); }
                    catch (_) { setStatus('The graph could not be downloaded. Try SVG or use Print / PDF.', true); }
                    finally { button.disabled = false; }
                }));
                section.querySelector('.chart-grid').append(card);
            });
            charts.append(section);
        });
        $('results-table').querySelector('thead').innerHTML = `<tr><th scope="col">Metric</th>${names.map(name => `<th scope="col">${StudyCharts.escape(name)}</th>`).join('')}<th scope="col">Unit</th></tr>`;
        $('results-table').querySelector('tbody').innerHTML = visible().map(metric => `<tr><td>${StudyCharts.escape(metric.title)}</td>${names.map(name => `<td>${StudyCharts.format(comparison ? metric.comparison[name] : metric.hybrid, metric.unit, metric.id === 'correlation' ? 3 : undefined)}</td>`).join('')}<td>${StudyCharts.escape(metric.unit)}</td></tr>`).join('');
        const notes = ['Metric cards show saved evaluation scores. Grouped bars compare TSTR and TRTR for Accuracy, Precision, Recall, and F1-score. Grouped bars also show real and synthetic means and variances. Correlation heatmaps use blue-to-gray for real data and blue-to-red for synthetic data, each from -1 to +1. NND charts show descriptive numeric distances.', 'Unavailable measurements remain blank in CSV exports. A measured zero is retained as zero.', ...payload.warnings];
        if (!comparison && payload.numeric_charts && !payload.numeric_charts.available) notes.push(payload.numeric_charts.reason);
        if (comparison && StudyCharts.valid(payload.reference.Accuracy)) notes.push(`Real-data reference (TRTR) accuracy: ${StudyCharts.format(payload.reference.Accuracy, '%')}. This is a classifier trained on real data, separate from the four generator models.`);
        if (comparison) {
            const counts = Object.entries(payload.comparison_sample_counts).map(([name, count]) => `${name}: ${count ?? 'not recorded'}`);
            if (counts.length) notes.push('Generated row counts for runtime measurements — ' + counts.join('; ') + '.');
        }
        $('notes-list').replaceChildren(...notes.map(text => { const li = document.createElement('li'); li.textContent = text; return li; }));
        $('source-line').textContent = 'Report source: ' + source();
        $('download-data').disabled = count === 0;
        document.querySelectorAll('[data-table-export]').forEach(button => { button.disabled = visible().length === 0; });
    }
    async function refresh() {
        if (busy) return;
        busy = true; clearTimeout(timer); $('refresh').disabled = true;
        try {
            const response = await fetch('/api/study-results', {cache: 'no-store', signal: AbortSignal.timeout(15000)});
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || 'Cannot load saved results.');
            payload = data; render();
            if (payload.comparison_status.status === 'running' && !payload.has_comparison) timer = setTimeout(refresh, 15000);
        } catch (error) {
            setStatus(`${error.message || 'The results server is unavailable.'}${payload ? ' Previously loaded graphs remain visible.' : ''} Use Refresh results to retry.`, true);
        } finally { busy = false; $('refresh').disabled = false; }
    }
    document.querySelectorAll('[data-view]').forEach(button => button.addEventListener('click', async () => {
        mode = button.dataset.view;
        document.querySelectorAll('[data-view]').forEach(item => { const active = item === button; item.classList.toggle('active', active); item.setAttribute('aria-pressed', String(active)); });
        render();
    }));
    $('baseline-feature-model').addEventListener('change', () => {
        for (const key of Object.keys(baselineFeaturePages)) baselineFeaturePages[key] = 0;
        renderBaselineFeatureCharts();
    });
    $('preview-model').addEventListener('change', renderDatasetPreview);
    document.querySelectorAll('[data-last-row]').forEach(button => button.addEventListener('click', () => {
        const row = $(`preview-${button.dataset.lastRow}-last-row`);
        if (!row) return;
        row.scrollIntoView({behavior: 'smooth', block: 'center'});
        row.classList.add('preview-last-row');
        setTimeout(() => row.classList.remove('preview-last-row'), 2200);
    }));
    document.querySelectorAll('[data-download-dataset]').forEach(button => button.addEventListener('click', async () => {
        const model = $('preview-model').value;
        const side = button.dataset.downloadDataset;
        if (!model || !['real', 'synthetic'].includes(side)) return;
        const query = new URLSearchParams({model, side});
        button.disabled = true;
        try {
            let response = await fetch(`/api/study-results/download-dataset?${query.toString()}`, {cache:'no-store'});
            if (!response.ok && side === 'synthetic' && model === 'Hybrid VAE-CTGAN') {
                response = await fetch('/api/download', {cache:'no-store'});
            }
            if (!response.ok) {
                let message = 'The full dataset download route is unavailable. Restart the backend and refresh this page.';
                try { message = (await response.json()).error || message; } catch (_) {}
                throw new Error(message);
            }
            const blob = await response.blob();
            const filename = `${side}-${model.toLowerCase().replace(/[^a-z0-9]+/g,'-')}-dataset.csv`;
            download(blob, filename);
        } catch (error) {
            setStatus(error.message || 'The dataset could not be downloaded.', true);
        } finally { button.disabled = false; }
    }));
    document.querySelectorAll('[data-download-preview-image]').forEach(button => button.addEventListener('click', async () => {
        const model = $('preview-model').value;
        const side = button.dataset.downloadPreviewImage;
        const data = payload?.data_previews?.[model];
        if (!data || !['real', 'synthetic'].includes(side)) return;
        button.disabled = true;
        try {
            const markup = StudyCharts.previewTableSVG(data, side);
            const name = `${side}-${model.toLowerCase().replace(/[^a-z0-9]+/g, '-')}-data-preview`;
            StudyCharts.submitDownload(StudyCharts.pngData(markup), 'png', name);
        } catch (error) {
            setStatus(error.message || 'The data preview image could not be downloaded. Try the full CSV instead.', true);
        } finally { button.disabled = false; }
    }));
    document.querySelectorAll('[data-filter]').forEach(button => button.addEventListener('click', async () => {
        filter = button.dataset.filter;
        document.querySelectorAll('[data-filter]').forEach(item => { const active = item === button; item.classList.toggle('selected', active); item.setAttribute('aria-pressed', String(active)); });
        render();
    }));
    document.addEventListener('graph-download-error', event => setStatus(event.detail, true));
    document.addEventListener('graph-save-fallback', event => setStatus(event.detail || 'This browser cannot open a Save As dialog. The file uses your browser download location. Open this page in Chrome or Edge to choose a folder, or enable Ask where to save each file in browser download settings.'));
    $('refresh').addEventListener('click', refresh);
    $('print').addEventListener('click', () => window.print());
    document.querySelectorAll('[data-evaluation-export]').forEach(button => button.addEventListener('click', async () => {
        if (!payload) return;
        button.disabled = true;
        try {
            const extension = button.dataset.evaluationExport;
            const markup = StudyCharts.evaluationSVG(payload.evaluation_cards);
            await StudyCharts.saveDownload(extension === 'png' ? StudyCharts.pngData(markup) : markup, extension, 'evaluation-metric-cards');
        } catch (_) { setStatus('The metric cards could not be downloaded. Try SVG.', true); }
        finally { button.disabled = false; }
    }));
    document.querySelectorAll('[data-table-export]').forEach(button => button.addEventListener('click', async () => {
        if (!payload) return;
        button.disabled = true;
        try {
            const extension = button.dataset.tableExport;
            const markup = StudyCharts.tableSVG(visible(), payload.models, mode);
            await StudyCharts.saveDownload(extension === 'png' ? StudyCharts.pngData(markup) : markup, extension, `metric-values-${mode}-${filter}`);
        } catch (_) { setStatus('The table could not be downloaded. Try SVG.', true); }
        finally { button.disabled = false; }
    }));
    $('download-data').addEventListener('click', () => {
        if (payload) download(new Blob([StudyCharts.csv(visible(), payload.models, mode, source())], {type: 'text/csv;charset=utf-8'}), `objective-${mode === 'hybrid' ? 2 : 3}-results.csv`);
    });
    $('download-baseline-feature-csv').addEventListener('click', () => {
        const rows = payload?.baseline_feature_details || [];
        if (!rows.length) return;
        const columns = ['model', 'metric', 'feature', 'real', 'synthetic', 'similarity'];
        const cell = value => {
            let text = value == null ? '' : String(value);
            if (/^[=+@\-]/.test(text)) text = "'" + text;
            return '"' + text.replace(/"/g, '""') + '"';
        };
        const csv = '\ufeff' + [columns, ...rows.map(row => columns.map(column => row[column]))]
            .map(row => row.map(cell).join(',')).join('\r\n');
        download(new Blob([csv], {type: 'text/csv;charset=utf-8'}), 'baseline-per-feature-statistics.csv');
    });
    for (const [extension,id] of [['png','download-baseline-feature-png'],['svg','download-baseline-feature-svg']]) {
        $(id).addEventListener('click', async buttonEvent => {
            const rows = payload?.baseline_feature_details || [];
            if (!rows.length) return;
            const button = buttonEvent.currentTarget;
            button.disabled = true;
            try {
                const markup = StudyCharts.baselineFeatureTableSVG(rows);
                await StudyCharts.saveDownload(
                    extension === 'png' ? StudyCharts.pngData(markup) : markup,
                    extension,
                    'baseline-per-feature-statistics',
                );
            } catch (_) { setStatus('The per-feature statistics image could not be downloaded. Try SVG.', true); }
            finally { button.disabled = false; }
        });
    }
    if (window.location.port !== '5001') $('studio-link').href = '/';
    refresh();
}
