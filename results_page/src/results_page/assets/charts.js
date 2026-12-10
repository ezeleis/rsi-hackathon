(function () {
  'use strict';

  var holder = document.getElementById('chart-data');
  if (!holder) { return; }
  var CHARTS = JSON.parse(holder.textContent).charts || [];

  // The SVG namespace is read from a parsed element, so the page text holds no web address.
  var probe = document.createElement('div');
  probe.innerHTML = '<svg></svg>';
  var NS = probe.firstChild.namespaceURI;

  var COLORS = ['#1d4f7c', '#a83c14', '#2c7a57', '#7a4c9f', '#8a6a00', '#0e7c86', '#a03a6e', '#4d5562'];
  var INK = '#15181d';
  var RULE = '#d6d9df';
  var BAR = '#727a87';
  var ACCENT = '#a83c14';
  var tip = document.getElementById('tooltip');

  function ok(v) { return typeof v === 'number' && isFinite(v); }

  function svg(name, attrs, parent, text) {
    var node = document.createElementNS(NS, name);
    for (var key in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, key)) { node.setAttribute(key, attrs[key]); }
    }
    if (text !== null && text !== void 0) { node.textContent = String(text); }
    if (parent) { parent.appendChild(node); }
    return node;
  }

  function html(name, className, parent, text) {
    var node = document.createElement(name);
    if (className) { node.className = className; }
    if (text !== null && text !== void 0) { node.textContent = String(text); }
    if (parent) { parent.appendChild(node); }
    return node;
  }

  function fixed(v, digits) {
    var text = v.toFixed(digits);
    return parseFloat(text) === 0 ? text.replace('-', '') : text;
  }

  // Exact value for tooltips and labels.
  function value(v, chart) {
    if (!ok(v)) { return 'n/a'; }
    if (chart.percent) { return fixed(v * 100, 1).replace(/\.0$/, '') + '%'; }
    return fixed(v, chart.digits);
  }

  function withInterval(v, lo, hi, chart) {
    var text = value(v, chart);
    if (ok(v) && ok(lo) && ok(hi)) { text += '  (' + value(lo, chart) + ' to ' + value(hi, chart) + ')'; }
    return text;
  }

  function tickText(v, step, chart) {
    if (chart.percent) { return fixed(v * 100, step < 0.01 ? 1 : 0) + '%'; }
    return fixed(v, step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3);
  }

  function scale(values, chart, includeZero) {
    var lo = Infinity, hi = -Infinity, i;
    for (i = 0; i < values.length; i += 1) {
      if (ok(values[i])) { lo = Math.min(lo, values[i]); hi = Math.max(hi, values[i]); }
    }
    if (lo === Infinity) { lo = 0; hi = 1; }
    if (includeZero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    if (ok(chart.yMin)) { lo = Math.min(lo, chart.yMin); }
    if (ok(chart.yMax)) { hi = Math.max(hi, chart.yMax); }
    if (hi === lo) { hi = lo + 1; lo = lo - (includeZero || lo === 0 ? 0 : 1); }
    var raw = (hi - lo) / 5;
    var mag = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10));
    var norm = raw / mag;
    var step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    var bottom = ok(chart.yMin) && chart.yMin <= lo ? chart.yMin : Math.floor(lo / step + 1e-9) * step;
    var top = ok(chart.yMax) && chart.yMax >= hi ? chart.yMax : Math.ceil(hi / step - 1e-9) * step;
    var ticks = [];
    for (var t = Math.ceil(bottom / step - 1e-9) * step; t <= top + step * 1e-6; t += step) {
      ticks.push(Math.abs(t) < step * 1e-6 ? 0 : t);
    }
    return { lo: bottom, hi: top, step: step, ticks: ticks };
  }

  function showTip(head, rows, more, clientX, clientY) {
    if (!tip) { return; }
    while (tip.firstChild) { tip.removeChild(tip.firstChild); }
    html('div', 'tip-head', tip, head);
    rows.forEach(function (row) {
      var line = html('div', 'tip-row', tip);
      if (row.color) {
        var dot = html('span', 'tip-dot', line);
        dot.style.background = row.color;
      }
      html('span', '', line, row.text);
    });
    if (more) { html('div', 'tip-more', tip, more); }
    tip.hidden = false;
    var box = tip.getBoundingClientRect();
    var left = clientX + 14;
    if (left + box.width > window.innerWidth - 8) { left = clientX - box.width - 14; }
    var top = clientY + 14;
    if (top + box.height > window.innerHeight - 8) { top = clientY - box.height - 14; }
    tip.style.left = Math.max(8, left) + 'px';
    tip.style.top = Math.max(8, top) + 'px';
  }

  function hideTip() { if (tip) { tip.hidden = true; } }

  // The y-axis label sits above the plot, left; the fake-data stamp sits right, on a second row when both do not fit.
  function frame(plot, chart, bodyHeight, margin, minWidth) {
    while (plot.firstChild) { plot.removeChild(plot.firstChild); }
    var width = Math.max(plot.clientWidth || 520, minWidth);
    var stamp = chart.stamp ? String(chart.stamp) : '';
    var scrolls = width > (plot.clientWidth || width) + 1;  // wider than its box: the box scrolls sideways
    var twoRows = stamp && (scrolls || String(chart.yLabel).length * 6.6 + stamp.length * 7.6 + 24 > width);
    margin.top = (twoRows ? 40 : 25) + (margin.gap || 0);
    var height = bodyHeight + margin.top + margin.bottom;
    var root = svg('svg', {
      width: width, height: height, viewBox: '0 0 ' + width + ' ' + height, role: 'img',
      'aria-label': chart.title + '. The numbers are in the table below the chart.'
    }, plot);
    svg('text', { x: 0, y: 12, 'class': 'axis-label' }, root, chart.yLabel);
    if (stamp) {
      svg('text', {
        x: scrolls ? 0 : width - 2, y: twoRows ? 27 : 12, 'text-anchor': scrolls ? 'start' : 'end', 'class': 'stamp'
      }, root, stamp);
    }
    return {
      root: root, width: width, height: height, padTop: 0, padBottom: 0,
      left: margin.left, top: margin.top,
      plotWidth: width - margin.left - margin.right,
      plotHeight: height - margin.top - margin.bottom
    };
  }

  function yAxis(f, sc, chart) {
    var y = function (v) {
      return f.top + f.padTop + (f.plotHeight - f.padTop - f.padBottom) * (1 - (v - sc.lo) / (sc.hi - sc.lo));
    };
    sc.ticks.forEach(function (t) {
      var zero = t === 0 && sc.lo < 0;
      svg('line', {
        x1: f.left, x2: f.left + f.plotWidth, y1: y(t), y2: y(t),
        stroke: zero ? INK : RULE, 'stroke-width': 1
      }, f.root);
      svg('text', { x: f.left - 8, y: y(t) + 4, 'text-anchor': 'end' }, f.root, tickText(t, sc.step, chart));
    });
    return y;
  }

  // Runs of consecutive indexes for which test(i) holds.
  function runs(length, test) {
    var out = [], current = null;
    for (var i = 0; i < length; i += 1) {
      if (test(i)) {
        if (!current) { current = []; out.push(current); }
        current.push(i);
      } else {
        current = null;
      }
    }
    return out;
  }

  function drawLine(figure, chart, state) {
    var legend = figure.querySelector('.legend');
    var plot = figure.querySelector('.plot');
    while (legend.firstChild) { legend.removeChild(legend.firstChild); }
    chart.series.forEach(function (s, i) {
      var key = html('button', 'key', legend);
      key.type = 'button';
      key.setAttribute('aria-pressed', state.hidden[i] ? 'false' : 'true');
      key.title = 'Hide or show this line';
      var sample = svg('svg', { width: 26, height: 10, 'aria-hidden': 'true' }, key);
      svg('line', {
        x1: 1, x2: 25, y1: 5, y2: 5, stroke: COLORS[i % COLORS.length], 'stroke-width': 2.5,
        'stroke-dasharray': s.dash ? '5 3' : ''
      }, sample);
      html('span', '', key, s.name);
      key.addEventListener('click', function () {
        state.hidden[i] = !state.hidden[i];
        drawLine(figure, chart, state);
      });
    });

    var f = frame(plot, chart, 220, { left: 46, right: 14, gap: 6, bottom: 44 }, 300);
    var values = [];
    chart.series.forEach(function (s, i) {
      if (!state.hidden[i]) { values = values.concat(s.y, s.lo, s.hi); }
    });
    var sc = scale(values, chart, false);
    var y = yAxis(f, sc, chart);
    var n = chart.x.length;
    var pad = 12;
    var x = function (i) {
      return n === 1 ? f.left + f.plotWidth / 2 : f.left + pad + i * (f.plotWidth - 2 * pad) / (n - 1);
    };
    var every = Math.ceil(n / Math.max(1, Math.floor(f.plotWidth / 34)));
    chart.x.forEach(function (label, i) {
      if (i % every === 0) {
        svg('text', { x: x(i), y: f.top + f.plotHeight + 16, 'text-anchor': 'middle' }, f.root, label);
      }
    });
    svg('text', {
      x: f.left + f.plotWidth / 2, y: f.height - 6, 'text-anchor': 'middle', 'class': 'axis-label'
    }, f.root, chart.xLabel);

    chart.series.forEach(function (s, i) {
      if (state.hidden[i]) { return; }
      var color = COLORS[i % COLORS.length];
      runs(n, function (k) { return ok(s.lo[k]) && ok(s.hi[k]); }).forEach(function (run) {
        if (run.length === 1) {
          svg('line', {
            x1: x(run[0]), x2: x(run[0]), y1: y(s.lo[run[0]]), y2: y(s.hi[run[0]]),
            stroke: color, 'stroke-width': 5, 'stroke-opacity': 0.18
          }, f.root);
          return;
        }
        var points = run.map(function (k) { return x(k) + ',' + y(s.hi[k]); })
          .concat(run.slice().reverse().map(function (k) { return x(k) + ',' + y(s.lo[k]); }));
        svg('polygon', { points: points.join(' '), fill: color, 'fill-opacity': 0.11, stroke: 'none' }, f.root);
      });
    });
    chart.series.forEach(function (s, i) {
      if (state.hidden[i]) { return; }
      var color = COLORS[i % COLORS.length];
      runs(n, function (k) { return ok(s.y[k]); }).forEach(function (run) {
        if (run.length > 1) {
          svg('path', {
            d: run.map(function (k, j) { return (j ? 'L' : 'M') + x(k) + ' ' + y(s.y[k]); }).join(' '),
            fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round',
            'stroke-dasharray': s.dash ? '6 4' : ''
          }, f.root);
        }
        run.forEach(function (k) {
          svg('circle', { cx: x(k), cy: y(s.y[k]), r: 2.8, fill: color, stroke: '#fff', 'stroke-width': 1 }, f.root);
        });
      });
    });

    var guide = svg('line', {
      y1: f.top, y2: f.top + f.plotHeight, stroke: INK, 'stroke-width': 1, 'stroke-dasharray': '2 3',
      visibility: 'hidden'
    }, f.root);
    var marks = svg('g', {}, f.root);
    var current = -1;

    function point(index, clientX, clientY) {
      current = index;
      guide.setAttribute('x1', x(index));
      guide.setAttribute('x2', x(index));
      guide.setAttribute('visibility', 'visible');
      while (marks.firstChild) { marks.removeChild(marks.firstChild); }
      var rows = [];
      chart.series.forEach(function (s, i) {
        if (state.hidden[i]) { return; }
        var color = COLORS[i % COLORS.length];
        if (ok(s.y[index])) {
          svg('circle', { cx: x(index), cy: y(s.y[index]), r: 4.5, fill: color, stroke: '#fff', 'stroke-width': 1.5 }, marks);
        }
        rows.push({ color: color, text: s.name + ': ' + withInterval(s.y[index], s.lo[index], s.hi[index], chart) });
      });
      if (clientX === null) {
        var box = f.root.getBoundingClientRect();
        clientX = box.left + x(index) * (box.width / f.width);
        clientY = box.top + f.top;
      }
      showTip(chart.xLabel + ': ' + chart.x[index], rows, null, clientX, clientY);
    }

    function clear() {
      current = -1;
      guide.setAttribute('visibility', 'hidden');
      while (marks.firstChild) { marks.removeChild(marks.firstChild); }
      hideTip();
    }

    var hit = svg('rect', {
      x: f.left, y: f.top, width: f.plotWidth, height: f.plotHeight, fill: '#fff', 'fill-opacity': 0
    }, f.root);
    hit.addEventListener('pointermove', function (event) {
      var box = f.root.getBoundingClientRect();
      var px = (event.clientX - box.left) * (f.width / box.width);
      var best = 0;
      for (var i = 1; i < n; i += 1) {
        if (Math.abs(x(i) - px) < Math.abs(x(best) - px)) { best = i; }
      }
      point(best, event.clientX, event.clientY);
    });
    hit.addEventListener('pointerleave', clear);
    f.root.setAttribute('tabindex', '0');
    f.root.addEventListener('keydown', function (event) {
      if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') { return; }
      event.preventDefault();
      var next = current < 0 ? 0 : current + (event.key === 'ArrowRight' ? 1 : -1);
      point(Math.max(0, Math.min(n - 1, next)), null, null);
    });
    f.root.addEventListener('blur', clear);
  }

  function wrap(label, maxChars) {
    var lines = [];
    String(label).split('\n').forEach(function (part) {
      var line = '';
      part.split(' ').forEach(function (word) {
        if (line && (line + ' ' + word).length > maxChars) { lines.push(line); line = word; }
        else { line = line ? line + ' ' + word : word; }
      });
      lines.push(line);
    });
    return lines;
  }

  function drawBar(figure, chart) {
    var plot = figure.querySelector('.plot');
    var n = chart.bars.length;
    var minWidth = chart.wide ? Math.max(300, n * 68) : 300;
    var guess = Math.max(plot.clientWidth || 520, minWidth) - 60;
    var maxChars = Math.max(6, Math.floor(guess / Math.max(1, n) / 6.4));
    var labels = chart.bars.map(function (b) { return wrap(b.label, maxChars); });
    var lineCount = labels.reduce(function (m, l) { return Math.max(m, l.length); }, 1);
    var f = frame(plot, chart, 220, { left: 46, right: 14, gap: 2, bottom: 12 + lineCount * 14 }, minWidth);
    var values = [];
    chart.bars.forEach(function (b) {
      values.push(b.value, b.lo, b.hi);
      if (ok(b.value) && b.value >= 0) { f.padTop = 18; }
      if (ok(b.value) && b.value < 0) { f.padBottom = 18; }
    });
    var sc = scale(values, chart, true);
    var y = yAxis(f, sc, chart);
    var band = f.plotWidth / Math.max(1, n);
    var barWidth = Math.min(band * 0.56, 56);

    chart.bars.forEach(function (b, i) {
      var cx = f.left + band * (i + 0.5);
      var color = b.highlight ? ACCENT : BAR;
      if (ok(b.value)) {
        var y0 = y(0), y1 = y(b.value);
        svg('rect', {
          x: cx - barWidth / 2, y: Math.min(y0, y1), width: barWidth, height: Math.max(1, Math.abs(y1 - y0)), fill: color
        }, f.root);
        var edge = b.value >= 0 ? Math.min(y1, ok(b.hi) ? y(b.hi) : y1) - 6 : Math.max(y1, ok(b.lo) ? y(b.lo) : y1) + 14;
        svg('text', { x: cx, y: edge, 'text-anchor': 'middle', 'class': 'value-label' }, f.root, value(b.value, chart));
      }
      if (ok(b.lo) && ok(b.hi)) {
        svg('line', { x1: cx, x2: cx, y1: y(b.lo), y2: y(b.hi), stroke: INK, 'stroke-width': 1.5 }, f.root);
        svg('line', { x1: cx - 5, x2: cx + 5, y1: y(b.lo), y2: y(b.lo), stroke: INK, 'stroke-width': 1.5 }, f.root);
        svg('line', { x1: cx - 5, x2: cx + 5, y1: y(b.hi), y2: y(b.hi), stroke: INK, 'stroke-width': 1.5 }, f.root);
      }
      var text = svg('text', { x: cx, y: f.top + f.plotHeight + 16, 'text-anchor': 'middle' }, f.root);
      labels[i].forEach(function (line, k) {
        svg('tspan', { x: cx, dy: k ? 14 : 0 }, text, line);
      });
      var hit = svg('rect', {
        x: cx - band / 2, y: f.top, width: band, height: f.height - f.top, fill: '#fff', 'fill-opacity': 0,
        tabindex: '0', role: 'img',
        'aria-label': String(b.label).replace(/\n/g, ' ') + ': ' + withInterval(b.value, b.lo, b.hi, chart)
      }, f.root);
      function show(clientX, clientY) {
        var rows = [{ color: color, text: chart.yLabel + ': ' + value(b.value, chart) }];
        if (ok(b.lo) && ok(b.hi)) {
          rows.push({ text: '95% interval: ' + value(b.lo, chart) + ' to ' + value(b.hi, chart) });
        }
        showTip(String(b.label).replace(/\n/g, ' '), rows, b.detail || null, clientX, clientY);
      }
      hit.addEventListener('pointermove', function (event) { show(event.clientX, event.clientY); });
      hit.addEventListener('pointerleave', hideTip);
      hit.addEventListener('focus', function () {
        var box = hit.getBoundingClientRect();
        show(box.left + box.width / 2, box.top + 10);
      });
      hit.addEventListener('blur', hideTip);
    });
  }

  var drawn = [];

  function drawAll() {
    drawn.forEach(function (item) {
      try {
        if (item.chart.type === 'line') { drawLine(item.figure, item.chart, item.state); }
        else { drawBar(item.figure, item.chart); }
      } catch (error) {
        var plot = item.figure.querySelector('.plot');
        while (plot.firstChild) { plot.removeChild(plot.firstChild); }
        html('p', 'chart-error', plot, 'This chart could not be drawn. Its numbers are in the table below.');
        if (window.console) { window.console.error('chart ' + item.chart.id, error); }
      }
    });
  }

  var figures = document.querySelectorAll('figure[data-chart]');
  CHARTS.forEach(function (chart) {
    for (var i = 0; i < figures.length; i += 1) {
      if (figures[i].getAttribute('data-chart') === chart.id) {
        drawn.push({ figure: figures[i], chart: chart, state: { hidden: {} } });
      }
    }
  });
  drawAll();

  var timer = null;
  var lastWidth = window.innerWidth;
  window.addEventListener('resize', function () {
    if (window.innerWidth === lastWidth) { return; }
    lastWidth = window.innerWidth;
    window.clearTimeout(timer);
    timer = window.setTimeout(function () { hideTip(); drawAll(); }, 150);
  });
}());
