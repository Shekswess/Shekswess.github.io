/*
 * Canvas charts for "Four Hours to Frontier".
 *
 * The published article draws four of its figures with Chart.js: the two
 * experiment-impact panels, the kernel-timing bars, the MoE-probe lines and the
 * final-standings scatter. The chart specs below are the article's own, read
 * from the same JSON and data-bars payloads its markup carries, so the data
 * cannot drift from the page. What differs is colour: Loka separates series and
 * categories by hue, and this site has only ink and paper, so series are
 * separated by ink tint, fill and dash instead. Tints are mixed in JavaScript
 * from the plate's resolved colours rather than read from the --impact-* custom
 * properties, because an unregistered custom property resolves to its token
 * text, not to a colour a canvas can use.
 *
 * Needs assets/js/lib/chart.umd.js (Chart.js 4.5.0, MIT) loaded first.
 */
(function () {
	if (typeof Chart === 'undefined') return;
	var plate = document.querySelector('.research-plate');
	if (!plate) return;

	function rgb(value) {
		var m = String(value).match(/-?\d+(\.\d+)?/g);
		return m && m.length >= 3 ? [+m[0], +m[1], +m[2]] : [0, 0, 0];
	}

	var style = getComputedStyle(plate);
	var INK = rgb(style.color);
	var PAPER = rgb(style.backgroundColor);
	var FAMILY = style.fontFamily;

	// Canvas pixels do not inherit theme changes. All series use neutral tints,
	// so inverting them preserves active legend selections and point focus.
	var originalInk = style.color;
	document.addEventListener('appearancechange', function () {
		var filter = style.color === originalInk ? '' : 'invert(1)';
		document.querySelectorAll('canvas[data-chart-init]').forEach(function (canvas) {
			canvas.style.filter = filter;
		});
	});

	// Mix `pct` percent ink into paper, matching the stylesheet's color-mix().
	function tint(pct, alpha) {
		var f = pct / 100;
		var c = INK.map(function (v, i) { return Math.round(v * f + PAPER[i] * (1 - f)); });
		return 'rgba(' + c.join(',') + ',' + (alpha === undefined ? 1 : alpha) + ')';
	}

	var SERIES = { blue: tint(100), teal: tint(55), gray: tint(35) };
	// The five optimization categories, in the order the legend lists them.
	var CATEGORY = {
		'#7949b5': tint(100),  // NKI kernels
		'#087d82': tint(76),   // Host memory
		'#2864c9': tint(56),   // Architecture
		'#a85817': tint(38),   // Optimizer & schedule
		'#b23d71': tint(22)    // Training data
	};

	var GRID = tint(18);
	var ZERO = tint(45);
	var MUTED = tint(62);
	var TEXT = tint(100);
	var FONT = { family: FAMILY, size: 11 };

	Chart.defaults.font.family = FAMILY;
	Chart.defaults.color = MUTED;

	function axis(title, extra) {
		var base = {
			border: { display: false },
			grid: { color: GRID },
			ticks: { font: FONT, color: MUTED }
		};
		if (title) base.title = { display: true, text: title, font: FONT, color: MUTED };
		return Object.assign(base, extra || {});
	}

	function spec(canvas) {
		var el = document.getElementById(canvas.id + '-spec');
		try { return el && el.textContent ? JSON.parse(el.textContent) : null; } catch (e) { return null; }
	}

	// 1. The kernel-timing bars and the MoE-probe lines.
	document.querySelectorAll('canvas[data-loka-chart]').forEach(function (canvas) {
		var s = spec(canvas);
		if (!s || canvas.id === 'chart-leaderboard' || canvas.dataset.chartInit) return;
		canvas.dataset.chartInit = 'true';
		var datasets = s.series.map(function (series, i) {
			var color = SERIES[series.color] || SERIES.blue;
			if (s.type === 'line') {
				return {
					label: series.label,
					data: series.data,
					borderColor: color,
					backgroundColor: color,
					borderDash: i ? [5, 4] : [],
					pointStyle: i ? 'triangle' : 'circle',
					pointRadius: 3.5,
					borderWidth: 2,
					tension: 0.25,
					fill: false
				};
			}
			return {
				label: series.label,
				data: series.data,
				backgroundColor: color,
				borderColor: color,
				borderWidth: 1,
				borderRadius: 2,
				maxBarThickness: 44
			};
		});
		new Chart(canvas, {
			type: s.type,
			data: { labels: s.labels, datasets: datasets },
			options: {
				maintainAspectRatio: false,
				animation: false,
				plugins: {
					legend: s.legend === false ? { display: false }
						: { labels: { font: FONT, color: MUTED, usePointStyle: true, boxHeight: 7 } },
					tooltip: { titleFont: FONT, bodyFont: FONT }
				},
				scales: {
					x: axis(s.xLabel),
					y: axis(s.yLabel, s.yMin === undefined ? {} : { min: s.yMin })
				}
			}
		});
	});

	// 2. The final Phase 2 leaderboard, numbered by official rank.
	var board = document.getElementById('chart-leaderboard');
	if (board && !board.dataset.chartInit) {
		var s = spec(board);
		if (s) {
			board.dataset.chartInit = 'true';
			if (board.parentElement) board.parentElement.hidden = false;
			var datasets = s.series.map(function (series) {
				var own = series.color !== 'gray';
				return {
					label: series.label,
					data: series.points,
					backgroundColor: own ? tint(100) : tint(100, 0),
					borderColor: own ? tint(100) : tint(55),
					borderWidth: own ? 1 : 1.5,
					pointRadius: own ? 5 : 4,
					pointHoverRadius: 7
				};
			});
			new Chart(board, {
				type: 'scatter',
				data: { datasets: datasets },
				options: {
					maintainAspectRatio: false,
					animation: false,
					plugins: {
						legend: { display: false },
						tooltip: {
							titleFont: FONT,
							bodyFont: FONT,
							callbacks: {
								title: function (items) { return items[0].dataset.label; },
								label: function (item) {
									return 'BPB ' + item.parsed.x.toFixed(4) + ' · CORE ' + item.parsed.y.toFixed(4);
								}
							}
						}
					},
					scales: { x: axis(s.xLabel), y: axis(s.yLabel) }
				},
				plugins: [{
					id: 'leaderboardRanks',
					afterDatasetsDraw: function (chart) {
						var ctx = chart.ctx;
						ctx.save();
						ctx.font = '600 10px ' + FAMILY;
						ctx.fillStyle = TEXT;
						ctx.textBaseline = 'middle';
						var points = chart.data.datasets.map(function (d, i) {
							return chart.getDatasetMeta(i).data[0];
						});
						points.forEach(function (point, i) {
							if (!point) return;
							var label = String(chart.data.datasets[i].data[0].rank);
							var width = ctx.measureText(label).width + 12;
							var crowded = points.some(function (other) {
								return other && other.x > point.x && other.x - point.x < width
									&& Math.abs(other.y - point.y) < 9;
							});
							ctx.textAlign = crowded ? 'right' : 'left';
							ctx.fillText(label, point.x + (crowded ? -7 : 7), point.y);
						});
						ctx.restore();
					}
				}]
			});
		}
	}

	// 3. The two experiment-impact panels, one per metric.
	var impact = document.querySelector('#experiment-impact');
	var plots = impact && impact.querySelector('.impact-plots');
	if (plots) {
		plots.hidden = false;
		var disclosure = impact.querySelector('details');
		if (disclosure) disclosure.open = false;
		impact.querySelectorAll('canvas[data-bars]').forEach(function (canvas) {
			if (canvas.dataset.chartInit) return;
			canvas.dataset.chartInit = 'true';
			var bars;
			try { bars = JSON.parse(canvas.dataset.bars); } catch (e) { return; }
			var values = bars.map(function (b) { return b.value; });
			var step = 0.02;
			var max = Math.ceil(Math.max.apply(null, values) / step) * step;
			var min = Math.floor(Math.min.apply(null, values) / 0.01) * 0.01;
			new Chart(canvas, {
				type: 'bar',
				data: {
					labels: bars.map(function (b) {
						return [b.label[0], b.bundled ? b.label[1] + ' †' : b.label[1]];
					}),
					datasets: [{
						data: values,
						backgroundColor: bars.map(function (b) { return CATEGORY[b.color] || SERIES.blue; }),
						borderColor: tint(100),
						borderWidth: 0.5,
						borderRadius: 2,
						maxBarThickness: 15
					}]
				},
				options: {
					indexAxis: 'y',
					maintainAspectRatio: false,
					animation: false,
					layout: { padding: { right: 42 } },
					plugins: {
						legend: { display: false },
						tooltip: {
							titleFont: FONT,
							bodyFont: FONT,
							callbacks: {
								label: function (item) {
									var b = bars[item.dataIndex];
									return 'Runs ' + b.runs + ' · ' + b.display;
								},
								afterLabel: function (item) { return bars[item.dataIndex].category; }
							}
						}
					},
					scales: {
						x: {
							min: min,
							max: max,
							afterBuildTicks: function (scale) {
								scale.ticks = Array.from({ length: Math.round(max / step) + 1 }, function (_, i) {
									return { value: i * step };
								});
							},
							border: { display: false },
							grid: { color: function (ctx) { return ctx.tick.value === 0 ? ZERO : GRID; } },
							ticks: {
								autoSkip: false,
								font: { family: FAMILY, size: 10 },
								color: MUTED,
								callback: function (value) { return Number(value).toFixed(2); }
							}
						},
						y: {
							border: { display: false },
							grid: { display: false },
							ticks: { autoSkip: false, font: { family: FAMILY, size: 10 }, color: TEXT }
						}
					}
				},
				plugins: [{
					id: 'impactValues',
					afterDatasetsDraw: function (chart) {
						var ctx = chart.ctx;
						ctx.save();
						ctx.font = '500 10px ' + FAMILY;
						ctx.fillStyle = TEXT;
						ctx.textBaseline = 'middle';
						chart.getDatasetMeta(0).data.forEach(function (bar, i) {
							ctx.fillText(bars[i].display, Math.max(bar.x, chart.scales.x.getPixelForValue(0)) + 4, bar.y);
						});
						ctx.restore();
					}
				}]
			});
		});
	}
})();
