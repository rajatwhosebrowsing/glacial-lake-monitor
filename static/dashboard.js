const find = (id) => document.getElementById(id);
const number = new Intl.NumberFormat('en', {maximumFractionDigits: 2});
const isNumber = (value) => typeof value === 'number' && Number.isFinite(value);

function paths(geometry) {
  if (!geometry) return [];
  const {type, coordinates: c} = geometry;
  if (type === 'Point') return [{points: [c], type}];
  if (type === 'MultiPoint') return c.map((point) => ({points: [point], type: 'Point'}));
  if (type === 'LineString') return [{points: c, type}];
  if (type === 'MultiLineString') return c.map((points) => ({points, type: 'LineString'}));
  if (type === 'Polygon') return c.map((points) => ({points, type}));
  if (type === 'MultiPolygon') return c.flat().map((points) => ({points, type: 'Polygon'}));
  return [];
}

function drawMap(observations, exposure) {
  const canvas = find('map');
  const scaleFactor = window.devicePixelRatio || 1;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  canvas.width = width * scaleFactor;
  canvas.height = height * scaleFactor;
  const ctx = canvas.getContext('2d');
  ctx.scale(scaleFactor, scaleFactor);
  const layers = [
    ...exposure.flatMap((f) => paths(f.geometry).map((p) => ({...p, color: '#f2bb73'}))),
    ...observations.flatMap((f) => paths(f.geometry).map((p) => ({...p, color: '#68dfce'}))),
  ];
  const coordinates = layers.flatMap((layer) => layer.points).filter((p) => p.length >= 2);
  if (!coordinates.length) return;
  const bounds = coordinates.reduce(([west, south, east, north], [x, y]) =>
    [Math.min(west, x), Math.min(south, y), Math.max(east, x), Math.max(north, y)],
    [Infinity, Infinity, -Infinity, -Infinity]);
  const [west, south, east, north] = bounds;
  const lon = (east + west) / 2;
  const lat = (north + south) / 2;
  const longitudeScale = Math.max(0.1, Math.cos(lat * Math.PI / 180));
  const zoom = Math.min((width - 64) / Math.max(0.008, (east - west) * longitudeScale),
    (height - 64) / Math.max(0.008, north - south));
  const project = ([x, y]) => [width / 2 + (x - lon) * zoom * longitudeScale,
    height / 2 - (y - lat) * zoom];
  ctx.strokeStyle = '#263c49';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let x = width / 2 % 40; x < width; x += 40) { ctx.moveTo(x, 0); ctx.lineTo(x, height); }
  for (let y = height / 2 % 40; y < height; y += 40) { ctx.moveTo(0, y); ctx.lineTo(width, y); }
  ctx.stroke();
  for (const {points, type, color} of layers) {
    if (!points.length) continue;
    const [x, y] = project(points[0]);
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    if (type === 'Point') {
      ctx.arc(x, y, 6, 0, 2 * Math.PI);
      ctx.fill();
    } else {
      ctx.moveTo(x, y);
      points.slice(1).forEach((point) => ctx.lineTo(...project(point)));
      if (type === 'Polygon') ctx.closePath();
      ctx.stroke();
    }
  }
  ctx.fillStyle = '#b5cedd';
  ctx.font = '12px system-ui';
  ctx.fillText(`${lat.toFixed(4)}°, ${lon.toFixed(4)}° · North up`, 14, height - 14);
}

function renderSeries(observations) {
  const entries = observations.map((f) => f.properties).filter((p) => isNumber(p.area_ha));
  const container = find('series');
  container.replaceChildren();
  const max = Math.max(1, ...entries.map((p) => p.area_ha));
  const change = entries.length > 1 ? entries.at(-1).area_ha - entries[0].area_ha : null;
  const percent = change === null || entries[0].area_ha <= 0 ? null : 100 * change / entries[0].area_ha;
  find('change').textContent = change === null ? '' : `${change > 0 ? '+' : ''}${number.format(change)} ha`;
  find('review').textContent = percent !== null && Math.abs(percent) >= 20
    ? `Review flag · ${number.format(Math.abs(percent))}% area ${percent < 0 ? 'loss' : 'gain'}. The 20% display threshold is for manual review.`
    : '';
  for (const entry of entries) {
    const row = document.createElement('div');
    row.className = 'record';
    const date = document.createElement('span');
    date.textContent = entry.observation_date || 'Unknown';
    const bar = document.createElement('meter');
    bar.max = max;
    bar.value = entry.area_ha;
    bar.setAttribute('aria-label', `Area on ${date.textContent}`);
    const area = document.createElement('strong');
    area.textContent = `${number.format(entry.area_ha)} ha`;
    row.append(date, bar, area);
    if (entry.method || entry.source) {
      const source = document.createElement('small');
      source.textContent = entry.method || 'Observation';
      if (/^https?:\/\//i.test(entry.source || '')) {
        const link = document.createElement('a');
        link.href = entry.source;
        link.textContent = 'Source';
        source.append(' · ', link);
      }
      row.append(source);
    }
    container.append(row);
  }
}

function display(data) {
  const measured = data.lakes.features || [];
  const documented = data.reference.features || [];
  const lakeId = (feature) => String(feature.properties.lake_id || feature.properties.name || 'Lake');
  const lakes = new Map();
  for (const feature of [...documented, ...measured]) {
    const id = lakeId(feature);
    if (!lakes.has(id)) lakes.set(id, feature.properties.name || id);
  }
  const selector = find('lake');
  for (const [id, name] of lakes) selector.add(new Option(name, id));
  find('lake-picker').hidden = lakes.size < 2;
  const lakeName = find('lake-name');
  lakeName.hidden = lakes.size !== 1;
  if (lakes.size === 1) lakeName.textContent = lakes.values().next().value;
  const exposure = data.exposure.features || [];
  const referenceExposure = data.reference_exposure?.features || [];
  const test = data.model;
  find('model').textContent = isNumber(test.iou) && isNumber(test.dice)
    ? `${number.format(test.iou * 100)}% IoU · ${number.format(test.dice * 100)}% Dice on held-out Kaggle images.`
    : 'Baseline metrics are unavailable.';
  find('model-details').hidden = !data.model_preview;

  const render = () => {
    const id = selector.value;
    const observed = measured.filter((f) => lakeId(f) === id);
    const reference = documented.filter((f) => lakeId(f) === id);
    const history = observed.length ? observed : reference;
    history.sort((a, b) => String(a.properties.observation_date).localeCompare(String(b.properties.observation_date)));
    const related = (list) => list.filter((f) => String(f.properties?.lake_id) === id);
    const documentedImpact = related(referenceExposure);
    const derivedImpact = related(exposure);
    const features = derivedImpact.length ? derivedImpact : documentedImpact;
    const connected = observed.length || reference.length;
    drawMap(history.slice(-1), connected ? features : []);
    renderSeries(history);
    find('status').textContent = data.provenance?.label || '';
    find('geometry-note').textContent = observed.length
      ? 'Latest available lake geometry. Amber marks downstream layers when available.'
      : 'Approximate lake location. The areas below were published by NRSC/ISRO.';
    const screening = (data.susceptibility.records || []).find((r) => String(r.lake_id) === id);
    const screeningPanel = find('screening');
    screeningPanel.textContent = isNumber(screening?.screening_score)
      ? `Relative screening score ${number.format(screening.screening_score)}${screening.screening_band ? ` · ${screening.screening_band}` : ''}. For human review.`
      : 'A ranking requires comparable lakes and usable pre-event features.';
    const context = reference.find((f) => f.properties.pre_event_context)?.properties;
    if (context && !isNumber(screening?.screening_score)) {
      const paragraph = document.createElement('p');
      paragraph.textContent = context.pre_event_context;
      if (/^https?:\/\//i.test(context.context_source || '')) {
        const link = document.createElement('a');
        link.href = context.context_source;
        link.textContent = 'Source';
        paragraph.append(' ', link);
      }
      screeningPanel.prepend(paragraph);
    }
    const exposureText = find('exposure');
    const exposureSource = find('exposure-source');
    exposureSource.replaceChildren();
    if (derivedImpact.length) {
      const summary = data.exposure.summary || {};
      exposureText.textContent = `${summary.classification || 'Downstream screening'}. Amber shows the available layers.`;
    } else if (documentedImpact.length) {
      exposureText.textContent = `${documentedImpact.length} documented damaged bridges are shown in amber.`;
      const source = documentedImpact[0].properties?.source_url || data.reference_exposure?.summary?.source;
      if (/^https?:\/\//i.test(source || '')) {
        const link = document.createElement('a');
        link.href = source;
        link.textContent = 'Study and supplementary data';
        exposureSource.append(link);
      }
    } else {
      exposureText.textContent = 'No downstream exposure layer is available for this lake.';
    }
  };
  selector.addEventListener('change', render);
  window.addEventListener('resize', render);
  render();
}

const embedded = find('study-data');
const study = embedded ? Promise.resolve().then(() => JSON.parse(embedded.textContent))
  : fetch('/api/study').then((response) => {
    if (!response.ok) throw new Error('Study data is unavailable');
    return response.json();
  });
study.then(display).catch((error) => { find('status').textContent = error.message; });
