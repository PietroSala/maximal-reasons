'use strict';
/* The page of the program.

   It reads the ensembles of the repository and gives one instance to the program, which runs in
   worker.js. The program says of each box of the history when it is found, when a larger one
   replaces it and when it is certified maximal. The page keeps this, so it can show what the run
   knew after any number of nodes: `run.now` is that number. */

const $ = id => document.getElementById(id);
const esc = text => String(text).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const num = n => Number(n).toLocaleString('en-US');
const many = (n, one, more = one + 's') => `${num(n)} ${n === 1 ? one : more}`;
const sum = list => list.reduce((a, b) => a + b, 0);
const tag = (name, attributes, inside = '') =>
  `<${name}${Object.entries(attributes).map(([key, value]) => ` ${key}="${value}"`).join('')}>${inside}</${name}>`;

// ---------------------------------------------------------------- what can be asked

// The features, where the file of the dataset has names for them. The others are x1, x2, ...
const WINE = 'fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, '
  + 'total sulfur dioxide, density, pH, sulphates, alcohol';
const FEATURES = {
  'running-example': 'x1, x2',
  bupa: 'Mcv, Alkphos, Sgpt, Sgot, Gammagt, Drinks',
  glass: 'RI, Na, Mg, Al, Si, K, Ca, Ba, Fe',
  glass2: 'refractive index, sodium, magnesium, aluminum, silicon, potassium, calcium, barium, iron',
  haberman: 'age, year of operation, positive nodes',
  iris: 'sepal length, sepal width, petal length, petal width',
  lupus: 'time, duration, log(1 + duration)',
  magic: 'FLength, FWidth, FSize, FConc, FConc1, FAsym, FM3Long, FM3Trans, FAlpha, FDist',
  phoneme: 'Aa, Ao, Dcl, Iy, Sh',
  pima: 'pregnancies, glucose, blood pressure, skin fold, insulin, body mass index, pedigree, age',
  spectf: Array.from({ length: 44 }, (_, j) => `F${(j >> 1) + 1}${j % 2 ? 'S' : 'R'}`).join(', '),
  'wine-quality-red': WINE,
  'wine-quality-white': WINE,
};
// The classes, where the file of the dataset has only a number for them and the number has a meaning.
const CLASSES = {
  'running-example': ['A', 'B'],
  haberman: ['survived 5 years', 'died within 5 years'],
  iris: ['setosa', 'versicolor', 'virginica'],
  pima: ['no diabetes', 'diabetes'],
};
const KINDS = {
  hard: ['hard vote', 'random forest, hard vote'],
  soft: ['soft vote', 'random forest, soft vote'],
  boosted: ['boosted', 'boosted trees'],
};
const ORDERS = {
  commitment: ['Commitment child', 'the reasons that cross the threshold first. Certificates come early: '
    + 'this is the order of the paper'],
  renunciation: ['Renunciation child', 'the other reasons first. Reasons are found, and the certificates '
    + 'come at the end'],
  drawn: ['A child drawn at random', 'a coin at every split'],
};
const STOPS = [100, 1000, 10000, 100000, 1000000];

const asked = { dataset: 'iris', kind: 'hard', depth: 3, size: 20, sample: 1, order: 'commitment', stop: 10000 };
const descriptions = new Map();    // what was counted of each ensemble of the paper, by its name
let own = null;                    // the file that the reader has opened: its name and its lines
let run = null;                    // the run on the page
const view = { features: [], ends: {}, sort: 'found', page: 0, reason: null, tree: 0 };

const isExample = ({ dataset }) => dataset === 'running-example';
const isOwn = ({ dataset }) => dataset === 'own';
const ensemble = ({ dataset, kind, depth, size }) => [dataset, kind, depth, size].join('.');

// ---------------------------------------------------------------- the files of the repository

/** The lines of a file, which may be compressed. */
async function lines(path) {
  const answer = await fetch(path);
  if (!answer.ok) throw new Error(`${path}: ${answer.status} ${answer.statusText}`);
  const bytes = new Uint8Array(await answer.arrayBuffer());
  let text = bytes;
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    text = await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  }
  return new TextDecoder().decode(text).split('\n').filter(line => line.trim());
}

/** The text of an instance, as `scripts/ensembles.py` writes it. */
async function instance(choice) {
  if (isOwn(choice)) return own.lines[choice.sample - 1];
  if (isExample(choice)) return (await lines('../small/instances/fixed.jsonl'))[0];
  const [model, ...samples] = await lines(`../ensembles/${ensemble(choice)}.jsonl.gz`);
  const sample = samples[choice.sample - 1], at = sample.indexOf(',"cells":');
  return sample.slice(0, at) + ',' + model.slice(1, -1) + sample.slice(at);
}

/** What the page shows of an instance. The program reads the text by itself, with exact numbers. */
function facts(text, choice) {
  const { id, vote: kind, thresholds, trees, cells, sample, features, classes } = JSON.parse(text);
  const leaves = trees.flatMap(tree => tree.filter(node => node.v).map(node => node.v));
  const total = sum(leaves[0]), same = v => Math.abs(sum(v) - total) <= 1e-12 * total;    // large integers are rounded
  let vote = 'sums';
  if (leaves.every(v => v.every(y => y >= 0) && same(v))) vote = total === 1 ? 'hard' : 'soft';
  const about = descriptions.get(ensemble(choice)), boosted = about && choice.kind === 'boosted';
  const names = FEATURES[choice.dataset]?.split(', ') ?? features, below = kind === 'boosted';
  return {
    id, vote, below,
    ...values(thresholds, cells, sample, below),         // the thresholds and the sample
    home: cells,
    trees: boosted ? trees.slice(0, -1) : trees,     // the last tree is one leaf, with the constants
    constants: boosted ? trees.at(-1)[0].v : leaves[0].map(() => 0),
    unit: boosted ? 2 ** about.scale_bits : 1,
    names: thresholds.map((_, j) => names?.[j] ?? `x${j + 1}`),
    classes: CLASSES[choice.dataset] ?? about?.classes ?? leaves[0].map((_, c) => classes?.[c] ?? `${c + 1}`),
    title: isExample(choice) ? 'The running example'
      : isOwn(choice) ? `${own.name}, line ${choice.sample}` : `${choice.dataset}, sample ${choice.sample}`,
    training: about && `${KINDS[choice.kind][1]}, depth ${choice.depth}, ${choice.size} ${boosted ? 'rounds' : 'trees'}`,
  };
}

/** The next number of 32 bits. The library of the boosted trees asks if a value is below a threshold, and the
    instance has the last number before it: the page writes the test as the library makes it. */
function next(x) {
  const number = new Float32Array([x]), bits = new Int32Array(number.buffer);
  if (number[0] === 0) bits[0] = 1; else bits[0] += number[0] > 0 ? 1 : -1;
  return number[0];
}

/** The fewest decimals that change a number by less than two millionths, or two parts in a million above 1: the
    libraries hold in 32 bits what the file of the dataset has in a few digits. */
function decimals(x) {
  let d = 0;
  while (d < 10 && Math.abs(Number(x.toFixed(d)) - x) > 2e-6 * Math.max(1, Math.abs(x))) d++;
  return d;
}

/** The thresholds and the values of the sample, if the instance has them, as the page writes them: the sample
    reads on its side of every threshold. */
function values(thresholds, cells, sample, below) {
  const known = sample?.every((x, j) => {
    const [low, high] = [thresholds[j][cells[j] - 1] ?? -Infinity, thresholds[j][cells[j]] ?? Infinity];
    return Number(low) < Number(x) && Number(x) <= Number(high);
  });
  const read = thresholds.map((list, j) => {
    const all = below ? list.map(next) : [...list];
    if (!known) return labels(all);
    // a value may be that of the threshold above it or, where the test is "below", of the one under it
    all.splice(cells[j], 0, sample[j]);
    return labels(all, below ? cells[j] : cells[j] + 1);
  });
  return { sample: known ? read.map((list, j) => list.splice(cells[j], 1)[0]) : null, thresholds: read };
}

/** An increasing list of numbers, with more decimals only where two of them would read the same: the number in
    the place `loose` may read as the one before it. */
function labels(list, loose = -1) {
  const value = list.map(Number), d = value.map(decimals);
  const read = i => value[i].toFixed(d[i]), off = i => Math.abs(Number(read(i)) - value[i]);
  const wrong = i => Number(read(i)) < Number(read(i - 1)) || (i !== loose && Number(read(i)) === Number(read(i - 1)));
  for (let again = true; again;) {
    again = false;
    for (let i = 1; i < value.length; i++) {
      while (wrong(i) && Math.min(d[i], d[i - 1]) < 12) {
        d[d[i - 1] >= 12 || (d[i] < 12 && off(i) > off(i - 1)) ? i : i - 1]++;
        again = true;
      }
    }
  }
  return value.map((_, i) => (read(i).includes('.') ? read(i).replace(/\.?0+$/, '') : read(i)));
}

// ---------------------------------------------------------------- the form

function choices(box, options, now, choose) {
  box.innerHTML = options.map(([value, text]) => {
    const on = String(value) === String(now);
    return tag('button', { type: 'button', 'data-v': value, 'aria-pressed': on, class: on ? 'on' : '' }, esc(text));
  }).join('');
  for (const button of box.children) {
    button.onclick = () => {
      choose(button.dataset.v);
      form();
      box.querySelector('.on').focus();
    };
  }
}

const className = c => (c.length > 2 ? c : `class ${c}`);

function form() {
  const about = descriptions.get(ensemble(asked));
  $('which').hidden = !about;
  choices($('kind'), Object.entries(KINDS).map(([kind, [short]]) => [kind, short]), asked.kind, v => { asked.kind = v; });
  choices($('depth'), [3, 4, 5].map(d => [d, d]), asked.depth, v => { asked.depth = Number(v); });
  choices($('size'), [20, 50, 100].map(s => [s, s]), asked.size, v => { asked.size = Number(v); });
  $('l-size').textContent = asked.kind === 'boosted' ? 'Rounds' : 'Trees';

  let samples;
  if (isExample(asked)) {
    $('about').textContent = 'The running example of the paper: 3 trees, 2 features, 4 thresholds.';
    samples = ['1 · class A'];
  } else if (isOwn(asked)) {
    $('about').textContent = `${own.name}: ${many(own.lines.length, 'instance')}.`;
    samples = own.lines.map((_, i) => `line ${i + 1}`);
  } else {
    const boosted = asked.kind === 'boosted', k = about.classes.length;
    const trees = boosted && k > 2 ? k * asked.size : asked.size;
    const right = about[boosted ? 'test_correct_exact_sums' : `test_correct_${asked.kind}_vote`];
    const [first, ...rest] = KINDS[asked.kind][1];
    $('about').textContent = `${first.toUpperCase()}${rest.join('')}: ${many(trees, 'tree')}, `
      + `${many(about.features, 'feature')}, ${many(about.M, 'threshold')}. `
      + `It is right on ${Math.round(100 * right / about.test)}% of the test part.`;
    const classes = CLASSES[asked.dataset] ?? about.classes;
    samples = about.sample_classes.map((c, i) => `${i + 1} · class ${classes[c]}`);
  }
  asked.sample = Math.min(asked.sample, samples.length);
  $('sample').innerHTML = samples.map((text, i) => tag('option', { value: i + 1 }, esc(text))).join('');
  $('sample').value = asked.sample;
  button();
}

/** The choices of a run, as one text: is the run on the page the one that the form asks for? */
const key = () => JSON.stringify([asked, isOwn(asked) && own.at]);

/** The button starts a run, or stops the one that is going. */
function button() {
  const going = run?.state === 'going';
  $('go').textContent = going ? 'Stop' : run?.key === key() ? 'Compute again' : 'Compute the maximal reasons';
  $('go').classList.toggle('stop', going);
}

function fillForm() {
  const datasets = new Map([...descriptions.values()].map(d => [d.dataset, d]));
  const groups = [['3 to 10 features', 3, 10], ['11 to 20 features', 11, 20], ['21 to 60 features', 21, 60],
    ['64 to 216 features', 64, 216]];
  $('dataset').innerHTML = tag('option', { value: 'running-example' }, 'the running example of the paper')
    + groups.map(([label, least, most]) => tag('optgroup', { label }, [...datasets.values()]
      .filter(d => d.features >= least && d.features <= most)
      .map(d => tag('option', { value: d.dataset }, `${d.dataset} · ${d.features} features, ${d.classes.length} classes`))
      .join(''))).join('');
  $('dataset').value = asked.dataset;
  $('dataset').onchange = () => { asked.dataset = $('dataset').value; asked.sample = 1; form(); };
  $('sample').onchange = () => { asked.sample = Number($('sample').value); button(); };
  $('stop').innerHTML = STOPS.map(n => tag('option', { value: n }, `${num(n)} nodes`)).join('');
  $('stop').value = asked.stop;
  $('stop').onchange = () => { asked.stop = Number($('stop').value); button(); };
  $('order').innerHTML = Object.entries(ORDERS).map(([order, [name, hint]]) =>
    `<label><input type="radio" name="order" value="${order}"${order === asked.order ? ' checked' : ''}>`
    + `<span><b>${name}</b><span>${hint}</span></span></label>`).join('');
  $('order').onchange = event => { asked.order = event.target.value; button(); };
  $('open').onclick = () => $('file').click();
  $('file').onchange = async () => {
    const [file] = $('file').files;
    if (!file) return;
    own = { name: file.name, lines: (await file.text()).split('\n').filter(line => line.trim()), at: Date.now() };
    $('file').value = '';
    $('own')?.remove();
    $('dataset').insertAdjacentHTML('afterbegin', tag('option', { value: 'own', id: 'own' }, esc(own.name)));
    $('dataset').value = 'own';
    Object.assign(asked, { dataset: 'own', sample: 1 });
    form();
    start();
  };
  $('go').onclick = () => (run?.state === 'going' ? stop() : start());
  form();
}

// ---------------------------------------------------------------- a run

const NEVER = 0x7fffffff;
let program = null;                // the module of WebAssembly, compiled once

async function start() {
  run?.worker?.terminate();
  const choice = { ...asked };
  const mine = run = { choice, key: key(), state: 'going', nodes: 0 };
  button();
  try {
    program ??= await WebAssembly.compile(await (await fetch('maximal_reasons.wasm')).arrayBuffer());
    const text = await instance(choice);
    if (run !== mine || mine.state !== 'going') return;
    Object.assign(mine, facts(text, choice), {
      text,
      budget: choice.stop,
      now: 0,                      // the page shows the run after so many nodes,
      follows: true,               // and goes on with it
      // The boxes, in the order in which they were found: the cells of each, the nodes at which it was
      // found, certified and replaced, and how many features it bounds.
      boxes: 0, cells: new Uint16Array(0), found: new Int32Array(0), certified: new Int32Array(0),
      replaced: new Int32Array(0), bounded: new Uint16Array(0),
      questions: new Uint32Array(1),                     // to the oracle, after each number of nodes
      curve: { node: [0], held: [0], sure: [0] },        // the nodes at which a count changes
    });
    work(mine, hear);
  } catch (error) {
    if (run === mine) noRun(error instanceof SyntaxError ? 'the line is not JSON' : error.message);
  }
}

/** The program goes through a run, in a worker of its own. */
function work(mine, hears) {
  const worker = mine.worker = new Worker('worker.js');
  worker.onmessage = ({ data }) => { if (run === mine && mine.worker === worker) hears(data); };
  worker.onerror = event => { if (run === mine) hear({ failed: event.message }); };
  worker.postMessage({
    call: 'start', module: program, instance: mine.text, budget: mine.budget,
    order: Object.keys(ORDERS).indexOf(mine.choice.order), oracle: isExample(mine.choice) ? 0 : 1,
  });
}

/** Stops the run. The program hears it between two nodes; but a question to the oracle can be very long, so
 *  after a second the page closes the worker, and the run is the one that stops at the last node told. */
function stop() {
  const mine = run;
  mine.worker?.postMessage({ call: 'stop' });
  setTimeout(() => {
    if (run !== mine || mine.state !== 'going') return;
    mine.worker?.terminate();
    mine.worker = null;
    mine.cut = true;
    if (mine.nodes) hear({ stopped: true }); else noRun('it was stopped before its first node was decided');
  }, 1000);
}

/** The line of the run, which the program writes. If the worker was closed, the run is made again up to there. */
function save() {
  const mine = run, line = () => mine.worker.postMessage({ call: 'line', budget: mine.budget });
  mine.saving = true;
  if (mine.worker) line();
  else work(mine, said => (said.going === false ? line() : said.line || said.failed ? hear(said) : null));
}

function noRun(why) {
  run.state = 'failed';
  $('rout').innerHTML = tag('p', { class: 'says bad' }, esc(`No run: ${why}.`));
  $('tout').innerHTML = '';
  button();
}

/** The same run from a terminal. */
function command({ choice, budget }) {
  const file = isExample(choice) ? 'head -1 small/instances/fixed.jsonl'
    : isOwn(choice) ? `sed -n ${choice.sample}p '${own.name.replaceAll("'", "'\\''")}'`
      : `python3 scripts/ensembles.py ${ensemble(choice)} ${choice.sample}`;
  const order = choice.order === 'commitment' ? '' : `--order ${choice.order} `;
  const oracle = isExample(choice) ? '' : '--oracle branch ';
  return `${file} > sample.jsonl\ntarget/release/maximal-reasons ${order}${oracle}--budget ${budget} sample.jsonl`;
}

/** What the worker says. If it says nothing for two seconds, the run is at a long question. */
function hear(said) {
  const mine = run;
  clearTimeout(mine.silence);
  mine.waits = false;
  mine.silence = setTimeout(() => {
    if (run !== mine || mine.state !== 'going') return;
    mine.waits = true;
    soon();
  }, 2000);
  if (said.opened) {
    run.class = said.opened.class;
    frame();
    return;
  }
  if (said.line) {
    run.line = new Blob([said.line, '\n'], { type: 'application/json' });
    run.saving = false;
    run.worker.terminate();        // nothing more is asked of the program: its memory is free
    download();
  } else if (said.failed) {
    if (run.saving) run.unsaved = said.failed; else run.state = 'failed';
    run.saving = false;
    run.message = said.failed;
    if (!run.nodes) { noRun(run.message); return; }
  } else if (said.stopped) {
    run.state = 'stopped';
    run.budget = run.nodes;        // from a terminal, it is the run that stops there
  } else {
    take(said);
    if (!said.going) run.state = said.ended ? 'ended' : 'stopped';
  }
  if (run.state !== 'going') button();
  soon();
}

/** A list of numbers with room for more. */
function room(list, size) {
  if (size <= list.length) return list;
  const larger = new list.constructor(Math.max(size, 2 * list.length));
  larger.set(list);
  return larger;
}

/** What some nodes have changed. Every list goes from the first node to the last. */
function take({ asked: questions, found, cells, replaced, certified }) {
  const { names, curve } = run, m = names.length, before = run.nodes;
  run.questions = room(run.questions, before + questions.length + 1);
  questions.forEach((one, i) => { run.questions[before + i + 1] = run.questions[before + i] + one; });
  run.nodes += questions.length;

  const first = run.boxes;
  run.boxes += found.length;
  run.cells = room(run.cells, 2 * m * run.boxes);
  run.cells.set(cells, 2 * m * first);
  for (const list of ['found', 'certified', 'replaced', 'bounded']) run[list] = room(run[list], run.boxes);
  run.found.set(found, first);
  run.certified.fill(NEVER, first, run.boxes);
  run.replaced.fill(NEVER, first, run.boxes);
  for (let i = first; i < run.boxes; i++) for (let j = 0; j < m; j++) run.bounded[i] += !free(i, j);
  for (let i = 0; i < certified.length; i += 2) run.certified[certified[i]] = certified[i + 1];
  for (let i = 0; i < replaced.length; i += 2) run.replaced[replaced[i]] = replaced[i + 1];

  let f = 0, c = 0, r = 0, held = curve.held.at(-1), sure = curve.sure.at(-1);
  for (;;) {
    const node = Math.min(found[f] ?? NEVER, certified[c + 1] ?? NEVER, replaced[r + 1] ?? NEVER);
    if (node === NEVER) break;
    for (; found[f] === node; f++) held++;
    for (; certified[c + 1] === node; c += 2) sure++;
    for (; replaced[r + 1] === node; r += 2) held--;
    curve.node.push(node);
    curve.held.push(held);
    curve.sure.push(sure);
  }
  if (run.follows) run.now = run.nodes;
}

/** The place in the curve of the last change up to a node. */
function place(node) {
  const { curve } = run;
  let low = 0, high = curve.node.length;
  while (high - low > 1) {
    const middle = (low + high) >> 1;
    if (curve.node[middle] <= node) low = middle; else high = middle;
  }
  return low;
}

/** The boxes that the run held after `run.now` nodes. */
function held() {
  const list = [];
  for (let i = 0; i < run.boxes && run.found[i] <= run.now; i++) if (run.replaced[i] > run.now) list.push(i);
  return list;
}

function download() {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(run.line);
  link.download = `${run.id}.${run.choice.order}.jsonl`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
}

// ---------------------------------------------------------------- a box, by its number from 0

const lo = (i, j) => run.cells[2 * (i * run.names.length + j)];
const hi = (i, j) => run.cells[2 * (i * run.names.length + j) + 1];
const topCell = j => run.thresholds[j].length;       // the last cell of a feature
const free = (i, j) => lo(i, j) === 0 && hi(i, j) === topCell(j);
const isSure = i => run.certified[i] <= run.now;
const lowEnd = (j, cell) => (cell === 0 ? '−∞' : run.thresholds[j][cell - 1]);
const highEnd = (j, cell) => (cell === topCell(j) ? '+∞' : run.thresholds[j][cell]);
const end = (j, side, cell) => (side === 'lo' ? lowEnd(j, cell) : highEnd(j, cell));

function interval(i, j) {
  const a = lo(i, j), b = hi(i, j);
  if (free(i, j)) return '';
  if (a === 0) return `${run.below ? '<' : '≤'} ${highEnd(j, b)}`;
  return b === topCell(j) ? `${run.below ? '≥' : '>'} ${lowEnd(j, a)}` : `${lowEnd(j, a)} to ${highEnd(j, b)}`;
}

/** Whether a box has the ends that the reader has chosen. */
const matches = i => Object.entries(view.ends).every(([which, cell]) => {
  const [j, side] = which.split(':');
  return (side === 'lo' ? lo : hi)(i, Number(j)) === cell;
});

const everyFeature = () => run.names.map((_, j) => j);

// ---------------------------------------------------------------- the reasons

const PER = 10, BACK = 300;        // the reasons of a page of the table; the most drawn behind them

function frame() {
  const { title, training, choice } = run;
  $('rout').innerHTML = `
    <div class="head"><b>${esc(title)}</b><span class="badge" id="state">running</span>
      <span class="of">class ${esc(run.classes[run.class])}${training ? ' · ' + training : ''}
        · ${ORDERS[choice.order][0].toLowerCase()} first</span></div>
    <p class="says" id="says" aria-live="polite"></p>
    <div class="cards" id="cards"></div>
    <div class="legend"><span><i></i>certified maximal</span><span><i class="dash"></i>found, not certified yet</span></div>
    <div id="plot"></div>
    <div class="when"><input type="range" id="at" min="0" max="1000" step="1"
      aria-label="nodes after which the run is looked at"></div>
    <p class="hint"><b id="atn"></b> One run says what any earlier stop would have given: move the cursor to see what was
      known then.
      <button type="button" class="ghost" id="play">Replay</button></p>
    <div class="part">Features shown
      <button type="button" class="ghost" id="every">Select all</button>
      <button type="button" class="ghost" id="none">Deselect all</button></div>
    <div class="chips" id="feats"></div>
    <div class="part" id="vhead"></div>
    <div class="view" id="view"></div>
    <div class="legend" id="vlegend"></div>
    <div class="chips" id="ends" style="margin-top:6px"></div>
    <div id="one"></div>
    <div class="tools"><button type="button" class="ghost" id="prev" aria-label="previous page">‹</button>
      <span id="range"></span>
      <button type="button" class="ghost" id="next" aria-label="next page">›</button>
      <span class="push">order <select id="sort" aria-label="order of the table">
        <option value="found">first found</option>
        <option value="few">fewest features bounded</option>
        <option value="late">last found</option></select></span></div>
    <div class="tablebox"><table id="rtable"></table></div>
    <p class="hint">“4 to 5” is ${run.below ? 'at least 4 and below 5' : 'above 4 and at most 5'}. The numbers follow the
      order in which the boxes were found. A number that is missing is a box that a larger reason has replaced.</p>
    <div class="part">The same run from a terminal</div>
    <pre id="cli"></pre>
    <div class="tools"><button type="button" class="ghost" id="copy">Copy</button>
      <button type="button" class="ghost" id="save">Save the run (JSON)</button><span id="saving"></span></div>`;
  Object.assign(view, { features: everyFeature(), ends: {}, page: 0, reason: null, tree: 0 });
  $('sort').value = view.sort;
  $('sort').onchange = () => { Object.assign(view, { sort: $('sort').value, page: 0 }); draw(); };
  $('at').oninput = () => {
    run.playing = false;
    run.slides = true;             // the cursor stays where the hand has it
    look(Math.round(run.nodes ** ($('at').value / 1000)));
    run.slides = false;
  };
  $('play').onclick = play;
  $('prev').onclick = () => { view.page--; draw(); };
  $('next').onclick = () => { view.page++; draw(); };
  const show = features => {
    for (const which of Object.keys(view.ends)) if (!features.includes(parseInt(which))) delete view.ends[which];
    Object.assign(view, { features, page: 0 });
    draw();
  };
  $('feats').onchange = event => {
    const j = Number(event.target.value);
    show(event.target.checked ? [...view.features, j].sort((a, b) => a - b) : view.features.filter(f => f !== j));
  };
  $('every').onclick = () => show(everyFeature());
  $('none').onclick = () => show([]);
  $('copy').onclick = async () => {
    await navigator.clipboard.writeText($('cli').textContent);
    $('copy').textContent = 'Copied';
    setTimeout(() => { if ($('copy')) $('copy').textContent = 'Copy'; }, 1200);
  };
  $('save').onclick = () => {
    if (run.line) { download(); return; }
    save();
    draw();
  };
}

/** Shows what the run knew after `node` nodes. At the last one the page follows the run again. */
function look(node) {
  run.now = Math.max(1, Math.min(run.nodes, node));
  run.follows = run.now === run.nodes;
  draw();
}

function play() {
  const mine = run, from = performance.now(), last = mine.nodes;
  mine.playing = !mine.playing;
  const step = time => {
    if (run !== mine || !mine.playing) return;
    const part = Math.min(1, (time - from) / 3000);
    if (part === 1) mine.playing = false; else requestAnimationFrame(step);
    look(Math.round(last ** Math.max(part, 0)));
  };
  if (mine.playing) requestAnimationFrame(step); else draw();
}

/** A run that goes tells more than it can be drawn: the page is drawn when it has had some rest. */
let waits = false, took = 0;
function soon() {
  if (waits) return;
  waits = true;
  setTimeout(() => {
    waits = false;
    if (run.nodes) draw();         // a new run may have begun
  }, run.state === 'going' ? Math.max(60, 2 * took) : 0);
}

function draw() {
  const begun = performance.now(), { now, nodes, state } = run;
  const all = held(), sure = run.curve.sure[place(now)], wait = all.length - sure;
  const back = now < nodes, whole = state === 'ended' && !back;

  $('state').textContent = back ? 'looking back' : state === 'going' ? (run.waits ? 'at a long question' : 'running')
    : state === 'ended' ? 'ended' : 'stopped';
  $('state').className = `badge${back ? ' new' : state === 'going' || whole ? '' : ' cut'}`;
  const certified = sure ? many(sure, 'maximal reason') : `no maximal reason${back || state === 'going' ? ' yet' : ''}`;
  const waiting = !wait ? '' : ` ${wait === 1 ? 'One box is' : `${num(wait)} boxes are`} found and not certified.`;
  const these = sure === 1 ? 'this is the only maximal reason' : `these ${num(sure)} are all the maximal reasons`;
  $('says').textContent = whole
    ? `The run has ended after ${many(nodes, 'node')}: ${these} of this decision.`
    : `After ${many(now, 'node')} the run has certified ${certified}.${waiting}`
      + (back || state === 'going' ? '' : ' The list may not be complete.')
      + (back || !run.cut ? '' : ' The question of the next node was long, and has no answer yet.')
      + (state === 'failed' ? ` The run has failed there: ${run.message}.` : '');
  $('cards').innerHTML = [[now, 'nodes decided'], [sure, 'certified maximal'], [wait, 'found, not certified'],
    [run.questions[now], 'questions to the oracle']]
    .map(([n, what]) => `<div class="card"><b>${num(n)}</b><span>${what}</span></div>`).join('');
  $('play').textContent = run.playing ? 'Pause' : 'Replay';
  $('cli').textContent = command(run);
  $('save').disabled = (state !== 'ended' && state !== 'stopped') || run.saving || run.unsaved;
  const untested = run.curve.held.at(-1) - run.curve.sure.at(-1);
  $('saving').textContent = run.unsaved ? `No file: ${run.unsaved}.`
    : !run.saving ? 'the line that the program writes'
      : `preparing the file${untested ? `: ${many(untested, 'box', 'boxes')} not certified to be tested` : ''}`;

  plot();
  chips();
  const some = all.filter(matches);
  if (view.sort === 'late') some.reverse();
  if (view.sort === 'few') some.sort((a, b) => run.bounded[a] - run.bounded[b] || a - b);
  const pages = Math.max(1, Math.ceil(some.length / PER));
  view.page = Math.max(0, Math.min(view.page, pages - 1));
  const page = some.slice(view.page * PER, (view.page + 1) * PER);
  if (!page.includes(view.reason)) view.reason = page[0] ?? null;
  boxes(some, page);
  table(some, page, pages);
  chosenEnds();
  one();
  trees();
  took = performance.now() - begun;
}

// ---- how many reasons the run has after each node

function nice(x) {
  const power = 10 ** Math.floor(Math.log10(Math.max(x, 1)));
  return Math.max(1, power * [1, 2, 5, 10].find(k => k >= x / power));
}

function plot() {
  const { nodes, now, curve, state } = run, going = state === 'going';
  const width = Math.max(320, $('plot').clientWidth || 700), height = 168;
  const left = 44, right = width - 96, high = 12, low = height - 24;
  let last = nodes;                // the end of the axis: while the run goes, the next power of ten
  if (going) for (last = 10; last < nodes;) last *= 10;
  const x = n => left + (right - left) * (last > 1 ? Math.log(Math.max(n, 1)) / Math.log(last) : 1);
  const most = Math.max(1, curve.held.reduce((a, b) => Math.max(a, b), 0)), tick = nice(most / 3);
  const y = v => low - (low - high) * v / (Math.max(most, tick) * 1.04);

  const parts = [];
  for (let v = 0; v <= most; v += tick) {
    parts.push(tag('line', { class: v ? 'grid' : 'base', x1: left, x2: right, y1: y(v), y2: y(v) }),
      tag('text', { x: left - 7, y: y(v) + 4, 'text-anchor': 'end' }, num(v)));
  }
  const marks = [];
  for (let p = 1; p < last; p *= 10) for (const k of last < 200 ? [1, 2, 5] : [1]) if (k * p < last) marks.push(k * p);
  for (const n of [...marks.filter(n => x(last) - x(n) >= 46), last]) {
    parts.push(tag('text', { x: x(n), y: height - 6, 'text-anchor': 'middle' }, num(n)));
  }
  parts.push(tag('text', { x: right + 34, y: height - 6 }, 'nodes'));

  // A line goes on at the same height until a count changes; changes closer than half a pixel are one.
  const line = counts => {
    let path = '', at = -1;
    for (let i = 0; i < curve.node.length; i++) {
      const here = x(curve.node[i]);
      if (i + 1 < curve.node.length && x(curve.node[i + 1]) - Math.max(at, left) < 0.5) continue;
      path += path ? `H${here.toFixed(1)}V${y(counts[i]).toFixed(1)}` : `M${left} ${y(counts[i]).toFixed(1)}`;
      at = here;
    }
    return `${path}H${x(nodes).toFixed(1)}`;
  };
  const lines = tag('path', { class: 'found', d: line(curve.held) }) + tag('path', { class: 'cert', d: line(curve.sure) });
  parts.push(tag('clipPath', { id: 'past' }, tag('rect', { x: 0, y: 0, width: x(now) + 1, height })),
    tag('g', { class: 'later' }, lines), tag('g', { 'clip-path': 'url(#past)' }, lines));

  const sure = curve.sure.at(-1), all = curve.held.at(-1);
  parts.push(tag('text', { class: 'v', x: x(nodes) + 7, y: y(sure) + 4 }, `${num(sure)} certified`));
  if (all !== sure) parts.push(tag('text', { x: x(nodes) + 7, y: Math.min(y(all), y(sure) - 13) + 4 }, `${num(all)} found`));
  parts.push(tag('line', { class: 'now', x1: x(now), x2: x(now), y1: high - 6, y2: low }),
    tag('circle', { cx: x(now), cy: high - 6, r: 4, fill: 'var(--ink)' }));
  $('plot').innerHTML = tag('svg', { id: 'curve', width, height, role: 'img',
    'aria-label': 'maximal reasons certified and boxes found, against the nodes decided' }, parts.join(''));

  const node = event => {
    const part = (event.clientX - $('curve').getBoundingClientRect().left - left) / (right - left);
    return Math.max(1, Math.min(nodes, Math.round(last ** part)));
  };
  $('curve').onpointerdown = event => {
    run.playing = false;
    look(node(event));
    const move = next => look(node(next)), done = () => {
      removeEventListener('pointermove', move);
      removeEventListener('pointerup', done);
    };
    addEventListener('pointermove', move);
    addEventListener('pointerup', done);
    event.preventDefault();
  };
  $('curve').onpointermove = event => {
    const n = node(event), i = place(n), wait = curve.held[i] - curve.sure[i];
    tip(event, `after ${many(n, 'node')}: ${num(curve.sure[i])} certified`
      + (wait ? `, ${num(wait)} found and not certified` : ''));
  };
  $('curve').onpointerleave = () => { $('tip').hidden = true; };
  Object.assign($('at').style, { marginLeft: `${left - 8}px`, width: `${right - left + 16}px` });
  if (!run.slides) $('at').value = nodes > 1 ? Math.round(1000 * Math.log(now) / Math.log(nodes)) : 1000;
  $('atn').textContent = `After ${many(now, 'node')}.`;
}

function tip(event, text) {
  const box = $('tip');
  box.textContent = text;
  box.hidden = false;
  box.style.left = `${Math.max(6, Math.min(innerWidth - box.offsetWidth - 6, event.clientX + 14))}px`;
  box.style.top = `${event.clientY + 16}px`;
}

// ---- the boxes: an axis for each feature, or the plane of two

/** What an axis has, from below: the low ends of the boxes on a feature, the sample, the high ends. */
function stops(some, j) {
  const low = new Set([0]), high = new Set([topCell(j)]);
  for (const i of some) { low.add(lo(i, j)); high.add(hi(i, j)); }
  const up = set => [...set].sort((a, b) => a - b);
  return [...up(low).map(cell => ['lo', cell]), ['sample', 0], ...up(high).map(cell => ['hi', cell])];
}

/** The ends of an axis whose value is written, when there is room for some only: the first ones are
    the end that the reader has chosen, the two ends of the axis, and the ends of the page. */
function written(list, place, page, j, gap) {
  const rank = ([side, cell]) => {
    if (view.ends[`${j}:${side}`] === cell) return 0;
    if (cell === (side === 'lo' ? 0 : topCell(j))) return 1;
    return page.some(i => (side === 'lo' ? lo : hi)(i, j) === cell) ? 2 : 3;
  };
  const taken = [], out = new Set();
  for (const stop of list.filter(([side]) => side !== 'sample').sort((a, b) => rank(a) - rank(b))) {
    if (taken.some(other => Math.abs(other - place(stop)) < gap)) continue;
    taken.push(place(stop));
    out.add(stop);
  }
  return out;
}

function boxes(some, page) {
  const features = view.features, plane = features.length === 2, shown = new Set(page);
  const back = some.filter(i => !shown.has(i)), behind = back.slice(0, BACK);
  $('vhead').textContent = `The reasons, ${plane ? 'in the plane of the two features' : 'one axis for each feature'}`;
  const svg = !some.length || !features.length ? null : (plane ? inPlane : onAxes)(features, some, page, behind);
  $('view').innerHTML = svg ?? `<p class="hint">${some.length ? 'No feature is selected' : 'No reason yet'}.</p>`;
  $('vlegend').innerHTML = !svg ? '' : '<span><i></i>certified maximal</span>'
    + (page.every(isSure) ? '' : '<span><i class="dash"></i>not certified yet</span>')
    + (!back.length ? '' : '<span><i class="back"></i>on the other pages of the table'
      + `${back.length > BACK ? `, the first ${BACK}` : ''}</span>`)
    + '<span><i class="dot"></i>the sample</span><span><i class="end"></i>an end chosen</span>'
    + '<span>Click a value to keep the reasons that end there. The distances are not to scale.</span>';
  for (const shape of $('view').querySelectorAll('.rz')) {
    const i = Number(shape.dataset.i);
    shape.onpointerenter = () => alone(i);
    shape.onpointerleave = () => alone(null);
    shape.onclick = () => { view.reason = i; draw(); };
  }
  for (const hit of $('view').querySelectorAll('.hit')) {
    hit.onclick = () => {
      const { which } = hit.dataset, cell = Number(hit.dataset.cell);
      if (view.ends[which] === cell) delete view.ends[which]; else view.ends[which] = cell;
      view.page = 0;
      draw();
    };
  }
}

const band = i => ({ class: `rz${isSure(i) ? '' : ' dash'}`, 'data-i': i });

/** The mark of an end on its axis, its value if there is room, and the place where it is clicked. */
function endMark(j, [side, cell], mark, hit, text) {
  const chosen = view.ends[`${j}:${side}`] === cell ? ' sel' : '';
  return tag('line', { class: `tick${chosen}`, ...mark })
    + tag('rect', { class: 'hit', 'data-which': `${j}:${side}`, 'data-cell': cell, ...hit })
    + (text ? tag('text', { class: `e${chosen}`, 'pointer-events': 'none', ...text }, end(j, side, cell)) : '');
}

const drawing = (width, height, parts) => tag('svg', { width, height, role: 'img',
  'aria-label': 'the reasons on the page of the table' }, parts.join(''));

function onAxes(features, some, page, behind) {
  const room = Math.max(300, $('view').clientWidth || 700), high = 12, count = features.length;
  const left = Math.max(34, run.sample ? 3.2 * `sample: ${run.sample[features[0]]}`.length : 0);  // half its label
  const axes = features.map(j => stops(some, j));
  const step = count > 1 ? Math.max(104, Math.min(230, (room - left - 74) / (count - 1))) : 0;
  const tall = Math.max(190, Math.min(430, 15 * (Math.max(...axes.map(list => list.length)) - 1)));
  const x = q => left + step * q + (count === 1 ? 40 : 0);
  const part = (q, side, cell) => axes[q].findIndex(([s, c]) => s === side && c === cell) / (axes[q].length - 1);
  const y = (q, side, cell) => high + tall * (1 - part(q, side, cell));
  const outline = i => {
    const up = features.map((j, q) => [x(q), y(q, 'hi', hi(i, j))]);
    const down = features.map((j, q) => [x(q), y(q, 'lo', lo(i, j))]).reverse();
    const points = count > 1 ? [...up, ...down]
      : [[x(0) - 16, up[0][1]], [x(0) + 16, up[0][1]], [x(0) + 16, down[0][1]], [x(0) - 16, down[0][1]]];
    return points.map(point => point.join(',')).join(' ');
  };
  const parts = behind.map(i => tag('polygon', { class: 'bg', points: outline(i) }));
  features.forEach((_, q) => parts.push(tag('line', { class: 'ax', x1: x(q), x2: x(q), y1: high, y2: high + tall })));
  for (const i of page) parts.push(tag('polygon', { ...band(i), points: outline(i) }));
  features.forEach((j, q) => {
    const at = ([side, cell]) => y(q, side, cell), say = written(axes[q], at, page, j, 12);
    for (const stop of axes[q]) {
      const h = at(stop);
      if (stop[0] === 'sample') continue;
      parts.push(endMark(j, stop, { x1: x(q) - 5, x2: x(q) + 5, y1: h, y2: h },
        { x: x(q) - 12, y: h - 7, width: 66, height: 14 }, say.has(stop) && { x: x(q) + 8, y: h + 4 }));
    }
    parts.push(tag('circle', { cx: x(q), cy: at(['sample', 0]), r: 4, fill: 'var(--ink)' }),
      tag('text', { class: 'fn', x: x(q), y: high + tall + 19, 'text-anchor': 'middle' }, esc(run.names[j])));
    if (run.sample) {
      parts.push(tag('text', { x: x(q), y: high + tall + 34, 'text-anchor': 'middle' }, `sample: ${run.sample[j]}`));
    }
  });
  return drawing(Math.max(left + step * (count - 1) + 74, 220), tall + high + 42, parts);
}

function inPlane([a, b], some, page, behind) {
  const axes = [stops(some, a), stops(some, b)], high = 14;
  const longest = Math.max(...axes[1].map(([side, cell]) => (side === 'sample' ? 0 : end(b, side, cell).length)));
  const left = Math.max(74, 32 + 6.6 * longest);
  const wide = Math.min(640, Math.max(300, $('view').clientWidth || 700) - left - 40);
  const tall = Math.max(230, Math.min(430, 17 * (Math.max(axes[0].length, axes[1].length) - 1)));
  const part = (q, side, cell) => axes[q].findIndex(([s, c]) => s === side && c === cell) / (axes[q].length - 1);
  const x = (side, cell) => left + wide * part(0, side, cell), y = (side, cell) => high + tall * (1 - part(1, side, cell));
  const outline = i => {
    const west = x('lo', lo(i, a)), north = y('hi', hi(i, b));
    return { x: west, y: north, width: x('hi', hi(i, a)) - west, height: y('lo', lo(i, b)) - north };
  };
  const size = i => (hi(i, a) - lo(i, a) + 1) * (hi(i, b) - lo(i, b) + 1);

  const parts = [tag('rect', { x: left, y: high, width: wide, height: tall, fill: 'none', stroke: '#e3e2dd' })];
  for (const i of behind) parts.push(tag('rect', { class: 'bg', ...outline(i) }));
  for (const i of [...page].sort((i, k) => size(k) - size(i))) parts.push(tag('rect', { ...band(i), ...outline(i) }));
  const across = ([side, cell]) => x(side, cell), up = ([side, cell]) => y(side, cell);
  const sayX = written(axes[0], across, page, a, 40), sayY = written(axes[1], up, page, b, 12), low = high + tall;
  for (const stop of axes[0].filter(([side]) => side !== 'sample')) {
    const h = across(stop);
    parts.push(endMark(a, stop, { x1: h, x2: h, y1: low, y2: low + 5 }, { x: h - 18, y: low, width: 36, height: 20 },
      sayX.has(stop) && { x: h, y: low + 18, 'text-anchor': 'middle' }));
  }
  for (const stop of axes[1].filter(([side]) => side !== 'sample')) {
    const h = up(stop);
    parts.push(endMark(b, stop, { x1: left - 5, x2: left, y1: h, y2: h }, { x: left - 62, y: h - 7, width: 62, height: 14 },
      sayY.has(stop) && { x: left - 9, y: h + 4, 'text-anchor': 'end' }));
  }
  parts.push(tag('circle', { cx: x('sample', 0), cy: y('sample', 0), r: 4.5, fill: 'var(--ink)', 'pointer-events': 'none' }),
    tag('text', { class: 'fn', x: left + wide / 2, y: low + 38, 'text-anchor': 'middle' }, esc(run.names[a])),
    tag('text', { class: 'fn', transform: `translate(12 ${high + tall / 2}) rotate(-90)`, 'text-anchor': 'middle' },
      esc(run.names[b])));
  return drawing(left + wide + 40, tall + high + 46, parts);
}

/** One reason alone in the view, while the pointer is on it or on its row. */
function alone(i) {
  $('view').querySelector('svg')?.classList.toggle('dim', i !== null);
  for (const shape of $('view').querySelectorAll('.rz')) shape.classList.toggle('hot', Number(shape.dataset.i) === i);
}

// ---- the choices of the view, the reason chosen, the table

function chips() {
  const box = $('feats'), now = view.features.join();
  if (box.dataset.now === now) return;
  box.dataset.now = now;
  if (!box.children.length) {
    box.innerHTML = run.names.map((name, j) => `<label><input type="checkbox" value="${j}">${esc(name)}</label>`).join('');
  }
  const shown = new Set(view.features);
  for (const input of box.querySelectorAll('input')) input.checked = shown.has(Number(input.value));
  $('every').disabled = shown.size === run.names.length;
  $('none').disabled = !shown.size;
}

function chosenEnds() {
  $('ends').innerHTML = Object.entries(view.ends).map(([which, cell]) => {
    const [j, side] = which.split(':');
    return tag('button', { type: 'button', 'data-which': which, 'aria-label': 'remove' },
      `${esc(run.names[j])} ${side === 'lo' ? 'from' : 'up to'} ${end(Number(j), side, cell)} ×`);
  }).join('');
  for (const button of $('ends').children) {
    button.onclick = () => { delete view.ends[button.dataset.which]; view.page = 0; draw(); };
  }
}

function one() {
  const i = view.reason;
  if (i === null) { $('one').innerHTML = ''; return; }
  const bounded = [], rest = [];
  run.names.forEach((name, j) => {
    if (free(i, j)) rest.push(name); else bounded.push(`<b>${esc(name)}</b> ${esc(interval(i, j))}`);
  });
  const others = rest.length > 12 ? `the other ${rest.length} features` : rest.join(', ');
  const what = isSure(i) ? `certified maximal at node ${num(run.certified[i])}: no interval can be widened`
    : 'not certified yet: a larger reason may take its place';
  $('one').innerHTML = `<div class="one${isSure(i) ? '' : ' dash'}">`
    + `Reason ${i + 1}: ${bounded.join(' · ') || 'every point'}`
    + (rest.length && bounded.length ? `; <span class="free">${esc(others)} free</span>` : '')
    + `<p class="hint">Every point of this box has the class ${esc(run.classes[run.class])}. `
    + `Found at node ${num(run.found[i])}, ${what}.</p></div>`;
}

function table(some, page, pages) {
  const { features, page: at } = view, hidden = features.length < run.names.length;
  $('range').textContent = !some.length ? 'no reason'
    : `${num(at * PER + 1)}–${num(at * PER + page.length)} of ${num(some.length)}`;
  $('prev').disabled = at === 0;
  $('next').disabled = at >= pages - 1;
  const number = n => tag('td', { class: 'n' }, n);
  const kind = i => (isSure(i) ? '' : 'pend') + (i === view.reason ? ' sel' : '');
  $('rtable').innerHTML = '<thead><tr><th class="n">#</th><th class="n">found at node</th>'
    + `<th class="n">certified at node</th>${features.map(j => `<th>${esc(run.names[j])}</th>`).join('')}`
    + `${hidden ? `<th class="n">${features.length ? 'others' : 'features'} bounded</th>` : ''}</tr></thead><tbody>`
    + page.map(i => tag('tr', { tabindex: 0, 'data-i': i, class: kind(i) },
      number(i + 1) + number(num(run.found[i])) + number(isSure(i) ? num(run.certified[i]) : 'not yet')
      + features.map(j => `<td>${esc(interval(i, j)) || '<span class="free">free</span>'}</td>`).join('')
      + (hidden ? number(run.bounded[i] - sum(features.map(j => !free(i, j)))) : ''))).join('') + '</tbody>';
  for (const row of $('rtable').tBodies[0].rows) {
    const i = Number(row.dataset.i), choose = () => {
      view.reason = i;
      draw();
      $('rtable').querySelector(`[data-i="${i}"]`)?.focus({ preventScroll: true });
    };
    row.onpointerenter = () => alone(i);
    row.onpointerleave = () => alone(null);
    row.onclick = choose;
    row.onkeydown = event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); choose(); } };
  }
}

// ---------------------------------------------------------------- the trees

/** The nodes from the root to the leaf that the sample reaches. */
function path(tree) {
  const way = [0];
  while (!tree[way.at(-1)].v) {
    const node = tree[way.at(-1)];
    way.push(run.home[node.f] < node.q ? node.l : node.r);
  }
  return way;
}

/** The nodes at which some point of a box arrives. */
function reached(tree, i) {
  const out = new Set();
  const go = (at, box) => {
    out.add(at);
    const { v, f, q, l, r } = tree[at];
    if (v) return;
    const [a, b] = box[f], part = ends => box.map((ends0, j) => (j === f ? ends : ends0));
    if (a < q) go(l, part([a, Math.min(b, q - 1)]));
    if (b >= q) go(r, part([Math.max(a, q), b]));
  };
  go(0, run.names.map((_, j) => [lo(i, j), hi(i, j)]));
  return out;
}

/** What a leaf adds, or a sum, without its sign: the integers of the instance in the unit of the library. */
const size = y => (run.unit === 1 ? num(Math.abs(y)) : Math.abs(y / run.unit).toFixed(3));

/** What a leaf says: a class, and with it a share of the votes or a value to add. */
function says(v, t) {
  if (run.vote !== 'sums') {
    const c = v.indexOf(Math.max(...v)), name = className(run.classes[c]), share = `${Math.round(100 * v[c] / sum(v))}%`;
    return run.vote === 'hard' ? { name, more: '', text: name } : { name, more: share, text: `${name} ${share}` };
  }
  const far = v.map(Math.abs), k = v.length, most = Math.max(...far);
  const c = most ? far.indexOf(most) : k === 2 ? 1 : t % k;
  const name = className(run.classes[c]), more = `${v[c] < 0 ? '−' : '+'}${size(v[c])}`;
  return { name, more, text: `${more} to ${name}` };
}

/** What the trees say together of the sample: the classes with the most, if they are many. */
function votes() {
  const total = run.trees.reduce((all, tree) => tree[path(tree).at(-1)].v.map((y, c) => all[c] + y), run.constants);
  const all = sum(total), trees = many(run.trees.length, 'tree');
  const [what, read] = {
    hard: [`the votes of the ${trees}`, num],
    soft: [`the mean votes of the ${trees}`, y => `${(100 * y / all).toFixed(1)}%`],
    sums: ['the sums', y => `${y < 0 ? '−' : ''}${size(y)}`],
  }[run.vote];
  const order = total.map((y, c) => [y, c]).sort((a, b) => b[0] - a[0]), shown = order.slice(0, order.length > 5 ? 4 : 5);
  return `For the sample, ${what} are ${shown.map(([y, c]) => `${read(y)} for ${className(run.classes[c])}`).join(', ')}`
    + (shown.length < order.length ? `, the first ${shown.length} of ${order.length} classes` : '');
}

function trees() {
  if (!$('o-trees').open || !run.nodes) return;
  const { trees: all, vote, classes } = run, i = view.reason, k = classes.length;
  view.tree = Math.min(view.tree, all.length - 1);
  const drawn = `${i}:${view.tree}`;
  if (run.drawnTrees === drawn && $('ttable')) return;
  run.drawnTrees = drawn;
  const rounds = vote === 'sums' && k > 2 && all.length % k === 0 && run.training;
  const bar = v => (vote !== 'soft' ? '' : `<span class="vbar">${v.map((y, c) => [y, c]).sort((a, b) => b[0] - a[0])
    .map(([y], q) => (y ? `<i class="${q ? '' : 'top'}" style="flex:${y / sum(v)}"></i>` : '')).join('')}</span>`);
  const rows = all.map((tree, t) => {
    const leaf = tree[path(tree).at(-1)].v, count = tree.filter(node => node.v).length;
    const arrive = i === null ? '' : [...reached(tree, i)].filter(at => tree[at].v).length;
    return `<tr tabindex="0" data-t="${t}" class="${t === view.tree ? 'sel' : ''}"><td class="n">${t + 1}</td>`
      + (rounds ? `<td class="n">${Math.floor(t / k) + 1}</td>` : '')
      + `<td><span class="vote">${bar(leaf)}${esc(says(leaf, t).text)}</span></td><td class="n">${count}</td>`
      + `<td class="n">${arrive}</td></tr>`;
  });
  const scrolled = $('ttable')?.scrollTop ?? 0, reason = i === null ? '' : `reason ${i + 1}`;
  $('tout').innerHTML = `<p class="says" style="margin:8px 0 8px">${esc(votes())}: the class is
      <b>${esc(classes[run.class])}</b>.</p>
    <div class="tablebox" id="ttable"><table>
      <thead><tr><th class="n">tree</th>${rounds ? '<th class="n">round</th>' : ''}
        <th>${vote === 'sums' ? 'adds' : 'votes'}, for the sample</th><th class="n">leaves</th>
        <th class="n">${reason && `reached by ${reason}`}</th></tr></thead>
      <tbody>${rows.join('')}</tbody></table></div>
    <div class="part">Tree ${view.tree + 1}</div>
    <div class="legend"><span><i></i>the path of the sample</span>
      ${reason && `<span><i style="border-color:#9cc0ee"></i>what the points of ${reason} reach</span>`}
      <span>left: the test holds</span></div>
    <div class="treebox">${picture(all[view.tree], view.tree, i)}</div>`;
  $('ttable').scrollTop = scrolled;
  const choose = t => {
    view.tree = Math.max(0, Math.min(all.length - 1, t));
    trees();
    $('ttable').querySelector(`[data-t="${view.tree}"]`).focus();
  };
  $('ttable').onclick = event => { const row = event.target.closest('[data-t]'); if (row) choose(Number(row.dataset.t)); };
  $('ttable').onkeydown = event => {
    const by = { ArrowDown: 1, ArrowUp: -1 }[event.key];
    if (by) { event.preventDefault(); choose(view.tree + by); }
  };
  const box = $('tout').querySelector('.treebox'), leaf = box.querySelector('.leaf.on');
  if (leaf) box.scrollLeft = Number(leaf.dataset.x) - box.clientWidth / 2;
}

function picture(tree, t, i) {
  const on = new Set(path(tree)), inside = i === null ? null : reached(tree, i), wide = 104, tall = 72, x = [], y = [];
  let leaves = 0, deep = 0;
  const put = (at, depth) => {
    const { v, l, r } = tree[at];
    deep = Math.max(deep, depth);
    y[at] = 24 + depth * tall;
    if (v) { x[at] = (leaves++ + 0.5) * wide; return; }
    put(l, depth + 1);
    put(r, depth + 1);
    x[at] = (x[l] + x[r]) / 2;
  };
  put(0, 0);
  const kind = at => (on.has(at) ? ' on' : '') + (!inside ? '' : inside.has(at) ? ' in' : ' out'), parts = [];
  tree.forEach((node, at) => {
    if (node.v || x[at] === undefined) return;
    for (const child of [node.l, node.r]) {
      parts.push(tag('line', { class: on.has(at) && on.has(child) ? 'on' : inside?.has(child) ? 'in' : '',
        x1: x[at], y1: y[at] + 14, x2: x[child], y2: y[child] - (tree[child].v ? 18 : 14) }));
    }
  });
  tree.forEach((node, at) => {
    if (x[at] === undefined) return;
    const text = (dy, s, more = {}) => tag('text', { x: x[at], y: y[at] + dy, 'text-anchor': 'middle', ...more }, esc(s));
    const box = (w, h) => tag('rect', { x: x[at] - w / 2, y: y[at] - h / 2, width: w, height: h, rx: 5 });
    if (node.v) {
      const { name, more } = says(node.v, t), short = name.length > 13 ? `${name.slice(0, 12)}…` : name;
      parts.push(tag('g', { class: `leaf${kind(at)}`, 'data-x': x[at] },
        box(94, 36) + text(more ? -2 : 4, short, { 'font-weight': 600 }) + (more && text(12, more, { class: 's' }))));
    } else {
      const test = `${run.names[node.f]} ${run.below ? '<' : '≤'} ${run.thresholds[node.f][node.q - 1]}`;
      parts.push(tag('g', { class: kind(at).trim() }, box(Math.max(94, 6.3 * test.length + 14), 28) + text(4, test)));
    }
  });
  const size = { width: Math.max(leaves * wide, 240), height: deep * tall + 50 };
  return tag('svg', { ...size, role: 'img', 'aria-label': `tree ${t + 1}` }, parts.join(''));
}

// ---------------------------------------------------------------- the page

(async () => {
  try {
    for (const line of await lines('../ensembles/descriptions.jsonl')) {
      const description = JSON.parse(line);
      descriptions.set(description.ensemble, description);
    }
  } catch (error) {
    $('rout').innerHTML = `<p class="says bad">The page cannot read the files of the repository
        (${esc(error.message)}). A browser reads them only from a server. In the folder of the repository write</p>
      <pre>python3 -m http.server</pre><p class="says" style="margin-top:12px">and open http://localhost:8000/web/</p>`;
    $('go').disabled = true;
    return;
  }
  $('o-trees').ontoggle = () => { if (run?.nodes) trees(); };
  addEventListener('resize', () => { if (run?.nodes) draw(); });
  fillForm();
  start();
})();
