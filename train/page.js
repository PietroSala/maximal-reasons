'use strict';
/* The page that trains an ensemble on a dataset of the reader.

   It reads a CSV file, asks which column has the class, which rows are left out of the training and
   which ensemble to train, and gives the numbers to train.py, which runs in worker.js. From what
   comes back it makes a file of instances, one for each row chosen, which the page of ../web/ opens. */

const $ = id => document.getElementById(id);
const esc = text => String(text).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const num = n => Number(n).toLocaleString('en-US');
const many = (n, one, more = one + 's') => `${num(n)} ${n === 1 ? one : more}`;
const percent = (part, whole) => (whole ? `${(100 * part / whole).toFixed(1).replace(/\.0$/, '')}%` : '—');
const tag = (name, attributes, inside = '') =>
  `<${name}${Object.entries(attributes).map(([key, value]) => ` ${key}="${value}"`).join('')}>${inside}</${name}>`;

// ---------------------------------------------------------------- the file

const SEPARATORS = [[',', 'comma'], [';', 'semicolon'], ['\t', 'tab'], ['|', 'vertical bar']];
const NUMBER = /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i;
const MISSING = /^(\?|na|n\/a|nan|null)?$/i;

/** The text of a file: in UTF-8, in UTF-16 if the file says so, or else in the old encoding of Windows. */
function decoded(bytes) {
  const starts = (...first) => first.every((byte, i) => bytes[i] === byte);
  if (starts(0x50, 0x4b) || starts(0xd0, 0xcf)) {
    throw new Error('This is a workbook or an archive, not a CSV file. Save the sheet as CSV and open that.');
  }
  if (starts(0xff, 0xfe)) return new TextDecoder('utf-16le').decode(bytes);
  if (starts(0xfe, 0xff)) return new TextDecoder('utf-16be').decode(bytes);
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    return new TextDecoder('windows-1252').decode(bytes);
  }
}

/** The records of a text, each with its line in the file. A field in quotes may hold separators, ends of
    lines and, doubled, quotes. Empty lines are no records. */
function records(text, separator) {
  const s = separator === '\t' ? '\\t' : `\\${separator}`, end = `(${s}|\\r\\n?|\\n|$)`;
  const field = new RegExp(` *"((?:[^"]|"")*)" *${end}|([^${s}\\r\\n]*)${end}`, 'y');
  const all = [];
  let fields = [], line = 1, first = 1, after = '\n';
  while (field.lastIndex < text.length) {
    const [whole, quoted, afterQuotes, plain, afterPlain] = field.exec(text);
    fields.push(quoted === undefined ? plain.trim() : quoted.replaceAll('""', '"').trim());
    after = quoted === undefined ? afterPlain : afterQuotes;
    if (quoted !== undefined || after !== separator) line += whole.match(/\r\n?|\n/g)?.length ?? 0;
    if (after !== separator) {
      all.push({ fields, line: first });
      [fields, first] = [[], line];
    }
  }
  if (after === separator) all.push({ fields: [...fields, ''], line: first });
  return all.filter(({ fields: [one, ...others] }) => others.length || one);
}

/** The value that most members of a list have, and how many have it. */
function commonest(list) {
  const counts = new Map();
  for (const x of list) counts.set(x, (counts.get(x) ?? 0) + 1);
  return [...counts].reduce((a, b) => (b[1] > a[1] ? b : a), [undefined, 0]);
}

/** How a file seems to be written: its separator, its decimal sign, and whether its first line has the names. */
function guess(text) {
  let head = text.slice(0, 200000);
  if (head.length < text.length) head = head.slice(0, head.lastIndexOf('\n') + 1) || head;
  const fits = [';', '\t', '|', ','].map(separator => {
    const lines = records(head, separator).map(({ fields }) => fields);
    const [width, count] = commonest(lines.map(fields => fields.length));
    return { separator, lines, fit: width > 1 ? count / lines.length : 0 };
  });
  const { separator, lines: [first, ...rest] } = fits.find(({ fit }) => fit > 0.9)
    ?? fits.reduce((a, b) => (b.fit > a.fit ? b : a));
  const some = form => rest.some(fields => fields.some(field => form.test(field)));
  const decimal = separator !== ',' && some(/^[+-]?\d*,\d+$/) && !some(/^[+-]?\d*\.\d+$/) ? ',' : '.';
  const isNumber = field => NUMBER.test(decimal === ',' ? field.replace(',', '.') : field);
  // a name stands above numbers and is none, or above a few words that come again and again and is none of them;
  // where no column has numbers, the first line is of names
  const under = first.map((_, j) => rest.map(fields => fields[j] ?? '').filter(field => !MISSING.test(field)));
  const numeric = under.map(known => known.length > 0 && known.filter(isNumber).length > known.length / 2);
  const isName = (field, j) => !MISSING.test(field) && (numeric[j] ? !isNumber(field)
    : new Set(under[j]).size <= under[j].length / 2 && !under[j].includes(field));
  return { separator, decimal, header: !numeric.includes(true) || first.some(isName) };
}

/** The rows and the columns of a file that is read in a given way. A column has its values as numbers, NaN
    where there is none, and says why it is not proposed as a feature, if it is not. */
function table(text, { separator, decimal, header }) {
  const all = records(text, separator), first = header ? all.shift()?.fields ?? [] : [];
  const width = header ? first.length : commonest(all.map(({ fields }) => fields.length))[0] ?? 0;
  if (all.length === 0) throw new Error('The file has no rows.');
  if (width < 2) throw new Error('The file has one column only: is the separator the right one?');
  const taken = new Set(), names = Array.from({ length: width }, (_, j) => {
    const name = first[j] || `x${j + 1}`;
    let free = name;
    for (let k = 2; taken.has(free); k++) free = `${name} (${k})`;
    taken.add(free);
    return free;
  });
  const rows = all.map(({ fields, line }) => ({ fields, line, broken: fields.length !== width }));
  const whole = rows.filter(row => !row.broken).length;
  const columns = names.map((name, j) => {
    const values = new Float64Array(rows.length).fill(NaN), seen = new Set();
    let known = 0, numbers = 0, ahead = NaN, counts = true;
    rows.forEach(({ fields, broken }, i) => {
      if (broken || MISSING.test(fields[j])) return;
      known++;
      const field = decimal === ',' ? fields[j].replace(',', '.') : fields[j];
      if (seen.size < 2) seen.add(field);
      if (!NUMBER.test(field) || !Number.isFinite(Math.fround(Number(field)))) return;
      numbers++;
      values[i] = Number(field);
      if (known === 1) ahead = values[i] - i;
      counts &&= values[i] - i === ahead;
    });
    const text = numbers < 0.95 * known, why = known === 0 ? 'empty' : text ? 'text'
      : seen.size === 1 ? 'one value only' : known > 2 && counts ? 'it counts the rows'
        : known < whole / 2 ? 'mostly empty' : '';
    return { name, values, text: text || known === 0, odd: text ? 0 : known - numbers, missing: whole - known, why };
  });
  return { rows, columns };
}

/** The column that seems to have the class: by its name, or the last or the first one with more values than one
    and not too many, or else the one of these with the fewest values. */
function classColumn({ rows, columns }) {
  const different = columns.map((_, j) => new Set(rows.filter(row => !row.broken && !MISSING.test(row.fields[j]))
    .map(({ fields }) => fields[j])).size);
  const fits = j => different[j] > 1 && different[j] <= Math.max(2, Math.min(50, rows.length / 2));
  const last = columns.length - 1, some = [...columns.keys()].filter(fits);
  const named = some.find(j => /^(class|classe|label|target|species|variety|outcome|diagnosis|y)$/i.test(columns[j].name));
  return named ?? (fits(last) ? last : fits(0) ? 0 : some.sort((a, b) => different[a] - different[b])[0] ?? last);
}

// ---------------------------------------------------------------- what is asked

const KINDS = { hard: 'random forest, hard vote', soft: 'random forest, soft vote', boosted: 'boosted trees' };
/** The options of the two libraries, by the names that they have there. */
const OPTIONS = {
  forest: [
    { key: 'random_state', name: 'Seed of the forest', value: 1, least: 0, most: 2 ** 32 - 1, whole: true },
    { key: 'max_features', name: 'Features tried at each test', value: 'sqrt',
      among: [['sqrt', 'the square root of all'], ['log2', 'the logarithm of all'], ['all', 'all']] },
    { key: 'min_samples_leaf', name: 'Least rows in a leaf', value: 1, least: 1, most: 1e6, whole: true },
    { key: 'bootstrap', name: 'Rows of each tree', value: 'drawn',
      among: [['drawn', 'drawn again for each tree'], ['same', 'all, for every tree']] },
  ],
  boosted: [
    { key: 'learning_rate', name: 'Learning rate', value: 0.3, least: 0.001, most: 1 },
    { key: 'reg_lambda', name: 'Penalty on the leaves, lambda', value: 1, least: 0, most: 1e6 },
    { key: 'gamma', name: 'Least gain of a test, gamma', value: 0, least: 0, most: 1e6 },
    { key: 'min_child_weight', name: 'Least weight of a leaf', value: 1, least: 0, most: 1e6 },
  ],
};
const PAGE = 50, SAMPLES = 20, CLASSES = 100, DEEPEST = 5, TREES = 1000;

const asked = {
  how: null, column: 0, features: new Set(), test: 'random', percent: 30, seed: 1, stratified: true,
  chosen: new Set(), kind: 'hard', depth: 3, size: 20,
  options: Object.fromEntries(Object.values(OPTIONS).flat().map(({ key, value }) => [key, value])),
};
let data = null;                   // the file: its name, its text, its rows and its columns
let made = null;                   // the last ensemble, or the one in training: its choices and what came back
const view = { page: 0, rows: 'all', samples: 0, which: 'all' };

/** The rows that can be used, the classes, and the class of each row by its place among them. */
function used() {
  const label = i => data.rows[i].fields[asked.column] ?? '';
  const features = [...asked.features].sort((a, b) => a - b), rows = [], out = new Map();
  data.rows.forEach((row, i) => {
    const gap = features.find(j => Number.isNaN(data.columns[j].values[i]));
    if (row.broken) out.set(i, `${many(row.fields.length, 'field')} in place of ${data.columns.length}`);
    else if (MISSING.test(label(i))) out.set(i, 'no class');
    else if (gap !== undefined) out.set(i, `no number in ${data.columns[gap].name}`);
    else rows.push(i);
  });
  const counts = new Map();
  for (const i of rows) counts.set(label(i), (counts.get(label(i)) ?? 0) + 1);
  const all = [...counts.keys()], numeric = all.every(c => NUMBER.test(c));
  const classes = all.sort((a, b) => (numeric ? a - b : 0) || (a < b ? -1 : a > b ? 1 : 0));
  return { rows, out, features, classes, counts, label };
}

/** Why the training cannot start with these choices, or nothing. */
function wrong({ rows, features, classes, counts, label }) {
  const inside = (value, least, most, whole) => value >= least && value <= most && (!whole || Number.isInteger(value));
  const last = data.columns[asked.column].name;
  if (!features.length) return 'No feature is chosen.';
  if (rows.length === 0) return 'Every row has something missing: look at the rows left out, on the right.';
  if (classes.length < 2) return `The column ${last} has one class only.`;
  if (classes.length > CLASSES) return `The column ${last} has ${num(classes.length)} different values: is it a number to predict, and not a class?`;
  if (asked.test === 'random') {
    if (!inside(asked.percent, 1, 90)) return 'The test part goes from 1% to 90% of the rows.';
    if (!inside(asked.seed, 0, 2 ** 32 - 1, true)) return 'The seed is a whole number from 0 to 4,294,967,295.';
    const test = Math.ceil(asked.percent / 100 * rows.length), alone = classes.find(c => counts.get(c) < 2);
    if (test >= rows.length) return 'No row is left for the training.';
    if (asked.stratified && alone !== undefined) return `The class ${alone} has one row only, which cannot be in both parts: leave it out of the file, or do not ask for the same share of each class.`;
    if (asked.stratified && Math.min(test, rows.length - test) < classes.length) return `With ${many(classes.length, 'class', 'classes')} each part needs at least ${classes.length} rows.`;
  } else {
    const test = rows.filter(i => asked.chosen.has(i));
    if (!test.length) return 'No row is chosen for the test part: write their numbers, or click them in the table.';
    const gone = classes.find(c => rows.every(i => label(i) !== c || asked.chosen.has(i)));
    if (gone !== undefined) return `All the rows of the class ${gone} are in the test part: none is left for the training.`;
  }
  if (!inside(asked.size, 1, TREES, true)) return `The ${asked.kind === 'boosted' ? 'rounds' : 'trees'} go from 1 to ${num(TREES)}.`;
  for (const { key, name, among, least, most, whole } of OPTIONS[asked.kind === 'boosted' ? 'boosted' : 'forest']) {
    if (!among && !inside(asked.options[key], least, most, whole)) return `${name}: ${whole ? 'a whole number' : 'a number'} from ${num(least)} to ${num(most)}.`;
  }
  return '';
}

/** Some numbers of rows as text, "3, 17, 40-52", and back. */
function ranges(rows) {
  const list = [...rows].sort((a, b) => a - b), parts = [];
  for (let i = 0, k; i < list.length; i = k + 1) {
    for (k = i; list[k + 1] === list[k] + 1;) k++;
    parts.push(k > i ? `${list[i] + 1}-${list[k] + 1}` : `${list[i] + 1}`);
  }
  return parts.join(', ');
}

function rowsOf(text) {
  const rows = new Set();
  for (const part of text.replace(/\s*[-–]\s*/g, '-').split(/[\s,;]+/).filter(Boolean)) {
    const [, from, to = from] = /^(\d+)(?:-(\d+))?$/.exec(part) ?? [];
    if (from === undefined) throw new Error(`"${part}" is not the number of a row.`);
    if (Number(from) < 1 || Number(to) > data.rows.length || Number(to) < Number(from)) {
      throw new Error(`The rows go from 1 to ${num(data.rows.length)}.`);
    }
    for (let i = Number(from); i <= Number(to); i++) rows.add(i - 1);
  }
  return rows;
}

/** The field with the rows of the test part, unless what the reader wrote there is not understood. */
function writeRows() {
  if (!$('bad-rows').textContent) $('rows').value = ranges(asked.chosen);
}

// ---------------------------------------------------------------- the form

function choices(box, options, now, choose) {
  box.innerHTML = options.map(([value, text]) => {
    const on = String(value) === String(now);
    return tag('button', { type: 'button', 'data-v': esc(value), 'aria-pressed': on, class: on ? 'on' : '' }, esc(text));
  }).join('');
  for (const button of box.children) {
    button.onclick = () => {
      choose(button.dataset.v);
      form();
      box.querySelector('.on').focus();
    };
  }
}

const options = (list, now) => list.map(([value, text]) =>
  `<option value="${esc(value)}"${String(value) === String(now) ? ' selected' : ''}>${esc(text)}</option>`).join('');

/** Shows the choices, and what follows from them. */
function form() {
  $('asks').hidden = !data;
  if (!data) return;
  const now = used(), left = now.out.size, { how } = asked;
  $('about').innerHTML = `<b>${esc(data.name)}</b>: ${many(data.rows.length, 'row')}, ${many(data.columns.length, 'column')}`
    + (left ? `. ${left === 1 ? 'One row is' : `${num(left)} rows are`} left out: the table says why.` : '.');
  $('way').textContent = `${SEPARATORS.find(([s]) => s === how.separator)[1]}, decimal ${how.decimal === ',' ? 'comma' : 'point'}, `
    + (how.header ? 'names in the first line' : 'no names');
  $('separator').innerHTML = options(SEPARATORS, how.separator);
  $('decimal').innerHTML = options([['.', 'point, 5.1'], [',', 'comma, 5,1']], how.decimal);
  $('header').innerHTML = options([[true, 'the names of the columns'], [false, 'a row like the others']], how.header);

  $('column').innerHTML = options(data.columns.map(({ name }, j) => [j, name]), asked.column);
  const shown = now.classes.slice(0, 6).map(c => `${esc(c)} (${num(now.counts.get(c))})`).join(', ');
  $('classes').innerHTML = `${many(now.classes.length, 'class', 'classes')}: ${shown}${now.classes.length > 6 ? ', …' : ''}`;

  $('many').textContent = `${num(now.features.length)} of ${num(data.columns.length - 1)}`;
  $('features').innerHTML = data.columns.map(({ name, text, why, odd, missing }, j) => {
    if (j === asked.column) return '';
    const notes = [why, odd && `${many(odd, 'value')} not a number`, missing && why !== 'empty' && `${num(missing)} missing`]
      .filter(Boolean).join(', ');
    return `<label><input type="checkbox" value="${j}"${asked.features.has(j) ? ' checked' : ''}${text ? ' disabled' : ''}>`
      + `<span>${esc(name)}${notes ? ` <i>${esc(notes)}</i>` : ''}</span></label>`;
  }).join('');

  choices($('test'), [['random', 'drawn at random'], ['chosen', 'chosen by me']], asked.test, v => { asked.test = v; });
  $('t-random').hidden = asked.test !== 'random';
  $('t-chosen').hidden = asked.test !== 'chosen';
  if (document.activeElement !== $('rows')) writeRows();

  choices($('kind'), [['hard', 'hard vote'], ['soft', 'soft vote'], ['boosted', 'boosted']], asked.kind, v => { asked.kind = v; });
  choices($('depth'), Array.from({ length: DEEPEST }, (_, d) => [d + 1, d + 1]), asked.depth, v => { asked.depth = Number(v); });
  const boosted = asked.kind === 'boosted', k = now.classes.length;
  $('l-size').textContent = boosted ? 'Rounds' : 'Trees';
  $('what').textContent = {
    hard: 'A random forest. Each tree votes for one class, and the class with the most votes wins.',
    soft: 'A random forest. Each tree gives a share of its vote to each class, as in scikit-learn.',
    boosted: `The trees of XGBoost, which add up numbers: ${k > 2 ? `with ${k} classes, ${k} trees in each round` : 'one tree in each round'}.`,
  }[asked.kind];
  const shownNow = boosted ? 'boosted' : 'forest';
  if ($('options').dataset.of !== shownNow) {
    $('options').dataset.of = shownNow;
    $('options').innerHTML = OPTIONS[shownNow].map(({ key, name, among }) => `<label for="o-${key}">${name}</label>`
      + (among ? `<select id="o-${key}" data-key="${key}">${options(among, asked.options[key])}</select>`
        : `<input id="o-${key}" data-key="${key}" type="number" step="any" value="${asked.options[key]}">`)).join('');
  }
  button(now);
  rowsTable(now);
}

/** The button starts a training, or stops the one that is going. */
function button(now = used()) {
  const going = made?.state === 'going', why = going ? '' : wrong(now);
  $('go').textContent = going ? 'Stop' : made?.key === key() ? 'Train again' : 'Train the ensemble';
  $('go').classList.toggle('stop', going);
  $('go').disabled = Boolean(why);
  $('why').textContent = why;
}

/** The choices, as one text: is the ensemble on the page the one that the form asks for? */
const key = () => JSON.stringify([data?.at, asked], (_, value) => (value instanceof Set ? [...value].sort() : value));

/** Reads the file again, in the way that is asked. */
function read(how) {
  Object.assign(data, table(data.text, how));
  asked.how = how;
  asked.column = classColumn(data);
  asked.features = new Set([...data.columns.keys()].filter(j => j !== asked.column && !data.columns[j].why));
  asked.chosen = new Set();
  Object.assign(view, { page: 0, rows: 'all' });
}

async function openFile(name, bytes) {
  forget();
  try {
    const text = decoded(bytes).replace(/^\ufeff/, '');
    if (text.includes('\0')) throw new Error('This is not a text file.');
    if (!text.trim()) throw new Error('The file is empty.');
    data = { name, text, at: Date.now() };
    read(guess(text));
    libraries();                   // they come while the reader chooses
  } catch (error) {
    data = null;
    $('about').innerHTML = `<b>${esc(name)}</b>: <span class="bad">${esc(error.message)}</span>`;
    $('o-data').hidden = true;
  }
  $('intro').hidden = Boolean(data);
  form();
}

function fillForm() {
  const set = change => event => { change(event); form(); };
  $('open').onclick = () => $('file').click();
  $('file').onchange = async () => {
    const [file] = $('file').files;
    if (file) await openFile(file.name, new Uint8Array(await file.arrayBuffer()));
    $('file').value = '';
  };
  document.body.ondragover = event => event.preventDefault();
  document.body.ondrop = async event => {
    event.preventDefault();
    const [file] = event.dataTransfer.files;
    if (file) await openFile(file.name, new Uint8Array(await file.arrayBuffer()));
  };
  $('example').onclick = async () => openFile('iris.csv', new Uint8Array(await (await fetch('iris.csv')).arrayBuffer()));
  for (const [id, parse] of [['separator', String], ['decimal', String], ['header', v => v === 'true']]) {
    $(id).onchange = set(() => {
      try {
        read({ ...asked.how, [id]: parse($(id).value) });
        $('bad-way').textContent = '';
      } catch (error) {
        $('bad-way').textContent = error.message;
      }
    });
  }
  $('column').onchange = set(() => {
    const before = asked.column;
    asked.column = Number($('column').value);
    asked.features.delete(asked.column);
    if (!data.columns[before].why) asked.features.add(before);
  });
  $('features').onchange = set(({ target }) => asked.features[target.checked ? 'add' : 'delete'](Number(target.value)));
  $('percent').oninput = () => { asked.percent = $('percent').valueAsNumber; button(); };
  $('seed').oninput = () => { asked.seed = $('seed').valueAsNumber; button(); };
  $('stratified').onchange = () => { asked.stratified = $('stratified').checked; button(); };
  $('rows').oninput = () => {
    $('bad-rows').textContent = '';
    try {
      asked.chosen = rowsOf($('rows').value);
    } catch (error) {
      asked.chosen = new Set();
      $('bad-rows').textContent = error.message;
    }
    button();
    rowsTable();
  };
  $('rows').onblur = writeRows;    // and nothing more: the reader may be clicking on something else of the form
  $('size').oninput = () => { asked.size = $('size').valueAsNumber; button(); };
  $('options').oninput = ({ target }) => {
    asked.options[target.dataset.key] = target.type === 'number' ? target.valueAsNumber : target.value;
    button();
  };
  $('go').onclick = () => (made?.state === 'going' ? stop() : train());
  form();
}

// ---------------------------------------------------------------- the rows of the file

/** A part of a list, with the buttons to go to the others. */
function paged(list, page) {
  const last = Math.max(0, Math.ceil(list.length / PAGE) - 1), at = Math.min(page, last), from = at * PAGE;
  const part = list.slice(from, from + PAGE);
  const buttons = last === 0 ? '' : `<span class="push">${num(from + 1)} to ${num(from + part.length)} of ${num(list.length)}</span>`
    + `<button type="button" class="ghost" data-page="${at - 1}"${at === 0 ? ' disabled' : ''}>Before</button>`
    + `<button type="button" class="ghost" data-page="${at + 1}"${at === last ? ' disabled' : ''}>After</button>`;
  return { part, buttons };
}

/** The table of the file: the class, the features that are used, the rows of the test part and those left out. */
function rowsTable(now = used()) {
  $('o-data').hidden = false;
  const drawn = asked.test === 'random' && made?.state === 'made' && made.key === key() ? made.test : null;
  const test = asked.test === 'chosen' ? asked.chosen : drawn ?? new Set();
  const kinds = { all: ['all the rows', () => true], test: ['the test part', i => test.has(i)], out: ['the rows left out', i => now.out.has(i)] };
  const list = [...data.rows.keys()].filter(kinds[view.rows][1]), { part, buttons } = paged(list, view.page);
  const columns = [asked.column, ...[...data.columns.keys()].filter(j => j !== asked.column)];
  const cell = (row, j) => {
    const { text } = data.columns[j], off = j !== asked.column && !asked.features.has(j);
    return tag('td', { class: `${text || j === asked.column ? '' : 'n'}${off ? ' off' : ''}` }, esc(row.fields[j] ?? ''));
  };
  $('dout').innerHTML = `<div class="tools"><label for="which-rows">Show</label><select id="which-rows">${options(
    Object.entries(kinds).map(([kind, [name]]) => [kind, name]), view.rows)}</select>`
    + `${asked.test === 'chosen' ? 'Click a row to put it in the test part, or to take it out.' : ''}${buttons}</div>`
    + (list.length === 0 ? `<p class="hint">${view.rows === 'out' ? 'No row is left out.' : 'The test part is drawn when the ensemble is trained.'}</p>`
      : `<div class="tablebox"><table class="${asked.test === 'chosen' ? 'pick-rows' : ''}"><thead><tr><th class="n">row</th><th></th>${columns.map(j =>
        tag('th', { class: `${data.columns[j].text || j === asked.column ? '' : 'n'}${j === asked.column ? ' cls' : asked.features.has(j) ? '' : ' off'}` },
          esc(data.columns[j].name) + (j === asked.column ? ' · class' : ''))).join('')}</tr></thead><tbody>${part.map(i =>
        `<tr data-row="${i}" class="${now.out.has(i) ? 'out' : test.has(i) ? 'sel' : ''}"><td class="n">${num(i + 1)}</td><td>${
          now.out.has(i) ? `<span class="badge cut">${esc(now.out.get(i))}</span>` : test.has(i) ? '<span class="badge">test</span>' : ''}</td>${
          columns.map(j => cell(data.rows[i], j)).join('')}</tr>`).join('')}</tbody></table></div>`);
  $('which-rows').onchange = event => { Object.assign(view, { rows: event.target.value, page: 0 }); rowsTable(); };
  $('dout').onclick = ({ target }) => {
    const page = target.closest('[data-page]'), row = target.closest('[data-row]');
    if (page) {
      view.page = Number(page.dataset.page);
      rowsTable();
    } else if (row && asked.test === 'chosen' && !now.out.has(Number(row.dataset.row))) {
      const i = Number(row.dataset.row);
      $('bad-rows').textContent = '';
      asked.chosen[asked.chosen.has(i) ? 'delete' : 'add'](i);
      form();
    }
  };
}

// ---------------------------------------------------------------- the training

let worker = null, waiting = null, state = '';

/** The worker with the libraries: it starts to load them when a file is opened. */
function libraries() {
  if (worker) return;
  worker = new Worker('worker.js', { type: 'module' });
  state = 'loading';
  worker.onmessage = ({ data: said }) => {
    if (said.ready) state = 'ready';
    else if (said.lost) lost(said.lost);
    else waiting?.(said);
    progress();
  };
  worker.onerror = event => lost(event.message || 'the worker did not start');
}

function lost(message) {
  worker?.terminate();
  [worker, state] = [null, ''];
  waiting?.({ failed: `The libraries cannot be loaded from cdn.jsdelivr.net: ${message}` });
}

/** Puts a question to the worker and waits for its answer. */
async function ask(question) {
  libraries();
  worker.postMessage(question);
  const said = await new Promise(done => { waiting = done; });
  waiting = null;
  if (said.failed) throw new Error(said.failed);
  return said;
}

function progress() {
  if (made?.state !== 'going') return;
  const seconds = Math.floor((Date.now() - made.since) / 1000);
  $('eout').innerHTML = `<p class="says">${state === 'ready' ? 'Training' : 'Loading Python, scikit-learn and XGBoost: about 29 MB the first time, then the browser keeps them'}… ${seconds} s</p>`;
}

async function train() {
  const now = used(), place = new Map(now.rows.map((row, i) => [row, i])), { rows, features, classes, label } = now;
  if (wrong(now)) return;
  forget();
  const mine = made = { state: 'going', key: key(), since: Date.now(), ...now, name: data.name.replace(/\.[^.]*$/, ''),
    kind: asked.kind, depth: asked.depth, size: asked.size };
  $('o-ensemble').hidden = false;
  const clock = setInterval(progress, 500);
  progress();
  button(now);
  const x = new Float64Array(rows.length * features.length);
  rows.forEach((row, i) => features.forEach((j, f) => { x[i * features.length + f] = data.columns[j].values[row]; }));
  const boosted = asked.kind === 'boosted', given = {};
  for (const { key: name } of OPTIONS[boosted ? 'boosted' : 'forest']) given[name] = asked.options[name];
  const inPython = boosted ? given : { ...given, max_features: given.max_features === 'all' ? null : given.max_features,
    bootstrap: given.bootstrap === 'drawn' };
  const test = asked.test === 'random' ? { percent: asked.percent, seed: asked.seed, stratified: asked.stratified }
    : { rows: rows.filter(row => asked.chosen.has(row)) };
  const said = { file: data.name, class: data.columns[asked.column].name, kind: asked.kind, depth: asked.depth, size: asked.size,
    options: inPython, test: test.rows ? { rows: test.rows.map(row => row + 1) } : test };
  try {
    const { trained } = await ask({ call: 'train', x, y: Int32Array.from(rows, row => classes.indexOf(label(row))),
      rows: Int32Array.from(rows, row => row + 1), names: features.map(j => data.columns[j].name), classes,
      choice: { kind: asked.kind, depth: asked.depth, size: asked.size, name: mine.name, options: inPython, said,
        test: test.rows ? { rows: test.rows.map(row => place.get(row)) } : test } });
    if (made !== mine) return;
    Object.assign(mine, { state: 'made', trained, test: new Set(trained.test.map(i => rows[i])),
      samples: new Set([...trained.test.keys()].slice(0, SAMPLES)), before: rows });
    Object.assign(view, { samples: 0, which: 'all' });
    ensemblePart();
    filePart();
    $('o-data').open = false;
  } catch (error) {
    if (made !== mine) return;
    mine.state = 'failed';
    $('eout').innerHTML = `<p class="says bad">No ensemble: ${esc(error.message)}</p>`;
  } finally {
    clearInterval(clock);
    if (made === mine) form();
  }
}

/** Ends the training: Python stops with its worker, and the next one loads the libraries again, from the browser. */
function stop() {
  worker?.terminate();
  [worker, waiting, state] = [null, null, ''];
  forget();
  libraries();
  form();
}

function forget() {
  made = null;
  $('o-ensemble').hidden = $('o-file').hidden = true;
}

// ---------------------------------------------------------------- the ensemble

function ensemblePart() {
  const { trained: t, classes, kind, depth, size } = made, k = classes.length;
  const [training, test] = t.right, card = (value, words) => `<div class="card"><b>${value}</b><span>${words}</span></div>`;
  const table = Array.from({ length: k }, () => new Array(k).fill(0));
  t.test.forEach((i, at) => { table[classes.indexOf(made.label(made.before[i]))][t.classes[at]]++; });
  const [rowsOff, pointsOff] = t.others;
  $('eout').innerHTML = `<div class="head"><b>${esc(made.name)}</b><span class="of">${KINDS[kind]}, depth ${depth}, `
    + `${many(size, kind === 'boosted' ? 'round' : 'tree')}</span></div>`
    + `<p class="says">It gives the right class to ${num(test)} of the ${many(t.test.length, 'row')} of the test part.</p>`
    + `<div class="cards">${card(percent(test, t.test.length), 'right on the test part')}${card(percent(training, t.training), `right on the ${many(t.training, 'row')} of the training`)}`
    + `${card(num(t.trees), 'trees')}${card(num(t.leaves), 'leaves')}${card(num(t.thresholds), 'thresholds')}</div>`
    + `<div class="part">The test part: the class of the file, and the one given</div>`
    + `<div class="tablebox"><table class="counts"><thead><tr><th></th>${classes.map(c => `<th class="n">given ${esc(c)}</th>`).join('')}</tr></thead><tbody>${
      table.map((row, c) => `<tr><th>${esc(classes[c])}</th>${row.map((n, g) =>
        `<td class="n${n ? (g === c ? ' right' : ' off-class') : ' free'}">${num(n)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`
    + `<p class="hint">Trained by ${t.library}, in this page. ${rowsOff + pointsOff === 0
      ? `Its trees, written with whole numbers for the program, give the class of the library to every row, and to ${num(t.points)} points placed on the thresholds and just beside them.`
      : `Its trees are written with whole numbers for the program, and the library rounds its sums: near a tie the class may be another one. It is on ${many(rowsOff, 'row')} of ${num(made.before.length)}, and on ${num(pointsOff)} of ${num(t.points)} points placed on the thresholds and just beside them.`}</p>`;
  $('o-ensemble').open = true;
}

// ---------------------------------------------------------------- the file for the other page

const fileName = () => `${made.name}.${made.kind}.${made.depth}.${made.size}.jsonl`;

/** The rows of the test part, with a tick for those that go in the file, and their lines there. */
function filePart() {
  const { trained: t, classes, samples } = made, label = at => made.label(made.before[t.test[at]]);
  const right = at => label(at) === classes[t.classes[at]];
  const kinds = { all: ['all the test part', () => true], wrong: ['the rows with another class than theirs', at => !right(at)],
    in: ['the rows in the file', at => samples.has(at)] };
  const list = [...t.test.keys()].filter(kinds[view.which][1]), { part, buttons } = paged(list, view.samples);
  const line = new Map([...samples].sort((a, b) => a - b).map((at, i) => [at, i + 1])), n = samples.size;
  const bytes = n * (t.model.length + 24 * made.features.length + 400);
  $('fout').innerHTML = `<p class="says">The page of the maximal reasons explains one row at a time. Its file has a line for each row ticked here, with the whole ensemble.</p>`
    + `<div class="tools"><label for="which-samples">Show</label><select id="which-samples">${options(
      Object.entries(kinds).map(([kind, [name]]) => [kind, name]), view.which)}</select>`
    + `<button type="button" class="ghost" data-tick="all">Tick these ${num(list.length)}</button><button type="button" class="ghost" data-tick="none">Tick none</button>${buttons}</div>`
    + (list.length === 0 ? '<p class="hint">There is none.</p>' : `<div class="tablebox"><table class="pick-rows"><thead><tr><th></th><th class="n">row</th><th>class in the file</th><th>class given</th>`
      + `<th class="n">${made.kind === 'boosted' ? 'its probability' : 'its share of the votes'}</th><th class="n">line</th></tr></thead><tbody>${part.map(at =>
        `<tr data-at="${at}" class="${samples.has(at) ? 'sel' : ''}"><td><input type="checkbox" aria-label="row ${made.before[t.test[at]] + 1}"${samples.has(at) ? ' checked' : ''}></td>`
        + `<td class="n">${num(made.before[t.test[at]] + 1)}</td><td>${esc(label(at))}</td><td${right(at) ? '' : ' class="bad"'}>${esc(classes[t.classes[at]])}</td>`
        + `<td class="n">${percent(t.confidence[at], 1)}</td><td class="n">${line.get(at) ?? ''}</td></tr>`).join('')}</tbody></table></div>`)
    + `<div class="ends"><button type="button" class="main" id="save"${n ? '' : ' disabled'}>Save the file: ${many(n, 'row')}, about ${size(bytes)}</button>`
    + `<button type="button" class="ghost" id="hand"${n ? '' : ' disabled'}>Open it in the page of the maximal reasons</button></div>`
    + `<p class="hint" id="saying"></p>`;
  $('o-file').hidden = false;
  $('o-file').open = true;
  $('which-samples').onchange = event => { Object.assign(view, { which: event.target.value, samples: 0 }); filePart(); };
  $('fout').onclick = ({ target }) => {
    const page = target.closest('[data-page]'), row = target.closest('[data-at]'), tick = target.closest('[data-tick]');
    if (page) view.samples = Number(page.dataset.page);
    else if (row) samples[samples.has(Number(row.dataset.at)) ? 'delete' : 'add'](Number(row.dataset.at));
    else if (tick?.dataset.tick === 'none') samples.clear();
    else if (tick) list.forEach(at => samples.add(at));
    else return;
    filePart();
  };
  $('save').onclick = () => saying(async () => {
    const link = Object.assign(document.createElement('a'), { href: URL.createObjectURL(await fileOf()), download: fileName() });
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    return `Saved as ${fileName()}. In the page of the maximal reasons, open it from "An ensemble of yours".`;
  });
  $('hand').onclick = () => {
    const other = window.open('../web/', '_blank');    // now, while the click counts as one
    saying(() => hand(other));
  };
}

const size = bytes => (bytes < 1e6 ? `${Math.ceil(bytes / 1000)} kB` : `${(bytes / 1e6).toFixed(1)} MB`);

async function saying(work) {
  $('save').disabled = $('hand').disabled = true;
  $('saying').textContent = 'Writing the file…';
  let words;
  try {
    words = await work();
  } catch (error) {
    words = `No file: ${error.message}`;
  }
  if (!$('saying')) return;
  $('saying').textContent = words;
  $('save').disabled = $('hand').disabled = false;
}

/** The file: an instance on each line. The ensemble is the same on all; the samples are written in Python. */
async function fileOf() {
  const places = [...made.samples].sort((a, b) => a - b).map(at => made.trained.test[at]), { model } = made.trained;
  const { samples } = await ask({ call: 'samples', places });
  return new Blob(samples.flatMap(([before, after]) => [before, model, after]), { type: 'application/jsonl' });
}

/** Gives the file to the page of the maximal reasons, as if the reader had opened it there. */
async function hand(other) {
  if (!other) throw new Error('the browser did not open the other page. Save the file, and open it there');
  const file = await fileOf(), until = Date.now() + 20000;
  let input;
  while (!(input = other.document?.getElementById('file'))?.onchange) {
    if (other.closed || Date.now() > until) throw new Error('the other page is not there. Save the file, and open it there');
    await new Promise(done => setTimeout(done, 100));
  }
  const given = new other.DataTransfer();
  given.items.add(new other.File([file], fileName()));
  input.files = given.files;
  input.dispatchEvent(new other.Event('change'));
  return 'The other page has the file: its line 1 is the first row ticked here.';
}

fillForm();
