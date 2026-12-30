// Trains outside the thread of the page: Python, scikit-learn and XGBoost, compiled to WebAssembly by the
// Pyodide project, and train.py. The browser downloads them once, about 29 MB; the dataset goes nowhere.
const LIBRARIES = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/';

const ready = (async () => {
  const { loadPyodide } = await import(`${LIBRARIES}pyodide.mjs`);
  const python = await loadPyodide({ indexURL: LIBRARIES });
  await python.loadPackage(['scikit-learn', 'xgboost'], { messageCallback() {}, errorCallback() {} });
  const code = await fetch('train.py');
  if (!code.ok) throw new Error('train.py is not beside this page');
  python.FS.writeFile('train.py', await code.text());
  const module = python.pyimport('train');
  postMessage({ ready: true });
  return module;
})();
ready.catch(error => postMessage({ lost: error.message }));

const calls = {
  train: (train, { x, y, names, classes, rows, choice }) => ({
    trained: JSON.parse(train.train_from_page(x, y, rows, JSON.stringify({ names, classes, choice }))),
  }),
  samples: (train, { places }) => ({ samples: JSON.parse(train.samples(places)) }),
};

onmessage = async ({ data }) => {
  const train = await ready;
  try {
    postMessage(calls[data.call](train, data));
  } catch (error) {
    // the last line of what Python says: the kind of the error and its words
    postMessage({ failed: error.message.trim().split('\n').at(-1).replace(/^\w*(Error|Exception): /, '') });
  }
};
