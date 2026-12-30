'use strict';
// One run of the program, outside the thread of the page. The program decides some nodes at a time,
// for about SLICE milliseconds, so that a stop is heard; what they have changed goes to the page.
const SLICE = 40;
let program = null, nodes = 0, budget = 0, some = 8, going = false;

// A copy of what the program has left in its memory (web/src/lib.rs, `Told`).
const list = (which, Kind) => new Kind(program.memory.buffer, program.list(which), program.size(which)).slice();
const text = () => new TextDecoder().decode(list(5, Uint8Array));

const calls = {
  async start({ module, instance, order, oracle, budget: most }) {
    program = (await WebAssembly.instantiate(module)).exports;
    const bytes = new TextEncoder().encode(instance);
    const at = program.room(bytes.length);
    new Uint8Array(program.memory.buffer).set(bytes, at);
    if (!program.start(order, oracle)) {
      postMessage({ failed: text() });
      return;
    }
    postMessage({ opened: { class: program.fact(1), thresholds: program.fact(2) } });
    budget = most;
    going = true;
    go();
  },
  stop() {
    if (going) postMessage({ stopped: true });
    going = false;
  },
  line({ budget: written }) {
    const done = program.line(written);
    postMessage(done ? { line: list(5, Uint8Array) } : { failed: text() });
  },
};

function go() {
  if (!going) return;
  const before = performance.now();
  const state = program.decide(Math.min(some, budget - nodes));
  const spent = Math.max(performance.now() - before, 0.1);
  if (!state) {
    going = false;
    postMessage({ failed: text() });
    return;
  }
  const asked = list(0, Uint8Array), found = list(1, Uint32Array), cells = list(2, Uint16Array);
  const replaced = list(3, Uint32Array), certified = list(4, Uint32Array);
  nodes += asked.length;
  going = state === 1 && nodes < budget;
  postMessage({ asked, found, cells, replaced, certified, going, ended: state === 2 },
    [asked, found, cells, replaced, certified].map(numbers => numbers.buffer));
  some = Math.max(1, Math.min(4 * some, Math.round(some * SLICE / spent)));
  if (going) setTimeout(go);
}

onmessage = async ({ data }) => {
  try {
    await calls[data.call](data);
  } catch (error) {
    // the program has stopped short: it says why, or the browser has no more memory for it
    going = false;
    const why = program && text();
    postMessage({
      failed: why || `the browser has stopped the program, for want of memory or by an error (${error.message})`,
    });
  }
};
