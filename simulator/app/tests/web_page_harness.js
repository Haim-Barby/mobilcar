// Behaviour test of app/web/static/index.html's script under Node, with a stub DOM.
// Run by app/tests/test_web.py::test_page_dead_man_kill_and_cap_behaviour:
//   node web_page_harness.js <path to index.html>
// Exits non-zero (node:assert) on the first failed check; prints "ok <name>" per scenario.
"use strict";
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const html = fs.readFileSync(process.argv[2], "utf8");
const script = html.match(/<script>([\s\S]*)<\/script>/)[1];

function listeners() {
  const map = {};
  return {
    add: (type, fn) => { (map[type] = map[type] || []).push(fn); },
    fire: (type, ev) => (map[type] || []).forEach(fn => fn(ev)),
  };
}
class El {
  constructor(id) {
    this.id = id; this.style = {}; this.dataset = {}; this.hidden = false; this.className = "";
    this.textContent = ""; this.innerHTML = ""; this.disabled = false; this._l = listeners();
    const set = new Set();
    this.classList = { toggle: (c, on) => { (on ?? !set.has(c)) ? set.add(c) : set.delete(c); return set.has(c); },
                       add: c => set.add(c), remove: c => set.delete(c), contains: c => set.has(c) };
    this._knob = null;
  }
  addEventListener(t, fn) { this._l.add(t, fn); }
  fire(t, ev) { this._l.fire(t, ev); }
  setAttribute() {} blur() {} focus() {} append() {}
  querySelector() { return this._knob || (this._knob = new El(this.id + ".knob")); }
  querySelectorAll() { return []; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 }; }
  setPointerCapture() {} hasPointerCapture() { return true; }
  closest(sel) { return sel.includes(".pad") && this.id.endsWith("pad") ? this : null; }
}

const els = {};
const win = listeners();
const docL = listeners();
const sent = [];        // WebSocket messages, parsed
const posts = [];       // fetch() calls
const intervals = [];
class FakeWS {
  constructor() { this.readyState = 1; FakeWS.last = this; }
  send(t) { sent.push(JSON.parse(t)); }
  close() {}
}
const document = {
  hidden: false,
  getElementById: id => els[id] || (els[id] = new El(id)),
  querySelectorAll: () => [],
  addEventListener: (t, fn) => docL.add(t, fn),
  createElement: () => new El("created"),
};
const ctx = {
  document, console, Math, JSON, Promise, Set, Object, Number, String,
  location: { protocol: "http:", host: "test" },
  performance: { now: () => Date.now() },
  navigator: {},
  WebSocket: FakeWS,
  addEventListener: (t, fn) => win.add(t, fn),
  setInterval: fn => { intervals.push(fn); return intervals.length; },
  setTimeout: () => 0, clearTimeout: () => {},
  matchMedia: () => ({ matches: false }),
  fetch: (url, opt) => { posts.push([url, opt && opt.method]); return Promise.resolve({ json: async () => [] }); },
};
vm.createContext(ctx);
vm.runInContext(script, ctx);
const run = code => vm.runInContext(code, ctx);

const tick = (n = 1) => { for (let i = 0; i < n; i++) intervals.forEach(fn => fn()); };
const key = (type, code, extra = {}) => win.fire(type, { code, repeat: false, preventDefault() {}, ...extra });
const lastJoy = () => sent.filter(m => m.type === "joy").pop();
const status = mode => ({ mode, wheel: 50, speed: 0, lap_counting: false, errors: 0, client_ok: true });
const ok = name => console.log("ok " + name);

run("show")(status("manual"));

// throttle held -> joy speed ramps to the cap; keyup -> 0 at once
key("keydown", "KeyW"); tick(20);
assert.strictEqual(lastJoy().speed, 60, "ramps to the default 60 % cap in ~1 s");
key("keyup", "KeyW");
assert.strictEqual(lastJoy().speed, 0, "throttle release sends 0 at once");
ok("throttle_and_release");

// auto-repeat keydown does not change anything; Space repeat does not re-send kill
key("keydown", "KeyW"); key("keydown", "KeyW", { repeat: true }); tick(20);
assert.strictEqual(lastJoy().speed, 60);
key("keyup", "KeyW");
const kills0 = sent.filter(m => m.cmd === "kill").length, posts0 = posts.length;
key("keydown", "Space"); key("keydown", "Space", { repeat: true }); key("keydown", "Space", { repeat: true });
assert.strictEqual(sent.filter(m => m.cmd === "kill").length, kills0 + 1, "one WS kill per press");
assert.deepStrictEqual(posts.slice(posts0), [["/api/kill", "POST"]], "one HTTP kill per press");
key("keyup", "Space");
ok("repeat_and_kill_two_paths");

// context menu (right click / Menu key) swallows the keyup: dead man must release
key("keydown", "KeyW"); key("keydown", "KeyA"); tick(10);
assert.ok(lastJoy().speed > 0);
win.fire("contextmenu", { target: new El("x"), preventDefault() {} });
assert.strictEqual(lastJoy().speed, 0, "context menu releases throttle");
assert.strictEqual(lastJoy().wheel, 50, "context menu centres the wheel");
tick(5);
assert.strictEqual(lastJoy().speed, 0, "stays released with no keyup");
ok("contextmenu_dead_man");

// window blur and hidden tab release
key("keydown", "KeyW"); tick(10);
win.fire("blur", {}); assert.strictEqual(lastJoy().speed, 0, "blur");
key("keydown", "KeyW"); tick(10);
document.hidden = true; docL.fire("visibilitychange", {}); document.hidden = false;
assert.strictEqual(lastJoy().speed, 0, "hidden tab");
ok("blur_and_hidden");

// Cmd held (macOS drops other keyups): release
key("keydown", "KeyW"); tick(10);
key("keydown", "MetaLeft", { metaKey: true });
tick(1); assert.strictEqual(lastJoy().speed, 0, "meta key releases");
ok("meta_release");

// speed cap: 1-9 = 10-90 %, 0 = 100 %; lowering the cap clamps at once
key("keydown", "Digit9"); key("keydown", "KeyW"); tick(30);
assert.strictEqual(lastJoy().speed, 90);
key("keydown", "Digit2"); tick(1);
assert.strictEqual(lastJoy().speed, 20, "lower cap applies on the next tick");
key("keydown", "Digit0"); assert.strictEqual(run("kb.max"), 100);
key("keydown", "Digit1"); assert.strictEqual(run("kb.max"), 10);
key("keyup", "KeyW"); key("keydown", "Digit6");
ok("speed_cap");

// ramp is gentle: one tick after W is pressed the speed is only a few %
key("keydown", "KeyW"); tick(1);
assert.ok(lastJoy().speed > 0 && lastJoy().speed <= 6, "first tick <= 6 %");
key("keyup", "KeyW");
// - / = step the cap by 5 % within 5..100
key("keydown", "Minus"); assert.strictEqual(run("kb.max"), 55);
key("keydown", "Equal"); key("keydown", "Equal"); assert.strictEqual(run("kb.max"), 65);
key("keydown", "Digit1"); key("keydown", "Minus"); key("keydown", "Minus"); assert.strictEqual(run("kb.max"), 5);
key("keydown", "Digit6");
ok("ramp_and_fine_cap");

// cruise (Q): holds the cap with no key held; S, Q, Space, blur and leaving manual each stop it
key("keydown", "KeyQ"); tick(20);
assert.strictEqual(lastJoy().speed, 60, "cruise reaches the cap without W");
key("keydown", "Digit3"); tick(1);
assert.strictEqual(lastJoy().speed, 30, "cruise follows a lower cap at once");
key("keydown", "KeyS"); tick(1);
assert.strictEqual(lastJoy().speed, 0, "S stops cruise");
key("keyup", "KeyS"); tick(5);
assert.strictEqual(lastJoy().speed, 0, "and cruise stays off after S is released");
key("keydown", "KeyQ"); tick(5); key("keydown", "KeyQ");
assert.strictEqual(lastJoy().speed, 0, "Q again stops at once");
key("keydown", "KeyQ"); tick(5); win.fire("blur", {});
tick(5); assert.strictEqual(lastJoy().speed, 0, "blur ends cruise");
key("keydown", "KeyQ"); tick(5); key("keydown", "Space"); key("keyup", "Space");
assert.strictEqual(run("kb.cruise"), false, "Space (kill) ends cruise");
key("keydown", "KeyQ"); tick(5); run("show")(status("idle")); tick(1);
assert.strictEqual(run("kb.cruise"), false, "leaving manual ends cruise");
run("show")(status("manual")); tick(5);
assert.strictEqual(lastJoy().speed, 0, "back in manual: no surprise throttle");
key("keydown", "Digit6");
ok("cruise");

// touch pad: pointercancel (e.g. a system gesture) releases speed
const sp = els["speedpad"];
sp.fire("pointerdown", { preventDefault() {}, pointerId: 1, clientX: 50, clientY: 10 });
assert.ok(lastJoy().speed >= 80, "pad drives");
sp.fire("pointercancel", { pointerId: 1 });
assert.strictEqual(lastJoy().speed, 0, "pointercancel releases");
ok("pad_pointercancel");

// not in manual mode: only pings go out, never a joystick command
run("show")(status("killed"));
const n = sent.length;
key("keydown", "KeyW"); tick(5);
assert.ok(sent.slice(n).every(m => m.type !== "joy"), "no joy while killed");
key("keyup", "KeyW");
ok("no_joy_when_not_manual");
