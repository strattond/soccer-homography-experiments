/**
* @vue/shared v3.5.47
* (c) 2018-present Yuxi (Evan) You and Vue contributors
* @license MIT
**/
// @__NO_SIDE_EFFECTS__
function Ii(e) {
  const t = /* @__PURE__ */ Object.create(null);
  for (const n of e.split(",")) t[n] = 1;
  return (n) => n in t;
}
const ye = {}, Ht = [], yt = () => {
}, Fs = () => !1, Jn = (e) => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && // uppercase letter
(e.charCodeAt(2) > 122 || e.charCodeAt(2) < 97), Yn = (e) => e.startsWith("onUpdate:"), Me = Object.assign, Ei = (e, t) => {
  const n = e.indexOf(t);
  n > -1 && e.splice(n, 1);
}, gl = Object.prototype.hasOwnProperty, ce = (e, t) => gl.call(e, t), X = Array.isArray, Mt = (e) => sn(e) === "[object Map]", qt = (e) => sn(e) === "[object Set]", Qi = (e) => sn(e) === "[object Date]", ne = (e) => typeof e == "function", Ce = (e) => typeof e == "string", ut = (e) => typeof e == "symbol", ve = (e) => e !== null && typeof e == "object", Vs = (e) => (ve(e) || ne(e)) && ne(e.then) && ne(e.catch), js = Object.prototype.toString, sn = (e) => js.call(e), vl = (e) => sn(e).slice(8, -1), Ds = (e) => sn(e) === "[object Object]", Mi = (e) => Ce(e) && e !== "NaN" && e[0] !== "-" && "" + parseInt(e, 10) === e, un = /* @__PURE__ */ Ii(
  // the leading comma is intentional so empty string "" is also included
  ",key,ref,ref_for,ref_key,onVnodeBeforeMount,onVnodeMounted,onVnodeBeforeUpdate,onVnodeUpdated,onVnodeBeforeUnmount,onVnodeUnmounted"
), yl = 1e4, zn = (e) => {
  let t = /* @__PURE__ */ Object.create(null), n = 0;
  return ((i) => {
    const s = t[i];
    return s !== void 0 ? s : (++n > yl && (t = /* @__PURE__ */ Object.create(null), n = 1), t[i] = e(i));
  });
}, bl = /-\w/g, at = /* @__PURE__ */ zn((e) => e.replace(bl, (t) => t.slice(1).toUpperCase())), wl = /\B([A-Z])/g, Jt = /* @__PURE__ */ zn(
  (e) => e.replace(wl, "-$1").toLowerCase()
), Ns = /* @__PURE__ */ zn((e) => e.charAt(0).toUpperCase() + e.slice(1)), si = /* @__PURE__ */ zn((e) => e ? `on${Ns(e)}` : ""), vt = (e, t) => !Object.is(e, t), Rn = (e, ...t) => {
  for (let n = 0; n < e.length; n++)
    e[n](...t);
}, Ls = (e, t, n, i = !1) => {
  Object.defineProperty(e, t, {
    configurable: !0,
    enumerable: !1,
    writable: i,
    value: n
  });
}, Sn = (e) => {
  const t = parseFloat(e);
  return isNaN(t) ? e : t;
};
let es;
const Gn = () => es || (es = typeof globalThis < "u" ? globalThis : typeof self < "u" ? self : typeof window < "u" ? window : typeof global < "u" ? global : {});
function Oi(e) {
  if (X(e)) {
    const t = {};
    for (let n = 0; n < e.length; n++) {
      const i = e[n], s = Ce(i) ? Cl(i) : Oi(i);
      if (s)
        for (const l in s)
          t[l] = s[l];
    }
    return t;
  } else if (Ce(e) || ve(e))
    return e;
}
const xl = /;(?![^(]*\))/g, _l = /:([^]+)/, Sl = /"(?:[^"\\]|\\[^])*"|'(?:[^'\\]|\\[^])*'|\\[^]|\/\*[^]*?\*\//g;
function Cl(e) {
  const t = {};
  return e.replace(Sl, (n) => n.startsWith("/*") ? "" : n).split(xl).forEach((n) => {
    if (n) {
      const i = n.split(_l);
      i.length > 1 && (t[i[0].trim()] = i[1].trim());
    }
  }), t;
}
function Cn(e) {
  let t = "";
  if (Ce(e))
    t = e;
  else if (X(e))
    for (let n = 0; n < e.length; n++) {
      const i = Cn(e[n]);
      i && (t += i + " ");
    }
  else if (ve(e))
    for (const n in e)
      e[n] && (t += n + " ");
  return t.trim();
}
const $l = "itemscope,allowfullscreen,disablepictureinpicture,disableremoteplayback,formnovalidate,ismap,nomodule,novalidate,playsinline,readonly", kl = /* @__PURE__ */ Ii($l);
function Hs(e) {
  return !!e || e === "";
}
function Tl(e, t, n) {
  if (e.length !== t.length) return !1;
  let i = !0;
  for (let s = 0; i && s < e.length; s++)
    i = Ot(e[s], t[s], n);
  return i;
}
function ts(e, t, n) {
  if (e.size !== t.size) return !1;
  const i = Array.from(t), s = new Uint8Array(i.length);
  for (const l of e) {
    let r = -1;
    for (let o = 0; o < i.length; o++)
      if (!s[o] && Ot(l, i[o], n)) {
        r = o;
        break;
      }
    if (r < 0) return !1;
    s[r] = 1;
  }
  return !0;
}
function Pl(e, t, n) {
  let i = Mt(e), s = Mt(t);
  if (i || s || (i = qt(e), s = qt(t), i || s))
    return i && s ? ts(e, t, n) : !1;
  const l = Object.keys(e).length, r = Object.keys(t).length;
  if (l !== r)
    return !1;
  for (const o in e) {
    const a = ce(e, o), f = ce(t, o);
    if (a && !f || !a && f || !Ot(e[o], t[o], n))
      return !1;
  }
  return is(e) === is(t);
}
function ns(e, t, n, i) {
  n || (n = [/* @__PURE__ */ new Map(), /* @__PURE__ */ new Map()]);
  const [s, l] = n;
  if (s.has(e) || l.has(t))
    return s.get(e) === t && l.get(t) === e;
  s.set(e, t), l.set(t, e);
  const r = i(e, t, n);
  return s.delete(e), l.delete(t), r;
}
function Ot(e, t, n) {
  if (e === t) return !0;
  let i = Qi(e), s = Qi(t);
  return i || s ? i && s ? e.getTime() === t.getTime() : !1 : (i = ut(e), s = ut(t), i || s ? e === t : (i = X(e), s = X(t), i || s ? i && s ? ns(e, t, n, Tl) : !1 : (i = ve(e), s = ve(t), i || s ? !i || !s ? !1 : ns(e, t, n, Pl) : String(e) === String(t))));
}
function Il(e, t) {
  return e.findIndex((n) => Ot(n, t));
}
function is(e) {
  return Object.getPrototypeOf(e) === null && e[Symbol.toPrimitive] == null && typeof e.toString != "function" && typeof e.valueOf != "function" ? sn(e) : String(e);
}
const Us = (e) => !!(e && e.__v_isRef === !0), j = (e) => Ce(e) ? e : e == null ? "" : X(e) || ve(e) && (e.toString === js || !ne(e.toString)) ? Us(e) ? j(e.value) : JSON.stringify(e, Bs, 2) : String(e), Bs = (e, t) => Us(t) ? Bs(e, t.value) : Mt(t) ? {
  [`Map(${t.size})`]: [...t.entries()].reduce(
    (n, [i, s], l) => (n[oi(i, l) + " =>"] = s, n),
    {}
  )
} : qt(t) ? {
  [`Set(${t.size})`]: [...t.values()].map((n) => oi(n))
} : ut(t) ? oi(t) : ve(t) && !X(t) && !Ds(t) ? String(t) : t, oi = (e, t = "") => {
  var n;
  return (
    // Symbol.description in es2019+ so we need to cast here to pass
    // the lib: es2016 check
    ut(e) ? `Symbol(${(n = e.description) != null ? n : t})` : e
  );
};
/**
* @vue/reactivity v3.5.47
* (c) 2018-present Yuxi (Evan) You and Vue contributors
* @license MIT
**/
let Pe;
class Ks {
  // TODO isolatedDeclarations "__v_skip"
  constructor(t = !1) {
    this.detached = t, this._active = !0, this._on = 0, this.effects = [], this.cleanups = [], this._isPaused = !1, this._warnOnRun = !0, this.__v_skip = !0, !t && Pe && (Pe.active ? (this.parent = Pe, this.index = (Pe.scopes || (Pe.scopes = [])).push(
      this
    ) - 1) : (this._active = !1, this._warnOnRun = !1));
  }
  get active() {
    return this._active;
  }
  pause() {
    if (this._active) {
      this._isPaused = !0;
      let t, n;
      if (this.scopes) {
        const i = this.scopes.slice();
        for (t = 0, n = i.length; t < n; t++)
          i[t].pause();
      }
      for (t = 0, n = this.effects.length; t < n; t++)
        this.effects[t].pause();
    }
  }
  /**
   * Resumes the effect scope, including all child scopes and effects.
   */
  resume() {
    if (this._active && this._isPaused) {
      this._isPaused = !1;
      let t, n;
      if (this.scopes) {
        const s = this.scopes.slice();
        for (t = 0, n = s.length; t < n; t++)
          s[t].resume();
      }
      const i = this.effects.slice();
      for (t = 0, n = i.length; t < n; t++)
        i[t].resume();
    }
  }
  run(t) {
    if (this._active) {
      const n = Pe;
      try {
        return Pe = this, t();
      } finally {
        Pe = n;
      }
    }
  }
  /**
   * This should only be called on non-detached scopes
   * @internal
   */
  on() {
    ++this._on === 1 && (this.prevScope = Pe, Pe = this);
  }
  /**
   * This should only be called on non-detached scopes
   * @internal
   */
  off() {
    if (this._on > 0 && --this._on === 0) {
      if (Pe === this)
        Pe = this.prevScope;
      else {
        let t = Pe;
        for (; t; ) {
          if (t.prevScope === this) {
            t.prevScope = this.prevScope;
            break;
          }
          t = t.prevScope;
        }
      }
      this.prevScope = void 0;
    }
  }
  stop(t) {
    if (this._active) {
      this._active = !1;
      let n, i;
      for (n = 0, i = this.effects.length; n < i; n++)
        this.effects[n].stop();
      for (this.effects.length = 0, n = 0, i = this.cleanups.length; n < i; n++)
        this.cleanups[n]();
      if (this.cleanups.length = 0, this.scopes) {
        const s = this.scopes.slice();
        for (n = 0, i = s.length; n < i; n++)
          s[n].stop(!0);
        this.scopes.length = 0;
      }
      if (!this.detached && this.parent && !t) {
        const s = this.parent.scopes.pop();
        s && s !== this && (this.parent.scopes[this.index] = s, s.index = this.index);
      }
      this.parent = void 0;
    }
  }
}
function Ws() {
  return Pe;
}
function El(e, t = !1) {
  Pe && (Pe.active ? Pe.cleanups.push(e) : e());
}
let be;
const li = /* @__PURE__ */ new WeakSet();
class qs {
  constructor(t) {
    this.fn = t, this.deps = void 0, this.depsTail = void 0, this.flags = 5, this.next = void 0, this.cleanup = void 0, this.scheduler = void 0, Pe && (Pe.active ? Pe.effects.push(this) : this.flags &= -2);
  }
  pause() {
    this.flags |= 64;
  }
  resume() {
    this.flags & 64 && (this.flags &= -65, li.has(this) && (li.delete(this), this.trigger()));
  }
  /**
   * @internal
   */
  notify() {
    this.flags & 2 && !(this.flags & 32) || this.flags & 8 || Ys(this);
  }
  run() {
    if (!(this.flags & 1))
      return this.fn();
    this.flags |= 2, ss(this), zs(this);
    const t = be, n = ct;
    be = this, ct = !0;
    try {
      return this.fn();
    } finally {
      Gs(this), be = t, ct = n, this.flags &= -3;
    }
  }
  stop() {
    if (this.flags & 1) {
      for (let t = this.deps; t; t = t.nextDep)
        Fi(t);
      this.deps = this.depsTail = void 0, ss(this), this.onStop && this.onStop(), this.flags &= -2;
    }
  }
  trigger() {
    this.flags & 64 ? li.add(this) : this.scheduler ? this.scheduler() : this.runIfDirty();
  }
  /**
   * @internal
   */
  runIfDirty() {
    vi(this) && this.run();
  }
  get dirty() {
    return vi(this);
  }
}
let Js = 0, dn, fn;
function Ys(e, t = !1) {
  if (e.flags |= 8, t) {
    e.next = fn, fn = e;
    return;
  }
  e.next = dn, dn = e;
}
function Ai() {
  Js++;
}
function Ri() {
  if (--Js > 0)
    return;
  if (fn) {
    let t = fn;
    for (fn = void 0; t; ) {
      const n = t.next;
      t.next = void 0, t.flags &= -9, t = n;
    }
  }
  let e;
  for (; dn; ) {
    let t = dn;
    for (dn = void 0; t; ) {
      const n = t.next;
      if (t.next = void 0, t.flags &= -9, t.flags & 1)
        try {
          t.trigger();
        } catch (i) {
          e || (e = i);
        }
      t = n;
    }
  }
  if (e) throw e;
}
function zs(e) {
  for (let t = e.deps; t; t = t.nextDep)
    t.version = -1, t.prevActiveLink = t.dep.activeLink, t.dep.activeLink = t;
}
function Gs(e) {
  let t, n = e.depsTail, i = n;
  for (; i; ) {
    const s = i.prevDep;
    i.version === -1 ? (i === n && (n = s), Fi(i), Ml(i)) : t = i, i.dep.activeLink = i.prevActiveLink, i.prevActiveLink = void 0, i = s;
  }
  e.deps = t, e.depsTail = n;
}
function vi(e) {
  for (let t = e.deps; t; t = t.nextDep)
    if (t.dep.version !== t.version || t.dep.computed && (Xs(t.dep.computed) || t.dep.version !== t.version))
      return !0;
  return !!e._dirty;
}
function Xs(e) {
  if (e.flags & 4 && !(e.flags & 16) || (e.flags &= -17, e.globalVersion === vn) || (e.globalVersion = vn, !e.isSSR && e.flags & 128 && (!e.deps && !e._dirty || !vi(e))))
    return;
  e.flags |= 2;
  const t = e.dep, n = be, i = ct;
  be = e, ct = !0;
  try {
    zs(e);
    const s = e.fn(e._value);
    (t.version === 0 || vt(s, e._value)) && (e.flags |= 128, e._value = s, t.version++);
  } catch (s) {
    throw t.version++, s;
  } finally {
    be = n, ct = i, Gs(e), e.flags &= -3;
  }
}
function Fi(e, t = !1) {
  const { dep: n, prevSub: i, nextSub: s } = e;
  if (i && (i.nextSub = s, e.prevSub = void 0), s && (s.prevSub = i, e.nextSub = void 0), n.subs === e && (n.subs = i, !i && n.computed)) {
    n.computed.flags &= -5;
    for (let l = n.computed.deps; l; l = l.nextDep)
      Fi(l, !0);
  }
  !t && !--n.sc && n.map && n.map.delete(n.key);
}
function Ml(e) {
  const { prevDep: t, nextDep: n } = e;
  t && (t.nextDep = n, e.prevDep = void 0), n && (n.prevDep = t, e.nextDep = void 0);
}
let ct = !0;
const Zs = [];
function bt() {
  Zs.push(ct), ct = !1;
}
function wt() {
  const e = Zs.pop();
  ct = e === void 0 ? !0 : e;
}
function ss(e) {
  const { cleanup: t } = e;
  if (e.cleanup = void 0, t) {
    const n = be;
    be = void 0;
    try {
      t();
    } finally {
      be = n;
    }
  }
}
let vn = 0;
class Ol {
  constructor(t, n) {
    this.sub = t, this.dep = n, this.version = n.version, this.nextDep = this.prevDep = this.nextSub = this.prevSub = this.prevActiveLink = void 0;
  }
}
class Vi {
  // TODO isolatedDeclarations "__v_skip"
  constructor(t) {
    this.computed = t, this.version = 0, this.activeLink = void 0, this.subs = void 0, this.map = void 0, this.key = void 0, this.sc = 0, this.__v_skip = !0;
  }
  track(t) {
    if (!be || !ct || be === this.computed)
      return;
    let n = this.activeLink;
    if (n === void 0 || n.sub !== be)
      n = this.activeLink = new Ol(be, this), be.deps ? (n.prevDep = be.depsTail, be.depsTail.nextDep = n, be.depsTail = n) : be.deps = be.depsTail = n, Qs(n);
    else if (n.version === -1 && (n.version = this.version, n.nextDep)) {
      const i = n.nextDep;
      i.prevDep = n.prevDep, n.prevDep && (n.prevDep.nextDep = i), n.prevDep = be.depsTail, n.nextDep = void 0, be.depsTail.nextDep = n, be.depsTail = n, be.deps === n && (be.deps = i);
    }
    return n;
  }
  trigger(t) {
    this.version++, vn++, this.notify(t);
  }
  notify(t) {
    Ai();
    try {
      for (let n = this.subs; n; n = n.prevSub)
        n.sub.notify() && n.sub.dep.notify();
    } finally {
      Ri();
    }
  }
}
function Qs(e) {
  if (e.dep.sc++, e.sub.flags & 4) {
    const t = e.dep.computed;
    if (t && !e.dep.subs) {
      t.flags |= 20;
      for (let i = t.deps; i; i = i.nextDep)
        Qs(i);
    }
    const n = e.dep.subs;
    n !== e && (e.prevSub = n, n && (n.nextSub = e)), e.dep.subs = e;
  }
}
const yi = /* @__PURE__ */ new WeakMap(), Kt = /* @__PURE__ */ Symbol(
  ""
), bi = /* @__PURE__ */ Symbol(
  ""
), tn = /* @__PURE__ */ Symbol(
  ""
);
function Ve(e, t, n) {
  if (ct && be) {
    let i = yi.get(e);
    i || yi.set(e, i = /* @__PURE__ */ new Map());
    let s = i.get(n);
    s || (i.set(n, s = new Vi()), s.map = i, s.key = n), s.track();
  }
}
function $t(e, t, n, i, s, l) {
  const r = yi.get(e);
  if (!r) {
    vn++;
    return;
  }
  const o = (a) => {
    a && a.trigger();
  };
  if (Ai(), t === "clear")
    r.forEach(o);
  else {
    const a = X(e), f = a && Mi(n);
    if (a && n === "length") {
      const u = Number(i);
      r.forEach((h, b) => {
        (b === "length" || b === tn || !ut(b) && b >= u) && o(h);
      });
    } else
      switch ((n !== void 0 || r.has(void 0)) && o(r.get(n)), f && o(r.get(tn)), t) {
        case "add":
          a ? f && o(r.get("length")) : (o(r.get(Kt)), Mt(e) && o(r.get(bi)));
          break;
        case "delete":
          a || (o(r.get(Kt)), Mt(e) && o(r.get(bi)));
          break;
        case "set":
          Mt(e) && o(r.get(Kt));
          break;
      }
  }
  Ri();
}
function zt(e) {
  const t = /* @__PURE__ */ ue(e);
  return t === e || (Ve(t, "iterate", tn), /* @__PURE__ */ Qe(e)) ? t : /* @__PURE__ */ dt(e) ? /* @__PURE__ */ kt(e) ? t.map((n) => At(et(n))) : t.map(At) : t.map(et);
}
function Xn(e) {
  return Ve(e = /* @__PURE__ */ ue(e), "iterate", tn), e;
}
const Al = (e) => At(et(e));
function St(e) {
  return /* @__PURE__ */ dt(e) ? /* @__PURE__ */ kt(e) ? Al : At : et;
}
const Rl = {
  __proto__: null,
  [Symbol.iterator]() {
    return ri(this, Symbol.iterator, St(this));
  },
  concat(...e) {
    return zt(this).concat(
      ...e.map((t) => X(t) ? zt(t) : t)
    );
  },
  entries() {
    const e = St(this);
    return ri(this, "entries", (t) => (t[1] = e(t[1]), t));
  },
  every(e, t) {
    return xt(this, "every", e, t, void 0, arguments);
  },
  filter(e, t) {
    return xt(
      this,
      "filter",
      e,
      t,
      (n) => n.map(St(this)),
      arguments
    );
  },
  find(e, t) {
    return xt(
      this,
      "find",
      e,
      t,
      // only the found item is wrapped, so read the flags only then
      (n) => St(this)(n),
      arguments
    );
  },
  findIndex(e, t) {
    return xt(this, "findIndex", e, t, void 0, arguments);
  },
  findLast(e, t) {
    return xt(
      this,
      "findLast",
      e,
      t,
      // only the found item is wrapped, so read the flags only then
      (n) => St(this)(n),
      arguments
    );
  },
  findLastIndex(e, t) {
    return xt(this, "findLastIndex", e, t, void 0, arguments);
  },
  // flat, flatMap could benefit from ARRAY_ITERATE but are not straight-forward to implement
  forEach(e, t) {
    return xt(this, "forEach", e, t, void 0, arguments);
  },
  includes(...e) {
    return ai(this, "includes", e);
  },
  indexOf(...e) {
    return ai(this, "indexOf", e);
  },
  join(e) {
    return zt(this).join(e);
  },
  // keys() iterator only reads `length`, no optimization required
  lastIndexOf(...e) {
    return ai(this, "lastIndexOf", e);
  },
  map(e, t) {
    return xt(this, "map", e, t, void 0, arguments);
  },
  pop() {
    return ln(this, "pop");
  },
  push(...e) {
    return ln(this, "push", e);
  },
  reduce(e, ...t) {
    return ls(this, "reduce", e, t);
  },
  reduceRight(e, ...t) {
    return ls(this, "reduceRight", e, t);
  },
  shift() {
    return ln(this, "shift");
  },
  // slice could use ARRAY_ITERATE but also seems to beg for range tracking
  some(e, t) {
    return xt(this, "some", e, t, void 0, arguments);
  },
  splice(...e) {
    return ln(this, "splice", e);
  },
  toReversed() {
    return zt(this).toReversed();
  },
  toSorted(e) {
    return zt(this).toSorted(e);
  },
  toSpliced(...e) {
    return zt(this).toSpliced(...e);
  },
  unshift(...e) {
    return ln(this, "unshift", e);
  },
  values() {
    return ri(this, "values", St(this));
  }
};
function ri(e, t, n) {
  const i = Xn(e), s = i[t], l = s.call(i);
  if (i !== e && !/* @__PURE__ */ Qe(e)) {
    if (l[Symbol.toStringTag] === "Array Iterator") {
      const r = Object.create(Object.getPrototypeOf(l));
      return r.next = () => os(l.next(), n), s !== eo[t] && Object.defineProperties(r, {
        return: {
          get() {
            const o = l.return;
            return typeof o == "function" ? o.bind(l) : o;
          }
        },
        throw: {
          get() {
            const o = l.throw;
            return typeof o == "function" ? o.bind(l) : o;
          }
        }
      }), r;
    }
    l._next = l.next, l.next = () => os(l._next(), n);
  }
  return l;
}
function os(e, t) {
  return e.done || (e.value = t(e.value)), e;
}
const eo = Array.prototype;
function xt(e, t, n, i, s, l) {
  const r = Xn(e), o = r !== e && !/* @__PURE__ */ Qe(e), a = r[t];
  if (a !== eo[t]) {
    const h = a.apply(e, l);
    return o ? et(h) : h;
  }
  let f = n;
  if (r !== e)
    if (o) {
      const h = St(e);
      f = function(b, P) {
        return n.call(this, h(b), P, e);
      };
    } else n.length > 2 && (f = function(h, b) {
      return n.call(this, h, b, e);
    });
  const u = a.call(r, f, i);
  return o && s ? s(u) : u;
}
function ls(e, t, n, i) {
  const s = Xn(e), l = s !== e && !/* @__PURE__ */ Qe(e);
  let r = n, o = !1;
  if (s !== e)
    if (l) {
      const f = St(e);
      o = i.length === 0, r = function(u, h, b) {
        return o && (o = !1, u = f(u)), n.call(this, u, f(h), b, e);
      };
    } else n.length > 3 && (r = function(f, u, h) {
      return n.call(this, f, u, h, e);
    });
  const a = s[t](r, ...i);
  return o ? St(e)(a) : a;
}
function ai(e, t, n) {
  const i = /* @__PURE__ */ ue(e);
  Ve(i, "iterate", tn);
  const s = i[t](...n);
  return (s === -1 || s === !1) && /* @__PURE__ */ Ni(n[0]) ? (n[0] = /* @__PURE__ */ ue(n[0]), i[t](...n)) : s;
}
function ln(e, t, n = []) {
  bt(), Ai();
  const i = (/* @__PURE__ */ ue(e))[t].apply(e, n);
  return Ri(), wt(), i;
}
const Fl = /* @__PURE__ */ Ii("__proto__,__v_isRef,__isVue"), to = /* @__PURE__ */ new Set(
  /* @__PURE__ */ Object.getOwnPropertyNames(Symbol).filter((e) => e !== "arguments" && e !== "caller").map((e) => Symbol[e]).filter(ut)
);
function Vl(e) {
  ut(e) || (e = String(e));
  const t = /* @__PURE__ */ ue(this);
  return Ve(t, "has", e), t.hasOwnProperty(e);
}
class no {
  constructor(t = !1, n = !1) {
    this._isReadonly = t, this._isShallow = n;
  }
  get(t, n, i) {
    if (n === "__v_skip") return t.__v_skip;
    const s = this._isReadonly, l = this._isShallow;
    if (n === "__v_isReactive")
      return !s;
    if (n === "__v_isReadonly")
      return s;
    if (n === "__v_isShallow")
      return l;
    if (n === "__v_raw")
      return i === (s ? l ? ql : lo : l ? oo : so).get(t) || // receiver is not the reactive proxy, but has the same prototype
      // this means the receiver is a user proxy of the reactive proxy
      Object.getPrototypeOf(t) === Object.getPrototypeOf(i) ? t : void 0;
    const r = X(t);
    if (!s) {
      let a;
      if (r && (a = Rl[n]))
        return a;
      if (n === "hasOwnProperty")
        return Vl;
    }
    const o = Reflect.get(
      t,
      n,
      // if this is a proxy wrapping a ref, return methods using the raw ref
      // as receiver so that we don't have to call `toRaw` on the ref in all
      // its class methods
      /* @__PURE__ */ je(t) ? t : i
    );
    if ((ut(n) ? to.has(n) : Fl(n)) || (s || Ve(t, "get", n), l))
      return o;
    if (/* @__PURE__ */ je(o)) {
      const a = r && Mi(n) ? o : o.value;
      return s && ve(a) ? /* @__PURE__ */ xi(a) : a;
    }
    return ve(o) ? s ? /* @__PURE__ */ xi(o) : /* @__PURE__ */ Wt(o) : o;
  }
}
class io extends no {
  constructor(t = !1) {
    super(!1, t);
  }
  set(t, n, i, s) {
    let l = t[n];
    const r = X(t) && Mi(n);
    if (!this._isShallow) {
      const f = /* @__PURE__ */ dt(l);
      if (!/* @__PURE__ */ Qe(i) && !/* @__PURE__ */ dt(i) && (l = /* @__PURE__ */ ue(l), i = /* @__PURE__ */ ue(i)), !r && /* @__PURE__ */ je(l) && !/* @__PURE__ */ je(i))
        return f || (l.value = i), !0;
    }
    const o = r ? Number(n) < t.length : ce(t, n), a = Reflect.set(
      t,
      n,
      i,
      /* @__PURE__ */ je(t) ? t : s
    );
    return t === /* @__PURE__ */ ue(s) && a && (o ? vt(i, l) && $t(t, "set", n, i) : $t(t, "add", n, i)), a;
  }
  deleteProperty(t, n) {
    const i = ce(t, n);
    t[n];
    const s = Reflect.deleteProperty(t, n);
    return s && i && $t(t, "delete", n, void 0), s;
  }
  has(t, n) {
    const i = Reflect.has(t, n);
    return (!ut(n) || !to.has(n)) && Ve(t, "has", n), i;
  }
  ownKeys(t) {
    return Ve(
      t,
      "iterate",
      X(t) ? "length" : Kt
    ), Reflect.ownKeys(t);
  }
}
class jl extends no {
  constructor(t = !1) {
    super(!0, t);
  }
  set(t, n) {
    return !0;
  }
  deleteProperty(t, n) {
    return !0;
  }
}
const Dl = /* @__PURE__ */ new io(), Nl = /* @__PURE__ */ new jl(), Ll = /* @__PURE__ */ new io(!0);
const wi = (e) => e, In = (e) => Reflect.getPrototypeOf(e);
function Hl(e, t, n) {
  return function(...i) {
    const s = this.__v_raw, l = /* @__PURE__ */ ue(s), r = Mt(l), o = e === "entries" || e === Symbol.iterator && r, a = e === "keys" && r, f = s[e](...i), u = n ? wi : t ? At : et;
    return !t && Ve(
      l,
      "iterate",
      a ? bi : Kt
    ), Me(
      // inheriting all iterator properties
      Object.create(f),
      {
        // iterator protocol
        next() {
          const { value: h, done: b } = f.next();
          return b ? { value: h, done: b } : {
            value: o ? [u(h[0]), u(h[1])] : u(h),
            done: b
          };
        }
      }
    );
  };
}
function En(e) {
  return function(...t) {
    return e === "delete" ? !1 : e === "clear" ? void 0 : this;
  };
}
function Ul(e, t) {
  const n = {
    get(s) {
      const l = this.__v_raw, r = /* @__PURE__ */ ue(l), o = /* @__PURE__ */ ue(s);
      e || (vt(s, o) && Ve(r, "get", s), Ve(r, "get", o));
      const { has: a } = In(r), f = t ? wi : e ? At : et;
      if (a.call(r, s))
        return f(l.get(s));
      if (a.call(r, o))
        return f(l.get(o));
      l !== r && l.get(s);
    },
    get size() {
      const s = this.__v_raw;
      return !e && Ve(/* @__PURE__ */ ue(s), "iterate", Kt), s.size;
    },
    has(s) {
      const l = this.__v_raw, r = /* @__PURE__ */ ue(l), o = /* @__PURE__ */ ue(s);
      return e || (vt(s, o) && Ve(r, "has", s), Ve(r, "has", o)), s === o ? l.has(s) : l.has(s) || l.has(o);
    },
    forEach(s, l) {
      const r = this, o = r.__v_raw, a = /* @__PURE__ */ ue(o), f = t ? wi : e ? At : et;
      return !e && Ve(a, "iterate", Kt), o.forEach((u, h) => s.call(l, f(u), f(h), r));
    }
  };
  return Me(
    n,
    e ? {
      add: En("add"),
      set: En("set"),
      delete: En("delete"),
      clear: En("clear")
    } : {
      add(s) {
        const l = /* @__PURE__ */ ue(this), r = In(l), o = /* @__PURE__ */ ue(s), a = !t && !/* @__PURE__ */ Qe(s) && !/* @__PURE__ */ dt(s) ? o : s;
        return r.has.call(l, a) || vt(s, a) && r.has.call(l, s) || vt(o, a) && r.has.call(l, o) || (l.add(a), $t(l, "add", a, a)), this;
      },
      set(s, l) {
        !t && !/* @__PURE__ */ Qe(l) && !/* @__PURE__ */ dt(l) && (l = /* @__PURE__ */ ue(l));
        const r = /* @__PURE__ */ ue(this), { has: o, get: a } = In(r);
        let f = o.call(r, s);
        f || (s = /* @__PURE__ */ ue(s), f = o.call(r, s));
        const u = a.call(r, s);
        return r.set(s, l), f ? vt(l, u) && $t(r, "set", s, l) : $t(r, "add", s, l), this;
      },
      delete(s) {
        const l = /* @__PURE__ */ ue(this), { has: r, get: o } = In(l);
        let a = r.call(l, s);
        a || (s = /* @__PURE__ */ ue(s), a = r.call(l, s)), o && o.call(l, s);
        const f = l.delete(s);
        return a && $t(l, "delete", s, void 0), f;
      },
      clear() {
        const s = /* @__PURE__ */ ue(this), l = s.size !== 0, r = s.clear();
        return l && $t(
          s,
          "clear",
          void 0,
          void 0
        ), r;
      }
    }
  ), [
    "keys",
    "values",
    "entries",
    Symbol.iterator
  ].forEach((s) => {
    n[s] = Hl(s, e, t);
  }), n;
}
function ji(e, t) {
  const n = Ul(e, t);
  return (i, s, l) => s === "__v_isReactive" ? !e : s === "__v_isReadonly" ? e : s === "__v_isShallow" ? t : s === "__v_raw" ? i : Reflect.get(
    ce(n, s) && s in i ? n : i,
    s,
    l
  );
}
const Bl = {
  get: /* @__PURE__ */ ji(!1, !1)
}, Kl = {
  get: /* @__PURE__ */ ji(!1, !0)
}, Wl = {
  get: /* @__PURE__ */ ji(!0, !1)
};
const so = /* @__PURE__ */ new WeakMap(), oo = /* @__PURE__ */ new WeakMap(), lo = /* @__PURE__ */ new WeakMap(), ql = /* @__PURE__ */ new WeakMap();
function Jl(e) {
  switch (e) {
    case "Object":
    case "Array":
      return 1;
    case "Map":
    case "Set":
    case "WeakMap":
    case "WeakSet":
      return 2;
    default:
      return 0;
  }
}
// @__NO_SIDE_EFFECTS__
function Wt(e) {
  return /* @__PURE__ */ dt(e) ? e : Di(
    e,
    !1,
    Dl,
    Bl,
    so
  );
}
// @__NO_SIDE_EFFECTS__
function Yl(e) {
  return Di(
    e,
    !1,
    Ll,
    Kl,
    oo
  );
}
// @__NO_SIDE_EFFECTS__
function xi(e) {
  return Di(
    e,
    !0,
    Nl,
    Wl,
    lo
  );
}
function Di(e, t, n, i, s) {
  if (!ve(e) || e.__v_raw && !(t && e.__v_isReactive) || e.__v_skip || !Object.isExtensible(e))
    return e;
  const l = s.get(e);
  if (l)
    return l;
  const r = Jl(vl(e));
  if (r === 0)
    return e;
  const o = new Proxy(
    e,
    r === 2 ? i : n
  );
  return s.set(e, o), o;
}
// @__NO_SIDE_EFFECTS__
function kt(e) {
  return /* @__PURE__ */ dt(e) ? /* @__PURE__ */ kt(e.__v_raw) : !!(e && e.__v_isReactive);
}
// @__NO_SIDE_EFFECTS__
function dt(e) {
  return !!(e && e.__v_isReadonly);
}
// @__NO_SIDE_EFFECTS__
function Qe(e) {
  return !!(e && e.__v_isShallow);
}
// @__NO_SIDE_EFFECTS__
function Ni(e) {
  return e ? !!e.__v_raw : !1;
}
// @__NO_SIDE_EFFECTS__
function ue(e) {
  const t = e && e.__v_raw;
  return t ? /* @__PURE__ */ ue(t) : e;
}
function zl(e) {
  return !ce(e, "__v_skip") && Object.isExtensible(e) && Ls(e, "__v_skip", !0), e;
}
const et = (e) => ve(e) ? /* @__PURE__ */ Wt(e) : e, At = (e) => ve(e) ? /* @__PURE__ */ xi(e) : e;
// @__NO_SIDE_EFFECTS__
function je(e) {
  return e ? e.__v_isRef === !0 : !1;
}
// @__NO_SIDE_EFFECTS__
function te(e) {
  return Gl(e, !1);
}
function Gl(e, t) {
  return /* @__PURE__ */ je(e) ? e : new Xl(e, t);
}
class Xl {
  constructor(t, n) {
    this.dep = new Vi(), this.__v_isRef = !0, this.__v_isShallow = !1, this._rawValue = n ? t : /* @__PURE__ */ ue(t), this._value = n ? t : et(t), this.__v_isShallow = n;
  }
  get value() {
    return this.dep.track(), this._value;
  }
  set value(t) {
    const n = this._rawValue, i = this.__v_isShallow || /* @__PURE__ */ Qe(t) || /* @__PURE__ */ dt(t);
    t = i ? t : /* @__PURE__ */ ue(t), vt(t, n) && (this._rawValue = t, this._value = i ? t : et(t), this.dep.trigger());
  }
}
function Te(e) {
  return /* @__PURE__ */ je(e) ? e.value : e;
}
const Zl = {
  get: (e, t, n) => t === "__v_raw" ? e : Te(Reflect.get(e, t, n)),
  set: (e, t, n, i) => {
    const s = e[t];
    return /* @__PURE__ */ je(s) && !/* @__PURE__ */ je(n) ? (s.value = n, !0) : Reflect.set(e, t, n, i);
  }
};
function ro(e) {
  return /* @__PURE__ */ kt(e) ? e : new Proxy(e, Zl);
}
class Ql {
  constructor(t, n, i) {
    this.fn = t, this.setter = n, this._value = void 0, this.dep = new Vi(this), this.__v_isRef = !0, this.deps = void 0, this.depsTail = void 0, this.flags = 16, this.globalVersion = vn - 1, this.next = void 0, this.effect = this, this.__v_isReadonly = !n, this.isSSR = i;
  }
  /**
   * @internal
   */
  notify() {
    if (this.flags |= 16, !(this.flags & 8) && // avoid infinite self recursion
    be !== this)
      return Ys(this, !0), !0;
  }
  get value() {
    const t = this.dep.track();
    return Xs(this), t && (t.version = this.dep.version), this._value;
  }
  set value(t) {
    this.setter && this.setter(t);
  }
}
// @__NO_SIDE_EFFECTS__
function er(e, t, n = !1) {
  let i, s;
  return ne(e) ? i = e : (i = e.get, s = e.set), new Ql(i, s, n);
}
const Mn = {}, jn = /* @__PURE__ */ new WeakMap();
let Nt;
function tr(e, t = !1, n = Nt) {
  if (n) {
    let i = jn.get(n);
    i || jn.set(n, i = []), i.push(e);
  }
}
function nr(e, t, n = ye) {
  const { immediate: i, deep: s, once: l, scheduler: r, augmentJob: o, call: a, onStop: f } = n, u = (A) => s ? A : /* @__PURE__ */ Qe(A) || s === !1 || s === 0 ? ht(A, 1) : ht(A);
  let h, b, P, $, I = !1, B = !1;
  if (/* @__PURE__ */ je(e) ? (b = () => e.value, I = /* @__PURE__ */ Qe(e)) : /* @__PURE__ */ kt(e) ? (b = () => u(e), I = !0) : X(e) ? (B = !0, I = e.some((A) => /* @__PURE__ */ kt(A) || /* @__PURE__ */ Qe(A)), b = () => e.map((A) => {
    if (/* @__PURE__ */ je(A))
      return A.value;
    if (/* @__PURE__ */ kt(A))
      return u(A);
    if (ne(A))
      return a ? a(A, 2) : A();
  })) : ne(e) ? t ? b = a ? () => a(e, 2) : e : b = () => {
    if (P) {
      bt();
      try {
        P();
      } finally {
        wt();
      }
    }
    const A = Nt;
    Nt = h;
    try {
      return a ? a(e, 3, [$]) : e($);
    } finally {
      Nt = A;
    }
  } : b = yt, t && s) {
    const A = b, Y = s === !0 ? 1 / 0 : s;
    b = () => ht(A(), B ? Y + 1 : Y);
  }
  const z = Ws(), W = () => {
    h.stop(), z && z.active && Ei(z.effects, h);
  };
  let T = !1;
  if (l && t) {
    const A = t;
    t = (...Y) => {
      T = !0;
      try {
        return A(...Y);
      } finally {
        W();
      }
    };
  }
  let k = B ? new Array(e.length).fill(Mn) : Mn;
  const L = (A) => {
    if (!(T || !(h.flags & 1) || !h.dirty && !A))
      if (t) {
        const Y = h.run();
        if (A || s || I || (B ? Y.some((ie, de) => vt(ie, k[de])) : vt(Y, k))) {
          const ie = Nt;
          bt();
          try {
            P && P(), Nt = h;
            const de = [
              Y,
              // pass undefined as the old value when it's changed for the first time
              k === Mn ? void 0 : B && k[0] === Mn ? [] : k,
              $
            ];
            k = Y, a ? a(t, 3, de) : (
              // @ts-expect-error
              t(...de)
            );
          } finally {
            Nt = ie, wt();
          }
        }
      } else
        h.run();
  };
  return o && o(L), h = new qs(b), h.scheduler = r ? () => r(L, !1) : L, $ = (A) => tr(A, !1, h), P = h.onStop = () => {
    const A = jn.get(h);
    if (A) {
      if (a)
        a(A, 4);
      else
        for (const Y of A) Y();
      jn.delete(h);
    }
  }, f && (h.onStop = () => {
    P(), f();
  }), t ? i ? L(!0) : k = h.run() : r ? r(L.bind(null, !0), !0) : h.run(), W.pause = h.pause.bind(h), W.resume = h.resume.bind(h), W.stop = W, W;
}
function ht(e, t = 1 / 0, n) {
  if (t <= 0 || !ve(e) || e.__v_skip || (n = n || /* @__PURE__ */ new Map(), (n.get(e) || 0) >= t))
    return e;
  if (n.set(e, t), t--, /* @__PURE__ */ je(e))
    ht(e.value, t, n);
  else if (X(e))
    if (/* @__PURE__ */ kt(e) && !/* @__PURE__ */ dt(e) && !/* @__PURE__ */ Qe(e)) {
      const i = /* @__PURE__ */ ue(e);
      Ve(i, "iterate", tn);
      for (let s = 0; s < i.length; s++) {
        const l = i[s];
        ht(/* @__PURE__ */ je(l) ? l : et(l), t, n);
      }
    } else
      for (let i = 0; i < e.length; i++)
        ht(e[i], t, n);
  else if (qt(e) || Mt(e))
    e.forEach((i) => {
      ht(i, t, n);
    });
  else if (Ds(e)) {
    for (const s in e)
      ht(e[s], t, n);
    const i = /* @__PURE__ */ ue(e);
    for (const s of Object.getOwnPropertySymbols(i))
      Object.prototype.propertyIsEnumerable.call(i, s) && ht(e[s], t, n);
  }
  return e;
}
/**
* @vue/runtime-core v3.5.47
* (c) 2018-present Yuxi (Evan) You and Vue contributors
* @license MIT
**/
function $n(e, t, n, i) {
  try {
    return i ? e(...i) : e();
  } catch (s) {
    Zn(s, t, n);
  }
}
function ft(e, t, n, i) {
  if (ne(e)) {
    const s = $n(e, t, n, i);
    return s && Vs(s) && s.catch((l) => {
      Zn(l, t, n, void 0, !0);
    }), s;
  }
  if (X(e)) {
    const s = [];
    for (let l = 0; l < e.length; l++)
      s.push(ft(e[l], t, n, i));
    return s;
  }
}
function Zn(e, t, n, i = !0, s = !1) {
  const l = t ? t.vnode : null, { errorHandler: r, throwUnhandledErrorInProduction: o } = t && t.appContext.config || ye;
  if (t) {
    let a = t.parent;
    const f = t.proxy, u = `https://vuejs.org/error-reference/#runtime-${n}`;
    for (; a; ) {
      const h = a.ec;
      if (h && !a.isUnmounted && // Async failures may outlive stopped scopes whose unmount effects
      // are deferred or discarded by Suspense.
      (!s || a.scope.active)) {
        for (let b = 0; b < h.length; b++)
          if (h[b](e, f, u) === !1)
            return;
      }
      a = a.parent;
    }
    if (r) {
      bt(), $n(r, null, 10, [
        e,
        f,
        u
      ]), wt();
      return;
    }
  }
  ir(e, n, l, i, o);
}
function ir(e, t, n, i = !0, s = !1) {
  if (s)
    throw e;
  console.error(e);
}
const qe = [];
let rt = -1;
const mt = [];
let Et = null, Gt = 0;
const ao = /* @__PURE__ */ Promise.resolve();
let Dn = null;
function co(e) {
  const t = Dn || ao;
  return e ? t.then(this ? e.bind(this) : e) : t;
}
function sr(e) {
  let t = rt + 1, n = qe.length;
  for (; t < n; ) {
    const i = t + n >>> 1, s = qe[i], l = yn(s);
    l < e || l === e && s.flags & 2 ? t = i + 1 : n = i;
  }
  return t;
}
function Li(e) {
  if (!(e.flags & 1)) {
    const t = yn(e), n = qe[qe.length - 1];
    !n || // fast path when the job id is larger than the tail
    !(e.flags & 2) && t >= yn(n) ? qe.push(e) : qe.splice(sr(t), 0, e), e.flags |= 1, uo();
  }
}
function uo() {
  Dn || (Dn = ao.then(ho));
}
function or(e) {
  if (!X(e))
    Et && e.id === -1 ? Et.splice(Gt + 1, 0, e) : e.flags & 1 || (mt.push(e), e.flags |= 1);
  else
    for (let t = 0; t < e.length; t++)
      mt.push(e[t]);
  uo();
}
function fo(e, t, n, i = rt + 1) {
  for (; i < qe.length; i++) {
    const s = qe[i];
    if (s && s.flags & 2) {
      if (e && s.id !== e.uid || t !== void 0 && !(s.id >= t))
        continue;
      qe.splice(i, 1), i = e ? i - 1 : rt, s.flags & 4 && (s.flags &= -2), s(), s.flags & 4 || (s.flags &= -2);
    }
  }
}
function po(e, t, n = 0) {
  if (mt.length) {
    let i = mt, s = 0;
    if (t) {
      i = [];
      for (let r = 0; r < mt.length; r++) {
        const o = mt[r];
        (o.i !== void 0 ? !o.i || o.i.uid < n : t.has(o)) ? mt[s++] = o : i.push(o);
      }
    }
    const l = [...new Set(i)].sort((r, o) => yn(r) - yn(o));
    if (mt.length = s, Et) {
      for (let r = 0; r < l.length; r++)
        Et.push(l[r]);
      return;
    }
    for (Et = l, Gt = 0; Gt < Et.length; Gt++) {
      const r = Et[Gt];
      r.flags & 4 && (r.flags &= -2), r.flags & 8 || r(), r.flags &= -2;
    }
    Et = null, Gt = 0;
  }
}
let ci = !1;
function lr(e, t) {
  if (ci) {
    e();
    return;
  }
  const n = t === void 0 ? void 0 : new Set(mt);
  e(), ci = !0;
  try {
    fo(void 0, t), po(void 0, n, t);
  } finally {
    ci = !1;
  }
}
const yn = (e) => e.id == null ? e.flags & 2 ? -1 : 1 / 0 : e.id;
function ho(e) {
  try {
    for (rt = 0; rt < qe.length; rt++) {
      const t = qe[rt];
      t && !(t.flags & 8) && (t.flags & 4 && (t.flags &= -2), $n(
        t,
        t.i,
        t.i ? 15 : 14
      ), t.flags & 4 || (t.flags &= -2));
    }
  } finally {
    for (; rt < qe.length; rt++) {
      const t = qe[rt];
      t && (t.flags &= -2);
    }
    rt = -1, qe.length = 0, po(), Dn = null, (qe.length || mt.length) && ho();
  }
}
let Le = null, mo = null;
function Nn(e) {
  const t = Le;
  return Le = e, mo = e && e.type.__scopeId || null, t;
}
function go(e, t = Le, n) {
  if (!t || e._n)
    return e;
  const i = (...s) => {
    i._d && vs(-1);
    const l = Nn(t), r = Tt.length;
    let o;
    try {
      o = e(...s);
    } finally {
      for (let a = Tt.length; a > r; a--) Wi();
      Nn(l), i._d && vs(1);
    }
    return o;
  };
  return i._n = !0, i._c = !0, i._d = !0, i;
}
function Xe(e, t) {
  if (Le === null)
    return e;
  const n = ii(Le), i = e.dirs || (e.dirs = []);
  for (let s = 0; s < t.length; s++) {
    let [l, r, o, a = ye] = t[s];
    l && (ne(l) && (l = {
      mounted: l,
      updated: l
    }), l.deep && ht(r), i.push({
      dir: l,
      instance: n,
      value: r,
      oldValue: void 0,
      arg: o,
      modifiers: a
    }));
  }
  return e;
}
function Vt(e, t, n, i) {
  let s = e;
  if (i === "beforeMount")
    e._mount = e;
  else if (i === "beforeUpdate") {
    const o = t && t._mount;
    o && (o._latest = e, e._mount = o);
  } else if (i === "mounted") {
    const o = e._latest;
    e._mount = e._latest = void 0, o && (s = o, o._mount = void 0);
  }
  const l = s.dirs, r = t && t.dirs;
  for (let o = 0; o < l.length; o++) {
    let a = l[o];
    r ? a.oldValue = r[o].value : i === "mounted" && a.oldValue !== void 0 && (a = Me({}, a, { oldValue: void 0 }));
    let f = a.dir[i];
    f && (bt(), ft(f, n, 8, [
      e.el,
      a,
      s,
      t
    ]), wt());
  }
}
function rr(e, t) {
  if (Je) {
    let n = Je.provides;
    const i = Je.parent && Je.parent.provides;
    i === n && (n = Je.provides = Object.create(i)), n[e] = t;
  }
}
function Fn(e, t, n = !1) {
  const i = oa();
  if (i || en) {
    let s = en ? en._context.provides : i ? i.parent == null || i.ce ? i.vnode.appContext && i.vnode.appContext.provides : i.parent.provides : void 0;
    if (s && e in s)
      return s[e];
    if (arguments.length > 1)
      return n && ne(t) ? t.call(i && i.proxy) : t;
  }
}
const ar = /* @__PURE__ */ Symbol.for("v-scx"), cr = () => Fn(ar);
function it(e, t, n) {
  return vo(e, t, n);
}
function vo(e, t, n = ye) {
  const { immediate: i, deep: s, flush: l, once: r } = n, o = Me({}, n), a = t && i || !t && l !== "post";
  let f;
  if (_n) {
    if (l === "sync") {
      const $ = cr();
      f = $.__watcherHandles || ($.__watcherHandles = []);
    } else if (!a) {
      const $ = () => {
      };
      return $.stop = yt, $.resume = yt, $.pause = yt, $;
    }
  }
  let u = Je, h;
  if (u && Ws() !== u.scope)
    if (u.scope.active) {
      const $ = u.scope.run(() => new Ks());
      $.run(
        () => El(
          () => (
            // deferred: the watchers this unmount stops still report to the owner
            Promise.resolve().then(() => {
              u = null, h && (h.i = null);
            })
          )
        )
      ), o.onStop = () => $.stop();
    } else
      u = null;
  o.call = ($, I, B) => ft($, u, I, B);
  let b = !1;
  l === "post" ? o.scheduler = ($) => {
    $.i = u, We($, u && u.suspense);
  } : l !== "sync" && (b = !0, o.scheduler = ($, I) => {
    I ? $() : Li($);
  }), o.augmentJob = ($) => {
    h = $, t && ($.flags |= 4), b && ($.flags |= 2, u && ($.id = u.uid, $.i = u));
  };
  const P = nr(e, t, o);
  return _n && (f ? f.push(P) : a && P()), P;
}
function ur(e, t, n) {
  const i = this.proxy, s = Ce(e) ? e.includes(".") ? yo(i, e) : () => i[e] : e.bind(i, i);
  let l;
  ne(t) ? l = t : (l = t.handler, n = t);
  const r = kn(this), o = vo(s, l.bind(i), n);
  return r(), o;
}
function yo(e, t) {
  const n = t.split(".");
  return () => {
    let i = e;
    for (let s = 0; s < n.length && i; s++)
      i = i[n[s]];
    return i;
  };
}
const dr = /* @__PURE__ */ Symbol("_vte"), Qn = (e) => e.__isTeleport, ui = /* @__PURE__ */ Symbol("_leaveCb");
function fr(e) {
  let t = e[0];
  if (e.length > 1) {
    for (const n of e)
      if (n.type !== st) {
        t = n;
        break;
      }
  }
  return t;
}
function bo(e) {
  if (!Hi(e))
    return Qn(e.type) && e.children ? fr(e.children) : e;
  if (e.component)
    return e.component.subTree;
  const { shapeFlag: t, children: n } = e;
  if (n) {
    if (t & 16)
      return n[0];
    if (t & 32 && ne(n.default))
      return n.default();
  }
}
function pn(e, t) {
  if (e.shapeFlag & 6 && e.component) {
    e.transition = t;
    const n = e.component.subTree;
    pn(
      Qn(n.type) && bo(n) || n,
      t
    );
  } else if (e.shapeFlag & 128) {
    const n = e.suspense;
    if (n) {
      const i = n.isHydrating ? n.pendingBranch : n.activeBranch;
      i && pn(i, t.clone(i));
    } else
      e.ssContent.transition = t.clone(e.ssContent), e.ssFallback.transition = t.clone(e.ssFallback);
  } else if (e.transition = t, e.type === ae && X(e.children)) {
    const n = To(e.children, !1);
    n && pn(n, t);
  }
}
function _i(e) {
  if (e.component)
    return _i(e.component.subTree);
  if (e.type === ae) {
    const t = X(e.children) && To(e.children, !1);
    return t ? _i(t) : void 0;
  }
  if (e.type !== st)
    return e;
}
// @__NO_SIDE_EFFECTS__
function Ge(e, t) {
  return ne(e) ? (
    // #8236: extend call and options.name access are considered side-effects
    // by Rollup, so we have to wrap it in a pure-annotated IIFE.
    Me({ name: e.name }, t, { setup: e })
  ) : e;
}
function wo(e) {
  e.ids = [e.ids[0] + e.ids[2]++ + "-", 0, 0];
}
function rs(e, t) {
  let n;
  return !!((n = Object.getOwnPropertyDescriptor(e, t)) && !n.configurable);
}
const Ln = /* @__PURE__ */ new WeakMap();
function hn(e, t, n, i, s = !1) {
  if (X(e)) {
    e.forEach(
      (I, B) => hn(
        I,
        t && (X(t) ? t[B] : t),
        n,
        i,
        s
      )
    );
    return;
  }
  if (Qt(i) && !s) {
    i.shapeFlag & 512 && i.type.__asyncResolved && i.component.subTree.component && hn(e, t, n, i.component.subTree);
    return;
  }
  const l = i.shapeFlag & 4 ? ii(i.component) : i.el, r = s ? null : l, { i: o, r: a } = e, f = t && t.r, u = o.refs === ye ? o.refs = {} : o.refs, h = o.setupState, b = /* @__PURE__ */ ue(h), P = h === ye ? Fs : (I) => rs(u, I) ? !1 : ce(b, I), $ = (I, B) => !(B && rs(u, B));
  if (f != null && f !== a) {
    if (as(t), Ce(f))
      u[f] = null, P(f) && (h[f] = null);
    else if (/* @__PURE__ */ je(f)) {
      const I = t;
      $(f, I.k) && (f.value = null), I.k && (u[I.k] = null);
    }
  }
  if (ne(a))
    $n(a, o, 12, [r, u]);
  else {
    const I = Ce(a), B = /* @__PURE__ */ je(a);
    if (I || B) {
      const z = () => {
        if (e.f) {
          const W = I ? P(a) ? h[a] : u[a] : $() || !e.k ? a.value : u[e.k];
          if (s)
            X(W) && Ei(W, l);
          else if (X(W))
            W.includes(l) || W.push(l);
          else if (I)
            u[a] = [l], P(a) && (h[a] = u[a]);
          else {
            const T = [l];
            $(a, e.k) && (a.value = T), e.k && (u[e.k] = T);
          }
        } else I ? (u[a] = r, P(a) && (h[a] = r)) : B && ($(a, e.k) && (a.value = r), e.k && (u[e.k] = r));
      };
      if (r) {
        const W = () => {
          z(), Ln.delete(e);
        };
        W.id = -1, Ln.set(e, W), We(W, n);
      } else
        as(e), z();
    }
  }
}
function as(e) {
  const t = Ln.get(e);
  t && (t.flags |= 8, Ln.delete(e));
}
Gn().requestIdleCallback;
Gn().cancelIdleCallback;
const Qt = (e) => !!e.type.__asyncLoader, Hi = (e) => e.type.__isKeepAlive;
function pr(e, t) {
  xo(e, "a", t);
}
function hr(e, t) {
  xo(e, "da", t);
}
function xo(e, t, n = Je) {
  const i = e.__wdc || (e.__wdc = () => {
    let s = n;
    for (; s; ) {
      if (s.isDeactivated)
        return;
      s = s.parent;
    }
    return e();
  });
  if (bn(t, i, n), n) {
    let s = n.parent;
    for (; s && s.parent; )
      Hi(s.parent.vnode) && mr(i, t, n, s), s = s.parent;
  }
}
function mr(e, t, n, i) {
  const s = bn(
    t,
    e,
    i,
    !0
    /* prepend */
  ), l = bn(
    "um",
    () => Ei(i[t], s),
    n
  );
  l.flags = 16;
}
function bn(e, t, n = Je, i = !1) {
  if (n) {
    const s = n[e] || (n[e] = []), l = t.__weh || (t.__weh = (...r) => {
      bt();
      const o = kn(n), a = ft(t, n, e, r);
      return o(), wt(), a;
    });
    return i ? s.unshift(l) : s.push(l), l;
  }
}
const Pt = (e) => (t, n = Je) => {
  (!_n || e === "sp") && bn(e, (...i) => t(...i), n);
}, gr = Pt("bm"), Rt = Pt("m"), vr = Pt(
  "bu"
), yr = Pt("u"), Ui = Pt(
  "bum"
), br = Pt("um"), wr = Pt(
  "sp"
), xr = Pt("rtg"), _r = Pt("rtc");
function Sr(e, t = Je) {
  bn("ec", e, t);
}
const Cr = /* @__PURE__ */ Symbol.for("v-ndc");
function Ee(e, t, n, i) {
  let s;
  const l = n, r = X(e);
  if (r || Ce(e)) {
    const o = r && /* @__PURE__ */ kt(e);
    let a = !1, f = !1;
    o && (a = !/* @__PURE__ */ Qe(e), f = /* @__PURE__ */ dt(e), e = Xn(e)), s = new Array(e.length);
    for (let u = 0, h = e.length; u < h; u++)
      s[u] = t(
        a ? f ? At(et(e[u])) : et(e[u]) : e[u],
        u,
        void 0,
        l
      );
  } else if (typeof e == "number")
    if (!Number.isInteger(e) || e < 0)
      s = [];
    else {
      s = new Array(e);
      for (let o = 0; o < e; o++)
        s[o] = t(o + 1, o, void 0, l);
    }
  else if (ve(e))
    if (e[Symbol.iterator])
      s = Array.from(
        e,
        (o, a) => t(o, a, void 0, l)
      );
    else {
      const o = Object.keys(e);
      s = new Array(o.length);
      for (let a = 0, f = o.length; a < f; a++) {
        const u = o[a];
        s[a] = t(e[u], u, a, l);
      }
    }
  else
    s = [];
  return s;
}
function $r(e, t, n, i, s, l) {
  if (n == null && (n = {}), Le.ce || Le.parent && Qt(Le.parent) && Le.parent.ce) {
    const f = n, u = Object.keys(f).length > 0;
    return f.name = t, D(), Un(
      ae,
      null,
      [Se("slot", f, i)],
      u ? -2 : 64
    );
  }
  let r = e[t];
  r && r._c && (r._d = !1);
  const o = Tt.length;
  D();
  let a;
  try {
    const f = r && _o(r(n)), u = n.key || l || // slot content array of a dynamic conditional slot may have a branch
    // key attached in the `createSlots` helper, respect that
    f && f.key;
    a = Un(
      ae,
      {
        key: (u && !ut(u) ? u : `_${t}`) + // #7256 force differentiate fallback content from actual content
        (!f && i ? "_fb" : "")
      },
      f || (i ? i() : []),
      f && e._ === 1 ? 64 : -2
    );
  } catch (f) {
    for (let u = Tt.length; u > o; u--) Wi();
    throw f;
  } finally {
    r && r._c && (r._d = !0);
  }
  return a.scopeId && (a.slotScopeIds = [a.scopeId + "-s"]), a;
}
function _o(e) {
  return e.some((t) => ni(t) ? !(t.type === st || t.type === ae && !_o(t.children)) : !0) ? e : null;
}
const Si = (e) => e ? Bo(e) ? ii(e) : Si(e.parent) : null, mn = (
  // Move PURE marker to new line to workaround compiler discarding it
  // due to type annotation
  /* @__PURE__ */ Me(/* @__PURE__ */ Object.create(null), {
    $: (e) => e,
    $el: (e) => e.vnode.el,
    $data: (e) => e.data,
    $props: (e) => e.props,
    $attrs: (e) => e.attrs,
    $slots: (e) => e.slots,
    $refs: (e) => e.refs,
    $parent: (e) => Si(e.parent),
    $root: (e) => Si(e.root),
    $host: (e) => e.ce,
    $emit: (e) => e.emit,
    $options: (e) => Co(e),
    $forceUpdate: (e) => e.f || (e.f = () => {
      Li(e.update);
    }),
    $nextTick: (e) => e.n || (e.n = co.bind(e.proxy)),
    $watch: (e) => ur.bind(e)
  })
), di = (e, t) => e !== ye && !e.__isScriptSetup && ce(e, t), kr = {
  get({ _: e }, t) {
    if (t === "__v_skip")
      return !0;
    const { ctx: n, setupState: i, data: s, props: l, accessCache: r, type: o, appContext: a } = e;
    if (t[0] !== "$") {
      const b = r[t];
      if (b !== void 0)
        switch (b) {
          case 1:
            return i[t];
          case 2:
            return s[t];
          case 4:
            return n[t];
          case 3:
            return l[t];
        }
      else {
        if (di(i, t))
          return r[t] = 1, i[t];
        if (s !== ye && ce(s, t))
          return r[t] = 2, s[t];
        if (ce(l, t))
          return r[t] = 3, l[t];
        if (n !== ye && ce(n, t))
          return r[t] = 4, n[t];
        Ci && (r[t] = 0);
      }
    }
    const f = mn[t];
    let u, h;
    if (f)
      return t === "$attrs" && Ve(e.attrs, "get", ""), f(e);
    if (
      // css module (injected by vue-loader)
      (u = o.__cssModules) && (u = u[t])
    )
      return u;
    if (n !== ye && ce(n, t))
      return r[t] = 4, n[t];
    if (
      // global properties
      h = a.config.globalProperties, ce(h, t)
    )
      return h[t];
  },
  set({ _: e }, t, n) {
    const { data: i, setupState: s, ctx: l } = e;
    return di(s, t) ? (s[t] = n, !0) : i !== ye && ce(i, t) ? (i[t] = n, !0) : ce(e.props, t) || t[0] === "$" && t.slice(1) in e ? !1 : (l[t] = n, !0);
  },
  has({
    _: { data: e, setupState: t, accessCache: n, ctx: i, appContext: s, props: l, type: r }
  }, o) {
    let a;
    return !!(n[o] || e !== ye && o[0] !== "$" && ce(e, o) || di(t, o) || ce(l, o) || ce(i, o) || ce(mn, o) || ce(s.config.globalProperties, o) || (a = r.__cssModules) && a[o]);
  },
  defineProperty(e, t, n) {
    return n.get != null ? e._.accessCache[t] = 0 : ce(n, "value") && this.set(e, t, n.value, null), Reflect.defineProperty(e, t, n);
  }
};
function cs(e) {
  return X(e) ? e.reduce(
    (t, n) => (t[n] = null, t),
    {}
  ) : e;
}
let Ci = !0;
function Tr(e) {
  const t = Co(e), n = e.proxy, i = e.ctx;
  Ci = !1, t.beforeCreate && us(t.beforeCreate, e, "bc");
  const {
    // state
    data: s,
    computed: l,
    methods: r,
    watch: o,
    provide: a,
    inject: f,
    // lifecycle
    created: u,
    beforeMount: h,
    mounted: b,
    beforeUpdate: P,
    updated: $,
    activated: I,
    deactivated: B,
    beforeDestroy: z,
    beforeUnmount: W,
    destroyed: T,
    unmounted: k,
    render: L,
    renderTracked: A,
    renderTriggered: Y,
    errorCaptured: ie,
    serverPrefetch: de,
    // public API
    expose: fe,
    inheritAttrs: we,
    // assets
    components: $e,
    directives: xe,
    filters: Ae
  } = t;
  if (f && Pr(f, i, null), r)
    for (const E in r) {
      const U = r[E];
      ne(U) && (i[E] = U.bind(n));
    }
  if (s) {
    const E = s.call(n, n);
    ve(E) && (e.data = /* @__PURE__ */ Wt(E));
  }
  if (Ci = !0, l)
    for (const E in l) {
      const U = l[E], Q = ne(U) ? U.bind(n, n) : ne(U.get) ? U.get.bind(n, n) : yt, K = !ne(U) && ne(U.set) ? U.set.bind(n) : yt, y = ze({
        get: Q,
        set: K
      });
      Object.defineProperty(i, E, {
        enumerable: !0,
        configurable: !0,
        get: () => y.value,
        set: (H) => y.value = H
      });
    }
  if (o)
    for (const E in o)
      So(o[E], i, n, E);
  if (a) {
    const E = ne(a) ? a.call(n) : a;
    Reflect.ownKeys(E).forEach((U) => {
      rr(U, E[U]);
    });
  }
  u && us(u, e, "c");
  function R(E, U) {
    X(U) ? U.forEach((Q) => E(Q.bind(n))) : U && E(U.bind(n));
  }
  if (R(gr, h), R(Rt, b), R(vr, P), R(yr, $), R(pr, I), R(hr, B), R(Sr, ie), R(_r, A), R(xr, Y), R(Ui, W), R(br, k), R(wr, de), X(fe))
    if (fe.length) {
      const E = e.exposed || (e.exposed = {});
      fe.forEach((U) => {
        Object.defineProperty(E, U, {
          get: () => n[U],
          set: (Q) => n[U] = Q,
          enumerable: !0
        });
      });
    } else e.exposed || (e.exposed = {});
  L && e.render === yt && (e.render = L), we != null && (e.inheritAttrs = we), $e && (e.components = $e), xe && (e.directives = xe), de && wo(e);
}
function Pr(e, t, n = yt) {
  X(e) && (e = $i(e));
  for (const i in e) {
    const s = e[i];
    let l;
    ve(s) ? "default" in s ? l = Fn(
      s.from || i,
      s.default,
      !0
    ) : l = Fn(s.from || i) : l = Fn(s), /* @__PURE__ */ je(l) ? Object.defineProperty(t, i, {
      enumerable: !0,
      configurable: !0,
      get: () => l.value,
      set: (r) => l.value = r
    }) : t[i] = l;
  }
}
function us(e, t, n) {
  ft(
    X(e) ? e.map((i) => i.bind(t.proxy)) : e.bind(t.proxy),
    t,
    n
  );
}
function So(e, t, n, i) {
  let s = i.includes(".") ? yo(n, i) : () => n[i];
  if (Ce(e)) {
    const l = t[e];
    ne(l) && it(s, l);
  } else if (ne(e))
    it(s, e.bind(n));
  else if (ve(e))
    if (X(e))
      e.forEach((l) => So(l, t, n, i));
    else {
      const l = ne(e.handler) ? e.handler.bind(n) : t[e.handler];
      ne(l) && it(s, l, e);
    }
}
function Co(e) {
  const t = e.type, { mixins: n, extends: i } = t, {
    mixins: s,
    optionsCache: l,
    config: { optionMergeStrategies: r }
  } = e.appContext, o = l.get(t);
  let a;
  return o ? a = o : !s.length && !n && !i ? a = t : (a = {}, s.length && s.forEach(
    (f) => Hn(a, f, r, !0)
  ), Hn(a, t, r)), ve(t) && l.set(t, a), a;
}
function Hn(e, t, n, i = !1) {
  const { mixins: s, extends: l } = t;
  l && Hn(e, l, n, !0), s && s.forEach(
    (r) => Hn(e, r, n, !0)
  );
  for (const r in t)
    if (!(i && r === "expose")) {
      const o = Ir[r] || n && n[r];
      e[r] = o ? o(e[r], t[r]) : t[r];
    }
  return e;
}
const Ir = {
  data: ds,
  props: fs,
  emits: fs,
  // objects
  methods: an,
  computed: an,
  // lifecycle
  beforeCreate: Ke,
  created: Ke,
  beforeMount: Ke,
  mounted: Ke,
  beforeUpdate: Ke,
  updated: Ke,
  beforeDestroy: Ke,
  beforeUnmount: Ke,
  destroyed: Ke,
  unmounted: Ke,
  activated: Ke,
  deactivated: Ke,
  errorCaptured: Ke,
  serverPrefetch: Ke,
  // assets
  components: an,
  directives: an,
  // watch
  watch: Mr,
  // provide / inject
  provide: ds,
  inject: Er
};
function ds(e, t) {
  return t ? e ? function() {
    return Me(
      ne(e) ? e.call(this, this) : e,
      ne(t) ? t.call(this, this) : t
    );
  } : t : e;
}
function Er(e, t) {
  return an($i(e), $i(t));
}
function $i(e) {
  if (X(e)) {
    const t = {};
    for (let n = 0; n < e.length; n++)
      t[e[n]] = e[n];
    return t;
  }
  return e;
}
function Ke(e, t) {
  return e ? [...new Set([].concat(e, t))] : t;
}
function an(e, t) {
  return e ? Me(/* @__PURE__ */ Object.create(null), e, t) : t;
}
function fs(e, t) {
  return e ? X(e) && X(t) ? [.../* @__PURE__ */ new Set([...e, ...t])] : Me(
    /* @__PURE__ */ Object.create(null),
    cs(e),
    cs(t ?? {})
  ) : t;
}
function Mr(e, t) {
  if (!e) return t;
  if (!t) return e;
  const n = Me(/* @__PURE__ */ Object.create(null), e);
  for (const i in t)
    n[i] = Ke(e[i], t[i]);
  return n;
}
function $o() {
  return {
    app: null,
    config: {
      isNativeTag: Fs,
      performance: !1,
      globalProperties: {},
      optionMergeStrategies: {},
      errorHandler: void 0,
      warnHandler: void 0,
      compilerOptions: {}
    },
    mixins: [],
    components: {},
    directives: {},
    provides: /* @__PURE__ */ Object.create(null),
    optionsCache: /* @__PURE__ */ new WeakMap(),
    propsCache: /* @__PURE__ */ new WeakMap(),
    emitsCache: /* @__PURE__ */ new WeakMap()
  };
}
let Or = 0;
function Ar(e, t) {
  return function(i, s = null) {
    ne(i) || (i = Me({}, i)), s != null && !ve(s) && (s = null);
    const l = $o(), r = /* @__PURE__ */ new WeakSet(), o = [];
    let a = !1;
    const f = l.app = {
      _uid: Or++,
      _component: i,
      _props: s,
      _container: null,
      _context: l,
      _instance: null,
      version: da,
      get config() {
        return l.config;
      },
      set config(u) {
      },
      use(u, ...h) {
        return r.has(u) || (u && ne(u.install) ? (r.add(u), u.install(f, ...h)) : ne(u) && (r.add(u), u(f, ...h))), f;
      },
      mixin(u) {
        return l.mixins.includes(u) || l.mixins.push(u), f;
      },
      component(u, h) {
        return h ? (l.components[u] = h, f) : l.components[u];
      },
      directive(u, h) {
        return h ? (l.directives[u] = h, f) : l.directives[u];
      },
      mount(u, h, b) {
        if (!a) {
          const P = f._ceVNode || Se(i, s);
          return P.appContext = l, b === !0 ? b = "svg" : b === !1 && (b = void 0), e(P, u, b), a = !0, f._container = u, u.__vue_app__ = f, ii(P.component);
        }
      },
      onUnmount(u) {
        o.push(u);
      },
      unmount() {
        a && (ft(
          o,
          f._instance,
          16
        ), e(null, f._container), delete f._container.__vue_app__);
      },
      provide(u, h) {
        return l.provides[u] = h, f;
      },
      runWithContext(u) {
        const h = en;
        en = f;
        try {
          return u();
        } finally {
          en = h;
        }
      }
    };
    return f;
  };
}
let en = null;
const Rr = (e, t) => t === "modelValue" || t === "model-value" ? e.modelModifiers : e[`${t}Modifiers`] || e[`${at(t)}Modifiers`] || e[`${Jt(t)}Modifiers`];
function Fr(e, t, ...n) {
  if (e.isUnmounted) return;
  const i = e.vnode.props || ye;
  let s = n;
  const l = t.startsWith("update:"), r = l && Rr(i, t.slice(7));
  r && (r.trim && (s = n.map((u) => Ce(u) ? u.trim() : u)), r.number && (s = s.map(Sn)));
  let o, a = i[o = si(t)] || // also try camelCase event handler (#2249)
  i[o = si(at(t))];
  !a && l && (a = i[o = si(Jt(t))]), a && ft(
    a,
    e,
    6,
    s
  );
  const f = i[o + "Once"];
  if (f) {
    if (!e.emitted)
      e.emitted = {};
    else if (e.emitted[o])
      return;
    e.emitted[o] = !0, ft(
      f,
      e,
      6,
      s
    );
  }
}
const Vr = /* @__PURE__ */ new WeakMap();
function ko(e, t, n = !1) {
  const i = n ? Vr : t.emitsCache, s = i.get(e);
  if (s !== void 0)
    return s;
  const l = e.emits;
  let r = {}, o = !1;
  if (!ne(e)) {
    const a = (f) => {
      const u = ko(f, t, !0);
      u && (o = !0, Me(r, u));
    };
    !n && t.mixins.length && t.mixins.forEach(a), e.extends && a(e.extends), e.mixins && e.mixins.forEach(a);
  }
  return !l && !o ? (ve(e) && i.set(e, null), null) : (X(l) ? l.forEach((a) => r[a] = null) : Me(r, l), ve(e) && i.set(e, r), r);
}
function ei(e, t) {
  return !e || !Jn(t) ? !1 : (t = t.slice(2), t = t === "Once" ? t : t.replace(/Once$/, ""), ce(e, t[0].toLowerCase() + t.slice(1)) || ce(e, Jt(t)) || ce(e, t));
}
function ps(e) {
  const {
    type: t,
    vnode: n,
    proxy: i,
    withProxy: s,
    propsOptions: [l],
    slots: r,
    attrs: o,
    emit: a,
    render: f,
    renderCache: u,
    props: h,
    data: b,
    setupState: P,
    ctx: $,
    inheritAttrs: I
  } = e, B = Nn(e);
  let z, W;
  try {
    if (n.shapeFlag & 4) {
      const k = s || i, L = k;
      z = gt(
        f.call(
          L,
          k,
          u,
          h,
          P,
          b,
          $
        )
      ), W = o;
    } else {
      const k = t;
      z = gt(
        k.length > 1 ? k(
          h,
          { attrs: o, slots: r, emit: a }
        ) : k(
          h,
          null
        )
      ), W = t.props ? o : jr(o);
    }
  } catch (k) {
    Tt.length = 0, Zn(k, e, 1), z = Se(st);
  }
  let T = z;
  if (W && I !== !1) {
    const k = Object.keys(W), { shapeFlag: L } = T;
    k.length && L & 7 && (l && k.some(Yn) && (W = Dr(
      W,
      l
    )), T = nn(T, W, !1, !0));
  }
  if (n.dirs && (T = nn(T, null, !1, !0), T.dirs = T.dirs ? T.dirs.concat(n.dirs) : n.dirs), n.transition) {
    const k = Qn(T.type) && bo(T) || T;
    pn(k, n.transition);
  }
  return z = T, Nn(B), z;
}
function To(e, t = !0) {
  let n;
  for (let i = 0; i < e.length; i++) {
    const s = e[i];
    if (ni(s)) {
      if (s.type !== st || s.children === "v-if") {
        if (n)
          return;
        n = s;
      }
    } else
      return;
  }
  return n;
}
const jr = (e) => {
  let t;
  for (const n in e)
    (n === "class" || n === "style" || Jn(n)) && ((t || (t = {}))[n] = e[n]);
  return t;
}, Dr = (e, t) => {
  const n = {};
  for (const i in e)
    (!Yn(i) || !(i.slice(9) in t)) && (n[i] = e[i]);
  return n;
};
function Nr(e, t, n) {
  const { props: i, children: s, component: l } = e, { props: r, children: o, patchFlag: a } = t, f = l.emitsOptions;
  if (t.dirs || t.transition)
    return !0;
  if (n && a >= 0) {
    if (a & 1024)
      return !0;
    if (a & 16)
      return i ? hs(i, r, f) : !!r;
    if (a & 8) {
      const u = t.dynamicProps;
      for (let h = 0; h < u.length; h++) {
        const b = u[h];
        if (Po(r, i, b) && !ei(f, b))
          return !0;
      }
    }
  } else
    return (s || o) && (!o || !o.$stable) ? !0 : i === r ? !1 : i ? r ? hs(i, r, f) : !0 : !!r;
  return !1;
}
function hs(e, t, n) {
  const i = Object.keys(t);
  if (i.length !== Object.keys(e).length)
    return !0;
  for (let s = 0; s < i.length; s++) {
    const l = i[s];
    if (!ce(e, l) || Po(t, e, l) && !ei(n, l))
      return !0;
  }
  return !1;
}
function Po(e, t, n) {
  const i = e[n], s = t[n];
  return n === "style" && ve(i) && ve(s) ? !Ot(i, s) : i !== s;
}
function Lr({ vnode: e, parent: t, suspense: n }, i) {
  for (; t; ) {
    const s = t.subTree;
    if (s.suspense && s.suspense.activeBranch === e && (s.suspense.vnode.el = s.el = i, e = s), s === e)
      (e = t.vnode).el = i, t = t.parent;
    else
      break;
  }
  n && n.activeBranch === e && (n.vnode.el = i);
}
const Io = {}, Eo = () => Object.create(Io), Mo = (e) => Object.getPrototypeOf(e) === Io;
function Hr(e, t, n, i = !1) {
  const s = {}, l = Eo();
  e.propsDefaults = /* @__PURE__ */ Object.create(null), Oo(e, t, s, l);
  for (const r in e.propsOptions[0])
    r in s || (s[r] = void 0);
  n ? e.props = i ? s : /* @__PURE__ */ Yl(s) : e.type.props ? e.props = s : e.props = l, e.attrs = l;
}
function Ur(e, t, n, i) {
  const {
    props: s,
    attrs: l,
    vnode: { patchFlag: r }
  } = e, o = /* @__PURE__ */ ue(s), [a] = e.propsOptions;
  let f = !1;
  if (
    // always force full diff in dev
    // - #1942 if hmr is enabled with sfc component
    // - vite#872 non-sfc component used by sfc component
    (i || r > 0) && !(r & 16)
  ) {
    if (r & 8) {
      const u = e.vnode.dynamicProps;
      for (let h = 0; h < u.length; h++) {
        let b = u[h];
        if (ei(e.emitsOptions, b))
          continue;
        const P = t[b];
        if (a)
          if (ce(l, b))
            P !== l[b] && (l[b] = P, f = !0);
          else {
            const $ = at(b);
            s[$] = ki(
              a,
              o,
              $,
              P,
              e,
              !1
            );
          }
        else
          P !== l[b] && (l[b] = P, f = !0);
      }
    }
  } else {
    Oo(e, t, s, l) && (f = !0);
    let u;
    for (const h in o)
      (!t || // for camelCase
      !ce(t, h) && // it's possible the original props was passed in as kebab-case
      // and converted to camelCase (#955)
      ((u = Jt(h)) === h || !ce(t, u))) && (a ? n && // for camelCase
      (n[h] !== void 0 || // for kebab-case
      n[u] !== void 0) && (s[h] = ki(
        a,
        o,
        h,
        void 0,
        e,
        !0
      )) : delete s[h]);
    if (l !== o)
      for (const h in l)
        (!t || !ce(t, h)) && (delete l[h], f = !0);
  }
  f && $t(e.attrs, "set", "");
}
function Oo(e, t, n, i) {
  const [s, l] = e.propsOptions;
  let r = !1, o;
  if (t)
    for (let a in t) {
      if (un(a))
        continue;
      const f = t[a];
      let u;
      s && ce(s, u = at(a)) ? !l || !l.includes(u) ? n[u] = f : (o || (o = {}))[u] = f : ei(e.emitsOptions, a) || (!(a in i) || f !== i[a]) && (i[a] = f, r = !0);
    }
  if (l) {
    const a = /* @__PURE__ */ ue(n), f = o || ye;
    for (let u = 0; u < l.length; u++) {
      const h = l[u];
      n[h] = ki(
        s,
        a,
        h,
        f[h],
        e,
        !ce(f, h)
      );
    }
  }
  return r;
}
function ki(e, t, n, i, s, l) {
  const r = e[n];
  if (r != null) {
    const o = ce(r, "default");
    if (o && i === void 0) {
      const a = r.default;
      if (r.type !== Function && !r.skipFactory && ne(a)) {
        const { propsDefaults: f } = s;
        if (n in f)
          i = f[n];
        else {
          const u = kn(s);
          i = f[n] = a.call(
            null,
            t
          ), u();
        }
      } else
        i = a;
      s.ce && s.ce._setProp(n, i);
    }
    r[
      0
      /* shouldCast */
    ] && (l && !o ? i = !1 : r[
      1
      /* shouldCastTrue */
    ] && (i === "" || i === Jt(n)) && (i = !0));
  }
  return i;
}
const Br = /* @__PURE__ */ new WeakMap();
function Ao(e, t, n = !1) {
  const i = n ? Br : t.propsCache, s = i.get(e);
  if (s)
    return s;
  const l = e.props, r = {}, o = [];
  let a = !1;
  if (!ne(e)) {
    const u = (h) => {
      a = !0;
      const [b, P] = Ao(h, t, !0);
      Me(r, b), P && o.push(...P);
    };
    !n && t.mixins.length && t.mixins.forEach(u), e.extends && u(e.extends), e.mixins && e.mixins.forEach(u);
  }
  if (!l && !a)
    return ve(e) && i.set(e, Ht), Ht;
  if (X(l))
    for (let u = 0; u < l.length; u++) {
      const h = at(l[u]);
      ms(h) && (r[h] = ye);
    }
  else if (l)
    for (const u in l) {
      const h = at(u);
      if (ms(h)) {
        const b = l[u], P = r[h] = X(b) || ne(b) ? { type: b } : Me({}, b), $ = P.type;
        let I = !1, B = !0;
        if (X($))
          for (let z = 0; z < $.length; ++z) {
            const W = $[z], T = ne(W) && W.name;
            if (T === "Boolean") {
              I = !0;
              break;
            } else T === "String" && (B = !1);
          }
        else
          I = ne($) && $.name === "Boolean";
        P[
          0
          /* shouldCast */
        ] = I, P[
          1
          /* shouldCastTrue */
        ] = B, (I || ce(P, "default")) && o.push(h);
      }
    }
  const f = [r, o];
  return ve(e) && i.set(e, f), f;
}
function ms(e) {
  return e[0] !== "$" && !un(e);
}
const Bi = (e) => e === "_" || e === "_ctx" || e === "$stable", Ki = (e) => X(e) ? e.map(gt) : [gt(e)], Kr = (e, t, n) => {
  if (t._n)
    return t;
  const i = go((...s) => Ki(t(...s)), n);
  return i._c = !1, i;
}, Ro = (e, t, n) => {
  const i = e._ctx;
  for (const s in e) {
    if (Bi(s)) continue;
    const l = e[s];
    if (ne(l))
      t[s] = Kr(s, l, i);
    else if (l != null) {
      const r = Ki(l);
      t[s] = () => r;
    }
  }
}, Fo = (e, t) => {
  const n = Ki(t);
  e.slots.default = () => n;
}, Vo = (e, t, n) => {
  for (const i in t)
    (n || !Bi(i)) && (e[i] = t[i]);
}, Wr = (e, t, n) => {
  const i = e.slots = Eo();
  if (e.vnode.shapeFlag & 32) {
    const s = t._;
    s ? (Vo(i, t, n), n && Ls(i, "_", s, !0)) : Ro(t, i);
  } else t && Fo(e, t);
}, qr = (e, t, n) => {
  const { vnode: i, slots: s } = e;
  let l = !0, r = ye;
  if (i.shapeFlag & 32) {
    const o = t._;
    o ? n && o === 1 ? l = !1 : Vo(s, t, n) : (l = !t.$stable, Ro(t, s)), r = t;
  } else t && (Fo(e, t), r = { default: 1 });
  if (l)
    for (const o in s)
      !Bi(o) && r[o] == null && delete s[o];
}, We = Zr;
function Jr(e) {
  return Yr(e);
}
function Yr(e, t) {
  const n = Gn();
  n.__VUE__ = !0;
  const {
    insert: i,
    remove: s,
    patchProp: l,
    createElement: r,
    createText: o,
    createComment: a,
    setText: f,
    setElementText: u,
    parentNode: h,
    nextSibling: b,
    setScopeId: P = yt,
    insertStaticContent: $
  } = e, I = (d, p, v, C = null, x = null, _ = null, M = void 0, O = null, m = !!p.dynamicChildren) => {
    if (d === p)
      return;
    d && !rn(d, p) && (C = Re(d), H(d, x, _, !0), d = null), p.patchFlag === -2 && (m = !1, p.dynamicChildren = null), p.dynamicChildren && d && d.dynamicChildren && d.dynamicChildren.hasOnce && (p.dynamicChildren === Ht && (p.dynamicChildren = []), p.dynamicChildren.hasOnce = !0);
    const { type: w, ref: q, shapeFlag: V } = p;
    switch (w) {
      case ti:
        B(d, p, v, C);
        break;
      case st:
        z(d, p, v, C);
        break;
      case pi:
        d == null && W(p, v, C, M);
        break;
      case ae:
        $e(
          d,
          p,
          v,
          C,
          x,
          _,
          M,
          O,
          m
        );
        break;
      default:
        V & 1 ? L(
          d,
          p,
          v,
          C,
          x,
          _,
          M,
          O,
          m
        ) : V & 6 ? xe(
          d,
          p,
          v,
          C,
          x,
          _,
          M,
          O,
          m
        ) : (V & 64 || V & 128) && w.process(
          d,
          p,
          v,
          C,
          x,
          _,
          M,
          O,
          m,
          Oe
        );
    }
    q != null && x ? hn(q, d && d.ref, _, p || d, !p) : q == null && d && d.ref != null && hn(d.ref, null, _, d, !0);
  }, B = (d, p, v, C) => {
    if (d == null)
      i(
        p.el = o(p.children),
        v,
        C
      );
    else {
      const x = p.el = d.el;
      p.children !== d.children && f(x, p.children);
    }
  }, z = (d, p, v, C) => {
    d == null ? i(
      p.el = a(p.children || ""),
      v,
      C
    ) : p.el = d.el;
  }, W = (d, p, v, C) => {
    [d.el, d.anchor] = $(
      d.children,
      p,
      v,
      C,
      d.el,
      d.anchor
    );
  }, T = ({ el: d, anchor: p }, v, C) => {
    let x;
    for (; d && d !== p; )
      x = b(d), i(d, v, C), d = x;
    i(p, v, C);
  }, k = ({ el: d, anchor: p }) => {
    let v;
    for (; d && d !== p; )
      v = b(d), s(d), d = v;
    s(p);
  }, L = (d, p, v, C, x, _, M, O, m) => {
    if (p.type === "svg" ? M = "svg" : p.type === "math" && (M = "mathml"), d == null)
      A(
        p,
        v,
        C,
        x,
        _,
        M,
        O,
        m
      );
    else {
      const w = d.el && d.el._isVueCE ? d.el : null;
      try {
        w && w._beginPatch(), de(
          d,
          p,
          x,
          _,
          M,
          O,
          m
        );
      } finally {
        w && w._endPatch();
      }
    }
  }, A = (d, p, v, C, x, _, M, O) => {
    let m, w;
    const { props: q, shapeFlag: V, transition: J, dirs: Z } = d;
    if (m = d.el = r(
      d.type,
      _,
      q && q.is,
      q
    ), V & 8 ? u(m, d.children) : V & 16 && ie(
      d.children,
      m,
      null,
      C,
      x,
      fi(d, _),
      M,
      O
    ), Z && Vt(d, null, C, "created"), Y(m, d, d.scopeId, M, C), q) {
      for (const he in q)
        he !== "value" && !un(he) && l(m, he, null, q[he], _, C);
      "value" in q && l(m, "value", null, q.value, _), (w = q.onVnodeBeforeMount) && pt(w, C, d);
    }
    Z && Vt(d, null, C, "beforeMount");
    const re = zr(x, J);
    re ? J.beforeEnter(m) : J && !J.persisted && (m[Xr] = !0), i(m, p, v), ((w = q && q.onVnodeMounted) || re || Z) && We(() => {
      try {
        w && pt(w, C, d), re && J.enter(m), Z && Vt(d, null, C, "mounted");
      } finally {
      }
    }, x);
  }, Y = (d, p, v, C, x) => {
    if (v && P(d, v), C)
      for (let _ = 0; _ < C.length; _++)
        P(d, C[_]);
    if (x) {
      let _ = x.subTree;
      if (p === _ || No(_.type) && (_.ssContent === p || _.ssFallback === p)) {
        const M = x.vnode;
        Y(
          d,
          M,
          M.scopeId,
          M.slotScopeIds,
          x.parent
        );
      }
    }
  }, ie = (d, p, v, C, x, _, M, O, m = 0) => {
    for (let w = m; w < d.length; w++) {
      const q = d[w] = O ? Ct(d[w]) : gt(d[w]);
      I(
        null,
        q,
        p,
        v,
        C,
        x,
        _,
        M,
        O
      );
    }
  }, de = (d, p, v, C, x, _, M) => {
    const O = p.el = d.el;
    let { patchFlag: m, dynamicChildren: w, dirs: q } = p;
    m |= d.patchFlag & 16;
    const V = d.props || ye, J = p.props || ye;
    let Z;
    if (v && jt(v, !1), (Z = J.onVnodeBeforeUpdate) && pt(Z, v, p, d), q && Vt(p, d, v, "beforeUpdate"), v && jt(v, !0), // #6385 the old vnode may be a user-wrapped non-isomorphic block
    // Force full diff when block metadata is unstable.
    w && (!d.dynamicChildren || d.dynamicChildren.length !== w.length) && (m = 0, M = !1, w = null), (V.innerHTML && J.innerHTML == null || V.textContent && J.textContent == null) && u(O, ""), w ? fe(
      d.dynamicChildren,
      w,
      O,
      v,
      C,
      fi(p, x),
      _
    ) : M || U(
      d,
      p,
      O,
      null,
      v,
      C,
      fi(p, x),
      _,
      !1
    ), m > 0) {
      if (m & 16)
        we(O, V, J, v, x);
      else if (m & 2 && V.class !== J.class && l(O, "class", null, J.class, x), m & 4 && l(O, "style", V.style, J.style, x), m & 8) {
        const re = p.dynamicProps;
        for (let he = 0; he < re.length; he++) {
          const me = re[he], _e = V[me], ke = J[me];
          (ke !== _e || me === "value") && l(O, me, _e, ke, x, v);
        }
      }
      m & 1 && d.children !== p.children && u(O, p.children);
    } else !M && w == null && we(O, V, J, v, x);
    ((Z = J.onVnodeUpdated) || q) && We(() => {
      Z && pt(Z, v, p, d), q && Vt(p, d, v, "updated");
    }, C);
  }, fe = (d, p, v, C, x, _, M) => {
    for (let O = 0; O < p.length; O++) {
      const m = d[O], w = p[O], q = m.el || gn(m), V = (
        // oldVNode may be an errored async setup() component inside Suspense
        // which will not have a mounted element
        q && // - In the case of a Fragment, we need to provide the actual parent
        // of the Fragment itself so it can move its children.
        (m.type === ae || // - In the case of different nodes, there is going to be a replacement
        // which also requires the correct parent container
        !rn(m, w) || // - In the case of a component, it could contain anything.
        m.shapeFlag & 198) ? h(q) : (
          // In other cases, the parent container is not actually used so we
          // just pass the block element here to avoid a DOM parentNode call.
          v
        )
      );
      I(
        m,
        w,
        V,
        null,
        C,
        x,
        _,
        M,
        !0
      );
    }
  }, we = (d, p, v, C, x) => {
    if (p !== v) {
      if (p !== ye)
        for (const _ in p)
          !un(_) && !(_ in v) && l(
            d,
            _,
            p[_],
            null,
            x,
            C
          );
      for (const _ in v) {
        if (un(_)) continue;
        const M = v[_], O = p[_];
        M !== O && _ !== "value" && l(d, _, O, M, x, C);
      }
      "value" in v && l(d, "value", p.value, v.value, x);
    }
  }, $e = (d, p, v, C, x, _, M, O, m) => {
    const w = p.el = d ? d.el : o(""), q = p.anchor = d ? d.anchor : o("");
    let { patchFlag: V, dynamicChildren: J, slotScopeIds: Z } = p;
    Z && (O = O ? O.concat(Z) : Z), d == null ? (i(w, v, C), i(q, v, C), ie(
      // #10007
      // such fragment like `<></>` will be compiled into
      // a fragment which doesn't have a children.
      // In this case fallback to an empty array
      p.children || [],
      v,
      q,
      x,
      _,
      M,
      O,
      m
    )) : V > 0 && V & 64 && J && // #2715 the previous fragment could've been a BAILed one as a result
    // of renderSlot() with no valid children
    d.dynamicChildren && d.dynamicChildren.length === J.length ? (fe(
      d.dynamicChildren,
      J,
      v,
      x,
      _,
      M,
      O
    ), // #2080 if the stable fragment has a key, it's a <template v-for> that may
    //  get moved around. Make sure all root level vnodes inherit el.
    // #2134 or if it's a component root, it may also get moved around
    // as the component is being moved.
    (p.key != null || x && p === x.subTree) && jo(
      d,
      p,
      !0
      /* shallow */
    )) : U(
      d,
      p,
      v,
      q,
      x,
      _,
      M,
      O,
      m
    );
  }, xe = (d, p, v, C, x, _, M, O, m) => {
    p.slotScopeIds = O, d == null ? p.shapeFlag & 512 ? x.ctx.activate(
      p,
      v,
      C,
      M,
      m
    ) : Ae(
      p,
      v,
      C,
      x,
      _,
      M,
      m
    ) : De(d, p, m);
  }, Ae = (d, p, v, C, x, _, M) => {
    const O = d.component = sa(
      d,
      C,
      x
    );
    if (Hi(d) && (O.ctx.renderer = Oe), la(O, !1, M), O.asyncDep) {
      if (x && x.registerDep(
        O,
        R,
        M,
        _
      ), !d.el) {
        const m = O.subTree = Se(st);
        z(null, m, p, v), d.placeholder = m.el;
      }
    } else
      R(
        O,
        d,
        p,
        v,
        x,
        _,
        M
      );
  }, De = (d, p, v) => {
    const C = p.component = d.component;
    if (Nr(d, p, v))
      if (C.asyncDep && !C.asyncResolved) {
        p.el = d.el, p.placeholder = d.placeholder, E(C, p, v);
        return;
      } else
        C.next = p, C.update();
    else
      p.el = d.el, p.placeholder = d.placeholder, C.vnode = p;
  }, R = (d, p, v, C, x, _, M) => {
    const O = () => {
      if (d.isMounted) {
        let { next: V, bu: J, u: Z, parent: re, vnode: he } = d;
        {
          const tt = Do(d);
          if (tt) {
            V && (V.el = he.el, E(d, V, M)), tt.asyncDep.then(() => {
              const ot = () => {
                d.job.flags & 8 || (x && x.pendingBranch ? We(ot, x) : w());
              };
              ot.flags = 48, We(ot, x);
            });
            return;
          }
        }
        let me = V, _e;
        jt(d, !1), V ? (V.el = he.el, E(d, V, M)) : V = he, J && Rn(J), (_e = V.props && V.props.onVnodeBeforeUpdate) && pt(_e, re, V, he), jt(d, !0);
        const ke = ps(d), Ye = d.subTree;
        d.subTree = ke, I(
          Ye,
          ke,
          // parent may have changed if it's in a teleport. a root that is a
          // pending async component only has its placeholder comment
          h(
            Ye.el || gn(Ye)
          ),
          // anchor may have changed if it's in a fragment
          Re(Ye),
          d,
          x,
          _
        ), V.el = ke.el, me === null && Lr(d, ke.el), Z && We(Z, x), (_e = V.props && V.props.onVnodeUpdated) && We(
          () => pt(_e, re, V, he),
          x
        );
      } else {
        let V;
        const { el: J, props: Z } = p, { bm: re, m: he, parent: me, root: _e, type: ke } = d, Ye = Qt(p);
        jt(d, !1), re && Rn(re), !Ye && (V = Z && Z.onVnodeBeforeMount) && pt(V, me, p), jt(d, !0);
        {
          _e.ce && _e.ce._hasShadowRoot() && _e.ce._injectChildStyle(
            ke,
            d.parent ? d.parent.type : void 0
          );
          const tt = d.subTree = ps(d);
          I(
            null,
            tt,
            v,
            C,
            d,
            x,
            _
          ), p.el = tt.el;
        }
        if (he && We(he, x), !Ye && (V = Z && Z.onVnodeMounted)) {
          const tt = p;
          We(
            () => pt(V, me, tt),
            x
          );
        }
        (p.shapeFlag & 256 || me && Qt(me.vnode) && me.vnode.shapeFlag & 256) && d.a && We(d.a, x), d.isMounted = !0, p = v = C = null;
      }
    };
    d.scope.on();
    const m = d.effect = new qs(O);
    d.scope.off();
    const w = d.update = m.run.bind(m), q = d.job = m.runIfDirty.bind(m);
    q.i = d, q.id = d.uid, m.scheduler = () => Li(q), jt(d, !0), w();
  }, E = (d, p, v) => {
    p.component = d;
    const C = d.vnode.props;
    d.vnode = p, d.next = null, Ur(d, p.props, C, v), qr(d, p.children, v), bt(), fo(d), wt();
  }, U = (d, p, v, C, x, _, M, O, m = !1) => {
    const w = d && d.children, q = d ? d.shapeFlag : 0, V = p.children, { patchFlag: J, shapeFlag: Z } = p;
    if (J > 0) {
      if (J & 128) {
        K(
          w,
          V,
          v,
          C,
          x,
          _,
          M,
          O,
          m
        );
        return;
      } else if (J & 256) {
        Q(
          w,
          V,
          v,
          C,
          x,
          _,
          M,
          O,
          m
        );
        return;
      }
    }
    Z & 8 ? (q & 16 && Ue(w, x, _), V !== w && u(v, V)) : q & 16 ? Z & 16 ? K(
      w,
      V,
      v,
      C,
      x,
      _,
      M,
      O,
      m
    ) : Ue(w, x, _, !0) : (q & 8 && u(v, ""), Z & 16 && ie(
      V,
      v,
      C,
      x,
      _,
      M,
      O,
      m
    ));
  }, Q = (d, p, v, C, x, _, M, O, m) => {
    d = d || Ht, p = p || Ht;
    const w = d.length, q = p.length, V = Math.min(w, q);
    let J;
    for (J = 0; J < V; J++) {
      const Z = p[J] = m ? Ct(p[J]) : gt(p[J]);
      I(
        d[J],
        Z,
        v,
        null,
        x,
        _,
        M,
        O,
        m
      );
    }
    w > q ? Ue(
      d,
      x,
      _,
      !0,
      !1,
      V
    ) : ie(
      p,
      v,
      C,
      x,
      _,
      M,
      O,
      m,
      V
    );
  }, K = (d, p, v, C, x, _, M, O, m) => {
    let w = 0;
    const q = p.length;
    let V = d.length - 1, J = q - 1;
    for (; w <= V && w <= J; ) {
      const Z = d[w], re = p[w] = m ? Ct(p[w]) : gt(p[w]);
      if (rn(Z, re))
        I(
          Z,
          re,
          v,
          null,
          x,
          _,
          M,
          O,
          m
        );
      else
        break;
      w++;
    }
    for (; w <= V && w <= J; ) {
      const Z = d[V], re = p[J] = m ? Ct(p[J]) : gt(p[J]);
      if (rn(Z, re))
        I(
          Z,
          re,
          v,
          null,
          x,
          _,
          M,
          O,
          m
        );
      else
        break;
      V--, J--;
    }
    if (w > V) {
      if (w <= J) {
        const Z = J + 1, re = Z < q ? p[Z].el : C;
        for (; w <= J; )
          I(
            null,
            p[w] = m ? Ct(p[w]) : gt(p[w]),
            v,
            re,
            x,
            _,
            M,
            O,
            m
          ), w++;
      }
    } else if (w > J)
      for (; w <= V; )
        H(d[w], x, _, !0), w++;
    else {
      const Z = w, re = w, he = /* @__PURE__ */ new Map();
      for (w = re; w <= J; w++) {
        const Be = p[w] = m ? Ct(p[w]) : gt(p[w]);
        Be.key != null && he.set(Be.key, w);
      }
      let me, _e = 0;
      const ke = J - re + 1;
      let Ye = !1, tt = 0;
      const ot = new Array(ke);
      for (w = 0; w < ke; w++) ot[w] = 0;
      for (w = Z; w <= V; w++) {
        const Be = d[w];
        if (_e >= ke) {
          H(Be, x, _, !0);
          continue;
        }
        let nt;
        if (Be.key != null)
          nt = he.get(Be.key);
        else
          for (me = re; me <= J; me++)
            if (ot[me - re] === 0 && rn(Be, p[me])) {
              nt = me;
              break;
            }
        nt === void 0 ? H(Be, x, _, !0) : (ot[nt - re] = w + 1, nt >= tt ? tt = nt : Ye = !0, I(
          Be,
          p[nt],
          v,
          null,
          x,
          _,
          M,
          O,
          m
        ), _e++);
      }
      const Tn = Ye ? Gr(ot) : Ht;
      for (me = Tn.length - 1, w = ke - 1; w >= 0; w--) {
        const Be = re + w, nt = p[Be], Pn = p[Be + 1], on = Be + 1 < q ? (
          // #13559, #14173 fallback to el placeholder for unresolved async component
          Pn.el || gn(Pn)
        ) : C;
        ot[w] === 0 ? I(
          null,
          nt,
          v,
          on,
          x,
          _,
          M,
          O,
          m
        ) : Ye && (me < 0 || w !== Tn[me] ? y(nt, v, on, 2) : me--);
      }
    }
  }, y = (d, p, v, C, x = null) => {
    const { el: _, type: M, transition: O, children: m, shapeFlag: w } = d;
    if (w & 6) {
      y(d.component.subTree, p, v, C);
      return;
    }
    if (w & 128) {
      d.suspense.move(p, v, C);
      return;
    }
    if (w & 64) {
      M.move(d, p, v, Oe);
      return;
    }
    if (M === ae) {
      i(_, p, v);
      for (let V = 0; V < m.length; V++)
        y(m[V], p, v, C);
      i(d.anchor, p, v);
      return;
    }
    if (M === pi) {
      T(d, p, v);
      return;
    }
    if (C !== 2 && w & 1 && O)
      if (C === 0)
        O.persisted && !_[ui] ? i(_, p, v) : (O.beforeEnter(_), i(_, p, v), We(() => O.enter(_), x));
      else {
        const { leave: V, delayLeave: J, afterLeave: Z } = O, re = () => {
          d.ctx.isUnmounted ? s(_) : i(_, p, v);
        }, he = () => {
          const me = _._isLeaving || !!_[ui];
          _._isLeaving && _[ui](
            !0
            /* cancelled */
          ), O.persisted && !me ? re() : V(_, () => {
            re(), Z && Z();
          });
        };
        J ? J(_, re, he) : he();
      }
    else
      i(_, p, v);
  }, H = (d, p, v, C = !1, x = !1) => {
    const {
      type: _,
      props: M,
      ref: O,
      children: m,
      dynamicChildren: w,
      shapeFlag: q,
      patchFlag: V,
      dirs: J,
      cacheIndex: Z,
      memo: re
    } = d;
    if ((V === -2 || w && w.hasOnce) && (x = !1), O != null && (bt(), hn(O, null, v, d, !0), wt()), Z != null && (!d.ctx || d.ctx === p) && (p.renderCache[Z] = void 0), q & 256 && p.ctx.deactivate(d))
      return;
    const he = q & 1 && J, me = !Qt(d);
    let _e;
    if (me && (_e = M && M.onVnodeBeforeUnmount) && pt(_e, p, d), q & 6)
      He(d.component, v, C);
    else {
      if (q & 128) {
        d.suspense.unmount(v, C);
        return;
      }
      he && Vt(d, null, p, "beforeUnmount"), q & 64 ? d.type.remove(
        d,
        p,
        v,
        Oe,
        C
      ) : w && // #5154
      // when v-once is used inside a block, setBlockTracking(-1) marks the
      // parent block with hasOnce: true
      // so that it doesn't take the fast path during unmount - otherwise
      // components nested in v-once are never unmounted.
      !w.hasOnce && // #1153: fast path should not be taken for non-stable (v-for) fragments
      (_ !== ae || V > 0 && V & 64) ? Ue(
        w,
        p,
        v,
        !1,
        !0
      ) : (_ === ae && V & 384 || !x && q & 16) && Ue(m, p, v), C && se(d);
    }
    const ke = re != null && Z == null;
    (me && (_e = M && M.onVnodeUnmounted) || he || ke) && We(() => {
      _e && pt(_e, p, d), he && Vt(d, null, p, "unmounted"), ke && (d.el = null);
    }, v);
  }, se = (d) => {
    const { type: p, el: v, anchor: C, transition: x } = d, _ = p === ae;
    if (_ && !x) {
      Ne(v, C);
      return;
    }
    if (p === pi) {
      k(d), x && !x.persisted && x.afterLeave && x.afterLeave();
      return;
    }
    const M = _ ? _i(d) : d, O = () => {
      _ ? h(v) && Ne(v, C) : s(v), x && !x.persisted && x.afterLeave && x.afterLeave();
    };
    if (M && M.shapeFlag & 1 && x && !x.persisted) {
      const { leave: m, delayLeave: w } = x, q = M.el, V = () => m(q, O);
      w ? w(q, O, V) : V();
    } else
      O();
  }, Ne = (d, p) => {
    let v;
    for (; d !== p; )
      v = b(d), s(d), d = v;
    s(p);
  }, He = (d, p, v) => {
    const { bum: C, scope: x, job: _, subTree: M, um: O, m, a: w } = d;
    gs(m), gs(w), C && Rn(C), x.stop(), _ ? (_.flags |= 8, H(M, d, p, v)) : M && (M.transition = d.vnode.transition, H(M, d, p, v)), O && We(O, p);
    const q = () => {
      d.isUnmounted = !0;
    };
    q.flags = 16, We(q, p);
  }, Ue = (d, p, v, C = !1, x = !1, _ = 0) => {
    for (let M = _; M < d.length; M++)
      H(d[M], p, v, C, x);
  }, Re = (d) => {
    if (d.shapeFlag & 6)
      return Re(d.component.subTree);
    if (d.shapeFlag & 128)
      return d.suspense.next();
    const p = b(d.anchor || d.el), v = p && p[dr];
    return v ? b(v) : p;
  }, oe = (d, p, v) => {
    const C = d && p._vnode ? void 0 : d && d.component ? d.component.uid : ia();
    lr(() => {
      d == null ? p._vnode && H(p._vnode, null, null, !0) : I(
        p._vnode || null,
        d,
        p,
        null,
        null,
        null,
        v
      ), p._vnode = d;
    }, C);
  }, Oe = {
    p: I,
    um: H,
    m: y,
    r: se,
    mt: Ae,
    mc: ie,
    pc: U,
    pbc: fe,
    n: Re,
    o: e
  };
  return {
    render: oe,
    hydrate: void 0,
    createApp: Ar(oe)
  };
}
function fi({ type: e, props: t }, n) {
  return n === "svg" && e === "foreignObject" || n === "mathml" && e === "annotation-xml" && t && t.encoding && t.encoding.includes("html") ? void 0 : n;
}
function jt({ effect: e, job: t }, n) {
  n ? (e.flags |= 32, t.flags |= 4) : (e.flags &= -33, t.flags &= -5);
}
function zr(e, t) {
  return (!e || e && !e.pendingBranch) && t && !t.persisted;
}
function jo(e, t, n = !1) {
  const i = e.children, s = t.children;
  if (X(i) && X(s))
    for (let l = 0; l < i.length; l++) {
      const r = i[l];
      let o = s[l];
      o.shapeFlag & 1 && !o.dynamicChildren && ((o.patchFlag <= 0 || o.patchFlag === 32) && (o = s[l] = Ct(s[l]), o.el = r.el), !n && o.patchFlag !== -2 && jo(r, o)), o.type === ti && (o.patchFlag === -1 && (o = s[l] = Ct(o)), o.el = r.el), o.type === st && !o.el && (o.el = r.el);
    }
}
function Gr(e) {
  const t = e.slice(), n = [0];
  let i, s, l, r, o;
  const a = e.length;
  for (i = 0; i < a; i++) {
    const f = e[i];
    if (f !== 0) {
      if (s = n[n.length - 1], e[s] < f) {
        t[i] = s, n.push(i);
        continue;
      }
      for (l = 0, r = n.length - 1; l < r; )
        o = l + r >> 1, e[n[o]] < f ? l = o + 1 : r = o;
      f < e[n[l]] && (l > 0 && (t[i] = n[l - 1]), n[l] = i);
    }
  }
  for (l = n.length, r = n[l - 1]; l-- > 0; )
    n[l] = r, r = t[r];
  return n;
}
function Do(e) {
  const t = e.subTree.component;
  if (t)
    return t.asyncDep && !t.asyncResolved ? t : Do(t);
}
function gs(e) {
  if (e)
    for (let t = 0; t < e.length; t++)
      e[t].flags |= 8;
}
function gn(e) {
  if (e.placeholder)
    return e.placeholder;
  const t = e.component;
  if (t)
    return gn(t.subTree);
  const n = e.suspense;
  return n && n.activeBranch ? gn(n.activeBranch) : null;
}
const No = (e) => e.__isSuspense, Xr = /* @__PURE__ */ Symbol("_deferredEnter");
function Zr(e, t) {
  t && t.pendingBranch ? X(e) ? t.effects.push(...e) : t.effects.push(e) : or(e);
}
const ae = /* @__PURE__ */ Symbol.for("v-fgt"), ti = /* @__PURE__ */ Symbol.for("v-txt"), st = /* @__PURE__ */ Symbol.for("v-cmt"), pi = /* @__PURE__ */ Symbol.for("v-stc"), Tt = [];
let Ze = null;
function D(e = !1) {
  Tt.push(Ze = e ? null : []);
}
function Wi() {
  Tt.pop(), Ze = Tt[Tt.length - 1] || null;
}
let wn = 1;
function vs(e, t = !1) {
  wn += e, e < 0 && Ze && t && (Ze.hasOnce = !0);
}
function Lo(e) {
  return e.dynamicChildren = wn > 0 ? Ze || Ht : null, Wi(), wn > 0 && Ze && Ze.push(e), e;
}
function N(e, t, n, i, s, l) {
  return Lo(
    c(
      e,
      t,
      n,
      i,
      s,
      l,
      !0
    )
  );
}
function Un(e, t, n, i, s) {
  return Lo(
    Se(
      e,
      t,
      n,
      i,
      s,
      !0
    )
  );
}
function ni(e) {
  return e ? e.__v_isVNode === !0 : !1;
}
function rn(e, t) {
  return e.type === t.type && e.key === t.key;
}
const Ho = ({ key: e }) => e ?? null, Vn = ({
  ref: e,
  ref_key: t,
  ref_for: n
}) => (typeof e == "number" && (e = "" + e), e != null ? Ce(e) || /* @__PURE__ */ je(e) || ne(e) ? { i: Le, r: e, k: t, f: !!n } : e : null);
function c(e, t = null, n = null, i = 0, s = null, l = e === ae ? 0 : 1, r = !1, o = !1) {
  const a = {
    __v_isVNode: !0,
    __v_skip: !0,
    type: e,
    props: t,
    key: t && Ho(t),
    ref: t && Vn(t),
    scopeId: mo,
    slotScopeIds: null,
    children: n,
    component: null,
    suspense: null,
    ssContent: null,
    ssFallback: null,
    dirs: null,
    transition: null,
    el: null,
    anchor: null,
    target: null,
    targetStart: null,
    targetAnchor: null,
    staticCount: 0,
    shapeFlag: l,
    patchFlag: i,
    dynamicProps: s,
    dynamicChildren: null,
    appContext: null,
    ctx: Le
  };
  return o ? (Bn(a, n), l & 128 && e.normalize(a)) : n && (a.shapeFlag |= Ce(n) ? 8 : 16), wn > 0 && // avoid a block node from tracking itself
  !r && // has current parent block
  Ze && // presence of a patch flag indicates this node needs patching on updates.
  // component nodes also should always be patched, because even if the
  // component doesn't need to update, it needs to persist the instance on to
  // the next vnode so that it can be properly unmounted later.
  (a.patchFlag > 0 || l & 6) && // the EVENTS flag is only for hydration and if it is the only flag, the
  // vnode should not be considered dynamic due to handler caching.
  a.patchFlag !== 32 && Ze.push(a), a;
}
const Se = Qr;
function Qr(e, t = null, n = null, i = 0, s = null, l = !1) {
  if ((!e || e === Cr) && (e = st), ni(e)) {
    const o = nn(
      e,
      t,
      !0
      /* mergeRef: true */
    );
    return n && Bn(o, n), wn > 0 && !l && Ze && (o.shapeFlag & 6 ? Ze[Ze.indexOf(e)] = o : Ze.push(o)), o.patchFlag = -2, o;
  }
  if (ua(e) && (e = e.__vccOpts), t) {
    t = ea(t);
    let { class: o, style: a } = t;
    o && !Ce(o) && (t.class = Cn(o)), ve(a) && (/* @__PURE__ */ Ni(a) && !X(a) && (a = Me({}, a)), t.style = Oi(a));
  }
  const r = Ce(e) ? 1 : No(e) ? 128 : Qn(e) ? 64 : ve(e) ? 4 : ne(e) ? 2 : 0;
  return c(
    e,
    t,
    n,
    i,
    s,
    r,
    l,
    !0
  );
}
function ea(e) {
  return e ? /* @__PURE__ */ Ni(e) ? Me({}, e) : Mo(e) ? Me({}, e[Wo] || e) : e : null;
}
function nn(e, t, n = !1, i = !1) {
  const { props: s, ref: l, patchFlag: r, children: o, transition: a } = e, f = t ? ta(s || {}, t) : s, u = {
    __v_isVNode: !0,
    __v_skip: !0,
    type: e.type,
    props: f,
    key: f && Ho(f),
    ref: t && t.ref ? (
      // #2078 in the case of <component :is="vnode" ref="extra"/>
      // if the vnode itself already has a ref, cloneVNode will need to merge
      // the refs so the single vnode can be set on multiple refs
      n && l ? X(l) ? l.concat(Vn(t)) : [l, Vn(t)] : Vn(t)
    ) : l,
    scopeId: e.scopeId,
    slotScopeIds: e.slotScopeIds,
    children: o,
    target: e.target,
    targetStart: e.targetStart,
    targetAnchor: e.targetAnchor,
    staticCount: e.staticCount,
    shapeFlag: e.shapeFlag,
    // if the vnode is cloned with extra props, we can no longer assume its
    // existing patch flag to be reliable and need to add the FULL_PROPS flag.
    // note: preserve flag for fragments since they use the flag for children
    // fast paths only.
    patchFlag: t && e.type !== ae ? r === -1 ? 16 : r | 16 : r,
    dynamicProps: e.dynamicProps,
    dynamicChildren: e.dynamicChildren,
    appContext: e.appContext,
    dirs: e.dirs,
    transition: a,
    // These should technically only be non-null on mounted VNodes. However,
    // they *should* be copied for kept-alive vnodes. So we just always copy
    // them since them being non-null during a mount doesn't affect the logic as
    // they will simply be overwritten.
    component: e.component,
    suspense: e.suspense,
    ssContent: e.ssContent && nn(e.ssContent),
    ssFallback: e.ssFallback && nn(e.ssFallback),
    placeholder: e.placeholder,
    el: e.el,
    anchor: e.anchor,
    ctx: e.ctx,
    ce: e.ce,
    cacheIndex: e.cacheIndex
  };
  return a && i && pn(
    u,
    a.clone(u)
  ), u;
}
function pe(e = " ", t = 0) {
  return Se(ti, null, e, t);
}
function Fe(e = "", t = !1) {
  return t ? (D(), Un(st, null, e)) : Se(st, null, e);
}
function gt(e) {
  return e == null || typeof e == "boolean" ? Se(st) : X(e) ? Se(
    ae,
    null,
    // #3666, avoid reference pollution when reusing vnode
    e.slice()
  ) : ni(e) ? Ct(e) : Se(ti, null, String(e));
}
function Ct(e) {
  return e.el === null && e.patchFlag !== -1 || e.memo ? e : nn(e);
}
function Bn(e, t) {
  let n = 0;
  const { shapeFlag: i } = e;
  if (t == null)
    t = null;
  else if (X(t))
    n = 16;
  else if (typeof t == "object")
    if (i & 65) {
      const s = t.default;
      s && (s._c && (s._d = !1), Bn(e, s()), s._c && (s._d = !0));
      return;
    } else {
      n = 32;
      const s = t._;
      !s && !Mo(t) ? t._ctx = Le : s === 3 && Le && (Le.slots._ === 1 ? t._ = 1 : (t._ = 2, e.patchFlag |= 1024));
    }
  else if (ne(t)) {
    if (i & 65) {
      Bn(e, { default: t });
      return;
    }
    t = { default: t, _ctx: Le }, n = 32;
  } else
    t = String(t), i & 64 ? (n = 16, t = [pe(t)]) : n = 8;
  e.children = t, e.shapeFlag |= n;
}
function ta(...e) {
  const t = {};
  for (let n = 0; n < e.length; n++) {
    const i = e[n];
    for (const s in i)
      if (s === "class")
        t.class !== i.class && (t.class = Cn([t.class, i.class]));
      else if (s === "style")
        t.style = Oi([t.style, i.style]);
      else if (Jn(s)) {
        const l = t[s], r = i[s];
        r && l !== r && !(X(l) && l.includes(r)) ? t[s] = l ? [].concat(l, r) : r : r == null && l == null && // mergeProps({ 'onUpdate:modelValue': undefined }) should not retain
        // the model listener.
        !Yn(s) && (t[s] = r);
      } else s !== "" && (t[s] = i[s]);
  }
  return t;
}
function pt(e, t, n, i = null) {
  ft(e, t, 7, [
    n,
    i
  ]);
}
const na = /* @__PURE__ */ $o();
let Uo = 0;
function ia() {
  return Uo;
}
function sa(e, t, n) {
  const i = e.type, s = (t ? t.appContext : e.appContext) || na, l = {
    uid: Uo++,
    vnode: e,
    type: i,
    parent: t,
    appContext: s,
    root: null,
    // to be immediately set
    next: null,
    subTree: null,
    // will be set synchronously right after creation
    effect: null,
    update: null,
    // will be set synchronously right after creation
    job: null,
    scope: new Ks(
      !0
      /* detached */
    ),
    render: null,
    proxy: null,
    exposed: null,
    exposeProxy: null,
    withProxy: null,
    provides: t ? t.provides : Object.create(s.provides),
    ids: t ? t.ids : ["", 0, 0],
    accessCache: null,
    renderCache: [],
    // local resolved assets
    components: null,
    directives: null,
    // resolved props and emits options
    propsOptions: Ao(i, s),
    emitsOptions: ko(i, s),
    // emit
    emit: null,
    // to be set immediately
    emitted: null,
    // props default value
    propsDefaults: ye,
    // inheritAttrs
    inheritAttrs: i.inheritAttrs,
    // state
    ctx: ye,
    data: ye,
    props: ye,
    attrs: ye,
    slots: ye,
    refs: ye,
    setupState: ye,
    setupContext: null,
    // suspense related
    suspense: n,
    suspenseId: n ? n.pendingId : 0,
    asyncDep: null,
    asyncResolved: !1,
    // lifecycle hooks
    // not using enums here because it results in computed properties
    isMounted: !1,
    isUnmounted: !1,
    isDeactivated: !1,
    bc: null,
    c: null,
    bm: null,
    m: null,
    bu: null,
    u: null,
    um: null,
    bum: null,
    da: null,
    a: null,
    rtg: null,
    rtc: null,
    ec: null,
    sp: null
  };
  return l.ctx = { _: l }, l.root = t ? t.root : l, l.emit = Fr.bind(null, l), e.ce && e.ce(l), l;
}
let Je = null;
const oa = () => Je || Le;
let Kn, xn;
{
  const e = Gn(), t = (n, i) => {
    let s;
    return (s = e[n]) || (s = e[n] = []), s.push(i), (l) => {
      s.length > 1 ? s.forEach((r) => r(l)) : s[0](l);
    };
  };
  Kn = t(
    "__VUE_INSTANCE_SETTERS__",
    (n) => Je = n
  ), xn = t(
    "__VUE_SSR_SETTERS__",
    (n) => _n = n
  );
}
const kn = (e) => {
  const t = Je;
  return Kn(e), e.scope.on(), () => {
    e.scope.off(), Kn(t);
  };
}, ys = () => {
  Je && Je.scope.off(), Kn(null);
};
function Bo(e) {
  return e.vnode.shapeFlag & 4;
}
let _n = !1;
function la(e, t = !1, n = !1) {
  t && xn(t);
  const { props: i, children: s } = e.vnode, l = Bo(e);
  Hr(e, i, l, t), Wr(e, s, n || t);
  const r = l ? ra(e, t) : void 0;
  return t && xn(!1), r;
}
function ra(e, t) {
  const n = e.type;
  e.accessCache = /* @__PURE__ */ Object.create(null), e.proxy = new Proxy(e.ctx, kr);
  const { setup: i } = n;
  if (i) {
    bt();
    const s = e.setupContext = i.length > 1 ? ca(e) : null, l = kn(e), r = $n(
      i,
      e,
      0,
      [
        e.props,
        s
      ]
    ), o = Vs(r);
    if (wt(), l(), (o || e.sp) && !Qt(e) && wo(e), o) {
      if (r.then(ys, ys), t)
        return r.then((a) => {
          xn(!0);
          try {
            bs(e, a, t);
          } finally {
            xn(!1);
          }
        }).catch((a) => {
          Zn(a, e, 0, void 0, !0), e.ssrRender = (f, u) => u("<!---->");
        });
      e.asyncDep = r;
    } else
      bs(e, r);
  } else
    Ko(e);
}
function bs(e, t, n) {
  ne(t) ? e.type.__ssrInlineRender ? e.ssrRender = t : e.render = t : ve(t) && (e.setupState = ro(t)), Ko(e);
}
function Ko(e, t, n) {
  const i = e.type;
  e.render || (e.render = i.render || yt);
  {
    const s = kn(e);
    bt();
    try {
      Tr(e);
    } finally {
      wt(), s();
    }
  }
}
const Wo = /* @__PURE__ */ Symbol(), aa = {
  get(e, t) {
    return Ve(e, "get", ""), t === Wo ? e : e[t];
  }
};
function ca(e) {
  const t = (n) => {
    e.exposed = n || {};
  };
  return {
    attrs: new Proxy(e.attrs, aa),
    slots: e.slots,
    emit: e.emit,
    expose: t
  };
}
function ii(e) {
  return e.exposed ? e.exposeProxy || (e.exposeProxy = new Proxy(ro(zl(e.exposed)), {
    get(t, n) {
      if (n in t)
        return t[n];
      if (n in mn)
        return mn[n](e);
    },
    has(t, n) {
      return n in t || n in mn;
    }
  })) : e.proxy;
}
function ua(e) {
  return ne(e) && "__vccOpts" in e;
}
const ze = (e, t) => /* @__PURE__ */ er(e, t, _n), da = "3.5.47";
/**
* @vue/runtime-dom v3.5.47
* (c) 2018-present Yuxi (Evan) You and Vue contributors
* @license MIT
**/
let Ti;
const ws = typeof window < "u" && window.trustedTypes;
if (ws)
  try {
    Ti = /* @__PURE__ */ ws.createPolicy("vue", {
      createHTML: (e) => e
    });
  } catch {
  }
const qo = Ti ? (e) => Ti.createHTML(e) : (e) => e, fa = "http://www.w3.org/2000/svg", pa = "http://www.w3.org/1998/Math/MathML", _t = typeof document < "u" ? document : null, xs = _t && /* @__PURE__ */ _t.createElement("template"), ha = {
  insert: (e, t, n) => {
    t.insertBefore(e, n || null);
  },
  remove: (e) => {
    const t = e.parentNode;
    t && t.removeChild(e);
  },
  createElement: (e, t, n, i) => {
    const s = t === "svg" ? _t.createElementNS(fa, e) : t === "mathml" ? _t.createElementNS(pa, e) : n ? _t.createElement(e, { is: n }) : _t.createElement(e);
    return e === "select" && i && i.multiple != null && s.setAttribute("multiple", i.multiple), s;
  },
  createText: (e) => _t.createTextNode(e),
  createComment: (e) => _t.createComment(e),
  setText: (e, t) => {
    e.nodeValue = t;
  },
  setElementText: (e, t) => {
    e.textContent = t;
  },
  parentNode: (e) => e.parentNode,
  nextSibling: (e) => e.nextSibling,
  querySelector: (e) => _t.querySelector(e),
  setScopeId(e, t) {
    e.setAttribute(t, "");
  },
  // __UNSAFE__
  // Reason: innerHTML.
  // Static content here can only come from compiled templates.
  // As long as the user only uses trusted templates, this is safe.
  insertStaticContent(e, t, n, i, s, l) {
    const r = n ? n.previousSibling : t.lastChild;
    if (s && (s === l || s.nextSibling))
      for (; t.insertBefore(s.cloneNode(!0), n), !(s === l || !(s = s.nextSibling)); )
        ;
    else {
      xs.innerHTML = qo(
        i === "svg" ? `<svg>${e}</svg>` : i === "mathml" ? `<math>${e}</math>` : e
      );
      const o = xs.content;
      if (i === "svg" || i === "mathml") {
        const a = o.firstChild;
        for (; a.firstChild; )
          o.appendChild(a.firstChild);
        o.removeChild(a);
      }
      t.insertBefore(o, n);
    }
    return [
      // first
      r ? r.nextSibling : t.firstChild,
      // last
      n ? n.previousSibling : t.lastChild
    ];
  }
}, ma = /* @__PURE__ */ Symbol("_vtc");
function ga(e, t, n) {
  const i = e[ma];
  i && (t = (t ? [t, ...i] : [...i]).join(" ")), t == null ? e.removeAttribute("class") : n ? e.setAttribute("class", t) : e.className = t;
}
const _s = /* @__PURE__ */ Symbol("_vod"), va = /* @__PURE__ */ Symbol("_vsh"), ya = /* @__PURE__ */ Symbol(""), ba = /(?:^|;)\s*display\s*:/;
function wa(e, t, n) {
  const i = e.style, s = Ce(n);
  let l = !1;
  if (n && !s) {
    if (t)
      if (Ce(t))
        for (const r of t.split(";")) {
          const o = r.slice(0, r.indexOf(":")).trim();
          n[o] == null && cn(i, o, "");
        }
      else
        for (const r in t)
          n[r] == null && cn(i, r, "");
    for (const r in n) {
      r === "display" && (l = !0);
      const o = n[r];
      o != null ? _a(
        e,
        r,
        !Ce(t) && t ? t[r] : void 0,
        o
      ) || cn(i, r, o) : cn(i, r, "");
    }
  } else if (s) {
    if (t !== n) {
      const r = i[ya];
      r && (n += ";" + r), i.cssText = n, l = ba.test(n);
    }
  } else t && e.removeAttribute("style");
  _s in e && ((!s || t !== n) && (e[_s] = l ? i.display : ""), e[va] && (i.display = "none"));
}
const On = /\s*!important$/;
function cn(e, t, n) {
  if (X(n))
    n.forEach((i) => cn(e, t, i));
  else if (n == null && (n = ""), t.startsWith("--"))
    On.test(n) ? e.setProperty(t, n.replace(On, ""), "important") : e.setProperty(t, n);
  else {
    const i = xa(e, t);
    On.test(n) ? e.setProperty(
      Jt(i),
      n.replace(On, ""),
      "important"
    ) : e[i] = n;
  }
}
const Ss = ["Webkit", "Moz", "ms"], hi = {};
function xa(e, t) {
  const n = hi[t];
  if (n)
    return n;
  let i = at(t);
  if (i !== "filter" && i in e)
    return hi[t] = i;
  i = Ns(i);
  for (let s = 0; s < Ss.length; s++) {
    const l = Ss[s] + i;
    if (l in e)
      return hi[t] = l;
  }
  return t;
}
function _a(e, t, n, i) {
  return e.tagName === "TEXTAREA" && (t === "width" || t === "height") && Ce(i) && n === i;
}
const Cs = "http://www.w3.org/1999/xlink";
function $s(e, t, n, i, s, l = kl(t)) {
  i && t.startsWith("xlink:") ? n == null ? e.removeAttributeNS(Cs, t.slice(6, t.length)) : e.setAttributeNS(Cs, t, n) : n == null || l && !Hs(n) ? e.removeAttribute(t) : e.setAttribute(
    t,
    l ? "" : ut(n) ? String(n) : n
  );
}
function ks(e, t, n, i, s) {
  if (t === "innerHTML" || t === "textContent") {
    n != null && (e[t] = t === "innerHTML" ? qo(n) : n);
    return;
  }
  const l = e.tagName;
  if (t === "value" && l !== "PROGRESS" && // custom elements may use _value internally
  !l.includes("-")) {
    const o = l === "OPTION" ? e.getAttribute("value") || "" : e.value, a = n == null ? (
      // #11647: value should be set as empty string for null and undefined,
      // but <input type="checkbox"> should be set as 'on'.
      e.type === "checkbox" ? "on" : ""
    ) : String(n);
    (o !== a || !("_value" in e)) && (e.value = a), n == null && e.removeAttribute(t), e._value = n;
    return;
  }
  let r = !1;
  if (n === "" || n == null) {
    const o = typeof e[t];
    o === "boolean" ? n = Hs(n) : n == null && o === "string" ? (n = "", r = !0) : o === "number" && (n = 0, r = !0);
  }
  try {
    e[t] = n;
  } catch {
  }
  r && e.removeAttribute(s || t);
}
function Lt(e, t, n, i) {
  e.addEventListener(t, n, i);
}
function Sa(e, t, n, i) {
  e.removeEventListener(t, n, i);
}
const Ts = /* @__PURE__ */ Symbol("_vei");
function Ca(e, t, n, i, s = null) {
  const l = e[Ts] || (e[Ts] = {}), r = l[t];
  if (i && r)
    r.value = i;
  else {
    const [o, a] = Ta(t);
    if (i) {
      const f = l[t] = Ea(
        i,
        s
      );
      Lt(e, o, f, a);
    } else r && (Sa(e, o, r, a), l[t] = void 0);
  }
}
const $a = /(Once|Passive|Capture)$/, ka = /^on:?(?:Once|Passive|Capture)$/;
function Ta(e) {
  let t, n;
  for (; (n = e.match($a)) && !ka.test(e); )
    t || (t = {}), e = e.slice(0, e.length - n[1].length), t[n[1].toLowerCase()] = !0;
  return [e[2] === ":" ? e.slice(3) : Jt(e.slice(2)), t];
}
let mi = 0;
const Pa = /* @__PURE__ */ Promise.resolve(), Ia = () => mi || (Pa.then(() => mi = 0), mi = Date.now());
function Ea(e, t) {
  const n = (i) => {
    if (!i._vts)
      i._vts = Date.now();
    else if (i._vts <= n.attached)
      return;
    const s = n.value;
    if (X(s)) {
      const l = i.stopImmediatePropagation;
      i.stopImmediatePropagation = () => {
        l.call(i), i._stopped = !0;
      };
      const r = s.slice(), o = [i];
      for (let a = 0; a < r.length && !i._stopped; a++) {
        const f = r[a];
        f && ft(
          f,
          t,
          5,
          o
        );
      }
    } else
      ft(
        s,
        t,
        5,
        [i]
      );
  };
  return n.value = e, n.attached = Ia(), n;
}
const Ps = (e) => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && // lowercase letter
e.charCodeAt(2) > 96 && e.charCodeAt(2) < 123, Ma = (e, t, n, i, s, l) => {
  const r = s === "svg";
  t === "class" ? ga(e, i, r) : t === "style" ? wa(e, n, i) : Jn(t) ? Yn(t) || Ca(e, t, n, i, l) : (t[0] === "." ? (t = t.slice(1), !0) : t[0] === "^" ? (t = t.slice(1), !1) : Oa(e, t, i, r)) ? (ks(e, t, i), !e.tagName.includes("-") && (t === "value" || t === "checked" || t === "selected") && $s(e, t, i, r, l, t !== "value")) : /* #11081 force set props for possible async custom element */ e._isVueCE && // #12408 check if it's declared prop or it's async custom element
  (Aa(e, t) || // @ts-expect-error _def is private
  e._def.__asyncLoader && (/[A-Z]/.test(t) || !Ce(i))) ? ks(e, at(t), i, l, t) : (t === "true-value" ? e._trueValue = i : t === "false-value" && (e._falseValue = i), $s(e, t, i, r));
};
function Oa(e, t, n, i) {
  if (i)
    return !!(t === "innerHTML" || t === "textContent" || t in e && Ps(t) && ne(n));
  if (t === "spellcheck" || t === "draggable" || t === "translate" || t === "autocorrect" || t === "sandbox" && e.tagName === "IFRAME" || t === "form" || t === "list" && e.tagName === "INPUT" || t === "type" && e.tagName === "TEXTAREA")
    return !1;
  if (t === "width" || t === "height") {
    const s = e.tagName;
    if (s === "IMG" || s === "VIDEO" || s === "CANVAS" || s === "SOURCE")
      return !1;
  }
  return Ps(t) && Ce(n) ? !1 : t in e;
}
function Aa(e, t) {
  const n = (
    // @ts-expect-error _def is private
    e._def.props
  );
  if (!n)
    return !1;
  const i = at(t);
  return Array.isArray(n) ? n.some((s) => at(s) === i) : Object.keys(n).some((s) => at(s) === i);
}
const Wn = (e) => {
  const t = e.props["onUpdate:modelValue"] || !1;
  return X(t) ? (n) => Rn(t, n) : t;
};
function Ra(e) {
  e.target.composing = !0;
}
function Is(e) {
  const t = e.target;
  t.composing && (t.composing = !1, t.dispatchEvent(new Event("input")));
}
const Ut = /* @__PURE__ */ Symbol("_assign"), An = /* @__PURE__ */ Symbol("_initialValue");
function gi(e, t, n) {
  return t && (e = e.trim()), n && (e = Sn(e)), e;
}
const Dt = {
  created(e, { modifiers: { lazy: t, trim: n, number: i } }, s) {
    e.parentNode && (e.type === "text" ? e[An] = e.defaultValue.replace(/[\r\n]/g, "") : e.type === "textarea" && (e[An] = e.defaultValue.replace(/\r\n?/g, `
`))), e[Ut] = Wn(s);
    const l = i || s.props && s.props.type === "number";
    Lt(e, t ? "change" : "input", (r) => {
      r.target.composing || e[Ut](gi(e.value, n, l));
    }), (n || l) && Lt(e, "change", () => {
      e.value = gi(e.value, n, l);
    }), t || (Lt(e, "compositionstart", Ra), Lt(e, "compositionend", Is), Lt(e, "change", Is));
  },
  // set value on mounted so it's after min/max for type="range"
  mounted(e, { value: t, modifiers: { trim: n, number: i } }) {
    const s = t ?? "", l = e[An];
    delete e[An], l !== void 0 && (e.type === "text" || e.type === "textarea") && e.value !== l ? e[Ut](gi(e.value, n, i)) : e.value = s;
  },
  beforeUpdate(e, { value: t, oldValue: n, modifiers: { lazy: i, trim: s, number: l } }, r) {
    if (e[Ut] = Wn(r), e.composing) return;
    const o = (l || e.type === "number") && !/^0\d/.test(e.value) ? Sn(e.value) : e.value, a = t ?? "";
    if (o === a)
      return;
    const f = e.getRootNode();
    (f instanceof Document || f instanceof ShadowRoot) && f.activeElement === e && e.type !== "range" && (i && t === n || s && e.value.trim() === a) || (e.value = a);
  }
}, Xt = {
  // <select multiple> value need to be deep traversed
  deep: !0,
  created(e, { value: t, modifiers: { number: n } }, i) {
    e._modelValue = t, Lt(e, "change", () => {
      const s = Array.prototype.filter.call(e.options, (a) => a.selected).map(
        (a) => n ? Sn(qn(a)) : qn(a)
      ), l = e.multiple, r = l ? qt(e._modelValue) ? new Set(s) : s : s[0], o = e._pendingValue = [
        l,
        l ? X(r) ? s.slice() : s : r
      ];
      try {
        e[Ut](r);
      } finally {
        co(() => {
          e._pendingValue === o && (e._pendingValue = void 0);
        });
      }
    }), e[Ut] = Wn(i);
  },
  // set value in mounted & updated because <select> relies on its children
  // <option>s.
  mounted(e, { value: t, modifiers: { number: n } }) {
    Es(e, t, n);
  },
  beforeUpdate(e, { value: t }, n) {
    e._modelValue = t, e[Ut] = Wn(n);
  },
  updated(e, { value: t, modifiers: { number: n } }) {
    const i = e._pendingValue;
    e._pendingValue = void 0, (!i || i[0] !== e.multiple || !Fa(t, i[1], i[0])) && Es(e, t, n);
  }
};
function Fa(e, t, n) {
  if (!n || X(e)) return Ot(e, t);
  if (qt(e)) {
    if (e.size !== t.length) return !1;
    for (const i of t)
      if (!e.has(i)) return !1;
    return !0;
  }
  return !1;
}
function Es(e, t, n = !1) {
  const i = e.multiple, s = X(t);
  if (!(i && !s && !qt(t))) {
    for (let l = 0, r = e.options.length; l < r; l++) {
      const o = e.options[l], a = qn(o);
      if (i)
        if (s) {
          const f = typeof a;
          f === "string" || f === "number" ? o.selected = t.some((u) => String(u) === String(a)) : o.selected = Il(t, a) > -1;
        } else
          o.selected = t.has(a) || n && typeof a == "string" && t.has(Sn(a));
      else if (Ot(qn(o), t)) {
        e.selectedIndex !== l && (e.selectedIndex = l);
        return;
      }
    }
    !i && e.selectedIndex !== -1 && (e.selectedIndex = -1);
  }
}
function qn(e) {
  return "_value" in e ? e._value : e.value;
}
const Va = ["ctrl", "shift", "alt", "meta"], ja = {
  stop: (e) => e.stopPropagation(),
  prevent: (e) => e.preventDefault(),
  self: (e) => e.target !== e.currentTarget,
  ctrl: (e) => !e.ctrlKey,
  shift: (e) => !e.shiftKey,
  alt: (e) => !e.altKey,
  meta: (e) => !e.metaKey,
  left: (e) => "button" in e && e.button !== 0,
  middle: (e) => "button" in e && e.button !== 1,
  right: (e) => "button" in e && e.button !== 2,
  exact: (e, t) => Va.some((n) => e[`${n}Key`] && !t.includes(n))
}, Zt = (e, t) => {
  if (!e) return e;
  const n = e._withMods || (e._withMods = {}), i = t.join(".");
  return n[i] || (n[i] = ((s, ...l) => {
    for (let r = 0; r < t.length; r++) {
      const o = ja[t[r]];
      if (o && o(s, t)) return;
    }
    return e(s, ...l);
  }));
}, Da = /* @__PURE__ */ Me({ patchProp: Ma }, ha);
let Ms;
function Na() {
  return Ms || (Ms = Jr(Da));
}
const La = ((...e) => {
  const t = Na().createApp(...e), { mount: n } = t;
  return t.mount = (i) => {
    const s = Ua(i);
    if (!s) return;
    const l = t._component;
    !ne(l) && !l.render && !l.template && (l.template = s.innerHTML), s.nodeType === 1 && (s.textContent = "");
    const r = n(s, !1, Ha(s));
    return s instanceof Element && (s.removeAttribute("v-cloak"), s.setAttribute("data-v-app", "")), r;
  }, t;
});
function Ha(e) {
  if (e instanceof SVGElement)
    return "svg";
  if (typeof MathMLElement == "function" && e instanceof MathMLElement)
    return "mathml";
}
function Ua(e) {
  return Ce(e) ? document.querySelector(e) : e;
}
var Rs;
const Os = (Rs = document.querySelector('meta[name="csrf-token"]')) == null ? void 0 : Rs.content;
async function le(e, t = {}) {
  var o;
  const n = new Headers(t.headers), i = (o = t.method) == null ? void 0 : o.toUpperCase();
  if (i && i !== "GET") {
    if (!Os)
      throw new Error("The page is missing its CSRF token.");
    n.set("X-CSRF-Token", Os);
  }
  t.body && !(t.body instanceof FormData) && !n.has("Content-Type") && n.set("Content-Type", "application/json");
  const s = await fetch(e, { ...t, headers: n }), r = (s.headers.get("content-type") ?? "").includes("application/json") ? await s.json() : await s.text();
  if (!s.ok) {
    const a = typeof r == "object" && r !== null && "error" in r ? String(r.error) : typeof r == "string" && r ? r : `Request failed (${s.status}).`;
    throw new Error(a);
  }
  return r;
}
function Jo() {
  return le("/api/clips");
}
function Pi() {
  return le("/api/state");
}
function Ba(e) {
  return le("/api/clips/load", {
    method: "POST",
    body: JSON.stringify({ clip_id: e })
  });
}
const Ka = /* @__PURE__ */ Ge({
  __name: "PitchView",
  props: {
    snapshot: {},
    pendingImagePoint: {}
  },
  emits: ["world-point-selected", "point-moved", "point-removed"],
  setup(e, { emit: t }) {
    const n = e, i = t, s = /* @__PURE__ */ te(null), l = /* @__PURE__ */ te(null);
    let r = null, o = !1;
    it(() => [n.snapshot, n.pendingImagePoint], a, { deep: !0 }), Rt(() => {
      r = new Image(), r.src = "/api/pitch.png", r.addEventListener("load", a), a();
    });
    function a() {
      var Y, ie, de;
      const T = (Y = s.value) == null ? void 0 : Y.getContext("2d");
      if (!T) return;
      const { width: k, height: L } = T.canvas;
      T.clearRect(0, 0, k, L), r != null && r.complete && r.naturalWidth && T.drawImage(r, 0, 0, k, L);
      const A = (ie = n.snapshot) == null ? void 0 : ie.pitch;
      A && (A.vertices.forEach(([fe, we], $e) => {
        f(T, u({ x: fe, y: we }), A.labels[$e] ?? $e + 1, "#ffe34a");
      }), (de = n.snapshot) == null || de.homography.world_points.forEach((fe, we) => {
        f(T, u(fe.coords), we + 1, "#52e28a");
      }));
    }
    function f(T, k, L, A) {
      T.beginPath(), T.fillStyle = A, T.strokeStyle = "#102030", T.lineWidth = 1, T.arc(k.x, k.y, 6, 0, Math.PI * 2), T.fill(), T.stroke(), T.fillStyle = "#102030", T.font = "12px Segoe UI", T.fillText(String(L), k.x + 7, k.y - 6);
    }
    function u(T) {
      const k = n.snapshot.pitch;
      return {
        x: T.x * k.scale_x + k.padding,
        y: T.y * k.scale_y + k.padding
      };
    }
    function h(T) {
      const k = s.value, L = k.getBoundingClientRect();
      return {
        x: (T.clientX - L.left) * k.width / L.width,
        y: (T.clientY - L.top) * k.height / L.height
      };
    }
    function b(T) {
      var ie;
      const k = (ie = n.snapshot) == null ? void 0 : ie.pitch;
      if (!k) return null;
      const L = k.padding, A = L + k.length * k.scale_x, Y = L + k.width * k.scale_y;
      return T.x < L || T.x > A || T.y < L || T.y > Y ? null : {
        x: (T.x - k.padding) / k.scale_x,
        y: (T.y - k.padding) / k.scale_y
      };
    }
    function P(T) {
      var A;
      const k = ((A = n.snapshot) == null ? void 0 : A.homography.world_points) ?? [];
      let L = null;
      for (const [Y, ie] of k.entries()) {
        const de = u(ie.coords), fe = (de.x - T.x) ** 2 + (de.y - T.y) ** 2;
        fe < 12 ** 2 && (!L || fe < L.distance) && (L = { index: Y, distance: fe });
      }
      return (L == null ? void 0 : L.index) ?? null;
    }
    function $(T) {
      var fe;
      const k = (fe = n.snapshot) == null ? void 0 : fe.pitch;
      if (!k) return null;
      const L = 12 ** 2;
      let A = null, Y = L;
      for (const [we, $e] of k.vertices) {
        const xe = u({ x: we, y: $e }), Ae = (T.x - xe.x) ** 2 + (T.y - xe.y) ** 2;
        Ae <= Y && (Y = Ae, A = { x: we, y: $e });
      }
      if (A) return A;
      let ie = null, de = Number.POSITIVE_INFINITY;
      for (const [we, $e] of k.edges) {
        const xe = u({ x: k.vertices[we - 1][0], y: k.vertices[we - 1][1] }), Ae = u({ x: k.vertices[$e - 1][0], y: k.vertices[$e - 1][1] }), De = Ae.x - xe.x, R = Ae.y - xe.y, E = De * De + R * R, U = E === 0 ? 0 : Math.max(0, Math.min(1, ((T.x - xe.x) * De + (T.y - xe.y) * R) / E)), Q = { x: xe.x + U * De, y: xe.y + U * R }, K = (T.x - Q.x) ** 2 + (T.y - Q.y) ** 2;
        K < de && (de = K, ie = Q);
      }
      return ie && de <= L ? b(ie) : b(T);
    }
    function I(T) {
      if (o) {
        o = !1;
        return;
      }
      if (!n.pendingImagePoint) return;
      const k = $(h(T));
      k && i("world-point-selected", k);
    }
    function B(T) {
      var L;
      if (T.button !== 0) return;
      const k = P(h(T));
      k !== null && (l.value = k, (L = s.value) == null || L.setPointerCapture(T.pointerId), T.preventDefault());
    }
    function z(T) {
      if (l.value === null) return;
      const k = l.value;
      l.value = null, o = !0;
      const L = b(h(T));
      L && i("point-moved", k, L);
    }
    function W(T) {
      const k = P(h(T));
      k !== null && (T.preventDefault(), i("point-removed", k));
    }
    return (T, k) => (D(), N("canvas", {
      ref_key: "canvas",
      ref: s,
      width: "440",
      height: "292",
      "aria-label": "Soccer pitch calibration canvas",
      onClick: I,
      onPointerdown: B,
      onPointerup: z,
      onPointercancel: k[0] || (k[0] = (L) => l.value = null),
      onContextmenu: W
    }, null, 544));
  }
}), Wa = { class: "panel" }, qa = { class: "section-title" }, Ja = { class: "button-row" }, Ya = ["disabled"], za = ["disabled"], Ga = ["disabled"], Xa = { class: "file-button secondary" }, Za = { class: "mapping-status" }, Qa = ["checked"], ec = { class: "calibration-list" }, tc = /* @__PURE__ */ Ge({
  __name: "CalibrationPanel",
  props: {
    snapshot: {},
    pendingImagePoint: {},
    fitAll: { type: Boolean }
  },
  emits: ["update:fitAll", "world-point-selected", "point-moved", "point-removed", "compute", "save", "export", "import"],
  setup(e, { emit: t }) {
    const n = e, i = t, s = ze(() => {
      var o, a;
      return (o = n.snapshot) != null && o.homography.valid ? "Homography computed" : `${((a = n.snapshot) == null ? void 0 : a.homography.image_points.length) ?? 0} paired calibration point(s); at least 4 required`;
    });
    function l(r) {
      var f;
      const o = r.currentTarget, a = (f = o.files) == null ? void 0 : f[0];
      a && i("import", a), o.value = "";
    }
    return (r, o) => {
      var a, f, u;
      return D(), N("section", Wa, [
        c("div", qa, [
          o[8] || (o[8] = c("h2", null, "Pitch map", -1)),
          c("div", Ja, [
            c("button", {
              class: "secondary",
              disabled: !e.snapshot,
              onClick: o[0] || (o[0] = (h) => r.$emit("compute", e.fitAll))
            }, "Recompute", 8, Ya),
            c("button", {
              disabled: !((a = e.snapshot) != null && a.clip_id),
              onClick: o[1] || (o[1] = (h) => r.$emit("save"))
            }, "Save calibration", 8, za),
            c("button", {
              class: "secondary",
              disabled: !((f = e.snapshot) != null && f.clip_id),
              onClick: o[2] || (o[2] = (h) => r.$emit("export"))
            }, "Export JSON", 8, Ga),
            c("label", Xa, [
              o[7] || (o[7] = pe("Import JSON", -1)),
              c("input", {
                type: "file",
                accept: "application/json",
                onChange: l
              }, null, 32)
            ])
          ])
        ]),
        Se(Ka, {
          snapshot: e.snapshot,
          "pending-image-point": e.pendingImagePoint,
          onWorldPointSelected: o[3] || (o[3] = (h) => r.$emit("world-point-selected", h)),
          onPointMoved: o[4] || (o[4] = (h, b) => r.$emit("point-moved", h, b)),
          onPointRemoved: o[5] || (o[5] = (h) => r.$emit("point-removed", h))
        }, null, 8, ["snapshot", "pending-image-point"]),
        c("div", Za, [
          c("span", null, j(s.value), 1),
          c("label", null, [
            c("input", {
              type: "checkbox",
              checked: e.fitAll,
              onChange: o[6] || (o[6] = (h) => r.$emit("update:fitAll", h.currentTarget.checked))
            }, null, 40, Qa),
            o[9] || (o[9] = pe(" Fit all calibration points", -1))
          ])
        ]),
        c("div", ec, [
          (D(!0), N(ae, null, Ee(((u = e.snapshot) == null ? void 0 : u.homography.image_points) ?? [], (h, b) => {
            var P, $, I, B;
            return D(), N("span", {
              key: b,
              class: "calibration-entry"
            }, j(b + 1) + ": (" + j(Math.round(h.coords.x)) + ", " + j(Math.round(h.coords.y)) + ") ↔ (" + j(($ = (P = e.snapshot) == null ? void 0 : P.homography.world_points[b]) == null ? void 0 : $.coords.x.toFixed(1)) + ", " + j((B = (I = e.snapshot) == null ? void 0 : I.homography.world_points[b]) == null ? void 0 : B.coords.y.toFixed(1)) + ") ", 1);
          }), 128))
        ])
      ]);
    };
  }
}), nc = { class: "clip-picker" }, ic = ["value", "disabled"], sc = ["value"], oc = ["disabled"], lc = {
  key: 0,
  class: "clip-picker-error",
  role: "alert"
}, rc = /* @__PURE__ */ Ge({
  __name: "ClipSelector",
  props: {
    clips: {},
    modelValue: {},
    loading: { type: Boolean },
    error: {}
  },
  emits: ["update:modelValue", "load"],
  setup(e, { emit: t }) {
    const n = t;
    function i(s) {
      const l = s.currentTarget.value;
      n("update:modelValue", l ? Number(l) : null);
    }
    return (s, l) => (D(), N("div", nc, [
      l[2] || (l[2] = c("label", { for: "clip-select" }, "Registered clip", -1)),
      c("select", {
        id: "clip-select",
        value: e.modelValue ?? "",
        disabled: e.loading,
        onChange: i
      }, [
        l[1] || (l[1] = c("option", { value: "" }, "Select a clip", -1)),
        (D(!0), N(ae, null, Ee(e.clips, (r) => (D(), N("option", {
          key: r.id,
          value: r.id
        }, j(r.id) + " · " + j(r.date) + " · " + j(r.match) + " · " + j(r.camera) + " · #" + j(r.sequence), 9, sc))), 128))
      ], 40, ic),
      c("button", {
        type: "button",
        disabled: e.loading,
        onClick: l[0] || (l[0] = (r) => s.$emit("load"))
      }, j(e.loading ? "Loading..." : "Load clip"), 9, oc),
      e.error ? (D(), N("span", lc, j(e.error), 1)) : Fe("", !0)
    ]));
  }
});
async function ac(e) {
  const t = e.headers.get("content-type") ?? "";
  let n = "";
  if (t.includes("application/json")) {
    const i = await e.json().catch(() => null);
    typeof i == "object" && i !== null && "error" in i && (n = String(i.error));
  } else
    n = await e.text().catch(() => "");
  return new Error(n || `Request failed (${e.status} ${e.statusText}).`);
}
async function As(e, t) {
  const n = await fetch(e, { signal: t });
  if (!n.ok)
    throw await ac(n);
  return n;
}
class cc {
  async getFrame(t, n) {
    if (!Number.isInteger(t) || t < 0)
      throw new RangeError("Frame must be a non-negative integer.");
    const i = `/api/frame/${t}.jpg`, s = `/api/frame-state/${t}`, [l, r] = await Promise.all([
      As(i, n),
      As(s, n)
    ]), [o, a] = await Promise.all([
      l.blob(),
      r.json()
    ]), f = await createImageBitmap(o);
    if (n != null && n.aborted)
      throw f.close(), new DOMException("The operation was aborted.", "AbortError");
    return {
      frame: t,
      image: f,
      width: f.width,
      height: f.height,
      state: a
    };
  }
}
const uc = new cc(), dc = ["aria-label"], fc = {
  key: 0,
  class: "frame-viewer-error",
  role: "alert"
}, pc = { class: "frame-viewer-controls" }, hc = /* @__PURE__ */ Ge({
  __name: "FrameViewer",
  props: {
    snapshot: {},
    frame: {},
    houghLines: { default: () => [] },
    calibrationMode: { type: Boolean, default: !1 },
    provider: { default: () => uc }
  },
  emits: ["frame-loaded", "frame-load-error", "image-point-selected", "calibration-point-moved", "calibration-point-delete"],
  setup(e, { emit: t }) {
    const n = e, i = t, s = /* @__PURE__ */ te(null), l = /* @__PURE__ */ te(null), r = /* @__PURE__ */ te(null), o = /* @__PURE__ */ te("");
    let a = null, f = null, u = 1, h = 0, b = 0, P = 1, $ = null, I = null, B = null, z = null;
    it(
      () => [n.frame, n.provider],
      () => void W(),
      { immediate: !0 }
    ), it(
      () => [n.snapshot, n.houghLines, n.calibrationMode],
      k,
      { deep: !0 }
    ), Rt(() => {
      s.value && (f = new ResizeObserver(k), f.observe(s.value)), k();
    }), Ui(() => {
      a == null || a.abort(), f == null || f.disconnect(), T(r.value);
    });
    async function W() {
      a == null || a.abort();
      const R = new AbortController();
      a = R, o.value = "";
      try {
        const E = await n.provider.getFrame(n.frame, R.signal);
        if (R.signal.aborted) {
          T(E);
          return;
        }
        T(r.value), r.value = E, i("frame-loaded", E), k();
      } catch (E) {
        if (R.signal.aborted) return;
        o.value = E instanceof Error ? E.message : String(E), i("frame-load-error", o.value);
      }
    }
    function T(R) {
      const E = R == null ? void 0 : R.image;
      E && "close" in E && typeof E.close == "function" && E.close();
    }
    function k() {
      var Oe;
      const R = l.value, E = (Oe = s.value) == null ? void 0 : Oe.getBoundingClientRect(), U = r.value;
      if (!R || !E) return;
      const Q = window.devicePixelRatio || 1, K = Math.max(1, Math.round(E.width * Q)), y = Math.max(1, Math.round(E.height * Q));
      (R.width !== K || R.height !== y) && (R.width = K, R.height = y);
      const H = R.getContext("2d");
      if (!H || (H.setTransform(Q, 0, 0, Q, 0, 0), H.clearRect(0, 0, E.width, E.height), H.fillStyle = "#111", H.fillRect(0, 0, E.width, E.height), !U)) return;
      P = Math.min(E.width / U.width, E.height / U.height);
      const se = P * u, Ne = (E.width - U.width * se) / 2 + h, He = (E.height - U.height * se) / 2 + b;
      H.save(), H.translate(Ne, He), H.scale(se, se), H.drawImage(U.image, 0, 0, U.width, U.height);
      const Ue = U.state, Re = /* @__PURE__ */ new Map();
      for (const ee of Ue.tracks)
        ee.boxes && Re.set(A(ee.boxes), ee.id);
      H.lineWidth = 2 / se, H.font = `${12 / se}px sans-serif`;
      for (const ee of Ue.boxes) {
        H.strokeStyle = "#00e676", H.strokeRect(ee.x1, ee.y1, ee.x2 - ee.x1, ee.y2 - ee.y1);
        const d = Re.get(A(ee));
        d !== void 0 && (H.fillStyle = "#00e676", H.fillText(String(d), ee.x1, Math.max(12 / se, ee.y1 - 3 / se)));
      }
      if (n.snapshot.options.image.showProjectedField) {
        H.strokeStyle = "rgba(255, 235, 59, 0.9)", H.lineWidth = 2 / se;
        for (const [[ee, d], [p, v]] of n.snapshot.projected_field_lines)
          L(H, ee, d, p, v);
      }
      if (n.snapshot.options.image.showHough) {
        H.strokeStyle = "rgba(255, 82, 82, 0.9)", H.lineWidth = 1.5 / se;
        for (const [ee, d, p, v] of n.houghLines)
          L(H, ee, d, p, v);
      }
      n.snapshot.homography.image_points.forEach((ee, d) => {
        const p = (B == null ? void 0 : B.index) === d ? B.point : ee.coords, v = 6 / se;
        H.beginPath(), H.arc(p.x, p.y, v, 0, Math.PI * 2), H.fillStyle = "#00b0ff", H.fill(), H.strokeStyle = "#fff", H.lineWidth = 1.5 / se, H.stroke(), H.fillStyle = "#fff", H.font = `${12 / se}px sans-serif`, H.fillText(String(ee.index ?? d + 1), p.x + v + 2 / se, p.y);
      }), H.restore();
    }
    function L(R, E, U, Q, K) {
      R.beginPath(), R.moveTo(E, U), R.lineTo(Q, K), R.stroke();
    }
    function A(R) {
      return `${R.x1},${R.y1},${R.x2},${R.y2}`;
    }
    function Y(R) {
      const E = l.value.getBoundingClientRect(), U = r.value, Q = P * u;
      return {
        x: (R.clientX - E.left - (E.width - U.width * Q) / 2 - h) / Q,
        y: (R.clientY - E.top - (E.height - U.height * Q) / 2 - b) / Q
      };
    }
    function ie(R) {
      const E = 10 / Math.max(P * u, 1e-4);
      let U = null, Q = E;
      return n.snapshot.homography.image_points.forEach((K, y) => {
        const H = Math.hypot(K.coords.x - R.x, K.coords.y - R.y);
        H <= Q && (U = y, Q = H);
      }), U;
    }
    function de(R) {
      var Q;
      if (!r.value) return;
      (Q = l.value) == null || Q.setPointerCapture(R.pointerId), $ = { x: R.clientX, y: R.clientY };
      const E = Y(R), U = R.button === 0 ? ie(E) : null;
      U !== null ? (B = { index: U, point: E, moved: !1 }, z = null, I = null) : R.button !== 0 || R.shiftKey || !n.calibrationMode ? (I = { x: h, y: b }, z = null) : (z = E, I = null);
    }
    function fe(R) {
      if (!(!$ || !r.value))
        if (B) {
          const E = Y(R);
          B = { ...B, point: E, moved: !0 }, k();
        } else I ? (h = I.x + R.clientX - $.x, b = I.y + R.clientY - $.y, k()) : z && Math.hypot(R.clientX - $.x, R.clientY - $.y) > 4 && (z = null);
    }
    function we() {
      B != null && B.moved ? i("calibration-point-moved", { index: B.index, point: B.point }) : z && n.calibrationMode && z.x >= 0 && z.y >= 0 && z.x <= r.value.width && z.y <= r.value.height && i("image-point-selected", z), $ = null, I = null, B = null, z = null, k();
    }
    function $e(R) {
      if (!r.value) return;
      const E = Y(R), U = ie(E);
      U !== null && (R.preventDefault(), i("calibration-point-delete", U));
    }
    function xe(R) {
      if (!r.value) return;
      const E = Y(R), U = R.deltaY < 0 ? 1.1 : 1 / 1.1;
      u = Math.min(12, Math.max(0.2, u * U));
      const Q = l.value.getBoundingClientRect(), K = P * u;
      h = R.clientX - Q.left - (Q.width - r.value.width * K) / 2 - E.x * K, b = R.clientY - Q.top - (Q.height - r.value.height * K) / 2 - E.y * K, k();
    }
    function Ae(R) {
      const E = r.value ? { x: r.value.width / 2, y: r.value.height / 2 } : { x: 0, y: 0 };
      if (u = Math.min(12, Math.max(0.2, u * R)), r.value && s.value) {
        const U = s.value.getBoundingClientRect(), Q = P * u;
        h = U.width / 2 - (U.width - r.value.width * Q) / 2 - E.x * Q, b = U.height / 2 - (U.height - r.value.height * Q) / 2 - E.y * Q;
      }
      k();
    }
    function De() {
      u = 1, h = 0, b = 0, k();
    }
    return (R, E) => (D(), N("div", {
      ref_key: "container",
      ref: s,
      class: "frame-viewer"
    }, [
      c("canvas", {
        ref_key: "canvas",
        ref: l,
        class: "frame-viewer-canvas",
        "aria-label": `Video frame ${e.frame}`,
        onPointerdown: de,
        onPointermove: fe,
        onPointerup: we,
        onPointercancel: we,
        onContextmenu: $e,
        onWheel: Zt(xe, ["prevent"])
      }, null, 40, dc),
      o.value ? (D(), N("div", fc, j(o.value), 1)) : Fe("", !0),
      c("div", pc, [
        c("button", {
          type: "button",
          "aria-label": "Zoom out",
          onClick: E[0] || (E[0] = (U) => Ae(0.8))
        }, "−"),
        c("button", {
          type: "button",
          "aria-label": "Fit frame",
          onClick: De
        }, "Fit"),
        c("button", {
          type: "button",
          "aria-label": "Zoom in",
          onClick: E[1] || (E[1] = (U) => Ae(1.25))
        }, "+")
      ])
    ], 512));
  }
}), qi = (e, t) => {
  const n = e.__vccOpts || e;
  for (const [i, s] of t)
    n[i] = s;
  return n;
}, mc = /* @__PURE__ */ qi(hc, [["__scopeId", "data-v-b370b6ea"]]), gc = { class: "job-line" }, vc = ["max", "value"], yc = ["disabled"], bc = { class: "button-row" }, wc = /* @__PURE__ */ Ge({
  __name: "JobPanel",
  props: {
    statusText: {},
    total: {},
    completed: {},
    active: { type: Boolean },
    cancelling: { type: Boolean },
    logs: {}
  },
  emits: ["cancel", "refresh-logs", "clear-logs", "logs-toggle"],
  setup(e) {
    return (t, n) => (D(), N(ae, null, [
      c("div", gc, [
        c("span", null, j(e.statusText), 1),
        c("progress", {
          max: Math.max(1, e.total),
          value: e.completed
        }, null, 8, vc),
        c("button", {
          class: "danger",
          disabled: !e.active,
          onClick: n[0] || (n[0] = (i) => t.$emit("cancel"))
        }, j(e.cancelling ? "Cancelling..." : "Cancel job"), 9, yc)
      ]),
      c("details", {
        class: "job-logs",
        onToggle: n[3] || (n[3] = (i) => t.$emit("logs-toggle", i.currentTarget.open))
      }, [
        n[4] || (n[4] = c("summary", null, "Application logs", -1)),
        c("div", bc, [
          c("button", {
            class: "secondary",
            onClick: n[1] || (n[1] = (i) => t.$emit("refresh-logs"))
          }, "Refresh logs"),
          c("button", {
            class: "secondary",
            onClick: n[2] || (n[2] = (i) => t.$emit("clear-logs"))
          }, "Clear view")
        ]),
        c("pre", null, j(e.logs.join(`
`)), 1)
      ], 32)
    ], 64));
  }
}), xc = {
  class: "maintenance-panel",
  "aria-labelledby": "maintenance-heading"
}, _c = { class: "panel-header" }, Sc = ["disabled"], Cc = {
  key: 0,
  class: "message error",
  role: "alert"
}, $c = {
  key: 1,
  class: "message",
  role: "status"
}, kc = {
  key: 2,
  class: "message",
  role: "status"
}, Tc = { class: "maintenance-section" }, Pc = ["disabled"], Ic = { class: "maintenance-section" }, Ec = { class: "table-wrap" }, Mc = ["disabled", "onClick"], Oc = { key: 0 }, Ac = { class: "maintenance-section" }, Rc = { class: "form-actions" }, Fc = ["disabled"], Vc = ["disabled"], jc = { class: "maintenance-section" }, Dc = { class: "table-wrap" }, Nc = ["disabled", "onClick"], Lc = { key: 0 }, Hc = { class: "maintenance-section" }, Uc = { class: "form-actions" }, Bc = ["disabled"], Kc = ["disabled"], Wc = { class: "maintenance-section" }, qc = { class: "table-wrap" }, Jc = ["disabled", "onClick"], Yc = { key: 0 }, zc = { class: "maintenance-section" }, Gc = ["value"], Xc = ["value"], Zc = ["value"], Qc = ["disabled"], eu = { class: "maintenance-section" }, tu = { class: "form-grid clip-filters" }, nu = ["value"], iu = ["value"], su = { class: "table-wrap" }, ou = { class: "action-group" }, lu = ["disabled", "onClick"], ru = ["disabled", "onClick"], au = { key: 0 }, cu = {
  key: 0,
  class: "hint"
}, uu = { class: "maintenance-section" }, du = ["disabled"], fu = { class: "maintenance-section" }, pu = { class: "section-header" }, hu = ["disabled"], mu = { class: "table-wrap" }, gu = { key: 0 }, vu = /* @__PURE__ */ Ge({
  __name: "MaintenancePanel",
  emits: ["clipsChanged"],
  setup(e, { emit: t }) {
    const n = t, i = /* @__PURE__ */ te(null), s = /* @__PURE__ */ te(!1), l = /* @__PURE__ */ te(!1), r = /* @__PURE__ */ te(""), o = /* @__PURE__ */ te(""), a = /* @__PURE__ */ te(""), f = /* @__PURE__ */ te(""), u = /* @__PURE__ */ te(""), h = /* @__PURE__ */ te(0), b = /* @__PURE__ */ te(null), P = /* @__PURE__ */ te(null), $ = /* @__PURE__ */ Wt({
      id: 0,
      date: "",
      home: "",
      away: "",
      division: ""
    }), I = /* @__PURE__ */ Wt({ id: 0, name: "" }), B = /* @__PURE__ */ Wt({ videoIds: [], matchId: 0, cameraId: 0 }), z = ze(() => {
      var y;
      return (((y = i.value) == null ? void 0 : y.clips) ?? []).filter((H) => (f.value === "" || H.match_id === f.value) && (u.value === "" || H.camera_id === u.value)).slice().sort((H, se) => H.sequence - se.sequence || H.id - se.id);
    }), W = ze(() => f.value !== "" && u.value !== "");
    function T(K) {
      return K instanceof Error ? K.message : "The request failed.";
    }
    function k() {
      r.value = "", o.value = "";
    }
    async function L() {
      s.value = !0, r.value = "";
      try {
        i.value = await le("/api/maintenance");
      } catch (K) {
        r.value = T(K);
      } finally {
        s.value = !1;
      }
    }
    async function A(K) {
      l.value = !0, k();
      try {
        await K();
      } catch (y) {
        r.value = T(y);
      } finally {
        l.value = !1;
      }
    }
    async function Y() {
      await A(async () => {
        await le("/api/maintenance/videos", {
          method: "POST",
          body: JSON.stringify({ file: a.value })
        }), a.value = "", await L(), o.value = "Video registered.";
      });
    }
    async function ie(K) {
      window.confirm(`Remove registered video ${K.id}?`) && await A(async () => {
        await le(`/api/maintenance/videos/${K.id}`, { method: "DELETE" }), await L(), o.value = "Video removed.";
      });
    }
    function de() {
      $.id = 0, $.date = "", $.home = "", $.away = "", $.division = "";
    }
    function fe(K) {
      $.id = K.id, $.date = K.date ? K.date.replace(" ", "T").slice(0, 16) : "", $.home = K.home, $.away = K.away, $.division = K.division;
    }
    async function we() {
      await A(async () => {
        await le("/api/maintenance/matches", {
          method: "POST",
          body: JSON.stringify({ ...$ })
        }), de(), await L(), o.value = "Match saved.";
      });
    }
    function $e() {
      I.id = 0, I.name = "";
    }
    function xe(K) {
      I.id = K.id, I.name = K.name;
    }
    async function Ae() {
      await A(async () => {
        await le("/api/maintenance/cameras", {
          method: "POST",
          body: JSON.stringify({ ...I })
        }), $e(), await L(), o.value = "Camera saved.";
      });
    }
    async function De() {
      await A(async () => {
        const K = await le("/api/maintenance/clips", {
          method: "POST",
          body: JSON.stringify({
            video_ids: B.videoIds,
            match_id: B.matchId,
            camera_id: B.cameraId
          })
        });
        B.videoIds = [], await L(), n("clipsChanged"), o.value = `Added ${K.clips.length} clip(s); skipped ${K.skipped} already registered.`;
      });
    }
    async function R(K, y) {
      const H = z.value.map((Ne) => Ne.id), se = K + y;
      !W.value || se < 0 || se >= H.length || ([H[K], H[se]] = [H[se], H[K]], await A(async () => {
        await le("/api/maintenance/clips/order", {
          method: "PUT",
          body: JSON.stringify({
            match_id: f.value,
            camera_id: u.value,
            clip_ids: H
          })
        }), await L(), n("clipsChanged"), o.value = "Clip order saved.";
      }));
    }
    function E(K, y) {
      var Ne;
      const se = ((Ne = K.currentTarget.files) == null ? void 0 : Ne[0]) ?? null;
      y === "details" ? b.value = se : P.value = se;
    }
    async function U() {
      b.value && await A(async () => {
        const K = new FormData();
        K.append("matchDetails", b.value), P.value && K.append("results", P.value), K.append("division_index", String(h.value));
        const y = await le("/api/maintenance/import-squadi", {
          method: "POST",
          body: K
        });
        b.value = null, P.value = null, await L(), o.value = `Imported ${y.matches_created} match(es), ${y.persons_created} person(s).`;
      });
    }
    async function Q() {
      await A(async () => {
        const K = await le("/api/maintenance/generic-people", {
          method: "POST",
          body: "{}"
        });
        await L(), o.value = `Created or verified ${K.count} generic people.`;
      });
    }
    return Rt(L), (K, y) => {
      var H, se, Ne, He, Ue, Re, oe, Oe, ee, d, p, v, C, x, _, M, O;
      return D(), N("section", xc, [
        c("header", _c, [
          y[14] || (y[14] = c("div", null, [
            c("h2", { id: "maintenance-heading" }, "Maintenance"),
            c("p", null, "Register source videos, organize matches and cameras, and manage clips and people.")
          ], -1)),
          c("button", {
            type: "button",
            class: "secondary",
            disabled: s.value || l.value,
            onClick: L
          }, j(s.value ? "Loading..." : "Refresh"), 9, Sc)
        ]),
        r.value ? (D(), N("p", Cc, j(r.value), 1)) : o.value ? (D(), N("p", $c, j(o.value), 1)) : Fe("", !0),
        s.value && !i.value ? (D(), N("div", kc, "Loading maintenance data...")) : (D(), N(ae, { key: 3 }, [
          c("section", Tc, [
            y[16] || (y[16] = c("h3", null, "Register video", -1)),
            c("form", {
              class: "form-grid",
              onSubmit: Zt(Y, ["prevent"])
            }, [
              c("label", null, [
                y[15] || (y[15] = pe(" Server-side video file path ", -1)),
                Xe(c("input", {
                  "onUpdate:modelValue": y[0] || (y[0] = (m) => a.value = m),
                  type: "text",
                  required: ""
                }, null, 512), [
                  [
                    Dt,
                    a.value,
                    void 0,
                    { trim: !0 }
                  ]
                ])
              ]),
              c("button", {
                type: "submit",
                disabled: l.value
              }, "Add video", 8, Pc)
            ], 32)
          ]),
          c("section", Ic, [
            y[19] || (y[19] = c("h3", null, "Registered videos", -1)),
            c("div", Ec, [
              c("table", null, [
                y[18] || (y[18] = c("thead", null, [
                  c("tr", null, [
                    c("th", null, "ID"),
                    c("th", null, "Path"),
                    c("th", null, "Action")
                  ])
                ], -1)),
                c("tbody", null, [
                  (D(!0), N(ae, null, Ee(((H = i.value) == null ? void 0 : H.videos) ?? [], (m) => (D(), N("tr", {
                    key: m.id
                  }, [
                    c("td", null, j(m.id), 1),
                    c("td", null, j(m.file), 1),
                    c("td", null, [
                      c("button", {
                        type: "button",
                        class: "danger",
                        disabled: l.value,
                        onClick: (w) => ie(m)
                      }, "Remove", 8, Mc)
                    ])
                  ]))), 128)),
                  (se = i.value) != null && se.videos.length ? Fe("", !0) : (D(), N("tr", Oc, [...y[17] || (y[17] = [
                    c("td", {
                      colspan: "3",
                      class: "empty"
                    }, "No videos registered.", -1)
                  ])]))
                ])
              ])
            ])
          ]),
          c("section", Ac, [
            c("h3", null, j($.id ? "Edit match" : "Register match"), 1),
            c("form", {
              class: "form-grid",
              onSubmit: Zt(we, ["prevent"])
            }, [
              c("label", null, [
                y[20] || (y[20] = pe(" Date and time ", -1)),
                Xe(c("input", {
                  "onUpdate:modelValue": y[1] || (y[1] = (m) => $.date = m),
                  type: "datetime-local"
                }, null, 512), [
                  [Dt, $.date]
                ])
              ]),
              c("label", null, [
                y[21] || (y[21] = pe(" Home team ", -1)),
                Xe(c("input", {
                  "onUpdate:modelValue": y[2] || (y[2] = (m) => $.home = m),
                  type: "text",
                  required: ""
                }, null, 512), [
                  [
                    Dt,
                    $.home,
                    void 0,
                    { trim: !0 }
                  ]
                ])
              ]),
              c("label", null, [
                y[22] || (y[22] = pe(" Away team ", -1)),
                Xe(c("input", {
                  "onUpdate:modelValue": y[3] || (y[3] = (m) => $.away = m),
                  type: "text",
                  required: ""
                }, null, 512), [
                  [
                    Dt,
                    $.away,
                    void 0,
                    { trim: !0 }
                  ]
                ])
              ]),
              c("label", null, [
                y[23] || (y[23] = pe(" Division ", -1)),
                Xe(c("input", {
                  "onUpdate:modelValue": y[4] || (y[4] = (m) => $.division = m),
                  type: "text",
                  required: ""
                }, null, 512), [
                  [
                    Dt,
                    $.division,
                    void 0,
                    { trim: !0 }
                  ]
                ])
              ]),
              c("div", Rc, [
                c("button", {
                  type: "submit",
                  disabled: l.value
                }, j($.id ? "Save match" : "Add match"), 9, Fc),
                $.id ? (D(), N("button", {
                  key: 0,
                  type: "button",
                  class: "secondary",
                  disabled: l.value,
                  onClick: de
                }, "Cancel edit", 8, Vc)) : Fe("", !0)
              ])
            ], 32)
          ]),
          c("section", jc, [
            y[26] || (y[26] = c("h3", null, "Registered matches", -1)),
            c("div", Dc, [
              c("table", null, [
                y[25] || (y[25] = c("thead", null, [
                  c("tr", null, [
                    c("th", null, "ID"),
                    c("th", null, "Date"),
                    c("th", null, "Match"),
                    c("th", null, "Division"),
                    c("th", null, "Action")
                  ])
                ], -1)),
                c("tbody", null, [
                  (D(!0), N(ae, null, Ee(((Ne = i.value) == null ? void 0 : Ne.matches) ?? [], (m) => (D(), N("tr", {
                    key: m.id
                  }, [
                    c("td", null, j(m.id), 1),
                    c("td", null, j(m.date), 1),
                    c("td", null, j(m.home) + " v " + j(m.away), 1),
                    c("td", null, j(m.division), 1),
                    c("td", null, [
                      c("button", {
                        type: "button",
                        class: "secondary",
                        disabled: l.value,
                        onClick: (w) => fe(m)
                      }, "Edit", 8, Nc)
                    ])
                  ]))), 128)),
                  (He = i.value) != null && He.matches.length ? Fe("", !0) : (D(), N("tr", Lc, [...y[24] || (y[24] = [
                    c("td", {
                      colspan: "5",
                      class: "empty"
                    }, "No matches registered.", -1)
                  ])]))
                ])
              ])
            ])
          ]),
          c("section", Hc, [
            c("h3", null, j(I.id ? "Edit camera" : "Register camera"), 1),
            c("form", {
              class: "form-grid",
              onSubmit: Zt(Ae, ["prevent"])
            }, [
              c("label", null, [
                y[27] || (y[27] = pe(" Camera name ", -1)),
                Xe(c("input", {
                  "onUpdate:modelValue": y[5] || (y[5] = (m) => I.name = m),
                  type: "text",
                  required: ""
                }, null, 512), [
                  [
                    Dt,
                    I.name,
                    void 0,
                    { trim: !0 }
                  ]
                ])
              ]),
              c("div", Uc, [
                c("button", {
                  type: "submit",
                  disabled: l.value
                }, j(I.id ? "Save camera" : "Add camera"), 9, Bc),
                I.id ? (D(), N("button", {
                  key: 0,
                  type: "button",
                  class: "secondary",
                  disabled: l.value,
                  onClick: $e
                }, "Cancel edit", 8, Kc)) : Fe("", !0)
              ])
            ], 32)
          ]),
          c("section", Wc, [
            y[30] || (y[30] = c("h3", null, "Registered cameras", -1)),
            c("div", qc, [
              c("table", null, [
                y[29] || (y[29] = c("thead", null, [
                  c("tr", null, [
                    c("th", null, "ID"),
                    c("th", null, "Name"),
                    c("th", null, "Action")
                  ])
                ], -1)),
                c("tbody", null, [
                  (D(!0), N(ae, null, Ee(((Ue = i.value) == null ? void 0 : Ue.cameras) ?? [], (m) => (D(), N("tr", {
                    key: m.id
                  }, [
                    c("td", null, j(m.id), 1),
                    c("td", null, j(m.name), 1),
                    c("td", null, [
                      c("button", {
                        type: "button",
                        class: "secondary",
                        disabled: l.value,
                        onClick: (w) => xe(m)
                      }, "Edit", 8, Jc)
                    ])
                  ]))), 128)),
                  (Re = i.value) != null && Re.cameras.length ? Fe("", !0) : (D(), N("tr", Yc, [...y[28] || (y[28] = [
                    c("td", {
                      colspan: "3",
                      class: "empty"
                    }, "No cameras registered.", -1)
                  ])]))
                ])
              ])
            ])
          ]),
          c("section", zc, [
            y[36] || (y[36] = c("h3", null, "Add clips", -1)),
            c("form", {
              class: "form-grid",
              onSubmit: Zt(De, ["prevent"])
            }, [
              c("label", null, [
                y[31] || (y[31] = pe(" Videos (select one or more) ", -1)),
                Xe(c("select", {
                  "onUpdate:modelValue": y[6] || (y[6] = (m) => B.videoIds = m),
                  multiple: "",
                  size: "5",
                  required: ""
                }, [
                  (D(!0), N(ae, null, Ee(((oe = i.value) == null ? void 0 : oe.videos) ?? [], (m) => (D(), N("option", {
                    key: m.id,
                    value: m.id
                  }, j(m.id) + ": " + j(m.file), 9, Gc))), 128))
                ], 512), [
                  [Xt, B.videoIds]
                ])
              ]),
              c("label", null, [
                y[33] || (y[33] = pe(" Match ", -1)),
                Xe(c("select", {
                  "onUpdate:modelValue": y[7] || (y[7] = (m) => B.matchId = m),
                  required: ""
                }, [
                  y[32] || (y[32] = c("option", {
                    value: 0,
                    disabled: ""
                  }, "Select a match", -1)),
                  (D(!0), N(ae, null, Ee(((Oe = i.value) == null ? void 0 : Oe.matches) ?? [], (m) => (D(), N("option", {
                    key: m.id,
                    value: m.id
                  }, j(m.id) + ": " + j(m.date) + " " + j(m.home) + " v " + j(m.away), 9, Xc))), 128))
                ], 512), [
                  [Xt, B.matchId]
                ])
              ]),
              c("label", null, [
                y[35] || (y[35] = pe(" Camera ", -1)),
                Xe(c("select", {
                  "onUpdate:modelValue": y[8] || (y[8] = (m) => B.cameraId = m),
                  required: ""
                }, [
                  y[34] || (y[34] = c("option", {
                    value: 0,
                    disabled: ""
                  }, "Select a camera", -1)),
                  (D(!0), N(ae, null, Ee(((ee = i.value) == null ? void 0 : ee.cameras) ?? [], (m) => (D(), N("option", {
                    key: m.id,
                    value: m.id
                  }, j(m.id) + ": " + j(m.name), 9, Zc))), 128))
                ], 512), [
                  [Xt, B.cameraId]
                ])
              ]),
              c("button", {
                type: "submit",
                disabled: l.value || !((d = i.value) != null && d.videos.length) || !((p = i.value) != null && p.matches.length) || !((v = i.value) != null && v.cameras.length)
              }, " Add selected videos as clips ", 8, Qc)
            ], 32)
          ]),
          c("section", eu, [
            y[43] || (y[43] = c("h3", null, "Clips (filter and reorder)", -1)),
            c("div", tu, [
              c("label", null, [
                y[38] || (y[38] = pe(" Match ", -1)),
                Xe(c("select", {
                  "onUpdate:modelValue": y[9] || (y[9] = (m) => f.value = m)
                }, [
                  y[37] || (y[37] = c("option", { value: "" }, "All matches", -1)),
                  (D(!0), N(ae, null, Ee(((C = i.value) == null ? void 0 : C.matches) ?? [], (m) => (D(), N("option", {
                    key: m.id,
                    value: m.id
                  }, j(m.id) + ": " + j(m.home) + " v " + j(m.away), 9, nu))), 128))
                ], 512), [
                  [Xt, f.value]
                ])
              ]),
              c("label", null, [
                y[40] || (y[40] = pe(" Camera ", -1)),
                Xe(c("select", {
                  "onUpdate:modelValue": y[10] || (y[10] = (m) => u.value = m)
                }, [
                  y[39] || (y[39] = c("option", { value: "" }, "All cameras", -1)),
                  (D(!0), N(ae, null, Ee(((x = i.value) == null ? void 0 : x.cameras) ?? [], (m) => (D(), N("option", {
                    key: m.id,
                    value: m.id
                  }, j(m.id) + ": " + j(m.name), 9, iu))), 128))
                ], 512), [
                  [Xt, u.value]
                ])
              ])
            ]),
            c("div", su, [
              c("table", null, [
                y[42] || (y[42] = c("thead", null, [
                  c("tr", null, [
                    c("th", null, "Sequence"),
                    c("th", null, "Video · Match · Camera"),
                    c("th", null, "Action")
                  ])
                ], -1)),
                c("tbody", null, [
                  (D(!0), N(ae, null, Ee(z.value, (m, w) => (D(), N("tr", {
                    key: m.id
                  }, [
                    c("td", null, j(m.sequence), 1),
                    c("td", null, j(m.video) + " · " + j(m.match) + " · " + j(m.camera), 1),
                    c("td", null, [
                      c("div", ou, [
                        c("button", {
                          type: "button",
                          class: "secondary",
                          disabled: !W.value || l.value || w === 0,
                          onClick: (q) => R(w, -1)
                        }, "Up", 8, lu),
                        c("button", {
                          type: "button",
                          class: "secondary",
                          disabled: !W.value || l.value || w === z.value.length - 1,
                          onClick: (q) => R(w, 1)
                        }, "Down", 8, ru)
                      ])
                    ])
                  ]))), 128)),
                  z.value.length ? Fe("", !0) : (D(), N("tr", au, [...y[41] || (y[41] = [
                    c("td", {
                      colspan: "3",
                      class: "empty"
                    }, "No clips match these filters.", -1)
                  ])]))
                ])
              ])
            ]),
            !W.value && ((_ = i.value) != null && _.clips.length) ? (D(), N("p", cu, "Select one match and one camera to reorder clips.")) : Fe("", !0)
          ]),
          c("section", uu, [
            y[47] || (y[47] = c("h3", null, "Import Squadi match details", -1)),
            c("form", {
              class: "form-grid",
              onSubmit: Zt(U, ["prevent"])
            }, [
              c("label", null, [
                y[44] || (y[44] = pe(" matchDetails.json ", -1)),
                c("input", {
                  type: "file",
                  accept: "application/json,.json",
                  required: "",
                  onChange: y[11] || (y[11] = (m) => E(m, "details"))
                }, null, 32)
              ]),
              c("label", null, [
                y[45] || (y[45] = pe(" results.json (optional) ", -1)),
                c("input", {
                  type: "file",
                  accept: "application/json,.json",
                  onChange: y[12] || (y[12] = (m) => E(m, "results"))
                }, null, 32)
              ]),
              c("label", null, [
                y[46] || (y[46] = pe(" Division index ", -1)),
                Xe(c("input", {
                  "onUpdate:modelValue": y[13] || (y[13] = (m) => h.value = m),
                  type: "number",
                  min: "0",
                  step: "1",
                  required: ""
                }, null, 512), [
                  [
                    Dt,
                    h.value,
                    void 0,
                    { number: !0 }
                  ]
                ])
              ]),
              c("button", {
                type: "submit",
                disabled: l.value || !b.value
              }, "Import division", 8, du)
            ], 32)
          ]),
          c("section", fu, [
            c("div", pu, [
              y[48] || (y[48] = c("h3", null, "People", -1)),
              c("button", {
                type: "button",
                disabled: l.value,
                onClick: Q
              }, "Create or verify generic people", 8, hu)
            ]),
            c("div", mu, [
              c("table", null, [
                y[50] || (y[50] = c("thead", null, [
                  c("tr", null, [
                    c("th", null, "ID"),
                    c("th", null, "First name"),
                    c("th", null, "Last name")
                  ])
                ], -1)),
                c("tbody", null, [
                  (D(!0), N(ae, null, Ee(((M = i.value) == null ? void 0 : M.persons) ?? [], (m) => (D(), N("tr", {
                    key: m.id
                  }, [
                    c("td", null, j(m.id), 1),
                    c("td", null, j(m.first_name), 1),
                    c("td", null, j(m.last_name), 1)
                  ]))), 128)),
                  (O = i.value) != null && O.persons.length ? Fe("", !0) : (D(), N("tr", gu, [...y[49] || (y[49] = [
                    c("td", {
                      colspan: "3",
                      class: "empty"
                    }, "No people registered.", -1)
                  ])]))
                ])
              ])
            ])
          ])
        ], 64))
      ]);
    };
  }
}), yu = /* @__PURE__ */ qi(vu, [["__scopeId", "data-v-517eb131"]]), bu = {
  class: "panel",
  open: ""
}, wu = { class: "table-wrap" }, xu = ["value", "aria-label", "onChange"], _u = ["value"], Su = /* @__PURE__ */ Ge({
  __name: "ParticipantList",
  props: {
    participants: {}
  },
  emits: ["update-role", "add-generic"],
  setup(e, { emit: t }) {
    const n = t, i = ["home_player", "home_goalkeeper", "away_player", "away_goalkeeper", "referee", "unknown"];
    function s(o, a) {
      n("update-role", o, a.currentTarget.value);
    }
    function l(o) {
      const a = `${o.first_name} ${o.last_name}`.trim();
      return o.shirt_number === null ? a : `${a} (#${o.shirt_number})`;
    }
    function r(o) {
      return o.replaceAll("_", " ").replace(/\b\w/g, (a) => a.toUpperCase());
    }
    return (o, a) => (D(), N("details", bu, [
      a[2] || (a[2] = c("summary", null, [
        c("h2", null, "Participants")
      ], -1)),
      c("div", wu, [
        c("table", null, [
          a[1] || (a[1] = c("thead", null, [
            c("tr", null, [
              c("th", null, "Person"),
              c("th", null, "Role"),
              c("th", null, "Update role")
            ])
          ], -1)),
          c("tbody", null, [
            (D(!0), N(ae, null, Ee(e.participants, (f) => (D(), N("tr", {
              key: f.person_id
            }, [
              c("td", null, j(l(f)), 1),
              c("td", null, j(r(f.role)), 1),
              c("td", null, [
                c("select", {
                  value: f.role,
                  "aria-label": `Role for ${l(f)}`,
                  onChange: (u) => s(f.person_id, u)
                }, [
                  (D(), N(ae, null, Ee(i, (u) => c("option", {
                    key: u,
                    value: u
                  }, j(r(u)), 9, _u)), 64))
                ], 40, xu)
              ])
            ]))), 128))
          ])
        ])
      ]),
      c("button", {
        class: "secondary",
        onClick: a[0] || (a[0] = (f) => o.$emit("add-generic"))
      }, "Add generic participants")
    ]));
  }
}), Cu = { class: "toolbar panel" }, $u = { class: "frame-controls" }, ku = ["disabled"], Tu = ["max", "value", "disabled"], Pu = ["max", "value", "disabled"], Iu = ["disabled"], Eu = { class: "range-controls" }, Mu = ["max", "value", "disabled"], Ou = ["max", "value", "disabled"], Au = ["disabled"], Ru = ["disabled"], Fu = ["disabled"], Vu = ["disabled"], ju = ["disabled"], Du = ["disabled"], Nu = ["disabled"], Lu = ["disabled"], Hu = ["disabled"], Uu = { class: "inline-option" }, Bu = ["checked"], Ku = { class: "inline-option" }, Wu = ["checked"], qu = /* @__PURE__ */ Ge({
  __name: "PlaybackControls",
  props: {
    frame: {},
    maxFrame: {},
    rangeStart: {},
    rangeEnd: {},
    hasVideo: { type: Boolean },
    playing: { type: Boolean },
    includeHeatmap: { type: Boolean },
    fullClipRange: { type: Boolean }
  },
  emits: ["seek", "update:rangeStart", "update:rangeEnd", "update:includeHeatmap", "update:fullClipRange", "detect-range", "detect-frame", "track-range", "collect-crops", "heatmap", "delete-tracks", "play", "stop", "export"],
  setup(e, { emit: t }) {
    const n = t;
    function i(r) {
      n("seek", Number(r.currentTarget.value));
    }
    function s(r, o) {
      const a = Number(o.currentTarget.value);
      n(r === "start" ? "update:rangeStart" : "update:rangeEnd", a);
    }
    function l(r) {
      return r.currentTarget.checked;
    }
    return (r, o) => (D(), N("div", Cu, [
      c("div", $u, [
        c("button", {
          class: "secondary",
          disabled: !e.hasVideo,
          onClick: o[0] || (o[0] = (a) => r.$emit("seek", e.frame - 1))
        }, "Previous frame", 8, ku),
        o[16] || (o[16] = c("label", { for: "frame-input" }, "Frame", -1)),
        c("input", {
          id: "frame-input",
          type: "number",
          min: "0",
          max: e.maxFrame,
          value: e.frame,
          disabled: !e.hasVideo,
          onChange: i
        }, null, 40, Tu),
        c("input", {
          type: "range",
          min: "0",
          max: e.maxFrame,
          value: e.frame,
          disabled: !e.hasVideo,
          "aria-label": "Current frame",
          onInput: i
        }, null, 40, Pu),
        c("button", {
          class: "secondary",
          disabled: !e.hasVideo,
          onClick: o[1] || (o[1] = (a) => r.$emit("seek", e.frame + 1))
        }, "Next frame", 8, Iu)
      ]),
      c("div", Eu, [
        o[19] || (o[19] = c("label", { for: "range-start" }, "From", -1)),
        c("input", {
          id: "range-start",
          type: "number",
          min: "0",
          max: e.maxFrame,
          value: e.rangeStart,
          disabled: !e.hasVideo,
          onChange: o[2] || (o[2] = (a) => s("start", a))
        }, null, 40, Mu),
        o[20] || (o[20] = c("label", { for: "range-end" }, "To", -1)),
        c("input", {
          id: "range-end",
          type: "number",
          min: "0",
          max: e.maxFrame,
          value: e.rangeEnd,
          disabled: !e.hasVideo,
          onChange: o[3] || (o[3] = (a) => s("end", a))
        }, null, 40, Ou),
        c("button", {
          disabled: !e.hasVideo,
          onClick: o[4] || (o[4] = (a) => r.$emit("detect-range"))
        }, "Detect range", 8, Au),
        c("button", {
          class: "secondary",
          disabled: !e.hasVideo,
          onClick: o[5] || (o[5] = (a) => r.$emit("detect-frame"))
        }, "Detect this frame", 8, Ru),
        c("button", {
          disabled: !e.hasVideo,
          onClick: o[6] || (o[6] = (a) => r.$emit("track-range"))
        }, "Track range", 8, Fu),
        c("button", {
          class: "secondary",
          disabled: !e.hasVideo,
          onClick: o[7] || (o[7] = (a) => r.$emit("collect-crops"))
        }, "Collect crops", 8, Vu),
        c("button", {
          class: "secondary",
          onClick: o[8] || (o[8] = (a) => r.$emit("heatmap"))
        }, "Build heatmaps"),
        c("button", {
          class: "danger",
          disabled: !e.hasVideo,
          onClick: o[9] || (o[9] = (a) => r.$emit("delete-tracks"))
        }, "Delete tracks", 8, ju),
        c("button", {
          class: "secondary",
          disabled: !e.hasVideo || e.playing,
          onClick: o[10] || (o[10] = (a) => r.$emit("play"))
        }, j(e.playing ? "Playing..." : "Play homography"), 9, Du),
        c("button", {
          class: "danger",
          disabled: !e.playing,
          onClick: o[11] || (o[11] = (a) => r.$emit("stop"))
        }, "Stop playback", 8, Nu),
        c("button", {
          class: "secondary",
          disabled: !e.hasVideo,
          onClick: o[12] || (o[12] = (a) => r.$emit("export", "mp4"))
        }, "Export MP4", 8, Lu),
        c("button", {
          class: "secondary",
          disabled: !e.hasVideo,
          onClick: o[13] || (o[13] = (a) => r.$emit("export", "gif"))
        }, "Export GIF", 8, Hu),
        c("label", Uu, [
          c("input", {
            type: "checkbox",
            checked: e.includeHeatmap,
            onChange: o[14] || (o[14] = (a) => r.$emit("update:includeHeatmap", l(a)))
          }, null, 40, Bu),
          o[17] || (o[17] = pe(" Include heatmap", -1))
        ]),
        c("label", Ku, [
          c("input", {
            type: "checkbox",
            checked: e.fullClipRange,
            onChange: o[15] || (o[15] = (a) => r.$emit("update:fullClipRange", l(a)))
          }, null, 40, Wu),
          o[18] || (o[18] = pe(" Full clip range", -1))
        ])
      ])
    ]));
  }
}), Ju = { class: "panel" }, Yu = /* @__PURE__ */ Ge({
  __name: "PlotPanel",
  props: {
    frames: {},
    rangeStart: {},
    rangeEnd: {},
    selectedTrackId: {}
  },
  setup(e) {
    const t = e, n = /* @__PURE__ */ te(null);
    it(() => [t.frames, t.rangeStart, t.rangeEnd, t.selectedTrackId], i, { deep: !0 }), Rt(i);
    function i() {
      var f;
      const l = (f = n.value) == null ? void 0 : f.getContext("2d");
      if (!l) return;
      const { width: r, height: o } = l.canvas;
      if (l.clearRect(0, 0, r, o), t.selectedTrackId === null) {
        l.fillStyle = "#555", l.fillText("Select a track with homography data to view plots", 12, 24);
        return;
      }
      if (t.rangeStart > t.rangeEnd) {
        l.fillStyle = "#821f1f", l.fillText("Start frame must not exceed finish frame", 12, 24);
        return;
      }
      const a = t.frames.filter((u) => u.frame >= t.rangeStart && u.frame <= t.rangeEnd);
      s(l, a, {
        x: (u) => {
          var h, b;
          return ((h = u.filtered_position) == null ? void 0 : h.x) ?? ((b = u.raw_position) == null ? void 0 : b.x) ?? null;
        },
        y: (u) => {
          var h, b;
          return ((h = u.filtered_position) == null ? void 0 : h.y) ?? ((b = u.raw_position) == null ? void 0 : b.y) ?? null;
        },
        title: "Position (m)",
        top: 0,
        height: o / 2
      }), s(l, a, {
        x: (u) => {
          var h;
          return ((h = u.filtered_velocity) == null ? void 0 : h.x) ?? null;
        },
        y: (u) => {
          var h;
          return ((h = u.filtered_velocity) == null ? void 0 : h.y) ?? null;
        },
        title: "Velocity (m/s)",
        top: o / 2,
        height: o / 2
      });
    }
    function s(l, r, o) {
      var k, L;
      const f = l.canvas.width - 12, u = o.top + 24, h = o.top + o.height - 20;
      if (l.fillStyle = "#17212b", l.font = "bold 12px Segoe UI", l.fillText(o.title, 8, o.top + 15), f <= 54 || h <= u) return;
      const b = r.flatMap((A) => [o.x(A), o.y(A)]).filter((A) => A !== null && Number.isFinite(A));
      if (!b.length) {
        l.fillStyle = "#555", l.font = "11px Segoe UI", l.fillText("No homography data in this frame range", 54, (u + h) / 2);
        return;
      }
      let P = Math.min(...b), $ = Math.max(...b);
      P === $ && (P -= 0.5, $ += 0.5);
      const I = ($ - P) * 0.08;
      P -= I, $ += I;
      const B = ((k = r[0]) == null ? void 0 : k.frame) ?? 0, z = ((L = r.at(-1)) == null ? void 0 : L.frame) ?? B + 1, W = (A) => 54 + (A - B) / Math.max(1, z - B) * (f - 54), T = (A) => h - (A - P) / ($ - P) * (h - u);
      l.strokeStyle = "#e5e5e5";
      for (let A = 0; A <= 4; A += 1) {
        const Y = u + (h - u) * A / 4;
        l.beginPath(), l.moveTo(54, Y), l.lineTo(f, Y), l.stroke();
      }
      for (const [A, Y] of [[o.x, "#d38b00"], [o.y, "#2864a5"]]) {
        l.strokeStyle = Y, l.beginPath();
        let ie = !1;
        for (const de of r) {
          const fe = A(de);
          if (fe === null || !Number.isFinite(fe)) {
            ie = !1;
            continue;
          }
          ie ? l.lineTo(W(de.frame), T(fe)) : l.moveTo(W(de.frame), T(fe)), ie = !0;
        }
        l.stroke();
      }
      l.fillStyle = "#555", l.font = "10px Segoe UI", l.fillText(String(B), 54, h + 12), l.textAlign = "right", l.fillText(String(z), f, h + 12), l.textAlign = "start";
    }
    return (l, r) => (D(), N("details", Ju, [
      r[0] || (r[0] = c("summary", null, [
        c("h2", null, "Track plots")
      ], -1)),
      c("canvas", {
        ref_key: "canvas",
        ref: n,
        width: "800",
        height: "440",
        "aria-label": "Track position and velocity plots"
      }, null, 512)
    ]));
  }
}), zu = { class: "panel" }, Gu = { class: "section-title" }, Xu = { class: "preview-wrap" }, Zu = ["src"], Qu = /* @__PURE__ */ Ge({
  __name: "RadarView",
  props: {
    snapshot: {},
    selectedTrackId: {},
    heatmapSrc: {}
  },
  setup(e) {
    const t = e, n = /* @__PURE__ */ te(null);
    let i = null;
    it(() => [t.snapshot, t.selectedTrackId], s, { deep: !0 }), Rt(() => {
      i = new Image(), i.src = "/api/pitch.png", i.addEventListener("load", s), s();
    });
    function s() {
      var u, h, b;
      const r = (u = n.value) == null ? void 0 : u.getContext("2d");
      if (!r) return;
      const { width: o, height: a } = r.canvas;
      r.clearRect(0, 0, o, a), i != null && i.complete && i.naturalWidth && r.drawImage(i, 0, 0, o, a);
      const f = (h = t.snapshot) == null ? void 0 : h.pitch;
      if (f)
        for (const P of ((b = t.snapshot) == null ? void 0 : b.tracks) ?? []) {
          if (!P.filtered_position) continue;
          const $ = P.filtered_position.x * f.scale_x + f.padding, I = P.filtered_position.y * f.scale_y + f.padding;
          r.beginPath(), r.fillStyle = l(P.role), r.arc($, I, P.id === t.selectedTrackId ? 8 : 5, 0, Math.PI * 2), r.fill();
        }
    }
    function l(r) {
      return {
        home_player: "#e63946",
        home_goalkeeper: "#ff9f1c",
        away_player: "#2979ff",
        away_goalkeeper: "#6c5ce7",
        referee: "#ffd60a"
      }[r] ?? "#222222";
    }
    return (r, o) => (D(), N("section", zu, [
      c("div", Gu, [
        o[0] || (o[0] = c("h2", null, "Bird's-eye tracking preview", -1)),
        $r(r.$slots, "controls")
      ]),
      c("div", Xu, [
        c("canvas", {
          ref_key: "canvas",
          ref: n,
          width: "440",
          height: "292",
          "aria-label": "Bird's-eye tracking preview"
        }, null, 512),
        e.heatmapSrc ? (D(), N("img", {
          key: 0,
          src: e.heatmapSrc,
          alt: "Selected role heatmap"
        }, null, 8, Zu)) : Fe("", !0)
      ]),
      o[1] || (o[1] = c("p", { class: "hint" }, "Markers use participant role colors; the selected role heatmap is overlaid when available.", -1))
    ]));
  }
}), ed = {
  class: "panel",
  open: ""
}, td = { class: "options-grid" }, nd = ["checked"], id = ["checked"], sd = ["checked"], od = ["checked"], ld = ["checked"], rd = ["checked"], ad = ["value"], cd = ["value"], ud = ["value"], dd = ["value"], fd = ["value"], pd = ["value"], hd = ["value"], md = { class: "button-row" }, gd = /* @__PURE__ */ Ge({
  __name: "SettingsPanel",
  props: {
    settings: {}
  },
  emits: ["update:settings", "settings-changed", "save-options", "save-prompt"],
  setup(e, { emit: t }) {
    const n = e, i = t;
    function s(r, o) {
      const a = o.currentTarget, f = a instanceof HTMLInputElement && a.type === "checkbox" ? a.checked : a.value;
      i("update:settings", {
        ...n.settings,
        image: { ...n.settings.image, [r]: f }
      }), i("settings-changed");
    }
    function l(r, o) {
      const a = o.currentTarget;
      let f = a.value;
      r === "cropsPerSegment" && (f = Number(a.value)), i("update:settings", { ...n.settings, [r]: f }), r !== "identificationPrompt" && i("settings-changed");
    }
    return (r, o) => (D(), N("details", ed, [
      o[32] || (o[32] = c("summary", null, [
        c("h2", null, "Options and image analysis")
      ], -1)),
      c("div", td, [
        c("label", null, [
          c("input", {
            type: "checkbox",
            checked: e.settings.image.showHough,
            onChange: o[0] || (o[0] = (a) => s("showHough", a))
          }, null, 40, nd),
          o[15] || (o[15] = pe(" Show edge detection", -1))
        ]),
        c("label", null, [
          c("input", {
            type: "checkbox",
            checked: e.settings.image.showProjectedField,
            onChange: o[1] || (o[1] = (a) => s("showProjectedField", a))
          }, null, 40, id),
          o[16] || (o[16] = pe(" Project pitch overlay", -1))
        ]),
        c("label", null, [
          c("input", {
            type: "checkbox",
            checked: e.settings.image.preBlur,
            onChange: o[2] || (o[2] = (a) => s("preBlur", a))
          }, null, 40, sd),
          o[17] || (o[17] = pe(" Blur before detection", -1))
        ]),
        c("label", null, [
          c("input", {
            type: "checkbox",
            checked: e.settings.image.removeSky,
            onChange: o[3] || (o[3] = (a) => s("removeSky", a))
          }, null, 40, od),
          o[18] || (o[18] = pe(" Remove sky", -1))
        ]),
        c("label", null, [
          c("input", {
            type: "checkbox",
            checked: e.settings.image.edgeEnhance,
            onChange: o[4] || (o[4] = (a) => s("edgeEnhance", a))
          }, null, 40, ld),
          o[19] || (o[19] = pe(" Edge enhancement", -1))
        ]),
        c("label", null, [
          c("input", {
            type: "checkbox",
            checked: e.settings.image.closeEdges,
            onChange: o[5] || (o[5] = (a) => s("closeEdges", a))
          }, null, 40, rd),
          o[20] || (o[20] = pe(" Close edges", -1))
        ]),
        c("label", null, [
          o[22] || (o[22] = pe("Edge type ", -1)),
          c("select", {
            value: e.settings.image.edgeType,
            onChange: o[6] || (o[6] = (a) => s("edgeType", a))
          }, [...o[21] || (o[21] = [
            c("option", null, "Canny", -1),
            c("option", null, "Scharr", -1)
          ])], 40, ad)
        ]),
        c("label", null, [
          o[24] || (o[24] = pe("Line type ", -1)),
          c("select", {
            value: e.settings.image.lineType,
            onChange: o[7] || (o[7] = (a) => s("lineType", a))
          }, [...o[23] || (o[23] = [
            c("option", null, "LineSegmentDetector", -1),
            c("option", null, "Hough", -1)
          ])], 40, cd)
        ]),
        c("label", null, [
          o[26] || (o[26] = pe("Detector profile ", -1)),
          c("select", {
            value: e.settings.detectorProfile,
            onChange: o[8] || (o[8] = (a) => l("detectorProfile", a))
          }, [...o[25] || (o[25] = [
            c("option", { value: "quality" }, "Quality - YOLO26x TensorRT 1280", -1),
            c("option", { value: "balanced" }, "Balanced - YOLO26m PyTorch 640", -1),
            c("option", { value: "fast" }, "Fast - YOLO26m PyTorch 320", -1)
          ])], 40, ud)
        ]),
        c("label", null, [
          o[28] || (o[28] = pe("Position smoother ", -1)),
          c("select", {
            value: e.settings.smoother,
            onChange: o[9] || (o[9] = (a) => l("smoother", a))
          }, [...o[27] || (o[27] = [
            c("option", null, "Kalman", -1),
            c("option", null, "Exponential", -1)
          ])], 40, dd)
        ]),
        c("label", null, [
          o[29] || (o[29] = pe("Crop samples per segment ", -1)),
          c("input", {
            type: "number",
            min: "1",
            max: "50",
            value: e.settings.cropsPerSegment,
            onChange: o[10] || (o[10] = (a) => l("cropsPerSegment", a))
          }, null, 40, fd)
        ]),
        c("label", null, [
          o[31] || (o[31] = pe("Identification model ", -1)),
          c("select", {
            value: e.settings.identificationModel,
            onChange: o[11] || (o[11] = (a) => l("identificationModel", a))
          }, [...o[30] || (o[30] = [
            c("option", null, "CLIP", -1),
            c("option", null, "VLM", -1)
          ])], 40, pd)
        ])
      ]),
      o[33] || (o[33] = c("label", { for: "identification-prompt" }, "VLM prompt", -1)),
      c("textarea", {
        id: "identification-prompt",
        rows: "4",
        value: e.settings.identificationPrompt,
        onInput: o[12] || (o[12] = (a) => l("identificationPrompt", a))
      }, null, 40, hd),
      c("div", md, [
        c("button", {
          class: "secondary",
          onClick: o[13] || (o[13] = (a) => r.$emit("save-options"))
        }, "Save options"),
        c("button", {
          class: "secondary",
          onClick: o[14] || (o[14] = (a) => r.$emit("save-prompt"))
        }, "Save prompt")
      ])
    ]));
  }
}), vd = { class: "segment-minimap-wrap" }, yd = { class: "segment-minimap-toolbar" }, bd = { class: "segment-minimap-actions" }, wd = ["disabled"], xd = ["disabled"], _d = ["disabled"], Sd = /* @__PURE__ */ Ge({
  __name: "Timeline",
  props: {
    totalFrames: {},
    currentFrame: {},
    processedRanges: {},
    track: {}
  },
  emits: ["seek", "navigate-segment", "split-segment"],
  setup(e, { emit: t }) {
    const n = e, i = t, s = /* @__PURE__ */ te(null), l = ze(() => n.totalFrames <= 0 ? "Load a clip to view processed frames and segments" : n.track ? `Track ${n.track.id} · ${n.track.segments.length} segment(s) · red unassigned / blue assigned · yellow current` : "Select a track · green processed frames · yellow current frame");
    it(
      () => [n.totalFrames, n.currentFrame, n.processedRanges, n.track],
      r,
      { deep: !0 }
    ), Rt(r);
    function r() {
      var P, $;
      const a = (P = s.value) == null ? void 0 : P.getContext("2d");
      if (!a) return;
      const { width: f, height: u } = a.canvas;
      if (a.clearRect(0, 0, f, u), a.fillStyle = "#404040", a.fillRect(0, 0, f, u), n.totalFrames <= 0) return;
      const h = f / n.totalFrames;
      for (const [I, B] of n.processedRanges)
        a.fillStyle = "#38845a", a.fillRect(I * h, 0, Math.max(h, (B - I + 1) * h), u);
      for (const I of (($ = n.track) == null ? void 0 : $.segments) ?? [])
        a.fillStyle = I.person_id === null ? "#e44848" : "#357ee8", a.fillRect(I.frame_start * h, 6, Math.max(2, (I.frame_end - I.frame_start + 1) * h), u - 12);
      const b = n.currentFrame / Math.max(1, n.totalFrames - 1) * f;
      a.fillStyle = "#ffe34a", a.fillRect(Math.min(f - 2, b), 0, 2, u);
    }
    function o(a) {
      const f = s.value;
      if (!f || n.totalFrames <= 0) return;
      const u = f.getBoundingClientRect(), h = (a.clientX - u.left) / u.width;
      i("seek", Math.round(h * (n.totalFrames - 1)));
    }
    return (a, f) => {
      var u, h;
      return D(), N("div", vd, [
        c("canvas", {
          ref_key: "canvas",
          ref: s,
          width: "800",
          height: "48",
          "aria-label": "Track segment timeline; click to seek",
          onClick: o
        }, null, 512),
        c("div", yd, [
          c("span", null, j(l.value), 1),
          c("div", bd, [
            c("button", {
              class: "secondary",
              disabled: !((u = e.track) != null && u.segments.length),
              onClick: f[0] || (f[0] = (b) => a.$emit("navigate-segment", -1))
            }, "Previous segment", 8, wd),
            c("button", {
              class: "secondary",
              disabled: !((h = e.track) != null && h.segments.length),
              onClick: f[1] || (f[1] = (b) => a.$emit("navigate-segment", 1))
            }, "Next segment", 8, xd),
            c("button", {
              class: "secondary",
              disabled: !e.track,
              onClick: f[2] || (f[2] = (b) => a.$emit("split-segment"))
            }, "Split after current frame", 8, _d)
          ])
        ])
      ]);
    };
  }
}), Cd = { class: "panel" }, $d = { class: "section-title" }, kd = { class: "table-wrap" }, Td = ["onClick"], Pd = { class: "form-row" }, Id = ["value"], Ed = ["value"], Md = { class: "form-row" }, Od = ["value"], Ad = ["value"], Rd = ["disabled"], Fd = { class: "button-row" }, Vd = ["disabled"], jd = ["disabled"], Dd = {
  key: 0,
  class: "identification-results"
}, Nd = { class: "crop-gallery" }, Ld = ["src", "alt"], Hd = /* @__PURE__ */ Ge({
  __name: "TrackList",
  props: {
    tracks: {},
    participants: {},
    selectedTrackId: {},
    personId: {},
    crops: {},
    identification: {}
  },
  emits: ["select", "update:personId", "assign-person", "identify", "apply-role"],
  setup(e, { emit: t }) {
    const n = e, i = t;
    function s(a) {
      const f = a.currentTarget.value;
      i("select", f ? Number(f) : null);
    }
    function l(a) {
      const f = a.currentTarget.value;
      i("update:personId", f ? Number(f) : null);
    }
    function r(a) {
      if (a === null) return "Unknown";
      const f = n.participants.find((h) => h.person_id === a);
      if (!f) return `Person #${a}`;
      const u = `${f.first_name} ${f.last_name}`.trim();
      return f.shirt_number === null ? u : `${u} (#${f.shirt_number})`;
    }
    function o(a) {
      return a.replaceAll("_", " ").replace(/\b\w/g, (f) => f.toUpperCase());
    }
    return (a, f) => (D(), N("section", Cd, [
      c("div", $d, [
        f[4] || (f[4] = c("h2", null, "Tracks", -1)),
        c("span", null, j(e.tracks.length) + " track(s)", 1)
      ]),
      c("div", kd, [
        c("table", null, [
          f[5] || (f[5] = c("thead", null, [
            c("tr", null, [
              c("th", null, "Track"),
              c("th", null, "Frames"),
              c("th", null, "Person at frame")
            ])
          ], -1)),
          c("tbody", null, [
            (D(!0), N(ae, null, Ee(e.tracks, (u) => (D(), N("tr", {
              key: u.id,
              class: Cn({ selected: u.id === e.selectedTrackId }),
              onClick: (h) => a.$emit("select", u.id)
            }, [
              c("td", null, j(u.id), 1),
              c("td", null, j(u.box_count), 1),
              c("td", null, j(r(u.person_id)), 1)
            ], 10, Td))), 128))
          ])
        ])
      ]),
      c("div", Pd, [
        f[7] || (f[7] = c("label", { for: "track-select" }, "Selected track", -1)),
        c("select", {
          id: "track-select",
          value: e.selectedTrackId ?? "",
          onChange: s
        }, [
          f[6] || (f[6] = c("option", { value: "" }, "None", -1)),
          (D(!0), N(ae, null, Ee(e.tracks, (u) => (D(), N("option", {
            key: u.id,
            value: u.id
          }, "Track " + j(u.id) + " (" + j(u.box_count) + " boxes)", 9, Ed))), 128))
        ], 40, Id),
        f[8] || (f[8] = c("span", null, null, -1))
      ]),
      c("div", Md, [
        f[10] || (f[10] = c("label", { for: "person-select" }, "Participant", -1)),
        c("select", {
          id: "person-select",
          value: e.personId ?? "",
          onChange: l
        }, [
          f[9] || (f[9] = c("option", { value: "" }, "Unknown", -1)),
          (D(!0), N(ae, null, Ee(e.participants, (u) => (D(), N("option", {
            key: u.person_id,
            value: u.person_id
          }, j(r(u.person_id)), 9, Ad))), 128))
        ], 40, Od),
        c("button", {
          disabled: e.selectedTrackId === null,
          onClick: f[0] || (f[0] = (u) => a.$emit("assign-person"))
        }, "Assign segment", 8, Rd)
      ]),
      c("div", Fd, [
        c("button", {
          class: "secondary",
          disabled: e.selectedTrackId === null,
          onClick: f[1] || (f[1] = (u) => a.$emit("identify", "CLIP"))
        }, "Suggest role (CLIP)", 8, Vd),
        c("button", {
          class: "secondary",
          disabled: e.selectedTrackId === null,
          onClick: f[2] || (f[2] = (u) => a.$emit("identify", "VLM"))
        }, "Suggest role (VLM)", 8, jd)
      ]),
      e.identification ? (D(), N("div", Dd, [
        c("p", null, j(e.identification.role ? `Suggested role: ${o(e.identification.role)}` : "No unique role suggestion (vote tie or unknown)."), 1),
        c("p", null, j(Object.entries(e.identification.votes ?? {}).map(([u, h]) => `${o(u)}: ${h}`).join(" · ")), 1),
        e.identification.role ? (D(), N("button", {
          key: 0,
          onClick: f[3] || (f[3] = (u) => a.$emit("apply-role", e.identification.role))
        }, "Apply suggested role to current segment")) : Fe("", !0)
      ])) : Fe("", !0),
      c("div", Nd, [
        (D(!0), N(ae, null, Ee(e.crops, (u) => (D(), N("figure", {
          key: `${u.track_id}-${u.segment_start}-${u.frame}`
        }, [
          c("img", {
            src: `/api/crops/${u.track_id}/${u.segment_start}/${u.frame}.png`,
            alt: `Track ${u.track_id} frame ${u.frame}`
          }, null, 8, Ld),
          c("figcaption", null, "Frame " + j(u.frame) + ": " + j(o(u.role || "not analyzed")), 1)
        ]))), 128))
      ])
    ]));
  }
}), F = /* @__PURE__ */ Wt({
  snapshot: null,
  application: {
    clipId: null,
    videoPath: null
  },
  playback: {
    frame: 0,
    boxes: [],
    processedRanges: []
  },
  videoMetadata: null,
  tracks: [],
  participants: [],
  homography: {
    valid: !1,
    matrix: null
  },
  calibration: {
    imagePoints: [],
    worldPoints: [],
    pendingImagePoint: null
  },
  options: {
    image: null,
    model: null,
    smoother: ""
  },
  visualization: {
    pitch: null,
    projectedFieldLines: []
  },
  selection: {
    selectedTrackId: null,
    rangeStart: 0,
    rangeEnd: 0
  },
  clips: [],
  selectedClipId: null,
  status: {
    ready: !1,
    loadingClip: !1,
    error: ""
  }
});
function Bt(e) {
  F.snapshot = e, F.application.clipId = e.clip_id, F.application.videoPath = e.video, F.playback.frame = e.frame, F.playback.boxes = e.boxes, F.playback.processedRanges = e.processed_ranges, F.videoMetadata = e.video_info, F.tracks = e.tracks, F.participants = e.participants, F.homography.valid = e.homography.valid, F.homography.matrix = e.homography.matrix, F.calibration.imagePoints = e.homography.image_points, F.calibration.worldPoints = e.homography.world_points, F.options.image = e.options.image, F.options.model = e.options.model, F.options.smoother = e.options.smoother, F.visualization.pitch = e.pitch, F.visualization.projectedFieldLines = e.projected_field_lines, F.selectedClipId === null && e.clip_id !== null && (F.selectedClipId = e.clip_id);
}
function Ud(e) {
  var s;
  const t = new Map((((s = F.snapshot) == null ? void 0 : s.tracks) ?? []).map((l) => [l.id, l])), n = e.tracks.map((l) => {
    const r = t.get(l.id);
    return r ? { ...r, ...l } : { ...l, box_count: 0, segments: [] };
  }), i = F.snapshot;
  i && Bt({
    ...i,
    frame: e.frame,
    boxes: e.boxes,
    tracks: n
  });
}
async function Yo() {
  F.clips = await Jo();
}
async function zo() {
  try {
    const [e, t] = await Promise.all([Jo(), Pi()]);
    return F.clips = e, Bt(t), F.status.ready = !0, t;
  } catch (e) {
    throw F.status.error = Bd(e), e;
  }
}
function Bd(e) {
  return e instanceof Error ? e.message : String(e);
}
const Kd = { class: "app-shell" }, Wd = { class: "topbar" }, qd = { class: "top-actions" }, Jd = ["disabled"], Yd = {
  key: 1,
  class: "notice visible error",
  role: "alert"
}, zd = ["href"], Gd = { class: "workspace-grid" }, Xd = { class: "visual-column" }, Zd = { class: "panel" }, Qd = { class: "section-title video-section-title" }, ef = {
  key: 1,
  class: "empty-frame"
}, tf = ["value"], nf = { class: "data-column" }, sf = /* @__PURE__ */ Ge({
  __name: "App",
  setup(e) {
    const t = ["home_player", "home_goalkeeper", "away_player", "away_goalkeeper", "referee", "unknown"], n = ze(() => F.snapshot), i = ze(() => F.videoMetadata), s = ze(() => i.value !== null), l = ze(() => {
      var g;
      return Math.max(0, (((g = i.value) == null ? void 0 : g.frames) ?? 1) - 1);
    }), r = ze(() => F.tracks.find((g) => g.id === F.selection.selectedTrackId) ?? null), o = ze(() => {
      var S;
      if (!((S = n.value) != null && S.video_info)) return "Load a clip to begin";
      const g = n.value.video_info;
      return `${n.value.video ?? ""} · ${g.width}×${g.height} · ${g.fps} fps · ${g.frames} frames`;
    }), a = ze(() => `/api/heatmaps/${we.value}.png?ts=${$e.value}`), f = ze(() => {
      var g, S;
      return ((g = Y.value) == null ? void 0 : g.status) === "running" || ((S = Y.value) == null ? void 0 : S.status) === "cancelling";
    }), u = ze(() => {
      if (!Y.value) return "No background job";
      const g = Y.value.error ? `: ${Y.value.error}` : "";
      return `${Re(Y.value.kind)} · ${Y.value.status}${g}`;
    }), h = /* @__PURE__ */ te(0), b = /* @__PURE__ */ te(0), P = /* @__PURE__ */ te(0), $ = /* @__PURE__ */ te(!1), I = /* @__PURE__ */ te(!0), B = /* @__PURE__ */ te(!1), z = /* @__PURE__ */ te(null), W = /* @__PURE__ */ te({
      image: {
        showHough: !1,
        showProjectedField: !0,
        fitAllHomographyPoints: !1,
        preBlur: !0,
        removeSky: !0,
        edgeEnhance: !0,
        closeEdges: !0,
        edgeType: "Canny",
        lineType: "LineSegmentDetector"
      },
      detectorProfile: "balanced",
      smoother: "Kalman",
      cropsPerSegment: 6,
      identificationModel: "CLIP",
      identificationPrompt: ""
    }), T = /* @__PURE__ */ te([]), k = /* @__PURE__ */ te([]), L = /* @__PURE__ */ te([]), A = /* @__PURE__ */ te(null), Y = /* @__PURE__ */ te(null), ie = /* @__PURE__ */ te([]), de = /* @__PURE__ */ te(!1), fe = /* @__PURE__ */ te(0), we = /* @__PURE__ */ te("home_player"), $e = /* @__PURE__ */ te(Date.now()), xe = /* @__PURE__ */ te(""), Ae = /* @__PURE__ */ te(""), De = /* @__PURE__ */ te(""), R = /* @__PURE__ */ te("success");
    let E = 0, U = 0, Q = 0, K = null, y = 0, H = 0, se = null, Ne = null;
    const He = /* @__PURE__ */ new Map(), Ue = /* @__PURE__ */ te(null);
    it(
      () => F.selection.selectedTrackId,
      (g) => {
        const S = F.tracks.find((G) => G.id === g);
        z.value = (S == null ? void 0 : S.person_id) ?? null, g === null ? (L.value = [], k.value = [], A.value = null) : Pn(g);
      }
    ), it(
      () => [b.value, P.value, F.selection.selectedTrackId],
      () => {
        window.clearTimeout(H), H = window.setTimeout(() => void on(), 120);
      }
    ), it(
      () => [F.playback.frame, W.value.image.showHough],
      ([g, S]) => {
        if (K == null || K.abort(), T.value = [], !S || !s.value) return;
        const G = new AbortController();
        K = G, le(`/api/options/hough/${g}`, { signal: G.signal }).then((Ie) => {
          G.signal.aborted || (T.value = Ie.lines);
        }).catch((Ie) => {
          G.signal.aborted || oe(Oe(Ie), "error");
        });
      }
    );
    function Re(g) {
      return g.replaceAll("_", " ").replace(/\b\w/g, (S) => S.toUpperCase());
    }
    function oe(g, S = "success") {
      De.value = g, R.value = S, window.clearTimeout(E), S === "success" && (E = window.setTimeout(() => {
        De.value = "";
      }, 4500));
    }
    function Oe(g) {
      return g instanceof Error ? g.message : String(g);
    }
    async function ee(g) {
      try {
        await g();
      } catch (S) {
        oe(Oe(S), "error");
      }
    }
    function d(g) {
      const S = "state" in g ? g.state : g;
      return Bt(S), S;
    }
    function p(g) {
      const S = g.options.model;
      W.value = {
        image: { ...g.options.image },
        detectorProfile: S.size === "x" ? "quality" : S.imgSz[0] <= 320 ? "fast" : "balanced",
        smoother: g.options.smoother,
        cropsPerSegment: S.cropsPerSegment,
        identificationModel: S.identificationModel,
        identificationPrompt: W.value.identificationPrompt
      };
    }
    async function v() {
      var G;
      const g = await zo();
      h.value = g.frame, P.value = Math.max(0, (((G = g.video_info) == null ? void 0 : G.frames) ?? 1) - 1), p(g);
      const S = await le("/api/identification-prompt");
      W.value.identificationPrompt = S.prompt, await Xi(), U = window.setInterval(() => void Xi(), 700);
    }
    async function C() {
      const g = await Pi();
      Bt(g), h.value = g.frame, p(g), oe("Workspace refreshed.");
    }
    async function x() {
      var S;
      const g = F.selectedClipId;
      if (g === null) {
        F.status.error = "Choose a registered clip first.";
        return;
      }
      F.status.loadingClip = !0, F.status.error = "";
      try {
        const G = await Ba(g);
        Bt(G), p(G), F.selectedClipId = g, F.selection.selectedTrackId = null, F.calibration.pendingImagePoint = null, h.value = 0, Ue.value = null, b.value = 0, P.value = Math.max(0, (((S = G.video_info) == null ? void 0 : S.frames) ?? 1) - 1), oe(`Loaded clip ${g}.`);
      } catch (G) {
        F.status.error = Oe(G);
      } finally {
        F.status.loadingClip = !1;
      }
    }
    function _(g) {
      return Math.max(0, Math.min(l.value, Math.round(Number.isFinite(g) ? g : 0)));
    }
    function M(g) {
      const S = _(g);
      window.clearTimeout(y), y = window.setTimeout(() => {
        h.value = S;
      }, 120);
    }
    function O(g) {
      const S = He.get(g);
      S && (window.clearTimeout(S.timer), He.delete(g), S.resolve());
    }
    function m(g, S) {
      const G = He.get(g);
      G && (window.clearTimeout(G.timer), He.delete(g), G.reject(S));
    }
    function w(g) {
      return Ue.value === g ? Promise.resolve() : new Promise((S, G) => {
        const Ie = window.setTimeout(() => {
          He.delete(g), G(new Error(`Timed out loading frame ${g}.`));
        }, 15e3);
        He.set(g, { resolve: S, reject: G, timer: Ie }), h.value = g;
      });
    }
    function q(g) {
      Ud(g.state), Ue.value = g.frame, O(g.frame);
      const S = r.value;
      z.value = (S == null ? void 0 : S.person_id) ?? null;
    }
    function V(g) {
      m(h.value, new Error(g)), oe(g, "error");
    }
    function J(g) {
      F.calibration.pendingImagePoint = g;
    }
    function Z(g) {
      J(g), oe("Image point selected; click its pitch location.");
    }
    async function re(g) {
      const S = F.calibration.pendingImagePoint;
      if (!S) {
        oe("Select a matching image point first.", "error");
        return;
      }
      await ee(async () => {
        d(await le("/api/calibration/points", {
          method: "POST",
          body: JSON.stringify({ image: S, world: g })
        })), J(null);
      });
    }
    async function he(g, S, G) {
      await ee(async () => {
        d(await le(`/api/calibration/points/${g}`, {
          method: "PATCH",
          body: JSON.stringify({ coordinate: S, point: G })
        }));
      });
    }
    function me(g) {
      return he(g.index, "image", g.point);
    }
    function _e(g, S) {
      return he(g, "world", S);
    }
    async function ke(g) {
      await ee(async () => {
        d(await le(`/api/calibration/points/${g}`, { method: "DELETE" })), J(null);
      });
    }
    async function Ye(g) {
      await ee(async () => {
        d(await le("/api/calibration/compute", {
          method: "POST",
          body: JSON.stringify({ fit_all: g })
        })), oe("Homography recomputed.");
      });
    }
    function tt(g) {
      W.value.image.fitAllHomographyPoints = g, Ye(g);
    }
    async function ot() {
      await ee(async () => {
        const g = await le("/api/calibration/save", { method: "POST", body: "{}" });
        oe(`Saved homography ${g.homography_id}.`);
      });
    }
    function Tn() {
      window.open("/api/calibration/export", "_blank", "noopener");
    }
    async function Be(g) {
      await ee(async () => {
        const S = JSON.parse(await g.text()), G = await le("/api/calibration/import", {
          method: "POST",
          body: JSON.stringify({ homography: S })
        });
        d(G), oe(`Imported and saved homography ${G.homography_id}.`);
      });
    }
    async function nt(g) {
      F.selection.selectedTrackId = g;
    }
    async function Pn(g) {
      await ee(async () => {
        const S = await le(`/api/crops?track_id=${g}`);
        F.selection.selectedTrackId === g && (L.value = S.crops, await on());
      });
    }
    async function on() {
      const g = F.selection.selectedTrackId;
      if (g === null) {
        k.value = [];
        return;
      }
      const S = await le(`/api/plots/${g}`);
      F.selection.selectedTrackId === g && (k.value = S.frames);
    }
    async function Go() {
      const g = F.selection.selectedTrackId;
      if (g === null) {
        oe("Select a track first.", "error");
        return;
      }
      await ee(async () => {
        d(await le(`/api/tracks/${g}/person`, {
          method: "POST",
          body: JSON.stringify({ frame: F.playback.frame, person_id: z.value })
        })), oe("Participant assigned to segment.");
      });
    }
    async function Xo() {
      const g = F.selection.selectedTrackId;
      if (g === null) {
        oe("Select a track first.", "error");
        return;
      }
      await ee(async () => {
        d(await le(`/api/tracks/${g}/split`, {
          method: "POST",
          body: JSON.stringify({ frame: F.playback.frame })
        })), oe("Track segment split.");
      });
    }
    function Zo(g) {
      var lt;
      const S = ((lt = r.value) == null ? void 0 : lt.segments) ?? [], G = F.playback.frame, Ie = S.findIndex((ge) => G >= ge.frame_start && G <= ge.frame_end), Yt = Ie < 0 ? g > 0 ? 0 : S.length - 1 : Ie + g, It = S[Yt];
      It && M(It.frame_start);
    }
    async function Qo(g, S) {
      await ee(async () => {
        d(await le(`/api/participants/${g}`, {
          method: "PATCH",
          body: JSON.stringify({ role: S })
        })), oe("Participant role updated.");
      });
    }
    async function el() {
      await ee(async () => {
        const g = await le("/api/participants/generic", {
          method: "POST",
          body: "{}"
        });
        d(g), oe(`${g.added} generic participants assigned.`);
      });
    }
    async function tl(g) {
      const S = F.selection.selectedTrackId;
      if (S === null) {
        oe("Select a track first.", "error");
        return;
      }
      await Ft("/api/jobs/identification", {
        track_id: S,
        frame: F.playback.frame,
        model: g,
        ...g === "VLM" ? { prompt: W.value.identificationPrompt } : {}
      });
    }
    async function nl(g) {
      var G;
      const S = ((G = A.value) == null ? void 0 : G.track_id) ?? F.selection.selectedTrackId;
      S !== null && await ee(async () => {
        d(await le(`/api/tracks/${S}/identify-role`, {
          method: "POST",
          body: JSON.stringify({ role: g, frame: F.playback.frame })
        })), oe("Suggested role applied.");
      });
    }
    async function Yi() {
      await ee(async () => {
        const g = { ...W.value.image }, S = {
          detector_profile: W.value.detectorProfile,
          smoother: W.value.smoother,
          crops_per_segment: W.value.cropsPerSegment,
          identification_model: W.value.identificationModel,
          identification_prompt: W.value.identificationPrompt
        }, G = d(await le("/api/options", {
          method: "POST",
          body: JSON.stringify({ image: g, model: S })
        }));
        p(G), oe("Options updated.");
      });
    }
    async function il() {
      await ee(async () => {
        await le("/api/identification-prompt", {
          method: "POST",
          body: JSON.stringify({ prompt: W.value.identificationPrompt })
        }), oe("Identification prompt saved.");
      });
    }
    async function Ft(g, S = {}) {
      await ee(async () => {
        const G = await le(g, { method: "POST", body: JSON.stringify(S) });
        Y.value = G, Ne = null, xe.value = "", oe(`${Re(G.kind)} started.`);
      });
    }
    function sl() {
      return Ft("/api/jobs/detection", { start: b.value, end: P.value });
    }
    function ol() {
      return Ft("/api/jobs/detection", { start: F.playback.frame, end: F.playback.frame });
    }
    function ll() {
      return Ft("/api/jobs/tracking", { start: b.value, end: P.value });
    }
    function rl() {
      return Ft("/api/jobs/crops", { max_crops: W.value.cropsPerSegment });
    }
    function al() {
      return Ft("/api/jobs/heatmap");
    }
    async function cl() {
      window.confirm("Delete track history, segments, parquet chunks and cached crops for the loaded clip?") && await ee(async () => {
        await le("/api/tracks", { method: "DELETE" }), await C(), F.selection.selectedTrackId = null, oe("Tracks deleted.");
      });
    }
    async function ul() {
      if (!i.value || $.value) return;
      const g = _(b.value), S = _(P.value);
      if (g > S) {
        oe("Start frame must not exceed finish frame.", "error");
        return;
      }
      $.value = !0;
      const G = new AbortController();
      se = G;
      const Yt = 1e3 / (i.value.fps > 0 ? i.value.fps : 20);
      let It = performance.now();
      try {
        for (let lt = g; lt <= S && !G.signal.aborted; lt += 1) {
          await w(lt), It += Yt;
          const ge = Math.max(0, It - performance.now());
          ge > 0 && await new Promise((ml) => window.setTimeout(ml, ge));
        }
      } catch (lt) {
        G.signal.aborted || oe(Oe(lt), "error");
      } finally {
        $.value = !1, se = null;
      }
    }
    function zi() {
      se == null || se.abort();
      for (const [g, S] of He)
        window.clearTimeout(S.timer), S.reject(new DOMException("Playback stopped.", "AbortError")), He.delete(g);
    }
    function dl(g) {
      return Ft("/api/jobs/export", {
        format: g,
        start: b.value,
        end: P.value,
        include_heatmap: I.value,
        full_clip_range: B.value
      });
    }
    async function fl() {
      await ee(async () => {
        Y.value = await le("/api/jobs/cancel", { method: "POST", body: "{}" });
      });
    }
    async function Gi(g = !1) {
      await ee(async () => {
        g && (fe.value = 0, ie.value = []);
        const S = await le(`/api/logs?after=${fe.value}`), G = S.records.map((Ie) => `${Ie.timestamp} ${Ie.level.padEnd(7)} ${Ie.logger}: ${Ie.message}`);
        ie.value = [...ie.value, ...G].slice(-300), fe.value = S.latest_id;
      });
    }
    async function Xi() {
      try {
        const g = await le("/api/jobs");
        Y.value = g.job, Y.value && ["completed", "failed", "cancelled"].includes(Y.value.status) && Ne !== Y.value.id && (Ne = Y.value.id, await pl(Y.value));
      } catch (g) {
        oe(Oe(g), "error");
      }
    }
    async function pl(g) {
      var G;
      if (g.status === "failed") {
        oe(g.error || `${Re(g.kind)} failed.`, "error");
        return;
      }
      if (g.status === "cancelled") {
        oe(`${Re(g.kind)} cancelled.`), await C();
        return;
      }
      g.kind === "identification" && (A.value = g.result ? { role: g.result.role ?? null, votes: g.result.votes, track_id: g.result.track_id } : null), oe(`${Re(g.kind)} completed.`);
      const S = await Pi();
      if (Bt(S), g.kind === "crops" && F.selection.selectedTrackId !== null) {
        const Ie = await le(`/api/crops?track_id=${F.selection.selectedTrackId}`);
        L.value = Ie.crops;
      }
      g.kind === "heatmap" && ($e.value = Date.now()), g.kind === "export" && ((G = g.result) != null && G.filename) && (xe.value = `/api/exports/${g.id}`, Ae.value = `Download ${g.result.filename}`);
    }
    async function hl() {
      await ee(async () => {
        await le("/logout", { method: "POST", body: "" }), window.location.assign("/login");
      });
    }
    Rt(() => {
      v().catch((g) => {
        F.status.error = Oe(g);
      }), window.addEventListener("keydown", Zi), Q = window.setInterval(() => {
        de.value && Gi();
      }, 1e3);
    }), Ui(() => {
      window.removeEventListener("keydown", Zi), window.clearInterval(U), window.clearInterval(Q), window.clearTimeout(E), window.clearTimeout(y), window.clearTimeout(H), K == null || K.abort(), zi();
    });
    function Zi(g) {
      g.key === "Escape" && F.calibration.pendingImagePoint && (J(null), oe("Pending calibration point cancelled."));
    }
    return (g, S) => {
      var G, Ie, Yt, It, lt;
      return D(), N("div", Kd, [
        c("header", Wd, [
          S[10] || (S[10] = c("div", null, [
            c("h1", null, "Soccer Homography"),
            c("p", null, "Shared video calibration and tracking workspace")
          ], -1)),
          c("div", qd, [
            Se(rc, {
              modelValue: Te(F).selectedClipId,
              "onUpdate:modelValue": S[0] || (S[0] = (ge) => Te(F).selectedClipId = ge),
              clips: Te(F).clips,
              loading: Te(F).status.loadingClip,
              error: Te(F).status.error,
              onLoad: x
            }, null, 8, ["modelValue", "clips", "loading", "error"]),
            c("button", {
              class: "secondary",
              disabled: !Te(F).status.ready,
              onClick: C
            }, "Refresh", 8, Jd),
            c("button", {
              class: "secondary",
              onClick: hl
            }, "Sign out")
          ])
        ]),
        c("main", null, [
          De.value ? (D(), N("p", {
            key: 0,
            class: Cn(["notice visible", R.value]),
            role: "status",
            "aria-live": "polite"
          }, j(De.value), 3)) : Fe("", !0),
          Te(F).status.error ? (D(), N("p", Yd, j(Te(F).status.error), 1)) : Fe("", !0),
          Se(qu, {
            frame: Te(F).playback.frame,
            "max-frame": l.value,
            "range-start": b.value,
            "range-end": P.value,
            "has-video": s.value,
            playing: $.value,
            "include-heatmap": I.value,
            "full-clip-range": B.value,
            onSeek: M,
            "onUpdate:rangeStart": S[1] || (S[1] = (ge) => b.value = _(ge)),
            "onUpdate:rangeEnd": S[2] || (S[2] = (ge) => P.value = _(ge)),
            "onUpdate:includeHeatmap": S[3] || (S[3] = (ge) => I.value = ge),
            "onUpdate:fullClipRange": S[4] || (S[4] = (ge) => B.value = ge),
            onDetectRange: sl,
            onDetectFrame: ol,
            onTrackRange: ll,
            onCollectCrops: rl,
            onHeatmap: al,
            onDeleteTracks: cl,
            onPlay: ul,
            onStop: zi,
            onExport: dl
          }, null, 8, ["frame", "max-frame", "range-start", "range-end", "has-video", "playing", "include-heatmap", "full-clip-range"]),
          Se(wc, {
            "status-text": u.value,
            total: ((G = Y.value) == null ? void 0 : G.total) ?? 0,
            completed: ((Ie = Y.value) == null ? void 0 : Ie.completed) ?? 0,
            active: f.value,
            cancelling: ((Yt = Y.value) == null ? void 0 : Yt.status) === "cancelling",
            logs: ie.value,
            onCancel: fl,
            onRefreshLogs: Gi,
            onClearLogs: S[5] || (S[5] = (ge) => ie.value = []),
            onLogsToggle: S[6] || (S[6] = (ge) => de.value = ge)
          }, null, 8, ["status-text", "total", "completed", "active", "cancelling", "logs"]),
          xe.value ? (D(), N("a", {
            key: 2,
            class: "file-button secondary export-download",
            href: xe.value
          }, j(Ae.value), 9, zd)) : Fe("", !0),
          c("section", Gd, [
            c("div", Xd, [
              c("section", Zd, [
                c("div", Qd, [
                  S[11] || (S[11] = c("h2", null, "Video frame", -1)),
                  c("span", null, j(o.value), 1)
                ]),
                (It = n.value) != null && It.video_info ? (D(), Un(mc, {
                  key: n.value.clip_id ?? "no-clip",
                  snapshot: n.value,
                  frame: h.value,
                  "hough-lines": T.value,
                  "calibration-mode": "",
                  onFrameLoaded: q,
                  onFrameLoadError: V,
                  onImagePointSelected: Z,
                  onCalibrationPointMoved: me,
                  onCalibrationPointDelete: ke
                }, null, 8, ["snapshot", "frame", "hough-lines"])) : (D(), N("div", ef, "Load a clip to begin.")),
                S[12] || (S[12] = c("p", { class: "hint" }, "Click to select an image point, then its pitch location. Press Escape to cancel a pending point. Drag calibration markers to adjust them; right-click a marker to remove it. Zoom with the wheel or controls; pan with Shift+drag or the middle mouse button.", -1)),
                Se(Sd, {
                  "total-frames": ((lt = i.value) == null ? void 0 : lt.frames) ?? 0,
                  "current-frame": Te(F).playback.frame,
                  "processed-ranges": Te(F).playback.processedRanges,
                  track: r.value,
                  onSeek: M,
                  onNavigateSegment: Zo,
                  onSplitSegment: Xo
                }, null, 8, ["total-frames", "current-frame", "processed-ranges", "track"])
              ]),
              Se(tc, {
                snapshot: n.value,
                "pending-image-point": Te(F).calibration.pendingImagePoint,
                "fit-all": W.value.image.fitAllHomographyPoints,
                "onUpdate:fitAll": tt,
                onWorldPointSelected: re,
                onPointMoved: _e,
                onPointRemoved: ke,
                onCompute: Ye,
                onSave: ot,
                onExport: Tn,
                onImport: Be
              }, null, 8, ["snapshot", "pending-image-point", "fit-all"]),
              Se(Qu, {
                snapshot: n.value,
                "selected-track-id": Te(F).selection.selectedTrackId,
                "heatmap-src": a.value
              }, {
                controls: go(() => [
                  Xe(c("select", {
                    "onUpdate:modelValue": S[7] || (S[7] = (ge) => we.value = ge),
                    "aria-label": "Heatmap role"
                  }, [
                    (D(), N(ae, null, Ee(t, (ge) => c("option", {
                      key: ge,
                      value: ge
                    }, j(Re(ge)), 9, tf)), 64))
                  ], 512), [
                    [Xt, we.value]
                  ])
                ]),
                _: 1
              }, 8, ["snapshot", "selected-track-id", "heatmap-src"])
            ]),
            c("div", nf, [
              Se(Hd, {
                tracks: Te(F).tracks,
                participants: Te(F).participants,
                "selected-track-id": Te(F).selection.selectedTrackId,
                "person-id": z.value,
                crops: L.value,
                identification: A.value,
                onSelect: nt,
                "onUpdate:personId": S[8] || (S[8] = (ge) => z.value = ge),
                onAssignPerson: Go,
                onIdentify: tl,
                onApplyRole: nl
              }, null, 8, ["tracks", "participants", "selected-track-id", "person-id", "crops", "identification"]),
              Se(gd, {
                settings: W.value,
                "onUpdate:settings": S[9] || (S[9] = (ge) => W.value = ge),
                onSettingsChanged: Yi,
                onSaveOptions: Yi,
                onSavePrompt: il
              }, null, 8, ["settings"]),
              Se(Su, {
                participants: Te(F).participants,
                onUpdateRole: Qo,
                onAddGeneric: el
              }, null, 8, ["participants"]),
              Se(Yu, {
                frames: k.value,
                "range-start": b.value,
                "range-end": P.value,
                "selected-track-id": Te(F).selection.selectedTrackId
              }, null, 8, ["frames", "range-start", "range-end", "selected-track-id"])
            ])
          ]),
          Se(yu, { onClipsChanged: Te(Yo) }, null, 8, ["onClipsChanged"])
        ])
      ]);
    };
  }
}), of = /* @__PURE__ */ qi(sf, [["__scopeId", "data-v-6daf1025"]]);
window.addEventListener("soccer:app-state-updated", (e) => {
  const t = e.detail;
  t && typeof t == "object" && "video_info" in t && "homography" in t && Bt(t);
});
const lf = zo();
window.soccerHomographyFrontend = { ready: lf, refreshClips: Yo };
const Ji = document.createElement("link");
Ji.rel = "stylesheet";
Ji.href = "/static/frontend/soccer-homography-web-frontend.css";
document.head.append(Ji);
La(of).mount("#vue-migration-root");
window.dispatchEvent(new Event("soccer:frontend-ready"));
