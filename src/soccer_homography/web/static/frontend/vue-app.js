/**
* @vue/shared v3.5.47
* (c) 2018-present Yuxi (Evan) You and Vue contributors
* @license MIT
**/
// @__NO_SIDE_EFFECTS__
function Ze(e) {
  const t = /* @__PURE__ */ Object.create(null);
  for (const n of e.split(",")) t[n] = 1;
  return (n) => n in t;
}
const k = process.env.NODE_ENV !== "production" ? Object.freeze({}) : {}, at = process.env.NODE_ENV !== "production" ? Object.freeze([]) : [], te = () => {
}, Ps = () => !1, en = (e) => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && // uppercase letter
(e.charCodeAt(2) > 122 || e.charCodeAt(2) < 97), qt = (e) => e.startsWith("onUpdate:"), X = Object.assign, Eo = (e, t) => {
  const n = e.indexOf(t);
  n > -1 && e.splice(n, 1);
}, Gr = Object.prototype.hasOwnProperty, I = (e, t) => Gr.call(e, t), T = Array.isArray, ot = (e) => xt(e) === "[object Map]", eo = (e) => xt(e) === "[object Set]", qo = (e) => xt(e) === "[object Date]", A = (e) => typeof e == "function", J = (e) => typeof e == "string", ze = (e) => typeof e == "symbol", B = (e) => e !== null && typeof e == "object", No = (e) => (B(e) || A(e)) && A(e.then) && A(e.catch), Jr = Object.prototype.toString, xt = (e) => Jr.call(e), bo = (e) => xt(e).slice(8, -1), Yr = (e) => xt(e) === "[object Object]", yo = (e) => J(e) && e !== "NaN" && e[0] !== "-" && "" + parseInt(e, 10) === e, Ht = /* @__PURE__ */ Ze(
  // the leading comma is intentional so empty string "" is also included
  ",key,ref,ref_for,ref_key,onVnodeBeforeMount,onVnodeMounted,onVnodeBeforeUpdate,onVnodeUpdated,onVnodeBeforeUnmount,onVnodeUnmounted"
), zr = /* @__PURE__ */ Ze(
  "bind,cloak,else-if,else,for,html,if,model,on,once,pre,show,slot,text,memo"
), Xr = 1e4, $n = (e) => {
  let t = /* @__PURE__ */ Object.create(null), n = 0;
  return ((o) => {
    const s = t[o];
    return s !== void 0 ? s : (++n > Xr && (t = /* @__PURE__ */ Object.create(null), n = 1), t[o] = e(o));
  });
}, Zr = /-\w/g, pe = /* @__PURE__ */ $n((e) => e.replace(Zr, (t) => t.slice(1).toUpperCase())), Qr = /\B([A-Z])/g, st = /* @__PURE__ */ $n(
  (e) => e.replace(Qr, "-$1").toLowerCase()
), Pn = /* @__PURE__ */ $n((e) => e.charAt(0).toUpperCase() + e.slice(1)), ct = /* @__PURE__ */ $n((e) => e ? `on${Pn(e)}` : ""), Ge = (e, t) => !Object.is(e, t), $t = (e, ...t) => {
  for (let n = 0; n < e.length; n++)
    e[n](...t);
}, Nn = (e, t, n, o = !1) => {
  Object.defineProperty(e, t, {
    configurable: !0,
    enumerable: !1,
    writable: o,
    value: n
  });
}, ei = (e) => {
  const t = parseFloat(e);
  return isNaN(t) ? e : t;
};
let Go;
const tn = () => Go || (Go = typeof globalThis < "u" ? globalThis : typeof self < "u" ? self : typeof window < "u" ? window : typeof global < "u" ? global : {});
function Oo(e) {
  if (T(e)) {
    const t = {};
    for (let n = 0; n < e.length; n++) {
      const o = e[n], s = J(o) ? si(o) : Oo(o);
      if (s)
        for (const r in s)
          t[r] = s[r];
    }
    return t;
  } else if (J(e) || B(e))
    return e;
}
const ti = /;(?![^(]*\))/g, ni = /:([^]+)/, oi = /"(?:[^"\\]|\\[^])*"|'(?:[^'\\]|\\[^])*'|\\[^]|\/\*[^]*?\*\//g;
function si(e) {
  const t = {};
  return e.replace(oi, (n) => n.startsWith("/*") ? "" : n).split(ti).forEach((n) => {
    if (n) {
      const o = n.split(ni);
      o.length > 1 && (t[o[0].trim()] = o[1].trim());
    }
  }), t;
}
function wo(e) {
  let t = "";
  if (J(e))
    t = e;
  else if (T(e))
    for (let n = 0; n < e.length; n++) {
      const o = wo(e[n]);
      o && (t += o + " ");
    }
  else if (B(e))
    for (const n in e)
      e[n] && (t += n + " ");
  return t.trim();
}
const ri = "html,body,base,head,link,meta,style,title,address,article,aside,footer,header,hgroup,h1,h2,h3,h4,h5,h6,nav,section,div,dd,dl,dt,figcaption,figure,picture,hr,img,li,main,ol,p,pre,ul,a,b,abbr,bdi,bdo,br,cite,code,data,dfn,em,i,kbd,mark,q,rp,rt,ruby,s,samp,small,span,strong,sub,sup,time,u,var,wbr,area,audio,map,track,video,embed,object,param,source,canvas,script,noscript,del,ins,caption,col,colgroup,table,thead,tbody,td,th,tr,button,datalist,fieldset,form,input,label,legend,meter,optgroup,option,output,progress,select,textarea,details,dialog,menu,summary,template,blockquote,iframe,tfoot", ii = "svg,animate,animateMotion,animateTransform,circle,clipPath,color-profile,defs,desc,discard,ellipse,feBlend,feColorMatrix,feComponentTransfer,feComposite,feConvolveMatrix,feDiffuseLighting,feDisplacementMap,feDistantLight,feDropShadow,feFlood,feFuncA,feFuncB,feFuncG,feFuncR,feGaussianBlur,feImage,feMerge,feMergeNode,feMorphology,feOffset,fePointLight,feSpecularLighting,feSpotLight,feTile,feTurbulence,filter,foreignObject,g,hatch,hatchpath,image,line,linearGradient,marker,mask,mesh,meshgradient,meshpatch,meshrow,metadata,mpath,path,pattern,polygon,polyline,radialGradient,rect,set,solidcolor,stop,switch,symbol,text,textPath,title,tspan,unknown,use,view", li = "annotation,annotation-xml,maction,maligngroup,malignmark,math,menclose,merror,mfenced,mfrac,mfraction,mglyph,mi,mlabeledtr,mlongdiv,mmultiscripts,mn,mo,mover,mpadded,mphantom,mprescripts,mroot,mrow,ms,mscarries,mscarry,msgroup,msline,mspace,msqrt,msrow,mstack,mstyle,msub,msubsup,msup,mtable,mtd,mtext,mtr,munder,munderover,none,semantics", ci = /* @__PURE__ */ Ze(ri), fi = /* @__PURE__ */ Ze(ii), ui = /* @__PURE__ */ Ze(li), ai = "itemscope,allowfullscreen,disablepictureinpicture,disableremoteplayback,formnovalidate,ismap,nomodule,novalidate,playsinline,readonly", pi = /* @__PURE__ */ Ze(ai);
function Ms(e) {
  return !!e || e === "";
}
function di(e, t, n) {
  if (e.length !== t.length) return !1;
  let o = !0;
  for (let s = 0; o && s < e.length; s++)
    o = Mn(e[s], t[s], n);
  return o;
}
function Jo(e, t, n) {
  if (e.size !== t.size) return !1;
  const o = Array.from(t), s = new Uint8Array(o.length);
  for (const r of e) {
    let i = -1;
    for (let l = 0; l < o.length; l++)
      if (!s[l] && Mn(r, o[l], n)) {
        i = l;
        break;
      }
    if (i < 0) return !1;
    s[i] = 1;
  }
  return !0;
}
function hi(e, t, n) {
  let o = ot(e), s = ot(t);
  if (o || s || (o = eo(e), s = eo(t), o || s))
    return o && s ? Jo(e, t, n) : !1;
  const r = Object.keys(e).length, i = Object.keys(t).length;
  if (r !== i)
    return !1;
  for (const l in e) {
    const f = I(e, l), d = I(t, l);
    if (f && !d || !f && d || !Mn(e[l], t[l], n))
      return !1;
  }
  return zo(e) === zo(t);
}
function Yo(e, t, n, o) {
  n || (n = [/* @__PURE__ */ new Map(), /* @__PURE__ */ new Map()]);
  const [s, r] = n;
  if (s.has(e) || r.has(t))
    return s.get(e) === t && r.get(t) === e;
  s.set(e, t), r.set(t, e);
  const i = o(e, t, n);
  return s.delete(e), r.delete(t), i;
}
function Mn(e, t, n) {
  if (e === t) return !0;
  let o = qo(e), s = qo(t);
  return o || s ? o && s ? e.getTime() === t.getTime() : !1 : (o = ze(e), s = ze(t), o || s ? e === t : (o = T(e), s = T(t), o || s ? o && s ? Yo(e, t, n, di) : !1 : (o = B(e), s = B(t), o || s ? !o || !s ? !1 : Yo(e, t, n, hi) : String(e) === String(t))));
}
function zo(e) {
  return Object.getPrototypeOf(e) === null && e[Symbol.toPrimitive] == null && typeof e.toString != "function" && typeof e.valueOf != "function" ? xt(e) : String(e);
}
/**
* @vue/reactivity v3.5.47
* (c) 2018-present Yuxi (Evan) You and Vue contributors
* @license MIT
**/
function Ee(e, ...t) {
  console.warn(`[Vue warn] ${e}`, ...t);
}
let Q;
class Is {
  // TODO isolatedDeclarations "__v_skip"
  constructor(t = !1) {
    this.detached = t, this._active = !0, this._on = 0, this.effects = [], this.cleanups = [], this._isPaused = !1, this._warnOnRun = !0, this.__v_skip = !0, !t && Q && (Q.active ? (this.parent = Q, this.index = (Q.scopes || (Q.scopes = [])).push(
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
        const o = this.scopes.slice();
        for (t = 0, n = o.length; t < n; t++)
          o[t].pause();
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
      const o = this.effects.slice();
      for (t = 0, n = o.length; t < n; t++)
        o[t].resume();
    }
  }
  run(t) {
    if (this._active) {
      const n = Q;
      try {
        return Q = this, t();
      } finally {
        Q = n;
      }
    } else process.env.NODE_ENV !== "production" && this._warnOnRun && Ee("cannot run an inactive effect scope.");
  }
  /**
   * This should only be called on non-detached scopes
   * @internal
   */
  on() {
    ++this._on === 1 && (this.prevScope = Q, Q = this);
  }
  /**
   * This should only be called on non-detached scopes
   * @internal
   */
  off() {
    if (this._on > 0 && --this._on === 0) {
      if (Q === this)
        Q = this.prevScope;
      else {
        let t = Q;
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
      let n, o;
      for (n = 0, o = this.effects.length; n < o; n++)
        this.effects[n].stop();
      for (this.effects.length = 0, n = 0, o = this.cleanups.length; n < o; n++)
        this.cleanups[n]();
      if (this.cleanups.length = 0, this.scopes) {
        const s = this.scopes.slice();
        for (n = 0, o = s.length; n < o; n++)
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
function Rs() {
  return Q;
}
function gi(e, t = !1) {
  Q ? Q.active ? Q.cleanups.push(e) : e() : process.env.NODE_ENV !== "production" && !t && Ee(
    "onScopeDispose() is called when there is no active effect scope to be associated with."
  );
}
let K;
const Kn = /* @__PURE__ */ new WeakSet();
class Fs {
  constructor(t) {
    this.fn = t, this.deps = void 0, this.depsTail = void 0, this.flags = 5, this.next = void 0, this.cleanup = void 0, this.scheduler = void 0, Q && (Q.active ? Q.effects.push(this) : this.flags &= -2);
  }
  pause() {
    this.flags |= 64;
  }
  resume() {
    this.flags & 64 && (this.flags &= -65, Kn.has(this) && (Kn.delete(this), this.trigger()));
  }
  /**
   * @internal
   */
  notify() {
    this.flags & 2 && !(this.flags & 32) || this.flags & 8 || Hs(this);
  }
  run() {
    if (!(this.flags & 1))
      return this.fn();
    this.flags |= 2, Xo(this), Ls(this);
    const t = K, n = Se;
    K = this, Se = !0;
    try {
      return this.fn();
    } finally {
      process.env.NODE_ENV !== "production" && K !== this && Ee(
        "Active effect was not restored correctly - this is likely a Vue internal bug."
      ), Us(this), K = t, Se = n, this.flags &= -3;
    }
  }
  stop() {
    if (this.flags & 1) {
      for (let t = this.deps; t; t = t.nextDep)
        Vo(t);
      this.deps = this.depsTail = void 0, Xo(this), this.onStop && this.onStop(), this.flags &= -2;
    }
  }
  trigger() {
    this.flags & 64 ? Kn.add(this) : this.scheduler ? this.scheduler() : this.runIfDirty();
  }
  /**
   * @internal
   */
  runIfDirty() {
    to(this) && this.run();
  }
  get dirty() {
    return to(this);
  }
}
let js = 0, Lt, Ut;
function Hs(e, t = !1) {
  if (e.flags |= 8, t) {
    e.next = Ut, Ut = e;
    return;
  }
  e.next = Lt, Lt = e;
}
function Do() {
  js++;
}
function xo() {
  if (--js > 0)
    return;
  if (Ut) {
    let t = Ut;
    for (Ut = void 0; t; ) {
      const n = t.next;
      t.next = void 0, t.flags &= -9, t = n;
    }
  }
  let e;
  for (; Lt; ) {
    let t = Lt;
    for (Lt = void 0; t; ) {
      const n = t.next;
      if (t.next = void 0, t.flags &= -9, t.flags & 1)
        try {
          t.trigger();
        } catch (o) {
          e || (e = o);
        }
      t = n;
    }
  }
  if (e) throw e;
}
function Ls(e) {
  for (let t = e.deps; t; t = t.nextDep)
    t.version = -1, t.prevActiveLink = t.dep.activeLink, t.dep.activeLink = t;
}
function Us(e) {
  let t, n = e.depsTail, o = n;
  for (; o; ) {
    const s = o.prevDep;
    o.version === -1 ? (o === n && (n = s), Vo(o), mi(o)) : t = o, o.dep.activeLink = o.prevActiveLink, o.prevActiveLink = void 0, o = s;
  }
  e.deps = t, e.depsTail = n;
}
function to(e) {
  for (let t = e.deps; t; t = t.nextDep)
    if (t.dep.version !== t.version || t.dep.computed && (Ks(t.dep.computed) || t.dep.version !== t.version))
      return !0;
  return !!e._dirty;
}
function Ks(e) {
  if (e.flags & 4 && !(e.flags & 16) || (e.flags &= -17, e.globalVersion === Gt) || (e.globalVersion = Gt, !e.isSSR && e.flags & 128 && (!e.deps && !e._dirty || !to(e))))
    return;
  e.flags |= 2;
  const t = e.dep, n = K, o = Se;
  K = e, Se = !0;
  try {
    Ls(e);
    const s = e.fn(e._value);
    (t.version === 0 || Ge(s, e._value)) && (e.flags |= 128, e._value = s, t.version++);
  } catch (s) {
    throw t.version++, s;
  } finally {
    K = n, Se = o, Us(e), e.flags &= -3;
  }
}
function Vo(e, t = !1) {
  const { dep: n, prevSub: o, nextSub: s } = e;
  if (o && (o.nextSub = s, e.prevSub = void 0), s && (s.prevSub = o, e.nextSub = void 0), process.env.NODE_ENV !== "production" && n.subsHead === e && (n.subsHead = s), n.subs === e && (n.subs = o, !o && n.computed)) {
    n.computed.flags &= -5;
    for (let r = n.computed.deps; r; r = r.nextDep)
      Vo(r, !0);
  }
  !t && !--n.sc && n.map && n.map.delete(n.key);
}
function mi(e) {
  const { prevDep: t, nextDep: n } = e;
  t && (t.nextDep = n, e.prevDep = void 0), n && (n.prevDep = t, e.nextDep = void 0);
}
let Se = !0;
const Bs = [];
function Ne() {
  Bs.push(Se), Se = !1;
}
function be() {
  const e = Bs.pop();
  Se = e === void 0 ? !0 : e;
}
function Xo(e) {
  const { cleanup: t } = e;
  if (e.cleanup = void 0, t) {
    const n = K;
    K = void 0;
    try {
      t();
    } finally {
      K = n;
    }
  }
}
let Gt = 0;
class _i {
  constructor(t, n) {
    this.sub = t, this.dep = n, this.version = n.version, this.nextDep = this.prevDep = this.nextSub = this.prevSub = this.prevActiveLink = void 0;
  }
}
class Ws {
  // TODO isolatedDeclarations "__v_skip"
  constructor(t) {
    this.computed = t, this.version = 0, this.activeLink = void 0, this.subs = void 0, this.map = void 0, this.key = void 0, this.sc = 0, this.__v_skip = !0, process.env.NODE_ENV !== "production" && (this.subsHead = void 0);
  }
  track(t) {
    if (!K || !Se || K === this.computed)
      return;
    let n = this.activeLink;
    if (n === void 0 || n.sub !== K)
      n = this.activeLink = new _i(K, this), K.deps ? (n.prevDep = K.depsTail, K.depsTail.nextDep = n, K.depsTail = n) : K.deps = K.depsTail = n, ks(n);
    else if (n.version === -1 && (n.version = this.version, n.nextDep)) {
      const o = n.nextDep;
      o.prevDep = n.prevDep, n.prevDep && (n.prevDep.nextDep = o), n.prevDep = K.depsTail, n.nextDep = void 0, K.depsTail.nextDep = n, K.depsTail = n, K.deps === n && (K.deps = o);
    }
    return process.env.NODE_ENV !== "production" && K.onTrack && K.onTrack(
      X(
        {
          effect: K
        },
        t
      )
    ), n;
  }
  trigger(t) {
    this.version++, Gt++, this.notify(t);
  }
  notify(t) {
    Do();
    try {
      if (process.env.NODE_ENV !== "production")
        for (let n = this.subsHead; n; n = n.nextSub)
          n.sub.onTrigger && !(n.sub.flags & 8) && n.sub.onTrigger(
            X(
              {
                effect: n.sub
              },
              t
            )
          );
      for (let n = this.subs; n; n = n.prevSub)
        n.sub.notify() && n.sub.dep.notify();
    } finally {
      xo();
    }
  }
}
function ks(e) {
  if (e.dep.sc++, e.sub.flags & 4) {
    const t = e.dep.computed;
    if (t && !e.dep.subs) {
      t.flags |= 20;
      for (let o = t.deps; o; o = o.nextDep)
        ks(o);
    }
    const n = e.dep.subs;
    n !== e && (e.prevSub = n, n && (n.nextSub = e)), process.env.NODE_ENV !== "production" && e.dep.subsHead === void 0 && (e.dep.subsHead = e), e.dep.subs = e;
  }
}
const no = /* @__PURE__ */ new WeakMap(), pt = /* @__PURE__ */ Symbol(
  process.env.NODE_ENV !== "production" ? "Object iterate" : ""
), oo = /* @__PURE__ */ Symbol(
  process.env.NODE_ENV !== "production" ? "Map keys iterate" : ""
), Dt = /* @__PURE__ */ Symbol(
  process.env.NODE_ENV !== "production" ? "Array iterate" : ""
);
function ee(e, t, n) {
  if (Se && K) {
    let o = no.get(e);
    o || no.set(e, o = /* @__PURE__ */ new Map());
    let s = o.get(n);
    s || (o.set(n, s = new Ws()), s.map = o, s.key = n), process.env.NODE_ENV !== "production" ? s.track({
      target: e,
      type: t,
      key: n
    }) : s.track();
  }
}
function Fe(e, t, n, o, s, r) {
  const i = no.get(e);
  if (!i) {
    Gt++;
    return;
  }
  const l = (f) => {
    f && (process.env.NODE_ENV !== "production" ? f.trigger({
      target: e,
      type: t,
      key: n,
      newValue: o,
      oldValue: s,
      oldTarget: r
    }) : f.trigger());
  };
  if (Do(), t === "clear")
    i.forEach(l);
  else {
    const f = T(e), d = f && yo(n);
    if (f && n === "length") {
      const a = Number(o);
      i.forEach((p, g) => {
        (g === "length" || g === Dt || !ze(g) && g >= a) && l(p);
      });
    } else
      switch ((n !== void 0 || i.has(void 0)) && l(i.get(n)), d && l(i.get(Dt)), t) {
        case "add":
          f ? d && l(i.get("length")) : (l(i.get(pt)), ot(e) && l(i.get(oo)));
          break;
        case "delete":
          f || (l(i.get(pt)), ot(e) && l(i.get(oo)));
          break;
        case "set":
          ot(e) && l(i.get(pt));
          break;
      }
  }
  xo();
}
function Nt(e) {
  const t = /* @__PURE__ */ M(e);
  return t === e || (ee(t, "iterate", Dt), /* @__PURE__ */ de(e)) ? t : /* @__PURE__ */ Ce(e) ? /* @__PURE__ */ Je(e) ? t.map((n) => _t(Xe(n))) : t.map(_t) : t.map(Xe);
}
function So(e) {
  return ee(e = /* @__PURE__ */ M(e), "iterate", Dt), e;
}
const vi = (e) => _t(Xe(e));
function Be(e) {
  return /* @__PURE__ */ Ce(e) ? /* @__PURE__ */ Je(e) ? vi : _t : Xe;
}
const Ei = {
  __proto__: null,
  [Symbol.iterator]() {
    return Bn(this, Symbol.iterator, Be(this));
  },
  concat(...e) {
    return Nt(this).concat(
      ...e.map((t) => T(t) ? Nt(t) : t)
    );
  },
  entries() {
    const e = Be(this);
    return Bn(this, "entries", (t) => (t[1] = e(t[1]), t));
  },
  every(e, t) {
    return Ue(this, "every", e, t, void 0, arguments);
  },
  filter(e, t) {
    return Ue(
      this,
      "filter",
      e,
      t,
      (n) => n.map(Be(this)),
      arguments
    );
  },
  find(e, t) {
    return Ue(
      this,
      "find",
      e,
      t,
      // only the found item is wrapped, so read the flags only then
      (n) => Be(this)(n),
      arguments
    );
  },
  findIndex(e, t) {
    return Ue(this, "findIndex", e, t, void 0, arguments);
  },
  findLast(e, t) {
    return Ue(
      this,
      "findLast",
      e,
      t,
      // only the found item is wrapped, so read the flags only then
      (n) => Be(this)(n),
      arguments
    );
  },
  findLastIndex(e, t) {
    return Ue(this, "findLastIndex", e, t, void 0, arguments);
  },
  // flat, flatMap could benefit from ARRAY_ITERATE but are not straight-forward to implement
  forEach(e, t) {
    return Ue(this, "forEach", e, t, void 0, arguments);
  },
  includes(...e) {
    return Wn(this, "includes", e);
  },
  indexOf(...e) {
    return Wn(this, "indexOf", e);
  },
  join(e) {
    return Nt(this).join(e);
  },
  // keys() iterator only reads `length`, no optimization required
  lastIndexOf(...e) {
    return Wn(this, "lastIndexOf", e);
  },
  map(e, t) {
    return Ue(this, "map", e, t, void 0, arguments);
  },
  pop() {
    return Pt(this, "pop");
  },
  push(...e) {
    return Pt(this, "push", e);
  },
  reduce(e, ...t) {
    return Qo(this, "reduce", e, t);
  },
  reduceRight(e, ...t) {
    return Qo(this, "reduceRight", e, t);
  },
  shift() {
    return Pt(this, "shift");
  },
  // slice could use ARRAY_ITERATE but also seems to beg for range tracking
  some(e, t) {
    return Ue(this, "some", e, t, void 0, arguments);
  },
  splice(...e) {
    return Pt(this, "splice", e);
  },
  toReversed() {
    return Nt(this).toReversed();
  },
  toSorted(e) {
    return Nt(this).toSorted(e);
  },
  toSpliced(...e) {
    return Nt(this).toSpliced(...e);
  },
  unshift(...e) {
    return Pt(this, "unshift", e);
  },
  values() {
    return Bn(this, "values", Be(this));
  }
};
function Bn(e, t, n) {
  const o = So(e), s = o[t], r = s.call(o);
  if (o !== e && !/* @__PURE__ */ de(e)) {
    if (r[Symbol.toStringTag] === "Array Iterator") {
      const i = Object.create(Object.getPrototypeOf(r));
      return i.next = () => Zo(r.next(), n), s !== qs[t] && Object.defineProperties(i, {
        return: {
          get() {
            const l = r.return;
            return typeof l == "function" ? l.bind(r) : l;
          }
        },
        throw: {
          get() {
            const l = r.throw;
            return typeof l == "function" ? l.bind(r) : l;
          }
        }
      }), i;
    }
    r._next = r.next, r.next = () => Zo(r._next(), n);
  }
  return r;
}
function Zo(e, t) {
  return e.done || (e.value = t(e.value)), e;
}
const qs = Array.prototype;
function Ue(e, t, n, o, s, r) {
  const i = So(e), l = i !== e && !/* @__PURE__ */ de(e), f = i[t];
  if (f !== qs[t]) {
    const p = f.apply(e, r);
    return l ? Xe(p) : p;
  }
  let d = n;
  if (i !== e)
    if (l) {
      const p = Be(e);
      d = function(g, x) {
        return n.call(this, p(g), x, e);
      };
    } else n.length > 2 && (d = function(p, g) {
      return n.call(this, p, g, e);
    });
  const a = f.call(i, d, o);
  return l && s ? s(a) : a;
}
function Qo(e, t, n, o) {
  const s = So(e), r = s !== e && !/* @__PURE__ */ de(e);
  let i = n, l = !1;
  if (s !== e)
    if (r) {
      const d = Be(e);
      l = o.length === 0, i = function(a, p, g) {
        return l && (l = !1, a = d(a)), n.call(this, a, d(p), g, e);
      };
    } else n.length > 3 && (i = function(d, a, p) {
      return n.call(this, d, a, p, e);
    });
  const f = s[t](i, ...o);
  return l ? Be(e)(f) : f;
}
function Wn(e, t, n) {
  const o = /* @__PURE__ */ M(e);
  ee(o, "iterate", Dt);
  const s = o[t](...n);
  return (s === -1 || s === !1) && /* @__PURE__ */ bn(n[0]) ? (n[0] = /* @__PURE__ */ M(n[0]), o[t](...n)) : s;
}
function Pt(e, t, n = []) {
  Ne(), Do();
  const o = (/* @__PURE__ */ M(e))[t].apply(e, n);
  return xo(), be(), o;
}
const Ni = /* @__PURE__ */ Ze("__proto__,__v_isRef,__isVue"), Gs = /* @__PURE__ */ new Set(
  /* @__PURE__ */ Object.getOwnPropertyNames(Symbol).filter((e) => e !== "arguments" && e !== "caller").map((e) => Symbol[e]).filter(ze)
);
function bi(e) {
  ze(e) || (e = String(e));
  const t = /* @__PURE__ */ M(this);
  return ee(t, "has", e), t.hasOwnProperty(e);
}
class Js {
  constructor(t = !1, n = !1) {
    this._isReadonly = t, this._isShallow = n;
  }
  get(t, n, o) {
    if (n === "__v_skip") return t.__v_skip;
    const s = this._isReadonly, r = this._isShallow;
    if (n === "__v_isReactive")
      return !s;
    if (n === "__v_isReadonly")
      return s;
    if (n === "__v_isShallow")
      return r;
    if (n === "__v_raw")
      return o === (s ? r ? er : Qs : r ? Zs : Xs).get(t) || // receiver is not the reactive proxy, but has the same prototype
      // this means the receiver is a user proxy of the reactive proxy
      Object.getPrototypeOf(t) === Object.getPrototypeOf(o) ? t : void 0;
    const i = T(t);
    if (!s) {
      let f;
      if (i && (f = Ei[n]))
        return f;
      if (n === "hasOwnProperty")
        return bi;
    }
    const l = Reflect.get(
      t,
      n,
      // if this is a proxy wrapping a ref, return methods using the raw ref
      // as receiver so that we don't have to call `toRaw` on the ref in all
      // its class methods
      /* @__PURE__ */ ne(t) ? t : o
    );
    if ((ze(n) ? Gs.has(n) : Ni(n)) || (s || ee(t, "get", n), r))
      return l;
    if (/* @__PURE__ */ ne(l)) {
      const f = i && yo(n) ? l : l.value;
      return s && B(f) ? /* @__PURE__ */ ro(f) : f;
    }
    return B(l) ? s ? /* @__PURE__ */ ro(l) : /* @__PURE__ */ Co(l) : l;
  }
}
class Ys extends Js {
  constructor(t = !1) {
    super(!1, t);
  }
  set(t, n, o, s) {
    let r = t[n];
    const i = T(t) && yo(n);
    if (!this._isShallow) {
      const d = /* @__PURE__ */ Ce(r);
      if (!/* @__PURE__ */ de(o) && !/* @__PURE__ */ Ce(o) && (r = /* @__PURE__ */ M(r), o = /* @__PURE__ */ M(o)), !i && /* @__PURE__ */ ne(r) && !/* @__PURE__ */ ne(o))
        return d ? (process.env.NODE_ENV !== "production" && Ee(
          `Set operation on key "${String(n)}" failed: target is readonly.`,
          t[n]
        ), !0) : (r.value = o, !0);
    }
    const l = i ? Number(n) < t.length : I(t, n), f = Reflect.set(
      t,
      n,
      o,
      /* @__PURE__ */ ne(t) ? t : s
    );
    return t === /* @__PURE__ */ M(s) && f && (l ? Ge(o, r) && Fe(t, "set", n, o, r) : Fe(t, "add", n, o)), f;
  }
  deleteProperty(t, n) {
    const o = I(t, n), s = t[n], r = Reflect.deleteProperty(t, n);
    return r && o && Fe(t, "delete", n, void 0, s), r;
  }
  has(t, n) {
    const o = Reflect.has(t, n);
    return (!ze(n) || !Gs.has(n)) && ee(t, "has", n), o;
  }
  ownKeys(t) {
    return ee(
      t,
      "iterate",
      T(t) ? "length" : pt
    ), Reflect.ownKeys(t);
  }
}
class zs extends Js {
  constructor(t = !1) {
    super(!0, t);
  }
  set(t, n) {
    return process.env.NODE_ENV !== "production" && Ee(
      `Set operation on key "${String(n)}" failed: target is readonly.`,
      t
    ), !0;
  }
  deleteProperty(t, n) {
    return process.env.NODE_ENV !== "production" && Ee(
      `Delete operation on key "${String(n)}" failed: target is readonly.`,
      t
    ), !0;
  }
}
const yi = /* @__PURE__ */ new Ys(), Oi = /* @__PURE__ */ new zs(), wi = /* @__PURE__ */ new Ys(!0), Di = /* @__PURE__ */ new zs(!0), so = (e) => e, un = (e) => Reflect.getPrototypeOf(e);
function xi(e, t, n) {
  return function(...o) {
    const s = this.__v_raw, r = /* @__PURE__ */ M(s), i = ot(r), l = e === "entries" || e === Symbol.iterator && i, f = e === "keys" && i, d = s[e](...o), a = n ? so : t ? _t : Xe;
    return !t && ee(
      r,
      "iterate",
      f ? oo : pt
    ), X(
      // inheriting all iterator properties
      Object.create(d),
      {
        // iterator protocol
        next() {
          const { value: p, done: g } = d.next();
          return g ? { value: p, done: g } : {
            value: l ? [a(p[0]), a(p[1])] : a(p),
            done: g
          };
        }
      }
    );
  };
}
function an(e) {
  return function(...t) {
    if (process.env.NODE_ENV !== "production") {
      const n = t[0] ? `on key "${t[0]}" ` : "";
      Ee(
        `${Pn(e)} operation ${n}failed: target is readonly.`,
        /* @__PURE__ */ M(this)
      );
    }
    return e === "delete" ? !1 : e === "clear" ? void 0 : this;
  };
}
function Vi(e, t) {
  const n = {
    get(s) {
      const r = this.__v_raw, i = /* @__PURE__ */ M(r), l = /* @__PURE__ */ M(s);
      e || (Ge(s, l) && ee(i, "get", s), ee(i, "get", l));
      const { has: f } = un(i), d = t ? so : e ? _t : Xe;
      if (f.call(i, s))
        return d(r.get(s));
      if (f.call(i, l))
        return d(r.get(l));
      r !== i && r.get(s);
    },
    get size() {
      const s = this.__v_raw;
      return !e && ee(/* @__PURE__ */ M(s), "iterate", pt), s.size;
    },
    has(s) {
      const r = this.__v_raw, i = /* @__PURE__ */ M(r), l = /* @__PURE__ */ M(s);
      return e || (Ge(s, l) && ee(i, "has", s), ee(i, "has", l)), s === l ? r.has(s) : r.has(s) || r.has(l);
    },
    forEach(s, r) {
      const i = this, l = i.__v_raw, f = /* @__PURE__ */ M(l), d = t ? so : e ? _t : Xe;
      return !e && ee(f, "iterate", pt), l.forEach((a, p) => s.call(r, d(a), d(p), i));
    }
  };
  return X(
    n,
    e ? {
      add: an("add"),
      set: an("set"),
      delete: an("delete"),
      clear: an("clear")
    } : {
      add(s) {
        const r = /* @__PURE__ */ M(this), i = un(r), l = /* @__PURE__ */ M(s), f = !t && !/* @__PURE__ */ de(s) && !/* @__PURE__ */ Ce(s) ? l : s;
        return i.has.call(r, f) || Ge(s, f) && i.has.call(r, s) || Ge(l, f) && i.has.call(r, l) || (r.add(f), Fe(r, "add", f, f)), this;
      },
      set(s, r) {
        !t && !/* @__PURE__ */ de(r) && !/* @__PURE__ */ Ce(r) && (r = /* @__PURE__ */ M(r));
        const i = /* @__PURE__ */ M(this), { has: l, get: f } = un(i);
        let d = l.call(i, s);
        d ? process.env.NODE_ENV !== "production" && es(i, l, s) : (s = /* @__PURE__ */ M(s), d = l.call(i, s));
        const a = f.call(i, s);
        return i.set(s, r), d ? Ge(r, a) && Fe(i, "set", s, r, a) : Fe(i, "add", s, r), this;
      },
      delete(s) {
        const r = /* @__PURE__ */ M(this), { has: i, get: l } = un(r);
        let f = i.call(r, s);
        f ? process.env.NODE_ENV !== "production" && es(r, i, s) : (s = /* @__PURE__ */ M(s), f = i.call(r, s));
        const d = l ? l.call(r, s) : void 0, a = r.delete(s);
        return f && Fe(r, "delete", s, void 0, d), a;
      },
      clear() {
        const s = /* @__PURE__ */ M(this), r = s.size !== 0, i = process.env.NODE_ENV !== "production" ? ot(s) ? new Map(s) : new Set(s) : void 0, l = s.clear();
        return r && Fe(
          s,
          "clear",
          void 0,
          void 0,
          i
        ), l;
      }
    }
  ), [
    "keys",
    "values",
    "entries",
    Symbol.iterator
  ].forEach((s) => {
    n[s] = xi(s, e, t);
  }), n;
}
function In(e, t) {
  const n = Vi(e, t);
  return (o, s, r) => s === "__v_isReactive" ? !e : s === "__v_isReadonly" ? e : s === "__v_isShallow" ? t : s === "__v_raw" ? o : Reflect.get(
    I(n, s) && s in o ? n : o,
    s,
    r
  );
}
const Si = {
  get: /* @__PURE__ */ In(!1, !1)
}, Ci = {
  get: /* @__PURE__ */ In(!1, !0)
}, Ti = {
  get: /* @__PURE__ */ In(!0, !1)
}, Ai = {
  get: /* @__PURE__ */ In(!0, !0)
};
function es(e, t, n) {
  const o = /* @__PURE__ */ M(n);
  if (o !== n && t.call(e, o)) {
    const s = bo(e);
    Ee(
      `Reactive ${s} contains both the raw and reactive versions of the same object${s === "Map" ? " as keys" : ""}, which can lead to inconsistencies. Avoid differentiating between the raw and reactive versions of an object and only use the reactive version if possible.`
    );
  }
}
const Xs = /* @__PURE__ */ new WeakMap(), Zs = /* @__PURE__ */ new WeakMap(), Qs = /* @__PURE__ */ new WeakMap(), er = /* @__PURE__ */ new WeakMap();
function $i(e) {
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
function Co(e) {
  return /* @__PURE__ */ Ce(e) ? e : Rn(
    e,
    !1,
    yi,
    Si,
    Xs
  );
}
// @__NO_SIDE_EFFECTS__
function Pi(e) {
  return Rn(
    e,
    !1,
    wi,
    Ci,
    Zs
  );
}
// @__NO_SIDE_EFFECTS__
function ro(e) {
  return Rn(
    e,
    !0,
    Oi,
    Ti,
    Qs
  );
}
// @__NO_SIDE_EFFECTS__
function je(e) {
  return Rn(
    e,
    !0,
    Di,
    Ai,
    er
  );
}
function Rn(e, t, n, o, s) {
  if (!B(e))
    return process.env.NODE_ENV !== "production" && Ee(
      `value cannot be made ${t ? "readonly" : "reactive"}: ${String(
        e
      )}`
    ), e;
  if (e.__v_raw && !(t && e.__v_isReactive) || e.__v_skip || !Object.isExtensible(e))
    return e;
  const r = s.get(e);
  if (r)
    return r;
  const i = $i(bo(e));
  if (i === 0)
    return e;
  const l = new Proxy(
    e,
    i === 2 ? o : n
  );
  return s.set(e, l), l;
}
// @__NO_SIDE_EFFECTS__
function Je(e) {
  return /* @__PURE__ */ Ce(e) ? /* @__PURE__ */ Je(e.__v_raw) : !!(e && e.__v_isReactive);
}
// @__NO_SIDE_EFFECTS__
function Ce(e) {
  return !!(e && e.__v_isReadonly);
}
// @__NO_SIDE_EFFECTS__
function de(e) {
  return !!(e && e.__v_isShallow);
}
// @__NO_SIDE_EFFECTS__
function bn(e) {
  return e ? !!e.__v_raw : !1;
}
// @__NO_SIDE_EFFECTS__
function M(e) {
  const t = e && e.__v_raw;
  return t ? /* @__PURE__ */ M(t) : e;
}
function Mi(e) {
  return !I(e, "__v_skip") && Object.isExtensible(e) && Nn(e, "__v_skip", !0), e;
}
const Xe = (e) => B(e) ? /* @__PURE__ */ Co(e) : e, _t = (e) => B(e) ? /* @__PURE__ */ ro(e) : e;
// @__NO_SIDE_EFFECTS__
function ne(e) {
  return e ? e.__v_isRef === !0 : !1;
}
function Ii(e) {
  return /* @__PURE__ */ ne(e) ? e.value : e;
}
const Ri = {
  get: (e, t, n) => t === "__v_raw" ? e : Ii(Reflect.get(e, t, n)),
  set: (e, t, n, o) => {
    const s = e[t];
    return /* @__PURE__ */ ne(s) && !/* @__PURE__ */ ne(n) ? (s.value = n, !0) : Reflect.set(e, t, n, o);
  }
};
function tr(e) {
  return /* @__PURE__ */ Je(e) ? e : new Proxy(e, Ri);
}
class Fi {
  constructor(t, n, o) {
    this.fn = t, this.setter = n, this._value = void 0, this.dep = new Ws(this), this.__v_isRef = !0, this.deps = void 0, this.depsTail = void 0, this.flags = 16, this.globalVersion = Gt - 1, this.next = void 0, this.effect = this, this.__v_isReadonly = !n, this.isSSR = o;
  }
  /**
   * @internal
   */
  notify() {
    if (this.flags |= 16, !(this.flags & 8) && // avoid infinite self recursion
    K !== this)
      return Hs(this, !0), !0;
    process.env.NODE_ENV;
  }
  get value() {
    const t = process.env.NODE_ENV !== "production" ? this.dep.track({
      target: this,
      type: "get",
      key: "value"
    }) : this.dep.track();
    return Ks(this), t && (t.version = this.dep.version), this._value;
  }
  set value(t) {
    this.setter ? this.setter(t) : process.env.NODE_ENV !== "production" && Ee("Write operation failed: computed value is readonly");
  }
}
// @__NO_SIDE_EFFECTS__
function ji(e, t, n = !1) {
  let o, s;
  A(e) ? o = e : (o = e.get, s = e.set);
  const r = new Fi(o, s, n);
  return process.env.NODE_ENV, r;
}
const pn = {}, yn = /* @__PURE__ */ new WeakMap();
let ft;
function Hi(e, t = !1, n = ft) {
  if (n) {
    let o = yn.get(n);
    o || yn.set(n, o = []), o.push(e);
  } else process.env.NODE_ENV !== "production" && !t && Ee(
    "onWatcherCleanup() was called when there was no active watcher to associate with."
  );
}
function Li(e, t, n = k) {
  const { immediate: o, deep: s, once: r, scheduler: i, augmentJob: l, call: f, onStop: d } = n, a = (P) => {
    (n.onWarn || Ee)(
      "Invalid watch source: ",
      P,
      "A watch source can only be a getter/effect function, a ref, a reactive object, or an array of these types."
    );
  }, p = (P) => s ? P : /* @__PURE__ */ de(P) || s === !1 || s === 0 ? We(P, 1) : We(P);
  let g, x, D, S, Y = !1, G = !1;
  if (/* @__PURE__ */ ne(e) ? (x = () => e.value, Y = /* @__PURE__ */ de(e)) : /* @__PURE__ */ Je(e) ? (x = () => p(e), Y = !0) : T(e) ? (G = !0, Y = e.some((P) => /* @__PURE__ */ Je(P) || /* @__PURE__ */ de(P)), x = () => e.map((P) => {
    if (/* @__PURE__ */ ne(P))
      return P.value;
    if (/* @__PURE__ */ Je(P))
      return p(P);
    if (A(P))
      return f ? f(P, 2) : P();
    process.env.NODE_ENV !== "production" && a(P);
  })) : A(e) ? t ? x = f ? () => f(e, 2) : e : x = () => {
    if (D) {
      Ne();
      try {
        D();
      } finally {
        be();
      }
    }
    const P = ft;
    ft = g;
    try {
      return f ? f(e, 3, [S]) : e(S);
    } finally {
      ft = P;
    }
  } : (x = te, process.env.NODE_ENV !== "production" && a(e)), t && s) {
    const P = x, z = s === !0 ? 1 / 0 : s;
    x = () => We(P(), G ? z + 1 : z);
  }
  const q = Rs(), j = () => {
    g.stop(), q && q.active && Eo(q.effects, g);
  };
  let Ae = !1;
  if (r && t) {
    const P = t;
    t = (...z) => {
      Ae = !0;
      try {
        return P(...z);
      } finally {
        j();
      }
    };
  }
  let W = G ? new Array(e.length).fill(pn) : pn;
  const he = (P) => {
    if (!(Ae || !(g.flags & 1) || !g.dirty && !P))
      if (t) {
        const z = g.run();
        if (P || s || Y || (G ? z.some((se, ue) => Ge(se, W[ue])) : Ge(z, W))) {
          const se = ft;
          Ne();
          try {
            D && D(), ft = g;
            const ue = [
              z,
              // pass undefined as the old value when it's changed for the first time
              W === pn ? void 0 : G && W[0] === pn ? [] : W,
              S
            ];
            W = z, f ? f(t, 3, ue) : (
              // @ts-expect-error
              t(...ue)
            );
          } finally {
            ft = se, be();
          }
        }
      } else
        g.run();
  };
  return l && l(he), g = new Fs(x), g.scheduler = i ? () => i(he, !1) : he, S = (P) => Hi(P, !1, g), D = g.onStop = () => {
    const P = yn.get(g);
    if (P) {
      if (f)
        f(P, 4);
      else
        for (const z of P) z();
      yn.delete(g);
    }
  }, d && (g.onStop = () => {
    D(), d();
  }), process.env.NODE_ENV !== "production" && (g.onTrack = n.onTrack, g.onTrigger = n.onTrigger), t ? o ? he(!0) : W = g.run() : i ? i(he.bind(null, !0), !0) : g.run(), j.pause = g.pause.bind(g), j.resume = g.resume.bind(g), j.stop = j, j;
}
function We(e, t = 1 / 0, n) {
  if (t <= 0 || !B(e) || e.__v_skip || (n = n || /* @__PURE__ */ new Map(), (n.get(e) || 0) >= t))
    return e;
  if (n.set(e, t), t--, /* @__PURE__ */ ne(e))
    We(e.value, t, n);
  else if (T(e))
    if (/* @__PURE__ */ Je(e) && !/* @__PURE__ */ Ce(e) && !/* @__PURE__ */ de(e)) {
      const o = /* @__PURE__ */ M(e);
      ee(o, "iterate", Dt);
      for (let s = 0; s < o.length; s++) {
        const r = o[s];
        We(/* @__PURE__ */ ne(r) ? r : Xe(r), t, n);
      }
    } else
      for (let o = 0; o < e.length; o++)
        We(e[o], t, n);
  else if (eo(e) || ot(e))
    e.forEach((o) => {
      We(o, t, n);
    });
  else if (Yr(e)) {
    for (const s in e)
      We(e[s], t, n);
    const o = /* @__PURE__ */ M(e);
    for (const s of Object.getOwnPropertySymbols(o))
      Object.prototype.propertyIsEnumerable.call(o, s) && We(e[s], t, n);
  }
  return e;
}
/**
* @vue/runtime-core v3.5.47
* (c) 2018-present Yuxi (Evan) You and Vue contributors
* @license MIT
**/
const dt = [];
function hn(e) {
  dt.push(e);
}
function gn() {
  dt.pop();
}
let kn = !1;
function y(e, ...t) {
  if (kn) return;
  kn = !0, Ne();
  const n = dt.length ? dt[dt.length - 1].component : null, o = n && n.appContext.config.warnHandler, s = Ui();
  if (o)
    Vt(
      o,
      n,
      11,
      [
        // eslint-disable-next-line no-restricted-syntax
        e + t.map((r) => {
          var i, l;
          return (l = (i = r.toString) == null ? void 0 : i.call(r)) != null ? l : JSON.stringify(r);
        }).join(""),
        n && n.proxy,
        s.map(
          ({ vnode: r }) => `at <${ln(n, r.type)}>`
        ).join(`
`),
        s
      ]
    );
  else {
    const r = [`[Vue warn]: ${e}`, ...t];
    s.length && r.push(`
`, ...Ki(s)), console.warn(...r);
  }
  be(), kn = !1;
}
function Ui() {
  let e = dt[dt.length - 1];
  if (!e)
    return [];
  const t = [];
  for (; e; ) {
    const n = t[0];
    n && n.vnode === e ? n.recurseCount++ : t.push({
      vnode: e,
      recurseCount: 0
    });
    const o = e.component && e.component.parent;
    e = o && o.vnode;
  }
  return t;
}
function Ki(e) {
  const t = [];
  return e.forEach((n, o) => {
    t.push(...o === 0 ? [] : [`
`], ...Bi(n));
  }), t;
}
function Bi({ vnode: e, recurseCount: t }) {
  const n = t > 0 ? `... (${t} recursive calls)` : "", o = e.component ? e.component.parent == null : !1, s = ` at <${ln(
    e.component,
    e.type,
    o
  )}`, r = ">" + n;
  return e.props ? [s, ...Wi(e.props), r] : [s + r];
}
function Wi(e) {
  const t = [], n = Object.keys(e);
  return n.slice(0, 3).forEach((o) => {
    t.push(...nr(o, e[o]));
  }), n.length > 3 && t.push(" ..."), t;
}
function nr(e, t, n) {
  return J(t) ? (t = JSON.stringify(t), n ? t : [`${e}=${t}`]) : typeof t == "number" || typeof t == "boolean" || t == null ? n ? t : [`${e}=${t}`] : /* @__PURE__ */ ne(t) ? (t = nr(e, /* @__PURE__ */ M(t.value), !0), n ? t : [`${e}=Ref<`, t, ">"]) : A(t) ? [`${e}=fn${t.name ? `<${t.name}>` : ""}`] : (t = /* @__PURE__ */ M(t), n ? t : [`${e}=`, t]);
}
const To = {
  sp: "serverPrefetch hook",
  bc: "beforeCreate hook",
  c: "created hook",
  bm: "beforeMount hook",
  m: "mounted hook",
  bu: "beforeUpdate hook",
  u: "updated",
  bum: "beforeUnmount hook",
  um: "unmounted hook",
  a: "activated hook",
  da: "deactivated hook",
  ec: "errorCaptured hook",
  rtc: "renderTracked hook",
  rtg: "renderTriggered hook",
  0: "setup function",
  1: "render function",
  2: "watcher getter",
  3: "watcher callback",
  4: "watcher cleanup function",
  5: "native event handler",
  6: "component event handler",
  7: "vnode hook",
  8: "directive hook",
  9: "transition hook",
  10: "app errorHandler",
  11: "app warnHandler",
  12: "ref function",
  13: "async component loader",
  14: "scheduler flush",
  15: "component update",
  16: "app unmount cleanup function"
};
function Vt(e, t, n, o) {
  try {
    return o ? e(...o) : e();
  } catch (s) {
    nn(s, t, n);
  }
}
function Te(e, t, n, o) {
  if (A(e)) {
    const s = Vt(e, t, n, o);
    return s && No(s) && s.catch((r) => {
      nn(r, t, n, void 0, !0);
    }), s;
  }
  if (T(e)) {
    const s = [];
    for (let r = 0; r < e.length; r++)
      s.push(Te(e[r], t, n, o));
    return s;
  } else process.env.NODE_ENV !== "production" && y(
    `Invalid value type passed to callWithAsyncErrorHandling(): ${typeof e}`
  );
}
function nn(e, t, n, o = !0, s = !1) {
  const r = t ? t.vnode : null, { errorHandler: i, throwUnhandledErrorInProduction: l } = t && t.appContext.config || k;
  if (t) {
    let f = t.parent;
    const d = t.proxy, a = process.env.NODE_ENV !== "production" ? To[n] : `https://vuejs.org/error-reference/#runtime-${n}`;
    for (; f; ) {
      const p = f.ec;
      if (p && !f.isUnmounted && // Async failures may outlive stopped scopes whose unmount effects
      // are deferred or discarded by Suspense.
      (!s || f.scope.active)) {
        for (let g = 0; g < p.length; g++)
          if (p[g](e, d, a) === !1)
            return;
      }
      f = f.parent;
    }
    if (i) {
      Ne(), Vt(i, null, 10, [
        e,
        d,
        a
      ]), be();
      return;
    }
  }
  ki(e, n, r, o, l);
}
function ki(e, t, n, o = !0, s = !1) {
  if (process.env.NODE_ENV !== "production") {
    const r = To[t];
    if (n && hn(n), y(`Unhandled error${r ? ` during execution of ${r}` : ""}`), n && gn(), o)
      throw e;
    console.error(e);
  } else {
    if (s)
      throw e;
    console.error(e);
  }
}
const fe = [];
let De = -1;
const Re = [];
let nt = null, Ot = 0;
const or = /* @__PURE__ */ Promise.resolve();
let On = null;
const qi = 100;
function Gi(e) {
  const t = On || or;
  return e ? t.then(this ? e.bind(this) : e) : t;
}
function Ji(e) {
  let t = De + 1, n = fe.length;
  for (; t < n; ) {
    const o = t + n >>> 1, s = fe[o], r = Yt(s);
    r < e || r === e && s.flags & 2 ? t = o + 1 : n = o;
  }
  return t;
}
function Jt(e) {
  if (!(e.flags & 1)) {
    const t = Yt(e), n = fe[fe.length - 1];
    !n || // fast path when the job id is larger than the tail
    !(e.flags & 2) && t >= Yt(n) ? fe.push(e) : fe.splice(Ji(t), 0, e), e.flags |= 1, sr();
  }
}
function sr() {
  On || (On = or.then(lr));
}
function io(e) {
  if (!T(e))
    nt && e.id === -1 ? nt.splice(Ot + 1, 0, e) : e.flags & 1 || (Re.push(e), e.flags |= 1);
  else
    for (let t = 0; t < e.length; t++)
      Re.push(e[t]);
  sr();
}
function rr(e, t, n, o = De + 1) {
  for (process.env.NODE_ENV !== "production" && (n = n || /* @__PURE__ */ new Map()); o < fe.length; o++) {
    const s = fe[o];
    if (s && s.flags & 2) {
      if (e && s.id !== e.uid || t !== void 0 && !(s.id >= t) || process.env.NODE_ENV !== "production" && Ao(n, s))
        continue;
      fe.splice(o, 1), o = e ? o - 1 : De, s.flags & 4 && (s.flags &= -2), s(), s.flags & 4 || (s.flags &= -2);
    }
  }
}
function ir(e, t, n = 0) {
  if (Re.length) {
    let o = Re, s = 0;
    if (t) {
      o = [];
      for (let i = 0; i < Re.length; i++) {
        const l = Re[i];
        (l.i !== void 0 ? !l.i || l.i.uid < n : t.has(l)) ? Re[s++] = l : o.push(l);
      }
    }
    const r = [...new Set(o)].sort((i, l) => Yt(i) - Yt(l));
    if (Re.length = s, nt) {
      for (let i = 0; i < r.length; i++)
        nt.push(r[i]);
      return;
    }
    for (nt = r, process.env.NODE_ENV !== "production" && (e = e || /* @__PURE__ */ new Map()), Ot = 0; Ot < nt.length; Ot++) {
      const i = nt[Ot];
      process.env.NODE_ENV !== "production" && Ao(e, i) || (i.flags & 4 && (i.flags &= -2), i.flags & 8 || i(), i.flags &= -2);
    }
    nt = null, Ot = 0;
  }
}
let qn = !1;
function Yi(e, t) {
  if (qn) {
    e();
    return;
  }
  const n = t === void 0 ? void 0 : new Set(Re);
  e(), qn = !0;
  try {
    rr(void 0, t), ir(void 0, n, t);
  } finally {
    qn = !1;
  }
}
const Yt = (e) => e.id == null ? e.flags & 2 ? -1 : 1 / 0 : e.id;
function lr(e) {
  process.env.NODE_ENV !== "production" && (e = e || /* @__PURE__ */ new Map());
  const t = process.env.NODE_ENV !== "production" ? (n) => Ao(e, n) : te;
  try {
    for (De = 0; De < fe.length; De++) {
      const n = fe[De];
      if (n && !(n.flags & 8)) {
        if (process.env.NODE_ENV !== "production" && t(n))
          continue;
        n.flags & 4 && (n.flags &= -2), Vt(
          n,
          n.i,
          n.i ? 15 : 14
        ), n.flags & 4 || (n.flags &= -2);
      }
    }
  } finally {
    for (; De < fe.length; De++) {
      const n = fe[De];
      n && (n.flags &= -2);
    }
    De = -1, fe.length = 0, ir(e), On = null, (fe.length || Re.length) && lr(e);
  }
}
function Ao(e, t) {
  const n = e.get(t) || 0;
  if (n > qi) {
    const o = t.i, s = o && Br(o.type);
    return nn(
      `Maximum recursive updates exceeded${s ? ` in component <${s}>` : ""}. This means you have a reactive effect that is mutating its own dependencies and thus recursively triggering itself. Possible sources include component template, render function, updated hook or watcher source function.`,
      null,
      10
    ), !0;
  }
  return e.set(t, n + 1), !1;
}
let ge = !1;
const ts = (e) => {
  try {
    return ge;
  } finally {
    ge = e;
  }
}, ut = /* @__PURE__ */ new Map();
process.env.NODE_ENV !== "production" && (tn().__VUE_HMR_RUNTIME__ = {
  createRecord: Gn(cr),
  rerender: Gn(Zi),
  reload: Gn(Qi)
});
const vt = /* @__PURE__ */ new Map();
function zi(e) {
  const t = e.type.__hmrId;
  let n = vt.get(t);
  n || (cr(t, e.type), n = vt.get(t)), n.instances.add(e);
}
function Xi(e) {
  vt.get(e.type.__hmrId).instances.delete(e);
}
function cr(e, t) {
  return vt.has(e) ? !1 : (vt.set(e, {
    initialDef: wn(t),
    instances: /* @__PURE__ */ new Set()
  }), !0);
}
function wn(e) {
  return Wr(e) ? e.__vccOpts : e;
}
function Zi(e, t) {
  const n = vt.get(e);
  n && (n.initialDef.render = t, [...n.instances].forEach((o) => {
    t && (o.render = t, wn(o.type).render = t), o.renderCache = [], ge = !0, o.job.flags & 8 || o.update(), ge = !1;
  }));
}
function Qi(e, t) {
  const n = vt.get(e);
  if (!n) return;
  t = wn(t), ns(n.initialDef, t);
  const o = [...n.instances];
  for (let s = 0; s < o.length; s++) {
    const r = o[s], i = wn(r.type);
    let l = ut.get(i);
    if (l || (i !== n.initialDef && ns(i, t), ut.set(i, l = /* @__PURE__ */ new Set())), l.add(r), r.appContext.propsCache.delete(r.type), r.appContext.emitsCache.delete(r.type), r.appContext.optionsCache.delete(r.type), r.ceReload)
      l.add(r), r.ceReload(t.styles), l.delete(r);
    else if (r.parent) {
      const f = () => {
        if (!r.scope.active) return;
        const d = r.asyncDep && !r.asyncResolved ? r : Fo(r.parent);
        if (d) {
          d.asyncDep.catch(te).then(() => {
            r.scope.active && (d.asyncResolved || !d.scope.active) && Jt(f);
          });
          return;
        }
        l = ut.get(i), l || ut.set(i, l = /* @__PURE__ */ new Set()), l.add(r), ge = !0;
        try {
          r.parent.update();
        } finally {
          ge = !1, l.delete(r), io(() => ut.clear());
        }
      };
      Jt(f);
    } else r.appContext.reload ? r.appContext.reload() : typeof window < "u" ? window.location.reload() : console.warn(
      "[HMR] Root or manually mounted instance modified. Full reload required."
    );
    r.root.ce && r !== r.root && r.root.ce._removeChildStyle(i);
  }
  io(() => {
    ut.clear();
  });
}
function ns(e, t) {
  X(e, t);
  for (const n in e)
    n !== "__file" && !(n in t) && delete e[n];
}
function Gn(e) {
  return (t, n) => {
    try {
      return e(t, n);
    } catch (o) {
      console.error(o), console.warn(
        "[HMR] Something went wrong during Vue component hot-reload. Full reload required."
      );
    }
  };
}
let Ve, Rt = [], lo = !1;
function on(e, ...t) {
  Ve ? Ve.emit(e, ...t) : lo || Rt.push({ event: e, args: t });
}
function $o(e, t) {
  var n, o;
  Ve = e, Ve ? (Ve.enabled = !0, Rt.forEach(({ event: s, args: r }) => Ve.emit(s, ...r)), Rt = []) : /* handle late devtools injection - only do this if we are in an actual */ /* browser environment to avoid the timer handle stalling test runner exit */ /* (#4815) */ typeof window < "u" && // some envs mock window but not fully
  window.HTMLElement && // also exclude jsdom
  // eslint-disable-next-line no-restricted-syntax
  !((o = (n = window.navigator) == null ? void 0 : n.userAgent) != null && o.includes("jsdom")) ? ((t.__VUE_DEVTOOLS_HOOK_REPLAY__ = t.__VUE_DEVTOOLS_HOOK_REPLAY__ || []).push((r) => {
    $o(r, t);
  }), setTimeout(() => {
    Ve || (t.__VUE_DEVTOOLS_HOOK_REPLAY__ = null, lo = !0, Rt = []);
  }, 3e3)) : (lo = !0, Rt = []);
}
function el(e, t) {
  on("app:init", e, t, {
    Fragment: ve,
    Text: sn,
    Comment: ye,
    Static: vn
  });
}
function tl(e) {
  on("app:unmount", e);
}
const nl = /* @__PURE__ */ Po(
  "component:added"
  /* COMPONENT_ADDED */
), fr = /* @__PURE__ */ Po(
  "component:updated"
  /* COMPONENT_UPDATED */
), ol = /* @__PURE__ */ Po(
  "component:removed"
  /* COMPONENT_REMOVED */
), sl = (e) => {
  Ve && typeof Ve.cleanupBuffer == "function" && // remove the component if it wasn't buffered
  !Ve.cleanupBuffer(e) && ol(e);
};
// @__NO_SIDE_EFFECTS__
function Po(e) {
  return (t) => {
    on(
      e,
      t.appContext.app,
      t.uid,
      t.parent ? t.parent.uid : void 0,
      t
    );
  };
}
const rl = /* @__PURE__ */ ur(
  "perf:start"
  /* PERFORMANCE_START */
), il = /* @__PURE__ */ ur(
  "perf:end"
  /* PERFORMANCE_END */
);
function ur(e) {
  return (t, n, o) => {
    on(e, t.appContext.app, t.uid, t, n, o);
  };
}
function ll(e, t, n) {
  on(
    "component:emit",
    e.appContext.app,
    e,
    t,
    n
  );
}
let me = null, ar = null;
function Dn(e) {
  const t = me;
  return me = e, ar = e && e.type.__scopeId || null, t;
}
function cl(e, t = me, n) {
  if (!t || e._n)
    return e;
  const o = (...s) => {
    o._d && _s(-1);
    const r = Dn(t), i = gt.length;
    let l;
    try {
      l = e(...s);
    } finally {
      for (let f = gt.length; f > i; f--) Mr();
      Dn(r), o._d && _s(1);
    }
    return process.env.NODE_ENV !== "production" && fr(t), l;
  };
  return o._n = !0, o._c = !0, o._d = !0, o;
}
function pr(e) {
  zr(e) && y("Do not use built-in directive ids as custom directive id: " + e);
}
function it(e, t, n, o) {
  let s = e;
  if (o === "beforeMount")
    e._mount = e;
  else if (o === "beforeUpdate") {
    const l = t && t._mount;
    l && (l._latest = e, e._mount = l);
  } else if (o === "mounted") {
    const l = e._latest;
    e._mount = e._latest = void 0, l && (s = l, l._mount = void 0);
  }
  const r = s.dirs, i = t && t.dirs;
  for (let l = 0; l < r.length; l++) {
    let f = r[l];
    i ? f.oldValue = i[l].value : o === "mounted" && f.oldValue !== void 0 && (f = X({}, f, { oldValue: void 0 }));
    let d = f.dir[o];
    d && (Ne(), Te(d, n, 8, [
      e.el,
      f,
      s,
      t
    ]), be());
  }
}
function fl(e, t) {
  if (process.env.NODE_ENV !== "production" && (!oe || oe.isMounted) && y("provide() can only be used inside setup()."), oe) {
    let n = oe.provides;
    const o = oe.parent && oe.parent.provides;
    o === n && (n = oe.provides = Object.create(o)), n[e] = t;
  }
}
function mn(e, t, n = !1) {
  const o = Lr();
  if (o || wt) {
    let s = wt ? wt._context.provides : o ? o.parent == null || o.ce ? o.vnode.appContext && o.vnode.appContext.provides : o.parent.provides : void 0;
    if (s && e in s)
      return s[e];
    if (arguments.length > 1)
      return n && A(t) ? t.call(o && o.proxy) : t;
    process.env.NODE_ENV !== "production" && y(`injection "${String(e)}" not found.`);
  } else process.env.NODE_ENV !== "production" && y("inject() can only be used inside setup() or functional components.");
}
const ul = /* @__PURE__ */ Symbol.for("v-scx"), al = () => {
  {
    const e = mn(ul);
    return e || process.env.NODE_ENV !== "production" && y(
      "Server rendering context not provided. Make sure to only call useSSRContext() conditionally in the server build."
    ), e;
  }
};
function Jn(e, t, n) {
  return process.env.NODE_ENV !== "production" && !A(t) && y(
    "`watch(fn, options?)` signature has been moved to a separate API. Use `watchEffect(fn, options?)` instead. `watch` now only supports `watch(source, cb, options?) signature."
  ), dr(e, t, n);
}
function dr(e, t, n = k) {
  const { immediate: o, deep: s, flush: r, once: i } = n;
  process.env.NODE_ENV !== "production" && !t && (o !== void 0 && y(
    'watch() "immediate" option is only respected when using the watch(source, callback, options?) signature.'
  ), s !== void 0 && y(
    'watch() "deep" option is only respected when using the watch(source, callback, options?) signature.'
  ), i !== void 0 && y(
    'watch() "once" option is only respected when using the watch(source, callback, options?) signature.'
  ));
  const l = X({}, n);
  process.env.NODE_ENV !== "production" && (l.onWarn = y);
  const f = t && o || !t && r !== "post";
  let d;
  if (Qt) {
    if (r === "sync") {
      const D = al();
      d = D.__watcherHandles || (D.__watcherHandles = []);
    } else if (!f) {
      const D = () => {
      };
      return D.stop = te, D.resume = te, D.pause = te, D;
    }
  }
  let a = oe, p;
  if (a && Rs() !== a.scope)
    if (a.scope.active) {
      const D = a.scope.run(() => new Is());
      D.run(
        () => gi(
          () => (
            // deferred: the watchers this unmount stops still report to the owner
            Promise.resolve().then(() => {
              a = null, p && (p.i = null);
            })
          )
        )
      ), l.onStop = () => D.stop();
    } else
      a = null;
  l.call = (D, S, Y) => Te(D, a, S, Y);
  let g = !1;
  r === "post" ? l.scheduler = (D) => {
    D.i = a, ce(D, a && a.suspense);
  } : r !== "sync" && (g = !0, l.scheduler = (D, S) => {
    S ? D() : Jt(D);
  }), l.augmentJob = (D) => {
    p = D, t && (D.flags |= 4), g && (D.flags |= 2, a && (D.id = a.uid, D.i = a));
  };
  const x = Li(e, t, l);
  return Qt && (d ? d.push(x) : f && x()), x;
}
function pl(e, t, n) {
  const o = this.proxy, s = J(e) ? e.includes(".") ? hr(o, e) : () => o[e] : e.bind(o, o);
  let r;
  A(t) ? r = t : (r = t.handler, n = t);
  const i = rn(this), l = dr(s, r.bind(o), n);
  return i(), l;
}
function hr(e, t) {
  const n = t.split(".");
  return () => {
    let o = e;
    for (let s = 0; s < n.length && o; s++)
      o = o[n[s]];
    return o;
  };
}
const dl = /* @__PURE__ */ Symbol("_vte"), Fn = (e) => e.__isTeleport, Yn = /* @__PURE__ */ Symbol("_leaveCb");
function hl(e) {
  let t = e[0];
  if (e.length > 1) {
    let n = !1;
    for (const o of e)
      if (o.type !== ye) {
        if (process.env.NODE_ENV !== "production" && n) {
          y(
            "<transition> can only be used on a single element or component. Use <transition-group> for lists."
          );
          break;
        }
        if (t = o, n = !0, process.env.NODE_ENV === "production") break;
      }
  }
  return t;
}
function gr(e) {
  if (!jn(e))
    return Fn(e.type) && e.children ? hl(e.children) : e;
  if (e.component)
    return e.component.subTree;
  const { shapeFlag: t, children: n } = e;
  if (n) {
    if (t & 16)
      return n[0];
    if (t & 32 && A(n.default))
      return n.default();
  }
}
function Kt(e, t) {
  if (e.shapeFlag & 6 && e.component) {
    e.transition = t;
    const n = e.component.subTree;
    Kt(
      Fn(n.type) && gr(n) || n,
      t
    );
  } else if (e.shapeFlag & 128) {
    const n = e.suspense;
    if (n) {
      const o = n.isHydrating ? n.pendingBranch : n.activeBranch;
      o && Kt(o, t.clone(o));
    } else
      e.ssContent.transition = t.clone(e.ssContent), e.ssFallback.transition = t.clone(e.ssFallback);
  } else if (e.transition = t, e.type === ve && T(e.children)) {
    const n = St(e.children, !1);
    n && Kt(n, t);
  }
}
function co(e) {
  if (e.component)
    return co(e.component.subTree);
  if (e.type === ve) {
    const t = T(e.children) && St(e.children, !1);
    return t ? co(t) : void 0;
  }
  if (e.type !== ye)
    return e;
}
function mr(e) {
  e.ids = [e.ids[0] + e.ids[2]++ + "-", 0, 0];
}
const os = /* @__PURE__ */ new WeakSet();
function ss(e, t) {
  let n;
  return !!((n = Object.getOwnPropertyDescriptor(e, t)) && !n.configurable);
}
const xn = /* @__PURE__ */ new WeakMap();
function Bt(e, t, n, o, s = !1) {
  if (T(e)) {
    e.forEach(
      (S, Y) => Bt(
        S,
        t && (T(t) ? t[Y] : t),
        n,
        o,
        s
      )
    );
    return;
  }
  if (Wt(o) && !s) {
    o.shapeFlag & 512 && o.type.__asyncResolved && o.component.subTree.component && Bt(e, t, n, o.component.subTree);
    return;
  }
  const r = o.shapeFlag & 4 ? jo(o.component) : o.el, i = s ? null : r, { i: l, r: f } = e;
  if (process.env.NODE_ENV !== "production" && !l) {
    y(
      "Missing ref owner context. ref cannot be used on hoisted vnodes. A vnode with ref must be created inside the render function."
    );
    return;
  }
  const d = t && t.r, a = l.refs === k ? l.refs = {} : l.refs, p = l.setupState, g = /* @__PURE__ */ M(p), x = p === k ? Ps : (S) => process.env.NODE_ENV !== "production" && (I(g, S) && !/* @__PURE__ */ ne(g[S]) && y(
    `Template ref "${S}" used on a non-ref value. It will not work in the production build.`
  ), os.has(g[S])) || ss(a, S) ? !1 : I(g, S), D = (S, Y) => !(process.env.NODE_ENV !== "production" && os.has(S) || Y && ss(a, Y));
  if (d != null && d !== f) {
    if (rs(t), J(d))
      a[d] = null, x(d) && (p[d] = null);
    else if (/* @__PURE__ */ ne(d)) {
      const S = t;
      D(d, S.k) && (d.value = null), S.k && (a[S.k] = null);
    }
  }
  if (A(f))
    Vt(f, l, 12, [i, a]);
  else {
    const S = J(f), Y = /* @__PURE__ */ ne(f);
    if (S || Y) {
      const G = () => {
        if (e.f) {
          const q = S ? x(f) ? p[f] : a[f] : D(f) || !e.k ? f.value : a[e.k];
          if (s)
            T(q) && Eo(q, r);
          else if (T(q))
            q.includes(r) || q.push(r);
          else if (S)
            a[f] = [r], x(f) && (p[f] = a[f]);
          else {
            const j = [r];
            D(f, e.k) && (f.value = j), e.k && (a[e.k] = j);
          }
        } else S ? (a[f] = i, x(f) && (p[f] = i)) : Y ? (D(f, e.k) && (f.value = i), e.k && (a[e.k] = i)) : process.env.NODE_ENV !== "production" && y("Invalid template ref type:", f, `(${typeof f})`);
      };
      if (i) {
        const q = () => {
          G(), xn.delete(e);
        };
        q.id = -1, xn.set(e, q), ce(q, n);
      } else
        rs(e), G();
    } else process.env.NODE_ENV !== "production" && y("Invalid template ref type:", f, `(${typeof f})`);
  }
}
function rs(e) {
  const t = xn.get(e);
  t && (t.flags |= 8, xn.delete(e));
}
tn().requestIdleCallback;
tn().cancelIdleCallback;
const Wt = (e) => !!e.type.__asyncLoader, jn = (e) => e.type.__isKeepAlive;
function gl(e, t) {
  _r(e, "a", t);
}
function ml(e, t) {
  _r(e, "da", t);
}
function _r(e, t, n = oe) {
  const o = e.__wdc || (e.__wdc = () => {
    let s = n;
    for (; s; ) {
      if (s.isDeactivated)
        return;
      s = s.parent;
    }
    return e();
  });
  if (zt(t, o, n), n) {
    let s = n.parent;
    for (; s && s.parent; )
      jn(s.parent.vnode) && _l(o, t, n, s), s = s.parent;
  }
}
function _l(e, t, n, o) {
  const s = zt(
    t,
    e,
    o,
    !0
    /* prepend */
  ), r = zt(
    "um",
    () => Eo(o[t], s),
    n
  );
  r.flags = 16;
}
function zt(e, t, n = oe, o = !1) {
  if (n) {
    const s = n[e] || (n[e] = []), r = t.__weh || (t.__weh = (...i) => {
      Ne();
      const l = rn(n), f = Te(t, n, e, i);
      return l(), be(), f;
    });
    return o ? s.unshift(r) : s.push(r), r;
  } else if (process.env.NODE_ENV !== "production") {
    const s = ct(To[e].replace(/ hook$/, ""));
    y(
      `${s} is called when there is no active component instance to be associated with. Lifecycle injection APIs can only be used during execution of setup(). If you are using async setup(), make sure to register lifecycle hooks before the first await statement.`
    );
  }
}
const Qe = (e) => (t, n = oe) => {
  (!Qt || e === "sp") && zt(e, (...o) => t(...o), n);
}, vl = Qe("bm"), El = Qe("m"), Nl = Qe(
  "bu"
), bl = Qe("u"), yl = Qe(
  "bum"
), Ol = Qe("um"), wl = Qe(
  "sp"
), Dl = Qe("rtg"), xl = Qe("rtc");
function Vl(e, t = oe) {
  zt("ec", e, t);
}
const Sl = /* @__PURE__ */ Symbol.for("v-ndc"), fo = (e) => e ? Ur(e) ? jo(e) : fo(e.parent) : null, Cl = (e) => {
  let t = !1;
  for (; ; ) {
    if (e.patchFlag > 0 && e.patchFlag & 2048) {
      const s = St(e.children);
      if (!s)
        return;
      e = s, t = !0;
      continue;
    }
    const n = e.component;
    if (n && n.subTree) {
      e = n.subTree;
      continue;
    }
    const o = e.suspense;
    if (o && o.activeBranch) {
      e = o.activeBranch;
      continue;
    }
    return t ? e.el : void 0;
  }
}, Tl = (e) => {
  const t = e.subTree && Cl(e.subTree);
  return t === void 0 ? e.vnode.el : t;
}, ht = (
  // Move PURE marker to new line to workaround compiler discarding it
  // due to type annotation
  /* @__PURE__ */ X(/* @__PURE__ */ Object.create(null), {
    $: (e) => e,
    $el: (e) => process.env.NODE_ENV !== "production" ? Tl(e) : e.vnode.el,
    $data: (e) => e.data,
    $props: (e) => process.env.NODE_ENV !== "production" ? /* @__PURE__ */ je(e.props) : e.props,
    $attrs: (e) => process.env.NODE_ENV !== "production" ? /* @__PURE__ */ je(e.attrs) : e.attrs,
    $slots: (e) => process.env.NODE_ENV !== "production" ? /* @__PURE__ */ je(e.slots) : e.slots,
    $refs: (e) => process.env.NODE_ENV !== "production" ? /* @__PURE__ */ je(e.refs) : e.refs,
    $parent: (e) => fo(e.parent),
    $root: (e) => fo(e.root),
    $host: (e) => e.ce,
    $emit: (e) => e.emit,
    $options: (e) => Nr(e),
    $forceUpdate: (e) => e.f || (e.f = () => {
      Jt(e.update);
    }),
    $nextTick: (e) => e.n || (e.n = Gi.bind(e.proxy)),
    $watch: (e) => pl.bind(e)
  })
), Mo = (e) => e === "_" || e === "$", zn = (e, t) => e !== k && !e.__isScriptSetup && I(e, t), vr = {
  get({ _: e }, t) {
    if (t === "__v_skip")
      return !0;
    const { ctx: n, setupState: o, data: s, props: r, accessCache: i, type: l, appContext: f } = e;
    if (process.env.NODE_ENV !== "production" && t === "__isVue")
      return !0;
    if (t[0] !== "$") {
      const g = i[t];
      if (g !== void 0)
        switch (g) {
          case 1:
            return o[t];
          case 2:
            return s[t];
          case 4:
            return n[t];
          case 3:
            return r[t];
        }
      else {
        if (zn(o, t))
          return i[t] = 1, o[t];
        if (s !== k && I(s, t))
          return i[t] = 2, s[t];
        if (I(r, t))
          return i[t] = 3, r[t];
        if (n !== k && I(n, t))
          return i[t] = 4, n[t];
        uo && (i[t] = 0);
      }
    }
    const d = ht[t];
    let a, p;
    if (d)
      return t === "$attrs" ? (ee(e.attrs, "get", ""), process.env.NODE_ENV !== "production" && Sn()) : process.env.NODE_ENV !== "production" && t === "$slots" && ee(e, "get", t), d(e);
    if (
      // css module (injected by vue-loader)
      (a = l.__cssModules) && (a = a[t])
    )
      return a;
    if (n !== k && I(n, t))
      return i[t] = 4, n[t];
    if (
      // global properties
      p = f.config.globalProperties, I(p, t)
    )
      return p[t];
    process.env.NODE_ENV !== "production" && me && (!J(t) || // #1091 avoid internal isRef/isVNode checks on component instance leading
    // to infinite warning loop
    t.indexOf("__v") !== 0) && (s !== k && Mo(t[0]) && I(s, t) ? y(
      `Property ${JSON.stringify(
        t
      )} must be accessed via $data because it starts with a reserved character ("$" or "_") and is not proxied on the render context.`
    ) : e === me && y(
      `Property ${JSON.stringify(t)} was accessed during render but is not defined on instance.`
    ));
  },
  set({ _: e }, t, n) {
    const { data: o, setupState: s, ctx: r } = e;
    return zn(s, t) ? (s[t] = n, !0) : process.env.NODE_ENV !== "production" && s.__isScriptSetup && I(s, t) ? (y(`Cannot mutate <script setup> binding "${t}" from Options API.`), !1) : o !== k && I(o, t) ? (o[t] = n, !0) : I(e.props, t) ? (process.env.NODE_ENV !== "production" && y(`Attempting to mutate prop "${t}". Props are readonly.`), !1) : t[0] === "$" && t.slice(1) in e ? (process.env.NODE_ENV !== "production" && y(
      `Attempting to mutate public property "${t}". Properties starting with $ are reserved and readonly.`
    ), !1) : (process.env.NODE_ENV !== "production" && t in e.appContext.config.globalProperties ? Object.defineProperty(r, t, {
      enumerable: !0,
      configurable: !0,
      value: n
    }) : r[t] = n, !0);
  },
  has({
    _: { data: e, setupState: t, accessCache: n, ctx: o, appContext: s, props: r, type: i }
  }, l) {
    let f;
    return !!(n[l] || e !== k && l[0] !== "$" && I(e, l) || zn(t, l) || I(r, l) || I(o, l) || I(ht, l) || I(s.config.globalProperties, l) || (f = i.__cssModules) && f[l]);
  },
  defineProperty(e, t, n) {
    return n.get != null ? e._.accessCache[t] = 0 : I(n, "value") && this.set(e, t, n.value, null), Reflect.defineProperty(e, t, n);
  }
};
process.env.NODE_ENV !== "production" && (vr.ownKeys = (e) => (y(
  "Avoid app logic that relies on enumerating keys on a component instance. The keys will be empty in production mode to avoid performance overhead."
), Reflect.ownKeys(e)));
function Al(e) {
  const t = {};
  return Object.defineProperty(t, "_", {
    configurable: !0,
    enumerable: !1,
    get: () => e
  }), Object.keys(ht).forEach((n) => {
    Object.defineProperty(t, n, {
      configurable: !0,
      enumerable: !1,
      get: () => ht[n](e),
      // intercepted by the proxy so no need for implementation,
      // but needed to prevent set errors
      set: te
    });
  }), t;
}
function $l(e) {
  const {
    ctx: t,
    propsOptions: [n]
  } = e;
  n && Object.keys(n).forEach((o) => {
    Object.defineProperty(t, o, {
      enumerable: !0,
      configurable: !0,
      get: () => e.props[o],
      set: te
    });
  });
}
function Pl(e) {
  const { ctx: t, setupState: n } = e;
  Object.keys(/* @__PURE__ */ M(n)).forEach((o) => {
    if (!n.__isScriptSetup) {
      if (Mo(o[0])) {
        y(
          `setup() return property ${JSON.stringify(
            o
          )} should not start with "$" or "_" which are reserved prefixes for Vue internals.`
        );
        return;
      }
      Object.defineProperty(t, o, {
        enumerable: !0,
        configurable: !0,
        get: () => n[o],
        set: te
      });
    }
  });
}
function is(e) {
  return T(e) ? e.reduce(
    (t, n) => (t[n] = null, t),
    {}
  ) : e;
}
function Ml() {
  const e = /* @__PURE__ */ Object.create(null);
  return (t, n) => {
    e[n] ? y(`${t} property "${n}" is already defined in ${e[n]}.`) : e[n] = t;
  };
}
let uo = !0;
function Il(e) {
  const t = Nr(e), n = e.proxy, o = e.ctx;
  uo = !1, t.beforeCreate && ls(t.beforeCreate, e, "bc");
  const {
    // state
    data: s,
    computed: r,
    methods: i,
    watch: l,
    provide: f,
    inject: d,
    // lifecycle
    created: a,
    beforeMount: p,
    mounted: g,
    beforeUpdate: x,
    updated: D,
    activated: S,
    deactivated: Y,
    beforeDestroy: G,
    beforeUnmount: q,
    destroyed: j,
    unmounted: Ae,
    render: W,
    renderTracked: he,
    renderTriggered: P,
    errorCaptured: z,
    serverPrefetch: se,
    // public API
    expose: ue,
    inheritAttrs: et,
    // assets
    components: Oe,
    directives: cn,
    filters: Ho
  } = t, tt = process.env.NODE_ENV !== "production" ? Ml() : null;
  if (process.env.NODE_ENV !== "production") {
    const [F] = e.propsOptions;
    if (F)
      for (const R in F)
        tt("Props", R);
  }
  if (d && Rl(d, o, tt), i)
    for (const F in i) {
      const R = i[F];
      A(R) ? (process.env.NODE_ENV !== "production" ? Object.defineProperty(o, F, {
        value: R.bind(n),
        configurable: !0,
        enumerable: !0,
        writable: !0
      }) : o[F] = R.bind(n), process.env.NODE_ENV !== "production" && tt("Methods", F)) : process.env.NODE_ENV !== "production" && y(
        `Method "${F}" has type "${typeof R}" in the component definition. Did you reference the function correctly?`
      );
    }
  if (s) {
    process.env.NODE_ENV !== "production" && !A(s) && y(
      "The data option must be a function. Plain object usage is no longer supported."
    );
    const F = s.call(n, n);
    if (process.env.NODE_ENV !== "production" && No(F) && y(
      "data() returned a Promise - note data() cannot be async; If you intend to perform data fetching before component renders, use async setup() + <Suspense>."
    ), !B(F))
      process.env.NODE_ENV !== "production" && y("data() should return an object.");
    else if (e.data = /* @__PURE__ */ Co(F), process.env.NODE_ENV !== "production")
      for (const R in F)
        tt("Data", R), Mo(R[0]) || Object.defineProperty(o, R, {
          configurable: !0,
          enumerable: !0,
          get: () => F[R],
          set: te
        });
  }
  if (uo = !0, r)
    for (const F in r) {
      const R = r[F], $e = A(R) ? R.bind(n, n) : A(R.get) ? R.get.bind(n, n) : te;
      process.env.NODE_ENV !== "production" && $e === te && y(`Computed property "${F}" has no getter.`);
      const Un = !A(R) && A(R.set) ? R.set.bind(n) : process.env.NODE_ENV !== "production" ? () => {
        y(
          `Write operation failed: computed property "${F}" is readonly.`
        );
      } : te, Ct = Mc({
        get: $e,
        set: Un
      });
      Object.defineProperty(o, F, {
        enumerable: !0,
        configurable: !0,
        get: () => Ct.value,
        set: (Et) => Ct.value = Et
      }), process.env.NODE_ENV !== "production" && tt("Computed", F);
    }
  if (l)
    for (const F in l)
      Er(l[F], o, n, F);
  if (f) {
    const F = A(f) ? f.call(n) : f;
    Reflect.ownKeys(F).forEach((R) => {
      fl(R, F[R]);
    });
  }
  a && ls(a, e, "c");
  function ae(F, R) {
    T(R) ? R.forEach(($e) => F($e.bind(n))) : R && F(R.bind(n));
  }
  if (ae(vl, p), ae(El, g), ae(Nl, x), ae(bl, D), ae(gl, S), ae(ml, Y), ae(Vl, z), ae(xl, he), ae(Dl, P), ae(yl, q), ae(Ol, Ae), ae(wl, se), T(ue))
    if (ue.length) {
      const F = e.exposed || (e.exposed = {});
      ue.forEach((R) => {
        Object.defineProperty(F, R, {
          get: () => n[R],
          set: ($e) => n[R] = $e,
          enumerable: !0
        });
      });
    } else e.exposed || (e.exposed = {});
  W && e.render === te && (e.render = W), et != null && (e.inheritAttrs = et), Oe && (e.components = Oe), cn && (e.directives = cn), se && mr(e);
}
function Rl(e, t, n = te) {
  T(e) && (e = ao(e));
  for (const o in e) {
    const s = e[o];
    let r;
    B(s) ? "default" in s ? r = mn(
      s.from || o,
      s.default,
      !0
    ) : r = mn(s.from || o) : r = mn(s), /* @__PURE__ */ ne(r) ? Object.defineProperty(t, o, {
      enumerable: !0,
      configurable: !0,
      get: () => r.value,
      set: (i) => r.value = i
    }) : t[o] = r, process.env.NODE_ENV !== "production" && n("Inject", o);
  }
}
function ls(e, t, n) {
  Te(
    T(e) ? e.map((o) => o.bind(t.proxy)) : e.bind(t.proxy),
    t,
    n
  );
}
function Er(e, t, n, o) {
  let s = o.includes(".") ? hr(n, o) : () => n[o];
  if (J(e)) {
    const r = t[e];
    A(r) ? Jn(s, r) : process.env.NODE_ENV !== "production" && y(`Invalid watch handler specified by key "${e}"`, r);
  } else if (A(e))
    Jn(s, e.bind(n));
  else if (B(e))
    if (T(e))
      e.forEach((r) => Er(r, t, n, o));
    else {
      const r = A(e.handler) ? e.handler.bind(n) : t[e.handler];
      A(r) ? Jn(s, r, e) : process.env.NODE_ENV !== "production" && y(`Invalid watch handler specified by key "${e.handler}"`, r);
    }
  else process.env.NODE_ENV !== "production" && y(`Invalid watch option: "${o}"`, e);
}
function Nr(e) {
  const t = e.type, { mixins: n, extends: o } = t, {
    mixins: s,
    optionsCache: r,
    config: { optionMergeStrategies: i }
  } = e.appContext, l = r.get(t);
  let f;
  return l ? f = l : !s.length && !n && !o ? f = t : (f = {}, s.length && s.forEach(
    (d) => Vn(f, d, i, !0)
  ), Vn(f, t, i)), B(t) && r.set(t, f), f;
}
function Vn(e, t, n, o = !1) {
  const { mixins: s, extends: r } = t;
  r && Vn(e, r, n, !0), s && s.forEach(
    (i) => Vn(e, i, n, !0)
  );
  for (const i in t)
    if (o && i === "expose")
      process.env.NODE_ENV !== "production" && y(
        '"expose" option is ignored when declared in mixins or extends. It should only be declared in the base component itself.'
      );
    else {
      const l = Fl[i] || n && n[i];
      e[i] = l ? l(e[i], t[i]) : t[i];
    }
  return e;
}
const Fl = {
  data: cs,
  props: fs,
  emits: fs,
  // objects
  methods: Ft,
  computed: Ft,
  // lifecycle
  beforeCreate: le,
  created: le,
  beforeMount: le,
  mounted: le,
  beforeUpdate: le,
  updated: le,
  beforeDestroy: le,
  beforeUnmount: le,
  destroyed: le,
  unmounted: le,
  activated: le,
  deactivated: le,
  errorCaptured: le,
  serverPrefetch: le,
  // assets
  components: Ft,
  directives: Ft,
  // watch
  watch: Hl,
  // provide / inject
  provide: cs,
  inject: jl
};
function cs(e, t) {
  return t ? e ? function() {
    return X(
      A(e) ? e.call(this, this) : e,
      A(t) ? t.call(this, this) : t
    );
  } : t : e;
}
function jl(e, t) {
  return Ft(ao(e), ao(t));
}
function ao(e) {
  if (T(e)) {
    const t = {};
    for (let n = 0; n < e.length; n++)
      t[e[n]] = e[n];
    return t;
  }
  return e;
}
function le(e, t) {
  return e ? [...new Set([].concat(e, t))] : t;
}
function Ft(e, t) {
  return e ? X(/* @__PURE__ */ Object.create(null), e, t) : t;
}
function fs(e, t) {
  return e ? T(e) && T(t) ? [.../* @__PURE__ */ new Set([...e, ...t])] : X(
    /* @__PURE__ */ Object.create(null),
    is(e),
    is(t ?? {})
  ) : t;
}
function Hl(e, t) {
  if (!e) return t;
  if (!t) return e;
  const n = X(/* @__PURE__ */ Object.create(null), e);
  for (const o in t)
    n[o] = le(e[o], t[o]);
  return n;
}
function br() {
  return {
    app: null,
    config: {
      isNativeTag: Ps,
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
let Ll = 0;
function Ul(e, t) {
  return function(o, s = null) {
    A(o) || (o = X({}, o)), s != null && !B(s) && (process.env.NODE_ENV !== "production" && y("root props passed to app.mount() must be an object."), s = null);
    const r = br(), i = /* @__PURE__ */ new WeakSet(), l = [];
    let f = !1;
    const d = r.app = {
      _uid: Ll++,
      _component: o,
      _props: s,
      _container: null,
      _context: r,
      _instance: null,
      version: bs,
      get config() {
        return r.config;
      },
      set config(a) {
        process.env.NODE_ENV !== "production" && y(
          "app.config cannot be replaced. Modify individual options instead."
        );
      },
      use(a, ...p) {
        return i.has(a) ? process.env.NODE_ENV !== "production" && y("Plugin has already been applied to target app.") : a && A(a.install) ? (i.add(a), a.install(d, ...p)) : A(a) ? (i.add(a), a(d, ...p)) : process.env.NODE_ENV !== "production" && y(
          'A plugin must either be a function or an object with an "install" function.'
        ), d;
      },
      mixin(a) {
        return r.mixins.includes(a) ? process.env.NODE_ENV !== "production" && y(
          "Mixin has already been applied to target app" + (a.name ? `: ${a.name}` : "")
        ) : r.mixins.push(a), d;
      },
      component(a, p) {
        return process.env.NODE_ENV !== "production" && mo(a, r.config), p ? (process.env.NODE_ENV !== "production" && r.components[a] && y(`Component "${a}" has already been registered in target app.`), r.components[a] = p, d) : r.components[a];
      },
      directive(a, p) {
        return process.env.NODE_ENV !== "production" && pr(a), p ? (process.env.NODE_ENV !== "production" && r.directives[a] && y(`Directive "${a}" has already been registered in target app.`), r.directives[a] = p, d) : r.directives[a];
      },
      mount(a, p, g) {
        if (f)
          process.env.NODE_ENV !== "production" && y(
            "App has already been mounted.\nIf you want to remount the same app, move your app creation logic into a factory function and create fresh app instances for each mount - e.g. `const createMyApp = () => createApp(App)`"
          );
        else {
          process.env.NODE_ENV !== "production" && a.__vue_app__ && y(
            "There is already an app instance mounted on the host container.\n If you want to mount another app on the same host container, you need to unmount the previous app by calling `app.unmount()` first."
          );
          const x = d._ceVNode || mt(o, s);
          return x.appContext = r, g === !0 ? g = "svg" : g === !1 && (g = void 0), process.env.NODE_ENV !== "production" && (r.reload = () => {
            const D = rt(x);
            D.el = null, e(D, a, g);
          }), e(x, a, g), f = !0, d._container = a, a.__vue_app__ = d, process.env.NODE_ENV !== "production" && (d._instance = x.component, el(d, bs)), jo(x.component);
        }
      },
      onUnmount(a) {
        process.env.NODE_ENV !== "production" && typeof a != "function" && y(
          `Expected function as first argument to app.onUnmount(), but got ${typeof a}`
        ), l.push(a);
      },
      unmount() {
        f ? (Te(
          l,
          d._instance,
          16
        ), e(null, d._container), process.env.NODE_ENV !== "production" && (d._instance = null, tl(d)), delete d._container.__vue_app__) : process.env.NODE_ENV !== "production" && y("Cannot unmount an app that is not mounted.");
      },
      provide(a, p) {
        return process.env.NODE_ENV !== "production" && a in r.provides && (I(r.provides, a) ? y(
          `App already provides property with key "${String(a)}". It will be overwritten with the new value.`
        ) : y(
          `App already provides property with key "${String(a)}" inherited from its parent element. It will be overwritten with the new value.`
        )), r.provides[a] = p, d;
      },
      runWithContext(a) {
        const p = wt;
        wt = d;
        try {
          return a();
        } finally {
          wt = p;
        }
      }
    };
    return d;
  };
}
let wt = null;
const Kl = (e, t) => t === "modelValue" || t === "model-value" ? e.modelModifiers : e[`${t}Modifiers`] || e[`${pe(t)}Modifiers`] || e[`${st(t)}Modifiers`];
function Bl(e, t, ...n) {
  if (e.isUnmounted) return;
  const o = e.vnode.props || k;
  if (process.env.NODE_ENV !== "production") {
    const {
      emitsOptions: a,
      propsOptions: [p]
    } = e;
    if (a)
      if (!(t in a))
        (!p || !(ct(pe(t)) in p)) && y(
          `Component emitted event "${t}" but it is neither declared in the emits option nor as an "${ct(pe(t))}" prop.`
        );
      else {
        const g = a[t];
        A(g) && (g(...n) || y(
          `Invalid event arguments: event validation failed for event "${t}".`
        ));
      }
  }
  let s = n;
  const r = t.startsWith("update:"), i = r && Kl(o, t.slice(7));
  if (i && (i.trim && (s = n.map((a) => J(a) ? a.trim() : a)), i.number && (s = s.map(ei))), process.env.NODE_ENV !== "production" && ll(e, t, s), process.env.NODE_ENV !== "production") {
    const a = t.toLowerCase();
    a !== t && o[ct(a)] && y(
      `Event "${a}" is emitted in component ${ln(
        e,
        e.type
      )} but the handler is registered for "${t}". Note that HTML attributes are case-insensitive and you cannot use v-on to listen to camelCase events when using in-DOM templates. You should probably use "${st(
        t
      )}" instead of "${t}".`
    );
  }
  let l, f = o[l = ct(t)] || // also try camelCase event handler (#2249)
  o[l = ct(pe(t))];
  !f && r && (f = o[l = ct(st(t))]), f && Te(
    f,
    e,
    6,
    s
  );
  const d = o[l + "Once"];
  if (d) {
    if (!e.emitted)
      e.emitted = {};
    else if (e.emitted[l])
      return;
    e.emitted[l] = !0, Te(
      d,
      e,
      6,
      s
    );
  }
}
const Wl = /* @__PURE__ */ new WeakMap();
function yr(e, t, n = !1) {
  const o = n ? Wl : t.emitsCache, s = o.get(e);
  if (s !== void 0)
    return s;
  const r = e.emits;
  let i = {}, l = !1;
  if (!A(e)) {
    const f = (d) => {
      const a = yr(d, t, !0);
      a && (l = !0, X(i, a));
    };
    !n && t.mixins.length && t.mixins.forEach(f), e.extends && f(e.extends), e.mixins && e.mixins.forEach(f);
  }
  return !r && !l ? (B(e) && o.set(e, null), null) : (T(r) ? r.forEach((f) => i[f] = null) : X(i, r), B(e) && o.set(e, i), i);
}
function Hn(e, t) {
  return !e || !en(t) ? !1 : (t = t.slice(2), t = t === "Once" ? t : t.replace(/Once$/, ""), I(e, t[0].toLowerCase() + t.slice(1)) || I(e, st(t)) || I(e, t));
}
let po = !1;
function Sn() {
  po = !0;
}
function us(e) {
  const {
    type: t,
    vnode: n,
    proxy: o,
    withProxy: s,
    propsOptions: [r],
    slots: i,
    attrs: l,
    emit: f,
    render: d,
    renderCache: a,
    props: p,
    data: g,
    setupState: x,
    ctx: D,
    inheritAttrs: S
  } = e, Y = Dn(e);
  let G, q;
  process.env.NODE_ENV !== "production" && (po = !1);
  try {
    if (n.shapeFlag & 4) {
      const W = s || o, he = process.env.NODE_ENV !== "production" && x.__isScriptSetup ? new Proxy(W, {
        get(P, z, se) {
          return y(
            `Property '${String(
              z
            )}' was accessed via 'this'. Avoid using 'this' in templates.`
          ), Reflect.get(P, z, se);
        }
      }) : W;
      G = xe(
        d.call(
          he,
          W,
          a,
          process.env.NODE_ENV !== "production" ? /* @__PURE__ */ je(p) : p,
          x,
          g,
          D
        )
      ), q = l;
    } else {
      const W = t;
      process.env.NODE_ENV !== "production" && l === p && Sn(), G = xe(
        W.length > 1 ? W(
          process.env.NODE_ENV !== "production" ? /* @__PURE__ */ je(p) : p,
          process.env.NODE_ENV !== "production" ? {
            get attrs() {
              return Sn(), /* @__PURE__ */ je(l);
            },
            slots: i,
            emit: f
          } : { attrs: l, slots: i, emit: f }
        ) : W(
          process.env.NODE_ENV !== "production" ? /* @__PURE__ */ je(p) : p,
          null
        )
      ), q = t.props ? l : kl(l);
    }
  } catch (W) {
    gt.length = 0, nn(W, e, 1), G = mt(ye);
  }
  let j = G, Ae;
  if (process.env.NODE_ENV !== "production" && G.patchFlag > 0 && G.patchFlag & 2048 && ([j, Ae] = Or(G)), q && S !== !1) {
    const W = Object.keys(q), { shapeFlag: he } = j;
    if (W.length) {
      if (he & 7)
        r && W.some(qt) && (q = ql(
          q,
          r
        )), j = rt(j, q, !1, !0);
      else if (process.env.NODE_ENV !== "production" && !po && j.type !== ye) {
        const P = Object.keys(l), z = [], se = [];
        for (let ue = 0, et = P.length; ue < et; ue++) {
          const Oe = P[ue];
          en(Oe) ? qt(Oe) || z.push(Oe[2].toLowerCase() + Oe.slice(3)) : se.push(Oe);
        }
        se.length && y(
          `Extraneous non-props attributes (${se.join(", ")}) were passed to component but could not be automatically inherited because component renders fragment or text or teleport root nodes.`
        ), z.length && y(
          `Extraneous non-emits event listeners (${z.join(", ")}) were passed to component but could not be automatically inherited because component renders fragment or text root nodes. If the listener is intended to be a component custom event listener only, declare it using the "emits" option.`
        );
      }
    }
  }
  if (n.dirs && (process.env.NODE_ENV !== "production" && !as(j) && y(
    "Runtime directive used on component with non-element root node. The directives will not function as intended."
  ), j = rt(j, null, !1, !0), j.dirs = j.dirs ? j.dirs.concat(n.dirs) : n.dirs), n.transition) {
    const W = Fn(j.type) && gr(j) || j;
    process.env.NODE_ENV !== "production" && !as(W) && y(
      "Component inside <Transition> renders non-element root node that cannot be animated."
    ), Kt(W, n.transition);
  }
  return process.env.NODE_ENV !== "production" && Ae ? Ae(j) : G = j, Dn(Y), G;
}
const Or = (e) => {
  const t = e.children, n = e.dynamicChildren, o = St(t, !1);
  if (o) {
    if (process.env.NODE_ENV !== "production" && o.patchFlag > 0 && o.patchFlag & 2048)
      return Or(o);
  } else return [e, void 0];
  const s = t.indexOf(o), r = n ? n.indexOf(o) : -1, i = (l) => {
    t[s] = l, n && (r > -1 ? n[r] = l : l.patchFlag > 0 && (e.dynamicChildren = [...n, l]));
  };
  return [xe(o), i];
};
function St(e, t = !0) {
  let n;
  for (let o = 0; o < e.length; o++) {
    const s = e[o];
    if (Ln(s)) {
      if (s.type !== ye || s.children === "v-if") {
        if (n)
          return;
        if (n = s, process.env.NODE_ENV !== "production" && t && n.patchFlag > 0 && n.patchFlag & 2048)
          return St(n.children);
      }
    } else
      return;
  }
  return n;
}
const kl = (e) => {
  let t;
  for (const n in e)
    (n === "class" || n === "style" || en(n)) && ((t || (t = {}))[n] = e[n]);
  return t;
}, ql = (e, t) => {
  const n = {};
  for (const o in e)
    (!qt(o) || !(o.slice(9) in t)) && (n[o] = e[o]);
  return n;
}, as = (e) => e.shapeFlag & 7 || e.type === ye;
function Gl(e, t, n) {
  const { props: o, children: s, component: r } = e, { props: i, children: l, patchFlag: f } = t, d = r.emitsOptions;
  if (process.env.NODE_ENV !== "production" && (s || l) && ge || t.dirs || t.transition)
    return !0;
  if (n && f >= 0) {
    if (f & 1024)
      return !0;
    if (f & 16)
      return o ? ps(o, i, d) : !!i;
    if (f & 8) {
      const a = t.dynamicProps;
      for (let p = 0; p < a.length; p++) {
        const g = a[p];
        if (wr(i, o, g) && !Hn(d, g))
          return !0;
      }
    }
  } else
    return (s || l) && (!l || !l.$stable) ? !0 : o === i ? !1 : o ? i ? ps(o, i, d) : !0 : !!i;
  return !1;
}
function ps(e, t, n) {
  const o = Object.keys(t);
  if (o.length !== Object.keys(e).length)
    return !0;
  for (let s = 0; s < o.length; s++) {
    const r = o[s];
    if (!I(e, r) || wr(t, e, r) && !Hn(n, r))
      return !0;
  }
  return !1;
}
function wr(e, t, n) {
  const o = e[n], s = t[n];
  return n === "style" && B(o) && B(s) ? !Mn(o, s) : o !== s;
}
function Jl({ vnode: e, parent: t, suspense: n }, o) {
  for (; t; ) {
    const s = t.subTree;
    if (s.suspense && s.suspense.activeBranch === e && (s.suspense.vnode.el = s.el = o, e = s), s === e)
      (e = t.vnode).el = o, t = t.parent;
    else
      break;
  }
  n && n.activeBranch === e && (n.vnode.el = o);
}
const Dr = {}, xr = () => Object.create(Dr), Vr = (e) => Object.getPrototypeOf(e) === Dr;
function Yl(e, t, n, o = !1) {
  const s = {}, r = xr();
  e.propsDefaults = /* @__PURE__ */ Object.create(null), Sr(e, t, s, r);
  for (const i in e.propsOptions[0])
    i in s || (s[i] = void 0);
  process.env.NODE_ENV !== "production" && Tr(t || {}, s, e), n ? e.props = o ? s : /* @__PURE__ */ Pi(s) : e.type.props ? e.props = s : e.props = r, e.attrs = r;
}
function zl(e) {
  for (; e; ) {
    if (e.type.__hmrId) return !0;
    e = e.parent;
  }
}
function Xl(e, t, n, o) {
  const {
    props: s,
    attrs: r,
    vnode: { patchFlag: i }
  } = e, l = /* @__PURE__ */ M(s), [f] = e.propsOptions;
  let d = !1;
  if (
    // always force full diff in dev
    // - #1942 if hmr is enabled with sfc component
    // - vite#872 non-sfc component used by sfc component
    !(process.env.NODE_ENV !== "production" && zl(e)) && (o || i > 0) && !(i & 16)
  ) {
    if (i & 8) {
      const a = e.vnode.dynamicProps;
      for (let p = 0; p < a.length; p++) {
        let g = a[p];
        if (Hn(e.emitsOptions, g))
          continue;
        const x = t[g];
        if (f)
          if (I(r, g))
            x !== r[g] && (r[g] = x, d = !0);
          else {
            const D = pe(g);
            s[D] = ho(
              f,
              l,
              D,
              x,
              e,
              !1
            );
          }
        else
          x !== r[g] && (r[g] = x, d = !0);
      }
    }
  } else {
    Sr(e, t, s, r) && (d = !0);
    let a;
    for (const p in l)
      (!t || // for camelCase
      !I(t, p) && // it's possible the original props was passed in as kebab-case
      // and converted to camelCase (#955)
      ((a = st(p)) === p || !I(t, a))) && (f ? n && // for camelCase
      (n[p] !== void 0 || // for kebab-case
      n[a] !== void 0) && (s[p] = ho(
        f,
        l,
        p,
        void 0,
        e,
        !0
      )) : delete s[p]);
    if (r !== l)
      for (const p in r)
        (!t || !I(t, p)) && (delete r[p], d = !0);
  }
  d && Fe(e.attrs, "set", ""), process.env.NODE_ENV !== "production" && Tr(t || {}, s, e);
}
function Sr(e, t, n, o) {
  const [s, r] = e.propsOptions;
  let i = !1, l;
  if (t)
    for (let f in t) {
      if (Ht(f))
        continue;
      const d = t[f];
      let a;
      s && I(s, a = pe(f)) ? !r || !r.includes(a) ? n[a] = d : (l || (l = {}))[a] = d : Hn(e.emitsOptions, f) || (!(f in o) || d !== o[f]) && (o[f] = d, i = !0);
    }
  if (r) {
    const f = /* @__PURE__ */ M(n), d = l || k;
    for (let a = 0; a < r.length; a++) {
      const p = r[a];
      n[p] = ho(
        s,
        f,
        p,
        d[p],
        e,
        !I(d, p)
      );
    }
  }
  return i;
}
function ho(e, t, n, o, s, r) {
  const i = e[n];
  if (i != null) {
    const l = I(i, "default");
    if (l && o === void 0) {
      const f = i.default;
      if (i.type !== Function && !i.skipFactory && A(f)) {
        const { propsDefaults: d } = s;
        if (n in d)
          o = d[n];
        else {
          const a = rn(s);
          o = d[n] = f.call(
            null,
            t
          ), a();
        }
      } else
        o = f;
      s.ce && s.ce._setProp(n, o);
    }
    i[
      0
      /* shouldCast */
    ] && (r && !l ? o = !1 : i[
      1
      /* shouldCastTrue */
    ] && (o === "" || o === st(n)) && (o = !0));
  }
  return o;
}
const Zl = /* @__PURE__ */ new WeakMap();
function Cr(e, t, n = !1) {
  const o = n ? Zl : t.propsCache, s = o.get(e);
  if (s)
    return s;
  const r = e.props, i = {}, l = [];
  let f = !1;
  if (!A(e)) {
    const a = (p) => {
      f = !0;
      const [g, x] = Cr(p, t, !0);
      X(i, g), x && l.push(...x);
    };
    !n && t.mixins.length && t.mixins.forEach(a), e.extends && a(e.extends), e.mixins && e.mixins.forEach(a);
  }
  if (!r && !f)
    return B(e) && o.set(e, at), at;
  if (T(r))
    for (let a = 0; a < r.length; a++) {
      process.env.NODE_ENV !== "production" && !J(r[a]) && y("props must be strings when using array syntax.", r[a]);
      const p = pe(r[a]);
      ds(p) && (i[p] = k);
    }
  else if (r) {
    process.env.NODE_ENV !== "production" && !B(r) && y("invalid props options", r);
    for (const a in r) {
      const p = pe(a);
      if (ds(p)) {
        const g = r[a], x = i[p] = T(g) || A(g) ? { type: g } : X({}, g), D = x.type;
        let S = !1, Y = !0;
        if (T(D))
          for (let G = 0; G < D.length; ++G) {
            const q = D[G], j = A(q) && q.name;
            if (j === "Boolean") {
              S = !0;
              break;
            } else j === "String" && (Y = !1);
          }
        else
          S = A(D) && D.name === "Boolean";
        x[
          0
          /* shouldCast */
        ] = S, x[
          1
          /* shouldCastTrue */
        ] = Y, (S || I(x, "default")) && l.push(p);
      }
    }
  }
  const d = [i, l];
  return B(e) && o.set(e, d), d;
}
function ds(e) {
  return e[0] !== "$" && !Ht(e) ? !0 : (process.env.NODE_ENV !== "production" && y(`Invalid prop name: "${e}" is a reserved property.`), !1);
}
function Ql(e) {
  return e === null ? "null" : typeof e == "function" ? e.name || "" : typeof e == "object" && e.constructor && e.constructor.name || "";
}
function Tr(e, t, n) {
  const o = /* @__PURE__ */ M(t), s = n.propsOptions[0], r = Object.keys(e).map((i) => pe(i));
  for (const i in s) {
    let l = s[i];
    l != null && ec(
      i,
      o[i],
      l,
      process.env.NODE_ENV !== "production" ? /* @__PURE__ */ je(o) : o,
      !r.includes(i)
    );
  }
}
function ec(e, t, n, o, s) {
  const { type: r, required: i, validator: l, skipCheck: f } = n;
  if (i && s) {
    y('Missing required prop: "' + e + '"');
    return;
  }
  if (!(t == null && !i)) {
    if (r != null && r !== !0 && !f) {
      let d = !1;
      const a = T(r) ? r : [r], p = [];
      for (let g = 0; g < a.length && !d; g++) {
        const { valid: x, expectedType: D } = nc(t, a[g]);
        p.push(D || ""), d = x;
      }
      if (!d) {
        y(oc(e, t, p));
        return;
      }
    }
    l && !l(t, o) && y('Invalid prop: custom validator check failed for prop "' + e + '".');
  }
}
const tc = /* @__PURE__ */ Ze(
  "String,Number,Boolean,Function,Symbol,BigInt"
);
function nc(e, t) {
  let n;
  const o = Ql(t);
  if (o === "null")
    n = e === null;
  else if (tc(o)) {
    const s = typeof e;
    n = s === o.toLowerCase(), !n && s === "object" && (n = e instanceof t);
  } else o === "Object" ? n = B(e) : o === "Array" ? n = T(e) : n = e instanceof t;
  return {
    valid: n,
    expectedType: o
  };
}
function oc(e, t, n) {
  if (n.length === 0)
    return `Prop type [] for prop "${e}" won't match anything. Did you mean to use type Array instead?`;
  let o = `Invalid prop: type check failed for prop "${e}". Expected ${n.map(Pn).join(" | ")}`;
  const s = n[0], r = bo(t), i = hs(t, s), l = hs(t, r);
  return n.length === 1 && gs(s) && sc(s, r) && (o += ` with value ${i}`), o += `, got ${r} `, gs(r) && (o += `with value ${l}.`), o;
}
function hs(e, t) {
  return ze(e) ? e.toString() : t === "String" ? `"${e}"` : t === "Number" ? `${Number(e)}` : `${e}`;
}
function gs(e) {
  return ["string", "number", "boolean"].some((n) => e.toLowerCase() === n);
}
function sc(...e) {
  return e.every((t) => {
    const n = t.toLowerCase();
    return n !== "boolean" && n !== "symbol";
  });
}
const Io = (e) => e === "_" || e === "_ctx" || e === "$stable", Ro = (e) => T(e) ? e.map(xe) : [xe(e)], rc = (e, t, n) => {
  if (t._n)
    return t;
  const o = cl((...s) => (process.env.NODE_ENV !== "production" && oe && !(n === null && me) && !(n && n.root !== oe.root) && y(
    `Slot "${e}" invoked outside of the render function: this will not track dependencies used in the slot. Invoke the slot function inside the render function instead.`
  ), Ro(t(...s))), n);
  return o._c = !1, o;
}, Ar = (e, t, n) => {
  const o = e._ctx;
  for (const s in e) {
    if (Io(s)) continue;
    const r = e[s];
    if (A(r))
      t[s] = rc(s, r, o);
    else if (r != null) {
      process.env.NODE_ENV !== "production" && y(
        `Non-function value encountered for slot "${s}". Prefer function slots for better performance.`
      );
      const i = Ro(r);
      t[s] = () => i;
    }
  }
}, $r = (e, t) => {
  process.env.NODE_ENV !== "production" && !jn(e.vnode) && y(
    "Non-function value encountered for default slot. Prefer function slots for better performance."
  );
  const n = Ro(t);
  e.slots.default = () => n;
}, go = (e, t, n) => {
  for (const o in t)
    (n || !Io(o)) && (e[o] = t[o]);
}, ic = (e, t, n) => {
  const o = e.slots = xr();
  if (e.vnode.shapeFlag & 32) {
    const s = t._;
    s ? (go(o, t, n), n && Nn(o, "_", s, !0)) : Ar(t, o);
  } else t && $r(e, t);
}, lc = (e, t, n) => {
  const { vnode: o, slots: s } = e;
  let r = !0, i = k;
  if (o.shapeFlag & 32) {
    const l = t._;
    l ? process.env.NODE_ENV !== "production" && ge ? (go(s, t, n), Fe(e, "set", "$slots")) : n && l === 1 ? r = !1 : go(s, t, n) : (r = !t.$stable, Ar(t, s)), i = t;
  } else t && ($r(e, t), i = { default: 1 });
  if (r)
    for (const l in s)
      !Io(l) && i[l] == null && delete s[l];
};
let Mt, ke;
function bt(e, t) {
  e.appContext.config.performance && Cn() && ke.mark(`vue-${t}-${e.uid}`), process.env.NODE_ENV !== "production" && rl(e, t, Cn() ? ke.now() : Date.now());
}
function yt(e, t) {
  if (e.appContext.config.performance && Cn()) {
    const n = `vue-${t}-${e.uid}`, o = n + ":end", s = `<${ln(e, e.type)}> ${t}`;
    ke.mark(o), ke.measure(s, n, o), ke.clearMeasures(s), ke.clearMarks(n), ke.clearMarks(o);
  }
  process.env.NODE_ENV !== "production" && il(e, t, Cn() ? ke.now() : Date.now());
}
function Cn() {
  return Mt !== void 0 || (typeof window < "u" && window.performance ? (Mt = !0, ke = window.performance) : Mt = !1), Mt;
}
function cc() {
  const e = [];
  if (process.env.NODE_ENV !== "production" && e.length) {
    const t = e.length > 1;
    console.warn(
      `Feature flag${t ? "s" : ""} ${e.join(", ")} ${t ? "are" : "is"} not explicitly defined. You are running the esm-bundler build of Vue, which expects these compile-time feature flags to be globally injected via the bundler config in order to get better tree-shaking in the production bundle.

For more details, see https://link.vuejs.org/feature-flags.`
    );
  }
}
const ce = hc;
function fc(e) {
  return uc(e);
}
function uc(e, t) {
  cc();
  const n = tn();
  n.__VUE__ = !0, process.env.NODE_ENV !== "production" && $o(n.__VUE_DEVTOOLS_GLOBAL_HOOK__, n);
  const {
    insert: o,
    remove: s,
    patchProp: r,
    createElement: i,
    createText: l,
    createComment: f,
    setText: d,
    setElementText: a,
    parentNode: p,
    nextSibling: g,
    setScopeId: x = te,
    insertStaticContent: D
  } = e, S = (c, u, h, E = null, m = null, _ = null, w = void 0, N = null, b = process.env.NODE_ENV !== "production" && ge ? !1 : !!u.dynamicChildren) => {
    if (c === u)
      return;
    c && !It(c, u) && (E = fn(c), He(c, m, _, !0), c = null), u.patchFlag === -2 && (b = !1, u.dynamicChildren = null), u.dynamicChildren && c && c.dynamicChildren && c.dynamicChildren.hasOnce && (u.dynamicChildren === at && (u.dynamicChildren = []), u.dynamicChildren.hasOnce = !0);
    const { type: v, ref: V, shapeFlag: O } = u;
    switch (v) {
      case sn:
        Y(c, u, h, E);
        break;
      case ye:
        G(c, u, h, E);
        break;
      case vn:
        c == null ? q(u, h, E, w) : process.env.NODE_ENV !== "production" && j(c, u, h, w);
        break;
      case ve:
        cn(
          c,
          u,
          h,
          E,
          m,
          _,
          w,
          N,
          b
        );
        break;
      default:
        O & 1 ? he(
          c,
          u,
          h,
          E,
          m,
          _,
          w,
          N,
          b
        ) : O & 6 ? Ho(
          c,
          u,
          h,
          E,
          m,
          _,
          w,
          N,
          b
        ) : O & 64 || O & 128 ? v.process(
          c,
          u,
          h,
          E,
          m,
          _,
          w,
          N,
          b,
          At
        ) : process.env.NODE_ENV !== "production" && y("Invalid VNode type:", v, `(${typeof v})`);
    }
    V != null && m ? Bt(V, c && c.ref, _, u || c, !u) : V == null && c && c.ref != null && Bt(c.ref, null, _, c, !0);
  }, Y = (c, u, h, E) => {
    if (c == null)
      o(
        u.el = l(u.children),
        h,
        E
      );
    else {
      const m = u.el = c.el;
      u.children !== c.children && d(m, u.children);
    }
  }, G = (c, u, h, E) => {
    c == null ? o(
      u.el = f(u.children || ""),
      h,
      E
    ) : u.el = c.el;
  }, q = (c, u, h, E) => {
    [c.el, c.anchor] = D(
      c.children,
      u,
      h,
      E,
      c.el,
      c.anchor
    );
  }, j = (c, u, h, E) => {
    if (u.children !== c.children) {
      const m = g(c.anchor);
      W(c), [u.el, u.anchor] = D(
        u.children,
        h,
        m,
        E
      );
    } else
      u.el = c.el, u.anchor = c.anchor;
  }, Ae = ({ el: c, anchor: u }, h, E) => {
    let m;
    for (; c && c !== u; )
      m = g(c), o(c, h, E), c = m;
    o(u, h, E);
  }, W = ({ el: c, anchor: u }) => {
    let h;
    for (; c && c !== u; )
      h = g(c), s(c), c = h;
    s(u);
  }, he = (c, u, h, E, m, _, w, N, b) => {
    if (u.type === "svg" ? w = "svg" : u.type === "math" && (w = "mathml"), c == null)
      P(
        u,
        h,
        E,
        m,
        _,
        w,
        N,
        b
      );
    else {
      const v = c.el && c.el._isVueCE ? c.el : null;
      try {
        v && v._beginPatch(), ue(
          c,
          u,
          m,
          _,
          w,
          N,
          b
        );
      } finally {
        v && v._endPatch();
      }
    }
  }, P = (c, u, h, E, m, _, w, N) => {
    let b, v;
    const { props: V, shapeFlag: O, transition: C, dirs: $ } = c;
    if (b = c.el = i(
      c.type,
      _,
      V && V.is,
      V
    ), O & 8 ? a(b, c.children) : O & 16 && se(
      c.children,
      b,
      null,
      E,
      m,
      Xn(c, _),
      w,
      N
    ), $ && it(c, null, E, "created"), z(b, c, c.scopeId, w, E), V) {
      for (const U in V)
        U !== "value" && !Ht(U) && r(b, U, null, V[U], _, E);
      "value" in V && r(b, "value", null, V.value, _), (v = V.onVnodeBeforeMount) && Ie(v, E, c);
    }
    process.env.NODE_ENV !== "production" && (Nn(b, "__vnode", c, !0), Nn(b, "__vueParentComponent", E, !0)), $ && it(c, null, E, "beforeMount");
    const H = ac(m, C);
    if (H ? C.beforeEnter(b) : C && !C.persisted && (b[dc] = !0), o(b, u, h), (v = V && V.onVnodeMounted) || H || $) {
      const U = process.env.NODE_ENV !== "production" && ge;
      ce(() => {
        let L;
        process.env.NODE_ENV !== "production" && (L = ts(U));
        try {
          v && Ie(v, E, c), H && C.enter(b), $ && it(c, null, E, "mounted");
        } finally {
          process.env.NODE_ENV !== "production" && ts(L);
        }
      }, m);
    }
  }, z = (c, u, h, E, m) => {
    if (h && x(c, h), E)
      for (let _ = 0; _ < E.length; _++)
        x(c, E[_]);
    if (m) {
      let _ = m.subTree;
      if (process.env.NODE_ENV !== "production" && _.patchFlag > 0 && _.patchFlag & 2048 && (_ = St(_.children) || _), u === _ || Pr(_.type) && (_.ssContent === u || _.ssFallback === u)) {
        const w = m.vnode;
        z(
          c,
          w,
          w.scopeId,
          w.slotScopeIds,
          m.parent
        );
      }
    }
  }, se = (c, u, h, E, m, _, w, N, b = 0) => {
    for (let v = b; v < c.length; v++) {
      const V = c[v] = N ? qe(c[v]) : xe(c[v]);
      S(
        null,
        V,
        u,
        h,
        E,
        m,
        _,
        w,
        N
      );
    }
  }, ue = (c, u, h, E, m, _, w) => {
    const N = u.el = c.el;
    process.env.NODE_ENV !== "production" && (N.__vnode = u);
    let { patchFlag: b, dynamicChildren: v, dirs: V } = u;
    b |= c.patchFlag & 16;
    const O = c.props || k, C = u.props || k;
    let $;
    if (h && lt(h, !1), ($ = C.onVnodeBeforeUpdate) && Ie($, h, u, c), V && it(u, c, h, "beforeUpdate"), h && lt(h, !0), // HMR updated, force full diff
    (process.env.NODE_ENV !== "production" && ge || // #6385 the old vnode may be a user-wrapped non-isomorphic block
    // Force full diff when block metadata is unstable.
    v && (!c.dynamicChildren || c.dynamicChildren.length !== v.length)) && (b = 0, w = !1, v = null), (O.innerHTML && C.innerHTML == null || O.textContent && C.textContent == null) && a(N, ""), v ? (et(
      c.dynamicChildren,
      v,
      N,
      h,
      E,
      Xn(u, m),
      _
    ), process.env.NODE_ENV !== "production" && _n(c, u)) : w || $e(
      c,
      u,
      N,
      null,
      h,
      E,
      Xn(u, m),
      _,
      !1
    ), b > 0) {
      if (b & 16)
        Oe(N, O, C, h, m);
      else if (b & 2 && O.class !== C.class && r(N, "class", null, C.class, m), b & 4 && r(N, "style", O.style, C.style, m), b & 8) {
        const H = u.dynamicProps;
        for (let U = 0; U < H.length; U++) {
          const L = H[U], Z = O[L], re = C[L];
          (re !== Z || L === "value") && r(N, L, Z, re, m, h);
        }
      }
      b & 1 && c.children !== u.children && a(N, u.children);
    } else !w && v == null && Oe(N, O, C, h, m);
    (($ = C.onVnodeUpdated) || V) && ce(() => {
      $ && Ie($, h, u, c), V && it(u, c, h, "updated");
    }, E);
  }, et = (c, u, h, E, m, _, w) => {
    for (let N = 0; N < u.length; N++) {
      const b = c[N], v = u[N], V = b.el || kt(b), O = (
        // oldVNode may be an errored async setup() component inside Suspense
        // which will not have a mounted element
        V && // - In the case of a Fragment, we need to provide the actual parent
        // of the Fragment itself so it can move its children.
        (b.type === ve || // - In the case of different nodes, there is going to be a replacement
        // which also requires the correct parent container
        !It(b, v) || // - In the case of a component, it could contain anything.
        b.shapeFlag & 198) ? p(V) : (
          // In other cases, the parent container is not actually used so we
          // just pass the block element here to avoid a DOM parentNode call.
          h
        )
      );
      S(
        b,
        v,
        O,
        null,
        E,
        m,
        _,
        w,
        !0
      );
    }
  }, Oe = (c, u, h, E, m) => {
    if (u !== h) {
      if (u !== k)
        for (const _ in u)
          !Ht(_) && !(_ in h) && r(
            c,
            _,
            u[_],
            null,
            m,
            E
          );
      for (const _ in h) {
        if (Ht(_)) continue;
        const w = h[_], N = u[_];
        w !== N && _ !== "value" && r(c, _, N, w, m, E);
      }
      "value" in h && r(c, "value", u.value, h.value, m);
    }
  }, cn = (c, u, h, E, m, _, w, N, b) => {
    const v = u.el = c ? c.el : l(""), V = u.anchor = c ? c.anchor : l("");
    let { patchFlag: O, dynamicChildren: C, slotScopeIds: $ } = u;
    process.env.NODE_ENV !== "production" && // #5523 dev root fragment may inherit directives
    (ge || O & 2048) && (O = 0, b = !1, C = null), $ && (N = N ? N.concat($) : $), c == null ? (o(v, h, E), o(V, h, E), se(
      // #10007
      // such fragment like `<></>` will be compiled into
      // a fragment which doesn't have a children.
      // In this case fallback to an empty array
      u.children || [],
      h,
      V,
      m,
      _,
      w,
      N,
      b
    )) : O > 0 && O & 64 && C && // #2715 the previous fragment could've been a BAILed one as a result
    // of renderSlot() with no valid children
    c.dynamicChildren && c.dynamicChildren.length === C.length ? (et(
      c.dynamicChildren,
      C,
      h,
      m,
      _,
      w,
      N
    ), process.env.NODE_ENV !== "production" ? _n(c, u) : (
      // #2080 if the stable fragment has a key, it's a <template v-for> that may
      //  get moved around. Make sure all root level vnodes inherit el.
      // #2134 or if it's a component root, it may also get moved around
      // as the component is being moved.
      (u.key != null || m && u === m.subTree) && _n(
        c,
        u,
        !0
        /* shallow */
      )
    )) : $e(
      c,
      u,
      h,
      V,
      m,
      _,
      w,
      N,
      b
    );
  }, Ho = (c, u, h, E, m, _, w, N, b) => {
    u.slotScopeIds = N, c == null ? u.shapeFlag & 512 ? m.ctx.activate(
      u,
      h,
      E,
      w,
      b
    ) : tt(
      u,
      h,
      E,
      m,
      _,
      w,
      b
    ) : ae(c, u, b);
  }, tt = (c, u, h, E, m, _, w) => {
    const N = c.component = Dc(
      c,
      E,
      m
    );
    if (process.env.NODE_ENV !== "production" && N.type.__hmrId && zi(N), process.env.NODE_ENV !== "production" && (hn(c), bt(N, "mount")), jn(c) && (N.ctx.renderer = At), process.env.NODE_ENV !== "production" && bt(N, "init"), Vc(N, !1, w), process.env.NODE_ENV !== "production" && yt(N, "init"), process.env.NODE_ENV !== "production" && ge && (c.el = null), N.asyncDep) {
      if (m && m.registerDep(
        N,
        F,
        w,
        _
      ), !c.el) {
        const b = N.subTree = mt(ye);
        G(null, b, u, h), c.placeholder = b.el;
      }
    } else
      F(
        N,
        c,
        u,
        h,
        m,
        _,
        w
      );
    process.env.NODE_ENV !== "production" && (gn(), yt(N, "mount"));
  }, ae = (c, u, h) => {
    const E = u.component = c.component;
    if (Gl(c, u, h))
      if (E.asyncDep && !E.asyncResolved) {
        process.env.NODE_ENV !== "production" && hn(u), u.el = c.el, u.placeholder = c.placeholder, R(E, u, h), process.env.NODE_ENV !== "production" && gn();
        return;
      } else
        E.next = u, E.update();
    else
      u.el = c.el, u.placeholder = c.placeholder, E.vnode = u;
  }, F = (c, u, h, E, m, _, w) => {
    const N = () => {
      if (c.isMounted) {
        let { next: O, bu: C, u: $, parent: H, vnode: U } = c;
        {
          const Pe = Fo(c);
          if (Pe) {
            O && (O.el = U.el, R(c, O, w)), Pe.asyncDep.then(() => {
              const Le = () => {
                c.job.flags & 8 || (m && m.pendingBranch ? ce(Le, m) : v());
              };
              Le.flags = 48, ce(Le, m);
            });
            return;
          }
        }
        let L = O, Z;
        process.env.NODE_ENV !== "production" && hn(O || c.vnode), lt(c, !1), O ? (O.el = U.el, R(c, O, w)) : O = U, C && $t(C), (Z = O.props && O.props.onVnodeBeforeUpdate) && Ie(Z, H, O, U), lt(c, !0), process.env.NODE_ENV !== "production" && bt(c, "render");
        const re = us(c);
        process.env.NODE_ENV !== "production" && yt(c, "render");
        const we = c.subTree;
        c.subTree = re, process.env.NODE_ENV !== "production" && bt(c, "patch"), S(
          we,
          re,
          // parent may have changed if it's in a teleport. a root that is a
          // pending async component only has its placeholder comment
          p(
            we.el || kt(we)
          ),
          // anchor may have changed if it's in a fragment
          fn(we),
          c,
          m,
          _
        ), process.env.NODE_ENV !== "production" && yt(c, "patch"), O.el = re.el, L === null && Jl(c, re.el), $ && ce($, m), (Z = O.props && O.props.onVnodeUpdated) && ce(
          () => Ie(Z, H, O, U),
          m
        ), process.env.NODE_ENV !== "production" && fr(c), process.env.NODE_ENV !== "production" && gn();
      } else {
        let O;
        const { el: C, props: $ } = u, { bm: H, m: U, parent: L, root: Z, type: re } = c, we = Wt(u);
        lt(c, !1), H && $t(H), !we && (O = $ && $.onVnodeBeforeMount) && Ie(O, L, u), lt(c, !0);
        {
          Z.ce && Z.ce._hasShadowRoot() && Z.ce._injectChildStyle(
            re,
            c.parent ? c.parent.type : void 0
          ), process.env.NODE_ENV !== "production" && bt(c, "render");
          const Pe = c.subTree = us(c);
          process.env.NODE_ENV !== "production" && yt(c, "render"), process.env.NODE_ENV !== "production" && bt(c, "patch"), S(
            null,
            Pe,
            h,
            E,
            c,
            m,
            _
          ), process.env.NODE_ENV !== "production" && yt(c, "patch"), u.el = Pe.el;
        }
        if (U && ce(U, m), !we && (O = $ && $.onVnodeMounted)) {
          const Pe = u;
          ce(
            () => Ie(O, L, Pe),
            m
          );
        }
        (u.shapeFlag & 256 || L && Wt(L.vnode) && L.vnode.shapeFlag & 256) && c.a && ce(c.a, m), c.isMounted = !0, process.env.NODE_ENV !== "production" && nl(c), u = h = E = null;
      }
    };
    c.scope.on();
    const b = c.effect = new Fs(N);
    c.scope.off();
    const v = c.update = b.run.bind(b), V = c.job = b.runIfDirty.bind(b);
    V.i = c, V.id = c.uid, b.scheduler = () => Jt(V), lt(c, !0), process.env.NODE_ENV !== "production" && (b.onTrack = c.rtc ? (O) => $t(c.rtc, O) : void 0, b.onTrigger = c.rtg ? (O) => $t(c.rtg, O) : void 0), v();
  }, R = (c, u, h) => {
    u.component = c;
    const E = c.vnode.props;
    c.vnode = u, c.next = null, Xl(c, u.props, E, h), lc(c, u.children, h), Ne(), rr(c), be();
  }, $e = (c, u, h, E, m, _, w, N, b = !1) => {
    const v = c && c.children, V = c ? c.shapeFlag : 0, O = u.children, { patchFlag: C, shapeFlag: $ } = u;
    if (C > 0) {
      if (C & 128) {
        Ct(
          v,
          O,
          h,
          E,
          m,
          _,
          w,
          N,
          b
        );
        return;
      } else if (C & 256) {
        Un(
          v,
          O,
          h,
          E,
          m,
          _,
          w,
          N,
          b
        );
        return;
      }
    }
    $ & 8 ? (V & 16 && Tt(v, m, _), O !== v && a(h, O)) : V & 16 ? $ & 16 ? Ct(
      v,
      O,
      h,
      E,
      m,
      _,
      w,
      N,
      b
    ) : Tt(v, m, _, !0) : (V & 8 && a(h, ""), $ & 16 && se(
      O,
      h,
      E,
      m,
      _,
      w,
      N,
      b
    ));
  }, Un = (c, u, h, E, m, _, w, N, b) => {
    c = c || at, u = u || at;
    const v = c.length, V = u.length, O = Math.min(v, V);
    let C;
    for (C = 0; C < O; C++) {
      const $ = u[C] = b ? qe(u[C]) : xe(u[C]);
      S(
        c[C],
        $,
        h,
        null,
        m,
        _,
        w,
        N,
        b
      );
    }
    v > V ? Tt(
      c,
      m,
      _,
      !0,
      !1,
      O
    ) : se(
      u,
      h,
      E,
      m,
      _,
      w,
      N,
      b,
      O
    );
  }, Ct = (c, u, h, E, m, _, w, N, b) => {
    let v = 0;
    const V = u.length;
    let O = c.length - 1, C = V - 1;
    for (; v <= O && v <= C; ) {
      const $ = c[v], H = u[v] = b ? qe(u[v]) : xe(u[v]);
      if (It($, H))
        S(
          $,
          H,
          h,
          null,
          m,
          _,
          w,
          N,
          b
        );
      else
        break;
      v++;
    }
    for (; v <= O && v <= C; ) {
      const $ = c[O], H = u[C] = b ? qe(u[C]) : xe(u[C]);
      if (It($, H))
        S(
          $,
          H,
          h,
          null,
          m,
          _,
          w,
          N,
          b
        );
      else
        break;
      O--, C--;
    }
    if (v > O) {
      if (v <= C) {
        const $ = C + 1, H = $ < V ? u[$].el : E;
        for (; v <= C; )
          S(
            null,
            u[v] = b ? qe(u[v]) : xe(u[v]),
            h,
            H,
            m,
            _,
            w,
            N,
            b
          ), v++;
      }
    } else if (v > C)
      for (; v <= O; )
        He(c[v], m, _, !0), v++;
    else {
      const $ = v, H = v, U = /* @__PURE__ */ new Map();
      for (v = H; v <= C; v++) {
        const ie = u[v] = b ? qe(u[v]) : xe(u[v]);
        ie.key != null && (process.env.NODE_ENV !== "production" && U.has(ie.key) && y(
          "Duplicate keys found during update:",
          JSON.stringify(ie.key),
          "Make sure keys are unique."
        ), U.set(ie.key, v));
      }
      let L, Z = 0;
      const re = C - H + 1;
      let we = !1, Pe = 0;
      const Le = new Array(re);
      for (v = 0; v < re; v++) Le[v] = 0;
      for (v = $; v <= O; v++) {
        const ie = c[v];
        if (Z >= re) {
          He(ie, m, _, !0);
          continue;
        }
        let Me;
        if (ie.key != null)
          Me = U.get(ie.key);
        else
          for (L = H; L <= C; L++)
            if (Le[L - H] === 0 && It(ie, u[L])) {
              Me = L;
              break;
            }
        Me === void 0 ? He(ie, m, _, !0) : (Le[Me - H] = v + 1, Me >= Pe ? Pe = Me : we = !0, S(
          ie,
          u[Me],
          h,
          null,
          m,
          _,
          w,
          N,
          b
        ), Z++);
      }
      const Bo = we ? pc(Le) : at;
      for (L = Bo.length - 1, v = re - 1; v >= 0; v--) {
        const ie = H + v, Me = u[ie], Wo = u[ie + 1], ko = ie + 1 < V ? (
          // #13559, #14173 fallback to el placeholder for unresolved async component
          Wo.el || kt(Wo)
        ) : E;
        Le[v] === 0 ? S(
          null,
          Me,
          h,
          ko,
          m,
          _,
          w,
          N,
          b
        ) : we && (L < 0 || v !== Bo[L] ? Et(Me, h, ko, 2) : L--);
      }
    }
  }, Et = (c, u, h, E, m = null) => {
    const { el: _, type: w, transition: N, children: b, shapeFlag: v } = c;
    if (v & 6) {
      Et(c.component.subTree, u, h, E);
      return;
    }
    if (v & 128) {
      c.suspense.move(u, h, E);
      return;
    }
    if (v & 64) {
      w.move(c, u, h, At);
      return;
    }
    if (w === ve) {
      o(_, u, h);
      for (let O = 0; O < b.length; O++)
        Et(b[O], u, h, E);
      o(c.anchor, u, h);
      return;
    }
    if (w === vn) {
      Ae(c, u, h);
      return;
    }
    if (E !== 2 && v & 1 && N)
      if (E === 0)
        N.persisted && !_[Yn] ? o(_, u, h) : (N.beforeEnter(_), o(_, u, h), ce(() => N.enter(_), m));
      else {
        const { leave: O, delayLeave: C, afterLeave: $ } = N, H = () => {
          c.ctx.isUnmounted ? s(_) : o(_, u, h);
        }, U = () => {
          const L = _._isLeaving || !!_[Yn];
          _._isLeaving && _[Yn](
            !0
            /* cancelled */
          ), N.persisted && !L ? H() : O(_, () => {
            H(), $ && $();
          });
        };
        C ? C(_, H, U) : U();
      }
    else
      o(_, u, h);
  }, He = (c, u, h, E = !1, m = !1) => {
    const {
      type: _,
      props: w,
      ref: N,
      children: b,
      dynamicChildren: v,
      shapeFlag: V,
      patchFlag: O,
      dirs: C,
      cacheIndex: $,
      memo: H
    } = c;
    if ((O === -2 || v && v.hasOnce) && (m = !1), N != null && (Ne(), Bt(N, null, h, c, !0), be()), $ != null && (!c.ctx || c.ctx === u) && (u.renderCache[$] = void 0), V & 256 && u.ctx.deactivate(c))
      return;
    const U = V & 1 && C, L = !Wt(c);
    let Z;
    if (L && (Z = w && w.onVnodeBeforeUnmount) && Ie(Z, u, c), V & 6)
      qr(c.component, h, E);
    else {
      if (V & 128) {
        c.suspense.unmount(h, E);
        return;
      }
      U && it(c, null, u, "beforeUnmount"), V & 64 ? c.type.remove(
        c,
        u,
        h,
        At,
        E
      ) : v && // #5154
      // when v-once is used inside a block, setBlockTracking(-1) marks the
      // parent block with hasOnce: true
      // so that it doesn't take the fast path during unmount - otherwise
      // components nested in v-once are never unmounted.
      !v.hasOnce && // #1153: fast path should not be taken for non-stable (v-for) fragments
      (_ !== ve || O > 0 && O & 64) ? Tt(
        v,
        u,
        h,
        !1,
        !0
      ) : (_ === ve && O & 384 || !m && V & 16) && Tt(b, u, h), E && Lo(c);
    }
    const re = H != null && $ == null;
    (L && (Z = w && w.onVnodeUnmounted) || U || re) && ce(() => {
      Z && Ie(Z, u, c), U && it(c, null, u, "unmounted"), re && (c.el = null);
    }, h);
  }, Lo = (c) => {
    const { type: u, el: h, anchor: E, transition: m } = c, _ = u === ve;
    if (_ && !m) {
      Uo(h, E);
      return;
    }
    if (u === vn) {
      W(c), m && !m.persisted && m.afterLeave && m.afterLeave();
      return;
    }
    const w = _ ? co(c) : c, N = () => {
      _ ? p(h) && Uo(h, E) : s(h), m && !m.persisted && m.afterLeave && m.afterLeave();
    };
    if (w && w.shapeFlag & 1 && m && !m.persisted) {
      const { leave: b, delayLeave: v } = m, V = w.el, O = () => b(V, N);
      v ? v(V, N, O) : O();
    } else
      N();
  }, Uo = (c, u) => {
    let h;
    for (; c !== u; )
      h = g(c), s(c), c = h;
    s(u);
  }, qr = (c, u, h) => {
    process.env.NODE_ENV !== "production" && c.type.__hmrId && Xi(c);
    const { bum: E, scope: m, job: _, subTree: w, um: N, m: b, a: v } = c;
    ms(b), ms(v), E && $t(E), m.stop(), _ ? (_.flags |= 8, He(w, c, u, h)) : w && (w.transition = c.vnode.transition, He(w, c, u, h)), N && ce(N, u);
    const V = () => {
      c.isUnmounted = !0;
    };
    V.flags = 16, ce(V, u), process.env.NODE_ENV !== "production" && sl(c);
  }, Tt = (c, u, h, E = !1, m = !1, _ = 0) => {
    for (let w = _; w < c.length; w++)
      He(c[w], u, h, E, m);
  }, fn = (c) => {
    if (c.shapeFlag & 6)
      return fn(c.component.subTree);
    if (c.shapeFlag & 128)
      return c.suspense.next();
    const u = g(c.anchor || c.el), h = u && u[dl];
    return h ? g(h) : u;
  }, Ko = (c, u, h) => {
    const E = c && u._vnode ? void 0 : c && c.component ? c.component.uid : wc();
    Yi(() => {
      c == null ? u._vnode && He(u._vnode, null, null, !0) : S(
        u._vnode || null,
        c,
        u,
        null,
        null,
        null,
        h
      ), u._vnode = c;
    }, E);
  }, At = {
    p: S,
    um: He,
    m: Et,
    r: Lo,
    mt: tt,
    mc: se,
    pc: $e,
    pbc: et,
    n: fn,
    o: e
  };
  return {
    render: Ko,
    hydrate: void 0,
    createApp: Ul(Ko)
  };
}
function Xn({ type: e, props: t }, n) {
  return n === "svg" && e === "foreignObject" || n === "mathml" && e === "annotation-xml" && t && t.encoding && t.encoding.includes("html") ? void 0 : n;
}
function lt({ effect: e, job: t }, n) {
  n ? (e.flags |= 32, t.flags |= 4) : (e.flags &= -33, t.flags &= -5);
}
function ac(e, t) {
  return (!e || e && !e.pendingBranch) && t && !t.persisted;
}
function _n(e, t, n = !1) {
  const o = e.children, s = t.children;
  if (T(o) && T(s))
    for (let r = 0; r < o.length; r++) {
      const i = o[r];
      let l = s[r];
      l.shapeFlag & 1 && !l.dynamicChildren && ((l.patchFlag <= 0 || l.patchFlag === 32) && (l = s[r] = qe(s[r]), l.el = i.el), !n && l.patchFlag !== -2 && _n(i, l)), l.type === sn && (l.patchFlag === -1 && (l = s[r] = qe(l)), l.el = i.el), l.type === ye && !l.el && (l.el = i.el), process.env.NODE_ENV !== "production" && l.el && (l.el.__vnode = l);
    }
}
function pc(e) {
  const t = e.slice(), n = [0];
  let o, s, r, i, l;
  const f = e.length;
  for (o = 0; o < f; o++) {
    const d = e[o];
    if (d !== 0) {
      if (s = n[n.length - 1], e[s] < d) {
        t[o] = s, n.push(o);
        continue;
      }
      for (r = 0, i = n.length - 1; r < i; )
        l = r + i >> 1, e[n[l]] < d ? r = l + 1 : i = l;
      d < e[n[r]] && (r > 0 && (t[o] = n[r - 1]), n[r] = o);
    }
  }
  for (r = n.length, i = n[r - 1]; r-- > 0; )
    n[r] = i, i = t[i];
  return n;
}
function Fo(e) {
  const t = e.subTree.component;
  if (t)
    return t.asyncDep && !t.asyncResolved ? t : Fo(t);
}
function ms(e) {
  if (e)
    for (let t = 0; t < e.length; t++)
      e[t].flags |= 8;
}
function kt(e) {
  if (e.placeholder)
    return e.placeholder;
  const t = e.component;
  if (t)
    return kt(t.subTree);
  const n = e.suspense;
  return n && n.activeBranch ? kt(n.activeBranch) : null;
}
const Pr = (e) => e.__isSuspense, dc = /* @__PURE__ */ Symbol("_deferredEnter");
function hc(e, t) {
  t && t.pendingBranch ? T(e) ? t.effects.push(...e) : t.effects.push(e) : io(e);
}
const ve = /* @__PURE__ */ Symbol.for("v-fgt"), sn = /* @__PURE__ */ Symbol.for("v-txt"), ye = /* @__PURE__ */ Symbol.for("v-cmt"), vn = /* @__PURE__ */ Symbol.for("v-stc"), gt = [];
let _e = null;
function gc(e = !1) {
  gt.push(_e = e ? null : []);
}
function Mr() {
  gt.pop(), _e = gt[gt.length - 1] || null;
}
let Xt = 1;
function _s(e, t = !1) {
  Xt += e, e < 0 && _e && t && (_e.hasOnce = !0);
}
function mc(e) {
  return e.dynamicChildren = Xt > 0 ? _e || at : null, Mr(), Xt > 0 && _e && _e.push(e), e;
}
function _c(e, t, n, o, s, r) {
  return mc(
    Rr(
      e,
      t,
      n,
      o,
      s,
      r,
      !0
    )
  );
}
function Ln(e) {
  return e ? e.__v_isVNode === !0 : !1;
}
function It(e, t) {
  if (process.env.NODE_ENV !== "production" && t.shapeFlag & 6 && e.component) {
    const n = ut.get(t.type);
    if (n && n.has(e.component))
      return e.shapeFlag &= -257, t.shapeFlag &= -513, !1;
  }
  return e.type === t.type && e.key === t.key;
}
const vc = (...e) => Fr(
  ...e
), Ir = ({ key: e }) => e ?? null, En = ({
  ref: e,
  ref_key: t,
  ref_for: n
}) => (typeof e == "number" && (e = "" + e), e != null ? J(e) || /* @__PURE__ */ ne(e) || A(e) ? { i: me, r: e, k: t, f: !!n } : e : null);
function Rr(e, t = null, n = null, o = 0, s = null, r = e === ve ? 0 : 1, i = !1, l = !1) {
  const f = {
    __v_isVNode: !0,
    __v_skip: !0,
    type: e,
    props: t,
    key: t && Ir(t),
    ref: t && En(t),
    scopeId: ar,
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
    shapeFlag: r,
    patchFlag: o,
    dynamicProps: s,
    dynamicChildren: null,
    appContext: null,
    ctx: me
  };
  if (l ? (Tn(f, n), r & 128 && e.normalize(f)) : n && (f.shapeFlag |= J(n) ? 8 : 16), process.env.NODE_ENV !== "production" && f.key !== f.key && y("VNode created with invalid key (NaN). VNode type:", f.type), process.env.NODE_ENV !== "production" && t && f.shapeFlag & 1) {
    const d = t.innerHTML != null ? "innerHTML" : t.textContent != null ? "textContent" : null;
    d && Ec(f.children) && y(
      `The \`${d}\` prop on <${f.type}> will override its children. Remove either the \`${d}\` prop or the children.`
    );
  }
  return Xt > 0 && // avoid a block node from tracking itself
  !i && // has current parent block
  _e && // presence of a patch flag indicates this node needs patching on updates.
  // component nodes also should always be patched, because even if the
  // component doesn't need to update, it needs to persist the instance on to
  // the next vnode so that it can be properly unmounted later.
  (f.patchFlag > 0 || r & 6) && // the EVENTS flag is only for hydration and if it is the only flag, the
  // vnode should not be considered dynamic due to handler caching.
  f.patchFlag !== 32 && _e.push(f), f;
}
function Ec(e) {
  return J(e) ? e !== "" : T(e) ? e.length > 0 : !1;
}
const mt = process.env.NODE_ENV !== "production" ? vc : Fr;
function Fr(e, t = null, n = null, o = 0, s = null, r = !1) {
  if ((!e || e === Sl) && (process.env.NODE_ENV !== "production" && !e && y(`Invalid vnode type when creating vnode: ${e}.`), e = ye), Ln(e)) {
    const l = rt(
      e,
      t,
      !0
      /* mergeRef: true */
    );
    return n && Tn(l, n), Xt > 0 && !r && _e && (l.shapeFlag & 6 ? _e[_e.indexOf(e)] = l : _e.push(l)), l.patchFlag = -2, l;
  }
  if (Wr(e) && (e = e.__vccOpts), t) {
    t = Nc(t);
    let { class: l, style: f } = t;
    l && !J(l) && (t.class = wo(l)), B(f) && (/* @__PURE__ */ bn(f) && !T(f) && (f = X({}, f)), t.style = Oo(f));
  }
  const i = J(e) ? 1 : Pr(e) ? 128 : Fn(e) ? 64 : B(e) ? 4 : A(e) ? 2 : 0;
  return process.env.NODE_ENV !== "production" && i & 4 && /* @__PURE__ */ bn(e) && (e = /* @__PURE__ */ M(e), y(
    "Vue received a Component that was made a reactive object. This can lead to unnecessary performance overhead and should be avoided by marking the component with `markRaw` or using `shallowRef` instead of `ref`.",
    `
Component that was made reactive: `,
    e
  )), Rr(
    e,
    t,
    n,
    o,
    s,
    i,
    r,
    !0
  );
}
function Nc(e) {
  return e ? /* @__PURE__ */ bn(e) ? X({}, e) : Vr(e) ? X({}, e[_o] || e) : e : null;
}
function rt(e, t, n = !1, o = !1) {
  const { props: s, ref: r, patchFlag: i, children: l, transition: f } = e, d = t ? yc(s || {}, t) : s, a = {
    __v_isVNode: !0,
    __v_skip: !0,
    type: e.type,
    props: d,
    key: d && Ir(d),
    ref: t && t.ref ? (
      // #2078 in the case of <component :is="vnode" ref="extra"/>
      // if the vnode itself already has a ref, cloneVNode will need to merge
      // the refs so the single vnode can be set on multiple refs
      n && r ? T(r) ? r.concat(En(t)) : [r, En(t)] : En(t)
    ) : r,
    scopeId: e.scopeId,
    slotScopeIds: e.slotScopeIds,
    children: process.env.NODE_ENV !== "production" && i === -1 && T(l) ? l.map(jr) : l,
    target: e.target,
    targetStart: e.targetStart,
    targetAnchor: e.targetAnchor,
    staticCount: e.staticCount,
    shapeFlag: e.shapeFlag,
    // if the vnode is cloned with extra props, we can no longer assume its
    // existing patch flag to be reliable and need to add the FULL_PROPS flag.
    // note: preserve flag for fragments since they use the flag for children
    // fast paths only.
    patchFlag: t && e.type !== ve ? i === -1 ? 16 : i | 16 : i,
    dynamicProps: e.dynamicProps,
    dynamicChildren: e.dynamicChildren,
    appContext: e.appContext,
    dirs: e.dirs,
    transition: f,
    // These should technically only be non-null on mounted VNodes. However,
    // they *should* be copied for kept-alive vnodes. So we just always copy
    // them since them being non-null during a mount doesn't affect the logic as
    // they will simply be overwritten.
    component: e.component,
    suspense: e.suspense,
    ssContent: e.ssContent && rt(e.ssContent),
    ssFallback: e.ssFallback && rt(e.ssFallback),
    placeholder: e.placeholder,
    el: e.el,
    anchor: e.anchor,
    ctx: e.ctx,
    ce: e.ce,
    cacheIndex: e.cacheIndex
  };
  return f && o && Kt(
    a,
    f.clone(a)
  ), a;
}
function jr(e) {
  const t = rt(e);
  return T(e.children) && (t.children = e.children.map(jr)), t;
}
function bc(e = " ", t = 0) {
  return mt(sn, null, e, t);
}
function xe(e) {
  return e == null || typeof e == "boolean" ? mt(ye) : T(e) ? mt(
    ve,
    null,
    // #3666, avoid reference pollution when reusing vnode
    e.slice()
  ) : Ln(e) ? qe(e) : mt(sn, null, String(e));
}
function qe(e) {
  return e.el === null && e.patchFlag !== -1 || e.memo ? e : rt(e);
}
function Tn(e, t) {
  let n = 0;
  const { shapeFlag: o } = e;
  if (t == null)
    t = null;
  else if (T(t))
    n = 16;
  else if (typeof t == "object")
    if (o & 65) {
      const s = t.default;
      s && (s._c && (s._d = !1), Tn(e, s()), s._c && (s._d = !0));
      return;
    } else {
      n = 32;
      const s = t._;
      !s && !Vr(t) ? t._ctx = me : s === 3 && me && (me.slots._ === 1 ? t._ = 1 : (t._ = 2, e.patchFlag |= 1024));
    }
  else if (A(t)) {
    if (o & 65) {
      Tn(e, { default: t });
      return;
    }
    t = { default: t, _ctx: me }, n = 32;
  } else
    t = String(t), o & 64 ? (n = 16, t = [bc(t)]) : n = 8;
  e.children = t, e.shapeFlag |= n;
}
function yc(...e) {
  const t = {};
  for (let n = 0; n < e.length; n++) {
    const o = e[n];
    for (const s in o)
      if (s === "class")
        t.class !== o.class && (t.class = wo([t.class, o.class]));
      else if (s === "style")
        t.style = Oo([t.style, o.style]);
      else if (en(s)) {
        const r = t[s], i = o[s];
        i && r !== i && !(T(r) && r.includes(i)) ? t[s] = r ? [].concat(r, i) : i : i == null && r == null && // mergeProps({ 'onUpdate:modelValue': undefined }) should not retain
        // the model listener.
        !qt(s) && (t[s] = i);
      } else s !== "" && (t[s] = o[s]);
  }
  return t;
}
function Ie(e, t, n, o = null) {
  Te(e, t, 7, [
    n,
    o
  ]);
}
const Oc = /* @__PURE__ */ br();
let Hr = 0;
function wc() {
  return Hr;
}
function Dc(e, t, n) {
  const o = e.type, s = (t ? t.appContext : e.appContext) || Oc, r = {
    uid: Hr++,
    vnode: e,
    type: o,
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
    scope: new Is(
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
    propsOptions: Cr(o, s),
    emitsOptions: yr(o, s),
    // emit
    emit: null,
    // to be set immediately
    emitted: null,
    // props default value
    propsDefaults: k,
    // inheritAttrs
    inheritAttrs: o.inheritAttrs,
    // state
    ctx: k,
    data: k,
    props: k,
    attrs: k,
    slots: k,
    refs: k,
    setupState: k,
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
  return process.env.NODE_ENV !== "production" ? r.ctx = Al(r) : r.ctx = { _: r }, r.root = t ? t.root : r, r.emit = Bl.bind(null, r), e.ce && e.ce(r), r;
}
let oe = null;
const Lr = () => oe || me;
let An, Zt;
{
  const e = tn(), t = (n, o) => {
    let s;
    return (s = e[n]) || (s = e[n] = []), s.push(o), (r) => {
      s.length > 1 ? s.forEach((i) => i(r)) : s[0](r);
    };
  };
  An = t(
    "__VUE_INSTANCE_SETTERS__",
    (n) => oe = n
  ), Zt = t(
    "__VUE_SSR_SETTERS__",
    (n) => Qt = n
  );
}
const rn = (e) => {
  const t = oe;
  return An(e), e.scope.on(), () => {
    e.scope.off(), An(t);
  };
}, vs = () => {
  oe && oe.scope.off(), An(null);
}, xc = /* @__PURE__ */ Ze("slot,component");
function mo(e, { isNativeTag: t }) {
  (xc(e) || t(e)) && y(
    "Do not use built-in or reserved HTML elements as component id: " + e
  );
}
function Ur(e) {
  return e.vnode.shapeFlag & 4;
}
let Qt = !1;
function Vc(e, t = !1, n = !1) {
  t && Zt(t);
  const { props: o, children: s } = e.vnode, r = Ur(e);
  Yl(e, o, r, t), ic(e, s, n || t);
  const i = r ? Sc(e, t) : void 0;
  return t && Zt(!1), i;
}
function Sc(e, t) {
  const n = e.type;
  if (process.env.NODE_ENV !== "production") {
    if (n.name && mo(n.name, e.appContext.config), n.components) {
      const s = Object.keys(n.components);
      for (let r = 0; r < s.length; r++)
        mo(s[r], e.appContext.config);
    }
    if (n.directives) {
      const s = Object.keys(n.directives);
      for (let r = 0; r < s.length; r++)
        pr(s[r]);
    }
    n.compilerOptions && Cc() && y(
      '"compilerOptions" is only supported when using a build of Vue that includes the runtime compiler. Since you are using a runtime-only build, the options should be passed via your build tool config instead.'
    );
  }
  e.accessCache = /* @__PURE__ */ Object.create(null), e.proxy = new Proxy(e.ctx, vr), process.env.NODE_ENV !== "production" && $l(e);
  const { setup: o } = n;
  if (o) {
    Ne();
    const s = e.setupContext = o.length > 1 ? Ac(e) : null, r = rn(e), i = Vt(
      o,
      e,
      0,
      [
        process.env.NODE_ENV !== "production" ? /* @__PURE__ */ je(e.props) : e.props,
        s
      ]
    ), l = No(i);
    if (be(), r(), (l || e.sp) && !Wt(e) && mr(e), l) {
      if (i.then(vs, vs), t)
        return i.then((f) => {
          Zt(!0);
          try {
            Es(e, f, t);
          } finally {
            Zt(!1);
          }
        }).catch((f) => {
          nn(f, e, 0, void 0, !0), e.ssrRender = (d, a) => a("<!---->");
        });
      if (e.asyncDep = i, process.env.NODE_ENV !== "production" && !e.suspense) {
        const f = ln(e, n);
        y(
          `Component <${f}>: setup function returned a promise, but no <Suspense> boundary was found in the parent component tree. A component with async setup() must be nested in a <Suspense> in order to be rendered.`
        );
      }
    } else
      Es(e, i, t);
  } else
    Kr(e, t);
}
function Es(e, t, n) {
  A(t) ? e.type.__ssrInlineRender ? e.ssrRender = t : e.render = t : B(t) ? (process.env.NODE_ENV !== "production" && Ln(t) && y(
    "setup() should not return VNodes directly - return a render function instead."
  ), process.env.NODE_ENV !== "production" && (e.devtoolsRawSetupState = t), e.setupState = tr(t), process.env.NODE_ENV !== "production" && Pl(e)) : process.env.NODE_ENV !== "production" && t !== void 0 && y(
    `setup() should return an object. Received: ${t === null ? "null" : typeof t}`
  ), Kr(e, n);
}
const Cc = () => !0;
function Kr(e, t, n) {
  const o = e.type;
  e.render || (e.render = o.render || te);
  {
    const s = rn(e);
    Ne();
    try {
      Il(e);
    } finally {
      be(), s();
    }
  }
  process.env.NODE_ENV !== "production" && !o.render && e.render === te && !t && (o.template ? y(
    'Component provided template option but runtime compilation is not supported in this build of Vue. Configure your bundler to alias "vue" to "vue/dist/vue.esm-bundler.js".'
  ) : y("Component is missing template or render function: ", o));
}
const _o = /* @__PURE__ */ Symbol(), Ns = process.env.NODE_ENV !== "production" ? {
  get(e, t) {
    return Sn(), ee(e, "get", ""), t === _o ? e : e[t];
  },
  set() {
    return y("setupContext.attrs is readonly."), !1;
  },
  deleteProperty() {
    return y("setupContext.attrs is readonly."), !1;
  }
} : {
  get(e, t) {
    return ee(e, "get", ""), t === _o ? e : e[t];
  }
};
function Tc(e) {
  return new Proxy(e.slots, {
    get(t, n) {
      return ee(e, "get", "$slots"), t[n];
    }
  });
}
function Ac(e) {
  const t = (n) => {
    if (process.env.NODE_ENV !== "production" && (e.exposed && y("expose() should be called only once per setup()."), n != null)) {
      let o = typeof n;
      o === "object" && (T(n) ? o = "array" : /* @__PURE__ */ ne(n) && (o = "ref")), o !== "object" && y(
        `expose() should be passed a plain object, received ${o}.`
      );
    }
    e.exposed = n || {};
  };
  if (process.env.NODE_ENV !== "production") {
    let n, o;
    return Object.freeze({
      get attrs() {
        return n || (n = new Proxy(e.attrs, Ns));
      },
      get slots() {
        return o || (o = Tc(e));
      },
      get emit() {
        return (s, ...r) => e.emit(s, ...r);
      },
      expose: t
    });
  } else
    return {
      attrs: new Proxy(e.attrs, Ns),
      slots: e.slots,
      emit: e.emit,
      expose: t
    };
}
function jo(e) {
  return e.exposed ? e.exposeProxy || (e.exposeProxy = new Proxy(tr(Mi(e.exposed)), {
    get(t, n) {
      if (n in t)
        return t[n];
      if (n in ht)
        return ht[n](e);
    },
    has(t, n) {
      return n in t || n in ht;
    }
  })) : e.proxy;
}
const $c = /(?:^|[-_])\w/g, Pc = (e) => e.replace($c, (t) => t.toUpperCase()).replace(/[-_]/g, "");
function Br(e, t = !0) {
  return A(e) ? e.displayName || e.name : e.name || t && e.__name;
}
function ln(e, t, n = !1) {
  let o = Br(t);
  if (!o && t.__file) {
    const s = t.__file.match(/([^/\\]+)\.\w+$/);
    s && (o = s[1]);
  }
  if (!o && e) {
    const s = (r) => {
      for (const i in r)
        if (r[i] === t)
          return i;
    };
    o = s(e.components) || e.parent && s(
      e.parent.type.components
    ) || s(e.appContext.components);
  }
  return o ? Pc(o) : n ? "App" : "Anonymous";
}
function Wr(e) {
  return A(e) && "__vccOpts" in e;
}
const Mc = (e, t) => {
  const n = /* @__PURE__ */ ji(e, t, Qt);
  if (process.env.NODE_ENV !== "production") {
    const o = Lr();
    o && o.appContext.config.warnRecursiveComputed && (n._warnRecursive = !0);
  }
  return n;
};
function Ic() {
  if (process.env.NODE_ENV === "production" || typeof window > "u")
    return;
  const e = { style: "color:#3ba776" }, t = { style: "color:#1677ff" }, n = { style: "color:#f5222d" }, o = { style: "color:#eb2f96" }, s = {
    __vue_custom_formatter: !0,
    header(p) {
      if (!B(p))
        return null;
      if (p.__isVue)
        return ["div", e, "VueInstance"];
      if (/* @__PURE__ */ ne(p)) {
        Ne();
        const g = p.value;
        return be(), [
          "div",
          {},
          ["span", e, a(p)],
          "<",
          l(g),
          ">"
        ];
      } else {
        if (/* @__PURE__ */ Je(p))
          return [
            "div",
            {},
            ["span", e, /* @__PURE__ */ de(p) ? "ShallowReactive" : "Reactive"],
            "<",
            l(p),
            `>${/* @__PURE__ */ Ce(p) ? " (readonly)" : ""}`
          ];
        if (/* @__PURE__ */ Ce(p))
          return [
            "div",
            {},
            ["span", e, /* @__PURE__ */ de(p) ? "ShallowReadonly" : "Readonly"],
            "<",
            l(p),
            ">"
          ];
      }
      return null;
    },
    hasBody(p) {
      return p && p.__isVue;
    },
    body(p) {
      if (p && p.__isVue)
        return [
          "div",
          {},
          ...r(p.$)
        ];
    }
  };
  function r(p) {
    const g = [];
    p.type.props && p.props && g.push(i("props", /* @__PURE__ */ M(p.props))), p.setupState !== k && g.push(i("setup", p.setupState)), p.data !== k && g.push(i("data", /* @__PURE__ */ M(p.data)));
    const x = f(p, "computed");
    x && g.push(i("computed", x));
    const D = f(p, "inject");
    return D && g.push(i("injected", D)), g.push([
      "div",
      {},
      [
        "span",
        {
          style: o.style + ";opacity:0.66"
        },
        "$ (internal): "
      ],
      ["object", { object: p }]
    ]), g;
  }
  function i(p, g) {
    return g = X({}, g), Object.keys(g).length ? [
      "div",
      { style: "line-height:1.25em;margin-bottom:0.6em" },
      [
        "div",
        {
          style: "color:#476582"
        },
        p
      ],
      [
        "div",
        {
          style: "padding-left:1.25em"
        },
        ...Object.keys(g).map((x) => [
          "div",
          {},
          ["span", o, x + ": "],
          l(g[x], !1)
        ])
      ]
    ] : ["span", {}];
  }
  function l(p, g = !0) {
    return typeof p == "number" ? ["span", t, p] : typeof p == "string" ? ["span", n, JSON.stringify(p)] : typeof p == "boolean" ? ["span", o, p] : B(p) ? ["object", { object: g ? /* @__PURE__ */ M(p) : p }] : ["span", n, String(p)];
  }
  function f(p, g) {
    const x = p.type;
    if (A(x))
      return;
    const D = {};
    for (const S in p.ctx)
      d(x, S, g) && (D[S] = p.ctx[S]);
    return D;
  }
  function d(p, g, x) {
    const D = p[x];
    if (T(D) && D.includes(g) || B(D) && g in D || p.extends && d(p.extends, g, x) || p.mixins && p.mixins.some((S) => d(S, g, x)))
      return !0;
  }
  function a(p) {
    return /* @__PURE__ */ de(p) ? "ShallowRef" : p.effect ? "ComputedRef" : "Ref";
  }
  window.devtoolsFormatters ? window.devtoolsFormatters.push(s) : window.devtoolsFormatters = [s];
}
const bs = "3.5.47", Ye = process.env.NODE_ENV !== "production" ? y : te;
process.env.NODE_ENV;
process.env.NODE_ENV;
/**
* @vue/runtime-dom v3.5.47
* (c) 2018-present Yuxi (Evan) You and Vue contributors
* @license MIT
**/
let vo;
const ys = typeof window < "u" && window.trustedTypes;
if (ys)
  try {
    vo = /* @__PURE__ */ ys.createPolicy("vue", {
      createHTML: (e) => e
    });
  } catch (e) {
    process.env.NODE_ENV !== "production" && Ye(`Error creating trusted types policy: ${e}`);
  }
const kr = vo ? (e) => vo.createHTML(e) : (e) => e, Rc = "http://www.w3.org/2000/svg", Fc = "http://www.w3.org/1998/Math/MathML", Ke = typeof document < "u" ? document : null, Os = Ke && /* @__PURE__ */ Ke.createElement("template"), jc = {
  insert: (e, t, n) => {
    t.insertBefore(e, n || null);
  },
  remove: (e) => {
    const t = e.parentNode;
    t && t.removeChild(e);
  },
  createElement: (e, t, n, o) => {
    const s = t === "svg" ? Ke.createElementNS(Rc, e) : t === "mathml" ? Ke.createElementNS(Fc, e) : n ? Ke.createElement(e, { is: n }) : Ke.createElement(e);
    return e === "select" && o && o.multiple != null && s.setAttribute("multiple", o.multiple), s;
  },
  createText: (e) => Ke.createTextNode(e),
  createComment: (e) => Ke.createComment(e),
  setText: (e, t) => {
    e.nodeValue = t;
  },
  setElementText: (e, t) => {
    e.textContent = t;
  },
  parentNode: (e) => e.parentNode,
  nextSibling: (e) => e.nextSibling,
  querySelector: (e) => Ke.querySelector(e),
  setScopeId(e, t) {
    e.setAttribute(t, "");
  },
  // __UNSAFE__
  // Reason: innerHTML.
  // Static content here can only come from compiled templates.
  // As long as the user only uses trusted templates, this is safe.
  insertStaticContent(e, t, n, o, s, r) {
    const i = n ? n.previousSibling : t.lastChild;
    if (s && (s === r || s.nextSibling))
      for (; t.insertBefore(s.cloneNode(!0), n), !(s === r || !(s = s.nextSibling)); )
        ;
    else {
      Os.innerHTML = kr(
        o === "svg" ? `<svg>${e}</svg>` : o === "mathml" ? `<math>${e}</math>` : e
      );
      const l = Os.content;
      if (o === "svg" || o === "mathml") {
        const f = l.firstChild;
        for (; f.firstChild; )
          l.appendChild(f.firstChild);
        l.removeChild(f);
      }
      t.insertBefore(l, n);
    }
    return [
      // first
      i ? i.nextSibling : t.firstChild,
      // last
      n ? n.previousSibling : t.lastChild
    ];
  }
}, Hc = /* @__PURE__ */ Symbol("_vtc");
function Lc(e, t, n) {
  const o = e[Hc];
  o && (t = (t ? [t, ...o] : [...o]).join(" ")), t == null ? e.removeAttribute("class") : n ? e.setAttribute("class", t) : e.className = t;
}
const ws = /* @__PURE__ */ Symbol("_vod"), Uc = /* @__PURE__ */ Symbol("_vsh"), Kc = /* @__PURE__ */ Symbol(process.env.NODE_ENV !== "production" ? "CSS_VAR_TEXT" : "");
process.env.NODE_ENV;
const Bc = /(?:^|;)\s*display\s*:/;
function Wc(e, t, n) {
  const o = e.style, s = J(n);
  let r = !1;
  if (n && !s) {
    if (t)
      if (J(t))
        for (const i of t.split(";")) {
          const l = i.slice(0, i.indexOf(":")).trim();
          n[l] == null && jt(o, l, "");
        }
      else
        for (const i in t)
          n[i] == null && jt(o, i, "");
    for (const i in n) {
      i === "display" && (r = !0);
      const l = n[i];
      l != null ? Gc(
        e,
        i,
        !J(t) && t ? t[i] : void 0,
        l
      ) || jt(o, i, l) : jt(o, i, "");
    }
  } else if (s) {
    if (t !== n) {
      const i = o[Kc];
      i && (n += ";" + i), o.cssText = n, r = Bc.test(n);
    }
  } else t && e.removeAttribute("style");
  ws in e && ((!s || t !== n) && (e[ws] = r ? o.display : ""), e[Uc] && (o.display = "none"));
}
const kc = /[^\\];\s*$/, dn = /\s*!important$/;
function jt(e, t, n) {
  if (T(n))
    n.forEach((o) => jt(e, t, o));
  else if (n == null && (n = ""), process.env.NODE_ENV !== "production" && kc.test(n) && Ye(
    `Unexpected semicolon at the end of '${t}' style value: '${n}'`
  ), t.startsWith("--"))
    dn.test(n) ? e.setProperty(t, n.replace(dn, ""), "important") : e.setProperty(t, n);
  else {
    const o = qc(e, t);
    dn.test(n) ? e.setProperty(
      st(o),
      n.replace(dn, ""),
      "important"
    ) : e[o] = n;
  }
}
const Ds = ["Webkit", "Moz", "ms"], Zn = {};
function qc(e, t) {
  const n = Zn[t];
  if (n)
    return n;
  let o = pe(t);
  if (o !== "filter" && o in e)
    return Zn[t] = o;
  o = Pn(o);
  for (let s = 0; s < Ds.length; s++) {
    const r = Ds[s] + o;
    if (r in e)
      return Zn[t] = r;
  }
  return t;
}
function Gc(e, t, n, o) {
  return e.tagName === "TEXTAREA" && (t === "width" || t === "height") && J(o) && n === o;
}
const xs = "http://www.w3.org/1999/xlink";
function Vs(e, t, n, o, s, r = pi(t)) {
  o && t.startsWith("xlink:") ? n == null ? e.removeAttributeNS(xs, t.slice(6, t.length)) : e.setAttributeNS(xs, t, n) : n == null || r && !Ms(n) ? e.removeAttribute(t) : e.setAttribute(
    t,
    r ? "" : ze(n) ? String(n) : n
  );
}
function Ss(e, t, n, o, s) {
  if (t === "innerHTML" || t === "textContent") {
    n != null && (e[t] = t === "innerHTML" ? kr(n) : n);
    return;
  }
  const r = e.tagName;
  if (t === "value" && r !== "PROGRESS" && // custom elements may use _value internally
  !r.includes("-")) {
    const l = r === "OPTION" ? e.getAttribute("value") || "" : e.value, f = n == null ? (
      // #11647: value should be set as empty string for null and undefined,
      // but <input type="checkbox"> should be set as 'on'.
      e.type === "checkbox" ? "on" : ""
    ) : String(n);
    (l !== f || !("_value" in e)) && (e.value = f), n == null && e.removeAttribute(t), e._value = n;
    return;
  }
  let i = !1;
  if (n === "" || n == null) {
    const l = typeof e[t];
    l === "boolean" ? n = Ms(n) : n == null && l === "string" ? (n = "", i = !0) : l === "number" && (n = 0, i = !0);
  }
  try {
    e[t] = n;
  } catch (l) {
    process.env.NODE_ENV !== "production" && !i && Ye(
      `Failed setting prop "${t}" on <${r.toLowerCase()}>: value ${n} is invalid.`,
      l
    );
  }
  i && e.removeAttribute(s || t);
}
function Jc(e, t, n, o) {
  e.addEventListener(t, n, o);
}
function Yc(e, t, n, o) {
  e.removeEventListener(t, n, o);
}
const Cs = /* @__PURE__ */ Symbol("_vei");
function zc(e, t, n, o, s = null) {
  const r = e[Cs] || (e[Cs] = {}), i = r[t];
  if (o && i)
    i.value = process.env.NODE_ENV !== "production" ? Ts(o, t) : o;
  else {
    const [l, f] = Qc(t);
    if (o) {
      const d = r[t] = nf(
        process.env.NODE_ENV !== "production" ? Ts(o, t) : o,
        s
      );
      Jc(e, l, d, f);
    } else i && (Yc(e, l, i, f), r[t] = void 0);
  }
}
const Xc = /(Once|Passive|Capture)$/, Zc = /^on:?(?:Once|Passive|Capture)$/;
function Qc(e) {
  let t, n;
  for (; (n = e.match(Xc)) && !Zc.test(e); )
    t || (t = {}), e = e.slice(0, e.length - n[1].length), t[n[1].toLowerCase()] = !0;
  return [e[2] === ":" ? e.slice(3) : st(e.slice(2)), t];
}
let Qn = 0;
const ef = /* @__PURE__ */ Promise.resolve(), tf = () => Qn || (ef.then(() => Qn = 0), Qn = Date.now());
function nf(e, t) {
  const n = (o) => {
    if (!o._vts)
      o._vts = Date.now();
    else if (o._vts <= n.attached)
      return;
    const s = n.value;
    if (T(s)) {
      const r = o.stopImmediatePropagation;
      o.stopImmediatePropagation = () => {
        r.call(o), o._stopped = !0;
      };
      const i = s.slice(), l = [o];
      for (let f = 0; f < i.length && !o._stopped; f++) {
        const d = i[f];
        d && Te(
          d,
          t,
          5,
          l
        );
      }
    } else
      Te(
        s,
        t,
        5,
        [o]
      );
  };
  return n.value = e, n.attached = tf(), n;
}
function Ts(e, t) {
  return A(e) || T(e) ? e : (Ye(
    `Wrong type passed as event handler to ${t} - did you forget @ or : in front of your prop?
Expected function or array of functions, received type ${typeof e}.`
  ), te);
}
const As = (e) => e.charCodeAt(0) === 111 && e.charCodeAt(1) === 110 && // lowercase letter
e.charCodeAt(2) > 96 && e.charCodeAt(2) < 123, of = (e, t, n, o, s, r) => {
  const i = s === "svg";
  t === "class" ? Lc(e, o, i) : t === "style" ? Wc(e, n, o) : en(t) ? qt(t) || zc(e, t, n, o, r) : (t[0] === "." ? (t = t.slice(1), !0) : t[0] === "^" ? (t = t.slice(1), !1) : sf(e, t, o, i)) ? (Ss(e, t, o), !e.tagName.includes("-") && (t === "value" || t === "checked" || t === "selected") && Vs(e, t, o, i, r, t !== "value")) : /* #11081 force set props for possible async custom element */ e._isVueCE && // #12408 check if it's declared prop or it's async custom element
  (rf(e, t) || // @ts-expect-error _def is private
  e._def.__asyncLoader && (/[A-Z]/.test(t) || !J(o))) ? Ss(e, pe(t), o, r, t) : (t === "true-value" ? e._trueValue = o : t === "false-value" && (e._falseValue = o), Vs(e, t, o, i));
};
function sf(e, t, n, o) {
  if (o)
    return !!(t === "innerHTML" || t === "textContent" || t in e && As(t) && A(n));
  if (t === "spellcheck" || t === "draggable" || t === "translate" || t === "autocorrect" || t === "sandbox" && e.tagName === "IFRAME" || t === "form" || t === "list" && e.tagName === "INPUT" || t === "type" && e.tagName === "TEXTAREA")
    return !1;
  if (t === "width" || t === "height") {
    const s = e.tagName;
    if (s === "IMG" || s === "VIDEO" || s === "CANVAS" || s === "SOURCE")
      return !1;
  }
  return As(t) && J(n) ? !1 : t in e;
}
function rf(e, t) {
  const n = (
    // @ts-expect-error _def is private
    e._def.props
  );
  if (!n)
    return !1;
  const o = pe(t);
  return Array.isArray(n) ? n.some((s) => pe(s) === o) : Object.keys(n).some((s) => pe(s) === o);
}
const lf = /* @__PURE__ */ X({ patchProp: of }, jc);
let $s;
function cf() {
  return $s || ($s = fc(lf));
}
const ff = ((...e) => {
  const t = cf().createApp(...e);
  process.env.NODE_ENV !== "production" && (af(t), pf(t));
  const { mount: n } = t;
  return t.mount = (o) => {
    const s = df(o);
    if (!s) return;
    const r = t._component;
    !A(r) && !r.render && !r.template && (r.template = s.innerHTML), s.nodeType === 1 && (s.textContent = "");
    const i = n(s, !1, uf(s));
    return s instanceof Element && (s.removeAttribute("v-cloak"), s.setAttribute("data-v-app", "")), i;
  }, t;
});
function uf(e) {
  if (e instanceof SVGElement)
    return "svg";
  if (typeof MathMLElement == "function" && e instanceof MathMLElement)
    return "mathml";
}
function af(e) {
  Object.defineProperty(e.config, "isNativeTag", {
    value: (t) => ci(t) || fi(t) || ui(t),
    writable: !1
  });
}
function pf(e) {
  {
    const t = e.config.isCustomElement;
    Object.defineProperty(e.config, "isCustomElement", {
      get() {
        return t;
      },
      set() {
        Ye(
          "The `isCustomElement` config option is deprecated. Use `compilerOptions.isCustomElement` instead."
        );
      }
    });
    const n = e.config.compilerOptions, o = 'The `compilerOptions` config option is only respected when using a build of Vue.js that includes the runtime compiler (aka "full build"). Since you are using the runtime-only build, `compilerOptions` must be passed to `@vue/compiler-dom` in the build setup instead.\n- For vue-loader: pass it via vue-loader\'s `compilerOptions` loader option.\n- For vue-cli: see https://cli.vuejs.org/guide/webpack.html#modifying-options-of-a-loader\n- For vite: pass it via @vitejs/plugin-vue options. See https://github.com/vitejs/vite-plugin-vue/tree/main/packages/plugin-vue#example-for-passing-options-to-vuecompiler-sfc';
    Object.defineProperty(e.config, "compilerOptions", {
      get() {
        return Ye(o), n;
      },
      set() {
        Ye(o);
      }
    });
  }
}
function df(e) {
  if (J(e)) {
    const t = document.querySelector(e);
    return process.env.NODE_ENV !== "production" && !t && Ye(
      `Failed to mount app: mount target selector "${e}" returned null.`
    ), t;
  }
  return process.env.NODE_ENV !== "production" && window.ShadowRoot && e instanceof window.ShadowRoot && e.mode === "closed" && Ye(
    'mounting on a ShadowRoot with `{mode: "closed"}` may lead to unpredictable bugs'
  ), e;
}
/**
* vue v3.5.47
* (c) 2018-present Yuxi (Evan) You and Vue contributors
* @license MIT
**/
function hf() {
  Ic();
}
process.env.NODE_ENV !== "production" && hf();
const gf = (e, t) => {
  const n = e.__vccOpts || e;
  for (const [o, s] of t)
    n[o] = s;
  return n;
}, mf = {}, _f = { "data-vue-bootstrap": "ready" };
function vf(e, t) {
  return gc(), _c("span", _f);
}
const Ef = /* @__PURE__ */ gf(mf, [["render", vf]]);
ff(Ef).mount("#vue-migration-root");
