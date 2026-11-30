"""Parse user-supplied ODE systems written as strings into numeric + symbolic form.

Accepted equation forms (one string per state variable)::

    "x' = -x + a*y + x**2*y"      "dx/dt = ..."      "xdot = ..."      "x: ..."

``^`` is read as power, ``ln`` as ``log``. Parameters are given as a dict
(``{"a": 0.08, "b": "3*pi/4"}``) or as ``"a=0.08"`` strings. Floats are turned into
exact rationals for the symbolic work (fixed points, conserved quantities) and
evaluated in double precision for numerics. Any symbol that is neither a state
variable, a parameter, nor the time variable ``t`` is reported as an error rather
than silently treated as zero.

A plain Python callable can be wrapped with :meth:`ODESystem.from_callable`; the
symbolic features are then unavailable and the numeric fall-backs are used.
"""
from __future__ import annotations

import re

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import convert_xor, parse_expr, standard_transformations

_TRANS = standard_transformations + (convert_xor,)
_LHS = [
    re.compile(r"^\s*d\s*([A-Za-z_]\w*)\s*/\s*dt\s*=(.*)$", re.S),
    re.compile(r"^\s*([A-Za-z_]\w*)\s*'\s*=(.*)$", re.S),
    re.compile(r"^\s*([A-Za-z_]\w*?)_?dot\s*=(.*)$", re.S),
    re.compile(r"^\s*([A-Za-z_]\w*)\s*:(.*)$", re.S),
]


def split_equation(eq):
    """'x' = rhs' -> ('x', 'rhs'). Returns (None, eq) if no left-hand side is recognised."""
    for pat in _LHS:
        m = pat.match(eq)
        if m:
            return m.group(1), m.group(2).strip()
    return None, eq.strip()


def parse_params(params):
    """dict or iterable of 'name=value' strings -> {name: sympy number/expression}."""
    if params is None:
        return {}
    if isinstance(params, str):
        params = [p for p in re.split(r"[,;]\s*", params) if p.strip()]
    if not isinstance(params, dict):
        d = {}
        for item in params:
            k, v = item.split("=", 1)
            d[k.strip()] = v.strip()
        params = d
    out = {}
    for k, v in params.items():
        if isinstance(v, str):
            val = parse_expr(v, {"pi": sp.pi, "e": sp.E}, transformations=_TRANS)
        else:
            val = v
        if isinstance(val, (float, sp.Float)):
            val = sp.nsimplify(float(val), rational=True)
        out[k] = sp.sympify(val)
    return out


def _ldict(names):
    d = {n: sp.Symbol(n, real=True) for n in names}
    d.setdefault("ln", sp.log)
    d.setdefault("pi", sp.pi)
    if "e" not in names:
        d["e"] = sp.E
    return d


class ODESystem:
    """An autonomous or time-dependent ODE system x' = F(t, x; p).

    Parameters
    ----------
    equations : list of str, or dict {var: rhs}
    params : dict or list of "name=value"; parameters left symbolic if ``keep_symbolic``
        lists them (used by continuation).
    variables : explicit variable order (needed only if the equations have no LHS).
    """

    def __init__(self, equations, params=None, variables=None, time="t", keep_symbolic=()):
        if isinstance(equations, str):
            equations = [e for e in re.split(r"[;\n]", equations) if e.strip()]
        if isinstance(equations, dict):
            names, rhs = list(equations.keys()), list(equations.values())
        else:
            pairs = [split_equation(e) for e in equations]
            names = [p[0] for p in pairs]
            rhs = [p[1] for p in pairs]
            if any(n is None for n in names):
                if variables is None or len(variables) != len(rhs):
                    raise ValueError("equations without a left-hand side need variables=[...] in order")
                names = list(variables)
        if variables is not None and list(variables) != names:
            order = [names.index(v) for v in variables]
            names = [names[i] for i in order]
            rhs = [rhs[i] for i in order]
        self.var_names = names
        self.params = parse_params(params)
        self.keep_symbolic = tuple(keep_symbolic)
        self.time_name = time
        allnames = list(names) + list(self.params) + list(self.keep_symbolic) + [time]
        ld = _ldict(allnames)
        self.vars = [ld[n] for n in names]
        self.t = ld[time]
        self.param_syms = {k: ld[k] for k in self.params}
        self.free_param_syms = [ld[k] for k in self.keep_symbolic]
        self.raw = [parse_expr(r, ld, transformations=_TRANS) if isinstance(r, str) else sp.sympify(r) for r in rhs]
        known = set(self.vars) | set(self.param_syms.values()) | set(self.free_param_syms) | {self.t}
        unknown = set().union(*[e.free_symbols for e in self.raw]) - known
        if unknown:
            raise ValueError(f"unknown symbols {sorted(map(str, unknown))}: give them as parameters")
        subs = {self.param_syms[k]: v for k, v in self.params.items() if k not in self.keep_symbolic}
        self.exprs = [sp.simplify(e.subs(subs)) if len(str(e)) < 400 else e.subs(subs) for e in self.raw]
        self.dim = len(self.vars)
        self.autonomous = all(self.t not in e.free_symbols for e in self.exprs)
        self._callable = None
        self._build()

    # ------------------------------------------------------------------ numerics
    def _build(self):
        args = [self.t] + self.vars + self.free_param_syms
        self._f = sp.lambdify(args, self.exprs, "numpy")
        self.jac_sym = sp.Matrix(self.exprs).jacobian(self.vars)
        self._J = sp.lambdify(args, self.jac_sym, "numpy")
        if self.free_param_syms:
            self.dF_dp_sym = sp.Matrix(self.exprs).jacobian(self.free_param_syms)
            self._Fp = sp.lambdify(args, self.dF_dp_sym, "numpy")

    @classmethod
    def from_callable(cls, F, dim, names=None, autonomous=True):
        """Wrap F(x) (autonomous) or F(t, x) as a numeric-only system."""
        self = cls.__new__(cls)
        self.var_names = list(names) if names else [f"x{i}" for i in range(dim)]
        self.dim = dim
        self.params, self.param_syms, self.free_param_syms, self.keep_symbolic = {}, {}, [], ()
        self.exprs = None
        self.autonomous = autonomous
        self._callable = (lambda t, x: np.asarray(F(x), float)) if autonomous else (lambda t, x: np.asarray(F(t, x), float))
        return self

    @property
    def symbolic(self):
        return self._callable is None

    def F(self, x, p=()):
        """Autonomous right-hand side F(x) (t = 0)."""
        return self.F_t(0.0, x, p)

    def F_t(self, t, x, p=()):
        if self._callable is not None:
            return self._callable(t, np.asarray(x, float))
        x = np.asarray(x, dtype=float)
        out = self._f(t, *x, *np.atleast_1d(p))
        if x.ndim == 1 and np.ndim(p) == 0 or (x.ndim == 1 and all(np.ndim(q) == 0 for q in np.atleast_1d(p))):
            try:
                return np.array(out, dtype=float)
            except (TypeError, ValueError):
                pass
        return np.array([np.broadcast_to(np.asarray(o, float), np.shape(x[0])) for o in out], dtype=float)

    def J(self, x, p=(), t=0.0):
        if self._callable is not None:
            from .fixedpoints import jacobian
            return jacobian(lambda z: self._callable(t, z), x)
        return np.array(self._J(t, *np.asarray(x, float), *np.atleast_1d(p)), dtype=float).reshape(self.dim, self.dim)

    def Fp(self, x, p, t=0.0):
        return np.array(self._Fp(t, *np.asarray(x, float), *np.atleast_1d(p)), dtype=float).reshape(self.dim, -1)

    def with_params(self, **new):
        """A copy with some parameter values replaced."""
        p = dict(self.params)
        p.update(new)
        return ODESystem([f"{n}' = {e}" for n, e in zip(self.var_names, self.raw)], p,
                         time=self.time_name, keep_symbolic=self.keep_symbolic)

    def __repr__(self):
        if self.exprs is None:
            return f"ODESystem(<callable>, dim={self.dim})"
        return "ODESystem(" + "; ".join(f"{n}' = {e}" for n, e in zip(self.var_names, self.exprs)) + ")"


def as_system(spec, params=None, **kw):
    """Accept an ODESystem, a list/dict of equation strings, or a callable F(x) (needs dim=)."""
    if isinstance(spec, ODESystem):
        return spec if not params else spec.with_params(**parse_params(params))
    if callable(spec):
        if "dim" not in kw:
            raise ValueError("a callable needs dim=")
        return ODESystem.from_callable(spec, kw.pop("dim"), **kw)
    return ODESystem(spec, params, **kw)
