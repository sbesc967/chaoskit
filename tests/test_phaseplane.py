"""phaseplane: fixed points, classification, conserved quantities, blow-up (course videos 3-37)."""
import numpy as np
import pytest
import sympy as sp

from chaoskit import phaseplane as pp


def _ev(fps, x):
    for d in fps:
        if np.allclose(d["x"], x, atol=1e-8):
            return d
    raise AssertionError(f"no fixed point at {x}: {[d['x'] for d in fps]}")


def test_linear_saddle_and_spiral_videos_22_23():
    s = pp.ODESystem(["x' = x + y", "y' = 3*x - y"])
    d = pp.fixed_points(s)[0]
    assert d["type"] == "saddle" and np.allclose(sorted(d["eigenvalues"].real), [-2, 2])
    # eigen-directions (1,1) for +2 and (1,-3) for -2: NOT orthogonal (lecturer said orthogonal)
    V = d["eigenvectors"][:, np.argsort(d["eigenvalues"].real)]
    assert abs(V[0, 1] - V[1, 1]) < 1e-12 and abs(V[1, 0] / V[0, 0] + 3) < 1e-12
    assert abs(V[:, 0] @ V[:, 1]) > 0.1
    s = pp.ODESystem(["x' = x - 2*y", "y' = 3*x + y"])
    d = pp.fixed_points(s)[0]
    assert d["type"] == "unstable spiral" and d["rotation"] == "counter-clockwise"
    assert np.allclose(sorted(d["eigenvalues"], key=np.imag), [1 - 1j * np.sqrt(6), 1 + 1j * np.sqrt(6)])
    assert d["trace"] == pytest.approx(2) and d["det"] == pytest.approx(7)


@pytest.mark.parametrize("J,typ", [([[-1, 0], [0, -3]], "stable node"), ([[0, 1], [-4, 0]], "center"),
                                   ([[-1, -2], [2, -1]], "stable spiral"), ([[2, 1], [1, 2]], "unstable node"),
                                   ([[1, 0], [0, 1]], "unstable star"), ([[-1, 1], [0, -1]], "stable degenerate node")])
def test_linear_zoo_videos_24_26(J, typ):
    s = pp.ODESystem([f"x' = {J[0][0]}*x + {J[0][1]}*y", f"y' = {J[1][0]}*x + {J[1][1]}*y"])
    assert pp.fixed_points(s)[0]["type"].startswith(typ)


@pytest.mark.parametrize("tau,det,region", [(-3, 2, "stable node"), (1, 1, "unstable spiral"), (0, 4, "centre"),
                                            (2, -3, "saddle")])
def test_trace_det_plane_video_26(tau, det, region):
    assert region in pp.trace_det_region(tau, det)


@pytest.mark.parametrize("eps,coord,typ", [(-0.5, 2 / 3, "stable node"), (0.5, 2.0, "stable node"), (0.9, 10.0, "stable"),
                                           (-2, 1 / 3, "saddle")])
def test_two_species_symmetric_videos_27_30(eps, coord, typ):
    s = pp.ODESystem(["a' = a*(1 - a + eps*b)", "b' = b*(1 - b + eps*a)"], {"eps": eps})
    fps = pp.fixed_points(s, box=[(-0.5, 12), (-0.5, 12)])
    d = _ev(fps, [coord, coord])
    assert d["type"].startswith(typ)
    if eps == -2:   # exclusion: (1,0) stable, interior saddle with eigenvalues -1 and +1/3
        assert np.allclose(sorted(d["eigenvalues"].real), [-1, 1 / 3])
        assert _ev(fps, [1, 0])["stable"]


def test_asymmetric_two_species_reconstructed_videos_31_32():
    s = pp.ODESystem(["a' = 3*a*(1 - a) - 2*a*b", "b' = b*(1 - b) + a*b/2"])
    fps = pp.fixed_points(s, box=[(-1, 3), (-1, 3)])
    assert len(fps) == 4
    d = _ev(fps, [0.25, 1.125])
    assert d["type"] == "stable spiral"
    assert np.allclose(d["J"], [[-0.75, -0.5], [0.5625, -1.125]])   # (2,2) entry is -9/8, not +9/8
    ev = sorted(d["eigenvalues"], key=np.imag)
    assert ev[1] == pytest.approx(-0.9375 + 0.4961j, abs=1e-4)
    assert ev[1] == pytest.approx(3 / 16 * (-5 + 1j * np.sqrt(7)), abs=1e-12)
    assert np.allclose(sorted(_ev(fps, [1, 0])["eigenvalues"].real), [-3, 1.5])
    assert np.allclose(sorted(_ev(fps, [0, 1])["eigenvalues"].real), [-1, 1])
    assert np.allclose(_ev(fps, [0, 0])["eigenvalues"].real, [3, 1])


def test_lotka_volterra_conserved_quantity_video_33():
    s = pp.ODESystem(["r' = 3*r - 2*r*f", "f' = -f + 2*r*f"])
    H = pp.conserved_quantities(s)
    assert len(H) == 1
    r, f = sp.symbols("r f", real=True)
    target = sp.log(r) + 3 * sp.log(f) - 2 * r - 2 * f
    assert sp.simplify(H[0] - target) == 0
    dev, h0 = pp.check_conserved(s, H[0], [1, 1], T=20)
    assert h0 == pytest.approx(-4.0) and dev < 1e-8
    d = _ev(pp.fixed_points(s, box=[(0, 3), (0, 3)]), [0.5, 1.5])
    assert d["type"].startswith("center") and np.allclose(abs(d["eigenvalues"].imag), np.sqrt(3))
    Hf = sp.lambdify((r, f), target)
    assert Hf(0.5, 1.5) == pytest.approx(-3.4768, abs=1e-4)


def test_conserved_quantity_search_other_systems():
    assert pp.conserved_quantities(pp.ODESystem(["x' = y", "y' = -x"]))[0] == sp.Symbol("x", real=True) ** 2 + sp.Symbol("y", real=True) ** 2
    assert pp.conserved_quantities(pp.ODESystem(["x' = -x + a*y + x**2*y", "y' = b - a*y - x**2*y"],
                                                {"a": 0.08, "b": 0.6})) == []
    # May-Leonard on alpha+beta=2: P/N^3 conserved, found as ln N1 + ln N2 + ln N3 - 3 ln(N1+N2+N3)
    s = pp.ODESystem(["N1' = N1*(1 - N1 - al*N2 - be*N3)", "N2' = N2*(1 - N2 - al*N3 - be*N1)",
                      "N3' = N3*(1 - N3 - al*N1 - be*N2)"], {"al": 0.5, "be": 1.5})
    H = pp.conserved_quantities(s, degree=1)
    assert len(H) == 1 and "log(N1 + N2 + N3)" in str(H[0])


@pytest.mark.parametrize("f,x0,t_star", [("x*(1-x)", -1, np.log(2)), ("2*x*(1-x)", -0.5, 0.5 * np.log(3)),
                                         ("x**2", 1, 1.0)])
def test_blowup_time_video_7_45(f, x0, t_star):
    r = pp.blowup_time(f, x0)
    assert r["blows_up"] and r["t_star"] == pytest.approx(t_star, rel=1e-9)
    assert r["t_ode_to_1e7"] == pytest.approx(t_star, rel=1e-5)


@pytest.mark.parametrize("f,x0", [("x*(1-x)", 0.5), ("-x**3", 1.0), ("x", 1.0), ("x*log(1+x)", 1.0)])
def test_no_blowup(f, x0):
    assert not pp.blowup_time(f, x0)["blows_up"]


@pytest.mark.parametrize("f,typ", [("-4 + x**2", ["stable (linear)", "unstable (linear)"]),
                                   ("x**2", ["half-stable"]), ("-x**3", ["nonlinearly stable"]),
                                   ("x**3", ["nonlinearly unstable"]),
                                   ("-x + x**3", ["unstable (linear)", "stable (linear)", "unstable (linear)"])])
def test_1d_classification_videos_4_11(f, typ):
    fps = pp.fixed_points([f"x' = {f}"], box=[(-5, 5)])
    assert [d["type"].split(" (f'")[0] for d in fps] == typ


def test_budworm_fixed_points_video_16():
    s = pp.ODESystem(["n' = r*n*(1 - n/K) - n**2/(1 + n**2)"], {"r": 0.4, "K": 15})
    fps = pp.fixed_points(s, box=[(-0.5, 20)])
    xs = [d["x"][0] for d in fps]
    assert np.allclose(xs, [0, 0.4746, 2.6648, 11.8606], atol=1e-4)
    assert [d["stable"] for d in fps] == [False, True, False, True]
    # r=0.5, K=10: n=2 is a SIMPLE root (the notes called it a tangency); other roots 4 -+ sqrt(11)
    s2 = s.with_params(r=0.5, K=10)
    xs2 = [d["x"][0] for d in pp.fixed_points(s2, box=[(-0.5, 20)])]
    assert np.allclose(xs2, [0, 4 - np.sqrt(11), 2, 4 + np.sqrt(11)], atol=1e-9)


def test_glycolysis_fixed_point_and_nullclines_video_36_37():
    s = pp.ODESystem(["x' = -x + a*y + x**2*y", "y' = b - a*y - x**2*y"], {"a": 0.08, "b": 0.6})
    d = pp.fixed_points(s, box=[(0, 3), (0, 3)])[0]
    assert np.allclose(d["x"], [0.6, 0.6 / 0.44])
    assert d["trace"] == pytest.approx(0.19636, abs=1e-4) and d["det"] == pytest.approx(0.44)
    assert d["type"] == "unstable spiral"
    nc = pp.nullclines(s, box=[(0, 3), (0, 3)])
    x = sp.Symbol("x", real=True)
    rhs = sp.sympify(nc["x"]["symbolic"][0].split("=")[1], {"x": x})
    assert sp.simplify(rhs - x / (x ** 2 + sp.Rational(2, 25))) == 0     # y = x/(a + x^2)
    assert len(nc["y"]["paths"]) >= 1


def test_transcendental_roots_and_callable():
    fps = pp.fixed_points(["x' = y", "y' = -sin(x) - 0.2*y"], box=[(-7, 7), (-2, 2)])
    xs = sorted(d["x"][0] for d in fps)
    assert np.allclose(xs, [-2 * np.pi, -np.pi, 0, np.pi, 2 * np.pi], atol=1e-8)
    cal = pp.ODESystem.from_callable(lambda z: [z[0] * (1 - z[0]) - z[1], z[1] * (z[0] - 0.5)], 2)
    fps = pp.fixed_points(cal, box=[(-1, 2), (-1, 2)])
    assert any(np.allclose(d["x"], [0.5, 0.25], atol=1e-8) for d in fps)


def test_unknown_symbol_is_an_error():
    with pytest.raises(ValueError, match="unknown symbols"):
        pp.ODESystem(["x' = a*x"])


def test_phase_portrait_png(tmp_path):
    p = tmp_path / "pp.png"
    pp.analyze_system(["r' = 3*r - 2*r*f", "f' = -f + 2*r*f"], box=[(0, 3), (0, 3)], plot=str(p))
    assert p.stat().st_size > 10_000
