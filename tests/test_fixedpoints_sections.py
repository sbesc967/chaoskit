import numpy as np

from chaoskit import fixedpoints as fp
from chaoskit import flows, maps, sections


def test_lorenz_fixed_points_classification():
    F = lambda x: flows.lorenz(0, x)
    pts = fp.lorenz_fixed_points()
    origin = fp.classify(fp.jacobian(F, pts[0]))
    assert origin["type"] == "saddle" and origin["n_unstable"] == 1
    for c in pts[1:]:
        assert np.allclose(F(c), 0, atol=1e-10)
        cl = fp.classify(fp.jacobian(F, c))
        assert cl["type"] == "saddle-focus" and cl["n_unstable"] == 2   # rho=28 > Hopf value 24.74
    # Newton finds C+ from nearby
    x = fp.find_fixed_point(F, pts[1] + 0.5)
    assert np.allclose(x, pts[1], atol=1e-8)


def test_pendulum_center_focus_saddle_and_2x2_rule():
    F0 = lambda x: flows.pendulum(0, x)
    Fd = lambda x: flows.pendulum(0, x, damping=0.3)
    assert fp.classify(fp.jacobian(F0, [0, 0]), tol=1e-6)["type"] == "center"
    assert fp.classify(fp.jacobian(Fd, [0, 0]))["type"] == "stable focus/spiral"
    assert fp.classify(fp.jacobian(F0, [np.pi, 0]))["type"] == "saddle"
    J = fp.jacobian(Fd, [0, 0])
    s = fp.classify_2x2(np.trace(J), np.linalg.det(J))
    assert np.allclose(sorted(s, key=np.imag), sorted(np.linalg.eigvals(J), key=np.imag), atol=1e-6)


def test_pendulum_saddle_manifolds_are_separatrices():
    F = lambda t, x: flows.pendulum(t, x)
    out = fp.manifolds(F, np.array([np.pi, 0.0]), T=15.0, h=0.01, delta=1e-6)
    assert len(out["unstable"]) == 2 and len(out["stable"]) == 2
    energy = lambda X: 0.5 * X[:, 1] ** 2 + (1 - np.cos(X[:, 0]))
    for branch in out["unstable"] + out["stable"]:
        assert np.max(np.abs(energy(branch) - 2.0)) < 1e-5     # separatrix energy level
        assert np.max(np.abs(branch[:, 0] - np.pi)) > 1.0       # actually left the saddle


def test_henon_close_returns_finds_fixed_point(henon):
    a, b = 1.4, 0.3
    xs = (-(1 - b) + np.sqrt((1 - b) ** 2 + 4 * a)) / (2 * a)
    orbits = sections.close_returns(henon[:20_000], q_max=6, eps=0.01)
    p1 = [o for o in orbits if o["period"] == 1]
    assert p1, orbits
    assert np.linalg.norm(p1[0]["points"][0] - [xs, b * xs]) < 0.01
    refined = sections.refine_upo_map(lambda s: maps.henon(s, a, b), p1[0]["points"])
    assert np.linalg.norm(refined[0] - [xs, b * xs]) < 1e-10
    periods = {o["period"] for o in orbits}
    assert 2 in periods     # the Henon period-2 UPO


def test_poincare_section_lorenz(lorenz):
    pts, times = sections.poincare_section(lorenz, normal=[0, 0, 1], c=27.0, direction=+1)
    assert len(pts) > 50
    assert np.allclose(pts[:, 2], 27.0, atol=1e-9)
    F = lambda t, x: flows.lorenz(t, x)
    t = 0.01 * np.arange(len(lorenz))
    ref, _ = sections.poincare_section_refined(F, lorenz[:3000], t[:3000], [0, 0, 1], 27.0)
    assert np.allclose(ref[:, 2], 27.0, atol=1e-8)


def test_stroboscopic_section():
    t, X = flows.integrate(lambda t, x: flows.pendulum(t, x, damping=0.5, drive_amp=0.5), [0.1, 0.0], 0.01, 20000)
    P, ts = sections.stroboscopic_section(t, X, 2 * np.pi / (2 / 3))
    # weak drive: settles on a period-1 orbit, so late strobe points coincide
    assert np.max(np.ptp(P[-5:], axis=0)) < 1e-3
