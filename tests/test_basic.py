"""Tests: Bragg law, symmetry, extinction rules, geometry of both detectors, views, orientation fit, one-line functions."""
import numpy as np
import pytest

import pybacklaue as bl


def _si():
    """Si (diamond structure) for checking extinction rules. Fd-3m origin choice 2, Si at 8a (1/8, 1/8, 1/8)."""
    return bl.Crystal.from_spacegroup("Si", 227, (5.431, 5.431, 5.431, 90, 90, 90), [("Si", 0.125, 0.125, 0.125, 1.0, 0.5)])


def _si111(detector=None):
    return bl.simulate(_si(), bl.Orientation(("hkl", (1, 1, 1)), ("hkl", (1, -1, 0))), detector=detector)


def test_expand_counts():
    assert len(_si().atoms) == 8
    assert len(bl.presets.NaCl().atoms) == 8  # Z = 4
    assert len(bl.presets.Fe().atoms) == 2  # Z = 2
    assert len(bl.presets.Ce5Si3().atoms) == 32  # Z = 4


def test_bragg_and_two_theta():
    """Every reflection satisfies λ = 2 d sinθ within 0.01°."""
    r = _si111().reflections
    theta_bragg = np.degrees(np.arcsin(np.clip(r["lam"] / (2 * r["d"]), -1, 1)))
    assert np.max(np.abs(r["two_theta"] / 2 - theta_bragg)) < 0.01


def test_threefold():
    """Si [111] ∥ beam has 3-fold symmetry: rotating by 120° about the centre gives a spot of the same intensity (flat plate)."""
    res = _si111(bl.FlatDetector(distance=57.3, width=400, height=400))
    df = res.spots[(res.spots["I_rel"] > 1e-3) & (np.hypot(res.spots.u, res.spots.v) < 190)]  # only inside a circle: the corners of the square leave the plate when rotated
    assert len(df) > 20
    pts = df[["u", "v"]].to_numpy()
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    rot = pts @ np.array([[c, -s], [s, c]]).T
    for p, I in zip(rot, df["I"]):
        j = np.argmin(np.linalg.norm(pts - p, axis=1))
        assert np.linalg.norm(pts[j] - p) < 1e-6
        assert df["I"].iloc[j] == pytest.approx(I, rel=1e-6)


def test_extinction_harmonics():
    """Si: 200 is extinct, 400 is present. The (100) spot has no order 2 but has order 4."""
    si = _si()
    F = np.abs(si.structure_factor(np.array([[2, 0, 0], [4, 0, 0], [2, 2, 2], [1, 1, 1]]), np.array([1.0] * 4)))
    assert F[0] < 1e-6 and F[2] < 1e-6
    assert F[1] > 10 and F[3] > 10
    res = bl.simulate(si, bl.Orientation(("hkl", (1, 0, 0)), ("hkl", (0, 1, 0))), detector=bl.CylinderDetector(distance=57.3, hole_radius=0))
    row = res.spots[(res.spots.h == 1) & (res.spots.k == 0) & (res.spots.l == 0)]
    assert len(row) == 1
    n = [int(x) for x in row["n_list"].iloc[0].split(",")]
    assert len(n) > 0 and all(x % 4 == 0 for x in n)  # diamond structure: h00 only with h = 4n


def test_appendix_a_flat():
    """Flat film at distance D: spot radius r and tilt σ of the plane normal satisfy tan 2σ = r/D (IPX-LC manual, appendix A)."""
    D = 57.3
    cr = bl.presets.Ce5Si3()
    o = bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0)), rx=7, ry=-4, rz=15)
    res = bl.simulate(cr, o, detector=bl.FlatDetector(distance=D, width=300, height=300))
    U = o.U(cr)
    for _, s in res.spots.head(30).iterrows():
        G = U @ cr.B @ np.array([s.h, s.k, s.l], float)
        sigma = np.arccos(-G[2] / np.linalg.norm(G))  # angle between the plane normal and the reversed beam
        r = np.hypot(s.u, s.v)
        assert np.tan(2 * sigma) == pytest.approx(r / D, rel=1e-9, abs=1e-9)
        # the azimuth of the plane normal equals the azimuth of the spot
        if r > 1e-6:
            assert np.arctan2(s.v, s.u) == pytest.approx(np.arctan2(G[1], G[0]), abs=1e-9)


def test_orientation_center():
    """The reflection of the plane facing the source comes to the centre of the plate (2θ = 180°)."""
    res = bl.simulate(bl.presets.Ce5Si3(), bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0))),
                      detector=bl.CylinderDetector(distance=57.3, hole_radius=0))
    c = res.spots[(res.spots.h == 0) & (res.spots.k == 0) & (res.spots.l == 1)]
    assert len(c) == 1
    assert abs(c.u.iloc[0]) < 1e-9 and abs(c.v.iloc[0]) < 1e-9


def test_up_direction():
    """The direction given as up points along +y in the laboratory frame."""
    o = bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0)))
    U = o.U(bl.presets.Ce5Si3())
    a = U @ np.array([1, 0, 0.0])
    assert a[1] == pytest.approx(1.0)


def test_cylinder_sample_on_axis():
    """With the sample on the cylinder axis, spots in the horizontal plane have arc length s = R·(180° − 2θ)."""
    res = bl.simulate(_si(), bl.Orientation(("hkl", (1, 1, 1)), ("hkl", (1, -1, 0))),
                      bl.Source("W", 40), bl.CylinderDetector(distance=57.3))
    assert (np.hypot(res.spots.u, res.spots.v) >= 5.0).all()  # nothing inside the central shadow (default 5 mm)
    flat = res.spots[np.abs(res.spots.v) < 1e-9]
    R = 57.3
    assert len(flat) > 0
    assert np.allclose(np.abs(flat.u), R * np.radians(180 - flat.two_theta), atol=1e-9)


def test_ipx_angles_match_appendix_a():
    """α of IPX-Ray3 (= A/2) equals the tilt σ of the plane normal, and rotating by −γ about the horizontal axis
    and then by +δ about the vertical axis (appendix A, eqs. (1), (2)) brings the plane normal onto the beam."""
    from pybacklaue.geometry import _rot

    cr = bl.presets.Ce5Si3()
    o = bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0)), rx=7, ry=-4, rz=15)
    res = bl.simulate(cr, o)
    U = o.U(cr)
    for _, s in res.spots.head(30).iterrows():
        G = U @ cr.B @ np.array([s.h, s.k, s.l], float)
        n = G / np.linalg.norm(G)
        assert s.alpha == pytest.approx(np.degrees(np.arccos(-n[2])), abs=1e-9)
        m = _rot("y", s.delta) @ _rot("x", -s.gamma) @ n
        assert -m[2] == pytest.approx(1.0, abs=1e-12)


def test_converted_plane_equals_gnomonic():
    """With the sample on the cylinder axis, the plane-converted coordinates are x = R tan(s/R), y = v / cos(s/R)."""
    R = 57.3
    res = bl.simulate(bl.presets.Ce5Si3(), bl.Orientation(("hkl", (1, 0, 0)), ("uvw", (0, 0, 1)), ry=3),
                      detector=bl.CylinderDetector(distance=57.3))
    phi = res.spots.u / R
    assert np.allclose(res.spots.x_plane, R * np.tan(phi), atol=1e-9)
    assert np.allclose(res.spots.y_plane, res.spots.v / np.cos(phi), atol=1e-9)


def test_view_smoke_and_plane():
    """Real-space views can be drawn. Corners of the (hkl) polygon satisfy h·f = const and the normal is parallel to G."""
    import matplotlib
    matplotlib.use("Agg")
    from pybacklaue.view import _plane_polygon, describe_orientation

    for h in [(1, 0, 1), (1, 1, 2), (-1, 2, 0), (0, 0, 1)]:
        poly = _plane_polygon(h)
        assert len(poly) >= 3
        assert np.ptp(poly @ np.array(h, float)) < 1e-9
    cr = bl.presets.Ce5Si3()
    fig = bl.show_orientation(cr, bl.Orientation(("hkl", (1, 0, 1)), ("uvw", (0, 1, 0)), ry=10))
    assert len(fig.axes) == 1
    # with (001) toward the source and [100] up, right is [010]
    txt = describe_orientation(cr, bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0))))
    assert "right (+x)         [+0.000 +1.000 +0.000]" in txt


def test_view_beam_side_and_default_cube():
    """beam_from swaps the side of the source. Without a crystal a cube is drawn."""
    import matplotlib
    matplotlib.use("Agg")
    from mpl_toolkits.mplot3d import proj3d

    def source_screen_x(side):
        fig = bl.show_orientation(None, beam_from=side)
        ax = fig.axes[0]
        fig.canvas.draw()
        xs, _, _ = proj3d.proj_transform(-90, 0, 0, ax.get_proj())  # source side (negative beam axis in figure coordinates)
        x0, _, _ = proj3d.proj_transform(0, 0, 0, ax.get_proj())    # sample
        return xs - x0

    assert source_screen_x("right") > 0
    assert source_screen_x("left") < 0


def test_defaults_match_instrument():
    """Defaults: W tube, 25 kV, 15 mA; sample-to-plate distance 40 mm."""
    s, d = bl.Source(), bl.CylinderDetector()
    assert (s.target, s.kV, s.mA) == ("W", 25.0, 15.0)
    assert d.distance == 40.0 and d.radius == 57.3
    assert s.lam_min == pytest.approx(12.398 / 25, abs=1e-3)


def test_cylinder_sample_off_axis():
    """With the sample off the cylinder axis (distance 40 mm) the spots lie on the cylinder, along the diffracted beams."""
    R, D = 57.3, 40.0
    cr = bl.presets.Ce5Si3()
    o = bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0)), rx=4, ry=-6, rz=20)
    res = bl.simulate(cr, o, detector=bl.CylinderDetector(radius=R, distance=D))
    assert len(res.spots) > 50
    zc = R - D
    phi = res.spots.u.to_numpy() / R
    P = np.column_stack([R * np.sin(phi), res.spots.v.to_numpy(), zc - R * np.cos(phi)])  # points on the plate (laboratory frame)
    assert np.allclose(P[:, 2].min() >= -D - 1e-9, True)
    U = o.U(cr)
    for p, (_, s_) in zip(P[:40], res.spots.head(40).iterrows()):
        G = U @ cr.B @ np.array([s_.h, s_.k, s_.l], float)
        lam = -2 * G[2] / (G @ G)
        k = np.array([0, 0, 1.0]) + lam * G
        assert np.allclose(p / np.linalg.norm(p), k / np.linalg.norm(k), atol=1e-9)
        # plane-converted coordinates: the same beam extended to a plane at distance D
        assert np.allclose([s_.x_plane, s_.y_plane], [D * k[0] / -k[2], D * k[1] / -k[2]], atol=1e-9)


def test_cell_hidden_edges():
    """Seen obliquely from above, only the three edges meeting at the far corner are hidden (dashed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pybacklaue.view import _draw_cell
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    view = np.array([1.0, 2.0, 3.0]) / np.sqrt(14)
    _draw_cell(ax, bl.presets.Ce5Si3(), np.diag([4.0, 4.0, 9.0]), atoms=False, view=view, face_alpha=0.25)
    dashed = [ln for ln in ax.lines if ln.get_linestyle() != "-"]
    assert len(ax.lines) == 12 and len(dashed) == 3
    assert len(ax.collections) == 3  # only the three front faces are filled
    colors = sorted(tuple(np.round(c.get_facecolor()[0][:3], 3)) for c in ax.collections)
    assert len(set(colors)) == 3  # the three faces take the colours of the a, b, c axes
    plt.close(fig)


def test_fit_orientation_recovers_tilt():
    """The orientation and the centre are recovered from a synthetic image with a known tilt and centre shift."""
    from pybacklaue.plot import render_image

    cr = bl.presets.Ce5Si3()
    true = bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0)), rx=2.0, ry=-1.5, rz=3.0)
    res = bl.simulate(cr, true, bl.Source(), bl.FlatDetector(distance=40, width=240, height=80))
    im, _ = render_image(res, pixel=0.2, spot_sigma=0.4)
    im = im[::-1]  # render_image starts at the bottom; an image starts at the top
    data = 40000 - 30000 * np.clip(im / np.percentile(im[im > 0], 99), 0, 1)
    data = np.roll(data, (7, -12), axis=(0, 1))  # shift the centre 7 px down and 12 px left
    img = bl.MeasuredImage(data, pixel=0.2, center=(600, 200))
    assert img.size_mm == (240.0, 80.0)
    fit = bl.fit_orientation(img, cr, bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0))), search=5)
    o = fit.orientation
    assert abs(o.rx - 2.0) < 0.2 and abs(o.ry + 1.5) < 0.2 and abs(o.rz - 3.0) < 0.2
    assert abs(fit.center[0] - 588) < 1.5 and abs(fit.center[1] - 207) < 1.5
    assert abs(fit.distance - 40) < 0.5
    # the image shows many weak spots but only the 300 strongest simulated spots are matched, so not all match
    assert fit.n_match > 100 and fit.n_match > 5 * fit.baseline and fit.rms < 0.3


def test_quick_functions(tmp_path):
    """show, show_both, show_overlay and defaults."""
    import matplotlib.pyplot as plt
    from pybacklaue.plot import render_image

    bl.defaults.reset()
    bl.defaults.fig_dir = tmp_path / "fig"
    bl.defaults.verbose = False
    try:
        cr = bl.presets.Ce5Si3()
        ori = bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0)))
        res = bl.show(cr, ori, name="a", display=False)
        assert res.axes["pattern"] is not None and (tmp_path / "fig" / "a.png").exists() and (tmp_path / "fig" / "a.pdf").exists()
        assert res.detector.kind == "flat" and res.detector.outline() == (240.0, 80.0) and res.source.kV == 25
        # changed defaults apply to the next call; arguments take priority
        bl.defaults.source = bl.Source(kV=30)
        assert bl.show(cr, ori, display=False).source.kV == 30
        assert bl.show(cr, ori, source=bl.Source(kV=25), display=False).source.kV == 25
        bl.defaults.reset()
        bl.defaults.fig_dir = tmp_path / "fig"
        bl.defaults.verbose = False
        flat = bl.FlatDetector.converted(width=240, height=80, distance=40)
        res = bl.show_both(cr, ori, detector=flat, display=False)
        w, h = res.fig.get_size_inches()
        assert set(res.axes) == {"setup", "pattern"} and w / h > 2.5  # a 3:1 detector gives a low figure
        # overlay on a synthetic image
        true = bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0)), rx=2.0, ry=-1.5, rz=3.0)
        im, _ = render_image(bl.simulate(cr, true, bl.Source(), flat), pixel=0.2, spot_sigma=0.4)
        img = bl.MeasuredImage(40000 - 30000 * np.clip(im[::-1] / np.percentile(im[im > 0], 99), 0, 1), pixel=0.2, center=(600, 200))
        res = bl.show_overlay(img, cr, ori, fit=True, name="ov", search=5, display=False)
        assert abs(res.fit.orientation.rx - 2.0) < 0.2 and res.orientation is res.fit.orientation and res.image is img
        assert (tmp_path / "fig" / "ov.png").exists()
        res = bl.show_overlay(img, cr, true, fit=False, display=False)
        assert res.fit is None and res.orientation.rz == 3.0
        bl.defaults.fig_dir = "~/x"
        assert bl.defaults.fig_dir == bl.Path.home() / "x"  # "~" expansion and bl.Path
        with pytest.raises(AttributeError):
            bl.defaults.sourse = 1  # a misspelt name is an error
    finally:
        bl.defaults.reset()
        plt.close("all")


def test_language_switch():
    """Printed text is English by default and Japanese with defaults.lang = 'ja'."""
    cr = bl.presets.NaCl()
    try:
        assert "atoms in the unit cell" in cr.summary() and "tube" in str(bl.Source())
        bl.defaults.lang = "ja"
        assert "単位胞の原子" in cr.summary() and "管" in str(bl.Source())
        with pytest.raises(ValueError):
            bl.defaults.lang = "fr"
    finally:
        bl.defaults.reset()
    assert "atoms in the unit cell" in cr.summary()


def test_example_image():
    """The bundled measured image is read and fitted: most spots match, far above the chance level."""
    p = bl.example_image()
    assert p.exists()
    with pytest.raises(FileNotFoundError):
        bl.example_image("no_such_file.tif")
    img = bl.load_image(p)
    assert img.shape_px == (1200, 400) and img.size_mm == (240.0, 80.0)
    fit = bl.fit_orientation(img, bl.presets.Ce5Si3(), bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0))))
    assert fit.n_match >= 45 and fit.n_match > 8 * fit.baseline and fit.rms < 0.5


def test_spacegroup_symbols():
    """Symbols are matched without spaces and underscores; a symbol of a non-standard setting keeps that setting."""
    from pybacklaue.crystal import _sg_type, hall_number_for
    assert hall_number_for("P21/c") == hall_number_for("P2_1/c") == hall_number_for(14)
    assert hall_number_for("P63/mmc") == hall_number_for("P 6_3/m m c") == hall_number_for(194)
    assert hall_number_for("Fd-3m") == hall_number_for(227) and _sg_type(hall_number_for(227))[1] == "2"
    assert _sg_type(hall_number_for("R-3c"))[1] == "H"
    assert hall_number_for("Pnma") == hall_number_for(62)
    assert hall_number_for("Pbnm") != hall_number_for(62) and _sg_type(hall_number_for("Pbnm"))[2] == "Pbnm"
    with pytest.raises(ValueError):
        hall_number_for("Xyz")
    with pytest.raises(ValueError):
        hall_number_for(231)


def test_special_position_with_few_decimals():
    """(0.333, 0.667, 1/4) in P6_3/mmc is the 2c site: 2 atoms, not 6, and the exact position is restored."""
    for x, y in [(1 / 3, 2 / 3), (0.3333, 0.6667), (0.333, 0.667), (0.33, 0.67)]:
        cr = bl.Crystal.from_spacegroup("Mg", 194, (3.21, 3.21, 5.21, 90, 90, 120), [("Mg", x, y, 0.25)])
        assert len(cr.atoms) == 2
        assert cr.density == pytest.approx(1.737, abs=2e-3)
        assert np.allclose(sorted(a.xyz[0] for a in cr.atoms), [1 / 3, 2 / 3], atol=1e-9)


def test_bad_input_and_empty_result():
    cr = bl.presets.NaCl()
    for bad in (lambda: bl.Source(kV=0), lambda: bl.Source(kV=-5),
                lambda: bl.simulate(cr, bl.Orientation(("hkl", (0, 0, 0)), ("uvw", (1, 0, 0)))),
                lambda: bl.Crystal("x", (4, 4, 4, 60, 60, 150), [bl.Atom("Fe", (0, 0, 0))]).volume,
                lambda: bl.Crystal.from_spacegroup("x", 225, (5, 5, 5, 90, 90, 90), [])):
        with pytest.raises(ValueError):
            bad()
    full = bl.simulate(cr)
    empty = bl.simulate(cr, source=bl.Source(kV=4.0))  # lam_min > lam_max: no reflection possible
    assert len(empty.spots) == 0
    assert list(empty.spots.columns) == list(full.spots.columns)
    assert list(empty.reflections.columns) == list(full.reflections.columns)
    bl.plot_pattern(empty)  # drawing an empty pattern must not fail
    # tiny and zero occupancies must not break the absorption
    mixed = bl.Crystal.from_spacegroup("x", 225, (5.6, 5.6, 5.6, 90, 90, 90),
                                       [("Na", 0, 0, 0, 1e-5, 0.5), ("K", 0, 0, 0, 0.99999, 0.5),
                                        ("Cl", 0.5, 0.5, 0.5), ("Br", 0.5, 0.5, 0.5, 0.0)])
    assert len(bl.simulate(mixed).spots) > 100
    # transmission gives spots (the reflection-geometry absorption is not applied)
    assert len(bl.simulate(cr, source=bl.Source(kV=50), detector=bl.FlatDetector(back=False, width=200, height=200)).spots) > 10


def test_characteristic_line_height():
    """line_weight is the height of the strongest line relative to the maximum of the continuum."""
    lam = np.linspace(0.3, 2.5, 200001)
    cont = bl.Source().intensity(lam)
    with_lines = bl.Source(include_lines=True).intensity(lam)
    assert (with_lines - cont).max() / cont.max() == pytest.approx(5.0, rel=1e-3)


def test_image_extent_matches_pixel_centres():
    """The centre of the first and last pixel drawn by imshow is where to_mm puts them."""
    for flip in (False, True):
        m = bl.MeasuredImage(np.ones((400, 1200)), pixel=0.2, center=(600, 200), flip_h=flip)
        x0, x1, y0, y1 = m.extent
        left, top = m.to_mm(1199 if flip else 0, 0)
        right, bottom = m.to_mm(0 if flip else 1199, 399)
        assert (x0 + 0.1, y1 - 0.1) == pytest.approx((left, top))
        assert (x1 - 0.1, y0 + 0.1) == pytest.approx((right, bottom))


def test_fit_warns_on_wrong_crystal():
    """The right crystal fits without warning; a wrong crystal still matches some spots but raises a warning."""
    ori = bl.Orientation(("hkl", (0, 0, 1)), ("uvw", (1, 0, 0)))
    good = bl.fit_orientation(bl.load_image(bl.example_image()), bl.presets.Ce5Si3(), ori)
    assert good.ok and good.n_match > 0.6 * good.n_spots
    wrong = bl.fit_orientation(bl.load_image(bl.example_image()), bl.presets.Fe(), ori)
    assert not wrong.ok and wrong.n_match < 0.5 * wrong.n_spots
    assert "WARNING" in wrong.describe()


def test_defaults_do_not_leak():
    """A second Defaults object does not switch the language; results keep their own copy of the source."""
    from pybacklaue._lang import get_lang
    try:
        bl.Defaults(lang="ja")
        assert get_lang() == "en"
        res = bl.show(bl.presets.Fe(), display=False)
        assert res.source is not bl.defaults.source
        bl.defaults.formats = "png"
        assert bl.defaults.formats == ("png",)
        with pytest.raises(ValueError):
            bl.defaults.lang = "fr"
    finally:
        bl.defaults.reset()


def test_atoms_close_to_symmetry_elements():
    """A general position close to an axis keeps its multiplicity and warns; a split site is not merged."""
    import warnings
    with pytest.warns(UserWarning):
        near = bl.Crystal.from_spacegroup("x", 191, (8, 8, 5, 90, 90, 120), [("Fe", 0.008, 0, 0.3)])
    assert len(near.atoms) == 12
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        split = bl.Crystal.from_spacegroup("x", 47, (5, 6, 7, 90, 90, 90), [("Fe", 0.008, 0.2, 0.3, 0.5, 0.5)])
        for make in bl.presets.PRESETS.values():
            make()  # the presets give no warning
    assert len(split.atoms) == 8 and sum(a.occ for a in split.atoms) == pytest.approx(4.0)
    from pybacklaue.crystal import _sg_type, hall_number_for
    assert _sg_type(hall_number_for("Pnmm"))[1].startswith("2")  # non-standard axes: still origin choice 2
