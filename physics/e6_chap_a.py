"""E6 Festkoerperphysik, 3-minute chapter videos for chapters 1-4, 6 and 7 (introduction, bonding,
structure, structure determination, lattice dynamics, anharmonic lattice properties).

Visuals partly copied from e6_overview_a.py. Formulas and conventions follow the lessons in
Physik_Semester2627/content/e6 (Hunklinger). Render with ./make_chapters.sh e6 ql c01 ..."""
from scipy import integrate, linalg, optimize

from chapter_common import *

ATOM_A = BLUE_C
ATOM_B = ORANGE
PLUS = RED_C
MINUS = BLUE_C


def ws_cell(center, neighbours):
    """Wigner-Seitz polygon around `center` (2D points as 3-vectors): clip a big square by bisectors."""
    poly = [center + np.array(p, dtype=float) for p in [(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)]]
    for nb in neighbours:
        d = nb - center
        mid = center + d / 2
        new = []
        for i in range(len(poly)):
            P, Q = poly[i], poly[(i + 1) % len(poly)]
            fp, fq = np.dot(P - mid, d), np.dot(Q - mid, d)
            if fp <= 1e-9:
                new.append(P)
            if fp * fq < 0:
                new.append(P + fp / (fp - fq) * (Q - P))
        poly = new
    return poly


def proj(o, s, x, y, z):
    """Oblique projection of a cube point (x, y, z) in units of the cube edge s."""
    return o + s * np.array([x + 0.38 * y, z + 0.28 * y, 0.0])


def lj(r):
    return 4 * (r ** -12 - r ** -6)


def diatomic(q, M1=1.0, M2=2.0, C=1.0):
    """q in units of 1/a. Returns (w_ac, w_opt), (vec_ac, vec_opt) with vec = (U, V)."""
    off = -C * (1 + np.exp(-1j * q))
    K = np.array([[2 * C, off], [np.conj(off), 2 * C]])
    M = np.diag([M1, M2])
    w2, vec = linalg.eigh(K, M)
    return np.sqrt(np.clip(w2, 0, None)), vec.T


def debye_c(tr):
    """C_V / 3 N k_B for T/Theta = tr."""
    if tr <= 0:
        return 0.0
    f = lambda x: x ** 4 * np.exp(x) / np.expm1(x) ** 2
    return 3 * tr ** 3 * integrate.quad(f, 1e-9, 1 / tr, limit=200)[0]


def einstein_c(tr):
    if tr <= 0:
        return 0.0
    x = 1 / tr
    return x ** 2 * np.exp(-x) / (1 - np.exp(-x)) ** 2


def col(items, fs=32, buff=0.3, color=WHITE):
    """Left-aligned column of MathTex lines."""
    return VGroup(*[MathTex(s, font_size=fs, color=color) for s in items]).arrange(DOWN, aligned_edge=LEFT, buff=buff)


# ---------------------------------------------------------------- 2D crystal and glass (c01)
def tri_lattice(nx=11, ny=12):
    """Triangular lattice (spacing 1) in a periodic nx x ny*sqrt3/2 box."""
    pts = [((i + 0.5 * (j % 2)), j * np.sqrt(3) / 2) for j in range(ny) for i in range(nx)]
    return np.array(pts), np.array([nx, ny * np.sqrt(3) / 2])


def quench_glass(n, box, seed=7, ratio=1.3):
    """Binary mixture (diameters d and 1.3 d, same mean area per atom as the crystal), quenched from random
    positions to a local minimum of a Lennard-Jones energy: an amorphous packing (2D glass former)."""
    rng = np.random.default_rng(seed)
    ds = np.sqrt(2 / (1 + ratio ** 2))
    dia = np.where(np.arange(n) % 2 == 0, ds, ratio * ds)
    rng.shuffle(dia)
    sij = (dia[:, None] + dia[None, :]) / 2
    x0 = rng.random((n, 2)) * box

    def geo(flat):
        p = flat.reshape(n, 2)
        d = p[:, None, :] - p[None, :, :]
        d -= box * np.round(d / box)
        r2 = (d ** 2).sum(-1) + np.eye(n) * 100
        return d, r2

    def soft(flat):
        d, r2 = geo(flat)
        r = np.sqrt(r2)
        ov = np.clip(1 - r / sij, 0, None)
        e = 0.5 * np.sum(ov ** 2)
        coef = -2 * ov / (sij * r)
        g = np.sum(coef[:, :, None] * d, axis=1)
        return e, g.ravel()

    sig = sij * 2 ** (-1 / 6)
    rc2 = (2.5 * sig) ** 2

    def ljen(flat):
        d, r2 = geo(flat)
        m = r2 < rc2
        s6 = np.where(m, (sig ** 2 / r2) ** 3, 0.0)
        e = 0.5 * np.sum(4 * (s6 ** 2 - s6))
        coef = np.where(m, (48 * s6 ** 2 - 24 * s6) / r2, 0.0)
        g = -np.sum(coef[:, :, None] * d, axis=1)
        return e, g.ravel()

    x = optimize.minimize(soft, x0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 2000}).x
    x = optimize.minimize(ljen, x, jac=True, method="L-BFGS-B", options={"maxiter": 3000}).x
    return np.mod(x.reshape(n, 2), box)


def pair_g(p, box, rmax=2.45, width=0.07):
    n = len(p)
    d = p[:, None, :] - p[None, :, :]
    d -= box * np.round(d / box)
    r = np.sqrt((d ** 2).sum(-1))[~np.eye(n, dtype=bool)]
    r = r[r < rmax + 0.3]
    rho = n / (box[0] * box[1])
    rs = np.linspace(0.02, rmax, 400)
    g = np.array([np.sum(np.exp(-(x - r) ** 2 / (2 * width ** 2))) / (np.sqrt(2 * PI) * width) for x in rs])
    return rs, g / (n * rho * 2 * PI * rs)


# =========================================================================== c01
class E6Ch01Introduction(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c01"
    TITLE = "Introduction to solid state physics"

    def construct(self):
        self.intro("Vorbemerkungen",
                   "What a solid is made of, why periodic order is the key simplification, and which energy "
                   "scales you will meet all semester.")

        # ---- ion cores + valence electrons; collective motion
        sp = 1.15
        base = [np.array([-3.6 + sp * (i - 2), -0.25 + sp * (j - 1.5), 0]) for j in range(4) for i in range(5)]
        t = ValueTracker(0)
        amp = ValueTracker(0)
        atoms = VGroup()
        for k, b in enumerate(base):
            cloud = Circle(radius=0.5, stroke_color=BLUE_C, stroke_width=1.5, fill_color=BLUE_C, fill_opacity=0.18)
            core = Circle(radius=0.17, stroke_width=0, fill_color=RED_C, fill_opacity=1)
            g = VGroup(cloud, core).move_to(b)
            g.add_updater(lambda m, b=b: m.move_to(b + amp.get_value() * np.array(
                [np.sin(1.3 * b[0] - 3.0 * t.get_value()), 0, 0])))
            atoms.add(g)
        Z = np.array([3.6, 0.9, 0])
        nuc = Dot(Z, radius=0.11, color=RED_C)
        shells = VGroup(*[Circle(radius=r, color=GREY_B, stroke_width=2).move_to(Z) for r in (0.38, 0.68)])
        cel = VGroup(*[Dot(Z + r * np.array([np.cos(a), np.sin(a), 0]), radius=0.05, color=GREY_A)
                       for r, n in ((0.38, 2), (0.68, 8)) for a in np.linspace(0, 2 * PI, n, endpoint=False) + 0.3])
        val = DashedVMobject(Circle(radius=1.45, color=BLUE_C, stroke_width=2.5).move_to(Z), num_dashes=40)
        vel = Dot(Z + 1.45 * np.array([np.cos(2.2), np.sin(2.2), 0]), radius=0.08, color=BLUE_C)
        zl1 = Tex(r"ion core (Ionenrumpf):\\ nucleus $+$ closed shells", font_size=28, color=RED_C)
        zl1.move_to(Z + DOWN * 2.25)
        zl2 = Tex(r"valence electrons", font_size=28, color=BLUE_C).next_to(val, UP, buff=0.12)
        lines = VGroup(DashedLine(base[19] + UR * 0.2, Z + LEFT * 1.45 + UP * 0.3),
                       DashedLine(base[19] + DR * 0.2, Z + LEFT * 1.45 + DOWN * 0.3)).set_stroke(GREY_C, 1.5)
        with self.say("A solid, Festkörper in German, is a collection of ion cores and valence electrons, held "
                      "together by electrostatic forces. The core electrons sit deep in closed shells and hardly "
                      "notice their neighbours. The valence electrons do the bonding, carry the current and respond "
                      "to light, so almost every property of a solid comes from them."):
            self.add(t)
            self.play(LaggedStart(*[FadeIn(a, scale=0.6) for a in atoms], lag_ratio=0.05), run_time=1.5)
            self.play(Create(lines), FadeIn(nuc), Create(shells), FadeIn(cel), run_time=1.5)
            self.play(FadeIn(zl1), run_time=1)
            self.wait(self.t_left(0.35))
            self.play(Create(val), FadeIn(vel), FadeIn(zl2), run_time=1.2)
            self.play(Indicate(VGroup(*[a[0] for a in atoms]), color=BLUE_A, scale_factor=1.08),
                      run_time=self.t_left())
        laws = Tex(r"known laws: Schr\"odinger, Pauli, Maxwell, statistical physics", font_size=30, color=GREY_B)
        laws.to_edge(DOWN, buff=0.3)
        nn = MathTex(r"N\sim10^{23}", font_size=40, color=YELLOW).move_to([-3.6, 2.75, 0])
        ph = Tex(r"collective normal modes $\to$ phonons", font_size=30, color=YELLOW).move_to([3.6, -2.25, 0])
        with self.say("All the laws are known: Schrödinger's equation, the Pauli principle, Maxwell's equations and "
                      "statistical physics. The challenge is ten to the twenty-three atoms, and that huge number is "
                      "what makes collective descriptions, like bands and phonons, quantitative. Displace one atom, "
                      "and all of them move together in normal modes, whose quanta are the phonons."):
            self.play(FadeIn(laws), run_time=1.2)
            self.play(Write(nn), run_time=1.2)
            self.wait(self.t_left(0.45))
            t.add_updater(lambda m, dt: m.increment_value(dt))
            self.play(amp.animate.set_value(0.16), FadeOut(zl1), FadeIn(ph), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()

        # ---- crystal versus glass: pair distribution function
        cr, box = tri_lattice()
        gl = quench_glass(len(cr), box)
        disp = gl - cr
        disp -= box * np.round(disp / box)
        _, col_idx = optimize.linear_sum_assignment(
            np.linalg.norm((gl[None, :, :] - cr[:, None, :]) - box * np.round((gl[None, :, :] - cr[:, None, :]) / box),
                           axis=-1))
        d2 = gl[col_idx] - cr
        d2 -= box * np.round(d2 / box)
        tgt = cr + d2
        s = 0.5
        off = np.array([-6.55, -3.05])
        to3 = lambda p: np.array([off[0] + s * p[0], off[1] + s * p[1], 0])
        dots = VGroup(*[Dot(to3(p), radius=0.085, color=ATOM_A) for p in cr])
        dots_g = VGroup(*[Dot(to3(p), radius=0.085, color=ATOM_A) for p in tgt])
        hdr = Tex(r"crystal: long-range order (Fernordnung)", font_size=30).move_to([-3.8, 2.85, 0])
        hdr2 = Tex(r"amorphous: short-range order (Nahordnung)", font_size=30).move_to([-3.8, 2.85, 0])
        rs, gc = pair_g(cr, box)
        _, gg = pair_g(gl, box)
        ax = Axes(x_range=[0, 2.5, 1], y_range=[0, 5.5, 1], x_length=5.0, y_length=3.8,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [1, 2]}).move_to([3.75, -0.7, 0])
        xl = MathTex(r"r/r_{nn}", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.35)
        yl = MathTex(r"g(r)", font_size=30).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)
        one = DashedLine(ax.c2p(0, 1), ax.c2p(2.5, 1), color=GREY_C, stroke_width=1.5)
        cc = VMobject(color=YELLOW, stroke_width=3.5).set_points_as_corners([ax.c2p(r, min(g, 5.4))
                                                                            for r, g in zip(rs, gc)])
        cg = VMobject(color=YELLOW, stroke_width=3.5).set_points_as_corners([ax.c2p(r, min(g, 5.4))
                                                                            for r, g in zip(rs, gg)])
        gt = Tex("pair distribution function", font_size=28, color=GREY_B).next_to(ax, UP, buff=0.35)
        with self.say("An ideal crystal repeats one building block periodically: long-range order, Fernordnung. Its "
                      "pair distribution function, the density of neighbours at distance r, is a row of sharp "
                      "peaks."):
            self.play(LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.004), FadeIn(hdr), run_time=1.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(one), FadeIn(gt), run_time=1.2)
            self.play(Create(cc), run_time=self.t_left())
        with self.say("An amorphous solid such as glass keeps only short-range order, Nahordnung. The "
                      "nearest-neighbour distance survives as a first peak, but beyond a few neighbours the order "
                      "washes out."):
            self.play(Transform(dots, dots_g), Transform(cc, cg), Transform(hdr, hdr2), run_time=self.t_left(0.8))
        vac = 60
        imp = 27
        dots_c = VGroup(*[Dot(to3(p), radius=0.085, color=ATOM_A) for p in cr])
        dots_c[vac].set_opacity(0)
        dots_c[imp].set_color(ORANGE).scale(1.5)
        hdr3 = Tex(r"real crystal: defects", font_size=30).move_to([-3.8, 2.85, 0])
        _, gc2 = pair_g(cr, box)
        cc2 = VMobject(color=YELLOW, stroke_width=3.5).set_points_as_corners([ax.c2p(r, min(g, 5.4))
                                                                             for r, g in zip(rs, gc2)])
        ring = Circle(radius=0.22, color=WHITE, stroke_width=2.5).move_to(to3(cr[vac]))
        ring2 = Circle(radius=0.22, color=ORANGE, stroke_width=2.5).move_to(to3(cr[imp]))
        vl = Tex("vacancy", font_size=26).next_to(ring, UP, buff=0.05)
        vl.add_background_rectangle(opacity=0.85, buff=0.05)
        il = Tex("impurity", font_size=26, color=ORANGE).next_to(ring2, DOWN, buff=0.05)
        il.add_background_rectangle(opacity=0.85, buff=0.05)
        per = Tex(r"reciprocal lattice, Brillouin zones, bands:\\ all assume periodicity", font_size=28,
                  color=YELLOW).move_to([3.75, -3.4, 0])
        with self.say("Real crystals lie in between: they contain defects such as vacancies and impurities. "
                      "Reciprocal lattice, Brillouin zones and band structures all assume periodicity, so this "
                      "course is mostly about crystals."):
            self.play(Transform(dots, dots_c), Transform(cc, cc2), Transform(hdr, hdr3), run_time=2)
            self.play(Create(ring), FadeIn(vl), Create(ring2), FadeIn(il), run_time=1.2)
            self.play(FadeIn(per), run_time=self.t_left())
        self.clear_all()

        # ---- energy scales and k_B T
        ax = Axes(x_range=[-3, 1.3, 1], y_range=[0, 1, 1], x_length=11.6, y_length=1,
                  axis_config={"include_ticks": True}, y_axis_config={"stroke_opacity": 0}).move_to([0.3, -0.1, 0])
        ax.y_axis.set_opacity(0)
        X = lambda l: ax.c2p(l, 0)[0]
        ya, yt = -0.6, -2.2
        eax = Line([X(-3) - 0.3, ya, 0], [X(1.3), ya, 0], color=GREY_A, stroke_width=2.5)
        eticks = VGroup(*[Line([X(l), ya - 0.1, 0], [X(l), ya + 0.1, 0], color=GREY_A) for l in range(-3, 2)])
        elab = VGroup(*[Tex(s, font_size=26).move_to([X(l), ya - 0.38, 0])
                        for l, s in zip(range(-3, 2), ["1 meV", "10 meV", "100 meV", "1 eV", "10 eV"])])
        Tlogs = [np.log10(8.617333e-5 * T) for T in (10, 100, 1000, 1e4, 1e5)]
        tax = Line([X(-3) - 0.3, yt, 0], [X(1.3), yt, 0], color=GREY_A, stroke_width=2.5)
        tticks = VGroup(*[Line([X(l), yt - 0.1, 0], [X(l), yt + 0.1, 0], color=GREY_A) for l in Tlogs])
        tlab = VGroup(*[Tex(s, font_size=26).move_to([X(l), yt + 0.36, 0])
                        for l, s in zip(Tlogs, ["10 K", "100 K", r"$10^3$ K", r"$10^4$ K", r"$10^5$ K"])])
        en = MathTex("E", font_size=30).next_to(eax, LEFT, buff=0.15)
        tn = MathTex("T", font_size=30).next_to(tax, LEFT, buff=0.15)
        rows = [("bonding", -1.70, 0.845, 2.55, YELLOW_D, LEFT),
                ("phonons", -3.0, -1.15, 1.85, TEAL_C, RIGHT),
                ("band gaps", -1.0, 0.699, 1.15, GREEN_C, LEFT),
                ("Fermi energies", 0.301, 1.0, 0.45, RED_C, LEFT)]
        bars = VGroup()
        for name, l0, l1, y, c, side in rows:
            r = Rectangle(width=X(l1) - X(l0), height=0.36, stroke_width=0, fill_color=c, fill_opacity=0.65)
            r.move_to([(X(l0) + X(l1)) / 2, y, 0])
            lab = Tex(name, font_size=28, color=c).next_to(r, side, buff=0.15)
            bars.add(VGroup(r, lab))
        sc = Tex(r"structure: $a\approx2$--$6$ \AA, X-rays $\lambda\approx1$ \AA", font_size=32).move_to([0, 3.55, 0])
        kt = Tex(r"$T=E/k_B,\quad k_B=86.17\ \mu$eV/K", font_size=34).move_to([0, 3.55, 0])
        l25 = np.log10(0.025852)
        ktl = DashedLine([X(l25), yt, 0], [X(l25), 2.95, 0], color=YELLOW, stroke_width=2.5)
        ktt = MathTex(r"k_BT_{300\,\mathrm K}=25\ \mathrm{meV}", font_size=28, color=YELLOW).next_to(
            ktl.get_end(), RIGHT, buff=0.1).shift(DOWN * 0.05)
        with self.say("Keep the scales in mind. Lattice constants are a few angstroms, so X-rays of about one "
                      "angstrom resolve them. Energies span four decades: binding energies from a few hundredths to "
                      "seven electronvolts per atom, phonons up to tens of milli-electronvolts, band gaps from a "
                      "tenth to five electronvolts, and Fermi energies from two to ten."):
            self.play(FadeIn(sc), Create(eax), Create(eticks), FadeIn(elab), FadeIn(en), run_time=1.5)
            self.wait(self.t_left(0.15))
            for b in bars:
                self.play(GrowFromEdge(b[0], LEFT), FadeIn(b[1]), run_time=self.t_left(0.22))
            self.wait(self.t_left())
        ex = [(np.log10(0.040), "40 meV", r"464 K", TEAL_C), (np.log10(5.0), "5 eV", r"58\,000 K", RED_C)]
        exm = VGroup()
        for l, e_, T_, c in ex:
            dl = DashedLine([X(l), ya, 0], [X(l), yt, 0], color=c, stroke_width=3)
            d1 = Dot([X(l), ya, 0], radius=0.09, color=c)
            d2 = Dot([X(l), yt, 0], radius=0.09, color=c)
            tl = Tex(T_, font_size=32, color=c).move_to([X(l), yt - 0.5, 0])
            exm.add(VGroup(dl, d1, d2, tl))
        with self.say("Convert every energy into a temperature with Boltzmann's constant, eighty-six "
                      "micro-electronvolts per kelvin. At room temperature, k B T is twenty-five milli-electronvolts. "
                      "A forty milli-electronvolt phonon corresponds to about four hundred sixty kelvin, so the "
                      "phonon population changes strongly between four kelvin and room temperature. A five "
                      "electronvolt Fermi energy corresponds to fifty-eight thousand kelvin: the electron gas is "
                      "always far below its Fermi temperature."):
            self.play(Transform(sc, kt), Create(tax), Create(tticks), FadeIn(tlab), FadeIn(tn), run_time=1.5)
            self.play(Create(ktl), FadeIn(ktt), run_time=self.t_left(0.25))
            self.play(Create(exm[0][0]), FadeIn(exm[0][1:]), run_time=self.t_left(0.45))
            self.play(Create(exm[1][0]), FadeIn(exm[1][1:]), run_time=self.t_left(0.6))
            self.play(Indicate(exm[1][3]), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"solid $=$ ion cores $+$ valence electrons $+$ Coulomb force",
             "A solid is ion cores plus valence electrons, bound by Coulomb forces; the valence electrons decide "
             "almost everything."),
            (r"crystal: long-range order; amorphous: only short-range order",
             "Crystals have long-range order, amorphous solids only short-range order, and the main tools of the "
             "course assume periodicity."),
            (r"compare energies with $k_BT\approx25$ meV at 300 K",
             "Compare every energy with k B T, twenty-five milli-electronvolts at room temperature."),
        ])


# =========================================================================== c02
class E6Ch02Bonding(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c02"
    TITLE = "Bonding in solids"

    def construct(self):
        self.intro(r"Bindung im Festk\"orper",
                   "Why atoms stick together, how strongly, and the two binding energies you can compute with pencil "
                   "and paper: noble-gas crystals and ionic crystals.")

        # ---- the five bond types
        head = Tex("Five kinds of bonds", font_size=44).to_edge(UP, buff=0.4)
        rows = [("type", "electrons", "directional", "energy", "examples"),
                ("van der Waals", "fluctuating dipoles", "no", r"0.02--0.2 eV", "Ar, Xe"),
                ("ionic", "transferred", "no", r"6--11 eV / pair", "NaCl, LiF"),
                ("covalent", "shared pairs", "yes", r"2--8 eV", "diamond, Si"),
                ("metallic", "electron sea", "no", r"1--6 eV", "Na, Cu, Fe"),
                ("hydrogen", "proton bridge", "yes", r"0.2 eV / bond", "ice, DNA")]
        xs = [-6.6, -3.5, -0.2, 1.9, 4.7]
        table = VGroup()
        for i, row in enumerate(rows):
            y = 2.2 - 0.95 * i
            cells = VGroup()
            for j, txt in enumerate(row):
                tt = Tex(txt, font_size=32, color=GREY_B if i == 0 else (YELLOW if j == 0 else WHITE))
                tt.move_to([xs[j], y, 0], aligned_edge=LEFT)
                cells.add(tt)
            table.add(cells)
        rule = Line([-6.7, 1.75, 0], [6.9, 1.75, 0], color=GREY_C, stroke_width=1.5)
        with self.say("Five bond types differ in where the bonding electrons sit. Van der Waals bonds hold "
                      "closed-shell atoms through fluctuating dipoles. Ionic "
                      "crystals transfer electrons, covalent bonds share electron pairs and are directional, metals "
                      "share an electron sea, and hydrogen bonds bridge with a proton."):
            self.play(FadeIn(head), FadeIn(table[0]), Create(rule), run_time=1)
            for k in range(1, 6):
                self.play(FadeIn(table[k], shift=UP * 0.15), run_time=self.t_left(0.18 if k < 5 else 0.5))
            self.play(Indicate(table[3][0]), Indicate(table[3][2]), run_time=self.t_left())
        self.clear_all()

        # ---- Lennard-Jones potential and its analysis
        r0 = 2 ** (1 / 6)
        rw = (26 / 7) ** (1 / 6)
        rmin = optimize.brentq(lambda r: lj(r) - 1.55, 0.9, 1.1)
        ax = Axes(x_range=[0.8, 2.6, 0.2], y_range=[-1.4, 1.6, 0.5], x_length=7.0, y_length=5.0,
                  axis_config={"include_ticks": False}).shift(LEFT * 2.7 + DOWN * 0.75)
        xl = MathTex(r"r/\sigma", font_size=32).next_to(ax.x_axis.get_end(), DOWN, buff=0.15)
        yl = MathTex(r"\varphi/\varepsilon", font_size=32).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)
        curve = ax.plot(lj, x_range=[rmin, 2.6, 0.005], color=YELLOW, stroke_width=4)
        rep = DashedVMobject(ax.plot(lambda r: 4 * r ** -12, x_range=[(4 / 1.55) ** (1 / 12), 2.6, 0.005],
                                     color=RED_C, stroke_width=2.5), num_dashes=40)
        att = DashedVMobject(ax.plot(lambda r: -4 * r ** -6, x_range=[(4 / 1.4) ** (1 / 6), 2.6, 0.005],
                                     color=BLUE_C, stroke_width=2.5), num_dashes=40)
        repl = MathTex(r"\propto r^{-12}", font_size=30, color=RED_C).next_to(ax.c2p(1.2, 4 * 1.2 ** -12), RIGHT,
                                                                            buff=0.15)
        attl = MathTex(r"\propto -r^{-6}", font_size=30, color=BLUE_C).next_to(ax.c2p(2.05, -4 * 2.05 ** -6), DOWN,
                                                                             buff=0.25)
        eq = MathTex(r"\varphi(r)=4\varepsilon\Big[\Big(\frac{\sigma}{r}\Big)^{12}-\Big(\frac{\sigma}{r}\Big)^{6}\Big]",
                     font_size=44).to_edge(UP, buff=0.3)
        rr = ValueTracker(2.4)
        A1 = always_redraw(lambda: Circle(radius=0.32, color=GREY_A, fill_opacity=0.5).move_to(
            [4.4 - 0.75 * rr.get_value(), 2.0, 0]))
        A2 = always_redraw(lambda: Circle(radius=0.32, color=GREY_A, fill_opacity=0.5).move_to(
            [4.4 + 0.75 * rr.get_value(), 2.0, 0]))
        rlab = MathTex("r", font_size=30).move_to([4.4, 1.45, 0])
        rline = always_redraw(lambda: DoubleArrow([4.4 - 0.75 * rr.get_value(), 1.65, 0],
                                                  [4.4 + 0.75 * rr.get_value(), 1.65, 0], buff=0,
                                                  stroke_width=2, tip_length=0.15, color=GREY_B))
        dot = always_redraw(lambda: Dot(ax.c2p(rr.get_value(), lj(rr.get_value())), color=WHITE, radius=0.09))
        with self.say("Between two noble-gas atoms, a fluctuating dipole induces a dipole in the neighbour, and the "
                      "two attract with minus one over r to the sixth. When the closed shells overlap, the Pauli "
                      "principle pushes back, modelled as one over r to the twelfth. Together they form the "
                      "Lennard-Jones potential."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(A1), FadeIn(A2), FadeIn(rline), FadeIn(rlab),
                      run_time=1.2)
            self.play(Create(att), FadeIn(attl), run_time=1.5)
            self.play(Create(rep), FadeIn(repl), run_time=1.5)
            self.play(Write(eq), Create(curve), FadeIn(dot), run_time=2)
            self.play(rr.animate.set_value(r0), run_time=self.t_left(), rate_func=smooth)

        r0line = DashedLine(ax.c2p(r0, -1.4), ax.c2p(r0, 0), color=GREY_B)
        r0l = MathTex(r"r_0", font_size=30).next_to(ax.c2p(r0, -1.4), DOWN, buff=0.12)
        epsl = DashedLine(ax.c2p(0.8, -1), ax.c2p(r0, -1), color=GREY_B)
        epst = MathTex(r"-\varepsilon", font_size=30).next_to(ax.c2p(0.8, -1), LEFT, buff=0.1)
        side = col([r"s=(\sigma/r)^6:\quad s=\tfrac12\ \Rightarrow\ r_0=2^{1/6}\sigma,\ \ \varphi(r_0)=-\varepsilon",
                    r"s=\tfrac{7}{26}\ \Rightarrow\ r_w=1.24\,\sigma\ \ (\text{max. attraction})",
                    r"k=\varphi''(r_0)=\frac{72\,\varepsilon}{r_0^2},\qquad \omega=\sqrt{k/\mu}"], fs=30, buff=0.45)
        side[1].set_color(BLUE_B)
        side[2].set_color(GREEN_C)
        if side.width > 5.5:
            side.scale_to_fit_width(5.5)
        side.move_to([4.2, -1.0, 0])
        wdot = Dot(ax.c2p(rw, lj(rw)), radius=0.09, color=BLUE_B)
        slope = 24 * (2 * rw ** -13 - rw ** -7) * -1  # phi'(rw)
        tang = Line(ax.c2p(rw - 0.17, lj(rw) - 0.17 * slope), ax.c2p(rw + 0.17, lj(rw) + 0.17 * slope),
                    color=BLUE_B, stroke_width=3)
        kk = 72 / r0 ** 2
        par = ax.plot(lambda r: -1 + 0.5 * kk * (r - r0) ** 2, x_range=[r0 - 0.17, r0 + 0.17, 0.005],
                      color=GREEN_C, stroke_width=3)
        with self.say("Analyse it as the sheets ask. Substitute s equals sigma over r to the sixth, and every "
                      "condition becomes linear. The minimum sits at s equals one half, so r zero equals two to the "
                      "one sixth sigma, with depth minus epsilon. The strongest attractive force lies at the "
                      "inflection point, s equals seven over twenty-six, at one point two four sigma. The curvature "
                      "at the minimum is the spring constant, seventy-two epsilon over r zero squared."):
            self.play(Create(r0line), FadeIn(r0l), Create(epsl), FadeIn(epst), FadeIn(side[0]),
                      run_time=self.t_left(0.3))
            self.play(FadeIn(wdot), Create(tang), FadeIn(side[1]), run_time=self.t_left(0.4))
            self.play(Create(par), FadeIn(side[2]), run_time=self.t_left())
        ex = col([r"\text{Ar}_2:\ \varepsilon=10.4\ \text{meV},\ \ \sigma=3.40\ \text{\AA}",
                  r"k=72\varepsilon/r_0^2=0.82\ \text{N/m}",
                  r"\mu=m_\text{Ar}/2\quad(\text{reduced mass})",
                  r"\omega=\sqrt{k/\mu}=5.0\times10^{12}\ \text{s}^{-1}",
                  r"\nu=0.79\ \text{THz}\ \ (\text{far infrared})"], fs=30, buff=0.28).move_to([3.85, -0.9, 0])
        ex[2].set_color(YELLOW)
        exb = SurroundingRectangle(ex, color=GREY_B, buff=0.18, corner_radius=0.08)
        osc = ValueTracker(0)
        with self.say("Example, an argon pair: epsilon is ten point four milli-electronvolts and sigma three point "
                      "four angstroms, so k is zero point eight two newtons per metre. The two atoms vibrate against "
                      "each other, so use the reduced mass, half an argon mass. Then omega is five times ten to the "
                      "twelve per second, about zero point eight terahertz, in the far infrared."):
            self.play(FadeOut(side), run_time=0.6)
            self.play(FadeIn(ex[0]), Create(exb), run_time=1.2)
            self.play(FadeIn(ex[1]), run_time=self.t_left(0.25))
            n_osc = max(1, int(self.t_left() / 1.2))
            self.play(UpdateFromAlphaFunc(osc, lambda m, a: rr.set_value(r0 + 0.13 * np.sin(2 * PI * n_osc * a))),
                      Succession(FadeIn(ex[2], run_time=1.5), Wait(1.5), FadeIn(ex[3], run_time=1.5),
                                 FadeIn(ex[4], run_time=1.5)), run_time=self.t_left())
        self.clear_all()

        # ---- noble-gas crystal: lattice sums
        A12, A6 = 12.1319, 14.4539
        ub = lambda R: 2 * (A12 * R ** -12 - A6 * R ** -6)
        ax = Axes(x_range=[0.9, 2.0, 0.1], y_range=[-9.5, 3, 2], x_length=6.2, y_length=5.4,
                  axis_config={"include_ticks": False}).move_to([-3.2, -0.6, 0])
        xl = MathTex(r"R/\sigma", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.15)
        yl = MathTex(r"\text{energy per atom}/\varepsilon", font_size=28).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)
        zero = DashedLine(ax.c2p(0.9, 0), ax.c2p(2.0, 0), color=GREY_C, stroke_width=1.5)
        rp = optimize.brentq(lambda r: lj(r) - 3, 0.9, 1.1)
        rc = optimize.brentq(lambda r: ub(r) - 3, 0.95, 1.1)
        pair = ax.plot(lj, x_range=[rp, 2.0, 0.004], color=YELLOW, stroke_width=3.5)
        crys = ax.plot(ub, x_range=[rc, 2.0, 0.004], color=RED_C, stroke_width=4)
        R0 = (2 * A12 / A6) ** (1 / 6)
        pl = Tex("pair", font_size=28, color=YELLOW).next_to(ax.c2p(1.75, lj(1.75)), DOWN, buff=0.12)
        cl = Tex("fcc crystal", font_size=28, color=RED_C).next_to(ax.c2p(1.35, ub(1.35)), RIGHT, buff=0.15)
        mdot = Dot(ax.c2p(R0, ub(R0)), radius=0.09, color=WHITE)
        mlab = MathTex(r"(1.09\,\sigma,\,-8.6\,\varepsilon)", font_size=28).next_to(mdot, DR, buff=0.08)
        form = col([r"U_B=2N\varepsilon\Big[A_{12}\Big(\frac{\sigma}{R}\Big)^{12}-A_6\Big(\frac{\sigma}{R}\Big)^{6}\Big]",
                    r"A_{12}=12.13,\quad A_6=14.45\ \ (\text{12 neighbours})",
                    r"R_0=1.09\,\sigma,\qquad U_B=-8.6\,N\varepsilon"], fs=32, buff=0.45).move_to([3.7, 0.6, 0])
        if form.width > 5.9:
            form.scale_to_fit_width(5.9)
        form.move_to([3.85, 0.6, 0])
        form[2].set_color(YELLOW)
        with self.say("In the crystal, sum the pair potential over all neighbours. For a noble-gas crystal, fcc, the "
                      "twelve nearest neighbours dominate. The lattice sums give R zero equals one point zero nine "
                      "sigma and a binding energy of minus eight point six N epsilon: deeper, and a little closer "
                      "than a single pair."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(zero), Create(pair), FadeIn(pl), run_time=1.5)
            self.play(Write(form[0]), FadeIn(form[1]), run_time=self.t_left(0.35))
            self.play(Create(crys), FadeIn(cl), run_time=self.t_left(0.5))
            self.play(FadeIn(mdot), FadeIn(mlab), FadeIn(form[2]), run_time=self.t_left())
        self.clear_all()

        # ---- ionic chain: Madelung sum and the ionic binding energy
        ions = VGroup()
        for j in range(-7, 8):
            c_ = PLUS if j % 2 == 0 else MINUS
            c = Circle(radius=0.3, color=c_, fill_opacity=0.35).move_to([0.88 * j, 2.6, 0])
            sg = MathTex("+" if j % 2 == 0 else "-", font_size=34).move_to(c)
            ions.add(VGroup(c, sg))
        refbox = Circle(radius=0.42, color=YELLOW).move_to(ions[7])
        ax = Axes(x_range=[0, 12.5, 1], y_range=[0.8, 2.35, 0.5], x_length=6.6, y_length=3.8,
                  axis_config={"include_ticks": False}).move_to([-3.3, -1.5, 0])
        xl = MathTex("n", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        yl = Tex(r"partial sum", font_size=28).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)
        lim = DashedLine(ax.c2p(0, 2 * np.log(2)), ax.c2p(12.5, 2 * np.log(2)), color=YELLOW)
        liml = MathTex(r"2\ln2=1.386", font_size=30, color=YELLOW).move_to(ax.c2p(9.5, 1.85))
        terms = MathTex(r"\alpha=2\Big(1-\frac12+\frac13-\frac14+\dots\Big)", font_size=38).move_to([3.6, 1.0, 0])
        ubf = MathTex(r"U_B=-\frac{N\alpha e^2}{4\pi\varepsilon_0R_0}\Big(1-\frac1n\Big)", font_size=40).move_to(
            [3.6, -0.5, 0])
        nacl = col([r"\text{NaCl: }\alpha=1.748,\ R_0=2.80\ \text{\AA},\ n=12",
                    r"U_B/N=-8.24\ \text{eV}\ \ (\text{Born--Haber: }-8.15)"], fs=30, buff=0.25)
        nacl.next_to(ubf, DOWN, buff=0.4)
        if nacl.width > 6.6:
            nacl.scale_to_fit_width(6.6)
        nacl.move_to([3.65, nacl.get_center()[1], 0])
        S = np.cumsum([2 * (-1) ** (n + 1) / n for n in range(1, 13)])
        with self.say("In an ionic crystal every ion feels every other ion, and the Coulomb sum alternates in sign. "
                      "Along a chain it converges to the Madelung constant, two ln two. In three dimensions it "
                      "converges only when summed in neutral cells."):
            self.play(LaggedStart(*[FadeIn(i, scale=0.5) for i in ions], lag_ratio=0.05), Create(refbox),
                      run_time=1.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Write(terms), run_time=1.5)
            per = self.t_left(0.8) / 12
            for n in range(1, 13):
                anims = [FadeIn(Dot(ax.c2p(n, S[n - 1]), radius=0.07, color=WHITE))]
                if n <= 7:
                    anims.append(Indicate(VGroup(ions[7 - n], ions[7 + n]), scale_factor=1.25))
                self.play(*anims, run_time=per)
            self.play(Create(lim), FadeIn(liml), run_time=self.t_left())
        with self.say("With a repulsion one over r to the n, the binding energy is minus N alpha e squared over four "
                      "pi epsilon zero R zero, times one minus one over n. For sodium chloride, with alpha one point "
                      "seven four eight, that is minus eight point two four electronvolts per ion pair, close to the "
                      "Born-Haber value."):
            self.play(Write(ubf), run_time=2.5)
            self.play(FadeIn(nacl[0]), run_time=self.t_left(0.4))
            self.play(FadeIn(nacl[1]), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"Lennard-Jones: $r_0=2^{1/6}\sigma$, depth $\varepsilon$, $k=72\varepsilon/r_0^2$, $\omega=\sqrt{k/\mu}$",
             "Lennard-Jones: minimum at two to the one sixth sigma, depth epsilon, spring constant seventy-two "
             "epsilon over r zero squared, and the reduced mass in omega."),
            (r"fcc noble-gas crystal: $R_0=1.09\,\sigma$, $U_B=-8.6\,N\varepsilon$",
             "The fcc noble-gas crystal: R zero is one point zero nine sigma, U is minus eight point six N epsilon."),
            (r"ionic: $U_B=-\frac{N\alpha e^2}{4\pi\varepsilon_0R_0}\big(1-\frac1n\big)$, Madelung constant $\alpha$",
             "Ionic crystals: Madelung constant times the Coulomb energy, reduced by one over n."),
        ])


# =========================================================================== c03
class E6Ch03Structure(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c03"
    TITLE = "Structure of solids"

    def construct(self):
        self.intro(r"Struktur der Festk\"orper",
                   "How to describe any crystal by a lattice and a basis, which rotations a lattice allows, and how "
                   "packing and density tell structures apart.")

        # ---- lattice + basis, primitive cells, Wigner-Seitz cell
        a1 = np.array([1.25, 0.0, 0])
        a2 = np.array([0.45, 1.05, 0])
        O = np.array([-3.6, -0.4, 0])
        u = 0.5 * a1 + 0.42 * a2
        pts = []
        for i in range(-6, 7):
            for j in range(-5, 6):
                p = O + i * a1 + j * a2
                if -6.9 < p[0] < 0.4 and -3.6 < p[1] < 3.0:
                    pts.append((i, j, p))
        big = VGroup(*[Dot(p, radius=0.17, color=ATOM_A) for _, _, p in pts])
        small = VGroup(*[Dot(p + u, radius=0.1, color=ATOM_B) for _, _, p in pts if -6.9 < (p + u)[0] < 0.4
                         and (p + u)[1] < 3.0])
        latt = VGroup(*[Dot(p, radius=0.06, color=WHITE) for _, _, p in pts])
        eq1 = Tex(r"crystal $=$ lattice $+$ basis", font_size=40).move_to([3.7, 2.6, 0])
        eq1d = Tex(r"(Kristall $=$ Gitter $+$ Basis)", font_size=30, color=GREY_B).next_to(eq1, DOWN, buff=0.15)
        Rv = MathTex(r"\mathbf R=n_1\mathbf a_1+n_2\mathbf a_2+n_3\mathbf a_3,\quad n_i\in\mathbb Z", font_size=34)
        Rv.move_to([3.7, 1.2, 0])
        va1 = Arrow(O, O + a1, buff=0, color=YELLOW, stroke_width=5, max_tip_length_to_length_ratio=0.2)
        va2 = Arrow(O, O + a2, buff=0, color=YELLOW, stroke_width=5, max_tip_length_to_length_ratio=0.2)
        la1 = MathTex(r"\mathbf a_1", font_size=30, color=YELLOW).next_to(va1, DOWN, buff=0.08)
        la2 = MathTex(r"\mathbf a_2", font_size=30, color=YELLOW).next_to(va2.get_end(), LEFT, buff=0.08)
        cell = Polygon(O, O + a1, O + a1 + a2, O + a2, color=YELLOW, fill_opacity=0.15, stroke_width=3)
        with self.say("A crystal is a lattice plus a basis: Gitter plus Basis. The Bravais lattice is the set of all "
                      "vectors R equals n one a one plus n two a two plus n three a three, with integer n. At every "
                      "lattice point sits the same group of atoms, the basis."):
            self.play(LaggedStart(*[FadeIn(d) for d in big], lag_ratio=0.01),
                      LaggedStart(*[FadeIn(d) for d in small], lag_ratio=0.01), run_time=1.5)
            self.play(Write(eq1), FadeIn(eq1d), run_time=1.5)
            self.play(big.animate.set_opacity(0.25), small.animate.set_opacity(0.25), FadeIn(latt), run_time=1.2)
            self.play(GrowArrow(va1), GrowArrow(va2), FadeIn(la1), FadeIn(la2), Write(Rv), run_time=2)
            bA = Dot(O, radius=0.17, color=ATOM_A)
            bB = Dot(O + u, radius=0.1, color=ATOM_B)
            self.play(FadeIn(bA), FadeIn(bB), Indicate(VGroup(bA, bB), scale_factor=1.4), run_time=self.t_left(0.6))
            self.play(big.animate.set_opacity(1), small.animate.set_opacity(1), run_time=self.t_left())

        alt = Polygon(O, O + a1, O + 2 * a1 + a2, O + a1 + a2, color=TEAL_C, fill_opacity=0.15, stroke_width=3)
        cl = Tex(r"primitive cell: one lattice point,\\ $V_Z=|\mathbf a_1\cdot(\mathbf a_2\times\mathbf a_3)|$",
                 font_size=32).move_to([3.7, -0.3, 0])
        P0 = O + 2 * a1 + 1 * a2
        nbs = [P0 + i * a1 + j * a2 for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
        nbs += [P0 + 2 * a1 - a2, P0 - 2 * a1 + a2, P0 + a1 - 2 * a2, P0 - a1 + 2 * a2]
        poly = ws_cell(P0, nbs)
        spokes = VGroup(*[Line(P0, q, color=GREY_B, stroke_width=2) for q in nbs[:8]])
        ws = Polygon(*poly, color=GREEN_C, fill_opacity=0.25, stroke_width=4)
        wsl = Tex(r"Wigner--Seitz cell", font_size=32, color=GREEN_C).move_to([3.7, -1.9, 0])
        with self.say("A cell spanned by primitive vectors holds exactly one lattice point. The choice is not unique, "
                      "but every primitive cell has the same volume: the quick test for primitivity. The most "
                      "symmetric choice is the Wigner-Seitz cell, the region closer to one lattice point than to any "
                      "other."):
            self.play(Create(cell), FadeIn(cl), run_time=1.5)
            self.play(Transform(cell, alt), run_time=1.5)
            self.play(Create(spokes), run_time=self.t_left(0.4))
            self.play(DrawBorderThenFill(ws), FadeIn(wsl), FadeOut(spokes), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()

        # ---- crystallographic restriction
        aa = 2.4
        A = np.array([-3.2, -2.3, 0])
        B = A + RIGHT * aa
        al = ValueTracker(0.35)
        dA = Dot(A, radius=0.11, color=WHITE)
        dB = Dot(B, radius=0.11, color=WHITE)
        lA = MathTex("A", font_size=32).next_to(dA, DOWN, buff=0.12)
        lB = MathTex("B", font_size=32).next_to(dB, DOWN, buff=0.12)
        base_l = Line(A, B, color=GREY_A, stroke_width=3)
        bl = MathTex("a", font_size=30).next_to(base_l, DOWN, buff=0.12)

        def Bp():
            a = al.get_value()
            return A + aa * np.array([np.cos(a), np.sin(a), 0])

        def Ap():
            a = al.get_value()
            return B + aa * np.array([-np.cos(a), np.sin(a), 0])

        def mval():
            return 1 - 2 * np.cos(al.get_value())

        def is_int():
            return abs(mval() - round(mval())) < 0.02

        arms = always_redraw(lambda: VGroup(DashedLine(A, Bp(), color=GREY_B, stroke_width=2),
                                            DashedLine(B, Ap(), color=GREY_B, stroke_width=2)))
        arcs = always_redraw(lambda: VGroup(
            Arc(radius=0.55, start_angle=0, angle=al.get_value(), arc_center=A, color=YELLOW, stroke_width=2.5),
            Arc(radius=0.55, start_angle=PI, angle=-al.get_value(), arc_center=B, color=YELLOW, stroke_width=2.5)))
        top = always_redraw(lambda: Line(Bp(), Ap(), color=GREEN_C if is_int() else RED_C, stroke_width=4)
                            if abs(mval()) > 0.02 else VMobject())
        pB = always_redraw(lambda: Dot(Bp(), radius=0.11, color=TEAL_C))
        pA = always_redraw(lambda: Dot(Ap(), radius=0.11, color=TEAL_C))
        lBp = always_redraw(lambda: MathTex("B'", font_size=30, color=TEAL_C).next_to(Bp(), UL, buff=0.08))
        lAp = always_redraw(lambda: MathTex("A'", font_size=30, color=TEAL_C).next_to(Ap(), UR, buff=0.08))
        rel = MathTex(r"\overline{B'A'}=a\,(1-2\cos\alpha)=m\,a", font_size=36).move_to([4.2, 2.6, 0])
        mlab = MathTex(r"m=", font_size=36).move_to([3.4, 1.6, 0])
        mnum = always_redraw(lambda: DecimalNumber(mval(), num_decimal_places=2, font_size=36,
                                                   color=GREEN_C if is_int() else RED_C).next_to(mlab, RIGHT, buff=0.15))
        alab = MathTex(r"\alpha=", font_size=36).move_to([3.4, 0.9, 0])
        anum = always_redraw(lambda: DecimalNumber(np.degrees(al.get_value()), num_decimal_places=0, font_size=36,
                                                   unit=r"^\circ").next_to(alab, RIGHT, buff=0.15))
        with self.say("Why only two, three, four and six-fold rotation axes? Take two lattice points A and B, the "
                      "shortest translation a apart. Rotate B about A by alpha, and A about B by minus alpha. The new "
                      "points are lattice points on a parallel line, so their distance, a times one minus two cosine "
                      "alpha, must be an integer multiple of a."):
            self.play(FadeIn(dA), FadeIn(dB), FadeIn(lA), FadeIn(lB), Create(base_l), FadeIn(bl), run_time=1.2)
            self.add(arms, arcs, top, pB, pA, lBp, lAp)
            self.play(FadeIn(alab), FadeIn(anum), run_time=0.8)
            self.play(al.animate.set_value(0.8), run_time=self.t_left(0.4))
            self.play(Write(rel), FadeIn(mlab), FadeIn(mnum), run_time=2)
            self.play(al.animate.set_value(1.3), run_time=self.t_left())
        allowed = [(60, 6), (90, 4), (120, 3), (180, 2)]
        tab = VGroup(*[MathTex(rf"{d}^\circ:\ {n}\text{{-fold}}", font_size=34, color=GREEN_C) for d, n in allowed])
        tab.add(MathTex(r"360^\circ:\ 1\text{-fold}", font_size=34, color=GREEN_C))
        tab.arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([4.4, -1.3, 0])
        five = MathTex(r"72^\circ:\ m=0.38\ \Rightarrow\ \text{no 5-fold axis}", font_size=34, color=RED_C)
        five.move_to([3.6, -3.55, 0])
        with self.say("That allows only sixty, ninety, one hundred twenty and one hundred eighty degrees, besides the "
                      "full turn. Seventy-two degrees gives no integer: five-fold symmetry is impossible in a "
                      "periodic crystal."):
            per = self.t_left(0.6) / 4
            for k, (d, n) in enumerate(allowed):
                self.play(al.animate.set_value(np.radians(d)), FadeIn(tab[k]), run_time=per * 0.75)
                self.wait(per * 0.25)
            self.play(FadeIn(tab[4]), al.animate.set_value(np.radians(72)), run_time=self.t_left(0.5))
            self.play(FadeIn(five), run_time=self.t_left())
        self.clear_all()

        # ---- cubic lattices, packing, density
        s = 1.75
        names = ["sc", "bcc", "fcc"]
        xs = [-3.2, 0.8, 4.8]
        cubes = VGroup()
        corners = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        edges = [(p, q) for p in corners for q in corners if sum(abs(np.array(p) - np.array(q))) == 1 and p < q]
        for k, (name, x0) in enumerate(zip(names, xs)):
            o = np.array([x0 - 1.1, 0.0, 0])
            g = VGroup()
            for p, q in edges:
                g.add(Line(proj(o, s, *p), proj(o, s, *q), color=GREY_B, stroke_width=2))
            for p in corners:
                g.add(Dot(proj(o, s, *p), radius=0.12, color=GREY_A))
            if name == "bcc":
                g.add(Dot(proj(o, s, 0.5, 0.5, 0.5), radius=0.14, color=YELLOW))
            if name == "fcc":
                for f in [(0.5, 0.5, 0), (0.5, 0.5, 1), (0.5, 0, 0.5), (0.5, 1, 0.5), (0, 0.5, 0.5), (1, 0.5, 0.5)]:
                    g.add(Dot(proj(o, s, *f), radius=0.13, color=YELLOW))
            g.add(Tex(name, font_size=40).move_to([x0 + 0.1, 3.0, 0]))
            cubes.add(g)
        data = [[r"points per cube", "1", "2", "4"],
                [r"nearest neighbours", "6", "8", "12"],
                [r"packing fraction", "0.52", "0.68", "0.74"]]
        tab = VGroup()
        for i, row in enumerate(data):
            y = -1.0 - 0.72 * i
            tab.add(Tex(row[0], font_size=30, color=GREY_B).move_to([-6.9, y, 0], aligned_edge=LEFT))
            for j in range(3):
                tab.add(Tex(row[j + 1], font_size=32).move_to([xs[j] + 0.1, y, 0]))
        with self.say("In three dimensions, know the cubic lattices. Simple cubic: one point per cube, six "
                      "neighbours. Body-centred: two points, eight neighbours. Face-centred: four points, twelve "
                      "neighbours, and packing fractions of point five two, point six eight and point seven four."):
            for c in cubes:
                self.play(Create(c), run_time=self.t_left(0.2))
            self.play(LaggedStart(*[FadeIn(t) for t in tab], lag_ratio=0.08), run_time=self.t_left())
        calc = col([r"n=\frac{\varrho\,a^3}{m}=\frac{8.96\ \text{g/cm}^3\cdot(3.61\ \text{\AA})^3}{63.55\ \text{u}}",
                    r"=\frac{4.22\times10^{-25}\ \text{kg}}{1.055\times10^{-25}\ \text{kg}}=3.99\ \Rightarrow\ \text{fcc}"],
                   fs=34, buff=0.3).move_to([0, -2.0, 0])
        calc[1].shift(RIGHT * 1.0)
        q = Tex("Is copper fcc?", font_size=34, color=YELLOW).move_to([-5.2, -0.95, 0])
        box_ = SurroundingRectangle(cubes[2], color=YELLOW, buff=0.15, corner_radius=0.1)
        with self.say("Worked example: is copper face-centred cubic? Density eight point nine six grams per cubic "
                      "centimetre, lattice constant three point six one angstroms, atomic mass sixty-three point five "
                      "five u. The number of atoms per cube is rho a cubed over m: three point nine nine. Four atoms, "
                      "so face-centred cubic."):
            self.play(FadeOut(tab), FadeIn(q), run_time=0.8)
            self.play(Write(calc[0]), run_time=self.t_left(0.45))
            self.play(Write(calc[1]), run_time=self.t_left(0.6))
            self.play(Create(box_), run_time=self.t_left())
        self.clear_all()

        # ---- distortions of an ionic chain (sheet 1)
        ac = 1.3
        delta = ValueTracker(0)
        ys = [2.0, 0.0, -2.0]
        titles = ["undistorted", r"alternating $\pm\delta$", r"uniform $+\delta$"]

        def chain(y, mode):
            g = VGroup()
            for n in range(-4, 5):
                g.add(VGroup(Circle(radius=0.27, color=MINUS, fill_opacity=0.35),
                             MathTex("-", font_size=30)).move_to([n * ac, y, 0]))
            for n in range(-5, 5):
                sh = 0 if mode == 0 else (delta.get_value() * (1 if (n % 2 == 0 or mode == 2) else -1))
                g.add(VGroup(Circle(radius=0.17, color=PLUS, fill_opacity=0.6),
                             MathTex("+", font_size=24)).move_to([(n + 0.5) * ac + sh, y, 0]))
            return g

        ch = [always_redraw(lambda y=y, m=m: chain(y, m)) for y, m in zip(ys, range(3))]
        tl = VGroup(*[Tex(t_, font_size=28, color=GREY_B).move_to([-5.5, y + 0.6, 0]) for t_, y in zip(titles, ys)])
        b0 = BraceBetweenPoints([0, ys[0] - 0.35, 0], [ac, ys[0] - 0.35, 0], DOWN, buff=0.02)
        b0l = MathTex("a", font_size=28).next_to(b0, DOWN, buff=0.05)
        b1 = BraceBetweenPoints([0, ys[1] - 0.35, 0], [2 * ac, ys[1] - 0.35, 0], DOWN, buff=0.02, color=YELLOW)
        b1l = Tex(r"period $2a$, 4 ions", font_size=26, color=YELLOW).next_to(b1, DOWN, buff=0.05)
        b2 = BraceBetweenPoints([0, ys[2] - 0.35, 0], [ac, ys[2] - 0.35, 0], DOWN, buff=0.02, color=YELLOW)
        b2l = Tex(r"period $a$", font_size=26, color=YELLOW).next_to(b2, DOWN, buff=0.05)
        inv1 = Star(n=5, outer_radius=0.14, color=GREEN_C, fill_opacity=1).move_to([ac, ys[1] + 0.5, 0])
        inv1l = Tex(r"inversion centre: no dipole", font_size=26, color=GREEN_C).move_to([4.6, ys[1] + 0.6, 0])
        dip = VGroup(*[Arrow([(n + 0.25) * ac, ys[2] + 0.55, 0], [(n + 0.75) * ac, ys[2] + 0.55, 0], buff=0,
                             color=RED_C, stroke_width=3, max_tip_length_to_length_ratio=0.3) for n in range(-3, 4)])
        dipl = Tex(r"no inversion centre: dipole per cell, polar", font_size=26, color=RED_C).move_to(
            [3.2, -3.55, 0])
        with self.say("Sheet one asks what a distortion does. Take an ionic chain and shift the cations. If they shift "
                      "alternately, translation by a no longer maps the chain onto itself: the period doubles, and "
                      "the cell holds four ions. But an inversion centre survives on the anions, so there is no "
                      "dipole."):
            self.add(*ch)
            self.play(FadeIn(tl), FadeIn(b0), FadeIn(b0l), run_time=1.5)
            self.play(delta.animate.set_value(0.22), run_time=2)
            self.play(GrowFromCenter(b1), FadeIn(b1l), run_time=self.t_left(0.45))
            self.play(FadeIn(inv1, scale=2), FadeIn(inv1l), run_time=self.t_left())
        with self.say("If all cations shift the same way, the period stays a, but the inversion centre is lost. Every "
                      "cell now carries a dipole: the crystal is polar, like ferroelectric barium titanate."):
            self.play(GrowFromCenter(b2), FadeIn(b2l), run_time=self.t_left(0.35))
            self.play(LaggedStart(*[GrowArrow(d) for d in dip], lag_ratio=0.1), FadeIn(dipl), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"crystal $=$ Bravais lattice $+$ basis; a primitive cell holds one lattice point",
             "A crystal is a Bravais lattice plus a basis, and a primitive cell holds exactly one lattice point."),
            (r"translations allow only 1-, 2-, 3-, 4- and 6-fold axes",
             "Translations allow only one, two, three, four and six-fold rotation axes."),
            (r"$n=\varrho a^3/m$ decides sc, bcc or fcc; distortions: test translations, then inversion",
             "Rho a cubed over m decides the cubic lattice, and for a distortion test the translations first, then "
             "the inversion centre."),
        ])


# =========================================================================== c04
class E6Ch04StructureDetermination(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c04"
    TITLE = "Structure determination"

    def construct(self):
        self.intro("Strukturbestimmung",
                   "Diffraction measures the Fourier transform of a crystal. This chapter builds the reciprocal "
                   "lattice and finds where reflections appear and how strong they are.")

        # ---- scattering amplitude, reciprocal lattice of the hexagonal net, Brillouin zone
        A = 1.05
        h1 = A * np.array([1, 0, 0])
        h2 = A * np.array([0.5, np.sqrt(3) / 2, 0])
        Or = np.array([-4.2, -1.1, 0])
        real = VGroup(*[Dot(Or + i * h1 + j * h2, radius=0.07) for i in range(-5, 6) for j in range(-4, 5)
                        if np.linalg.norm(i * h1 + j * h2) < 2.6])
        ra1 = Arrow(Or, Or + h1, buff=0, color=YELLOW, stroke_width=4, max_tip_length_to_length_ratio=0.2)
        ra2 = Arrow(Or, Or + h2, buff=0, color=YELLOW, stroke_width=4, max_tip_length_to_length_ratio=0.2)
        lr1 = MathTex(r"\mathbf a_1", font_size=28, color=YELLOW).next_to(ra1, DOWN, buff=0.05)
        lr2 = MathTex(r"\mathbf a_2", font_size=28, color=YELLOW).next_to(ra2.get_end(), LEFT, buff=0.05)
        rt = Tex("real space", font_size=32, color=GREY_B).move_to(Or + UP * 2.95)
        fac = 0.18
        b1 = fac * 2 * PI / A * np.array([1, -1 / np.sqrt(3), 0])
        b2 = fac * 2 * PI / A * np.array([0, 2 / np.sqrt(3), 0])
        Ok = np.array([2.4, -1.1, 0])
        recip = VGroup(*[Dot(Ok + i * b1 + j * b2, radius=0.08, color=TEAL_C) for i in range(-4, 5)
                         for j in range(-4, 5) if np.linalg.norm(i * b1 + j * b2) < 2.8])
        rb1 = Arrow(Ok, Ok + b1, buff=0, color=TEAL_C, stroke_width=4, max_tip_length_to_length_ratio=0.12)
        rb2 = Arrow(Ok, Ok + b2, buff=0, color=TEAL_C, stroke_width=4, max_tip_length_to_length_ratio=0.12)
        lb1 = MathTex(r"\mathbf b_1", font_size=28, color=TEAL_C).next_to(rb1.get_end(), DR, buff=0.02)
        lb2 = MathTex(r"\mathbf b_2", font_size=28, color=TEAL_C).next_to(rb2.get_end(), RIGHT, buff=0.08)
        kt = Tex("reciprocal space", font_size=32, color=GREY_B).move_to(Ok + UP * 2.95)
        bnb = [Ok + i * b1 + j * b2 for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
        bz = Polygon(*ws_cell(Ok, bnb), color=YELLOW, fill_opacity=0.2, stroke_width=3)
        bzl = Tex(r"1st Brillouin zone", font_size=28, color=YELLOW).next_to(recip, DOWN, buff=0.12)
        amp = MathTex(r"A(\mathbf K)=\int\varrho(\mathbf r)\,e^{-i\mathbf K\cdot\mathbf r}\,\mathrm dV,\qquad "
                      r"\mathbf K=\mathbf k-\mathbf k_0", font_size=38).to_edge(UP, buff=0.3)
        beq = MathTex(r"\mathbf b_1=2\pi\,\frac{\mathbf a_2\times\mathbf a_3}{V_Z},\qquad "
                      r"\mathbf a_i\cdot\mathbf b_j=2\pi\,\delta_{ij}", font_size=38).to_edge(UP, buff=0.25)
        with self.say("Scatter a wave elastically, and the amplitude is the Fourier transform of the scattering "
                      "density, with the scattering vector K equals k minus k zero. A periodic density is a Fourier "
                      "series whose wave vectors form the reciprocal lattice."):
            self.play(Write(amp), run_time=2.5)
            self.play(FadeIn(real), FadeIn(rt), GrowArrow(ra1), GrowArrow(ra2), FadeIn(lr1), FadeIn(lr2),
                      run_time=self.t_left(0.5))
            self.play(FadeIn(recip), FadeIn(kt), run_time=self.t_left())
        with self.say("Its basis: b one equals two pi, a two cross a three, over the cell volume, so that a i dot b "
                      "j equals two pi delta i j. The hexagonal net has a hexagonal reciprocal lattice, turned by "
                      "thirty degrees. Its Wigner-Seitz cell is the first Brillouin zone."):
            self.play(ReplacementTransform(amp, beq), run_time=2)
            self.play(GrowArrow(rb1), GrowArrow(rb2), FadeIn(lb1), FadeIn(lb2), run_time=self.t_left(0.5))
            self.play(DrawBorderThenFill(bz), FadeIn(bzl), run_time=self.t_left())
        self.clear_all()

        # ---- Laue condition from the 1D lattice sum (sheet 3)
        N = ValueTracker(2)
        ax = Axes(x_range=[-0.3, 2.3, 1], y_range=[0, 110, 25], x_length=8.2, y_length=4.0,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [0, 1, 2]},
                  y_axis_config={"numbers_to_include": [25, 50, 75, 100]}).move_to([-2.4, -1.35, 0])
        xl = MathTex(r"Ka/2\pi", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.3)
        yl = MathTex(r"I", font_size=30).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)

        def inten(x, n):
            sd = np.sin(PI * x)
            return n * n if abs(sd) < 1e-6 else (np.sin(n * PI * x) / sd) ** 2

        def icurve():
            n = int(round(N.get_value()))
            xs_ = np.linspace(-0.3, 2.3, 1300)
            return VMobject(color=YELLOW, stroke_width=3.5).set_points_as_corners(
                [ax.c2p(x, inten(x, n)) for x in xs_])

        cur = always_redraw(icurve)
        row = always_redraw(lambda: VGroup(*[Dot([-6.2 + 0.55 * k, 2.6, 0], radius=0.1, color=ATOM_A)
                                             for k in range(int(round(N.get_value())))]))
        nlab = always_redraw(lambda: MathTex(rf"N={int(round(N.get_value()))}", font_size=34).move_to([-6.0, 1.9, 0]))
        frm = MathTex(r"I(K)=\frac{\sin^2(NKa/2)}{\sin^2(Ka/2)}", font_size=38).move_to([4.6, 2.5, 0])
        pk = col([r"\text{peaks at }Ka=2\pi h", r"\text{height }N^2,\ \ \text{width}\propto1/N"], fs=32, buff=0.25)
        pk.move_to([4.6, 1.0, 0])
        laue = MathTex(r"\text{Laue: }\ \mathbf K=\mathbf G", font_size=40, color=YELLOW).move_to([5.0, -0.6, 0])
        laue_b = SurroundingRectangle(laue, color=YELLOW, buff=0.15, corner_radius=0.08)
        with self.say("Add the waves from N atoms of a chain, as on sheet three. The intensity is sine squared of N "
                      "K a over two, over sine squared of K a over two. It peaks wherever K a is a multiple of two "
                      "pi, with height N squared and a width proportional to one over N. For a large crystal only K "
                      "equals G survives: the Laue condition."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(row), FadeIn(nlab), run_time=1.2)
            self.play(Create(cur), Write(frm), run_time=1.5)
            per = self.t_left(0.65) / 8
            for n in range(3, 11):
                self.play(N.animate.set_value(n), run_time=per)
            self.play(FadeIn(pk), run_time=self.t_left(0.35))
            self.play(FadeIn(laue), Create(laue_b), run_time=self.t_left())
        self.clear_all()

        # ---- Ewald construction, Bragg's law, copper example
        g = 0.78
        O = np.array([4.1, -0.5, 0])
        kmag = 3.1
        C = O + LEFT * kmag
        ang = ValueTracker(0.0)
        win = (-2.3, 6.9, -3.7, 3.3)
        base = [np.array([i * g, j * g, 0]) for i in range(-14, 6) for j in range(-10, 11)]

        def rot(v, th):
            c, s = np.cos(th), np.sin(th)
            return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], 0])

        def lattice():
            th = ang.get_value()
            grp = VGroup()
            for v in base:
                p = O + rot(v, th)
                if not (win[0] < p[0] < win[1] and win[2] < p[1] < win[3]):
                    continue
                on = abs(np.linalg.norm(p - C) - kmag) < 0.07 and np.linalg.norm(v) > 1e-6
                grp.add(Dot(p, radius=0.13 if on else 0.05, color=YELLOW if on else TEAL_C))
            return grp

        def kvecs():
            th = ang.get_value()
            grp = VGroup()
            for v in base:
                p = O + rot(v, th)
                if np.linalg.norm(v) > 1e-6 and abs(np.linalg.norm(p - C) - kmag) < 0.07 and \
                        win[0] < p[0] < win[1] and win[2] < p[1] < win[3]:
                    grp.add(Arrow(C, p, buff=0, color=YELLOW, stroke_width=3, max_tip_length_to_length_ratio=0.06))
                    grp.add(Arrow(O, p, buff=0, color=RED_C, stroke_width=3, max_tip_length_to_length_ratio=0.1))
            return grp

        L = always_redraw(lattice)
        sphere = Circle(radius=kmag, color=WHITE, stroke_width=2.5).move_to(C)
        k0 = Arrow(C, O, buff=0, color=BLUE_C, stroke_width=5, max_tip_length_to_length_ratio=0.06)
        k0l = MathTex(r"\mathbf k_0", font_size=32, color=BLUE_C).next_to(k0, DOWN, buff=0.08).shift(LEFT * 0.6)
        Ol = MathTex("0", font_size=28).next_to(O, DR, buff=0.05)
        left = col([r"\text{Laue: }\mathbf K=\mathbf G",
                    r"K=2k\sin\theta,\ \ G=\frac{2\pi n}{d}",
                    r"\Rightarrow\ 2d\sin\theta=n\lambda"], fs=34, buff=0.38).move_to([-4.8, 1.9, 0])
        left[2].set_color(YELLOW)
        cu = col([r"\text{Cu: }a=3.615\ \text{\AA},\ \lambda=1.541\ \text{\AA}",
                  r"d_{111}=a/\sqrt3=2.087\ \text{\AA}",
                  r"\sin\theta=\lambda/2d\ \Rightarrow\ 2\theta=43.3^\circ"], fs=30, buff=0.3).move_to([-4.75, -1.9, 0])
        for grp_, y_ in ((left, 1.9), (cu, -1.9)):
            if grp_.width > 4.4:
                grp_.scale_to_fit_width(4.4)
            grp_.move_to([-4.8, y_, 0])
        for m in [*left, *cu]:
            m.set_z_index(3)
        shade = Rectangle(width=4.75, height=8.2, stroke_width=0, fill_color=BLACK, fill_opacity=1).move_to([-4.8, 0, 0])
        shade.set_z_index(2)
        with self.say("Ewald's construction: draw k zero ending at the origin of the reciprocal lattice, and a sphere "
                      "of radius k around its start. Every lattice point on the sphere gives a reflection. Usually "
                      "none does, so you rotate the crystal or use a powder."):
            self.add(shade)
            self.play(FadeIn(L), GrowArrow(k0), FadeIn(k0l), FadeIn(Ol), FadeIn(left[0]), run_time=1.5)
            self.play(Create(sphere), run_time=1.5)
            K = always_redraw(kvecs)
            self.add(K)
            self.play(ang.animate.set_value(0.12), run_time=self.t_left(0.5), rate_func=smooth)
            self.play(ang.animate.set_value(0.55), run_time=self.t_left(), rate_func=linear)
        with self.say("With K equals two k sine theta, and G equals two pi n over d, the Laue condition becomes "
                      "Bragg's law: two d sine theta equals n lambda. Example: copper, a equals three point six one "
                      "five angstroms, with copper K alpha X-rays of one point five four angstroms. The one one one "
                      "planes are a over root three apart, two point zero nine angstroms, so the reflection appears "
                      "at two theta equals forty-three point three degrees."):
            self.play(FadeIn(left[1]), run_time=1.5)
            self.play(FadeIn(left[2]), run_time=1.5)
            self.play(FadeIn(cu[0]), run_time=self.t_left(0.3))
            self.play(FadeIn(cu[1]), run_time=self.t_left(0.45))
            self.play(FadeIn(cu[2]), run_time=self.t_left())
        self.clear_all()

        # ---- structure factor: reflections in the (hk0) plane
        sfx = VGroup(
            MathTex(r"S_{hkl}=\sum_\alpha f_\alpha\,e^{-2\pi i(hu_\alpha+kv_\alpha+lw_\alpha)}", font_size=38),
            MathTex(r"I_{hkl}\propto|S_{hkl}|^2", font_size=36),
        ).arrange(DOWN, buff=0.3).move_to([3.5, 2.5, 0])
        sp = 0.64
        Oc = np.array([-3.4, -0.4, 0])
        grid = {}
        for h in range(-5, 6):
            for k in range(-5, 6):
                grid[(h, k)] = Dot(Oc + sp * np.array([h, k, 0]), radius=0.1, color=TEAL_C)
        G = VGroup(*grid.values())
        hl = MathTex("h", font_size=30).move_to(Oc + sp * np.array([6, 0, 0]))
        kl = MathTex("k", font_size=30).move_to(Oc + sp * np.array([0, 6, 0]))
        lab = MathTex(r"l=0", font_size=30, color=GREY_B).move_to(Oc + sp * np.array([-4.6, 6, 0]))
        tag = Tex("simple cubic: all", font_size=34).move_to([3.5, 0.8, 0])
        rules = VGroup(
            MathTex(r"\text{bcc: } S=f\big[1+e^{-i\pi(h+k+l)}\big]\ \Rightarrow\ h+k+l\ \text{even}", font_size=32),
            MathTex(r"\text{fcc: } h,k,l\ \text{all even or all odd}", font_size=32),
            MathTex(r"\text{diamond: also not }h+k+l=4n+2", font_size=32),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        rules.scale_to_fit_width(min(rules.width, 6.0))
        rules.move_to([3.95, -0.9, 0])
        orig = Dot(Oc, radius=0.1, color=WHITE)
        with self.say("The lattice decides where reflections can appear, the basis how strong they are. The "
                      "structure factor S h k l sums the form factors of the atoms in the cell, each with its "
                      "phase."):
            self.play(Write(sfx[0]), run_time=2.5)
            self.play(FadeIn(sfx[1]), LaggedStart(*[FadeIn(d) for d in G], lag_ratio=0.005), FadeIn(hl), FadeIn(kl),
                      FadeIn(lab), FadeIn(orig), FadeIn(tag), run_time=self.t_left())

        def kill(pred):
            gone = [d for (h, k), d in grid.items() if pred(h, k) and d.get_fill_opacity() > 0.5]
            return [d.animate.set_fill(opacity=0.12).scale(0.6) for d in gone]

        with self.say("For bcc, described with the cube, reflections with odd h plus k plus l vanish. For fcc, only h "
                      "k l all even or all odd survive. Diamond also loses the even ones with h plus k plus l equal "
                      "to four n plus two, like two zero zero."):
            self.play(FadeIn(rules[0]), *kill(lambda h, k: (h + k) % 2 == 1),
                      Transform(tag, Tex("bcc", font_size=34).move_to(tag)), run_time=self.t_left(0.33))
            self.play(FadeIn(rules[1]), *kill(lambda h, k: h % 2 == 1 or k % 2 == 1),
                      Transform(tag, Tex("fcc", font_size=34).move_to(tag)), run_time=self.t_left(0.5))
            self.play(FadeIn(rules[2]), *kill(lambda h, k: h % 2 == 0 and k % 2 == 0 and (h + k) % 4 == 2),
                      Transform(tag, Tex("diamond", font_size=34).move_to(tag)), run_time=self.t_left())
        note = Tex(r"extinctions $=$ you indexed\\with a non-primitive cell", font_size=34, color=YELLOW).move_to(
            [3.95, -2.9, 0])
        with self.say("Such extinctions mean you indexed with a non-primitive cell: the surviving points are the true "
                      "reciprocal lattice."):
            self.play(Write(note), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$\mathbf a_i\cdot\mathbf b_j=2\pi\delta_{ij}$; Brillouin zone $=$ Wigner--Seitz cell in $k$-space",
             "a i dot b j equals two pi delta i j, and the first Brillouin zone is the Wigner-Seitz cell of the "
             "reciprocal lattice."),
            (r"Laue $\mathbf K=\mathbf G$ $\Leftrightarrow$ Bragg $2d\sin\theta=n\lambda$",
             "The Laue condition K equals G is Bragg's law in disguise."),
            (r"$S_{hkl}$: bcc $h+k+l$ even, fcc unmixed, diamond also not $4n+2$",
             "The structure factor gives the extinction rules: bcc needs h plus k plus l even, fcc unmixed indices."),
        ])


# =========================================================================== c06
class E6Ch06LatticeDynamics(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c06"
    TITLE = "Lattice dynamics"

    def construct(self):
        self.intro("Gitterdynamik",
                   "How the atoms of a crystal vibrate together: dispersion relations, phonons, and the heat "
                   "capacity they produce.")

        # ---- monatomic chain + dispersion + zone reduction
        q = ValueTracker(0.25)         # in units of pi/a
        t = ValueTracker(0)
        t.add_updater(lambda m, dt: m.increment_value(dt))
        self.add(t)
        d = 0.82
        xs = np.arange(-7, 8) * d
        y0 = 2.3
        amp = 0.42

        def w_of(qq):
            return 2 * abs(np.sin(PI * qq / 2))

        def disp(s, qq):
            return amp * np.cos(PI * qq * s - 2.2 * w_of(qq) * t.get_value())

        chain = always_redraw(lambda: VGroup(*[Dot([x, y0 + disp(s, q.get_value()), 0], radius=0.13, color=ATOM_A)
                                               for s, x in zip(range(-7, 8), xs)]))
        springs = always_redraw(lambda: VGroup(*[Line([xs[i], y0 + disp(i - 7, q.get_value()), 0],
                                                      [xs[i + 1], y0 + disp(i - 6, q.get_value()), 0],
                                                      color=GREY_C, stroke_width=2) for i in range(len(xs) - 1)]))
        wave = always_redraw(lambda: FunctionGraph(
            lambda x: y0 + amp * np.cos(PI * q.get_value() * x / d - 2.2 * w_of(q.get_value()) * t.get_value()),
            x_range=[xs[0], xs[-1], 0.01], color=ATOM_A, stroke_width=1.5, stroke_opacity=0.5))
        ax = Axes(x_range=[-1, 1, 0.5], y_range=[0, 2.3, 1], x_length=6.0, y_length=3.4,
                  axis_config={"include_ticks": False}).move_to([-3.2, -1.45, 0])
        ql = MathTex("q", font_size=30).next_to(ax.x_axis.get_end(), RIGHT, buff=0.1)
        wl = MathTex(r"\omega", font_size=30).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        zb = VGroup(*[MathTex(s, font_size=26).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                      for s, v in [(r"-\frac{\pi}{a}", -1), (r"\frac{\pi}{a}", 1)]])
        disp_c = ax.plot(w_of, x_range=[-1, 1, 0.005], color=YELLOW, stroke_width=4)
        sound = DashedLine(ax.c2p(0, 0), ax.c2p(0.7, PI * 0.7), color=GREY_B)
        qd = always_redraw(lambda: Dot(ax.c2p(q.get_value(), w_of(q.get_value())), color=WHITE, radius=0.09))
        eq = MathTex(r"\omega(q)=2\sqrt{\frac{C}{M}}\,\Big|\sin\frac{qa}{2}\Big|", font_size=42).move_to([3.6, -0.9, 0])
        eqs = MathTex(r"q\to0:\ \ \omega=v_s\,q,\ \ v_s=a\sqrt{C/M}", font_size=34, color=GREY_B).next_to(eq, DOWN,
                                                                                                       buff=0.35)
        with self.say("Couple each atom to its neighbours by springs C. Newton's equations with a wave ansatz give "
                      "the dispersion relation of the monatomic chain: omega equals two root C over M, times the "
                      "sine of q a over two. At long wavelengths it is linear: sound, with velocity a root C over M. "
                      "Towards the zone edge it flattens."):
            self.add(springs, wave, chain)
            self.play(Create(ax), FadeIn(ql), FadeIn(wl), FadeIn(zb), run_time=1.2)
            self.play(Create(disp_c), FadeIn(qd), Write(eq), run_time=2)
            self.play(Create(sound), FadeIn(eqs), run_time=1.5)
            self.play(q.animate.set_value(0.9), run_time=self.t_left(), rate_func=smooth)

        alias = always_redraw(lambda: FunctionGraph(
            lambda x: y0 + amp * np.cos(PI * (q.get_value() - 2) * x / d - 2.2 * w_of(q.get_value()) * t.get_value()),
            x_range=[xs[0], xs[-1], 0.01], color=RED_C, stroke_width=2.5))
        al = MathTex(r"q-\frac{2\pi}{a}", font_size=32, color=RED_C).move_to([5.9, 3.45, 0])
        al0 = MathTex(r"q", font_size=32, color=ATOM_A).next_to(al, LEFT, buff=0.5)
        vg = MathTex(r"q=\pm\frac{\pi}{a}:\ v_g=\frac{\partial\omega}{\partial q}=0", font_size=34, color=YELLOW)
        vg.next_to(eqs, DOWN, buff=0.35)
        with self.say("A wave with q minus two pi over a moves the atoms in exactly the same way, so every distinct "
                      "motion has its q in the first Brillouin zone. At the zone boundary the group velocity "
                      "vanishes: a standing wave, Bragg reflected by its own lattice."):
            self.play(q.animate.set_value(0.55), run_time=1.2)
            self.play(Create(alias), FadeIn(al), FadeIn(al0), run_time=1.5)
            self.wait(self.t_left(0.35))
            self.play(FadeOut(alias), FadeOut(al), FadeOut(al0), q.animate.set_value(1.0), run_time=1.5)
            self.play(FadeIn(vg), run_time=self.t_left())
        self.clear_all()

        # ---- worked example: ultrasound pulse echo in copper
        x0, x1, yb = -6.3, -0.7, 2.2
        blk = Rectangle(width=x1 - x0, height=1.3, color=GREY_B, fill_color=GREY_E, fill_opacity=0.6).move_to(
            [(x0 + x1) / 2, yb, 0])
        trd = Rectangle(width=0.25, height=1.0, color=YELLOW, fill_opacity=0.8).next_to(blk, LEFT, buff=0)
        bl = Tex(r"Cu, $L=2.0$ cm, [100]", font_size=28).next_to(blk, UP, buff=0.12)
        tt = ValueTracker(0)          # time in units of the echo period

        def pulse():
            ph = tt.get_value() % 1.0
            pos = 2 * ph if ph < 0.5 else 2 - 2 * ph           # 0 -> 1 -> 0
            xc = x0 + 0.35 + pos * (x1 - x0 - 0.7)
            return FunctionGraph(lambda x: yb + 0.45 * np.exp(-((x - xc) / 0.28) ** 2) * np.sin(22 * (x - xc)),
                                 x_range=[max(x0 + 0.02, xc - 0.8), min(x1 - 0.02, xc + 0.8), 0.01],
                                 color=RED_C, stroke_width=3)

        pl = always_redraw(pulse)
        tax = Axes(x_range=[0, 4.3, 1], y_range=[0, 1.1, 1], x_length=5.6, y_length=2.2,
                   axis_config={"include_ticks": False}).move_to([-3.55, -1.4, 0])
        txl = MathTex(r"t", font_size=30).next_to(tax.x_axis.get_end(), DOWN, buff=0.12)
        tyl = Tex("echo", font_size=26).next_to(tax.y_axis.get_end(), RIGHT, buff=0.12)
        echoes = VGroup(*[Line(tax.c2p(n, 0), tax.c2p(n, 0.95 * 0.75 ** (n - 1)), color=RED_C, stroke_width=5)
                          for n in (1, 2, 3, 4)])
        br = BraceBetweenPoints(tax.c2p(1, 0), tax.c2p(2, 0), DOWN, buff=0.05)
        brl = MathTex(r"\Delta t=9.2\ \mu\text{s}", font_size=28).next_to(br, DOWN, buff=0.08)
        calc = col([r"v=\frac{2L}{\Delta t}=\frac{0.040\ \text{m}}{9.2\ \mu\text{s}}=4.35\ \text{km/s}",
                    r"\text{longitudinal acoustic phonons}",
                    r"\nu=50\ \text{MHz}:\ q=\frac{2\pi\nu}{v}=7.2\times10^{4}\ \text{m}^{-1}",
                    r"\frac{\pi}{d}=1.74\times10^{10}\ \text{m}^{-1}\ \Rightarrow\ \frac{q}{q_\text{ZB}}\approx4\times10^{-6}"],
                   fs=30, buff=0.35).move_to([3.6, 0.3, 0])
        if calc.width > 6.6:
            calc.scale_to_fit_width(6.6).move_to([3.7, 0.3, 0])
        calc[1].set_color(GREY_B)
        calc[3].set_color(YELLOW)
        with self.say("Worked example, the ultrasound task. A pulse in a copper crystal two centimetres long returns "
                      "to the transducer every nine point two microseconds. It crosses the sample twice, so v equals "
                      "two L over delta t, four point three five kilometres per second: longitudinal acoustic "
                      "phonons."):
            self.play(FadeIn(blk), FadeIn(trd), FadeIn(bl), Create(tax), FadeIn(txl), FadeIn(tyl), run_time=1.2)
            self.add(pl)
            self.play(tt.animate.set_value(2.0), LaggedStart(*[Create(e) for e in echoes[:2]], lag_ratio=0.5),
                      run_time=self.t_left(0.4), rate_func=linear)
            self.play(tt.animate.set_value(3.0), FadeIn(br), FadeIn(brl), Create(echoes[2]), FadeIn(calc[0]),
                      run_time=self.t_left(0.6), rate_func=linear)
            self.play(tt.animate.set_value(4.0), Create(echoes[3]), FadeIn(calc[1]), run_time=self.t_left(),
                      rate_func=linear)
        with self.say("At fifty megahertz, q equals two pi nu over v, seven times ten to the four per metre: a few "
                      "millionths of the zone boundary. Ultrasound probes only the very centre of the zone, where the "
                      "crystal is a continuum."):
            self.play(tt.animate.set_value(5.0), FadeIn(calc[2]), run_time=self.t_left(0.45), rate_func=linear)
            self.play(tt.animate.set_value(6.0), FadeIn(calc[3]), run_time=self.t_left(), rate_func=linear)
        self.clear_all()

        # ---- diatomic chain, M2 = 2 M1
        qq = ValueTracker(0.12)      # q in units of pi/a
        br_ = ValueTracker(0)        # 0 acoustic, 1 optical
        t = ValueTracker(0)
        t.add_updater(lambda m, dt: m.increment_value(dt))
        self.add(t)
        cell = 1.5
        ncell = 9
        xa0 = -cell * (ncell - 1) / 2
        y0 = 2.45

        def positions():
            qv = qq.get_value() * PI
            w, vec = diatomic(qv)
            b = int(round(br_.get_value()))
            U, V = vec[b]
            big = U if abs(U) >= abs(V) else V
            ph0 = np.conj(big) / abs(big)
            nrm = max(abs(U), abs(V))
            U, V = U * ph0 / nrm, V * ph0 / nrm
            ph = 1.6 * w[b] * t.get_value()
            A = [(xa0 + s * cell, y0 + 0.45 * np.real(U * np.exp(1j * (qv * s - ph)))) for s in range(ncell)]
            B = [(xa0 + (s + 0.5) * cell, y0 + 0.45 * np.real(V * np.exp(1j * (qv * s - ph)))) for s in range(ncell - 1)]
            return A, B

        def chain2():
            A, B = positions()
            g = VGroup()
            seq = [p for pair in zip(A, B + [None]) for p in pair if p is not None]
            for (xa, ya), (xb, yb_) in zip(seq[:-1], seq[1:]):
                g.add(Line([xa, ya, 0], [xb, yb_, 0], color=GREY_C, stroke_width=2))
            for x, y in A:
                g.add(Dot([x, y, 0], radius=0.12, color=ATOM_A))
            for x, y in B:
                g.add(Dot([x, y, 0], radius=0.2, color=ATOM_B))
            return g

        ch = always_redraw(chain2)
        ax = Axes(x_range=[-1, 1, 0.5], y_range=[0, 1.95, 1], x_length=6.0, y_length=3.6,
                  axis_config={"include_ticks": False}).move_to([-3.3, -1.4, 0])
        ql = MathTex("q", font_size=30).next_to(ax.x_axis.get_end(), RIGHT, buff=0.1)
        wl = MathTex(r"\omega", font_size=30).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        zb = VGroup(*[MathTex(s, font_size=26).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                      for s, v in [(r"-\frac{\pi}{a}", -1), (r"\frac{\pi}{a}", 1)]])
        ks = np.linspace(-1, 1, 201)
        W = np.array([diatomic(k * PI)[0] for k in ks])
        acu = VMobject(color=BLUE_C, stroke_width=4).set_points_smoothly([ax.c2p(k, w) for k, w in zip(ks, W[:, 0])])
        opt = VMobject(color=RED_C, stroke_width=4).set_points_smoothly([ax.c2p(k, w) for k, w in zip(ks, W[:, 1])])
        gap = Rectangle(width=ax.c2p(1, 0)[0] - ax.c2p(-1, 0)[0], height=ax.c2p(0, np.sqrt(2))[1] - ax.c2p(0, 1)[1],
                        stroke_width=0, fill_color=GREY_B, fill_opacity=0.25).move_to(ax.c2p(0, (1 + np.sqrt(2)) / 2))
        lac = Tex("acoustic", font_size=28, color=BLUE_C).next_to(ax.c2p(-0.55, 0.62), LEFT, buff=0.1)
        lop = Tex("optical", font_size=28, color=RED_C).next_to(ax.c2p(-0.55, 1.62), UP, buff=0.1)
        gapl = Tex("gap", font_size=28, color=GREY_B).move_to(ax.c2p(-0.75, (1 + np.sqrt(2)) / 2))
        qd = always_redraw(lambda: Dot(ax.c2p(qq.get_value(), diatomic(qq.get_value() * PI)[0][int(round(br_.get_value()))]),
                                       radius=0.09, color=WHITE))
        bul = VGroup(
            Tex(r"acoustic: neighbours in phase", font_size=30, color=BLUE_C),
            Tex(r"optical: in antiphase $\to$ dipole, infrared", font_size=30, color=RED_C),
            Tex(r"$p$ atoms per cell: 3 acoustic,\\ $3p-3$ optical branches", font_size=30, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.7, -0.9, 0])
        with self.say("With two atoms per cell, the dispersion splits into two branches. In the acoustic branch "
                      "neighbours move together. In the optical branch they move against each other, and in an "
                      "ionic crystal that oscillating dipole couples to infrared light. A gap opens at the zone "
                      "boundary. With p atoms per primitive cell there are three acoustic and three p minus three "
                      "optical branches."):
            self.add(ch)
            self.play(Create(ax), FadeIn(ql), FadeIn(wl), FadeIn(zb), Create(acu), FadeIn(lac), Create(opt),
                      FadeIn(lop), FadeIn(qd), FadeIn(bul[0]), run_time=2)
            self.wait(self.t_left(0.2))
            self.play(br_.animate.set_value(1), qq.animate.set_value(0.05), FadeIn(bul[1]), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(qq.animate.set_value(0.999), FadeIn(gap), FadeIn(gapl), run_time=2)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(bul[2]), run_time=self.t_left())
        self.clear_all()

        # ---- phonons, mode counting, Debye density of states
        Oz = np.array([-4.0, -0.55, 0])
        n = 6
        sp = 0.38
        dots = VGroup(*[Dot(Oz + sp * np.array([i, j, 0]), radius=0.05, color=TEAL_C)
                        for i in range(-n, n + 1) for j in range(-n, n + 1)])
        half = sp * (n + 0.5)
        bz = Square(side_length=2 * half, color=YELLOW, stroke_width=3).move_to(Oz)
        bzl = Tex(r"Brillouin zone: $N$ allowed $\mathbf q$", font_size=30, color=YELLOW).next_to(bz, UP, buff=0.3)
        circ = Circle(radius=2 * half / np.sqrt(PI), color=RED_C, stroke_width=4).move_to(Oz)
        circl = Tex(r"Debye: sphere, same volume", font_size=30, color=RED_C).next_to(bz, DOWN, buff=0.45)
        ax = Axes(x_range=[0, 1.35, 0.5], y_range=[0, 1.25, 0.5], x_length=5.4, y_length=3.0,
                  axis_config={"include_ticks": False}).move_to([3.3, -1.3, 0])
        wl = MathTex(r"\omega", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        Dl = MathTex(r"D(\omega)", font_size=30).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        Dd = ax.plot(lambda w: w ** 2, x_range=[0, 1, 0.01], color=RED_C, stroke_width=4)
        cut = Line(ax.c2p(1, 1), ax.c2p(1, 0), color=RED_C, stroke_width=4)
        wD = MathTex(r"\omega_D", font_size=30).next_to(ax.c2p(1, 0), DOWN, buff=0.12)
        phq = MathTex(r"E=\Big(n+\tfrac12\Big)\hbar\omega_{\mathbf q},\quad \langle n\rangle=\frac{1}{e^{\hbar\omega/k_BT}-1}",
                      font_size=36).to_edge(UP, buff=0.3)
        deq = MathTex(r"D(\omega)=\frac{9N}{\omega_D^3}\,\omega^2,\quad \Theta=\frac{\hbar\omega_D}{k_B}",
                      font_size=36).move_to([3.3, 1.15, 0])
        with self.say("Each mode is a quantum oscillator whose quanta are phonons, occupied according to "
                      "Bose-Einstein. Periodic boundary conditions allow exactly N wave vectors per branch. Debye "
                      "takes omega equals v q for all of them, inside a sphere of the zone's volume, so the density "
                      "of states grows like omega squared up to the Debye frequency."):
            self.play(Write(phq), run_time=2)
            self.play(FadeIn(dots), Create(bz), FadeIn(bzl), run_time=self.t_left(0.25))
            self.play(Create(circ), FadeIn(circl), run_time=self.t_left(0.35))
            self.play(Create(ax), FadeIn(wl), FadeIn(Dl), Create(Dd), Create(cut), FadeIn(wD), FadeIn(deq),
                      run_time=self.t_left())
        self.clear_all()

        # ---- C_V(T): Debye vs Einstein
        cv = MathTex(r"C_V=9Nk_B\Big(\frac{T}{\Theta}\Big)^3\int_0^{\Theta/T}\frac{x^4e^x}{(e^x-1)^2}\,\mathrm dx",
                     font_size=38).to_edge(UP, buff=0.3)
        ax = Axes(x_range=[0, 1.5, 0.5], y_range=[0, 1.12, 0.5], x_length=5.6, y_length=3.2,
                  axis_config={"include_ticks": True, "font_size": 22},
                  x_axis_config={"numbers_to_include": [0.5, 1, 1.5]},
                  y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([-3.6, -0.4, 0])
        xl = MathTex(r"T/\Theta", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.3)
        yl = MathTex(r"C_V/3Nk_B", font_size=28).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)
        dl = DashedLine(ax.c2p(0, 1), ax.c2p(1.5, 1), color=GREY_B)
        dll = Tex("Dulong--Petit", font_size=26, color=GREY_B).next_to(ax.c2p(1.5, 1), DOWN, buff=0.12).shift(LEFT * 0.7)
        cD = ax.plot(debye_c, x_range=[0.005, 1.5, 0.01], color=RED_C, stroke_width=4)
        cE = ax.plot(einstein_c, x_range=[0.02, 1.5, 0.01], color=GREEN_C, stroke_width=4)
        lD = Tex("Debye", font_size=28, color=RED_C).next_to(ax.c2p(0.32, debye_c(0.32)), LEFT, buff=0.15)
        lE = Tex("Einstein", font_size=28, color=GREEN_C).next_to(ax.c2p(0.42, einstein_c(0.42)), RIGHT, buff=0.15)
        lx0 = Axes(x_range=[0, 2.0, 1], y_range=[0, 4.25, 1], x_length=5.2, y_length=3.2,
                   axis_config={"include_ticks": False}).move_to([3.4, -0.4, 0])

        def lc2p(u, v):
            return lx0.c2p(u + 1.7, v + 4)

        def lplot(f, a, b, st, **kw):
            uu = np.arange(a, b + st / 2, st)
            return VMobject(**kw).set_points_smoothly([lc2p(u, f(u)) for u in uu])

        lxl = MathTex(r"\log\,T/\Theta", font_size=28).next_to(lx0.x_axis.get_end(), DOWN, buff=0.15)
        lyl = MathTex(r"\log\,C_V", font_size=28).next_to(lx0.y_axis.get_end(), RIGHT, buff=0.15)
        lD_c = lplot(lambda u: np.log10(debye_c(10 ** u)), -1.7, 0.3, 0.02, color=RED_C, stroke_width=4)
        umin = optimize.brentq(lambda u: np.log10(einstein_c(10 ** u)) + 4, -1.5, -0.3)
        lE_c = lplot(lambda u: np.log10(einstein_c(10 ** u)), umin, 0.3, 0.01, color=GREEN_C, stroke_width=4)
        t3 = Tex(r"$\propto T^3$", font_size=30, color=RED_C).next_to(lc2p(-1.25, np.log10(debye_c(10 ** -1.25))),
                                                                      UL, buff=0.05)
        ex = Tex(r"$\propto e^{-\Theta_E/T}$", font_size=30, color=GREEN_C).next_to(lc2p(-0.62, -3.2), RIGHT, buff=0.1)
        lim = MathTex(r"T\ll\Theta:\ C_V=\frac{12\pi^4}{5}Nk_B\Big(\frac{T}{\Theta}\Big)^3"
                      r"=1944\ \tfrac{\mathrm J}{\mathrm{mol\,K}}\Big(\frac{T}{\Theta}\Big)^3",
                      font_size=34, color=YELLOW).to_edge(DOWN, buff=0.25)
        with self.say("The heat capacity follows. At high temperature every mode holds k B T, and C approaches three N "
                      "k B: Dulong-Petit. At low temperature only long-wavelength phonons are excited, and C grows "
                      "like T cubed, nineteen hundred forty-four joules per mole kelvin times T over Theta cubed. "
                      "Einstein's single frequency falls off exponentially instead."):
            self.play(Write(cv), run_time=1.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(dl), FadeIn(dll), run_time=1)
            self.play(Create(cD), FadeIn(lD), run_time=self.t_left(0.2))
            self.play(Create(lx0), FadeIn(lxl), FadeIn(lyl), Create(lD_c), FadeIn(t3), run_time=self.t_left(0.3))
            self.play(Write(lim), run_time=self.t_left(0.45))
            self.play(Create(cE), FadeIn(lE), Create(lE_c), FadeIn(ex), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"chain: $\omega=2\sqrt{C/M}\,|\sin(qa/2)|$; $q$ in the 1st zone, $v_g=0$ at its edge",
             "The chain: omega equals two root C over M times sine q a over two, with q in the first zone and zero "
             "group velocity at its edge."),
            (r"$p$ atoms per cell: 3 acoustic $+$ $3p-3$ optical branches",
             "With p atoms per cell: three acoustic and three p minus three optical branches."),
            (r"Debye: $D\propto\omega^2$; $C_V\to3Nk_B$ at high $T$, $\propto T^3$ at low $T$",
             "Debye: C goes to three N k B at high temperature and like T cubed at low temperature."),
        ])


# =========================================================================== c07
class E6Ch07Anharmonic(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c07"
    TITLE = "Anharmonic lattice properties"

    def construct(self):
        self.intro("Anharmonische Gittereigenschaften",
                   "Why solids expand on heating and conduct heat only finitely well: both need the anharmonic part "
                   "of the lattice potential.")

        # ---- harmonic vs anharmonic well: the mean position
        r0 = 2 ** (1 / 6)
        kk = 72 / r0 ** 2
        harm = lambda r: -1 + 0.5 * kk * (r - r0) ** 2
        E = ValueTracker(-0.97)
        panels = []
        for k, (f, name, cx) in enumerate([(harm, "harmonic", -3.6), (lj, "real: anharmonic", 3.6)]):
            ax = Axes(x_range=[0.95, 1.75, 0.2], y_range=[-1.1, 0.25, 0.5], x_length=5.6, y_length=4.6,
                      axis_config={"include_ticks": False}).move_to([cx, -0.4, 0])
            lo = 0.95 if f(0.95) < 0.25 else optimize.brentq(lambda r: f(r) - 0.25, 0.95, r0)
            hi = 1.75 if f(1.75) < 0.25 else optimize.brentq(lambda r: f(r) - 0.25, r0, 1.75)
            cur = ax.plot(f, x_range=[lo, hi, 0.003], color=YELLOW if k else GREY_A, stroke_width=4)
            ttl = Tex(name, font_size=32).next_to(ax, UP, buff=0.15)
            xl = MathTex("r", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
            panels.append((ax, f, cur, ttl, xl))

        def turning(f):
            e = E.get_value()
            a = optimize.brentq(lambda r: f(r) - e, 0.9, r0)
            b = optimize.brentq(lambda r: f(r) - e, r0, 3.0)
            return a, b

        def level(ax, f, c):
            def mk():
                a, b = turning(f)
                e = E.get_value()
                return VGroup(Line(ax.c2p(a, e), ax.c2p(b, e), color=c, stroke_width=3),
                              Dot(ax.c2p((a + b) / 2, e), radius=0.08, color=WHITE))
            return always_redraw(mk)

        lv = [level(p[0], p[1], TEAL_C) for p in panels]
        r0lines = VGroup(*[DashedLine(p[0].c2p(r0, -1.1), p[0].c2p(r0, 0.25), color=GREY_C, stroke_width=1.5)
                           for p in panels])
        traces = VGroup()
        for p in panels:
            ax_, f_ = p[0], p[1]
            es = np.linspace(-0.97, -0.3, 40)
            pts = []
            for e in es:
                a = optimize.brentq(lambda r: f_(r) - e, 0.9, r0)
                b = optimize.brentq(lambda r: f_(r) - e, r0, 3.0)
                pts.append(ax_.c2p((a + b) / 2, e))
            traces.add(VMobject(color=WHITE, stroke_width=2.5).set_points_smoothly(pts))
        mlab = Tex(r"mean distance $\langle r\rangle$ grows", font_size=28).next_to(panels[1][0].c2p(1.5, -0.3), RIGHT,
                                                                                    buff=0.05)
        mlab.move_to([5.1, -2.95, 0])
        heat = Tex(r"heating $\to$ larger amplitude", font_size=30, color=GREY_B).to_edge(UP, buff=0.25)
        with self.say("A strictly harmonic crystal would never expand, its phonons would never collide, and it would "
                      "conduct heat infinitely well. Look at a pair potential. In a parabola, the middle of the "
                      "oscillation stays put as the energy rises. In the real, asymmetric well, softer on the "
                      "outside, it moves outward: the solid expands."):
            self.play(*[Create(p[0]) for p in panels], *[FadeIn(p[3]) for p in panels], *[FadeIn(p[4]) for p in panels],
                      run_time=1.2)
            self.play(*[Create(p[2]) for p in panels], Create(r0lines), run_time=1.5)
            self.add(*lv)
            self.play(FadeIn(heat), run_time=self.t_left(0.2))
            self.play(E.animate.set_value(-0.3), Create(traces[0]), Create(traces[1]), run_time=self.t_left(0.8),
                      rate_func=linear)
            self.play(FadeIn(mlab), run_time=self.t_left())
        self.clear_all()

        # ---- Grueneisen relation; alpha follows C_V; copper
        gr = col([r"\gamma=-\frac{\partial\ln\omega}{\partial\ln V}\approx1\text{--}3",
                  r"\alpha_V=3\alpha_L=\frac{\gamma\,C_V}{B\,V}"], fs=40, buff=0.45).move_to([-3.4, 2.1, 0])
        gr[1].set_color(YELLOW)
        grb = SurroundingRectangle(gr[1], color=YELLOW, buff=0.15, corner_radius=0.08)
        ax = Axes(x_range=[0, 1.5, 0.5], y_range=[0, 1.12, 0.5], x_length=5.4, y_length=2.8,
                  axis_config={"include_ticks": True, "font_size": 22},
                  x_axis_config={"numbers_to_include": [0.5, 1, 1.5]}).move_to([-3.3, -1.75, 0])
        xl = MathTex(r"T/\Theta", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.3)
        yl = MathTex(r"\alpha_V\ \propto\ C_V", font_size=28).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)
        cD = ax.plot(debye_c, x_range=[0.005, 1.5, 0.01], color=RED_C, stroke_width=4)
        t3 = Tex(r"$\propto T^3$", font_size=28, color=RED_C).next_to(ax.c2p(0.18, debye_c(0.18)), RIGHT, buff=0.2)
        cst = Tex(r"const", font_size=28, color=RED_C).next_to(ax.c2p(1.25, debye_c(1.25)), DOWN, buff=0.15)
        cu = col([r"\text{Cu: }\gamma=2.0,\ B=138\ \text{GPa},\ \Theta=347\ \text{K}",
                  r"300\ \text{K}:\ C_V/V=0.94\cdot3nk_B=3.3\times10^{6}\ \tfrac{\text{J}}{\text{m}^3\text{K}}",
                  r"\alpha_L=\frac{\gamma C_V}{3BV}=1.6\times10^{-5}\ \text{K}^{-1}",
                  r"\text{measured: }1.65\times10^{-5}\ \text{K}^{-1}"], fs=30, buff=0.35).move_to([3.6, 0.2, 0])
        if cu.width > 6.6:
            cu.scale_to_fit_width(6.6).move_to([3.65, 0.2, 0])
        cu[2].set_color(YELLOW)
        cu[3].set_color(GREY_B)
        with self.say("Grüneisen puts this into one assumption: the phonon frequencies depend on volume, measured by "
                      "the Grüneisen parameter gamma, minus d ln omega by d ln V, of order one to three. The result "
                      "is the Grüneisen relation: alpha V equals gamma C V over B V. So the expansion coefficient "
                      "follows the heat capacity: T cubed at low temperature, constant above Theta."):
            self.play(Write(gr[0]), run_time=self.t_left(0.3))
            self.play(Write(gr[1]), Create(grb), run_time=2)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=1)
            self.play(Create(cD), run_time=self.t_left(0.5))
            self.play(FadeIn(t3), FadeIn(cst), run_time=self.t_left())
        with self.say("For copper, with gamma equals two, it gives one point six times ten to the minus five per "
                      "kelvin at room temperature, as measured."):
            self.play(FadeIn(cu[0]), FadeIn(cu[1]), run_time=self.t_left(0.4))
            self.play(FadeIn(cu[2]), run_time=self.t_left(0.6))
            self.play(FadeIn(cu[3]), run_time=self.t_left())
        self.clear_all()

        # ---- three-phonon processes: normal and umklapp
        qa1 = 2 * np.arccos(0.6) / PI           # q1 = q2 in units of pi/a, so that 2 w_T(q1) = w_L(2 q1)
        wL = lambda q: 2 * abs(np.sin(PI * q / 2))
        wT = lambda q: 1.2 * abs(np.sin(PI * q / 2))
        ax = Axes(x_range=[-1.6, 1.6, 1], y_range=[0, 2.25, 1], x_length=9.0, y_length=4.0,
                  axis_config={"include_ticks": False}).move_to([-1.2, -1.0, 0])
        zone = Rectangle(width=ax.c2p(1, 0)[0] - ax.c2p(-1, 0)[0], height=ax.c2p(0, 2.25)[1] - ax.c2p(0, 0)[1],
                         stroke_width=0, fill_color=GREY_D, fill_opacity=0.45).move_to(ax.c2p(0, 1.125))
        zl = VGroup(*[MathTex(s, font_size=26).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                      for s, v in [(r"-\frac{\pi}{a}", -1), (r"\frac{\pi}{a}", 1)]])
        ql = MathTex("q", font_size=30).next_to(ax.x_axis.get_end(), RIGHT, buff=0.1)
        wl = MathTex(r"\omega", font_size=30).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        cL = ax.plot(wL, x_range=[-1.6, 1.6, 0.005], color=BLUE_C, stroke_width=3.5)
        cT = ax.plot(wT, x_range=[-1.6, 1.6, 0.005], color=GREEN_C, stroke_width=3.5)
        lL = Tex("LA", font_size=28, color=BLUE_C).next_to(ax.c2p(-0.5, wL(-0.5)), UL, buff=0.05)
        lT = Tex("TA", font_size=28, color=GREEN_C).next_to(ax.c2p(-0.5, wT(-0.5)), DR, buff=0.05)
        law = MathTex(r"\omega_1+\omega_2=\omega_3,\qquad \mathbf q_1+\mathbf q_2=\mathbf q_3+\mathbf G",
                      font_size=38).to_edge(UP, buff=0.3)
        yq = 2.45
        Xq = lambda q: ax.c2p(q, 0)[0]
        nq1 = Arrow([Xq(0), yq, 0], [Xq(0.3), yq, 0], buff=0, color=GREEN_C, stroke_width=4,
                    max_tip_length_to_length_ratio=0.3)
        nq2 = Arrow([Xq(0.3), yq, 0], [Xq(0.55), yq, 0], buff=0, color=GREEN_C, stroke_width=4,
                    max_tip_length_to_length_ratio=0.3)
        nq3 = Arrow([Xq(0), yq - 0.3, 0], [Xq(0.55), yq - 0.3, 0], buff=0, color=BLUE_C, stroke_width=4,
                    max_tip_length_to_length_ratio=0.2)
        nlab = Tex(r"normal: $\mathbf G=0$,\\ total $\hbar\mathbf q$ conserved", font_size=28).move_to([5.2, 1.6, 0])
        nab = VGroup(nq1, nq2, nq3)
        uq1 = Arrow([Xq(0), yq, 0], [Xq(qa1), yq, 0], buff=0, color=GREEN_C, stroke_width=4,
                    max_tip_length_to_length_ratio=0.2)
        uq2 = Arrow([Xq(qa1), yq, 0], [Xq(2 * qa1), yq, 0], buff=0, color=GREEN_C, stroke_width=4,
                    max_tip_length_to_length_ratio=0.2)
        uq3 = Arrow([Xq(0), yq - 0.3, 0], [Xq(2 * qa1), yq - 0.3, 0], buff=0, color=BLUE_C, stroke_width=4,
                    max_tip_length_to_length_ratio=0.12)
        uG = Arrow([Xq(2 * qa1), yq - 0.6, 0], [Xq(2 * qa1 - 2), yq - 0.6, 0], buff=0, color=RED_C, stroke_width=4,
                   max_tip_length_to_length_ratio=0.07)
        uGl = MathTex(r"\mathbf G=-\frac{2\pi}{a}", font_size=28, color=RED_C).next_to(uG, DOWN, buff=0.08)
        p1 = Dot(ax.c2p(qa1, wT(qa1)), radius=0.1, color=GREEN_C)
        p3 = Dot(ax.c2p(2 * qa1, wL(2 * qa1)), radius=0.1, color=BLUE_C)
        p3r = Dot(ax.c2p(2 * qa1 - 2, wL(2 * qa1 - 2)), radius=0.12, color=YELLOW)
        v1 = Arrow(ax.c2p(qa1, wT(qa1)) + UP * 0.3, ax.c2p(qa1, wT(qa1)) + UP * 0.3 + RIGHT * 0.8, buff=0,
                   color=GREEN_C, stroke_width=4, max_tip_length_to_length_ratio=0.3)
        v3 = Arrow(ax.c2p(2 * qa1 - 2, wL(2 * qa1 - 2)) + UP * 0.35,
                   ax.c2p(2 * qa1 - 2, wL(2 * qa1 - 2)) + UP * 0.35 + LEFT * 0.8, buff=0,
                   color=YELLOW, stroke_width=4, max_tip_length_to_length_ratio=0.3)
        vl1 = MathTex(r"v_g", font_size=26, color=GREEN_C).next_to(v1, UP, buff=0.05)
        vl3 = MathTex(r"v_g", font_size=26, color=YELLOW).next_to(v3, UP, buff=0.05)
        ulab = Tex(r"umklapp: $\mathbf G\ne0$,\\ energy flows backwards", font_size=28, color=YELLOW).move_to(
            [5.3, -0.4, 0])
        with self.say("Anharmonicity also lets phonons collide. In a three-phonon process, energy and crystal "
                      "momentum are conserved: q one plus q two equals q three plus G. If the sum stays in the "
                      "first zone, G is zero: a normal process. It conserves the total crystal momentum, so it cannot "
                      "stop a heat current."):
            self.play(Write(law), run_time=2)
            self.play(Create(ax), FadeIn(zone), FadeIn(zl), FadeIn(ql), FadeIn(wl), Create(cL), Create(cT),
                      FadeIn(lL), FadeIn(lT), run_time=self.t_left(0.3))
            self.play(GrowArrow(nq1), GrowArrow(nq2), run_time=self.t_left(0.35))
            self.play(GrowArrow(nq3), FadeIn(nlab), run_time=self.t_left())
        with self.say("If the sum ends outside the zone, a reciprocal lattice vector brings it back: an umklapp "
                      "process. Here two transverse phonons running to the right make a longitudinal one whose group "
                      "velocity points to the left. Only umklapp processes create thermal resistance."):
            self.play(FadeOut(nab), FadeOut(nlab), GrowArrow(uq1), GrowArrow(uq2), FadeIn(p1), GrowArrow(v1),
                      FadeIn(vl1), run_time=self.t_left(0.25))
            self.play(GrowArrow(uq3), FadeIn(p3), run_time=self.t_left(0.25))
            self.play(GrowArrow(uG), FadeIn(uGl), TransformFromCopy(p3, p3r), run_time=self.t_left(0.4))
            self.play(GrowArrow(v3), FadeIn(vl3), FadeIn(ulab), run_time=self.t_left())
        self.clear_all()

        # ---- thermal conductivity of a dielectric crystal (model curve) + NaF example
        def lam(u):
            tr = 10 ** u
            lU = np.expm1(0.5 / tr)
            l = 1 / (1 / 3000.0 + 1 / lU)
            return np.log10(debye_c(tr) * l)

        us = np.linspace(-2.2, 0.5, 120)
        vals = np.array([lam(u) for u in us])
        v0 = vals.min() - 0.2
        ax0 = Axes(x_range=[0, 2.7, 1], y_range=[0, vals.max() + 0.4 - v0, 1], x_length=6.2, y_length=4.4,
                   axis_config={"include_ticks": False}).move_to([-3.4, -0.95, 0])
        c2p = lambda u, v: ax0.c2p(u + 2.2, v - v0)
        xl = MathTex(r"\log T", font_size=28).next_to(ax0.x_axis.get_end(), DOWN, buff=0.15)
        yl = MathTex(r"\log\Lambda", font_size=28).next_to(ax0.y_axis.get_end(), RIGHT, buff=0.15)
        curve = VMobject(color=YELLOW, stroke_width=4).set_points_smoothly([c2p(u, v) for u, v in zip(us, vals)])
        imax = int(np.argmax(vals))
        r1 = Tex(r"$T^3$: surfaces", font_size=28).next_to(c2p(-1.75, lam(-1.75)), RIGHT, buff=0.25)
        r2 = Tex(r"$e^{\Theta/2T}$: umklapp\\ freezes out", font_size=28).next_to(c2p(us[imax] + 0.2, vals[imax]), UR,
                                                                                buff=0.1)
        r3 = Tex(r"$1/T$", font_size=28).next_to(c2p(0.3, lam(0.3)), UP, buff=0.2)
        sk = Tex("(model curve)", font_size=24, color=GREY_B).next_to(ax0, DOWN, buff=0.12)
        side = col([r"\mathbf j=-\Lambda\,\nabla T", r"\Lambda=\tfrac13\,C\,v\,l,\qquad \frac1l=\sum_i\frac1{l_i}"],
                   fs=36, buff=0.4).move_to([3.7, 2.3, 0])
        side[1].set_color(YELLOW)
        naf = col([r"\text{NaF, }16.5\ \text{K}:\ \Lambda=2.4\times10^4\ \tfrac{\text{W}}{\text{m\,K}}",
                   r"C=1.3\times10^4\ \tfrac{\text{J}}{\text{m}^3\text{K}},\ \ v=3.45\ \tfrac{\text{km}}{\text{s}}",
                   r"l=\frac{3\Lambda}{Cv}=1.6\ \text{mm}\ \approx\ \text{sample size}"], fs=30, buff=0.32)
        naf.move_to([3.75, -1.0, 0])
        if naf.width > 6.4:
            naf.scale_to_fit_width(6.4).move_to([3.75, -1.0, 0])
        naf[2].set_color(YELLOW)
        with self.say("Treat the phonons as a gas: lambda equals one third C v l, with the heat capacity per volume "
                      "and the mean free path l. Above Theta almost every collision is umklapp, and lambda falls like "
                      "one over T. Below, umklapp needs phonons of about half k B Theta, which freeze out like e to "
                      "the minus Theta over two T, so lambda rises exponentially. At the lowest temperatures the "
                      "sample surface limits l, and lambda drops like T cubed."):
            self.play(FadeIn(side), Create(ax0), FadeIn(xl), FadeIn(yl), run_time=2)
            self.play(Create(curve), FadeIn(sk), run_time=self.t_left(0.25))
            self.play(FadeIn(r3), run_time=self.t_left(0.2))
            self.play(FadeIn(r2), run_time=self.t_left(0.55))
            self.play(FadeIn(r1), run_time=self.t_left())
        with self.say("Example, pure sodium fluoride at sixteen and a half kelvin: lambda is twenty-four thousand "
                      "watts per metre kelvin, C is one point three times ten to the four joules per cubic metre "
                      "kelvin, v is three point four five kilometres per second. So l equals three lambda over C v, "
                      "one point six millimetres: the size of the crystal."):
            self.play(FadeIn(naf[0]), run_time=self.t_left(0.3))
            self.play(FadeIn(naf[1]), run_time=self.t_left(0.5))
            self.play(FadeIn(naf[2]), Indicate(r1), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"harmonic crystal: no expansion, no phonon collisions, $\Lambda=\infty$",
             "A harmonic crystal would not expand, its phonons would not collide, and it would conduct heat "
             "infinitely well."),
            (r"Gr\"uneisen: $\alpha_V=\gamma C_V/(BV)$ follows $C_V$",
             "Grüneisen: the expansion coefficient follows the heat capacity."),
            (r"only umklapp ($\mathbf G\ne0$) degrades the heat current; $\Lambda=\tfrac13Cvl$",
             "Only umklapp processes degrade the heat current, and lambda equals one third C v l."),
            (r"$\Lambda(T)$: $T^3$ (surfaces), maximum, $e^{\Theta/2T}$, $1/T$",
             "Lambda of T: T cubed, a maximum, an exponential rise, then one over T."),
        ])
