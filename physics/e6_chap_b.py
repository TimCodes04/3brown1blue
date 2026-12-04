"""E6 Festkoerperphysik (Hunklinger), 3-minute chapter videos for chapters 8-13
(electrons in solids, transport, semiconductors, superconductivity, magnetism, dielectric and optical
properties).  Visuals partly copied from e6_overview_b.py."""
from scipy import optimize

from chapter_common import *

ELEC = BLUE_C
HOLE = RED_C

# nearly-free-electron model (copied from e6_overview_b.py; k in pi/a, energies in hbar^2 (pi/a)^2 / 2m)
VG, V2G = -0.45, -0.30
MPW = 6


def bands(k, lam=1.0, n=4):
    ms = np.arange(-MPW, MPW + 1)
    H = np.diag((k + 2.0 * ms) ** 2)
    for i in range(len(ms) - 1):
        H[i, i + 1] = H[i + 1, i] = lam * VG
    for i in range(len(ms) - 2):
        H[i, i + 2] = H[i + 2, i] = lam * V2G
    return np.linalg.eigvalsh(H)[:n]


def k_labels(ax, ks, y=0, fs=26):
    lab = {0: "0", 1: r"\tfrac{\pi}{a}", -1: r"-\tfrac{\pi}{a}", 2: r"\tfrac{2\pi}{a}", -2: r"-\tfrac{2\pi}{a}",
           3: r"\tfrac{3\pi}{a}", -3: r"-\tfrac{3\pi}{a}"}
    return VGroup(*[MathTex(lab[k], font_size=fs).next_to(ax.c2p(k, y), DOWN, buff=0.12) for k in ks])


def plain_axes(xr, yr, xl, yl):
    return Axes(x_range=xr, y_range=yr, x_length=xl, y_length=yl, axis_config={"include_ticks": False})


def steps(*lines, fs=30, buff=0.28):
    """Column of worked-example lines (Tex with $...$), left aligned."""
    return VGroup(*[Tex(s, font_size=fs) for s in lines]).arrange(DOWN, aligned_edge=LEFT, buff=buff)


# =========================================================================== c08
class E6Ch08ElectronsInSolids(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c08"
    TITLE = "Electrons in solids"

    def construct(self):
        self.intro("Elektronen im Festkörper",
                   "Whether a crystal is a metal or an insulator is decided by how its electrons fill their "
                   "states. This chapter builds those states, from free electrons to bands.")

        # ---- Fermi sphere and the magnesium example
        Ok = np.array([-3.8, -0.4, 0])
        sp = 0.31
        N = 9
        kf = ValueTracker(0.0)
        idx = [(i, j) for i in range(-N, N + 1) for j in range(-N, N + 1)]

        def grid():
            r = kf.get_value()
            g = VGroup()
            for i, j in idx:
                inside = np.hypot(i, j) * sp < r
                g.add(Dot(Ok + sp * np.array([i, j, 0]), radius=0.07 if inside else 0.04,
                          color=YELLOW if inside else GREY_B))
            return g

        G = always_redraw(grid)
        circ = always_redraw(lambda: Circle(radius=max(kf.get_value(), 0.01), color=YELLOW, stroke_width=3).move_to(Ok))
        kx = Arrow(Ok + LEFT * 3.0, Ok + RIGHT * 3.1, buff=0, stroke_width=2, color=GREY_C, max_tip_length_to_length_ratio=0.03)
        ky = Arrow(Ok + DOWN * 3.0, Ok + UP * 3.1, buff=0, stroke_width=2, color=GREY_C, max_tip_length_to_length_ratio=0.03)
        kxl = MathTex("k_x", font_size=28).next_to(kx.get_end(), DOWN, buff=0.1)
        kyl = MathTex("k_y", font_size=28).next_to(ky.get_end(), LEFT, buff=0.1)
        spb = BraceBetweenPoints(Ok + sp * np.array([5, 9.3, 0]), Ok + sp * np.array([6, 9.3, 0]), UP)
        spl = MathTex(r"\tfrac{2\pi}{L}", font_size=28).next_to(spb, UP, buff=0.05)
        kfl = always_redraw(lambda: MathTex("k_F", font_size=32, color=YELLOW).move_to(
            Ok + (kf.get_value() + 0.45) * np.array([0.71, 0.71, 0])))
        spin = Tex(r"2 electrons per $\mathbf k$ (spin)", font_size=30, color=GREY_B)
        eqs = VGroup(
            spin,
            MathTex(r"k_F=(3\pi^2n)^{1/3},\qquad E_F=\frac{\hbar^2k_F^2}{2m}", font_size=36),
            MathTex(r"v_F=\frac{\hbar k_F}{m},\qquad T_F=\frac{E_F}{k_B}", font_size=36),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.7, 2.35, 0])
        mg = steps(r"Mg: $\varrho=1.74$ g/cm$^3$, $M=24.31$ g/mol, $Z=2$",
                   r"$n=Z\varrho N_A/M=8.62\times10^{28}\ \mathrm{m^{-3}}$",
                   r"$k_F=1.37\ \text{\AA}^{-1},\quad E_F=7.1$ eV",
                   r"$v_F=1.58\times10^{6}$ m/s,\quad $T_F=8.3\times10^{4}$ K", fs=30)
        mg[0].set_color(GREY_B)
        mg.move_to([3.6, -1.55, 0])
        mgbox = SurroundingRectangle(mg, color=GREY_C, buff=0.2, corner_radius=0.1)
        with self.say("Start with the free electron gas (freies Elektronengas): independent electrons in a box with "
                      "periodic boundary conditions. The allowed wave vectors form a grid with spacing two pi over L, "
                      "two electrons per point. At zero temperature they fill a sphere, the Fermi sphere."):
            self.add(G)
            self.play(Create(kx), Create(ky), FadeIn(kxl), FadeIn(kyl), GrowFromCenter(spb), FadeIn(spl), run_time=1.5)
            self.play(FadeIn(eqs[0]), run_time=1)
            self.add(circ, kfl)
            self.play(kf.animate.set_value(2.25), run_time=self.t_left(), rate_func=linear)
        with self.say("Counting the points inside gives k F equals three pi squared n to the one third. Now the "
                      "typical exercise: magnesium, two valence electrons per atom. Density and molar mass give n, "
                      "eight point six times ten to the twenty-eight per cubic metre. Then E F is seven point one "
                      "electronvolts, v F one point six million metres per second, T F eighty-three thousand kelvin."):
            self.play(Write(eqs[1]), run_time=1.5)
            self.play(Write(eqs[2]), run_time=1.2)
            self.play(Create(mgbox), FadeIn(mg[0]), run_time=1)
            self.play(FadeIn(mg[1]), run_time=self.t_left(0.25))
            self.play(FadeIn(mg[2]), run_time=self.t_left(0.4))
            self.play(FadeIn(mg[3]), run_time=self.t_left())
        self.clear_all()

        # ---- density of states, Fermi-Dirac smearing, gamma T
        kT = ValueTracker(0.005)
        ax = plain_axes([0, 1.6, 0.5], [0, 1.45, 0.5], 6.6, 4.2).move_to([-3.2, -0.8, 0])
        El = MathTex("E", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        Dl = MathTex("D(E)", font_size=30).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        D = ax.plot(np.sqrt, x_range=[0, 1.6, 0.005], color=WHITE, stroke_width=3)
        EF = DashedLine(ax.c2p(1, 0), ax.c2p(1, 1.45), color=GREY_B)
        EFl = MathTex(r"E_F", font_size=30).next_to(ax.c2p(1, 0), DOWN, buff=0.12)

        def fd(E):
            return 1 / (np.exp(np.clip((E - 1) / kT.get_value(), -60, 60)) + 1)

        def occ():
            Es = np.linspace(0, 1.6, 300)
            pts = [ax.c2p(0, 0)] + [ax.c2p(E, np.sqrt(E) * fd(E)) for E in Es] + [ax.c2p(1.6, 0)]
            return Polygon(*pts, stroke_width=0, fill_color=BLUE_C, fill_opacity=0.55)

        fill = always_redraw(occ)
        fcurve = always_redraw(lambda: ax.plot(lambda E: 1.3 * fd(E), x_range=[0, 1.6, 0.005], color=YELLOW,
                                               stroke_width=2.5))
        fl = MathTex(r"f(E)", font_size=30, color=YELLOW).next_to(ax.c2p(0.35, 1.3), UP, buff=0.1)
        Tl = always_redraw(lambda: MathTex(rf"k_BT={kT.get_value():.2f}\,E_F", font_size=30, color=GREY_B)
                           .next_to(ax.c2p(1.6, 1.45), DOWN, buff=0.05).shift(LEFT * 0.6))
        rt = VGroup(
            MathTex(r"D(E)\propto\sqrt E,\qquad D(E_F)=\frac{3n}{2E_F}", font_size=36),
            MathTex(r"f(E)=\frac{1}{e^{(E-\mu)/k_BT}+1}", font_size=36, color=YELLOW),
            Tex(r"excited: a fraction $\sim T/T_F$\\ (Cu, 300 K: 0.4\,\%)", font_size=32),
            MathTex(r"C_\text{el}=\frac{\pi^2}{3}\,D(E_F)\,k_B^2\,T=\gamma\,T", font_size=36, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([3.7, 0.0, 0])
        with self.say("The density of states grows like the square root of E. At finite temperature the Fermi-Dirac "
                      "distribution smears the edge over a few k B T. Only electrons that close to E F can be "
                      "excited, a fraction T over T F, below one percent at room temperature. So the electronic heat "
                      "capacity is small and linear in T, gamma T, with gamma set by the density of states at E F."):
            self.play(Create(ax), FadeIn(El), FadeIn(Dl), Create(D), FadeIn(rt[0]), run_time=1.5)
            self.add(fill)
            self.play(FadeIn(fill), Create(EF), FadeIn(EFl), run_time=1)
            self.add(fcurve, Tl)
            self.play(FadeIn(fl), FadeIn(rt[1]), run_time=1)
            self.play(kT.animate.set_value(0.08), run_time=self.t_left(0.35))
            self.play(FadeIn(rt[2]), kT.animate.set_value(0.03), run_time=self.t_left(0.5))
            self.play(Write(rt[3]), kT.animate.set_value(0.05), run_time=self.t_left())
        self.clear_all()

        # ---- Bloch theorem, nearly free electrons: gaps open, fold into the first zone
        ax = plain_axes([-3, 3, 1], [0, 10, 2], 8.6, 5.4).move_to([-2.3, -0.55, 0])
        kl = k_labels(ax, (-3, -2, -1, 0, 1, 2, 3))
        el = MathTex("E", font_size=32).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        free = DashedVMobject(ax.plot(lambda k: k ** 2, x_range=[-3.15, 3.15], color=GREY_B), num_dashes=80)
        zones = VGroup(*[DashedLine(ax.c2p(k, 0), ax.c2p(k, 10), stroke_opacity=0.35) for k in (-3, -2, -1, 1, 2, 3)])
        lam = ValueTracker(0.0)
        cols = [BLUE, GREEN, ORANGE]

        def ext():
            g = VGroup()
            for n in (1, 2, 3):
                for sgn in (1, -1):
                    ks = (np.linspace(0, 1, 50) if n == 1 else np.linspace(n - 1, n, 50)) * sgn
                    pts = [ax.c2p(k, bands(k, lam.get_value(), n)[n - 1]) for k in ks]
                    g.add(VMobject(stroke_color=cols[n - 1], stroke_width=4.5).set_points_smoothly(pts))
            return g

        curves = always_redraw(ext)
        rt = VGroup(
            MathTex(r"\psi_{\mathbf k}=u_{\mathbf k}(\mathbf r)\,e^{i\mathbf k\cdot\mathbf r}", font_size=36),
            MathTex(r"u_{\mathbf k}(\mathbf r+\mathbf R)=u_{\mathbf k}(\mathbf r)", font_size=30, color=GREY_A),
            MathTex(r"E(\mathbf k+\mathbf G)=E(\mathbf k)", font_size=32),
            Tex(r"$2N$ states per band", font_size=32),
            MathTex(r"E_g=2|\tilde V_{\mathbf G}|", font_size=42, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([4.75, 1.4, 0])
        with self.say("Now switch on the lattice. Bloch's theorem: every eigenstate is a plane wave times a function u "
                      "with the period of the lattice. Energies repeat with every reciprocal lattice vector, so each "
                      "band holds two N states."):
            self.play(Create(ax), FadeIn(kl), FadeIn(el), Create(free), Create(zones), run_time=1.5)
            self.play(Write(rt[0]), FadeIn(rt[1]), run_time=self.t_left(0.5))
            self.play(FadeIn(rt[2]), FadeIn(rt[3]), run_time=self.t_left())
        with self.say("In a weak potential, the free parabola is Bragg reflected at each zone boundary. Two standing "
                      "waves, with charge on the ions or between them, split by E g equals two times V G."):
            self.add(curves)
            self.play(lam.animate.set_value(1.0), run_time=self.t_left(0.6))
            self.play(Write(rt[4]), run_time=self.t_left())
        curves.clear_updaters()
        shifts = {(1, 1): 0, (1, -1): 0, (2, 1): -2, (2, -1): 2, (3, 1): -2, (3, -1): 2}
        order = [(n, s) for n in (1, 2, 3) for s in (1, -1)]
        unit = ax.c2p(1, 0) - ax.c2p(0, 0)
        anims = [curves[i].animate.shift(shifts[key] * unit) for i, key in enumerate(order) if shifts[key]]
        ks = np.linspace(-1, 1, 161)
        E = np.array([bands(k) for k in ks])
        gaps = [(E[:, n].max(), E[:, n + 1].min()) for n in range(2)]
        shades = VGroup(*[Rectangle(width=(ax.c2p(1, 0) - ax.c2p(-1, 0))[0], height=(ax.c2p(0, hi) - ax.c2p(0, lo))[1],
                                    stroke_width=0, fill_color=RED_E, fill_opacity=0.45).move_to(ax.c2p(0, (lo + hi) / 2))
                          for lo, hi in gaps])
        rz = Tex("reduced zone scheme", font_size=30, color=GREY_B).move_to([4.75, -1.6, 0])
        with self.say("Shift every piece by a multiple of two pi over a, and all of them land in the first zone: the "
                      "reduced zone scheme."):
            self.play(FadeOut(free), FadeOut(zones[0]), FadeOut(zones[1]), FadeOut(zones[4]), FadeOut(zones[5]),
                      FadeIn(rz), run_time=1)
            self.play(*anims, run_time=2.2)
            self.play(FadeIn(shades), run_time=self.t_left())
        self.clear_all()

        # ---- tight binding and band filling
        beta = ValueTracker(0.0)
        ax = plain_axes([-1, 1, 0.5], [-1.3, 1.3, 1], 5.4, 3.6).move_to([-3.6, 0.2, 0])
        kl = k_labels(ax, (-1, 0, 1), y=-1.3)
        el = MathTex("E", font_size=30).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        tb = always_redraw(lambda: ax.plot(lambda k: -2 * beta.get_value() * np.cos(PI * k), x_range=[-1, 1, 0.01],
                                           color=YELLOW, stroke_width=4))
        wid = always_redraw(lambda: DoubleArrow(ax.c2p(1.08, -2 * beta.get_value() - 0.001),
                                                ax.c2p(1.08, 2 * beta.get_value() + 0.001), buff=0, color=GREY_B,
                                                stroke_width=2, tip_length=0.12).set_opacity(
            1 if beta.get_value() > 0.1 else 0))
        wl = MathTex(r"4\beta", font_size=30).next_to(ax.c2p(1.1, 0), RIGHT, buff=0.15)
        atl = Tex(r"atomic level $E_i-\alpha$", font_size=28, color=GREY_B).next_to(ax.c2p(-1, 0), UP, buff=0.1).shift(RIGHT * 1.2)
        tbe = VGroup(
            MathTex(r"E(\mathbf k)=E_i-\alpha-2\beta\big(\cos k_xa+\cos k_ya+\cos k_za\big)", font_size=32),
            MathTex(r"\text{width }12\beta,\qquad m^*=\frac{\hbar^2}{2\beta a^2}", font_size=34, color=YELLOW),
        ).arrange(DOWN, buff=0.3)
        tbe.scale_to_fit_width(min(tbe.width, 9.0))
        tbe.move_to([2.2, 2.95, 0])
        pan = VGroup()
        specs = [("metal", [(-1.2, 0.8, 0.6)]),
                 ("insulator", [(-1.4, -0.6, 1.0), (0.6, 1.4, 0.0)]),
                 ("semiconductor", [(-1.2, -0.25, 1.0), (0.25, 1.2, 0.0)]),
                 ("semimetal", [(-1.2, 0.15, 1.2 / 1.35), (-0.15, 1.2, 0.15 / 1.35)])]
        for i, (name, bs) in enumerate(specs):
            x = 1.35 + 1.55 * i
            g = VGroup()
            for lo, hi, fill in bs:
                w = 0.9 if name != "semimetal" else 0.42
                xc = x if name != "semimetal" else (x - 0.23 if lo < 0 else x + 0.23)
                box = Rectangle(width=w, height=hi - lo, color=WHITE, stroke_width=2).move_to([xc, -1.5 + (lo + hi) / 2, 0])
                g.add(box)
                if fill > 0:
                    fh = (hi - lo) * fill
                    g.add(Rectangle(width=w, height=fh, stroke_width=0, fill_color=BLUE_C, fill_opacity=0.7)
                          .move_to([xc, -1.5 + lo + fh / 2, 0]))
            g.add(Tex(name, font_size=23).move_to([x, -3.4, 0]))
            pan.add(g)
        ef = DashedLine([0.8, -1.5, 0], [6.85, -1.5, 0], color=YELLOW, stroke_width=2)
        efl = MathTex("E_F", font_size=26, color=YELLOW).next_to(ef, LEFT, buff=0.08)
        rule = Tex(r"count valence electrons\\ per primitive cell", font_size=30, color=GREY_A).move_to([-3.6, -2.75, 0])
        with self.say("From the atomic side you get the same bands. Overlapping orbitals spread each level into a "
                      "band: width twelve beta for s states on a simple cubic lattice. Small overlap means a narrow "
                      "band and a heavy electron."):
            self.play(Create(ax), FadeIn(kl), FadeIn(el), FadeIn(atl), run_time=1)
            self.add(tb, wid)
            self.play(Write(tbe[0]), beta.animate.set_value(0.5), FadeOut(atl), run_time=self.t_left(0.6))
            self.play(FadeIn(wl), FadeIn(tbe[1]), run_time=self.t_left())
        with self.say("Now count electrons per primitive cell. An odd number leaves a band half full: a metal, like "
                      "sodium. An even number can fill bands exactly: an insulator like diamond, or with a small gap a "
                      "semiconductor like silicon. If bands overlap, as in magnesium, it is a metal after all."):
            self.play(FadeIn(rule), run_time=1)
            for g in pan:
                self.play(FadeIn(g, shift=UP * 0.2), run_time=self.t_left(0.22))
            self.play(Create(ef), FadeIn(efl), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$k_F=(3\pi^2n)^{1/3}$, $E_F$ a few eV; only a fraction $T/T_F$ is active",
             "k F follows from the density alone, and only a fraction T over T F of the electrons is active."),
            (r"$\psi_{\mathbf k}=u_{\mathbf k}e^{i\mathbf k\cdot\mathbf r}$; gap $E_g=2|\tilde V_{\mathbf G}|$ at the zone boundary",
             "Bloch waves, and a gap of two V G at the zone boundary."),
            (r"$2N$ states per band: odd electron count per cell means metal",
             "Two N states per band: count electrons per primitive cell, and check for overlap."),
        ])


# =========================================================================== c09
class E6Ch09Transport(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c09"
    TITLE = "Electronic transport properties"

    def construct(self):
        self.intro("Elektronische Transporteigenschaften",
                   "How Bloch electrons move in electric and magnetic fields, and what resistance, the Hall voltage "
                   "and heat conduction reveal about them.")

        # ---- semiclassical motion through a cosine band
        ax = plain_axes([-1, 1, 0.5], [-1.2, 1.2, 1], 6.0, 3.4).move_to([-3.4, 1.0, 0])
        kl = k_labels(ax, (-1, 0, 1), y=-1.2)
        el = MathTex("E", font_size=30).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        Ek = lambda k: -np.cos(PI * k)
        low = VGroup(ax.plot(Ek, x_range=[-0.5, 0.5, 0.01], color=BLUE_C, stroke_width=5))
        high = VGroup(ax.plot(Ek, x_range=[-1, -0.5, 0.01], color=RED_C, stroke_width=5),
                      ax.plot(Ek, x_range=[0.5, 1, 0.01], color=RED_C, stroke_width=5))
        lm = MathTex(r"m^*>0", font_size=28, color=BLUE_C).next_to(ax.c2p(0, -1), UP, buff=0.25)
        hm = MathTex(r"m^*<0", font_size=28, color=RED_C).next_to(ax.c2p(0.78, Ek(0.78)), LEFT, buff=0.3)
        kk = ValueTracker(-0.02)
        kw = lambda: ((kk.get_value() + 1) % 2) - 1
        dot = always_redraw(lambda: Dot(ax.c2p(kw(), Ek(kw())), radius=0.11, color=WHITE))
        varr = always_redraw(lambda: Arrow(ax.c2p(kw(), Ek(kw())) + UP * 0.35,
                                           ax.c2p(kw(), Ek(kw())) + UP * 0.35 + RIGHT * 0.9 * np.sin(PI * kw()) + RIGHT * 1e-3,
                                           buff=0, color=YELLOW, stroke_width=4, max_tip_length_to_length_ratio=0.3)
                             .set_opacity(1 if abs(np.sin(PI * kw())) > 0.08 else 0))
        rl = NumberLine(x_range=[-0.2, 2.2, 1], length=6.0, include_ticks=False, color=GREY_C).move_to([-3.4, -1.95, 0])
        rlab = Tex("position in real space", font_size=26, color=GREY_B).next_to(rl, DOWN, buff=0.15)
        rdot = always_redraw(lambda: Dot(rl.n2p(Ek(kw()) + 1), radius=0.12, color=YELLOW))
        rt = VGroup(
            MathTex(r"\mathbf v=\frac1\hbar\nabla_{\mathbf k}E(\mathbf k)", font_size=38),
            MathTex(r"\hbar\dot{\mathbf k}=\mathbf F=-e(\boldsymbol{\mathcal E}+\mathbf v\times\mathbf B)", font_size=36),
            MathTex(r"\Big(\frac1{m^*}\Big)_{ij}=\frac{1}{\hbar^2}\frac{\partial^2E}{\partial k_i\partial k_j}", font_size=36),
            MathTex(r"\text{hole: } +e,\quad m_p^*=-m_n^*>0", font_size=34, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38).move_to([3.7, 0.9, 0])
        with self.say("A Bloch electron is a wave packet that moves with the group velocity, one over h bar, d E by "
                      "d k. An external force changes its crystal momentum: h bar k dot equals F. The curvature of the "
                      "band sets the effective mass (effektive Masse)."):
            self.play(Create(ax), FadeIn(kl), FadeIn(el), Create(low), Create(high), run_time=1.5)
            self.play(FadeIn(rt[0]), FadeIn(dot), FadeIn(varr), run_time=1.5)
            self.play(FadeIn(rt[1]), Create(rl), FadeIn(rlab), FadeIn(rdot), run_time=1.5)
            self.play(FadeIn(rt[2]), FadeIn(lm), kk.animate.set_value(0.35), run_time=self.t_left(), rate_func=linear)
        with self.say("Past the inflection point the mass turns negative and the electron slows down; at the zone "
                      "boundary it is Bragg reflected. A full band carries no current. An almost full band acts like "
                      "a few holes, with positive charge and positive mass."):
            self.play(FadeIn(hm), kk.animate.set_value(0.35 + 0.55 * self.t_left()), run_time=self.t_left(0.55),
                      rate_func=linear)
            self.play(FadeIn(rt[3]), kk.animate.set_value(kk.get_value() + 0.5 * self.t_left()), run_time=self.t_left(),
                      rate_func=linear)
        self.clear_all()

        # ---- Drude in the Sommerfeld picture; Matthiessen
        from scipy import integrate
        R = 1.9
        Oc = np.array([-4.0, 0.3, 0])
        sh = 0.45
        c0 = Circle(radius=R, color=GREY_B, stroke_width=2).move_to(Oc)
        c1 = Circle(radius=R, color=YELLOW, stroke_width=3, fill_color=BLUE_C, fill_opacity=0.3).move_to(Oc + RIGHT * sh)
        cres = Difference(Circle(radius=R).move_to(Oc + RIGHT * sh), Circle(radius=R).move_to(Oc),
                          color=YELLOW, fill_color=YELLOW, fill_opacity=0.6, stroke_width=0)
        dk = Arrow(Oc, Oc + RIGHT * sh, buff=0, color=WHITE, stroke_width=4, max_tip_length_to_length_ratio=0.4)
        dkl = MathTex(r"\delta k", font_size=28).next_to(dk, DOWN, buff=0.08)
        fld = Arrow(Oc + RIGHT * 1.2 + DOWN * 2.7, Oc + LEFT * 1.2 + DOWN * 2.7, buff=0, color=RED_C, stroke_width=4)
        fll = MathTex(r"\boldsymbol{\mathcal E}", font_size=30, color=RED_C).next_to(fld, LEFT, buff=0.1)
        rt = VGroup(
            MathTex(r"\sigma=\frac{n e^2\tau}{m^*}=n e\mu", font_size=42, color=YELLOW),
            MathTex(r"\delta k=\frac{e\mathcal E\tau}{\hbar},\qquad l=v_F\,\tau", font_size=36),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.4, 2.4, 0])
        with self.say("With scattering, the field shifts the Fermi sphere by delta k equals e E tau over h bar, and it "
                      "stays there. That gives Drude's formula: sigma equals n e squared tau over m star. Only "
                      "electrons at the Fermi surface can scatter, so the mean free path is v F tau."):
            self.play(Create(c0), FadeIn(fld), FadeIn(fll), run_time=1)
            self.play(TransformFromCopy(c0, c1), GrowArrow(dk), FadeIn(dkl), run_time=1.5)
            self.play(Write(rt[0]), run_time=2)
            self.play(FadeIn(cres), FadeIn(rt[1]), run_time=self.t_left())

        def bg(tr):
            if tr <= 0:
                return 0.0
            f = lambda x: x ** 5 / (np.expm1(x) * -np.expm1(-x))
            return tr ** 5 * integrate.quad(f, 1e-9, 1 / tr, limit=200)[0]

        ax = plain_axes([0, 1.2, 0.5], [0, 0.42, 0.1], 5.6, 3.0).move_to([3.6, -1.6, 0])
        xl = MathTex(r"T/\Theta", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        yl = MathTex(r"\varrho", font_size=30).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        curves = VGroup(*[ax.plot(lambda t, r0=r0: r0 + bg(t), x_range=[0.005, 1.2, 0.01], color=c, stroke_width=3)
                          for r0, c in [(0.0, BLUE_C), (0.05, GREEN_C), (0.1, ORANGE)]])
        res = MathTex(r"\varrho_0", font_size=28).next_to(ax.c2p(0, 0.1), LEFT, buff=0.1)
        mat = MathTex(r"\varrho(T)=\varrho_0+\varrho_\text{ph}(T)", font_size=34).next_to(ax, UP, buff=0.15)
        t5 = MathTex(r"\varrho_\text{ph}\propto T^5\ (T\ll\Theta),\quad\propto T\ (T\gtrsim\Theta)", font_size=30,
                     color=GREY_B).next_to(mat, UP, buff=0.2)
        with self.say("Resistivities add, by Matthiessen's rule: a residual part from defects, plus a phonon part that "
                      "grows like T to the fifth well below Theta, and linearly above."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(mat), run_time=1)
            self.play(LaggedStart(*[Create(c) for c in curves], lag_ratio=0.3), run_time=2)
            self.play(FadeIn(res), FadeIn(t5), run_time=self.t_left())
        self.clear_all()

        # ---- Hall effect with the silver-foil example
        slab = Rectangle(width=6.4, height=2.6, color=GREY_B, fill_color=GREY_E, fill_opacity=0.5).move_to([-3.6, 0.6, 0])
        bsym = VGroup(*[VGroup(Circle(radius=0.12, color=GREY_B, stroke_width=2), Dot(radius=0.035, color=GREY_B))
                        .move_to([-6.3 + 1.1 * i, 0.6 + 0.85 * j, 0]) for i in range(6) for j in (-1, 0, 1)])
        bl = MathTex(r"\mathbf B\ \text{(out of the page)}", font_size=28, color=GREY_B).next_to(slab, UP, buff=0.55)
        jarr = Arrow([-6.8, -1.2, 0], [-4.4, -1.2, 0], buff=0, color=WHITE, stroke_width=4)
        jl = MathTex(r"\mathbf j_x", font_size=30).next_to(jarr, RIGHT, buff=0.1)
        tt = ValueTracker(0)
        starts = [(-0.6 - 0.9 * i, 0.6 + 0.55 * ((i * 7) % 5 - 2) / 2) for i in range(7)]

        def electrons():
            g = VGroup()
            s = tt.get_value()
            for x0, y0 in starts:
                x = x0 - 1.6 * s
                y = max(y0 - 1.3 * s, -0.6)
                if x < -6.7:
                    x = -6.7 + ((x + 6.7) % 6.0)
                g.add(Dot([x, y, 0], radius=0.09, color=ELEC))
            return g

        Ee = always_redraw(electrons)
        minus = VGroup(*[MathTex("-", font_size=36, color=ELEC).move_to([-6.4 + 0.9 * i, -0.95, 0]) for i in range(7)])
        plus = VGroup(*[MathTex("+", font_size=32, color=RED_C).move_to([-6.4 + 0.9 * i, 2.15, 0]) for i in range(7)])
        uh = DoubleArrow([-0.6, -0.7, 0], [-0.6, 1.9, 0], buff=0, color=YELLOW, stroke_width=3)
        uhl = MathTex(r"U_H", font_size=32, color=YELLOW).next_to(uh, RIGHT, buff=0.1)
        rt = VGroup(
            MathTex(r"R_H=\frac{\mathcal E_y}{j_xB}=-\frac{1}{ne}", font_size=40, color=YELLOW),
            MathTex(r"U_H=R_H\,\frac{IB}{d}", font_size=36),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.7, 2.55, 0])
        ag = steps(r"Ag foil: $d=25\ \mu$m, $I=5.0$ A, $B=2.0$ T",
                   r"measured: $U_H=-34\ \mu$V",
                   r"$R_H=U_Hd/IB=-8.5\times10^{-11}\ \mathrm{m^3/C}$",
                   r"$n=1/e|R_H|=7.3\times10^{28}\ \mathrm{m^{-3}}$",
                   r"$\approx1.25$ electrons per atom",
                   r"$\mu=\sigma|R_H|=5.4\times10^{-3}\ \mathrm{m^2/Vs}$", fs=28, buff=0.22)
        ag[:2].set_color(GREY_A)
        ag.move_to([3.75, -1.25, 0])
        agbox = SurroundingRectangle(ag, color=GREY_C, buff=0.18, corner_radius=0.1)
        with self.say("In a magnetic field the Lorentz force pushes the carriers sideways, until the Hall field "
                      "balances it. The Hall coefficient, R H equals minus one over n e, contains neither tau nor the "
                      "mass. Its sign gives the carrier type, its size the density."):
            self.play(FadeIn(slab), FadeIn(bsym), FadeIn(bl), GrowArrow(jarr), FadeIn(jl), run_time=1.2)
            self.add(Ee)
            self.play(tt.animate.set_value(1.2), run_time=self.t_left(0.4), rate_func=linear)
            self.play(FadeIn(minus), FadeIn(plus), GrowFromCenter(uh), FadeIn(uhl), Write(rt[0]),
                      tt.animate.set_value(2.0), run_time=self.t_left(0.6), rate_func=linear)
            self.play(FadeIn(rt[1]), tt.animate.set_value(2.6), run_time=self.t_left(), rate_func=linear)
        with self.say("A typical exercise: a silver foil, twenty-five micrometres thick, five amperes, two tesla, and a "
                      "Hall voltage of minus thirty-four microvolts. R H equals U H d over I B: minus eight point five "
                      "times ten to the minus eleven cubic metres per coulomb. Negative, so electrons, with a density "
                      "of seven point three times ten to the twenty-eight, about one point two five per atom. With the "
                      "conductivity, the mobility is sigma times R H."):
            self.play(Create(agbox), FadeIn(ag[0]), FadeIn(ag[1]), tt.animate.set_value(3.0), run_time=2, rate_func=linear)
            self.play(FadeIn(ag[2]), tt.animate.set_value(3.6), run_time=self.t_left(0.3), rate_func=linear)
            self.play(FadeIn(ag[3]), FadeIn(ag[4]), tt.animate.set_value(4.4), run_time=self.t_left(0.55), rate_func=linear)
            self.play(FadeIn(ag[5]), tt.animate.set_value(5.0), run_time=self.t_left(), rate_func=linear)
        self.clear_all()

        # ---- Wiedemann-Franz and the quantum Hall staircase
        wf = MathTex(r"\frac{\Lambda}{\sigma}=L\,T,\qquad L=\frac{\pi^2}{3}\Big(\frac{k_B}{e}\Big)^2"
                     r"=2.44\times10^{-8}\ \mathrm{W\,\Omega\,K^{-2}}", font_size=36).to_edge(UP, buff=0.45)
        wfl = Tex("Wiedemann--Franz", font_size=28, color=GREY_B).next_to(wf, DOWN, buff=0.15)
        n2 = 3.0e15
        BK = 6.62607015e-34 / 1.602176634e-19 * n2     # field (T) at filling 1: 12.4 T
        RK = 25.8128

        def p_eff(B):
            nu = BK / B
            m = np.floor(nu)
            f = nu - m
            w = 0.07
            return m + 0.5 + 0.5 * np.tanh((f - 0.5) / w) / np.tanh(0.5 / w)

        def rxx(B):
            nu = BK / B
            f = nu - np.floor(nu)
            return 0.35 * B * np.exp(-((f - 0.5) / 0.09) ** 2)

        ax = Axes(x_range=[0, 15, 5], y_range=[0, 30, 10], x_length=8.2, y_length=4.4,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [5, 10, 15]},
                  y_axis_config={"numbers_to_include": [10, 20, 30]}).move_to([-1.6, -1.25, 0])
        xl = MathTex(r"B\ (\text{T})", font_size=28).next_to(ax.x_axis.get_end(), RIGHT, buff=0.15)
        yl = MathTex(r"R\ (\text{k}\Omega)", font_size=28).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)
        cl = DashedLine(ax.c2p(0, 0), ax.c2p(14.5, 14.5 / BK * RK), color=GREY_B, stroke_width=2)
        Bt = ValueTracker(1.5)
        rxy = always_redraw(lambda: ax.plot(lambda B: RK / p_eff(B), x_range=[1.5, max(Bt.get_value(), 1.55), 0.01],
                                            color=YELLOW, stroke_width=4))
        rx = always_redraw(lambda: ax.plot(rxx, x_range=[1.5, max(Bt.get_value(), 1.55), 0.004],
                                           color=BLUE_C, stroke_width=3))
        labs = VGroup(*[MathTex(rf"\frac{{h}}{{{p if p > 1 else ''}e^2}}", font_size=26, color=YELLOW)
                        .next_to(ax.c2p(BK / p, RK / p), UP, buff=0.12) for p in (1, 2, 3)])
        leg = VGroup(MathTex(r"R_{xy}", font_size=30, color=YELLOW), MathTex(r"R_{xx}", font_size=30, color=BLUE_C)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([4.6, -0.2, 0])
        rk = MathTex(r"\frac{h}{e^2}=25.8\ \text{k}\Omega", font_size=34).move_to([4.9, -1.6, 0])
        twod = Tex(r"2D electron gas\\ (GaAs, $n=3\times10^{15}\ \mathrm{m^{-2}}$)", font_size=26, color=GREY_B
                   ).move_to([4.9, -2.75, 0])
        with self.say("Because the same electrons carry heat, Lambda over sigma equals L T, with the Lorenz number "
                      "two point four four times ten to the minus eight watt ohm per kelvin squared: the "
                      "Wiedemann-Franz law."):
            self.play(Write(wf), FadeIn(wfl), run_time=self.t_left())
        with self.say("And in a two-dimensional electron gas at high fields, the Hall resistance locks onto plateaus, "
                      "h over nu e squared, while the longitudinal resistance vanishes: the quantum Hall effect."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(cl), FadeIn(leg), FadeIn(twod), run_time=1.5)
            self.add(rxy, rx)
            self.play(Bt.animate.set_value(14.5), run_time=self.t_left(0.75), rate_func=linear)
            self.play(FadeIn(labs), FadeIn(rk), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$\mathbf v=\frac1\hbar\nabla_{\mathbf k}E$, $\ \hbar\dot{\mathbf k}=\mathbf F$, $1/m^*$ = band curvature; holes: $+e$, $m^*>0$",
             "Group velocity, h bar k dot equals F, mass from the curvature, and holes for almost full bands."),
            (r"$\sigma=ne^2\tau/m^*$, only the Fermi surface scatters; $\varrho=\varrho_0+\varrho_\text{ph}(T)$",
             "Sigma equals n e squared tau over m star, and resistivities add."),
            (r"$R_H=-1/ne$ gives sign and density; $\Lambda/\sigma=LT$",
             "The Hall coefficient gives sign and density, and Wiedemann-Franz links heat and charge."),
        ])


# =========================================================================== c10
class E6Ch10Semiconductors(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c10"
    TITLE = "Semiconductors"

    def construct(self):
        self.intro("Halbleiter",
                   "A semiconductor is an insulator with a small gap. Temperature and a few impurity atoms decide how "
                   "many carriers it has, and that makes the diode possible.")

        # ---- direct vs indirect gap
        def panel(cx, name, cb, ann, kr):
            ax = plain_axes([-1, 1, 0.5], [-1.4, 2.6, 1], 4.6, 4.4).move_to([cx, -0.4, 0])
            vb = ax.plot(lambda k: -1.3 * k ** 2, x_range=[-1, 1, 0.01], color=HOLE, stroke_width=4)
            c = ax.plot(cb, x_range=[kr[0], kr[1], 0.01], color=ELEC, stroke_width=4)
            lab = Tex(name, font_size=36).next_to(ax, UP, buff=0.1)
            kl = MathTex("k", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.1)
            return ax, VGroup(ax, vb, c, lab, kl, Tex(ann, font_size=28, color=GREY_B).next_to(ax, DOWN, buff=0.1))

        axA, gA = panel(-3.6, "GaAs", lambda k: 1.42 + 1.6 * k ** 2, r"direct, $E_g=1.42$ eV", (-0.86, 0.86))
        axB, gB = panel(3.0, "Si", lambda k: np.minimum(1.12 + 2.2 * (k - 0.75) ** 2, 2.0 + 1.6 * k ** 2),
                        r"indirect, $E_g=1.12$ eV", (-0.45, 1))
        ph1 = Arrow(axA.c2p(0, 0), axA.c2p(0, 1.42), buff=0, color=YELLOW, stroke_width=5,
                    max_tip_length_to_length_ratio=0.15)
        p1l = Tex("photon", font_size=28, color=YELLOW).next_to(ph1, LEFT, buff=0.1)
        ph2 = Arrow(axB.c2p(0, 0), axB.c2p(0, 1.12), buff=0, color=YELLOW, stroke_width=5,
                    max_tip_length_to_length_ratio=0.15)
        pn2 = Arrow(axB.c2p(0, 1.12), axB.c2p(0.75, 1.12), buff=0, color=GREEN_C, stroke_width=5,
                    max_tip_length_to_length_ratio=0.2)
        p2l = Tex("photon", font_size=28, color=YELLOW).next_to(ph2, LEFT, buff=0.1)
        pnl = Tex("+ phonon", font_size=28, color=GREEN_C).next_to(pn2, DOWN, buff=0.12)
        ge = Tex(r"Ge: indirect, 0.66 eV", font_size=28, color=GREY_B).next_to(gB[5], DOWN, buff=0.1)
        with self.say("Gaps at room temperature: silicon one point one two electronvolts, germanium zero point six six, "
                      "gallium arsenide one point four two. Gallium arsenide has a direct gap: a photon alone lifts an "
                      "electron across. In silicon and germanium the conduction band minimum lies at another k, and "
                      "a phonon must supply the crystal momentum."):
            self.play(FadeIn(gA), run_time=1.2)
            self.play(GrowArrow(ph1), FadeIn(p1l), run_time=1)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(gB), FadeIn(ge), run_time=1.2)
            self.play(GrowArrow(ph2), FadeIn(p2l), run_time=1)
            self.play(GrowArrow(pn2), FadeIn(pnl), run_time=self.t_left())
        self.clear_all()

        # ---- carrier statistics
        EFt = ValueTracker(0.5)
        kT = 0.11
        ax = plain_axes([0, 3.2, 1], [-0.55, 1.55, 0.5], 4.6, 6.0).move_to([-3.9, -0.3, 0])
        el = MathTex("E", font_size=30).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        Dc = lambda E: 2.2 * np.sqrt(np.clip(E - 1, 0, None))
        Dv = lambda E: 2.2 * np.sqrt(np.clip(-E, 0, None))
        cb = ax.plot_parametric_curve(lambda E: np.array([Dc(E), E]), t_range=[1, 1.55, 0.005], color=ELEC, stroke_width=3)
        vb = ax.plot_parametric_curve(lambda E: np.array([Dv(E), E]), t_range=[-0.55, 0, 0.005], color=HOLE, stroke_width=3)
        f = lambda E: 1 / (np.exp(np.clip((E - EFt.get_value()) / kT, -60, 60)) + 1)
        gain = 0.7 / max(Dc(E) * np.exp(-(E - 0.5) / kT) for E in np.linspace(1, 1.55, 200))

        def ncarr():
            Es = np.linspace(1, 1.55, 120)
            pts = [ax.c2p(0, 1)] + [ax.c2p(min(gain * Dc(E) * f(E), 3.15), E) for E in Es] + [ax.c2p(0, 1.55)]
            return Polygon(*pts, stroke_width=0, fill_color=ELEC, fill_opacity=0.7)

        def pcarr():
            Es = np.linspace(-0.55, 0, 120)
            pts = [ax.c2p(0, -0.55)] + [ax.c2p(min(gain * Dv(E) * (1 - f(E)), 3.15), E) for E in Es] + [ax.c2p(0, 0)]
            return Polygon(*pts, stroke_width=0, fill_color=HOLE, fill_opacity=0.7)

        nf = always_redraw(ncarr)
        pf = always_redraw(pcarr)
        efl = always_redraw(lambda: DashedLine(ax.c2p(0, EFt.get_value()), ax.c2p(3.2, EFt.get_value()), color=YELLOW))
        eft = always_redraw(lambda: MathTex("E_F", font_size=28, color=YELLOW).next_to(ax.c2p(3.2, EFt.get_value()), RIGHT, buff=0.1))
        lab = VGroup(MathTex("E_L", font_size=28).next_to(ax.c2p(0, 1), LEFT, buff=0.1),
                     MathTex("E_V", font_size=28).next_to(ax.c2p(0, 0), LEFT, buff=0.1),
                     MathTex("n", font_size=32, color=ELEC).move_to(ax.c2p(2.8, 1.42)),
                     MathTex("p", font_size=32, color=HOLE).move_to(ax.c2p(2.8, -0.42)))
        note = Tex(r"($k_BT$ exaggerated)", font_size=24, color=GREY_B).next_to(ax, DOWN, buff=0.1)
        rt = VGroup(
            MathTex(r"n=N_L\,e^{-(E_L-E_F)/k_BT}", font_size=38, color=ELEC),
            MathTex(r"p=N_V\,e^{-(E_F-E_V)/k_BT}", font_size=38, color=HOLE),
            MathTex(r"n\,p=n_i^2=N_LN_V\,e^{-E_g/k_BT}", font_size=40, color=YELLOW),
            MathTex(r"n_i\propto e^{-E_g/2k_BT}", font_size=34),
            MathTex(r"\text{Si, 300 K: } n_i=1.1\times10^{16}\ \text{m}^{-3}", font_size=32, color=GREY_B),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([3.2, 0.3, 0])
        with self.say("How many carriers? Multiply the density of states at each band edge by the Fermi function. "
                      "The tails are Boltzmann factors: n equals N L e to the minus E L minus E F over k B T, and "
                      "likewise for p."):
            self.play(Create(ax), FadeIn(el), Create(cb), Create(vb), FadeIn(lab[:2]), FadeIn(note), run_time=1.5)
            self.add(nf, pf, efl, eft)
            self.play(FadeIn(lab[2:]), run_time=1)
            self.play(Write(rt[0]), run_time=self.t_left(0.5))
            self.play(Write(rt[1]), run_time=self.t_left())
        with self.say("Their product does not depend on the Fermi level: n p equals n i squared, the law of mass action "
                      "(Massenwirkungsgesetz), for any doping. Move the Fermi level, and electrons gain what holes "
                      "lose. Intrinsic carriers grow with half the gap in the exponent."):
            self.play(Write(rt[2]), run_time=2)
            self.play(EFt.animate.set_value(0.66), run_time=self.t_left(0.45))
            self.play(FadeIn(rt[3]), FadeIn(rt[4]), EFt.animate.set_value(0.6), run_time=self.t_left())
        self.clear_all()

        # ---- donors: hydrogen model with the Ge numbers, then n(T)
        c0 = np.array([-3.4, -0.3, 0])
        latt = VGroup(*[Dot(c0 + 0.62 * np.array([i, j, 0]), radius=0.06, color=GREY_B)
                        for i in range(-5, 6) for j in range(-5, 6) if (i, j) != (0, 0)])
        pp = VGroup(Circle(radius=0.22, color=RED_C, fill_opacity=0.85, stroke_width=2).move_to(c0),
                    MathTex(r"\text{P}^+", font_size=24).move_to(c0))
        orb = DashedVMobject(Circle(radius=2.2, color=BLUE_C, stroke_width=2.5).move_to(c0), num_dashes=46)
        eld = Dot(c0 + RIGHT * 2.2, radius=0.12, color=BLUE_C)
        ar = DoubleArrow(c0, c0 + 2.2 * np.array([np.cos(-0.6), np.sin(-0.6), 0]), buff=0.05, color=WHITE,
                         stroke_width=2.5, tip_length=0.15)
        arl = MathTex(r"a_0^*", font_size=30).next_to(ar.get_center(), DOWN, buff=0.12)
        gel = Tex("Ge lattice", font_size=26, color=GREY_B).next_to(latt, UP, buff=0.12)
        rt = VGroup(
            VGroup(MathTex(r"E_d=13.6\ \text{eV}\cdot\frac{m^*/m}{\varepsilon_r^2}", font_size=34),
                   MathTex(r"a_0^*=0.529\ \text{\AA}\cdot\frac{\varepsilon_r}{m^*/m}", font_size=34)
                   ).arrange(DOWN, aligned_edge=LEFT, buff=0.2),
            Tex(r"Ge: $\varepsilon_r=16.6$, $m^*=0.15\,m$", font_size=30, color=GREY_A),
            MathTex(r"E_d=7.4\ \text{meV},\qquad a_0^*=59\ \text{\AA}", font_size=36, color=YELLOW),
            Tex(r"(book: about 9 meV; model range 7--9 meV)", font_size=26, color=GREY_B),
            MathTex(r"k_BT(300\ \text{K})=25.9\ \text{meV}", font_size=30),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([3.55, 0.6, 0])
        with self.say("Doping. A phosphorus atom in germanium brings one electron too many, bound like in hydrogen, but "
                      "with the effective mass and screened by epsilon r. E d equals thirteen point six electronvolts "
                      "times m star over m, over epsilon r squared. For germanium, epsilon r sixteen point six and m "
                      "star zero point one five m give seven point four millielectronvolts, with an orbit radius of six nanometres. "
                      "The book quotes about nine; take seven to nine."):
            self.play(FadeIn(latt), FadeIn(gel), FadeIn(pp), Write(rt[0]), run_time=2)
            self.play(Create(orb), FadeIn(eld), FadeIn(rt[1]), run_time=1.5)
            self.play(Rotate(eld, angle=PI, about_point=c0), FadeIn(rt[2]), GrowFromCenter(ar), FadeIn(arl),
                      run_time=self.t_left(0.6), rate_func=linear)
            self.play(Rotate(eld, angle=PI, about_point=c0), FadeIn(rt[3]), run_time=self.t_left(), rate_func=linear)
        with self.say("Far below k B T at room temperature, so the donors are ionised, and each gives one electron."):
            self.play(FadeIn(rt[4]), FadeOut(eld), FadeOut(orb), FadeOut(ar), FadeOut(arl), run_time=self.t_left())
        self.clear_all()

        kB = 8.617e-5
        Eg, Ed, nD = 1.12, 0.045, 1e22

        def n_of_T(T):
            NL = 2.8e25 * (T / 300) ** 1.5
            NV = 1.0e25 * (T / 300) ** 1.5
            kt = kB * T

            def neutral(x):
                n = NL * np.exp(-(Eg - x) / kt)
                p = NV * np.exp(-x / kt)
                nDp = nD / (1 + 2 * np.exp((x - (Eg - Ed)) / kt))
                return np.log(n) - np.log(p + nDp)

            x = optimize.brentq(neutral, 1e-4, Eg - 1e-4)
            return NL * np.exp(-(Eg - x) / kt)

        invT = np.linspace(0.6, 30.0, 200)
        logn = np.array([np.log10(n_of_T(1000 / u)) for u in invT])
        ax = plain_axes([0, 31, 5], [logn.min() - 0.4, logn.max() + 0.4, 1], 7.4, 5.0).move_to([-2.4, -0.5, 0])
        xl = MathTex(r"1/T", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        yl = MathTex(r"\ln n", font_size=30).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        curve = VMobject(color=YELLOW, stroke_width=4).set_points_smoothly([ax.c2p(u, v) for u, v in zip(invT, logn)])
        nd = DashedLine(ax.c2p(0, 22), ax.c2p(31, 22), color=GREY_B)
        ndl = MathTex(r"n=n_D", font_size=28, color=GREY_B).next_to(ax.c2p(12, 22), UP, buff=0.08)
        y_int = min(22.7, logn.max() - 0.1)
        hi = np.where(logn > 22.05)[0]
        u_int = np.interp(-y_int, -logn[hi], invT[hi])
        r1 = Tex(r"intrinsic,\\ slope $E_g/2$", font_size=28).next_to(ax.c2p(u_int, y_int), RIGHT, buff=0.3)
        r2 = Tex(r"saturation", font_size=28).next_to(ax.c2p(8, 22), DOWN, buff=0.25)
        r3 = Tex(r"freeze-out,\\ slope $E_d/2$", font_size=28).next_to(ax.c2p(24, np.interp(24, invT, logn)), DOWN,
                                                                       buff=0.3).shift(LEFT * 0.6)
        sk = Tex(r"(n-Si, $n_D=10^{22}\,\mathrm m^{-3}$, model)", font_size=24, color=GREY_B).next_to(ax, DOWN, buff=0.1)
        side = VGroup(MathTex(r"n\propto e^{-E_d/2k_BT}", font_size=32),
                      MathTex(r"n\approx n_D", font_size=32),
                      MathTex(r"n\propto e^{-E_g/2k_BT}", font_size=32)).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        side.move_to([5.0, 0.4, 0])
        with self.say("Plot ln n against one over T. At low temperature the electrons freeze out onto the donors, slope "
                      "E d over two. In the middle every donor is ionised and n equals the donor density. At high "
                      "temperature intrinsic carriers take over, slope E g over two."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(sk), run_time=1)
            self.play(Create(curve), run_time=self.t_left(0.3))
            self.play(FadeIn(r3), FadeIn(side[0]), run_time=self.t_left(0.3))
            self.play(Create(nd), FadeIn(ndl), FadeIn(r2), FadeIn(side[1]), run_time=self.t_left(0.4))
            self.play(FadeIn(r1), FadeIn(side[2]), run_time=self.t_left())
        self.clear_all()

        # ---- p-n junction
        U = ValueTracker(0.0)
        Eg_d, VD = 1.6, 1.1
        xp, xn = -1.0, 0.8
        x0 = -3.3

        def edge(x, top):
            h = VD - U.get_value() * 0.8
            if x <= xp:
                y = h
            elif x >= xn:
                y = 0.0
            else:
                s = (x - xp) / (xn - xp)
                y = h * (1 - (2 * s * s if s < 0.5 else 1 - 2 * (1 - s) ** 2))
            return y + (Eg_d if top else 0) - 1.3

        def bandsd():
            g = VGroup()
            for top, col in ((True, ELEC), (False, HOLE)):
                pts = [np.array([x0 + x, edge(x, top), 0]) for x in np.linspace(-3.4, 3.2, 120)]
                g.add(VMobject(color=col, stroke_width=4).set_points_smoothly(pts))
            return g

        Bd = always_redraw(bandsd)
        dep = Rectangle(width=xn - xp, height=4.0, stroke_width=0, fill_color=GREY_D, fill_opacity=0.5).move_to([x0 + (xp + xn) / 2, 0.1, 0])
        depl = Tex(r"depletion zone", font_size=26, color=GREY_B).next_to(dep, UP, buff=0.05)
        pl = Tex("p", font_size=40, color=HOLE).move_to([x0 - 2.6, -2.3, 0])
        nl = Tex("n", font_size=40, color=ELEC).move_to([x0 + 2.6, -2.3, 0])

        def fermi():
            u = U.get_value()
            yp, yn = edge(-3.4, False) + 0.25, edge(3.2, True) - 0.25
            g = VGroup(DashedLine([x0 - 3.4, yp, 0], [x0 + xp, yp, 0], color=YELLOW),
                       DashedLine([x0 + xn, yn, 0], [x0 + 3.2, yn, 0], color=YELLOW))
            if abs(u) < 0.02:
                g.add(DashedLine([x0 + xp, yp, 0], [x0 + xn, yn, 0], color=YELLOW))
            return g

        efflat = always_redraw(fermi)
        efl2 = MathTex("E_F", font_size=28, color=YELLOW).move_to([x0 + 3.55, edge(3.2, True) - 0.25, 0])
        ref = always_redraw(lambda: DashedLine([x0 + xp, edge(-3.4, True), 0], [x0 + 3.2, edge(-3.4, True), 0],
                                               color=GREY_B, stroke_width=1.5))
        vdarr = always_redraw(lambda: DoubleArrow([x0 + 2.3, edge(3.2, True), 0], [x0 + 2.3, edge(-3.4, True), 0], buff=0,
                                                  color=WHITE, stroke_width=2.5, tip_length=0.14))
        vdl = always_redraw(lambda: MathTex(r"e(V_D-U)", font_size=28).next_to(
            [x0 + 2.3, (edge(3.2, True) + edge(-3.4, True)) / 2, 0], RIGHT, buff=0.1))
        ax = plain_axes([-3, 2.2, 1], [-1, 7, 2], 4.2, 3.0).move_to([4.4, -1.9, 0])
        iv = ax.plot(lambda u: np.expm1(u), x_range=[-3, np.log(8), 0.01], color=YELLOW, stroke_width=3)
        ivd = always_redraw(lambda: Dot(ax.c2p(U.get_value() * 1.8, np.expm1(U.get_value() * 1.8)), radius=0.08))
        ul = MathTex("U", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.1)
        jl = MathTex("j", font_size=28).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        rt = VGroup(
            MathTex(r"eV_D=k_BT\,\ln\frac{n_An_D}{n_i^2}", font_size=36),
            MathTex(r"\text{Si: } V_D=0.77\ \text{V}", font_size=30, color=GREY_B),
            MathTex(r"j=j_s\big(e^{eU/k_BT}-1\big)", font_size=36, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([4.2, 1.9, 0])
        with self.say("Join p and n material. Carriers diffuse across and recombine, leaving a depletion zone of "
                      "charged dopants. Its field bends the bands until the Fermi level is flat: e V D equals k B T "
                      "log n A n D over n i squared, about zero point seven seven volts for a typical silicon junction."):
            self.play(FadeIn(dep), FadeIn(depl), FadeIn(pl), FadeIn(nl), run_time=1)
            self.add(Bd)
            self.play(Create(Bd), run_time=1.5)
            self.add(efflat, ref, vdarr, vdl)
            self.play(FadeIn(efl2), Write(rt[0]), run_time=self.t_left(0.6))
            self.play(FadeIn(rt[1]), run_time=self.t_left())
        with self.say("A forward voltage lowers the barrier and the diffusion current grows exponentially; a reverse "
                      "voltage leaves only the small generation current. The diode characteristic: j equals j s times "
                      "e to the e U over k B T, minus one."):
            self.play(Create(ax), FadeIn(ul), FadeIn(jl), Create(iv), FadeIn(ivd), FadeOut(efl2), Write(rt[2]), run_time=2)
            self.play(U.animate.set_value(0.55), run_time=self.t_left(0.45))
            self.play(U.animate.set_value(-0.9), run_time=self.t_left(0.7))
            self.play(U.animate.set_value(0.0), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"direct gap (GaAs) or indirect (Si, Ge): indirect needs a phonon",
             "Direct or indirect gap: an indirect transition needs a phonon."),
            (r"$np=n_i^2=N_LN_Ve^{-E_g/k_BT}$ for any doping",
             "n times p equals n i squared, whatever the doping."),
            (r"$E_d=13.6\,\mathrm{eV}\,(m^*/m)/\varepsilon_r^2$: a few meV, ionised at 300 K",
             "Hydrogen-like donors, a few millielectronvolts deep."),
            (r"$j=j_s\big(e^{eU/k_BT}-1\big)$",
             "And the diode equation."),
        ])


# =========================================================================== c11
class E6Ch11Superconductivity(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c11"
    TITLE = "Superconductivity"

    def construct(self):
        self.intro("Supraleitung",
                   "Below a critical temperature some metals carry current without resistance and push magnetic "
                   "fields out. One macroscopic wave function of electron pairs explains both.")

        # ---- Meissner effect and critical field
        Rs = 1.25
        Oc = np.array([-3.4, -0.3, 0])

        def expelled_y(x, c):
            g = lambda y: y * (1 - Rs ** 2 / (x * x + y * y)) - c
            lo = np.sqrt(max(Rs ** 2 - x * x, 0)) + 1e-6
            return optimize.brentq(g, max(lo, 1e-6), abs(c) + Rs + 2)

        cs = [0.3, 0.75, 1.3, 1.95, 2.65]
        xs = np.linspace(-3.4, 3.4, 140)
        straight, curved = VGroup(), VGroup()
        for c in cs:
            for sgn in (1, -1):
                straight.add(VMobject(color=BLUE_B, stroke_width=2.5).set_points_smoothly(
                    [Oc + np.array([x, sgn * c, 0]) for x in xs]))
                curved.add(VMobject(color=BLUE_B, stroke_width=2.5).set_points_smoothly(
                    [Oc + np.array([x, sgn * expelled_y(x, c), 0]) for x in xs]))
        samp = Circle(radius=Rs, color=WHITE, fill_color=GREY_E, fill_opacity=0.8).move_to(Oc)
        samp.set_z_index(-1)
        Tl = MathTex(r"T>T_c", font_size=36).move_to([-3.4, 3.4, 0])
        Tl2 = MathTex(r"T<T_c", font_size=36, color=TEAL_C).move_to(Tl)
        rt = VGroup(
            MathTex(r"\varrho=0,\qquad \chi=-1", font_size=40, color=YELLOW),
            MathTex(r"B_c(T)=B_c(0)\Big[1-\Big(\frac{T}{T_c}\Big)^2\Big]", font_size=34),
            MathTex(r"G_n-G_s=V\,\frac{B_c^2}{2\mu_0}", font_size=34),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.6, 2.15, 0])
        bax = plain_axes([0, 1.15, 0.5], [0, 1.15, 0.5], 4.4, 2.8).move_to([3.7, -1.5, 0])
        bxl = MathTex(r"T/T_c", font_size=28).next_to(bax.x_axis.get_end(), DOWN, buff=0.1)
        byl = MathTex(r"B_c", font_size=28).next_to(bax.y_axis.get_end(), LEFT, buff=0.1)
        bcc = bax.plot(lambda t: 1 - t * t, x_range=[0, 1, 0.01], color=TEAL_C, stroke_width=4)
        sreg = bax.get_area(bcc, x_range=[0, 1], color=TEAL_E, opacity=0.5)
        sl = Tex("superconducting", font_size=24).move_to(bax.c2p(0.38, 0.32))
        nlab = Tex("normal", font_size=24, color=GREY_B).move_to(bax.c2p(0.85, 0.8))
        with self.say("Cool lead or tin below T c, and the resistance drops to exactly zero. But a superconductor is "
                      "more than a perfect conductor: cooled in a magnetic field, it pushes the field out. This is the "
                      "Meissner-Ochsenfeld effect, perfect diamagnetism, chi equals minus one, whatever the history."):
            self.play(Create(straight), FadeIn(samp), FadeIn(Tl), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(Transform(straight, curved), Transform(Tl, Tl2), samp.animate.set_fill(TEAL_E, 0.8),
                      run_time=2.5)
            self.play(Write(rt[0]), run_time=self.t_left())
        with self.say("Above a critical field, B c, which falls like one minus T over T c squared, the metal turns "
                      "normal again. Expelling the field costs B squared over two mu zero per volume; at B c this "
                      "uses up the condensation energy, so B c measures what the superconducting state gains."):
            self.play(Write(rt[1]), Create(bax), FadeIn(bxl), FadeIn(byl), run_time=1.5)
            self.play(Create(bcc), FadeIn(sreg), FadeIn(sl), FadeIn(nlab), run_time=self.t_left(0.4))
            self.play(Write(rt[2]), run_time=self.t_left())
        self.clear_all()

        # ---- London penetration depth, lead example
        ax = plain_axes([-2, 5, 1], [0, 1.25, 0.5], 7.0, 3.6).move_to([-3.0, 0.4, 0])
        bxl = MathTex(r"x/\lambda_L", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        sc = Rectangle(width=(ax.c2p(5, 0) - ax.c2p(0, 0))[0], height=3.6, stroke_width=0, fill_color=TEAL_E,
                       fill_opacity=0.35).move_to((ax.c2p(0, 0) + ax.c2p(5, 1.25)) / 2)
        scl = Tex("superconductor", font_size=26, color=TEAL_B).next_to(sc, UP, buff=0.08)
        vac = Tex("outside", font_size=26, color=GREY_B).next_to(ax.c2p(-1, 1.25), UP, buff=0.08)
        Bout = Line(ax.c2p(-2, 1), ax.c2p(0, 1), color=BLUE_B, stroke_width=4)
        Bin = ax.plot(lambda x: np.exp(-x), x_range=[0, 5, 0.02], color=BLUE_B, stroke_width=4)
        jin = DashedVMobject(ax.plot(lambda x: 0.8 * np.exp(-x), x_range=[0, 5, 0.02], color=YELLOW, stroke_width=3),
                             num_dashes=40)
        Bl = MathTex(r"B_z", font_size=30, color=BLUE_B).next_to(ax.c2p(-1, 1), UP, buff=0.1)
        jlab = MathTex(r"j_{s,y}", font_size=30, color=YELLOW).next_to(ax.c2p(1.3, 0.8 * np.exp(-1.3)), UR, buff=0.08)
        lamd = DashedLine(ax.c2p(1, 0), ax.c2p(1, np.exp(-1)), color=GREY_B)
        laml = MathTex(r"\lambda_L", font_size=28).next_to(ax.c2p(1, 0), DOWN, buff=0.12)
        rt = VGroup(
            MathTex(r"\frac{\mathrm d\mathbf j_s}{\mathrm dt}=\frac{n_se_s^2}{m_s}\mathbf E", font_size=32),
            MathTex(r"\nabla\times\mathbf j_s=-\frac{n_se_s^2}{m_s}\mathbf B", font_size=32),
            VGroup(MathTex(r"B(x)=B_0\,e^{-x/\lambda_L}", font_size=34, color=YELLOW),
                   MathTex(r"\lambda_L=\sqrt{\frac{m_s}{\mu_0n_se_s^2}}", font_size=34, color=YELLOW)
                   ).arrange(DOWN, aligned_edge=LEFT, buff=0.2),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([4.3, 1.3, 0])
        pb = steps(r"Pb, all $n=1.32\times10^{29}\ \mathrm{m^{-3}}$ paired:",
                   r"$\lambda_L=\sqrt{m/\mu_0ne^2}=14.6$ nm",
                   r"measured: 39 nm (non-local effects)", fs=28, buff=0.22)
        pb[0].set_color(GREY_A)
        pb[2].set_color(GREY_B)
        pb.next_to(ax, DOWN, buff=0.55).align_to(ax, LEFT)
        with self.say("London's equations: the supercurrent carriers accelerate without collisions, and the curl of "
                      "the current is tied to the field itself. Inside, the field and its screening current decay as e "
                      "to the minus x over lambda L, the London penetration depth."):
            self.play(Create(ax), FadeIn(bxl), FadeIn(sc), FadeIn(scl), FadeIn(vac), run_time=1.2)
            self.play(Write(rt[0]), Write(rt[1]), run_time=self.t_left(0.4))
            self.play(Create(Bout), FadeIn(Bl), run_time=0.8)
            self.play(Create(Bin), Create(jin), FadeIn(jlab), Write(rt[2]), run_time=self.t_left(0.7))
            self.play(Create(lamd), FadeIn(laml), run_time=self.t_left())
        with self.say("For lead, with all one point three two times ten to the twenty-nine electrons per cubic metre "
                      "superconducting, lambda L is fifteen nanometres. Measured: thirty-nine, because of non-local "
                      "corrections."):
            self.play(FadeIn(pb[0]), run_time=1)
            self.play(FadeIn(pb[1]), run_time=self.t_left(0.5))
            self.play(FadeIn(pb[2]), run_time=self.t_left())
        self.clear_all()

        # ---- Cooper pairs and the BCS gap
        ax = plain_axes([-3, 3, 1], [0, 3.2, 1], 6.0, 3.8).move_to([-3.3, -1.1, 0])
        El = MathTex(r"E-E_F", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        Dl = MathTex(r"D_s/D_n", font_size=28).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        Dn = DashedLine(ax.c2p(-3, 1), ax.c2p(3, 1), color=GREY_B)
        fs_ = lambda e: min(abs(e) / np.sqrt(e * e - 1), 3.2)
        e0 = 1 / np.sqrt(1 - 1 / 3.2 ** 2)
        right = ax.plot(fs_, x_range=[e0, 3, 0.005], color=YELLOW, stroke_width=4)
        left = ax.plot(fs_, x_range=[-3, -e0, 0.005], color=YELLOW, stroke_width=4)
        vr = Line(ax.c2p(1, 0), ax.c2p(1, 3.2), color=YELLOW, stroke_width=4)
        vl = Line(ax.c2p(-1, 0), ax.c2p(-1, 3.2), color=YELLOW, stroke_width=4)
        gap = DoubleArrow(ax.c2p(-1, 0.45), ax.c2p(1, 0.45), buff=0, color=RED_C, stroke_width=3, tip_length=0.15)
        gl = MathTex(r"2\Delta", font_size=30, color=RED_C).next_to(gap, UP, buff=0.08)
        pc = np.array([-3.3, 2.3, 0])
        ions = VGroup(*[Dot(pc + np.array([x, y, 0]), radius=0.07, color=GREY_C) for x in np.arange(-2.6, 2.7, 0.65)
                        for y in (-0.55, 0.55)])
        ell = Ellipse(width=2.4, height=1.0, color=TEAL_C).move_to(pc)
        e1 = Dot(pc + LEFT * 0.6, color=ELEC, radius=0.11)
        e2 = Dot(pc + RIGHT * 0.6, color=ELEC, radius=0.11)
        kl1 = MathTex(r"\mathbf k\uparrow", font_size=28).next_to(e1, DOWN, buff=0.12)
        kl2 = MathTex(r"-\mathbf k\downarrow", font_size=28).next_to(e2, DOWN, buff=0.12)
        rt = VGroup(
            Tex(r"Cooper pair $(\mathbf k\!\uparrow,-\mathbf k\!\downarrow)$", font_size=32),
            MathTex(r"\text{isotope effect: }T_c\propto M^{-1/2}", font_size=32, color=GREY_A),
            MathTex(r"\Delta(0)=1.76\,k_BT_c", font_size=40, color=YELLOW),
            Tex(r"Sn ($T_c=3.72$ K): $\Delta=0.57$ meV", font_size=30),
            Tex(r"$2\Delta/h=274$ GHz: pair breaking", font_size=30),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.5, 0.4, 0])
        with self.say("The explanation is pairing. Through the lattice, two electrons with opposite momentum and spin "
                      "attract and form a Cooper pair. The isotope effect, T c proportional to one over root M, shows "
                      "that phonons are involved."):
            self.play(FadeIn(ions), Create(ell), FadeIn(e1), FadeIn(e2), FadeIn(kl1), FadeIn(kl2), FadeIn(rt[0]),
                      run_time=1.5)
            self.play(ions.animate.shift(RIGHT * 0.12), run_time=1, rate_func=there_and_back)
            self.play(FadeIn(rt[1]), ions.animate.shift(LEFT * 0.12), run_time=self.t_left(0.5), rate_func=there_and_back)
            self.play(ions.animate.shift(RIGHT * 0.12), run_time=self.t_left(), rate_func=there_and_back)
        with self.say("Breaking a pair costs energy. BCS theory gives a gap, Delta equals one point seven six k B T c. "
                      "For tin that is zero point five seven millielectronvolts, so only radiation above two hundred "
                      "seventy-four gigahertz can break pairs."):
            self.play(Create(ax), FadeIn(El), FadeIn(Dl), Create(Dn), run_time=1)
            self.play(Create(vl), Create(left), Create(vr), Create(right), GrowFromCenter(gap), FadeIn(gl),
                      Write(rt[2]), run_time=self.t_left(0.45))
            self.play(FadeIn(rt[3]), run_time=self.t_left(0.4))
            self.play(FadeIn(rt[4]), run_time=self.t_left())
        self.clear_all()

        # ---- flux quantum, Josephson, type II vortex lattice
        rc = np.array([-4.3, 0.6, 0])
        ring = Annulus(inner_radius=1.0, outer_radius=1.55, color=TEAL_D, fill_opacity=0.85, stroke_width=0).move_to(rc)
        nflux = ValueTracker(0)

        def fluxdots():
            g = VGroup()
            k = int(round(nflux.get_value()))
            pts = [np.array([0, 0, 0]), np.array([0.45, 0.2, 0]), np.array([-0.4, 0.3, 0]),
                   np.array([0.1, -0.5, 0])][:k]
            for p in pts:
                g.add(VGroup(Circle(radius=0.14, color=BLUE_B, stroke_width=2), Dot(radius=0.045, color=BLUE_B))
                      .move_to(rc + p))
            return g

        fd = always_redraw(fluxdots)
        fl = always_redraw(lambda: MathTex(rf"\Phi={int(round(nflux.get_value()))}\,\Phi_0", font_size=34)
                           .next_to(ring, DOWN, buff=0.3))
        rt = VGroup(
            MathTex(r"\Phi=n\,\Phi_0,\quad\Phi_0=\frac{h}{2e}=2.07\times10^{-15}\ \text{Vs}", font_size=34, color=YELLOW),
            MathTex(r"I_s=I_J\sin\delta,\quad\dot\delta=\frac{2eU}{\hbar}", font_size=34),
            MathTex(r"\kappa=\lambda/\xi_{GL}>1/\sqrt2:\ \text{type II}", font_size=34),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([2.6, 2.4, 0])
        vc = np.array([3.4, -1.75, 0])
        box = Rectangle(width=5.6, height=2.6, color=GREY_B, fill_color=TEAL_E, fill_opacity=0.3).move_to(vc)
        vort = VGroup()
        for i in range(-4, 5):
            for j in range(-2, 3):
                p = vc + np.array([0.62 * i + (0.31 if j % 2 else 0), 0.52 * j, 0])
                if abs(p[0] - vc[0]) < 2.6 and abs(p[1] - vc[1]) < 1.15:
                    vort.add(VGroup(Circle(radius=0.17, color=BLUE_B, stroke_width=2),
                                    Dot(radius=0.05, color=BLUE_B)).move_to(p))
        vl_ = Tex(r"Shubnikov phase: one $\Phi_0$ per flux line", font_size=26, color=GREY_B).next_to(box, DOWN, buff=0.12)
        with self.say("All pairs share one wave function, which must be single valued around a ring. So the flux "
                      "through a ring comes in units of h over two e, two point oh seven times ten to the minus fifteen "
                      "volt seconds. The two e proves the pairing."):
            self.play(FadeIn(ring), run_time=1)
            self.add(fd, fl)
            self.play(Write(rt[0]), run_time=2)
            self.play(nflux.animate.set_value(3), run_time=self.t_left(), rate_func=linear)
        with self.say("Pairs also tunnel through thin barriers: the Josephson effects, behind the SQUID. A voltage makes "
                      "the junction oscillate at four hundred eighty-three point six megahertz per microvolt. And if lambda "
                      "exceeds the coherence length by more than a factor one over root two, flux enters as a lattice "
                      "of vortices, each carrying one flux quantum: a type two superconductor."):
            self.play(FadeIn(rt[1]), run_time=self.t_left(0.3))
            self.play(FadeIn(rt[2]), FadeIn(box), run_time=1.2)
            self.play(LaggedStart(*[GrowFromCenter(v) for v in vort], lag_ratio=0.06), FadeIn(vl_), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$\varrho=0$ and $\chi=-1$: more than a perfect conductor",
             "Zero resistance and perfect diamagnetism: more than a perfect conductor."),
            (r"$B=B_0e^{-x/\lambda_L}$, $\lambda_L=\sqrt{m_s/\mu_0n_se_s^2}$, tens of nm",
             "The field decays over the London depth, tens of nanometres."),
            (r"Cooper pairs: $\Delta(0)=1.76\,k_BT_c$, $\Phi_0=h/2e$",
             "Cooper pairs give the gap and the flux quantum h over two e."),
            (r"type II for $\kappa=\lambda/\xi_{GL}>1/\sqrt2$",
             "Type two when kappa exceeds one over root two."),
        ])


# =========================================================================== c12
class E6Ch12Magnetism(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c12"
    TITLE = "Magnetism"

    def construct(self):
        self.intro("Magnetismus",
                   "Why some solids are pushed out of a magnetic field, others are pulled in, and a few magnetise "
                   "themselves.")

        # ---- classification by chi(T) (schematic)
        ax = plain_axes([0, 6, 1], [-1.0, 4.0, 1], 7.0, 5.2).move_to([-2.9, -0.3, 0])
        xl = MathTex("T", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        yl = MathTex(r"\chi", font_size=32).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        sch = Tex("(schematic, not to scale)", font_size=22, color=GREY_B).next_to(ax, DOWN, buff=0.05)
        dia = ax.plot(lambda t: -0.55, x_range=[0, 6], color=BLUE_C, stroke_width=4)
        pauli = ax.plot(lambda t: 0.45, x_range=[0, 6], color=GREEN_C, stroke_width=4)
        cur = ax.plot(lambda t: 1.2 / t, x_range=[0.3, 6, 0.01], color=YELLOW, stroke_width=4)
        ld = Tex("diamagnet: closed shells", font_size=26, color=BLUE_C).next_to(ax.c2p(3.0, -0.55), DOWN, buff=0.1)
        lp = Tex("Pauli: conduction e$^-$", font_size=24, color=GREEN_C).next_to(ax.c2p(1.5, 0.45), DOWN, buff=0.1)
        lc = Tex(r"Curie: $C/T$", font_size=28, color=YELLOW).next_to(ax.c2p(0.75, 1.6), RIGHT, buff=0.15)
        rt = VGroup(
            MathTex(r"\chi=\frac{\mu_0M}{B}", font_size=38),
            MathTex(r"\chi_d=-\mu_0\frac{nZe^2}{6m}\langle r^2\rangle\approx-10^{-5}", font_size=32, color=BLUE_C),
            MathTex(r"\chi_P=\mu_0\mu_B^2D(E_F)", font_size=32, color=GREEN_C),
            MathTex(r"\chi=\frac{C}{T},\quad C=\frac{\mu_0np^2\mu_B^2}{3k_B}", font_size=32, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([4.4, 0.6, 0])
        with self.say("Sort magnetic solids by their susceptibility, chi equals mu zero M over B. Closed shells are "
                      "diamagnetic: chi is negative, about minus ten to the minus five, and independent of "
                      "temperature. Free moments are paramagnetic and follow Curie's law, C over T. Conduction "
                      "electrons give a weak Pauli paramagnetism, also independent of temperature."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(sch), Write(rt[0]), run_time=1.5)
            self.play(Create(dia), FadeIn(ld), FadeIn(rt[1]), run_time=self.t_left(0.35))
            self.play(Create(cur), FadeIn(lc), FadeIn(rt[3]), run_time=self.t_left(0.5))
            self.play(Create(pauli), FadeIn(lp), FadeIn(rt[2]), run_time=self.t_left())
        self.clear_all()

        # ---- Hund's rules: Dy3+ 4f9
        ml = [3, 2, 1, 0, -1, -2, -3]
        bw = 0.85
        x0 = -5.2
        yb = 1.6
        boxes = VGroup(*[Square(side_length=bw, color=WHITE, stroke_width=2).move_to([x0 + bw * i, yb, 0])
                         for i in range(7)])
        mls = VGroup(*[MathTex(str(m), font_size=26, color=GREY_B).next_to(boxes[i], UP, buff=0.12)
                       for i, m in enumerate(ml)])
        mll = MathTex(r"m_\ell", font_size=28, color=GREY_B).next_to(mls, LEFT, buff=0.25)
        title = Tex(r"Dy$^{3+}$: 4f$^9$", font_size=36).next_to(boxes, LEFT, buff=0.3).shift(DOWN * 0.9 + RIGHT * 1.0)
        title.move_to([-2.6, 2.95, 0])

        def arrow(i, up):
            c = boxes[i].get_center()
            off = LEFT * 0.17 if up else RIGHT * 0.17
            a, b = (c + DOWN * 0.3, c + UP * 0.3) if up else (c + UP * 0.3, c + DOWN * 0.3)
            return Arrow(a + off, b + off, buff=0, color=YELLOW if up else ORANGE, stroke_width=4,
                         max_tip_length_to_length_ratio=0.3)

        ups = VGroup(*[arrow(i, True) for i in range(7)])
        downs = VGroup(*[arrow(i, False) for i in range(2)])
        res = VGroup(
            MathTex(r"1.\ S=\tfrac72-\tfrac22=\tfrac52", font_size=34),
            MathTex(r"2.\ L=3+2=5\ \ (\text{H})", font_size=34),
            MathTex(r"3.\ \text{more than half full: }J=L+S=\tfrac{15}{2}", font_size=34),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([-2.6, -1.0, 0]).align_to(boxes, LEFT)
        term = MathTex(r"^6\mathrm{H}_{15/2}", font_size=50, color=YELLOW).move_to([4.2, 2.2, 0])
        gp = VGroup(
            MathTex(r"g=1+\frac{J(J+1)+S(S+1)-L(L+1)}{2J(J+1)}=\frac43", font_size=28),
            MathTex(r"p=g\sqrt{J(J+1)}=10.6", font_size=36, color=YELLOW),
            Tex(r"3d ions: crystal field quenches $L$,\\ $p\approx2\sqrt{S(S+1)}$", font_size=28, color=GREY_A),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([3.7, -0.3, 0])
        with self.say("Which moment does an ion carry? Hund's rules (Hundsche Regeln). Take dysprosium three plus, four "
                      "f nine. First, maximise S: seven electrons spin up, one per orbital, then two spin down, so S "
                      "equals five halves."):
            self.play(Create(boxes), FadeIn(mls), FadeIn(mll), FadeIn(title), run_time=1.5)
            self.play(LaggedStart(*[GrowArrow(a) for a in ups], lag_ratio=0.25), run_time=self.t_left(0.45))
            self.play(LaggedStart(*[GrowArrow(a) for a in downs], lag_ratio=0.4), run_time=self.t_left(0.4))
            self.play(FadeIn(res[0]), run_time=self.t_left())
        with self.say("Second, maximise L: the two down spins sit in m equals three and two, so L equals five, an H "
                      "term. Third, the shell is more than half full, so J equals L plus S, fifteen halves."):
            self.play(Indicate(downs, color=ORANGE), FadeIn(res[1]), run_time=self.t_left(0.45))
            self.play(FadeIn(res[2]), run_time=self.t_left(0.6))
            self.play(Write(term), run_time=self.t_left())
        with self.say("The Lande factor is four thirds, and the effective magneton number, g root J J plus one, is ten "
                      "point six, which is what the Curie law of dysprosium salts shows. In three d ions the crystal "
                      "field quenches L, and only the spin counts."):
            self.play(Write(gp[0]), run_time=self.t_left(0.35))
            self.play(FadeIn(gp[1]), run_time=self.t_left(0.4))
            self.play(FadeIn(gp[2]), run_time=self.t_left())
        self.clear_all()

        # ---- paramagnet: Brillouin function and Curie law
        def BJ(J, x):
            a, b = (2 * J + 1) / (2 * J), 1 / (2 * J)
            x = np.maximum(x, 1e-6)
            return a / np.tanh(a * x) - b / np.tanh(b * x)

        ax = Axes(x_range=[0, 5, 1], y_range=[0, 1.15, 0.5], x_length=6.8, y_length=4.4,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [1, 2, 3, 4]},
                  y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([-3.0, -0.6, 0])
        xl = MathTex(r"x=\frac{g\mu_BJB}{k_BT}", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.35)
        yl = MathTex(r"M/M_s", font_size=28).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        sat = DashedLine(ax.c2p(0, 1), ax.c2p(5, 1), color=GREY_C, stroke_width=1.5)
        c_half = ax.plot(np.tanh, x_range=[0, 5, 0.01], color=YELLOW, stroke_width=4)
        c_72 = ax.plot(lambda x: BJ(3.5, x), x_range=[0, 5, 0.01], color=ORANGE, stroke_width=4)
        lin = DashedVMobject(ax.plot(lambda x: x, x_range=[0, 1.1, 0.01], color=YELLOW, stroke_width=2.5), num_dashes=12)
        lh = MathTex(r"J=\tfrac12:\ \tanh x", font_size=28, color=YELLOW).next_to(ax.c2p(3.2, np.tanh(3.2)), DOWN, buff=0.25)
        l7 = MathTex(r"J=\tfrac72", font_size=28, color=ORANGE).next_to(ax.c2p(2.0, BJ(3.5, 2.0)), DOWN, buff=0.15)
        ll = Tex("Curie", font_size=26, color=YELLOW).next_to(ax.c2p(1.05, 1.05), LEFT, buff=0.12)
        ex = Dot(ax.c2p(0.90, np.tanh(0.90)), radius=0.09, color=WHITE)
        rt = VGroup(
            MathTex(r"M=n\,g\mu_BJ\,B_J(x)", font_size=36),
            MathTex(r"x\ll1:\ \chi=\frac{C}{T},\quad C=\frac{\mu_0np^2\mu_B^2}{3k_B}", font_size=32, color=YELLOW),
            Tex(r"spin $\tfrac12$, 2 T, 1.5 K:", font_size=28, color=GREY_A),
            MathTex(r"x=0.90,\quad M/M_s=\tanh0.90=0.71", font_size=30),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([3.9, 1.0, 0])
        with self.say("Put such moments in a field. The Zeeman levels fill by Boltzmann, and M equals n g mu B J times "
                      "the Brillouin function, tanh for spin one half. Strong fields or low temperatures saturate it. "
                      "Weak fields give the Curie law, with C equals mu zero n p squared mu B squared over three k B."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(sat), Write(rt[0]), run_time=1.5)
            self.play(Create(c_half), FadeIn(lh), run_time=self.t_left(0.3))
            self.play(Create(c_72), FadeIn(l7), run_time=self.t_left(0.4))
            self.play(Create(lin), FadeIn(ll), Write(rt[1]), run_time=self.t_left())
        with self.say("Spin one half at two tesla and one point five kelvin: x is zero point nine, and M is seventy-one "
                      "percent of saturation, already well off the Curie line."):
            self.play(FadeIn(rt[2]), FadeIn(ex), run_time=self.t_left(0.4))
            self.play(FadeIn(rt[3]), Flash(ex, color=WHITE), run_time=self.t_left())
        self.clear_all()

        # ---- Weiss molecular field: graphical solution m = tanh(m Tc / T)
        T = ValueTracker(1.3)

        def m_s(tr):
            if tr >= 1:
                return 0.0
            return optimize.brentq(lambda m: m - np.tanh(m / tr), 1e-6, 1.0)

        ax = plain_axes([0, 3, 1], [0, 1.25, 0.5], 5.6, 3.8).move_to([-3.6, -0.9, 0])
        xl = MathTex(r"x=\frac{mT_c}{T}", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        yl = MathTex("m", font_size=30).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        th = ax.plot(np.tanh, x_range=[0, 3, 0.01], color=YELLOW, stroke_width=4)
        thl = MathTex(r"\tanh x", font_size=30, color=YELLOW).next_to(ax.c2p(3, np.tanh(3)), DOWN, buff=0.15)
        ln = always_redraw(lambda: ax.plot(lambda x: x * T.get_value(), x_range=[0, min(3, 1.25 / T.get_value()), 0.01],
                                           color=BLUE_C, stroke_width=3))
        lnl = MathTex(r"m=x\,\frac{T}{T_c}", font_size=30, color=BLUE_C).next_to(ax.c2p(0.55, 1.05), LEFT, buff=0.1)

        def sol_dot():
            tv = T.get_value()
            ms = m_s(tv)
            x = ms / tv if tv < 1 else 0
            d = Dot(ax.c2p(min(x, 3), ms), radius=0.1, color=WHITE)
            return d.set_opacity(0) if x > 3 else d

        sol = always_redraw(sol_dot)
        bx = plain_axes([0, 1.3, 0.5], [0, 1.1, 0.5], 4.2, 2.6).move_to([4.3, -1.75, 0])
        bxl = MathTex(r"T/T_c", font_size=26).next_to(bx.x_axis.get_end(), DOWN, buff=0.1)
        byl = MathTex(r"M_s/M_s(0)", font_size=26).next_to(bx.y_axis.get_end(), RIGHT, buff=0.1)
        trs = np.linspace(0.05, 1.3, 160)
        msv = np.array([m_s(t) for t in trs])

        def trace():
            tv = T.get_value()
            sel = trs >= tv - 1e-9
            pts = [bx.c2p(t, m) for t, m in zip(trs[sel], msv[sel])]
            if len(pts) < 2:
                return VMobject()
            return VMobject(color=WHITE, stroke_width=3).set_points_as_corners(pts)

        tr = always_redraw(trace)
        rt = VGroup(
            MathTex(r"B_\text{eff}=B+\lambda\mu_0M,\quad T_c=\lambda C", font_size=34),
            MathTex(r"T>T_c:\ \chi=\frac{C}{T-\Theta}", font_size=34, color=YELLOW),
            MathTex(r"\lambda\mu_0M_s\sim10^3\ \text{T}\ \Rightarrow\ \text{exchange}", font_size=32),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.4, 2.2, 0])
        with self.say("In a ferromagnet the moments order by themselves. Weiss: each moment feels a molecular field "
                      "proportional to the magnetisation, which M must reproduce. For spin one half, m equals tanh of "
                      "m T c over T. The line meets the curve at nonzero m only below T c, equal to lambda C: "
                      "spontaneous magnetisation."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(th), FadeIn(thl), FadeIn(rt[0]), run_time=1.5)
            self.add(ln, sol)
            self.play(FadeIn(lnl), Create(bx), FadeIn(bxl), FadeIn(byl), run_time=1)
            self.add(tr)
            self.play(T.animate.set_value(0.08), run_time=self.t_left(), rate_func=linear)
        with self.say("Above T c the Curie-Weiss law holds, C over T minus Theta. The molecular field comes out near a "
                      "thousand tesla, far too strong for dipoles. Its origin is exchange: Coulomb repulsion plus the "
                      "Pauli principle, the Heisenberg coupling J between neighbouring spins. With J negative, neighbours "
                      "align antiparallel: an antiferromagnet."):
            self.play(FadeIn(rt[1]), T.animate.set_value(0.5), run_time=self.t_left(0.4))
            self.play(FadeIn(rt[2]), T.animate.set_value(0.2), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"dia: $\chi\approx-10^{-5}$; Pauli: $\chi_P=\mu_0\mu_B^2D(E_F)$; both $T$-independent",
             "Diamagnetism and Pauli paramagnetism are small and independent of temperature."),
            (r"Hund's rules give $^{2S+1}L_J$ and $p=g\sqrt{J(J+1)}$; Curie $\chi=C/T$",
             "Hund's rules give the term and the effective moment in Curie's law."),
            (r"Weiss: $T_c=\lambda C$, $\chi=C/(T-\Theta)$; the field is exchange, not dipoles",
             "Weiss gives T c equals lambda C and the Curie-Weiss law; the coupling is exchange."),
        ])


# =========================================================================== c13
class E6Ch13DielectricOptical(ChapterVideo):
    COURSE = "e6"
    CHAPTER = "c13"
    TITLE = "Dielectric and optical properties"

    def construct(self):
        self.intro("Dielektrische und optische Eigenschaften",
                   "How a solid answers an oscillating electric field decides its dielectric constant, its colour "
                   "and how well it reflects.")

        # ---- dielectric function of a damped oscillator
        w0, wp2, gam = 1.0, 1.5, 0.25
        eps = lambda w: 1 + wp2 / (w0 ** 2 - w ** 2 - 1j * gam * w)
        ax = plain_axes([0, 2.2, 0.5], [-3, 7, 2], 7.0, 5.0).move_to([-2.9, -0.5, 0])
        xl = MathTex(r"\omega", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        zero = DashedLine(ax.c2p(0, 1), ax.c2p(2.2, 1), color=GREY_D, stroke_width=1.5)
        one = MathTex("1", font_size=24, color=GREY_B).next_to(ax.c2p(0, 1), LEFT, buff=0.1)
        wt = ValueTracker(0.02)
        re_ = always_redraw(lambda: ax.plot(lambda w: eps(w).real, x_range=[0.0, wt.get_value(), 0.005],
                                            color=YELLOW, stroke_width=4))
        im_ = always_redraw(lambda: ax.plot(lambda w: eps(w).imag, x_range=[0.0, wt.get_value(), 0.005],
                                            color=RED_C, stroke_width=4))
        lre = MathTex(r"\varepsilon'", font_size=32, color=YELLOW).move_to(ax.c2p(0.33, 3.7))
        lim = MathTex(r"\varepsilon''", font_size=32, color=RED_C).move_to(ax.c2p(1.3, 5.6))
        w0l = MathTex(r"\omega_0", font_size=28).next_to(ax.c2p(1, -3), DOWN, buff=0.12)
        absl = Tex("absorption", font_size=26, color=RED_C).move_to(ax.c2p(1.68, 2.4))
        rt = VGroup(
            MathTex(r"\varepsilon(\omega)=\varepsilon'+i\varepsilon''=(n'+i\kappa)^2", font_size=34),
            MathTex(r"R=\frac{(n'-1)^2+\kappa^2}{(n'+1)^2+\kappa^2}", font_size=34),
            MathTex(r"\varepsilon=1+\frac{ne^2}{\varepsilon_0m}\,\frac{1}{\omega_1^2-\omega^2-i\gamma\omega}", font_size=32,
                    color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to([4.0, 1.2, 0])
        rt.scale_to_fit_width(min(rt.width, 6.0)).move_to([4.0, 1.2, 0])
        # schematic staircase of eps'(omega) on a log axis: orientation, ionic, electronic
        def stair(x):
            w = 10.0 ** x
            e = 1 + 3.0 / (1 + (w / 10 ** 2.5) ** 2)
            for w_i, d_i in ((10 ** 5.5, 2.0), (10 ** 8.0, 1.5)):
                e += (d_i * w_i ** 2 / (w_i ** 2 - w ** 2 - 1j * 0.4 * w_i * w)).real
            return e

        sax = plain_axes([0, 10, 1], [-1, 9, 2], 7.0, 4.8).move_to([-2.9, -0.5, 0])
        sxl = MathTex(r"\log\omega", font_size=28).next_to(sax.x_axis.get_end(), DOWN, buff=0.12)
        syl = MathTex(r"\varepsilon'", font_size=30).next_to(sax.y_axis.get_end(), RIGHT, buff=0.12)
        st = sax.plot(stair, x_range=[0, 10, 0.01], color=YELLOW, stroke_width=4)
        mech = VGroup(Tex("orientation", font_size=24).next_to(sax.c2p(1.3, 7.8), UP, buff=0.1),
                      Tex("ionic", font_size=24).next_to(sax.c2p(4.3, 4.9), UP, buff=0.1),
                      Tex("electronic", font_size=24).next_to(sax.c2p(6.4, 3.0), UP, buff=0.1))
        rng = VGroup(*[Tex(t, font_size=22, color=GREY_B).next_to(sax.c2p(x, -1), DOWN, buff=0.1)
                       for t, x in (("microwave", 2.5), ("infrared", 5.5), ("UV", 8.0))])
        with self.say("Everything starts from the dielectric function, epsilon of omega, epsilon prime plus i epsilon "
                      "double prime. Its square root is the complex refractive index, n prime plus i kappa, and that "
                      "fixes absorption and reflectivity."):
            self.play(Write(rt[0]), Create(sax), FadeIn(sxl), FadeIn(syl), run_time=2)
            self.play(FadeIn(rt[1]), run_time=self.t_left())
        with self.say("Three mechanisms polarise a solid: permanent dipoles turning, up to microwaves; ions shifting, in "
                      "the infrared; and electron clouds, up to the ultraviolet. Each drops out above its own "
                      "resonance, so epsilon falls in steps."):
            self.play(Create(st), run_time=self.t_left(0.5), rate_func=linear)
            self.play(FadeIn(mech), FadeIn(rng), run_time=self.t_left())
        self.play(FadeOut(VGroup(sax, sxl, syl, st, mech, rng)), run_time=0.6)
        with self.say("Bound electrons are damped oscillators. Epsilon double prime peaks at the resonance, where light "
                      "is absorbed, and epsilon prime swings through it."):
            self.play(Create(ax), FadeIn(xl), Create(zero), FadeIn(one), FadeIn(rt[2]), run_time=1.5)
            self.add(re_, im_)
            self.play(wt.animate.set_value(2.2), run_time=self.t_left(0.7), rate_func=linear)
            self.play(FadeIn(lre), FadeIn(lim), FadeIn(w0l), FadeIn(absl), run_time=self.t_left())
        self.clear_all()

        # ---- local field and Clausius-Mossotti, krypton
        cc = np.array([-3.6, -0.2, 0])
        dips = VGroup()
        for i in range(-4, 5):
            for j in range(-3, 4):
                p = cc + np.array([0.7 * i, 0.7 * j, 0])
                if np.hypot(i, j) * 0.7 > 1.35:
                    dips.add(Arrow(p + DOWN * 0.2, p + UP * 0.2, buff=0, color=BLUE_B, stroke_width=3,
                                   max_tip_length_to_length_ratio=0.35))
        cav = DashedVMobject(Circle(radius=1.2, color=WHITE).move_to(cc), num_dashes=36)
        atom = Dot(cc, radius=0.14, color=YELLOW)
        surf = VGroup(*[MathTex("+" if np.sin(a) > 0 else "-", font_size=26,
                                color=RED_C if np.sin(a) > 0 else BLUE_C).move_to(cc + 0.95 * np.array([np.cos(a), np.sin(a), 0]))
                        for a in np.linspace(0, 2 * PI, 13)[:-1] if abs(np.sin(a)) > 0.4])
        Earr = Arrow(cc + LEFT * 3.2 + DOWN * 2.3, cc + LEFT * 3.2 + UP * 0.4, buff=0, color=WHITE, stroke_width=4)
        Earl = MathTex(r"\mathbf E", font_size=30).next_to(Earr, RIGHT, buff=0.1).shift(DOWN * 0.8)
        rt = VGroup(
            MathTex(r"E_\text{lok}=E+\frac{P}{3\varepsilon_0}", font_size=38),
            MathTex(r"\frac{\varepsilon-1}{\varepsilon+2}=\frac{n\alpha}{3}", font_size=42, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([3.4, 2.1, 0])
        kr = steps(r"solid Kr: $n=2.23\times10^{28}\ \mathrm{m^{-3}}$,",
                   r"$\alpha=4\pi\cdot2.5\ \text{\AA}^3$, so $n\alpha/3=0.233$",
                   r"$\varepsilon=1.91$, $\ n'=\sqrt\varepsilon=1.38$",
                   r"without local field: $\varepsilon=1.70$",
                   r"(tables give $\alpha/4\pi$ in \AA$^3$)", fs=30, buff=0.25)
        kr[0].set_color(GREY_A)
        kr[3].set_color(GREY_B)
        kr.move_to([3.5, -1.5, 0])
        with self.say("In a dense solid, an atom feels more than the applied field. Cut out a sphere around it: the "
                      "charges on the cavity wall add P over three epsilon zero, the Lorentz local field. That gives "
                      "the Clausius-Mossotti relation, epsilon minus one over epsilon plus two equals n alpha over three."):
            self.play(FadeIn(dips), GrowArrow(Earr), FadeIn(Earl), run_time=1.5)
            self.play(Create(cav), FadeIn(atom), FadeIn(surf), run_time=1.5)
            self.play(Write(rt[0]), run_time=self.t_left(0.5))
            self.play(Write(rt[1]), run_time=self.t_left())
        with self.say("For solid krypton it predicts epsilon equals one point nine one, a refractive index of one point "
                      "three eight. Without the local field, you would get only one point seven. And tabulated "
                      "polarisability volumes must be multiplied by four pi first: the classic mistake."):
            self.play(FadeIn(kr[0]), FadeIn(kr[1]), run_time=self.t_left(0.35))
            self.play(FadeIn(kr[2]), run_time=self.t_left(0.5))
            self.play(FadeIn(kr[3]), run_time=self.t_left(0.5))
            self.play(FadeIn(kr[4]), run_time=self.t_left())
        self.clear_all()

        # ---- ionic crystal: reststrahlen band and LST (ZnSe numbers)
        es, ei, g2 = 8.33, 5.90, 0.03
        epi = lambda x: ei + (es - ei) / (1 - x ** 2 - 1j * g2 * x)      # x = omega / omega_t
        Rf = lambda x: abs((np.sqrt(epi(x)) - 1) / (np.sqrt(epi(x)) + 1)) ** 2
        xlo = np.sqrt(es / ei)
        ax1 = plain_axes([0.6, 1.6, 0.2], [-36, 50, 10], 6.4, 2.9).move_to([-3.2, 1.45, 0])
        ax2 = plain_axes([0.6, 1.6, 0.2], [0, 1.05, 0.5], 6.4, 2.3).move_to([-3.2, -2.05, 0])
        e1 = ax1.plot(lambda x: float(epi(x).real), x_range=[0.6, 1.6, 0.002], color=YELLOW,
                      stroke_width=3.5)
        z1 = DashedLine(ax1.c2p(0.6, 0), ax1.c2p(1.6, 0), color=GREY_C, stroke_width=1.5)
        Rc = ax2.plot(Rf, x_range=[0.6, 1.6, 0.002], color=BLUE_C, stroke_width=3.5)
        band = VGroup(*[Rectangle(width=(a.c2p(xlo, 0) - a.c2p(1, 0))[0], height=h, stroke_width=0, fill_color=RED_E,
                                  fill_opacity=0.35).move_to((a.c2p(1, 0) + a.c2p(xlo, 0)) / 2 + UP * h / 2 + DOWN * d)
                        for a, h, d in ((ax1, 2.9, 1.45), (ax2, 2.3, 0))])
        band[0].move_to([(ax1.c2p(1, 0)[0] + ax1.c2p(xlo, 0)[0]) / 2, ax1.get_center()[1], 0])
        band[1].move_to([(ax2.c2p(1, 0)[0] + ax2.c2p(xlo, 0)[0]) / 2, ax2.get_center()[1], 0])
        l1 = MathTex(r"\varepsilon'", font_size=30, color=YELLOW).next_to(ax1.y_axis.get_end(), RIGHT, buff=0.12)
        l2 = MathTex("R", font_size=30, color=BLUE_C).next_to(ax2.y_axis.get_end(), RIGHT, buff=0.12)
        wtl = MathTex(r"\omega_t", font_size=28).next_to(ax2.c2p(1, 0), DOWN, buff=0.12)
        wll = MathTex(r"\omega_\ell", font_size=28).next_to(ax2.c2p(xlo, 0), DOWN, buff=0.12)
        wax = MathTex(r"\omega", font_size=28).next_to(ax2.x_axis.get_end(), DOWN, buff=0.12)
        rtext = Tex("reststrahlen band", font_size=26, color=RED_B).next_to(band[0], UP, buff=0.05)
        rt = VGroup(
            MathTex(r"\varepsilon(\omega)=\varepsilon_\infty+\frac{\omega_t^2(\varepsilon_\text{st}-\varepsilon_\infty)}"
                    r"{\omega_t^2-\omega^2-i\gamma\omega}", font_size=32),
            MathTex(r"\varepsilon(\omega_\ell)=0\ \Rightarrow\ \frac{\omega_\ell^2}{\omega_t^2}="
                    r"\frac{\varepsilon_\text{st}}{\varepsilon_\infty}", font_size=34, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([3.75, 2.2, 0])
        zn = steps(r"ZnSe: $\omega_t=3.90\times10^{13}\ \mathrm{s^{-1}}$,",
                   r"$\varepsilon_\text{st}=8.33$, $\varepsilon_\infty=5.90$",
                   r"$\omega_\ell=\omega_t\sqrt{8.33/5.90}=4.63\times10^{13}\ \mathrm{s^{-1}}$",
                   r"band: 41 to 48 $\mu$m", fs=28, buff=0.22)
        zn[0].set_color(GREY_A)
        zn[1].set_color(GREY_A)
        zn.move_to([3.75, -1.5, 0])
        with self.say("In ionic crystals light couples to the transverse optical phonon. Epsilon has a pole at omega t "
                      "and crosses zero at omega l. In between it is negative, and the crystal reflects almost all "
                      "light: the reststrahlen band."):
            self.play(Create(ax1), Create(ax2), FadeIn(l1), FadeIn(l2), FadeIn(wax), Create(z1), Write(rt[0]), run_time=1.5)
            self.play(Create(e1), FadeIn(wtl), run_time=self.t_left(0.4))
            self.play(Create(Rc), FadeIn(wll), run_time=self.t_left(0.6))
            self.play(FadeIn(band), FadeIn(rtext), run_time=self.t_left())
        with self.say("Setting epsilon of omega l to zero gives the Lyddane-Sachs-Teller relation: omega l squared over "
                      "omega t squared equals epsilon static over epsilon infinity. For zinc selenide this puts omega l "
                      "at four point six three times ten to the thirteen per second, and the band between forty-one "
                      "and forty-eight micrometres."):
            self.play(Write(rt[1]), run_time=self.t_left(0.3))
            self.play(FadeIn(zn[0]), FadeIn(zn[1]), run_time=self.t_left(0.3))
            self.play(FadeIn(zn[2]), run_time=self.t_left(0.5))
            self.play(FadeIn(zn[3]), run_time=self.t_left())
        self.clear_all()

        # ---- free carriers: plasma edge of potassium
        hwp = 4.39
        gp_ = 0.05
        epm = lambda E: 1 - hwp ** 2 / (E ** 2 + 1j * gp_ * E)
        Rm = lambda E: abs((np.sqrt(epm(E)) - 1) / (np.sqrt(epm(E)) + 1)) ** 2
        ax = Axes(x_range=[0, 8, 2], y_range=[0, 1.05, 0.5], x_length=7.0, y_length=4.2,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [2, 4, 6]},
                  y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([-2.9, -0.7, 0])
        xl = MathTex(r"\hbar\omega\ (\text{eV})", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.4)
        yl = MathTex("R", font_size=30).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        Et = ValueTracker(0.3)
        rc = always_redraw(lambda: ax.plot(Rm, x_range=[0.3, Et.get_value(), 0.005], color=BLUE_C, stroke_width=4))
        wpl = DashedLine(ax.c2p(hwp, 0), ax.c2p(hwp, 1.05), color=YELLOW, stroke_width=2)
        wpt = MathTex(r"\hbar\omega_p=4.4\ \text{eV}", font_size=28, color=YELLOW).next_to(ax.c2p(hwp, 0.75), RIGHT, buff=0.15)
        refl = Tex("reflects", font_size=28).move_to(ax.c2p(2.0, 0.82))
        trans = Tex("transparent", font_size=28).move_to(ax.c2p(6.3, 0.3))
        kl = Tex(r"potassium, free-electron model", font_size=24, color=GREY_B).next_to(ax, UP, buff=0.15)
        rt = VGroup(
            MathTex(r"\varepsilon=\varepsilon_\infty\Big(1-\frac{\omega_p^2}{\omega^2}\Big)", font_size=36),
            MathTex(r"\omega_p=\sqrt{\frac{ne^2}{\varepsilon_0\varepsilon_\infty m^*}}", font_size=36, color=YELLOW),
            Tex(r"K: $n=1.40\times10^{28}\ \mathrm{m^{-3}}$", font_size=28, color=GREY_A),
            Tex(r"$\hbar\omega_p=4.4$ eV, $\lambda_p=282$ nm", font_size=28),
            Tex(r"measured: 3.72 eV", font_size=28, color=GREY_B),
            Tex(r"doped semiconductors: infrared", font_size=28),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([4.4, 0.3, 0])
        with self.say("Free carriers feel no restoring force: epsilon equals epsilon infinity times one minus omega p "
                      "squared over omega squared. Below the plasma frequency epsilon is negative and the metal "
                      "reflects; above it, the metal turns transparent."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(kl), Write(rt[0]), run_time=1.5)
            self.add(rc)
            self.play(FadeIn(rt[1]), Et.animate.set_value(8.0), run_time=self.t_left(0.75), rate_func=linear)
            self.play(Create(wpl), FadeIn(wpt), FadeIn(refl), FadeIn(trans), run_time=self.t_left())
        with self.say("For potassium, omega p comes out at four point four electronvolts, two hundred eighty-two "
                      "nanometres, in the ultraviolet; measured is three point seven two. Doped semiconductors have their "
                      "plasma edge in the infrared, where it measures the effective mass."):
            self.play(FadeIn(rt[2]), FadeIn(rt[3]), run_time=self.t_left(0.45))
            self.play(FadeIn(rt[4]), run_time=self.t_left(0.5))
            self.play(FadeIn(rt[5]), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$\varepsilon=(n'+i\kappa)^2$ fixes absorption and reflectivity",
             "Epsilon equals n prime plus i kappa, squared, and fixes absorption and reflectivity."),
            (r"local field: $\frac{\varepsilon-1}{\varepsilon+2}=\frac{n\alpha}{3}$",
             "In dense solids, use the local field: Clausius-Mossotti."),
            (r"$\omega_\ell^2/\omega_t^2=\varepsilon_\text{st}/\varepsilon_\infty$, reststrahlen band between them",
             "Lyddane-Sachs-Teller, with the reststrahlen band between omega t and omega l."),
            (r"$\omega_p=\sqrt{ne^2/\varepsilon_0\varepsilon_\infty m^*}$: reflect below, transparent above",
             "Metals reflect below the plasma frequency and turn transparent above it."),
        ])
