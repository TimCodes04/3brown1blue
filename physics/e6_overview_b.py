"""E6 Festkoerperphysik in 20 minutes, chapters 6-10 and the summary (free electrons, bands, transport,
semiconductors, superconductivity and magnetism)."""
from scipy import integrate, optimize

from e3_overview_common import *

ELEC = BLUE_C
HOLE = RED_C

# nearly-free-electron model from e6_band_gaps.py (k in pi/a, energies in hbar^2 (pi/a)^2 / 2m)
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


# =========================================================================== 6
class E6C06FreeElectrons(Chapter):
    TITLE = "Free electrons"

    def construct(self):
        self.card(6, "Free electrons", "Freies Elektronengas")
        Ok = np.array([-3.7, -0.5, 0])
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
            Ok + (kf.get_value() + 0.5) * np.array([0.71, 0.71, 0])))
        eqs = VGroup(
            Tex(r"2 electrons per $\mathbf k$ (spin)", font_size=32),
            MathTex(r"k_F=(3\pi^2n)^{1/3},\qquad E_F=\frac{\hbar^2k_F^2}{2m}", font_size=38),
            MathTex(r"v_F=\frac{\hbar k_F}{m},\qquad T_F=\frac{E_F}{k_B}", font_size=38),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to([3.6, 1.4, 0])
        cu = VGroup(
            Tex(r"copper:", font_size=32, color=GREY_B),
            MathTex(r"E_F=7.0\ \text{eV},\quad v_F=1.6\times10^6\ \tfrac{\text{m}}{\text{s}}", font_size=34),
            MathTex(r"T_F=82\,000\ \text{K}", font_size=34),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([3.4, -1.9, 0])
        with self.say("In a metal, the valence electrons move almost freely. Sommerfeld's model: independent electrons "
                      "in a box with periodic boundary conditions. The allowed wave vectors form a grid with spacing "
                      "two pi over L, and each point holds two electrons, spin up and spin down. At zero temperature "
                      "they fill the lowest states: a sphere in k space, the Fermi sphere."):
            self.add(G)
            self.play(Create(kx), Create(ky), FadeIn(kxl), FadeIn(kyl), GrowFromCenter(spb), FadeIn(spl), run_time=1.5)
            self.play(FadeIn(eqs[0]), run_time=1)
            self.add(circ, kfl)
            self.play(kf.animate.set_value(2.25), run_time=self.t_left(), rate_func=linear)
        with self.say("Counting gives k F equals three pi squared n to the one third. For copper: Fermi energy seven "
                      "electronvolts, Fermi velocity one point six million metres per second, Fermi temperature eighty-"
                      "two thousand kelvin. Even at room temperature, the electron gas sits deep in its ground state."):
            self.play(Write(eqs[1]), run_time=2)
            self.play(Write(eqs[2]), run_time=1.5)
            self.play(FadeIn(cu), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()

        # ---- density of states and Fermi-Dirac smearing
        kT = ValueTracker(0.005)
        ax = Axes(x_range=[0, 1.6, 0.5], y_range=[0, 1.45, 0.5], x_length=6.6, y_length=4.2,
                  axis_config={"include_ticks": False}).move_to([-3.2, -0.8, 0])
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
            MathTex(r"D(E)=\frac{1}{2\pi^2}\Big(\frac{2m}{\hbar^2}\Big)^{3/2}\sqrt E", font_size=36),
            MathTex(r"D(E_F)=\frac{3n}{2E_F}", font_size=36),
            Tex(r"2D: constant,\ \ 1D: $\propto1/\sqrt E$", font_size=30, color=GREY_B),
            MathTex(r"f(E)=\frac{1}{e^{(E-\mu)/k_BT}+1}", font_size=36, color=YELLOW),
            Tex(r"excited: a fraction $\sim T/T_F$\\ (Cu, 300 K: 0.4\,\%)", font_size=32),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([3.7, 0.0, 0])
        with self.say("The density of states per volume grows like the square root of E in three dimensions. In two "
                      "dimensions it is constant, in one it falls like one over root E. At finite temperature the "
                      "Fermi-Dirac distribution smears the edge over a few k B T. Only electrons within about k B T "
                      "of the Fermi energy can be excited, because every state below is full. That is a fraction T "
                      "over T F, less than one percent at room temperature."):
            self.play(Create(ax), FadeIn(El), FadeIn(Dl), Create(D), FadeIn(rt[0]), run_time=1.5)
            self.add(fill)
            self.play(FadeIn(fill), Create(EF), FadeIn(EFl), FadeIn(rt[1]), FadeIn(rt[2]), run_time=1.5)
            self.add(fcurve, Tl)
            self.play(FadeIn(fl), FadeIn(rt[3]), run_time=1)
            self.play(kT.animate.set_value(0.08), run_time=self.t_left(0.5))
            self.play(FadeIn(rt[4]), kT.animate.set_value(0.03), run_time=self.t_left())
        self.clear_all()

        # ---- electronic heat capacity, C/T against T^2
        ax = Axes(x_range=[0, 10, 2], y_range=[0, 2.4, 1], x_length=6.0, y_length=4.0,
                  axis_config={"include_ticks": False}).move_to([-3.3, -0.8, 0])
        xl = MathTex(r"T^2", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        yl = MathTex(r"C/T", font_size=30).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        gam, beta = 0.7, 0.15
        line = ax.plot(lambda x: gam + beta * x, x_range=[0, 10], color=YELLOW, stroke_width=3)
        rng = np.random.default_rng(3)
        xs = np.linspace(0.6, 9.4, 12)
        pts = VGroup(*[Dot(ax.c2p(x, gam + beta * x + rng.normal(0, 0.04)), radius=0.07) for x in xs])
        gl = MathTex(r"\gamma", font_size=34, color=BLUE_C).next_to(ax.c2p(0, gam), LEFT, buff=0.12)
        gd = Dot(ax.c2p(0, gam), color=BLUE_C, radius=0.1)
        tri = VGroup(DashedLine(ax.c2p(5, gam + 5 * beta), ax.c2p(8, gam + 5 * beta), color=RED_C),
                     DashedLine(ax.c2p(8, gam + 5 * beta), ax.c2p(8, gam + 8 * beta), color=RED_C))
        bl = MathTex(r"\beta", font_size=34, color=RED_C).next_to(tri[1], RIGHT, buff=0.1)
        rt = VGroup(
            MathTex(r"C_\text{el}=\frac{\pi^2}{3}\,D(E_F)\,k_B^2\,T=\gamma\,T", font_size=40),
            MathTex(r"\frac{C}{T}=\gamma+\beta\,T^2", font_size=40, color=YELLOW),
            Tex(r"$\gamma$: electrons, $D(E_F)$\\ $\beta$: phonons, $\Theta$", font_size=34),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.55).move_to([3.6, 0.3, 0])
        # only a shell of width ~k_B T around E_F can take up energy
        fax = Axes(x_range=[0, 2, 1], y_range=[0, 1.25, 1], x_length=5.6, y_length=3.2,
                   axis_config={"include_ticks": False}).move_to([-3.4, -0.6, 0])
        fcv = fax.plot(lambda e: 1 / (np.exp((e - 1) / 0.05) + 1), x_range=[0, 2, 0.005], color=YELLOW, stroke_width=4)
        fll = MathTex("f(E)", font_size=30, color=YELLOW).next_to(fax.y_axis.get_end(), RIGHT, buff=0.12)
        fel = MathTex("E_F", font_size=30).next_to(fax.c2p(1, 0), DOWN, buff=0.15)
        strip = Rectangle(width=fax.c2p(1.15, 0)[0] - fax.c2p(0.85, 0)[0], height=fax.c2p(0, 1.1)[1] - fax.c2p(0, 0)[1],
                          stroke_width=0, fill_color=RED_C, fill_opacity=0.35).move_to(fax.c2p(1, 0.55))
        sl = MathTex(r"\sim k_BT", font_size=30, color=RED_C).next_to(strip, UP, buff=0.1)
        with self.say("This is why electrons barely add to the heat capacity. Each of the few excited electrons takes "
                      "about k B T, so C el equals pi squared over three, D of E F, k B squared T: linear in T. Plot C "
                      "over T against T squared. The intercept gamma measures the density of states at the Fermi "
                      "energy, the slope the Debye temperature."):
            self.play(Write(rt[0]), Create(fax), FadeIn(fll), FadeIn(fel), Create(fcv), run_time=2.5)
            self.play(FadeIn(strip), FadeIn(sl), run_time=1)
            self.wait(self.t_left(0.3))
            self.play(FadeOut(VGroup(fax, fll, fel, fcv, strip, sl)), run_time=0.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(rt[1]), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(p, scale=0.5) for p in pts], lag_ratio=0.1), run_time=1.5)
            self.play(Create(line), run_time=1)
            self.play(FadeIn(gd), FadeIn(gl), Create(tri), FadeIn(bl), FadeIn(rt[2]), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()


# =========================================================================== 7
class E6C07Bands(Chapter):
    TITLE = "Bloch electrons and bands"

    def construct(self):
        self.card(7, "Bloch electrons and bands", r"Elektronen im periodischen Potential")
        # ---- Bloch function = periodic part times plane wave
        xr = [0, 8, 0.01]
        k = 2 * PI / 5.3
        u = lambda x: 0.35 + 0.65 * np.exp(-((x - np.round(x)) ** 2) / 0.04)
        axs = [Axes(x_range=[0, 8, 1], y_range=[-1.1, 1.1, 1], x_length=7.6, y_length=1.5,
                    axis_config={"include_ticks": False, "stroke_opacity": 0.4}).move_to([-2.6, y, 0])
               for y in (1.9, 0.0, -2.1)]
        cu = axs[0].plot(u, x_range=xr, color=GREEN_C, stroke_width=3)
        cw = axs[1].plot(lambda x: np.cos(k * x), x_range=xr, color=BLUE_C, stroke_width=3)
        cp = axs[2].plot(lambda x: u(x) * np.cos(k * x), x_range=xr, color=YELLOW, stroke_width=3)
        env = DashedVMobject(axs[2].plot(lambda x: np.cos(k * x), x_range=xr, color=BLUE_C, stroke_width=1.5),
                             num_dashes=60)
        ions = VGroup(*[Dot(axs[2].c2p(i, -1.25), radius=0.09, color=GREY_A) for i in range(0, 9)])
        labs = VGroup(MathTex(r"u_{\mathbf k}(\mathbf r)", font_size=32, color=GREEN_C).next_to(axs[0], RIGHT, buff=0.2),
                      MathTex(r"e^{i\mathbf k\cdot\mathbf r}", font_size=32, color=BLUE_C).next_to(axs[1], RIGHT, buff=0.2),
                      MathTex(r"\psi_{\mathbf k}(\mathbf r)", font_size=32, color=YELLOW).next_to(axs[2], RIGHT, buff=0.2))
        times = MathTex(r"\times", font_size=40).move_to([-2.6, 0.95, 0])
        eqs = MathTex(r"=", font_size=40).move_to([-2.6, -1.05, 0])
        rt = VGroup(
            MathTex(r"\psi_{\mathbf k}=u_{\mathbf k}(\mathbf r)\,e^{i\mathbf k\cdot\mathbf r}", font_size=36),
            MathTex(r"u_{\mathbf k}(\mathbf r+\mathbf R)=u_{\mathbf k}(\mathbf r)", font_size=32),
            MathTex(r"E(\mathbf k+\mathbf G)=E(\mathbf k)", font_size=32, color=YELLOW),
            Tex(r"$2N$ states per band", font_size=32, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([5.0, 0.1, 0])
        with self.say("Now switch on the periodic potential. Bloch's theorem: the eigenstates are still plane waves, "
                      "modulated by a function u with the period of the lattice. Psi equals u of r, times e to the i k "
                      "r, with crystal momentum h bar k. Since k and k plus G label the same state, every band fits "
                      "into the first zone, and each holds two N states: two electrons per primitive cell."):
            self.play(FadeIn(ions), Create(cu), FadeIn(labs[0]), run_time=1.5)
            self.play(FadeIn(times), Create(cw), FadeIn(labs[1]), run_time=1.5)
            self.play(FadeIn(eqs), Create(env), Create(cp), FadeIn(labs[2]), run_time=2)
            self.play(FadeIn(rt[0]), FadeIn(rt[1]), run_time=self.t_left(0.4))
            self.play(FadeIn(rt[2]), run_time=self.t_left(0.4))
            self.play(FadeIn(rt[3]), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()

        # ---- nearly free electrons: gaps open, fold into the first zone
        ax = Axes(x_range=[-3, 3, 1], y_range=[0, 10, 2], x_length=9.0, y_length=5.4,
                  axis_config={"include_ticks": False}).move_to([-1.9, -0.55, 0])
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
            Tex(r"Bragg reflection at $k=n\pi/a$:\\ two standing waves", font_size=30),
            MathTex(r"E_g=2|\tilde V_{\mathbf G}|", font_size=42, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([5.0, 1.6, 0])
        with self.say("If the potential is weak, start from the free parabola. At the zone boundary the electron wave "
                      "is Bragg reflected. The two standing waves put their charge either on the ions or between them, "
                      "and their energies split by twice the Fourier coefficient of the potential: E g equals two V G."):
            self.play(Create(ax), FadeIn(kl), FadeIn(el), Create(free), Create(zones), run_time=1.5)
            self.add(curves)
            self.play(lam.animate.set_value(1.0), FadeIn(rt[0]), run_time=self.t_left(0.6))
            self.play(FadeIn(rt[1]), run_time=self.t_left())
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
        rz = Tex("reduced zone scheme", font_size=32, color=GREY_B).move_to([5.0, -0.6, 0])
        with self.say("The parabola breaks into bands separated by gaps. Shift every piece by a multiple of two pi over "
                      "a, and all of them land in the first zone: the reduced zone scheme you draw in the exam."):
            self.play(FadeOut(free), FadeOut(zones[0]), FadeOut(zones[1]), FadeOut(zones[4]), FadeOut(zones[5]),
                      FadeIn(rz), run_time=1)
            self.play(*anims, run_time=2.5)
            self.play(FadeIn(shades), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()

        # ---- tight binding: an atomic level spreads into a band
        beta = ValueTracker(0.0)
        ax = Axes(x_range=[-1, 1, 0.5], y_range=[-1.3, 1.3, 1], x_length=5.4, y_length=3.6,
                  axis_config={"include_ticks": False}).move_to([-3.6, 0.2, 0])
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
        ).arrange(DOWN, buff=0.3).move_to([2.0, 2.95, 0])
        tbe.scale_to_fit_width(min(tbe.width, 9.0))
        tbe.move_to([2.2, 2.95, 0])
        # band filling panels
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
        with self.say("The opposite limit starts from atoms. Brought together, each atomic level spreads into a band "
                      "through the overlap of neighbouring orbitals. For s states on a simple cubic lattice, E equals E"
                      " i minus alpha minus two beta times the sum of the cosines: a band of width twelve beta. Small "
                      "overlap means a narrow band and a heavy effective mass."):
            self.play(Create(ax), FadeIn(kl), FadeIn(el), FadeIn(atl), run_time=1)
            self.add(tb, wid)
            self.play(Write(tbe[0]), beta.animate.set_value(0.5), FadeOut(atl), run_time=self.t_left(0.6))
            self.play(FadeIn(wl), FadeIn(tbe[1]), run_time=self.t_left())
        with self.say("Now count. Each band holds two electrons per primitive cell. An odd number of valence electrons "
                      "leaves a band half full: a metal, like sodium. An even number can fill bands exactly: an "
                      "insulator if the gap is large, like diamond, a semiconductor if it is small, like silicon. "
                      "Overlapping bands, as in magnesium, give a metal anyway, or a semimetal like bismuth."):
            for g in pan:
                self.play(FadeIn(g, shift=UP * 0.2), run_time=self.t_left(0.22))
            self.play(Create(ef), FadeIn(efl), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()


# =========================================================================== 8
class E6C08Transport(Chapter):
    TITLE = "Electrons in fields"

    def construct(self):
        self.card(8, "Electrons in fields", r"Elektronische Transporteigenschaften")
        # ---- semiclassical motion through a cosine band
        ax = Axes(x_range=[-1, 1, 0.5], y_range=[-1.2, 1.2, 1], x_length=6.0, y_length=3.4,
                  axis_config={"include_ticks": False}).move_to([-3.4, 1.0, 0])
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
        # real space: x(t) = (E(k) - E(k0)) / F, drawn on a line
        rl = NumberLine(x_range=[-0.2, 2.2, 1], length=6.0, include_ticks=False, color=GREY_C).move_to([-3.4, -1.95, 0])
        rlab = Tex("position in real space", font_size=26, color=GREY_B).next_to(rl, DOWN, buff=0.15)
        rdot = always_redraw(lambda: Dot(rl.n2p(Ek(kw()) + 1), radius=0.12, color=YELLOW))
        rt = VGroup(
            MathTex(r"\mathbf v=\frac1\hbar\nabla_{\mathbf k}E(\mathbf k)", font_size=38),
            MathTex(r"\hbar\dot{\mathbf k}=\mathbf F=-e(\boldsymbol{\mathcal E}+\mathbf v\times\mathbf B)", font_size=36),
            MathTex(r"\Big(\frac1{m^*}\Big)_{ij}=\frac{1}{\hbar^2}\frac{\partial^2E}{\partial k_i\partial k_j}", font_size=36),
            MathTex(r"T_B=\frac{h}{a\,e\,\mathcal E}", font_size=36, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38).move_to([3.7, 0.9, 0])
        with self.say("How does a Bloch electron respond to a field? As a wave packet, it moves with the group "
                      "velocity, one over h bar d E by d k, and an external force changes its crystal momentum: h bar k"
                      " dot equals F. At the bottom of the band it accelerates like a free particle, with an effective "
                      "mass set by the curvature of the band."):
            self.play(Create(ax), FadeIn(kl), FadeIn(el), Create(low), Create(high), run_time=1.5)
            self.play(FadeIn(rt[0]), FadeIn(dot), FadeIn(varr), run_time=1.5)
            self.play(FadeIn(rt[1]), Create(rl), FadeIn(rlab), FadeIn(rdot), run_time=1.5)
            self.play(FadeIn(rt[2]), FadeIn(lm), kk.animate.set_value(0.35), run_time=self.t_left(), rate_func=linear)
        with self.say("Past the inflection point the mass turns negative and the electron slows down. At the zone "
                      "boundary it is Bragg reflected. A constant field would make it oscillate, a Bloch oscillation, "
                      "but scattering stops it long before. A full band carries no current, and an almost full one acts"
                      " like a few holes with positive charge and mass."):
            self.play(FadeIn(hm), kk.animate.set_value(0.35 + 0.55 * self.t_left()), run_time=self.t_left(0.55),
                      rate_func=linear)
            self.play(FadeIn(rt[3]), kk.animate.set_value(kk.get_value() + 0.5 * self.t_left()), run_time=self.t_left(),
                      rate_func=linear)
        self.clear_all()

        # ---- Drude in the Sommerfeld picture: shifted Fermi sphere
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
        with self.say("With scattering, the field shifts the Fermi sphere by a small delta k, e E tau over h bar, and "
                      "it stays there. That gives Drude's formula: sigma equals n e squared tau over m star. But only "
                      "electrons at the Fermi surface, in this thin crescent, can scatter. So tau is taken at the Fermi"
                      " energy, and the mean free path is v F tau."):
            self.play(Create(c0), FadeIn(fld), FadeIn(fll), run_time=1)
            self.play(TransformFromCopy(c0, c1), GrowArrow(dk), FadeIn(dkl), run_time=1.5)
            self.play(Write(rt[0]), run_time=2)
            self.play(FadeIn(cres), FadeIn(rt[1]), run_time=self.t_left())

        def bg(tr):
            if tr <= 0:
                return 0.0
            f = lambda x: x ** 5 / (np.expm1(x) * -np.expm1(-x))
            return tr ** 5 * integrate.quad(f, 1e-9, 1 / tr, limit=200)[0]

        ax = Axes(x_range=[0, 1.2, 0.5], y_range=[0, 0.42, 0.1], x_length=5.6, y_length=3.0,
                  axis_config={"include_ticks": False}).move_to([3.6, -1.6, 0])
        xl = MathTex(r"T/\Theta", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        yl = MathTex(r"\varrho", font_size=30).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        curves = VGroup(*[ax.plot(lambda t, r0=r0: r0 + bg(t), x_range=[0.005, 1.2, 0.01], color=c, stroke_width=3)
                          for r0, c in [(0.0, BLUE_C), (0.05, GREEN_C), (0.1, ORANGE)]])
        res = MathTex(r"\varrho_0", font_size=28).next_to(ax.c2p(0, 0.1), LEFT, buff=0.1)
        mat = MathTex(r"\varrho(T)=\varrho_0+\varrho_\text{ph}(T)", font_size=34).next_to(ax, UP, buff=0.15)
        t5 = MathTex(r"\varrho_\text{ph}\propto T^5\ (T\ll\Theta),\quad\propto T\ (T\gtrsim\Theta)", font_size=30,
                     color=GREY_B).next_to(mat, UP, buff=0.2)
        tl = VGroup()
        with self.say("Resistivities add, by Matthiessen's rule: a constant residual part from defects, plus a phonon "
                      "part that grows like T to the fifth at low temperature and linearly above Theta."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(mat), run_time=1)
            self.play(LaggedStart(*[Create(c) for c in curves], lag_ratio=0.3), run_time=2)
            self.play(FadeIn(res), FadeIn(t5), FadeIn(tl), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()

        # ---- Hall effect and Wiedemann-Franz
        slab = Rectangle(width=6.4, height=2.6, color=GREY_B, fill_color=GREY_E, fill_opacity=0.5).move_to([-3.3, 0.6, 0])
        bsym = VGroup(*[VGroup(Circle(radius=0.12, color=GREY_B, stroke_width=2), Dot(radius=0.035, color=GREY_B))
                        .move_to([-6.0 + 1.1 * i, 0.6 + 0.85 * j, 0]) for i in range(6) for j in (-1, 0, 1)])
        bl = MathTex(r"\mathbf B\ \text{(out of the page)}", font_size=28, color=GREY_B).next_to(slab, UP, buff=0.55)
        jarr = Arrow([-6.6, -1.2, 0], [-4.2, -1.2, 0], buff=0, color=WHITE, stroke_width=4)
        jl = MathTex(r"\mathbf j_x", font_size=30).next_to(jarr, RIGHT, buff=0.1)
        tt = ValueTracker(0)
        starts = [(-0.3 - 0.9 * i, 0.6 + 0.55 * ((i * 7) % 5 - 2) / 2) for i in range(7)]

        def electrons():
            g = VGroup()
            s = tt.get_value()
            for x0, y0 in starts:
                x = x0 - 1.6 * s
                y = max(y0 - 1.3 * s, -0.6)
                if x < -6.4:
                    x = -6.4 + ((x + 6.4) % 6.0)
                g.add(Dot([x, y, 0], radius=0.09, color=ELEC))
            return g

        E = always_redraw(electrons)
        minus = VGroup(*[MathTex("-", font_size=36, color=ELEC).move_to([-6.1 + 0.9 * i, -0.95, 0]) for i in range(7)])
        plus = VGroup(*[MathTex("+", font_size=32, color=RED_C).move_to([-6.1 + 0.9 * i, 2.15, 0]) for i in range(7)])
        uh = DoubleArrow([-0.3, -0.7, 0], [-0.3, 1.9, 0], buff=0, color=YELLOW, stroke_width=3)
        uhl = MathTex(r"U_H", font_size=32, color=YELLOW).next_to(uh, RIGHT, buff=0.1)
        rt = VGroup(
            MathTex(r"R_H=\frac{\mathcal E_y}{j_xB}=-\frac{1}{ne}", font_size=40, color=YELLOW),
            MathTex(r"U_H=R_H\,\frac{IB}{d}", font_size=36),
            Tex(r"$R_H>0$: holes", font_size=32),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.8, 1.3, 0])
        wf = VGroup(
            MathTex(r"\frac{\Lambda}{\sigma}=L\,T,\qquad L=\frac{\pi^2}{3}\Big(\frac{k_B}{e}\Big)^2", font_size=38),
            MathTex(r"=2.44\times10^{-8}\ \mathrm{W\,\Omega\,K^{-2}}", font_size=36),
        ).arrange(DOWN, aligned_edge=RIGHT, buff=0.2).move_to([2.6, -2.5, 0])
        wfl = Tex("Wiedemann--Franz", font_size=30, color=GREY_B).next_to(wf, LEFT, buff=0.4).shift(UP * 0.25)
        with self.say("Two measurements every exam asks about. In a magnetic field the Lorentz force pushes the "
                      "carriers sideways, until the Hall field balances it. The Hall coefficient, minus one over n e, "
                      "contains neither tau nor the mass: its sign gives the carrier type, its size the density."):
            self.play(FadeIn(slab), FadeIn(bsym), FadeIn(bl), GrowArrow(jarr), FadeIn(jl), run_time=1.2)
            self.add(E)
            self.play(tt.animate.set_value(1.2), run_time=self.t_left(0.45), rate_func=linear)
            self.play(FadeIn(minus), FadeIn(plus), GrowFromCenter(uh), FadeIn(uhl), Write(rt[0]),
                      tt.animate.set_value(2.0), run_time=self.t_left(0.6), rate_func=linear)
            self.play(FadeIn(rt[1]), FadeIn(rt[2]), tt.animate.set_value(2.6), run_time=self.t_left(), rate_func=linear)
        with self.say("Since the same electrons carry heat, thermal and electrical conductivity have a universal ratio:"
                      " Lambda over sigma equals L T, with the Lorenz number two point four four times ten to the minus"
                      " eight watt ohm per kelvin squared. That is the Wiedemann-Franz law."):
            self.play(Write(wf), FadeIn(wfl), tt.animate.set_value(2.9), run_time=2.5, rate_func=linear)
            self.play(tt.animate.set_value(3.2), run_time=self.t_left(), rate_func=linear)
        self.clear_all()


# =========================================================================== 9
class E6C09Semiconductors(Chapter):
    TITLE = "Semiconductors"

    def construct(self):
        self.card(9, "Semiconductors", "Halbleiter")
        # ---- direct vs indirect gap
        def panel(cx, name, cb, ann, kr):
            ax = Axes(x_range=[-1, 1, 0.5], y_range=[-1.4, 2.6, 1], x_length=4.6, y_length=4.4,
                      axis_config={"include_ticks": False}).move_to([cx, -0.6, 0])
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
        with self.say("A semiconductor is an insulator with a small gap: silicon one point one two electronvolts, "
                      "germanium zero point six six, gallium arsenide one point four two. Gallium arsenide has a direct"
                      " gap: the conduction band minimum sits right above the valence band maximum, and a photon alone "
                      "lifts an electron across. In silicon and germanium the minimum lies at another k, and a phonon "
                      "must supply the crystal momentum."):
            self.play(FadeIn(gA), run_time=1.2)
            self.play(GrowArrow(ph1), FadeIn(p1l), run_time=1)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(gB), FadeIn(ge), run_time=1.2)
            self.play(GrowArrow(ph2), FadeIn(p2l), run_time=1)
            self.play(GrowArrow(pn2), FadeIn(pnl), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()

        # ---- carrier statistics: D(E) f(E)
        EFt = ValueTracker(0.5)
        kT = 0.11
        ax = Axes(x_range=[0, 3.2, 1], y_range=[-0.55, 1.55, 0.5], x_length=4.6, y_length=6.0,
                  axis_config={"include_ticks": False}).move_to([-3.9, -0.3, 0])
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
            MathTex(r"\text{Si, 300 K: } n_i=1.1\times10^{16}\ \text{m}^{-3}", font_size=32, color=GREY_B),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to([3.2, 0.3, 0])
        with self.say("How many carriers are there? Multiply the density of states at each band edge by the Fermi "
                      "function. Far from the Fermi level the tails are Boltzmann factors: n equals N L e to the minus "
                      "E L minus E F over k B T, and likewise for p."):
            self.play(Create(ax), FadeIn(el), Create(cb), Create(vb), FadeIn(lab[:2]), FadeIn(note), run_time=1.5)
            self.add(nf, pf, efl, eft)
            self.play(FadeIn(lab[2:]), run_time=1)
            self.play(Write(rt[0]), run_time=self.t_left(0.5))
            self.play(Write(rt[1]), run_time=self.t_left())
        with self.say("Their product is independent of the Fermi level: n p equals n i squared, the law of mass action."
                      " Raise the Fermi level, and the electrons gain what the holes lose. In pure silicon at room "
                      "temperature, n i is about ten to the sixteen per cubic metre."):
            self.play(Write(rt[2]), run_time=2)
            self.play(EFt.animate.set_value(0.66), run_time=self.t_left(0.6))
            self.play(FadeIn(rt[3]), EFt.animate.set_value(0.6), run_time=self.t_left())
        self.clear_all()

        # ---- doping: n(T) of n-type silicon from charge neutrality (model numbers)
        kB = 8.617e-5
        Eg, Ed, nD = 1.12, 0.045, 1e22

        def n_of_T(T):
            NL = 2.8e25 * (T / 300) ** 1.5
            NV = 1.0e25 * (T / 300) ** 1.5
            kt = kB * T

            def neutral(x):          # x = E_F - E_V
                n = NL * np.exp(-(Eg - x) / kt)
                p = NV * np.exp(-x / kt)
                nDp = nD / (1 + 2 * np.exp((x - (Eg - Ed)) / kt))
                return np.log(n) - np.log(p + nDp)

            x = optimize.brentq(neutral, 1e-4, Eg - 1e-4)
            return NL * np.exp(-(Eg - x) / kt)

        invT = np.linspace(0.6, 30.0, 200)          # 1000/T
        logn = np.array([np.log10(n_of_T(1000 / u)) for u in invT])
        ax = Axes(x_range=[0, 31, 5], y_range=[logn.min() - 0.4, logn.max() + 0.4, 1], x_length=6.4, y_length=4.4,
                  axis_config={"include_ticks": False}).move_to([-3.2, -0.9, 0])
        xl = MathTex(r"1/T", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        yl = MathTex(r"\ln n", font_size=30).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        curve = VMobject(color=YELLOW, stroke_width=4).set_points_smoothly([ax.c2p(u, v) for u, v in zip(invT, logn)])
        nd = DashedLine(ax.c2p(0, 22), ax.c2p(31, 22), color=GREY_B)
        ndl = MathTex(r"n=n_D", font_size=28, color=GREY_B).next_to(ax.c2p(12, 22), UP, buff=0.08)
        y_int = min(22.7, logn.max() - 0.1)
        hi = np.where(logn > 22.05)[0]
        u_int = np.interp(-y_int, -logn[hi], invT[hi])
        r1 = Tex(r"intrinsic,\\ slope $E_g/2$", font_size=26).next_to(ax.c2p(u_int, y_int), RIGHT, buff=0.3)
        r3 = Tex(r"freeze-out,\\ slope $E_d/2$", font_size=26).next_to(ax.c2p(24, np.interp(24, invT, logn)), DOWN,
                                                                       buff=0.3).shift(LEFT * 0.6)
        rt = VGroup(
            MathTex(r"E_d=13.6\ \text{eV}\cdot\frac{m^*/m}{\varepsilon_r^2}", font_size=38),
            Tex(r"Si: model 30 meV, P measured 45 meV", font_size=30, color=GREY_B),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.4, 1.9, 0])
        sk = Tex(r"(n-Si, $n_D=10^{22}\,\mathrm m^{-3}$, model)", font_size=24, color=GREY_B).next_to(ax, DOWN, buff=0.1)
        # hydrogen-like donor: P+ core in the Si lattice, electron on a large orbit
        c0 = np.array([-3.2, -0.9, 0])
        si = VGroup(*[Dot(c0 + 0.75 * np.array([i, j, 0]), radius=0.07, color=GREY_B)
                      for i in range(-3, 4) for j in range(-3, 4) if (i, j) != (0, 0)])
        pp = VGroup(Circle(radius=0.22, color=RED_C, fill_opacity=0.85, stroke_width=2).move_to(c0),
                    MathTex(r"\text{P}^+", font_size=24).move_to(c0))
        orb = DashedVMobject(Circle(radius=1.75, color=BLUE_C, stroke_width=2).move_to(c0), num_dashes=40)
        el = Dot(c0 + RIGHT * 1.75, radius=0.11, color=BLUE_C)
        with self.say("A phosphorus atom in silicon has one electron too many, bound like in hydrogen, but with the "
                      "effective mass and screened by epsilon r: E d equals thirteen point six electronvolts times m "
                      "star over m, over epsilon r squared, tens of millielectronvolts. Plot ln n against one over T: "
                      "freeze-out onto the donors at low temperature, n equal to the donor density in the middle, and "
                      "intrinsic carriers at high temperature, with slope E g over two."):
            self.play(Write(rt[0]), FadeIn(si), FadeIn(pp), run_time=2)
            self.play(FadeIn(rt[1]), Create(orb), FadeIn(el), run_time=1)
            self.play(Rotate(el, angle=2 * PI, about_point=c0), run_time=self.t_left(0.35), rate_func=linear)
            self.play(FadeOut(VGroup(si, pp, orb, el)), run_time=0.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(sk), run_time=1)
            self.play(Create(curve), run_time=self.t_left(0.5))
            self.play(FadeIn(r3), Create(nd), FadeIn(ndl), run_time=self.t_left(0.5))
            self.play(FadeIn(r1), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()

        # ---- p-n junction: band bending and diode characteristic
        U = ValueTracker(0.0)
        Eg_d, VD = 1.6, 1.1
        xp, xn = -1.0, 0.8            # depletion edges (screen units relative to x0)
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

        B = always_redraw(bandsd)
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
        efl = MathTex("E_F", font_size=28, color=YELLOW).move_to([x0 + 3.55, edge(3.2, True) - 0.25, 0])
        ref = always_redraw(lambda: DashedLine([x0 + xp, edge(-3.4, True), 0], [x0 + 3.2, edge(-3.4, True), 0],
                                               color=GREY_B, stroke_width=1.5))
        vdarr = always_redraw(lambda: DoubleArrow([x0 + 2.3, edge(3.2, True), 0], [x0 + 2.3, edge(-3.4, True), 0], buff=0,
                                                  color=WHITE, stroke_width=2.5, tip_length=0.14))
        vdl = always_redraw(lambda: MathTex(r"e(V_D-U)", font_size=28).next_to(
            [x0 + 2.3, (edge(3.2, True) + edge(-3.4, True)) / 2, 0], RIGHT, buff=0.1))
        ax = Axes(x_range=[-3, 2.2, 1], y_range=[-1, 7, 2], x_length=4.2, y_length=3.0,
                  axis_config={"include_ticks": False}).move_to([4.4, -1.9, 0])
        iv = ax.plot(lambda u: np.expm1(u), x_range=[-3, np.log(8), 0.01], color=YELLOW, stroke_width=3)
        ivd = always_redraw(lambda: Dot(ax.c2p(U.get_value() * 1.8, np.expm1(U.get_value() * 1.8)), radius=0.08))
        ul = MathTex("U", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.1)
        jl = MathTex("j", font_size=28).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        rt = VGroup(
            MathTex(r"eV_D=k_BT\,\ln\frac{n_An_D}{n_i^2}", font_size=36),
            MathTex(r"j=j_s\big(e^{eU/k_BT}-1\big)", font_size=36, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([4.2, 1.9, 0])
        with self.say("Finally, join p and n material. Carriers diffuse across and recombine, leaving a depletion zone "
                      "of charged dopants. Its field bends the bands until the Fermi level is flat, with the built-in "
                      "voltage e V D equals k B T ln n A n D over n i squared."):
            self.play(FadeIn(dep), FadeIn(depl), FadeIn(pl), FadeIn(nl), run_time=1)
            self.add(B)
            self.play(Create(B), run_time=1.5)
            self.add(efflat, ref, vdarr, vdl)
            self.play(FadeIn(efl), Write(rt[0]), run_time=self.t_left())
        with self.say("A forward voltage lowers the barrier, and the diffusion current grows exponentially. A reverse "
                      "voltage leaves only the small generation current. The diode characteristic: j equals j s times e"
                      " to the e U over k B T, minus one."):
            self.play(Create(ax), FadeIn(ul), FadeIn(jl), Create(iv), FadeIn(ivd), FadeOut(efl), Write(rt[1]), run_time=2)
            self.play(U.animate.set_value(0.55), run_time=self.t_left(0.45))
            self.play(U.animate.set_value(-0.9), run_time=self.t_left(0.7))
            self.play(U.animate.set_value(0.0), run_time=self.t_left())
        self.clear_all()


# =========================================================================== 10
class E6C10Superconductivity(Chapter):
    TITLE = "Superconductivity and magnetism"

    def construct(self):
        self.card(10, "Superconductivity and magnetism", "Supraleitung und Magnetismus")
        # ---- Meissner effect: field lines expelled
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
        Tl = MathTex(r"T>T_c", font_size=36).move_to([-3.4, 3.5, 0])
        Tl2 = MathTex(r"T<T_c", font_size=36, color=TEAL_C).move_to(Tl)
        rt = VGroup(
            MathTex(r"\varrho=0,\qquad \chi=-1", font_size=40, color=YELLOW),
            MathTex(r"B_c(T)=B_c(0)\Big[1-\Big(\frac{T}{T_c}\Big)^2\Big]", font_size=36),
            MathTex(r"B(x)=B_0\,e^{-x/\lambda_L},\quad \lambda_L=\sqrt{\frac{m}{\mu_0n_se^2}}", font_size=34),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to([3.6, 1.6, 0])
        bax = Axes(x_range=[0, 4, 1], y_range=[0, 1.1, 0.5], x_length=4.0, y_length=1.9,
                   axis_config={"include_ticks": False}).move_to([3.6, -2.1, 0])
        bcur = bax.plot(lambda x: np.exp(-x), x_range=[0, 4, 0.02], color=BLUE_B, stroke_width=3)
        lamd = DashedLine(bax.c2p(1, 0), bax.c2p(1, np.exp(-1)), color=GREY_B)
        lamdl = MathTex(r"\lambda_L", font_size=28).next_to(bax.c2p(1, 0), DOWN, buff=0.1)
        bxl = MathTex("x", font_size=28).next_to(bax.x_axis.get_end(), DOWN, buff=0.1)
        byl = MathTex("B", font_size=28).next_to(bax.y_axis.get_end(), LEFT, buff=0.1)
        with self.say("Below a critical temperature, some metals lose their resistance completely. But a superconductor "
                      "is more than a perfect conductor. Cool it in a magnetic field, and it pushes the field out: the "
                      "Meissner-Ochsenfeld effect. It is a perfect diamagnet, chi equals minus one, whatever its "
                      "history."):
            self.play(Create(straight), FadeIn(samp), FadeIn(Tl), run_time=1.5)
            self.wait(self.t_left(0.25))
            self.play(Transform(straight, curved), Transform(Tl, Tl2), samp.animate.set_fill(TEAL_E, 0.8),
                      run_time=2.5)
            self.play(Write(rt[0]), run_time=self.t_left())
        with self.say("The field survives only in a surface layer, decaying over the London penetration depth, some ten"
                      " nanometres. Above a critical field, which falls like one minus T over T c squared, "
                      "superconductivity breaks down."):
            self.play(Write(rt[2]), Create(bax), FadeIn(bxl), FadeIn(byl), run_time=2)
            self.play(Create(bcur), Create(lamd), FadeIn(lamdl), run_time=1.5)
            self.play(Write(rt[1]), run_time=2.5)
            self.wait(self.t_left())
        self.clear_all()

        # ---- BCS: pairs, gap, flux quantum
        ax = Axes(x_range=[-3, 3, 1], y_range=[0, 3.2, 1], x_length=6.0, y_length=3.8,
                  axis_config={"include_ticks": False}).move_to([-3.3, -1.0, 0])
        El = MathTex(r"E-E_F", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        Dl = MathTex(r"D_s/D_n", font_size=28).next_to(ax.y_axis.get_end(), RIGHT, buff=0.12)
        Dn = DashedLine(ax.c2p(-3, 1), ax.c2p(3, 1), color=GREY_B)
        f = lambda e: min(abs(e) / np.sqrt(e * e - 1), 3.2)
        e0 = 1 / np.sqrt(1 - 1 / 3.2 ** 2)
        right = ax.plot(f, x_range=[e0, 3, 0.005], color=YELLOW, stroke_width=4)
        left = ax.plot(f, x_range=[-3, -e0, 0.005], color=YELLOW, stroke_width=4)
        vr = Line(ax.c2p(1, 0), ax.c2p(1, 3.2), color=YELLOW, stroke_width=4)
        vl = Line(ax.c2p(-1, 0), ax.c2p(-1, 3.2), color=YELLOW, stroke_width=4)
        gap = DoubleArrow(ax.c2p(-1, 0.45), ax.c2p(1, 0.45), buff=0, color=RED_C, stroke_width=3, tip_length=0.15)
        gl = MathTex(r"2\Delta", font_size=30, color=RED_C).next_to(gap, UP, buff=0.08)
        pair = VGroup(Ellipse(width=2.2, height=0.9, color=TEAL_C),
                      Dot([-0.55, 0, 0], color=ELEC), Dot([0.55, 0, 0], color=ELEC),
                      MathTex(r"\mathbf k\uparrow", font_size=28).move_to([-0.55, -0.75, 0]),
                      MathTex(r"-\mathbf k\downarrow", font_size=28).move_to([0.6, -0.75, 0])).move_to([-3.3, 2.4, 0])
        rt = VGroup(
            Tex(r"Cooper pairs $(\mathbf k\!\uparrow,-\mathbf k\!\downarrow)$, phonon-mediated", font_size=30),
            MathTex(r"\Delta(0)=1.76\,k_BT_c", font_size=38, color=YELLOW),
            MathTex(r"\Phi=n\,\Phi_0,\quad \Phi_0=\frac{h}{2e}=2.07\times10^{-15}\ \text{Vs}", font_size=36, color=YELLOW),
            MathTex(r"I_s=I_J\sin\delta,\quad \dot\delta=\frac{2eU}{\hbar}", font_size=36),
            MathTex(r"\kappa=\lambda_L/\xi_{GL}>1/\sqrt2:\ \text{type II}", font_size=32, color=GREY_B),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38).move_to([3.4, 0.3, 0])
        with self.say("The explanation is pairing. Through the lattice, two electrons with opposite momentum and spin "
                      "attract and form a Cooper pair. All pairs share one macroscopic wave function, and breaking a "
                      "pair costs energy: BCS theory gives a gap, Delta equals one point seven six k B T c."):
            self.play(FadeIn(pair), FadeIn(rt[0]), run_time=1.5)
            self.play(Create(ax), FadeIn(El), FadeIn(Dl), Create(Dn), run_time=1)
            self.play(Create(vl), Create(left), Create(vr), Create(right), GrowFromCenter(gap), FadeIn(gl),
                      Write(rt[1]), run_time=self.t_left())
        with self.say("Because the wave function must be single valued around a ring, the flux through it is quantised "
                      "in units of h over two e, and the two e proves the pairing. Pairs also tunnel through thin "
                      "barriers: the Josephson effects, behind the SQUID. And if lambda exceeds the coherence length, "
                      "flux enters as quantised vortices: a type two superconductor."):
            self.play(Write(rt[2]), run_time=2.5)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(rt[3]), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(rt[4]), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()

        # ---- Weiss molecular field: graphical solution of m = tanh(m Tc / T)
        T = ValueTracker(1.3)

        def m_s(tr):
            if tr >= 1:
                return 0.0
            return optimize.brentq(lambda m: m - np.tanh(m / tr), 1e-6, 1.0)

        ax = Axes(x_range=[0, 3, 1], y_range=[0, 1.25, 0.5], x_length=5.6, y_length=3.8,
                  axis_config={"include_ticks": False}).move_to([-3.6, -0.9, 0])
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
        bx = Axes(x_range=[0, 1.3, 0.5], y_range=[0, 1.1, 0.5], x_length=4.2, y_length=2.6,
                  axis_config={"include_ticks": False}).move_to([4.3, -1.75, 0])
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
            MathTex(r"\text{paramagnet: }\chi=\frac{C}{T}", font_size=34),
            MathTex(r"B_\text{eff}=B+\lambda\mu_0M,\quad T_c=\lambda C", font_size=34),
            MathTex(r"T>T_c:\ \chi=\frac{C}{T-\Theta}", font_size=34, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.7, 2.0, 0])
        with self.say("Magnetism, finally. Independent moments give the Curie law, chi equals C over T. Weiss added a "
                      "molecular field proportional to the magnetisation, so M must be consistent with the field it "
                      "creates: for spin one half, m equals tanh of m T c over T. The line meets the curve at nonzero m"
                      " only below T c, which equals lambda C: spontaneous magnetisation."):
            self.play(FadeIn(rt[0]), run_time=1.2)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(th), FadeIn(thl), FadeIn(rt[1]), run_time=1.5)
            self.add(ln, sol)
            self.play(FadeIn(lnl), Create(bx), FadeIn(bxl), FadeIn(byl), run_time=1)
            self.add(tr)
            self.play(T.animate.set_value(0.08), run_time=self.t_left(), rate_func=linear)
        with self.say("Above T c the susceptibility follows the Curie-Weiss law, C over T minus Theta. The molecular field "
                      "comes out near a thousand tesla, far too strong for magnetic dipoles. Its origin is the exchange "
                      "interaction: Coulomb repulsion combined with the Pauli principle."):
            self.play(FadeIn(rt[2]), run_time=1.5)
            self.wait(self.t_left())
        self.clear_all()


# =========================================================================== 11
class E6C11Summary(Chapter):
    TITLE = "Summary"

    def construct(self):
        title = Tex("E6 on one screen", font_size=54).to_edge(UP, buff=0.3)
        items = [
            r"\varphi=4\varepsilon\Big[\big(\tfrac{\sigma}{r}\big)^{12}-\big(\tfrac{\sigma}{r}\big)^{6}\Big],\ \ U_B=-\frac{N\alpha e^2}{4\pi\varepsilon_0R_0}\Big(1-\frac1n\Big)",
            r"\mathbf a_i\cdot\mathbf b_j=2\pi\delta_{ij},\ \ d_{hkl}=\frac{2\pi}{|\mathbf G_{hkl}|}",
            r"\mathbf K=\mathbf G,\ \ 2d\sin\theta=n\lambda,\ \ S_{hkl}=\sum_\alpha f_\alpha e^{-2\pi i(hu_\alpha+kv_\alpha+lw_\alpha)}",
            r"\omega=2\sqrt{C/M}\,|\sin(qa/2)|,\ \ 3\ \text{ac.}+(3p-3)\ \text{opt.}",
            r"C_V\propto T^3\ (T\ll\Theta),\ \ 3Nk_B\ (T\gg\Theta),\ \ \Lambda=\tfrac13Cvl",
            r"k_F=(3\pi^2n)^{1/3},\ \ D(E)\propto\sqrt E,\ \ C_\text{el}=\gamma T",
            r"\psi_{\mathbf k}=u_{\mathbf k}e^{i\mathbf k\cdot\mathbf r},\ \ E_g=2|\tilde V_{\mathbf G}|,\ \ 2N\ \text{states/band}",
            r"\hbar\dot{\mathbf k}=\mathbf F,\ \ \frac1{m^*}=\frac1{\hbar^2}\frac{\partial^2E}{\partial k^2},\ \ \sigma=\frac{ne^2\tau}{m^*}",
            r"R_H=-\frac1{ne},\ \ \frac{\Lambda}{\sigma}=LT",
            r"np=n_i^2=N_LN_Ve^{-E_g/k_BT},\ \ j=j_s\big(e^{eU/k_BT}-1\big)",
            r"\Phi_0=\frac{h}{2e},\ \ \Delta=1.76\,k_BT_c,\ \ \lambda_L=\sqrt{\frac{m}{\mu_0n_se^2}}",
            r"\chi=\frac{C}{T},\ \ \chi=\frac{C}{T-\Theta}",
        ]
        cells = VGroup(*[MathTex(s, font_size=28) for s in items])
        grid = VGroup(VGroup(*cells[:6]).arrange(DOWN, buff=0.72, aligned_edge=LEFT),
                      VGroup(*cells[6:]).arrange(DOWN, buff=0.72, aligned_edge=LEFT))
        grid.arrange(RIGHT, buff=0.7, aligned_edge=UP)
        grid.scale_to_fit_width(13.2)
        if grid.height > 6.3:
            grid.scale_to_fit_height(6.3)
        grid.next_to(title, DOWN, buff=0.4)
        with self.say("Here is the course on one screen. Bonding from the Lennard-Jones and Madelung energies. The "
                      "reciprocal lattice, Laue's condition and the structure factor. Phonon branches, and the heat "
                      "capacity with its T cubed law. The free electron gas, Bloch's theorem and band gaps. Electrons "
                      "in fields, Drude, Hall and Wiedemann-Franz. Carrier statistics and the diode. And finally the "
                      "flux quantum, the BCS gap and the Curie-Weiss law."):
            self.play(Write(title), run_time=1)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cells], lag_ratio=0.35), run_time=self.t_left())
        with self.say("If you can derive each of these, and say when it stops being valid, you know E6. Pause here and "
                      "check which ones you cannot write down yet. Those are your next lessons."):
            self.play(Circumscribe(grid, color=YELLOW, buff=0.2), run_time=2)
        self.wait(1.5)
        self.play(FadeOut(Group(*self.mobjects)))
