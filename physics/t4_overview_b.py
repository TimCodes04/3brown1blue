"""T4 Statistische Physik in 20 minutes, chapters 6-11 (ensembles, ideal gas, spins, quantum gases,
mean-field theory, summary).  Statistical part: N particles, k_B, beta = 1/k_B T, as in the lessons."""
from scipy.optimize import brentq

from e3_overview_common import *

HOT = RED_C
COLD = BLUE_C


def tcolor(T, lo, hi):
    return interpolate_color(BLUE_D, RED_D, float(np.clip((T - lo) / (hi - lo), 0, 1)))


def fit(m, w):
    if m.width > w:
        m.scale_to_fit_width(w)
    return m


# =========================================================================== 6
class T4C06Ensembles(Chapter):
    TITLE = "Ensembles"

    def construct(self):
        self.card(6, "Ensembles", "Statistische Gesamtheiten")
        ax = Axes(x_range=[0, 1, 0.5], y_range=[0, 0.8, 0.2], x_length=5.4, y_length=3.8,
                  axis_config={"include_ticks": False},
                  x_axis_config={"include_ticks": True, "numbers_to_include": [0, 0.5, 1], "font_size": 24}).move_to([-3.6, -1.0, 0])
        axl = VGroup(MathTex("p", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1),
                     MathTex(r"I/k", font_size=30).next_to(ax.y_axis, UP, buff=0.1))
        H = lambda p: -p * np.log(p) - (1 - p) * np.log(1 - p)
        hc = ax.plot(H, x_range=[0.001, 0.999, 0.002], color=GREEN_C, stroke_width=4)
        two = Tex("two outcomes", font_size=28, color=GREY_B).next_to(ax, UP, buff=0.35)
        pp = ValueTracker(0.08)
        hd = always_redraw(lambda: Dot(ax.c2p(pp.get_value(), H(pp.get_value())), color=YELLOW))
        mx = MathTex(r"\ln 2", font_size=30, color=YELLOW).next_to(ax.c2p(0.5, np.log(2)), UP, buff=0.15)
        eqs = VGroup(
            MathTex(r"I[p]=-k\sum_ip_i\ln p_i", font_size=42),
            Tex(r"Jaynes: maximise $I$ subject to the data", font_size=32, color=GREY_A),
            MathTex(r"E\text{ fixed exactly: }\ p_i=\frac1\Omega", font_size=38),
            MathTex(r"S=k_B\ln\Omega(E,V,N)", font_size=48, color=YELLOW),
            Tex(r"microcanonical (\emph{mikrokanonisch})", font_size=28, color=GREY_B),
        ).arrange(DOWN, buff=0.4).move_to([3.4, 0.0, 0])
        sb = SurroundingRectangle(eqs[3], color=YELLOW, buff=0.15, corner_radius=0.08)
        with self.say("Statistical physics starts from what we do not know. A macrostate fixes only a few numbers, "
                      "like E, V and N, and leaves the microstate open. The least biased assignment of "
                      "probabilities maximises the missing information, minus the sum of p log p: Jaynes' "
                      "principle. With nothing else known, that is the uniform distribution. So if the energy is "
                      "fixed exactly, all compatible microstates are equally likely, and the entropy is k B log "
                      "Omega, Boltzmann's formula. This is the microcanonical ensemble."):
            self.play(Write(eqs[0]), run_time=2)
            self.play(FadeIn(eqs[1]), Create(ax), FadeIn(axl), FadeIn(two), Create(hc), run_time=2)
            self.add(hd)
            self.play(pp.animate.set_value(0.5), FadeIn(mx), run_time=self.t_left(0.4))
            self.play(Write(eqs[2]), run_time=1.5)
            self.play(Write(eqs[3]), Create(sb), FadeIn(eqs[4]), run_time=1.5)
        self.clear_all()

        # ---- canonical: Boltzmann occupation of equally spaced levels
        kT = ValueTracker(0.12)
        nl = 7
        ys = [-2.7 + 0.82 * i for i in range(nl)]
        lev = VGroup(*[Line([-6.3, y, 0], [-4.3, y, 0], stroke_width=3) for y in ys])
        ll = VGroup(*[MathTex(f"{i}\\varepsilon", font_size=26, color=GREY_B).next_to(lev[i], LEFT, buff=0.12)
                      for i in range(nl)])

        def bars():
            w = np.exp(-np.arange(nl) / kT.get_value())
            p = w / w.sum()
            g = VGroup()
            for i in range(nl):
                L = max(5.6 * p[i], 0.02)
                g.add(Rectangle(width=L, height=0.42, stroke_width=0, fill_color=interpolate_color(BLUE_C, RED_C, i / (nl - 1)),
                                fill_opacity=0.85).move_to([-4.1 + L / 2, ys[i], 0]))
            return g

        bs = always_redraw(bars)
        tl = always_redraw(lambda: MathTex(rf"k_BT={kT.get_value():.2f}\,\varepsilon", font_size=36).move_to([4.0, -2.5, 0]))
        can = VGroup(
            MathTex(r"p_i=\frac{e^{-\beta E_i}}{Z}", font_size=48, color=YELLOW),
            MathTex(r"Z=\sum_ie^{-\beta E_i},\qquad \beta=\frac{1}{k_BT}", font_size=38),
            Tex(r"canonical (\emph{kanonisch})", font_size=28, color=GREY_B),
        ).arrange(DOWN, buff=0.35).move_to([4.2, 1.6, 0])
        with self.say("In a heat bath only the mean energy is fixed. Maximising with a Lagrange multiplier for it "
                      "gives the canonical distribution: p i equals e to the minus beta E i over Z, with beta "
                      "equal to one over k B T. Watch the levels. At low temperature only the ground state is "
                      "occupied. As T rises, the population spreads upward, but always falls exponentially with "
                      "the energy."):
            self.play(Create(lev), FadeIn(ll), run_time=1)
            self.add(bs, tl)
            self.play(Write(can[0]), run_time=1.5)
            self.play(FadeIn(can[1]), FadeIn(can[2]), run_time=1.5)
            self.play(kT.animate.set_value(3.0), run_time=self.t_left(0.75), rate_func=smooth)
            self.play(kT.animate.set_value(1.0), run_time=self.t_left(0.9))
        self.clear_all()

        # ---- from Z to thermodynamics; the three ensembles
        top = VGroup(
            MathTex(r"F=-k_BT\ln Z", font_size=44, color=YELLOW),
            MathTex(r"E=-\frac{\partial\ln Z}{\partial\beta}", font_size=40),
            MathTex(r"\langle\Delta E^2\rangle=\frac{\partial^2\ln Z}{\partial\beta^2}=k_BT^2C_V", font_size=40),
        ).arrange(RIGHT, buff=0.7).to_edge(UP, buff=0.5)
        fit(top, 13.4)
        rel = MathTex(r"\frac{\sqrt{\langle\Delta E^2\rangle}}{E}\propto\frac{1}{\sqrt N}", font_size=36, color=GREY_A).next_to(top, DOWN, buff=0.35)
        hdr = [Tex(t, font_size=28, color=GREY_B) for t in ("ensemble", "fixed", "distribution", "potential")]
        r1 = [Tex("microcanonical", font_size=30), MathTex("E,V,N", font_size=32), MathTex(r"\frac{1}{\Omega}", font_size=32),
              MathTex(r"S=k_B\ln\Omega", font_size=32)]
        r2 = [Tex("canonical", font_size=30), MathTex("T,V,N", font_size=32), MathTex(r"\frac{e^{-\beta E_i}}{Z}", font_size=32),
              MathTex(r"F=-k_BT\ln Z", font_size=32)]
        r3 = [Tex("grand canonical", font_size=30), MathTex(r"T,V,\mu", font_size=32),
              MathTex(r"\frac{e^{-\beta(E_i-\mu N)}}{Z_G}", font_size=32), MathTex(r"\Phi=-k_BT\ln Z_G=-PV", font_size=32)]
        tab = VGroup(*hdr, *r1, *r2, *r3).arrange_in_grid(rows=4, cols=4, buff=(0.7, 0.35), col_alignments="llll")
        tab.next_to(rel, DOWN, buff=0.55)
        fit(tab, 13)
        zg = MathTex(r"Z_G=\sum_N e^{\beta\mu N}Z_N", font_size=32, color=GREY_A).next_to(tab, DOWN, buff=0.4)
        with self.say("Everything follows from the partition function Z, the sum of the Boltzmann factors. The "
                      "free energy is minus k B T log Z. The mean energy is minus d log Z by d beta, and the "
                      "energy fluctuations are the second derivative, k B T squared C V: relative to E, small like "
                      "one over root N."):
            self.play(Write(top[0]), run_time=1.5)
            self.play(FadeIn(top[1]), run_time=1)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(top[2]), run_time=1.2)
            self.play(FadeIn(rel), run_time=1)
        with self.say("If particles can be exchanged too, weight each state with e to the beta mu N: the grand "
                      "canonical ensemble. Its potential, minus k B T log Z G, equals minus P V. In the "
                      "thermodynamic limit all three ensembles give the same thermodynamics; they differ only in "
                      "their fluctuations. So pick the one in which the sum is easiest."):
            self.play(FadeIn(VGroup(*hdr)), run_time=0.6)
            for row in (r1, r2, r3):
                self.play(LaggedStart(*[FadeIn(c, shift=RIGHT * 0.1) for c in row], lag_ratio=0.2), run_time=1.2)
            self.play(FadeIn(zg), run_time=1)
        self.clear_all()


# =========================================================================== 7
def c_rot(T):
    lmax = int(12 * np.sqrt(T)) + 25
    l = np.arange(lmax)
    E = l * (l + 1.0)
    w = (2 * l + 1) * np.exp(-(E - E.min()) / T)
    Z = w.sum()
    m1 = (w * E).sum() / Z
    m2 = (w * E * E).sum() / Z
    return (m2 - m1 ** 2) / T ** 2


def einstein(u):
    if u > 200:
        return 0.0
    return u * u * np.exp(u) / np.expm1(u) ** 2


class T4C07IdealGas(Chapter):
    TITLE = "Ideal gas and equipartition"

    def construct(self):
        self.card(7, "Ideal gas and equipartition", "Ideales Gas, Gleichverteilungssatz")
        box = Square(side_length=4.2, color=GREY_B).move_to([-4.2, -0.6, 0])
        rng = np.random.default_rng(3)
        n = 24
        pos = rng.uniform(-1.85, 1.85, (n, 2))
        vel = rng.normal(0, 1.1, (n, 2))
        c0 = box.get_center()
        parts = VGroup(*[VGroup(Circle(radius=0.16, stroke_width=1.5, color=BLUE_B, fill_color=BLUE_E, fill_opacity=0.3),
                                Dot(radius=0.05, color=WHITE)) for _ in range(n)])
        for i, m in enumerate(parts):
            m.move_to(c0 + np.array([pos[i, 0], pos[i, 1], 0]))

        def upd(g, dt):
            pos[:] = pos + vel * dt
            for k in range(2):
                hi = pos[:, k] > 1.9
                lo = pos[:, k] < -1.9
                vel[hi | lo, k] *= -1
                pos[hi, k] = 3.8 - pos[hi, k]
                pos[lo, k] = -3.8 - pos[lo, k]
            for i, m in enumerate(g):
                m.move_to(c0 + np.array([pos[i, 0], pos[i, 1], 0]))

        lam = MathTex(r"\lambda_T", font_size=26, color=BLUE_B).next_to(box, UP, buff=0.12).align_to(box, LEFT)
        eqs = VGroup(
            MathTex(r"\lambda_T=\frac{h}{\sqrt{2\pi mk_BT}}", font_size=38),
            MathTex(r"Z_1=\frac{V}{\lambda_T^3},\qquad Z=\frac{Z_1^N}{N!}", font_size=40, color=YELLOW),
            MathTex(r"PV=Nk_BT,\qquad E=\tfrac32Nk_BT", font_size=38),
            MathTex(r"S=Nk_B\Big[\ln\frac{V}{N\lambda_T^3}+\frac52\Big]", font_size=38),
            Tex(r"Sackur--Tetrode", font_size=26, color=GREY_B),
        ).arrange(DOWN, buff=0.38).move_to([2.6, 0.3, 0])
        gibbs = Tex(r"without $N!$: $S$ not extensive, Gibbs paradox", font_size=30, color=RED_B).next_to(eqs, DOWN, buff=0.4)
        with self.say("The ideal gas is the first test. One particle in a box has the partition function V over "
                      "lambda T cubed, where lambda T, h over the root of two pi m k B T, is the thermal de Broglie "
                      "wavelength. N indistinguishable particles give Z one to the N over N factorial. From F "
                      "equals minus k B T log Z, the derivatives give P V equals N k B T, E equals three halves N "
                      "k B T, and the Sackur-Tetrode entropy."):
            self.play(Create(box), FadeIn(parts), FadeIn(lam), run_time=1)
            parts.add_updater(upd)
            self.play(Write(eqs[0]), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(Write(eqs[1]), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(eqs[2]), run_time=1)
            self.play(FadeIn(eqs[3]), FadeIn(eqs[4]), run_time=1)
        with self.say("The N factorial matters. Without it the entropy is not extensive, and mixing two identical "
                      "gases would produce entropy: the Gibbs paradox. Quantum mechanics explains the factor: "
                      "identical particles cannot be told apart."):
            self.play(FadeIn(gibbs), Indicate(eqs[1], color=RED_B), run_time=2)
        self.clear_all()

        # ---- Maxwell speed distribution
        ax = Axes(x_range=[0, 6, 1], y_range=[0, 0.7, 0.2], x_length=7.4, y_length=4.4,
                  axis_config={"include_ticks": False}).move_to([-2.6, -0.9, 0])
        axl = VGroup(MathTex("v", font_size=32).next_to(ax.x_axis, RIGHT, buff=0.1),
                     MathTex("F(v)", font_size=32).next_to(ax.y_axis, UP, buff=0.1))
        T = ValueTracker(1.0)
        F = lambda v, t: 4 * PI * (1 / (2 * PI * t)) ** 1.5 * v * v * np.exp(-v * v / (2 * t))
        cur = always_redraw(lambda: ax.plot(lambda v: F(v, T.get_value()), x_range=[0, 6, 0.02],
                                            color=tcolor(T.get_value(), 1, 3), stroke_width=4))
        ghost = ax.plot(lambda v: F(v, 1.0), x_range=[0, 6, 0.02], color=BLUE_D, stroke_width=2, stroke_opacity=0.5)
        cs = [YELLOW, GREEN_C, PINK]
        facs = [np.sqrt(2), np.sqrt(8 / PI), np.sqrt(3)]

        def marks():
            t = T.get_value()
            return VGroup(*[DashedLine(ax.c2p(f * np.sqrt(t), 0), ax.c2p(f * np.sqrt(t), F(f * np.sqrt(t), t)),
                                       color=c, stroke_width=2.5) for f, c in zip(facs, cs)])

        mk = always_redraw(marks)
        mw = MathTex(r"F(v)=4\pi\Big(\frac{m}{2\pi k_BT}\Big)^{3/2}v^2e^{-mv^2/2k_BT}", font_size=36).to_edge(UP, buff=0.4)
        leg = VGroup(MathTex(r"v_p", font_size=34, color=cs[0]), MathTex(r":", font_size=34),
                     MathTex(r"\langle v\rangle", font_size=34, color=cs[1]), MathTex(r":", font_size=34),
                     MathTex(r"v_{\text{rms}}", font_size=34, color=cs[2])).arrange(RIGHT, buff=0.15)
        legn = MathTex(r"=1:1.13:1.22", font_size=34)
        lg = VGroup(leg, legn).arrange(RIGHT, buff=0.15).move_to([4.2, 1.2, 0])
        sc = MathTex(r"\propto\sqrt{T/m}", font_size=34, color=GREY_A).next_to(lg, DOWN, buff=0.35)
        with self.say("The canonical distribution in momentum space gives the Maxwell speed distribution: v squared "
                      "times a Gaussian. The most probable, mean and root-mean-square speeds stand in the ratios "
                      "one, one point one three, one point two two, and all of them scale with the root of T over "
                      "m. Heat the gas and the distribution shifts out and flattens."):
            self.play(Write(mw), Create(ax), FadeIn(axl), run_time=2)
            self.add(ghost, cur)
            self.play(Create(mk), FadeIn(lg), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(sc), run_time=0.8)
            self.play(T.animate.set_value(3.0), run_time=self.t_left(0.9))
        self.clear_all()

        # ---- equipartition and the heat capacity of a diatomic gas
        tv = 200.0
        cv = lambda x: 1.5 + c_rot(10 ** x) + einstein(tv / 10 ** x)
        cx = Axes(x_range=[-1, 3.5, 1], y_range=[0, 4.2, 1], x_length=8.6, y_length=4.0,
                  axis_config={"include_ticks": False}).move_to([-1.75, -1.3, 0])
        cxl = VGroup(MathTex(r"\log T", font_size=30).next_to(cx.x_axis, RIGHT, buff=0.1),
                     MathTex(r"C_V/Nk_B", font_size=30).next_to(cx.y_axis, UP, buff=0.1))
        curve = cx.plot(cv, x_range=[-1, 3.5, 0.01], color=YELLOW, stroke_width=4)
        lvls = VGroup()
        for y, s in ((1.5, r"3/2"), (2.5, r"5/2"), (3.5, r"7/2")):
            lvls.add(DashedLine(cx.c2p(-1, y), cx.c2p(3.5, y), color=GREY_D, stroke_width=1.5))
            lvls.add(MathTex(s, font_size=30).next_to(cx.c2p(-1, y), LEFT, buff=0.12))
        tks = VGroup(MathTex(r"\Theta_r", font_size=28).next_to(cx.c2p(0, 0), DOWN, buff=0.15),
                     MathTex(r"\Theta_v", font_size=28).next_to(cx.c2p(np.log10(tv), 0), DOWN, buff=0.15))
        names = VGroup(Tex("translation", font_size=26).next_to(cx.c2p(-0.55, 1.5), DOWN, buff=0.15),
                       Tex("+ rotation", font_size=26).next_to(cx.c2p(1.1, 2.5), DOWN, buff=0.15),
                       Tex("+ vibration", font_size=26).next_to(cx.c2p(3.0, 3.5), DOWN, buff=0.15))
        x = ValueTracker(-1)
        dot = always_redraw(lambda: Dot(cx.c2p(x.get_value(), cv(x.get_value())), color=WHITE))
        rules = VGroup(
            MathTex(r"\text{each quadratic term in }H:\ \ \tfrac12k_BT", font_size=38, color=YELLOW),
            MathTex(r"\text{oscillator, }k_BT\ll\hbar\omega:\ \ C\approx k_B\Big(\frac{\hbar\omega}{k_BT}\Big)^2e^{-\hbar\omega/k_BT}",
                    font_size=34),
        ).arrange(DOWN, buff=0.35).to_edge(UP, buff=0.35)
        dp = MathTex(r"\text{solid: }C=3Nk_B", font_size=32, color=TEAL_B).move_to([5.1, -0.4, 0])
        dpl = Tex(r"Dulong--Petit", font_size=26, color=GREY_B).next_to(dp, DOWN, buff=0.12)
        with self.say("Classically, every quadratic term in the Hamiltonian carries one half k B T: the "
                      "equipartition theorem. Three translations give three halves k B, the two rotations of a "
                      "diatomic molecule add one, a vibration adds kinetic and potential energy, one more. Quantum "
                      "mechanics changes this. A degree of freedom whose level spacing is far above k B T is frozen "
                      "out: an oscillator's heat capacity falls exponentially."):
            self.play(Write(rules[0]), run_time=2)
            self.play(Create(cx), FadeIn(cxl), FadeIn(lvls), FadeIn(tks), run_time=1.5)
            gap = max((self.t_left(0.55) - 3.6) / 3, 0.1)
            for k in (1, 3, 5):
                self.play(Indicate(lvls[k], color=YELLOW, scale_factor=1.5), run_time=1.2)
                self.wait(gap)
            self.play(FadeIn(rules[1]), run_time=1.5)
        with self.say("So the heat capacity of a diatomic gas climbs in steps, three halves, five halves, seven "
                      "halves, as first rotation and then vibration thaw. And for a solid, three N oscillators give "
                      "Dulong-Petit, three N k B, at high temperature."):
            self.add(dot)
            self.play(Create(curve), x.animate.set_value(3.5), LaggedStart(*[FadeIn(m) for m in names], lag_ratio=0.6),
                      run_time=self.t_left(0.75), rate_func=linear)
            self.play(FadeIn(dp), FadeIn(dpl), run_time=1)
        self.clear_all()


# =========================================================================== 8
def levels_inset(x0, y_lo, y_hi, labs, p_fn, w=2.0):
    """Two horizontal levels with population bars to their right; p_fn() -> (p_lo, p_hi)."""
    lines = VGroup(Line([x0 - 0.6, y_lo, 0], [x0 + 0.6, y_lo, 0]), Line([x0 - 0.6, y_hi, 0], [x0 + 0.6, y_hi, 0])).set_stroke(WHITE, 3)
    ls = VGroup(MathTex(labs[0], font_size=26).next_to(lines[0], LEFT, buff=0.12),
                MathTex(labs[1], font_size=26).next_to(lines[1], LEFT, buff=0.12))

    def bars():
        pl, ph = p_fn()
        return VGroup(*[Rectangle(width=max(w * p, 0.02), height=0.34, stroke_width=0, fill_color=c, fill_opacity=0.85)
                        .move_to([x0 + 0.8 + max(w * p, 0.02) / 2, y, 0]) for p, y, c in ((pl, y_lo, BLUE_C), (ph, y_hi, RED_C))])

    return VGroup(lines, ls), always_redraw(bars)


class T4C08Spins(Chapter):
    TITLE = "Spins and the Ising chain"

    def construct(self):
        self.card(8, "Spins and the Ising chain", "Paramagnet, Ising-Kette")
        ax = Axes(x_range=[0, 4, 1], y_range=[0, 1.15, 0.5], x_length=7.2, y_length=4.4,
                  axis_config={"include_ticks": False}).move_to([-2.6, -0.8, 0])
        axl = VGroup(MathTex(r"\mu B/k_BT", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1),
                     MathTex(r"M/N\mu", font_size=30).next_to(ax.y_axis, UP, buff=0.1))
        th = ax.plot(np.tanh, x_range=[0, 4], color=YELLOW, stroke_width=4)
        cu = DashedLine(ax.c2p(0, 0), ax.c2p(1.12, 1.12), color=TEAL_C, stroke_width=2.5)
        cul = Tex("Curie law", font_size=28, color=TEAL_C).move_to(ax.c2p(0.42, 1.06))
        sat = Tex("saturation", font_size=28, color=YELLOW).move_to(ax.c2p(3.2, 0.85))
        x = ValueTracker(0.05)
        dot = always_redraw(lambda: Dot(ax.c2p(x.get_value(), np.tanh(x.get_value())), color=WHITE))
        lv, bars = levels_inset(4.0, -2.6, -1.1, (r"-\mu B", r"+\mu B"),
                                lambda: (np.exp(x.get_value()) / (2 * np.cosh(x.get_value())),
                                         np.exp(-x.get_value()) / (2 * np.cosh(x.get_value()))), w=1.6)
        eqs = VGroup(
            MathTex(r"Z_1=2\cosh\beta\mu B", font_size=38),
            MathTex(r"M=N\mu\tanh\frac{\mu B}{k_BT}", font_size=40, color=YELLOW),
            MathTex(r"\chi=\frac{n\mu_0\mu^2}{k_BT}\propto\frac1T", font_size=38, color=TEAL_B),
        ).arrange(DOWN, buff=0.35).move_to([4.2, 1.7, 0])
        with self.say("Spins are the simplest systems with a bounded spectrum. A spin one half moment mu in a field "
                      "B has two levels, minus and plus mu B. Its partition function is two cosh beta mu B, and the "
                      "magnetisation is N mu tanh of mu B over k B T. Weak fields give the Curie law, a "
                      "susceptibility proportional to one over T. Strong fields align every moment: saturation."):
            self.play(Create(ax), FadeIn(axl), FadeIn(lv), run_time=1)
            self.add(bars)
            self.play(Write(eqs[0]), run_time=1.5)
            self.play(Write(eqs[1]), Create(th), run_time=2)
            self.add(dot)
            self.play(x.animate.set_value(1.0), Create(cu), FadeIn(cul), FadeIn(eqs[2]), run_time=self.t_left(0.45))
            self.play(x.animate.set_value(3.8), FadeIn(sat), run_time=self.t_left(0.9))
        self.clear_all()

        # ---- Schottky anomaly
        C = lambda t: (1 / (2 * t)) ** 2 / np.cosh(1 / (2 * t)) ** 2
        sx = Axes(x_range=[0, 2.5, 0.5], y_range=[0, 0.5, 0.1], x_length=7.2, y_length=4.4,
                  axis_config={"include_ticks": False}).move_to([-2.6, -0.8, 0])
        sxl = VGroup(MathTex(r"k_BT/\Delta", font_size=30).next_to(sx.x_axis, RIGHT, buff=0.1),
                     MathTex(r"C/Nk_B", font_size=30).next_to(sx.y_axis, UP, buff=0.1))
        sc = sx.plot(C, x_range=[0.03, 2.5, 0.005], color=ORANGE, stroke_width=4)
        tm, cm = 0.41678, 0.43923
        pk = VGroup(DashedLine(sx.c2p(tm, 0), sx.c2p(tm, cm), color=GREY_B, stroke_width=2),
                    Dot(sx.c2p(tm, cm), color=YELLOW))
        pkl = MathTex(r"k_BT\approx0.42\,\Delta", font_size=32, color=YELLOW).next_to(sx.c2p(tm, cm), RIGHT, buff=0.3)
        t = ValueTracker(0.05)
        sd = always_redraw(lambda: Dot(sx.c2p(t.get_value(), C(t.get_value())), color=WHITE))
        lv2, bars2 = levels_inset(4.0, -2.6, -1.1, (r"0", r"\Delta"),
                                  lambda: (1 / (1 + np.exp(-1 / t.get_value())),
                                           np.exp(-1 / t.get_value()) / (1 + np.exp(-1 / t.get_value()))))
        notes = VGroup(
            MathTex(r"k_BT\ll\Delta:\ C\propto e^{-\Delta/k_BT}", font_size=32),
            MathTex(r"k_BT\gg\Delta:\ C\propto T^{-2}", font_size=32),
            Tex(r"bounded spectrum: inversion, $T<0$", font_size=28, color=GREY_B),
        ).arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to([4.2, 1.8, 0])
        title = Tex(r"Schottky anomaly", font_size=34, color=ORANGE).next_to(sx, UP, buff=0.2)
        with self.say("Any two-level system with a gap delta has a heat capacity with a single peak, the Schottky "
                      "anomaly, at k B T about zero point four two delta. Below it, excitations are exponentially "
                      "rare: an exponential heat capacity is the fingerprint of a gap. Above it, both levels are "
                      "almost equally filled, and the system cannot take up more energy. Fill the upper level "
                      "beyond one half, and the temperature becomes negative."):
            self.play(Create(sx), FadeIn(sxl), FadeIn(title), FadeIn(lv2), run_time=1)
            self.add(bars2, sd)
            self.play(Create(sc), t.animate.set_value(2.5), run_time=self.t_left(0.45), rate_func=linear)
            self.play(Create(pk), FadeIn(pkl), FadeIn(notes[0]), run_time=1.5)
            self.play(FadeIn(notes[1]), run_time=1)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(notes[2]), run_time=1)
        self.clear_all()

        # ---- Ising chain: Hamiltonian, transfer matrix, m(h), domain wall
        ns = 14
        xs = [-3.6 + 0.55 * i for i in range(ns)]
        spins = VGroup(*[Arrow([x0, 2.4, 0], [x0, 3.1, 0], buff=0, color=BLUE_B, stroke_width=4,
                               max_tip_length_to_length_ratio=0.3) for x0 in xs])
        Hm = MathTex(r"H=-J\sum_i s_is_{i+1}-h\sum_i s_i,\qquad s_i=\pm1", font_size=38).move_to([0, 1.6, 0])
        tm_ = MathTex(r"\mathsf T=\begin{pmatrix}e^{\beta(J+h)}&e^{-\beta J}\\ e^{-\beta J}&e^{\beta(J-h)}\end{pmatrix}",
                      font_size=36).move_to([-3.7, -0.4, 0])
        zt = MathTex(r"Z=\mathrm{tr}\,\mathsf T^N=\lambda_+^N+\lambda_-^N", font_size=36, color=YELLOW).next_to(tm_, DOWN, buff=0.4)
        with self.say("Now let neighbouring spins interact: the Ising model, H equals minus J times the sum of s i s "
                      "i plus one, minus h times the sum of s i. In one dimension it is solved exactly with the "
                      "transfer matrix: Z is the trace of a two by two matrix to the power N, and for large N its "
                      "larger eigenvalue dominates."):
            self.play(LaggedStart(*[GrowArrow(a) for a in spins], lag_ratio=0.08), run_time=1.5)
            self.play(Write(Hm), run_time=2)
            self.wait(self.t_left(0.35))
            self.play(Write(tm_), run_time=2)
            self.play(Write(zt), run_time=1.5)
        mx = Axes(x_range=[-1, 1, 0.5], y_range=[-1.1, 1.1, 0.5], x_length=5.2, y_length=3.8,
                  axis_config={"include_ticks": False}).move_to([3.5, -1.5, 0])
        mxl = VGroup(MathTex(r"h/J", font_size=28).next_to(mx.x_axis, RIGHT, buff=0.08),
                     MathTex(r"m", font_size=28).next_to(mx.y_axis.get_top(), LEFT, buff=0.15))
        mf = lambda h, T: np.sinh(h / T) / np.sqrt(np.sinh(h / T) ** 2 + np.exp(-4 / T))
        curves = VGroup(*[mx.plot(lambda h, T=T: mf(h, T), x_range=[-1, 1, 0.002], color=c, stroke_width=3)
                          for T, c in ((2.0, RED_C), (1.0, ORANGE), (0.5, BLUE_C))])
        cl = VGroup(*[MathTex(rf"k_BT={T}J", font_size=24, color=c) for T, c in (("2", RED_C), ("1", ORANGE), ("0.5", BLUE_C))]
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to(mx.c2p(-0.6, 0.7))
        res = MathTex(r"m(h\to0)=0\ \text{ for all }T>0", font_size=34, color=YELLOW).next_to(mx, UP, buff=0.25)
        with self.say("The magnetisation grows ever steeper as T falls, but at h equals zero it is always zero. "
                      "There is no phase transition at any finite temperature."):
            self.play(Create(mx), FadeIn(mxl), run_time=1)
            self.play(LaggedStart(*[Create(c) for c in curves], lag_ratio=0.4), FadeIn(cl), run_time=2.5)
            self.play(Write(res), run_time=1.5)
        wall = DashedLine([xs[6] + 0.275, 2.2, 0], [xs[6] + 0.275, 3.3, 0], color=YELLOW)
        wl = MathTex(r"+2J", font_size=30, color=YELLOW).next_to(wall, UP, buff=0.08)
        dw = MathTex(r"\Delta F=2J-k_BT\ln N<0", font_size=36, color=YELLOW).next_to(zt, DOWN, buff=0.5)
        with self.say("The reason is the domain wall. Flipping half the chain costs only two J of energy, but the "
                      "wall can sit at any of N places, which is an entropy of k B log N. For a long chain the "
                      "entropy always wins."):
            self.play(*[Rotate(a, PI) for a in spins[7:]], run_time=1.5)
            self.play(Create(wall), FadeIn(wl), run_time=1)
            self.wait(self.t_left(0.4))
            self.play(Write(dw), run_time=1.5)
        self.clear_all()


# =========================================================================== 9
class T4C09QuantumGases(Chapter):
    TITLE = "Ideal quantum gases"

    def construct(self):
        self.card(9, "Ideal quantum gases", "Ideale Quantengase")
        ax = Axes(x_range=[-3, 4, 1], y_range=[0, 2, 0.5], x_length=7.6, y_length=4.0,
                  axis_config={"include_ticks": False}).move_to([-2.2, -1.4, 0])
        axl = VGroup(MathTex(r"\beta(\varepsilon-\mu)", font_size=30).next_to(ax.x_axis, DOWN, buff=0.2).align_to(ax.x_axis, RIGHT),
                     MathTex(r"\langle n\rangle", font_size=30).next_to(ax.y_axis, UP, buff=0.1))
        fd = ax.plot(lambda x: 1 / (np.exp(x) + 1), x_range=[-3, 4], color=BLUE_C, stroke_width=4)
        be = ax.plot(lambda x: 1 / np.expm1(x), x_range=[0.42, 4, 0.01], color=ORANGE, stroke_width=4)
        mb = DashedVMobject(ax.plot(lambda x: np.exp(-x), x_range=[-0.69, 4], color=GREY_B, stroke_width=3), num_dashes=40)
        lab = VGroup(Tex("Bose--Einstein", font_size=28, color=ORANGE).move_to(ax.c2p(2.3, 0.9)),
                     Tex("Fermi--Dirac", font_size=28, color=BLUE_C).move_to(ax.c2p(-1.9, 1.25)),
                     Tex("Boltzmann", font_size=28, color=GREY_B).move_to(ax.c2p(-1.9, 1.8)))
        occ = MathTex(r"\langle n_k\rangle=\frac{1}{e^{\beta(\varepsilon_k-\mu)}\pm1}", font_size=48, color=YELLOW).move_to([-1.5, 2.3, 0])
        sg = VGroup(Tex(r"$+$: fermions, $n_k=0,1$", font_size=30, color=BLUE_C),
                    Tex(r"$-$: bosons, $n_k=0,1,2,\dots$", font_size=30, color=ORANGE),
                    MathTex(r"n\lambda_T^3\ll1:\ \langle n\rangle\approx e^{-\beta(\varepsilon-\mu)}", font_size=32, color=GREY_A),
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([4.6, 0.2, 0])
        fit(sg, 4.6)
        sg.move_to([4.75, 0.2, 0])
        with self.say("For identical quantum particles, a state is a list of occupation numbers: zero or one for "
                      "fermions, any number for bosons. The canonical sum does not factorise, but the grand "
                      "canonical one does, level by level. It gives the mean occupation one over e to the beta "
                      "epsilon minus mu, plus one for fermions, minus one for bosons. When all occupations are "
                      "small, both reduce to the classical Boltzmann factor: that is the regime n lambda T cubed "
                      "much less than one."):
            ladders = VGroup()
            for xc, occs, col, name in ((-4.4, (1, 1, 1, 0, 0), BLUE_C, "fermions"),
                                        (-1.0, (4, 2, 1, 1, 0), ORANGE, "bosons")):
                g = VGroup()
                for i, nk in enumerate(occs):
                    y = -1.6 + 0.75 * i
                    g.add(Line([xc - 1.0, y, 0], [xc + 1.0, y, 0], color=GREY_B, stroke_width=3))
                    g.add(*[Dot([xc + 0.26 * (j - (nk - 1) / 2), y + 0.14, 0], radius=0.09, color=col) for j in range(nk)])
                g.add(Tex(name, font_size=30, color=col).move_to([xc, -2.25, 0]))
                ladders.add(g)
            self.play(LaggedStart(*[FadeIn(g, shift=UP * 0.2) for g in ladders], lag_ratio=0.5),
                      FadeIn(sg[0]), FadeIn(sg[1]), run_time=2)
            self.wait(self.t_left(0.4))
            self.play(FadeOut(ladders), run_time=0.6)
            self.play(Write(occ), Create(ax), FadeIn(axl), run_time=2)
            self.play(Create(fd), FadeIn(lab[1]), Create(be), FadeIn(lab[0]), run_time=2)
            self.wait(self.t_left(0.45))
            self.play(Create(mb), FadeIn(lab[2]), FadeIn(sg[2]), run_time=1.5)
        self.clear_all()

        # ---- Fermi gas: step smeared by temperature
        kT = ValueTracker(0.004)
        fx = Axes(x_range=[0, 2, 0.5], y_range=[0, 1.6, 0.5], x_length=7.0, y_length=4.2,
                  axis_config={"include_ticks": False}).move_to([-3.0, -0.9, 0])
        fxl = VGroup(MathTex(r"\varepsilon/\varepsilon_F", font_size=30).next_to(fx.x_axis, RIGHT, buff=0.1))
        f = lambda e: 1 / (np.exp(np.clip((e - 1) / kT.get_value(), -200, 200)) + 1)
        dos = DashedVMobject(fx.plot(np.sqrt, x_range=[0, 2], color=GREY_B), num_dashes=40)
        dosl = MathTex(r"D(\varepsilon)\propto\sqrt\varepsilon", font_size=28, color=GREY_B).next_to(fx.c2p(2, np.sqrt(2)), UP, buff=0.1).shift(LEFT * 0.4)
        occ_area = always_redraw(lambda: fx.get_area(fx.plot(lambda e: np.sqrt(e) * f(e), x_range=[0, 2, 0.004]),
                                                     x_range=[0, 2], color=BLUE_C, opacity=0.45))
        fc = always_redraw(lambda: fx.plot(f, x_range=[0, 2, 0.004], color=WHITE, stroke_width=3.5))
        fl = MathTex(r"\langle n\rangle", font_size=28).move_to(fx.c2p(0.25, 1.12))

        def width():
            w = max(kT.get_value(), 0.012)
            return VGroup(Line(fx.c2p(1 - 2 * w, 0.5), fx.c2p(1 + 2 * w, 0.5), color=YELLOW, stroke_width=4),
                          MathTex(r"\sim k_BT", font_size=26, color=YELLOW).next_to(fx.c2p(1 + 2 * w, 0.5), RIGHT, buff=0.1))

        wd = always_redraw(width)
        eF = MathTex(r"\varepsilon_F", font_size=28).next_to(fx.c2p(1, 0), DOWN, buff=0.15)
        eqs = VGroup(
            MathTex(r"\varepsilon_F=\frac{\hbar^2}{2m}\Big(\frac{6\pi^2n}{g}\Big)^{2/3}", font_size=36),
            MathTex(r"E_0=\tfrac35N\varepsilon_F,\quad P=\tfrac25n\varepsilon_F", font_size=34),
            MathTex(r"C_V=\frac{\pi^2}{2}Nk_B\frac{T}{T_F}", font_size=42, color=YELLOW),
            MathTex(r"\text{copper: }T_F\approx8\times10^4\ \text{K}", font_size=32, color=GREY_A),
        ).arrange(DOWN, buff=0.4).move_to([4.3, 0.2, 0])
        for m in eqs:
            fit(m, 5.0)
        with self.say("At zero temperature, fermions fill every level up to the Fermi energy: a sharp step. The "
                      "energy is three fifths N epsilon F, and even at T equals zero there is a degeneracy "
                      "pressure. Warming smears the step over a few k B T. Only a fraction of order T over T F of "
                      "the particles can be excited, so C V equals pi squared over two, N k B, T over T F: small and "
                      "linear in T. For copper, T F is eighty thousand kelvin."):
            self.play(Create(fx), FadeIn(fxl), Create(dos), FadeIn(dosl), FadeIn(eF), run_time=1.5)
            self.add(occ_area, fc)
            self.play(FadeIn(fl), Write(eqs[0]), run_time=2)
            self.play(FadeIn(eqs[1]), run_time=1)
            self.wait(self.t_left(0.35))
            self.add(wd)
            self.play(kT.animate.set_value(0.12), run_time=self.t_left(0.4))
            self.play(Write(eqs[2]), kT.animate.set_value(0.05), run_time=2)
            self.play(FadeIn(eqs[3]), run_time=1)
        self.clear_all()

        # ---- Bose-Einstein condensation
        bx = Axes(x_range=[0, 1.6, 0.5], y_range=[0, 1.1, 0.5], x_length=6.6, y_length=4.0,
                  axis_config={"include_ticks": False}).move_to([-2.9, -1.2, 0])
        bxl = VGroup(MathTex(r"T/T_c", font_size=30).next_to(bx.x_axis, RIGHT, buff=0.1),
                     MathTex(r"N_0/N", font_size=30).next_to(bx.y_axis, UP, buff=0.1))
        frac = lambda t: 1 - t ** 1.5 if t < 1 else 0.0
        bc = bx.plot(frac, x_range=[0, 1.6, 0.005], color=YELLOW, stroke_width=4)
        tt = ValueTracker(1.5)
        bd = always_redraw(lambda: Dot(bx.c2p(tt.get_value(), frac(tt.get_value())), color=WHITE))

        def hist():
            n0 = frac(tt.get_value())
            g = VGroup()
            for i, (v, c) in enumerate(((n0, YELLOW), (1 - n0, BLUE_C))):
                h = max(2.6 * v, 0.02)
                g.add(Rectangle(width=0.9, height=h, stroke_width=0, fill_color=c, fill_opacity=0.85)
                      .move_to([3.7 + 1.5 * i, -3.0 + h / 2, 0]))
            return g

        hb = always_redraw(hist)
        hl = VGroup(Tex("ground", font_size=26).move_to([3.7, -3.35, 0]), Tex("excited", font_size=26).move_to([5.2, -3.35, 0]))
        eqs = VGroup(
            MathTex(r"n_{\text{exc}}\lambda_T^3\le g\,\zeta(\tfrac32)=2.612\,g", font_size=36),
            MathTex(r"k_BT_c=\frac{2\pi\hbar^2}{m}\Big(\frac{n}{g\,\zeta(3/2)}\Big)^{2/3}", font_size=36),
            MathTex(r"\frac{N_0}{N}=1-\Big(\frac{T}{T_c}\Big)^{3/2}", font_size=42, color=YELLOW),
        ).arrange(DOWN, buff=0.35).move_to([3.0, 1.9, 0])
        for m in eqs:
            fit(m, 7.4)
        eqs.move_to([3.3, 1.9, 0])
        with self.say("Bosons do the opposite. The excited states can hold at most a density of zeta of three "
                      "halves over lambda T cubed. Cool below the temperature where lambda T reaches the particle "
                      "spacing, and the remaining particles have to go into the ground state: Bose-Einstein "
                      "condensation. The condensate fraction is one minus T over T c to the three halves."):
            self.play(Create(bx), FadeIn(bxl), Write(eqs[0]), run_time=2)
            self.add(hb, bd)
            self.play(Create(bc), FadeIn(hl), Write(eqs[1]), run_time=2)
            self.wait(self.t_left(0.35))
            self.play(tt.animate.set_value(0.05), Write(eqs[2]), run_time=self.t_left(0.9), rate_func=linear)
        self.clear_all()

        # ---- photons: Planck spectrum; phonons: Debye
        px = Axes(x_range=[0, 12, 2], y_range=[0, 5.2, 1], x_length=7.0, y_length=4.4,
                  axis_config={"include_ticks": False}).move_to([-2.7, -1.0, 0])
        pxl = VGroup(MathTex(r"\omega", font_size=30).next_to(px.x_axis, RIGHT, buff=0.1),
                     MathTex(r"\varepsilon(\omega,T)", font_size=30).next_to(px.y_axis, UP, buff=0.1))
        T = ValueTracker(1.0)
        u = lambda w, t: w ** 3 / np.expm1(w / t) if w > 1e-6 else 0.0
        cur = always_redraw(lambda: px.plot(lambda w: u(w, T.get_value()), x_range=[0.001, 12, 0.02],
                                            color=interpolate_color(RED_C, YELLOW, (T.get_value() - 1) / 0.5), stroke_width=4))
        pk = always_redraw(lambda: DashedLine(px.c2p(2.8214 * T.get_value(), 0),
                                              px.c2p(2.8214 * T.get_value(), u(2.8214 * T.get_value(), T.get_value())),
                                              color=GREY_B, stroke_width=2))
        ghosts = VGroup(*[px.plot(lambda w, t=t: u(w, t), x_range=[0.001, 12, 0.02], color=c, stroke_width=2, stroke_opacity=0.5)
                          for t, c in ((1.0, RED_C), (1.25, ORANGE))])
        eqs = VGroup(
            MathTex(r"\varepsilon(\omega,T)=\frac{\hbar\omega^3}{\pi^2c^3}\,\frac{1}{e^{\hbar\omega/k_BT}-1}", font_size=34),
            MathTex(r"\hbar\omega_{\max}=2.82\,k_BT", font_size=32, color=GREY_A),
            MathTex(r"\varepsilon=aT^4,\qquad P=\frac{\varepsilon}{3},\qquad \mu=0", font_size=36, color=YELLOW),
            MathTex(r"\text{Debye: }C_V=\frac{12\pi^4}{5}Nk_B\Big(\frac{T}{\Theta_D}\Big)^3\ \to\ 3Nk_B", font_size=32, color=TEAL_B),
        ).arrange(DOWN, buff=0.45).move_to([3.7, 0.3, 0])
        for m in eqs:
            fit(m, 6.2)
        eqs.move_to([3.75, 0.3, 0])
        with self.say("Photons are bosons whose number is not conserved, so their chemical potential is zero. Two "
                      "polarisations and a density of states growing like omega squared give Planck's law. Its "
                      "peak moves with temperature, the energy density grows like T to the fourth, the "
                      "Stefan-Boltzmann law, and the pressure is a third of it. Phonons in a solid are the same "
                      "kind of gas, cut off at the Debye frequency: C V goes like T cubed at low temperature, and "
                      "reaches Dulong-Petit at high temperature."):
            self.play(Create(px), FadeIn(pxl), Write(eqs[0]), run_time=2)
            self.add(cur, pk)
            self.wait(self.t_left(0.3))
            self.add(ghosts[0])
            self.play(T.animate.set_value(1.25), FadeIn(eqs[1]), run_time=1.5)
            self.add(ghosts[1])
            self.play(T.animate.set_value(1.5), run_time=1.5)
            self.play(Write(eqs[2]), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(eqs[3]), run_time=1.5)
        self.clear_all()


# ========================================================================== 10
def m_sol(tau):
    if tau >= 0.999:
        return 0.0
    return brentq(lambda m: m - np.tanh(m / tau), 1e-6, 1.0)


class T4C10MeanField(Chapter):
    TITLE = "Mean-field theory"

    def construct(self):
        self.card(10, "Mean-field theory", "Molekularfeldnäherung")
        c = np.array([-4.6, 1.4, 0])
        up = lambda p, col=BLUE_B: Arrow(p + DOWN * 0.3, p + UP * 0.3, buff=0, color=col, stroke_width=5,
                                         max_tip_length_to_length_ratio=0.35)
        ctr = up(c, YELLOW)
        nb_pos = [c + d * 1.15 for d in (LEFT, RIGHT, UP, DOWN)]
        nbs = VGroup(*[up(p) for p in nb_pos])
        nbm = VGroup(*[VGroup(Circle(radius=0.3, color=GREY_B), MathTex("m", font_size=30)).move_to(p) for p in nb_pos])
        bonds = VGroup(*[Line(c + (p - c) * 0.3, c + (p - c) * 0.7, color=GREY_C) for p in nb_pos])
        sc = MathTex(r"m=\tanh\big[\beta(zJm+h)\big]", font_size=40, color=YELLOW).move_to([-4.0, -0.9, 0])
        scb = SurroundingRectangle(sc, color=YELLOW, buff=0.12, corner_radius=0.08)
        tcq = MathTex(r"k_BT_c=zJ", font_size=40).next_to(scb, DOWN, buff=0.45)
        hef = MathTex(r"h_{\text{eff}}=zJm+h", font_size=32, color=GREY_A).next_to(VGroup(ctr, nbm), RIGHT, buff=0.35)
        with self.say("In two or three dimensions the Ising model does order, and the simplest way to see it is "
                      "mean-field theory. Replace the neighbours of a spin by their average, the magnetisation m. "
                      "Then each spin is a free spin in the effective field z J m plus h, with z neighbours, and it "
                      "must reproduce the m it feels: m equals tanh of beta times z J m plus h. A self-consistency "
                      "equation."):
            self.play(FadeIn(ctr), FadeIn(nbs), Create(bonds), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(ReplacementTransform(nbs, nbm), run_time=1.5)
            self.play(FadeIn(hef), run_time=1)
            self.wait(self.t_left(0.3))
            self.play(Write(sc), Create(scb), run_time=2)
        ax = Axes(x_range=[-1.5, 1.5, 0.5], y_range=[-1.3, 1.3, 0.5], x_length=6.0, y_length=5.2,
                  axis_config={"include_ticks": False}).move_to([3.4, -0.4, 0])
        axl = MathTex("m", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1)
        tau = ValueTracker(1.6)
        line = ax.plot(lambda m: m, x_range=[-1.25, 1.25], color=WHITE, stroke_width=3)
        th = always_redraw(lambda: ax.plot(lambda m: np.tanh(m / tau.get_value()), x_range=[-1.5, 1.5],
                                           color=YELLOW, stroke_width=4))

        def dots():
            m0 = m_sol(tau.get_value())
            g = VGroup(Dot(ax.c2p(0, 0), color=WHITE if m0 == 0 else GREY_C, radius=0.09))
            if m0 > 0.02:
                g.add(Dot(ax.c2p(m0, m0), color=RED_C, radius=0.1), Dot(ax.c2p(-m0, -m0), color=RED_C, radius=0.1))
            return g

        ds = always_redraw(dots)
        tl = always_redraw(lambda: MathTex(rf"T/T_c={tau.get_value():.2f}", font_size=34).move_to(ax.c2p(-0.85, 1.15)))
        sl = Tex(r"slope at $0$: $\beta zJ=T_c/T$", font_size=28, color=YELLOW).move_to(ax.c2p(0.62, -1.15))
        with self.say("Solve it graphically at h equals zero: intersect the straight line m with the tanh curve. At "
                      "high temperature the slope of the tanh at the origin is below one, and m equals zero is the "
                      "only solution. When the slope, beta z J, passes one, two new solutions split off: "
                      "spontaneous magnetisation, below k B T c equals z J."):
            self.play(Create(ax), FadeIn(axl), Create(line), run_time=1.2)
            self.add(th, ds, tl)
            self.play(FadeIn(sl), run_time=1)
            self.wait(self.t_left(0.2))
            self.play(tau.animate.set_value(1.0), run_time=self.t_left(0.35))
            self.play(tau.animate.set_value(0.55), Write(tcq), run_time=self.t_left(0.85))
        self.clear_all()

        # ---- free energy F(m): one minimum -> two; m0(T); exponents
        bw = lambda m, t: -m * m / 2 + t * ((1 + m) / 2 * np.log((1 + m) / 2) + (1 - m) / 2 * np.log((1 - m) / 2)) + t * np.log(2)
        lx = Axes(x_range=[-1, 1, 0.5], y_range=[-0.2, 0.4, 0.1], x_length=5.8, y_length=3.8,
                  axis_config={"include_ticks": False}).move_to([-3.4, -1.3, 0])
        lxl = VGroup(MathTex("m", font_size=30).next_to(lx.x_axis, RIGHT, buff=0.1),
                     MathTex(r"F(m)/N", font_size=30).next_to(lx.y_axis, UP, buff=0.1))
        rx = Axes(x_range=[0, 1.3, 0.5], y_range=[0, 1.1, 0.5], x_length=5.0, y_length=3.8,
                  axis_config={"include_ticks": False}).move_to([3.7, -1.3, 0])
        rxl = VGroup(MathTex(r"T/T_c", font_size=30).next_to(rx.x_axis, RIGHT, buff=0.1),
                     MathTex(r"m_0", font_size=30).next_to(rx.y_axis, UP, buff=0.1))
        ts = np.linspace(0.02, 1.3, 300)
        m0c = rx.plot_line_graph(ts, [m_sol(t) for t in ts], add_vertex_dots=False, line_color=RED_C, stroke_width=4)
        tau2 = ValueTracker(1.3)
        fcur = always_redraw(lambda: lx.plot(lambda m: bw(m, tau2.get_value()), x_range=[-0.985, 0.985, 0.005],
                                             color=YELLOW, stroke_width=4))
        fmin = always_redraw(lambda: VGroup(*[Dot(lx.c2p(s * m_sol(tau2.get_value()), bw(s * m_sol(tau2.get_value()), tau2.get_value())),
                                                  color=RED_C) for s in (-1, 1)]))
        rd = always_redraw(lambda: Dot(rx.c2p(tau2.get_value(), m_sol(tau2.get_value())), color=WHITE))
        top = VGroup(
            MathTex(r"\frac{h}{k_BT}=\Big(1-\frac{T_c}{T}\Big)m+\frac{m^3}{3}", font_size=38),
            MathTex(r"\mathcal L=\frac A2(T-T_c)\,m^2+\frac B4\,m^4", font_size=38, color=YELLOW),
        ).arrange(RIGHT, buff=0.9).to_edge(UP, buff=0.35)
        fit(top, 13.2)
        ex = MathTex(r"\beta=\tfrac12,\quad\gamma=1,\quad\delta=3,\quad\alpha=0\ (\text{jump})", font_size=36, color=TEAL_B)
        ex.next_to(top, DOWN, buff=0.3)
        with self.say("Near T c, expand the tanh. The equation of state becomes h over k B T equals one minus T c "
                      "over T, times m, plus m cubed over three: the same structure as the van der Waals gas near "
                      "its critical point. The free energy as a function of m, the Landau function, turns from one "
                      "minimum into two as T falls through T c. Out come the mean-field exponents: beta one half, "
                      "gamma one, delta three, and a jump in the heat capacity."):
            self.play(Write(top[0]), run_time=2)
            self.play(Create(lx), FadeIn(lxl), Create(rx), FadeIn(rxl), run_time=1.2)
            self.add(fcur, fmin, rd)
            self.play(Write(top[1]), run_time=1.5)
            self.play(Create(m0c), run_time=1)
            self.play(tau2.animate.set_value(0.45), run_time=self.t_left(0.55), rate_func=linear)
            self.play(Write(ex), run_time=1.5)
        self.clear_all()
        lim = VGroup(
            Tex(r"mean field neglects correlated fluctuations", font_size=36, color=YELLOW),
            Tex(r"$d=1$: predicts order, exact chain has none", font_size=34),
            MathTex(r"\text{square lattice: }k_BT_c=4J\ \text{(mean field)},\ \ 2.27J\ \text{(exact)}", font_size=34),
            MathTex(r"\beta=\tfrac12\ \text{vs.}\ \tfrac18\ (d=2),\ 0.326\ (d=3)", font_size=34),
            Tex(r"exact for many neighbours (large $z$, high $d$)", font_size=34, color=TEAL_B),
        ).arrange(DOWN, buff=0.45)
        with self.say("Mean-field theory neglects correlated fluctuations. It wrongly predicts order in one "
                      "dimension, overestimates T c, four J instead of two point two seven J on the square lattice, "
                      "and gets the exponents wrong in two and three dimensions. It becomes exact when each spin "
                      "has very many neighbours."):
            for m in lim:
                self.play(FadeIn(m, shift=UP * 0.15), run_time=0.9)
                self.wait(self.t_left(0.12, minimum=0.3))
        self.clear_all()


# ========================================================================== 11
class T4C11Summary(Chapter):
    TITLE = "T4 on one screen"

    def construct(self):
        title = Tex("T4 on one screen", font_size=54).to_edge(UP, buff=0.3)
        items = [
            r"\Delta E=Q+W,\ \ \delta W=-P\,\mathrm dV",
            r"\mathrm dE=T\,\mathrm dS-P\,\mathrm dV+\mu\,\mathrm dN",
            r"F=E-TS,\ \ G=\mu N,\ \ \Phi=-PV",
            r"\Big(\frac{\partial S}{\partial V}\Big)_T=\Big(\frac{\partial P}{\partial T}\Big)_V",
            r"C_P-C_V=\frac{TV\alpha^2}{\kappa_T}",
            r"\eta_C=1-\frac{T_2}{T_1}",
            r"\frac{\mathrm dP}{\mathrm dT}=\frac{\ell}{T\Delta v},\ \ \frac{P_cv_c}{RT_c}=\frac38",
            r"\frac{\sigma}{\langle m\rangle}\propto\frac{1}{\sqrt n},\ \ n!\approx n^ne^{-n}\sqrt{2\pi n}",
            r"S=k_B\ln\Omega,\ \ p_i=\frac{e^{-\beta E_i}}{Z}",
            r"F=-k_BT\ln Z,\ \ \langle\Delta E^2\rangle=k_BT^2C_V",
            r"Z_1=\frac{V}{\lambda_T^3},\ \ \tfrac12k_BT\text{ per quadratic term}",
            r"M=N\mu\tanh\beta\mu B,\ \ Z=\lambda_+^N+\lambda_-^N",
            r"\langle n\rangle=\frac{1}{e^{\beta(\varepsilon-\mu)}\pm1},\ \ \frac{N_0}{N}=1-\Big(\frac{T}{T_c}\Big)^{3/2}",
            r"m=\tanh\big[\beta(zJm+h)\big],\ \ k_BT_c=zJ",
        ]
        cells = VGroup(*[MathTex(s, font_size=30) for s in items])
        grid = VGroup(*[VGroup(*cells[i::2]).arrange(DOWN, buff=0.36, aligned_edge=LEFT) for i in (0, 1)])
        grid.arrange(RIGHT, buff=0.9, aligned_edge=UP)
        grid.scale_to_fit_width(12.8)
        if grid.height > 6.2:
            grid.scale_to_fit_height(6.2)
        grid.next_to(title, DOWN, buff=0.45)
        with self.say("Here is the course on one screen. The first law and the fundamental form. The potentials and "
                      "their Maxwell relations, and the response functions they connect. Carnot's efficiency, and "
                      "Clausius-Clapeyron. Then statistics: one over root n, Boltzmann's entropy and the partition "
                      "function, the ideal gas and equipartition, spins and the Ising chain, Fermi and Bose "
                      "occupations, and the mean-field equation."):
            self.play(Write(title), run_time=1)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cells], lag_ratio=0.35), run_time=self.t_left())
        with self.say("If you can derive each of these and say when it stops being valid, you know T4. Pause here and "
                      "check which ones you can't write down yet. Those are your next lessons."):
            self.play(Circumscribe(grid, color=YELLOW, buff=0.2), run_time=2)
        self.wait(1.5)
        self.play(FadeOut(Group(*self.mobjects)))
