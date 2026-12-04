"""E5 Kern- und Teilchenphysik (Povh), 3-minute chapter videos for chapters 10-17, 19 and 21
(weak interaction, W and Z, Standard Model, quarkonia, light mesons, baryons, nuclear force,
structure of nuclei, nuclear energy and the Sun, accelerators and detectors).
Visuals partly copied from e5_overview_a.py / e5_overview_b.py."""
from chapter_common import *

HC = 197.327          # MeV fm
QRED, QGREEN, QBLUE = RED_C, GREEN_C, BLUE_C
PROT, NEUT = RED_D, GREY_B


# ------------------------------------------------------------- Feynman-diagram helpers (from e5_overview_a)
def fline(a, b, color=WHITE, sw=3, tip=0.11):
    """Fermion line with an arrow in the middle (direction a -> b)."""
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    t = Triangle(stroke_width=0, fill_color=color, fill_opacity=1).scale(tip)
    t.rotate(np.arctan2(d[1], d[0]) - PI / 2).move_to((a + b) / 2)
    return VGroup(Line(a, b, color=color, stroke_width=sw), t)


def wavy(a, b, color=YELLOW, amp=0.1, period=0.32, sw=3):
    """Boson line (photon, W, Z) as a sine wave from a to b."""
    a, b = np.array(a, float), np.array(b, float)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    n = np.array([-d[1], d[0], 0])
    k = max(2, int(round(L / period)))
    return ParametricFunction(lambda t: a + d * L * t + n * amp * np.sin(2 * PI * k * t),
                              t_range=[0, 1, 0.004], color=color, stroke_width=sw)


def curly(a, b, color=GREEN_C, r=0.09, n=None, sw=2.5):
    """Gluon line as a coil from a to b."""
    a, b = np.array(a, float), np.array(b, float)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    nrm = np.array([-d[1], d[0], 0])
    k = n or max(3, int(round(L / 0.22)))
    return ParametricFunction(lambda t: a + d * (L * t - r * np.sin(2 * PI * k * t)) + nrm * r * (1 - np.cos(2 * PI * k * t)),
                              t_range=[0, 1, 0.002], color=color, stroke_width=sw)


def plain_axes(xr, yr, xl, yl, **kw):
    return Axes(x_range=xr, y_range=yr, x_length=xl, y_length=yl, axis_config={"include_ticks": False}, **kw)


def tick_axes(xr, yr, xl, yl, xn=None, yn=None, fs=22):
    return Axes(x_range=xr, y_range=yr, x_length=xl, y_length=yl,
                axis_config={"include_ticks": True, "font_size": fs},
                x_axis_config={"numbers_to_include": xn or []},
                y_axis_config={"numbers_to_include": yn or []})


def mark(ok, mob, buff=0.25):
    """Green check or red cross to the right of mob."""
    if ok:
        m = VMobject(stroke_color=GREEN_C, stroke_width=6).set_points_as_corners([[-0.18, 0, 0], [-0.05, -0.15, 0], [0.2, 0.18, 0]])
    else:
        m = VGroup(Line([-0.15, -0.15, 0], [0.15, 0.15, 0]), Line([-0.15, 0.15, 0], [0.15, -0.15, 0])).set_stroke(RED_C, 6)
    return m.next_to(mob, RIGHT, buff=buff)


# =========================================================================== c10
class E5Ch10WeakPhenomenology(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c10"
    TITLE = "Phenomenology of the weak interaction"

    def construct(self):
        self.intro("Phänomenologie der schwachen Wechselwirkung",
                   "The weak interaction binds nothing, but it is the only force that changes flavour.")

        # ---- lepton families, lepton family numbers, muon decay
        fam = MathTex(r"\begin{pmatrix}\nu_e\\ e^-\end{pmatrix}\ \begin{pmatrix}\nu_\mu\\ \mu^-\end{pmatrix}\ "
                      r"\begin{pmatrix}\nu_\tau\\ \tau^-\end{pmatrix}", font_size=40).to_corner(UL, buff=0.4)
        lfn = MathTex(r"L_\ell=N(\ell^-)-N(\ell^+)+N(\nu_\ell)-N(\bar\nu_\ell)", font_size=34).next_to(fam, RIGHT, buff=0.7)
        lfn2 = Tex(r"conserved at every vertex, $\ell=e,\mu,\tau$", font_size=28, color=GREY_A).next_to(lfn, DOWN, buff=0.2)
        A1 = np.array([-4.5, 0.0, 0])
        A2 = np.array([-3.1, -1.7, 0])
        mu = fline([-6.7, 0.0, 0], A1, color=BLUE_C)
        nm = fline(A1, [-1.8, 1.0, 0], color=GREEN_C)
        W1 = wavy(A1, A2, color=ORANGE)
        el = fline(A2, [-1.1, -0.9, 0], color=BLUE_C)
        ne = fline([-1.1, -2.7, 0], A2, color=GREEN_C)
        ml = VGroup(MathTex(r"\mu^-", font_size=32).next_to(mu, UP, buff=0.08),
                    MathTex(r"\nu_\mu", font_size=32).next_to(nm[0].get_end(), RIGHT, buff=0.1),
                    MathTex(r"W^-", font_size=30, color=ORANGE).next_to(W1.get_center(), LEFT, buff=0.25),
                    MathTex(r"e^-", font_size=32).next_to(el[0].get_end(), RIGHT, buff=0.1),
                    MathTex(r"\bar\nu_e", font_size=32).next_to([-1.1, -2.7, 0], RIGHT, buff=0.1))
        r1 = MathTex(r"\mu^-\to e^-\,\bar\nu_e\,\nu_\mu", font_size=36).move_to([3.3, 0.6, 0])
        r1a = MathTex(r"L_\mu:\ 1\to0+0+1", font_size=30, color=GREY_A).next_to(r1, DOWN, buff=0.2).align_to(r1, LEFT)
        r1b = MathTex(r"L_e:\ 0\to1-1+0", font_size=30, color=GREY_A).next_to(r1a, DOWN, buff=0.12).align_to(r1, LEFT)
        r2 = MathTex(r"\mu^-\to e^-\,\gamma", font_size=36).next_to(r1b, DOWN, buff=0.5).align_to(r1, LEFT)
        r2a = MathTex(r"L_\mu:\ 1\to0,\quad L_e:\ 0\to1", font_size=30, color=GREY_A).next_to(r2, DOWN, buff=0.2).align_to(r1, LEFT)
        ok1, no2 = mark(True, r1, 0.4), mark(False, r2, 0.4)
        with self.say("Leptons come in three families, each with its own neutrino. Every lepton family number "
                      "(Leptonfamilienzahl) is conserved at every vertex. "
                      "In muon decay the muon turns into its neutrino by emitting a W minus, which becomes an electron "
                      "and an electron antineutrino."):
            self.play(Write(fam), Write(lfn), FadeIn(lfn2), run_time=2.5)
            self.play(Create(mu), Create(W1), Create(nm), run_time=1.5)
            self.play(Create(el), Create(ne), FadeIn(ml), run_time=self.t_left())
        with self.say("Check it. L mu is one before and one after; electron and antineutrino cancel in L e. Allowed. Muon "
                      "to electron plus photon would change both: forbidden."):
            self.play(Write(r1), run_time=1)
            self.play(FadeIn(r1a), FadeIn(r1b), Create(ok1), run_time=self.t_left(0.45))
            self.play(Write(r2), FadeIn(r2a), run_time=1.2)
            self.play(Create(no2), run_time=self.t_left())
        self.clear_all()

        # ---- why weak: propagator, Fermi constant, E^5
        prop = MathTex(r"\frac{g^2}{Q^2c^2+M_W^2c^4}\ \xrightarrow{\ Q^2\ll M_W^2c^2\ }\ \frac{g^2}{M_W^2c^4}", font_size=40
                       ).to_edge(UP, buff=0.4)
        ax = tick_axes([0, 300, 100], [0, 1.1, 0.5], 5.6, 3.4, xn=[100, 200, 300], yn=[0.5, 1]).move_to([-3.4, -1.2, 0])
        xl = MathTex(r"Q\ (\text{GeV}/c)", font_size=26).next_to(ax.x_axis, DOWN, buff=0.4).align_to(ax.x_axis, RIGHT)
        yl = MathTex(r"\frac{M_W^2c^2}{Q^2+M_W^2c^2}", font_size=28).next_to(ax.y_axis, UP, buff=0.1).shift(RIGHT * 0.6)
        pc = ax.plot(lambda q: 80.4 ** 2 / (q * q + 80.4 ** 2), x_range=[0, 300, 1], color=ORANGE, stroke_width=4)
        flat = Tex(r"flat: point coupling", font_size=26, color=GREY_B).next_to(ax.c2p(40, 1.0), RIGHT, buff=0.1)
        mw = DashedLine(ax.c2p(80.4, 0), ax.c2p(80.4, 0.5), color=GREY_B)
        mwl = MathTex(r"M_W", font_size=26).next_to(ax.c2p(80.4, 0.2), LEFT, buff=0.1)
        gf = VGroup(MathTex(r"\frac{G_F}{(\hbar c)^3}=1.166\cdot10^{-5}\ \text{GeV}^{-2}", font_size=36, color=YELLOW),
                    MathTex(r"\Gamma_\mu=\frac{\hbar}{\tau_\mu}=\frac{G_F^2\,(m_\mu c^2)^5}{192\pi^3(\hbar c)^6}", font_size=38),
                    MathTex(r"\Gamma\propto G_F^2E_0^5\quad(\text{Sargent})", font_size=34, color=GREY_A)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([3.5, -0.6, 0])
        with self.say("Why so weak? Because the W is heavy. Its propagator is flat at low momentum transfer, and the "
                      "exchange shrinks to a point: Fermi's constant, one point one six six times ten to the "
                      "minus five per GeV squared. Rates go like G F squared times energy to the "
                      "fifth."):
            self.play(Write(prop), Create(ax), FadeIn(xl), FadeIn(yl), run_time=2.5)
            self.play(Create(pc), Create(mw), FadeIn(mwl), run_time=2)
            self.play(FadeIn(flat), Write(gf[0]), run_time=self.t_left(0.4))
            self.play(Write(gf[1]), run_time=2)
            self.play(FadeIn(gf[2]), run_time=self.t_left())
        self.clear_all()

        # ---- worked example: tau lifetime from universality; Cabibbo
        axb = plain_axes([0, 5.4, 1], [0, 1.2, 1], 5.6, 2.4).move_to([-3.6, 1.2, 0])
        names = [r"e\bar\nu_e", r"\mu\bar\nu_\mu", r"d\bar u", r"d\bar u", r"d\bar u"]
        cols = [BLUE_C, TEAL_C, QRED, QGREEN, QBLUE]
        bars = VGroup()
        for i, (n_, c) in enumerate(zip(names, cols)):
            r = Rectangle(width=0.7, height=axb.c2p(0, 1)[1] - axb.c2p(0, 0)[1], stroke_width=0, fill_color=c,
                          fill_opacity=0.8).move_to(axb.c2p(0.7 + i, 0), aligned_edge=DOWN)
            bars.add(VGroup(r, MathTex(n_, font_size=28, color=c).next_to(r, DOWN, buff=0.12)))
        bh = Tex(r"$\tau^-\to\nu_\tau\,W^-$: five equal channels", font_size=28, color=GREY_A).next_to(axb, UP, buff=0.2)
        col3 = Brace(VGroup(*[b[1] for b in bars[2:]]), DOWN, buff=0.1)
        col3l = Tex("3 colours", font_size=26, color=GREY_B).next_to(col3, DOWN, buff=0.08)
        tx = VGroup(MathTex(r"\Gamma_\tau\approx5\Big(\frac{m_\tau}{m_\mu}\Big)^5\Gamma_\mu", font_size=36),
                    MathTex(r"\tau_\tau\approx\frac{\tau_\mu}{5}\Big(\frac{m_\mu}{m_\tau}\Big)^5=\frac{2.197\ \mu\text{s}}{5\cdot1.35\cdot10^6}",
                            font_size=34),
                    MathTex(r"=3.3\cdot10^{-13}\ \text{s}\quad(\text{measured }2.9)", font_size=34, color=YELLOW)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.4, 1.3, 0])
        # Cabibbo rotation
        O = np.array([-5.2, -3.1, 0])
        th = np.radians(13)
        dax = Arrow(O, O + RIGHT * 1.9, buff=0, color=GREY_B, stroke_width=3)
        sax = Arrow(O, O + UP * 1.3, buff=0, color=GREY_B, stroke_width=3)
        dl = MathTex("d", font_size=30, color=GREY_B).next_to(dax, RIGHT, buff=0.08)
        sl = MathTex("s", font_size=30, color=GREY_B).next_to(sax, UP, buff=0.08)
        dp = Arrow(O, O + 1.9 * np.array([np.cos(th), np.sin(th), 0]), buff=0, color=YELLOW, stroke_width=5)
        dpl = MathTex("d'", font_size=30, color=YELLOW).next_to(dp.get_end(), UR, buff=0.05)
        arc = Arc(radius=0.9, start_angle=0, angle=th, arc_center=O, color=YELLOW)
        thl = MathTex(r"\theta_C", font_size=24, color=YELLOW).next_to(arc, RIGHT, buff=0.08).shift(UP * 0.02)
        cab = VGroup(MathTex(r"|d'\rangle=\cos\theta_C\,|d\rangle+\sin\theta_C\,|s\rangle,\quad \sin\theta_C\approx0.22",
                             font_size=34),
                     Tex(r"$s\leftrightarrow u$ suppressed by $\tan^2\theta_C\approx1/20$", font_size=30, color=GREY_A)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([1.6, -2.5, 0])
        with self.say("Worked example: the tau lifetime. Its W has five equal channels: electron, muon, and down anti-up "
                      "in three colours. Each is the muon width times the mass ratio to the fifth, one point three five "
                      "million. So the tau lives the muon lifetime over five, divided by that: three point three times ten "
                      "to the minus thirteen seconds; measured, two point nine. Colours really "
                      "count."):
            self.play(Create(axb), FadeIn(bh), run_time=1.2)
            self.play(LaggedStart(*[GrowFromEdge(b[0], DOWN) for b in bars], lag_ratio=0.3),
                      LaggedStart(*[FadeIn(b[1]) for b in bars], lag_ratio=0.3), run_time=self.t_left(0.25))
            self.play(GrowFromCenter(col3), FadeIn(col3l), Write(tx[0]), run_time=self.t_left(0.3))
            self.play(Write(tx[1]), run_time=self.t_left(0.55))
            self.play(Write(tx[2]), run_time=self.t_left())
        with self.say("Quarks couple through a rotated state, d prime, with the Cabibbo angle: sine theta C is zero point "
                      "two two. Strangeness-changing decays are about twenty times rarer."):
            self.play(GrowArrow(dax), GrowArrow(sax), FadeIn(dl), FadeIn(sl), run_time=1)
            self.play(GrowArrow(dp), Create(arc), FadeIn(dpl), FadeIn(thl), Write(cab[0]), run_time=self.t_left(0.6))
            self.play(FadeIn(cab[1]), run_time=self.t_left())
        self.clear_all()

        # ---- neutrino oscillations: phasor sum and probability
        theta = np.radians(32)
        c2, s2 = np.cos(theta) ** 2, np.sin(theta) ** 2
        s22 = np.sin(2 * theta) ** 2
        dm2 = 2.5e-3
        LE = ValueTracker(0.0)

        def phi():
            return 2 * 1.267 * dm2 * LE.get_value()

        Op = np.array([-5.6, -1.4, 0])
        S = 2.6
        circ = DashedVMobject(Arc(radius=S, start_angle=-PI / 2.6, angle=PI / 1.3, arc_center=Op), num_dashes=30
                              ).set_stroke(GREY_D, 2)
        a1 = Arrow(Op, Op + RIGHT * S * c2, buff=0, color=BLUE_C, stroke_width=5, max_tip_length_to_length_ratio=0.12)
        a2 = always_redraw(lambda: Arrow(Op + RIGHT * S * c2, Op + RIGHT * S * c2 + S * s2 * np.array([np.cos(-phi()), np.sin(-phi()), 0]),
                                         buff=0, color=GREEN_C, stroke_width=5, max_tip_length_to_length_ratio=0.3))
        res = always_redraw(lambda: Arrow(Op, Op + S * np.array([c2 + s2 * np.cos(-phi()), s2 * np.sin(-phi()), 0]),
                                          buff=0, color=YELLOW, stroke_width=4, max_tip_length_to_length_ratio=0.1))
        la1 = MathTex(r"\cos^2\theta", font_size=26, color=BLUE_C).next_to(Op + RIGHT * S * c2 / 2, DOWN, buff=0.35)
        la2 = MathTex(r"\sin^2\theta\,e^{-i\Delta E\,t/\hbar}", font_size=26, color=GREEN_C).move_to(Op + np.array([2.5, 1.75, 0]))
        lres = Tex(r"amplitude $\langle\nu_e|\nu(t)\rangle$", font_size=26, color=YELLOW).move_to(Op + np.array([1.2, -1.95, 0]))
        st = VGroup(MathTex(r"|\nu_e\rangle=\cos\theta\,|\nu_1\rangle+\sin\theta\,|\nu_2\rangle,\qquad "
                            r"E_2-E_1=\frac{\Delta m^2c^4}{2E}", font_size=32),
                    MathTex(r"P_{\nu_e\to\nu_\mu}=\sin^22\theta\,\sin^2\!\Big(\frac{\Delta m^2c^4\,L}{4\hbar c\,E}\Big)", font_size=36,
                            color=YELLOW)).arrange(DOWN, buff=0.25).to_edge(UP, buff=0.3)
        axo = tick_axes([0, 2500, 500], [0, 1.05, 0.5], 6.0, 3.0, xn=[1000, 2000], yn=[0.5, 1]).move_to([3.4, -1.3, 0])
        oxl = MathTex(r"L/E\ (\text{km/GeV})", font_size=24).next_to(axo.x_axis, DOWN, buff=0.4).align_to(axo.x_axis, RIGHT)
        oyl = MathTex(r"P_{\nu_e\to\nu_\mu}", font_size=26).next_to(axo.y_axis, UP, buff=0.1)
        po = always_redraw(lambda: axo.plot(lambda x: s22 * np.sin(1.267 * dm2 * x) ** 2,
                                            x_range=[0, max(LE.get_value(), 1), 4], color=TEAL_C, stroke_width=4))
        avg = DashedLine(axo.c2p(0, s22 / 2), axo.c2p(2500, s22 / 2), color=GREY_B, stroke_width=2)
        avgl = MathTex(r"\tfrac12\sin^22\theta", font_size=24, color=GREY_B).next_to(axo.c2p(2500, s22 / 2), UP, buff=0.08)
        pit = VGroup(Tex(r"Pitfall: Povh's (10.27) is misprinted.", font_size=26, color=RED_B),
                     Tex(r"Square the amplitude: $P=|\langle\nu_\mu|\nu(t)\rangle|^2\le1$", font_size=26, color=RED_B)
                     ).arrange(DOWN, buff=0.12).move_to([3.4, 1.05, 0])
        with self.say("Neutrinos oscillate. An electron neutrino is a mix of two mass states. Each part runs with its own "
                      "energy, and the energies differ by delta m squared c to the fourth over two E. The amplitude to "
                      "find an electron neutrino again is the sum of the two arrows."):
            self.play(Write(st[0]), run_time=2.5)
            self.play(Create(circ), GrowArrow(a1), FadeIn(la1), run_time=1)
            self.add(a2, res)
            self.play(FadeIn(la2), FadeIn(lres), LE.animate.set_value(150), run_time=self.t_left(), rate_func=linear)
        with self.say("Square it: the probability to find a muon neutrino is sine squared two theta, times sine squared of "
                      "delta m squared c to the fourth L over four h bar c E. Povh's equation ten twenty-seven "
                      "is misprinted here. Far away it averages to one half of sine squared two "
                      "theta. Oscillations need a mass difference, so they prove that neutrinos have mass."):
            self.play(Write(st[1]), Create(axo), FadeIn(oxl), FadeIn(oyl), run_time=2.5)
            self.add(po)
            self.play(FadeIn(pit), LE.animate.set_value(1300), run_time=self.t_left(0.45), rate_func=linear)
            self.play(Create(avg), FadeIn(avgl), LE.animate.set_value(2500), run_time=self.t_left(), rate_func=linear)
        self.clear_all()

        # ---- parity violation and helicity suppression of pi -> e nu
        mir = DashedLine([0, 2.5, 0], [0, -0.5, 0], color=GREY_B)
        mirl = Tex("mirror (P)", font_size=26, color=GREY_B).next_to(mir, DOWN, buff=0.1)

        def nu(c, pdir, sdir, col):
            return VGroup(Dot(c, radius=0.18, color=col),
                          Arrow(c, c + 1.6 * pdir, buff=0.18, color=col, stroke_width=6),
                          Arrow(c + 0.55 * UP, c + 0.55 * UP + 0.9 * sdir, buff=0, color=WHITE, stroke_width=4,
                                max_tip_length_to_length_ratio=0.3))
        n_l = nu(np.array([-3.4, 1.1, 0]), RIGHT, LEFT, GREEN_C)
        n_r = nu(np.array([3.4, 1.1, 0]), LEFT, LEFT, GREEN_C)
        l_l = Tex(r"$\nu$: helicity $-1$, observed", font_size=28, color=GREEN_C).next_to(n_l, DOWN, buff=0.3)
        l_r = Tex(r"helicity $+1$: never observed", font_size=28, color=RED_C).next_to(n_r, DOWN, buff=0.3)
        cr = Cross(n_r, stroke_color=RED_C, stroke_width=5).scale(0.7)
        va = Tex(r"$W$ couples to left-handed fermions and right-handed antifermions ($V-A$)", font_size=32,
                 color=YELLOW).to_edge(UP, buff=0.3)
        with self.say("Last, parity. The W couples only to left-handed fermions and right-handed antifermions, so parity "
                      "is violated maximally. A neutrino always has helicity minus one; its mirror image never occurs."):
            self.play(Write(va), run_time=2)
            self.play(FadeIn(n_l), FadeIn(l_l), run_time=1.2)
            self.play(Create(mir), FadeIn(mirl), TransformFromCopy(n_l, n_r), run_time=1.8)
            self.play(FadeIn(l_r), Create(cr), run_time=self.t_left())
        P0 = np.array([-3.9, -2.0, 0])
        pi_ = Dot(P0, radius=0.2, color=ORANGE)
        pil = MathTex(r"\pi^-", font_size=30, color=ORANGE).next_to(pi_, UP, buff=0.12)
        lep = VGroup(Dot(P0 + LEFT * 1.6, radius=0.12, color=BLUE_C),
                     Arrow(P0 + LEFT * 0.3, P0 + LEFT * 1.35, buff=0, color=BLUE_C, stroke_width=5),
                     Arrow(P0 + LEFT * 1.6 + DOWN * 0.45, P0 + LEFT * 2.3 + DOWN * 0.45, buff=0, color=WHITE, stroke_width=4,
                           max_tip_length_to_length_ratio=0.3))
        anu = VGroup(Dot(P0 + RIGHT * 1.6, radius=0.12, color=GREEN_C),
                     Arrow(P0 + RIGHT * 0.3, P0 + RIGHT * 1.35, buff=0, color=GREEN_C, stroke_width=5),
                     Arrow(P0 + RIGHT * 1.6 + DOWN * 0.45, P0 + RIGHT * 2.3 + DOWN * 0.45, buff=0, color=WHITE, stroke_width=4,
                           max_tip_length_to_length_ratio=0.3))
        lepl = MathTex(r"\ell^-\ (h=+1)", font_size=28, color=BLUE_C).next_to(lep[0], UP, buff=0.15)
        anul = MathTex(r"\bar\nu_\ell\ (h=+1)", font_size=28, color=GREEN_C).next_to(anu[0], UP, buff=0.15)
        spl = Tex("spin", font_size=24).next_to(anu[2], DOWN, buff=0.05)
        rat = VGroup(MathTex(r"\frac{\Gamma(\pi^-\to e^-\bar\nu_e)}{\Gamma(\pi^-\to\mu^-\bar\nu_\mu)}="
                             r"\frac{m_e^2}{m_\mu^2}\Big(\frac{m_\pi^2-m_e^2}{m_\pi^2-m_\mu^2}\Big)^2", font_size=32),
                     MathTex(r"=2.34\cdot10^{-5}\cdot5.49=1.28\cdot10^{-4}", font_size=32, color=YELLOW)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.3, -2.2, 0])
        with self.say("So the pion decays to a muon, not an electron: spin zero forces the charged "
                      "lepton into the wrong helicity, which costs a factor that vanishes for massless leptons. The ratio "
                      "is one point two eight times ten to the minus four."):
            self.play(FadeOut(VGroup(mir, mirl, n_r, l_r, cr)), n_l.animate.shift(RIGHT * 3.4), l_l.animate.shift(RIGHT * 3.4),
                      FadeIn(pi_), FadeIn(pil), run_time=1)
            self.play(FadeIn(lep), FadeIn(anu), FadeIn(lepl), FadeIn(anul), FadeIn(spl), run_time=1.5)
            self.play(Write(rat[0]), run_time=self.t_left(0.5))
            self.play(Write(rat[1]), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$L_e,\ L_\mu,\ L_\tau$ conserved at every vertex", "Check the lepton family numbers at every vertex."),
            (r"$G_F\propto g^2/M_W^2$,\ \ $\Gamma\propto G_F^2E_0^5$",
             "Weak because the W is heavy; rates go like G F squared times energy to the fifth."),
            (r"$P=\sin^22\theta\,\sin^2\!\big(1.27\,\Delta m^2L/E\big)$",
             "Oscillations measure the mixing angle and delta m squared, never the masses themselves."),
            (r"$V-A$: left-handed $\nu$, right-handed $\bar\nu$",
             "The W sees only left-handed particles and right-handed antiparticles."),
        ])


# =========================================================================== c11
class E5Ch11WeakBosons(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c11"
    TITLE = "Exchange bosons of the weak interaction"

    def construct(self):
        self.intro("Austauschbosonen der schwachen Wechselwirkung",
                   "The W and Z were predicted from low-energy data, then found. This chapter: how they decay, how "
                   "electroweak mixing fixes their masses, and how the Z counts the neutrino families.")

        # ---- W production and decay channels
        V1, V2 = np.array([-4.4, 1.0, 0]), np.array([-2.6, 1.0, 0])
        q1 = fline([-6.0, 2.2, 0], V1, color=QRED)
        q2 = fline(V1, [-6.0, -0.2, 0], color=QBLUE)
        Wl = wavy(V1, V2, color=ORANGE)
        l1 = fline(V2, [-1.0, 2.2, 0], color=BLUE_C)
        l2 = fline([-1.0, -0.2, 0], V2, color=GREEN_C)
        fl = VGroup(MathTex("d", font_size=32).next_to([-6.0, 2.2, 0], LEFT, buff=0.1),
                    MathTex(r"\bar u", font_size=32).next_to([-6.0, -0.2, 0], LEFT, buff=0.1),
                    MathTex(r"W^-", font_size=30, color=ORANGE).next_to(Wl, UP, buff=0.15),
                    MathTex(r"e^-", font_size=32).next_to([-1.0, 2.2, 0], RIGHT, buff=0.1),
                    MathTex(r"\bar\nu_e", font_size=32).next_to([-1.0, -0.2, 0], RIGHT, buff=0.1))
        ppbar = Tex(r"$p\bar p$ collider (CERN 1983):\\ valence $q$ and $\bar q$", font_size=28, color=GREY_A
                    ).move_to([-3.6, -1.4, 0])
        axb = plain_axes([0, 9.6, 1], [0, 1.2, 1], 6.2, 1.8).move_to([3.4, 1.6, 0])
        chans = [(r"e\bar\nu", BLUE_C), (r"\mu\bar\nu", BLUE_C), (r"\tau\bar\nu", BLUE_C)] + \
                [(r"d\bar u", c) for c in (QRED, QGREEN, QBLUE)] + [(r"s\bar c", c) for c in (QRED, QGREEN, QBLUE)]
        bars = VGroup()
        for i, (n_, c) in enumerate(chans):
            r = Rectangle(width=0.5, height=axb.c2p(0, 1)[1] - axb.c2p(0, 0)[1], stroke_width=0, fill_color=c,
                          fill_opacity=0.8).move_to(axb.c2p(0.6 + i, 0), aligned_edge=DOWN)
            bars.add(VGroup(r, MathTex(n_, font_size=24, color=c).next_to(r, DOWN, buff=0.1)))
        bt = Tex(r"$W^-$ decays: 9 equal channels", font_size=28, color=GREY_A).next_to(axb, UP, buff=0.15)
        br = VGroup(MathTex(r"\text{BR}(W\to e\nu)=\tfrac19=11\%", font_size=32),
                    MathTex(r"\text{BR}(W\to\text{hadrons})=\tfrac69=67\%", font_size=32),
                    Tex(r"($t$ too heavy; measured: 10.8\,\% and 67\,\%)", font_size=26, color=GREY_B)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).next_to(axb, DOWN, buff=0.75).align_to(axb, LEFT)
        with self.say("Real W and Z bosons are made when a quark meets an antiquark at the boson mass. The discovery "
                      "machine collided protons with antiprotons, to get valence antiquarks. To predict the W decays, "
                      "count channels: three lepton pairs, and two quark pairs in three colours each, the top being too "
                      "heavy. Nine equal channels: each lepton gets one ninth, hadrons two thirds."):
            self.play(Create(q1), Create(q2), FadeIn(fl[:2]), run_time=1.2)
            self.play(Create(Wl), FadeIn(fl[2]), run_time=0.8)
            self.play(Create(l1), Create(l2), FadeIn(fl[3:]), FadeIn(ppbar), run_time=self.t_left(0.3))
            self.play(Create(axb), FadeIn(bt), LaggedStart(*[GrowFromEdge(b[0], DOWN) for b in bars], lag_ratio=0.15),
                      LaggedStart(*[FadeIn(b[1]) for b in bars], lag_ratio=0.15), run_time=self.t_left(0.6))
            self.play(Write(br[0]), Write(br[1]), FadeIn(br[2]), run_time=self.t_left())
        self.clear_all()

        # ---- Jacobian peak
        MW, GW = 80.4, 2.1
        pts = np.linspace(0.5, 55, 400)
        rng = np.random.default_rng(1)
        # W at rest, isotropic in cos(theta); smear with the Breit-Wigner width and a transverse boost
        m = MW + GW / 2 * np.tan(PI * (rng.random(200000) - 0.5))
        m = m[(m > 60) & (m < 100)]
        ct = rng.uniform(-1, 1, m.size)
        pt = m / 2 * np.sqrt(1 - ct ** 2) + rng.normal(0, 1.2, m.size)
        hist, edges = np.histogram(pt, bins=110, range=(0, 55))
        cen = (edges[:-1] + edges[1:]) / 2
        hist = hist / hist.max()
        ideal = lambda p: (p / (MW / 2)) / np.sqrt(max((MW / 2) ** 2 - p * p, 1e-6))
        axj = tick_axes([0, 55, 10], [0, 1.15, 0.5], 7.4, 4.0, xn=[10, 20, 30, 40, 50]).move_to([-2.0, -0.9, 0])
        jx = MathTex(r"p_t\ (\text{GeV}/c)", font_size=26).next_to(axj.x_axis, DOWN, buff=0.4).align_to(axj.x_axis, RIGHT)
        jy = MathTex(r"\mathrm d\sigma/\mathrm dp_t", font_size=26).next_to(axj.y_axis, UP, buff=0.1)
        idc = axj.plot(lambda p: min(1.12, 0.14 * ideal(p)), x_range=[0.5, 40.15, 0.05], color=GREY_B, stroke_width=2.5)
        smc = VMobject(color=YELLOW, stroke_width=4).set_points_smoothly([axj.c2p(c, h) for c, h in zip(cen, hist)])
        edge = DashedLine(axj.c2p(MW / 2, 0), axj.c2p(MW / 2, 1.12), color=ORANGE)
        edl = MathTex(r"\frac{M_Wc}{2}", font_size=30, color=ORANGE).next_to(axj.c2p(MW / 2, 1.12), RIGHT, buff=0.12)
        jeq = VGroup(MathTex(r"p_t=\frac{M_Wc}{2}\sin\theta", font_size=34),
                     MathTex(r"\frac{\mathrm d\sigma}{\mathrm dp_t}\propto\frac{p_t}{\sqrt{(M_Wc/2)^2-p_t^2}}", font_size=34),
                     MathTex(r"M_W=80.4\ \text{GeV}/c^2", font_size=34, color=YELLOW),
                     MathTex(r"M_Z=91.2\ \text{GeV}/c^2", font_size=34, color=YELLOW)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([4.6, 0.6, 0])
        idl = Tex("ideal", font_size=24, color=GREY_B).next_to(axj.c2p(36, 0.95), LEFT, buff=0.1)
        sml = Tex(r"width,\\ motion", font_size=24, color=YELLOW).move_to(axj.c2p(46, 0.5))
        with self.say("The W decays to a lepton and a neutrino, which escapes: missing transverse momentum. The lepton's "
                      "transverse momentum is half the W mass times sine theta, and most decays pile up just below the "
                      "maximum, the Jacobian peak. Its edge gives the W mass, eighty point four GeV; the Z, seen as a "
                      "lepton pair, has ninety-one point two."):
            self.play(Create(axj), FadeIn(jx), FadeIn(jy), Write(jeq[0]), run_time=2)
            self.play(Create(idc), FadeIn(idl), Write(jeq[1]), run_time=self.t_left(0.35))
            self.play(Create(edge), FadeIn(edl), run_time=1)
            self.play(Create(smc), FadeIn(sml), run_time=self.t_left(0.5))
            self.play(Write(jeq[2]), run_time=1.2)
            self.play(Write(jeq[3]), run_time=self.t_left())
        self.clear_all()

        # ---- electroweak mixing
        O = np.array([-4.3, -1.2, 0])
        R = 2.6
        ang = ValueTracker(0.0)
        thW = np.arcsin(np.sqrt(0.231))
        bax = Arrow(O, O + RIGHT * R, buff=0, color=GREY_B, stroke_width=3)
        wax = Arrow(O, O + UP * R, buff=0, color=GREY_B, stroke_width=3)
        bl = MathTex("B^0", font_size=32, color=GREY_B).next_to(bax, RIGHT, buff=0.1)
        wl = MathTex("W^0", font_size=32, color=GREY_B).next_to(wax, UP, buff=0.1)
        gam = always_redraw(lambda: Arrow(O, O + R * np.array([np.cos(ang.get_value()), np.sin(ang.get_value()), 0]), buff=0,
                                          color=YELLOW, stroke_width=5))
        zz = always_redraw(lambda: Arrow(O, O + R * np.array([-np.sin(ang.get_value()), np.cos(ang.get_value()), 0]), buff=0,
                                         color=TEAL_C, stroke_width=5))
        gl = always_redraw(lambda: MathTex(r"\gamma", font_size=34, color=YELLOW).move_to(
            O + (R + 0.35) * np.array([np.cos(ang.get_value()), np.sin(ang.get_value()), 0])))
        zl = always_redraw(lambda: MathTex("Z^0", font_size=32, color=TEAL_C).move_to(
            O + (R + 0.4) * np.array([-np.sin(ang.get_value()), np.cos(ang.get_value()), 0])))
        arc = always_redraw(lambda: Arc(radius=1.1, start_angle=0, angle=max(ang.get_value(), 1e-3), arc_center=O, color=YELLOW))
        thl = MathTex(r"\theta_W", font_size=28, color=YELLOW).move_to(O + 1.45 * np.array([np.cos(thW / 2), np.sin(thW / 2), 0]))
        ew = VGroup(MathTex(r"|\gamma\rangle=\cos\theta_W|B^0\rangle+\sin\theta_W|W^0\rangle", font_size=32),
                    MathTex(r"|Z^0\rangle=-\sin\theta_W|B^0\rangle+\cos\theta_W|W^0\rangle", font_size=32),
                    MathTex(r"e=g\sin\theta_W,\qquad M_W=M_Z\cos\theta_W", font_size=36, color=YELLOW),
                    MathTex(r"\sin^2\theta_W\approx0.23", font_size=32, color=GREY_A)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([2.6, 1.8, 0])
        mw = VGroup(MathTex(r"M_W^2c^4=\frac{\pi\alpha}{\sqrt2\,\sin^2\theta_W}\,\frac{(\hbar c)^3}{G_F}", font_size=34),
                    MathTex(r"\alpha=\tfrac1{128}:\ M_Wc^2=80.2\ \text{GeV},\ M_Zc^2=91.5\ \text{GeV}", font_size=30,
                            color=YELLOW)).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([2.6, -1.9, 0])
        with self.say("Electroweak unification (elektroschwache Vereinigung): a weak isospin triplet boson W zero and a "
                      "singlet B zero mix. Rotated by the Weinberg angle, they become the photon and the Z. The electric "
                      "charge is g sine theta W, and M W equals M Z cos theta W, with sine squared theta W about zero "
                      "point two three."):
            self.play(GrowArrow(bax), GrowArrow(wax), FadeIn(bl), FadeIn(wl), run_time=1)
            self.add(gam, zz, gl, zl, arc)
            self.play(ang.animate.set_value(thW), Write(ew[0]), Write(ew[1]), run_time=self.t_left(0.45))
            self.play(FadeIn(thl), Write(ew[2]), run_time=self.t_left(0.6))
            self.play(FadeIn(ew[3]), run_time=self.t_left())
        with self.say("Worked example: put e equals g sine theta W into Fermi's constant and solve for the W mass. With "
                      "alpha one over one hundred twenty-eight at that scale, you get eighty point two GeV, and ninety-one "
                      "point five for the Z: predicted before the discovery."):
            self.play(Write(mw[0]), run_time=self.t_left(0.45))
            self.play(Write(mw[1]), run_time=self.t_left())
        self.clear_all()

        # ---- Z line shape and the number of neutrinos (curves from e5_overview_b)
        Mz = 91.1876
        Ge, Gh, Gn = 0.08398, 1.7444, 0.1672

        def zsig(rs, N):
            s = rs * rs
            Gt = Gh + 3 * Ge + N * Gn
            return 12 * PI * Ge * Gh / ((s - Mz ** 2) ** 2 + Mz ** 2 * Gt ** 2) * 0.3894e6
        axz = tick_axes([88, 95, 1], [0, 50, 10], 5.8, 3.8, xn=[88, 90, 92, 94], yn=[10, 20, 30, 40, 50]).move_to([-3.3, -0.5, 0])
        zxl = MathTex(r"\sqrt s\ (\text{GeV})", font_size=26).next_to(axz.x_axis, DOWN, buff=0.4).align_to(axz.x_axis, RIGHT)
        zyl = MathTex(r"\sigma(e^+e^-\to\text{hadrons})\ (\text{nb})", font_size=26).next_to(axz.y_axis, UP, buff=0.1).shift(RIGHT * 1.2)
        zc = VGroup(*[axz.plot(lambda r, N=N: zsig(r, N), x_range=[88, 95, 0.02], color=c, stroke_width=s)
                      for N, c, s in ((2, GREY_B, 2.5), (3, YELLOW, 4), (4, GREY_B, 2.5))])
        zl = VGroup(MathTex(r"N_\nu=2", font_size=24, color=GREY_B).next_to(axz.c2p(91.19, zsig(91.19, 2)), RIGHT, buff=0.15),
                    MathTex(r"3", font_size=26, color=YELLOW).next_to(axz.c2p(92.45, zsig(92.45, 3)), RIGHT, buff=0.12),
                    MathTex(r"4", font_size=24, color=GREY_B).next_to(axz.c2p(91.19, zsig(91.19, 4)), DOWN, buff=0.1))
        zeq = VGroup(MathTex(r"\sigma^\text{peak}_f=\frac{12\pi(\hbar c)^2}{M_Z^2c^4}\,\frac{\Gamma_e\Gamma_f}{\Gamma_\text{tot}^2}",
                             font_size=34),
                     MathTex(r"\Gamma_\text{tot}=2495\ \text{MeV}", font_size=32),
                     MathTex(r"\Gamma_\text{inv}=\Gamma_\text{tot}-\Gamma_\text{had}-3\Gamma_\ell", font_size=32),
                     MathTex(r"=2495-1744-3\cdot84=499\ \text{MeV}", font_size=32),
                     MathTex(r"N_\nu=\frac{\Gamma_\text{inv}}{\Gamma_\nu}=\frac{499}{166}=3.0", font_size=36, color=YELLOW)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([3.6, 0.2, 0])
        with self.say("The Z counts the neutrino families. Every neutrino the Z can decay into widens the resonance and "
                      "lowers its peak. LEP measured the total width, two thousand four hundred ninety-five MeV. Subtract "
                      "the hadronic and three leptonic widths: four hundred ninety-nine MeV are invisible. Divided by one "
                      "hundred sixty-six MeV per neutrino: three light neutrinos, three generations."):
            self.play(Create(axz), FadeIn(zxl), FadeIn(zyl), Write(zeq[0]), run_time=2)
            self.play(Create(zc), FadeIn(zl), run_time=self.t_left(0.25))
            self.play(Write(zeq[1]), run_time=self.t_left(0.2))
            self.play(Write(zeq[2]), Write(zeq[3]), run_time=self.t_left(0.55))
            self.play(Write(zeq[4]), run_time=self.t_left())
        self.clear_all()

        # ---- Higgs: spontaneous symmetry breaking
        axh = plain_axes([-1.6, 1.6, 1], [-0.6, 1.2, 1], 6.4, 3.6).move_to([-3.2, -0.6, 0])
        V = lambda f: f ** 4 - 1.4 * f ** 2 + 0.0
        vmin = np.sqrt(0.7)
        hc = axh.plot(V, x_range=[-1.45, 1.45, 0.01], color=BLUE_C, stroke_width=4)
        hxl = MathTex(r"\phi", font_size=30).next_to(axh.x_axis, RIGHT, buff=0.1)
        hyl = MathTex(r"V(\phi)", font_size=28).next_to(axh.y_axis, UP, buff=0.1)
        bx = ValueTracker(0.02)
        ball = always_redraw(lambda: Dot(axh.c2p(bx.get_value(), V(bx.get_value())) + UP * 0.13, radius=0.13, color=YELLOW))
        vl = MathTex(r"v\neq0", font_size=28, color=YELLOW).next_to(axh.c2p(vmin, V(vmin)), DOWN, buff=0.2)
        hig = VGroup(Tex(r"vacuum less symmetric than the laws", font_size=30),
                     Tex(r"$W^\pm$, $Z^0$ get mass, $\gamma$ stays massless", font_size=30),
                     Tex(r"left over: Higgs boson, spin 0", font_size=30),
                     MathTex(r"m_H=125\ \text{GeV}/c^2\ \ (\text{LHC }2012)", font_size=34, color=YELLOW)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.4, 0.0, 0])
        with self.say("But a symmetric theory wants massless bosons. The Higgs field solves this: its vacuum sits off "
                      "centre, less symmetric than the laws. W and Z absorb parts of the field and become heavy; the "
                      "photon stays massless. What is left is the Higgs boson, found at the LHC in twenty twelve at one "
                      "hundred twenty-five GeV."):
            self.play(Create(axh), FadeIn(hxl), FadeIn(hyl), Create(hc), run_time=1.5)
            self.add(ball)
            self.play(FadeIn(hig[0]), bx.animate.set_value(vmin), run_time=self.t_left(0.35), rate_func=rush_into)
            self.play(FadeIn(vl), FadeIn(hig[1]), run_time=self.t_left(0.4))
            self.play(FadeIn(hig[2]), run_time=self.t_left(0.4))
            self.play(Write(hig[3]), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$W$: 9 channels, $\text{BR}(e\nu)=1/9$; Jacobian peak at $M_Wc/2$",
             "W decays: count nine channels, one ninth per lepton."),
            (r"$e=g\sin\theta_W$, \ $M_W=M_Z\cos\theta_W$, \ $\sin^2\theta_W\approx0.23$",
             "Electroweak mixing: e equals g sine theta W, and M W equals M Z cos theta W."),
            (r"$N_\nu=(\Gamma_\text{tot}-\Gamma_\text{had}-3\Gamma_\ell)/\Gamma_\nu=3$",
             "The invisible Z width counts three light neutrinos."),
            (r"Higgs: $m_H=125$ GeV$/c^2$", "The Higgs mechanism gives W and Z their masses."),
        ])


# =========================================================================== c12
class E5Ch12StandardModel(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c12"
    TITLE = "The Standard Model"

    def construct(self):
        self.intro("Das Standardmodell",
                   "Everything so far on one page: twelve fermions, the bosons that carry three interactions, and a "
                   "recipe for drawing the lowest-order diagram of any reaction.")

        # ---- particle content (layout from e5_overview_a)
        gen = [["u", "c", "t"], ["d", "s", "b"], [r"\nu_e", r"\nu_\mu", r"\nu_\tau"], ["e", r"\mu", r"\tau"]]
        mass = [["2\\,\\text{MeV}", "1.3\\,\\text{GeV}", "173\\,\\text{GeV}"], ["5\\,\\text{MeV}", "0.1\\,\\text{GeV}", "4.2\\,\\text{GeV}"],
                ["<1\\,\\text{eV}", "<1\\,\\text{eV}", "<1\\,\\text{eV}"], ["0.511\\,\\text{MeV}", "106\\,\\text{MeV}", "1.78\\,\\text{GeV}"]]
        cols_ = [QRED, QRED, GREEN_C, BLUE_C]
        X0, Y0, dx, dy = -3.9, 1.7, 1.55, 1.15
        cells, ms = VGroup(), VGroup()
        for i, row in enumerate(gen):
            for j, s in enumerate(row):
                p = np.array([X0 + j * dx, Y0 - i * dy, 0])
                cells.add(MathTex(s, font_size=46, color=cols_[i]).move_to(p + UP * 0.12))
                ms.add(MathTex(mass[i][j], font_size=20, color=GREY_B).move_to(p + DOWN * 0.33))
        heads = VGroup(*[Tex(s, font_size=26, color=GREY_B).move_to([X0 + j * dx, Y0 + 0.85, 0])
                         for j, s in enumerate(["I", "II", "III"])])
        charges = VGroup(*[MathTex(s, font_size=30, color=GREY_B).move_to([X0 + 2 * dx + 1.15, Y0 - i * dy + 0.1, 0])
                           for i, s in enumerate([r"+\tfrac23", r"-\tfrac13", r"0", r"-1"])])
        qh = Tex("$z$", font_size=28, color=GREY_B).move_to([X0 + 2 * dx + 1.15, Y0 + 0.85, 0])
        rowl = VGroup(Tex("quarks", font_size=28, color=QRED).move_to([X0 - 1.55, Y0 - 0.5 * dy, 0]),
                      Tex("leptons", font_size=28, color=BLUE_C).move_to([X0 - 1.55, Y0 - 2.5 * dy, 0]))
        bos = VGroup(MathTex(r"g\ (\times8)\quad 0", font_size=36, color=GREEN_C),
                     MathTex(r"\gamma\quad 0", font_size=36, color=YELLOW),
                     MathTex(r"W^\pm\quad 80.4\ \text{GeV}", font_size=36, color=ORANGE),
                     MathTex(r"Z^0\quad 91.2\ \text{GeV}", font_size=36, color=TEAL_C),
                     MathTex(r"H\quad 125\ \text{GeV}", font_size=36, color=PURPLE_B),
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.38).move_to([4.6, 0.0, 0])
        bh = Tex("bosons", font_size=28, color=GREY_B).next_to(bos, UP, buff=0.35)
        bsp = Tex(r"spin 1, Higgs spin 0", font_size=24, color=GREY_B).next_to(bos, DOWN, buff=0.3)
        with self.say("The fermions: six quarks and six leptons, in three generations (Generationen) of rising mass. Up-type "
                      "quarks have charge plus two thirds, down-type minus one third, and every quark comes in three "
                      "colours. Charged leptons have minus one; neutrinos are neutral and almost massless."):
            self.play(FadeIn(heads), FadeIn(rowl), run_time=0.8)
            self.play(LaggedStart(*[FadeIn(c, scale=1.3) for c in cells], lag_ratio=0.12), run_time=self.t_left(0.45))
            self.play(FadeIn(qh), FadeIn(charges), FadeIn(ms), run_time=self.t_left())
        with self.say("The bosons: eight massless gluons for the strong force, the photon, the heavy W and Z for the weak "
                      "force, all with spin one, and the Higgs boson with spin zero."):
            self.play(FadeIn(bh), LaggedStart(*[FadeIn(b, shift=LEFT * 0.2) for b in bos], lag_ratio=0.4),
                      run_time=self.t_left(0.8))
            self.play(FadeIn(bsp), run_time=self.t_left())
        self.clear_all()

        # ---- interactions compared, lifetimes on a log axis
        hdr = ["strong", "electromagnetic", "weak"]
        hc = [GREEN_C, YELLOW, ORANGE]
        rows = [[r"$\alpha_s\approx0.1$--$1$", r"$\alpha=1/137$", r"$G_F$: $10^{-5}$ at 1 GeV"],
                [r"range $\approx1$ fm", r"range $\infty$", r"range $2.5\cdot10^{-3}$ fm"],
                [r"conserves $P$, $C$, flavour", r"conserves $P$, $C$, flavour", r"changes flavour, violates $P$, $C$"]]
        xs = [-4.4, 0.0, 4.4]
        tab = VGroup()
        for j in range(3):
            col = VGroup(Tex(hdr[j], font_size=34, color=hc[j]),
                         *[Tex(rows[i][j], font_size=26) for i in range(3)]).arrange(DOWN, buff=0.22).move_to([xs[j], 2.2, 0])
            tab.add(col)
        nl = NumberLine(x_range=[-24, -8, 2], length=11.5, include_numbers=False, include_tip=False).move_to([0, -1.9, 0])
        nlab = VGroup(*[MathTex(rf"10^{{{e}}}", font_size=24, color=GREY_B).next_to(nl.n2p(e), DOWN, buff=0.15)
                        for e in range(-24, -7, 4)])
        nt = Tex(r"lifetime (s)", font_size=26, color=GREY_B).next_to(nl, RIGHT, buff=0.15).shift(UP * 0.05)
        if nt.get_right()[0] > 7.0:
            nt.next_to(nl.n2p(-8), DOWN, buff=0.6)
        dec = [(r"\Delta^{++}\to p\,\pi^+", np.log10(5.6e-24), GREEN_C, r"6\cdot10^{-24}\,\text{s}"),
               (r"\Sigma^0\to\Lambda\,\gamma", np.log10(7.4e-20), YELLOW, r"7\cdot10^{-20}\,\text{s}"),
               (r"\Lambda\to p\,\pi^-", np.log10(2.63e-10), ORANGE, r"2.6\cdot10^{-10}\,\text{s}")]
        dots = VGroup()
        for s, e, c, v in dec:
            d = Dot(nl.n2p(e), radius=0.11, color=c)
            l1 = MathTex(s, font_size=30, color=c).next_to(d, UP, buff=0.55)
            l2 = MathTex(v, font_size=24, color=c).next_to(d, UP, buff=0.15)
            dots.add(VGroup(d, l1, l2))
        rule = Tex("A particle decays by the strongest interaction its quantum numbers allow.", font_size=30,
                   color=GREY_A).move_to([0, -3.1, 0])
        rule2 = Tex(r"final-state $\nu$: weak \quad final-state $\gamma$: not purely strong", font_size=28,
                    color=GREY_A).move_to([0, -3.65, 0])
        with self.say("Compare the three interactions. The strong coupling runs from about one down to a tenth; "
                      "electromagnetism has alpha, one over one hundred thirty-seven; the weak force looks tiny only "
                      "because the W is heavy. Only the weak force changes flavour and violates parity and charge "
                      "conjugation."):
            self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in tab], lag_ratio=0.5), run_time=self.t_left())
        with self.say("You see it in lifetimes. The Delta decays strongly in ten to the minus twenty-three seconds, the "
                      "Sigma zero electromagnetically in ten to the minus nineteen, the Lambda weakly in ten to the minus "
                      "ten. A particle always decays by the strongest interaction that its quantum numbers allow. Quick checks: a "
                      "neutrino in the final state means weak; a photon rules out a purely strong decay."):
            self.play(Create(nl), FadeIn(nlab), FadeIn(nt), run_time=1)
            for g in dots:
                self.play(FadeIn(g, shift=UP * 0.2), run_time=min(1.2, self.t_left(0.3)))
                self.wait(self.t_left(0.15))
            self.play(FadeIn(rule), run_time=self.t_left(0.5))
            self.play(FadeIn(rule2), run_time=self.t_left())
        self.clear_all()

        # ---- the basic vertices
        vx = [-5.6, -3.0, -0.4, 2.2, 4.8]
        specs = [("f", "f", r"\gamma", YELLOW, "w", r"z_f\,e"), ("q", "q", "g", GREEN_C, "c", r"\sqrt{\alpha_s}"),
                 (r"\ell^-", r"\nu_\ell", r"W^-", ORANGE, "w", "g"), ("d,s,b", "u,c,t", r"W^-", ORANGE, "w", r"g\,V_{qq'}"),
                 ("f", "f", r"Z^0", TEAL_C, "w", r"\tfrac{g}{\cos\theta_W}\hat g")]
        verts = VGroup()
        for x, (fin, fout, b, col, kind, cpl) in zip(vx, specs):
            V = np.array([x, 0.6, 0])
            fi = fline(V + np.array([-0.8, -1.3, 0]), V, color=WHITE)
            fo = fline(V, V + np.array([-0.8, 1.3, 0]), color=WHITE)
            bl = wavy(V, V + RIGHT * 1.4, color=col) if kind == "w" else curly(V, V + RIGHT * 1.4, color=col)
            g = VGroup(fi, fo, bl, Dot(V, radius=0.06),
                       MathTex(fin, font_size=26).next_to(V + np.array([-0.8, -1.3, 0]), DOWN, buff=0.1),
                       MathTex(fout, font_size=26).next_to(V + np.array([-0.8, 1.3, 0]), UP, buff=0.1),
                       MathTex(b, font_size=28, color=col).next_to(V + RIGHT * 1.2, UP, buff=0.2),
                       MathTex(cpl, font_size=28, color=col).move_to(V + np.array([0.1, -2.35, 0])))
            verts.add(g)
        no = Tex(r"no vertex: $\gamma\nu$, $g\ell$, $W$ between families, flavour change at $\gamma$, $Z$, $g$",
                 font_size=28, color=RED_B).to_edge(DOWN, buff=0.35)
        vt = Tex("the basic vertices (time upwards)", font_size=30, color=GREY_A).to_edge(UP, buff=0.4)
        with self.say("Every diagram is built from five basic vertices. The photon couples to charge, the gluon to colour; "
                      "the W turns a charged lepton into its own neutrino, or a down-type into an up-type quark with a CKM "
                      "factor; the Z couples to every fermion. Only the W changes flavour."):
            self.play(FadeIn(vt), run_time=0.6)
            for g in verts:
                self.play(Create(VGroup(*g[:3])), FadeIn(VGroup(*g[3:])), run_time=min(1.3, self.t_left(0.2)))
            self.play(FadeIn(no), run_time=self.t_left())
        self.clear_all()

        # ---- recipe applied: Lambda -> p pi-
        xu, xd, xs_ = -5.6, -5.1, -4.6
        yb, yv, yt = -2.7, -1.2, 1.6
        Vs = np.array([xs_, yv, 0])
        Vw = np.array([-2.9, -0.1, 0])
        spect = VGroup(fline([xu, yb, 0], [xu, yt, 0], color=QRED), fline([xd, yb, 0], [xd, yt, 0], color=QBLUE))
        sl = fline([xs_, yb, 0], Vs, color=PURPLE_B)
        ul = fline(Vs, [xs_, yt, 0], color=QRED)
        Wl = wavy(Vs, Vw, color=ORANGE)
        dq = fline(Vw, [-3.5, yt, 0], color=QBLUE)
        ub = fline([-2.1, yt, 0], Vw, color=QRED)
        lab = VGroup(MathTex(r"\Lambda=uds", font_size=32).next_to([xd, yb, 0], DOWN, buff=0.2),
                     MathTex(r"p=uud", font_size=32).next_to([xd, yt, 0], UP, buff=0.2),
                     MathTex(r"\pi^-=d\bar u", font_size=32).next_to([-2.8, yt, 0], UP, buff=0.2),
                     MathTex("s", font_size=26, color=PURPLE_B).next_to([xs_, yb + 0.5, 0], RIGHT, buff=0.08),
                     MathTex(r"W^-", font_size=28, color=ORANGE).next_to(Wl.get_center(), DR, buff=0.08),
                     MathTex(r"g\sin\theta_C", font_size=26, color=GREY_A).next_to(Vs, RIGHT, buff=0.15).shift(DOWN * 0.3),
                     MathTex(r"g\cos\theta_C", font_size=26, color=GREY_A).next_to(Vw, RIGHT, buff=0.15))
        steps = VGroup(Tex(r"1.\ hadrons as quarks: $uds\to uud+d\bar u$", font_size=30),
                       Tex(r"2.\ flavour changes ($s\to u$): a $W$", font_size=30),
                       Tex(r"3.\ $u$, $d$ are spectators", font_size=30),
                       Tex(r"4.\ $s\to u+W^-$, then $W^-\to d\,\bar u$", font_size=30),
                       Tex(r"5.\ check charge, $B$, lepton numbers, colour", font_size=30),
                       Tex(r"$\Rightarrow$ weak, non-leptonic, Cabibbo-suppressed", font_size=30, color=YELLOW)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.3, 0.0, 0])
        with self.say("The recipe for any lowest-order diagram, on Lambda to proton plus pion minus. First write hadrons as "
                      "quarks: u d s becomes u u d plus d anti-up. A strange quark turned into an up quark, so it must be "
                      "a W. The up and down quarks are spectators. The strange quark emits a W minus and becomes up; the W "
                      "makes a down anti-up pair. Check charge, baryon number and colour at each vertex. Result: a weak, "
                      "Cabibbo-suppressed decay. If no chain of vertices works, the reaction is forbidden."):
            self.play(FadeIn(lab[0]), FadeIn(steps[0]), run_time=self.t_left(0.14))
            self.play(FadeIn(steps[1]), run_time=self.t_left(0.12))
            self.play(Create(spect), FadeIn(steps[2]), FadeIn(lab[1]), run_time=self.t_left(0.15))
            self.play(Create(sl), FadeIn(lab[3]), Create(Wl), Create(ul), FadeIn(lab[4]), FadeIn(steps[3]),
                      run_time=self.t_left(0.3))
            self.play(Create(dq), Create(ub), FadeIn(lab[2]), run_time=self.t_left(0.3))
            self.play(FadeIn(steps[4]), FadeIn(lab[5:]), run_time=self.t_left(0.5))
            self.play(FadeIn(steps[5]), run_time=self.t_left())
        self.clear_all()

        oq = VGroup(Tex("Open questions", font_size=40, color=YELLOW),
                    Tex(r"why three generations?\ \ masses and mixing angles are free parameters", font_size=30),
                    Tex(r"neutrino masses,\ \ dark matter,\ \ gravity", font_size=30)).arrange(DOWN, buff=0.4)
        with self.say("The model works, but it does not explain itself: why three generations, where the masses and mixing "
                      "angles come from, what neutrino masses, dark matter and gravity are."):
            self.play(LaggedStart(*[FadeIn(o, shift=UP * 0.2) for o in oq], lag_ratio=0.5), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"12 fermions in 3 generations; $g$, $\gamma$, $W^\pm$, $Z^0$, $H$", "Twelve fermions, three generations, five kinds of boson."),
            (r"only the $W$ changes flavour and violates $P$ maximally", "Only the W changes flavour and violates parity."),
            (r"lifetime $10^{-23}$ / $10^{-19}$ / $10^{-10}$ s: strong / e.m. / weak",
             "Lifetimes tell the interaction: strong, electromagnetic, weak."),
            (r"diagram: quarks, spectators, boson, check each vertex", "Draw diagrams by the recipe, and check every vertex."),
        ])


# =========================================================================== c13
class E5Ch13Quarkonia(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c13"
    TITLE = "Quarkonia"

    def construct(self):
        self.intro("Quarkonia",
                   "A heavy quark bound to its own antiquark is the hydrogen atom of the strong force. Its spectrum "
                   "reveals the quark-antiquark potential.")

        # ---- charmonium level scheme
        y = lambda M: -3.2 + (M - 2984) * 5.8 / 800
        xc = {"1S0": -5.3, "3S1": -2.9, "3P": -0.5}

        def lev(x, M, w=1.3, col=WHITE):
            return Line([x - w / 2, y(M), 0], [x + w / 2, y(M), 0], color=col, stroke_width=4)
        L_etac, L_etac2 = lev(xc["1S0"], 2984), lev(xc["1S0"], 3638)
        L_jpsi, L_psi2, L_3770 = lev(xc["3S1"], 3097, col=YELLOW), lev(xc["3S1"], 3686, col=YELLOW), lev(xc["3S1"], 3773, col=GREY_B)
        L_chi = VGroup(*[lev(xc["3P"], M, col=TEAL_C) for M in (3415, 3511, 3556)])
        lab = VGroup(Tex(r"$\eta_c$ 2984", font_size=22).next_to(L_etac, DOWN, buff=0.1),
                     Tex(r"$\eta_c'$ 3638", font_size=22).next_to(L_etac2, DOWN, buff=0.1),
                     Tex(r"$J/\psi$ 3097", font_size=22, color=YELLOW).next_to(L_jpsi, DOWN, buff=0.1),
                     Tex(r"$\psi'$ 3686", font_size=22, color=YELLOW).next_to(L_psi2, DOWN, buff=0.1),
                     Tex(r"$\psi(3770)$", font_size=22, color=GREY_B).next_to(L_3770, RIGHT, buff=0.1),
                     *[Tex(rf"$\chi_{{c{j}}}$ {M}", font_size=22, color=TEAL_C).next_to(L_chi[j], RIGHT, buff=0.1)
                       for j, M in enumerate((3415, 3511, 3556))])
        cl = VGroup(*[Tex(s, font_size=24, color=GREY_B).move_to([x, -3.75, 0]) for s, x in
                      ((r"$^1S_0\ (0^{-+})$", xc["1S0"]), (r"$^3S_1\ (1^{--})$", xc["3S1"]), (r"$^3P_J\ (J^{++})$", xc["3P"]))])
        thr = DashedLine([-6.4, y(3730), 0], [1.3, y(3730), 0], color=RED_C, stroke_width=2)
        thl = Tex(r"$D\bar D$ threshold 3730 MeV", font_size=22, color=RED_C).next_to([-6.4, y(3730), 0], UP, buff=0.08,
                                                                                    aligned_edge=LEFT)
        e1a = Arrow(L_psi2.get_right(), L_chi[1].get_left(), buff=0.05, color=WHITE, stroke_width=2.5, max_tip_length_to_length_ratio=0.12)
        e1b = Arrow(L_chi[0].get_left(), L_jpsi.get_right() + UP * 0.02, buff=0.05, color=WHITE, stroke_width=2.5,
                    max_tip_length_to_length_ratio=0.08)
        m1 = DashedLine(L_jpsi.get_left(), L_etac.get_right(), color=GREY_A, stroke_width=2.5).add_tip(tip_length=0.15)
        e1l = Tex("E1", font_size=22).next_to(e1a, UP, buff=0.02)
        m1l = Tex("M1", font_size=22, color=GREY_A).next_to(m1.get_center(), UP, buff=0.12)
        qn = VGroup(MathTex(r"P=(-1)^{L+1},\qquad C=(-1)^{L+S}", font_size=34, color=YELLOW),
                    Tex(r"$e^+e^-\to\gamma^*$ makes only $1^{--}$:\\ $J/\psi=1\,^3S_1$, \ $\psi'=2\,^3S_1$", font_size=28),
                    Tex(r"E1 photons: $\Delta L=1$, parity flips", font_size=28),
                    Tex(r"M1 photons: spin flip, $\Delta L=0$", font_size=28, color=GREY_A),
                    Tex(r"like positronium, energies $\times10^8$", font_size=28, color=GREY_B)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([4.2, 0.6, 0])
        with self.say("Charmonium (Charmonium), c c bar, is classified like positronium, n two S plus one L J. A fermion and "
                      "its antifermion have parity minus one to the L plus one, and C parity minus one to the L plus S. "
                      "Electron-positron annihilation goes through a virtual photon, so it makes only one minus minus states: "
                      "the J psi and the psi prime."):
            self.play(Write(qn[0]), FadeIn(cl), run_time=2)
            self.play(Create(L_jpsi), Create(L_psi2), FadeIn(lab[2:4]), FadeIn(qn[1]), run_time=self.t_left())
        with self.say("Everything else is reached by photons. Electric dipole lines lead from the psi prime to the three chi "
                      "states and on to the J psi; a weak magnetic spin flip reaches the eta c. It looks like positronium "
                      "with energies a hundred million times larger, up to the open charm threshold."):
            self.play(Create(L_chi), FadeIn(lab[5:]), GrowArrow(e1a), FadeIn(e1l), FadeIn(qn[2]), run_time=self.t_left(0.3))
            self.play(GrowArrow(e1b), run_time=1)
            self.play(Create(L_etac), Create(L_etac2), FadeIn(lab[0:2]), Create(m1), FadeIn(m1l), FadeIn(qn[3]),
                      run_time=self.t_left(0.45))
            self.play(Create(thr), FadeIn(thl), Create(L_3770), FadeIn(lab[4]), FadeIn(qn[4]), run_time=self.t_left())
        self.clear_all()

        # ---- the potential (curve and flux tube from e5_overview_b)
        vpot = MathTex(r"V(r)=-\frac43\,\frac{\alpha_s\hbar c}{r}+k\,r", font_size=40, color=YELLOW).to_corner(UL, buff=0.45)
        vpar = MathTex(r"\alpha_s\approx0.2,\qquad k\approx1\ \text{GeV/fm}", font_size=32).next_to(vpot, DOWN, buff=0.25
                                                                                                  ).align_to(vpot, LEFT)
        ax3 = plain_axes([0, 1.6, 0.5], [-1.5, 1.6, 0.5], 5.6, 4.2).move_to([-3.5, -1.3, 0])
        x3 = MathTex(r"r\ (\text{fm})", font_size=26).next_to(ax3.c2p(1.6, 0), DOWN, buff=0.15)
        y3 = MathTex(r"V\ (\text{GeV})", font_size=26).next_to(ax3.y_axis, UP, buff=0.1)
        cou = DashedVMobject(ax3.plot(lambda r: -4 / 3 * 0.2 * 0.1973 / r, x_range=[0.036, 1.6, 0.005], color=GREY_B), num_dashes=40)
        coul = Tex(r"one gluon: $\propto1/r$", font_size=24, color=GREY_B).next_to(ax3.c2p(1.0, -0.05), DOWN, buff=0.15)
        vp = ax3.plot(lambda r: -4 / 3 * 0.2 * 0.1973 / r + 1.0 * r, x_range=[0.05, 1.6, 0.005], color=YELLOW, stroke_width=4)
        L = ValueTracker(0.6)
        cy, cxq = -1.3, 3.4

        def tube():
            l = L.get_value()
            q1, q2 = np.array([cxq - l, cy, 0]), np.array([cxq + l, cy, 0])
            return VGroup(Rectangle(width=2 * l, height=0.28, stroke_width=0, fill_color=GREEN_C, fill_opacity=0.45).move_to([cxq, cy, 0]),
                          Dot(q1, radius=0.17, color=QRED), Dot(q2, radius=0.17, color=TEAL_A),
                          MathTex("c", font_size=26, color=BLACK).move_to(q1), MathTex(r"\bar c", font_size=26, color=BLACK).move_to(q2))
        tb = always_redraw(tube)
        hl = Tex(r"flux tube: energy $=k\times$length", font_size=28, color=GREY_B).move_to([cxq, cy + 1.0, 0])
        lmax = 2.2
        broken = VGroup(
            Rectangle(width=lmax - 0.25, height=0.28, stroke_width=0, fill_color=GREEN_C, fill_opacity=0.45).move_to([cxq - lmax / 2 - 0.12, cy, 0]),
            Rectangle(width=lmax - 0.25, height=0.28, stroke_width=0, fill_color=GREEN_C, fill_opacity=0.45).move_to([cxq + lmax / 2 + 0.12, cy, 0]),
            Dot([cxq - 0.25, cy, 0], radius=0.17, color=TEAL_A), Dot([cxq + 0.25, cy, 0], radius=0.17, color=QRED),
            MathTex(r"\bar u", font_size=26, color=BLACK).move_to([cxq - 0.25, cy, 0]),
            MathTex("u", font_size=26, color=BLACK).move_to([cxq + 0.25, cy, 0]))
        two = Tex(r"$D\bar D$: two mesons, no free quark", font_size=28, color=YELLOW).move_to([cxq, cy - 1.0, 0])
        bbar = Tex(r"$b\bar b$: same scheme, same spacings $\Rightarrow$ $V$ flavour independent", font_size=26,
                   color=GREY_A).move_to([cxq - 0.3, cy - 1.8, 0])
        with self.say("Fitting these levels gives the quark-antiquark potential: minus four thirds alpha s h bar c over r, "
                      "plus k r. The first term is one-gluon exchange, the analogue of Coulomb. The second is new: gluons "
                      "attract each other, so the colour field is squeezed into a tube whose energy grows with its length, "
                      "about one GeV per femtometre."):
            self.play(Write(vpot), Create(ax3), FadeIn(x3), FadeIn(y3), run_time=2.5)
            self.play(Create(cou), FadeIn(coul), run_time=self.t_left(0.3))
            self.play(Create(vp), FadeIn(vpar), run_time=self.t_left(0.5))
            self.add(tb)
            self.play(FadeIn(hl), L.animate.set_value(1.5), run_time=self.t_left())
        with self.say("Pull the quarks apart, and at one to two femtometres the tube holds enough energy to create a light "
                      "quark pair. It breaks into two mesons: confinement. Bottomonium, b b bar, repeats the scheme with nearly "
                      "the same level spacings: the potential does not depend on flavour."):
            self.play(L.animate.set_value(lmax), run_time=self.t_left(0.5))
            self.remove(tb)
            self.add(*tube())
            self.play(FadeIn(broken[2:], scale=0.3), FadeOut(VGroup(*[m for m in self.mobjects if isinstance(m, Rectangle)])),
                      FadeIn(broken[:2]), run_time=1)
            self.play(FadeIn(two), run_time=self.t_left(0.4))
            self.play(FadeIn(bbar), run_time=self.t_left())
        self.clear_all()

        # ---- colour-magnetic spin-spin splitting
        xa, xb = -4.6, -1.6
        base = Line([xa - 0.8, 0, 0], [xa + 0.8, 0, 0], color=WHITE, stroke_width=4)
        bl = Tex("1S", font_size=28).next_to(base, LEFT, buff=0.15)
        u = 0.55
        trip = Line([xb - 0.8, u, 0], [xb + 0.8, u, 0], color=YELLOW, stroke_width=4)
        sing = Line([xb - 0.8, -3 * u, 0], [xb + 0.8, -3 * u, 0], color=BLUE_C, stroke_width=4)
        cn1 = DashedLine(base.get_right(), trip.get_left(), color=GREY_B, stroke_width=1.5)
        cn2 = DashedLine(base.get_right(), sing.get_left(), color=GREY_B, stroke_width=1.5)
        tl = Tex(r"$J/\psi$ ($S=1$): $+1$", font_size=28, color=YELLOW).next_to(trip, RIGHT, buff=0.15)
        sl_ = Tex(r"$\eta_c$ ($S=0$): $-3$", font_size=28, color=BLUE_C).next_to(sing, RIGHT, buff=0.15)
        br = BraceBetweenPoints([xb + 0.0, u, 0], [xb + 0.0, -3 * u, 0], LEFT)
        brl = MathTex(r"113\ \text{MeV}", font_size=28).next_to(br, LEFT, buff=0.1)
        ss = VGroup(MathTex(r"\langle\boldsymbol\sigma_q\cdot\boldsymbol\sigma_{\bar q}\rangle=2\big[S(S+1)-\tfrac32\big]", font_size=34),
                    MathTex(r"\Delta E_{ss}=4\cdot\frac{8\pi\hbar^3}{9c}\,\frac{\alpha_s}{m_qm_{\bar q}}\,|\psi(0)|^2", font_size=34),
                    Tex(r"only S states ($\psi(0)\neq0$); $\propto1/(m_qm_{\bar q})$", font_size=28, color=GREY_A)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.9, 2.3, 0])
        with self.say("The spins add a colour-magnetic term, the analogue of hyperfine splitting. Sigma dot sigma is plus "
                      "one for the triplet and minus three for the singlet, so the J psi sits a hundred thirteen MeV above "
                      "the eta c. The splitting goes like alpha s over the product of the quark masses, which will matter for light quarks."):
            self.play(Create(base), FadeIn(bl), Write(ss[0]), run_time=2)
            self.play(Create(cn1), Create(cn2), Create(trip), Create(sing), FadeIn(tl), FadeIn(sl_), run_time=self.t_left(0.35))
            self.play(GrowFromCenter(br), FadeIn(brl), Write(ss[1]), run_time=self.t_left(0.6))
            self.play(FadeIn(ss[2]), run_time=self.t_left())
        self.clear_all()

        # ---- why the J/psi is narrow: Zweig rule
        A = np.array([-5.0, -1.6, 0])
        c_in = fline([-6.3, -0.4, 0], A + UP * 0.35, color=QRED)
        cb_in = fline(A + DOWN * 0.35, [-6.3, -2.8, 0], color=TEAL_A)
        blob = Ellipse(width=0.5, height=1.0, color=GREY_B, fill_opacity=0.3).move_to(A)
        gl = VGroup(*[curly(A + RIGHT * 0.25 + UP * dy, np.array([-2.6, -1.6 + dy * 4, 0]), color=GREEN_C) for dy in (0.3, 0, -0.3)])
        had = Tex("hadrons", font_size=26).move_to([-1.9, -1.6, 0])
        zl = VGroup(Tex(r"$J/\psi$: $c\bar c$ annihilate", font_size=28, color=YELLOW),
                    Tex(r"3 gluons (colour, $C=-1$): $\propto\alpha_s^3$", font_size=26),
                    MathTex(r"\Gamma=93\ \text{keV}", font_size=34, color=YELLOW)).arrange(DOWN, buff=0.18).move_to([-4.0, 1.7, 0])
        B = np.array([2.6, -1.6, 0])
        c2 = fline([1.0, -0.6, 0], [5.2, -0.6, 0], color=QRED)
        cb2 = fline([5.2, -2.6, 0], [1.0, -2.6, 0], color=TEAL_A)
        g2 = curly([3.0, -0.6, 0], [3.6, -1.6, 0], color=GREEN_C)
        uu = VGroup(fline([3.6, -1.6, 0], [5.2, -1.35, 0], color=QBLUE), fline([5.2, -1.85, 0], [3.6, -1.6, 0], color=QBLUE))
        dl = VGroup(MathTex(r"D^0=c\bar u", font_size=28).next_to([5.2, -1.0, 0], RIGHT, buff=0.08),
                    MathTex(r"\bar D^0=\bar cu", font_size=28).next_to([5.2, -2.2, 0], RIGHT, buff=0.08))
        dl.shift(LEFT * 0.0)
        zr = VGroup(Tex(r"$\psi(3770)$: above threshold", font_size=28, color=GREY_B),
                    Tex(r"quark lines go through", font_size=26),
                    MathTex(r"\Gamma=27\ \text{MeV}", font_size=34, color=GREY_B)).arrange(DOWN, buff=0.18).move_to([3.6, 1.7, 0])
        with self.say("Why is the J psi so narrow? It lies below the threshold for two D mesons, so its quark lines cannot "
                      "simply run through: the Zweig rule (Zweig-Regel). The c and c bar must annihilate, and colour and C parity demand three gluons: "
                      "width ninety-three keV. Just above threshold, the psi thirty-seven seventy falls apart into D D bar "
                      "and is three hundred times wider."):
            self.play(Create(c_in), Create(cb_in), FadeIn(blob), FadeIn(zl[0]), run_time=1.5)
            self.play(Create(gl), FadeIn(had), FadeIn(zl[1]), run_time=self.t_left(0.35))
            self.play(Write(zl[2]), run_time=self.t_left(0.3))
            self.play(Create(c2), Create(cb2), Create(g2), Create(uu), FadeIn(dl), FadeIn(zr[:2]), run_time=self.t_left(0.6))
            self.play(Write(zr[2]), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$P=(-1)^{L+1}$, $C=(-1)^{L+S}$; $e^+e^-$ makes only $1^{--}$", "Parity and C parity of q q bar; e plus e minus makes only one minus minus."),
            (r"$V=-\frac43\frac{\alpha_s\hbar c}{r}+kr$, \ $k\approx1$ GeV/fm", "The potential: one-gluon Coulomb term plus a linear confining term."),
            (r"$\sigma\cdot\sigma=+1/-3$: $J/\psi-\eta_c=113$ MeV", "Spin-spin splitting: J psi above eta c."),
            (r"below $D\bar D$ threshold: 3 gluons, narrow", "Below threshold, three gluons make quarkonia narrow."),
        ])


# =========================================================================== c14
class E5Ch14LightMesons(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c14"
    TITLE = "Mesons made of light quarks"

    def construct(self):
        self.intro("Mesonen aus leichten Quarks",
                   "Up, down and strange quarks with their antiquarks make two families of nine mesons. Their masses, "
                   "and the rules for which decays are allowed, are classic exam material.")

        # ---- the nonets in the I3-S plane
        C = np.array([-3.4, -0.4, 0])
        ux, uy = 2.1, 1.9
        P = lambda i3, s: C + np.array([i3 * ux, s * uy, 0])
        ps = [(-0.5, 1, r"K^0", r"d\bar s"), (0.5, 1, r"K^+", r"u\bar s"), (-1, 0, r"\pi^-", r"d\bar u"), (1, 0, r"\pi^+", r"u\bar d"),
              (-0.5, -1, r"K^-", r"s\bar u"), (0.5, -1, r"\bar K^0", r"s\bar d")]
        vs = [r"K^{*0}", r"K^{*+}", r"\varrho^-", r"\varrho^+", r"K^{*-}", r"\bar K^{*0}"]
        hexa = Polygon(*[P(i, s) for i, s in ((-0.5, 1), (0.5, 1), (1, 0), (0.5, -1), (-0.5, -1), (-1, 0))],
                       color=GREY_B, stroke_width=2)
        i3ax = DashedLine(C + LEFT * 3.0, C + RIGHT * 3.0, color=GREY_D, stroke_width=1.5)
        sax = DashedLine(C + DOWN * 2.6, C + UP * 2.6, color=GREY_D, stroke_width=1.5)
        i3l = MathTex("I_3", font_size=28, color=GREY_B).next_to(C + RIGHT * 3.0, RIGHT, buff=0.08)
        sl = MathTex("S", font_size=28, color=GREY_B).next_to(C + UP * 2.6, UP, buff=0.05)
        dots = VGroup(*[Dot(P(i, s), radius=0.08) for i, s, _, _ in ps], Dot(C, radius=0.08))
        names = VGroup(*[MathTex(n, font_size=34, color=YELLOW).next_to(P(i, s), UP if s >= 0 else DOWN, buff=0.12)
                         for i, s, n, _ in ps])
        for k, (i, s, _, _) in enumerate(ps):
            if s == 0:
                names[k].next_to(P(i, s), UP, buff=0.12)
        quarks = VGroup(*[MathTex(q, font_size=26, color=GREY_B).next_to(P(i, s), DOWN if s >= 0 else UP, buff=0.12)
                          for i, s, _, q in ps])
        cen = MathTex(r"\pi^0\ \eta\ \eta'", font_size=30, color=YELLOW).next_to(C, UP, buff=0.15)
        vnames = VGroup(*[MathTex(v, font_size=34, color=TEAL_C).move_to(names[k]) for k, v in enumerate(vs)])
        vcen = MathTex(r"\varrho^0\ \omega\ \phi", font_size=30, color=TEAL_C).move_to(cen)
        rules = VGroup(MathTex(r"\frac{Q}{e}=I_3+\frac{B+S}{2}", font_size=38, color=YELLOW),
                       Tex(r"$L=0$: \ $P=(-1)^{L+1}=-1$", font_size=30),
                       Tex(r"spins antiparallel: $J^P=0^-$", font_size=30, color=YELLOW),
                       Tex(r"spins parallel: $J^P=1^-$", font_size=30, color=TEAL_C),
                       Tex(r"$\varrho^0=\tfrac{1}{\sqrt2}(u\bar u-d\bar d)$, \ $\phi\approx s\bar s$", font_size=28, color=GREY_A)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([3.9, 0.4, 0])
        with self.say("Three quarks times three antiquarks give nine states. Plot them by isospin component and strangeness: "
                      "a hexagon of six, with three in the centre. Kaons carry one strange quark or antiquark; charge follows "
                      "from Q equals I three plus B plus S over two."):
            self.play(Create(i3ax), Create(sax), FadeIn(i3l), FadeIn(sl), Create(hexa), FadeIn(dots), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(VGroup(n, q)) for n, q in zip(names, quarks)], lag_ratio=0.25), FadeIn(cen),
                      run_time=self.t_left(0.6))
            self.play(Write(rules[0]), FadeIn(rules[1]), run_time=self.t_left())
        with self.say("With no orbital angular momentum, parity is negative. Antiparallel spins give the pseudoscalar nonet, "
                      "pions, kaons and eta; parallel spins give the vector nonet, rho, K star, omega and phi, which is "
                      "almost pure s s bar."):
            self.play(FadeIn(rules[2]), run_time=self.t_left(0.35))
            self.play(*[ReplacementTransform(n, v) for n, v in zip(names, vnames)], ReplacementTransform(cen, vcen),
                      FadeIn(rules[3]), run_time=self.t_left(0.6))
            self.play(FadeIn(rules[4]), run_time=self.t_left())
        self.clear_all()

        # ---- masses: constituent quarks plus spin-spin
        mu, ms, a = 310, 483, 160
        data = [(r"\pi", 2 * mu - 3 * a, 137.3, YELLOW), (r"\varrho", 2 * mu + a, 775, TEAL_C),
                (r"K", mu + ms - 3 * a * mu / ms, 495.6, YELLOW), (r"K^*", mu + ms + a * mu / ms, 894, TEAL_C),
                (r"\eta", (2 * mu - 3 * a) / 3 + 2 / 3 * (2 * ms - 3 * a * mu ** 2 / ms ** 2), 547.9, YELLOW),
                (r"\phi", 2 * ms + a * mu ** 2 / ms ** 2, 1019.5, TEAL_C)]
        axm = Axes(x_range=[0, 6.5, 1], y_range=[0, 1100, 200], x_length=6.6, y_length=4.6,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"include_ticks": False},
                   y_axis_config={"numbers_to_include": [200, 400, 600, 800, 1000]}).move_to([-3.1, -0.9, 0])
        myl = MathTex(r"M\ (\text{MeV}/c^2)", font_size=26).next_to(axm.y_axis, UP, buff=0.1)
        calc, meas, nm = VGroup(), VGroup(), VGroup()
        for i, (n_, c_, m_, col) in enumerate(data):
            x = 0.7 + i
            calc.add(Line(axm.c2p(x - 0.3, c_), axm.c2p(x + 0.3, c_), color=col, stroke_width=5))
            meas.add(Dot(axm.c2p(x, m_), radius=0.07, color=WHITE))
            nm.add(MathTex(n_, font_size=32, color=col).next_to(axm.c2p(x, 0), DOWN, buff=0.15))
        leg = VGroup(VGroup(Line(ORIGIN, RIGHT * 0.4, color=YELLOW, stroke_width=5), Tex("formula", font_size=24)).arrange(RIGHT, buff=0.12),
                     VGroup(Dot(radius=0.07), Tex("measured", font_size=24)).arrange(RIGHT, buff=0.12)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.12).move_to(axm.c2p(1.2, 1000))
        br = BraceBetweenPoints(axm.c2p(1.25, data[0][1]), axm.c2p(1.25, data[1][1]), RIGHT)
        brl = VGroup(MathTex(r"4a", font_size=24), MathTex(r"=640", font_size=24)).arrange(DOWN, buff=0.08).next_to(br, RIGHT, buff=0.06)
        meq = VGroup(MathTex(r"M=m_q+m_{\bar q}+\Delta M_{ss}", font_size=36, color=YELLOW),
                     MathTex(r"\Delta M_{ss}\propto\frac{\alpha_s|\psi(0)|^2}{m_qm_{\bar q}}\,\langle\boldsymbol\sigma_q\cdot\boldsymbol\sigma_{\bar q}\rangle",
                             font_size=32),
                     MathTex(r"\langle\boldsymbol\sigma\cdot\boldsymbol\sigma\rangle=-3\ (0^-),\ +1\ (1^-)", font_size=30),
                     MathTex(r"\pi:\ 2m_u-3a=140", font_size=30, color=YELLOW),
                     MathTex(r"\varrho:\ 2m_u+a=780", font_size=30, color=TEAL_C),
                     MathTex(r"\Rightarrow a=160,\ m_u=310,\ m_s=483\ \text{MeV}", font_size=30)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([3.7, 0.2, 0])
        with self.say("Why is the rho five and a half times heavier than the pion, with the same quarks? Mass is two "
                      "constituent quarks plus the colour-magnetic spin-spin term, which goes like one over the quark "
                      "masses: minus three units for antiparallel spins, plus one for parallel."):
            self.play(Write(meq[0]), Create(axm), FadeIn(myl), FadeIn(nm), run_time=2)
            self.play(Write(meq[1]), FadeIn(meq[2]), run_time=self.t_left())
        with self.say("Worked example: the pion gives two m u minus three a equals one hundred forty, the rho two m u plus a "
                      "equals seven hundred eighty. So a is one hundred sixty and m u three hundred ten MeV. Add a strange "
                      "mass of four hundred eighty-three, and kaons, K stars, eta and phi all come out within a few percent."):
            self.play(Write(meq[3]), FadeIn(calc[0]), FadeIn(meas[0]), run_time=self.t_left(0.2))
            self.play(Write(meq[4]), FadeIn(calc[1]), FadeIn(meas[1]), run_time=self.t_left(0.25))
            self.play(Write(meq[5]), GrowFromCenter(br), FadeIn(brl), run_time=self.t_left(0.4))
            self.play(LaggedStart(*[FadeIn(VGroup(c, m)) for c, m in zip(calc[2:], meas[2:])], lag_ratio=0.3), FadeIn(leg),
                      run_time=self.t_left())
        self.clear_all()

        # ---- allowed or forbidden, and by which interaction?
        proc = VGroup(Tex(r"1.\ $E$, $Q$, $B$, $L_e$, $L_\mu$, $L_\tau$, $J$ conserved? \ else forbidden", font_size=28),
                      Tex(r"2.\ neutrino, or $|\Delta S|=1$: \ weak \ ($\tau\gtrsim10^{-13}$ s)", font_size=28, color=ORANGE),
                      Tex(r"3.\ photon, or isospin broken: \ electromagnetic \ ($10^{-20}$--$10^{-16}$ s)", font_size=28, color=YELLOW),
                      Tex(r"4.\ only hadrons, $S$ and $I$ kept: \ strong \ ($10^{-23}$ s)", font_size=28, color=GREEN_C)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).to_edge(UP, buff=0.3)
        rows = [(r"K^+\to\pi^+\pi^0", r"S:\ +1\to0", "weak", ORANGE),
                (r"\Sigma^0\to\Lambda\gamma", r"\gamma,\ I:\ 1\to0", "electromagnetic", YELLOW),
                (r"\pi^-p\to K^0\Lambda", r"S:\ 0\to+1-1", "strong", GREEN_C),
                (r"\pi^-p\to K^-\Sigma^+", r"S:\ 0\to-2", "forbidden", RED_C),
                (r"\varrho^0\to\pi^0\pi^0", r"J=1\Rightarrow\ell=1\text{, identical bosons}", "forbidden", RED_C)]
        tab = VGroup()
        for k, (p_, chk, v, col) in enumerate(rows):
            yy = -0.2 - 0.72 * k
            tab.add(VGroup(MathTex(p_, font_size=32).move_to([-4.6, yy, 0]),
                           MathTex(chk, font_size=28, color=GREY_A).move_to([-0.4, yy, 0]),
                           Tex(v, font_size=30, color=col).move_to([4.6, yy, 0])))
        hl = Line([-6.8, 0.3, 0], [6.8, 0.3, 0], color=GREY_D, stroke_width=1.5)
        with self.say("Is a decay allowed, and by which interaction? (Ist der Zerfall erlaubt?) First the absolute laws: "
                      "energy, charge, baryon and lepton numbers. Then: a neutrino or a change of strangeness by one means "
                      "weak; a photon or broken isospin means electromagnetic; otherwise strong."):
            self.play(LaggedStart(*[FadeIn(p, shift=RIGHT * 0.2) for p in proc], lag_ratio=0.6), run_time=self.t_left())
        with self.say("Practice. K plus to two pions changes strangeness: weak. Sigma zero to Lambda gamma: electromagnetic. "
                      "Pi minus proton to K zero Lambda keeps strangeness: strong. To K minus Sigma plus, strangeness "
                      "changes by two: forbidden. And rho zero to two neutral pions needs odd angular momentum, which two "
                      "identical bosons cannot have: forbidden."):
            self.play(Create(hl), run_time=0.4)
            for r in tab:
                self.play(FadeIn(r[0]), FadeIn(r[1]), run_time=min(0.8, self.t_left(0.1)))
                self.play(FadeIn(r[2], scale=1.3), run_time=min(0.6, self.t_left(0.1)))
                self.wait(self.t_left(0.1))
        self.clear_all()

        # ---- neutral kaons
        ks = VGroup(MathTex(r"K_1^0=\tfrac{1}{\sqrt2}\big(K^0-\bar K^0\big):\ CP=+1\to2\pi", font_size=32),
                    MathTex(r"K_2^0=\tfrac{1}{\sqrt2}\big(K^0+\bar K^0\big):\ CP=-1\to3\pi", font_size=32)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).to_edge(UP, buff=0.35)
        axk = tick_axes([0, 10, 2], [0, 1.05, 0.5], 7.0, 3.4, xn=[2, 4, 6, 8, 10], yn=[0.5, 1]).move_to([-2.4, -1.4, 0])
        kx = MathTex(r"x\ (\text{m}),\ p=10\ \text{GeV}/c", font_size=24).next_to(axk.x_axis, DOWN, buff=0.4).align_to(axk.x_axis, RIGHT)
        ky = Tex("surviving", font_size=24).next_to(axk.y_axis, UP, buff=0.1)
        kS = axk.plot(lambda x: np.exp(-x / 0.54), x_range=[0, 10, 0.01], color=ORANGE, stroke_width=4)
        kL = axk.plot(lambda x: np.exp(-x / 308), x_range=[0, 10, 0.01], color=TEAL_C, stroke_width=4)
        kSl = MathTex(r"K_S:\ \beta\gamma c\tau=0.54\ \text{m}", font_size=26, color=ORANGE).next_to(axk.c2p(0.7, 0.45), RIGHT, buff=0.1)
        kLl = MathTex(r"K_L:\ 308\ \text{m}", font_size=26, color=TEAL_C).next_to(axk.c2p(7, 0.97), DOWN, buff=0.3)
        cp = VGroup(Tex(r"pure $K_L$ beam, yet", font_size=28),
                    MathTex(r"K_L\to2\pi:\ \approx3\cdot10^{-3}", font_size=32, color=YELLOW),
                    Tex(r"$CP$ violated\\ (Cronin, Fitch 1964)", font_size=28)).arrange(DOWN, buff=0.25).move_to([4.6, -1.2, 0])
        with self.say("Neutral kaons mix. The C P eigenstates decay into two pions or three; the two-pion state lives "
                      "short, the three-pion state long. At ten GeV the short component is gone after a few metres, "
                      "leaving a pure K long beam. Yet it still decays into two pions, three times in a thousand: C P "
                      "violation."):
            self.play(Write(ks), run_time=2.5)
            self.play(Create(axk), FadeIn(kx), FadeIn(ky), run_time=1)
            self.play(Create(kS), FadeIn(kSl), Create(kL), FadeIn(kLl), run_time=self.t_left(0.55))
            self.play(LaggedStart(*[FadeIn(c) for c in cp], lag_ratio=0.5), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"nonets $0^-$ and $1^-$; \ $Q/e=I_3+(B+S)/2$", "Two nonets, pseudoscalar and vector; charge from I three, B and S."),
            (r"$M=m_q+m_{\bar q}+\Delta M_{ss}$: \ $m_\varrho-m_\pi=4a$", "Masses: constituent quarks plus the spin-spin term."),
            (r"neutrino or $|\Delta S|=1$: weak; \ $\gamma$: e.m.; \ else strong", "Decide the interaction from the conserved quantities and the lifetime."),
            (r"$K_S\to2\pi$, $K_L\to3\pi$; \ $K_L\to2\pi$: $CP$ violation", "K short, K long, and C P violation."),
        ])


# =========================================================================== c15
class E5Ch15Baryons(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c15"
    TITLE = "Baryons"

    def construct(self):
        self.intro("Baryonen",
                   "Three light quarks make the baryons. Their symmetry demands colour, their spins explain the masses, "
                   "and the quark model predicts the magnetic moments of proton and neutron.")

        # ---- Delta++ needs colour (from e5_overview_b)
        dc = np.array([-4.3, 0.4, 0])
        dl = Circle(radius=1.4, color=WHITE, stroke_width=2, fill_color=ORANGE, fill_opacity=0.12).move_to(dc)
        uq = VGroup()
        for a_, c in zip([PI / 2, PI / 2 + 2 * PI / 3, PI / 2 + 4 * PI / 3], [QRED, QGREEN, QBLUE]):
            p = dc + 0.7 * np.array([np.cos(a_), np.sin(a_), 0])
            uq.add(VGroup(Dot(p, radius=0.17, color=WHITE),
                          Arrow(p + DOWN * 0.15, p + UP * 0.6, buff=0, color=WHITE, stroke_width=4, max_tip_length_to_length_ratio=0.3),
                          MathTex("u", font_size=26, color=BLACK).move_to(p)))
        dlab = MathTex(r"\Delta^{++}=u{\uparrow}u{\uparrow}u{\uparrow},\ \ell=0", font_size=32).next_to(dl, DOWN, buff=0.3)
        wf = VGroup(MathTex(r"\psi=\xi_\text{space}\,\zeta_\text{flavour}\,\chi_\text{spin}\,\phi_\text{colour}", font_size=36),
                    Tex(r"must be antisymmetric (fermions)", font_size=28, color=GREY_A),
                    Tex(r"space, flavour, spin: all symmetric", font_size=30),
                    MathTex(r"\phi_\text{colour}=\tfrac{1}{\sqrt6}\,\varepsilon_{\alpha\beta\gamma}\,|q_\alpha q_\beta q_\gamma\rangle",
                            font_size=34, color=YELLOW),
                    Tex(r"antisymmetric $\Rightarrow$ Pauli satisfied", font_size=28, color=YELLOW)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([2.6, 0.3, 0])
        with self.say("Start with the Delta plus plus: three up quarks, all spins parallel, no orbital angular momentum. "
                      "Space, flavour and spin are all symmetric, but three identical fermions need an antisymmetric "
                      "state. The way out is colour: the colour-neutral combination of red, green and blue is totally "
                      "antisymmetric. So in every baryon, space times flavour times spin must be symmetric."):
            self.play(FadeIn(dl), LaggedStart(*[FadeIn(u) for u in uq], lag_ratio=0.3), FadeIn(dlab), run_time=2)
            self.play(Write(wf[0]), FadeIn(wf[1]), run_time=self.t_left(0.3))
            self.play(FadeIn(wf[2]), run_time=self.t_left(0.3))
            self.play(*[u[0].animate.set_color(c) for u, c in zip(uq, [QRED, QGREEN, QBLUE])], Write(wf[3]),
                      run_time=self.t_left(0.6))
            self.play(FadeIn(wf[4]), run_time=self.t_left())
        self.clear_all()

        # ---- decuplet and octet
        ux, uy, y0 = 1.05, 1.15, 1.7
        dcx = -4.3
        dec = [(-1.5, 0, r"\Delta^-"), (-0.5, 0, r"\Delta^0"), (0.5, 0, r"\Delta^+"), (1.5, 0, r"\Delta^{++}"),
               (-1, -1, r"\Sigma^{*-}"), (0, -1, r"\Sigma^{*0}"), (1, -1, r"\Sigma^{*+}"),
               (-0.5, -2, r"\Xi^{*-}"), (0.5, -2, r"\Xi^{*0}"), (0, -3, r"\Omega^-")]
        DP = lambda i, s: np.array([dcx + i * ux, y0 + s * uy, 0])
        tri = Polygon(DP(-1.5, 0), DP(1.5, 0), DP(0, -3), color=GREY_B, stroke_width=2)
        ddots = VGroup(*[Dot(DP(i, s), radius=0.07) for i, s, _ in dec])
        dnames = VGroup(*[MathTex(n, font_size=26, color=ORANGE).next_to(DP(i, s), UP, buff=0.1) for i, s, n in dec])
        dnames[-1].next_to(DP(0, -3), DOWN, buff=0.1)
        masses = VGroup(*[MathTex(m, font_size=26, color=GREY_B).move_to([dcx + 2.7, y0 - k * uy, 0])
                          for k, m in enumerate(["1232", "1385", "1533", "1672"])])
        mh = Tex("MeV", font_size=22, color=GREY_B).next_to(masses[0], UP, buff=0.3)
        dh = MathTex(r"\tfrac32^+\ \text{decuplet}", font_size=32, color=ORANGE).move_to([dcx, -2.7, 0]).shift(LEFT * 1.0)
        ocx = 3.9
        OP = lambda i, s: np.array([ocx + i * ux * 1.2, y0 + s * uy, 0])
        octs = [(-0.5, 0, "n"), (0.5, 0, "p"), (-1, -1, r"\Sigma^-"), (1, -1, r"\Sigma^+"), (-0.5, -2, r"\Xi^-"), (0.5, -2, r"\Xi^0")]
        hexo = Polygon(OP(-0.5, 0), OP(0.5, 0), OP(1, -1), OP(0.5, -2), OP(-0.5, -2), OP(-1, -1), color=GREY_B, stroke_width=2)
        odots = VGroup(*[Dot(OP(i, s), radius=0.07) for i, s, _ in octs], Dot(OP(0, -1), radius=0.07))
        onames = VGroup(*[MathTex(n, font_size=28, color=TEAL_C).next_to(OP(i, s), UP if s == 0 else (DOWN if s == -2 else
                                                                                                      (LEFT if i < 0 else RIGHT)), buff=0.12)
                          for i, s, n in octs],
                        MathTex(r"\Sigma^0,\Lambda", font_size=26, color=TEAL_C).next_to(OP(0, -1), UP, buff=0.12))
        oh = MathTex(r"\tfrac12^+\ \text{octet}", font_size=32, color=TEAL_C).move_to([ocx, -2.7, 0])
        lam = Tex(r"$uds$ twice: $(ud)$ with $S=I=1$: $\Sigma^0$;\\ $S=I=0$: $\Lambda$, 77 MeV lighter",
                  font_size=24, color=GREY_A).move_to([3.9, -3.45, 0])
        sl = VGroup(*[MathTex(f"S={-k}" if k else "S=0", font_size=24, color=GREY_B).move_to([0.6, y0 - k * uy, 0]) for k in range(4)])
        with self.say("Spin three halves is symmetric, so the flavour must be symmetric too: exactly ten states, the "
                      "decuplet. Each strange quark adds about a hundred fifty MeV, so the Omega minus, three strange "
                      "quarks, was predicted before it was found. Spin one half gives the octet with proton and neutron, "
                      "about three hundred MeV lower: the colour-magnetic spin-spin term again. Its centre holds u d s twice: with "
                      "the u d pair in spin and isospin one it is the Sigma zero, with both zero the Lambda, "
                      "seventy-seven MeV lighter."):
            self.play(Create(tri), FadeIn(ddots), FadeIn(sl), run_time=1.2)
            self.play(LaggedStart(*[FadeIn(n) for n in dnames[:-1]], lag_ratio=0.15), FadeIn(dh), run_time=self.t_left(0.25))
            self.play(FadeIn(masses), FadeIn(mh), run_time=self.t_left(0.2))
            self.play(FadeIn(dnames[-1], scale=1.5), Flash(DP(0, -3), color=ORANGE), run_time=self.t_left(0.3))
            self.play(Create(hexo), FadeIn(odots), LaggedStart(*[FadeIn(n) for n in onames], lag_ratio=0.15), FadeIn(oh),
                      run_time=self.t_left(0.5))
            self.play(FadeIn(lam), Indicate(onames[-1], color=YELLOW), run_time=min(2.0, self.t_left(0.5)))
            self.wait(self.t_left())
        self.clear_all()

        # ---- lifetimes: octet weak, decuplet strong, Omega weak
        nl = NumberLine(x_range=[-24, -8, 2], length=11.0, include_tip=False).move_to([0, -0.3, 0])
        nlab = VGroup(*[MathTex(rf"10^{{{e}}}", font_size=24, color=GREY_B).next_to(nl.n2p(e), DOWN, buff=0.15)
                        for e in range(-24, -7, 4)])
        nt = Tex("lifetime (s)", font_size=26, color=GREY_B).next_to(nl, DOWN, buff=0.7)
        items = [(r"\Delta", 0.55e-23, ORANGE, 1), (r"\Sigma^*", 1.7e-23, ORANGE, 2), (r"\Sigma^0\to\Lambda\gamma", 7.4e-20, YELLOW, 1),
                 (r"\Lambda,\Sigma^\pm,\Xi", 1.6e-10, TEAL_C, 1), (r"\Omega^-", 0.82e-10, RED_C, 2)]
        marks = VGroup()
        for n_, t, c, lvl in items:
            p = nl.n2p(np.log10(t))
            marks.add(VGroup(Dot(p, radius=0.1, color=c), MathTex(n_, font_size=30, color=c).next_to(p, UP, buff=0.25 + 0.55 * (lvl - 1))))
        om = VGroup(MathTex(r"\Omega^-\ (sss)=1672\ \text{MeV}", font_size=32),
                    MathTex(r"\text{lightest }S=-3\text{ final state: }\Xi\bar K=1315+494=1809\ \text{MeV}", font_size=30),
                    Tex(r"no strong decay possible: weak, $10^{-10}$ s", font_size=30, color=RED_C)
                    ).arrange(DOWN, buff=0.2).move_to([0, -2.6, 0])
        with self.say("Lifetimes follow. Decuplet states lie more than a pion mass above the octet and decay strongly, in "
                      "ten to the minus twenty-three seconds. Octet hyperons are the lightest of their strangeness and "
                      "decay weakly, in ten to the minus ten. The Omega minus is the exception in the decuplet: a strong "
                      "decay would need Xi plus anti-K, which is heavier. So it decays weakly too. And the Sigma zero simply "
                      "radiates a photon to the Lambda: electromagnetic, ten to the minus nineteen."):
            self.play(Create(nl), FadeIn(nlab), FadeIn(nt), run_time=1)
            self.play(FadeIn(marks[0]), FadeIn(marks[1]), run_time=self.t_left(0.25))
            self.play(FadeIn(marks[3]), FadeIn(marks[2]), run_time=self.t_left(0.35))
            self.play(FadeIn(marks[4]), FadeIn(om[0]), run_time=self.t_left(0.35))
            self.play(FadeIn(om[1]), run_time=self.t_left(0.5))
            self.play(FadeIn(om[2]), run_time=self.t_left())
        self.clear_all()

        # ---- magnetic moments, worked example
        def spinrow(spins, names, cols, x0, y):
            g = VGroup()
            for k, (sp, n_, c) in enumerate(zip(spins, names, cols)):
                p = np.array([x0 + 0.9 * k, y, 0])
                g.add(Dot(p, radius=0.2, color=c), MathTex(n_, font_size=26, color=BLACK).move_to(p))
                if sp != 0:
                    g.add(Arrow(p + DOWN * 0.45 * sp, p + UP * 0.6 * sp, buff=0, color=WHITE, stroke_width=4,
                                max_tip_length_to_length_ratio=0.3).shift(RIGHT * 0.32))
            return g
        r1 = spinrow([1, 1, -1], ["u", "u", "d"], [QRED, QRED, QBLUE], -5.4, 1.4)
        r2 = spinrow([0, 0, 1], ["u", "u", "d"], [QRED, QRED, QBLUE], -5.4, -0.8)
        pair0 = Tex(r"$uu$: $m=0$", font_size=24, color=GREY_B).next_to(VGroup(r2[0], r2[2]), DOWN, buff=0.3)
        w1 = MathTex(r"\tfrac23:\ 2\mu_u-\mu_d", font_size=32, color=YELLOW).next_to(r1, RIGHT, buff=0.6)
        w2 = MathTex(r"\tfrac13:\ \mu_d", font_size=32, color=YELLOW).next_to(r2, RIGHT, buff=0.6).align_to(w1, LEFT)
        ph = Tex(r"proton, spin up:", font_size=28, color=GREY_A).move_to([-4.5, 2.8, 0])
        mm = VGroup(MathTex(r"\mu_p=\tfrac23(2\mu_u-\mu_d)+\tfrac13\mu_d=\tfrac43\mu_u-\tfrac13\mu_d", font_size=32),
                    MathTex(r"\mu_n=\tfrac43\mu_d-\tfrac13\mu_u", font_size=32),
                    MathTex(r"\mu_q=\frac{z_qe\hbar}{2m_q},\ \ m_u=m_d\Rightarrow\mu_d=-\tfrac12\mu_u", font_size=30),
                    MathTex(r"\frac{\mu_n}{\mu_p}=-\frac23\quad(\text{measured }-0.685)", font_size=36, color=YELLOW),
                    MathTex(r"\mu_p=\frac{e\hbar}{2m_u}=2.79\,\mu_N\Rightarrow m_u=\frac{M_p}{2.79}=336\ \text{MeV}/c^2", font_size=30)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([2.6, -1.6, 0])
        lmm = VGroup(MathTex(r"\Lambda=(ud)_{S=0}\,s:\ \ \mu_\Lambda=\mu_s=-0.613\,\mu_N", font_size=30, color=TEAL_C),
                     MathTex(r"\Rightarrow m_s=\frac{M_p}{3\cdot0.613}=510\ \text{MeV}/c^2", font_size=30, color=TEAL_C)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.6, 2.5, 0])
        with self.say("Worked example: the magnetic moments. In a spin-up proton, with probability two thirds both up "
                      "quarks point up and the down quark points down; with one third the up pair cancels and the down "
                      "quark points up. Add the quark moments: mu p is four thirds mu u minus one third mu d, and the "
                      "neutron follows by swapping u and d."):
            self.play(FadeIn(ph), FadeIn(r1), run_time=1)
            self.play(Write(w1), run_time=self.t_left(0.25))
            self.play(FadeIn(r2), FadeIn(pair0), Write(w2), run_time=self.t_left(0.35))
            self.play(Write(mm[0]), run_time=self.t_left(0.6))
            self.play(Write(mm[1]), run_time=self.t_left())
        with self.say("Each quark is a Dirac particle, so with equal masses mu d is minus half mu u. The ratio mu n over "
                      "mu p is minus two thirds; measured, minus zero point six eight five. And the proton moment, two "
                      "point seven nine nuclear magnetons, gives a constituent mass of three hundred thirty-six MeV. In the Lambda the u d pair has spin "
                      "zero, so mu Lambda is just mu s: the strange mass comes out at five hundred ten MeV."):
            self.play(Write(mm[2]), run_time=self.t_left(0.35))
            self.play(Write(mm[3]), run_time=self.t_left(0.45))
            self.play(Write(mm[4]), run_time=self.t_left(0.55))
            self.play(FadeIn(lmm), run_time=min(1.5, self.t_left(0.4)))
            self.wait(self.t_left())
        self.clear_all()

        self.outro([
            (r"$\Delta^{++}$: space $\times$ flavour $\times$ spin symmetric $\Rightarrow$ colour", "The Delta plus plus proves colour."),
            (r"decuplet $\frac32^+$, octet $\frac12^+$; $\approx150$ MeV per $s$ quark", "Decuplet and octet, about a hundred fifty MeV per strange quark."),
            (r"octet hyperons and $\Omega^-$ weak ($10^{-10}$ s), decuplet strong",
             "Octet hyperons and the Omega decay weakly, the rest of the decuplet strongly."),
            (r"$\mu_p=\frac43\mu_u-\frac13\mu_d$, \ $\mu_n/\mu_p=-\frac23$", "Mu n over mu p is minus two thirds."),
        ])


# =========================================================================== c16
class E5Ch16NuclearForce(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c16"
    TITLE = "The nuclear force"

    def construct(self):
        self.intro("Kernkraft",
                   "What holds protons and neutrons together? This chapter: the character of the nuclear force, the "
                   "deuteron as the one bound two-nucleon system, and the exchange of mesons.")

        # ---- character of the force: schematic potential (one-pion attraction + short-range repulsion)
        Aa, Bc = 190.0, 2643.0
        Vnn = lambda r: (-Aa * np.exp(-r / 1.41) + Bc * np.exp(-r / 0.25)) / r
        axv = tick_axes([0, 3, 0.5], [-80, 160, 40], 6.4, 4.8, xn=[1, 2], yn=[-40, 40, 80, 120]).move_to([-3.2, -0.5, 0])
        vx = MathTex(r"r\ (\text{fm})", font_size=26).next_to(axv.c2p(3, 0), DOWN, buff=0.35)
        vy = MathTex(r"V\ (\text{MeV})", font_size=26).next_to(axv.y_axis, UP, buff=0.1)
        vc = axv.plot(Vnn, x_range=[0.623, 3, 0.005], color=YELLOW, stroke_width=4)
        core = axv.get_area(axv.plot(lambda r: 160, x_range=[0, 0.8]), x_range=[0, 0.8], color=RED_C, opacity=0.18)
        corel = Tex(r"repulsive\\ core", font_size=24, color=RED_C).move_to(axv.c2p(0.42, 40))
        sch = Tex(r"schematic: $\pi$ attraction $+$ short-range repulsion", font_size=22, color=GREY_B).next_to(axv, DOWN, buff=0.55)
        props = VGroup(Tex(r"range 1--2 fm: saturation, $B\propto A$", font_size=28),
                       Tex(r"attractive, core below $\approx0.8$ fm: constant density", font_size=28),
                       Tex(r"spin dependent: only $S=1$ binds ($d$); no $pp$, $nn$", font_size=28),
                       Tex(r"tensor and spin--orbit parts", font_size=28),
                       Tex(r"charge independent: $pp=nn=np$", font_size=28)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.6, 0.3, 0])
        with self.say("The nucleon-nucleon force (Kernkraft) has a few clear features. Short range, one to two "
                      "femtometres, which is why binding energy grows like A. Attractive, but with a repulsive core below "
                      "about zero point eight femtometres, which keeps the nuclear density constant. It depends on spin, has "
                      "tensor and spin-orbit parts, and is the same for proton and neutron pairs."):
            self.play(Create(axv), FadeIn(vx), FadeIn(vy), FadeIn(sch), run_time=1.2)
            self.play(Create(vc), FadeIn(props[0]), run_time=self.t_left(0.25))
            self.play(FadeIn(core), FadeIn(corel), FadeIn(props[1]), run_time=self.t_left(0.35))
            self.play(LaggedStart(*[FadeIn(p) for p in props[2:]], lag_ratio=0.5), run_time=self.t_left())
        self.clear_all()

        # ---- Yukawa potential and the range of meson exchange (from e5_overview_a)
        yk = VGroup(MathTex(r"V(r)=g\,\frac{e^{-r/\lambda}}{r},\qquad \lambda=\frac{\hbar}{mc}=\frac{197.3\ \text{MeV fm}}{mc^2}",
                            font_size=38, color=YELLOW),
                    Tex(r"(static Klein--Gordon field of mass $m$)", font_size=26, color=GREY_B)
                    ).arrange(DOWN, buff=0.2).to_edge(UP, buff=0.4)
        ax = plain_axes([0, 4, 1], [0, 3, 1], 5.4, 3.8).move_to([-3.3, -1.3, 0])
        xl = MathTex(r"r\ (\text{fm})", font_size=26).next_to(ax.x_axis, DOWN, buff=0.2).align_to(ax.x_axis, RIGHT)
        lam = ValueTracker(30.0)
        coul = DashedVMobject(ax.plot(lambda r: 1 / r, x_range=[1 / 3, 4, 0.01], color=GREY_B), num_dashes=40)
        cl = MathTex(r"\tfrac1r\ (\gamma)", font_size=28, color=GREY_B).next_to(ax.c2p(3.5, 1 / 3.5), UP, buff=0.12)
        yuk = always_redraw(lambda: ax.plot(lambda r: np.exp(-r / lam.get_value()) / r, x_range=[1 / 3, 4, 0.01],
                                            color=YELLOW, stroke_width=4))
        tab = VGroup(MathTex(r"\pi\ (140\ \text{MeV}):\ \lambda=1.4\ \text{fm}", font_size=32),
                     MathTex(r"2\pi\ (280\ \text{MeV}):\ 0.7\ \text{fm}", font_size=32),
                     MathTex(r"\varrho,\omega\ (780\ \text{MeV}):\ 0.25\ \text{fm}", font_size=32),
                     Tex(r"$\omega$ exchange: repulsive core", font_size=28, color=GREY_A)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([3.4, -1.2, 0])
        with self.say("Yukawa explained the range by exchange of a massive particle. A static field of mass m gives e to "
                      "the minus r over lambda, over r, with lambda equal to h bar over m c. One pion, a hundred forty MeV, "
                      "reaches one point four femtometres: the long-range tail. Two pions act at medium range, and rho and "
                      "omega below a quarter femtometre, where omega exchange repels."):
            self.play(Write(yk[0]), FadeIn(yk[1]), Create(ax), FadeIn(xl), Create(coul), FadeIn(cl), run_time=2.5)
            self.add(yuk)
            self.play(lam.animate.set_value(1.41), FadeIn(tab[0]), run_time=self.t_left(0.4))
            self.play(lam.animate.set_value(0.70), FadeIn(tab[1]), run_time=self.t_left(0.35))
            self.play(lam.animate.set_value(0.25), FadeIn(tab[2]), FadeIn(tab[3]), run_time=self.t_left())
        self.clear_all()

        # ---- the deuteron
        dp = VGroup(Circle(radius=0.45, color=PROT, fill_opacity=0.7).move_to([-5.0, 1.4, 0]),
                    Circle(radius=0.45, color=NEUT, fill_opacity=0.7).move_to([-3.8, 1.4, 0]))
        dpl = VGroup(MathTex("p", font_size=30, color=BLACK).move_to(dp[0]), MathTex("n", font_size=30, color=BLACK).move_to(dp[1]))
        sp = VGroup(*[Arrow(c.get_center() + DOWN * 0.3, c.get_center() + UP * 0.8, buff=0, color=WHITE, stroke_width=4,
                            max_tip_length_to_length_ratio=0.3) for c in dp])
        facts = VGroup(MathTex(r"B=2.225\ \text{MeV},\quad J^P=1^+,\quad I=0", font_size=32),
                       Tex(r"$\ell=0$, $S=1$ symmetric $\Rightarrow$ isospin antisymmetric", font_size=28, color=GREY_A),
                       Tex(r"no bound excited state", font_size=28, color=GREY_A)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([2.4, 2.2, 0])
        mu = VGroup(MathTex(r"\mu_p+\mu_n=2.793-1.913=0.879\,\mu_N", font_size=32),
                    MathTex(r"\mu_d=0.857\,\mu_N,\qquad Q_d=0.282\ e\,\text{fm}^2\neq0", font_size=32),
                    MathTex(r"|\psi_d\rangle=0.98\,|^3S_1\rangle+0.20\,|^3D_1\rangle", font_size=36, color=YELLOW),
                    Tex(r"4\,\% D state: mixed in by the tensor force", font_size=28, color=YELLOW)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([1.4, -1.4, 0])
        cig = Ellipse(width=1.0, height=1.6, color=TEAL_C, fill_opacity=0.25).move_to([-4.4, -1.6, 0])
        cigl = Tex(r"$Q>0$: elongated\\ along the spin", font_size=24, color=TEAL_C).next_to(cig, DOWN, buff=0.15)
        cax = Arrow(cig.get_bottom() + DOWN * 0.0, cig.get_top() + UP * 0.3, buff=0, color=WHITE, stroke_width=3)
        with self.say("The deuteron (Deuteron) is the only bound two-nucleon state: binding energy two point two two five "
                      "MeV, spin one, positive parity, isospin zero, and no excited state. Isospin zero, because s wave and "
                      "spin one are both symmetric, so isospin must be antisymmetric. If it were a pure s state its "
                      "magnetic moment would be the sum of proton and neutron, zero point eight seven nine, and it would be "
                      "round. It has zero point eight five seven and a quadrupole moment: about four percent d state, mixed "
                      "in by the tensor force."):
            self.play(FadeIn(dp), FadeIn(dpl), GrowArrow(sp[0]), GrowArrow(sp[1]), Write(facts[0]), run_time=2)
            self.play(FadeIn(facts[1]), FadeIn(facts[2]), run_time=self.t_left(0.25))
            self.play(Write(mu[0]), run_time=self.t_left(0.3))
            self.play(Write(mu[1]), FadeIn(cig), GrowArrow(cax), FadeIn(cigl), run_time=self.t_left(0.45))
            self.play(Write(mu[2]), FadeIn(mu[3]), run_time=self.t_left())
        self.clear_all()

        # ---- worked example: square well
        hc, m, B, a = 197.327, 469.46, 2.2246, 1.4
        kap = np.sqrt(2 * m * B) / hc
        V0 = 67.29
        k = np.sqrt(2 * m * (V0 - B)) / hc
        Cn = np.sin(k * a) * np.exp(kap * a)
        u = lambda r: np.sin(k * r) if r < a else Cn * np.exp(-kap * r)
        axu = tick_axes([0, 9, 1], [-1.2, 1.2, 1], 7.6, 4.2, xn=[2, 4, 6, 8]).move_to([-2.4, -1.0, 0])
        ux_ = MathTex(r"r\ (\text{fm})", font_size=26).next_to(axu.c2p(9, 0), DOWN, buff=0.35)
        well = VGroup(Line(axu.c2p(0, -1.0), axu.c2p(a, -1.0)), Line(axu.c2p(a, -1.0), axu.c2p(a, 0)),
                      Line(axu.c2p(a, 0), axu.c2p(9, 0))).set_stroke(BLUE_C, 3)
        wl = MathTex(r"-V", font_size=26, color=BLUE_C).next_to(axu.c2p(0.6, -1.0), DOWN, buff=0.1)
        al = MathTex("a", font_size=26, color=BLUE_C).next_to(axu.c2p(a, 0), UR, buff=0.08)
        uc = axu.plot(u, x_range=[0, 9, 0.01], color=YELLOW, stroke_width=4)
        ul = MathTex("u(r)", font_size=28, color=YELLOW).next_to(axu.c2p(0.7, u(0.7)), UL, buff=0.05)
        out = axu.get_area(uc, x_range=[a, 9], color=YELLOW, opacity=0.2)
        sq = VGroup(MathTex(r"u=\sin kr\ (r<a),\qquad u\propto e^{-\kappa r}\ (r>a)", font_size=30),
                    MathTex(r"k\cot ka=-\kappa\ \approx0\ \Rightarrow\ ka\approx\frac\pi2", font_size=32),
                    MathTex(r"Va^2\approx\frac{\pi^2}{8}\,\frac{(\hbar c)^2}{mc^2}\approx100\ \text{MeV fm}^2", font_size=32, color=YELLOW),
                    MathTex(r"\frac1\kappa=\frac{\hbar c}{\sqrt{2mc^2B}}=4.3\ \text{fm}", font_size=32, color=YELLOW)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([3.4, 2.0, 0])
        exa = Tex(r"exact root of $k\cot ka=-\kappa$:\\ $ka=1.75$, \ $V=67$ MeV, \ $Va^2=132$ MeV fm$^2$",
                  font_size=26, color=GREY_A).move_to([4.3, -2.2, 0])
        tail = Tex(r"about 70\,\% of the time\\ outside the well", font_size=26, color=YELLOW).move_to(axu.c2p(6.0, 0.8))
        with self.say("Worked example: how deep is the potential? Model the deuteron as an s state in a square well. "
                      "Inside, the wave is a sine; outside, it decays like e to the minus kappa r. Matching gives k cot k a "
                      "equals minus kappa, nearly zero, so a quarter wave fits in: V a squared is about one hundred MeV "
                      "femtometres squared, some fifty MeV deep for a range of one point four."):
            self.play(Create(axu), FadeIn(ux_), Create(well), FadeIn(wl), FadeIn(al), run_time=1.5)
            self.play(Create(uc), FadeIn(ul), Write(sq[0]), run_time=self.t_left(0.3))
            self.play(Write(sq[1]), run_time=self.t_left(0.4))
            self.play(Write(sq[2]), run_time=self.t_left())
        with self.say("The binding energy is tiny against that depth, so the tail is long: one over kappa is four point three "
                      "femtometres, three times the range. The deuteron spends most of its time outside the well. Solved "
                      "exactly, k a is one point seven five and the depth sixty-seven MeV: the quarter-wave rule is only a "
                      "rough estimate."):
            self.play(Write(sq[3]), FadeIn(out), run_time=self.t_left(0.3))
            self.play(FadeIn(tail), run_time=self.t_left(0.35))
            self.play(FadeIn(exa), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"range 1--2 fm, repulsive core $<0.8$ fm, spin dependent", "Short range, repulsive core, spin dependent."),
            (r"Yukawa: $V\propto e^{-r/\lambda}/r$, \ $\lambda=\hbar/mc=1.4$ fm for $\pi$", "Yukawa: range h bar over m c, one point four femtometres for the pion."),
            (r"deuteron: $1^+$, $I=0$, $B=2.2$ MeV, 4\,\% D state", "Deuteron: spin one, isospin zero, a small d state."),
            (r"$Va^2\approx100$ MeV fm$^2$, \ $1/\kappa=4.3$ fm", "V a squared about one hundred, and a long tail."),
        ])


# =========================================================================== c17
class E5Ch17NuclearStructure(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c17"
    TITLE = "Structure of nuclei"

    def construct(self):
        self.intro("Aufbau der Kerne",
                   "Two models for the nucleus: a Fermi gas, which explains the well depth and the asymmetry energy, "
                   "and the shell model, which explains magic numbers and spins. Then nuclear beta decay.")

        # ---- Fermi gas: two potential wells
        Ey = lambda E: 1.6 + 0.1 * E
        nxl, nxr, pxl, pxr = -5.9, -3.3, -2.1, 0.5

        def well(xl, xr, bottom, col):
            return VMobject(color=col, stroke_width=4).set_points_as_corners(
                [[xl - 0.5, Ey(0), 0], [xl, Ey(0), 0], [xl, Ey(bottom), 0], [xr, Ey(bottom), 0], [xr, Ey(0), 0], [xr + 0.5, Ey(0), 0]])
        nw = well(nxl, nxr, -40, GREY_B)
        pw = well(pxl, pxr, -32, PROT)
        coul = VGroup(*[ParametricFunction(lambda t, s=s, x0=x0: np.array([x0 + s * t, Ey(9 / (1 + 1.8 * t)), 0]),
                                           t_range=[0, 1.1, 0.01], color=PROT, stroke_width=3)
                        for s, x0 in ((-1, pxl), (1, pxr))])
        clines = VGroup(Line([pxl, Ey(0), 0], [pxl, Ey(9), 0]), Line([pxr, Ey(0), 0], [pxr, Ey(9), 0])).set_stroke(PROT, 3)
        nlev = VGroup(*[Line([nxl + 0.15, Ey(E), 0], [nxr - 0.15, Ey(E), 0], color=GREY_A, stroke_width=2.5)
                        for E in np.arange(-38.5, -8, 3.0)])
        plev = VGroup(*[Line([pxl + 0.15, Ey(E), 0], [pxr - 0.15, Ey(E), 0], color=RED_B, stroke_width=2.5)
                        for E in np.arange(-30.5, -8, 3.0)])
        fermi = DashedLine([nxl - 0.4, Ey(-8), 0], [pxr + 0.4, Ey(-8), 0], color=YELLOW, stroke_width=2)
        fl = Tex(r"Fermi level", font_size=22, color=YELLOW).move_to([(nxr + pxl) / 2, Ey(-8) - 0.22, 0])
        wl = VGroup(Tex("neutrons", font_size=28, color=GREY_B).move_to([(nxl + nxr) / 2, Ey(-44), 0]),
                    Tex("protons", font_size=28, color=PROT).move_to([(pxl + pxr) / 2, Ey(-44), 0]))
        brE = BraceBetweenPoints([nxl - 0.1, Ey(-40), 0], [nxl - 0.1, Ey(-8), 0], LEFT)
        brEl = MathTex(r"E_F", font_size=28).next_to(brE, LEFT, buff=0.08)
        brB = BraceBetweenPoints([nxr + 0.05, Ey(-8), 0], [nxr + 0.05, Ey(0), 0], RIGHT, buff=0.05)
        brBl = MathTex(r"B'", font_size=24).next_to(brB, RIGHT, buff=0.05)
        fg = VGroup(MathTex(r"p_F=\frac{\hbar}{R_0}\Big(\frac{9\pi}{8}\Big)^{1/3}\approx250\ \text{MeV}/c", font_size=32),
                    MathTex(r"E_F=\frac{p_F^2}{2M}\approx33\ \text{MeV}", font_size=32),
                    MathTex(r"V_0=E_F+B'\approx40\ \text{MeV}", font_size=32, color=YELLOW),
                    MathTex(r"E_\text{kin}\approx\tfrac35E_F\Big[A+\tfrac59\frac{(N-Z)^2}{A}\Big]", font_size=32),
                    Tex(r"$\Rightarrow$ asymmetry term $\propto(N-Z)^2/A$", font_size=28, color=GREY_A)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([4.2, 0.2, 0])
        with self.say("In the Fermi gas model (Fermigasmodell) nucleons fill a potential well up to the Fermi momentum. "
                      "From the nuclear density, that is about two hundred fifty MeV per c, a Fermi energy of thirty-three "
                      "MeV, and with the binding of the last nucleon, a well about forty MeV deep."):
            self.play(Create(nw), FadeIn(wl[0]), run_time=1)
            self.play(LaggedStart(*[Create(l) for l in nlev], lag_ratio=0.1), Write(fg[0]), run_time=self.t_left(0.4))
            self.play(Create(fermi), FadeIn(fl), GrowFromCenter(brE), FadeIn(brEl), Write(fg[1]), run_time=self.t_left(0.5))
            self.play(GrowFromCenter(brB), FadeIn(brBl), Write(fg[2]), run_time=self.t_left())
        with self.say("Protons feel the Coulomb repulsion, so their well is shallower. Both kinds fill up to the same level, "
                      "and heavy nuclei need more neutrons. Expanding the kinetic energy around N equals Z gives exactly the "
                      "asymmetry term of the mass formula."):
            self.play(Create(pw), Create(clines), Create(coul), FadeIn(wl[1]), run_time=self.t_left(0.3))
            self.play(LaggedStart(*[Create(l) for l in plev], lag_ratio=0.1), run_time=self.t_left(0.3))
            self.play(Write(fg[3]), run_time=self.t_left(0.6))
            self.play(FadeIn(fg[4]), run_time=self.t_left())
        self.clear_all()

        # ---- shell model (level scheme from e5_overview_a)
        ho = {0: -3.1, 1: -2.1, 2: -0.75, 3: 0.75, 4: 2.45}
        so = [("1s_{1/2}", 0, -3.1, 2), ("1p_{3/2}", 1, -2.3, 4), ("1p_{1/2}", 1, -1.9, 2),
              ("1d_{5/2}", 2, -1.15, 6), ("2s_{1/2}", 2, -0.75, 2), ("1d_{3/2}", 2, -0.4, 4),
              ("1f_{7/2}", 3, 0.05, 8), ("2p_{3/2}", 3, 0.85, 4), ("1f_{5/2}", 3, 1.15, 6), ("2p_{1/2}", 3, 1.42, 2),
              ("1g_{9/2}", 4, 1.75, 10)]
        xL, xR = -5.4, -1.6
        hol = VGroup(*[Line([xL - 0.9, y, 0], [xL + 0.9, y, 0], color=GREY_A, stroke_width=4) for y in ho.values()])
        hon = VGroup(*[MathTex(s, font_size=26, color=GREY_B).next_to(hol[i], LEFT, buff=0.15)
                       for i, s in enumerate(["2", "8", "20", "40", "70"])])
        hoh = Tex("mean potential", font_size=26, color=GREY_B).move_to([xL, -3.65, 0])
        sol = VGroup(*[Line([xR - 0.9, y, 0], [xR + 0.9, y, 0], color=WHITE, stroke_width=4) for _, _, y, _ in so])
        son = VGroup(*[MathTex(s, font_size=24).next_to(sol[i], RIGHT, buff=0.12) for i, (s, _, _, _) in enumerate(so)])
        soh = Tex(r"+ spin--orbit", font_size=26, color=GREY_B).move_to([xR, -3.65, 0])
        conns = VGroup(*[DashedLine([xL + 0.9, ho[n], 0], [xR - 0.9, y, 0], stroke_width=1.2, color=GREY_C) for _, n, y, _ in so])
        magic = VGroup()
        for gap_y, m_ in [(-2.7, 2), (-1.55, 8), (-0.18, 20), (0.45, 28), (2.1, 50)]:
            magic.add(MathTex(str(m_), font_size=32, color=YELLOW).move_to([xR + 2.2, gap_y, 0]))
        rules = VGroup(MathTex(r"2,\ 8,\ 20,\ 28,\ 50,\ 82,\ 126", font_size=34, color=YELLOW),
                       Tex(r"level $n\ell_j$: $2j+1$ nucleons, $P=(-1)^\ell$", font_size=28),
                       Tex(r"even--even: $0^+$; odd $A$: $J=j$ of the last nucleon", font_size=26),
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([4.0, 2.6, 0])
        ex = VGroup(MathTex(r"^{17}\text{O}:\ n\text{ in }1d_{5/2}\ \Rightarrow\ \tfrac52^+", font_size=32),
                    MathTex(r"^{15}\text{N}:\ p\text{ hole in }1p_{1/2}\ \Rightarrow\ \tfrac12^-", font_size=32),
                    MathTex(r"^{41}\text{Ca}:\ n\text{ in }1f_{7/2}\ \Rightarrow\ \tfrac72^-", font_size=32),
                    Tex(r"all as observed", font_size=28, color=GREEN_C)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([4.3, -1.1, 0])
        hl = VGroup(SurroundingRectangle(son[3], color=YELLOW, buff=0.06), SurroundingRectangle(son[2], color=YELLOW, buff=0.06),
                    SurroundingRectangle(son[6], color=YELLOW, buff=0.06))
        with self.say("Nuclei with two, eight, twenty, twenty-eight, fifty, eighty-two or one hundred twenty-six protons or "
                      "neutrons are extra stable: the magic numbers (magische Zahlen). A mean potential alone closes shells "
                      "at two, eight, twenty and forty. A strong spin-orbit force pulls the level with j equal to l plus a "
                      "half down into the gap below, and twenty-eight and fifty appear."):
            self.play(Write(rules[0]), FadeIn(hoh), LaggedStart(*[Create(l) for l in hol], lag_ratio=0.2), FadeIn(hon),
                      run_time=self.t_left(0.4))
            self.play(FadeIn(soh), Create(conns), LaggedStart(*[Create(l) for l in sol], lag_ratio=0.1), FadeIn(son),
                      run_time=self.t_left(0.6))
            self.play(FadeIn(magic), FadeIn(rules[1]), run_time=self.t_left())
        with self.say("Worked example: ground-state spins. Like nucleons pair to zero, so even-even nuclei are zero plus, "
                      "and an odd nucleus takes the spin and parity of its last nucleon. Oxygen seventeen has one neutron in "
                      "d five halves: five halves plus. Nitrogen fifteen lacks a proton in p one half: one half minus. "
                      "Calcium forty-one: seven halves minus."):
            self.play(FadeIn(rules[2]), run_time=self.t_left(0.3))
            self.play(Write(ex[0]), Create(hl[0]), run_time=self.t_left(0.3))
            self.play(Write(ex[1]), Create(hl[1]), run_time=self.t_left(0.45))
            self.play(Write(ex[2]), Create(hl[2]), FadeIn(ex[3]), run_time=self.t_left())
        self.clear_all()

        # ---- beta decay of tritium: endpoint, recoil, spectrum (from e5_overview_a)
        me = 0.511
        Q = 0.01863
        E0 = Q + me

        def spec(T):
            E = T + me
            p = np.sqrt(max(E ** 2 - me ** 2, 0))
            return p * E * max(E0 - E, 0) ** 2
        smax = max(spec(t) for t in np.linspace(0, Q, 400))
        ax = tick_axes([0, 20, 5], [0, 1.1, 0.5], 6.4, 3.4, xn=[5, 10, 15, 20]).move_to([-3.2, -1.15, 0])
        xl = MathTex(r"T_e\ (\text{keV})", font_size=26).next_to(ax.x_axis, DOWN, buff=0.45).align_to(ax.x_axis, RIGHT)
        yl = MathTex(r"\mathrm dN/\mathrm dE_e", font_size=26).next_to(ax.y_axis, UP, buff=0.1)
        sp = ax.plot(lambda t: spec(t / 1000) / smax, x_range=[0, 18.63, 0.02], color=YELLOW, stroke_width=4)
        area = ax.get_area(sp, x_range=[0, 18.63], color=YELLOW, opacity=0.2)
        e0m = DashedLine(ax.c2p(18.63, 0), ax.c2p(18.63, 0.6), color=GREY_B)
        tri = MathTex(r"^3\text{H}\to{}^3\text{He}+e^-+\bar\nu_e", font_size=36).move_to([-3.4, 3.2, 0])
        form = MathTex(r"\frac{\mathrm dN}{\mathrm dE_e}\propto p_eE_e\,(E_0-E_e)^2", font_size=36).next_to(tri, DOWN, buff=0.3)
        wk = VGroup(MathTex(r"Q=(M_n-M_p-m_e)c^2-\big[B(^3\text{H})-B(^3\text{He})\big]", font_size=30),
                    MathTex(r"=0.7823-(8.4818-7.7181)\ \text{MeV}=18.6\ \text{keV}", font_size=30, color=YELLOW),
                    MathTex(r"T_\text{rec}^\text{max}=\frac{Q\,(Q+2m_ec^2)}{2Mc^2}=3.4\ \text{eV}", font_size=30),
                    Tex(r"recoil negligible: $T_0=Q$", font_size=26, color=GREY_A)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([3.5, 1.6, 0])
        with self.say("Nuclear beta decay, as on sheet three. Tritium is more strongly bound than helium three, yet decays "
                      "into it: the neutron outweighs proton plus electron by zero point seven eight two MeV, and the loss of "
                      "binding is only zero point seven six four. That leaves eighteen point six keV. The helium recoils with "
                      "at most three point four electronvolts, so the electron spectrum ends at Q."):
            self.play(Write(tri), run_time=1.2)
            self.play(Write(wk[0]), run_time=self.t_left(0.25))
            self.play(Write(wk[1]), run_time=self.t_left(0.35))
            self.play(Write(wk[2]), run_time=self.t_left(0.6))
            self.play(FadeIn(wk[3]), run_time=self.t_left())
        with self.say("Three bodies share the energy, so the spectrum is continuous: p E times E zero minus E squared, the "
                      "phase space of electron and neutrino."):
            self.play(Write(form), Create(ax), FadeIn(xl), FadeIn(yl), run_time=self.t_left(0.4))
            self.play(Create(sp), FadeIn(area), Create(e0m), run_time=self.t_left())
        self.clear_all()

        ax3 = plain_axes([-10, 1, 2], [0, 10, 2], 7.6, 4.4).move_to([-1.6, -0.9, 0])
        x3 = MathTex(r"E_e-E_0\ (\text{eV})", font_size=28).next_to(ax3.x_axis, RIGHT, buff=0.2)
        y3 = MathTex(r"K(E_e)", font_size=28).next_to(ax3.y_axis, UP, buff=0.1)
        t0 = VGroup(*[MathTex(s, font_size=24, color=GREY_B).next_to(ax3.c2p(v, 0), DOWN, buff=0.12)
                      for v, s in ((-10, "-10"), (-5, "-5"))])
        k0 = ax3.plot(lambda x: -x, x_range=[-10, 0, 0.01], color=GREY_A, stroke_width=3)
        k0l = MathTex(r"m_\nu=0", font_size=28, color=GREY_A).next_to(ax3.c2p(-7, 7), UR, buff=0.1)
        m = 2.0
        km = ax3.plot(lambda x: np.sqrt(max(-x * np.sqrt(max(x * x - m * m, 0)), 0)), x_range=[-10, -m, 0.002],
                      color=YELLOW, stroke_width=4)
        kml = MathTex(r"m_\nu c^2=2\ \text{eV}", font_size=28, color=YELLOW).next_to(ax3.c2p(-3.2, 1.5), DL, buff=0.1)
        sh = DoubleArrow(ax3.c2p(-m, -0.7), ax3.c2p(0, -0.7), buff=0, color=YELLOW, tip_length=0.15, stroke_width=3)
        shl = MathTex(r"m_\nu c^2", font_size=26, color=YELLOW).next_to(sh, LEFT, buff=0.15)
        kf = MathTex(r"K=\sqrt{\frac{\mathrm dN/\mathrm dE_e}{F\,p_eE_e}}\ \propto\ \sqrt{(E_0-E_e)\sqrt{(E_0-E_e)^2-m_\nu^2c^4}}",
                     font_size=34).to_edge(UP, buff=0.35)
        res = Tex(r"KATRIN:\\ $m_\nu<0.45$ eV$/c^2$", font_size=32, color=TEAL_C).move_to([5.0, 0.3, 0])
        with self.say("Divide out the electron phase space and take the root: the Kurie plot, a straight line ending at E "
                      "zero. A neutrino mass pulls the end down by m nu c squared and bends the line. KATRIN, with tritium, "
                      "finds the neutrino mass below zero point four five electronvolts."):
            self.play(Write(kf), Create(ax3), FadeIn(x3), FadeIn(y3), FadeIn(t0), run_time=2.2)
            self.play(Create(k0), FadeIn(k0l), run_time=self.t_left(0.3))
            self.play(Create(km), FadeIn(kml), GrowFromCenter(sh), FadeIn(shl), run_time=self.t_left(0.6))
            self.play(FadeIn(res), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"Fermi gas: $p_F\approx250$ MeV$/c$, $E_F\approx33$ MeV, $V_0\approx40$ MeV", "Fermi gas: two hundred fifty MeV per c, thirty-three MeV, a forty MeV well."),
            (r"magic numbers from spin--orbit; odd $A$: $J^P$ of the last nucleon", "Shell model: spin and parity from the last nucleon."),
            (r"$Q_{\beta^-}=0.782\ \text{MeV}-\Delta B$; \ $\mathrm dN/\mathrm dE\propto p_eE_e(E_0-E_e)^2$", "Beta decay: Q from binding energies, and the phase-space spectrum."),
            (r"Kurie plot: endpoint shifts by $m_\nu c^2$", "The Kurie plot endpoint measures the neutrino mass."),
        ])


# =========================================================================== c19
class E5Ch19NuclearEnergy(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c19"
    TITLE = "Nuclear thermodynamics: fusion, nuclear energy and the Sun"

    def construct(self):
        self.intro("Nukleare Thermodynamik",
                   "How much energy do fission and fusion release, how does a reactor stay under control, and how "
                   "does the Sun burn hydrogen? Sheets three and four compute exactly this.")

        # ---- energy per kilogram (log bars from e5_overview_b) and the D-T worked example
        data = [("coal", 3.3e7, GREY_B), ("fission", 8.2e13, ORANGE), ("fusion $d+t$", 3.4e14, TEAL_C)]
        axb = plain_axes([0, 3.6, 1], [6, 15, 2], 5.6, 4.4).move_to([-3.5, -0.9, 0])
        ytk = VGroup(*[MathTex(rf"10^{{{e}}}", font_size=24, color=GREY_B).next_to(axb.c2p(0, e), LEFT, buff=0.12) for e in (8, 10, 12, 14)])
        yl = MathTex(r"\text{J/kg}", font_size=26).next_to(axb.y_axis, UP, buff=0.1)
        bars = VGroup()
        for i, (n_, v, c) in enumerate(data):
            x = 0.7 + 1.1 * i
            r = Rectangle(width=0.75, height=axb.c2p(0, np.log10(v))[1] - axb.c2p(0, 6)[1], stroke_width=0, fill_color=c,
                          fill_opacity=0.8).move_to(axb.c2p(x, 6), aligned_edge=DOWN)
            bars.add(VGroup(r, Tex(n_, font_size=26, color=c).next_to(axb.c2p(x, 6), DOWN, buff=0.15)))
        sc = VGroup(Tex(r"coal: 4 eV per C atom", font_size=28, color=GREY_B),
                    Tex(r"$^{235}$U: 200 MeV $=0.9$ MeV per nucleon", font_size=28, color=ORANGE),
                    Tex(r"1 g $^{235}$U $=8\cdot10^{10}$ J $=2.5$ t of coal", font_size=28, color=ORANGE)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.4, 2.4, 0])
        dt = VGroup(MathTex(r"d+t\to{}^4\text{He}\,(3.5)+n\,(14.1\ \text{MeV})", font_size=32),
                    MathTex(r"Q=(2.014102+3.016049-4.002603-1.008665)\,\text{u}\,c^2", font_size=28),
                    MathTex(r"=17.59\ \text{MeV}=3.5\ \text{MeV per nucleon}", font_size=30, color=TEAL_C),
                    MathTex(r"1\ \text{g fuel}:\ \frac{N_A}{5.03}\cdot17.59\ \text{MeV}=3.4\cdot10^{11}\ \text{J}", font_size=30, color=TEAL_C),
                    Tex(r"never Bethe--Weizs\"acker for light nuclei (gives 24.7 MeV)", font_size=26, color=RED_B)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.3, -1.3, 0])
        with self.say("Chemistry moves electrons, a few electronvolts per atom. Fission of uranium two thirty-five releases "
                      "two hundred MeV, almost one MeV per nucleon: one gram equals two and a half tonnes of coal."):
            self.play(Create(axb), FadeIn(ytk), FadeIn(yl), run_time=1)
            self.play(GrowFromEdge(bars[0][0], DOWN), FadeIn(bars[0][1]), FadeIn(sc[0]), run_time=self.t_left(0.3))
            self.play(GrowFromEdge(bars[1][0], DOWN), FadeIn(bars[1][1]), FadeIn(sc[1]), run_time=self.t_left(0.5))
            self.play(FadeIn(sc[2]), run_time=self.t_left())
        with self.say("Worked example, the fuel of ITER: deuterium plus tritium gives helium four and a neutron. From the "
                      "tabulated atomic masses, Q is seventeen point six MeV, three and a half per nucleon, and a gram of "
                      "fuel gives three times ten to the eleven joules. Never use the mass formula here: it knows nothing "
                      "about nuclei this light."):
            self.play(Write(dt[0]), run_time=self.t_left(0.2))
            self.play(Write(dt[1]), run_time=self.t_left(0.25))
            self.play(Write(dt[2]), GrowFromEdge(bars[2][0], DOWN), FadeIn(bars[2][1]), run_time=self.t_left(0.35))
            self.play(Write(dt[3]), run_time=self.t_left(0.6))
            self.play(FadeIn(dt[4]), run_time=self.t_left())
        self.clear_all()

        # ---- chain reaction: why delayed neutrons make a reactor controllable
        axr = Axes(x_range=[0, 10, 2], y_range=[0, 5, 1], x_length=6.4, y_length=4.2,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [2, 4, 6, 8, 10]}).move_to([-3.0, -0.9, 0])
        rty = VGroup(*[MathTex(rf"10^{{{e}}}", font_size=22, color=GREY_B).next_to(axr.c2p(0, e), LEFT, buff=0.12) for e in (1, 2, 3, 4)])
        rx = MathTex(r"t\ (\text{s})", font_size=26).next_to(axr.x_axis, DOWN, buff=0.4).align_to(axr.x_axis, RIGHT)
        ry = MathTex(r"n/n_0", font_size=26).next_to(axr.y_axis, UP, buff=0.1)
        prompt = axr.plot(lambda t: t / np.log(10), x_range=[0, 10, 0.02], color=RED_C, stroke_width=4)
        delayed = axr.plot(lambda t: t / 85 / np.log(10), x_range=[0, 10, 0.02], color=TEAL_C, stroke_width=4)
        pl = Tex(r"prompt only: $\tau=10^{-3}$ s", font_size=26, color=RED_C).next_to(axr.c2p(6.2, 2.9), LEFT, buff=0.1)
        dl = Tex(r"with delayed $n$: $\tau_\text{eff}\approx0.1$ s", font_size=26, color=TEAL_C).next_to(axr.c2p(9.5, 0.12), UP, buff=0.15
                                                                                                       ).shift(LEFT * 1.0)
        kk = Tex(r"$k=1.001$", font_size=26, color=GREY_A).move_to(axr.c2p(1.6, 4.6))
        ch = VGroup(MathTex(r"n(t)=n_0\,e^{(k-1)\,t/\tau}", font_size=36, color=YELLOW),
                    Tex(r"$k<1$: dies out; \ $k=1$: critical", font_size=28),
                    Tex(r"fast $n$ (MeV) moderated to 0.025 eV", font_size=28),
                    Tex(r"0.65\,\% of neutrons are delayed by seconds", font_size=28),
                    Tex(r"$\Rightarrow$ control rods are fast enough", font_size=28, color=TEAL_C)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([3.8, 0.6, 0])
        with self.say("A reactor runs a chain reaction (Kettenreaktion). Each fission frees two or three fast "
                      "neutrons; a moderator slows them so they can split the next uranium nucleus. The multiplication "
                      "factor k must be exactly one. With prompt neutrons alone, a generation takes a millisecond, and k "
                      "of one point zero zero one multiplies the power twenty thousand fold in ten seconds. But point six five "
                      "percent of the neutrons come seconds late, which stretches the time scale to minutes: control rods "
                      "can follow."):
            self.play(Write(ch[0]), FadeIn(ch[1]), run_time=self.t_left(0.2))
            self.play(FadeIn(ch[2]), Create(axr), FadeIn(rty), FadeIn(rx), FadeIn(ry), FadeIn(kk), run_time=self.t_left(0.25))
            self.play(Create(prompt), FadeIn(pl), run_time=self.t_left(0.4))
            self.play(FadeIn(ch[3]), Create(delayed), FadeIn(dl), run_time=self.t_left(0.6))
            self.play(FadeIn(ch[4]), run_time=self.t_left())
        self.clear_all()

        # ---- Gamow window (from e5_overview_b)
        kT, EG = 1.35, 493.0
        axg = tick_axes([0, 20, 5], [0, 1.1, 0.5], 7.6, 4.2, xn=[5, 10, 15, 20]).move_to([-2.2, -0.8, 0])
        gxl = MathTex(r"E\ (\text{keV})", font_size=28).next_to(axg.x_axis, DOWN, buff=0.4).align_to(axg.x_axis, RIGHT)
        mb = axg.plot(lambda E: np.exp(-E / kT), x_range=[0, 20, 0.02], color=RED_C, stroke_width=3.5)
        tun = axg.plot(lambda E: np.exp(-np.sqrt(EG / max(E, 1e-3))) / np.exp(-np.sqrt(EG / 20)), x_range=[0.3, 20, 0.02],
                       color=BLUE_C, stroke_width=3.5)
        prod = lambda E: np.exp(-E / kT - np.sqrt(EG / max(E, 1e-3)))
        E0 = (EG * kT ** 2 / 4) ** (1 / 3)
        pm = prod(E0)
        pk = axg.plot(lambda E: prod(E) / pm, x_range=[0.3, 20, 0.02], color=YELLOW, stroke_width=4.5)
        pka = axg.get_area(pk, x_range=[0.3, 20], color=YELLOW, opacity=0.25)
        lmb = MathTex(r"e^{-E/kT}", font_size=32, color=RED_C).next_to(axg.c2p(1.0, 0.72), RIGHT, buff=0.05)
        ltn = MathTex(r"e^{-\sqrt{E_G/E}}", font_size=32, color=BLUE_C).move_to(axg.c2p(16.6, 0.25))
        lpk = MathTex(r"E_0=\Big(\frac{E_G\,(kT)^2}{4}\Big)^{1/3}", font_size=34, color=YELLOW).move_to([4.6, 1.3, 0])
        sun = VGroup(MathTex(r"\text{Sun, }pp:\ kT=1.35\ \text{keV}", font_size=30, color=GREY_A),
                     MathTex(r"E_G=493\ \text{keV}\Rightarrow E_0=6.1\ \text{keV}", font_size=30, color=GREY_A)).arrange(DOWN, buff=0.2)
        sun.next_to(lpk, DOWN, buff=0.45)
        nts = Tex("(each curve scaled to 1)", font_size=24, color=GREY_C).next_to(axg, UP, buff=0.1).align_to(axg, RIGHT)
        rate = MathTex(r"\dot N=n_1n_2\langle\sigma v\rangle", font_size=34).next_to(sun, DOWN, buff=0.45)
        with self.say("Fusion needs the nuclei to touch, yet in the Sun's core k T is only one point three five keV, far below "
                      "the Coulomb barrier. The Maxwell-Boltzmann tail falls, the tunnelling probability rises, and their "
                      "product is a narrow window, the Gamow peak, around six keV for two protons. The rate per volume is n "
                      "one n two times sigma v, averaged over that window."):
            self.play(Create(axg), FadeIn(gxl), FadeIn(nts), run_time=1)
            self.play(Create(mb), FadeIn(lmb), run_time=self.t_left(0.2))
            self.play(Create(tun), FadeIn(ltn), run_time=self.t_left(0.25))
            self.play(Create(pk), FadeIn(pka), Write(lpk), run_time=self.t_left(0.45))
            self.play(FadeIn(sun), run_time=self.t_left(0.5))
            self.play(Write(rate), run_time=self.t_left())
        self.clear_all()

        # ---- pp chain and the Sun's lifetime (worked example, sheet 4)
        steps = VGroup(MathTex(r"p+p\to d+e^++\nu_e", font_size=34, color=ORANGE),
                       MathTex(r"d+p\to{}^3\text{He}+\gamma", font_size=34),
                       MathTex(r"^3\text{He}+{}^3\text{He}\to{}^4\text{He}+2p", font_size=34)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([-3.6, 2.4, 0])
        wk = Tex(r"weak: sets the Sun's pace", font_size=26, color=ORANGE).next_to(steps[0], RIGHT, buff=0.4)
        net = MathTex(r"4p\to{}^4\text{He}+2e^++2\nu_e:\ \ Q=\big[4M(^1\text{H})-M(^4\text{He})\big]c^2=26.7\ \text{MeV}",
                      font_size=32, color=YELLOW).move_to([0, 0.75, 0])
        life = VGroup(MathTex(r"\Phi_\nu=6.89\cdot10^{14}\ \text{m}^{-2}\text{s}^{-1}\ \text{at}\ d=1.5\cdot10^{11}\ \text{m}", font_size=30),
                      MathTex(r"\dot N_\nu=4\pi d^2\,\Phi_\nu=1.95\cdot10^{38}\ \text{s}^{-1},\qquad \dot N_p=2\dot N_\nu", font_size=30),
                      MathTex(r"N_p=\frac{0.71\,M_\odot}{m_p}=8.4\cdot10^{56}", font_size=30),
                      MathTex(r"t=\frac{N_p}{\dot N_p}=2.2\cdot10^{18}\ \text{s}\approx7\cdot10^{10}\ \text{a}", font_size=32, color=YELLOW),
                      Tex(r"only the core burns: really $\approx10^{10}$ a", font_size=28, color=GREY_A)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([0, -1.9, 0])
        with self.say("The Sun burns hydrogen in the p p chain (pp-Kette). The first step turns a proton into a neutron, a "
                      "weak process, and that slowness sets the Sun's lifetime. Net, four protons become helium four, two "
                      "positrons and two neutrinos: twenty-six point seven MeV, counting the annihilated positrons."):
            self.play(LaggedStart(*[Write(s) for s in steps], lag_ratio=0.5), run_time=self.t_left(0.4))
            self.play(FadeIn(wk), run_time=self.t_left(0.3))
            self.play(Write(net), run_time=self.t_left())
        with self.say("Worked example from sheet four: two neutrinos per helium. The measured flux times four pi d squared "
                      "gives two times ten to the thirty-eight neutrinos per second, so twice as many protons burn. With "
                      "seventy-one percent hydrogen, all protons would last seventy billion years. Only the core burns, so "
                      "the real figure is ten billion."):
            self.play(Write(life[0]), run_time=self.t_left(0.15))
            self.play(Write(life[1]), run_time=self.t_left(0.3))
            self.play(Write(life[2]), run_time=self.t_left(0.3))
            self.play(Write(life[3]), run_time=self.t_left(0.55))
            self.play(FadeIn(life[4]), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"fission 0.9, fusion 3.5 MeV per nucleon; light nuclei: use tabulated masses",
             "Fission about one MeV per nucleon, fusion three and a half; for light nuclei use tabulated masses."),
            (r"$k=1$, controllable thanks to delayed neutrons", "A reactor is controllable thanks to delayed neutrons."),
            (r"Gamow peak: Maxwell--Boltzmann $\times$ tunnelling", "Fusion happens in the Gamow window."),
            (r"$4p\to{}^4\text{He}+26.7$ MeV, two $\nu_e$ each", "Each helium: twenty-six point seven MeV and two neutrinos."),
        ])


# =========================================================================== c21
class E5Ch21Appendix(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c21"
    TITLE = "Appendix: accelerators, detectors, angular-momentum coupling"

    def construct(self):
        self.intro("Anhang: Beschleuniger, Detektoren, Kopplung von Drehimpulsen",
                   "The tools of the trade: what energy an accelerator really delivers, how particles lose energy in "
                   "matter, and how a detector tells them apart.")

        # ---- centre-of-mass energy: fixed target versus collider
        axs = Axes(x_range=[0, 1000, 200], y_range=[0, 2000, 500], x_length=6.0, y_length=4.2,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [200, 400, 600, 800, 1000]},
                   y_axis_config={"numbers_to_include": [500, 1000, 1500, 2000]}).move_to([-3.1, -0.8, 0])
        sx = MathTex(r"E\ \text{per beam (GeV)}", font_size=24).next_to(axs.x_axis, DOWN, buff=0.4).align_to(axs.x_axis, RIGHT)
        sy = MathTex(r"\sqrt s\ (\text{GeV})", font_size=24).next_to(axs.y_axis, UP, buff=0.1)
        col = axs.plot(lambda E: 2 * E, x_range=[0, 1000, 5], color=YELLOW, stroke_width=4)
        fix = axs.plot(lambda E: np.sqrt(2 * E * 0.938), x_range=[0, 1000, 2], color=ORANGE, stroke_width=4)
        coll = MathTex(r"\text{collider: }2E", font_size=28, color=YELLOW).next_to(axs.c2p(620, 1240), LEFT, buff=0.2)
        fixl = MathTex(r"\text{fixed target: }\sqrt{2Em_pc^2}", font_size=28, color=ORANGE).next_to(axs.c2p(600, 34), UP, buff=0.2)
        hera = VGroup(MathTex(r"\sqrt s=\sqrt{(p_1+p_2)^2c^2}", font_size=32),
                      Tex(r"HERA: $e$ 27.5 GeV on $p$ 920 GeV", font_size=28, color=GREY_A),
                      MathTex(r"\sqrt s\approx2\sqrt{E_eE_p}=318\ \text{GeV}", font_size=32, color=YELLOW),
                      MathTex(r"\text{fixed target: }E_e=\frac{s}{2m_pc^2}=54\ \text{TeV}", font_size=32, color=ORANGE)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.6, 1.4, 0])
        with self.say("What counts in a collision is the centre-of-mass energy, root s. Colliding beams give twice the beam "
                      "energy; on a fixed target most of the energy goes into moving the centre of mass, and root s grows "
                      "only like the square root. Worked example, HERA: electrons of twenty-seven point five GeV on protons "
                      "of nine hundred twenty give three hundred eighteen GeV. A fixed target would need fifty-four TeV "
                      "electrons."):
            self.play(Create(axs), FadeIn(sx), FadeIn(sy), Write(hera[0]), run_time=1.5)
            self.play(Create(col), FadeIn(coll), run_time=self.t_left(0.2))
            self.play(Create(fix), FadeIn(fixl), run_time=self.t_left(0.3))
            self.play(FadeIn(hera[1]), Write(hera[2]), run_time=self.t_left(0.55))
            self.play(Write(hera[3]), run_time=self.t_left())
        self.clear_all()

        # ---- synchrotron: bending and radiation loss
        Oc = np.array([-4.0, -0.4, 0])
        ring = Circle(radius=2.2, color=GREY_B, stroke_width=6).move_to(Oc)
        mags = VGroup(*[Rectangle(width=0.5, height=0.3, fill_color=BLUE_D, fill_opacity=0.9, stroke_width=0)
                        .move_to(Oc + 2.2 * np.array([np.cos(a), np.sin(a), 0])).rotate(a + PI / 2) for a in np.linspace(0, 2 * PI, 8, endpoint=False)])
        ph = ValueTracker(0)
        bunch = always_redraw(lambda: Dot(Oc + 2.2 * np.array([np.cos(ph.get_value()), np.sin(ph.get_value()), 0]),
                                          radius=0.13, color=YELLOW))
        glow = always_redraw(lambda: Line(Oc + 2.2 * np.array([np.cos(ph.get_value()), np.sin(ph.get_value()), 0]),
                                          Oc + 2.2 * np.array([np.cos(ph.get_value()), np.sin(ph.get_value()), 0])
                                          + 1.0 * np.array([-np.sin(ph.get_value()), np.cos(ph.get_value()), 0]),
                                          color=PURPLE_A, stroke_width=4))
        bl = MathTex(r"B", font_size=30, color=BLUE_C).move_to(Oc)
        sy_ = VGroup(MathTex(r"p\,[\text{GeV}/c]=0.3\,B\,[\text{T}]\,R\,[\text{m}]", font_size=34, color=YELLOW),
                     MathTex(r"-\Delta E=\frac{4\pi\alpha\hbar c}{3R}\,\beta^3\gamma^4", font_size=36),
                     Tex(r"LEP, $e$ 100 GeV: 2.9 GeV per turn", font_size=28, color=PURPLE_A),
                     Tex(r"LHC, $p$ 7 TeV: 6.7 keV per turn", font_size=28, color=GREY_A),
                     MathTex(r"(m_p/m_e)^4=1.1\cdot10^{13}", font_size=30, color=GREY_A)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.1, 0.0, 0])
        with self.say("In a synchrotron, dipole magnets hold the beam on a ring: p in GeV per c is zero point three B R, in "
                      "tesla and metres. Bent particles radiate, and the loss per turn grows like gamma to the fourth over R. "
                      "At LEP, electrons lost three percent of their energy every turn; protons, two thousand times heavier, "
                      "hardly radiate."):
            self.play(Create(ring), FadeIn(mags), FadeIn(bl), Write(sy_[0]), run_time=1.5)
            self.add(bunch, glow)
            self.play(ph.animate.set_value(2 * PI), Write(sy_[1]), run_time=self.t_left(0.4), rate_func=linear)
            self.play(ph.animate.set_value(4 * PI), FadeIn(sy_[2]), FadeIn(sy_[3]), FadeIn(sy_[4]), run_time=self.t_left(),
                      rate_func=linear)
        self.clear_all()

        # ---- Bethe-Bloch (from e5_overview_b) and the sheet-4 example
        K, Z, A, I, me, M = 0.307075, 26, 55.85, 260e-6, 0.511, 105.658

        def bb(bg):
            g = np.sqrt(1 + bg * bg)
            b2 = bg * bg / (g * g)
            W = 2 * me * bg * bg / (1 + 2 * g * me / M + (me / M) ** 2)
            return K * Z / A / b2 * (0.5 * np.log(2 * me * bg * bg * W / I ** 2) - b2)

        bbf = MathTex(r"-\Big\langle\frac{\mathrm dE}{\mathrm dx}\Big\rangle=K\,z^2\,\frac ZA\,\frac1{\beta^2}"
                      r"\Big[\frac12\ln\frac{2m_ec^2\beta^2\gamma^2W_\text{max}}{I^2}-\beta^2-\frac{\delta}{2}\Big]",
                      font_size=32).to_edge(UP, buff=0.3)
        ax = plain_axes([0, 3.5, 1], [0, 1.05, 0.5], 6.4, 4.0).move_to([-3.2, -1.0, 0])

        def P(lx, ly):
            return ax.c2p(lx + 0.5, ly)
        xt = VGroup(*[MathTex(s, font_size=22, color=GREY_B).next_to(P(v, 0), DOWN, buff=0.12)
                      for v, s in ((0, "1"), (1, "10"), (2, "100"), (3, "1000"))])
        yt = VGroup(*[MathTex(s, font_size=22, color=GREY_B).next_to(P(-0.5, np.log10(float(s))), LEFT, buff=0.12)
                      for s in ("1", "2", "5", "10")])
        xl = MathTex(r"\beta\gamma", font_size=26).next_to(ax.x_axis, DOWN, buff=0.45).align_to(ax.x_axis, RIGHT)
        yl = MathTex(r"\text{MeV cm}^2/\text{g (iron)}", font_size=24).next_to(ax.y_axis, UP, buff=0.1).shift(RIGHT * 0.6)
        cur = ax.plot(lambda u: np.log10(bb(10 ** (u - 0.5))), x_range=[0, 3.5, 0.01], color=YELLOW, stroke_width=4)
        bgm = 3.3
        mn = Dot(P(np.log10(bgm), np.log10(bb(bgm))), color=WHITE, radius=0.07)
        mnl = Tex(r"minimum $\beta\gamma\approx3$--$4$", font_size=24).next_to(mn, DOWN, buff=0.2)
        b2l = MathTex(r"\propto1/\beta^2", font_size=28, color=GREY_A).next_to(P(-0.25, np.log10(bb(10 ** -0.25))), RIGHT, buff=0.2)
        bg3 = 3000 / M
        mu3 = Dot(P(np.log10(np.sqrt((3000 / M) ** 2 - 1)), np.log10(bb(np.sqrt(bg3 ** 2 - 1)))), color=TEAL_C, radius=0.09)
        mu3l = MathTex(r"\mu,\ 3\ \text{GeV}", font_size=24, color=TEAL_C).next_to(mu3, DR, buff=0.1)
        ex = VGroup(Tex(r"$\mu$, $E=3$ GeV, 5 cm iron:", font_size=28, color=TEAL_C),
                    MathTex(r"\gamma=28.4,\ \ W_\text{max}=646\ \text{MeV}", font_size=28),
                    MathTex(r"[\dots]=13.85\ \ (\delta\text{ neglected})", font_size=28),
                    MathTex(r"0.143\cdot13.85=1.98\ \tfrac{\text{MeV cm}^2}{\text g}", font_size=28),
                    MathTex(r"\times7.874\ \tfrac{\text g}{\text{cm}^3}\times5\ \text{cm}=78\ \text{MeV}", font_size=28, color=YELLOW),
                    Tex(r"2.6\,\% of $E$: $\mathrm dE/\mathrm dx$ constant", font_size=26, color=GREY_A)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.9, -0.9, 0])
        with self.say("Charged particles lose energy by ionisation, described by the Bethe-Bloch formula: z squared over beta "
                      "squared times a logarithm. It depends on charge and velocity, not on mass, falls to a minimum near beta "
                      "gamma of three to four, one and a half to two MeV per gram per square centimetre, then rises slowly."):
            self.play(Write(bbf), run_time=2.5)
            self.play(Create(ax), FadeIn(xt), FadeIn(yt), FadeIn(xl), FadeIn(yl), run_time=1)
            self.play(Create(cur), FadeIn(b2l), run_time=self.t_left(0.6))
            self.play(FadeIn(mn, scale=2), FadeIn(mnl), run_time=self.t_left())
        with self.say("Worked example from sheet four: a three GeV muon through five centimetres of iron. Gamma is twenty-eight "
                      "point four, the bracket thirteen point eight five, the loss one point nine eight MeV per gram per square "
                      "centimetre. Times density and thickness: seventy-eight MeV, under three percent of its energy, so a "
                      "constant loss rate is fine."):
            self.play(FadeIn(ex[0]), FadeIn(mu3), FadeIn(mu3l), run_time=1)
            self.play(Write(ex[1]), run_time=self.t_left(0.25))
            self.play(Write(ex[2]), Write(ex[3]), run_time=self.t_left(0.35))
            self.play(Write(ex[4]), run_time=self.t_left(0.6))
            self.play(FadeIn(ex[5]), run_time=self.t_left())
        self.clear_all()

        # ---- Cherenkov cone (from e5_overview_b)
        n = 1.33
        beta = ValueTracker(0.65)
        tau = ValueTracker(0.0)
        x0, y0 = -5.4, -0.9
        dt_e, age_max = 0.25, 1.4

        def ckv():
            b, t = beta.get_value(), tau.get_value()
            g = VGroup()
            for i in range(int(t / dt_e) + 1):
                ti = i * dt_e
                age = t - ti
                if age > age_max or age < 0:
                    continue
                c = np.array([x0 + 2.4 * b * ti, y0, 0])
                g.add(Circle(radius=max(2.4 * age / n, 0.01), stroke_color=BLUE_C, stroke_width=2,
                             stroke_opacity=0.9 * (1 - age / age_max)).move_to(c))
            g.add(Dot([x0 + 2.4 * b * t, y0, 0], radius=0.1, color=YELLOW))
            return g
        ck = always_redraw(ckv)
        track = Line([x0, y0, 0], [x0 + 6.2, y0, 0], color=GREY_D, stroke_width=1.5)
        bl2 = always_redraw(lambda: MathTex(rf"\beta={beta.get_value():.2f},\ n=1.33", font_size=30).move_to([-3.5, 2.6, 0]))
        ceq = VGroup(MathTex(r"\beta>\frac1n,\qquad \cos\theta=\frac{1}{\beta n}", font_size=38, color=YELLOW),
                     MathTex(r"p_\text{thr}=\frac{mc}{\sqrt{n^2-1}}", font_size=38),
                     MathTex(r"n=1.05:\ \pi\ 0.44,\ K\ 1.54\ \text{GeV}/c", font_size=30, color=GREY_A),
                     Tex(r"light / no light brackets $\beta$: with $p$, the mass", font_size=28, color=GREY_A)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([4.0, 1.0, 0])
        with self.say("Faster than light in the medium, beta above one over n, a particle emits Cherenkov light on a cone, cos "
                      "theta equals one over beta n. The threshold momentum, m c over root n squared minus one, is "
                      "proportional to the mass: at n equal one point zero five, pions radiate above zero point four four "
                      "GeV, kaons only above one point five four. Light or no light tells them apart."):
            self.add(track, ck, bl2)
            self.play(tau.animate.set_value(2.6), run_time=self.t_left(0.3), rate_func=linear)
            self.play(Write(ceq[0]), run_time=1.2)
            beta.set_value(0.97)
            tau.set_value(0.0)
            self.play(tau.animate.set_value(2.6), Write(ceq[1]), run_time=self.t_left(0.5), rate_func=linear)
            self.play(FadeIn(ceq[2]), run_time=self.t_left(0.4))
            self.play(FadeIn(ceq[3]), run_time=self.t_left())
        self.clear_all()

        # ---- layered detector and particle signatures (from e5_overview_b)
        Od = np.array([-6.4, -3.5, 0])
        layers = [(0.0, 2.6, GREY_E, "tracker + $B$"), (2.6, 3.4, GREEN_E, "EM calorimeter"),
                  (3.4, 4.7, BLUE_E, "hadron calorimeter"), (4.9, 5.6, PURPLE_E, r"muon chambers")]
        rings = VGroup(*[AnnularSector(inner_radius=r1, outer_radius=r2, angle=PI / 2, start_angle=0, fill_color=c,
                                       fill_opacity=0.55, stroke_width=1, stroke_color=GREY_B).move_arc_center_to(Od)
                         for r1, r2, c, _ in layers])

        def ray(a, r):
            return Od + r * np.array([np.cos(a), np.sin(a), 0])

        def arc_track(a0, curv, r_end, col):
            return VMobject(color=col, stroke_width=3.5).set_points_smoothly(
                [Od + r * np.array([np.cos(a0 + curv * r), np.sin(a0 + curv * r), 0]) for r in np.linspace(0, r_end, 40)])

        def blob(a, r, col, s=0.28):
            return Ellipse(width=2 * s, height=1.2 * s, color=col, fill_opacity=0.8, stroke_width=0).move_to(ray(a, r)).rotate(a)
        sig = VGroup(VGroup(arc_track(1.30, 0.05, 2.6, BLUE_C), blob(1.43, 2.95, BLUE_C)),
                     VGroup(DashedLine(Od, ray(1.0, 2.6), color=YELLOW, stroke_width=3), blob(1.0, 2.95, YELLOW)),
                     VGroup(arc_track(0.72, -0.05, 3.4, RED_C), blob(0.55, 4.0, RED_C, 0.4)),
                     VGroup(arc_track(0.40, 0.03, 5.9, GREEN_C)),
                     VGroup(DashedLine(Od, ray(0.12, 5.9), color=GREY_B, stroke_width=2)))
        names = ["electron: track + EM shower", "photon: EM shower, no track", "hadron: track + hadron shower",
                 r"muon: passes everything", r"neutrino: missing energy"]
        cols = [BLUE_C, YELLOW, RED_C, GREEN_C, GREY_B]
        leg = VGroup(*[Tex(s, font_size=28, color=c) for s, c in zip(names, cols)]).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        leg.move_to([3.6, -1.3, 0])
        lnames = VGroup(*[VGroup(Square(0.28, fill_color=c, fill_opacity=0.8, stroke_width=1, stroke_color=GREY_B),
                                 Tex(s, font_size=26, color=GREY_A)).arrange(RIGHT, buff=0.15) for _, _, c, s in layers])
        lnames = VGroup(VGroup(lnames[0], lnames[1]).arrange(RIGHT, buff=0.5),
                        VGroup(lnames[2], lnames[3]).arrange(RIGHT, buff=0.5)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        lnames.move_to([3.4, 1.9, 0])
        cal = MathTex(r"\text{calorimeter: }\frac{\delta E}{E}\propto\frac{1}{\sqrt E}", font_size=30, color=GREY_A).move_to([3.4, 3.2, 0])
        with self.say("A layered detector reads signatures. Curvature gives momentum and charge sign. Electrons: a track and an "
                      "electromagnetic shower. Photons: the shower without a track. Hadrons: a track and a hadronic shower. "
                      "Muons pass everything. Neutrinos: missing energy."):
            self.play(FadeIn(rings), FadeIn(lnames), FadeIn(cal), run_time=1)
            for s, l in zip(sig, leg):
                self.play(Create(s), FadeIn(l), run_time=min(1.4, self.t_left(0.2)))
                self.wait(self.t_left(0.12))
        self.clear_all()

        self.outro([
            (r"collider $\sqrt s=2E$; \ fixed target $\sqrt{2Em_pc^2}$", "Colliders give two E, fixed targets only root two E m."),
            (r"$p=0.3\,BR$; \ radiation loss $\propto\gamma^4/R$", "p equals zero point three B R, and electrons radiate like gamma to the fourth."),
            (r"Bethe--Bloch: $\propto z^2/\beta^2$, minimum $1.5$--$2$ MeV cm$^2$/g", "Bethe-Bloch: z squared over beta squared, with a minimum near beta gamma of three."),
            (r"Cherenkov: $\beta>1/n$, \ $p_\text{thr}=mc/\sqrt{n^2-1}$", "Cherenkov thresholds separate particles of equal momentum."),
        ])
