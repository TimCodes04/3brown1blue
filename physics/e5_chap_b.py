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
                      "to electron plus photon would change both numbers: forbidden, and never seen."):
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
                      "minus five per GeV squared. Decay rates go like G F squared times the released energy to the "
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
                      "to the minus thirteen seconds; measured, two point nine. The weak charge is universal, and colours "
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
        pit = Tex(r"Pitfall: Povh's (10.27) is misprinted. Square the amplitude: $P=|\langle\nu_e|\nu(t)\rangle|^2\le1$",
                  font_size=26, color=RED_B).to_edge(DOWN, buff=0.15)
        with self.say("Neutrinos oscillate. An electron neutrino is a mix of two mass states. Each part runs with its own "
                      "energy, and the energies differ by delta m squared c to the fourth over two E. The amplitude to "
                      "find an electron neutrino again is the sum of the two arrows."):
            self.play(Write(st[0]), run_time=2.5)
            self.play(Create(circ), GrowArrow(a1), FadeIn(la1), run_time=1)
            self.add(a2, res)
            self.play(FadeIn(la2), FadeIn(lres), LE.animate.set_value(150), run_time=self.t_left(), rate_func=linear)
        with self.say("Square it: the probability to find a muon neutrino is sine squared two theta, times sine squared of "
                      "delta m squared c to the fourth L over four h bar c E. Careful: Povh's equation ten twenty-seven "
                      "is misprinted; always square the amplitude. Far away it averages to one half of sine squared two "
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
        sml = Tex("width, motion", font_size=24, color=YELLOW).next_to(axj.c2p(46, 0.25), UP, buff=0.1)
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
                   color=GREY_A).to_edge(DOWN, buff=0.3)
        with self.say("Compare the three interactions. The strong coupling runs from about one down to a tenth; "
                      "electromagnetism has alpha, one over one hundred thirty-seven; the weak force looks tiny only "
                      "because the W is heavy. Only the weak force changes flavour and violates parity and charge "
                      "conjugation."):
            self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.2) for c in tab], lag_ratio=0.5), run_time=self.t_left())
        with self.say("You see it in lifetimes. The Delta decays strongly in ten to the minus twenty-three seconds, the "
                      "Sigma zero electromagnetically in ten to the minus nineteen, the Lambda weakly in ten to the minus "
                      "ten. A particle always decays by the strongest interaction that its quantum numbers allow."):
            self.play(Create(nl), FadeIn(nlab), FadeIn(nt), run_time=1)
            for g in dots:
                self.play(FadeIn(g, shift=UP * 0.2), run_time=min(1.2, self.t_left(0.3)))
                self.wait(self.t_left(0.15))
            self.play(FadeIn(rule), run_time=self.t_left())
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
                      "Cabibbo-suppressed decay."):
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
