"""E5 Kern- und Teilchenphysik, 3-minute chapter videos for chapters 1-9 (units and
building blocks, global properties of nuclei, stability, scattering, shape of nuclei,
nucleon form factors, deep inelastic scattering, quarks and QCD, e+e- collisions)."""
from scipy.integrate import solve_ivp

from chapter_common import *

HC = 197.327          # MeV fm
ALPHA = 1 / 137.036
QRED, QGREEN, QBLUE = RED_C, GREEN_C, BLUE_C
PROT, NEUT = RED_D, GREY_B
MP = 0.938272         # GeV

# Bethe-Weizsaecker coefficients (Povh 2.8), MeV
AV, AS, AC, AA, DP = 15.67, 17.23, 0.714, 93.15, 11.2


def z_valley(A):
    """Most stable Z for given A (mass difference neglected)."""
    return A / (2 + 2 * (AC / AA) * A ** (2 / 3))


def b_semf(A, Z, pairing=True):
    N = A - Z
    d = 0.0
    if pairing and round(A) % 2 == 0:
        d = -DP if round(Z) % 2 == 0 else DP
    return AV * A - AS * A ** (2 / 3) - AC * Z ** 2 / A ** (1 / 3) - AA * (N - Z) ** 2 / (4 * A) - d / A ** 0.5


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


def curly(a, b, color=GREEN_C, amp=0.12, period=0.22, sw=3):
    """Gluon line: a coil from a to b."""
    a, b = np.array(a, float), np.array(b, float)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    n = np.array([-d[1], d[0], 0])
    k = max(2, int(round(L / period)))
    return ParametricFunction(lambda t: a + d * (L * t + 1.3 * amp * np.sin(2 * PI * k * t))
                              + n * amp * (1 - np.cos(2 * PI * k * t)),
                              t_range=[0, 1, 0.002], color=color, stroke_width=sw)


def coulomb_orbit(b, D, start=4.0, rmax=4.2):
    """Repulsive Coulomb trajectory (m = 1, v0 = 1, k = D/2) for impact parameter b."""
    k = D / 2

    def rhs(t, s):
        x, y, vx, vy = s
        r3 = (x * x + y * y) ** 1.5
        return [vx, vy, k * x / r3, k * y / r3]

    def out(t, s):
        return np.hypot(s[0], s[1]) - rmax - 1e-6
    out.terminal = True
    out.direction = 1
    v0 = np.sqrt(1 - 2 * k / np.hypot(start, b))
    sol = solve_ivp(rhs, [0, 40], [-start, b, v0, 0.0], events=out, max_step=0.02, rtol=1e-8, atol=1e-10)
    return sol.y[0], sol.y[1]


def col_list(items, fs=32, buff=0.3, color=WHITE):
    """Left-aligned column of MathTex lines."""
    return VGroup(*[MathTex(s, font_size=fs, color=color) for s in items]).arrange(DOWN, aligned_edge=LEFT, buff=buff)


# =========================================================================== c01
class E5Ch01HorsDoeuvre(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c01"
    TITLE = "Hors d'oeuvre: building blocks, interactions and units"

    def construct(self):
        self.intro(r"Hors d'{\oe}uvre: Bausteine, Wechselwirkungen, Einheiten",
                   "Before nuclei and quarks come the cast and the toolkit: which particles are elementary, which "
                   "forces act on them, and the few constants that turn an estimate into one line.")

        # ---- zoom: atom -> nucleus -> nucleon
        y0 = 0.4
        ca, cn, cq = np.array([-4.6, y0, 0]), np.array([0, y0, 0]), np.array([4.6, y0, 0])
        R = 1.3
        atom = Circle(radius=R, stroke_color=GREY_B, stroke_width=2, fill_color=BLUE_E, fill_opacity=0.25).move_to(ca)
        shells = VGroup(*[Circle(radius=r, stroke_color=BLUE_C, stroke_width=1.2, stroke_opacity=0.5).move_to(ca)
                          for r in (0.55, 0.95)])
        nucdot = Dot(ca, radius=0.07, color=PROT)
        rng = np.random.default_rng(3)
        balls = VGroup()
        for i in range(-3, 4):
            for j in range(-3, 4):
                p = np.array([(i + j / 2) * 0.42, j * 0.364, 0])
                if np.linalg.norm(p) < 1.0:
                    col = PROT if rng.random() < 0.47 else NEUT
                    balls.add(Circle(radius=0.2, stroke_color=BLACK, stroke_width=1, fill_color=col,
                                     fill_opacity=1).move_to(cn + p))
        pick = max(balls, key=lambda b: b.get_center()[0] + 0.01 * b.get_center()[1])
        nucleon = Circle(radius=R, stroke_color=WHITE, stroke_width=2, fill_color=PROT, fill_opacity=0.2).move_to(cq)
        quarks = VGroup(*[Dot(cq + 0.55 * np.array([np.cos(a), np.sin(a), 0]), radius=0.16, color=c)
                          for a, c in zip([PI / 2, PI / 2 + 2 * PI / 3, PI / 2 + 4 * PI / 3], [QRED, QGREEN, QBLUE])])
        ql = VGroup(*[MathTex(s, font_size=28).next_to(q, d, buff=0.08)
                      for s, q, d in zip(["u", "u", "d"], quarks, [UP, LEFT, RIGHT])])
        z1 = VGroup(DashedLine(nucdot.get_top(), cn + UP * R + LEFT * 0.3),
                    DashedLine(nucdot.get_bottom(), cn + DOWN * R + LEFT * 0.3)).set_stroke(GREY_B, 1.5)
        z2 = VGroup(DashedLine(pick.get_top(), cq + UP * R + LEFT * 0.3),
                    DashedLine(pick.get_bottom(), cq + DOWN * R + LEFT * 0.3)).set_stroke(GREY_B, 1.5)

        def lab(c, lines):
            g = VGroup(*[Tex(s, font_size=30, color=WHITE if i == 0 else GREY_B) for i, s in enumerate(lines)])
            return g.arrange(DOWN, buff=0.12).next_to(c + DOWN * R, DOWN, buff=0.3)

        la = lab(ca, ["atom", r"$\sim10^5$ fm", r"excitations: eV"])
        ln = lab(cn, ["nucleus", "a few fm", "excitations: MeV"])
        lq = lab(cq, ["nucleon", r"$0.8$ fm", r"$\Delta(1232)$: 300 MeV up"])
        hup = MathTex(r"\Delta p\gtrsim\frac{\hbar}{R}\ \Rightarrow\ E_\text{kin}\sim\frac{(\hbar c)^2}{2mc^2R^2}",
                      font_size=40).to_edge(UP, buff=0.3)
        est = MathTex(r"\text{nucleon in }R=2\ \text{fm}:\ E_\text{kin}\approx5\ \text{MeV}", font_size=34,
                      color=YELLOW).to_edge(DOWN, buff=0.3)
        with self.say("Subatomic physics is a story of scales. An atom is a hundred thousand femtometres across, with "
                      "excitations of electronvolts. Its nucleus spans a few femtometres, with excitations of MeV. A "
                      "nucleon is under one femtometre, and its first excited state lies three hundred MeV up. The "
                      "uncertainty principle (Unschärferelation) explains it: confine a particle to a region R, and its "
                      "momentum is at least h bar over R. A nucleon held in two femtometres has about five MeV of "
                      "kinetic energy. Smaller systems, larger energies."):
            self.play(FadeIn(atom), Create(shells), FadeIn(nucdot), FadeIn(la), run_time=1.5)
            self.wait(self.t_left(0.12))
            self.play(Create(z1), LaggedStart(*[GrowFromCenter(b) for b in balls], lag_ratio=0.05), FadeIn(ln),
                      run_time=2)
            self.wait(self.t_left(0.2))
            self.play(Create(z2), FadeIn(nucleon), LaggedStart(*[GrowFromCenter(q) for q in quarks], lag_ratio=0.3),
                      FadeIn(ql), FadeIn(lq), run_time=2)
            self.wait(self.t_left(0.15))
            self.play(Write(hup), run_time=2)
            self.play(FadeIn(est, shift=UP * 0.2), run_time=self.t_left(0.6))
        self.clear_all()

        # ---- the fermions and who carries which charge
        gen = [["u", "c", "t"], ["d", "s", "b"], ["e", r"\mu", r"\tau"], [r"\nu_e", r"\nu_\mu", r"\nu_\tau"]]
        cols_ = [QRED, QRED, BLUE_C, GREEN_C]
        X0, Y0, dx, dy = -3.6, 1.5, 1.4, 1.0
        cells = VGroup()
        for i, row in enumerate(gen):
            for j, s in enumerate(row):
                cells.add(MathTex(s, font_size=48, color=cols_[i]).move_to([X0 + j * dx, Y0 - i * dy, 0]))
        heads = VGroup(*[Tex(s, font_size=28, color=GREY_B).move_to([X0 + j * dx, Y0 + 0.9, 0])
                         for j, s in enumerate(["I", "II", "III"])])
        charges = VGroup(*[MathTex(s, font_size=30, color=GREY_B).move_to([X0 + 3 * dx + 0.2, Y0 - i * dy, 0])
                           for i, s in enumerate([r"+\tfrac23", r"-\tfrac13", r"-1", r"0"])])
        qh = Tex("charge", font_size=26, color=GREY_B).move_to([X0 + 3 * dx + 0.2, Y0 + 0.9, 0])
        rowl = VGroup(*[Tex(s, font_size=28, color=GREY_B).move_to([X0 - 1.6, Y0 - i * dy, 0])
                        for i, s in enumerate(["quarks", "", "leptons", ""])])
        bos = VGroup(
            MathTex(r"\gamma\quad 0", font_size=38),
            MathTex(r"g\ (\times8)\quad 0", font_size=38),
            MathTex(r"W^\pm\quad 80.4\ \text{GeV}", font_size=38),
            MathTex(r"Z^0\quad 91.2\ \text{GeV}", font_size=38),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38).move_to([4.6, 0.6, 0])
        bh = Tex(r"bosons (spin 1)", font_size=28, color=GREY_B).next_to(bos, UP, buff=0.3)
        b1 = SurroundingRectangle(VGroup(*cells[0:6]), color=QRED, buff=0.18, corner_radius=0.08)
        b2 = SurroundingRectangle(VGroup(*cells[0:9]), color=BLUE_C, buff=0.32, corner_radius=0.08)
        b3 = SurroundingRectangle(cells, color=YELLOW, buff=0.46, corner_radius=0.08)
        leg = VGroup(Tex("colour: strong", font_size=30, color=QRED),
                     Tex("electric charge: electromagnetic", font_size=30, color=BLUE_C),
                     Tex("weak charge: weak", font_size=30, color=YELLOW)).arrange(RIGHT, buff=0.6).to_edge(DOWN, buff=0.35)
        with self.say("The building blocks are twelve fermions of spin one half: six quarks and six leptons, in three "
                      "generations. A particle feels a force only if it carries that force's charge. Quarks carry "
                      "colour, electric and weak charge; charged leptons electric and weak charge; neutrinos only weak "
                      "charge."):
            self.play(FadeIn(heads), FadeIn(rowl), FadeIn(qh),
                      LaggedStart(*[FadeIn(c, scale=1.3) for c in cells], lag_ratio=0.08), FadeIn(charges),
                      run_time=2.5)
            self.wait(self.t_left(0.25))
            self.play(Create(b1), FadeIn(leg[0]), run_time=self.t_left(0.33))
            self.play(Create(b2), FadeIn(leg[1]), run_time=self.t_left(0.5))
            self.play(Create(b3), FadeIn(leg[2]), run_time=self.t_left())
        with self.say("The forces are carried by bosons: the massless photon, eight massless gluons, and the W and Z, "
                      "at eighty and ninety-one GeV."):
            self.play(FadeIn(bh), LaggedStart(*[FadeIn(b, shift=LEFT * 0.2) for b in bos], lag_ratio=0.4),
                      run_time=self.t_left(0.8))
        self.clear_all()

        # ---- range of a force from the boson mass
        rng_eq = MathTex(r"\Delta t\approx\frac{\hbar}{Mc^2}\ \Rightarrow\ R\approx c\,\Delta t=\frac{\hbar c}{Mc^2}",
                         font_size=42).to_corner(UL, buff=0.5)
        ex = VGroup(MathTex(r"\gamma\ (M=0):\ R=\infty", font_size=36, color=GREY_B),
                    MathTex(r"\pi\ (140\ \text{MeV}):\ R\approx1.4\ \text{fm}", font_size=36, color=YELLOW),
                    MathTex(r"W\ (80\ \text{GeV}):\ R\approx0.0025\ \text{fm}", font_size=36, color=ORANGE)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).next_to(rng_eq, DOWN, buff=0.7).align_to(rng_eq, LEFT)
        ax = Axes(x_range=[0, 4, 1], y_range=[0, 3, 1], x_length=5.4, y_length=4.2,
                  axis_config={"include_ticks": False}).move_to([3.6, -0.6, 0])
        xl = MathTex(r"r\ (\text{fm})", font_size=30).next_to(ax.x_axis, DOWN, buff=0.2).align_to(ax.x_axis, RIGHT)
        yl = MathTex(r"V(r)", font_size=30).next_to(ax.y_axis, UP, buff=0.1)
        lam = ValueTracker(30.0)
        coul = DashedVMobject(ax.plot(lambda r: 1 / r, x_range=[1 / 3, 4, 0.01], color=GREY_B), num_dashes=40)
        cl = MathTex(r"\tfrac1r\ (\gamma)", font_size=30, color=GREY_B).next_to(ax.c2p(3.6, 1 / 3.6), UP, buff=0.15)
        yuk = always_redraw(lambda: ax.plot(lambda r: np.exp(-r / lam.get_value()) / r, x_range=[1 / 3, 4, 0.01],
                                            color=YELLOW, stroke_width=4))
        yk = MathTex(r"\frac{e^{-r/R}}{r}", font_size=34, color=YELLOW).move_to(ax.c2p(1.6, 1.8))
        with self.say("A boson of mass M can be borrowed only for a time h bar over M c squared, so its force reaches "
                      "about h bar c over M c squared. The photon reaches infinitely far. The pion, which carries the "
                      "force between nucleons, about one point four femtometres. The W, only two and a half thousandths "
                      "of a femtometre: that is why the weak force looks pointlike."):
            self.play(Write(rng_eq), Create(ax), FadeIn(xl), FadeIn(yl), Create(coul), FadeIn(cl), run_time=2.5)
            self.play(FadeIn(ex[0]), run_time=1)
            self.add(yuk)
            self.play(FadeIn(yk), FadeIn(ex[1]), lam.animate.set_value(1.41), run_time=self.t_left(0.5))
            self.play(FadeIn(ex[2]), lam.animate.set_value(0.3), run_time=self.t_left())
        self.clear_all()

        # ---- hbar c from SI, alpha, Coulomb energies
        l1 = MathTex(r"\hbar c=1.0546\cdot10^{-34}\,\text{J\,s}\cdot2.998\cdot10^{8}\,\tfrac{\text{m}}{\text{s}}",
                     r"=3.162\cdot10^{-26}\ \text{J\,m}", font_size=36)
        l2 = MathTex(r"=\frac{3.162\cdot10^{-26}}{1.602\cdot10^{-13}}\ \text{MeV}\cdot10^{15}\ \text{fm}",
                     r"=197.3\ \text{MeV\,fm}", font_size=36)
        l2[1].set_color(YELLOW)
        chain = VGroup(l1, l2).arrange(DOWN, aligned_edge=LEFT, buff=0.25).to_edge(UP, buff=0.3)
        if chain.width > 13:
            chain.scale_to_fit_width(13)
        al = col_list([r"\alpha=\frac{e^2}{4\pi\varepsilon_0\hbar c}=\frac{1}{137.0}",
                       r"\frac{e^2}{4\pi\varepsilon_0}=\alpha\hbar c=1.44\ \text{MeV\,fm}"], fs=36, buff=0.35)
        al[1].set_color(YELLOW)
        al.move_to([-3.7, -0.2, 0])
        exs = VGroup(MathTex(r"p\,p,\ 1\ \text{fm}:\ V=1.44\ \text{MeV}", font_size=32, color=GREY_A),
                     MathTex(r"\alpha\,{}^{208}\text{Pb},\ 9.1\ \text{fm}:\ V=\frac{2\cdot82\cdot1.44}{9.1}\ \text{MeV}=26\ \text{MeV}",
                             font_size=32, color=GREY_A)).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        exs.next_to(al, DOWN, buff=0.45).align_to(al, LEFT)
        axc = Axes(x_range=[0, 60, 10], y_range=[0, 50, 10], x_length=5.0, y_length=3.4,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [20, 40, 60]},
                   y_axis_config={"numbers_to_include": [10, 20, 30, 40, 50]}).move_to([3.9, -1.4, 0])
        cxl = MathTex(r"r\ (\text{fm})", font_size=26).next_to(axc.x_axis, DOWN, buff=0.35).align_to(axc.x_axis, RIGHT)
        cyl = MathTex(r"V\ (\text{MeV})", font_size=26).next_to(axc.y_axis, UP, buff=0.1)
        kc = 2 * 82 * ALPHA * HC
        vcurve = axc.plot(lambda r: kc / r, x_range=[kc / 50, 60, 0.05], color=BLUE_C, stroke_width=3.5)
        rr = ValueTracker(55.0)
        vdot = always_redraw(lambda: Dot(axc.c2p(rr.get_value(), kc / rr.get_value()), color=YELLOW, radius=0.08))
        vnum = DecimalNumber(kc / 55, num_decimal_places=1, font_size=28, color=YELLOW)
        vnum.add_updater(lambda d: d.set_value(kc / rr.get_value()))
        vlab = VGroup(MathTex(r"V=", font_size=28, color=YELLOW), vnum, MathTex(r"\text{MeV}", font_size=28, color=YELLOW))
        vlab.arrange(RIGHT, buff=0.08).move_to(axc.c2p(40, 40))
        cont = DashedLine(axc.c2p(9.09, 0), axc.c2p(9.09, 50), color=GREY_B, stroke_width=1.5)
        contl = Tex(r"contact", font_size=24, color=GREY_B).next_to(axc.c2p(9.09, 50), RIGHT, buff=0.1)
        with self.say("The workhorse is h bar c. Multiply h bar by c in SI units: three point one six times ten to the "
                      "minus twenty-six joule metres. One MeV is one point six times ten to the minus thirteen joules, "
                      "and a metre is ten to the fifteen femtometres. So h bar c is one hundred ninety-seven MeV "
                      "femtometres."):
            self.play(Write(l1), run_time=self.t_left(0.45))
            self.play(Write(l2), run_time=self.t_left())
        with self.say("The electric coupling is the fine-structure constant, alpha, one over one hundred thirty-seven. "
                      "So e squared over four pi epsilon zero is alpha h bar c, one point four four MeV femtometres, "
                      "and any Coulomb energy takes one line. Two protons one femtometre apart: one point four four MeV. "
                      "An alpha particle touching a lead nucleus, nine femtometres from its centre: twenty-six MeV."):
            self.play(Write(al), run_time=3)
            self.play(Create(axc), FadeIn(cxl), FadeIn(cyl), Create(vcurve), FadeIn(exs[0]), run_time=2)
            self.add(vdot, vlab)
            self.play(Create(cont), FadeIn(contl), FadeIn(exs[1]), rr.animate.set_value(9.09),
                      run_time=self.t_left(), rate_func=smooth)
        self.clear_all()

        # ---- natural units
        nu = col_list([r"\hbar=c=1:\quad \text{energy, mass, momentum in GeV;\ length, time in GeV}^{-1}",
                       r"1\ \text{GeV}^{-1}\ \mathrel{\widehat{=}}\ \hbar c/\text{GeV}=0.1973\ \text{fm}",
                       r"1\ \text{GeV}^{-2}\ \mathrel{\widehat{=}}\ (\hbar c)^2/\text{GeV}^2=0.389\ \text{mb}"], fs=36, buff=0.45)
        nu.to_edge(UP, buff=0.6)
        s1 = MathTex(r"\sigma=\frac{4\pi\alpha^2}{3s}", font_size=50).move_to([-3.2, -1.7, 0])
        s2 = MathTex(r"\sigma=\frac{4\pi\alpha^2", r"(\hbar c)^2", r"}{3s}", r"=\frac{86.9\ \text{nb}}{s\,[\text{GeV}^2]}",
                     font_size=50).move_to([1.2, -1.7, 0])
        s2[1].set_color(YELLOW)
        arr = Arrow(s1.get_right(), s2.get_left(), buff=0.2, color=GREY_B)
        with self.say("Particle physicists often set h bar and c to one, so lengths come out in inverse GeV. To get "
                      "back, multiply by the power of h bar c that fixes the dimension: one inverse GeV is zero point "
                      "one nine seven femtometres, one inverse GeV squared is zero point three nine millibarn. The "
                      "muon-pair cross section, four pi alpha squared over three s, becomes eighty-seven nanobarn over "
                      "s in GeV squared."):
            self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.15) for m in nu], lag_ratio=0.6), run_time=self.t_left(0.6))
            self.play(FadeIn(s1), run_time=1)
            self.play(GrowArrow(arr), TransformFromCopy(s1, s2), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"12 elementary fermions; a force acts only on its charge", "Twelve elementary fermions, and a force acts "
             "only on particles that carry its charge."),
            (r"range $R\approx\hbar c/(Mc^2)$", "The range of a force is h bar c over the boson's rest energy."),
            (r"$\hbar c=197.3$ MeV fm,\quad $\alpha\hbar c=1.44$ MeV fm,\quad $\alpha=1/137$",
             "Know h bar c, alpha h bar c and alpha by heart."),
            (r"natural units: restore $\hbar$, $c$ by dimensions; $1\ \text{GeV}^{-2}=0.389$ mb",
             "And restore h bar and c from natural units by dimensions."),
        ])
