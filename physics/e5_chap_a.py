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
                   "Before nuclei and quarks: which particles are elementary, which forces act on them, and the "
                   "constants that turn an estimate into one line.")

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
        with self.say("Subatomic physics is a story of scales. An atom spans a hundred thousand femtometres, with "
                      "excitations of electronvolts; its nucleus a few femtometres, with excitations of MeV. A "
                      "nucleon is under one femtometre, and its first excited state lies three hundred MeV up. The "
                      "uncertainty principle (Unschärferelation) explains it: confine a particle to a region R, and its "
                      "momentum is at least h bar over R. A nucleon held in two femtometres has about five MeV of "
                      "kinetic energy."):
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
                      "about h bar c over M c squared. The photon reaches infinitely far. The pion, exchanged between "
                      "nucleons, about one point four femtometres. The W, only two and a half thousandths "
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
        veq = MathTex(r"V=", font_size=28, color=YELLOW).move_to(axc.c2p(34, 40))
        vun = MathTex(r"\text{MeV}", font_size=28, color=YELLOW)
        vnum.add_updater(lambda d: d.set_value(kc / rr.get_value()).next_to(veq, RIGHT, buff=0.1))
        vun.add_updater(lambda m: m.next_to(vnum, RIGHT, buff=0.12))
        vnum.next_to(veq, RIGHT, buff=0.1); vun.next_to(vnum, RIGHT, buff=0.12)
        vlab = VGroup(veq, vnum, vun)
        cont = DashedLine(axc.c2p(9.09, 0), axc.c2p(9.09, 50), color=GREY_B, stroke_width=1.5)
        contl = Tex(r"contact", font_size=24, color=GREY_B).next_to(axc.c2p(9.09, 50), RIGHT, buff=0.1)
        with self.say("The workhorse is h bar c. In SI units it is three point one six times ten to the minus "
                      "twenty-six joule metres. Converting joules to MeV and metres to femtometres "
                      "gives one hundred ninety-seven MeV femtometres."):
            self.play(Write(l1), run_time=self.t_left(0.45))
            self.play(Write(l2), run_time=self.t_left())
        with self.say("The electric coupling is the fine-structure constant, alpha, one over one hundred thirty-seven. "
                      "So e squared over four pi epsilon zero is alpha h bar c, one point four four MeV femtometres. "
                      "Two protons one femtometre apart: one point four four MeV. "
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
        s1 = MathTex(r"\sigma=\frac{4\pi\alpha^2}{3s}", font_size=50)
        s2 = MathTex(r"\sigma=\frac{4\pi\alpha^2(\hbar c)^2}{3s}=\frac{86.9\ \text{nb}}{s\,[\text{GeV}^2]}",
                     font_size=50)
        arr = MathTex(r"\Longrightarrow", font_size=50, color=GREY_B)
        VGroup(s1, arr, s2).arrange(RIGHT, buff=0.5).move_to([0, -1.7, 0])
        with self.say("With h bar and c set to one, lengths come out in inverse GeV. To get "
                      "back, multiply by the power of h bar c that fixes the dimension: one inverse GeV is zero point "
                      "one nine seven femtometres, one inverse GeV squared is zero point three nine millibarn. The "
                      "muon-pair cross section, four pi alpha squared over three s, becomes eighty-seven nanobarn over "
                      "s in GeV squared."):
            self.play(LaggedStart(*[FadeIn(m, shift=UP * 0.15) for m in nu], lag_ratio=0.6), run_time=self.t_left(0.6))
            self.play(FadeIn(s1), run_time=1)
            self.play(FadeIn(arr), run_time=0.6)
            self.play(Write(s2), run_time=self.t_left())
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


# =========================================================================== c02
class E5Ch02GlobalProperties(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c02"
    TITLE = "Global properties of nuclei"

    def construct(self):
        self.intro("Globale Eigenschaften der Kerne",
                   "How heavy is a nucleus, and why? The binding energy, explained term by term by the liquid-drop "
                   "mass formula.")

        # ---- notation and binding energy
        beq = MathTex(r"B(Z,A)=\big[Z\,M(^1\text{H})+N\,M_n-M(A,Z)\big]\,c^2", font_size=42).to_edge(UP, buff=0.4)
        note = MathTex(r"{}^{A}_{Z}\text{X}_{N}", font_size=80).move_to([-4.6, 1.3, 0])
        cls = VGroup(Tex(r"isotopes: same $Z$", font_size=30), Tex(r"isobars: same $A$", font_size=30),
                     Tex(r"isotones: same $N$", font_size=30), Tex(r"mirror nuclei: $Z\leftrightarrow N$", font_size=30),
                     MathTex(r"\text{isospin: }I_3=\tfrac{Z-N}{2}", font_size=30, color=TEAL_C)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        note.move_to([-4.6, 1.9, 0])
        cls.next_to(note, DOWN, buff=0.35)
        base = -2.5
        parts = Rectangle(width=1.5, height=4.0, stroke_width=2, color=BLUE_C, fill_opacity=0.35).move_to([0.6, base + 2.0, 0])
        whole = Rectangle(width=1.5, height=3.2, stroke_width=2, color=PROT, fill_opacity=0.35).move_to([3.6, base + 1.6, 0])
        floor = Line([-0.6, base, 0], [4.9, base, 0], color=GREY_C)
        pl = MathTex(r"Z\,M(^1\text{H})+N\,M_n", font_size=30).next_to(parts, DOWN, buff=0.2)
        wl = MathTex(r"M(A,Z)", font_size=30).next_to(whole, DOWN, buff=0.2)
        gap = DashedLine([1.35, base + 4.0, 0], [4.8, base + 4.0, 0], color=GREY_B)
        brace = BraceBetweenPoints([4.45, base + 4.0, 0], [4.45, base + 3.2, 0], RIGHT)
        bl = MathTex(r"B/c^2", font_size=34, color=YELLOW).next_to(brace, RIGHT, buff=0.1)
        fe = MathTex(r"^{56}\text{Fe}:\ B=492.3\ \text{MeV},\ B/A=8.79\ \text{MeV}", font_size=32, color=GREY_A)
        fe.to_corner(DL, buff=0.5)
        with self.say("A nucleus A Z X holds Z protons and N neutrons, A nucleons in all. Same Z: isotopes; same A: "
                      "isobars; same N: isotones. The binding energy is the mass "
                      "deficit: Z hydrogen atoms plus N neutrons, minus the atomic mass, times c squared. With atomic "
                      "masses throughout, the electrons cancel. Iron fifty-six is bound by four hundred ninety-two MeV, "
                      "eight point eight per nucleon."):
            self.play(FadeIn(note, scale=1.2), run_time=1.2)
            self.play(LaggedStart(*[FadeIn(c, shift=RIGHT * 0.2) for c in cls[:3]], lag_ratio=0.5), run_time=self.t_left(0.25))
            self.play(Write(beq), run_time=2.5)
            self.play(Create(floor), GrowFromEdge(parts, DOWN), GrowFromEdge(whole, DOWN), FadeIn(pl), FadeIn(wl),
                      run_time=1.5)
            self.play(Create(gap), GrowFromCenter(brace), FadeIn(bl), run_time=1)
            self.play(FadeIn(fe, shift=UP * 0.2), run_time=self.t_left())
        with self.say("Mirror nuclei, with Z and N swapped, such as carbon fourteen and oxygen fourteen, have almost the "
                      "same levels: the strong force treats protons and neutrons alike. Both are states of one nucleon "
                      "with isospin one half, and a nucleus has I three equal to Z minus N over two."):
            self.play(FadeIn(cls[3], shift=RIGHT * 0.2), Indicate(note), run_time=self.t_left(0.5))
            self.play(FadeIn(cls[4], shift=RIGHT * 0.2), run_time=self.t_left())
        self.clear_all()

        # ---- B/A built term by term
        semf = MathTex(r"B=a_vA", r"-a_sA^{2/3}", r"-a_c\frac{Z^2}{A^{1/3}}", r"-a_a\frac{(N-Z)^2}{4A}",
                       r"-\frac{\delta}{A^{1/2}}", font_size=38).to_edge(UP, buff=0.3)
        coef = MathTex(r"a_v=15.67,\ a_s=17.23,\ a_c=0.714,\ a_a=93.15,\ \delta=-11.2\,(gg),\,0,\,+11.2\,(uu)\ \ \text{MeV}",
                       font_size=26, color=GREY_B).next_to(semf, DOWN, buff=0.2)
        tcol = [GREEN_C, BLUE_C, RED_C, ORANGE, PURPLE_B]
        ax = Axes(x_range=[0, 250, 50], y_range=[0, 16, 4], x_length=8.4, y_length=4.5,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [50, 100, 150, 200, 250]},
                  y_axis_config={"numbers_to_include": [4, 8, 12, 16]}).move_to([-1.6, -1.3, 0])
        xl = MathTex("A", font_size=32).next_to(ax.x_axis, RIGHT, buff=0.15)
        yl = MathTex(r"B/A\ (\text{MeV})", font_size=30).next_to(ax.y_axis, UP, buff=0.12)

        def f(k):
            def g(A):
                Z = z_valley(A)
                v = AV
                if k >= 1:
                    v -= AS * A ** (-1 / 3)
                if k >= 2:
                    v -= AC * Z ** 2 / A ** (4 / 3)
                if k >= 3:
                    v -= AA * (A - 2 * Z) ** 2 / (4 * A ** 2)
                return v
            return g

        curves = [ax.plot(f(k), x_range=[4, 250, 1], color=tcol[k], stroke_width=4) for k in range(4)]
        names = ["volume", "surface", "Coulomb", "asymmetry", "pairing"]
        tl = VGroup(*[Tex(("" if i == 0 else r"$-$ ") + n, font_size=32, color=tcol[i]) for i, n in enumerate(names)])
        tl.arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([5.3, -0.6, 0])
        sat = MathTex(r"\varrho_N\approx0.17\ \text{fm}^{-3}", font_size=30, color=GREEN_C).move_to(ax.c2p(175, 13.2))
        with self.say("Divide by A. The Bethe-Weizsäcker formula (Bethe-Weizsäcker-Massenformel) treats the nucleus "
                      "as a liquid drop. Volume term: the nuclear force saturates, each nucleon binds only its "
                      "neighbours, so B grows like A, and all nuclei share one density, about zero point one seven "
                      "nucleons per cubic femtometre."):
            self.play(Write(semf), FadeIn(coef), run_time=2.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=1)
            self.play(Create(curves[0]), FadeIn(tl[0]), semf[0].animate.set_color(tcol[0]), run_time=1.5)
            self.play(FadeIn(sat), run_time=self.t_left())
        steps = [("Surface nucleons miss neighbours: minus a s A to the two thirds.", 1),
                 ("Protons repel: a charged sphere gives Z squared over A to the one third, with a c equal to three fifths alpha h bar c over r zero.", 2),
                 ("The Pauli principle penalises unequal numbers: the asymmetry term, N minus Z squared, over A.", 3)]
        for text, k in steps:
            with self.say(text):
                anims = [ReplacementTransform(curves[k - 1].copy(), curves[k]), curves[k - 1].animate.set_stroke(opacity=0.25),
                         FadeIn(tl[k]), semf[k].animate.set_color(tcol[k])]
                if k == 1:
                    anims.append(FadeOut(sat))
                self.play(*anims, run_time=self.t_left(0.8))
        with self.say("And like nucleons pair up: the pairing term."):
            self.play(FadeIn(tl[4]), semf[4].animate.set_color(tcol[4]), run_time=self.t_left(0.6))
        pk = Dot(ax.c2p(60, f(3)(60)), color=YELLOW, radius=0.08)
        pkl = MathTex(r"\text{Fe, Ni: }8.8", font_size=28, color=YELLOW).next_to(pk, UP, buff=0.15)
        ud = Dot(ax.c2p(238, f(3)(238)), color=YELLOW, radius=0.08)
        udl = MathTex(r"\text{U: }7.6", font_size=28, color=YELLOW).next_to(ud, UP, buff=0.15)
        fus = Arrow(ax.c2p(12, 3.2), ax.c2p(45, 6.5), buff=0, color=TEAL_C, stroke_width=5)
        fusl = Tex("fusion", font_size=30, color=TEAL_C).next_to(fus.get_end(), RIGHT, buff=0.1).shift(DOWN * 0.15)
        fis = Arrow(ax.c2p(235, 5.6), ax.c2p(130, 5.6), buff=0, color=ORANGE, stroke_width=5)
        fisl = Tex("fission", font_size=30, color=ORANGE).next_to(fis, DOWN, buff=0.1)
        with self.say("The result peaks near iron and nickel at eight point eight MeV per nucleon and falls to seven "
                      "point six for uranium. Fusion of light nuclei and fission of heavy ones "
                      "both climb toward the peak and release energy."):
            self.play(FadeIn(pk, scale=2), FadeIn(pkl), FadeIn(ud, scale=2), FadeIn(udl), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(GrowArrow(fus), FadeIn(fusl), run_time=1)
            self.play(GrowArrow(fis), FadeIn(fisl), run_time=self.t_left())
        self.clear_all()

        # ---- worked example A = 48, and where the drop fails
        zs = [20, 21, 22, 23]
        vals = [b_semf(48, z) / 48 for z in zs]
        axb = Axes(x_range=[19.3, 23.7, 1], y_range=[8.6, 8.85, 0.05], x_length=5.6, y_length=4.2,
                   axis_config={"include_ticks": True, "font_size": 22},
                   y_axis_config={"numbers_to_include": [8.6, 8.7, 8.8], "decimal_number_config": {"num_decimal_places": 1}},
                   x_axis_config={"include_ticks": False}).move_to([-3.3, -0.9, 0])
        byl = MathTex(r"B/A\ (\text{MeV})", font_size=28).next_to(axb.y_axis, UP, buff=0.12)
        names48 = [r"{}^{48}\text{Ca}", r"{}^{48}\text{Sc}", r"{}^{48}\text{Ti}", r"{}^{48}\text{V}"]
        bars, blabs, nlabs = VGroup(), VGroup(), VGroup()
        for z, v, nm in zip(zs, vals, names48):
            colr = YELLOW if z == 22 else (GREEN_C if z % 2 == 0 else PURPLE_B)
            r = Rectangle(width=0.8, height=axb.c2p(0, v)[1] - axb.c2p(0, 8.6)[1], stroke_width=2, color=colr,
                          fill_opacity=0.5)
            r.move_to(axb.c2p(z, 8.6), aligned_edge=DOWN)
            bars.add(r)
            blabs.add(DecimalNumber(v, num_decimal_places=2, font_size=26, color=colr).next_to(r, UP, buff=0.08))
            nlabs.add(VGroup(MathTex(nm, font_size=28), MathTex("gg" if z % 2 == 0 else "uu", font_size=22, color=GREY_B)
                             ).arrange(DOWN, buff=0.08).next_to(axb.c2p(z, 8.6), DOWN, buff=0.15))
        head = Tex(r"$A=48$ from the mass formula", font_size=34).to_edge(UP, buff=0.4).shift(LEFT * 3.3)
        ca = VGroup(MathTex(r"\text{formula: }M({}^{48}\text{Ca})-M({}^{48}\text{Sc})=3.1\ \text{MeV}", font_size=30),
                    MathTex(r"\text{measured: }0.28\ \text{MeV, practically stable}", font_size=30),
                    MathTex(r"{}^{48}_{20}\text{Ca}_{28}:\ Z=20,\ N=28\ \text{doubly magic}", font_size=30, color=YELLOW)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.4, 1.6, 0])
        light = VGroup(
            VGroup(Tex("", font_size=28), Tex("formula", font_size=28, color=GREY_B), Tex("measured", font_size=28, color=GREY_B)),
            VGroup(MathTex(r"{}^4\text{He}", font_size=32), MathTex(r"23.1\ \text{MeV}", font_size=32, color=RED_C),
                   MathTex(r"28.3\ \text{MeV}", font_size=32)),
            VGroup(MathTex(r"{}^2\text{H}", font_size=32), MathTex(r"-4.5\ \text{MeV}", font_size=32, color=RED_C),
                   MathTex(r"2.22\ \text{MeV}", font_size=32)))
        for i, row in enumerate(light):
            for j, m in enumerate(row):
                m.move_to([1.3 + 2.0 * j, -1.2 - 0.65 * i, 0])
        lh = Tex(r"light nuclei: $B$ from the formula fails", font_size=30, color=RED_C).move_to([3.4, -0.45, 0])
        with self.say("Example: B over A for A equals forty-eight, with Z from twenty to twenty-three. "
                      "The formula gives eight point six eight, eight point seven three, eight point eight two and eight "
                      "point six nine MeV. Titanium forty-eight wins: it sits closest to the valley, and as an even-even "
                      "nucleus it gains pairing energy."):
            self.play(FadeIn(head), Create(axb), FadeIn(byl), run_time=1.5)
            self.play(LaggedStart(*[AnimationGroup(GrowFromEdge(b, DOWN), FadeIn(n)) for b, n in zip(bars, nlabs)],
                                  lag_ratio=0.5), run_time=3)
            self.play(LaggedStart(*[FadeIn(l, shift=UP * 0.1) for l in blabs], lag_ratio=0.5), run_time=self.t_left(0.6))
            self.play(Indicate(bars[2], color=YELLOW), run_time=self.t_left())
        with self.say("But the formula also lets calcium forty-eight decay to scandium, with three MeV to spare. In "
                      "reality calcium forty-eight is practically stable: it is doubly magic, twenty protons and "
                      "twenty-eight neutrons, and that extra shell binding is not in the drop."):
            self.play(FadeIn(ca[0]), run_time=1.2)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(ca[1]), Indicate(bars[0], color=WHITE), run_time=1.5)
            self.play(FadeIn(ca[2], shift=UP * 0.15), run_time=self.t_left())
        with self.say("The formula is a fit to medium and heavy nuclei. For helium four it gives twenty-three MeV "
                      "instead of twenty-eight, and for the deuteron even a negative binding energy."):
            self.play(FadeIn(lh), FadeIn(light[0]), run_time=1)
            self.play(FadeIn(light[1]), run_time=self.t_left(0.5))
            self.play(FadeIn(light[2]), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$B=[Z\,M(^1\text{H})+N\,M_n-M(A,Z)]\,c^2$, atomic masses",
             "Binding energy is the mass deficit, computed with atomic masses."),
            (r"volume, surface, Coulomb, asymmetry, pairing: sign and $A$, $Z$ dependence",
             "Know the five terms: volume, surface, Coulomb, asymmetry, pairing, each with sign and origin."),
            (r"$B/A\approx8$ MeV, maximum $8.8$ MeV near Fe, Ni", "B over A is about eight MeV and peaks near iron: "
             "fusion below, fission above."),
            (r"magic nuclei and the lightest nuclei break the formula",
             "Magic nuclei and the lightest nuclei break the formula."),
        ])


# =========================================================================== c03
class E5Ch03Stability(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c03"
    TITLE = "Stability of nuclei"

    def construct(self):
        self.intro(r"Stabilit\"at der Kerne",
                   "Most combinations of protons and neutrons are unstable. Which nuclei decay, by which route, and "
                   "how fast?")

        # ---- mass parabolas and beta decay
        cond = VGroup(MathTex(r"\beta^-:\ M(A,Z)>M(A,Z+1)", font_size=32, color=BLUE_C),
                      MathTex(r"\text{EC}:\ M(A,Z)>M(A,Z-1)", font_size=32, color=RED_C),
                      MathTex(r"\beta^+:\ M(A,Z)>M(A,Z-1)+2m_e", font_size=32, color=RED_C)
                      ).arrange(RIGHT, buff=0.6)
        cond.scale_to_fit_width(min(cond.width, 13.0)).to_edge(UP, buff=0.3)
        react = MathTex(r"n\to p\,e^-\bar\nu_e,\qquad p\to n\,e^+\nu_e,\qquad p\,e^-\to n\,\nu_e", font_size=32,
                        color=GREY_B).next_to(cond, DOWN, buff=0.25)

        def m_rel(A, Z):
            return -0.782 * Z - b_semf(A, Z)

        def panel(A, zs, center, title):
            ms = {z: m_rel(A, z) for z in zs}
            m0 = min(ms.values())
            ax = Axes(x_range=[zs[0] - 0.6, zs[-1] + 0.6, 1], y_range=[0, 11, 2], x_length=5.4, y_length=3.9,
                      axis_config={"include_ticks": False}).move_to(center)
            xt = VGroup(*[MathTex(str(z), font_size=24, color=GREY_B).next_to(ax.c2p(z, 0), DOWN, buff=0.12) for z in zs])
            xl = MathTex("Z", font_size=28).next_to(ax.x_axis, RIGHT, buff=0.1)
            yl = MathTex(r"M\ (\text{MeV})", font_size=26).next_to(ax.y_axis, UP, buff=0.08)
            tt = MathTex(title, font_size=34).next_to(ax, UP, buff=0.05).shift(RIGHT * 1.2)
            curves = VGroup()
            if A % 2:
                curves.add(ax.plot(lambda z: m_rel(A, z) - m0, x_range=[zs[0] - 0.3, zs[-1] + 0.3, 0.02],
                                   color=GREY_B, stroke_width=2))
            else:
                for s, c in ((-1, GREEN_C), (1, PURPLE_B)):
                    base = lambda z: -0.782 * z - b_semf(A, z, pairing=False) - m0
                    fz = lambda z, s=s: base(z) + s * DP / A ** 0.5
                    zz = [z for z in np.arange(zs[0] - 0.3, zs[-1] + 0.3, 0.02) if fz(z) <= 10.8]
                    curves.add(ax.plot(fz, x_range=[zz[0], zz[-1], 0.02], color=c, stroke_width=2))
            dots = VGroup(*[Dot(ax.c2p(z, ms[z] - m0), radius=0.09,
                                color=YELLOW if (ms[z] < ms.get(z - 1, 1e9) and ms[z] < ms.get(z + 1, 1e9)) else WHITE)
                            for z in zs])
            arrows = VGroup()
            for z in zs:
                for dz, col in ((1, BLUE_C), (-1, RED_C)):
                    if z + dz in ms and ms[z + dz] < ms[z]:
                        arrows.add(Arrow(ax.c2p(z, ms[z] - m0), ax.c2p(z + dz, ms[z + dz] - m0), buff=0.12,
                                         color=col, stroke_width=3, max_tip_length_to_length_ratio=0.25))
            return VGroup(ax, xt, xl, yl, tt), curves, dots, arrows

        pa = panel(101, list(range(41, 47)), [-3.4, -1.5, 0], r"A=101\ \text{(odd)}")
        pb = panel(104, list(range(42, 48)), [3.4, -1.5, 0], r"A=104\ \text{(even)}")
        with self.say("At fixed A the mass formula is a parabola in Z. Neutron-rich isobars slide down by beta minus "
                      "decay, proton-rich ones by beta plus decay or electron capture. With atomic masses: beta minus "
                      "needs M of Z above M of Z plus one, electron capture M of Z above M of Z minus one, and beta plus "
                      "two electron masses more."):
            self.play(FadeIn(pa[0]), Create(pa[1]), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(d, scale=1.5) for d in pa[2]], lag_ratio=0.15), run_time=1.5)
            self.play(LaggedStart(*[GrowArrow(a) for a in pa[3]], lag_ratio=0.2), FadeIn(react), run_time=2.5)
            self.wait(self.t_left(0.3))
            self.play(LaggedStart(*[FadeIn(c) for c in cond], lag_ratio=0.5), run_time=self.t_left())
        with self.say("For odd A there is exactly one stable isobar. For even A, pairing splits the parabola in two, "
                      "and odd-odd nuclei almost never survive."):
            self.play(FadeIn(pb[0]), Create(pb[1]), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(d, scale=1.5) for d in pb[2]], lag_ratio=0.15), run_time=1.2)
            self.play(LaggedStart(*[GrowArrow(a) for a in pb[3]], lag_ratio=0.2), run_time=self.t_left())
        self.clear_all()

        # ---- decay law and radiocarbon dating
        ax = Axes(x_range=[0, 4, 1], y_range=[0, 1.05, 0.25], x_length=5.6, y_length=4.0,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [1, 2, 3, 4]},
                  y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([-3.7, -1.0, 0])
        xl = MathTex(r"t/t_{1/2}", font_size=30).next_to(ax.x_axis, DOWN, buff=0.45).align_to(ax.x_axis, RIGHT)
        yl = MathTex(r"N/N_0", font_size=30).next_to(ax.y_axis, UP, buff=0.12)
        curve = ax.plot(lambda t: 0.5 ** t, x_range=[0, 4, 0.01], color=YELLOW, stroke_width=4)
        halves = VGroup()
        for k in (1, 2):
            y = 0.5 ** k
            halves.add(VGroup(DashedLine(ax.c2p(0, y), ax.c2p(k, y), color=GREY_B, stroke_width=1.5),
                              DashedLine(ax.c2p(k, 0), ax.c2p(k, y), color=GREY_B, stroke_width=1.5)))
        law = MathTex(r"N=N_0e^{-\lambda t},\quad t_{1/2}=\frac{\ln2}{\lambda},\quad \tau=\frac1\lambda,\quad \mathcal A=\lambda N",
                      font_size=40).to_edge(UP, buff=0.35)
        steps = col_list([r"3.0\ \text{g C}:\ N_{12}=\tfrac{3.0}{12}N_A=1.51\cdot10^{23}",
                          r"N_0=1.2\cdot10^{-12}N_{12}=1.81\cdot10^{11}",
                          r"N=\frac{\mathcal A}{\lambda}=\frac{1200\ \text{h}^{-1}}{1.38\cdot10^{-8}\ \text{h}^{-1}}=8.70\cdot10^{10}",
                          r"t=\tau\ln\frac{N_0}{N}=8267\ \text{a}\cdot0.731=6.0\cdot10^3\ \text{a}"], fs=30, buff=0.35)
        steps[3].set_color(YELLOW)
        steps.move_to([3.4, -0.6, 0])
        if steps.width > 7.0:
            steps.scale_to_fit_width(7.0).move_to([3.4, -0.6, 0])
        T = ValueTracker(0.0)
        tdot = always_redraw(lambda: Dot(ax.c2p(T.get_value(), 0.5 ** T.get_value()), color=TEAL_C, radius=0.09))
        tend = 6045 / 5730
        with self.say("Every nucleus decays with the same probability per unit time, lambda. So N of t is N zero e to "
                      "the minus lambda t, the half-life is l n two over lambda, and the activity (Aktivität) is lambda N."):
            self.play(Write(law), Create(ax), FadeIn(xl), FadeIn(yl), run_time=2.5)
            self.play(Create(curve), run_time=1.5)
            self.play(FadeIn(halves), run_time=self.t_left())
        with self.say("Radiocarbon dating: charcoal with three grams of carbon gives twelve hundred decays per hour. At "
                      "death it held one point two times ten to the minus twelve carbon fourteen per carbon twelve, one "
                      "point eight times ten to the eleven nuclei. Today N is the activity over lambda, eight point seven "
                      "times ten to the ten. The age is tau, eight thousand two hundred sixty-seven years, times the log "
                      "of their ratio: six thousand years."):
            self.play(FadeIn(steps[0]), run_time=1.2)
            self.wait(self.t_left(0.12))
            self.play(FadeIn(steps[1]), run_time=1.2)
            self.wait(self.t_left(0.2))
            self.play(FadeIn(steps[2]), run_time=1.2)
            self.add(tdot)
            self.play(T.animate.set_value(tend), FadeIn(steps[3]), run_time=self.t_left(0.6))
            mark = VGroup(DashedLine(ax.c2p(tend, 0), ax.c2p(tend, 0.5 ** tend), color=TEAL_C, stroke_width=2),
                          MathTex(r"6000\ \text{a}", font_size=26, color=TEAL_C).next_to(ax.c2p(tend, 0.5 ** tend), UR, buff=0.1))
            self.play(Create(mark), run_time=self.t_left())
        self.clear_all()

        # ---- two-step chain
        boxes = VGroup(*[VGroup(RoundedRectangle(width=1.1, height=0.8, corner_radius=0.12, color=c, fill_opacity=0.25),
                                MathTex(s, font_size=36)) for s, c in zip("123", [BLUE_C, YELLOW, GREEN_C])])
        boxes.arrange(RIGHT, buff=1.6).to_edge(UP, buff=0.35).shift(LEFT * 2.8)
        arrs = VGroup(*[Arrow(boxes[i].get_right(), boxes[i + 1].get_left(), buff=0.1, color=GREY_A) for i in (0, 1)])
        arl = VGroup(MathTex(r"\lambda_1", font_size=32).next_to(arrs[0], UP, buff=0.05),
                     MathTex(r"\lambda_2", font_size=32).next_to(arrs[1], UP, buff=0.05))
        rate = MathTex(r"\dot N_2=\lambda_1N_1-\lambda_2N_2", font_size=38).next_to(boxes, RIGHT, buff=0.8)
        sol = MathTex(r"N_2(t)=N_{1,0}\,\frac{\lambda_1}{\lambda_2-\lambda_1}\big(e^{-\lambda_1t}-e^{-\lambda_2t}\big)",
                      font_size=40, color=YELLOW).next_to(VGroup(boxes, rate), DOWN, buff=0.4)
        l1, l2 = 0.3, 1.2
        n1 = lambda t: np.exp(-l1 * t)
        n2 = lambda t: l1 / (l2 - l1) * (np.exp(-l1 * t) - np.exp(-l2 * t))
        n3 = lambda t: 1 - n1(t) - n2(t)
        ax2 = Axes(x_range=[0, 12, 2], y_range=[0, 1.05, 0.5], x_length=9.5, y_length=3.6,
                   axis_config={"include_ticks": False}).move_to([-0.8, -1.75, 0])
        tx = MathTex("t", font_size=30).next_to(ax2.x_axis, RIGHT, buff=0.1)
        cs = [ax2.plot(fn, x_range=[0, 12, 0.02], color=c, stroke_width=4) for fn, c in zip((n1, n2, n3), (BLUE_C, YELLOW, GREEN_C))]
        T2 = ValueTracker(0.0)
        sweep = always_redraw(lambda: DashedLine(ax2.c2p(T2.get_value(), 0), ax2.c2p(T2.get_value(), 1.05),
                                                 color=GREY_B, stroke_width=1.5))
        dots = always_redraw(lambda: VGroup(*[Dot(ax2.c2p(T2.get_value(), fn(T2.get_value())), color=c, radius=0.08)
                                              for fn, c in zip((n1, n2, n3), (BLUE_C, YELLOW, GREEN_C))]))
        labs = VGroup(MathTex("N_1", font_size=32, color=BLUE_C).next_to(ax2.c2p(10.5, n1(10.5)), UP, buff=0.15),
                      MathTex("N_2", font_size=32, color=YELLOW).next_to(ax2.c2p(3.2, n2(1.6)), UP, buff=0.12),
                      MathTex("N_3", font_size=32, color=GREEN_C).next_to(ax2.c2p(10.5, n3(10.5)), DOWN, buff=0.15))
        with self.say("In a chain, the daughter is fed at lambda one N one and decays at lambda two N two. It grows, "
                      "peaks and dies away, like the radon daughters on the charged balloon of sheet three."):
            self.play(FadeIn(boxes), GrowArrow(arrs[0]), GrowArrow(arrs[1]), FadeIn(arl), Write(rate), run_time=2)
            self.play(Write(sol), Create(ax2), FadeIn(tx), run_time=2)
            self.add(sweep, dots)
            self.play(Create(cs[0]), Create(cs[1]), Create(cs[2]), T2.animate.set_value(12),
                      run_time=self.t_left(0.9), rate_func=linear)
            self.play(FadeIn(labs), run_time=self.t_left())
        self.clear_all()

        # ---- alpha decay: tunnelling
        k = 2 * 90 * ALPHA * HC
        Rn, V0 = 7.5, -30.0
        ax3 = Axes(x_range=[0, 80, 20], y_range=[-32, 40, 10], x_length=8.2, y_length=5.2,
                   axis_config={"include_ticks": False}).move_to([-2.4, -0.7, 0])
        rx = MathTex(r"r", font_size=32).next_to(ax3.c2p(80, 0), DOWN, buff=0.15)
        vy = MathTex(r"V(r)", font_size=32).next_to(ax3.y_axis, UP, buff=0.1)
        rs = np.linspace(Rn, 80, 300)
        pot = VMobject(color=WHITE, stroke_width=4).set_points_as_corners(
            [ax3.c2p(0, V0), ax3.c2p(Rn, V0), ax3.c2p(Rn, k / Rn)] + [ax3.c2p(r, k / r) for r in rs])
        vc = MathTex(r"V_C=\frac{2(Z-2)\,\alpha\hbar c}{r}", font_size=34).move_to(ax3.c2p(57, 26))
        E = ValueTracker(4.27)
        decay_len = 12.0

        def psi():
            e = E.get_value()
            r1 = k / e
            amp = 4.0
            pts = []
            for r in np.linspace(0.2, 80, 320):
                if r < Rn:
                    y = amp * np.sin(2.3 * r)
                elif r < r1:
                    y = amp * np.sin(2.3 * Rn) * np.exp(-(r - Rn) / decay_len)
                else:
                    ao = amp * abs(np.sin(2.3 * Rn)) * np.exp(-(r1 - Rn) / decay_len)
                    y = ao * np.sin(1.2 * (r - r1)) * np.sign(np.sin(2.3 * Rn))
                pts.append(ax3.c2p(r, e + y))
            return VMobject(color=TEAL_C, stroke_width=2.5).set_points_smoothly(pts)

        def barrier():
            e = E.get_value()
            r1 = k / e
            rr = np.linspace(Rn, r1, 60)
            poly = [ax3.c2p(Rn, e)] + [ax3.c2p(r, min(k / r, 40)) for r in rr] + [ax3.c2p(r1, e)]
            return Polygon(*poly, stroke_width=0, fill_color=ORANGE, fill_opacity=0.3)

        eline = always_redraw(lambda: DashedLine(ax3.c2p(0, E.get_value()), ax3.c2p(80, E.get_value()),
                                                 color=YELLOW, stroke_width=2))
        elab = always_redraw(lambda: MathTex(r"E_\alpha", font_size=30, color=YELLOW).next_to(
            ax3.c2p(80, E.get_value()), UP, buff=0.08).shift(LEFT * 0.3))
        wav = always_redraw(psi)
        bar = always_redraw(barrier)
        gam = VGroup(MathTex(r"\lambda\propto e^{-2G}", font_size=38),
                     MathTex(r"G=\frac1\hbar\int_R^{r_1}\!\sqrt{2m\,[V(r)-E_\alpha]}\,\mathrm dr", font_size=34),
                     Tex(r"$G$ grows roughly like $Z/\sqrt{E_\alpha}$", font_size=30, color=GREY_A)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([4.5, 2.2, 0])
        gn = VGroup(Tex(r"$^{238}$U: $E_\alpha=4.2$ MeV,\\ $t_{1/2}=4.5\cdot10^9$ a", font_size=30, color=GREY_A),
                    Tex(r"$^{212}$Po: $E_\alpha=8.8$ MeV,\\ $t_{1/2}=0.3\ \mu$s", font_size=30, color=GREY_A)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([4.6, -1.3, 0])
        gnl = Tex(r"Geiger--Nuttall: $\times2$ in $E_\alpha$, $10^{24}$ in $t_{1/2}$", font_size=30,
                  color=YELLOW).to_edge(DOWN, buff=0.25)
        schem = Tex("(schematic)", font_size=24, color=GREY_C).next_to(ax3.c2p(80, -32), UL, buff=0.1)
        with self.say("Heavy nuclei emit alpha particles of four to nine MeV, far below the Coulomb barrier of some "
                      "twenty-five to thirty MeV. The alpha escapes by tunnelling, with probability e to the minus two "
                      "G, and the Gamow factor G grows roughly like Z over the square root of E."):
            self.play(Create(ax3), FadeIn(rx), FadeIn(vy), Create(pot), FadeIn(vc), run_time=2)
            self.add(bar, eline, elab)
            self.play(FadeIn(bar), Create(wav), FadeIn(schem), run_time=1.5)
            self.play(Write(gam), run_time=self.t_left())
        with self.say("G sits in an exponent. Uranium two thirty-eight emits at four point two MeV and lives four and a "
                      "half billion years; polonium two twelve emits at eight point eight MeV and lives a third of a "
                      "microsecond. Twice the energy, almost twenty-four orders of magnitude."):
            self.play(FadeIn(gn[0]), run_time=1)
            self.wait(self.t_left(0.2))
            self.play(E.animate.set_value(8.78), run_time=self.t_left(0.45))
            self.play(FadeIn(gn[1]), run_time=1)
            self.play(FadeIn(gnl), run_time=self.t_left())
        self.clear_all()

        # ---- fission: deformed liquid drop
        eps = ValueTracker(0.0)
        R0 = 1.6
        cen = np.array([-3.8, -0.7, 0])
        drop = always_redraw(lambda: Ellipse(width=2 * R0 * (1 + eps.get_value()), height=2 * R0 * (1 - eps.get_value() / 2),
                                             color=PROT, fill_opacity=0.35, stroke_width=3).move_to(cen))
        epl = always_redraw(lambda: MathTex(r"\varepsilon=%.2f" % eps.get_value(), font_size=30).next_to(
            cen + DOWN * (R0 + 0.3), DOWN, buff=0.1))
        Es0 = AS * 238 ** (2 / 3)
        Ec0 = AC * 92 ** 2 / 238 ** (1 / 3)
        sc = 0.025
        bx = 1.3
        by = -0.2

        def bars_():
            e2 = eps.get_value() ** 2
            ds, dc = 0.4 * e2 * Es0, -0.2 * e2 * Ec0
            g = VGroup()
            for i, (v, c) in enumerate(((ds, BLUE_C), (dc, RED_C), (ds + dc, YELLOW))):
                h = max(abs(v) * sc, 0.001)
                r = Rectangle(width=0.8, height=h, stroke_width=0, fill_color=c, fill_opacity=0.8)
                r.move_to([bx + 1.4 * i, by, 0], aligned_edge=DOWN if v >= 0 else UP)
                g.add(r)
            return g

        bars3 = always_redraw(bars_)
        zero = Line([bx - 0.6, by, 0], [bx + 3.4, by, 0], color=GREY_B)
        blab = VGroup(*[MathTex(s, font_size=28, color=c).move_to([bx + 1.4 * i, by - 2.4, 0])
                        for i, (s, c) in enumerate(((r"\Delta E_s", BLUE_C), (r"\Delta E_c", RED_C), (r"\Delta E", YELLOW)))])
        de = MathTex(r"\Delta E=\frac{\varepsilon^2}{5}\big(2a_sA^{2/3}-a_cZ^2A^{-1/3}\big)", font_size=38).to_edge(UP, buff=0.4)
        crit = VGroup(MathTex(r"\Delta E<0\ \text{ for }\ \frac{Z^2}{A}\ge\frac{2a_s}{a_c}\approx48", font_size=34, color=YELLOW),
                      MathTex(r"{}^{238}\text{U}:\ \frac{Z^2}{A}=35.6", font_size=34)).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        crit.move_to([4.6, 1.7, 0])
        crit.shift(LEFT * max(0, crit.get_right()[0] - 6.6))
        ul = Tex(r"$^{238}$U", font_size=30, color=GREY_B).next_to(cen + UP * R0, UP, buff=0.2)
        with self.say("Very heavy nuclei can also split. Stretch the drop at constant volume: its surface energy rises, "
                      "its Coulomb energy falls. The sphere becomes unstable when Z squared over A exceeds two a s over "
                      "a c, about forty-eight. Uranium has thirty-six, so a barrier remains: spontaneous fission must "
                      "tunnel, or a captured neutron supplies the energy."):
            self.play(Write(de), FadeIn(ul), run_time=2)
            self.add(drop, epl, bars3)
            self.play(Create(zero), FadeIn(blab), run_time=1)
            self.play(eps.animate.set_value(0.6), run_time=self.t_left(0.3))
            self.play(FadeIn(crit[0]), eps.animate.set_value(0.3), run_time=self.t_left(0.4))
            self.play(FadeIn(crit[1]), eps.animate.set_value(0.6), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"mass parabola: $\beta^-$, $\beta^+$, EC; one stable isobar for odd $A$",
             "On the mass parabola, beta and electron capture lead to the valley; odd A has one stable isobar."),
            (r"$N=N_0e^{-\lambda t}$,\ \ $t_{1/2}=\ln2/\lambda$,\ \ $\mathcal A=\lambda N$",
             "The decay law, half-life and activity, the basis of every dating problem."),
            (r"$\alpha$ decay: tunnelling, $\lambda\propto e^{-2G}$", "Alpha decay is tunnelling, and the exponent makes "
             "lifetimes span enormous ranges."),
            (r"fission barrier vanishes for $Z^2/A\gtrsim48$", "Fission: the barrier vanishes near Z squared over A of "
             "forty-eight."),
        ])


# =========================================================================== c04
class E5Ch04Scattering(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c04"
    TITLE = "Scattering"

    def construct(self):
        self.intro("Streuung",
                   "Almost everything we know about nuclei and particles comes from scattering. This chapter gives the "
                   "language: wavelength, cross section, luminosity, and the golden rule that links them to the "
                   "interaction.")

        # ---- resolution: wavelength against the size of the object
        f1 = MathTex(r"\bar\lambda=\frac{\hbar}{p}=\frac{\hbar c}{\sqrt{2mc^2E_\text{kin}+E_\text{kin}^2}}", font_size=40)
        f2 = MathTex(r"pc\gtrsim\frac{\hbar c}{\Delta x}\approx\frac{200\ \text{MeV\,fm}}{\Delta x}", font_size=40, color=YELLOW)
        VGroup(f1, f2).arrange(RIGHT, buff=1.0).to_edge(UP, buff=0.35)
        sc = 0.55          # units per fm
        cen = np.array([3.2, -0.6, 0])
        rng = np.random.default_rng(5)
        nuc = VGroup()
        for i in range(-3, 4):
            for j in range(-3, 4):
                p = np.array([(i + j / 2) * 0.5, j * 0.433, 0])
                if np.linalg.norm(p) < 1.15:
                    nuc.add(Circle(radius=0.23, stroke_color=BLACK, stroke_width=1,
                                   fill_color=PROT if rng.random() < 0.5 else NEUT, fill_opacity=1).move_to(cen + p))
        Ek = ValueTracker(0.5)
        ph = ValueTracker(0.0)
        mp = 938.272

        def lbar():
            e = Ek.get_value()
            return HC / np.sqrt(2 * mp * e + e * e)

        def fronts():
            sp = lbar() * sc
            g = VGroup()
            x0 = -6.6
            xm = cen[0] - 1.4
            fr_ = ph.get_value() % 1.0
            for m in range(400):
                x = x0 + (m + fr_) * sp
                if x > xm:
                    break
                g.add(Line([x, cen[1] - 1.6, 0], [x, cen[1] + 1.6, 0], color=TEAL_C, stroke_width=2,
                           stroke_opacity=0.35 + 0.65 * (x - x0) / (xm - x0)))
            return g

        fr = always_redraw(fronts)
        enum = DecimalNumber(0.5, num_decimal_places=1, font_size=32)
        enum.add_updater(lambda d: d.set_value(Ek.get_value()))
        lnum = DecimalNumber(lbar(), num_decimal_places=2, font_size=32, color=TEAL_C)
        lnum.add_updater(lambda d: d.set_value(lbar()))
        r1 = VGroup(Tex(r"proton, $E_\text{kin}=$", font_size=32), enum, Tex("MeV", font_size=32)).arrange(RIGHT, buff=0.12)
        r2 = VGroup(MathTex(r"\bar\lambda=", font_size=34, color=TEAL_C), lnum, Tex("fm", font_size=32, color=TEAL_C)).arrange(RIGHT, buff=0.12)
        ro = VGroup(r1, r2).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([-3.6, -3.05, 0])
        for rr_ in (r1, r2):
            rr_[1].add_updater(lambda d, rr_=rr_: d.next_to(rr_[0], RIGHT, buff=0.12))
            rr_[2].add_updater(lambda m, rr_=rr_: m.next_to(rr_[1], RIGHT, buff=0.12))
        size = VGroup(DoubleArrow(cen + np.array([-1.25, -1.6, 0]), cen + np.array([1.25, -1.6, 0]), buff=0, tip_length=0.15,
                                  stroke_width=2.5, color=GREY_B),
                      Tex(r"$\approx4.5$ fm", font_size=28, color=GREY_B).next_to(cen + DOWN * 1.6, DOWN, buff=0.1))
        exs = VGroup(MathTex(r"10\ \text{MeV}\ p:\ \bar\lambda=1.44\ \text{fm}", font_size=30, color=GREY_A),
                     MathTex(r"420\ \text{MeV}\ e:\ \bar\lambda=0.47\ \text{fm}", font_size=30, color=GREY_A)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.2, -3.1, 0])
        with self.say("To resolve a structure of size delta x, the probe's reduced wavelength, h bar over p, must be "
                      "smaller: p c of at least two hundred MeV femtometres over delta x. A ten MeV proton has lambda bar "
                      "one point four four femtometres, a four hundred twenty MeV electron zero point four seven. Compare "
                      "the kinetic energy with the rest energy before you pick a formula, or use the exact one."):
            self.play(Write(f1), run_time=2)
            self.play(LaggedStart(*[GrowFromCenter(b) for b in nuc], lag_ratio=0.04), FadeIn(size), run_time=1.5)
            self.add(fr, ro)
            self.play(Write(f2), ph.animate.set_value(3), run_time=2.5, rate_func=linear)
            self.play(Ek.animate.set_value(10.0), ph.animate.set_value(10), run_time=self.t_left(0.45), rate_func=linear)
            self.play(FadeIn(exs), Ek.animate.set_value(80.0), ph.animate.set_value(30), run_time=self.t_left(),
                      rate_func=linear)
        self.clear_all()

        # ---- cross section as an area
        C = np.array([-3.6, -0.4, 0])
        side = 4.6
        sq = Square(side, color=GREY_B, stroke_width=2, fill_color=GREY_E, fill_opacity=0.4).move_to(C)
        rng = np.random.default_rng(7)
        rd = 0.36
        cent = []
        while len(cent) < 14:
            p = C + np.array([*(rng.uniform(-side / 2 + rd, side / 2 - rd, 2)), 0])
            if all(np.linalg.norm(p - q) > 2.3 * rd for q in cent):
                cent.append(p)
        discs = VGroup(*[Circle(radius=rd, stroke_color=BLUE_C, stroke_width=2, fill_color=BLUE_E, fill_opacity=0.6).move_to(p)
                         for p in cent])
        hits = [C + np.array([*(rng.uniform(-side / 2, side / 2, 2)), 0]) for _ in range(150)]
        hd = VGroup(*[Dot(p, radius=0.045, color=RED_C if any(np.linalg.norm(p - q) < rd for q in cent) else WHITE)
                      for p in hits])
        sl = MathTex(r"\sigma", font_size=34, color=BLUE_C).next_to(discs[0], UP, buff=0.05)
        tl = Tex(r"thin target: $N_b$ particles,\\ seen along the beam", font_size=28, color=GREY_B).next_to(sq, DOWN, buff=0.2)
        eqs = VGroup(MathTex(r"\dot N=\Phi_a\,N_b\,\sigma", font_size=46),
                     MathTex(r"\mathcal L=\Phi_aN_b,\qquad \dot N=\mathcal L\,\sigma", font_size=42),
                     MathTex(r"1\ \text{b}=10^{-24}\ \text{cm}^2=100\ \text{fm}^2", font_size=36, color=GREY_A),
                     MathTex(r"\sigma_{pp}\approx40\ \text{mb},\qquad \sigma_{\nu p}\approx7\cdot10^{-14}\ \text{b}", font_size=36,
                             color=GREY_A),
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([3.4, 0.9, 0])
        coll = MathTex(r"\text{collider: }\mathcal L=\frac{N_aN_b\,j\,v/U}{4\pi\sigma_x\sigma_y}", font_size=40, color=YELLOW)
        coll.next_to(eqs, DOWN, buff=0.55).align_to(eqs, LEFT)
        with self.say("The cross section (Wirkungsquerschnitt) is the effective area that one target particle presents "
                      "to the beam. A thin target of N b particles under a flux Phi a reacts at the rate Phi a times N b "
                      "times sigma. Phi a N b is the luminosity: the rate is luminosity times cross section."):
            self.play(FadeIn(sq), FadeIn(tl), run_time=1)
            self.play(LaggedStart(*[GrowFromCenter(d) for d in discs], lag_ratio=0.08), FadeIn(sl), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(d, scale=3) for d in hd], lag_ratio=0.04), run_time=self.t_left(0.55))
            self.play(Write(eqs[0]), run_time=1.5)
            self.play(Write(eqs[1]), run_time=self.t_left())
        with self.say("The unit is the barn, ten to the minus twenty-four square centimetres. Two protons: forty "
                      "millibarn. A neutrino of ten GeV on a proton: less than ten to the minus thirteen barn. In a collider the target is the other "
                      "bunch."):
            self.play(FadeIn(eqs[2]), run_time=1)
            self.play(FadeIn(eqs[3]), run_time=self.t_left(0.6))
            self.play(Write(coll), run_time=self.t_left())
        self.clear_all()

        # ---- worked example: fixed-target luminosity, detector rate
        T = np.array([-4.0, -0.9, 0])
        beam = Arrow([-6.9, -0.9, 0], T + LEFT * 0.25, buff=0, color=YELLOW, stroke_width=5)
        bl = Tex(r"$10\ \mu$A $e^-$", font_size=28, color=YELLOW).next_to(beam, UP, buff=0.1)
        slab = Rectangle(width=0.22, height=1.4, color=BLUE_C, fill_opacity=0.6).move_to(T)
        sll = Tex(r"$^{12}$C, 50 mg/cm$^2$", font_size=26, color=BLUE_C).next_to(slab, DOWN, buff=0.15)
        th = 40 * DEGREES
        rD = 3.0
        u = np.array([np.cos(th), np.sin(th), 0])
        n = np.array([-np.sin(th), np.cos(th), 0])
        det = Line(T + rD * u - 0.4 * n, T + rD * u + 0.4 * n, color=GREEN_C, stroke_width=10)
        cone = VGroup(DashedLine(T, T + rD * u - 0.4 * n), DashedLine(T, T + rD * u + 0.4 * n)).set_stroke(GREEN_C, 1.5)
        axl = DashedLine(T, T + RIGHT * 3.3, color=GREY_C)
        arc = Arc(radius=0.9, start_angle=0, angle=th, arc_center=T, color=WHITE)
        thl = MathTex(r"\theta", font_size=30).move_to(T + 1.2 * np.array([np.cos(th / 2), np.sin(th / 2), 0]))
        dl = MathTex(r"\Delta\Omega=\frac{A_D}{r^2}", font_size=28, color=GREEN_C).next_to(det.get_end(), UP, buff=0.1)
        rng = np.random.default_rng(2)
        angs = []
        while len(angs) < 60:
            a = rng.uniform(0.15, PI)
            if rng.random() < (0.12 / np.sin(a / 2)) ** 2:
                angs.append(a * rng.choice([-1, 1]))
        rays = VGroup(*[Line(T, T + 2.3 * np.array([np.cos(a), np.sin(a), 0]), stroke_width=1.5, color=GREY_B,
                             stroke_opacity=0.7) for a in angs])
        ch = col_list([r"\dot N_a=\frac{10^{-5}\ \text{A}}{1.602\cdot10^{-19}\ \text{C}}=6.2\cdot10^{13}\ \text{s}^{-1}",
                       r"n_bd=\frac{0.050\ \text{g/cm}^2}{12\ \text{g/mol}}\,N_A=2.5\cdot10^{21}\ \text{cm}^{-2}",
                       r"\mathcal L=\dot N_a\,n_bd=1.6\cdot10^{35}\ \text{cm}^{-2}\text{s}^{-1}",
                       r"\sigma=1\ \mu\text{b}:\ \dot N=\mathcal L\sigma=1.6\cdot10^5\ \text{s}^{-1}",
                       r"\dot N=\mathcal L\,\frac{\mathrm d\sigma}{\mathrm d\Omega}\,\Delta\Omega"], fs=32, buff=0.38)
        ch[2].set_color(YELLOW)
        ch[4].set_color(GREEN_C)
        ch.scale_to_fit_width(min(ch.width, 7.0)).move_to([3.3, 0, 0])
        with self.say("A worked example, fixed target. A ten microampere electron beam carries six point two times ten "
                      "to the thirteen electrons per second. A carbon target of fifty milligrams per square centimetre "
                      "holds two point five times ten to the twenty-one nuclei per square centimetre. The luminosity is "
                      "their product, one point six times ten to the thirty-five per square centimetre and second, so a "
                      "process of one microbarn happens a hundred sixty thousand times a second."):
            self.play(GrowArrow(beam), FadeIn(bl), FadeIn(slab), FadeIn(sll), run_time=1.5)
            self.play(FadeIn(ch[0]), run_time=1.2)
            self.wait(self.t_left(0.2))
            self.play(FadeIn(ch[1]), run_time=1.2)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(ch[2]), run_time=1.2)
            self.play(FadeIn(ch[3]), LaggedStart(*[Create(r) for r in rays], lag_ratio=0.02), run_time=self.t_left())
        with self.say("A detector at the angle theta covers only the solid angle delta Omega, its area over r squared. "
                      "It counts luminosity times d sigma by d Omega times delta Omega."):
            self.play(Create(axl), Create(arc), FadeIn(thl), Create(det), Create(cone), FadeIn(dl), run_time=2)
            self.play(Write(ch[4]), run_time=self.t_left())
        self.clear_all()

        # ---- golden rule, width, propagator
        gr = MathTex(r"W=\frac{2\pi}{\hbar}\,|M_{fi}|^2\,\varrho(E')", r",\qquad \tau=\frac1W,\quad \Gamma=\frac\hbar\tau",
                     font_size=42).to_edge(UP, buff=0.35)
        V1 = np.array([-4.4, 1.0, 0])
        V2 = np.array([-4.4, -1.6, 0])
        e_in = fline([-6.6, 2.1, 0], V1, color=BLUE_C)
        e_out = fline(V1, [-2.2, 2.1, 0], color=BLUE_C)
        t_in = fline([-6.6, -2.7, 0], V2, color=PROT)
        t_out = fline(V2, [-2.2, -2.7, 0], color=PROT)
        ph_ = wavy(V1, V2, color=YELLOW)
        vlab = VGroup(MathTex(r"\sqrt\alpha", font_size=30, color=GREY_A).next_to(V1, LEFT, buff=0.25),
                      MathTex(r"\sqrt\alpha", font_size=30, color=GREY_A).next_to(V2, LEFT, buff=0.25))
        prl = MathTex(r"\frac{1}{Q^2+M^2c^2}", font_size=34, color=YELLOW).next_to(ph_, RIGHT, buff=0.3)
        axp = Axes(x_range=[0, 8, 2], y_range=[0, 10, 2], x_length=6.0, y_length=4.4,
                   axis_config={"include_ticks": True}).move_to([3.5, -1.0, 0])
        # plotted as u = log10 Q^2 + 2 and v = log10(propagator) + 8, labelled in the true values
        nums = VGroup(*[MathTex(str(u - 2), font_size=22).next_to(axp.c2p(u, 0), DOWN, buff=0.12) for u in (0, 2, 4, 6, 8)],
                      *[MathTex(str(v - 8), font_size=22).next_to(axp.c2p(0, v), LEFT, buff=0.12) for v in (0, 4, 8)])
        pxl = MathTex(r"\log_{10}Q^2\,[\text{GeV}^2]", font_size=24).next_to(axp.x_axis, DOWN, buff=0.45).align_to(axp.x_axis, RIGHT)
        pyl = MathTex(r"\log_{10}\text{propagator}", font_size=24).next_to(axp.y_axis, UP, buff=0.1)
        cg = axp.plot(lambda u: 10 - u, x_range=[0, 8, 0.02], color=YELLOW, stroke_width=4)
        cw = axp.plot(lambda u: 8 - np.log10(10 ** (u - 2) + 80.4 ** 2), x_range=[0, 8, 0.02], color=ORANGE, stroke_width=4)
        cgl = MathTex(r"\gamma:\ 1/Q^2", font_size=28, color=YELLOW).next_to(axp.c2p(1.6, 9.6), RIGHT, buff=0.1)
        cwl = MathTex(r"W:\ 1/(Q^2+M_W^2)", font_size=28, color=ORANGE).next_to(axp.c2p(0.3, 3.6), DOWN, buff=0.1).align_to(axp.c2p(0.3, 0), LEFT)
        with self.say("To compute a rate, use Fermi's golden rule: two pi over h bar, times the squared matrix element, "
                      "times the density of final states. Its inverse is the lifetime, and the width of the state is h "
                      "bar over tau."):
            self.play(Write(gr[0]), run_time=2.5)
            self.play(Write(gr[1]), run_time=self.t_left())
        with self.say("Feynman diagrams give the matrix element: a factor root alpha per vertex, and for the exchanged "
                      "boson a propagator, one over Q squared plus M squared c squared. The photon's falls like one over "
                      "Q squared. For the W and Z it stays near one over M squared until Q squared reaches M squared, "
                      "which is why the weak interaction is weak at low energies."):
            self.play(Create(e_in), Create(t_in), run_time=1)
            self.play(Create(ph_), Create(e_out), Create(t_out), FadeIn(vlab), run_time=1.5)
            self.play(FadeIn(prl), run_time=1)
            self.play(Create(axp), FadeIn(nums), FadeIn(pxl), FadeIn(pyl), run_time=1)
            self.play(Create(cg), FadeIn(cgl), run_time=self.t_left(0.45))
            self.play(Create(cw), FadeIn(cwl), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"resolution: $\bar\lambda=\hbar/p<\Delta x$", "Resolution needs a reduced wavelength below the size."),
            (r"$\dot N=\mathcal L\sigma$,\quad $\dot N=\mathcal L\,\frac{\mathrm d\sigma}{\mathrm d\Omega}\Delta\Omega$",
             "Rate equals luminosity times cross section; per detector, times d sigma by d Omega and the solid angle."),
            (r"$W=\frac{2\pi}{\hbar}|M_{fi}|^2\varrho(E')$,\quad $\Gamma=\hbar/\tau$",
             "The golden rule gives the rate, and the width is h bar over tau."),
            (r"propagator $1/(Q^2+M^2c^2)$: weak is weak at small $Q^2$",
             "The propagator makes heavy-boson exchange weak at small momentum transfer."),
        ])


# =========================================================================== c05
class E5Ch05Shape(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c05"
    TITLE = "Geometric shape of nuclei"

    def construct(self):
        self.intro("Geometrische Gestalt der Kerne",
                   "How big is a nucleus, and how is its charge spread out? We need relativistic kinematics, then "
                   "Rutherford scattering, then fast electrons whose form factor maps the charge.")

        # ---- kinematics: invariant, decay length, momentum transfer
        O = np.array([-2.2, -2.3, 0])
        P = 3.4
        th = ValueTracker(30 * DEGREES)
        pin = Arrow(O, O + P * RIGHT, buff=0, color=BLUE_C, stroke_width=5)
        pinl = MathTex(r"\mathbf p", font_size=34, color=BLUE_C).next_to(pin, DOWN, buff=0.12)

        def pout_tip():
            a = th.get_value()
            return O + P * np.array([np.cos(a), np.sin(a), 0])

        pout = always_redraw(lambda: Arrow(O, pout_tip(), buff=0, color=TEAL_C, stroke_width=5))
        poutl = always_redraw(lambda: MathTex(r"\mathbf p'", font_size=34, color=TEAL_C).move_to(
            O + (P + 0.35) * np.array([np.cos(th.get_value()), np.sin(th.get_value()), 0])))
        qv = always_redraw(lambda: Arrow(pout_tip(), O + P * RIGHT, buff=0, color=YELLOW, stroke_width=5,
                                         max_tip_length_to_length_ratio=0.2))
        qvl = always_redraw(lambda: MathTex(r"\mathbf q", font_size=34, color=YELLOW).move_to(
            (pout_tip() + O + P * RIGHT) / 2 + 0.35 * np.array([np.cos(th.get_value() / 2), np.sin(th.get_value() / 2), 0])))
        arc = always_redraw(lambda: Arc(radius=0.8, start_angle=0, angle=th.get_value(), arc_center=O, color=WHITE))
        thl = always_redraw(lambda: MathTex(r"\theta", font_size=30).move_to(
            O + 1.1 * np.array([np.cos(th.get_value() / 2), np.sin(th.get_value() / 2), 0])))
        qnum = DecimalNumber(2 * np.sin(15 * DEGREES), num_decimal_places=2, font_size=30, color=YELLOW)
        qnum.add_updater(lambda d: d.set_value(2 * np.sin(th.get_value() / 2)))
        qro = VGroup(MathTex(r"|\mathbf q|/|\mathbf p|=", font_size=30, color=YELLOW), qnum).arrange(RIGHT, buff=0.1)
        qro.move_to([4.2, -0.8, 0])
        kin = col_list([r"E^2-\mathbf p^2c^2=m^2c^4\quad\text{(same in every frame)}",
                        r"L=\beta\gamma\,c\tau",
                        r"\pi^+,\ 10\ \text{GeV}/c:\ \beta\gamma=71.6,\ L=559\ \text{m}",
                        r"|\mathbf q|=2|\mathbf p|\sin\frac\theta2,\quad Q^2=\frac{4EE'}{c^2}\sin^2\frac\theta2"], fs=34, buff=0.4)
        kin[2].set_color(GREY_A)
        kin[3].set_color(YELLOW)
        kin.to_edge(UP, buff=0.4)
        if kin.width > 12.5:
            kin.scale_to_fit_width(12.5)
        kin.to_edge(UP, buff=0.4)
        kin.shift(RIGHT * 0.0)
        with self.say("First, kinematics. Energy and momentum form a four-vector, and its square is the same in every "
                      "frame: E squared minus p squared c squared equals m squared c to the fourth. Time dilation "
                      "stretches lifetimes by gamma: a ten GeV pion, with c tau of seven point eight metres, flies five "
                      "hundred fifty-nine metres on average."):
            self.play(Write(kin[0]), run_time=2.5)
            self.wait(self.t_left(0.3))
            self.play(Write(kin[1]), run_time=1.2)
            self.play(FadeIn(kin[2]), run_time=self.t_left(0.6))
            self.play(Write(kin[3]), run_time=self.t_left())
        with self.say("When an electron of momentum p scatters by theta without recoil, the momentum transfer is two p "
                      "sine theta over two. Its wavelength sets the resolution."):
            self.play(FadeOut(kin[:3]), kin[3].animate.to_edge(UP, buff=0.5), run_time=1)
            self.play(GrowArrow(pin), FadeIn(pinl), run_time=1)
            self.add(pout, poutl, qv, qvl, arc, thl, qro)
            self.play(th.animate.set_value(120 * DEGREES), run_time=self.t_left(0.6))
            self.play(th.animate.set_value(60 * DEGREES), run_time=self.t_left())
        self.clear_all()

        # ---- Rutherford: orbits, impact parameter, integrated cross section
        N0 = np.array([-3.4, -0.3, 0])
        D = 0.55
        nuc = Dot(N0, radius=0.13, color=PROT)
        bs = [0.0, 0.12, 0.25, 0.42, 0.65, 1.0, 1.5, 2.2, -0.12, -0.25, -0.42, -0.65, -1.0, -1.5, -2.2]
        paths = VGroup()
        sel = None
        for b in bs:
            xs, ys = coulomb_orbit(b, D, start=3.3, rmax=3.3)
            pts = [N0 + np.array([x, y, 0]) for x, y in zip(xs[::3], ys[::3])]
            col = interpolate_color(YELLOW, TEAL_C, min(abs(b) / 2.2, 1))
            pth = VMobject(stroke_width=2.2, color=col).set_points_smoothly(pts)
            paths.add(pth)
            if b == 0.42:
                sel = pth
        dmin = DashedVMobject(Circle(radius=D, color=GREY_B, stroke_width=1.5).move_to(N0), num_dashes=24)
        axl = DashedLine(N0 + LEFT * 3.3, N0 + RIGHT * 3.3, color=GREY_D, stroke_width=1.5)
        bb = DoubleArrow(N0 + LEFT * 3.0, N0 + LEFT * 3.0 + UP * 0.42, buff=0, color=WHITE, tip_length=0.12, stroke_width=2.5)
        bl = MathTex("b", font_size=30).next_to(bb, LEFT, buff=0.1)
        alpha_dot = Dot(color=WHITE, radius=0.08)
        eqs = col_list([r"b=\frac D2\cot\frac\theta2,\qquad D=\frac{zZ\alpha\hbar c}{E_\text{kin}}",
                        r"\sigma(>\theta)=\pi\,b(\theta)^2",
                        r"\frac{\mathrm d\sigma}{\mathrm d\Omega}=\Big(\frac{zZ\alpha\hbar c}{4E_\text{kin}}\Big)^2\frac{1}{\sin^4\frac\theta2}"],
                       fs=36, buff=0.35)
        eqs[2].set_color(YELLOW)
        exl = col_list([r"7.7\ \text{MeV}\ \alpha\ \text{on Cu}:\ D=10.9\ \text{fm}",
                        r"b(30^\circ)=20.3\ \text{fm},\ \ \sigma=12.9\ \text{b}",
                        r"1\ \mu\text{m foil}:\ P=n\,d\,\sigma=1.1\cdot10^{-4}"], fs=32, buff=0.25, color=GREY_A)
        exl[2].set_color(TEAL_C)
        right = VGroup(eqs, exl).arrange(DOWN, aligned_edge=LEFT, buff=0.55)
        right.scale_to_fit_width(min(right.width, 6.6)).move_to([3.6, 0, 0])
        with self.say("Rutherford sent alpha particles onto thin foils. In the Coulomb field of a nucleus each alpha "
                      "follows a hyperbola, and the smaller its impact parameter b, the larger its angle: b equals D "
                      "over two cotangent theta over two, with D the distance of closest approach in a head-on "
                      "collision. Every alpha with impact parameter below b of theta ends up beyond theta, so that "
                      "cross section is pi b squared. Differentiate, and out comes Rutherford's formula."):
            self.play(FadeIn(nuc), Create(axl), run_time=0.8)
            self.play(LaggedStart(*[Create(p) for p in paths], lag_ratio=0.12), run_time=4)
            self.play(GrowFromCenter(bb), FadeIn(bl), Write(eqs[0]), MoveAlongPath(alpha_dot, sel), run_time=3)
            self.play(Create(dmin), run_time=0.8)
            self.wait(self.t_left(0.35))
            self.play(Write(eqs[1]), run_time=1.5)
            self.play(Write(eqs[2]), run_time=self.t_left())
        with self.say("Example: seven point seven MeV alphas on copper. D is eleven femtometres, and b at thirty "
                      "degrees twenty femtometres, so sigma is thirteen barn. A one micrometre foil deflects about one "
                      "alpha in nine thousand beyond thirty degrees. The nuclei never touch: pure Coulomb scattering."):
            self.play(FadeIn(exl[0]), run_time=1.2)
            self.wait(self.t_left(0.2))
            self.play(FadeIn(exl[1]), run_time=1.2)
            self.wait(self.t_left(0.25))
            self.play(FadeIn(exl[2]), run_time=self.t_left())
        self.clear_all()

        # ---- electrons: Mott and the form factor
        ff = VGroup(MathTex(r"\Big(\frac{\mathrm d\sigma}{\mathrm d\Omega}\Big)_\text{exp}=\Big(\frac{\mathrm d\sigma}{\mathrm d\Omega}\Big)_\text{Ruth}"
                            r"\cos^2\frac\theta2\,\big|F(\mathbf q^2)\big|^2", font_size=36),
                    MathTex(r"F(\mathbf q)=\int e^{i\mathbf q\cdot\mathbf x/\hbar}f(\mathbf x)\,\mathrm d^3x", font_size=34)
                    ).arrange(DOWN, buff=0.25).to_edge(UP, buff=0.3)
        Rt = ValueTracker(5.0)
        axr = Axes(x_range=[0, 10, 2], y_range=[0, 1.15, 0.5], x_length=4.4, y_length=3.0,
                   axis_config={"include_ticks": False}).move_to([-4.2, -1.3, 0])
        rxl = MathTex(r"r\ (\text{fm})", font_size=26).next_to(axr.x_axis, DOWN, buff=0.15).align_to(axr.x_axis, RIGHT)
        ryl = MathTex(r"\varrho(r)", font_size=28).next_to(axr.y_axis, UP, buff=0.1)
        rho = always_redraw(lambda: axr.plot(
            lambda r: 1 / (1 + np.exp((r - 0.885 * Rt.get_value()) / 0.54)), x_range=[0, 10, 0.02], color=BLUE_C,
            stroke_width=4))
        axq = Axes(x_range=[0, 3, 1], y_range=[-6, 0, 2], x_length=6.0, y_length=3.6,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [1, 2, 3]}).move_to([2.6, -1.2, 0])
        qxl = MathTex(r"|\mathbf q|/\hbar\ (\text{fm}^{-1})", font_size=26).next_to(axq.x_axis, DOWN, buff=0.4).align_to(axq.x_axis, RIGHT)
        qyl = MathTex(r"\log_{10}|F|^2", font_size=28).next_to(axq.y_axis, UP, buff=0.1)

        def F2(q):
            x = max(q * Rt.get_value(), 1e-4)
            f = 3 * (np.sin(x) - x * np.cos(x)) / x ** 3
            return max(np.log10(f * f + 1e-12), -6)

        fq = always_redraw(lambda: axq.plot(F2, x_range=[0, 3, 0.004], color=YELLOW, stroke_width=3.5))
        mark = always_redraw(lambda: DashedLine(axq.c2p(4.4934 / Rt.get_value(), -6), axq.c2p(4.4934 / Rt.get_value(), 0),
                                                color=GREY_B, stroke_width=1.5))
        ml = always_redraw(lambda: MathTex(r"\frac{|\mathbf q|R}{\hbar}=4.49", font_size=28, color=GREY_A).next_to(
            axq.c2p(4.4934 / Rt.get_value(), 0), UP, buff=0.12).shift(RIGHT * 0.35))
        rnum = DecimalNumber(5.0, num_decimal_places=1, font_size=28, color=BLUE_C)
        rnum.add_updater(lambda d: d.set_value(Rt.get_value()))
        rl = VGroup(MathTex("R=", font_size=28, color=BLUE_C), rnum, MathTex(r"\text{fm}", font_size=28, color=BLUE_C))
        rl.arrange(RIGHT, buff=0.08).move_to(axr.c2p(7.5, 0.95))
        carb = MathTex(r"{}^{12}\text{C},\ 420\ \text{MeV, min. at }51^\circ:\ \frac{|\mathbf q|}{\hbar}=\frac{2\cdot420\,\sin25.5^\circ}{197.3\ \text{fm}}"
                       r"=1.83\ \text{fm}^{-1}\ \Rightarrow\ R=2.45\ \text{fm}", font_size=32, color=TEAL_C)
        carb.scale_to_fit_width(min(carb.width, 13.2)).to_edge(UP, buff=0.3).shift(DOWN * 1.15)
        fermi = VGroup(MathTex(r"\varrho(r)=\frac{\varrho(0)}{1+e^{(r-c)/a}}", font_size=36),
                       MathTex(r"c=1.07\,A^{1/3}\ \text{fm},\ \ a=0.54\ \text{fm}", font_size=32, color=GREY_A),
                       MathTex(r"R=1.21\,A^{1/3}\ \text{fm}", font_size=36, color=YELLOW)
                       ).arrange(RIGHT, buff=0.6)
        fermi.scale_to_fit_width(min(fermi.width, 12.4)).to_edge(UP, buff=0.5)
        with self.say("Fast electrons see inside. Their helicity is conserved, so a spinless nucleus cannot backscatter "
                      "them: the Mott cross section is Rutherford's times cosine squared theta over two. And the nucleus "
                      "is not a point: multiply by the form factor squared, the Fourier transform of the charge "
                      "distribution at the momentum transfer q. A sphere of radius R gives diffraction minima, the first "
                      "at q R over h bar equal to four point four nine. A bigger nucleus pulls them in."):
            self.play(Write(ff[0]), run_time=3)
            self.wait(self.t_left(0.25))
            self.play(Write(ff[1]), run_time=2)
            self.play(Create(axr), FadeIn(rxl), FadeIn(ryl), Create(axq), FadeIn(qxl), FadeIn(qyl), run_time=1)
            self.add(rho, fq, mark, ml, rl)
            self.play(Rt.animate.set_value(7.0), run_time=self.t_left(0.5))
            self.play(Rt.animate.set_value(4.0), run_time=self.t_left())
        with self.say("Carbon, hit with four hundred twenty MeV electrons, shows its minimum at fifty-one degrees: q "
                      "over h bar is one point eight three per femtometre, so R is two and a half femtometres."):
            self.play(FadeOut(ff[1]), FadeIn(carb), Rt.animate.set_value(2.45), run_time=self.t_left(0.6))
            self.play(Indicate(carb), run_time=self.t_left())
        with self.say("Heavier nuclei follow a Fermi distribution, with a surface about two point four femtometres "
                      "thick and an equivalent radius of one point two one A to the one third femtometres."):
            self.play(FadeOut(ff[0]), FadeOut(carb), FadeIn(fermi[0]), Rt.animate.set_value(7.2), run_time=2)
            self.play(FadeIn(fermi[1]), run_time=1.2)
            self.play(FadeIn(fermi[2]), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$E^2-\mathbf p^2c^2=m^2c^4$;\ \ $L=\beta\gamma c\tau$;\ \ $|\mathbf q|=2|\mathbf p|\sin\frac\theta2$",
             "Invariant mass, decay length and momentum transfer."),
            (r"$b=\frac D2\cot\frac\theta2$,\ \ $\sigma(>\theta)=\pi b^2$,\ \ Rutherford $\propto1/\sin^4\frac\theta2$",
             "Rutherford: b from the angle, pi b squared beyond it, and one over sine to the fourth."),
            (r"exp $=$ Rutherford $\times\cos^2\frac\theta2\times|F(\mathbf q^2)|^2$",
             "Electrons: Mott factor times form factor squared."),
            (r"$|\mathbf q|R/\hbar=4.49$;\ \ $R=1.21\,A^{1/3}$ fm",
             "Radii from the first minimum, and R equals one point two one A to the one third."),
        ])


# =========================================================================== c06
class E5Ch06Nucleons(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c06"
    TITLE = "Elastic scattering off nucleons"

    def construct(self):
        self.intro("Elastische Streuung am Nukleon",
                   "Now aim the electron beam at a single proton. Its form factors show that the nucleon is not a point: "
                   "it has a radius of about zero point eight femtometres and an anomalous magnetic moment.")

        # ---- magnetic scattering, Rosenbluth, magnetic moments
        dirac = MathTex(r"\Big(\frac{\mathrm d\sigma}{\mathrm d\Omega}\Big)_{\text{point},\,\frac12}=\Big(\frac{\mathrm d\sigma}{\mathrm d\Omega}\Big)_\text{Mott}"
                        r"\Big[1+2\tau\tan^2\frac\theta2\Big],\qquad \tau=\frac{Q^2}{4M^2c^2}", font_size=36).to_edge(UP, buff=0.35)
        rosen = MathTex(r"\frac{\mathrm d\sigma}{\mathrm d\Omega}=\Big(\frac{\mathrm d\sigma}{\mathrm d\Omega}\Big)_\text{Mott}"
                        r"\Big[\frac{G_E^2+\tau G_M^2}{1+\tau}+2\tau G_M^2\tan^2\frac\theta2\Big]", font_size=38)
        rosen.next_to(dirac, DOWN, buff=0.4)
        base = -1.2
        s = 0.72
        xs = {"pD": -5.6, "pM": -4.6, "nD": -2.6, "nM": -1.6}
        zero = Line([-6.4, base, 0], [-0.9, base, 0], color=GREY_B)
        bD = Rectangle(width=0.7, height=1.0 * s, color=GREY_B, stroke_width=2).move_to([xs["pD"], base, 0], aligned_edge=DOWN)
        bP = Rectangle(width=0.7, height=2.793 * s, color=RED_C, fill_opacity=0.6, stroke_width=2).move_to([xs["pM"], base, 0], aligned_edge=DOWN)
        bN = Rectangle(width=0.7, height=1.913 * s, color=BLUE_C, fill_opacity=0.6, stroke_width=2).move_to([xs["nM"], base, 0], aligned_edge=UP)
        dN = DashedLine([xs["nD"] - 0.35, base, 0], [xs["nD"] + 0.35, base, 0], color=GREY_B, stroke_width=4)
        lab = VGroup(MathTex(r"1", font_size=28, color=GREY_B).next_to(bD, UP, buff=0.1),
                     MathTex(r"+2.79", font_size=28, color=RED_C).next_to(bP, UP, buff=0.1),
                     MathTex(r"0", font_size=28, color=GREY_B).next_to(dN, UP, buff=0.1),
                     MathTex(r"-1.91", font_size=28, color=BLUE_C).next_to(bN, DOWN, buff=0.1))
        grp = VGroup(Tex("proton", font_size=28).move_to([(xs["pD"] + xs["pM"]) / 2, base - 0.45, 0]),
                     Tex("neutron", font_size=28).move_to([(xs["nD"] + xs["nM"]) / 2, base + 0.75, 0]))
        leg = VGroup(Tex(r"Dirac", font_size=26, color=GREY_B), Tex(r"measured, $\mu/\mu_N$", font_size=26)).arrange(RIGHT, buff=0.5)
        leg.move_to([-3.6, -3.5, 0])
        norm = col_list([r"G_E^p(0)=1,\quad G_M^p(0)=2.79", r"G_E^n(0)=0,\quad G_M^n(0)=-1.91"], fs=34, buff=0.35)
        norm.move_to([3.6, -1.2, 0])
        with self.say("A proton has spin and a magnetic moment, so the photon can also flip its spin. Even a pointlike "
                      "Dirac proton scatters more than Mott says: the extra term two tau tangent squared theta over two, "
                      "with tau equal to Q squared over four M squared c squared. It grows with Q squared and is largest "
                      "at backward angles."):
            self.play(Write(dirac), run_time=self.t_left(0.6))
            self.play(Indicate(dirac), run_time=self.t_left())
        with self.say("The real proton needs two form factors, electric G E and magnetic G M: the Rosenbluth formula "
                      "(Rosenbluth-Formel). At Q squared zero, G E is the charge and G M the magnetic moment in nuclear "
                      "magnetons: two point seven nine for the proton instead of Dirac's one, and minus one point nine "
                      "one for the neutron, which has no charge at all. Nucleons are not pointlike Dirac particles."):
            self.play(Write(rosen), run_time=3)
            self.play(Create(zero), FadeIn(grp[0]), GrowFromEdge(bD, DOWN), FadeIn(lab[0]), FadeIn(leg), run_time=1.5)
            self.play(GrowFromEdge(bP, DOWN), FadeIn(lab[1]), FadeIn(norm[0]), run_time=self.t_left(0.4))
            self.play(Create(dN), FadeIn(lab[2]), FadeIn(grp[1]), GrowFromEdge(bN, UP), FadeIn(lab[3]), FadeIn(norm[1]),
                      run_time=self.t_left())
        self.clear_all()

        # ---- Rosenbluth separation at fixed Q^2
        Q2 = 2.5
        tau = Q2 / (4 * MP ** 2)
        G = (1 + Q2 / 0.71) ** -2
        GM = 2.793 * G
        A0 = (G ** 2 + tau * GM ** 2) / (1 + tau)
        B0 = 2 * tau * GM ** 2
        axs = Axes(x_range=[0, 1.2, 0.2], y_range=[0, 4.5, 1], x_length=6.6, y_length=4.4,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [0.4, 0.8, 1.2]},
                   y_axis_config={"numbers_to_include": [1, 2, 3, 4]}).move_to([-3.0, -0.9, 0])
        sxl = MathTex(r"\tan^2\frac\theta2", font_size=28).next_to(axs.x_axis, RIGHT, buff=0.15)
        syl = MathTex(r"\frac{\mathrm d\sigma/\mathrm d\Omega}{(\mathrm d\sigma/\mathrm d\Omega)_\text{Mott}}\ [10^{-2}]",
                      font_size=26).next_to(axs.y_axis, UP, buff=0.1).shift(RIGHT * 1.0)
        rng = np.random.default_rng(11)
        xs_ = [0.06, 0.18, 0.35, 0.55, 0.8, 1.05]
        pts = VGroup(*[Dot(axs.c2p(x, 100 * (A0 + B0 * x) * (1 + 0.03 * rng.standard_normal())), radius=0.07)
                       for x in xs_])
        line = axs.plot(lambda x: 100 * (A0 + B0 * x), x_range=[0, 1.2, 0.01], color=YELLOW, stroke_width=4)
        icpt = Dot(axs.c2p(0, 100 * A0), color=TEAL_C, radius=0.1)
        tri = VGroup(DashedLine(axs.c2p(0.6, 100 * (A0 + 0.6 * B0)), axs.c2p(1.0, 100 * (A0 + 0.6 * B0)), color=ORANGE),
                     DashedLine(axs.c2p(1.0, 100 * (A0 + 0.6 * B0)), axs.c2p(1.0, 100 * (A0 + B0)), color=ORANGE))
        lb = col_list([r"\text{slope}=2\tau G_M^2", r"\text{intercept}=\frac{G_E^2+\tau G_M^2}{1+\tau}"], fs=34, buff=0.35)
        lb[0].set_color(ORANGE)
        lb[1].set_color(TEAL_C)
        lb.move_to([3.9, 1.2, 0])
        ex = col_list([r"Q^2=2.5\ (\text{GeV}/c)^2:\ \tau=0.71", r"\frac{G_E^2/(1+\tau)}{\text{intercept}}=15\,\%"],
                      fs=32, buff=0.3, color=GREY_A)
        ex.next_to(lb, DOWN, buff=0.6).align_to(lb, LEFT)
        tl = Tex(r"points: dipole values with 3\,\% scatter", font_size=22, color=GREY_C).next_to(axs.c2p(1.2, 0), UL, buff=0.15).shift(UP * 0.25)
        with self.say("To separate them, measure at fixed Q squared and several angles, and divide by Mott. Plotted "
                      "against tangent squared theta over two, the data lie on a straight line. The slope is two tau G M "
                      "squared, the intercept G E squared plus tau G M squared, over one plus tau. At Q squared of two "
                      "point five GeV squared, the electric part is only fifteen percent of the intercept: at large Q "
                      "squared, the proton scatters mostly magnetically."):
            self.play(Create(axs), FadeIn(sxl), FadeIn(syl), FadeIn(tl), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(p, scale=2) for p in pts], lag_ratio=0.3), run_time=2.5)
            self.play(Create(line), run_time=1.5)
            self.play(Create(tri), FadeIn(lb[0]), run_time=1.5)
            self.play(FadeIn(icpt, scale=2), FadeIn(lb[1]), run_time=self.t_left(0.4))
            self.play(FadeIn(ex[0]), run_time=1)
            self.play(FadeIn(ex[1]), run_time=self.t_left())
        self.clear_all()

        # ---- dipole fit and the proton radius
        axg = Axes(x_range=[0, 2, 0.5], y_range=[0, 1.05, 0.5], x_length=5.8, y_length=3.8,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [0.5, 1, 1.5, 2]},
                   y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([-3.6, -1.4, 0])
        gxl = MathTex(r"Q^2\ [(\text{GeV}/c)^2]", font_size=26).next_to(axg.x_axis, RIGHT, buff=0.15)
        gyl = MathTex(r"G_E^p=\frac{G_M^p}{2.79}=\frac{G_M^n}{-1.91}", font_size=28).next_to(axg.y_axis, UP, buff=0.1).shift(RIGHT * 1.2)
        gc = axg.plot(lambda q: (1 + q / 0.71) ** -2, x_range=[0, 2, 0.01], color=YELLOW, stroke_width=4)
        tang = axg.plot(lambda q: 1 - 2 * q / 0.71, x_range=[0, 0.355, 0.01], color=ORANGE, stroke_width=3)
        tgl = MathTex(r"\text{slope }-\frac{\langle r^2\rangle}{6\hbar^2}", font_size=26, color=ORANGE).next_to(axg.c2p(0.75, 0.75), RIGHT, buff=0.1)
        axe = Axes(x_range=[0, 1.5, 0.5], y_range=[0, 1.05, 0.5], x_length=3.6, y_length=2.2,
                   axis_config={"include_ticks": True, "font_size": 20},
                   x_axis_config={"numbers_to_include": [0.5, 1, 1.5]}).move_to([3.7, -2.3, 0])
        exl_ = MathTex(r"r\ (\text{fm})", font_size=24).next_to(axe.x_axis, RIGHT, buff=0.15)
        eyl = MathTex(r"\varrho(r)\propto e^{-ar}", font_size=26, color=BLUE_C).next_to(axe.y_axis, UP, buff=0.1).shift(RIGHT * 0.8)
        aa = np.sqrt(0.71) / 0.197327
        ec = axe.plot(lambda r: np.exp(-aa * r), x_range=[0, 1.5, 0.01], color=BLUE_C, stroke_width=3.5)
        dip = MathTex(r"G(Q^2)=\Big(1+\frac{Q^2}{0.71\ (\text{GeV}/c)^2}\Big)^{-2}", font_size=38).to_edge(UP, buff=0.3)
        calc = col_list([r"\langle r^2\rangle=-6\hbar^2\frac{\mathrm dG}{\mathrm dQ^2}\Big|_0=\frac{12\,\hbar^2}{0.71\ (\text{GeV}/c)^2}",
                         r"\sqrt{\langle r^2\rangle}=\sqrt{12}\,\frac{0.1973\ \text{GeV\,fm}}{\sqrt{0.71}\ \text{GeV}}=0.81\ \text{fm}"],
                        fs=32, buff=0.35)
        calc[1].set_color(YELLOW)
        calc.next_to(dip, DOWN, buff=0.35).shift(RIGHT * 1.6)
        with self.say("All measured nucleon form factors except the tiny electric one of the neutron follow one curve, "
                      "the dipole: one over one plus Q squared over zero point seven one GeV squared, squared. It is the "
                      "Fourier transform of an exponential charge distribution."):
            self.play(Write(dip), Create(axg), FadeIn(gxl), FadeIn(gyl), run_time=2.5)
            self.play(Create(gc), run_time=1.5)
            self.play(Create(axe), FadeIn(exl_), FadeIn(eyl), Create(ec), run_time=self.t_left())
        with self.say("Its slope at Q squared zero gives the mean square radius: minus six h bar squared times d G by d "
                      "Q squared, here twelve h bar squared over zero point seven one. Taking the root: the proton's "
                      "charge radius is zero point eight one femtometres."):
            self.play(Create(tang), FadeIn(tgl), run_time=1.5)
            self.play(Write(calc[0]), run_time=self.t_left(0.5))
            self.play(Write(calc[1]), run_time=self.t_left())
        self.clear_all()

        # ---- quasielastic scattering on a nucleus
        axn = Axes(x_range=[0, 300, 50], y_range=[0, 1.1, 0.5], x_length=8.0, y_length=3.6,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [100, 200, 300]}, y_axis_config={"include_ticks": False}).move_to([-1.6, -1.2, 0])
        nxl = MathTex(r"\nu=E-E'\ (\text{MeV})", font_size=26).next_to(axn.x_axis, DOWN, buff=0.4).align_to(axn.x_axis, RIGHT)
        nyl = MathTex(r"\frac{\mathrm d^2\sigma}{\mathrm d\Omega\,\mathrm dE'}", font_size=26).next_to(axn.y_axis, UP, buff=0.1)
        nu_free = 450 ** 2 / (2 * 938.3)
        mix = ValueTracker(0.0)

        def qe(v):
            m = mix.get_value()
            c_ = nu_free + 25 * m
            w = 6 + (47.4 - 6) * m
            return (6 / w) ** 0.85 * np.exp(-(v - c_) ** 2 / (2 * w * w))

        qec = always_redraw(lambda: axn.plot(qe, x_range=[0, 300, 0.5], color=YELLOW, stroke_width=4))
        qh = MathTex(r"|\mathbf q|=450\ \text{MeV}/c", font_size=30).to_edge(UP, buff=0.4).shift(LEFT * 3.5)
        qf = col_list([r"\text{free }p:\ \nu=\frac{\mathbf q^2}{2M}=108\ \text{MeV}",
                       r"{}^{12}\text{C}:\ \nu_0=108+S=133\ \text{MeV}",
                       r"\text{width}\propto|\mathbf q|\,P_F,\quad P_F=221\ \text{MeV}/c"], fs=30, buff=0.3)
        qf.move_to([3.6, 2.3, 0])
        with self.say("Scatter off a nucleus instead, and the sharp proton peak turns into a broad quasielastic bump. It "
                      "is shifted by the separation energy and broadened by the nucleons' motion inside, and its width "
                      "gives the Fermi momentum: for carbon, two hundred twenty MeV over c."):
            self.play(FadeIn(qh), Create(axn), FadeIn(nxl), FadeIn(nyl), FadeIn(qf[0]), run_time=1.5)
            self.add(qec)
            self.wait(self.t_left(0.2))
            self.play(mix.animate.set_value(1.0), FadeIn(qf[1]), run_time=self.t_left(0.6))
            self.play(FadeIn(qf[2]), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"Rosenbluth: $G_E$, $G_M$; magnetic term $\propto\tau\tan^2\frac\theta2$",
             "Two form factors; the magnetic term wins at large Q squared and backward angles."),
            (r"separate them: straight line against $\tan^2\frac\theta2$", "Separate them with a straight line against "
             "tangent squared."),
            (r"$\mu_p=2.79\,\mu_N$, $\mu_n=-1.91\,\mu_N$: no Dirac particles", "The anomalous moments show structure."),
            (r"dipole, $0.71\ (\text{GeV}/c)^2$\ $\Rightarrow$\ $\sqrt{\langle r^2\rangle}=0.81$ fm",
             "And the dipole fit gives a radius of zero point eight one femtometres."),
        ])


# =========================================================================== c07
class E5Ch07DIS(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c07"
    TITLE = "Deep inelastic scattering"

    def construct(self):
        self.intro("Tiefinelastische Streuung",
                   "Hit the proton harder and it breaks apart. Deep inelastic scattering showed that it is made of "
                   "pointlike constituents with spin one half: the partons, which turned out to be quarks.")

        # ---- spectrum at fixed angle, invariant mass W
        E0, th0 = 4.879, 10.0
        s2 = np.sin(np.radians(th0 / 2)) ** 2

        def W_of(ep):
            nu = E0 - ep
            q2 = 4 * E0 * ep * s2
            return np.sqrt(max(MP ** 2 + 2 * MP * nu - q2, 0))

        def spec(ep):
            v = 1.0 * np.exp(-(ep - 4.52) ** 2 / (2 * 0.012 ** 2))
            v += 0.55 * np.exp(-(ep - 4.21) ** 2 / (2 * 0.045 ** 2))
            v += 0.32 * np.exp(-(ep - 3.82) ** 2 / (2 * 0.05 ** 2))
            v += 0.30 * np.exp(-(ep - 3.56) ** 2 / (2 * 0.05 ** 2))
            v += 0.30 / (1 + np.exp((ep - 3.95) / 0.12))
            return v

        axs = Axes(x_range=[3.1, 4.7, 0.2], y_range=[0, 1.1, 0.5], x_length=8.6, y_length=3.8,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [3.2, 3.6, 4.0, 4.4],
                                  "decimal_number_config": {"num_decimal_places": 1}},
                   y_axis_config={"include_ticks": False}).move_to([-1.6, -1.4, 0])
        sxl = MathTex(r"E'\ (\text{GeV})", font_size=26).next_to(axs.x_axis, RIGHT, buff=0.15)
        syl = MathTex(r"\frac{\mathrm d^2\sigma}{\mathrm d\Omega\,\mathrm dE'}", font_size=26).next_to(axs.y_axis, UP, buff=0.1)
        sp = axs.plot(spec, x_range=[3.1, 4.7, 0.002], color=YELLOW, stroke_width=3.5)
        pk = VGroup(Tex("elastic", font_size=26).next_to(axs.c2p(4.52, 1.0), RIGHT, buff=0.1),
                    MathTex(r"\Delta(1232)", font_size=26).next_to(axs.c2p(4.21, 0.58), UP, buff=0.1),
                    Tex("continuum", font_size=26, color=GREY_B).move_to(axs.c2p(3.3, 0.52)))
        hd = Tex(r"$e\,p$, $E=4.88$ GeV, $\theta=10^\circ$ (schematic)", font_size=28, color=GREY_B).move_to([-1.6, 1.15, 0])
        wf = col_list([r"W^2c^2=M^2c^2+2M\nu-Q^2", r"\nu=E-E',\quad Q^2=\frac{4EE'}{c^2}\sin^2\frac\theta2"], fs=34, buff=0.25)
        wf.to_edge(UP, buff=0.35)
        cur = ValueTracker(4.62)
        cline = always_redraw(lambda: DashedLine(axs.c2p(cur.get_value(), 0), axs.c2p(cur.get_value(), 1.05),
                                                 color=TEAL_C, stroke_width=2))
        wnum = DecimalNumber(W_of(4.62), num_decimal_places=2, font_size=30, color=TEAL_C)
        wnum.add_updater(lambda d: d.set_value(W_of(cur.get_value())))
        wro = VGroup(MathTex(r"W=", font_size=32, color=TEAL_C), wnum, MathTex(r"\text{GeV}/c^2", font_size=30, color=TEAL_C))
        wro.arrange(RIGHT, buff=0.1).move_to([4.9, 0.3, 0])
        dl = col_list([r"\Gamma_\Delta\approx120\ \text{MeV}", r"\tau=\frac{\hbar}{\Gamma}\approx6\cdot10^{-24}\ \text{s}"],
                      fs=30, buff=0.2, color=GREY_A).move_to([5.0, -1.0, 0])
        with self.say("Fix the angle and measure the energy of the scattered electron. Below the elastic peak lie "
                      "resonances, excited nucleons, the Delta first, then a smooth continuum. Label each final state by "
                      "its invariant mass W: W squared equals M squared plus two M nu minus Q squared, with nu the energy "
                      "transfer, E minus E prime. The Delta is about a hundred twenty MeV wide, so it lives about six "
                      "times ten to the minus twenty-four seconds."):
            self.play(Create(axs), FadeIn(sxl), FadeIn(syl), FadeIn(hd), run_time=1.5)
            self.play(Create(sp), run_time=2)
            self.play(FadeIn(pk), run_time=1)
            self.play(Write(wf), run_time=2.5)
            self.add(cline, wro)
            self.play(cur.animate.set_value(4.21), run_time=self.t_left(0.35))
            self.play(FadeIn(dl), run_time=1)
            self.play(cur.animate.set_value(3.2), run_time=self.t_left())
        self.clear_all()

        # ---- worked example: a SLAC event
        V1 = np.array([-3.6, 1.2, 0])
        Vq = np.array([-3.6, -1.1, 0])
        e_in = fline([-6.6, 2.1, 0], V1, color=BLUE_C)
        e_out = fline(V1, [-0.8, 2.3, 0], color=BLUE_C)
        ph_ = wavy(V1, Vq, color=YELLOW, amp=0.1, period=0.3)
        prot = Ellipse(width=1.0, height=2.0, color=PROT, fill_opacity=0.15).move_to([-5.0, -1.6, 0])
        qs = VGroup(*[Dot([-5.0, y, 0], radius=0.1, color=c) for y, c in ((-1.0, QRED), (-1.6, QGREEN), (-2.2, QBLUE))])
        pin = Arrow([-6.9, -1.6, 0], [-5.55, -1.6, 0], buff=0, color=PROT, stroke_width=5)
        struck = fline([-4.9, -1.6, 0], Vq, color=QGREEN)
        qout = fline(Vq, [-1.2, -0.8, 0], color=QGREEN)
        rest = VGroup(Line([-4.9, -1.0, 0], [-1.4, -2.2, 0], color=QRED, stroke_width=2.5),
                      Line([-4.9, -2.2, 0], [-1.4, -2.7, 0], color=QBLUE, stroke_width=2.5))
        lbl = VGroup(MathTex(r"E=20\ \text{GeV}", font_size=28).next_to(e_in, UP, buff=0.05).shift(LEFT * 0.3),
                     MathTex(r"E'=8\ \text{GeV},\ 10^\circ", font_size=28).next_to(e_out, UP, buff=0.05),
                     MathTex(r"\gamma^*", font_size=30, color=YELLOW).next_to(ph_, RIGHT, buff=0.15),
                     Tex(r"hadrons, $W$", font_size=26, color=GREY_B).move_to([-1.0, -3.2, 0]))
        xdef = MathTex(r"x=\frac{Q^2}{2M\nu},\qquad x=1:\ \text{elastic}", font_size=38).to_edge(UP, buff=0.35).shift(RIGHT * 3.2)
        calc = col_list([r"Q^2=4\cdot20\cdot8\cdot\sin^25^\circ=4.86\ \text{GeV}^2",
                         r"\nu=E-E'=12\ \text{GeV}",
                         r"x=\frac{4.86}{2\cdot0.938\cdot12}=0.22",
                         r"W^2=0.88+2\cdot0.938\cdot12-4.86\ \Rightarrow\ W=4.3\ \text{GeV}"], fs=30, buff=0.35)
        calc[3].set_color(YELLOW)
        calc.scale_to_fit_width(min(calc.width, 6.6)).next_to(xdef, DOWN, buff=0.5).align_to(xdef, LEFT).shift(LEFT * 0.4)
        unit = Tex(r"($c=1$)", font_size=24, color=GREY_C).next_to(calc, DOWN, buff=0.25).align_to(calc, RIGHT)
        with self.say("The Bjorken variable x is Q squared over two M nu, and x equal to one means elastic scattering. "
                      "A typical SLAC event: twenty GeV in, eight GeV out, at ten degrees. Q squared is four E E prime "
                      "sine squared five degrees: four point eight six GeV squared. Nu is twelve GeV, x is zero point two "
                      "two, and W is four point three GeV, far above the resonances: deep inelastic."):
            self.play(Create(e_in), FadeIn(prot), FadeIn(qs), GrowArrow(pin), Write(xdef), run_time=2.5)
            self.play(Create(ph_), Create(e_out), FadeIn(lbl[:3]), run_time=1.5)
            self.play(Create(struck), Create(qout), Create(rest), FadeIn(lbl[3]), run_time=1.5)
            self.wait(self.t_left(0.3))
            for c in calc:
                self.play(FadeIn(c, shift=UP * 0.1), run_time=1.0)
                self.wait(self.t_left(0.15))
            self.play(FadeIn(unit), run_time=self.t_left())
        self.clear_all()

        # ---- scaling and the parton model
        axf = Axes(x_range=[0, 4, 1], y_range=[0, 0.5, 0.1], x_length=6.0, y_length=4.2,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [1, 2, 3, 4]},
                   y_axis_config={"numbers_to_include": [0.1, 0.2, 0.3, 0.4]}).move_to([-3.4, -1.0, 0])
        fxl = MathTex(r"Q^2\ [(\text{GeV}/c)^2]", font_size=26).next_to(axf.x_axis, DOWN, buff=0.4).align_to(axf.x_axis, RIGHT)
        fyl = MathTex(r"F_2(x,Q^2)", font_size=28).next_to(axf.y_axis, UP, buff=0.1)
        rng = np.random.default_rng(4)
        lev = [(0.1, 0.37, BLUE_C), (0.25, 0.32, TEAL_C), (0.45, 0.20, GREEN_C), (0.65, 0.08, ORANGE)]
        rows = VGroup()
        for xv, f, c in lev:
            pts = VGroup(*[Dot(axf.c2p(q, f * (1 + 0.04 * rng.standard_normal())), radius=0.06, color=c)
                           for q in np.linspace(0.6, 3.8, 9)])
            ln = DashedLine(axf.c2p(0.3, f), axf.c2p(4, f), color=c, stroke_width=2)
            lb = MathTex(r"x=%.2f" % xv, font_size=24, color=c).next_to(axf.c2p(4, f), RIGHT, buff=0.08)
            rows.add(VGroup(pts, ln, lb))
        ffall = DashedVMobject(axf.plot(lambda q: 0.45 * (1 + q / 0.71) ** -2, x_range=[0, 4, 0.01], color=RED_C), num_dashes=40)
        ffl = Tex(r"if the proton were\\ only extended", font_size=24, color=RED_C).move_to(axf.c2p(1.6, 0.47))
        schem = Tex("(schematic)", font_size=22, color=GREY_C).next_to(axf.c2p(0, 0), DOWN, buff=0.15).align_to(axf.c2p(0, 0), LEFT)
        sc = MathTex(r"F_2(x,Q^2)\to F_2(x)", font_size=38, color=YELLOW).move_to([3.6, 3.1, 0])
        PC = np.array([3.4, 0.9, 0])
        fast = Ellipse(width=0.6, height=2.4, color=PROT, fill_opacity=0.15).move_to(PC)
        pq = VGroup()
        for y, c, L in ((0.6, QRED, 0.9), (0.0, QGREEN, 1.5), (-0.6, QBLUE, 0.7)):
            p0 = PC + UP * y
            pq.add(VGroup(Dot(p0, radius=0.1, color=c), Arrow(p0, p0 + RIGHT * L, buff=0.1, color=c, stroke_width=3,
                                                                max_tip_length_to_length_ratio=0.25)))
        Pa = Arrow(PC + LEFT * 2.4, PC + LEFT * 0.5, buff=0, color=PROT, stroke_width=5)
        Pl = MathTex("P", font_size=30, color=PROT).next_to(Pa, UP, buff=0.05)
        hit = wavy(PC + np.array([1.2, 1.6, 0]), PC + np.array([0.9, 0.05, 0]), color=YELLOW, amp=0.08, period=0.25)
        xPl = MathTex(r"xP", font_size=30, color=QGREEN).next_to(pq[1][1], RIGHT, buff=0.1)
        cg = col_list([r"x=\text{momentum fraction of the struck parton}", r"2xF_1(x)=F_2(x)\ \Rightarrow\ \text{spin }\tfrac12"],
                      fs=30, buff=0.3)
        cg.move_to([3.6, -2.2, 0])
        cg.scale_to_fit_width(min(cg.width, 6.4))
        strf = VGroup(MathTex(r"\frac{\mathrm d^2\sigma}{\mathrm d\Omega\,\mathrm dE'}=\Big(\frac{\mathrm d\sigma}{\mathrm d\Omega}\Big)_\text{Mott}"
                              r"\Big[W_2(Q^2,\nu)+2W_1(Q^2,\nu)\tan^2\frac\theta2\Big]", font_size=36),
                      MathTex(r"F_1=Mc^2\,W_1,\qquad F_2=\nu\,W_2", font_size=34, color=GREY_A)
                      ).arrange(DOWN, buff=0.25).to_edge(UP, buff=0.3)
        with self.say("The inclusive cross section is Mott times two structure functions, W two plus two W one tangent "
                      "squared theta over two, just like the Rosenbluth formula: W one plays the magnetic role. Their "
                      "dimensionless versions are F one and F two."):
            self.play(Write(strf[0]), run_time=self.t_left(0.6))
            self.play(FadeIn(strf[1]), run_time=self.t_left())
        self.play(FadeOut(strf), run_time=0.6)
        with self.say("The surprise from SLAC: at fixed x the structure function F two hardly depends on Q squared. An "
                      "extended object would show a falling form factor. This Bjorken scaling means the electron "
                      "scatters off pointlike constituents."):
            self.play(Create(axf), FadeIn(fxl), FadeIn(fyl), FadeIn(schem), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(r[0], lag_ratio=0.1) for r in rows], lag_ratio=0.3), run_time=2.5)
            self.play(*[Create(r[1]) for r in rows], *[FadeIn(r[2]) for r in rows], Write(sc), run_time=1.5)
            self.play(Create(ffall), FadeIn(ffl), run_time=self.t_left())
        with self.say("Picture the proton moving very fast. Then x is the fraction of its momentum carried by the "
                      "struck parton. And the Callan-Gross relation, two x F one equals F two, shows that the charged "
                      "partons have spin one half."):
            self.play(GrowArrow(Pa), FadeIn(Pl), FadeIn(fast), LaggedStart(*[FadeIn(q) for q in pq], lag_ratio=0.3),
                      run_time=2)
            self.play(Create(hit), FadeIn(xPl), Write(cg[0]), run_time=self.t_left(0.5))
            self.play(Write(cg[1]), run_time=self.t_left())
        self.clear_all()

        # ---- F2(x) in the parton model
        ax2 = Axes(x_range=[0, 1, 0.2], y_range=[0, 1.2, 0.5], x_length=7.4, y_length=4.0,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [0.2, 0.4, 0.6, 0.8, 1.0], "decimal_number_config": {"num_decimal_places": 1}},
                   y_axis_config={"include_ticks": False}).move_to([-2.2, -1.3, 0])
        x2l = MathTex(r"x", font_size=30).next_to(ax2.x_axis, RIGHT, buff=0.15)
        y2l = MathTex(r"F_2(x)", font_size=28).next_to(ax2.y_axis, UP, buff=0.1)
        ff2 = MathTex(r"F_2(x)=x\sum_f z_f^2\,\big[q_f(x)+\bar q_f(x)\big]", font_size=40).to_edge(UP, buff=0.4)
        mix = ValueTracker(0.0)
        g0 = lambda x: np.exp(-(x - 1 / 3) ** 2 / (2 * 0.025 ** 2))
        g1 = lambda x: 0.21 * np.exp(-(x - 1 / 3) ** 2 / (2 * 0.12 ** 2))      # same area as g0
        sea = lambda x: 0.33 * (1 - x) ** 7 * (1 - np.exp(-x / 0.02))
        g2 = lambda x: 0.75 * g1(x) + sea(x)

        def shape(x):
            m = mix.get_value()
            if m <= 1:
                return (1 - m) * g0(x) + m * g1(x)
            return (2 - m) * g1(x) + (m - 1) * g2(x)

        f2c = always_redraw(lambda: ax2.plot(shape, x_range=[0, 1, 0.002], color=YELLOW, stroke_width=4))
        st = VGroup(Tex(r"three free quarks: $x=\tfrac13$", font_size=30),
                    Tex(r"bound, moving quarks: smeared", font_size=30),
                    Tex(r"plus $q\bar q$ sea at small $x$", font_size=30),
                    MathTex(r"\tfrac{18}{5}\int_0^1F_2^{e,N}\,\mathrm dx\approx0.5:\ \text{quarks carry half}", font_size=30,
                            color=TEAL_C)).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        st.move_to([4.4, 0.2, 0])
        sch = Tex("(schematic)", font_size=24, color=GREY_C).next_to(ax2, DOWN, buff=0.1).align_to(ax2, LEFT)
        with self.say("F two is x times the sum of the quark distributions, weighted by charge squared. Three free "
                      "quarks would give a spike at one third. Bound and moving, they smear into a broad bump, and the "
                      "sea of quark-antiquark pairs piles up at small x."):
            self.play(Write(ff2), Create(ax2), FadeIn(x2l), FadeIn(y2l), FadeIn(sch), run_time=2)
            self.add(f2c)
            self.play(FadeIn(st[0]), run_time=self.t_left(0.3))
            self.play(mix.animate.set_value(1.0), FadeIn(st[1]), run_time=self.t_left(0.5))
            self.play(mix.animate.set_value(2.0), FadeIn(st[2]), run_time=self.t_left())
        with self.say("Integrate F two over x and divide out the mean squared charge: the quarks carry only about half "
                      "of the nucleon's momentum. The rest is carried by gluons, the subject of the next chapter."):
            self.play(FadeIn(st[3], shift=UP * 0.15), run_time=self.t_left(0.5))
            self.play(Indicate(st[3]), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$Q^2$, $\nu=E-E'$, $x=\frac{Q^2}{2M\nu}$, $W^2c^2=M^2c^2+2M\nu-Q^2$",
             "Compute Q squared, nu, x and W from E, E prime and theta."),
            (r"scaling: $F_2$ depends on $x$ only $\Rightarrow$ pointlike partons",
             "Scaling means pointlike constituents."),
            (r"$x$ = momentum fraction;\ \ $2xF_1=F_2$ $\Rightarrow$ spin $\frac12$",
             "x is the struck quark's momentum fraction, and Callan-Gross means spin one half."),
            (r"$F_2=x\sum_fz_f^2(q_f+\bar q_f)$", "F two sums the quark distributions, weighted by charge squared."),
        ])


# =========================================================================== c08
class E5Ch08Quarks(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c08"
    TITLE = "Quarks, gluons and the strong interaction"

    def construct(self):
        self.intro("Quarks, Gluonen und starke Wechselwirkung",
                   "The partons are quarks, held together by gluons. This chapter counts what is inside the nucleon, "
                   "introduces colour, and shows why the strong force is weak at short distances and confining at "
                   "large ones.")

        # ---- valence, sea, gluons
        axr = Axes(x_range=[0, 1, 0.2], y_range=[0, 1.2, 0.25], x_length=6.0, y_length=4.0,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [0.2, 0.4, 0.6, 0.8, 1.0], "decimal_number_config": {"num_decimal_places": 1}},
                   y_axis_config={"numbers_to_include": [0.25, 0.5, 0.75, 1.0], "decimal_number_config": {"num_decimal_places": 2}}
                   ).move_to([-3.4, -1.0, 0])
        rxl = MathTex("x", font_size=30).next_to(axr.x_axis, RIGHT, buff=0.15)
        ryl = MathTex(r"F_2^n/F_2^p", font_size=30).next_to(axr.y_axis, UP, buff=0.1)
        ratio = axr.plot(lambda x: 0.25 + 0.75 * (1 - x) ** 1.6, x_range=[0.0, 0.9, 0.01], color=YELLOW, stroke_width=4)
        one = DashedLine(axr.c2p(0, 1), axr.c2p(1, 1), color=GREY_B, stroke_width=1.5)
        qua = DashedLine(axr.c2p(0, 0.25), axr.c2p(1, 0.25), color=GREY_B, stroke_width=1.5)
        onel = Tex(r"sea: same in $p$ and $n$", font_size=26, color=GREY_A).next_to(axr.c2p(0.25, 1.0), UP, buff=0.1)
        qual = MathTex(r"\tfrac14=z_d^2/z_u^2:\ u\text{ dominates }p", font_size=26, color=GREY_A).next_to(axr.c2p(0.5, 0.25), DOWN, buff=0.12)
        sch = Tex("(schematic)", font_size=22, color=GREY_C).next_to(axr.c2p(1, 1.2), DL, buff=0.05)
        comp = MathTex(r"\text{nucleon}=qqq\ (\text{valence})+q\bar q\ (\text{sea})+\text{gluons}", font_size=38).to_edge(UP, buff=0.4)
        bx = np.array([3.6, -0.3, 0])
        barq = Rectangle(width=2.0, height=0.8, stroke_width=0, fill_color=BLUE_C, fill_opacity=0.7).move_to(bx + LEFT * 1.0)
        barg = Rectangle(width=2.0, height=0.8, stroke_width=0, fill_color=GREEN_C, fill_opacity=0.7).move_to(bx + RIGHT * 1.0)
        bql = Tex(r"quarks\\ $\approx50\,\%$", font_size=26).move_to(barq)
        bgl = Tex(r"gluons\\ $\approx50\,\%$", font_size=26).move_to(barg)
        bh = Tex("share of the nucleon momentum", font_size=28, color=GREY_B).next_to(VGroup(barq, barg), UP, buff=0.25)
        sumr = MathTex(r"\tfrac{18}{5}\int_0^1F_2^{e,N}\,\mathrm dx\approx0.5", font_size=34).next_to(VGroup(barq, barg), DOWN, buff=0.45)
        with self.say("The nucleon holds three valence quarks, plus a sea of quark-antiquark pairs, plus gluons. Compare "
                      "neutron and proton: at small x the ratio of their F two goes to one, because the sea is the same "
                      "in both. At large x it falls towards a quarter, because there the up quarks dominate the proton."):
            self.play(Write(comp), Create(axr), FadeIn(rxl), FadeIn(ryl), FadeIn(sch), run_time=2.5)
            self.play(Create(one), Create(qua), run_time=1)
            self.play(Create(ratio), FadeIn(onel), run_time=self.t_left(0.5))
            self.play(FadeIn(qual), run_time=self.t_left())
        with self.say("Divide out the mean squared quark charge, five eighteenths, and integrate: quarks carry only half "
                      "of the nucleon's momentum. The other half belongs to partons with neither electric nor weak "
                      "charge: the gluons."):
            self.play(FadeIn(bh), GrowFromEdge(barq, LEFT), FadeIn(bql), Write(sumr), run_time=self.t_left(0.55))
            self.play(GrowFromEdge(barg, LEFT), FadeIn(bgl), run_time=self.t_left())
        self.clear_all()

        # ---- quark quantum numbers and colour
        tab = col_list([r"u,\ c,\ t:\quad z=+\tfrac23", r"d,\ s,\ b:\quad z=-\tfrac13",
                        r"B=\tfrac13\ \text{per quark}", r"\text{baryon}=qqq,\quad\text{meson}=q\bar q"], fs=34, buff=0.35)
        tab.move_to([3.4, 1.3, 0])
        dc = np.array([-3.6, 0.5, 0])
        dl = Circle(radius=1.5, color=WHITE, stroke_width=2, fill_color=ORANGE, fill_opacity=0.12).move_to(dc)
        uq = VGroup()
        for a in [PI / 2, PI / 2 + 2 * PI / 3, PI / 2 + 4 * PI / 3]:
            p = dc + 0.75 * np.array([np.cos(a), np.sin(a), 0])
            uq.add(VGroup(Dot(p, radius=0.18, color=WHITE),
                          Arrow(p + DOWN * 0.15, p + UP * 0.6, buff=0, color=WHITE, stroke_width=4,
                                max_tip_length_to_length_ratio=0.3),
                          MathTex("u", font_size=26, color=BLACK).move_to(p)))
        dlab = MathTex(r"\Delta^{++}=u{\uparrow}u{\uparrow}u{\uparrow},\ \ \ell=0", font_size=32).next_to(dl, DOWN, buff=0.3)
        pauli = Tex(r"symmetric in flavour, spin and space:\\ Pauli needs one more quantum number", font_size=28,
                    color=GREY_B).next_to(dlab, DOWN, buff=0.2)
        cn = VGroup(Tex(r"colour (\emph{Farbe}): three values", font_size=32, color=YELLOW),
                    Tex(r"free hadrons are colour-neutral", font_size=32, color=YELLOW)).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        cn.next_to(tab, DOWN, buff=0.6).align_to(tab, LEFT)
        with self.say("Six quark flavours: up, charm and top with charge two thirds; down, strange and bottom with minus "
                      "one third; each with baryon number one third. Baryons are three quarks, mesons a quark and an "
                      "antiquark."):
            self.play(LaggedStart(*[FadeIn(t, shift=LEFT * 0.2) for t in tab], lag_ratio=0.5), run_time=self.t_left(0.9))
        with self.say("The Delta plus plus is three up quarks with parallel spins in an s state: symmetric in flavour, "
                      "spin and space, which the Pauli principle forbids. Unless the quarks differ in another quantum "
                      "number: colour (Farbe), with three values. Only colour-neutral combinations exist as free "
                      "particles."):
            self.play(FadeIn(dl), LaggedStart(*[FadeIn(u) for u in uq], lag_ratio=0.3), FadeIn(dlab), run_time=2)
            self.play(FadeIn(pauli), run_time=1.2)
            self.wait(self.t_left(0.3))
            self.play(*[u[0].animate.set_color(c) for u, c in zip(uq, [QRED, QGREEN, QBLUE])], FadeIn(cn[0]),
                      run_time=self.t_left(0.5))
            self.play(FadeIn(cn[1]), run_time=self.t_left())
        self.clear_all()

        # ---- gluons, running coupling
        def vtx(c, kind):
            g = VGroup()
            if kind == 0:
                g.add(fline(c + np.array([-0.8, -0.7, 0]), c, color=QRED), fline(c, c + np.array([-0.8, 0.7, 0]), color=QGREEN),
                      curly(c, c + RIGHT * 1.0))
            elif kind == 1:
                for a in (PI / 2, PI / 2 + 2 * PI / 3, PI / 2 + 4 * PI / 3):
                    g.add(curly(c, c + 0.95 * np.array([np.cos(a), np.sin(a), 0]), amp=0.09, period=0.2))
            else:
                for a in (PI / 4, 3 * PI / 4, 5 * PI / 4, 7 * PI / 4):
                    g.add(curly(c, c + 0.95 * np.array([np.cos(a), np.sin(a), 0]), amp=0.09, period=0.2))
            return g

        vs = VGroup(vtx(np.array([-5.6, 2.2, 0]), 0), vtx(np.array([-3.3, 2.2, 0]), 1), vtx(np.array([-1.2, 2.2, 0]), 2))
        vl = VGroup(MathTex(r"q\bar q g", font_size=28), MathTex(r"ggg", font_size=28, color=YELLOW),
                    MathTex(r"gggg", font_size=28, color=YELLOW))
        for l, v in zip(vl, vs):
            l.next_to(v, DOWN, buff=0.15)
        gl = Tex(r"8 gluons carry colour + anticolour:\\ they couple to each other", font_size=28, color=GREY_A)
        gl.move_to([-3.4, -0.1, 0])
        asf = MathTex(r"\alpha_s(Q^2)=\frac{12\pi}{(33-2n_f)\,\ln(Q^2/\Lambda^2)}", font_size=36).move_to([3.4, 3.1, 0])
        axa_ = Axes(x_range=[0, 3, 1], y_range=[0, 0.8, 0.2], x_length=5.6, y_length=3.9,
                    axis_config={"include_ticks": True, "font_size": 22},
                    x_axis_config={"numbers_to_include": [], "include_ticks": False},
                    y_axis_config={"numbers_to_include": [0.2, 0.4, 0.6, 0.8], "decimal_number_config": {"num_decimal_places": 1}}
                    ).move_to([3.6, -0.9, 0])
        # x drawn as log10 Q^2 + 0.5 so the alpha_s axis sits at the left edge

        class _AxA:
            x_axis = axa_.x_axis
            y_axis = axa_.y_axis

            @staticmethod
            def c2p(l, a):
                return axa_.c2p(l + 0.5, a)

            @staticmethod
            def plot(f, x_range, **kw):
                return axa_.plot(lambda u: f(u - 0.5), x_range=[x_range[0] + 0.5, x_range[1] + 0.5, x_range[2]], **kw)

        axa = _AxA
        xnum = VGroup(*[MathTex(str(l), font_size=22).next_to(axa.c2p(l, 0), DOWN, buff=0.15) for l in (0, 1, 2)],
                      *[Line(axa.c2p(l, 0) + DOWN * 0.08, axa.c2p(l, 0) + UP * 0.08, stroke_width=2) for l in (0, 1, 2)])
        axl_ = MathTex(r"\log_{10}Q^2\,[(\text{GeV}/c)^2]", font_size=24).next_to(axa.x_axis, DOWN, buff=0.4).align_to(axa.x_axis, RIGHT)
        ayl = MathTex(r"\alpha_s", font_size=30).next_to(axa.y_axis, UP, buff=0.1)

        def a_s(lq, nf):
            return 12 * PI / ((33 - 2 * nf) * np.log(10 ** lq / 0.0625))

        segs = VGroup(axa.plot(lambda l: a_s(l, 3), x_range=[-0.45, np.log10(1.69), 0.01], color=YELLOW, stroke_width=4),
                      axa.plot(lambda l: a_s(l, 4), x_range=[np.log10(1.69), np.log10(18.5), 0.01], color=YELLOW, stroke_width=4),
                      axa.plot(lambda l: a_s(l, 5), x_range=[np.log10(18.5), 2.5, 0.01], color=YELLOW, stroke_width=4))
        pts = VGroup()
        for q2, nf, d, lab in ((1, 3, "0.2", "0.50"), (10, 4, "0.06", "0.30"), (100, 5, "0.02", "0.22")):
            p = axa.c2p(np.log10(q2), a_s(np.log10(q2), nf))
            pts.add(VGroup(Dot(p, color=WHITE, radius=0.07),
                           MathTex(lab + r"\ (" + d + r"\ \text{fm})", font_size=24).next_to(p, DOWN if q2 == 100 else UR,
                                                                                         buff=0.1).shift(LEFT * (0.4 if q2 == 100 else 0))))
        thr = VGroup()
        for q2, nf in ((1.69, 4), (18.5, 5)):
            lq = np.log10(q2)
            thr.add(DashedLine(axa.c2p(lq, 0), axa.c2p(lq, a_s(lq, nf - 1)), color=GREY_C, stroke_width=1.5),
                    MathTex(r"n_f=%d" % nf, font_size=20, color=GREY_B).next_to(axa.c2p(lq, 0.06), RIGHT, buff=0.06))
        lam = Tex(r"$\Lambda=250$ MeV$/c$ fixed, $n_f=3,4,5$:\\ steps at the quark thresholds", font_size=22,
                  color=GREY_B).next_to(axa.c2p(2.5, 0.8), DL, buff=0.1)
        af = Tex(r"asymptotic freedom", font_size=30, color=TEAL_C).move_to([-3.4, -1.3, 0])
        with self.say("Gluons carry colour and anticolour, and there are eight of them. Unlike photons they couple to "
                      "each other, and that anti-screens the colour charge: the strong coupling, alpha s, shrinks at "
                      "short distances. In first order it is twelve pi over thirty-three minus two n f, times the log "
                      "of Q squared over Lambda squared. With Lambda two hundred fifty MeV: zero point five at one GeV "
                      "squared, zero point three at ten, zero point two two at a hundred. That is asymptotic freedom "
                      "(asymptotische Freiheit)."):
            self.play(LaggedStart(*[Create(v) for v in vs], lag_ratio=0.4), FadeIn(vl), run_time=2.5)
            self.play(FadeIn(gl), run_time=1)
            self.wait(self.t_left(0.15))
            self.play(Write(asf), Create(axa_), FadeIn(xnum), FadeIn(axl_), FadeIn(ayl), run_time=2.5)
            self.play(Create(segs), FadeIn(lam), FadeIn(thr), run_time=2)
            self.play(LaggedStart(*[FadeIn(p) for p in pts], lag_ratio=0.5), run_time=self.t_left(0.7))
            self.play(FadeIn(af), run_time=self.t_left())
        self.clear_all()

        # ---- confinement: linear potential and string breaking
        vpot = MathTex(r"V(r)=-\frac43\,\frac{\alpha_s\hbar c}{r}+k\,r,\qquad k\approx1\ \text{GeV/fm}", font_size=38).to_edge(UP, buff=0.4)
        ax3 = Axes(x_range=[0, 1.6, 0.5], y_range=[-1.5, 1.6, 0.5], x_length=5.4, y_length=4.4,
                   axis_config={"include_ticks": False}).move_to([-3.6, -1.1, 0])
        x3 = MathTex(r"r\ (\text{fm})", font_size=26).next_to(ax3.c2p(1.6, 0), DOWN, buff=0.15)
        y3 = MathTex(r"V\ (\text{GeV})", font_size=26).next_to(ax3.y_axis, UP, buff=0.1)
        vp = ax3.plot(lambda r: -4 / 3 * 0.2 * 0.1973 / r + 1.0 * r, x_range=[0.05, 1.6, 0.005], color=YELLOW, stroke_width=4)
        L = ValueTracker(0.6)
        cy = -0.9
        cxq = 3.2

        def tube():
            l = L.get_value()
            q1, q2 = np.array([cxq - l, cy, 0]), np.array([cxq + l, cy, 0])
            return VGroup(Rectangle(width=2 * l, height=0.28, stroke_width=0, fill_color=GREEN_C, fill_opacity=0.45).move_to([cxq, cy, 0]),
                          Dot(q1, radius=0.17, color=QRED), Dot(q2, radius=0.17, color=TEAL_A),
                          MathTex("q", font_size=26, color=BLACK).move_to(q1),
                          MathTex(r"\bar q", font_size=26, color=BLACK).move_to(q2))

        tb = always_redraw(tube)
        hl = Tex("colour flux tube: energy grows with length", font_size=28, color=GREY_B).move_to([cxq, cy + 1.0, 0])
        lmax = 2.2
        broken = VGroup(
            Rectangle(width=lmax - 0.25, height=0.28, stroke_width=0, fill_color=GREEN_C, fill_opacity=0.45).move_to([cxq - lmax / 2 - 0.12, cy, 0]),
            Rectangle(width=lmax - 0.25, height=0.28, stroke_width=0, fill_color=GREEN_C, fill_opacity=0.45).move_to([cxq + lmax / 2 + 0.12, cy, 0]),
            Dot([cxq - 0.25, cy, 0], radius=0.17, color=TEAL_A), Dot([cxq + 0.25, cy, 0], radius=0.17, color=QRED),
            MathTex(r"\bar q", font_size=26, color=BLACK).move_to([cxq - 0.25, cy, 0]),
            MathTex("q", font_size=26, color=BLACK).move_to([cxq + 0.25, cy, 0]))
        ends = VGroup(Dot([cxq - lmax, cy, 0], radius=0.17, color=QRED), Dot([cxq + lmax, cy, 0], radius=0.17, color=TEAL_A),
                      MathTex("q", font_size=26, color=BLACK).move_to([cxq - lmax, cy, 0]),
                      MathTex(r"\bar q", font_size=26, color=BLACK).move_to([cxq + lmax, cy, 0]))
        two = Tex("two hadrons, no free quark: confinement", font_size=28, color=YELLOW).move_to([cxq, cy - 1.0, 0])
        with self.say("At large distances the coupling grows. The gluon field between a quark and an antiquark forms a "
                      "tube, and the potential rises linearly, about one GeV per femtometre. Pulling them apart costs "
                      "ever more energy, until a new quark-antiquark pair appears and the string breaks into two "
                      "hadrons. No free quarks: confinement."):
            self.play(Write(vpot), Create(ax3), FadeIn(x3), FadeIn(y3), run_time=2)
            self.play(Create(vp), run_time=1.5)
            self.add(tb)
            self.play(FadeIn(hl), L.animate.set_value(lmax), run_time=self.t_left(0.5))
            self.remove(tb)
            self.add(ends, broken[:2])
            self.play(FadeIn(broken[2:], scale=0.3), run_time=1)
            self.play(FadeIn(two), run_time=self.t_left())
        self.clear_all()

        # ---- scaling violation
        axv = Axes(x_range=[0, 3, 1], y_range=[0, 1.0, 0.2], x_length=6.6, y_length=4.0,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [0, 1, 2, 3]}, y_axis_config={"include_ticks": False}).move_to([-2.4, -1.1, 0])
        vxl = MathTex(r"\log_{10}Q^2\,[(\text{GeV}/c)^2]", font_size=24).next_to(axv.x_axis, DOWN, buff=0.4).align_to(axv.x_axis, RIGHT)
        vyl = MathTex(r"F_2(x,Q^2)", font_size=28).next_to(axv.y_axis, UP, buff=0.1)
        sv = [(0.01, 0.35, 0.12, BLUE_C), (0.1, 0.48, 0.02, TEAL_C), (0.5, 0.42, -0.07, ORANGE)]
        lines = VGroup()
        for xv, f0, sl, c in sv:
            ln = axv.plot(lambda l, f0=f0, sl=sl: f0 + sl * l, x_range=[0, 3, 0.01], color=c, stroke_width=4)
            lb = MathTex(r"x=%g" % xv, font_size=26, color=c).next_to(axv.c2p(3, f0 + 3 * sl), RIGHT, buff=0.1)
            lines.add(VGroup(ln, lb))
        sch2 = Tex("(schematic)", font_size=22, color=GREY_C).next_to(axv.c2p(0, 1.0), RIGHT, buff=0.15)
        expl = VGroup(Tex(r"larger $Q^2$ resolves gluon radiation\\ and $q\bar q$ pair creation:", font_size=30),
                      Tex(r"momentum moves to small $x$", font_size=30, color=YELLOW)).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        expl.move_to([4.3, 1.0, 0])
        with self.say("Gluons also break Bjorken scaling a little. At larger Q squared we resolve quarks that have "
                      "radiated gluons or split into pairs, so F two falls slowly at large x and rises at small x. The "
                      "quarks themselves stay pointlike."):
            self.play(Create(axv), FadeIn(vxl), FadeIn(vyl), FadeIn(sch2), run_time=1.5)
            self.play(LaggedStart(*[Create(l[0]) for l in lines], lag_ratio=0.3), LaggedStart(*[FadeIn(l[1]) for l in lines], lag_ratio=0.3),
                      run_time=self.t_left(0.5))
            self.play(FadeIn(expl), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"valence + sea + gluons; quarks carry $\approx50\,\%$ of the momentum",
             "Valence quarks, sea and gluons; the quarks carry only half the momentum."),
            (r"colour: three values; free hadrons colour-neutral ($q\bar q$, $qqq$)",
             "Colour has three values, and free hadrons are colour-neutral."),
            (r"8 self-coupling gluons: $\alpha_s$ falls with $Q^2$; confinement at large $r$",
             "Self-coupling gluons make alpha s run: asymptotic freedom inside, confinement outside."),
            (r"scaling violation: $F_2$ rises at small $x$, falls at large $x$",
             "And they cause the slow scaling violation."),
        ])


# =========================================================================== c09
class E5Ch09EECollisions(ChapterVideo):
    COURSE = "e5"
    CHAPTER = "c09"
    TITLE = "Particle production in electron-positron collisions"

    def construct(self):
        self.intro(r"Teilchenerzeugung in $e^+e^-$-Kollisionen",
                   "Electron and positron annihilate, and the energy can materialise as any pair of particles. This "
                   "clean process measures lepton pairs, resonances, the number of colours and the gluon.")

        # ---- e+e- -> mu+mu-
        V1 = np.array([-4.6, -0.8, 0])
        V2 = np.array([-2.6, -0.8, 0])
        em = fline([-6.4, 0.6, 0], V1, color=BLUE_C)
        ep = fline(V1, [-6.4, -2.2, 0], color=BLUE_C)       # positron: arrow against time
        gam = wavy(V1, V2, color=YELLOW)
        mm = fline(V2, [-0.8, 0.6, 0], color=GREEN_C)
        mp_ = fline([-0.8, -2.2, 0], V2, color=GREEN_C)
        fl = VGroup(MathTex("e^-", font_size=30).next_to([-6.4, 0.6, 0], UP, buff=0.1),
                    MathTex("e^+", font_size=30).next_to([-6.4, -2.2, 0], DOWN, buff=0.1),
                    MathTex(r"\gamma^*", font_size=30, color=YELLOW).next_to((V1 + V2) / 2, UP, buff=0.2),
                    MathTex(r"\mu^-", font_size=30, color=GREEN_C).next_to([-0.8, 0.6, 0], UP, buff=0.1),
                    MathTex(r"\mu^+", font_size=30, color=GREEN_C).next_to([-0.8, -2.2, 0], DOWN, buff=0.1))
        f1 = MathTex(r"\frac{\mathrm d\sigma}{\mathrm d\Omega}=\frac{\alpha^2(\hbar c)^2}{4s}\,(1+\cos^2\theta)", font_size=40)
        f2 = MathTex(r"\sigma=\frac{4\pi\alpha^2(\hbar c)^2}{3s}=\frac{86.9\ \text{nb}}{s\,[\text{GeV}^2]}", font_size=40, color=YELLOW)
        VGroup(f1, f2).arrange(RIGHT, buff=0.8).to_edge(UP, buff=0.35)
        if VGroup(f1, f2).width > 13.4:
            VGroup(f1, f2).scale_to_fit_width(13.4).to_edge(UP, buff=0.35)
        PC = np.array([3.6, -0.9, 0])
        k = 1.15
        polar = ParametricFunction(lambda t: PC + k * (1 + np.cos(t) ** 2) * np.array([np.cos(t), np.sin(t), 0]),
                                   t_range=[0, 2 * PI, 0.01], color=YELLOW, stroke_width=3.5)
        bax = DashedLine(PC + LEFT * 2.9, PC + RIGHT * 2.9, color=GREY_C, stroke_width=1.5)
        bl = Tex(r"$e^-$ beam", font_size=24, color=GREY_B).next_to(PC + LEFT * 2.9, UP, buff=0.08)
        tht = ValueTracker(0.3)
        mua = always_redraw(lambda: Arrow(PC, PC + k * (1 + np.cos(tht.get_value()) ** 2) * np.array(
            [np.cos(tht.get_value()), np.sin(tht.get_value()), 0]), buff=0, color=GREEN_C, stroke_width=4))
        mub = always_redraw(lambda: Arrow(PC, PC - k * (1 + np.cos(tht.get_value()) ** 2) * np.array(
            [np.cos(tht.get_value()), np.sin(tht.get_value()), 0]), buff=0, color=GREEN_C, stroke_width=4))
        pl = MathTex(r"1+\cos^2\theta", font_size=30, color=YELLOW).next_to(PC + UP * k, UP, buff=0.15).shift(RIGHT * 1.2)
        spin = Tex(r"spin-1 photon $\to$ two spin-$\frac12$ leptons", font_size=26, color=GREY_A).move_to(PC + DOWN * 2.6)
        with self.say("The simplest case: electron and positron annihilate into a virtual photon, which turns into a muon "
                      "pair. The cross section d sigma by d Omega is alpha squared, h bar c squared, over four s, times "
                      "one plus cosine squared theta: the signature of a spin-one photon decaying into two spin one half "
                      "particles."):
            self.play(Create(em), Create(ep), FadeIn(fl[:2]), run_time=1.2)
            self.play(Create(gam), FadeIn(fl[2]), run_time=1)
            self.play(Create(mm), Create(mp_), FadeIn(fl[3:]), run_time=1)
            self.play(Write(f1), run_time=2)
            self.play(Create(bax), FadeIn(bl), Create(polar), FadeIn(pl), run_time=1.5)
            self.add(mua, mub)
            self.play(tht.animate.set_value(2 * PI + 0.3), FadeIn(spin), run_time=self.t_left(), rate_func=linear)
        with self.say("Integrated over angles, sigma is four pi alpha squared, h bar c squared, over three s: eighty-seven "
                      "nanobarn divided by s in GeV squared. It falls like one over s, exactly as for pointlike leptons."):
            self.play(Write(f2), tht.animate.set_value(4 * PI + 0.3), run_time=self.t_left(), rate_func=linear)
        self.clear_all()

        # ---- worked example: luminosity for one muon per hour
        IP = np.array([-3.9, -0.9, 0])
        beam = Line([-6.8, -0.9, 0], [-1.0, -0.9, 0], color=GREY_C, stroke_width=2)
        bt = Tex("beams", font_size=24, color=GREY_B).next_to([-6.8, -0.9, 0], UP, buff=0.08).shift(RIGHT * 0.4)
        ipd = Dot(IP, color=WHITE, radius=0.08)
        rr = 2.4       # 2 m
        cnt = Line(IP + UP * rr + LEFT * 0.65, IP + UP * rr + RIGHT * 0.65, color=GREEN_C, stroke_width=12)
        cl = Tex(r"1 m$^2$ counter", font_size=26, color=GREEN_C).next_to(cnt, UP, buff=0.15)
        dist = DoubleArrow(IP + RIGHT * 0.9, IP + RIGHT * 0.9 + UP * rr, buff=0, tip_length=0.15, stroke_width=2.5, color=GREY_B)
        distl = Tex("2 m", font_size=26, color=GREY_B).next_to(dist, RIGHT, buff=0.1)
        rng = np.random.default_rng(3)
        angs = []
        while len(angs) < 10:
            t = rng.uniform(0, PI)
            if rng.random() < (1 + np.cos(t) ** 2) / 2:
                angs.append(t)
        tracks = VGroup(*[Line(IP - 1.8 * np.array([np.cos(t), np.sin(t), 0]), IP + 1.8 * np.array([np.cos(t), np.sin(t), 0]),
                               color=GREEN_C, stroke_width=2) for t in angs])
        ch = col_list([r"\sqrt s=29\ \text{GeV},\ \theta=90^\circ:\ \frac{\mathrm d\sigma}{\mathrm d\Omega}=\frac{\alpha^2(\hbar c)^2}{4s}"
                       r"=6.2\cdot10^{-36}\ \frac{\text{cm}^2}{\text{sr}}",
                       r"\Delta\Omega=\frac{A}{r^2}=\frac{1\ \text{m}^2}{(2\ \text{m})^2}=0.25\ \text{sr}",
                       r"\mu^+\text{ or }\mu^-:\quad \dot N=2\,\mathcal L\,\frac{\mathrm d\sigma}{\mathrm d\Omega}\,\Delta\Omega",
                       r"\mathcal L=\frac{1/(3600\ \text{s})}{2\cdot6.2\cdot10^{-36}\ \text{cm}^2\cdot0.25}=9.0\cdot10^{31}\ \text{cm}^{-2}\text{s}^{-1}"],
                      fs=32, buff=0.45)
        ch[3].set_color(YELLOW)
        ch.scale_to_fit_width(min(ch.width, 7.4)).move_to([3.0, 0.4, 0])
        with self.say("A sheet-type question: which luminosity gives one muon per hour in a one square metre counter, two "
                      "metres from the beam at ninety degrees, at root s of twenty-nine GeV? At ninety degrees the "
                      "bracket is one, so d sigma by d Omega is six point two times ten to the minus thirty-six square "
                      "centimetres per steradian. The counter covers a quarter steradian, and a muon of either charge "
                      "counts, a factor two. The luminosity: nine times ten to the thirty-one per square centimetre and "
                      "second."):
            self.play(Create(beam), FadeIn(bt), FadeIn(ipd), Create(cnt), FadeIn(cl), GrowFromCenter(dist), FadeIn(distl),
                      run_time=1.5)
            self.play(LaggedStart(*[Create(t) for t in tracks], lag_ratio=0.25), run_time=2.5)
            self.wait(self.t_left(0.2))
            self.play(FadeIn(ch[0]), run_time=1.2)
            self.wait(self.t_left(0.25))
            self.play(FadeIn(ch[1]), run_time=1.2)
            self.wait(self.t_left(0.25))
            self.play(FadeIn(ch[2]), run_time=1.2)
            self.play(FadeIn(ch[3]), run_time=self.t_left())
        self.clear_all()

        # ---- resonances, Breit-Wigner, Zweig rule
        axr_ = Axes(x_range=[0, 2.4, 0.5], y_range=[0, 6.5, 1], x_length=8.4, y_length=4.6,
                    axis_config={"include_ticks": False}).move_to([-2.2, -1.2, 0])
        # drawn in shifted coordinates (log10 sqrt(s) + 0.3, log sigma + 2) so both axes sit at the bottom left

        class _AxR:
            y_axis = axr_.y_axis
            x_axis = axr_.x_axis

            @staticmethod
            def c2p(lE, y):
                return axr_.c2p(lE + 0.3, y + 2)

            @staticmethod
            def plot(f, x_range, **kw):
                return axr_.plot(lambda u: f(u - 0.3) + 2, x_range=[x_range[0] + 0.3, x_range[1] + 0.3, x_range[2]], **kw)

        axr = _AxR
        tk = VGroup(*[MathTex(s, font_size=22, color=GREY_B).next_to(axr.c2p(v, -2), DOWN, buff=0.12)
                      for v, s in ((0, "1"), (1, "10"), (2, "100"))])
        rxl = MathTex(r"\sqrt s\ (\text{GeV})", font_size=26).next_to(axr_.x_axis, RIGHT, buff=0.15)
        ryl = MathTex(r"\log\sigma(e^+e^-\to\text{hadrons})", font_size=26).next_to(axr.y_axis, UP, buff=0.1).shift(RIGHT * 1.2)

        def Rof(E):
            return 2.0 if E < 3.7 else (10 / 3 if E < 10.5 else 11 / 3)

        def cont(lE):
            E = 10 ** lE
            return np.log10(Rof(E) * 86.9 / E ** 2)

        peaks = [(0.776, 0.149, 1.3, r"\varrho,\omega"), (1.019, 0.06, 1.6, r"\phi"), (3.097, 0.05, 2.8, r"J/\psi"),
                 (3.686, 0.05, 1.8, r"\psi'"), (9.46, 0.08, 2.4, r"\Upsilon")]

        def spec(lE):
            E = 10 ** lE
            v = cont(lE)
            for m, w, h, _ in peaks:
                v += h * np.exp(-((E - m) / w) ** 2)
            M, G = 91.19, 2.495
            s = E * E
            bw = 12 * PI * 0.38938e6 / M ** 2 * 0.0336 * 0.699 * s * G ** 2 / ((s - M * M) ** 2 + M * M * G * G)
            return np.log10(10 ** v + bw)

        sp = axr.plot(spec, x_range=[-0.25, 2.1, 0.0005], color=YELLOW, stroke_width=3)
        plabs = VGroup()
        for m, w, h, s in peaks:
            plabs.add(MathTex(s, font_size=26).next_to(axr.c2p(np.log10(m), spec(np.log10(m))), UP, buff=0.08))
        plabs.add(MathTex(r"Z^0", font_size=26).next_to(axr.c2p(np.log10(91.19), spec(np.log10(91.19))), UP, buff=0.08))
        sch = Tex("(schematic, resonances smeared)", font_size=22, color=GREY_C).next_to(axr.c2p(2.1, 4.5), DL, buff=0.05)
        bwf = MathTex(r"\sigma(E)\propto\frac{\Gamma_i\Gamma_f}{(E-E_0)^2+\Gamma^2/4},\qquad \tau=\frac{\hbar}{\Gamma}", font_size=36).to_edge(UP, buff=0.3)
        wid = col_list([r"\varrho:\ \Gamma=149\ \text{MeV},\ \tau=4.4\cdot10^{-24}\ \text{s}",
                        r"J/\psi:\ \Gamma=93\ \text{keV},\ \tau=7.1\cdot10^{-21}\ \text{s}"], fs=28, buff=0.25)
        wid.scale_to_fit_width(min(wid.width, 4.7)).move_to([4.6, 1.7, 0])
        zw = VGroup(Tex(r"$J/\psi=c\bar c$ lies below $2m_D=3.73$ GeV:", font_size=26),
                    Tex(r"it must annihilate its quarks", font_size=26),
                    Tex(r"(Zweig rule): narrow", font_size=26, color=YELLOW)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        zw.next_to(wid, DOWN, buff=0.4).align_to(wid, LEFT)
        box = SurroundingRectangle(plabs[2], color=TEAL_C, buff=0.08)
        with self.say("Raise the energy and the hadronic cross section shows peaks: quark-antiquark states with the "
                      "photon's quantum numbers, J P equal one minus. Each follows a Breit-Wigner curve, and its total "
                      "width gives the lifetime, tau equals h bar over Gamma. The rho is a hundred fifty MeV wide. The J "
                      "psi, made of charm and anticharm, is only ninety-three keV wide: it lies below the threshold for "
                      "two charmed mesons, so it must annihilate its quarks, which the Zweig rule suppresses. The Z boson "
                      "closes the list at ninety-one GeV."):
            self.play(Create(axr_), FadeIn(tk), FadeIn(rxl), FadeIn(ryl), FadeIn(sch), run_time=1.5)
            self.play(Create(sp), run_time=3)
            self.play(LaggedStart(*[FadeIn(p) for p in plabs], lag_ratio=0.2), run_time=1.5)
            self.play(Write(bwf), run_time=self.t_left(0.25))
            self.play(FadeIn(wid[0]), run_time=1)
            self.wait(self.t_left(0.15))
            self.play(FadeIn(wid[1]), Create(box), run_time=1)
            self.play(FadeIn(zw), run_time=self.t_left(0.6))
            self.play(Indicate(plabs[5]), run_time=self.t_left())
        self.clear_all()

        # ---- R ratio and jets
        ax = Axes(x_range=[0, 14, 2], y_range=[0, 4.2, 1], x_length=6.6, y_length=4.0,
                  axis_config={"include_ticks": True, "font_size": 22},
                  x_axis_config={"numbers_to_include": [2, 4, 6, 8, 10, 12]},
                  y_axis_config={"numbers_to_include": [1, 2, 3, 4]}).move_to([-3.2, -1.0, 0])
        axl = MathTex(r"\sqrt s\ (\text{GeV})", font_size=26).next_to(ax.x_axis, DOWN, buff=0.4).align_to(ax.x_axis, RIGHT)
        ayl = MathTex("R", font_size=30).next_to(ax.y_axis, UP, buff=0.1)
        stair = VMobject().set_points_as_corners([ax.c2p(1, 2), ax.c2p(3.7, 2), ax.c2p(3.7, 10 / 3), ax.c2p(10.5, 10 / 3),
                                                   ax.c2p(10.5, 11 / 3), ax.c2p(14, 11 / 3)]).set_stroke(YELLOW, 4)
        nocol = DashedVMobject(VMobject().set_points_as_corners(
            [ax.c2p(1, 2 / 3), ax.c2p(3.7, 2 / 3), ax.c2p(3.7, 10 / 9), ax.c2p(10.5, 10 / 9), ax.c2p(10.5, 11 / 9),
             ax.c2p(14, 11 / 9)]).set_stroke(GREY_B, 2.5), num_dashes=40)
        vals = VGroup(MathTex(r"2", font_size=28, color=YELLOW).next_to(ax.c2p(2.3, 2), UP, buff=0.1),
                      MathTex(r"\tfrac{10}{3}", font_size=28, color=YELLOW).next_to(ax.c2p(7, 10 / 3), UP, buff=0.12),
                      MathTex(r"\tfrac{11}{3}", font_size=28, color=YELLOW).next_to(ax.c2p(12.3, 11 / 3), UP, buff=0.12))
        ncl = Tex("without colour", font_size=24, color=GREY_B).next_to(ax.c2p(7.0, 10 / 9), UP, buff=0.12)
        req = MathTex(r"R=\frac{\sigma(e^+e^-\to\text{hadrons})}{\sigma(e^+e^-\to\mu^+\mu^-)}=3\sum_q z_q^2",
                      font_size=36).to_edge(UP, buff=0.35).shift(LEFT * 2.6)
        DC = np.array([4.0, -0.4, 0])
        det = VGroup(Circle(radius=2.0, color=GREY_C, stroke_width=2).move_to(DC),
                     Circle(radius=0.6, color=GREY_D, stroke_width=1.5).move_to(DC))
        rng = np.random.default_rng(8)

        def jet(a, n, spread, col):
            g = VGroup()
            for _ in range(n):
                t = a + spread * rng.standard_normal()
                L = rng.uniform(1.3, 1.9)
                g.add(Line(DC, DC + L * np.array([np.cos(t), np.sin(t), 0]), color=col, stroke_width=2.2))
            return g

        two = VGroup(jet(0.4, 7, 0.08, QRED), jet(0.4 + PI, 7, 0.08, TEAL_A))
        three = VGroup(jet(0.9, 6, 0.08, QRED), jet(0.9 + 2.3, 6, 0.08, TEAL_A), jet(0.9 - 2.4, 5, 0.1, GREEN_C))
        jl2 = Tex(r"$q\bar q$: two jets", font_size=28).next_to(det, UP, buff=0.2)
        jl3 = Tex(r"$q\bar q g$: three jets (PETRA, 1979)", font_size=28, color=GREEN_C).next_to(det, UP, buff=0.2)
        with self.say("Between the resonances, hadron production is muon-pair production times R, three times the sum "
                      "of the quark charges squared: two below charm, ten thirds above it, eleven thirds above bottom. "
                      "Without colour it would be a third of that."):
            self.play(Write(req), Create(ax), FadeIn(axl), FadeIn(ayl), run_time=2.5)
            self.play(Create(stair), FadeIn(vals), run_time=self.t_left(0.6))
            self.play(Create(nocol), FadeIn(ncl), run_time=self.t_left())
        with self.say("The quarks hadronise into two back-to-back jets. Sometimes a quark radiates a hard gluon, and a "
                      "third jet appears: that is how the gluon was first seen, in 1979."):
            self.play(Create(det), FadeIn(jl2), LaggedStart(*[Create(l) for l in two[0]], lag_ratio=0.1),
                      LaggedStart(*[Create(l) for l in two[1]], lag_ratio=0.1), run_time=self.t_left(0.45))
            self.play(FadeOut(two), FadeOut(jl2), run_time=0.6)
            self.play(FadeIn(jl3), *[LaggedStart(*[Create(l) for l in j], lag_ratio=0.1) for j in three],
                      run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$\frac{\mathrm d\sigma}{\mathrm d\Omega}\propto1+\cos^2\theta$,\ \ $\sigma_{\mu\mu}=\frac{86.9\ \text{nb}}{s/\text{GeV}^2}$",
             "Muon pairs: one plus cosine squared, and eighty-seven nanobarn over s."),
            (r"Breit--Wigner: $\tau=\hbar/\Gamma$; narrow $J/\psi$ from the Zweig rule",
             "Resonance widths give lifetimes; the Zweig rule explains narrow states."),
            (r"$R=3\sum_qz_q^2$: three colours", "R counts colours and flavours."),
            (r"three-jet events: the gluon", "Three jets revealed the gluon."),
        ])
