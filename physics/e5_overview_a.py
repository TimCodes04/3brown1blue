"""E5 Kern- und Teilchenphysik in 20 minutes, chapters 1-5 (scales, binding energy,
radioactive decay, beta decay, cross sections and kinematics)."""
from e3_overview_common import *

HC = 197.327          # MeV fm
ALPHA = 1 / 137.036
QRED, QGREEN, QBLUE = RED_C, GREEN_C, BLUE_C
PROT, NEUT = RED_D, GREY_B

# Bethe-Weizsaecker coefficients (Povh 2.8), MeV
AV, AS, AC, AA, DP = 15.67, 17.23, 0.714, 93.15, 11.2


def z_valley(A):
    """Most stable Z for given A (Povh 3.1, mass difference neglected)."""
    return A / (2 + 2 * (AC / AA) * A ** (2 / 3))


def b_semf(A, Z, pairing=True):
    N = A - Z
    d = 0.0
    if pairing and round(A) % 2 == 0:
        d = -DP if round(Z) % 2 == 0 else DP
    return AV * A - AS * A ** (2 / 3) - AC * Z ** 2 / A ** (1 / 3) - AA * (N - Z) ** 2 / (4 * A) - d / A ** 0.5


# ------------------------------------------------------------- Feynman-diagram helpers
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


def plabel(s, pos, color=WHITE, fs=32):
    return MathTex(s, font_size=fs, color=color).move_to(pos)


# =========================================================================== 1
class E5C01Scales(Chapter):
    TITLE = "Scales and building blocks"

    def construct(self):
        title = Tex(r"E5 in 20 minutes", font_size=72).shift(UP * 2.7)
        sub = Tex(r"Kern- und Teilchenphysik", font_size=36, color=GREY_B).next_to(title, DOWN, buff=0.2)
        names = ["Scales and building blocks", "Binding energy", "Radioactive decay", "Beta decay and stability",
                 "Cross sections and kinematics", "Rutherford scattering, form factors",
                 "Quarks, gluons and colour", "The weak interaction", "Fission, fusion and the Sun",
                 "Particles in matter, detectors"]
        items = VGroup(*[Tex(f"{i + 1}.\\ {c}", font_size=32) for i, c in enumerate(names)])
        c1 = VGroup(*items[:5]).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        c2 = VGroup(*items[5:]).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        cols = VGroup(c1, c2).arrange(RIGHT, buff=1.0, aligned_edge=UP)
        cols.scale_to_fit_width(min(cols.width, 12.6)).next_to(sub, DOWN, buff=0.6)
        with self.say("This is E5, nuclear and particle physics, in twenty minutes. Not every detail of Povh, but the "
                      "ideas that everything else hangs on, and the formulas you should be able to write down "
                      "without thinking. Ten short chapters. We start with nuclei: how they are bound and how they "
                      "decay. Then we scatter particles to look inside, find quarks, colour and the weak interaction, "
                      "and end with nuclear energy and the detectors that see it all."):
            self.play(Write(title), FadeIn(sub), run_time=2)
            self.play(LaggedStart(*[FadeIn(m, shift=RIGHT * 0.2) for m in items], lag_ratio=0.3),
                      run_time=self.t_left(0.9))
        self.play(FadeOut(VGroup(title, sub, cols)))
        self.card(1, "Scales and building blocks", "Bausteine und Größenordnungen")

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
        hup = MathTex(r"\Delta p\gtrsim\frac{\hbar}{\Delta x}\quad\Longrightarrow\quad\text{smaller system, larger energies}",
                      font_size=38).to_edge(UP, buff=0.35)
        with self.say("Nuclear and particle physics is a story of scales. An atom is about a hundred thousand "
                      "femtometres across, and its excitations cost electronvolts. Its nucleus is a few femtometres, "
                      "with excitations of millions of electronvolts. A nucleon is under one femtometre, and its first "
                      "excited state, the Delta, lies three hundred MeV up. The uncertainty principle is the reason: "
                      "confine a particle to delta x, and it carries a momentum of at least h bar over delta x. "
                      "Smaller systems, larger energies."):
            self.play(FadeIn(atom), Create(shells), FadeIn(nucdot), FadeIn(la), run_time=1.5)
            self.wait(self.t_left(0.12))
            self.play(Create(z1), LaggedStart(*[GrowFromCenter(b) for b in balls], lag_ratio=0.05), FadeIn(ln),
                      run_time=2)
            self.wait(self.t_left(0.18))
            self.play(Create(z2), FadeIn(nucleon), LaggedStart(*[GrowFromCenter(q) for q in quarks], lag_ratio=0.3),
                      FadeIn(ql), FadeIn(lq), run_time=2)
            self.wait(self.t_left(0.3))
            self.play(Write(hup), run_time=2)
        self.clear_all()

        # ---- three numbers and the range of a force
        rows = VGroup(
            MathTex(r"\hbar c=197.3\ \text{MeV fm}", font_size=40),
            MathTex(r"\alpha=\frac{e^2}{4\pi\varepsilon_0\hbar c}=\frac{1}{137}", font_size=40),
            MathTex(r"\frac{e^2}{4\pi\varepsilon_0}=\alpha\hbar c=1.44\ \text{MeV fm}", font_size=40),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45).to_corner(UL, buff=0.6)
        rng_eq = MathTex(r"R\approx\frac{\hbar}{Mc}=\frac{\hbar c}{Mc^2}", font_size=44, color=YELLOW)
        rng_eq.next_to(rows, DOWN, buff=0.7).align_to(rows, LEFT)
        ex = VGroup(MathTex(r"\pi\ (140\ \text{MeV}):\ R\approx1.4\ \text{fm}", font_size=34, color=GREY_A),
                    MathTex(r"W\ (80\ \text{GeV}):\ R\approx0.0025\ \text{fm}", font_size=34, color=GREY_A)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(rng_eq, DOWN, buff=0.4).align_to(rows, LEFT)
        ax = Axes(x_range=[0, 4, 1], y_range=[0, 3, 1], x_length=5.4, y_length=4.2,
                  axis_config={"include_ticks": False}).move_to([3.6, -0.4, 0])
        xl = MathTex(r"r\ (\text{fm})", font_size=30).next_to(ax.x_axis, DOWN, buff=0.2).align_to(ax.x_axis, RIGHT)
        yl = MathTex(r"V(r)", font_size=30).next_to(ax.y_axis, UP, buff=0.1)
        lam = ValueTracker(30.0)
        coul = DashedVMobject(ax.plot(lambda r: 1 / r, x_range=[1 / 3, 4, 0.01], color=GREY_B), num_dashes=40)
        cl = MathTex(r"\tfrac1r\ (\gamma)", font_size=30, color=GREY_B).next_to(ax.c2p(3.6, 1 / 3.6), UP, buff=0.15)
        yuk = always_redraw(lambda: ax.plot(lambda r: np.exp(-r / lam.get_value()) / r, x_range=[1 / 3, 4, 0.01],
                                            color=YELLOW, stroke_width=4))
        yk = MathTex(r"\frac{e^{-r/R}}{r}", font_size=34, color=YELLOW).move_to(ax.c2p(1.6, 1.6))
        with self.say("Three numbers do most of the work in this course. h bar c, one hundred ninety-seven MeV "
                      "femtometres, converts energies into lengths. The fine-structure constant alpha is one over one "
                      "hundred thirty-seven. And their product, e squared over four pi epsilon zero, one point four "
                      "four MeV femtometres, gives any Coulomb energy in one line."):
            self.play(LaggedStart(*[Write(r) for r in rows], lag_ratio=0.6), run_time=self.t_left(0.9))
        with self.say("An exchanged boson of mass M limits the range of its force to about h bar c over M c squared. "
                      "The massless photon reaches infinitely far. The pion, at one hundred forty MeV, reaches about "
                      "one point four femtometres; the W, at eighty GeV, only a few thousandths of a femtometre."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(coul), FadeIn(cl), Write(rng_eq), run_time=2)
            self.add(yuk)
            self.play(FadeIn(yk), lam.animate.set_value(1.41), run_time=self.t_left(0.6))
            self.play(FadeIn(ex[0]), run_time=1)
            self.play(FadeIn(ex[1]), lam.animate.set_value(0.35), run_time=self.t_left())
        self.clear_all()

        # ---- the standard-model fermions and bosons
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
            MathTex(r"W^\pm\quad 80.4\ \text{GeV}", font_size=38),
            MathTex(r"Z^0\quad 91.2\ \text{GeV}", font_size=38),
            MathTex(r"g\ (\times8)\quad 0", font_size=38),
            MathTex(r"H\quad 125\ \text{GeV}", font_size=38),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([4.6, 0.4, 0])
        bh = Tex("bosons", font_size=28, color=GREY_B).next_to(bos, UP, buff=0.3)
        q_rows = VGroup(*cells[0:6])
        ch_rows = VGroup(*cells[0:9])
        b1 = SurroundingRectangle(q_rows, color=QRED, buff=0.18, corner_radius=0.08)
        b2 = SurroundingRectangle(ch_rows, color=BLUE_C, buff=0.32, corner_radius=0.08)
        b3 = SurroundingRectangle(cells, color=YELLOW, buff=0.46, corner_radius=0.08)
        leg = VGroup(Tex("colour: strong", font_size=30, color=QRED),
                     Tex("electric charge: electromagnetic", font_size=30, color=BLUE_C),
                     Tex("weak charge: weak", font_size=30, color=YELLOW)).arrange(RIGHT, buff=0.6).to_edge(DOWN, buff=0.35)
        with self.say("The building blocks are twelve fermions: six quarks and six leptons, in three generations. "
                      "Quarks carry colour, electric and weak charge. Charged leptons carry electric and weak charge; "
                      "neutrinos only weak charge."):
            self.play(FadeIn(heads), FadeIn(rowl), FadeIn(qh),
                      LaggedStart(*[FadeIn(c, scale=1.3) for c in cells], lag_ratio=0.08), FadeIn(charges),
                      run_time=2.5)
            self.play(Create(b1), FadeIn(leg[0]), run_time=self.t_left(0.33))
            self.play(Create(b2), FadeIn(leg[1]), run_time=self.t_left(0.5))
            self.play(Create(b3), FadeIn(leg[2]), run_time=self.t_left())
        with self.say("The forces are carried by bosons: the photon for the electromagnetic interaction, the W and Z "
                      "for the weak, eight gluons for the strong, plus the Higgs boson. Everything else, hadrons, "
                      "nuclei and atoms, is composite."):
            self.play(FadeIn(bh), LaggedStart(*[FadeIn(b, shift=LEFT * 0.2) for b in bos], lag_ratio=0.4),
                      run_time=self.t_left(0.8))
        self.clear_all()


# =========================================================================== 2
class E5C02Binding(Chapter):
    TITLE = "Binding energy and the mass formula"

    def construct(self):
        self.card(2, "Binding energy", "Bindungsenergie, Massenformel")
        beq = MathTex(r"B(Z,A)=\big[Z\,M(^1\text{H})+(A-Z)\,M_n-M(A,Z)\big]\,c^2", font_size=44).to_edge(UP, buff=0.5)
        # bars: parts vs whole (exaggerated)
        base = -2.6
        parts = Rectangle(width=1.6, height=4.2, stroke_width=2, color=BLUE_C, fill_opacity=0.35)
        parts.move_to([-2.2, base + 2.1, 0])
        whole = Rectangle(width=1.6, height=3.4, stroke_width=2, color=PROT, fill_opacity=0.35)
        whole.move_to([2.2, base + 1.7, 0])
        floor = Line([-4.2, base, 0], [4.2, base, 0], color=GREY_C)
        pl = MathTex(r"Z\,M(^1\text{H})+N\,M_n", font_size=34).next_to(parts, DOWN, buff=0.25)
        wl = MathTex(r"M(A,Z)", font_size=34).next_to(whole, DOWN, buff=0.25)
        gap = DashedLine([-1.4, base + 4.2, 0], [3.4, base + 4.2, 0], color=GREY_B)
        brace = BraceBetweenPoints([3.1, base + 4.2, 0], [3.1, base + 3.4, 0], RIGHT)
        bl = MathTex(r"B/c^2", font_size=36, color=YELLOW).next_to(brace, RIGHT, buff=0.1)
        exs = VGroup(MathTex(r"^4\text{He}:\ B=28.3\ \text{MeV}", font_size=32, color=GREY_A),
                     MathTex(r"^{56}\text{Fe}:\ B=492\ \text{MeV}", font_size=32, color=GREY_A)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).to_corner(DL, buff=0.6).shift(UP * 1.2)
        with self.say("A nucleus weighs less than its parts. The binding energy B is the mass deficit: Z hydrogen "
                      "atoms plus N neutrons, minus the atomic mass, times c squared. Use atomic masses throughout, "
                      "and the electrons cancel. Helium four is bound by twenty-eight MeV, iron fifty-six by almost "
                      "five hundred."):
            self.play(Write(beq), run_time=2.5)
            self.play(Create(floor), GrowFromEdge(parts, DOWN), GrowFromEdge(whole, DOWN), FadeIn(pl), FadeIn(wl),
                      run_time=1.5)
            self.play(Create(gap), GrowFromCenter(brace), FadeIn(bl), run_time=1)
            self.play(FadeIn(exs), run_time=1)
        self.clear_all()

        # ---- B/A built term by term from the Bethe-Weizsaecker formula
        fs = 38
        semf = MathTex(r"B=a_vA", r"-a_sA^{2/3}", r"-a_c\frac{Z^2}{A^{1/3}}", r"-a_a\frac{(N-Z)^2}{4A}",
                       r"-\frac{\delta}{A^{1/2}}", font_size=fs).to_edge(UP, buff=0.3)
        coef = MathTex(r"a_v=15.67,\ a_s=17.23,\ a_c=0.714,\ a_a=93.15,\ \delta=-11.2\,(ee),\,0,\,+11.2\,(oo)\ \ \text{MeV}",
                       font_size=26, color=GREY_B).next_to(semf, DOWN, buff=0.2)
        tcol = [GREEN_C, BLUE_C, RED_C, ORANGE, PURPLE_B]
        ax = Axes(x_range=[0, 250, 50], y_range=[0, 16, 4], x_length=8.4, y_length=4.5,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [50, 100, 150, 200, 250]},
                  y_axis_config={"numbers_to_include": [4, 8, 12, 16]}).move_to([-1.6, -1.25, 0])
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
        with self.say("Divide by A and plot against A. The liquid-drop model, the Bethe-Weizsäcker formula "
                      "(Bethe-Weizsäcker-Massenformel), explains this curve term by term. The volume term: each "
                      "nucleon binds only its neighbours, so B grows like A, fifteen point seven MeV per nucleon."):
            self.play(Write(semf), FadeIn(coef), run_time=2.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=1)
            self.play(Create(curves[0]), FadeIn(tl[0]), semf[0].animate.set_color(tcol[0]), run_time=1.5)
        steps = [("Nucleons at the surface miss neighbours: subtract a term in A to the two thirds.", 1),
                 ("The protons repel each other: the Coulomb term, Z squared over A to the one third.", 2),
                 ("The Pauli principle penalises unequal numbers of protons and neutrons: the asymmetry term, "
                  "N minus Z, squared, over A.", 3)]
        for text, k in steps:
            with self.say(text):
                self.play(ReplacementTransform(curves[k - 1].copy(), curves[k]), curves[k - 1].animate.set_stroke(opacity=0.25),
                          FadeIn(tl[k]), semf[k].animate.set_color(tcol[k]), run_time=self.t_left(0.8))
        with self.say("And pairs of like nucleons bind extra, the pairing term, which separates even from odd nuclei."):
            self.play(FadeIn(tl[4]), semf[4].animate.set_color(tcol[4]), run_time=self.t_left(0.6))
        A_pk = 60
        pk = Dot(ax.c2p(A_pk, f(3)(A_pk)), color=YELLOW, radius=0.08)
        pkl = MathTex(r"\text{Fe, Ni: }8.8", font_size=28, color=YELLOW).next_to(pk, UP, buff=0.15)
        ud = Dot(ax.c2p(238, f(3)(238)), color=YELLOW, radius=0.08)
        udl = MathTex(r"\text{U: }7.6", font_size=28, color=YELLOW).next_to(ud, UP, buff=0.15)
        fus = Arrow(ax.c2p(12, 3.2), ax.c2p(45, 6.5), buff=0, color=TEAL_C, stroke_width=5)
        fusl = Tex("fusion", font_size=30, color=TEAL_C).next_to(fus.get_end(), RIGHT, buff=0.1).shift(DOWN * 0.15)
        fis = Arrow(ax.c2p(235, 5.6), ax.c2p(130, 5.6), buff=0, color=ORANGE, stroke_width=5)
        fisl = Tex("fission", font_size=30, color=ORANGE).next_to(fis, DOWN, buff=0.1)
        with self.say("The result rises steeply, peaks near iron and nickel at about eight point eight MeV per "
                      "nucleon, and falls slowly to seven point six for uranium. That shape is all of nuclear energy: "
                      "fusing light nuclei climbs the curve from the left, splitting heavy ones climbs it from the right."):
            self.play(FadeIn(pk, scale=2), FadeIn(pkl), FadeIn(ud, scale=2), FadeIn(udl), run_time=1.5)
            self.wait(self.t_left(0.45))
            self.play(GrowArrow(fus), FadeIn(fusl), run_time=1)
            self.play(GrowArrow(fis), FadeIn(fisl), run_time=1)
        self.clear_all()

        # ---- saturation and magic numbers: shell model level scheme
        sat = MathTex(r"R=1.21\,A^{1/3}\ \text{fm},\qquad \varrho_N\approx0.17\ \text{nucleons/fm}^3", font_size=38)
        sat.to_edge(UP, buff=0.35)
        ho = {0: -3.1, 1: -2.1, 2: -0.75, 3: 0.75, 4: 2.45}
        so = [("1s_{1/2}", 0, -3.1, 2), ("1p_{3/2}", 1, -2.3, 4), ("1p_{1/2}", 1, -1.9, 2),
              ("1d_{5/2}", 2, -1.15, 6), ("2s_{1/2}", 2, -0.75, 2), ("1d_{3/2}", 2, -0.4, 4),
              ("1f_{7/2}", 3, 0.05, 8), ("2p_{3/2}", 3, 0.85, 4), ("1f_{5/2}", 3, 1.15, 6), ("2p_{1/2}", 3, 1.42, 2),
              ("1g_{9/2}", 4, 1.75, 10)]
        xL, xR = -4.4, 0.6
        hol = VGroup(*[Line([xL - 1.0, y, 0], [xL + 1.0, y, 0], color=GREY_A, stroke_width=4) for y in ho.values()])
        hon = VGroup(*[MathTex(s, font_size=28, color=GREY_B).next_to(hol[i], RIGHT, buff=0.25)
                       for i, s in enumerate(["2", "8", "20", "40", "70"])])
        hoh = Tex("oscillator", font_size=28, color=GREY_B).move_to([xL, -3.65, 0])
        sol = VGroup(*[Line([xR - 1.0, y, 0], [xR + 1.0, y, 0], color=WHITE, stroke_width=4) for _, _, y, _ in so])
        son = VGroup(*[MathTex(s, font_size=24).next_to(sol[i], RIGHT, buff=0.15) for i, (s, _, _, _) in enumerate(so)])
        soh = Tex(r"+ spin--orbit", font_size=28, color=GREY_B).move_to([xR, -3.65, 0])
        conns = VGroup(*[DashedLine([xL + 1.0, ho[n], 0], [xR - 1.0, y, 0], stroke_width=1.2, color=GREY_C)
                         for _, n, y, _ in so])
        magic = VGroup()
        for gap_y, m in [(-2.7, 2), (-1.55, 8), (-0.18, 20), (0.45, 28), (2.1, 50)]:
            magic.add(MathTex(str(m), font_size=36, color=YELLOW).move_to([xR + 2.6, gap_y, 0]))
        gaps = VGroup(*[DashedLine([xR - 1.0, m.get_center()[1], 0], [xR + 2.2, m.get_center()[1], 0],
                                   color=YELLOW, stroke_width=1.5, stroke_opacity=0.6) for m in magic])
        mn = MathTex(r"2,\ 8,\ 20,\ 28,\ 50,\ 82,\ 126", font_size=40, color=YELLOW).move_to([5.0, 1.0, 0])
        mnl = Tex("magic numbers", font_size=30, color=YELLOW).next_to(mn, UP, buff=0.2)
        occ = MathTex(r"n\ell_j:\ 2j+1\ \text{nucleons}", font_size=32).move_to([5.0, -0.4, 0])
        par = MathTex(r"P=(-1)^\ell", font_size=32).next_to(occ, DOWN, buff=0.3)
        with self.say("Because B grows like A, the nuclear force saturates and every nucleus has the same density: "
                      "the radius grows like A to the one third, R equals one point two one A to the one third "
                      "femtometres, with about zero point one seven nucleons per cubic femtometre."):
            self.play(Write(sat), run_time=self.t_left(0.6))
        with self.say("What the drop cannot explain are the magic numbers (magische Zahlen): two, eight, twenty, "
                      "twenty-eight, fifty, eighty-two and one hundred twenty-six. Nuclei with these proton or neutron "
                      "numbers are extra stable. The shell model explains them. Nucleons move in a common mean "
                      "potential, which alone would give shells closing at two, eight, twenty, forty and seventy."):
            self.play(FadeIn(mnl), Write(mn), run_time=2)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(hoh), LaggedStart(*[Create(l) for l in hol], lag_ratio=0.2), FadeIn(hon),
                      run_time=self.t_left(0.9))
        with self.say("But a strong spin-orbit force pulls each level with j equal to l plus one half far down, into "
                      "the gap below. Each level holds two j plus one nucleons, and the gaps now fall at twenty-eight "
                      "and fifty, exactly as observed."):
            self.play(FadeIn(soh), Create(conns), LaggedStart(*[Create(l) for l in sol], lag_ratio=0.1), FadeIn(son),
                      run_time=self.t_left(0.55))
            self.play(FadeIn(magic), Create(gaps), FadeIn(occ), FadeIn(par), run_time=self.t_left())
        self.clear_all()


# =========================================================================== 3
class E5C03Decay(Chapter):
    TITLE = "Radioactive decay"

    def construct(self):
        self.card(3, "Radioactive decay", "Radioaktiver Zerfall")
        ax = Axes(x_range=[0, 5, 1], y_range=[0, 1.05, 0.25], x_length=7, y_length=4.4,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [1, 2, 3, 4, 5]}).move_to([-2.8, -0.6, 0])
        xl = MathTex(r"t/t_{1/2}", font_size=30).next_to(ax.x_axis, DOWN, buff=0.45).align_to(ax.x_axis, RIGHT)
        yl = MathTex(r"N/N_0", font_size=30).next_to(ax.y_axis, UP, buff=0.12)
        curve = ax.plot(lambda t: 0.5 ** t, x_range=[0, 5, 0.01], color=YELLOW, stroke_width=4)
        halves = VGroup()
        for k in (1, 2, 3):
            y = 0.5 ** k
            halves.add(VGroup(DashedLine(ax.c2p(0, y), ax.c2p(k, y), color=GREY_B, stroke_width=1.5),
                              DashedLine(ax.c2p(k, 0), ax.c2p(k, y), color=GREY_B, stroke_width=1.5),
                              Dot(ax.c2p(k, y), color=YELLOW, radius=0.07),
                              MathTex(rf"\tfrac{{1}}{{{2 ** k}}}", font_size=28).next_to(ax.c2p(k, y), UR, buff=0.08)))
        law = VGroup(MathTex(r"N(t)=N_0\,e^{-\lambda t}", font_size=42),
                     MathTex(r"\tau=\frac1\lambda,\qquad t_{1/2}=\frac{\ln2}{\lambda}", font_size=40),
                     MathTex(r"\mathcal A=-\frac{\mathrm dN}{\mathrm dt}=\lambda N", font_size=40),
                     Tex(r"$1$ Bq $=1$ decay/s", font_size=30, color=GREY_B)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([4.2, 1.2, 0])
        c14 = VGroup(Tex(r"$^{14}$C: $t_{1/2}=5730$ a", font_size=32, color=TEAL_C),
                     MathTex(r"t=\frac{t_{1/2}}{\ln2}\,\ln\frac{\mathcal A_0}{\mathcal A(t)}", font_size=38, color=TEAL_C)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(law, DOWN, buff=0.5).align_to(law, LEFT)
        with self.say("Unstable nuclei decay at random, each with the same probability per unit time, lambda. "
                      "The number left falls exponentially: N of t equals N zero e to the minus lambda t. "
                      "The mean lifetime is one over lambda, and the half-life is l n two over lambda. The activity "
                      "(Aktivität), the number of decays per second, measured in becquerel, is lambda N."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Write(law[0]), run_time=2)
            self.play(Create(curve), run_time=2)
            self.play(LaggedStart(*[FadeIn(h) for h in halves], lag_ratio=0.5), Write(law[1]), run_time=2.5)
            self.play(Write(law[2]), FadeIn(law[3]), run_time=self.t_left())
        with self.say("Carbon fourteen, with a half-life of five thousand seven hundred thirty years, dates wood and "
                      "bone: the age is the mean lifetime times the logarithm of the initial over the present activity."):
            self.play(FadeIn(c14, shift=UP * 0.2), run_time=self.t_left(0.6))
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
        ax2 = Axes(x_range=[0, 12, 2], y_range=[0, 1.05, 0.5], x_length=8.5, y_length=3.6,
                   axis_config={"include_ticks": False}).move_to([-1.6, -1.7, 0])
        tx = MathTex("t", font_size=30).next_to(ax2.x_axis, RIGHT, buff=0.1)
        cs = [ax2.plot(fn, x_range=[0, 12, 0.02], color=c, stroke_width=4) for fn, c in zip((n1, n2, n3), (BLUE_C, YELLOW, GREEN_C))]
        T = ValueTracker(0.0)
        sweep = always_redraw(lambda: DashedLine(ax2.c2p(T.get_value(), 0), ax2.c2p(T.get_value(), 1.05),
                                                 color=GREY_B, stroke_width=1.5))
        dots = always_redraw(lambda: VGroup(*[Dot(ax2.c2p(T.get_value(), fn(T.get_value())), color=c, radius=0.08)
                                              for fn, c in zip((n1, n2, n3), (BLUE_C, YELLOW, GREEN_C))]))
        labs = VGroup(MathTex("N_1", font_size=32, color=BLUE_C).next_to(ax2.c2p(11, n1(11)), UP, buff=0.12),
                      MathTex("N_2", font_size=32, color=YELLOW).next_to(ax2.c2p(3.3, n2(1.55)), UP, buff=0.12),
                      MathTex("N_3", font_size=32, color=GREEN_C).next_to(ax2.c2p(11, n3(11)), DOWN, buff=0.12))
        sec = VGroup(MathTex(r"\lambda_1N_1=\lambda_2N_2=\dots", font_size=36, color=TEAL_C),
                     MathTex(r"N_i\propto t_{1/2,i}", font_size=36, color=TEAL_C)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([5.0, -1.4, 0])
        secl = Tex(r"secular\\equilibrium", font_size=28, color=TEAL_C).next_to(sec, UP, buff=0.3)
        with self.say("Often the daughter is radioactive too. In a chain from one to two to three, the daughter is fed "
                      "at the rate lambda one N one and decays at lambda two N two. Solving these rate equations gives "
                      "N two of t equals N one zero, times lambda one over lambda two minus lambda one, times the "
                      "difference of two exponentials. The daughter grows, peaks and dies away, while the stable end "
                      "product collects everything."):
            self.play(FadeIn(boxes), GrowArrow(arrs[0]), GrowArrow(arrs[1]), FadeIn(arl), run_time=1.5)
            self.play(Write(rate), run_time=1.5)
            self.play(Write(sol), run_time=2.5)
            self.play(Create(ax2), FadeIn(tx), run_time=0.8)
            self.add(sweep, dots)
            self.play(Create(cs[0]), Create(cs[1]), Create(cs[2]), T.animate.set_value(12),
                      run_time=self.t_left(0.85), rate_func=linear)
            self.play(FadeIn(labs), run_time=0.6)
        with self.say("If the parent lives much longer than all its daughters, the chain settles into secular "
                      "equilibrium (säkulares Gleichgewicht): all activities are equal, and each member's abundance is "
                      "proportional to its half-life. That is why radon, deep in the uranium series, is always around."):
            self.play(FadeIn(secl), Write(sec), run_time=self.t_left(0.6))
        self.clear_all()

        # ---- alpha decay: tunnelling through the Coulomb barrier
        k = 2 * 90 * ALPHA * HC        # 2(Z-2) alpha hbar c for Z = 92, MeV fm
        Rn, V0 = 7.5, -30.0
        ax3 = Axes(x_range=[0, 80, 20], y_range=[-32, 40, 10], x_length=8.2, y_length=5.2,
                   axis_config={"include_ticks": False}).move_to([-2.4, -0.7, 0])
        rx = MathTex(r"r", font_size=32).next_to(ax3.c2p(80, 0), DOWN, buff=0.15)
        vy = MathTex(r"V(r)", font_size=32).next_to(ax3.y_axis, UP, buff=0.1)
        rs = np.linspace(Rn, 80, 300)
        pot = VMobject(color=WHITE, stroke_width=4).set_points_as_corners(
            [ax3.c2p(0, V0), ax3.c2p(Rn, V0), ax3.c2p(Rn, k / Rn)] + [ax3.c2p(r, k / r) for r in rs])
        vc = MathTex(r"V_C=\frac{2(Z-2)\,\alpha\hbar c}{r}", font_size=34).move_to(ax3.c2p(36, 24))
        E = ValueTracker(4.27)
        decay_len = 12.0

        def psi():
            e = E.get_value()
            r1 = k / e
            amp = 4.0
            pts = []
            for r in np.linspace(0.2, 80, 700):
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
        gam = VGroup(MathTex(r"\lambda=w\,\frac{v_0}{2R}\,e^{-2G}", font_size=38),
                     MathTex(r"G\approx\frac{2\pi(Z-2)\,\alpha}{\beta}\ \propto\ \frac{Z}{\sqrt E}", font_size=38)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([4.4, 2.3, 0])
        gn = VGroup(Tex(r"$^{238}$U: $E_\alpha=4.2$ MeV,\\ $t_{1/2}=4.5\cdot10^9$ a", font_size=30, color=GREY_A),
                    Tex(r"$^{212}$Po: $E_\alpha=8.8$ MeV,\\ $t_{1/2}=0.3\ \mu$s", font_size=30, color=GREY_A)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([4.6, -1.1, 0])
        gnl = Tex(r"Geiger--Nuttall: $\times2$ in $E$, $10^{24}$ in $t_{1/2}$", font_size=30, color=YELLOW).to_edge(DOWN, buff=0.25)
        schem = Tex("(schematic)", font_size=24, color=GREY_C).next_to(ax3.c2p(0, -32), UR, buff=0.1).shift(RIGHT * 0.3)
        with self.say("Heavy nuclei also emit alpha particles. The alpha is preformed inside the nucleus but trapped "
                      "behind the Coulomb barrier, far higher than its energy. It escapes by tunnelling, with probability "
                      "e to the minus two G, where the Gamow factor G grows like Z over the square root of E."):
            self.play(Create(ax3), FadeIn(rx), FadeIn(vy), Create(pot), FadeIn(vc), run_time=2)
            self.add(bar, eline, elab)
            self.play(FadeIn(bar), Create(wav), FadeIn(schem), run_time=1.5)
            self.play(Write(gam), run_time=self.t_left())
        with self.say("Because G sits in an exponent, small differences in energy matter enormously. Uranium two "
                      "thirty-eight emits at four point two MeV and has a half-life of four and a half billion years. "
                      "Polonium two twelve emits at eight point eight MeV and lasts a third of a microsecond. Twice the "
                      "energy, twenty-four orders of magnitude in lifetime: the Geiger-Nuttall rule."):
            self.play(FadeIn(gn[0]), run_time=1)
            self.wait(self.t_left(0.25))
            self.play(E.animate.set_value(8.78), run_time=self.t_left(0.45))
            self.play(FadeIn(gn[1]), run_time=1)
            self.play(FadeIn(gnl), run_time=self.t_left())
        self.clear_all()


# =========================================================================== 4
class E5C04Beta(Chapter):
    TITLE = "Beta decay and stability"

    def construct(self):
        self.card(4, "Beta decay and stability", "Betazerfall und Stabilität")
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
            ax = Axes(x_range=[zs[0] - 0.6, zs[-1] + 0.6, 1], y_range=[0, 10, 2], x_length=5.4, y_length=3.9,
                      axis_config={"include_ticks": False}).move_to(center)
            xt = VGroup(*[MathTex(str(z), font_size=24, color=GREY_B).next_to(ax.c2p(z, 0), DOWN, buff=0.12) for z in zs])
            xl = MathTex("Z", font_size=28).next_to(ax.x_axis, RIGHT, buff=0.1)
            yl = MathTex(r"M\ (\text{MeV})", font_size=26).next_to(ax.y_axis, UP, buff=0.08)
            tt = MathTex(title, font_size=34).next_to(ax, UP, buff=0.05).shift(RIGHT * 1.2)
            curves = VGroup()
            if A % 2:
                curves.add(ax.plot(lambda z: m_rel(A, z) - m0, x_range=[zs[0] - 0.4, zs[-1] + 0.4, 0.02],
                                   color=GREY_B, stroke_width=2))
            else:
                for s, c in ((-1, GREEN_C), (1, PURPLE_B)):
                    base = lambda z: -0.782 * z - b_semf(A, z, pairing=False) - m0
                    curves.add(ax.plot(lambda z, s=s: base(z) + s * DP / A ** 0.5, x_range=[zs[0] - 0.4, zs[-1] + 0.4, 0.02],
                                       color=c, stroke_width=2))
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

        pa = panel(101, list(range(41, 48)), [-3.4, -1.45, 0], r"A=101\ \text{(odd)}")
        pb = panel(104, list(range(42, 49)), [3.4, -1.45, 0], r"A=104\ \text{(even)}")
        with self.say("Which isobar is stable? At fixed A the mass formula is a parabola in Z. On the neutron-rich "
                      "side, nuclei slide down by beta minus decay: a neutron turns into a proton, an electron and an "
                      "antineutrino. On the proton-rich side, beta plus decay or electron capture lowers Z. With atomic "
                      "masses the conditions are simple. Beta minus needs M of A, Z above M of A, Z plus one. "
                      "Electron capture needs M of A, Z above M of A, Z minus one, and beta plus needs two electron "
                      "masses more."):
            self.play(FadeIn(pa[0]), Create(pa[1]), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(d, scale=1.5) for d in pa[2]], lag_ratio=0.15), run_time=1.5)
            self.play(LaggedStart(*[GrowArrow(a) for a in pa[3]], lag_ratio=0.2), FadeIn(react), run_time=2.5)
            self.wait(self.t_left(0.3))
            self.play(LaggedStart(*[FadeIn(c) for c in cond], lag_ratio=0.5), run_time=self.t_left())
        with self.say("For odd A there is one parabola and exactly one stable isobar. For even A the pairing term "
                      "splits it in two, even-even below odd-odd. So two, sometimes three even-even isobars can be "
                      "stable, and odd-odd nuclei almost never are."):
            self.play(FadeIn(pb[0]), Create(pb[1]), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(d, scale=1.5) for d in pb[2]], lag_ratio=0.15), run_time=1.5)
            self.play(LaggedStart(*[GrowArrow(a) for a in pb[3]], lag_ratio=0.2), run_time=self.t_left())
        self.clear_all()

        # ---- beta spectrum of tritium vs. mono-energetic EC neutrino
        me = 0.511
        Q = 0.01863
        E0 = Q + me

        def spec(T):
            E = T + me
            p = np.sqrt(max(E ** 2 - me ** 2, 0))
            return p * E * max(E0 - E, 0) ** 2

        Ts = np.linspace(0, Q, 400)
        smax = max(spec(t) for t in Ts)
        ax = Axes(x_range=[0, 20, 5], y_range=[0, 1.1, 0.5], x_length=7.2, y_length=3.8,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [5, 10, 15, 20]}).move_to([-2.6, -1.3, 0])
        xl = MathTex(r"T_e\ (\text{keV})", font_size=28).next_to(ax.x_axis, DOWN, buff=0.45).align_to(ax.x_axis, RIGHT)
        yl = MathTex(r"\mathrm dN/\mathrm dE_e", font_size=28).next_to(ax.y_axis, UP, buff=0.1)
        sp = ax.plot(lambda t: spec(t / 1000) / smax, x_range=[0, 18.63, 0.02], color=YELLOW, stroke_width=4)
        area = ax.get_area(sp, x_range=[0, 18.63], color=YELLOW, opacity=0.2)
        e0m = DashedLine(ax.c2p(18.63, 0), ax.c2p(18.63, 0.6), color=GREY_B)
        e0l = MathTex(r"E_0=18.6\ \text{keV}", font_size=28).next_to(ax.c2p(18.63, 0.6), UP, buff=0.1)
        tri = MathTex(r"^3\text{H}\to{}^3\text{He}+e^-+\bar\nu_e", font_size=36).to_edge(UP, buff=0.4).shift(LEFT * 2.6)
        form = MathTex(r"\frac{\mathrm dN}{\mathrm dE_e}\propto p_eE_e\,(E_0-E_e)^2", font_size=40).next_to(tri, DOWN, buff=0.35)
        qb = MathTex(r"Q_{\beta^-}=0.782\ \text{MeV}-\big[B(A,Z)-B(A,Z+1)\big]", font_size=30, color=GREY_A)
        qb.next_to(form, DOWN, buff=0.3)
        ax2 = Axes(x_range=[0, 1000, 500], y_range=[0, 1.1, 0.5], x_length=3.6, y_length=3.0,
                   axis_config={"include_ticks": False}).move_to([4.6, -1.6, 0])
        line = Line(ax2.c2p(862, 0), ax2.c2p(862, 1.0), color=TEAL_C, stroke_width=6)
        x2 = MathTex(r"E_\nu", font_size=28).next_to(ax2.x_axis, DOWN, buff=0.15).align_to(ax2.x_axis, RIGHT)
        l2 = Tex(r"$e^-+{}^7$Be$\to{}^7$Li$+\nu_e$", font_size=28, color=TEAL_C).next_to(ax2, UP, buff=0.35)
        l3 = MathTex(r"862\ \text{keV}", font_size=26, color=TEAL_C).next_to(ax2.c2p(862, 1.0), LEFT, buff=0.12)
        l4 = Tex("two bodies: one line", font_size=28, color=GREY_B).next_to(l2, UP, buff=0.2)
        with self.say("Beta decay is a three-body decay. Electron and neutrino share the energy, so the electron "
                      "spectrum is continuous: d N by d E is proportional to p E, times E zero minus E, squared, the "
                      "phase space of electron and neutrino. Tritium is the classic case. Its endpoint, eighteen point "
                      "six keV, is the neutron-proton mass difference minus the difference in binding energies."):
            self.play(FadeIn(tri), Write(form), run_time=2.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=1)
            self.play(Create(sp), FadeIn(area), run_time=2.5)
            self.play(Create(e0m), FadeIn(e0l), Write(qb), run_time=self.t_left())
        with self.say("Electron capture leaves only two bodies in the final state, so its neutrino is mono-energetic: "
                      "for beryllium seven, eight hundred sixty-two keV."):
            self.play(FadeIn(l4), FadeIn(l2), Create(ax2), FadeIn(x2), run_time=1.2)
            self.play(GrowFromEdge(line, DOWN), FadeIn(l3), run_time=self.t_left())
        self.clear_all()

        # ---- Kurie plot near the endpoint
        ax3 = Axes(x_range=[-10, 1, 2], y_range=[0, 10, 2], x_length=8, y_length=4.6,
                   axis_config={"include_ticks": False}).move_to([-1.4, -0.9, 0])
        x3 = MathTex(r"E_e-E_0\ (\text{eV})", font_size=28).next_to(ax3.x_axis, DOWN, buff=0.2).align_to(ax3.x_axis, RIGHT)
        y3 = MathTex(r"K(E_e)", font_size=28).next_to(ax3.y_axis, UP, buff=0.1)
        t0 = VGroup(*[MathTex(s, font_size=24, color=GREY_B).next_to(ax3.c2p(v, 0), DOWN, buff=0.12)
                      for v, s in ((-10, "-10"), (-5, "-5"), (0, "0"))])
        k0 = ax3.plot(lambda x: -x, x_range=[-10, 0, 0.01], color=GREY_A, stroke_width=3)
        k0l = MathTex(r"m_\nu=0", font_size=28, color=GREY_A).next_to(ax3.c2p(-6.5, 6.5), UP, buff=0.1).shift(LEFT * 0.2)
        m = 2.0
        km = ax3.plot(lambda x: np.sqrt(max(-x * np.sqrt(max(x * x - m * m, 0)), 0)), x_range=[-10, -m, 0.002],
                      color=YELLOW, stroke_width=4)
        kml = MathTex(r"m_\nu c^2=2\ \text{eV}", font_size=28, color=YELLOW).next_to(ax3.c2p(-4.5, 3.9), DR, buff=0.1)
        sh = DoubleArrow(ax3.c2p(-m, 0.5), ax3.c2p(0, 0.5), buff=0, color=YELLOW, tip_length=0.15, stroke_width=3)
        shl = MathTex(r"m_\nu c^2", font_size=26, color=YELLOW).next_to(sh, UP, buff=0.1)
        kf = MathTex(r"K\propto\sqrt{(E_0-E_e)\sqrt{(E_0-E_e)^2-m_\nu^2c^4}}", font_size=36).to_edge(UP, buff=0.4)
        res = Tex(r"KATRIN (tritium): $m_\nu<0.45$ eV$/c^2$", font_size=32, color=TEAL_C).move_to([4.3, 1.4, 0])
        with self.say("Near the endpoint the neutrino carries almost no energy, and that is where its mass shows. "
                      "In a Kurie plot the spectrum becomes a straight line that ends at E zero. A neutrino mass moves "
                      "the end down by m nu c squared and bends the line. The tritium experiments, most recently "
                      "KATRIN, find the neutrino mass below half an electronvolt."):
            self.play(Write(kf), Create(ax3), FadeIn(x3), FadeIn(y3), FadeIn(t0), run_time=2.5)
            self.play(Create(k0), FadeIn(k0l), run_time=1.5)
            self.play(Create(km), FadeIn(kml), run_time=2)
            self.play(GrowFromCenter(sh), FadeIn(shl), run_time=1)
            self.play(FadeIn(res), run_time=self.t_left())
        self.clear_all()


# =========================================================================== 5
class E5C05Scattering(Chapter):
    TITLE = "Cross sections and kinematics"

    def construct(self):
        self.card(5, "Cross sections and kinematics", "Wirkungsquerschnitt und Kinematik")
        # ---- target seen by the beam: discs of area sigma, random hits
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
        tl = Tex(r"target: $N_b$ particles,\\ seen along the beam", font_size=28, color=GREY_B).next_to(sq, DOWN, buff=0.2)
        eqs = VGroup(MathTex(r"\dot N=\Phi_a\,N_b\,\sigma", font_size=46),
                     MathTex(r"\mathcal L=\Phi_aN_b,\qquad \dot N=\mathcal L\,\sigma", font_size=42),
                     MathTex(r"1\ \text{b}=10^{-28}\ \text{m}^2=100\ \text{fm}^2", font_size=36, color=GREY_A),
                     MathTex(r"\sigma_{pp}\approx40\ \text{mb},\qquad \sigma_{\nu p}\sim10^{-14}\ \text{b}", font_size=36, color=GREY_A),
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([3.4, 0.9, 0])
        coll = MathTex(r"\mathcal L=\frac{N_aN_b\,j\,v/U}{4\pi\sigma_x\sigma_y}", font_size=42, color=YELLOW)
        coll.next_to(eqs, DOWN, buff=0.55).align_to(eqs, LEFT)
        with self.say("How do we look inside a nucleus? By scattering. The cross section (Wirkungsquerschnitt) is the "
                      "effective area that one target particle presents to the beam. Picture a thin target with N b "
                      "particles, each a disc of area sigma, under a beam of flux Phi a, particles per area and time. "
                      "The fraction of the beam that hits a disc gives the reaction rate: Phi a times N b times sigma."):
            self.play(FadeIn(sq), FadeIn(tl), run_time=1)
            self.play(LaggedStart(*[GrowFromCenter(d) for d in discs], lag_ratio=0.08), FadeIn(sl), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(d, scale=3) for d in hd], lag_ratio=0.04), run_time=self.t_left(0.7))
            self.play(Write(eqs[0]), run_time=self.t_left())
        with self.say("Phi a times N b is the luminosity, so the rate is luminosity times cross section. Cross sections "
                      "are measured in barn, ten to the minus twenty-eight square metres. Two protons collide with "
                      "about forty millibarn; a neutrino of a few GeV on a proton, with only some ten to the minus "
                      "fourteen barn."):
            self.play(Write(eqs[1]), run_time=2)
            self.play(FadeIn(eqs[2]), run_time=1)
            self.play(FadeIn(eqs[3]), run_time=self.t_left())
        with self.say("In a collider the target is the other bunch. The luminosity is N a times N b times j v over U, "
                      "the crossing frequency of j bunches in a ring of circumference U, over the overlap area, four "
                      "pi sigma x sigma y."):
            self.play(Write(coll), run_time=self.t_left(0.7))
        self.clear_all()

        # ---- differential cross section: detector covering delta Omega
        T = np.array([-2.2, -0.6, 0])
        beam = Arrow([-6.8, -0.6, 0], T + LEFT * 0.2, buff=0, color=YELLOW, stroke_width=5)
        bl = Tex("beam", font_size=28, color=YELLOW).next_to(beam, UP, buff=0.1).shift(LEFT * 1.5)
        tgt = Dot(T, radius=0.12, color=BLUE_C)
        th = 50 * DEGREES
        rD = 3.6
        u = np.array([np.cos(th), np.sin(th), 0])
        n = np.array([-np.sin(th), np.cos(th), 0])
        det = Line(T + rD * u - 0.45 * n, T + rD * u + 0.45 * n, color=GREEN_C, stroke_width=10)
        cone = VGroup(DashedLine(T, T + rD * u - 0.45 * n), DashedLine(T, T + rD * u + 0.45 * n)).set_stroke(GREEN_C, 1.5)
        axl = DashedLine(T, T + RIGHT * 4.0, color=GREY_C)
        arc = Arc(radius=1.0, start_angle=0, angle=th, arc_center=T, color=WHITE)
        thl = MathTex(r"\theta", font_size=32).move_to(T + 1.35 * np.array([np.cos(th / 2), np.sin(th / 2), 0]))
        dl = MathTex(r"A_D", font_size=30, color=GREEN_C).next_to(det.get_end(), UR, buff=0.08)
        rl = MathTex(r"r", font_size=30).move_to(T + 0.55 * rD * u + 0.35 * n)
        rng = np.random.default_rng(2)
        angs = []
        while len(angs) < 70:
            a = rng.uniform(0.15, PI)
            if rng.random() < (0.12 / np.sin(a / 2)) ** 2 and rng.random() < 1:
                angs.append(a * rng.choice([-1, 1]))
        rays = VGroup(*[Line(T, T + 2.6 * np.array([np.cos(a), np.sin(a), 0]), stroke_width=1.5, color=GREY_B,
                             stroke_opacity=0.7) for a in angs])
        deq = VGroup(MathTex(r"\dot N=\mathcal L\,\frac{\mathrm d\sigma}{\mathrm d\Omega}\,\Delta\Omega", font_size=44),
                     MathTex(r"\Delta\Omega=\frac{A_D}{r^2}", font_size=40),
                     MathTex(r"\sigma=\int\frac{\mathrm d\sigma}{\mathrm d\Omega}\,\mathrm d\Omega", font_size=40)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to([4.5, 1.2, 0])
        with self.say("A real detector covers only a small solid angle, delta Omega equals A D over r squared, in the "
                      "direction theta. It counts the luminosity times d sigma by d Omega times delta Omega. The angular "
                      "distribution is where the physics is; integrating it over all angles gives back the total cross "
                      "section."):
            self.play(GrowArrow(beam), FadeIn(bl), FadeIn(tgt), Create(axl), run_time=1)
            self.play(LaggedStart(*[Create(r) for r in rays], lag_ratio=0.02), run_time=1.5)
            self.play(Create(det), Create(cone), Create(arc), FadeIn(thl), FadeIn(dl), FadeIn(rl), run_time=1.5)
            self.play(Write(deq[0]), run_time=1.5)
            self.play(Write(deq[1]), run_time=1)
            self.play(Write(deq[2]), run_time=self.t_left())
        self.clear_all()

        # ---- kinematics: invariant mass, fixed target vs collider
        inv = VGroup(MathTex(r"E^2-\mathbf p^2c^2=m^2c^4", font_size=42),
                     MathTex(r"s=\big(p_a+p_b\big)^2c^2", font_size=42)).arrange(RIGHT, buff=1.0).to_edge(UP, buff=0.35)
        ax = Axes(x_range=[0, 1000, 250], y_range=[0, 2000, 500], x_length=6.4, y_length=4.4,
                  axis_config={"include_ticks": True, "font_size": 22},
                  x_axis_config={"numbers_to_include": [250, 500, 750, 1000]},
                  y_axis_config={"numbers_to_include": [500, 1000, 1500, 2000]}).move_to([-2.6, -1.1, 0])
        xl = MathTex(r"E\ (\text{GeV})", font_size=28).next_to(ax.x_axis, DOWN, buff=0.45).align_to(ax.x_axis, RIGHT)
        yl = MathTex(r"\sqrt s\ (\text{GeV})", font_size=28).next_to(ax.y_axis, UP, buff=0.1)
        mp = 0.93827
        col = ax.plot(lambda E: 2 * E, x_range=[0, 1000, 5], color=YELLOW, stroke_width=4)
        fix = ax.plot(lambda E: np.sqrt(2 * E * mp + 2 * mp ** 2), x_range=[0, 1000, 2], color=TEAL_C, stroke_width=4)
        coll = MathTex(r"\text{collider: }2\sqrt{E_aE_b}", font_size=30, color=YELLOW).next_to(ax.c2p(560, 1400), LEFT, buff=0.1)
        fixl = MathTex(r"\text{fixed target: }\sqrt{2E_am_bc^2}", font_size=30, color=TEAL_C).next_to(ax.c2p(1000, 43), UP, buff=0.2).shift(LEFT * 1.6)
        hera = VGroup(Tex("HERA:", font_size=32, color=GREY_A),
                      MathTex(r"27.5\ \text{GeV}\ e\ \text{on}\ 920\ \text{GeV}\ p", font_size=32),
                      MathTex(r"\sqrt s=2\sqrt{E_eE_p}=318\ \text{GeV}", font_size=34, color=YELLOW),
                      MathTex(r"\text{fixed target: }E_e=\frac{s}{2m_pc^2}=54\ \text{TeV}", font_size=34, color=TEAL_C)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([4.0, -0.8, 0])
        with self.say("To make new particles you need energy in the centre-of-mass frame. Every particle obeys E "
                      "squared minus p squared c squared equals m squared c to the fourth, and the invariant that "
                      "counts is s, the square of the total four-momentum. On a fixed target, the square root of s grows "
                      "only like the square root of the beam energy. In a collider it grows like the beam energy itself."):
            self.play(Write(inv), run_time=2.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=1)
            self.play(Create(fix), FadeIn(fixl), run_time=1.5)
            self.play(Create(col), FadeIn(coll), run_time=self.t_left())
        with self.say("HERA collided twenty-seven and a half GeV electrons with nine hundred twenty GeV protons: "
                      "a centre-of-mass energy of three hundred eighteen GeV. To reach that on a proton at rest, you "
                      "would need electrons of fifty-four TeV."):
            self.play(LaggedStart(*[FadeIn(h, shift=UP * 0.15) for h in hera], lag_ratio=0.5), run_time=self.t_left(0.9))
        self.clear_all()
