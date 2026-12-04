"""E5 Kern- und Teilchenphysik in 20 minutes, chapters 6-10 and summary (Rutherford
scattering and form factors, quarks and colour, weak interaction, fission/fusion/Sun,
particles in matter and detectors)."""
from scipy.integrate import solve_ivp

from e3_overview_common import *
from e5_overview_a import ALPHA, HC, QBLUE, QGREEN, QRED, PROT, fline, wavy


# =========================================================================== 6
def coulomb_orbit(b, D, start=4.0, rmax=4.2):
    """Repulsive Coulomb trajectory (m = 1, v0 = 1, k = D/2) for impact parameter b."""
    k = D / 2

    def rhs(t, s):
        x, y, vx, vy = s
        r3 = (x * x + y * y) ** 1.5
        return [vx, vy, k * x / r3, k * y / r3]

    def out(t, s):
        return np.hypot(s[0], s[1]) - rmax if t > 1 else 1.0
    out.terminal = True
    sol = solve_ivp(rhs, [0, 40], [-start, b, 1.0, 0.0], events=out, max_step=0.02, rtol=1e-8, atol=1e-10)
    return sol.y[0], sol.y[1]


class E5C06Rutherford(Chapter):
    TITLE = "Rutherford scattering and form factors"

    def construct(self):
        self.card(6, "Rutherford scattering and form factors", "Rutherford-Streuung, Formfaktoren")
        N0 = np.array([-3.0, -0.5, 0])
        D = 0.55
        nuc = Dot(N0, radius=0.13, color=PROT)
        bs = [0.0, 0.12, 0.25, 0.42, 0.65, 1.0, 1.5, 2.2, -0.12, -0.25, -0.42, -0.65, -1.0, -1.5, -2.2]
        paths = VGroup()
        for b in bs:
            xs, ys = coulomb_orbit(b, D, start=3.6, rmax=3.6)
            pts = [N0 + np.array([x, y, 0]) for x, y in zip(xs[::3], ys[::3])]
            col = interpolate_color(YELLOW, TEAL_C, min(abs(b) / 2.2, 1))
            paths.add(VMobject(stroke_width=2.2, color=col).set_points_smoothly(pts))
        dmin = DashedVMobject(Circle(radius=D, color=GREY_B, stroke_width=1.5).move_to(N0), num_dashes=24)
        axl = DashedLine(N0 + LEFT * 3.6, N0 + RIGHT * 3.6, color=GREY_D, stroke_width=1.5)
        bsel = 0.42
        bb = DoubleArrow(N0 + LEFT * 3.2, N0 + LEFT * 3.2 + UP * bsel, buff=0, color=WHITE, tip_length=0.12,
                         stroke_width=2.5)
        bl = MathTex("b", font_size=30).next_to(bb, LEFT, buff=0.1)
        eqs = VGroup(
            MathTex(r"b=\frac{zZe^2}{8\pi\varepsilon_0E_\text{kin}}\cot\frac\theta2", font_size=36),
            MathTex(r"\sigma(>\theta)=\pi\,b(\theta)^2", font_size=36),
            MathTex(r"\frac{\mathrm d\sigma}{\mathrm d\Omega}=\Big(\frac{zZ\alpha\hbar c}{4E_\text{kin}}\Big)^2\frac{1}{\sin^4\frac\theta2}",
                    font_size=38, color=YELLOW),
            MathTex(r"r_\text{min}(180^\circ)=D=\frac{zZ\alpha\hbar c}{E_\text{kin}}", font_size=34),
            Tex(r"5 MeV $\alpha$ on Au: $D=45$ fm $\gg R_\text{Au}=7$ fm", font_size=30, color=GREY_A),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([3.75, 0.0, 0])
        eqs.scale_to_fit_width(min(eqs.width, 6.4))
        with self.say("Rutherford sent alpha particles onto a gold foil. In the Coulomb field of a nucleus each alpha "
                      "follows a hyperbola. The smaller the impact parameter b, the larger the scattering angle: b equals "
                      "z Z e squared over eight pi epsilon zero E kin, times the cotangent of theta over two. Every alpha "
                      "with an impact parameter below b of theta ends up beyond theta, so that cross section is simply "
                      "pi b squared."):
            self.play(FadeIn(nuc), Create(axl), run_time=0.8)
            self.play(LaggedStart(*[Create(p) for p in paths], lag_ratio=0.12), run_time=4)
            self.play(GrowFromCenter(bb), FadeIn(bl), Write(eqs[0]), run_time=2)
            self.play(Write(eqs[1]), run_time=self.t_left())
        with self.say("Differentiating gives Rutherford's formula: d sigma by d Omega equals z Z alpha h bar c over four "
                      "E kin, squared, over sine to the fourth of theta over two. A head-on five MeV alpha turns around "
                      "forty-five femtometres from a gold nucleus, far outside its seven femtometre radius. Rutherford saw "
                      "pure Coulomb scattering off a point."):
            self.play(Write(eqs[2]), run_time=2.5)
            self.play(Create(dmin), Write(eqs[3]), run_time=2)
            self.play(FadeIn(eqs[4]), run_time=self.t_left())
        self.clear_all()

        # ---- electrons: Mott and the form factor
        mott = MathTex(r"\Big(\frac{\mathrm d\sigma}{\mathrm d\Omega}\Big)^*_\text{Mott}=\Big(\frac{\mathrm d\sigma}{\mathrm d\Omega}\Big)_\text{Ruth}\cos^2\frac\theta2",
                       font_size=40).to_edge(UP, buff=0.4)
        P0 = np.array([-3.2, 0.1, 0])

        def heli(c, pdir, sdir, col):
            return VGroup(Dot(c, radius=0.12, color=col),
                          Arrow(c, c + 1.3 * pdir, buff=0.12, color=col, stroke_width=5),
                          Arrow(c + 0.45 * UP, c + 0.45 * UP + 0.8 * sdir, buff=0, color=WHITE, stroke_width=4,
                                max_tip_length_to_length_ratio=0.3))
        inc = heli(P0 + LEFT * 2.0, RIGHT, LEFT, BLUE_C)
        tgt = Dot(P0 + RIGHT * 0.2, radius=0.2, color=GREY_B)
        back = heli(P0 + LEFT * 2.0 + DOWN * 1.8, LEFT, RIGHT, BLUE_C)
        cross = Cross(back, stroke_color=RED_C, stroke_width=5).scale(0.8)
        lab1 = Tex(r"$e^-$: momentum and spin opposite", font_size=28, color=GREY_B).next_to(inc, UP, buff=0.25)
        lab2 = Tex(r"backscattered: spin must flip,\\ a spin-0 target can't absorb it", font_size=28, color=GREY_B)
        lab2.next_to(back, DOWN, buff=0.25)
        ax = Axes(x_range=[0, 180, 45], y_range=[0, 1.05, 0.5], x_length=4.8, y_length=2.8,
                  axis_config={"include_ticks": True, "font_size": 22},
                  x_axis_config={"numbers_to_include": [90, 180]},
                  y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([3.9, -0.4, 0])
        cc = ax.plot(lambda t: np.cos(np.radians(t) / 2) ** 2, x_range=[0, 180, 1], color=YELLOW, stroke_width=4)
        cxl = MathTex(r"\theta\ (^\circ)", font_size=26).next_to(ax.x_axis, DOWN, buff=0.35).align_to(ax.x_axis, RIGHT)
        cyl = MathTex(r"\text{Mott}/\text{Ruth}", font_size=26).next_to(ax.y_axis, UP, buff=0.1)
        with self.say("To see the nucleus itself, use fast electrons instead. Two things change. First, the electron's "
                      "spin. At high energy its helicity is conserved, so scattering straight back would have to flip "
                      "its spin, which a spinless nucleus cannot absorb. The Mott cross section is Rutherford's times "
                      "cosine squared of theta over two, and it vanishes at a hundred and eighty degrees."):
            self.play(Write(mott), run_time=2.5)
            self.play(FadeIn(inc), FadeIn(tgt), FadeIn(lab1), run_time=1.2)
            self.play(FadeIn(back), FadeIn(lab2), run_time=1.2)
            self.play(Create(cross), run_time=0.8)
            self.play(Create(ax), FadeIn(cxl), FadeIn(cyl), Create(cc), run_time=self.t_left())
        self.clear_all()

        ff = VGroup(MathTex(r"\Big(\frac{\mathrm d\sigma}{\mathrm d\Omega}\Big)_\text{exp}=\Big(\frac{\mathrm d\sigma}{\mathrm d\Omega}\Big)^*_\text{Mott}\,\big|F(\mathbf q^2)\big|^2",
                            font_size=36),
                    MathTex(r"F(\mathbf q)=\int e^{i\mathbf q\cdot\mathbf x/\hbar}f(\mathbf x)\,\mathrm d^3x,\qquad |\mathbf q|=2|\mathbf p|\sin\frac\theta2",
                            font_size=34)).arrange(DOWN, buff=0.25).to_edge(UP, buff=0.3)
        Rt = ValueTracker(5.0)
        axr = Axes(x_range=[0, 10, 2], y_range=[0, 1.15, 0.5], x_length=4.4, y_length=3.0,
                   axis_config={"include_ticks": False}).move_to([-4.2, -1.3, 0])
        rxl = MathTex(r"r\ (\text{fm})", font_size=26).next_to(axr.x_axis, DOWN, buff=0.15).align_to(axr.x_axis, RIGHT)
        ryl = MathTex(r"\varrho(r)", font_size=28).next_to(axr.y_axis, UP, buff=0.1)
        rho = always_redraw(lambda: axr.plot(
            lambda r: 1 / (1 + np.exp((r - 0.885 * Rt.get_value()) / 0.54)), x_range=[0, 10, 0.02], color=BLUE_C,
            stroke_width=4))
        axq = Axes(x_range=[0, 3, 1], y_range=[-6, 0, 2], x_length=6.0, y_length=3.6,
                   axis_config={"include_ticks": False}).move_to([2.6, -1.2, 0])
        qxl = MathTex(r"|\mathbf q|/\hbar\ (\text{fm}^{-1})", font_size=26).next_to(axq.x_axis, DOWN, buff=0.15).align_to(axq.x_axis, RIGHT)
        qyl = MathTex(r"\log|F|^2", font_size=28).next_to(axq.y_axis, UP, buff=0.1)

        def F2(q):
            x = max(q * Rt.get_value(), 1e-4)
            f = 3 * (np.sin(x) - x * np.cos(x)) / x ** 3
            return max(np.log10(f * f + 1e-12), -6)

        fq = always_redraw(lambda: axq.plot(F2, x_range=[0, 3, 0.004], color=YELLOW, stroke_width=3.5))
        mark = always_redraw(lambda: DashedLine(axq.c2p(4.4934 / Rt.get_value(), -6), axq.c2p(4.4934 / Rt.get_value(), 0),
                                                color=GREY_B, stroke_width=1.5))
        ml = always_redraw(lambda: MathTex(r"\frac{|\mathbf q|R}{\hbar}=4.49", font_size=28, color=GREY_A).next_to(
            axq.c2p(4.4934 / Rt.get_value(), 0), RIGHT, buff=0.1).shift(DOWN * 0.25))
        rl = always_redraw(lambda: MathTex(rf"R={Rt.get_value():.1f}\ \text{{fm}}", font_size=28, color=BLUE_C).move_to(axr.c2p(7.5, 0.95)))
        fermi = VGroup(MathTex(r"\varrho(r)=\frac{\varrho(0)}{1+e^{(r-c)/a}}", font_size=32),
                       MathTex(r"c=1.07\,A^{1/3}\ \text{fm},\ \ a=0.54\ \text{fm}", font_size=28, color=GREY_A),
                       MathTex(r"R=1.21\,A^{1/3}\ \text{fm}", font_size=34, color=YELLOW)
                       ).arrange(DOWN, buff=0.18).move_to([-4.2, 1.15, 0])
        with self.say("Second, the nucleus is not a point. The measured cross section is the Mott cross section times "
                      "the form factor squared. F is the Fourier transform of the charge distribution, taken at the "
                      "momentum transfer q, two p sine theta over two. A sphere with a sharp edge gives diffraction "
                      "minima, just like light behind a round aperture, the first at q R over h bar equals four point "
                      "four nine. A bigger nucleus pulls the minima in."):
            self.play(Write(ff), run_time=3)
            self.play(Create(axr), FadeIn(rxl), FadeIn(ryl), Create(axq), FadeIn(qxl), FadeIn(qyl), run_time=1)
            self.add(rho, fq, mark, ml, rl)
            self.wait(self.t_left(0.3))
            self.play(Rt.animate.set_value(7.0), run_time=self.t_left(0.5))
            self.play(Rt.animate.set_value(5.5), run_time=self.t_left())
        with self.say("The slope of F at q equal to zero gives the mean square radius. Real nuclei follow a Fermi "
                      "distribution: constant density inside and a surface about two and a half femtometres thick. "
                      "The equivalent sharp sphere has the radius one point two one A to the one third femtometres."):
            self.play(FadeIn(fermi[0]), run_time=1.5)
            self.play(FadeIn(fermi[1]), run_time=1.5)
            self.play(FadeIn(fermi[2]), run_time=self.t_left())
        self.clear_all()


# =========================================================================== 7
class E5C07Quarks(Chapter):
    TITLE = "Quarks, gluons and colour"

    def construct(self):
        self.card(7, "Quarks, gluons and colour", "Quarks, Gluonen und Farbe")
        dip = MathTex(r"G_E^p(Q^2)=\Big(1+\frac{Q^2}{0.71\ (\text{GeV}/c)^2}\Big)^{-2}\ \Rightarrow\ \langle r^2\rangle^{1/2}\approx0.8\ \text{fm}",
                      font_size=34).to_edge(UP, buff=0.35)
        # DIS diagram
        V1 = np.array([-3.3, 1.0, 0])
        e_in = fline([-6.4, 2.0, 0], V1, color=BLUE_C)
        e_out = fline(V1, [-0.6, 2.0, 0], color=BLUE_C)
        Vq = np.array([-3.3, -1.3, 0])
        ph = wavy(V1, Vq, color=YELLOW, amp=0.1, period=0.3)
        prot = Ellipse(width=1.0, height=2.4, color=PROT, fill_opacity=0.15).move_to([-4.6, -1.5, 0])
        qs = VGroup(*[Dot([-4.6, y, 0], radius=0.1, color=c) for y, c in ((-0.8, QRED), (-1.5, QGREEN), (-2.2, QBLUE))])
        pin = Arrow([-6.4, -1.5, 0], [-5.2, -1.5, 0], buff=0, color=PROT, stroke_width=5)
        pl = MathTex("P", font_size=30, color=PROT).next_to(pin, UP, buff=0.05)
        struck = fline([-4.5, -1.5, 0], Vq, color=QGREEN)
        qout = fline(Vq, [-1.0, -0.9, 0], color=QGREEN)
        rest = VGroup(Line([-4.5, -0.8, 0], [-1.2, -2.0, 0], color=QRED, stroke_width=2.5),
                      Line([-4.5, -2.2, 0], [-1.2, -2.5, 0], color=QBLUE, stroke_width=2.5))
        xl = MathTex("xP", font_size=28, color=QGREEN).next_to(struck, DOWN, buff=0.05)
        lbl = VGroup(MathTex("e", font_size=30).next_to(e_in, UP, buff=0.05),
                     MathTex("e'", font_size=30).next_to(e_out, UP, buff=0.05),
                     MathTex(r"\gamma^*\ (Q^2,\nu)", font_size=28, color=YELLOW).next_to(ph, RIGHT, buff=0.15))
        eqs = VGroup(MathTex(r"x=\frac{Q^2}{2M\nu},\qquad \nu=E-E'", font_size=36),
                     MathTex(r"F_2(x,Q^2)\ \to\ F_2(x)", font_size=36, color=YELLOW),
                     MathTex(r"F_2(x)=x\sum_fz_f^2\big[q_f(x)+\bar q_f(x)\big]", font_size=34),
                     MathTex(r"\int_0^1F_2\,\text{d}x:\ \text{quarks carry}\approx50\%", font_size=32, color=GREY_A)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.6, -0.5, 0])
        with self.say("Elastic electron scattering off the proton gives a dipole form factor: the proton has a radius "
                      "of about zero point eight femtometres. At large momentum transfer the proton breaks up. In this "
                      "deep inelastic scattering (tiefinelastische Streuung) you measure only the electron, and describe "
                      "the event by Q squared and the Bjorken variable x, Q squared over two M nu, with nu the energy "
                      "transfer."):
            self.play(Write(dip), run_time=2.5)
            self.play(Create(e_in), FadeIn(prot), FadeIn(qs), GrowArrow(pin), FadeIn(pl), run_time=1.5)
            self.play(Create(ph), Create(e_out), FadeIn(lbl), run_time=1.5)
            self.play(Create(struck), Create(qout), Create(rest), FadeIn(xl), run_time=1.5)
            self.play(Write(eqs[0]), run_time=self.t_left())
        with self.say("The surprise from SLAC: the structure function F two depends on x alone, not on Q squared. This "
                      "Bjorken scaling means the electron hits pointlike constituents. In a fast proton, x is the "
                      "momentum fraction of the struck quark, and F two adds up the quark distributions weighted with "
                      "their charges squared. Integrated, the quarks carry only half the momentum. Gluons carry the rest."):
            self.play(Write(eqs[1]), run_time=2)
            self.wait(self.t_left(0.3))
            self.play(Write(eqs[2]), run_time=2.5)
            self.play(FadeIn(eqs[3]), run_time=self.t_left())
        self.clear_all()

        # ---- colour: Delta++ and the R ratio
        dc = np.array([-4.6, 0.6, 0])
        dl = Circle(radius=1.4, color=WHITE, stroke_width=2, fill_color=ORANGE, fill_opacity=0.12).move_to(dc)
        uq = VGroup()
        for a, c in zip([PI / 2, PI / 2 + 2 * PI / 3, PI / 2 + 4 * PI / 3], [QRED, QGREEN, QBLUE]):
            p = dc + 0.7 * np.array([np.cos(a), np.sin(a), 0])
            uq.add(VGroup(Dot(p, radius=0.17, color=WHITE),
                          Arrow(p + DOWN * 0.15, p + UP * 0.6, buff=0, color=WHITE, stroke_width=4,
                                max_tip_length_to_length_ratio=0.3),
                          MathTex("u", font_size=26, color=BLACK).move_to(p)))
        dlab = MathTex(r"\Delta^{++}=u{\uparrow}u{\uparrow}u{\uparrow},\ \ell=0", font_size=32).next_to(dl, DOWN, buff=0.3)
        pauli = Tex(r"symmetric in flavour,\\ spin and space", font_size=28, color=GREY_B).next_to(dlab, DOWN, buff=0.2)
        ax = Axes(x_range=[0, 14, 2], y_range=[0, 4.2, 1], x_length=6.8, y_length=4.0,
                  axis_config={"include_ticks": True, "font_size": 22},
                  x_axis_config={"numbers_to_include": [2, 4, 6, 8, 10, 12]},
                  y_axis_config={"numbers_to_include": [1, 2, 3, 4]}).move_to([2.6, -0.7, 0])
        axl = MathTex(r"\sqrt s\ (\text{GeV})", font_size=26).next_to(ax.x_axis, DOWN, buff=0.4).align_to(ax.x_axis, RIGHT)
        ayl = MathTex("R", font_size=30).next_to(ax.y_axis, UP, buff=0.1)
        stair = VGroup(Line(ax.c2p(1, 2), ax.c2p(3.7, 2)), Line(ax.c2p(3.7, 2), ax.c2p(3.7, 10 / 3)),
                       Line(ax.c2p(3.7, 10 / 3), ax.c2p(10.5, 10 / 3)), Line(ax.c2p(10.5, 10 / 3), ax.c2p(10.5, 11 / 3)),
                       Line(ax.c2p(10.5, 11 / 3), ax.c2p(14, 11 / 3))).set_stroke(YELLOW, 4)
        nocol = VGroup(Line(ax.c2p(1, 2 / 3), ax.c2p(3.7, 2 / 3)), Line(ax.c2p(3.7, 2 / 3), ax.c2p(3.7, 10 / 9)),
                       Line(ax.c2p(3.7, 10 / 9), ax.c2p(10.5, 10 / 9)), Line(ax.c2p(10.5, 10 / 9), ax.c2p(10.5, 11 / 9)),
                       Line(ax.c2p(10.5, 11 / 9), ax.c2p(14, 11 / 9))).set_stroke(GREY_B, 2.5)
        nocol = DashedVMobject(VMobject().set_points_as_corners(
            [ax.c2p(1, 2 / 3), ax.c2p(3.7, 2 / 3), ax.c2p(3.7, 10 / 9), ax.c2p(10.5, 10 / 9), ax.c2p(10.5, 11 / 9),
             ax.c2p(14, 11 / 9)]).set_stroke(GREY_B, 2.5), num_dashes=40)
        vals = VGroup(MathTex(r"2", font_size=28, color=YELLOW).next_to(ax.c2p(2.3, 2), UP, buff=0.1),
                      MathTex(r"\tfrac{10}{3}", font_size=28, color=YELLOW).next_to(ax.c2p(7, 10 / 3), DOWN, buff=0.15),
                      MathTex(r"\tfrac{11}{3}", font_size=28, color=YELLOW).next_to(ax.c2p(12.3, 11 / 3), DOWN, buff=0.15))
        fl = VGroup(Tex("$+c$", font_size=26, color=GREY_A).next_to(ax.c2p(3.7, 10 / 3), UP, buff=0.12),
                    Tex("$+b$", font_size=26, color=GREY_A).next_to(ax.c2p(10.5, 11 / 3), UP, buff=0.12))
        ncl = Tex("without colour", font_size=26, color=GREY_B).next_to(ax.c2p(7.0, 10 / 9), UP, buff=0.12)
        req = MathTex(r"R=\frac{\sigma(e^+e^-\to\text{hadrons})}{\sigma(e^+e^-\to\mu^+\mu^-)}=3\sum_fz_f^2",
                      font_size=36).to_edge(UP, buff=0.35).shift(RIGHT * 2.0)
        with self.say("Quarks come in three colours. The Delta plus plus is three up quarks with parallel spins in an s "
                      "state: symmetric in flavour, spin and space, which the Pauli principle forbids, unless the three "
                      "quarks differ in an antisymmetric colour state. Only colourless combinations exist freely: "
                      "baryons q q q, and mesons q q bar."):
            self.play(FadeIn(dl), LaggedStart(*[FadeIn(u) for u in uq], lag_ratio=0.3), FadeIn(dlab), run_time=2)
            self.play(FadeIn(pauli), run_time=1)
            self.wait(self.t_left(0.35))
            self.play(*[u[0].animate.set_color(c) for u, c in zip(uq, [QRED, QGREEN, QBLUE])], run_time=self.t_left())
        with self.say("The cleanest count of colours is R: hadron production in electron-positron annihilation, divided "
                      "by muon pairs. Each quark flavour that can be produced adds three times its charge squared. R is "
                      "two below charm, ten thirds above it, and eleven thirds above bottom. Without colour it would be "
                      "three times smaller."):
            self.play(Write(req), Create(ax), FadeIn(axl), FadeIn(ayl), run_time=2.5)
            self.play(Create(stair), FadeIn(vals), FadeIn(fl), run_time=self.t_left(0.6))
            self.play(Create(nocol), FadeIn(ncl), run_time=self.t_left())
        self.clear_all()

        # ---- running coupling, potential and string breaking
        aseq = MathTex(r"\alpha_s(Q^2)=\frac{12\pi}{(33-2n_f)\ln(Q^2/\Lambda^2)}", font_size=36).to_corner(UL, buff=0.4)
        vpot = MathTex(r"V(r)=-\frac43\,\frac{\alpha_s\hbar c}{r}+k\,r,\quad k\approx1\ \frac{\text{GeV}}{\text{fm}}",
                       font_size=36).next_to(aseq, DOWN, buff=0.35).align_to(aseq, LEFT)
        ax3 = Axes(x_range=[0, 1.6, 0.5], y_range=[-1.5, 1.6, 0.5], x_length=5.4, y_length=3.8,
                   axis_config={"include_ticks": False}).move_to([-3.6, -1.6, 0])
        x3 = MathTex(r"r\ (\text{fm})", font_size=26).next_to(ax3.c2p(1.6, 0), DOWN, buff=0.15)
        y3 = MathTex(r"V\ (\text{GeV})", font_size=26).next_to(ax3.y_axis, UP, buff=0.1)
        vp = ax3.plot(lambda r: -4 / 3 * 0.2 * 0.1973 / r + 1.0 * r, x_range=[0.05, 1.6, 0.005], color=YELLOW, stroke_width=4)
        L = ValueTracker(0.6)
        cy = -0.9
        cxq = 3.2

        def tube():
            l = L.get_value()
            q1, q2 = np.array([cxq - l, cy, 0]), np.array([cxq + l, cy, 0])
            g = VGroup(Rectangle(width=2 * l, height=0.28, stroke_width=0, fill_color=GREEN_C, fill_opacity=0.45).move_to([cxq, cy, 0]),
                       Dot(q1, radius=0.17, color=QRED), Dot(q2, radius=0.17, color=TEAL_A),
                       MathTex("q", font_size=26, color=BLACK).move_to(q1),
                       MathTex(r"\bar q", font_size=26, color=BLACK).move_to(q2))
            return g

        tb = always_redraw(tube)
        hl = Tex("flux tube: energy grows with length", font_size=28, color=GREY_B).move_to([cxq, cy + 1.0, 0])
        lmax = 2.2
        broken = VGroup(
            Rectangle(width=lmax - 0.25, height=0.28, stroke_width=0, fill_color=GREEN_C, fill_opacity=0.45).move_to([cxq - lmax / 2 - 0.12, cy, 0]),
            Rectangle(width=lmax - 0.25, height=0.28, stroke_width=0, fill_color=GREEN_C, fill_opacity=0.45).move_to([cxq + lmax / 2 + 0.12, cy, 0]),
            Dot([cxq - 0.25, cy, 0], radius=0.17, color=TEAL_A), Dot([cxq + 0.25, cy, 0], radius=0.17, color=QRED),
            MathTex(r"\bar q", font_size=26, color=BLACK).move_to([cxq - 0.25, cy, 0]),
            MathTex("q", font_size=26, color=BLACK).move_to([cxq + 0.25, cy, 0]))
        two = Tex("two hadrons, no free quark", font_size=28, color=YELLOW).move_to([cxq, cy - 1.0, 0])
        with self.say("The force between colour charges is unusual. At short distances the strong coupling, alpha s, is "
                      "small and keeps shrinking as Q squared grows: asymptotic freedom (asymptotische Freiheit). At large "
                      "distances the gluon field is squeezed into a flux tube, and the potential rises linearly, with k "
                      "about one GeV per femtometre."):
            self.play(Write(aseq), run_time=2.5)
            self.play(Write(vpot), Create(ax3), FadeIn(x3), FadeIn(y3), run_time=2.5)
            self.play(Create(vp), run_time=self.t_left())
        with self.say("Pulling a quark out costs ever more energy, until it pays to create a new quark-antiquark pair. "
                      "The string breaks into two hadrons. That is confinement: there are no free quarks."):
            self.add(tb)
            self.play(FadeIn(hl), L.animate.set_value(lmax), run_time=self.t_left(0.55))
            self.remove(tb)
            self.add(*tube())
            self.play(FadeIn(broken[2:], scale=0.3), FadeOut(VGroup(*[m for m in self.mobjects if isinstance(m, Rectangle)])),
                      FadeIn(broken[:2]), run_time=1)
            self.play(FadeIn(two), run_time=self.t_left())
        self.clear_all()


# =========================================================================== 8
class E5C08Weak(Chapter):
    TITLE = "The weak interaction"

    def construct(self):
        self.card(8, "The weak interaction", "Schwache Wechselwirkung")
        fam = MathTex(r"\begin{pmatrix}\nu_e\\ e^-\end{pmatrix}\ \begin{pmatrix}\nu_\mu\\ \mu^-\end{pmatrix}\ "
                      r"\begin{pmatrix}\nu_\tau\\ \tau^-\end{pmatrix}", font_size=40).to_corner(UL, buff=0.4)
        lfn = MathTex(r"L_e,\ L_\mu,\ L_\tau\ \text{conserved}", font_size=32, color=GREY_A).next_to(fam, RIGHT, buff=0.6)
        # muon decay
        A1 = np.array([-4.3, 0.3, 0])
        A2 = np.array([-2.9, -1.4, 0])
        mu = fline([-6.6, 0.3, 0], A1, color=BLUE_C)
        nm = fline(A1, [-1.6, 1.3, 0], color=GREEN_C)
        W1 = wavy(A1, A2, color=ORANGE)
        el = fline(A2, [-0.9, -0.6, 0], color=BLUE_C)
        ne = fline([-0.9, -2.4, 0], A2, color=GREEN_C)
        ml = VGroup(MathTex(r"\mu^-", font_size=32).next_to(mu, UP, buff=0.08),
                    MathTex(r"\nu_\mu", font_size=32).next_to(nm.get_end(), RIGHT, buff=0.1),
                    MathTex(r"W^-", font_size=30, color=ORANGE).next_to(W1.get_center(), LEFT, buff=0.25),
                    MathTex(r"e^-", font_size=32).next_to(el.get_end(), RIGHT, buff=0.1),
                    MathTex(r"\bar\nu_e", font_size=32).next_to([-0.9, -2.4, 0], RIGHT, buff=0.1))
        # neutron decay
        B1 = np.array([3.2, -0.4, 0])
        B2 = np.array([4.4, -2.0, 0])
        dq = fline([0.9, -0.4, 0], B1, color=QBLUE)
        uq = fline(B1, [6.3, -0.4, 0], color=QRED)
        spect = VGroup(fline([0.9, 0.2, 0], [6.3, 0.2, 0], color=QRED), fline([0.9, 0.8, 0], [6.3, 0.8, 0], color=QBLUE))
        W2 = wavy(B1, B2, color=ORANGE)
        e2 = fline(B2, [6.3, -1.5, 0], color=BLUE_C)
        n2 = fline([6.3, -2.9, 0], B2, color=GREEN_C)
        nl = VGroup(MathTex("n", font_size=34).next_to([0.9, 0.2, 0], LEFT, buff=0.25),
                    MathTex("p", font_size=34).next_to([6.3, 0.2, 0], RIGHT, buff=0.2),
                    MathTex("d", font_size=28).next_to(dq, DOWN, buff=0.05),
                    MathTex("u", font_size=28).next_to(uq, DOWN, buff=0.05).shift(RIGHT * 0.6),
                    MathTex(r"e^-", font_size=30).next_to(e2.get_end(), UP, buff=0.05),
                    MathTex(r"\bar\nu_e", font_size=30).next_to([6.3, -2.9, 0], DOWN, buff=0.08),
                    MathTex(r"W^-", font_size=28, color=ORANGE).next_to(W2.get_center(), LEFT, buff=0.2))
        with self.say("The weak interaction is the only force that changes flavour. Leptons come in three families: "
                      "electron, muon and tau, each with its own neutrino, and every lepton family number is conserved. "
                      "In muon decay, the muon turns into its neutrino by emitting a W minus, which becomes an electron "
                      "and an electron antineutrino. In neutron decay, the same W turns a down quark into an up quark."):
            self.play(Write(fam), FadeIn(lfn), run_time=2)
            self.play(Create(mu), Create(W1), Create(nm), run_time=1.5)
            self.play(Create(el), Create(ne), FadeIn(ml), run_time=1.5)
            self.wait(self.t_left(0.25))
            self.play(Create(spect), Create(dq), Create(uq), Create(W2), Create(e2), Create(n2), FadeIn(nl),
                      run_time=self.t_left())
        self.clear_all()

        # ---- why weak: the W propagator
        prop = MathTex(r"\frac{1}{Q^2+M_W^2c^2}", font_size=46).move_to([-3.6, 2.6, 0])
        gf = VGroup(MathTex(r"\frac{G_F}{\sqrt2}=\frac{\pi\alpha}{2}\,\frac{g^2}{e^2}\,\frac{(\hbar c)^3}{M_W^2c^4}", font_size=38),
                    MathTex(r"\frac{G_F}{(\hbar c)^3}=1.166\cdot10^{-5}\ \text{GeV}^{-2}", font_size=36, color=YELLOW),
                    MathTex(r"\Gamma_\mu=\frac{\hbar}{\tau_\mu}=\frac{G_F^2\,(m_\mu c^2)^5}{192\pi^3(\hbar c)^6}", font_size=38),
                    MathTex(r"\Rightarrow\ \tau_\mu=2.2\ \mu\text{s}", font_size=36, color=YELLOW)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.4, 0.2, 0])
        ax = Axes(x_range=[0, 300, 100], y_range=[0, 1.1, 0.5], x_length=5.6, y_length=3.4,
                  axis_config={"include_ticks": True, "font_size": 22},
                  x_axis_config={"numbers_to_include": [100, 200, 300]},
                  y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([-3.4, -1.0, 0])
        xl = MathTex(r"Q\ (\text{GeV}/c)", font_size=26).next_to(ax.x_axis, DOWN, buff=0.4).align_to(ax.x_axis, RIGHT)
        yl = MathTex(r"\frac{M_W^2c^2}{Q^2+M_W^2c^2}", font_size=28).next_to(ax.y_axis, UP, buff=0.1).shift(RIGHT * 0.6)
        pc = ax.plot(lambda q: 80.4 ** 2 / (q * q + 80.4 ** 2), x_range=[0, 300, 1], color=ORANGE, stroke_width=4)
        flat = Tex(r"flat: Fermi's\\ contact interaction", font_size=26, color=GREY_B).next_to(ax.c2p(10, 1.0), DR, buff=0.15)
        mw = DashedLine(ax.c2p(80.4, 0), ax.c2p(80.4, 0.5), color=GREY_B)
        mwl = MathTex(r"M_W", font_size=26).next_to(ax.c2p(80.4, 0), DOWN, buff=0.35)
        with self.say("Why is it weak? Because the W is heavy. Its propagator, one over Q squared plus M W squared c "
                      "squared, is tiny at low momentum transfer, where it reduces to a constant: Fermi's constant G F, "
                      "one point one six six times ten to the minus five per GeV squared. The coupling g itself is not "
                      "small at all, about twice the electric charge. The muon width goes like G F squared times the "
                      "fifth power of the muon mass, which gives the measured two point two microseconds."):
            self.play(Write(prop), run_time=1.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(pc), Create(mw), FadeIn(mwl), run_time=2.5)
            self.play(FadeIn(flat), Write(gf[0]), run_time=2.5)
            self.play(Write(gf[1]), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(Write(gf[2]), run_time=2)
            self.play(FadeIn(gf[3]), run_time=self.t_left())
        self.clear_all()

        # ---- parity violation and quark mixing
        mir = DashedLine([0, 2.6, 0], [0, -1.2, 0], color=GREY_B)
        mirl = Tex("mirror (P)", font_size=26, color=GREY_B).next_to(mir, UP, buff=0.1)

        def nu(c, pdir, sdir, col):
            return VGroup(Dot(c, radius=0.18, color=col),
                          Arrow(c, c + 1.6 * pdir, buff=0.18, color=col, stroke_width=6),
                          Arrow(c + 0.55 * UP, c + 0.55 * UP + 0.9 * sdir, buff=0, color=WHITE, stroke_width=4,
                                max_tip_length_to_length_ratio=0.3))
        n_l = nu(np.array([-2.6, 0.7, 0]), RIGHT, LEFT, GREEN_C)
        n_r = nu(np.array([2.6, 0.7, 0]), LEFT, LEFT, GREEN_C)
        l_l = VGroup(Tex(r"$\nu$, helicity $-1$", font_size=30), Tex("observed", font_size=28, color=GREEN_C)
                     ).arrange(DOWN, buff=0.12).next_to(n_l, DOWN, buff=0.3)
        l_r = VGroup(Tex(r"$\nu$, helicity $+1$", font_size=30), Tex("never observed", font_size=28, color=RED_C)
                     ).arrange(DOWN, buff=0.12).next_to(n_r, DOWN, buff=0.3)
        pl = Tex(r"$p$", font_size=26, color=GREEN_C).next_to(n_l[1], DOWN, buff=0.05)
        sl = Tex(r"spin", font_size=26).next_to(n_l[2], UP, buff=0.05)
        cr = Cross(n_r, stroke_color=RED_C, stroke_width=5).scale(0.7)
        va = Tex(r"W couples to left-handed fermions and right-handed antifermions ($V-A$)", font_size=32,
                 color=YELLOW).to_edge(UP, buff=0.3)
        cab = MathTex(r"|d'\rangle=\cos\theta_C\,|d\rangle+\sin\theta_C\,|s\rangle,\qquad \sin\theta_C\approx0.22",
                      font_size=38).shift(DOWN * 2.4)
        cabl = Tex(r"strangeness-changing decays suppressed by $\tan^2\theta_C\approx1/20$", font_size=30,
                   color=GREY_A).next_to(cab, DOWN, buff=0.25)
        with self.say("The weak interaction violates parity maximally, as Wu showed with polarised cobalt sixty. The W "
                      "couples only to left-handed fermions and right-handed antifermions. A neutrino always has "
                      "helicity minus one; its mirror image, a right-handed neutrino, is never seen."):
            self.play(Write(va), run_time=2)
            self.play(FadeIn(n_l), FadeIn(pl), FadeIn(sl), FadeIn(l_l), run_time=1.5)
            self.play(Create(mir), FadeIn(mirl), TransformFromCopy(n_l, n_r), run_time=2)
            self.play(FadeIn(l_r), Create(cr), run_time=self.t_left())
        with self.say("For quarks, the W couples to rotated states: d prime is d cosine theta C plus s sine theta C, "
                      "with the Cabibbo angle's sine about zero point two two. Decays that change strangeness are "
                      "suppressed by about one in twenty."):
            self.play(Write(cab), run_time=2.5)
            self.play(FadeIn(cabl), run_time=self.t_left())
        self.clear_all()

        # ---- neutrino oscillations and the Z width
        osc = MathTex(r"P_{\nu_e\to\nu_\mu}=\sin^22\theta\,\sin^2\!\Big(1.27\,\frac{\Delta m^2[\text{eV}^2]\,L[\text{km}]}{E[\text{GeV}]}\Big)",
                      font_size=32).move_to([-3.4, 3.2, 0])
        axo = Axes(x_range=[0, 1500, 500], y_range=[0, 1.05, 0.5], x_length=5.6, y_length=3.4,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [500, 1000, 1500]},
                   y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([-3.4, -0.4, 0])
        oxl = MathTex(r"L/E\ (\text{km/GeV})", font_size=26).next_to(axo.x_axis, DOWN, buff=0.4).align_to(axo.x_axis, RIGHT)
        oyl = MathTex("P", font_size=28).next_to(axo.y_axis, UP, buff=0.1)
        Lt = ValueTracker(0)
        po = always_redraw(lambda: axo.plot(lambda x: 0.95 * np.sin(1.27 * 2.5e-3 * x) ** 2,
                                            x_range=[0, max(Lt.get_value(), 1), 2], color=TEAL_C, stroke_width=4))
        opar = MathTex(r"\Delta m^2=2.5\cdot10^{-3}\ \text{eV}^2", font_size=26, color=GREY_B).next_to(axo, DOWN, buff=0.7)
        Mz = 91.1876
        Ge, Gh, Gn = 0.08398, 1.7444, 0.1672

        def zsig(rs, N):
            s = rs * rs
            Gt = Gh + 3 * Ge + N * Gn
            return 12 * PI * Ge * Gh / ((s - Mz ** 2) ** 2 + Mz ** 2 * Gt ** 2) * 0.3894e6
        axz = Axes(x_range=[88, 95, 1], y_range=[0, 50, 10], x_length=5.4, y_length=3.4,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [88, 90, 92, 94]},
                   y_axis_config={"numbers_to_include": [10, 20, 30, 40, 50]}).move_to([3.6, -0.4, 0])
        zxl = MathTex(r"\sqrt s\ (\text{GeV})", font_size=26).next_to(axz.x_axis, DOWN, buff=0.4).align_to(axz.x_axis, RIGHT)
        zyl = MathTex(r"\sigma_\text{had}\ (\text{nb})", font_size=26).next_to(axz.y_axis, UP, buff=0.1)
        zc = VGroup(*[axz.plot(lambda r, N=N: zsig(r, N), x_range=[88, 95, 0.02], color=c, stroke_width=s)
                      for N, c, s in ((2, GREY_B, 2.5), (3, YELLOW, 4), (4, GREY_B, 2.5))])
        zl = VGroup(MathTex(r"N_\nu=2", font_size=24, color=GREY_B).next_to(axz.c2p(91.19, zsig(91.19, 2)), UR, buff=0.05).shift(RIGHT * 0.2),
                    MathTex(r"3", font_size=26, color=YELLOW).next_to(axz.c2p(92.0, zsig(92.0, 3)), RIGHT, buff=0.12),
                    MathTex(r"4", font_size=24, color=GREY_B).next_to(axz.c2p(91.19, zsig(91.19, 4)), DL, buff=0.05).shift(LEFT * 0.3))
        rng = np.random.default_rng(5)
        pts = VGroup(*[Dot(axz.c2p(r, zsig(r, 3) * (1 + rng.normal(0, 0.012))), radius=0.06, color=WHITE)
                       for r in (88.4, 89.4, 90.2, 91.2, 92.0, 93.0, 94.0)])
        res = MathTex(r"N_\nu=2.98\pm0.01", font_size=32, color=YELLOW).move_to([3.6, 3.2, 0])
        wz = MathTex(r"M_W=80.4,\ M_Z=91.2\ \text{GeV}/c^2,\quad M_W=M_Z\cos\theta_W", font_size=28,
                     color=GREY_A).next_to(axz, DOWN, buff=0.7)
        with self.say("Neutrinos oscillate. A neutrino born as an electron neutrino is a superposition of mass states, and "
                      "after a distance L it turns up as a muon neutrino with probability sine squared two theta, times "
                      "sine squared of one point two seven delta m squared L over E. That explains the missing solar and "
                      "atmospheric neutrinos, and it proves that neutrinos have mass."):
            self.play(Write(osc), Create(axo), FadeIn(oxl), FadeIn(oyl), FadeIn(opar), run_time=2.5)
            self.add(po)
            self.play(Lt.animate.set_value(1500), run_time=self.t_left(), rate_func=linear)
        with self.say("Finally, the Z boson. Its total width at LEP counts the light neutrinos it can decay into: two "
                      "point nine eight. There are three generations."):
            self.play(Create(axz), FadeIn(zxl), FadeIn(zyl), Create(zc), FadeIn(zl), run_time=2.5)
            self.play(FadeIn(pts), Write(res), FadeIn(wz), run_time=self.t_left())
        self.clear_all()


# =========================================================================== 9
class E5C09Energy(Chapter):
    TITLE = "Fission, fusion and the Sun"

    def construct(self):
        self.card(9, "Fission, fusion and the Sun", "Spaltung, Fusion und die Sonne")
        eps = ValueTracker(0.0)
        C = np.array([-3.6, 0.2, 0])
        R0 = 1.3
        drop = always_redraw(lambda: Ellipse(width=2 * R0 * (1 + eps.get_value()), height=2 * R0 * (1 - eps.get_value() / 2),
                                             color=PROT, fill_opacity=0.35, stroke_width=3).move_to(C))
        el = MathTex(r"a=R(1+\varepsilon),\ b=R(1-\varepsilon/2)", font_size=28, color=GREY_B).next_to(C + DOWN * 1.5, DOWN, buff=0.3)
        eqs = VGroup(MathTex(r"E_s=a_sA^{2/3}\big(1+\tfrac25\varepsilon^2\big)", font_size=36, color=BLUE_C),
                     MathTex(r"E_c=a_c\frac{Z^2}{A^{1/3}}\big(1-\tfrac15\varepsilon^2\big)", font_size=36, color=RED_C),
                     MathTex(r"\text{unstable for }\ \frac{Z^2}{A}\ \ge\ \frac{2a_s}{a_c}\approx48", font_size=38, color=YELLOW),
                     MathTex(r"^{238}\text{U}:\ \frac{Z^2}{A}=35.6\ \Rightarrow\ \text{barrier}\approx6\ \text{MeV}", font_size=34)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.4, 1.0, 0])
        ind = Tex(r"$n+{}^{235}$U: $+6.4$ MeV $>$ barrier: thermal $n$\\ $n+{}^{238}$U: $+4.9$ MeV: fast $n$ needed",
                  font_size=30, color=GREY_A).next_to(eqs, DOWN, buff=0.45).align_to(eqs, LEFT)
        with self.say("Fission (Kernspaltung) follows from the liquid drop. Stretch a nucleus at constant volume: the "
                      "surface energy grows, the Coulomb energy falls. The sphere becomes unstable when Z squared over A "
                      "exceeds two a s over a c, about forty-eight. Uranium has thirty-five point six, so a barrier of "
                      "about six MeV remains, and spontaneous fission is rare."):
            self.add(drop)
            self.play(FadeIn(el), Write(eqs[0]), eps.animate.set_value(0.35), run_time=2.5)
            self.play(Write(eqs[1]), eps.animate.set_value(0.1), run_time=2.5)
            self.play(Write(eqs[2]), run_time=2)
            self.play(Write(eqs[3]), run_time=self.t_left())
        frags = VGroup(Circle(radius=0.95, color=PROT, fill_opacity=0.35).move_to(C + LEFT * 1.2),
                       Circle(radius=1.05, color=PROT, fill_opacity=0.35).move_to(C + RIGHT * 1.2))
        neut = VGroup(*[Dot(C, radius=0.08, color=WHITE) for _ in range(3)])
        with self.say("Capturing a slow neutron helps. On uranium two thirty-five it releases six point four MeV, more "
                      "than the barrier, so thermal neutrons fission it. Uranium two thirty-eight gains only four point "
                      "nine MeV and needs fast neutrons. Each fission releases about two hundred MeV, and two or three "
                      "new neutrons keep the chain reaction going."):
            self.play(FadeIn(ind), eps.animate.set_value(0.7), run_time=self.t_left(0.5))
            self.remove(drop)
            self.add(frags, neut)
            self.play(frags[0].animate.shift(LEFT * 1.3), frags[1].animate.shift(RIGHT * 1.0),
                      neut[0].animate.shift(UP * 1.9 + LEFT * 0.3), neut[1].animate.shift(DOWN * 1.9 + RIGHT * 0.4),
                      neut[2].animate.shift(UP * 1.6 + RIGHT * 0.9), run_time=self.t_left())
        self.clear_all()

        # ---- energy per kilogram (log bars)
        data = [("coal", 3.3e7, GREY_B, r"4\ \text{eV per C}"), ("fission", 8.2e13, ORANGE, r"200\ \text{MeV per }^{235}\text{U}"),
                ("fusion", 3.4e14, TEAL_C, r"17.6\ \text{MeV per }d+t")]
        axb = Axes(x_range=[0, 3.6, 1], y_range=[6, 15, 2], x_length=6.0, y_length=4.4,
                   axis_config={"include_ticks": False}).move_to([-3.0, -0.8, 0])
        ytk = VGroup(*[MathTex(rf"10^{{{e}}}", font_size=24, color=GREY_B).next_to(axb.c2p(0, e), LEFT, buff=0.12) for e in (8, 10, 12, 14)])
        yl = MathTex(r"\text{J/kg}", font_size=26).next_to(axb.y_axis, UP, buff=0.1)
        bars = VGroup()
        for i, (n, v, c, s) in enumerate(data):
            x = 0.7 + 1.1 * i
            top = np.log10(v)
            r = Rectangle(width=0.75, height=axb.c2p(0, top)[1] - axb.c2p(0, 6)[1], stroke_width=0, fill_color=c, fill_opacity=0.8)
            r.move_to(axb.c2p(x, 6), aligned_edge=DOWN)
            bars.add(VGroup(r, Tex(n, font_size=28, color=c).next_to(axb.c2p(x, 6), DOWN, buff=0.15)))
        dt = VGroup(MathTex(r"d+t\to{}^4\text{He}\,(3.5\ \text{MeV})+n\,(14.1\ \text{MeV})", font_size=34),
                    MathTex(r"Q=17.6\ \text{MeV}=3.5\ \text{MeV per nucleon}", font_size=32, color=TEAL_C),
                    MathTex(r"^{235}\text{U}:\ 200\ \text{MeV}=0.9\ \text{MeV per nucleon}", font_size=32, color=ORANGE),
                    MathTex(r"1\ \text{g}\ ^{235}\text{U}\approx80\ \text{GJ}\approx2.5\cdot10^6\ \text{g coal}", font_size=32)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.5, 0.3, 0])
        with self.say("Per gram of uranium two thirty-five that is about eighty gigajoules, the energy of two and a half "
                      "tonnes of coal. Fusion does better still per nucleon: deuterium plus tritium gives helium four and "
                      "a neutron, with seventeen point six MeV, three and a half MeV per nucleon."):
            self.play(Create(axb), FadeIn(ytk), FadeIn(yl), run_time=1)
            self.play(LaggedStart(*[GrowFromEdge(b[0], DOWN) for b in bars], lag_ratio=0.4),
                      LaggedStart(*[FadeIn(b[1]) for b in bars], lag_ratio=0.4), run_time=2.5)
            self.play(FadeIn(dt[2]), FadeIn(dt[3]), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(Write(dt[0]), FadeIn(dt[1]), run_time=self.t_left())
        self.clear_all()

        # ---- Gamow window
        kT, EG = 1.35, 493.0
        axg = Axes(x_range=[0, 20, 5], y_range=[0, 1.1, 0.5], x_length=8.0, y_length=4.4,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [5, 10, 15, 20]}).move_to([-2.0, -1.0, 0])
        gxl = MathTex(r"E\ (\text{keV})", font_size=28).next_to(axg.x_axis, DOWN, buff=0.4).align_to(axg.x_axis, RIGHT)
        mb = axg.plot(lambda E: np.exp(-E / kT), x_range=[0, 20, 0.02], color=RED_C, stroke_width=3.5)
        tun = axg.plot(lambda E: np.exp(-np.sqrt(EG / max(E, 1e-3))) / np.exp(-np.sqrt(EG / 20)), x_range=[0.3, 20, 0.02],
                       color=BLUE_C, stroke_width=3.5)
        prod = lambda E: np.exp(-E / kT - np.sqrt(EG / max(E, 1e-3)))
        E0 = (EG * kT ** 2 / 4) ** (1 / 3)
        pm = prod(E0)
        pk = axg.plot(lambda E: prod(E) / pm, x_range=[0.3, 20, 0.02], color=YELLOW, stroke_width=4.5)
        pka = axg.get_area(pk, x_range=[0.3, 20], color=YELLOW, opacity=0.25)
        lmb = MathTex(r"e^{-E/kT}", font_size=32, color=RED_C).next_to(axg.c2p(1.6, 0.45), RIGHT, buff=0.1)
        ltn = MathTex(r"e^{-\sqrt{E_G/E}}", font_size=32, color=BLUE_C).next_to(axg.c2p(17.5, 0.75), UP, buff=0.1)
        lpk = MathTex(r"E_0=\Big(\frac{E_G\,(kT)^2}{4}\Big)^{1/3}", font_size=34, color=YELLOW).move_to([4.4, 1.6, 0])
        sun = MathTex(r"\text{Sun, }pp:\ kT=1.35\ \text{keV}\ \Rightarrow\ E_0=6.1\ \text{keV}", font_size=30, color=GREY_A)
        sun.next_to(lpk, DOWN, buff=0.35)
        nts = Tex("(each curve scaled to 1)", font_size=24, color=GREY_C).next_to(axg, UP, buff=0.1).align_to(axg, RIGHT)
        with self.say("Fusion needs the nuclei to touch, yet in the Sun's core k T is only one point three five keV, far "
                      "below the Coulomb barrier. Two tails make it possible. The Maxwell-Boltzmann distribution falls "
                      "like e to the minus E over k T; the tunnelling probability rises like e to the minus the square "
                      "root of E G over E. Their product is a narrow window, the Gamow peak, around six keV for two "
                      "protons in the Sun."):
            self.play(Create(axg), FadeIn(gxl), FadeIn(nts), run_time=1)
            self.play(Create(mb), FadeIn(lmb), run_time=self.t_left(0.25))
            self.play(Create(tun), FadeIn(ltn), run_time=self.t_left(0.35))
            self.play(Create(pk), FadeIn(pka), Write(lpk), run_time=self.t_left(0.6))
            self.play(FadeIn(sun), run_time=self.t_left())
        self.clear_all()

        # ---- pp chain
        steps = VGroup(MathTex(r"p+p\to d+e^++\nu_e", font_size=38, color=ORANGE),
                       MathTex(r"d+p\to{}^3\text{He}+\gamma", font_size=38),
                       MathTex(r"^3\text{He}+{}^3\text{He}\to{}^4\text{He}+2p", font_size=38)
                       ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([-2.6, 1.6, 0])
        wk = Tex(r"weak: $\sim10^{10}$ a per proton", font_size=28, color=ORANGE).next_to(steps[0], RIGHT, buff=0.5)
        net = MathTex(r"4p\to{}^4\text{He}+2e^++2\nu_e+26.7\ \text{MeV}", font_size=42, color=YELLOW).shift(DOWN * 0.6)
        flux = MathTex(r"\Phi_\nu=\frac{2L_\odot}{4\pi d^2\,E_\text{eff}}\approx6.5\cdot10^{14}\ \text{m}^{-2}\text{s}^{-1}",
                       font_size=38).shift(DOWN * 2.2)
        fl2 = Tex(r"$E_\text{eff}=26.2$ MeV radiated per $^4$He", font_size=28, color=GREY_B).next_to(flux, DOWN, buff=0.25)
        with self.say("The Sun burns hydrogen in the p p chain (pp-Kette). The first step, two protons to a deuteron, a "
                      "positron and a neutrino, needs the weak interaction during a brief encounter: a typical proton waits "
                      "ten billion years for it, and that sets the lifetime of the Sun."):
            self.play(LaggedStart(*[Write(s) for s in steps], lag_ratio=0.5), run_time=self.t_left(0.6))
            self.play(FadeIn(wk), run_time=self.t_left())
        with self.say("Net, four protons become helium four, two positrons and two neutrinos, releasing twenty-six point "
                      "seven MeV. Two neutrinos per twenty-six MeV of sunlight: about six and a half times ten to the "
                      "fourteen neutrinos per square metre and second, here on Earth."):
            self.play(Write(net), run_time=2.5)
            self.wait(self.t_left(0.3))
            self.play(Write(flux), FadeIn(fl2), run_time=self.t_left())
        self.clear_all()


# =========================================================================== 10
class E5C10Detectors(Chapter):
    TITLE = "Particles in matter and detectors"

    def construct(self):
        self.card(10, "Particles in matter and detectors", "Teilchen in Materie, Detektoren")
        K, Z, A, I, me, M = 0.307075, 26, 55.85, 260e-6, 0.511, 105.658

        def bb(bg):
            g = np.sqrt(1 + bg * bg)
            b2 = bg * bg / (g * g)
            W = 2 * me * bg * bg / (1 + 2 * g * me / M + (me / M) ** 2)
            return K * Z / A / b2 * (0.5 * np.log(2 * me * bg * bg * W / I ** 2) - b2)

        bbf = MathTex(r"-\Big\langle\frac{\mathrm dE}{\mathrm dx}\Big\rangle=K\,z^2\,\frac ZA\,\frac1{\beta^2}"
                      r"\Big[\frac12\ln\frac{2m_ec^2\beta^2\gamma^2W_\text{max}}{I^2}-\beta^2-\frac{\delta}{2}\Big]",
                      font_size=34).to_edge(UP, buff=0.35)
        ax = Axes(x_range=[-0.5, 3, 1], y_range=[0, 1.05, 0.5], x_length=8.0, y_length=4.4,
                  axis_config={"include_ticks": False}).move_to([-1.6, -1.0, 0])
        xt = VGroup(*[MathTex(s, font_size=24, color=GREY_B).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                      for v, s in ((0, "1"), (1, "10"), (2, "100"), (3, "1000"))])
        yt = VGroup(*[MathTex(s, font_size=24, color=GREY_B).next_to(ax.c2p(-0.5, np.log10(float(s))), LEFT, buff=0.12)
                      for s in ("1", "2", "5", "10")])
        xl = MathTex(r"\beta\gamma=p/Mc", font_size=28).next_to(ax.x_axis, DOWN, buff=0.5).align_to(ax.x_axis, RIGHT)
        yl = MathTex(r"\text{MeV cm}^2/\text{g}", font_size=26).next_to(ax.y_axis, UP, buff=0.1)
        cur = ax.plot(lambda lx: np.log10(bb(10 ** lx)), x_range=[-0.5, 3, 0.01], color=YELLOW, stroke_width=4)
        bgm = 3.1
        mn = Dot(ax.c2p(np.log10(bgm), np.log10(bb(bgm))), color=WHITE, radius=0.07)
        mnl = Tex(r"minimum: $\beta\gamma\approx3$--$4$,\\ $1.5$--$2$ MeV cm$^2$/g", font_size=26).next_to(mn, DOWN, buff=0.2)
        b2l = MathTex(r"\propto1/\beta^2", font_size=30, color=GREY_A).next_to(ax.c2p(-0.25, np.log10(bb(10 ** -0.25))), RIGHT, buff=0.2)
        rl = Tex("log.\\ rise", font_size=28, color=GREY_A).next_to(ax.c2p(2.6, np.log10(bb(10 ** 2.6))), UP, buff=0.15)
        parts = VGroup()
        for name, m, col in ((r"p", 938.27, BLUE_C), (r"K", 493.68, GREEN_C), (r"\pi", 139.57, RED_C)):
            x = np.log10(1000 / m)
            parts.add(VGroup(Dot(ax.c2p(x, np.log10(bb(1000 / m))), color=col, radius=0.09),
                             MathTex(name, font_size=28, color=col).next_to(ax.c2p(x, np.log10(bb(1000 / m))), UP, buff=0.12)))
        pl = Tex(r"at $p=1$ GeV/$c$", font_size=26, color=GREY_B).move_to(ax.c2p(1.2, 0.85))
        notes = VGroup(Tex(r"$z^2$, $\beta\gamma$: not the mass", font_size=28),
                       Tex(r"stopping: Bragg peak", font_size=28)).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([4.6, 1.0, 0])
        with self.say("Charged particles lose energy in matter mainly by ionisation. The Bethe-Bloch formula gives the "
                      "mean loss. It goes with z squared over beta squared, times a logarithm: it depends on the particle's "
                      "charge and velocity, not on its mass. Slow particles lose a lot; there is a minimum near beta gamma "
                      "of three to four, about one and a half to two MeV per gram per square centimetre; then a slow "
                      "logarithmic rise."):
            self.play(Write(bbf), run_time=3)
            self.play(Create(ax), FadeIn(xt), FadeIn(yt), FadeIn(xl), FadeIn(yl), run_time=1)
            self.play(Create(cur), FadeIn(b2l), run_time=2.5)
            self.play(FadeIn(mn, scale=2), FadeIn(mnl), FadeIn(rl), run_time=self.t_left())
        with self.say("At the same momentum, heavier particles are slower and lose more: that separates protons, kaons "
                      "and pions at low momentum. And a particle that stops loses most at the very end of its range, the "
                      "Bragg peak."):
            self.play(FadeIn(pl), LaggedStart(*[FadeIn(p, scale=1.5) for p in parts], lag_ratio=0.3), run_time=2.5)
            self.play(FadeIn(notes), run_time=self.t_left())
        self.clear_all()

        # ---- electrons and photons: showers
        O = np.array([-6.3, 0.0, 0])
        rng = np.random.default_rng(11)
        gen = [(O, 0.0, "e")]
        lines = [VGroup() for _ in range(5)]
        dxg = 1.05
        for g in range(5):
            nxt = []
            for (p, ang, kind) in gen:
                spread = 0.55 / (g + 1)
                for s in (-1, 1):
                    a2 = ang + s * spread * rng.uniform(0.5, 1.0)
                    q = p + dxg * np.array([1, np.tan(a2), 0])
                    if kind == "e":
                        k2 = "e" if s < 0 else "g"
                    else:
                        k2 = "e"
                    if k2 == "g":
                        ln = DashedLine(p, q, color=YELLOW, stroke_width=2, dash_length=0.08)
                    else:
                        ln = Line(p, q, color=BLUE_C, stroke_width=2)
                    lines[g].add(ln)
                    nxt.append((q, a2, k2))
            gen = nxt
        x0l = Tex(r"$e^\pm$ (solid), $\gamma$ (dashed)", font_size=26, color=GREY_B).next_to(O, DOWN, buff=1.8).shift(RIGHT * 2.4)
        eqs = VGroup(MathTex(r"E(x)=E_0\,e^{-x/X_0},\qquad E_c\approx\frac{600\ \text{MeV}}{Z}", font_size=34),
                     MathTex(r"\gamma:\ I(x)=I_0\,e^{-\mu x}", font_size=34),
                     Tex(r"photo effect, Compton, pair production", font_size=28, color=GREY_A),
                     MathTex(r"\text{calorimeter: }\frac{\delta E}{E}\propto\frac{1}{\sqrt E}", font_size=34, color=YELLOW)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.8, 0.0, 0])
        with self.say("Electrons are light and radiate. Above the critical energy, about six hundred MeV over Z, "
                      "bremsstrahlung dominates, and their energy falls like e to the minus x over X zero, the radiation "
                      "length (Strahlungslänge). Photons disappear in single events, by photo effect, Compton scattering "
                      "or pair production, so a photon beam is attenuated exponentially instead of having a range. "
                      "Bremsstrahlung and pair production together build a shower; a calorimeter measures its energy, "
                      "with a resolution that improves like one over the square root of E."):
            self.play(Write(eqs[0]), run_time=2)
            for g in range(5):
                self.play(Create(lines[g]), run_time=0.7)
            self.play(FadeIn(x0l), Write(eqs[1]), FadeIn(eqs[2]), run_time=2)
            self.wait(self.t_left(0.5))
            self.play(Write(eqs[3]), run_time=self.t_left())
        self.clear_all()

        # ---- Cherenkov cone
        n = 1.33
        beta = ValueTracker(0.65)
        tau = ValueTracker(0.0)
        x0, y0 = -6.2, -0.6
        dt_e = 0.25
        age_max = 2.4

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
        track = Line([x0, y0, 0], [x0 + 7.2, y0, 0], color=GREY_D, stroke_width=1.5)
        bl = always_redraw(lambda: MathTex(rf"\beta={beta.get_value():.2f},\ n=1.33", font_size=30).move_to([-3.3, 2.6, 0]))
        ceq = VGroup(MathTex(r"\beta>\frac1n,\qquad \cos\theta=\frac{1}{\beta n}", font_size=40, color=YELLOW),
                     MathTex(r"p_\text{thr}=\frac{mc}{\sqrt{n^2-1}}", font_size=40),
                     MathTex(r"n=1.05:\ \pi\ 436\ \text{MeV}/c,\ K\ 1.54\ \text{GeV}/c", font_size=30, color=GREY_A)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([4.2, 1.2, 0])
        with self.say("A particle faster than light in the medium, beta greater than one over n, emits Cherenkov light. "
                      "Below threshold the wavelets stay nested and nothing radiates. Above it, they pile up on a cone "
                      "with cosine theta equals one over beta n."):
            self.add(track, ck, bl)
            self.play(tau.animate.set_value(3.0), run_time=self.t_left(0.4), rate_func=linear)
            self.play(Write(ceq[0]), run_time=1.5)
            beta.set_value(0.97)
            tau.set_value(0.0)
            self.play(tau.animate.set_value(3.0), run_time=self.t_left(), rate_func=linear)
        with self.say("The threshold momentum is m c over the square root of n squared minus one. With n equal to one "
                      "point zero five, a pion radiates above four hundred thirty-six MeV per c, a kaon only above one "
                      "point five four GeV: at the same momentum the threshold tells them apart."):
            self.play(Write(ceq[1]), run_time=2)
            self.play(FadeIn(ceq[2]), run_time=self.t_left())
        self.clear_all()

        # ---- layered detector and particle signatures
        Oc = np.array([-6.4, -3.5, 0])
        layers = [(0.0, 2.6, GREY_E, "tracker + $B$"), (2.6, 3.4, GREEN_E, "EM calorimeter"),
                  (3.4, 4.7, BLUE_E, "hadron calorimeter"), (4.9, 5.6, PURPLE_E, r"muon chambers")]
        rings = VGroup()
        for r1, r2, col, _ in layers:
            rings.add(AnnularSector(inner_radius=r1, outer_radius=r2, angle=PI / 2, start_angle=0, fill_color=col,
                                    fill_opacity=0.55, stroke_width=1, stroke_color=GREY_B).move_arc_center_to(Oc))

        def ray(a, r):
            return Oc + r * np.array([np.cos(a), np.sin(a), 0])

        def arc_track(a0, curv, r_end, col):
            pts = []
            for r in np.linspace(0, r_end, 40):
                a = a0 + curv * r
                pts.append(Oc + r * np.array([np.cos(a), np.sin(a), 0]))
            return VMobject(color=col, stroke_width=3.5).set_points_smoothly(pts)

        def blob(a, r, col, s=0.28):
            return Ellipse(width=2 * s, height=1.2 * s, color=col, fill_opacity=0.8, stroke_width=0).move_to(ray(a, r)).rotate(a)

        sig = VGroup(
            VGroup(arc_track(1.30, 0.05, 2.6, BLUE_C), blob(1.43, 2.95, BLUE_C)),
            VGroup(DashedLine(Oc, ray(1.0, 2.6), color=YELLOW, stroke_width=3), blob(1.0, 2.95, YELLOW)),
            VGroup(arc_track(0.72, -0.05, 3.4, RED_C), blob(0.55, 4.0, RED_C, 0.4)),
            VGroup(arc_track(0.40, 0.03, 5.9, GREEN_C)),
            VGroup(DashedLine(Oc, ray(0.12, 5.9), color=GREY_B, stroke_width=2)),
        )
        names = ["electron: track + EM shower", "photon: EM shower, no track", "hadron: track + hadron shower",
                 r"muon: passes everything", r"neutrino: missing energy"]
        cols = [BLUE_C, YELLOW, RED_C, GREEN_C, GREY_B]
        leg = VGroup(*[Tex(s, font_size=28, color=c) for s, c in zip(names, cols)]).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        leg.move_to([3.9, -1.3, 0])
        lnames = VGroup(*[Tex(s, font_size=22, color=GREY_A) for *_, s in layers])
        for (r1, r2, _, _), t in zip(layers, lnames):
            t.rotate(-PI / 2 + 0.0).move_to(ray(PI / 2 - 0.05, (r1 + r2) / 2) + RIGHT * 0.0)
        lnames = VGroup(*[Tex(s, font_size=24, color=GREY_A).next_to(ray(PI / 2, (r1 + r2) / 2), LEFT, buff=0.0)
                          for r1, r2, _, s in layers])
        pB = MathTex(r"p\,[\text{GeV}/c]=0.3\,B\,[\text{T}]\,R\,[\text{m}]", font_size=36, color=YELLOW).move_to([3.4, 2.7, 0])
        with self.say("In a magnetic field the curvature of a track gives the momentum: p in GeV per c equals zero point "
                      "three B in tesla times R in metres, and the sense of curvature gives the sign of the charge. Put "
                      "the detectors in layers, and every particle leaves its own signature. Electrons: a track and a "
                      "shower in the electromagnetic calorimeter. Photons: the shower without a track. Hadrons: a track "
                      "and a shower in the hadron calorimeter. Muons pass everything. Neutrinos show up only as missing "
                      "energy."):
            self.play(FadeIn(rings), run_time=1)
            self.play(Write(pB), run_time=2)
            self.wait(self.t_left(0.08))
            for s, l in zip(sig, leg):
                self.play(Create(s), FadeIn(l), run_time=min(1.4, self.t_left(0.2)))
                self.wait(self.t_left(0.12))
        self.clear_all()


# ========================================================================== 11
class E5C11Summary(Chapter):
    TITLE = "E5 on one screen"

    def construct(self):
        title = Tex("E5 on one screen", font_size=54).to_edge(UP, buff=0.3)
        items = [
            r"\hbar c=197\ \text{MeV fm},\ \ \alpha\hbar c=1.44\ \text{MeV fm}",
            r"B=a_vA-a_sA^{2/3}-a_c\frac{Z^2}{A^{1/3}}-a_a\frac{(N-Z)^2}{4A}-\frac{\delta}{A^{1/2}}",
            r"N=N_0e^{-\lambda t},\ \ t_{1/2}=\frac{\ln2}{\lambda}",
            r"\lambda\propto e^{-2G},\ \ G\propto\frac{Z}{\sqrt E}",
            r"\frac{\mathrm dN}{\mathrm dE_e}\propto p_eE_e(E_0-E_e)^2",
            r"\dot N=\mathcal L\,\sigma,\ \ \dot N=\mathcal L\frac{\mathrm d\sigma}{\mathrm d\Omega}\Delta\Omega",
            r"\sqrt s\approx\sqrt{2E_am_bc^2}\ \text{vs}\ 2\sqrt{E_aE_b}",
            r"\frac{\mathrm d\sigma}{\mathrm d\Omega}=\Big(\frac{zZ\alpha\hbar c}{4E_\text{kin}}\Big)^2\frac{1}{\sin^4\frac\theta2}",
            r"\text{Mott}\cdot|F(\mathbf q^2)|^2,\ \ \frac{|\mathbf q|R}{\hbar}=4.49",
            r"x=\frac{Q^2}{2M\nu},\ \ R=3\sum_fz_f^2",
            r"V=-\frac43\frac{\alpha_s\hbar c}{r}+kr",
            r"G_F\propto\frac{g^2}{M_W^2},\ \ \Gamma_\mu\propto G_F^2m_\mu^5",
            r"P=\sin^22\theta\sin^2\Big(1.27\frac{\Delta m^2L}{E}\Big)",
            r"\frac{Z^2}{A}\ge48,\ \ 4p\to{}^4\text{He}+26.7\ \text{MeV}",
            r"\cos\theta=\frac{1}{\beta n},\ \ p=0.3\,BR",
            r"-\frac{\mathrm dE}{\mathrm dx}\propto\frac{z^2}{\beta^2},\ \ E_0e^{-x/X_0}",
        ]
        cells = VGroup(*[MathTex(s, font_size=30) for s in items])
        grid = VGroup(*[VGroup(*cells[i * 8:(i + 1) * 8]).arrange(DOWN, buff=0.3, aligned_edge=LEFT) for i in (0, 1)])
        grid.arrange(RIGHT, buff=0.8, aligned_edge=UP)
        grid.scale_to_fit_width(min(grid.width, 13.2))
        if grid.height > 6.4:
            grid.scale_to_fit_height(6.4)
        grid.next_to(title, DOWN, buff=0.35)
        with self.say("Here is the course on one screen. h bar c and alpha for every estimate. The mass formula and its "
                      "five terms. The decay law, the Gamow factor and the beta spectrum. Rate equals luminosity times "
                      "cross section, the centre-of-mass energy, Rutherford's formula and form factors. Bjorken x, the "
                      "colour count R, and the confining potential. The heavy W behind Fermi's constant, and neutrino "
                      "oscillations. Fission, fusion and the Sun. And how a detector tells particles apart."):
            self.play(Write(title), run_time=1)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cells], lag_ratio=0.35), run_time=self.t_left())
        with self.say("If you can write each of these down, say where it comes from and when it fails, you know E5. Pause "
                      "here and check which ones you can't write yet. Those are your next lessons."):
            self.play(Circumscribe(grid, color=YELLOW, buff=0.2), run_time=2)
        self.wait(1.5)
        self.play(FadeOut(Group(*self.mobjects)))
