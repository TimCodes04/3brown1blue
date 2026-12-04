"""T4 Statistische Physik in 20 minutes, chapters 1-5 (laws, potentials, engines, phase
transitions, probability).  Conventions as in the T4 lessons (Schollwoeck): internal energy E,
work and heat counted as energy flowing INTO the system, dE = T dS - P dV + mu dN, N in mol with
R in the thermodynamics chapters."""
from scipy.special import gammaln

from e3_overview_common import *

HOT = RED_C
COLD = BLUE_C
WORK = YELLOW
ENT = GREEN_C


def tcolor(T, lo, hi):
    return interpolate_color(BLUE_D, RED_D, float(np.clip((T - lo) / (hi - lo), 0, 1)))


def clipped_tangent(ax, x0, y0, s, xa, xb, **kw):
    """Line through (x0, y0) with slope s for x in [xa, xb], cut to the axes' y range."""
    ylo, yhi = ax.y_range[0], ax.y_range[1]
    if abs(s) > 1e-9:
        xs = sorted([x0 + (ylo - y0) / s, x0 + (yhi - y0) / s])
        xa, xb = max(xa, xs[0]), min(xb, xs[1])
    return Line(ax.c2p(xa, y0 + s * (xa - x0)), ax.c2p(xb, y0 + s * (xb - x0)), **kw)


# =========================================================================== 1
class T4C01Laws(Chapter):
    TITLE = "The laws of thermodynamics"

    def construct(self):
        title = Tex(r"T4 in 20 minutes", font_size=72).shift(UP * 2.0)
        sub = Tex(r"Statistische Physik", font_size=36, color=GREY_B).next_to(title, DOWN, buff=0.2)
        names = ["The laws of thermodynamics", "Potentials and Maxwell relations", "Heat engines",
                 "Phase transitions", "Probability and the Gaussian", "Ensembles",
                 "Ideal gas and equipartition", "Spins and the Ising chain", "Ideal quantum gases",
                 "Mean-field theory"]
        items = VGroup(*[Tex(f"{i + 1}.\\ {c}", font_size=34) for i, c in enumerate(names)])
        c1 = VGroup(*items[:5]).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        c2 = VGroup(*items[5:]).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        cols = VGroup(c1, c2).arrange(RIGHT, buff=1.0, aligned_edge=UP).next_to(sub, DOWN, buff=0.6)
        with self.say("This is T4, statistical physics, in twenty minutes. Two halves. First thermodynamics: "
                      "a few laws, a family of potentials, and the derivative games built on them. Then "
                      "statistical physics, which derives all of it from counting microstates. Ten short "
                      "chapters, from the first law to mean-field theory, with the formulas you should be "
                      "able to derive in the exam."):
            self.play(Write(title), FadeIn(sub), run_time=2)
            self.play(LaggedStart(*[FadeIn(m, shift=RIGHT * 0.2) for m in items], lag_ratio=0.3),
                      run_time=self.t_left(0.9))
        self.play(FadeOut(VGroup(title, sub, cols)))
        self.card(1, "The laws of thermodynamics", "Hauptsätze der Thermodynamik")

        # ---- first law in the PV plane: isotherm and adiabat through A
        ax = Axes(x_range=[0, 6.2, 1], y_range=[0, 4.2, 1], x_length=6.4, y_length=4.6,
                  axis_config={"include_ticks": False}).move_to([-3.4, -0.7, 0])
        xl = MathTex("V", font_size=34).next_to(ax.x_axis, RIGHT, buff=0.1)
        yl = MathTex("P", font_size=34).next_to(ax.y_axis, UP, buff=0.1)
        iso = ax.plot(lambda v: 4.5 / v, x_range=[1.15, 6.0], color=HOT, stroke_width=3.5)
        adi = ax.plot(lambda v: 3 * (1.5 / v) ** (5 / 3), x_range=[1.3, 6.0], color=TEAL_C, stroke_width=3.5)
        isol = Tex("isotherm", font_size=28, color=HOT).move_to(ax.c2p(4.6, 1.45))
        adil = Tex("adiabat", font_size=28, color=TEAL_C).move_to(ax.c2p(5.4, 0.6))
        A = Dot(ax.c2p(1.5, 3), color=WHITE)
        Al = MathTex("1", font_size=30).next_to(A, UR, buff=0.08)
        area = ax.get_area(iso, x_range=[1.5, 4.5], color=WORK, opacity=0.3)
        arl = MathTex(r"-W", font_size=32, color=WORK).move_to(ax.c2p(2.9, 0.6))
        fl = MathTex(r"\Delta E=Q+W", font_size=50).move_to([3.6, 2.6, 0])
        wl = MathTex(r"\delta W=-P\,\mathrm dV", font_size=40).next_to(fl, DOWN, buff=0.35)
        sf = Tex(r"$E$: state function\\ $Q$, $W$: process quantities", font_size=30,
                 color=GREY_B).next_to(wl, DOWN, buff=0.35)
        s = ValueTracker(1.5)
        dot = always_redraw(lambda: Dot(ax.c2p(s.get_value(), 4.5 / s.get_value()), color=YELLOW))
        with self.say("The first law is energy conservation with bookkeeping. The change of the internal "
                      "energy, delta E, equals the heat Q plus the work W, both counted as energy that flows "
                      "into the system. When a piston compresses a gas slowly, the work is minus P d V, so the "
                      "work done by the gas is the area under its path in the P V plane. Heat and work depend "
                      "on the path; only E is a state function."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Write(fl), run_time=2)
            self.play(Create(iso), FadeIn(A), FadeIn(Al), FadeIn(isol), Write(wl), run_time=2)
            self.add(dot)
            self.play(s.animate.set_value(4.5), FadeIn(area), FadeIn(arl), run_time=3)
            self.play(FadeIn(sf), run_time=1)
        self.remove(dot)
        isoeq = MathTex(r"\text{isotherm: }\ Q=-W=NRT\ln\frac{V_2}{V_1}", font_size=36, color=HOT)
        adieq = MathTex(r"\text{adiabat: }\ PV^\gamma=\text{const},\ \ \gamma=\frac{C_P}{C_V}=\frac53",
                        font_size=36, color=TEAL_C)
        VGroup(isoeq, adieq).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([3.4, -1.4, 0])
        nr = Tex(r"ideal gas, $PV=NRT$ ($N$ in mol)", font_size=28, color=GREY_B).next_to(isoeq, UP, buff=0.3)
        nr.align_to(isoeq, LEFT)
        s2 = ValueTracker(1.5)
        dot2 = always_redraw(lambda: Dot(ax.c2p(s2.get_value(), 3 * (1.5 / s2.get_value()) ** (5 / 3)), color=TEAL_A))
        with self.say("For the ideal gas two paths matter most. Along an isotherm the energy stays put, so the "
                      "heat taken in equals the work done by the gas, N R T log V two over V one. Along an "
                      "adiabat no heat flows, and P V to the gamma is constant, with gamma equal to C P over "
                      "C V, five thirds for a monatomic gas. The adiabat is steeper, because the gas pays for "
                      "its work with its own energy and cools."):
            self.play(FadeOut(sf), FadeIn(nr), Write(isoeq), run_time=2)
            self.wait(self.t_left(0.4))
            self.play(Create(adi), FadeIn(adil), Write(adieq), area.animate.set_fill(opacity=0.1), FadeOut(arl), run_time=2)
            self.add(dot2)
            self.play(s2.animate.set_value(4.5), run_time=self.t_left(0.9))
        self.clear_all()

        # ---- second law: two bodies share energy, total entropy is maximal at T1 = T2
        C1, C2, Et = 1.5, 3.0, 10.0
        S1 = lambda e: C1 * np.log(e)
        S2 = lambda e: C2 * np.log(Et - e)
        ax2 = Axes(x_range=[0, 10, 1], y_range=[-2.5, 8.5, 2], x_length=6.6, y_length=4.8,
                   axis_config={"include_ticks": False}).move_to([-3.2, -0.9, 0])
        x2 = MathTex("E_1", font_size=32).next_to(ax2.x_axis, RIGHT, buff=0.1)
        c1 = DashedVMobject(ax2.plot(S1, x_range=[0.5, 9.6], color=HOT), num_dashes=40)
        c2 = DashedVMobject(ax2.plot(S2, x_range=[0.4, 9.5], color=COLD), num_dashes=40)
        ct = ax2.plot(lambda e: S1(e) + S2(e), x_range=[0.5, 9.5], color=ENT, stroke_width=4)
        l1 = MathTex("S_1", font_size=30, color=HOT).next_to(ax2.c2p(9.6, S1(9.6)), UP, buff=0.1)
        l2 = MathTex("S_2", font_size=30, color=COLD).next_to(ax2.c2p(0.5, S2(0.5)), UP, buff=0.15).shift(RIGHT * 0.3)
        lt = MathTex("S_1+S_2", font_size=32, color=ENT).next_to(ax2.c2p(3.3, 7.5), UP, buff=0.12)
        e1 = ValueTracker(8.5)
        T1 = lambda: e1.get_value() / C1
        T2 = lambda: (Et - e1.get_value()) / C2
        sd = always_redraw(lambda: Dot(ax2.c2p(e1.get_value(), S1(e1.get_value()) + S2(e1.get_value())), color=ENT))
        b1 = always_redraw(lambda: Rectangle(width=1.7, height=1.1, stroke_color=WHITE, fill_opacity=0.8,
                                             fill_color=tcolor(T1(), 0.5, 3)).move_to([2.6, 2.4, 0]))
        b2 = always_redraw(lambda: Rectangle(width=1.7, height=1.1, stroke_color=WHITE, fill_opacity=0.8,
                                             fill_color=tcolor(T2(), 0.5, 3)).move_to([5.6, 2.4, 0]))
        bl1 = MathTex("1", font_size=40).move_to([2.6, 2.4, 0])
        bl2 = MathTex("2", font_size=40).move_to([5.6, 2.4, 0])
        flow = Arrow([3.55, 2.4, 0], [4.65, 2.4, 0], buff=0, color=WHITE, stroke_width=5)
        ql = MathTex(r"\delta Q", font_size=30).next_to(flow, UP, buff=0.1)
        eqs = VGroup(
            MathTex(r"\Delta S\ \ge\ 0\quad\text{(isolated)}", font_size=38),
            MathTex(r"\frac{\partial S_1}{\partial E_1}=\frac{\partial S_2}{\partial E_2}"
                    r"\ \Rightarrow\ T_1=T_2", font_size=38),
            MathTex(r"\frac{\partial S}{\partial E}=\frac1T", font_size=38, color=ENT),
        ).arrange(DOWN, buff=0.4).move_to([4.1, -0.9, 0])
        with self.say("The second law introduces the entropy S, a state function that is additive, extensive "
                      "and concave. In an isolated system it never decreases, and in equilibrium it is "
                      "maximal. Watch what that means for two bodies that exchange energy. The total entropy, "
                      "S one plus S two, is largest where the two slopes agree. The slope d S by d E is one "
                      "over T, so equilibrium means equal temperatures, and on the way there, energy flows "
                      "from hot to cold."):
            self.play(Create(ax2), FadeIn(x2), Create(c1), Create(c2), FadeIn(l1), FadeIn(l2), run_time=2)
            self.play(Create(ct), FadeIn(lt), FadeIn(b1), FadeIn(b2), FadeIn(bl1), FadeIn(bl2), run_time=1.5)
            self.add(sd)
            self.play(Write(eqs[0]), run_time=1.2)
            self.wait(self.t_left(0.3))
            self.play(GrowArrow(flow), FadeIn(ql), e1.animate.set_value(Et * C1 / (C1 + C2)),
                      run_time=self.t_left(0.55), rate_func=smooth)
            self.play(Write(eqs[1]), FadeOut(flow), FadeOut(ql), run_time=1.5)
            self.play(Write(eqs[2]), run_time=1)
        self.clear_all()

        # ---- Gibbs fundamental form, Euler, Gibbs-Duhem
        g = MathTex(r"\mathrm dE=T\,\mathrm dS-P\,\mathrm dV+\mu\,\mathrm dN", font_size=56)
        gb = self.boxed(g)
        der = MathTex(r"T=\frac{\partial E}{\partial S}\Big|_{V,N},\quad -P=\frac{\partial E}{\partial V}\Big|_{S,N},"
                      r"\quad \mu=\frac{\partial E}{\partial N}\Big|_{S,V}", font_size=36)
        ent = MathTex(r"\mathrm dS=\frac1T\,\mathrm dE+\frac PT\,\mathrm dV-\frac{\mu}{T}\,\mathrm dN", font_size=38)
        eu = MathTex(r"E=TS-PV+\mu N", font_size=42, color=YELLOW)
        gd = MathTex(r"0=S\,\mathrm dT-V\,\mathrm dP+N\,\mathrm d\mu", font_size=38, color=GREY_A)
        eul = Tex("Euler", font_size=28, color=GREY_B)
        gdl = Tex("Gibbs--Duhem", font_size=28, color=GREY_B)
        col = VGroup(gb, der, ent, eu, gd).arrange(DOWN, buff=0.45).shift(UP * 0.2)
        eul.next_to(eu, LEFT, buff=0.5)
        gdl.next_to(gd, LEFT, buff=0.5)
        with self.say("Collect the slopes and you get the Gibbs fundamental form, the most important line of "
                      "thermodynamics: d E equals T d S minus P d V plus mu d N. Temperature, pressure and "
                      "chemical potential are the partial derivatives of E of S, V and N; solved for d S it is "
                      "the entropy representation. Because E is extensive, the Euler equation follows, E "
                      "equals T S minus P V plus mu N. Its differential gives Gibbs-Duhem: the three "
                      "intensive variables are not independent."):
            self.play(Write(g), run_time=2.5)
            self.play(Create(gb[1]), FadeIn(der), run_time=1.5)
            self.play(Write(ent), run_time=2)
            self.wait(self.t_left(0.35))
            self.play(Write(eu), FadeIn(eul), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(Write(gd), FadeIn(gdl), run_time=1.5)
        self.clear_all()


# =========================================================================== 2
class T4C02Potentials(Chapter):
    TITLE = "Potentials and Maxwell relations"

    def construct(self):
        self.card(2, "Potentials and Maxwell relations", "Thermodynamische Potentiale")
        E = lambda S: 0.5 * S ** 2 + 0.5           # convex model E(S); T = S, F = 0.5 - T^2/2
        fax = Axes(x_range=[0, 3.2, 1], y_range=[-4.5, 5.5, 1], x_length=5.4, y_length=5.8,
                   axis_config={"include_ticks": False}).move_to([-2.8, -0.5, 0])
        gax = Axes(x_range=[0, 3.2, 1], y_range=[-4.5, 5.5, 1], x_length=5.0, y_length=5.8,
                   axis_config={"include_ticks": False}).move_to([3.7, -0.5, 0])
        fl = VGroup(MathTex("S", font_size=32).next_to(fax.x_axis, RIGHT, buff=0.1),
                    MathTex("E", font_size=32).next_to(fax.y_axis, UP, buff=0.1),
                    MathTex("T", font_size=32).next_to(gax.x_axis, RIGHT, buff=0.1),
                    MathTex("F", font_size=32).next_to(gax.y_axis, UP, buff=0.1))
        ec = fax.plot(E, x_range=[0, 3.1], color=BLUE_C, stroke_width=4)
        ecl = MathTex("E(S)", font_size=34, color=BLUE_C).next_to(fax.c2p(3.1, E(3.1)), LEFT, buff=0.15)
        T = ValueTracker(1.2)
        tan = always_redraw(lambda: clipped_tangent(fax, T.get_value(), E(T.get_value()), T.get_value(), 0, 3.2,
                                                    color=GREEN_C, stroke_width=3))
        touch = always_redraw(lambda: Dot(fax.c2p(T.get_value(), E(T.get_value())), color=WHITE))
        icpt = always_redraw(lambda: Dot(fax.c2p(0, 0.5 - T.get_value() ** 2 / 2), color=YELLOW, radius=0.1))
        il = always_redraw(lambda: MathTex(r"E-TS", font_size=30, color=YELLOW).next_to(
            fax.c2p(0, 0.5 - T.get_value() ** 2 / 2), LEFT, buff=0.15))
        sl = MathTex(r"\text{slope }T=\frac{\partial E}{\partial S}", font_size=32, color=GREEN_C).move_to(fax.c2p(2.2, -3.4))
        gd = always_redraw(lambda: Dot(gax.c2p(T.get_value(), 0.5 - T.get_value() ** 2 / 2), color=YELLOW))
        with self.say("Entropy is hard to control in the lab; temperature is easy. So we want a function of T "
                      "that contains as much as E of S. Simply substituting T for S loses information, because "
                      "a derivative forgets constants. The Legendre transformation keeps them: describe the "
                      "convex curve E of S by its tangents. The tangent with slope T crosses the energy axis "
                      "at E minus T S."):
            self.play(Create(fax), FadeIn(fl[:2]), Create(ec), FadeIn(ecl), run_time=2)
            self.wait(self.t_left(0.45))
            self.play(Create(tan), FadeIn(touch), FadeIn(sl), run_time=1.5)
            self.play(FadeIn(icpt, scale=2), FadeIn(il), run_time=1)
            self.play(T.animate.set_value(2.2), run_time=self.t_left(0.9))
        seen = [2.2, 2.2]

        def swept():
            seen[0] = min(seen[0], T.get_value()); seen[1] = max(seen[1], T.get_value())
            if seen[1] - seen[0] < 0.01:
                return VMobject()
            return gax.plot(lambda t: 0.5 - t ** 2 / 2, x_range=[seen[0], seen[1], 0.01], color=YELLOW, stroke_width=4)

        trace = always_redraw(swept)
        fdef = MathTex(r"F(T,V,N)=E-TS", r",\qquad S=-\frac{\partial F}{\partial T}", font_size=40).to_edge(UP, buff=0.3)
        fdef[0].set_color(YELLOW)
        with self.say("That intercept is the free energy F, now a function of T, V and N. Sweep the slope and "
                      "plot it. Its derivative gives the entropy back, S equals minus d F by d T, so nothing "
                      "is lost."):
            self.play(Create(gax), FadeIn(fl[2:]), Write(fdef[0]), run_time=1.5)
            self.add(trace, gd)
            self.play(T.animate.set_value(0.05), run_time=self.t_left(0.4))
            self.play(T.animate.set_value(2.9), run_time=self.t_left(0.75))
            self.play(Write(fdef[1]), run_time=1)
        self.clear_all()

        # ---- the family of potentials
        rows = [
            (r"free energy", r"F(T,V,N)=E-TS", r"\mathrm dF=-S\,\mathrm dT-P\,\mathrm dV+\mu\,\mathrm dN"),
            (r"enthalpy", r"H(S,P,N)=E+PV", r"\mathrm dH=T\,\mathrm dS+V\,\mathrm dP+\mu\,\mathrm dN"),
            (r"Gibbs free energy", r"G(T,P,N)=E-TS+PV=\mu N", r"\mathrm dG=-S\,\mathrm dT+V\,\mathrm dP+\mu\,\mathrm dN"),
            (r"grand potential", r"\Phi(T,V,\mu)=E-TS-\mu N=-PV", r"\mathrm d\Phi=-S\,\mathrm dT-P\,\mathrm dV-N\,\mathrm d\mu"),
        ]
        de = ["freie Energie", "Enthalpie", "freie Enthalpie", "gro\\ss kanonisches Potential"]
        cells = []
        for (n, d, df), g in zip(rows, de):
            cells += [VGroup(Tex(n, font_size=30), Tex(f"({g})", font_size=22, color=GREY_B)).arrange(DOWN, buff=0.08),
                      MathTex(d, font_size=34, color=YELLOW), MathTex(df, font_size=32)]
        tab = VGroup(*cells).arrange_in_grid(rows=4, cols=3, buff=(0.5, 0.45), col_alignments="lll")
        tab.scale_to_fit_width(min(tab.width, 13.2)).move_to(UP * 1.0)
        mins = VGroup(
            Tex(r"heat bath ($T$, $V$, $N$ fixed): $F$ is minimal", font_size=32),
            Tex(r"heat and pressure bath ($T$, $P$, $N$): $G$ is minimal", font_size=32),
        ).arrange(DOWN, buff=0.25).next_to(tab, DOWN, buff=0.55)
        mins.set_color(TEAL_B)
        with self.say("Do the same for every pair of conjugate variables, and you get the family of potentials. "
                      "The free energy F of T, V and N. The enthalpy H equals E plus P V, of S, P and N. The "
                      "Gibbs free energy G of T, P and N, which by Euler is simply mu N. And the grand "
                      "potential Phi of T, V and mu, which equals minus P V. Each one is minimal in "
                      "equilibrium when the environment fixes its natural variables: a system in a heat bath "
                      "minimises F; with a pressure bath too, it minimises G."):
            for i in range(4):
                self.play(LaggedStart(*[FadeIn(c, shift=RIGHT * 0.15) for c in cells[3 * i:3 * i + 3]],
                                      lag_ratio=0.3), run_time=1.4)
                self.wait(self.t_left(0.12, minimum=0.3))
            self.play(FadeIn(mins[0]), run_time=1)
            self.play(FadeIn(mins[1]), run_time=1)
        self.clear_all()

        # ---- Maxwell relations and the Helmholtz equation
        m0 = MathTex(r"\mathrm dF=-S\,\mathrm dT-P\,\mathrm dV", font_size=44)
        m1 = MathTex(r"\frac{\partial^2F}{\partial V\,\partial T}=\frac{\partial^2F}{\partial T\,\partial V}",
                     r"\quad\Rightarrow\quad", r"\Big(\frac{\partial S}{\partial V}\Big)_T=\Big(\frac{\partial P}{\partial T}\Big)_V",
                     font_size=44)
        lab1 = Tex("not measurable", font_size=26, color=RED_B)
        lab2 = Tex("equation of state", font_size=26, color=GREEN_B)
        hz = MathTex(r"\Big(\frac{\partial E}{\partial V}\Big)_T=T\Big(\frac{\partial P}{\partial T}\Big)_V-P",
                     font_size=44, color=TEAL_B)
        hzl = Tex("Helmholtz equation", font_size=28, color=GREY_B)
        ex = MathTex(r"\text{ideal gas: }0,\qquad\text{van der Waals: }\ \frac{aN^2}{V^2}", font_size=38)
        col = VGroup(m0, m1, hz, ex).arrange(DOWN, buff=0.7).shift(UP * 0.2)
        m1b = SurroundingRectangle(m1[2], color=YELLOW, buff=0.12, corner_radius=0.08)
        VGroup(lab1, lab2).arrange(RIGHT, buff=0.5).next_to(m1b, DOWN, buff=0.1)
        hzl.next_to(hz, RIGHT, buff=0.4)
        if hzl.get_right()[0] > 7.0:
            hzl.next_to(hz, DOWN, buff=0.15)
        with self.say("Second derivatives do not care about the order of differentiation. Applied to d F, that "
                      "gives a Maxwell relation: d S by d V at constant T equals d P by d T at constant V. The "
                      "left side cannot be measured, the right side comes straight from the equation of state. "
                      "This is the exam's favourite trick."):
            self.play(Write(m0), run_time=1.5)
            self.play(Write(m1[0]), run_time=2)
            self.play(Write(m1[1:]), Create(m1b), run_time=2)
            self.play(FadeIn(lab1), FadeIn(lab2), run_time=1)
        with self.say("One application is the Helmholtz equation: d E by d V at constant T equals T d P by d T "
                      "minus P. For the ideal gas it vanishes, the energy depends on T alone. For the van der "
                      "Waals gas it gives a N squared over V squared: the attraction between the molecules."):
            self.play(FadeOut(lab1), FadeOut(lab2), Write(hz), FadeIn(hzl), run_time=2.5)
            self.wait(self.t_left(0.3))
            self.play(Write(ex), run_time=2)
        self.clear_all()

        # ---- response functions and stability
        resp = VGroup(
            MathTex(r"C_V=T\Big(\frac{\partial S}{\partial T}\Big)_V,\quad C_P=T\Big(\frac{\partial S}{\partial T}\Big)_P", font_size=36),
            MathTex(r"\kappa_T=-\frac1V\Big(\frac{\partial V}{\partial P}\Big)_T,\quad \alpha=\frac1V\Big(\frac{\partial V}{\partial T}\Big)_P", font_size=36),
            MathTex(r"C_P-C_V=\frac{TV\alpha^2}{\kappa_T}", font_size=46, color=YELLOW),
            MathTex(r"\text{ideal gas: }C_P-C_V=NR", font_size=32, color=GREY_B),
            MathTex(r"C_V\ge0,\qquad \kappa_T\ge0", font_size=42, color=TEAL_B),
        ).arrange(DOWN, buff=0.42).move_to([-2.6, 0, 0])
        axV = Axes(x_range=[0, 4, 1], y_range=[-1.6, 1.4, 1], x_length=3.6, y_length=2.1,
                   axis_config={"include_ticks": False}).move_to([4.6, 2.0, 0])
        axT = Axes(x_range=[0, 3, 1], y_range=[-3.5, 1, 1], x_length=3.6, y_length=2.1,
                   axis_config={"include_ticks": False}).move_to([4.6, -1.45, 0])
        fV = axV.plot(lambda v: -np.log(v), x_range=[0.25, 4], color=YELLOW, stroke_width=3.5)
        fT = axT.plot(lambda t: 0.5 - t ** 2 / 2, x_range=[0, 2.8], color=YELLOW, stroke_width=3.5)
        lV = VGroup(MathTex("V", font_size=28).next_to(axV.x_axis, RIGHT, buff=0.08),
                    MathTex("F", font_size=28).next_to(axV.y_axis, UP, buff=0.08),
                    MathTex(r"\frac{\partial^2F}{\partial V^2}=\frac{1}{V\kappa_T}\ge0", font_size=28).next_to(axV, DOWN, buff=0.1))
        lT = VGroup(MathTex("T", font_size=28).next_to(axT.x_axis, RIGHT, buff=0.08),
                    MathTex("F", font_size=28).next_to(axT.y_axis, UP, buff=0.08),
                    MathTex(r"\frac{\partial^2F}{\partial T^2}=-\frac{C_V}{T}\le0", font_size=28).next_to(axT, DOWN, buff=0.1))
        with self.say("Second derivatives of the potentials are the response functions: the heat capacities, the "
                      "isothermal compressibility kappa T, the thermal expansion coefficient alpha. With Maxwell "
                      "relations and implicit differentiation, any of them can be written through three. The "
                      "classic result: C P minus C V equals T V alpha squared over kappa T, which is N R for the "
                      "ideal gas. And stability, F convex in V and concave in T, demands that C V and kappa T "
                      "are positive."):
            self.play(FadeIn(resp[0]), run_time=1)
            self.play(FadeIn(resp[1]), run_time=1)
            self.wait(self.t_left(0.3))
            self.play(Write(resp[2]), run_time=2)
            self.play(FadeIn(resp[3]), run_time=1)
            self.wait(self.t_left(0.35))
            self.play(Create(axV), Create(fV), FadeIn(lV), Create(axT), Create(fT), FadeIn(lT), run_time=2)
            self.play(Write(resp[4]), run_time=1.2)
        self.clear_all()


# =========================================================================== 3
class T4C03Engines(Chapter):
    TITLE = "Heat engines"

    def construct(self):
        self.card(3, "Heat engines", "Wärmekraftmaschinen")
        T1, T2, VA, VB = 2.0, 1.0, 1.0, 2.5
        r = (T1 / T2) ** 1.5
        VC, VD = VB * r, VA * r

        def state(u):
            k, s = min(int(u), 3), u - min(int(u), 3)
            if k == 0:
                return VA * (VB / VA) ** s, T1
            if k == 1:
                t = T1 + (T2 - T1) * s
                return VB * (T1 / t) ** 1.5, t
            if k == 2:
                return VC * (VD / VC) ** s, T2
            t = T2 + (T1 - T2) * s
            return VD * (T2 / t) ** 1.5, t

        S = lambda V, t: np.log(V) + 1.5 * np.log(t)
        pv = Axes(x_range=[0, 8, 1], y_range=[0, 2.4, 1], x_length=6.0, y_length=4.4,
                  axis_config={"include_ticks": False}).move_to([-3.5, -0.6, 0])
        ts = Axes(x_range=[0, 2.5, 1], y_range=[0, 2.6, 1], x_length=5.0, y_length=4.4,
                  axis_config={"include_ticks": False}).move_to([3.7, -0.6, 0])
        labs = VGroup(MathTex("V", font_size=32).next_to(pv.x_axis, RIGHT, buff=0.1),
                      MathTex("P", font_size=32).next_to(pv.y_axis, UP, buff=0.1),
                      MathTex("S", font_size=32).next_to(ts.x_axis, RIGHT, buff=0.1),
                      MathTex("T", font_size=32).next_to(ts.y_axis, UP, buff=0.1))
        cols = [HOT, TEAL_C, COLD, TEAL_C]
        segp, segt = VGroup(), VGroup()
        for k in range(4):
            segp.add(ParametricFunction(lambda s, k=k: pv.c2p(state(k + s)[0], state(k + s)[1] / state(k + s)[0]),
                                        t_range=[0, 0.999, 0.01], color=cols[k], stroke_width=4))
            segt.add(ParametricFunction(lambda s, k=k: ts.c2p(S(*state(k + s)), state(k + s)[1]),
                                        t_range=[0, 0.999, 0.01], color=cols[k], stroke_width=4))
        u = ValueTracker(0)
        dp = always_redraw(lambda: Dot(pv.c2p(state(u.get_value())[0], state(u.get_value())[1] / state(u.get_value())[0]),
                                       color=YELLOW, radius=0.09))
        dt = always_redraw(lambda: Dot(ts.c2p(S(*state(u.get_value())), state(u.get_value())[1]), color=YELLOW, radius=0.09))
        steps = ["isothermal expansion at $T_1$", "adiabatic expansion", "isothermal compression at $T_2$",
                 "adiabatic compression"]
        stepl = [Tex(f"{i + 1}. {s}", font_size=32, color=cols[i]).to_edge(UP, buff=0.35) for i, s in enumerate(steps)]
        t1l = MathTex("T_1", font_size=30, color=HOT).next_to(ts.c2p(0, T1), LEFT, buff=0.1)
        t2l = MathTex("T_2", font_size=30, color=COLD).next_to(ts.c2p(0, T2), LEFT, buff=0.1)
        with self.say("A heat engine runs in a cycle. It takes heat from a hot reservoir at T one, delivers work, "
                      "and must dump heat into a cold reservoir at T two. The Carnot cycle does this reversibly, "
                      "in four steps. Isothermal expansion at T one, taking in heat. Adiabatic expansion, "
                      "cooling the gas to T two. Isothermal compression at T two, giving off heat. And adiabatic "
                      "compression, back to the start."):
            self.play(Create(pv), Create(ts), FadeIn(labs), FadeIn(t1l), FadeIn(t2l), run_time=1.5)
            self.add(dp, dt)
            self.wait(self.t_left(0.25))
            each = self.t_left(0.96) / 4
            for k in range(4):
                self.play(FadeIn(stepl[k]), Create(segp[k]), Create(segt[k]), u.animate.set_value(k + 0.999),
                          rate_func=linear, run_time=each)
                if k < 3:
                    self.remove(stepl[k])
        self.remove(dp, dt)
        self.play(FadeOut(stepl[3]), run_time=0.4)
        pts = [pv.c2p(state(x)[0], state(x)[1] / state(x)[0]) for x in np.linspace(0, 3.999, 400)]
        loop = Polygon(*pts, stroke_width=0, fill_color=WORK, fill_opacity=0.35)
        wl = MathTex(r"W_{\text{out}}=\text{area}", font_size=32, color=WORK).move_to(pv.c2p(4.6, 1.25))
        wl = VGroup(wl, Arrow(wl.get_bottom(), pv.c2p(2.4, 0.62), buff=0.1, color=WORK, stroke_width=3))
        sA, sB = S(VA, T1), S(VB, T1)
        qin = Polygon(ts.c2p(sA, 0), ts.c2p(sB, 0), ts.c2p(sB, T1), ts.c2p(sA, T1), stroke_width=0,
                      fill_color=HOT, fill_opacity=0.25)
        qout = Polygon(ts.c2p(sA, 0), ts.c2p(sB, 0), ts.c2p(sB, T2), ts.c2p(sA, T2), stroke_width=0,
                       fill_color=COLD, fill_opacity=0.45)
        qinl = MathTex(r"Q_{\text{in}}=T_1\Delta S", font_size=30, color=HOT).next_to(ts.c2p((sA + sB) / 2, T1), UP, buff=0.12)
        qoutl = MathTex(r"|Q_{\text{out}}|", font_size=32, color=WHITE).move_to(ts.c2p((sA + sB) / 2, T2 / 2))
        with self.say("In the P V plane, the enclosed area is the work per cycle. In the T S plane the cycle is a "
                      "rectangle. Reversible heat is T d S, so the area under the top edge is the heat taken in, "
                      "and the area under the bottom edge is the heat given off."):
            self.play(FadeIn(loop), FadeIn(wl), run_time=1.5)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(qin), FadeIn(qinl), run_time=1.5)
            self.play(FadeIn(qout), FadeIn(qoutl), run_time=1.5)
        self.clear_all()

        # ---- efficiency: schematic engine with arrow widths set by T2/T1
        ratio = ValueTracker(0.75)
        hot = Rectangle(width=3.0, height=0.8, fill_color=HOT, fill_opacity=0.6, stroke_color=WHITE).move_to([-4.6, 2.6, 0])
        cold = Rectangle(width=3.0, height=0.8, fill_color=COLD, fill_opacity=0.6, stroke_color=WHITE).move_to([-4.6, -2.9, 0])
        hl = MathTex("T_1", font_size=36).move_to(hot)
        cl = MathTex("T_2", font_size=36).move_to(cold)
        eng = Circle(radius=0.6, color=WHITE).move_to([-4.6, -0.15, 0])
        engl = Tex("engine", font_size=24).move_to(eng)

        def arrows():
            eta = 1 - ratio.get_value()
            a_in = Arrow([-4.6, 2.2, 0], [-4.6, 0.45, 0], buff=0, color=HOT, stroke_width=22,
                         max_stroke_width_to_length_ratio=30, max_tip_length_to_length_ratio=0.3)
            a_out = Arrow([-4.6, -0.75, 0], [-4.6, -2.5, 0], buff=0, color=COLD, stroke_width=3 + 19 * (1 - eta),
                          max_stroke_width_to_length_ratio=30, max_tip_length_to_length_ratio=0.3)
            a_w = Arrow([-4.0, -0.15, 0], [-1.6, -0.15, 0], buff=0, color=WORK, stroke_width=3 + 19 * eta,
                        max_stroke_width_to_length_ratio=30, max_tip_length_to_length_ratio=0.25)
            return VGroup(a_in, a_out, a_w)

        arr = always_redraw(arrows)
        al = VGroup(MathTex(r"Q_{\text{in}}", font_size=32, color=HOT).move_to([-3.75, 1.35, 0]),
                    MathTex(r"|Q_{\text{out}}|", font_size=32, color=COLD).move_to([-3.6, -1.65, 0]),
                    MathTex("W", font_size=32, color=WORK).move_to([-2.4, 0.3, 0]))
        etad = always_redraw(lambda: MathTex(rf"\eta={1 - ratio.get_value():.2f}", font_size=36, color=WORK)
                             .move_to([-2.6, -0.85, 0]))
        eqs = VGroup(
            MathTex(r"\frac{Q_{\text{in}}}{T_1}=\frac{|Q_{\text{out}}|}{T_2}", font_size=40),
            MathTex(r"\eta=\frac{W}{Q_{\text{in}}}=1-\frac{T_2}{T_1}", font_size=48, color=YELLOW),
            MathTex(r"\text{irreversible: }\ \eta=\eta_C-\frac{T_2\,\Delta_iS}{Q_{\text{in}}}", font_size=34),
            MathTex(r"100^\circ\text{C}\to20^\circ\text{C}:\ \eta_C=1-\frac{293}{373}=21\%", font_size=34, color=GREY_B),
        ).arrange(DOWN, buff=0.45).move_to([3.3, 0.6, 0])
        etab = SurroundingRectangle(eqs[1], color=YELLOW, buff=0.15, corner_radius=0.08)
        with self.say("The entropy balance does the rest. After one cycle the gas is back where it started, so the "
                      "entropy taken in at T one, Q in over T one, must all leave at T two. Work over heat taken "
                      "in is then one minus T two over T one: the Carnot efficiency. No engine between these two "
                      "reservoirs beats it, and every reversible one reaches it, whatever the working substance. "
                      "Entropy produced inside lowers it. And use absolute temperatures: between a hundred and "
                      "twenty degrees Celsius the limit is twenty-one percent, not eighty."):
            self.play(FadeIn(hot), FadeIn(cold), FadeIn(hl), FadeIn(cl), Create(eng), FadeIn(engl), run_time=1)
            self.add(arr)
            self.play(FadeIn(al), FadeIn(etad), Write(eqs[0]), run_time=1.5)
            self.wait(self.t_left(0.2))
            self.play(Write(eqs[1]), Create(etab), run_time=2)
            self.play(ratio.animate.set_value(0.3), run_time=self.t_left(0.35))
            self.play(FadeIn(eqs[2]), run_time=1)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(eqs[3]), ratio.animate.set_value(293 / 373), run_time=1.5)
        self.play(FadeOut(eqs[2:]), run_time=0.5)
        hp = VGroup(
            MathTex(r"\text{heat pump: }\ \frac{|Q_{\text{out}}|}{W}=\frac{T_1}{T_1-T_2}", font_size=38),
            MathTex(r"0^\circ\text{C}\to20^\circ\text{C}:\ \frac{293}{20}\approx15", font_size=32, color=GREY_B),
            Tex(r"Planck--Kelvin: no cycle turns heat from one reservoir\\ entirely into work", font_size=28),
            Tex(r"Clausius: heat does not flow from cold to hot by itself", font_size=28),
        ).arrange(DOWN, buff=0.35).next_to(etab, DOWN, buff=0.5)
        hp[2:].set_color(TEAL_B)
        for m in hp:
            if m.width > 6.8:
                m.scale_to_fit_width(6.8)
        hp.arrange(DOWN, buff=0.35).next_to(etab, DOWN, buff=0.5).set_x(3.3)
        with self.say("Run the cycle backwards and it is a heat pump. The heat delivered per work is T one over T "
                      "one minus T two: heating a room at twenty degrees with outside air at zero, about fifteen. "
                      "Behind all of this stand the classic forms of the second law: no cycle turns heat from a "
                      "single reservoir entirely into work, and heat does not flow from cold to hot by itself."):
            self.play(Write(hp[0]), run_time=1.5)
            self.play(FadeIn(hp[1]), run_time=1)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(hp[2]), run_time=1)
            self.play(FadeIn(hp[3]), run_time=1)
        self.clear_all()


# =========================================================================== 4
class T4C04Phases(Chapter):
    TITLE = "Phase transitions"

    def construct(self):
        self.card(4, "Phase transitions", "Phasenübergänge")
        ml = lambda t: 1 - 0.6 * t - 0.05 * t ** 2
        mg = lambda t: 2.2 - 1.4 * t - 0.05 * t ** 2
        Ts = 1.5
        ax = Axes(x_range=[0, 3, 1], y_range=[-2.4, 2.0, 1], x_length=6.2, y_length=4.6,
                  axis_config={"include_ticks": False}).move_to([-3.3, -0.6, 0])
        axl = VGroup(MathTex("T", font_size=32).next_to(ax.x_axis, RIGHT, buff=0.1),
                     MathTex(r"\mu=g", font_size=32).next_to(ax.y_axis, UP, buff=0.1))
        cl_ = ax.plot(ml, x_range=[0.3, Ts], color=BLUE_C, stroke_width=4)
        cg_ = ax.plot(mg, x_range=[Ts, 2.8], color=ORANGE, stroke_width=4)
        clm = DashedVMobject(ax.plot(ml, x_range=[Ts, 2.4], color=BLUE_C, stroke_width=2.5), num_dashes=16)
        cgm = DashedVMobject(ax.plot(mg, x_range=[0.75, Ts], color=ORANGE, stroke_width=2.5), num_dashes=16)
        ll = Tex("liquid", font_size=30, color=BLUE_C).next_to(ax.c2p(0.5, ml(0.5)), DOWN, buff=0.2)
        lg = Tex("gas", font_size=30, color=ORANGE).next_to(ax.c2p(2.7, mg(2.7)), LEFT, buff=0.3)
        vline = DashedLine(ax.c2p(Ts, -2.4), ax.c2p(Ts, 2.0), color=GREY_B, stroke_width=2)
        tsl = MathTex("T_*", font_size=30).next_to(ax.c2p(Ts, -2.4), DOWN, buff=0.1)
        sx = Axes(x_range=[0, 3, 1], y_range=[0, 2.2, 1], x_length=5.0, y_length=3.0,
                  axis_config={"include_ticks": False}).move_to([3.9, -1.4, 0])
        sxl = VGroup(MathTex("T", font_size=30).next_to(sx.x_axis, RIGHT, buff=0.1),
                     MathTex(r"s=-\frac{\partial g}{\partial T}", font_size=30).next_to(sx.y_axis, UP, buff=0.1))
        s1 = sx.plot(lambda t: 0.6 + 0.1 * t, x_range=[0.3, Ts], color=BLUE_C, stroke_width=4)
        s2 = sx.plot(lambda t: 1.4 + 0.1 * t, x_range=[Ts, 2.8], color=ORANGE, stroke_width=4)
        jump = DoubleArrow(sx.c2p(Ts, 0.75), sx.c2p(Ts, 1.55), buff=0, color=YELLOW, tip_length=0.15)
        jl = MathTex(r"\Delta s", font_size=30, color=YELLOW).next_to(jump, RIGHT, buff=0.1)
        lat = MathTex(r"\ell=T_*\,\Delta s", font_size=40, color=YELLOW).move_to([3.9, 2.3, 0])
        cont = Tex(r"$g$ continuous, kinked", font_size=30).move_to([3.9, 1.3, 0])
        T = ValueTracker(0.35)
        dot = always_redraw(lambda: Dot(ax.c2p(T.get_value(), min(ml(T.get_value()), mg(T.get_value()))), color=YELLOW))
        with self.say("At given temperature and pressure, a substance chooses the phase with the lowest chemical "
                      "potential, the molar Gibbs free energy. Where two branches cross, the phases coexist. g "
                      "itself is continuous there, but it has a kink, so its derivatives, minus the entropy and "
                      "the volume, jump. That is a discontinuous, or first-order, transition, with the latent "
                      "heat l equals T times delta s."):
            self.play(Create(ax), FadeIn(axl), run_time=1)
            self.play(Create(cl_), Create(cgm), FadeIn(ll), run_time=1.5)
            self.play(Create(cg_), Create(clm), FadeIn(lg), run_time=1.5)
            self.add(dot)
            self.play(T.animate.set_value(2.75), Create(vline), FadeIn(tsl), run_time=self.t_left(0.35))
            self.play(FadeIn(cont), Create(sx), FadeIn(sxl), Create(s1), Create(s2), run_time=1.5)
            self.play(GrowFromCenter(jump), FadeIn(jl), Write(lat), run_time=1.5)
        self.clear_all()

        # ---- PT diagram and Clausius-Clapeyron
        pt = Axes(x_range=[0, 3.6, 1], y_range=[0, 4, 1], x_length=5.6, y_length=5.0,
                  axis_config={"include_ticks": False}).move_to([-3.8, -0.4, 0])
        ptl = VGroup(MathTex("T", font_size=32).next_to(pt.x_axis, RIGHT, buff=0.1),
                     MathTex("P", font_size=32).next_to(pt.y_axis, UP, buff=0.1))
        tp, cp = (1.2, 0.8), (3.0, 3.0)
        k = np.log(3.75) / 1.8
        vap = pt.plot(lambda t: 0.8 * np.exp(k * (t - 1.2)), x_range=[1.2, 3.0], color=WHITE, stroke_width=3.5)
        sub = pt.plot(lambda t: 0.8 * np.exp(2.5 * (t - 1.2)), x_range=[0.3, 1.2], color=WHITE, stroke_width=3.5)
        melt = Line(pt.c2p(*tp), pt.c2p(1.55, 3.9), color=WHITE, stroke_width=3.5)
        wmelt = DashedLine(pt.c2p(*tp), pt.c2p(0.95, 3.9), color=BLUE_B, stroke_width=3)
        wl = Tex("water", font_size=26, color=BLUE_B).next_to(pt.c2p(0.95, 3.9), LEFT, buff=0.1)
        tpd = Dot(pt.c2p(*tp), color=YELLOW)
        cpd = Dot(pt.c2p(*cp), color=RED_C)
        names = VGroup(Tex("solid", font_size=30).move_to(pt.c2p(0.55, 2.4)),
                       Tex("liquid", font_size=30).move_to(pt.c2p(2.2, 3.1)),
                       Tex("gas", font_size=30).move_to(pt.c2p(2.6, 0.6)))
        tpl = Tex("triple point", font_size=24, color=YELLOW).next_to(tpd, RIGHT, buff=0.15).shift(DOWN * 0.2)
        cpl = Tex("critical point", font_size=24, color=RED_C).next_to(cpd, UP, buff=0.12)
        cc = VGroup(
            MathTex(r"\mathrm d\mu_1=\mathrm d\mu_2", font_size=38),
            MathTex(r"-s_1\,\mathrm dT+v_1\,\mathrm dP=-s_2\,\mathrm dT+v_2\,\mathrm dP", font_size=36),
            MathTex(r"\frac{\mathrm dP}{\mathrm dT}\Big|_{\text{coex}}=\frac{\Delta s}{\Delta v}=\frac{\ell}{T\,\Delta v}",
                    font_size=46, color=YELLOW),
            MathTex(r"\text{ice}\to\text{water: }\Delta v<0\ \Rightarrow\ \frac{\mathrm dP}{\mathrm dT}\approx-135\ \frac{\text{bar}}{\text{K}}",
                    font_size=32, color=BLUE_B),
        ).arrange(DOWN, buff=0.6).move_to([3.3, 0.2, 0])
        for m in cc:
            if m.width > 6.6:
                m.scale_to_fit_width(6.6)
        ccb = SurroundingRectangle(cc[2], color=YELLOW, buff=0.12, corner_radius=0.08)
        ccl = Tex("Clausius--Clapeyron", font_size=26, color=GREY_B).next_to(ccb, DOWN, buff=0.06).align_to(ccb, RIGHT)
        with self.say("Along the coexistence line both chemical potentials must change by the same amount. Minus "
                      "s one d T plus v one d P equals the same with index two, so the slope of the line is "
                      "delta s over delta v: the Clausius-Clapeyron equation, d P by d T equals l over T delta "
                      "v. Ice is less dense than water, delta v is negative on melting, so the melting line of "
                      "water leans backwards, at about minus one hundred and thirty-five bar per kelvin."):
            self.play(Create(pt), FadeIn(ptl), Create(sub), Create(vap), Create(melt), run_time=2)
            self.play(FadeIn(names), FadeIn(tpd), FadeIn(cpd), FadeIn(tpl), FadeIn(cpl), run_time=1)
            self.play(Write(cc[0]), run_time=1)
            self.play(Write(cc[1]), run_time=2)
            self.play(Write(cc[2]), Create(ccb), FadeIn(ccl), run_time=2)
            self.wait(self.t_left(0.3))
            self.play(Create(wmelt), FadeIn(wl), FadeIn(cc[3]), run_time=1.5)
        self.clear_all()

        # ---- van der Waals isotherms, unstable part, Maxwell construction
        P = lambda v, t: 8 * t / (3 * v - 1) - 3 / v ** 2
        vx = Axes(x_range=[0.4, 4, 1], y_range=[0, 2, 0.5], x_length=8.0, y_length=5.0,
                  axis_config={"include_ticks": False}).move_to([-2.4, -0.75, 0])
        vxl = VGroup(MathTex(r"v/v_c", font_size=30).next_to(vx.x_axis, RIGHT, buff=0.1),
                     MathTex(r"P/P_c", font_size=30).next_to(vx.y_axis, UP, buff=0.1))

        def iso(t, **kw):
            vs = np.linspace(0.42, 4, 4000)
            v0 = vs[np.argmax(P(vs, t) <= 2.0)]
            return vx.plot(lambda v: P(v, t), x_range=[v0, 4, 0.005], **kw)

        fam = VGroup(*[iso(t, color=tcolor(t, 0.85, 1.2), stroke_width=2.5) for t in (0.85, 0.9, 1.0, 1.1, 1.2)])
        vdw = MathTex(r"\Big(P+\frac{aN^2}{V^2}\Big)(V-Nb)=NRT", font_size=42).to_edge(UP, buff=0.3)
        tg = Tex(r"$T>T_c$", font_size=28, color=RED_B).move_to(vx.c2p(1.6, 1.85))
        tl = Tex(r"$T<T_c$", font_size=28, color=BLUE_B).move_to(vx.c2p(3.2, 0.25))
        with self.say("The van der Waals equation shows how a transition comes out of an equation of state. Above "
                      "the critical temperature its isotherms fall monotonically. Below it they develop a loop, "
                      "and on part of the loop the pressure rises with the volume."):
            self.play(Write(vdw), Create(vx), FadeIn(vxl), run_time=2)
            self.play(LaggedStart(*[Create(c) for c in fam[::-1]], lag_ratio=0.3), FadeIn(tg), FadeIn(tl),
                      run_time=self.t_left(0.9))
        t9, Pst, v1, v2, v3 = 0.9, 0.646998, 0.603402, 1.090527, 2.348842
        sp1, sp2 = 0.71869, 1.52840
        bad = vx.plot(lambda v: P(v, t9), x_range=[sp1, sp2, 0.005], color=RED, stroke_width=6)
        badl = MathTex(r"\frac{\partial P}{\partial V}>0", font_size=30, color=RED).move_to(vx.c2p(1.35, 0.2))
        line = vx.plot(lambda v: Pst, x_range=[v1, v3], color=YELLOW, stroke_width=3)
        g9 = vx.plot(lambda v: P(v, t9), x_range=[v1, v3, 0.005])
        a1 = vx.get_area(g9, x_range=[v1, v2], bounded_graph=line, color=TEAL_C, opacity=0.5)
        a2 = vx.get_area(g9, x_range=[v2, v3], bounded_graph=line, color=TEAL_C, opacity=0.5)
        eq = Tex("equal areas", font_size=30, color=TEAL_B).move_to(vx.c2p(2.6, 1.2))
        mx = VGroup(Tex(r"Maxwell construction", font_size=30, color=YELLOW),
                    MathTex(r"\mu_{\text{liq}}=\mu_{\text{gas}}", font_size=34)).arrange(DOWN, buff=0.15).move_to([4.9, 1.4, 0])
        with self.say("That violates stability, kappa T would be negative, so the homogeneous fluid cannot exist "
                      "there. The real isotherm is flat: liquid and gas coexist at the pressure that makes the two "
                      "enclosed areas equal. This Maxwell construction is the same statement as equal chemical "
                      "potentials."):
            self.play(fam.animate.set_stroke(opacity=0.35), Create(bad), FadeIn(badl), run_time=1.5)
            self.wait(self.t_left(0.35))
            self.play(Create(line), FadeIn(a1), FadeIn(a2), FadeIn(eq), FadeOut(badl), run_time=2)
            self.play(FadeIn(mx), run_time=1)
        cpd2 = Dot(vx.c2p(1, 1), color=RED_C, radius=0.1)
        crit = VGroup(
            MathTex(r"\frac{\partial P}{\partial v}=\frac{\partial^2P}{\partial v^2}=0", font_size=32),
            MathTex(r"v_c=3b,\ \ P_c=\frac{a}{27b^2}", font_size=32),
            MathTex(r"RT_c=\frac{8a}{27b}", font_size=32),
            MathTex(r"\frac{P_cv_c}{RT_c}=\frac38", font_size=38, color=YELLOW),
        ).arrange(DOWN, buff=0.3).move_to([4.9, -1.5, 0])
        with self.say("As the temperature rises, the loop shrinks to a horizontal inflection point: the critical "
                      "point, where d P by d v and its second derivative vanish. There v c is three b, R T c is "
                      "eight a over twenty-seven b, and P c v c over R T c is three eighths, the same for every van "
                      "der Waals gas."):
            self.play(FadeIn(cpd2, scale=2), fam[2].animate.set_stroke(width=5, opacity=1), FadeIn(crit[0]), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(crit[1]), FadeIn(crit[2]), run_time=1.5)
            self.play(Write(crit[3]), run_time=1.5)
        self.clear_all()


# =========================================================================== 5
def binom_pmf(n, p):
    m = np.arange(n + 1)
    lg = gammaln(n + 1) - gammaln(m + 1) - gammaln(n - m + 1) + m * np.log(p) + (n - m) * np.log(1 - p)
    return m, np.exp(lg)


class T4C05Probability(Chapter):
    TITLE = "Probability and the Gaussian"

    def construct(self):
        self.card(5, "Probability and the Gaussian", "Wahrscheinlichkeitsrechnung")
        p = 0.3
        zx = Axes(x_range=[-4, 4, 1], y_range=[0, 0.75, 0.25], x_length=6.2, y_length=3.6,
                  axis_config={"include_ticks": False}).move_to([-3.4, -1.2, 0])
        fx = Axes(x_range=[0, 1, 0.5], y_range=[0, 1.1, 0.5], x_length=5.0, y_length=3.6,
                  axis_config={"include_ticks": False},
                  x_axis_config={"include_ticks": True, "numbers_to_include": [0, 0.5, 1], "font_size": 24}).move_to([3.4, -1.2, 0])
        zl = VGroup(MathTex(r"\frac{m-np}{\sqrt{npq}}", font_size=28).next_to(zx.x_axis, DOWN, buff=0.15),
                    MathTex(r"m/n", font_size=30).next_to(fx.x_axis, RIGHT, buff=0.1))
        gauss = zx.plot(lambda z: np.exp(-z * z / 2) / np.sqrt(2 * np.pi), color=YELLOW, stroke_width=3)

        def bars(n):
            m, f = binom_pmf(n, p)
            sd = np.sqrt(n * p * (1 - p))
            w = 1 / sd
            zg, fg = VGroup(), VGroup()
            for mi, fi in zip(m, f):
                z = (mi - n * p) / sd
                if abs(z) < 3.9 and fi * sd > 1e-3:
                    h = min(fi * sd, 0.75)
                    zg.add(Rectangle(width=zx.x_length * w / 8 * 0.92, height=zx.y_length * h / 0.75, stroke_width=0,
                                     fill_color=BLUE_C, fill_opacity=0.8).move_to(zx.c2p(z, h / 2)))
            fmax = f.max()
            for mi, fi in zip(m, f):
                if fi / fmax > 2e-3:
                    h = fi / fmax
                    fg.add(Rectangle(width=max(fx.x_length / (n + 1) * 0.85, 0.012), height=fx.y_length * h / 1.1,
                                     stroke_width=0, fill_color=GREEN_C, fill_opacity=0.85).move_to(fx.c2p(mi / n, h / 2)))
            return zg, fg

        ns = [5, 10, 20, 50, 100, 300]
        zg, fg = bars(ns[0])
        nl = MathTex(r"n=5", font_size=36).move_to([0.1, 1.2, 0])
        top = VGroup(
            MathTex(r"f_n(m)=\binom nm p^m q^{n-m}", font_size=40),
            MathTex(r"\langle m\rangle=np,\quad \sigma^2=npq,\quad \frac{\sigma}{\langle m\rangle}\propto\frac{1}{\sqrt n}", font_size=38),
        ).arrange(DOWN, buff=0.3).to_edge(UP, buff=0.35)
        with self.say("Statistical physics needs one piece of probability above all. Take n independent two-state "
                      "units, say magnetic dipoles that point up with probability p. The number m pointing up "
                      "follows the binomial distribution: n choose m, p to the m, q to the n minus m. Its mean is "
                      "n p, its variance n p q. So the width grows like the square root of n, but relative to the "
                      "mean it shrinks like one over the square root of n."):
            self.play(Write(top[0]), run_time=2)
            self.play(Create(zx), Create(fx), FadeIn(zl), FadeIn(zg), FadeIn(fg), FadeIn(nl), run_time=1.5)
            self.play(Write(top[1]), run_time=2)
            each = self.t_left(0.9) / 3
            for n in ns[1:4]:
                zg2, fg2 = bars(n)
                self.play(Transform(zg, zg2), Transform(fg, fg2),
                          Transform(nl, MathTex(f"n={n}", font_size=36).move_to(nl)), run_time=each)
        gl = MathTex(r"\text{Gaussian}", font_size=30, color=YELLOW).next_to(zx.c2p(1.6, 0.3), UR, buff=0.05)
        st = VGroup(MathTex(r"n!\approx n^ne^{-n}\sqrt{2\pi n}", font_size=36),
                    MathTex(r"n=10^{23}:\ \ \frac{\sigma}{\langle m\rangle}\approx3\times10^{-12}", font_size=36, color=YELLOW)
                    ).arrange(DOWN, buff=0.3).move_to([0.1, 1.75, 0])
        with self.say("For large n the binomial turns into a Gaussian, the de Moivre-Laplace theorem, which you "
                      "derive with Stirling's formula: n factorial is about n to the n, e to the minus n, root two "
                      "pi n. For ten to the twenty-three particles, the relative width is three times ten to the "
                      "minus twelve. That is how a probabilistic theory produces deterministic thermodynamics."):
            self.play(FadeOut(top), nl.animate.move_to([0.1, 2.9, 0]), run_time=0.8)
            self.play(Create(gauss), FadeIn(gl), run_time=1.5)
            zg2, fg2 = bars(ns[4])
            self.play(Transform(zg, zg2), Transform(fg, fg2),
                      Transform(nl, MathTex(f"n={ns[4]}", font_size=36).move_to(nl)), run_time=1.5)
            self.play(Write(st[0]), run_time=1.5)
            self.wait(self.t_left(0.4))
            zg2, fg2 = bars(ns[5])
            self.play(Transform(zg, zg2), Transform(fg, fg2),
                      Transform(nl, MathTex(f"n={ns[5]}", font_size=36).move_to(nl)), Write(st[1]), run_time=2)
        self.clear_all()

        # ---- central limit theorem: standardised sum of exponential variables
        cx = Axes(x_range=[-3, 4, 1], y_range=[0, 1.0, 0.5], x_length=7.0, y_length=4.2,
                  axis_config={"include_ticks": False}).move_to([-2.8, -1.2, 0])
        cxl = MathTex(r"Z_n", font_size=32).next_to(cx.x_axis, RIGHT, buff=0.1)

        def dens(n):
            def f(z):
                x = n + np.sqrt(n) * z
                if x <= 0:
                    return 0.0
                return np.sqrt(n) * np.exp((n - 1) * np.log(x) - x - gammaln(n))
            lo = max(-3.0, -np.sqrt(n) + 1e-3)
            return cx.plot(lambda z: min(f(z), 1.0), x_range=[lo, 4, 0.01], color=BLUE_C, stroke_width=4)

        g = cx.plot(lambda z: np.exp(-z * z / 2) / np.sqrt(2 * np.pi), x_range=[-3, 4, 0.01], color=YELLOW, stroke_width=3)
        cur = dens(1)
        nlab = MathTex(r"n=1", font_size=36, color=BLUE_C).move_to(cx.c2p(2.6, 0.85))
        clt = VGroup(
            MathTex(r"Z_n=\frac{X_1+\dots+X_n-n\mu}{\sigma\sqrt n}\ \rightsquigarrow\ N(0,1)", font_size=36),
            MathTex(r"\kappa^{(j)}(Z_n)\propto n^{1-j/2}", font_size=36),
            MathTex(r"\int e^{-ax^2+bx}\,\mathrm dx=\sqrt{\frac{\pi}{a}}\,e^{b^2/4a}", font_size=36, color=TEAL_B),
            Tex(r"Cauchy: no variance, no CLT", font_size=30, color=RED_B),
        ).arrange(DOWN, buff=0.5).move_to([3.9, 0.4, 0])
        for m in clt:
            if m.width > 5.4:
                m.scale_to_fit_width(5.4)
        src = Tex(r"$X_i$ exponential", font_size=28, color=GREY_B).next_to(cx, UP, buff=0.15).align_to(cx, LEFT)
        with self.say("This is not special to coin flips. The central limit theorem says that the sum of many "
                      "independent variables with finite variance is Gaussian, whatever their own distribution. "
                      "Here they are exponential, as on sheet one. The proof uses cumulants: for the standardised "
                      "sum, the j-th cumulant falls like n to the one minus j over two, so only mean and variance "
                      "survive."):
            self.play(Create(cx), FadeIn(cxl), FadeIn(src), Create(cur), FadeIn(nlab), run_time=1.5)
            self.play(Create(g), Write(clt[0]), run_time=2)
            each = self.t_left(0.75) / 4
            for n in (2, 4, 10, 40):
                self.play(Transform(cur, dens(n)), Transform(nlab, MathTex(f"n={n}", font_size=36, color=BLUE_C).move_to(nlab)),
                          run_time=each)
            self.play(Write(clt[1]), run_time=1.2)
        with self.say("Keep the Gaussian integral with a completed square at hand; every later chapter uses it. "
                      "And the assumption matters: the Cauchy distribution has no variance, and its sample mean "
                      "never settles."):
            self.play(Write(clt[2]), run_time=2)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(clt[3]), run_time=1)
        self.clear_all()
