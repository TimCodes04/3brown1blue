"""E3 Optik, 3-minute chapter videos for chapters 1-5
(waves, EM waves, superposition and Fourier analysis, coherence, light-matter interaction)."""
from chapter_common import *

FAINT = {"stroke_opacity": 0.4, "include_ticks": False}


def flat_axes(xr, yr, xl, yl, **kw):
    return Axes(x_range=xr, y_range=yr, x_length=xl, y_length=yl, axis_config=dict(FAINT), **kw)


# =========================================================================== c01
class E3Ch01Waves(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c01"
    TITLE = "Waves"

    def construct(self):
        self.intro("Wellen", "A wave is a pattern that travels while the medium only moves in place. "
                             "This chapter sets up the language of the course: phase velocity, the wave "
                             "equation, and the dispersion relation.")

        # ---- harmonic wave, phase velocity
        ax = flat_axes([0, 12, 1], [-1.3, 1.3, 1], 12, 2.8).shift(DOWN * 1.2)
        lam, v = 4.0, 1.0
        k = 2 * PI / lam
        w = k * v
        t = ValueTracker(0)
        wave = always_redraw(lambda: ax.plot(lambda x: np.sin(k * x - w * t.get_value()), x_range=[0, 12, 0.02],
                                             color=EC, stroke_width=3.5))

        def crests():
            g = VGroup()
            x0 = (PI / 2 + w * t.get_value()) / k
            for m in range(-12, 12):
                x = x0 + m * lam
                if 0.05 < x < 11.95:
                    g.add(Dot(ax.c2p(x, 1), color=YELLOW, radius=0.09))
            return g

        cr = always_redraw(crests)
        xm = 6.6
        track = Line(ax.c2p(xm, -1.1), ax.c2p(xm, 1.1), color=BLUE_C, stroke_width=2, stroke_opacity=0.4)
        mp = always_redraw(lambda: Dot(ax.c2p(xm, np.sin(k * xm - w * t.get_value())), color=BLUE_C, radius=0.12))
        mpl = Tex("medium", font_size=28, color=BLUE_C).next_to(ax.c2p(xm, -1.1), DOWN, buff=0.12)
        br = BraceBetweenPoints(ax.c2p(1, 1.15), ax.c2p(5, 1.15), UP)
        brl = MathTex(r"\lambda", font_size=36).next_to(br, UP, buff=0.08)
        f1 = MathTex(r"A(x,t)=A_0\sin(kx-\omega t)", r",\qquad k=\frac{2\pi}{\lambda},\quad \omega=2\pi\nu",
                     font_size=42).to_edge(UP, buff=0.4)
        f2 = MathTex(r"kx-\omega t=\text{const}\ \Rightarrow\ ", r"v_\text{ph}=\frac{\mathrm dx}{\mathrm dt}=\frac{\omega}{k}=\nu\lambda",
                     font_size=42).next_to(f1, DOWN, buff=0.35)
        f2[1].set_color(YELLOW)
        with self.say("Start with a harmonic wave, A zero sine of k x minus omega t. The wave number k is two pi "
                      "over lambda, the angular frequency omega is two pi nu. Follow a crest: its phase stays "
                      "constant, and that gives the phase velocity (Phasengeschwindigkeit), omega over k, "
                      "which is nu times lambda."):
            self.play(Create(ax), Write(f1), run_time=1.5)
            self.play(Create(wave), FadeIn(cr), GrowFromCenter(br), FadeIn(brl), run_time=1.5)
            self.play(Write(f2), run_time=2)
            self.play(FadeOut(br), FadeOut(brl), run_time=0.5)
            self.play(t.animate.set_value(self.t_left()), rate_func=linear, run_time=self.t_left())
        f3 = MathTex(r"A_0\sin(kx+\omega t)\ \Rightarrow\ \text{runs towards }-x", font_size=38,
                     color=TEAL_C).next_to(f2, DOWN, buff=0.3)
        with self.say("The pattern moves, the medium does not: the yellow crests travel at v phase, the blue "
                      "point only goes up and down. With minus omega t the wave runs towards plus x; with plus "
                      "omega t, towards minus x."):
            self.play(Create(track), FadeIn(mpl), t.animate.increment_value(3), rate_func=linear, run_time=3)
            self.add(mp)
            self.play(t.animate.increment_value(self.t_left(0.45)), rate_func=linear, run_time=self.t_left(0.45))
            self.play(Write(f3), run_time=1.2)
            t0 = t.get_value()
            self.play(t.animate.set_value(t0 - self.t_left()), rate_func=linear, run_time=self.t_left())
        self.clear_all()

        # ---- wave equation, general solution, superposition
        ax2 = flat_axes([0, 12], [-0.9, 1.5], 12, 2.6).shift(DOWN * 1.4)
        s = ValueTracker(0)
        fpul = lambda x: np.exp(-(x - 2 - s.get_value()) ** 2 / 0.5)
        gpul = lambda x: -0.65 * np.exp(-(x - 10 + s.get_value()) ** 2 / 0.25)
        cf = always_redraw(lambda: DashedVMobject(ax2.plot(fpul, x_range=[0, 12, 0.02], color=BLUE_C), num_dashes=60))
        cg = always_redraw(lambda: DashedVMobject(ax2.plot(gpul, x_range=[0, 12, 0.02], color=ORANGE), num_dashes=60))
        csum = always_redraw(lambda: ax2.plot(lambda x: fpul(x) + gpul(x), x_range=[0, 12, 0.02], color=WHITE,
                                              stroke_width=3.5))
        lf = MathTex(r"f(x-v_\text{ph}t)", font_size=32, color=BLUE_C).move_to(ax2.c2p(2, 1.35))
        lg = MathTex(r"g(x+v_\text{ph}t)", font_size=32, color=ORANGE).move_to(ax2.c2p(10, -0.95)).shift(UP * 0.0)
        we = MathTex(r"\frac{\partial^2A}{\partial t^2}=v_\text{ph}^2\,\frac{\partial^2A}{\partial x^2}", font_size=46)
        we.to_edge(UP, buff=0.4)
        gs = MathTex(r"A(x,t)=f(x-v_\text{ph}t)+g(x+v_\text{ph}t)", font_size=42).next_to(we, DOWN, buff=0.35)
        with self.say("Every wave here obeys the wave equation, d'Alembert's equation: the second time "
                      "derivative equals v phase squared times the second space derivative. Any shape f of x "
                      "minus v t solves it, a pulse moving without changing shape. The equation is linear, so "
                      "solutions add: two pulses pass straight through each other."):
            self.play(Write(we), Create(ax2), run_time=2)
            self.play(Create(cf), Create(cg), Create(csum), FadeIn(lf), FadeIn(lg), run_time=1.5)
            self.play(Write(gs), run_time=1.5)
            self.play(FadeOut(lf), FadeOut(lg), run_time=0.4)
            self.play(s.animate.set_value(8), rate_func=linear, run_time=self.t_left())
        self.clear_all()

        ax3 = flat_axes([0, 12], [-1.4, 1.4], 12, 2.8).shift(DOWN * 1.3)
        tt = ValueTracker(0)
        a0 = 0.6
        wr = always_redraw(lambda: DashedVMobject(ax3.plot(lambda x: a0 * np.sin(k * x - w * tt.get_value()),
                                                           x_range=[0, 12, 0.03], color=BLUE_C), num_dashes=50))
        wl = always_redraw(lambda: DashedVMobject(ax3.plot(lambda x: a0 * np.sin(k * x + w * tt.get_value()),
                                                           x_range=[0, 12, 0.03], color=ORANGE), num_dashes=50))
        sw = always_redraw(lambda: ax3.plot(lambda x: 2 * a0 * np.sin(k * x) * np.cos(w * tt.get_value()),
                                            x_range=[0, 12, 0.03], color=WHITE, stroke_width=4))
        nodes = VGroup(*[Dot(ax3.c2p(x, 0), color=YELLOW, radius=0.09) for x in np.arange(0, 12.1, 2)])
        nb = BraceBetweenPoints(ax3.c2p(4, -1.3), ax3.c2p(6, -1.3), DOWN)
        nbl = MathTex(r"\lambda/2", font_size=32).next_to(nb, DOWN, buff=0.08)
        swf = MathTex(r"A_0\sin(kx-\omega t)+A_0\sin(kx+\omega t)", r"=2A_0\sin(kx)\cos(\omega t)", font_size=42)
        swf.to_edge(UP, buff=0.5)
        swf[1].set_color(YELLOW)
        ndl = Tex(r"nodes (Knoten) at $x=m\lambda/2$", font_size=32, color=YELLOW).next_to(swf, DOWN, buff=0.3)
        with self.say("Add two equal waves running in opposite directions, and space and time separate: two A "
                      "zero sine k x times cosine omega t. That is a standing wave (stehende Welle). Its nodes "
                      "never move, and neighbouring nodes are half a wavelength apart."):
            self.play(Create(ax3), Create(wr), Create(wl), Write(swf[0]), run_time=1.5)
            self.add(sw)
            self.play(tt.animate.set_value(2), Write(swf[1]), rate_func=linear, run_time=2)
            self.play(FadeIn(nodes), GrowFromCenter(nb), FadeIn(nbl), FadeIn(ndl),
                      tt.animate.set_value(3.5), rate_func=linear, run_time=1.5)
            self.play(tt.animate.set_value(3.5 + self.t_left()), rate_func=linear, run_time=self.t_left())
        self.clear_all()

        # ---- dispersion relation with a restoring term
        axw = Axes(x_range=[0, 3, 1], y_range=[0, 3.3, 1], x_length=5.2, y_length=5.0,
                   axis_config={"include_ticks": False}).move_to([-3.9, -0.5, 0])
        xk = MathTex("k", font_size=34).next_to(axw.x_axis, RIGHT, buff=0.1)
        yw = MathTex(r"\omega", font_size=34).next_to(axw.y_axis, UP, buff=0.1)
        disp = axw.plot(lambda q: np.sqrt(1 + q ** 2), x_range=[0, 3, 0.01], color=YELLOW, stroke_width=4)
        light = DashedVMobject(axw.plot(lambda q: q, x_range=[0, 3.0], color=GREY_B), num_dashes=30)
        ll = MathTex(r"\omega=v_0k", font_size=28, color=GREY_B).next_to(axw.c2p(2.7, 2.7), DR, buff=0.05)
        cut = DashedLine(axw.c2p(0, 1), axw.c2p(3, 1), color=TEAL_C)
        cutl = Tex(r"cut-off $\omega_0$", font_size=28, color=TEAL_C).next_to(axw.c2p(3, 1), UP, buff=0.08).shift(LEFT * 0.5)
        kk = ValueTracker(0.4)
        wdot = always_redraw(lambda: Dot(axw.c2p(kk.get_value(), np.sqrt(1 + kk.get_value() ** 2)), color=RED_C))
        wline = always_redraw(lambda: Line(axw.c2p(0, 0), axw.c2p(kk.get_value(), np.sqrt(1 + kk.get_value() ** 2)),
                                           color=RED_C, stroke_width=2.5))
        vpl = MathTex(r"\text{slope}=v_\text{ph}>v_0", font_size=30, color=RED_C).move_to(axw.c2p(1.0, 3.1))
        pde = MathTex(r"\frac{\partial^2u}{\partial t^2}=v_0^2\,\frac{\partial^2u}{\partial x^2}", r"-\omega_0^2u",
                      font_size=42).move_to([3.3, 2.7, 0])
        pde[1].set_color(TEAL_C)
        ans = MathTex(r"u\propto e^{i(kx-\omega t)}:\quad \partial_t\to-i\omega,\ \ \partial_x\to ik",
                      font_size=36).move_to([3.3, 1.3, 0])
        rel = MathTex(r"\omega^2=\omega_0^2+v_0^2k^2", font_size=48, color=YELLOW).move_to([3.3, 0.1, 0])
        relb = SurroundingRectangle(rel, color=YELLOW, buff=0.15, corner_radius=0.08)
        dsp = Tex(r"$v_\text{ph}$ depends on $\lambda$: dispersive", font_size=32).move_to([3.3, -1.1, 0])
        with self.say("Now tie every element to a fixed frame as well, like the chain of pendulums on sheet "
                      "two. The wave equation gains a term, minus omega zero squared u. Insert the plane wave e "
                      "to the i, k x minus omega t: each time derivative gives minus i omega, each space "
                      "derivative i k. Out comes the dispersion relation: omega squared equals omega zero squared "
                      "plus v zero squared k squared. The phase velocity now depends on the wavelength: the "
                      "medium is dispersive."):
            self.play(Write(pde), run_time=2)
            self.play(Create(axw), FadeIn(xk), FadeIn(yw), Create(light), FadeIn(ll), run_time=1.5)
            self.play(Write(ans), run_time=2)
            self.play(Write(rel), Create(relb), Create(disp), Create(cut), FadeIn(cutl), run_time=2.5)
            self.play(FadeIn(wdot), Create(wline), FadeIn(vpl), FadeIn(dsp), run_time=1)
            self.play(kk.animate.set_value(2.6), run_time=self.t_left(0.55))
            self.play(kk.animate.set_value(0.15), run_time=self.t_left())
        self.clear_all()

        # ---- driving above and below the cut-off: chain of oscillators
        tc = ValueTracker(0)          # drive phase
        wr2 = ValueTracker(0.6)       # omega/omega_0 of the lower row
        v0, w0 = 1.5, 2.5
        xs = np.linspace(0, 11.5, 26)
        xd = -5.8
        kap = lambda: np.sqrt(w0 ** 2 - (wr2.get_value() * w0) ** 2) / v0

        def chain(y0, travelling):
            def make():
                ph = tc.get_value()
                if travelling:
                    kd = np.sqrt((1.6 * w0) ** 2 - w0 ** 2) / v0
                    u = 0.6 * np.cos(kd * xs - ph)
                else:
                    u = 0.6 * np.exp(-kap() * xs) * np.cos(ph)
                pts = [np.array([xd + x, y0 + uu, 0]) for x, uu in zip(xs, u)]
                g = VGroup(VMobject().set_points_as_corners(pts).set_stroke(GREY_B, 1.5))
                for p in pts:
                    g.add(Dot(p, radius=0.08, color=BLUE_C))
                g[1].set_color(RED_C).scale(1.4)
                return g
            return make

        y1, y2 = 1.55, -0.85
        r1 = always_redraw(chain(y1, True))
        r2 = always_redraw(chain(y2, False))
        base = VGroup(*[DashedLine([xd, y, 0], [xd + 11.5, y, 0], color=GREY_D, stroke_width=1.5) for y in (y1, y2)])
        env = always_redraw(lambda: VGroup(*[DashedVMobject(FunctionGraph(
            lambda x, sg=sg: y2 + sg * 0.6 * np.exp(-kap() * (x - xd)), x_range=[xd, xd + 11.5], color=YELLOW),
            num_dashes=40) for sg in (1, -1)]))
        dep = always_redraw(lambda: DashedLine([xd + 1 / kap(), y2 - 0.75, 0], [xd + 1 / kap(), y2 + 0.75, 0],
                                               color=YELLOW, stroke_width=2))
        depl = always_redraw(lambda: MathTex(r"1/\kappa", font_size=28, color=YELLOW).next_to(
            [xd + 1 / kap(), y2 - 0.75, 0], DOWN, buff=0.08))
        la = Tex(r"$\omega=1.6\,\omega_0>\omega_0$: travelling wave", font_size=32).move_to([-3.2, 2.6, 0])
        lb = Tex(r"$\omega<\omega_0$: evanescent, all in phase", font_size=32).move_to([-2.9, 0.15, 0])
        lbr = always_redraw(lambda: MathTex(rf"\omega/\omega_0={wr2.get_value():.2f}", font_size=32,
                                            color=YELLOW).next_to(lb, RIGHT, buff=0.5))
        drv = Tex("drive", font_size=26, color=RED_C).move_to([xd, 3.15, 0])
        ev = MathTex(r"k=i\kappa:\quad u=u_0\,e^{-\kappa x}\cos\omega t,\qquad \frac1\kappa=\frac{v_0}{\sqrt{\omega_0^2-\omega^2}}",
                     font_size=40).move_to([0, -2.6, 0])
        exm = MathTex(r"v_0=2\cdot10^8\ \text{m/s},\ f_0=100\ \text{MHz},\ f=60\ \text{MHz}\ \Rightarrow\ \frac1\kappa=0.40\ \text{m}",
                      font_size=34, color=GREY_B).move_to([0, -3.55, 0])
        rate = 2.5
        with self.say("Drive it below the cut-off omega zero, and k becomes imaginary, k equals i kappa. The "
                      "wave turns into u zero e to the minus kappa x, times cosine omega t: every element swings "
                      "in phase, and the amplitude just dies away. An evanescent field, with depth one over kappa, "
                      "v zero over the root of omega zero squared minus omega squared. A line with v zero of two "
                      "times ten to the eight metres per second and a hundred megahertz cut-off, driven at sixty "
                      "megahertz, reaches forty centimetres."):
            self.play(FadeIn(base), FadeIn(r1), FadeIn(r2), FadeIn(la), FadeIn(lb), FadeIn(drv), run_time=1)
            self.play(tc.animate.set_value(5 * rate), rate_func=linear, run_time=5)
            self.play(Write(ev), FadeIn(env), FadeIn(dep), FadeIn(depl), FadeIn(lbr),
                      tc.animate.increment_value(3 * rate), rate_func=linear, run_time=3)
            T = self.t_left(0.5)
            self.play(wr2.animate.set_value(0.95), tc.animate.increment_value(T * rate), rate_func=linear, run_time=T)
            self.play(FadeIn(exm), wr2.animate.set_value(0.6), tc.animate.increment_value(1.5 * rate),
                      rate_func=linear, run_time=1.5)
            self.play(tc.animate.increment_value(self.t_left() * rate), rate_func=linear, run_time=self.t_left())
        pit = Tex(r"imaginary $k$ is \textbf{not} absorption: no energy is dissipated", font_size=34, color=YELLOW)
        pit.move_to(exm)
        pitb = SurroundingRectangle(pit, color=YELLOW, buff=0.12, corner_radius=0.08)
        with self.say("Careful: an imaginary k is not absorption. Nothing is dissipated; the medium cannot carry "
                      "the wave and sends the energy back. You will meet this again in metals, total internal "
                      "reflection and waveguides."):
            self.play(FadeOut(exm), FadeIn(pit), Create(pitb), tc.animate.increment_value(1.2 * rate),
                      rate_func=linear, run_time=1.2)
            self.play(wr2.animate.set_value(0.85), tc.animate.increment_value(self.t_left() * rate), rate_func=linear,
                      run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$v_\text{ph}=\omega/k=\nu\lambda$; \ $kx-\omega t$ runs towards $+x$",
             "Phase velocity: omega over k."),
            (r"any $f(x\mp v_\text{ph}t)$ solves the wave equation; solutions add",
             "Any f of x minus v t is a wave, and waves add."),
            (r"plane-wave ansatz $\Rightarrow$ dispersion relation, e.g.\ $\omega^2=\omega_0^2+v_0^2k^2$",
             "The plane-wave ansatz gives the dispersion relation."),
            (r"below a cut-off: $k=i\kappa$, evanescent, not absorption",
             "Below a cut-off: evanescent, not absorbed."),
        ])


# =========================================================================== c02
class E3Ch02EMWaves(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c02"
    TITLE = "Electromagnetic waves"

    def construct(self):
        self.intro("Elektromagnetische Wellen",
                   "Maxwell's equations predict light. From them you get the wave equation, the speed of light "
                   "and the refractive index, the geometry of E, B and k, and the intensity, which is all a "
                   "detector ever measures.")

        # ---- derivation
        asm = Tex(r"linear, isotropic, no free charges or currents", font_size=30, color=GREY_B).to_edge(UP, buff=0.35)
        l1 = MathTex(r"\nabla\times(\nabla\times\mathbf E)=", r"\nabla(\nabla\cdot\mathbf E)",
                     r"-\Delta\mathbf E=-\frac{\partial}{\partial t}\,\nabla\times\mathbf B", font_size=42)
        l1.next_to(asm, DOWN, buff=0.4)
        l2 = MathTex(r"\nabla\cdot\mathbf E=0", r",\qquad \nabla\times\mathbf H=\varepsilon\varepsilon_0\,"
                     r"\frac{\partial\mathbf E}{\partial t}", font_size=42).next_to(l1, DOWN, buff=0.45)
        l3 = MathTex(r"\Delta\mathbf E=\mu\mu_0\varepsilon\varepsilon_0\,\frac{\partial^2\mathbf E}{\partial t^2}",
                     font_size=50, color=YELLOW).next_to(l2, DOWN, buff=0.55)
        l3b = SurroundingRectangle(l3, color=YELLOW, buff=0.15, corner_radius=0.08)
        l4 = MathTex(r"c=\frac{1}{\sqrt{\varepsilon_0\mu_0}},\qquad v_\text{ph}=\frac{c}{n},\qquad n=\sqrt{\varepsilon\mu}",
                     font_size=44).next_to(l3, DOWN, buff=0.55)
        cross = Cross(l1[1], stroke_color=RED_C, stroke_width=4)
        with self.say("Assume a linear, isotropic medium without free charges and currents. Take the curl of "
                      "Faraday's law. The divergence of E vanishes, and Ampere's law replaces the curl of H by "
                      "epsilon epsilon zero times the time derivative of E. What is left is a wave equation: "
                      "the Laplacian of E equals mu mu zero epsilon epsilon zero times the second time derivative "
                      "of E. Read off the speed: c equals one over the square root of epsilon zero mu zero, and "
                      "in a medium c over n, with the refractive index (Brechungsindex) n, the square root of "
                      "epsilon mu."):
            self.play(FadeIn(asm), Write(l1), run_time=2.5)
            self.play(Write(l2), run_time=2)
            self.play(Create(cross), Indicate(l2[0], color=RED_C), run_time=1.5)
            self.wait(self.t_left(0.25))
            self.play(TransformFromCopy(VGroup(l1, l2), l3), Create(l3b), run_time=2)
            self.wait(self.t_left(0.35))
            self.play(Write(l4), run_time=2)
        top = VGroup(VGroup(l3, l3b), l4)
        self.play(FadeOut(VGroup(asm, l1, l2, cross)), top.animate.arrange(RIGHT, buff=0.8).scale(0.85)
                  .to_edge(UP, buff=0.4), run_time=1)

        # ---- wave entering glass: frequency fixed, wavelength shrinks
        O = np.array([-6.6, -0.9, 0])
        s_g = 6.4
        lam0 = 2.4
        k0 = 2 * PI / lam0
        t = ValueTracker(0)
        ng = ValueTracker(1.0)

        def ph(s):
            return k0 * s if s < s_g else k0 * s_g + ng.get_value() * k0 * (s - s_g)

        def amp(s):
            return 1.3 if s < s_g else 1.3 * 2 / (1 + ng.get_value())

        ew = always_redraw(lambda: ParametricFunction(lambda s: O + RIGHT * s + UP * amp(s) * np.cos(ph(s) - t.get_value()),
                                                      t_range=[0, 13.2, 0.02], color=EC, stroke_width=3.5))
        glass = Rectangle(width=13.2 - s_g + 0.2, height=3.6, stroke_width=0, fill_color=GLASS, fill_opacity=0.4)
        glass.move_to(O + RIGHT * (s_g + (13.2 - s_g) / 2 + 0.1))
        gl = MathTex(r"n=1.5", font_size=34).move_to(glass.get_corner(UR) + np.array([-0.6, -0.4, 0]))
        b0 = BraceBetweenPoints(O + RIGHT * 1.0 + UP * 1.5, O + RIGHT * (1.0 + lam0) + UP * 1.5, UP)
        b0l = MathTex(r"\lambda_0", font_size=34).next_to(b0, UP, buff=0.08)
        b1 = BraceBetweenPoints(O + RIGHT * 8.0 + UP * 1.5, O + RIGHT * (8.0 + lam0 / 1.5) + UP * 1.5, UP)
        b1l = MathTex(r"\lambda=\lambda_0/n", font_size=34).next_to(b1, UP, buff=0.08)
        nu = Tex(r"$\nu$ stays the same", font_size=32, color=TEAL_C).move_to(O + RIGHT * 3.2 + DOWN * 1.9)
        with self.say("At an interface the fields must match at every instant, so the frequency stays the same, "
                      "and the wavelength shrinks to lambda zero over n."):
            self.play(Create(ew), run_time=1)
            self.play(FadeIn(glass), FadeIn(gl), ng.animate.set_value(1.5), t.animate.increment_value(3),
                      run_time=2.5)
            self.play(GrowFromCenter(b0), FadeIn(b0l), GrowFromCenter(b1), FadeIn(b1l), FadeIn(nu),
                      t.animate.increment_value(2), rate_func=linear, run_time=2)
            self.play(t.animate.increment_value(self.t_left() * 2), rate_func=linear, run_time=self.t_left())
        wat = MathTex(r"\text{water: }\varepsilon_\text{DC}\approx80,\ \sqrt{80}\approx8.9,\ \text{but }n_\text{vis}=1.33",
                      font_size=36, color=YELLOW).move_to([2.6, -3.4, 0])
        with self.say("One trap: water has a static epsilon of eighty, yet n is one point three three, not nine. "
                      "Epsilon depends on frequency, and the slow molecular dipoles cannot follow light."):
            self.play(Write(wat), t.animate.increment_value(3), rate_func=linear, run_time=2)
            self.play(t.animate.increment_value(self.t_left() * 2), rate_func=linear, run_time=self.t_left())
        self.clear_all()

        # ---- plane wave: transverse, E x B along k
        O = LEFT * 5.6 + DOWN * 1.3
        axis = Arrow(O + LEFT * 0.2, O + RIGHT * 11.4, buff=0, stroke_width=3, color=GREY_B,
                     max_tip_length_to_length_ratio=0.02)
        klab = MathTex(r"\mathbf k", font_size=40, color=GREY_B).next_to(axis.get_end(), DOWN, buff=0.15)
        tp = ValueTracker(0)
        kp = 2 * PI / 3.0
        dvec = np.array([0.5, -0.4, 0])
        E = always_redraw(lambda: ParametricFunction(lambda s: O + RIGHT * s + UP * 1.4 * np.cos(kp * s - tp.get_value()),
                                                     t_range=[0, 11, 0.04], color=EC, stroke_width=3.5))
        B = always_redraw(lambda: ParametricFunction(lambda s: O + RIGHT * s + dvec * 2.0 * np.cos(kp * s - tp.get_value()),
                                                     t_range=[0, 11, 0.04], color=BC, stroke_width=3))

        def arrows():
            g = VGroup()
            for s in np.arange(0.25, 11, 0.5):
                c = np.cos(kp * s - tp.get_value())
                if abs(c) > 0.06:
                    g.add(Line(O + RIGHT * s, O + RIGHT * s + UP * 1.4 * c, color=EC, stroke_width=1.5, stroke_opacity=0.6))
                    g.add(Line(O + RIGHT * s, O + RIGHT * s + dvec * 2.0 * c, color=BC, stroke_width=1.5, stroke_opacity=0.5))
            return g

        A = always_redraw(arrows)
        elab = MathTex(r"\mathbf E", color=EC, font_size=42).move_to(O + UP * 1.75 + RIGHT * 0.3)
        blab = MathTex(r"\mathbf B", color=BC, font_size=42).move_to(O + dvec * 2.5 + LEFT * 0.2)
        g1 = MathTex(r"\nabla\to i\mathbf k,\qquad \frac{\partial}{\partial t}\to-i\omega", font_size=40).move_to([-3.3, 3.2, 0])
        g2 = MathTex(r"\mathbf k\cdot\mathbf D=\mathbf k\cdot\mathbf B=0", r"\ \Rightarrow\ \text{transverse}",
                     font_size=40).move_to([3.4, 3.2, 0])
        g3 = MathTex(r"\mathbf B=\frac{\mathbf k\times\mathbf E}{\omega},", r"\qquad |\mathbf B|=\frac{n}{c}\,|\mathbf E|,",
                     r"\qquad \omega^2=\frac{c^2}{n^2}\,k^2", font_size=40).move_to([0, 1.85, 0])
        g3[1].set_color(YELLOW)
        with self.say("Insert a plane wave. Every derivative becomes a multiplication: nabla becomes i k, the time "
                      "derivative minus i omega. The divergence equations then say that k dot D and k dot B vanish: "
                      "light is transverse. Faraday's law gives B equals k cross E over omega. So E, B and k form a "
                      "right-handed triad, E and B oscillate in phase, and their magnitudes obey B equals n E over c."):
            self.play(Create(axis), FadeIn(klab), Write(g1), run_time=1.5)
            self.add(A)
            self.play(Create(E), Create(B), FadeIn(elab), FadeIn(blab), run_time=1.5)
            self.play(Write(g2), tp.animate.increment_value(2.5), rate_func=linear, run_time=2.5)
            self.play(tp.animate.increment_value(self.t_left(0.3) * 2), rate_func=linear, run_time=self.t_left(0.3))
            self.play(Write(g3), tp.animate.increment_value(5), rate_func=linear, run_time=3)
            self.play(tp.animate.increment_value(self.t_left() * 2), rate_func=linear, run_time=self.t_left())
        self.clear_all()

        # ---- intensity: Poynting vector and time average
        s1 = MathTex(r"\mathbf S=\mathbf E\times\mathbf H\ \parallel\ \mathbf k", font_size=42).move_to([-3.4, 3.2, 0])
        ieq = MathTex(r"I=\langle S\rangle_t=\tfrac12\,c\,n\,\varepsilon_0\,|E_0|^2", font_size=46, color=YELLOW)
        ieq.move_to([2.9, 3.2, 0])
        ieqb = SurroundingRectangle(ieq, color=YELLOW, buff=0.15, corner_radius=0.08)
        ax = flat_axes([0, 6 * PI, PI], [0, 1.1, 0.5], 6.6, 2.6).move_to([-3.2, 0.4, 0])
        tl = MathTex("t", font_size=32).next_to(ax.x_axis, RIGHT, buff=0.1)
        T = ValueTracker(0.05)
        scr = ValueTracker(0)
        c2 = always_redraw(lambda: ax.plot(lambda x: np.cos(x - scr.get_value()) ** 2, x_range=[0, T.get_value(), 0.02],
                                           color=EC, stroke_width=3))
        run = always_redraw(lambda: ax.plot(lambda x: 0.5 + (np.sin(2 * (x - scr.get_value())) + np.sin(2 * scr.get_value()))
                                            / (4 * x), x_range=[0.05, T.get_value(), 0.02],
                                            color=YELLOW, stroke_width=3))
        half = DashedLine(ax.c2p(0, 0.5), ax.c2p(6 * PI, 0.5), color=GREY_B)
        lc2 = MathTex(r"\cos^2\omega t", font_size=30, color=EC).next_to(ax, UP, buff=0.05).align_to(ax, LEFT)
        lrun = MathTex(r"\text{running mean}\to\tfrac12", font_size=30, color=YELLOW).next_to(lc2, RIGHT, buff=0.6)
        with self.say("Energy flows along the Poynting vector, S equals E cross H, parallel to k. No detector can "
                      "follow optical frequencies; it averages, and the mean of cosine squared is one half. "
                      "So the intensity is I equals one half c n epsilon zero times the amplitude squared."):
            self.play(Write(s1), Create(ax), FadeIn(tl), Create(half), FadeIn(lc2), FadeIn(lrun), run_time=2)
            self.add(c2, run)
            self.play(T.animate.set_value(6 * PI), rate_func=linear, run_time=self.t_left(0.6))
            self.play(Write(ieq), Create(ieqb), run_time=self.t_left())
        ex = VGroup(
            MathTex(r"\text{Sun: }I=1.36\ \text{kW/m}^2", font_size=36),
            MathTex(r"E_0=\sqrt{\frac{2I}{c\,\varepsilon_0}}=1.0\ \text{kV/m}", font_size=36),
            MathTex(r"B_0=\frac{E_0}{c}=3.4\ \mu\text{T}", font_size=36),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([4.0, 0.3, 0])
        with self.say("Example: sunlight above the atmosphere, one point three six kilowatts per square metre. "
                      "Solve for the amplitude: E zero is the square root of two I over c epsilon zero, about one "
                      "kilovolt per metre, and B zero is only three point four microtesla."):
            for m in ex:
                self.play(FadeIn(m, shift=LEFT * 0.2), scr.animate.increment_value(1.2 * 2), rate_func=linear,
                          run_time=1.2)
                tw = self.t_left(0.3)
                self.play(scr.animate.increment_value(tw * 2), rate_func=linear, run_time=tw)
        ud = MathTex(r"u_E=\tfrac{\varepsilon_0}{2}E^2=u_B=\tfrac{1}{2\mu_0}B^2,\qquad I=c\,\langle u\rangle\ \ (\text{vacuum})",
                     font_size=36).move_to([0, -1.9, 0])
        tip = Tex(r"classic mistakes: forgetting the $\tfrac12$, forgetting the $n$", font_size=34, color=YELLOW)
        tip.move_to([0, -3.1, 0])
        tipb = SurroundingRectangle(tip, color=YELLOW, buff=0.12, corner_radius=0.08)
        with self.say("In a travelling wave the energy is split evenly: the electric and the magnetic energy "
                      "densities are equal at every place and time, and the intensity is c times the mean energy "
                      "density. The two classic exam mistakes: forgetting the one half, and forgetting n."):
            self.play(Write(ud), scr.animate.increment_value(5), rate_func=linear, run_time=2.5)
            tw = self.t_left(0.4)
            self.play(scr.animate.increment_value(tw * 2), rate_func=linear, run_time=tw)
            self.play(FadeIn(tip), Create(tipb), scr.animate.increment_value(2), rate_func=linear, run_time=1)
            tw = self.t_left()
            self.play(scr.animate.increment_value(tw * 2), rate_func=linear, run_time=tw)
        self.clear_all()

        self.outro([
            (r"Maxwell $\Rightarrow\ \Delta\mathbf E=\mu\mu_0\varepsilon\varepsilon_0\,\partial_t^2\mathbf E$, "
             r"$v_\text{ph}=c/n$, $n=\sqrt{\varepsilon\mu}$",
             "Maxwell gives the wave equation, with v phase equal to c over n."),
            (r"frequency fixed, $\lambda=\lambda_0/n$",
             "The frequency stays, the wavelength shrinks to lambda zero over n."),
            (r"$\mathbf E,\mathbf B,\mathbf k$ right-handed, transverse, $|\mathbf B|=n|\mathbf E|/c$",
             "E, B and k form a right-handed triad, with B equal to n E over c."),
            (r"$I=\tfrac12\,c\,n\,\varepsilon_0|E_0|^2$",
             "Intensity: one half c n epsilon zero, times E zero squared."),
        ])


# =========================================================================== c03
class E3Ch03Fourier(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c03"
    TITLE = "Superposition of waves – Fourier analysis"

    def construct(self):
        self.intro("Überlagerung von Wellen – Fourieranalyse",
                   "Real light is never a single sine wave. You learn to take a wave apart into frequencies, "
                   "what that costs a short pulse, and how a medium pulls the pulse apart again.")

        # ---- two-beam interference
        axl = flat_axes([0, 4 * PI], [-1.8, 1.8], 6.4, 3.0).move_to([-3.4, -0.6, 0])
        axr = Axes(x_range=[0, 2 * PI, PI], y_range=[0, 2.7, 1], x_length=4.6, y_length=3.0,
                   axis_config={"include_ticks": False}).move_to([3.9, -0.6, 0])
        dl = MathTex(r"\delta", font_size=32).next_to(axr.x_axis, RIGHT, buff=0.1)
        il = MathTex("I", font_size=32).next_to(axr.y_axis, UP, buff=0.1)
        d = ValueTracker(0)
        e1, e2 = 1.0, 0.6
        w1 = axl.plot(lambda x: e1 * np.cos(x), x_range=[0, 4 * PI, 0.03], color=BLUE_C, stroke_width=2.5)
        w2 = always_redraw(lambda: axl.plot(lambda x: e2 * np.cos(x - d.get_value()), x_range=[0, 4 * PI, 0.03],
                                            color=ORANGE, stroke_width=2.5))
        ws = always_redraw(lambda: axl.plot(lambda x: e1 * np.cos(x) + e2 * np.cos(x - d.get_value()),
                                            x_range=[0, 4 * PI, 0.03], color=WHITE, stroke_width=4))
        Ic = axr.plot(lambda x: e1 ** 2 + e2 ** 2 + 2 * e1 * e2 * np.cos(x), x_range=[0, 2 * PI, 0.02], color=YELLOW)
        Id = always_redraw(lambda: Dot(axr.c2p(d.get_value(), e1 ** 2 + e2 ** 2 + 2 * e1 * e2 * np.cos(d.get_value())),
                                       color=YELLOW, radius=0.1))
        ifo = MathTex(r"I=I_1+I_2+2\sqrt{I_1I_2}\,\cos\delta", font_size=46).to_edge(UP, buff=0.4)
        rule = Tex(r"add the fields, then square", font_size=32, color=YELLOW).next_to(ifo, DOWN, buff=0.25)
        with self.say("Superpose two waves of the same frequency with a phase difference delta. Add the fields "
                      "first, then square: the intensity is I one plus I two plus two root I one I two, cosine "
                      "delta. Bright where delta is a multiple of two pi, dark in between."):
            self.play(Create(axl), Create(w1), Create(w2), run_time=1.5)
            self.play(Create(ws), Write(ifo), run_time=2)
            self.play(Create(axr), FadeIn(dl), FadeIn(il), Create(Ic), FadeIn(Id), FadeIn(rule), run_time=1.5)
            self.play(d.animate.set_value(2 * PI), run_time=self.t_left(), rate_func=linear)
        self.clear_all()

        axb = flat_axes([0, 14], [-2.2, 2.2], 12.4, 2.8).move_to([0, 0.15, 0])
        axi = flat_axes([0, 14], [0, 2.2], 12.4, 1.3).move_to([0, -2.6, 0])
        wm = ValueTracker(0.45)
        wb = 11.0
        bs = always_redraw(lambda: axb.plot(lambda x: np.cos((wb + wm.get_value()) * x) + np.cos((wb - wm.get_value()) * x),
                                            x_range=[0, 14, 0.008], color=WHITE, stroke_width=2))
        be = always_redraw(lambda: VGroup(*[DashedVMobject(axb.plot(lambda x, sg=sg: sg * 2 * np.cos(wm.get_value() * x),
                                                                    x_range=[0, 14, 0.02], color=YELLOW), num_dashes=50)
                                            for sg in (1, -1)]))
        bi = always_redraw(lambda: axi.plot(lambda x: 1 + np.cos(2 * wm.get_value() * x), x_range=[0, 14, 0.02],
                                            color=YELLOW, stroke_width=3))
        bil = Tex(r"detected intensity", font_size=28, color=YELLOW).next_to(axi, UP, buff=0.02).align_to(axi, LEFT)
        bf = MathTex(r"E=2E_0\cos(\bar\omega t)\,\cos(\omega_m t),\qquad \bar\omega=\tfrac12(\omega_1+\omega_2),\ \ "
                     r"\omega_m=\tfrac12(\omega_1-\omega_2)", font_size=38).to_edge(UP, buff=0.35)
        bf2 = Tex(r"intensity beats at $\omega_1-\omega_2$, not $\omega_m$", font_size=32, color=YELLOW)
        bf2.next_to(bf, DOWN, buff=0.2)
        with self.say("With two different frequencies you get a beat (Schwebung): a carrier at the mean frequency "
                      "inside an envelope at half the difference. The detector averages over the carrier, and the "
                      "intensity peaks at both signs of the envelope. So it beats at the full difference, omega one "
                      "minus omega two."):
            self.play(Create(axb), Create(bs), Write(bf), run_time=2)
            self.play(Create(be), run_time=1.2)
            self.play(Create(axi), Create(bi), FadeIn(bil), FadeIn(bf2), run_time=1.5)
            self.play(wm.animate.set_value(0.8), run_time=self.t_left(0.5))
            self.play(wm.animate.set_value(0.35), run_time=self.t_left())
        self.clear_all()

        # ---- Fourier series: square wave from odd harmonics
        axq = flat_axes([0, 4 * PI], [-1.5, 1.5], 7.2, 3.2).move_to([-2.9, -0.7, 0])
        axs = Axes(x_range=[0, 14, 1], y_range=[0, 1.4, 0.5], x_length=4.4, y_length=3.2,
                   axis_config={"include_ticks": False}).move_to([4.4, -0.7, 0])
        ml = MathTex("m", font_size=30).next_to(axs.x_axis, RIGHT, buff=0.1)
        sl = Tex("amplitudes", font_size=28).next_to(axs, UP, buff=0.1)
        tgt = DashedVMobject(VMobject().set_points_as_corners(
            [axq.c2p(*p) for p in [(0, 0), (0, 1), (PI, 1), (PI, -1), (2 * PI, -1), (2 * PI, 1), (3 * PI, 1),
                                   (3 * PI, -1), (4 * PI, -1), (4 * PI, 0)]]).set_stroke(GREY_B, 2), num_dashes=60)

        def partial(M):
            return axq.plot(lambda x: sum(4 / (PI * m) * np.sin(m * x) for m in range(1, M + 1, 2)),
                            x_range=[0, 4 * PI, 0.01], color=YELLOW, stroke_width=3.5)

        fs = VGroup(MathTex(r"E(t)=\sum_m a_m\,e^{im\omega_0t}:\ \ \text{lines at } m\omega_0", font_size=38),
                    MathTex(r"\text{square wave: } a_m\propto\frac1m,\ m\text{ odd}", font_size=38, color=YELLOW)
                    ).arrange(RIGHT, buff=0.9).to_edge(UP, buff=0.4)
        if fs.width > 13:
            fs.scale_to_fit_width(13)
        cur = partial(1)
        stems = VGroup()
        with self.say("A periodic signal contains only multiples of its fundamental frequency, a line spectrum. "
                      "A square wave needs only the odd harmonics, with amplitudes falling like one over m. Add "
                      "them one by one, and the square appears."):
            self.play(Write(fs[0]), Create(axq), Create(tgt), Create(axs), FadeIn(ml), FadeIn(sl), run_time=2)
            self.play(Write(fs[1]), run_time=1.5)
            per = max(0.5, self.t_left() / 7)
            for i, m in enumerate(range(1, 14, 2)):
                st = Line(axs.c2p(m, 0), axs.c2p(m, 4 / (PI * m)), color=YELLOW, stroke_width=6)
                stems.add(st)
                if i == 0:
                    self.play(Create(cur), GrowFromEdge(st, DOWN), run_time=per)
                else:
                    self.play(Transform(cur, partial(m)), GrowFromEdge(st, DOWN), run_time=per)
        self.clear_all()

        # ---- Fourier transform, similarity, time-bandwidth product
        tau = ValueTracker(1.0)
        w0 = 11.0
        axt = flat_axes([-3, 3, 1], [-1.1, 1.1, 1], 5.2, 2.6).move_to([-3.9, 0.3, 0])
        axw = flat_axes([0, 22, 2], [0, 1.1, 1], 5.2, 2.6).move_to([3.9, 0.3, 0])
        lt = MathTex("E(t)", font_size=34).next_to(axt, UP, buff=0.05)
        lw = MathTex(r"|\tilde E(\omega)|", font_size=34).next_to(axw, UP, buff=0.05)
        pulse = always_redraw(lambda: axt.plot(lambda x: np.exp(-x ** 2 / (2 * tau.get_value() ** 2)) * np.cos(w0 * x),
                                               x_range=[-3, 3, 0.01], color=WHITE, stroke_width=2.5))
        spec = always_redraw(lambda: axw.plot(lambda q: np.exp(-(q - w0) ** 2 * tau.get_value() ** 2 / 2),
                                              x_range=[0, 22, 0.05], color=BLUE_C, stroke_width=3))
        ft = MathTex(r"\tilde E(\omega)=\int E(t)\,e^{-i\omega t}\,\mathrm dt", font_size=42).to_edge(UP, buff=0.35)
        arr = MathTex(r"\longleftrightarrow", font_size=50).move_to([0, 0.3, 0])
        tbp = MathTex(r"\Delta t\,\Delta\nu=\frac{2\ln2}{\pi}\approx0.441", r"\quad\text{(Gaussian, both FWHM)}",
                      font_size=40).move_to([0, -1.75, 0])
        tbp[1].set_color(GREY_B)
        ex = MathTex(r"10\ \text{fs at }800\ \text{nm}:\ \ \Delta\nu=44\ \text{THz},\ \ "
                     r"\Delta\lambda=\frac{\lambda_0^2}{c}\,\Delta\nu=94\ \text{nm}", font_size=38, color=YELLOW).move_to([0, -2.9, 0])
        with self.say("Let the period grow to infinity and the lines merge into the Fourier transform: E tilde of "
                      "omega is the integral of E of t times e to the minus i omega t. Its key rule is the "
                      "similarity theorem: squeeze a pulse in time and its spectrum widens in proportion."):
            self.play(Write(ft), Create(axt), Create(axw), FadeIn(lt), FadeIn(lw), run_time=2)
            self.play(Create(pulse), Create(spec), FadeIn(arr), run_time=1.5)
            self.play(tau.animate.set_value(0.3), run_time=self.t_left(0.5))
            self.play(tau.animate.set_value(0.8), run_time=self.t_left())
        with self.say("For Gaussian pulses, delta t times delta nu, both full widths at half maximum, is zero point "
                      "four four one. So a ten femtosecond pulse at eight hundred nanometres needs at least forty-four "
                      "terahertz, ninety-four nanometres of spectrum."):
            self.play(Write(tbp), run_time=2)
            self.play(tau.animate.set_value(0.35), FadeIn(ex), run_time=2)
            self.wait(self.t_left())
        self.clear_all()

        # ---- group velocity
        ax = flat_axes([0, 14], [-1.1, 1.1], 12, 2.4).shift(DOWN * 1.6)
        tg = ValueTracker(0)
        kc, sig, vph, vg, x0 = 6.0, 1.1, 0.9, 0.45, 2.0

        def field(x, tt):
            return np.exp(-(x - x0 - vg * tt) ** 2 / (2 * sig ** 2)) * np.cos(kc * (x - x0 - vph * tt))

        packet = always_redraw(lambda: ax.plot(lambda x: field(x, tg.get_value()), x_range=[0, 14, 0.01],
                                               color=WHITE, stroke_width=2.5))

        def crests():
            tt = tg.get_value()
            g = VGroup()
            for m in range(-30, 30):
                x = x0 + vph * tt + 2 * PI * m / kc
                a = np.exp(-(x - x0 - vg * tt) ** 2 / (2 * sig ** 2))
                if 0 < x < 14 and a > 0.08:
                    g.add(Dot(ax.c2p(x, field(x, tt)), radius=0.07, color=CAR).set_opacity(a))
            return g

        cd = always_redraw(crests)
        pk = always_redraw(lambda: Dot(ax.c2p(x0 + vg * tg.get_value(), 1.0), radius=0.1, color=ENV))
        gv = MathTex(r"v_\text{gr}=\Big(\frac{\partial\omega}{\partial k}\Big)_{\omega_0}=\frac{c}{n_g},", r"\qquad "
                     r"n_g=n+\omega\,\frac{\mathrm dn}{\mathrm d\omega}", font_size=42).to_edge(UP, buff=0.45)
        gv[0].set_color(ENV)
        pv = MathTex(r"v_\text{ph}=\frac{\omega_0}{k_0}=\frac{c}{n}", font_size=40, color=CAR).next_to(gv, DOWN, buff=0.3)
        with self.say("In a medium every frequency travels with its own phase velocity. Expand k of omega around "
                      "the carrier: the envelope moves with the group velocity (Gruppengeschwindigkeit), d omega by "
                      "d k, which is c over the group index, n plus omega d n by d omega. In glass the red crests "
                      "run through the envelope from back to front."):
            self.play(Create(ax), Create(packet), Write(gv), run_time=2.5)
            self.play(Write(pv), FadeIn(cd), FadeIn(pk), run_time=1.5)
            self.play(tg.animate.set_value(min(18.0, self.t_left() * 1.1)), rate_func=linear, run_time=self.t_left())
        self.clear_all()

        # ---- GVD broadening, worked example
        ax2 = Axes(x_range=[-6, 18], y_range=[-1.1, 1.1], x_length=13, y_length=2.2,
                   axis_config={"stroke_opacity": 0.35, "include_ticks": False},
                   y_axis_config={"stroke_opacity": 0, "include_tip": False}).shift(UP * 0.35)

        def chirped(xc, wd, a, c, kk=7.0):
            pts = np.linspace(xc - 3.2 * wd, xc + 3.2 * wd, 500)
            vals = a * np.exp(-(pts - xc) ** 2 / (2 * wd ** 2)) * np.cos(kk * (pts - xc) + c * (pts - xc) ** 2)
            g = VGroup()
            for i in range(0, len(pts) - 6, 6):
                seg = VMobject().set_points_smoothly([ax2.c2p(pts[j], vals[j]) for j in range(i, i + 7)])
                f = (pts[i] - (xc - 3.2 * wd)) / (6.4 * wd)
                seg.set_stroke(interpolate_color(BLUE_C, RED_C, f) if c != 0 else WHITE, 2.5)
                g.add(seg)
            return g

        p0 = chirped(-2.5, 0.45, 1.0, 0.0)
        p1 = chirped(10.0, 1.6, 0.53, -1.6)
        arr2 = Arrow(ax2.c2p(0.5, 0.6), ax2.c2p(6.0, 0.6), color=GREY_B, buff=0)
        red = Tex("red ahead", font_size=28, color=RED_C).next_to(p1, DOWN, buff=0.15).shift(RIGHT * 1.8)
        blue = Tex("blue behind", font_size=28, color=BLUE_C).next_to(p1, DOWN, buff=0.15).shift(LEFT * 1.8)
        gvd = MathTex(r"\tau(x)=\tau_0\sqrt{1+\Big(\frac{x\,k''}{\tau_0^2}\Big)^2},\qquad k''=\frac{\partial^2k}{\partial\omega^2}",
                      font_size=42).to_edge(UP, buff=0.4)
        exs = VGroup(
            MathTex(r"10\ \text{fs FWHM}:\ \ \tau_0=\frac{10\ \text{fs}}{2\sqrt{\ln2}}=6.0\ \text{fs}", font_size=34),
            MathTex(r"1\ \text{cm BK7},\ k''=44.7\ \text{fs}^2/\text{mm}:\ \ \frac{xk''}{\tau_0^2}=12.4", font_size=34),
            MathTex(r"\Rightarrow\ \tau=74.7\ \text{fs},\ \ \text{FWHM}=124\ \text{fs}", font_size=34, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([0, -2.3, 0])
        with self.say("The next term, k double prime, the group velocity dispersion, sorts the colours: in glass "
                      "red runs ahead and blue lags behind, and the pulse is chirped and longer. A Gaussian pulse "
                      "grows as tau zero times the square root of one plus x k double prime over tau zero squared, "
                      "all squared."):
            self.play(Create(ax2), Create(p0), run_time=1.2)
            self.play(GrowArrow(arr2), TransformFromCopy(p0, p1), run_time=2.5)
            self.play(FadeIn(red), FadeIn(blue), run_time=0.8)
            self.play(Write(gvd), run_time=self.t_left())
        with self.say("Sheet example: ten femtoseconds through one centimetre of B K seven. Tau zero is the "
                      "Gaussian width, six femtoseconds, not the full width at half maximum. The ratio is twelve "
                      "point four, and the pulse leaves a hundred and twenty-four femtoseconds long."):
            for m in exs:
                self.play(FadeIn(m, shift=UP * 0.15), run_time=1)
                self.wait(self.t_left(0.3))
        self.clear_all()

        self.outro([
            (r"add fields, then square: $I=I_1+I_2+2\sqrt{I_1I_2}\cos\delta$",
             "Add the fields, then square."),
            (r"short pulse $=$ broad spectrum: $\Delta t\,\Delta\nu\approx0.441$ (Gaussian FWHM)",
             "A short pulse has a broad spectrum: delta t delta nu is about zero point four four one."),
            (r"envelope moves at $v_\text{gr}=\partial\omega/\partial k=c/n_g$",
             "The envelope moves at the group velocity, d omega by d k."),
            (r"GVD: $\tau=\tau_0\sqrt{1+(xk''/\tau_0^2)^2}$, with the Gaussian width $\tau_0$",
             "Dispersion broadens the pulse; use the Gaussian width, not the full width."),
        ])


# =========================================================================== c04
class E3Ch04Coherence(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c04"
    TITLE = "Coherence – the ability to interfere"

    def construct(self):
        self.intro("Kohärenz – Interferenzfähigkeit",
                   "Two beams only interfere if their phase difference holds still. Coherence measures for how "
                   "long, and across how wide a patch of the beam, light keeps it.")

        # ---- Michelson with a live interferogram
        S = np.array([-6.5, 0.0, 0])
        BS = np.array([-4.3, 0.0, 0])
        M1 = np.array([-4.3, 2.2, 0])
        dd = ValueTracker(0)          # mirror shift in units of lambda
        sc = 0.35                     # screen units per lambda of mirror shift
        m2x = lambda: -2.0 + sc * dd.get_value()
        D = np.array([-4.3, -2.2, 0])
        src = Dot(S, color=YELLOW, radius=0.12)
        bs = Line(BS + np.array([-0.4, -0.4, 0]), BS + np.array([0.4, 0.4, 0]), color=GREY_A, stroke_width=5)
        m1 = Line(M1 + LEFT * 0.5, M1 + RIGHT * 0.5, color=WHITE, stroke_width=7)
        m2 = always_redraw(lambda: Line([m2x(), -0.5, 0], [m2x(), 0.5, 0], color=WHITE, stroke_width=7))
        Ifun = lambda dl: 1 + np.cos(2 * PI * dl)
        det = always_redraw(lambda: Square(0.45, color=GREEN, fill_color=GREEN,
                                           fill_opacity=0.1 + 0.4 * Ifun(2 * dd.get_value())).move_to(D))
        beams = always_redraw(lambda: VGroup(Line(S, BS), Line(BS, M1), Line(BS, [m2x(), 0, 0]), Line(BS, D))
                              .set_stroke(YELLOW, 2.5, opacity=0.7))
        dlab = always_redraw(lambda: MathTex(r"d", font_size=30).next_to(
            Line([-2.0, 0.65, 0], [m2x() + 0.01, 0.65, 0]), UP, buff=0.05))
        mich = VGroup(beams, src, bs, m1, m2, det)
        axI = Axes(x_range=[0, 4, 1], y_range=[0, 2.3, 1], x_length=6.0, y_length=2.6,
                   axis_config={"include_ticks": True, "font_size": 24},
                   x_axis_config={"numbers_to_include": [1, 2, 3, 4]}).move_to([3.3, -1.5, 0])
        axIl = MathTex(r"\Delta L/\lambda", font_size=30).next_to(axI.x_axis, DOWN, buff=0.45).align_to(axI, RIGHT)
        trace = always_redraw(lambda: axI.plot(Ifun, x_range=[0, max(0.02, 2 * dd.get_value()), 0.01],
                                               color=WHITE, stroke_width=3))
        mfo = MathTex(r"I=I_0\big(1+\cos k\Delta L\big)", font_size=42).move_to([3.3, 2.9, 0])
        dfo = Tex(r"$\Delta L=2d$: one fringe per $\lambda/2$ of mirror travel", font_size=30,
                  color=YELLOW).move_to([3.4, 2.0, 0])
        vfo = MathTex(r"V=\frac{I_\text{max}-I_\text{min}}{I_\text{max}+I_\text{min}}", font_size=40).move_to([3.3, 0.75, 0])
        with self.say("Split a beam in a Michelson interferometer, delay one arm, and recombine. For monochromatic "
                      "light the detector sees I zero times one plus cosine k delta L. Watch the bookkeeping: delta "
                      "L is a round-trip difference, so moving a mirror by d changes it by two d, and one fringe "
                      "passes per half wavelength of mirror travel. The contrast of the fringes is the visibility V, "
                      "I max minus I min over I max plus I min."):
            self.play(FadeIn(mich), run_time=1.2)
            self.add(dlab)
            self.play(Write(mfo), Create(axI), FadeIn(axIl), run_time=1.5)
            self.add(trace)
            self.play(dd.animate.set_value(1.0), rate_func=linear, run_time=self.t_left(0.45))
            self.play(Write(dfo), dd.animate.set_value(1.4), rate_func=linear, run_time=2)
            self.play(Write(vfo), dd.animate.set_value(2.0), rate_func=linear, run_time=self.t_left())
        self.clear_all()

        # ---- finite bandwidth: fringes wash out, g1, Wiener-Khinchin
        sg = ValueTracker(0.3)
        wc = 6.0
        axs = Axes(x_range=[3, 9, 1], y_range=[0, 1.15, 1], x_length=3.8, y_length=2.6,
                   axis_config={"include_ticks": False}).move_to([-4.6, -1.2, 0])
        axsl = MathTex(r"\omega", font_size=30).next_to(axs.x_axis, RIGHT, buff=0.1)
        axst = MathTex(r"|\tilde E(\omega)|^2", font_size=32).next_to(axs, UP, buff=0.1)
        spec = always_redraw(lambda: axs.plot(lambda q: np.exp(-(q - wc) ** 2 / (2 * sg.get_value() ** 2)),
                                              x_range=[3, 9, 0.01], color=BLUE_C, stroke_width=3))
        axg = flat_axes([-8, 8], [0, 2.2], 8.0, 2.6).move_to([2.6, -1.2, 0])
        axgl = MathTex(r"\tau=\Delta L/c", font_size=30).next_to(axg, DOWN, buff=0.1)
        comps = always_redraw(lambda: VGroup(*[axg.plot(lambda x, q=q: 1 + np.cos(q * x), x_range=[-8, 8, 0.02],
                                                        color=col, stroke_width=1.5, stroke_opacity=0.45)
                                               for q, col in ((wc - 1.5 * sg.get_value(), RED_C),
                                                              (wc + 1.5 * sg.get_value(), TEAL_C))]))
        gram = always_redraw(lambda: axg.plot(lambda x: 1 + np.exp(-(sg.get_value() * x) ** 2 / 2) * np.cos(wc * x),
                                              x_range=[-8, 8, 0.01], color=WHITE, stroke_width=2.5))
        envs = always_redraw(lambda: VGroup(*[DashedVMobject(axg.plot(
            lambda x, s_=s_: 1 + s_ * np.exp(-(sg.get_value() * x) ** 2 / 2), x_range=[-8, 8, 0.05], color=YELLOW),
            num_dashes=40) for s_ in (1, -1)]))
        gfo = MathTex(r"g^{(1)}(\tau)=\frac{\langle E(t)E^*(t-\tau)\rangle}{\langle|E|^2\rangle},", r"\quad "
                      r"\langle I\rangle=I_0\big(1+\mathrm{Re}\,g^{(1)}\big),\quad V=|g^{(1)}|", font_size=36)
        if gfo.width > 13:
            gfo.scale_to_fit_width(13)
        gfo.to_edge(UP, buff=0.35)
        wk = MathTex(r"g^{(1)}(\tau)=\frac{\int|\tilde E(\omega)|^2e^{i\omega\tau}\,\mathrm d\omega}{\int|\tilde E(\omega)|^2\,\mathrm d\omega}",
                     font_size=38, color=YELLOW).next_to(gfo, DOWN, buff=0.3)
        wkl = Tex("Wiener--Khinchin", font_size=28, color=YELLOW).next_to(wk, RIGHT, buff=0.3)
        with self.say("Real light has a spread of frequencies. Each one makes fringes with its own period. Near zero "
                      "delay they agree; further out they drift apart, and the sum washes out. The general tool is the "
                      "field autocorrelation g one of tau, with tau the delay delta L over c. The detector sees I zero "
                      "times one plus the real part of g one, and the visibility is the modulus of g one."):
            self.play(Create(axg), FadeIn(axgl), Create(comps), run_time=1.5)
            self.play(Create(gram), run_time=1.5)
            self.play(Create(envs), Create(axs), FadeIn(axsl), FadeIn(axst), Create(spec), run_time=1.5)
            self.play(Write(gfo), run_time=self.t_left())
        with self.say("The Wiener-Khinchin theorem (Wiener-Chintschin-Theorem) makes it exact: g one is the Fourier "
                      "transform of the power spectrum. Broaden the spectrum, and the fringes die sooner. That is "
                      "also how a Fourier-transform spectrometer works: scan the mirror, record the fringes, and "
                      "transform them back into the spectrum."):
            self.play(Write(wk), FadeIn(wkl), run_time=2)
            self.play(sg.animate.set_value(0.8), run_time=self.t_left(0.6))
            self.play(sg.animate.set_value(0.45), run_time=self.t_left())
        self.clear_all()

        # ---- coherence length on a log ruler
        lc = MathTex(r"\tau_c\approx\frac{1}{\Delta\nu},\qquad L_c=c\,\tau_c\approx\frac{\lambda^2}{\Delta\lambda}",
                     font_size=48).to_edge(UP, buff=0.5)
        rl = NumberLine(x_range=[-6, 3, 1], length=12, include_numbers=False, stroke_width=3).move_to([0, -0.6, 0])
        tick_l = VGroup(*[MathTex(s, font_size=26, color=GREY_B).next_to(rl.n2p(v), DOWN, buff=0.2)
                          for v, s in ((-6, r"1\,\mu\text{m}"), (-3, r"1\,\text{mm}"), (0, r"1\,\text{m}"),
                                       (3, r"1\,\text{km}"))])
        rlab = MathTex(r"L_c", font_size=32).next_to(rl, LEFT, buff=0.2)
        marks = [(np.log10(1.0e-6), "daylight", r"1\ \mu\text{m}", 1),
                 (np.log10(40e-6), "green filter", r"40\ \mu\text{m}", -1),
                 (np.log10(0.15), r"Na lamp, Doppler 2\,GHz", r"15\ \text{cm}", 1),
                 (np.log10(400), "stabilised HeNe", r"\sim400\ \text{m}", -1)]
        mk = []
        for v, name, val, side in marks:
            dot = Dot(rl.n2p(v), color=YELLOW, radius=0.11)
            lab = VGroup(Tex(name, font_size=28), MathTex(val, font_size=30, color=YELLOW)).arrange(DOWN, buff=0.08)
            lab.next_to(dot, UP if side > 0 else DOWN, buff=0.45 if side > 0 else 0.75)
            mk.append(VGroup(dot, lab))
        soap = Tex(r"soap film ($2nd<1\,\mu$m): colours \qquad window ($2nd\approx1.5$\,mm): none", font_size=30,
                   color=GREY_B).move_to([0, -3.3, 0])
        with self.say("Coherence time and coherence length (Kohärenzlänge) follow from the bandwidth: tau c is about "
                      "one over delta nu, and L c, c times tau c, is about lambda squared over delta lambda. "
                      "Daylight: about one micrometre, which is why a soap film shows colours and a window pane "
                      "does not. A Doppler-broadened sodium lamp: fifteen centimetres. A stabilised helium-neon "
                      "laser: hundreds of metres."):
            self.play(Write(lc), run_time=2.5)
            self.play(Create(rl), FadeIn(tick_l), FadeIn(rlab), run_time=1)
            self.play(FadeIn(mk[0], shift=DOWN * 0.2), FadeIn(mk[1], shift=UP * 0.2), run_time=1.2)
            self.play(FadeIn(soap), run_time=1)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(mk[2], shift=DOWN * 0.2), run_time=1)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(mk[3], shift=UP * 0.2), run_time=1)
        self.clear_all()

        # ---- spatial coherence: extended source and double slit
        sz = ValueTracker(0.15)       # a*theta_s/lambda
        xs_src, x_sl = -6.2, -3.4
        ys = np.linspace(-1, 1, 9)
        cols = [interpolate_color(BLUE_C, RED_C, (y + 1) / 2) for y in ys]
        half_h = lambda: 0.15 + 1.25 * sz.get_value()
        srcs = always_redraw(lambda: VGroup(*[Dot([xs_src, 0.4 + y * half_h(), 0], radius=0.07, color=c)
                                              for y, c in zip(ys, cols)]))
        wall = VGroup(Line([x_sl, -1.3, 0], [x_sl, -0.05, 0]), Line([x_sl, 0.25, 0], [x_sl, 0.55, 0]),
                      Line([x_sl, 0.85, 0], [x_sl, 2.1, 0])).set_stroke(WHITE, 5)
        rays = always_redraw(lambda: VGroup(*[Line([xs_src, 0.4 + sgn * half_h(), 0], [x_sl, 0.4 + h, 0])
                                              .set_stroke(c, 1.5, opacity=0.6)
                                              for sgn, c in ((1, cols[-1]), (-1, cols[0])) for h in (0.3, -0.3)]))
        al = MathTex("a", font_size=30).next_to([x_sl, 0.4, 0], RIGHT, buff=0.12)
        axp = flat_axes([-3, 3], [0, 2.3], 6.4, 3.0).move_to([3.4, -0.2, 0])
        axpl = Tex("screen position", font_size=26, color=GREY_B).next_to(axp, DOWN, buff=0.1)
        K = 2 * PI / 1.5

        def patterns():
            s_ = sz.get_value()
            g = VGroup()
            for y, c in zip(ys, cols):
                ph = 2 * PI * s_ * y / 2
                g.add(axp.plot(lambda x, ph=ph: 1 + np.cos(K * x + ph), x_range=[-3, 3, 0.03], color=c,
                               stroke_width=1.2, stroke_opacity=0.5))
            g.add(axp.plot(lambda x: 1 + np.mean([np.cos(K * x + 2 * PI * s_ * y / 2) for y in ys], axis=0),
                           x_range=[-3, 3, 0.02], color=WHITE, stroke_width=4))
            return g

        pats = always_redraw(patterns)
        cond = MathTex(r"\Delta g\approx\frac{ad}{z_0}\ll\frac{\lambda}{2}\quad\Longleftrightarrow\quad a\,\theta_s\ll\lambda,"
                       r"\quad \theta_s=\frac{2d}{z_0}", font_size=38).to_edge(UP, buff=0.35)
        sun = MathTex(r"\text{Sun: }\theta_s=9.3\ \text{mrad},\ \lambda=550\ \text{nm}\ \Rightarrow\ a\lesssim\frac{\lambda}{\theta_s}\approx60\ \mu\text{m}",
                      font_size=34, color=YELLOW).move_to([0, -3.3, 0])
        with self.say("That was temporal coherence, along the beam. Spatial coherence is across the beam. An extended "
                      "source lights a double slit. Every source point makes its own fringes, shifted, and since the "
                      "points are independent, the patterns add in intensity. Grow the source and the fringes vanish. "
                      "They survive only if a times theta s, slit distance times angular size of the source, is much "
                      "smaller than lambda."):
            self.play(FadeIn(wall), FadeIn(srcs), FadeIn(al), Create(axp), FadeIn(axpl), run_time=1.2)
            self.add(rays)
            self.play(FadeIn(pats), run_time=1)
            self.play(sz.animate.set_value(1.0), run_time=self.t_left(0.45))
            self.play(Write(cond), run_time=2)
            self.play(sz.animate.set_value(0.2), run_time=self.t_left())
        with self.say("For the Sun, half a degree wide, two slits in direct sunlight must be closer than about sixty "
                      "micrometres."):
            self.play(FadeIn(sun), sz.animate.set_value(0.35), run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"$\langle I\rangle=I_0\big(1+\mathrm{Re}\,g^{(1)}(\tau)\big)$, visibility $V=|g^{(1)}|$",
             "The fringes measure g one; the visibility is its modulus."),
            (r"Wiener--Khinchin: $g^{(1)}$ is the Fourier transform of the spectrum",
             "Wiener-Khinchin: g one is the Fourier transform of the spectrum."),
            (r"temporal: $L_c\approx\lambda^2/\Delta\lambda$, along the beam",
             "Temporal coherence: L c is about lambda squared over delta lambda."),
            (r"spatial: $a\,\theta_s\ll\lambda$, across the beam",
             "Spatial coherence: a theta s much smaller than lambda."),
        ])


# =========================================================================== c05
class E3Ch05LightMatter(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c05"
    TITLE = "Light–matter interaction"

    def construct(self):
        self.intro("Licht-Materie-Wechselwirkung",
                   "Why is n not one, why does ink absorb, and why do metals shine? One model, electrons on "
                   "springs driven by the light field, answers all three.")

        # ---- Lorentz oscillator
        xn = -5.3
        nuc = Dot([xn, -2.0, 0], radius=0.22, color=RED_D)
        nl = MathTex("+", font_size=36).move_to(nuc)
        t = ValueTracker(0)
        ey = lambda: -2.0 + 2.4 + 0.55 * np.sin(2.2 * t.get_value())

        def spring():
            top = np.array([xn, ey(), 0])
            p0 = nuc.get_center() + UP * 0.22
            pts = [p0]
            n = 14
            for i in range(1, n):
                p = p0 + (top - p0) * i / n
                pts.append(p + RIGHT * (0.18 if i % 2 else -0.18))
            pts.append(top + DOWN * 0.15)
            return VMobject().set_points_as_corners(pts).set_stroke(GREY_B, 2.5)

        el = always_redraw(lambda: Dot([xn, ey(), 0], radius=0.14, color=BLUE_C))
        sp = always_redraw(spring)
        wave = always_redraw(lambda: FunctionGraph(lambda x: 0.35 * np.sin(2.2 * t.get_value() - 2.5 * x) + 2.2,
                                                   x_range=[-6.9, -3.8], color=EC))
        wl = MathTex(r"E_0e^{-i\omega t}", font_size=28, color=EC).move_to([-5.3, 2.95, 0])
        eom = MathTex(r"m\big(\ddot x+\gamma\dot x+\omega_0^2x\big)=-e\,E_0e^{-i\omega t}", font_size=38).move_to([2.2, 3.0, 0])
        pn = MathTex(r"P=-eNx,\qquad n^2=1+\chi", font_size=38).move_to([2.2, 2.0, 0])
        chi = MathTex(r"\chi(\omega)=\frac{\omega_p^2}{\omega_0^2-\omega^2-i\gamma\omega},\quad "
                      r"\omega_p^2=\frac{e^2N}{\varepsilon_0m}", font_size=38, color=YELLOW).move_to([2.2, 0.75, 0])
        with self.say("Model each bound electron as a damped oscillator, driven by the light field: the Lorentz model "
                      "(Lorentz-Oszillator). The displaced electrons form a polarisation, and the wave equation with "
                      "that polarisation as its source gives n squared equals one plus chi. Solving the equation of "
                      "motion: chi of omega equals omega p squared over omega zero squared minus omega squared minus "
                      "i gamma omega."):
            self.play(FadeIn(nuc), FadeIn(nl), FadeIn(el), FadeIn(sp), FadeIn(wave), FadeIn(wl), run_time=1)
            self.play(Write(eom), t.animate.set_value(3), run_time=3, rate_func=linear)
            self.play(Write(pn), t.animate.increment_value(2.5), run_time=2.5, rate_func=linear)
            self.play(t.animate.increment_value(self.t_left(0.3)), run_time=self.t_left(0.3), rate_func=linear)
            self.play(Write(chi), t.animate.increment_value(self.t_left()), run_time=self.t_left(), rate_func=linear)

        r = ValueTracker(0.5)
        gam = 0.2
        phi = lambda: np.arctan2(gam * r.get_value(), 1 - r.get_value() ** 2)
        axp = flat_axes([0, 4 * PI], [-1.2, 1.2], 6.6, 2.0).move_to([2.6, -1.7, 0])
        tq = ValueTracker(0)
        Ec = always_redraw(lambda: axp.plot(lambda x: np.cos(x - tq.get_value()), x_range=[0, 4 * PI, 0.03],
                                            color=EC, stroke_width=3))
        Pc = always_redraw(lambda: axp.plot(lambda x: 0.75 * np.cos(x - tq.get_value() - phi()), x_range=[0, 4 * PI, 0.03],
                                            color=BLUE_C, stroke_width=3))
        lE = MathTex("E", font_size=30, color=EC).next_to(axp, LEFT, buff=0.15).shift(UP * 0.35)
        lP = MathTex("P", font_size=30, color=BLUE_C).next_to(axp, LEFT, buff=0.15).shift(DOWN * 0.35)
        rd = always_redraw(lambda: MathTex(rf"\omega/\omega_0={r.get_value():.2f},\quad \text{{lag}}={np.degrees(phi()):.0f}^\circ",
                                           font_size=32).next_to(axp, DOWN, buff=0.2))
        with self.say("The phase of the dipoles depends on the drive. Below resonance they follow the field in phase, "
                      "at resonance they lag by ninety degrees, and above it they swing against the field."):
            self.play(Create(axp), Create(Ec), Create(Pc), FadeIn(lE), FadeIn(lP), FadeIn(rd),
                      t.animate.increment_value(1.5), rate_func=linear, run_time=1.5)
            T1 = self.t_left()
            self.play(r.animate.set_value(1.0), tq.animate.increment_value(T1 * 1.2), t.animate.increment_value(T1 * 0.4),
                      rate_func=linear, run_time=T1 * 0.4)
            T2 = self.t_left()
            self.play(r.animate.set_value(1.6), tq.animate.increment_value(T2 * 2.0), t.animate.increment_value(T2),
                      rate_func=linear, run_time=T2)
        self.clear_all()

        # ---- n_R and n_I near a resonance; Beer-Lambert
        w0, g = 1.0, 0.08
        Dn = lambda w: (w0 ** 2 - w ** 2) ** 2 + (g * w) ** 2
        nr = lambda w: 0.04 * (w0 ** 2 - w ** 2) / Dn(w)
        ni = lambda w: 0.04 * g * w / Dn(w)
        ax = Axes(x_range=[0.6, 1.4, 0.2], y_range=[-0.3, 0.55, 0.25], x_length=7.6, y_length=4.4,
                  axis_config={"include_ticks": False}).move_to([-2.6, -0.9, 0])
        xl = MathTex(r"\omega", font_size=34).next_to(ax.x_axis, RIGHT, buff=0.1)
        w0m = MathTex(r"\omega_0", font_size=30).next_to(ax.c2p(1.0, -0.3), DOWN, buff=0.1)
        cR = ax.plot(nr, x_range=[0.6, 1.4, 0.002], color=BLUE_C, stroke_width=3.5)
        cI = ax.plot(ni, x_range=[0.6, 1.4, 0.002], color=RED_C, stroke_width=3.5)
        lR = MathTex(r"n_R-1", font_size=34, color=BLUE_C).next_to(ax.c2p(0.75, nr(0.75)), UP, buff=0.15)
        lI = MathTex(r"n_I", font_size=34, color=RED_C).next_to(ax.c2p(1.06, ni(1.06)), RIGHT, buff=0.15)
        band = Rectangle(width=ax.c2p(1.04, 0)[0] - ax.c2p(0.96, 0)[0], height=4.4, stroke_width=0,
                         fill_color=YELLOW, fill_opacity=0.12).move_to(ax.c2p(1.0, 0.125))
        an = Tex("anomalous", font_size=28, color=YELLOW).next_to(band, UP, buff=0.05)
        nm1 = Tex("normal", font_size=28).move_to(ax.c2p(0.72, -0.12))
        nm2 = Tex("normal", font_size=28).move_to(ax.c2p(1.28, 0.12))
        dil = VGroup(MathTex(r"n_R\approx1+\tfrac12\chi_R", font_size=36),
                     MathTex(r"n_I\approx\tfrac12\chi_I", font_size=36),
                     Tex(r"$n_I$: Lorentzian, width $\gamma$", font_size=30, color=RED_C)).arrange(
            DOWN, aligned_edge=LEFT, buff=0.3).move_to([4.6, 1.6, 0])
        dil0 = Tex("dilute medium:", font_size=30, color=GREY_B).next_to(dil, UP, buff=0.3).align_to(dil, LEFT)
        with self.say("For a dilute medium, n R is one plus half of chi R, and n I is half of chi I. Away from the line, "
                      "n R rises with frequency: normal dispersion, the reason a prism bends blue more than red. Across "
                      "the line it falls: anomalous dispersion. Exactly there n I peaks, a Lorentzian of full width "
                      "gamma, and the medium absorbs."):
            self.play(Create(ax), FadeIn(xl), FadeIn(w0m), FadeIn(dil0), FadeIn(dil[0]), FadeIn(dil[1]), run_time=1.5)
            self.play(Create(cR), FadeIn(lR), run_time=2)
            self.play(FadeIn(nm1), FadeIn(nm2), run_time=1)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(band), FadeIn(an), run_time=1)
            self.play(Create(cI), FadeIn(lI), FadeIn(dil[2]), run_time=self.t_left())
        self.clear_all()

        # absorbing slab
        tb = ValueTracker(0)
        xa, xb = -1.0, 6.8
        alpha = 0.6
        kw = 2 * PI / 1.2
        slab = Rectangle(width=xb - xa, height=3.4, stroke_width=0, fill_color=PURPLE_E, fill_opacity=0.45)
        slab.move_to([(xa + xb) / 2, -0.6, 0])
        y0 = -0.6
        afield = lambda x: 1.2 * (1 if x < xa else np.exp(-alpha * (x - xa) / 2)) * np.cos(kw * x - 4 * tb.get_value())
        aw = always_redraw(lambda: FunctionGraph(lambda x: y0 + afield(x), x_range=[-6.8, xb], color=EC, stroke_width=3))
        Iline = DashedVMobject(FunctionGraph(lambda x: y0 + 1.5 * (1 if x < xa else np.exp(-alpha * (x - xa))),
                                             x_range=[-6.8, xb], color=YELLOW), num_dashes=60)
        Il = MathTex(r"I(x)", font_size=30, color=YELLOW).move_to([-6.2, y0 + 1.85, 0])
        bl = MathTex(r"I(x)=I_0\,e^{-\alpha x}=I_0\,e^{-N\sigma x},\qquad \alpha=\frac{2\omega}{c}\,n_I",
                     font_size=44).to_edge(UP, buff=0.5)
        bll = Tex("Lambert--Beer law", font_size=30, color=GREY_B).next_to(bl, DOWN, buff=0.15)
        with self.say("Inside the medium the field decays, and the intensity falls as I zero e to the minus alpha x, "
                      "the Beer-Lambert law (Lambert-Beer-Gesetz). The absorption coefficient alpha is two omega n I "
                      "over c, or N times the cross-section sigma."):
            self.play(FadeIn(slab), Create(aw), run_time=1.2)
            self.play(Write(bl), FadeIn(bll), Create(Iline), FadeIn(Il), tb.animate.increment_value(2), rate_func=linear,
                      run_time=2.5)
            self.play(tb.animate.increment_value(self.t_left()), rate_func=linear, run_time=self.t_left())
        self.clear_all()

        # ---- free electrons: plasma frequency, silver
        pl = MathTex(r"n^2=1-\frac{\omega_p^2}{\omega^2},\qquad \omega_p=\sqrt{\frac{e^2N}{\varepsilon_0m}}",
                     font_size=46).to_edge(UP, buff=0.4)
        ax2 = Axes(x_range=[0, 3, 1], y_range=[-2, 1.2, 1], x_length=5.6, y_length=3.6,
                   axis_config={"include_ticks": False}).move_to([-3.5, -1.1, 0])
        n2 = ax2.plot(lambda w: 1 - 1 / w ** 2, x_range=[0.58, 3, 0.01], color=BLUE_C, stroke_width=3.5)
        wp = DashedLine(ax2.c2p(1, -2), ax2.c2p(1, 1.2), color=GREY_B)
        wpl = MathTex(r"\omega_p", font_size=30).next_to(ax2.c2p(1, -2), DOWN, buff=0.1)
        n2l = MathTex(r"n^2", font_size=32, color=BLUE_C).next_to(ax2.c2p(2.6, 0.85), UP, buff=0.1)
        xl2 = MathTex(r"\omega", font_size=32).next_to(ax2.x_axis, RIGHT, buff=0.1)
        r1 = Tex(r"$n^2<0$:\\reflected", font_size=28, color=RED_C).move_to(ax2.c2p(0.45, 0.55))
        r2 = Tex(r"transparent", font_size=28, color=GREEN).move_to(ax2.c2p(2.0, 0.35))
        ag = VGroup(
            MathTex(r"\text{silver: }N=6\cdot10^{28}\ \text{m}^{-3}", font_size=34),
            MathTex(r"\omega_p=1.38\cdot10^{16}\ \text{s}^{-1},\ \ \lambda_p=136\ \text{nm}", font_size=34),
            MathTex(r"500\ \text{nm}:\ \ \omega_p/\omega=3.67,\ \ |n_I|=3.53", font_size=34),
            MathTex(r"\delta=\frac{\lambda_0}{2\pi|n_I|}=22.5\ \text{nm}\ \ (\text{field})", font_size=34, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([3.4, -0.9, 0])
        with self.say("Remove the spring and you have free electrons: a metal, or a plasma. Then n squared equals one "
                      "minus omega p squared over omega squared, with the plasma frequency (Plasmafrequenz) omega p, the "
                      "square root of e squared N over epsilon zero m. Below omega p, n squared is negative: the wave "
                      "cannot propagate. Above it, the metal turns transparent."):
            self.play(Write(pl), run_time=2.5)
            self.play(Create(ax2), FadeIn(xl2), Create(wp), FadeIn(wpl), run_time=1)
            self.play(Create(n2), FadeIn(n2l), run_time=1.5)
            self.wait(self.t_left(0.5))
            self.play(FadeIn(r1), run_time=1)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(r2), run_time=1)
        with self.say("Silver has six times ten to the twenty-eight free electrons per cubic metre: omega p is one point "
                      "three eight times ten to the sixteen per second, lambda p a hundred and thirty-six nanometres. "
                      "Green light at five hundred nanometres lies below omega p. n I is three point five three, and "
                      "the field dies within twenty-two point five nanometres."):
            for m in ag:
                self.play(FadeIn(m, shift=LEFT * 0.2), run_time=1)
                self.wait(self.t_left(0.25))
        self.clear_all()

        # field at a silver surface: standing wave outside, evanescent inside (gamma = 0)
        nI = 3.53
        nc = 1j * nI
        rr = (1 - nc) / (1 + nc)
        tt_ = 2 / (1 + nc)
        lam_nm = 500.0
        kv = 2 * PI / lam_nm
        xsurf = 0.6
        sv, sm = 6.6 / 1000, 5.0 / 100      # screen units per nm: vacuum, metal (zoomed)
        ys = -0.4
        ts = ValueTracker(0)
        metal = Rectangle(width=5.6, height=4.2, stroke_width=0, fill_color=GREY_D, fill_opacity=0.8)
        metal.move_to([xsurf + 2.8, ys, 0])
        mlab = Tex(r"silver (scale $\times7.6$)", font_size=28).next_to(metal, UP, buff=0.1)
        vlab = Tex("vacuum", font_size=28).move_to([-3.2, ys + 2.3, 0])

        def fvac():
            ph = np.exp(-1j * ts.get_value())
            return FunctionGraph(lambda X: ys + 0.65 * np.real((np.exp(1j * kv * ((X - xsurf) / sv)) +
                                                                rr * np.exp(-1j * kv * ((X - xsurf) / sv))) * ph),
                                 x_range=[xsurf - 6.6, xsurf], color=EC, stroke_width=3)

        def fmet():
            ph = np.exp(-1j * ts.get_value())
            return FunctionGraph(lambda X: ys + 0.65 * np.real(tt_ * np.exp(-nI * kv * ((X - xsurf) / sm)) * ph),
                                 x_range=[xsurf, xsurf + 5.0], color=EC, stroke_width=3)

        fv = always_redraw(fvac)
        fm = always_redraw(fmet)
        envm = DashedVMobject(FunctionGraph(lambda X: ys + 0.65 * abs(tt_) * np.exp(-nI * kv * ((X - xsurf) / sm)),
                                            x_range=[xsurf, xsurf + 5.0], color=YELLOW), num_dashes=40)
        dmark = DashedLine([xsurf + 22.5 * sm, ys - 1.6, 0], [xsurf + 22.5 * sm, ys + 1.6, 0], color=YELLOW)
        dml = MathTex(r"22.5\ \text{nm}", font_size=28, color=YELLOW).next_to(dmark, DOWN, buff=0.1)
        lb = BraceBetweenPoints([xsurf - 500 * sv, ys - 1.55, 0], [xsurf, ys - 1.55, 0], DOWN)
        lbl = MathTex(r"500\ \text{nm}", font_size=28).next_to(lb, DOWN, buff=0.08)
        notabs = Tex(r"decay $\neq$ absorption: with $\gamma=0$ all light is reflected, $|r|=1$", font_size=34,
                     color=YELLOW).to_edge(UP, buff=0.4)
        idep = Tex(r"intensity depth $1/\alpha=11.3$ nm: say which depth you give", font_size=30,
                   color=GREY_B).move_to([0, -3.4, 0])
        with self.say("And this decay is not absorption. With no damping, the reflectance is exactly one: the wave "
                      "outside stands, the field inside only reaches in, evanescent. Twenty-two point five nanometres "
                      "is the field depth; the intensity depth is half of it. Always say which one you give."):
            self.play(FadeIn(metal), FadeIn(mlab), FadeIn(vlab), run_time=0.8)
            self.add(fv, fm)
            self.play(Write(notabs), ts.animate.increment_value(5), rate_func=linear, run_time=2.5)
            self.play(Create(envm), Create(dmark), FadeIn(dml), GrowFromCenter(lb), FadeIn(lbl),
                      ts.animate.increment_value(3), rate_func=linear, run_time=1.5)
            self.play(ts.animate.increment_value(self.t_left(0.4) * 2), rate_func=linear, run_time=self.t_left(0.4))
            self.play(FadeIn(idep), ts.animate.increment_value(self.t_left() * 2), rate_func=linear,
                      run_time=self.t_left())
        self.clear_all()

        self.outro([
            (r"Lorentz model: $n^2=1+\chi$, \ $\chi=\omega_p^2/(\omega_0^2-\omega^2-i\gamma\omega)$",
             "The Lorentz model: n squared equals one plus chi."),
            (r"$n_I$ absorbs: $I=I_0e^{-\alpha x}$, \ $\alpha=2\omega n_I/c$",
             "The imaginary part absorbs: I zero e to the minus alpha x."),
            (r"normal dispersion $\partial n_R/\partial\omega>0$; anomalous only inside the line",
             "Normal dispersion everywhere except inside the absorption line."),
            (r"free electrons: $n^2=1-\omega_p^2/\omega^2$; reflected below $\omega_p$, transparent above",
             "Free electrons reflect below the plasma frequency and transmit above it."),
        ])
