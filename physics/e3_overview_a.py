"""E3 Optik in 20 minutes, chapters 1-5 (waves, pulses, coherence, matter, interfaces)."""
from e3_overview_common import *


# =========================================================================== 1
class C01Waves(Chapter):
    def construct(self):
        title = Tex(r"E3 Optik in 20 minutes", font_size=72).shift(UP * 2.6)
        names = ["Light is a wave", "Pulses and group velocity", "Coherence", "Light in matter",
                 "Interfaces", "Imaging", "Diffraction", "Interference in layers", "Polarisation",
                 "Beams, lasers, photons"]
        items = VGroup(*[Tex(f"{i + 1}.\\ {c}", font_size=34) for i, c in enumerate(names)])
        c1 = VGroup(*items[:5]).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        c2 = VGroup(*items[5:]).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        cols = VGroup(c1, c2).arrange(RIGHT, buff=1.4, aligned_edge=UP).next_to(title, DOWN, buff=0.8)
        with self.say("This is E3 Optik in twenty minutes. Not every detail of the script, but the ideas "
                      "that everything else hangs on, and the formulas you should be able to write down "
                      "without thinking. Ten short chapters. We start with what light is, follow it into "
                      "matter, across interfaces and through apertures, and end with the laser and the photon."):
            self.play(Write(title), run_time=2)
            self.play(LaggedStart(*[FadeIn(m, shift=RIGHT * 0.2) for m in items], lag_ratio=0.3),
                      run_time=self.t_left(0.9))
        self.play(FadeOut(VGroup(title, cols)))
        self.card(1, "Light is a wave", "Licht als Welle")

        # ---- plane wave: E up, B "into the page" (oblique), k to the right
        O = LEFT * 5.6 + DOWN * 0.6
        axis = Arrow(O + LEFT * 0.2, O + RIGHT * 11.4, buff=0, stroke_width=3, color=GREY_B,
                     max_tip_length_to_length_ratio=0.02)
        klab = MathTex(r"\mathbf k", font_size=40, color=GREY_B).next_to(axis.get_end(), DOWN, buff=0.15)
        t = ValueTracker(0)
        n_glass = ValueTracker(1.0)
        k0 = 2 * PI / 3.0
        s_g = 6.0
        dvec = np.array([0.5, -0.4, 0])

        def phase(s):
            ng = n_glass.get_value()
            return k0 * s if s < s_g else k0 * s_g + ng * k0 * (s - s_g)

        def amp(s):
            ng = n_glass.get_value()
            return 1.0 if s < s_g else 2 / (1 + ng)

        def ecurve():
            return ParametricFunction(lambda s: O + RIGHT * s + UP * 1.5 * amp(s) * np.cos(phase(s) - t.get_value()),
                                      t_range=[0, 11, 0.04], color=EC, stroke_width=3.5)

        def bcurve():
            return ParametricFunction(lambda s: O + RIGHT * s + dvec * 2.2 * amp(s) * (n_glass.get_value() if s >= s_g else 1)
                                      * np.cos(phase(s) - t.get_value()),
                                      t_range=[0, 11, 0.04], color=BC, stroke_width=3)

        def arrows():
            g = VGroup()
            for s in np.arange(0.25, 11, 0.5):
                v = 1.5 * amp(s) * np.cos(phase(s) - t.get_value())
                if abs(v) > 0.08:
                    g.add(Line(O + RIGHT * s, O + RIGHT * s + UP * v, color=EC, stroke_width=1.5,
                               stroke_opacity=0.6))
            return g

        E = always_redraw(ecurve)
        B = always_redraw(bcurve)
        A = always_redraw(arrows)
        elab = MathTex(r"\mathbf E", color=EC, font_size=42).move_to(O + UP * 2.0 + RIGHT * 0.2)
        blab = MathTex(r"\mathbf B", color=BC, font_size=42).move_to(O + dvec * 2.6 + LEFT * 0.1)
        weq = MathTex(r"\nabla^2\mathbf E=\frac{1}{c^2}\,\frac{\partial^2\mathbf E}{\partial t^2}",
                      r"\qquad c=\frac{1}{\sqrt{\varepsilon_0\mu_0}}", font_size=40).to_edge(UP, buff=0.35)
        with self.say("Maxwell's equations in vacuum combine into a wave equation. Its solutions are electric "
                      "and magnetic fields that oscillate perpendicular to each other and to the direction of "
                      "travel, k. They move at c, one over the square root of epsilon zero mu zero. "
                      "Light is a transverse wave."):
            self.play(Create(axis), FadeIn(klab), Write(weq[0]), run_time=1.5)
            self.add(A)
            self.play(Create(E), Create(B), FadeIn(elab), FadeIn(blab), run_time=1.5)
            self.play(Write(weq[1]), run_time=1)
            self.play(t.animate.set_value(self.t_left() * 2.2), rate_func=linear, run_time=self.t_left())

        glass = Rectangle(width=11 - s_g + 0.4, height=4.4, stroke_width=0, fill_color=GLASS,
                          fill_opacity=0.35).move_to(O + RIGHT * (s_g + (11.4 - s_g) / 2) + DOWN * 0.1)
        glab = MathTex(r"n", font_size=40).next_to(glass, DOWN, buff=0.1).align_to(glass, RIGHT).shift(LEFT * 0.2)
        meq = MathTex(r"v_\text{ph}=\frac{c}{n},\qquad n=\sqrt{\varepsilon\mu}\approx\sqrt{\varepsilon},"
                      r"\qquad \lambda=\frac{\lambda_0}{n},\qquad k=n(\omega)\,\frac{\omega}{c}",
                      font_size=38).to_edge(UP, buff=0.35)
        with self.say("In a medium, epsilon and mu enter, and the wave slows down to the phase velocity c over n, "
                      "with the refractive index n equal to the square root of epsilon. The frequency stays the "
                      "same, so the wavelength shrinks to lambda zero over n, and the dispersion relation reads "
                      "k equals n omega over c. If n depends on omega, and in matter it always does, the medium "
                      "is called dispersive. A lot of this course is about what n of omega does."):
            self.play(FadeIn(glass), FadeIn(glab), FadeOut(weq), FadeIn(meq),
                      n_glass.animate.set_value(1.6), t.animate.increment_value(2.5), run_time=2.5)
            self.play(t.animate.increment_value(self.t_left() * 2.2), rate_func=linear, run_time=self.t_left())
        self.clear_all()

        # ---- intensity: time average of cos^2
        ax = Axes(x_range=[0, 4 * PI, PI], y_range=[0, 1.1, 0.5], x_length=7, y_length=2.6,
                  axis_config={"include_ticks": False}).shift(DOWN * 1.2 + LEFT * 2.6)
        cos2 = ax.plot(lambda x: np.cos(x) ** 2, color=EC, stroke_width=3)
        avg = DashedLine(ax.c2p(0, 0.5), ax.c2p(4 * PI, 0.5), color=YELLOW)
        avl = MathTex(r"\langle\cos^2\rangle_t=\tfrac12", font_size=36, color=YELLOW).next_to(ax, RIGHT, buff=0.2)
        avl.align_to(avg, DOWN).shift(UP * 0.1)
        tl = MathTex("t", font_size=32).next_to(ax.x_axis, RIGHT, buff=0.1)
        ieq = MathTex(r"I=\tfrac12\,c\,n\,\varepsilon_0\,|E_0|^2", font_size=56).shift(UP * 2.2)
        with self.say("What we measure is never the field itself. Optical fields oscillate at hundreds of "
                      "terahertz, and every detector averages. The intensity is the time-averaged energy flux: "
                      "I equals one half c n epsilon zero, times the amplitude squared. The one half is the "
                      "average of cosine squared."):
            self.play(Write(ieq), run_time=2)
            self.play(Create(ax), FadeIn(tl), Create(cos2), run_time=2)
            self.play(Create(avg), FadeIn(avl))
        rule = Tex(r"add the fields first, then square", font_size=44, color=YELLOW).shift(DOWN * 3.2)
        rule_box = SurroundingRectangle(rule, color=YELLOW, buff=0.15)
        with self.say("Two habits follow. Intensity goes with the amplitude squared. And when you superpose waves, "
                      "you add the fields first and square afterwards. That second habit is the whole of interference."):
            self.play(Write(rule), Create(rule_box), run_time=2)
        self.clear_all()


# =========================================================================== 2
class C02Pulses(Chapter):
    def construct(self):
        self.card(2, "Pulses and group velocity", "Gruppengeschwindigkeit")
        tau = ValueTracker(1.0)
        w0 = 11.0
        axt = Axes(x_range=[-3, 3, 1], y_range=[-1.1, 1.1, 1], x_length=5.2, y_length=2.8,
                   axis_config={"include_ticks": False}).shift(LEFT * 3.9 + UP * 0.6)
        axw = Axes(x_range=[0, 22, 2], y_range=[0, 1.1, 1], x_length=5.2, y_length=2.8,
                   axis_config={"include_ticks": False}).shift(RIGHT * 3.9 + UP * 0.6)
        lt = MathTex("E(t)", font_size=36).next_to(axt, UP, buff=0.1)
        lw = MathTex(r"|\tilde E(\omega)|", font_size=36).next_to(axw, UP, buff=0.1)
        xt = MathTex("t", font_size=32).next_to(axt.x_axis, RIGHT, buff=0.1)
        xw = MathTex(r"\omega", font_size=32).next_to(axw.x_axis, RIGHT, buff=0.1)
        pulse = always_redraw(lambda: axt.plot(
            lambda x: np.exp(-x ** 2 / (2 * tau.get_value() ** 2)) * np.cos(w0 * x),
            x_range=[-3, 3, 0.01], color=WHITE, stroke_width=2.5))
        envt = always_redraw(lambda: DashedVMobject(axt.plot(
            lambda x: np.exp(-x ** 2 / (2 * tau.get_value() ** 2)), color=ENV, stroke_width=2), num_dashes=40))
        spec = always_redraw(lambda: axw.plot(
            lambda w: np.exp(-(w - w0) ** 2 * tau.get_value() ** 2 / 2), x_range=[0, 22, 0.05],
            color=BLUE_C, stroke_width=3))
        ft = MathTex(r"\overset{\text{Fourier}}{\longleftrightarrow}", font_size=40).move_to(UP * 0.6)
        with self.say("A real light wave is never perfectly monochromatic. A pulse that lasts a time tau is a "
                      "superposition of many frequencies, and the Fourier transform takes you from one "
                      "description to the other. The key fact is the similarity theorem: squeeze the pulse "
                      "in time, and its spectrum gets wider in the same proportion."):
            self.play(Create(axt), Create(axw), FadeIn(lt), FadeIn(lw), FadeIn(xt), FadeIn(xw), run_time=1.2)
            self.play(Create(pulse), Create(envt), Create(spec), FadeIn(ft), run_time=2)
            self.play(tau.animate.set_value(0.3), run_time=self.t_left(0.5))
            self.play(tau.animate.set_value(0.8), run_time=self.t_left())
        tbp = MathTex(r"\Delta t_\text{FWHM}\,\Delta\nu_\text{FWHM}=\frac{2\ln 2}{\pi}\approx0.441",
                      r"\quad\text{(Gaussian)}", font_size=42).shift(DOWN * 2.2)
        tbp[1].set_color(GREY_B)
        ex = MathTex(r"10\ \text{fs at }800\ \text{nm}\ \Rightarrow\ \Delta\nu\approx44\ \text{THz},"
                     r"\ \Delta\lambda\approx94\ \text{nm}", font_size=36, color=GREY_B).next_to(tbp, DOWN, buff=0.3)
        with self.say("For Gaussian pulses, the full widths at half maximum obey delta t times delta nu equals "
                      "zero point four four one, the time-bandwidth product. A ten femtosecond pulse at eight "
                      "hundred nanometres needs forty-four terahertz, almost a hundred nanometres of spectrum. "
                      "Short pulses are necessarily broadband."):
            self.play(Write(tbp), run_time=2)
            self.play(tau.animate.set_value(0.35), FadeIn(ex), run_time=2)
        self.clear_all()

        # ---- group velocity: packet with crests (red) and envelope peak (yellow)
        ax = Axes(x_range=[0, 14], y_range=[-1.1, 1.1], x_length=12, y_length=2.6,
                  axis_config={"stroke_opacity": 0.35, "include_ticks": False},
                  y_axis_config={"stroke_opacity": 0}).shift(DOWN * 1.4)
        t = ValueTracker(0)
        k0, sig, vph, vg, x0 = 6.0, 1.1, 0.9, 0.45, 2.0

        def field(x, tt):
            return np.exp(-(x - x0 - vg * tt) ** 2 / (2 * sig ** 2)) * np.cos(k0 * (x - x0 - vph * tt))

        packet = always_redraw(lambda: ax.plot(lambda x: field(x, t.get_value()), x_range=[0, 14, 0.01],
                                               color=WHITE, stroke_width=2.5))

        def crests():
            tt = t.get_value()
            g = VGroup()
            for m in range(-30, 30):
                x = x0 + vph * tt + 2 * PI * m / k0
                a = np.exp(-(x - x0 - vg * tt) ** 2 / (2 * sig ** 2))
                if 0 < x < 14 and a > 0.08:
                    g.add(Dot(ax.c2p(x, field(x, tt)), radius=0.07, color=CAR).set_opacity(a))
            return g

        cd = always_redraw(crests)
        pk = always_redraw(lambda: Dot(ax.c2p(x0 + vg * t.get_value(), 1.0), radius=0.1, color=ENV))
        gv = MathTex(r"v_\text{gr}=\Big(\frac{\partial\omega}{\partial k}\Big)_{\omega_0}", r"=\frac{c}{n_g},",
                     r"\qquad n_g=n+\omega\frac{\mathrm dn}{\mathrm d\omega}", font_size=42).to_edge(UP, buff=0.5)
        gv[0].set_color(ENV)
        pv = MathTex(r"v_\text{ph}=\frac{\omega_0}{k_0}=\frac{c}{n}", font_size=42, color=CAR).next_to(gv, DOWN, buff=0.35)
        with self.say("Now send such a pulse through glass. Every frequency component moves with its own phase "
                      "velocity. Expanding k of omega around the carrier frequency shows that the envelope moves "
                      "at a different speed: the group velocity, d omega by d k. For light that is c over the "
                      "group index, n g equals n plus omega d n by d omega."):
            self.play(Create(ax), Create(packet), run_time=1.5)
            self.play(Write(gv), run_time=2.5)
            self.play(Write(pv), FadeIn(cd), FadeIn(pk), run_time=1.5)
            self.play(t.animate.set_value(self.t_left() * 0.6), rate_func=linear, run_time=self.t_left())
        with self.say("In glass, n rises with frequency, so the group velocity is smaller than the phase velocity. "
                      "The red crests are born at the back of the pulse, run forward through it, and die at the front. "
                      "Energy and information travel with the yellow envelope."):
            self.play(t.animate.set_value(t.get_value() + self.t_left() * 0.6), rate_func=linear,
                      run_time=self.t_left())
        self.clear_all()

        # ---- GVD: pulse broadens and chirps
        ax2 = Axes(x_range=[-6, 18], y_range=[-1.1, 1.1], x_length=13, y_length=2.6,
                   axis_config={"stroke_opacity": 0.35, "include_ticks": False},
                   y_axis_config={"stroke_opacity": 0}).shift(DOWN * 1.2)

        def chirped(xc, w, a, c, kk=7.0):
            pts = np.linspace(xc - 3.2 * w, xc + 3.2 * w, 500)
            vals = a * np.exp(-(pts - xc) ** 2 / (2 * w ** 2)) * np.cos(kk * (pts - xc) + c * (pts - xc) ** 2)
            g = VGroup()
            for i in range(0, len(pts) - 6, 6):
                seg = VMobject().set_points_smoothly([ax2.c2p(pts[j], vals[j]) for j in range(i, i + 7)])
                f = (pts[i] - (xc - 3.2 * w)) / (6.4 * w)
                seg.set_stroke(interpolate_color(BLUE_C, RED_C, f) if c != 0 else WHITE, 2.5)
                g.add(seg)
            return g

        p0 = chirped(-2.5, 0.45, 1.0, 0.0)
        p1 = chirped(10.0, 1.6, 0.53, -1.6)
        z0 = MathTex(r"x=0", font_size=34).next_to(ax2.c2p(-2.5, -1.1), DOWN)
        z1 = MathTex(r"x", font_size=34).next_to(ax2.c2p(10, -1.1), DOWN)
        arr = Arrow(ax2.c2p(0.5, 0.6), ax2.c2p(6.0, 0.6), color=GREY_B, buff=0)
        gvd = MathTex(r"\tau(x)=\tau_0\sqrt{1+\Big(\frac{x\,k''}{\tau_0^2}\Big)^2}", r",\qquad",
                      r"k''=\frac{\partial^2k}{\partial\omega^2}", font_size=44).to_edge(UP, buff=0.5)
        ld = MathTex(r"L_D=\tau_0^2/|k''|:\ \ \tau=\sqrt2\,\tau_0", font_size=36, color=GREY_B).next_to(gvd, DOWN, buff=0.3)
        red = Tex("red ahead", font_size=30, color=RED_C).next_to(p1, UP, buff=0.1).shift(RIGHT * 1.6)
        blue = Tex("blue behind", font_size=30, color=BLUE_C).next_to(p1, UP, buff=0.1).shift(LEFT * 1.6)
        with self.say("The second derivative matters too. If the group velocity itself depends on frequency, "
                      "that is group velocity dispersion, k double prime, the colours inside the pulse separate. "
                      "In normal dispersion red runs ahead and blue lags behind: the pulse is chirped and longer."):
            self.play(Create(ax2), Create(p0), FadeIn(z0), run_time=1.5)
            self.play(GrowArrow(arr), TransformFromCopy(p0, p1), FadeIn(z1), run_time=2.5)
            self.play(FadeIn(red), FadeIn(blue))
        with self.say("A Gaussian pulse of width tau zero grows like tau of x equals tau zero times the square "
                      "root of one plus x k double prime over tau zero squared, all squared. Note tau zero "
                      "squared in the denominator: the shorter the pulse, the faster it spreads. After one "
                      "dispersion length it is already root two longer."):
            self.play(Write(gvd), run_time=3)
            self.play(Circumscribe(gvd[0], color=YELLOW), run_time=1.5)
            self.play(FadeIn(ld))
        self.clear_all()


# =========================================================================== 3
class C03Coherence(Chapter):
    def construct(self):
        self.card(3, "Coherence", "Kohärenz")
        # Michelson schematic (left)
        S = np.array([-6.4, 0.6, 0])
        BS = np.array([-4.0, 0.6, 0])
        M1 = np.array([-4.0, 2.9, 0])
        M2x = ValueTracker(-1.6)
        D = np.array([-4.0, -1.7, 0])
        src = Dot(S, color=YELLOW, radius=0.12)
        srcl = Tex("source", font_size=26).next_to(src, DOWN)
        bs = Line(BS + np.array([-0.4, -0.4, 0]), BS + np.array([0.4, 0.4, 0]), color=GREY_A, stroke_width=5)
        m1 = Line(M1 + LEFT * 0.5, M1 + RIGHT * 0.5, color=WHITE, stroke_width=7)
        m2 = always_redraw(lambda: Line([M2x.get_value(), 0.1, 0], [M2x.get_value(), 1.1, 0], color=WHITE,
                                        stroke_width=7))
        det = Square(0.4, color=GREEN, fill_opacity=0.6).move_to(D)
        detl = Tex("detector", font_size=26).next_to(det, DOWN)
        beams = always_redraw(lambda: VGroup(
            Line(S, BS), Line(BS, M1), Line(BS, [M2x.get_value(), 0.6, 0]), Line(BS, D)
        ).set_stroke(YELLOW, 2.5, opacity=0.7))
        dl = always_redraw(lambda: MathTex(r"\Delta L", font_size=30).next_to(
            Line([-1.6, 1.3, 0], [M2x.get_value(), 1.3, 0]), UP, buff=0.05))
        mich = VGroup(beams, src, srcl, bs, m1, m2, det, detl)
        ieq = MathTex(r"I=I_0\big(1+\cos k\Delta L\big)", font_size=40).move_to([3.2, 2.6, 0])
        with self.say("How long can a wave interfere with a delayed copy of itself? Split it in a Michelson "
                      "interferometer, delay one arm by delta L, and recombine. For perfectly monochromatic "
                      "light the detector sees I zero times one plus cosine k delta L: fringes forever, "
                      "with visibility one."):
            self.play(FadeIn(mich), run_time=1.5)
            self.add(dl)
            self.play(Write(ieq), run_time=1.5)
            self.play(M2x.animate.set_value(-0.6), run_time=self.t_left(0.5), rate_func=there_and_back)

        ax = Axes(x_range=[-6, 6, 2], y_range=[0, 2.1, 1], x_length=6.6, y_length=2.6,
                  axis_config={"include_ticks": False}).move_to([3.3, 0.2, 0])
        xl = MathTex(r"\Delta L", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1)
        Lc = 2.5
        fr = ax.plot(lambda x: 1 + np.exp(-(x / Lc) ** 2) * np.cos(6 * x), x_range=[-6, 6, 0.01],
                     color=WHITE, stroke_width=2)
        e1 = DashedVMobject(ax.plot(lambda x: 1 + np.exp(-(x / Lc) ** 2), color=ENV), num_dashes=40)
        e2 = DashedVMobject(ax.plot(lambda x: 1 - np.exp(-(x / Lc) ** 2), color=ENV), num_dashes=40)
        vis = MathTex(r"V=\frac{I_\text{max}-I_\text{min}}{I_\text{max}+I_\text{min}}", font_size=36).move_to([3.3, -2.0, 0])
        with self.say("Real light has a finite bandwidth. Each frequency makes its own fringes, with slightly "
                      "different periods, and as the delay grows they wash out. The visibility, I max minus I min "
                      "over I max plus I min, falls from one to zero."):
            self.play(Create(ax), FadeIn(xl), Create(fr), run_time=2.5)
            self.play(Create(e1), Create(e2), Write(vis), run_time=2)
        wk = MathTex(r"g^{(1)}(\tau)\ \propto\ \int|\tilde E(\omega)|^2e^{i\omega\tau}\,\mathrm d\omega",
                     font_size=38).move_to([3.3, -3.1, 0])
        with self.say("The Wiener-Khinchin theorem makes this exact. The fringe envelope, the field "
                      "autocorrelation g one of tau, is the Fourier transform of the power spectrum. "
                      "The same Fourier pair as before, now between linewidth and coherence."):
            self.play(Write(wk), run_time=2.5)
        self.clear_all()

        lc = MathTex(r"\tau_c\approx\frac{1}{\Delta\nu},\qquad L_c=c\,\tau_c\approx\frac{\lambda^2}{\Delta\lambda}",
                     font_size=52).shift(UP * 2.2)
        rows = VGroup(
            MathTex(r"\text{white light: }\ \lambda\approx550\ \text{nm},\ \Delta\lambda\approx300\ \text{nm}"
                    r"\ \Rightarrow\ L_c\approx1\ \mu\text{m}", font_size=36),
            MathTex(r"\text{stabilised laser: }\ \Delta\nu\approx1\ \text{MHz}\ \Rightarrow\ L_c\approx300\ \text{m}",
                    font_size=36),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).next_to(lc, DOWN, buff=0.6)
        with self.say("So the coherence time is about one over the bandwidth, and the coherence length is c times "
                      "that, roughly lambda squared over delta lambda. White light, at about half a micron with "
                      "three hundred nanometres of bandwidth, is coherent over about one micron. That's why a soap "
                      "film shows colours and a window pane doesn't. A stabilised laser with a one megahertz "
                      "linewidth: three hundred metres."):
            self.play(Write(lc), run_time=2.5)
            self.play(FadeIn(rows[0], shift=UP * 0.2), run_time=1)
            self.wait(self.t_left(0.5))
            self.play(FadeIn(rows[1], shift=UP * 0.2), run_time=1)
        sc = MathTex(r"\text{spatial coherence:}\quad a\,\theta_s\ll\lambda", font_size=44, color=TEAL_C).shift(DOWN * 1.6)
        scl = Tex(r"$a$: transverse distance, $\theta_s$: angular size of the source", font_size=30,
                  color=GREY_B).next_to(sc, DOWN, buff=0.25)
        with self.say("There is a second kind: spatial coherence. An extended source illuminates two points a "
                      "distance a apart coherently only if a times the source's angular size is much smaller than "
                      "lambda. Sunlight, half a degree wide, is coherent over a few tens of micrometres; a star, "
                      "far smaller in angle, over metres. That is how stellar interferometers measure star diameters."):
            self.play(Write(sc), FadeIn(scl), run_time=2.5)
        self.clear_all()


# =========================================================================== 4
class C04Matter(Chapter):
    def construct(self):
        self.card(4, "Light in matter", "Licht und Materie")
        nuc = Dot([-4.5, -1.4, 0], radius=0.22, color=RED_D)
        nl = MathTex("+", font_size=36).move_to(nuc)
        t = ValueTracker(0)

        def ey():
            return -1.4 + 0.6 * np.sin(2.2 * t.get_value())

        def spring():
            y0, y1 = nuc.get_center()[1] - 0.25, None
            top = np.array([-4.5, ey() + 2.2, 0])
            pts = [nuc.get_center() + UP * 0.22]
            n = 14
            for i in range(1, n):
                p = pts[0] + (top - pts[0]) * i / n
                pts.append(p + RIGHT * (0.18 if i % 2 else -0.18))
            pts.append(top + DOWN * 0.15)
            return VMobject().set_points_as_corners(pts).set_stroke(GREY_B, 2.5)

        el = always_redraw(lambda: Dot([-4.5, ey() + 2.2, 0], radius=0.13, color=BLUE_C))
        sp = always_redraw(spring)
        wave = always_redraw(lambda: FunctionGraph(
            lambda x: 0.35 * np.sin(2.2 * t.get_value() - 2.5 * x) + 0.8, x_range=[-6.8, -5.4], color=EC))
        eom = MathTex(r"m\big(\ddot x+\gamma\dot x+\omega_0^2x\big)=-e\,E_0e^{-i\omega t}", font_size=40).move_to([2.2, 2.4, 0])
        with self.say("Why is n not one? Because light shakes the electrons in the material. Model each bound "
                      "electron as a damped harmonic oscillator, the Lorentz model, with resonance frequency "
                      "omega zero and damping gamma, driven by the light field. The oscillating electrons form "
                      "a polarisation, the polarisation radiates, and the field you see is the sum of the "
                      "incoming wave and that radiation."):
            self.play(FadeIn(nuc), FadeIn(nl), FadeIn(el), FadeIn(sp), FadeIn(wave), run_time=1)
            self.play(Write(eom), t.animate.set_value(3), run_time=3, rate_func=linear)
            self.play(t.animate.set_value(3 + self.t_left()), run_time=self.t_left(), rate_func=linear)
        chi = MathTex(r"\chi(\omega)=\frac{\omega_p^2}{\omega_0^2-\omega^2-i\gamma\omega},", r"\quad n^2=1+\chi,",
                      r"\quad n=n_R+i\,n_I", font_size=40).move_to([2.2, 0.6, 0])
        chi.scale_to_fit_width(min(chi.width, 8.4))
        with self.say("Solving it gives the susceptibility: chi of omega equals omega p squared over omega zero "
                      "squared minus omega squared minus i gamma omega, and n squared is one plus chi. "
                      "So the refractive index is complex. Its real part sets the phase velocity; its imaginary "
                      "part sets the absorption."):
            self.play(Write(chi), t.animate.set_value(t.get_value() + self.t_left()), run_time=self.t_left(),
                      rate_func=linear)
        self.clear_all()

        w0, g = 1.0, 0.08
        D = lambda w: (w0 ** 2 - w ** 2) ** 2 + (g * w) ** 2
        nr = lambda w: 0.04 * (w0 ** 2 - w ** 2) / D(w)
        ni = lambda w: 0.04 * g * w / D(w)
        ax = Axes(x_range=[0.6, 1.4, 0.2], y_range=[-0.3, 0.55, 0.25], x_length=8.5, y_length=4.6,
                  axis_config={"include_ticks": False}).shift(DOWN * 0.7 + LEFT * 1.3)
        xl = MathTex(r"\omega", font_size=34).next_to(ax.x_axis, RIGHT, buff=0.1)
        w0m = MathTex(r"\omega_0", font_size=30).next_to(ax.c2p(1.0, -0.3), DOWN, buff=0.1)
        cR = ax.plot(nr, x_range=[0.6, 1.4, 0.002], color=BLUE_C, stroke_width=3.5)
        cI = ax.plot(ni, x_range=[0.6, 1.4, 0.002], color=RED_C, stroke_width=3.5)
        lR = MathTex(r"n_R-1", font_size=34, color=BLUE_C).next_to(ax.c2p(0.75, nr(0.75)), UP, buff=0.15)
        lI = MathTex(r"n_I", font_size=34, color=RED_C).next_to(ax.c2p(1.05, ni(1.05)), RIGHT, buff=0.15)
        band = Rectangle(width=ax.c2p(1.04, 0)[0] - ax.c2p(0.96, 0)[0], height=4.6, stroke_width=0,
                         fill_color=YELLOW, fill_opacity=0.12).move_to(ax.c2p(1.0, 0.125))
        an = Tex("anomalous", font_size=28, color=YELLOW).next_to(band, UP, buff=0.05)
        nm1 = Tex("normal", font_size=28).move_to(ax.c2p(0.72, -0.12))
        nm2 = Tex("normal", font_size=28).move_to(ax.c2p(1.28, 0.12))
        with self.say("Here is the result for a dilute gas near one resonance. Far from the line, n rises with "
                      "frequency. That is normal dispersion, the reason a prism bends blue more than red. "
                      "Inside the line, n falls with frequency: anomalous dispersion. And exactly there the "
                      "imaginary part peaks, and the medium absorbs."):
            self.play(Create(ax), FadeIn(xl), FadeIn(w0m), run_time=1)
            self.play(Create(cR), FadeIn(lR), run_time=2)
            self.play(FadeIn(nm1), FadeIn(nm2))
            self.play(Create(cI), FadeIn(lI), FadeIn(band), FadeIn(an), run_time=2)
        bl = MathTex(r"I(x)=I_0\,e^{-\alpha x},", r"\quad \alpha=\frac{2\omega}{c}\,n_I", font_size=38)
        bl.to_corner(UR, buff=0.5)
        bll = Tex("Beer--Lambert", font_size=28, color=GREY_B).next_to(bl, DOWN, buff=0.15)
        with self.say("The intensity then decays exponentially, I zero e to the minus alpha x, the Beer-Lambert law, "
                      "with the absorption coefficient alpha equal to two omega n I over c."):
            self.play(Write(bl), FadeIn(bll), run_time=2)
        self.clear_all()

        pl = MathTex(r"n^2=1-\frac{\omega_p^2}{\omega^2},\qquad \omega_p^2=\frac{e^2N}{\varepsilon_0m}",
                     font_size=48).shift(UP * 2.4)
        ax2 = Axes(x_range=[0, 3, 1], y_range=[-2, 1.2, 1], x_length=7, y_length=3.4,
                   axis_config={"include_ticks": False}).shift(DOWN * 0.9)
        n2 = ax2.plot(lambda w: 1 - 1 / w ** 2, x_range=[0.58, 3, 0.01], color=BLUE_C, stroke_width=3.5)
        wp = DashedLine(ax2.c2p(1, -2), ax2.c2p(1, 1.2), color=GREY_B)
        wpl = MathTex(r"\omega_p", font_size=30).next_to(ax2.c2p(1, -2), DOWN, buff=0.1)
        n2l = MathTex(r"n^2", font_size=32, color=BLUE_C).next_to(ax2.c2p(3, 0.9), UP, buff=0.1)
        xl2 = MathTex(r"\omega", font_size=32).next_to(ax2.x_axis, RIGHT, buff=0.1)
        r1 = Tex(r"$n^2<0$: reflected", font_size=30, color=RED_C).move_to(ax2.c2p(0.5, 0.6))
        r2 = Tex(r"transparent", font_size=30, color=GREEN).move_to(ax2.c2p(2.2, 0.3))
        with self.say("Remove the spring and you have free electrons: a metal, or a plasma. Then n squared equals "
                      "one minus omega p squared over omega squared. Below the plasma frequency, n squared is "
                      "negative, n is imaginary, the wave cannot propagate and is reflected. That is why metals "
                      "shine. Above it, the material turns transparent, which is why the ionosphere reflects "
                      "shortwave radio but lets satellite signals through."):
            self.play(Write(pl), run_time=2.5)
            self.play(Create(ax2), FadeIn(xl2), Create(wp), FadeIn(wpl), run_time=1)
            self.play(Create(n2), FadeIn(n2l), run_time=1.5)
            self.play(FadeIn(r1), run_time=1)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(r2), run_time=1)
        self.clear_all()


# =========================================================================== 5
def fresnel(a, n1, n2):
    s = n1 * np.sin(a) / n2
    if s >= 1:
        return 1.0, 1.0
    b = np.arcsin(s)
    rs = (n1 * np.cos(a) - n2 * np.cos(b)) / (n1 * np.cos(a) + n2 * np.cos(b))
    rp = (n2 * np.cos(a) - n1 * np.cos(b)) / (n2 * np.cos(a) + n1 * np.cos(b))
    return rs ** 2, rp ** 2


class C05Interfaces(Chapter):
    def rays(self, a, n1, n2, O, L=3.0):
        din = np.array([np.sin(a), -np.cos(a), 0])
        inc = Arrow(O - L * din, O, buff=0, color=RAY, stroke_width=5, max_tip_length_to_length_ratio=0.08)
        Rs, Rp = fresnel(a, n1, n2)
        R = (Rs + Rp) / 2
        refl = Arrow(O, O + L * np.array([np.sin(a), np.cos(a), 0]), buff=0, color=RAY, stroke_width=5,
                     max_tip_length_to_length_ratio=0.08).set_opacity(0.25 + 0.75 * np.sqrt(R))
        g = VGroup(inc, refl)
        s = n1 * np.sin(a) / n2
        alab = MathTex(rf"\alpha={np.degrees(a):.0f}^\circ", font_size=32).move_to(O + np.array([-1.3, 1.9, 0]))
        g.add(alab, Arc(radius=0.8, start_angle=PI / 2, angle=a, arc_center=O, color=WHITE))
        if s < 1:
            b = np.arcsin(s)
            tr = Arrow(O, O + L * np.array([np.sin(b), -np.cos(b), 0]), buff=0, color=RAY, stroke_width=5,
                       max_tip_length_to_length_ratio=0.08).set_opacity(0.25 + 0.75 * np.sqrt(1 - R))
            g.add(tr, Arc(radius=0.8, start_angle=-PI / 2, angle=b, arc_center=O, color=WHITE),
                  MathTex(rf"\beta={np.degrees(b):.0f}^\circ", font_size=32).move_to(O + np.array([1.4, -1.9, 0])))
        else:
            g.add(Tex("total internal reflection", font_size=30, color=YELLOW).move_to(O + np.array([0, -1.6, 0])))
        return g

    def construct(self):
        self.card(5, "Interfaces", "Grenzflächen")
        O = np.array([-3.2, -0.3, 0])
        lower = Rectangle(width=7.0, height=3.4, stroke_width=0, fill_color=GLASS, fill_opacity=0.45)
        lower.move_to(O + DOWN * 1.7)
        surf = Line(O + LEFT * 3.5, O + RIGHT * 3.5, color=GREY_B)
        normal = DashedLine(O + UP * 3.0, O + DOWN * 3.0, color=GREY_C)
        l1 = MathTex(r"n_1=1", font_size=32).move_to(O + np.array([-2.6, 0.4, 0]))
        l2 = MathTex(r"n_2=1.5", font_size=32).move_to(O + np.array([-2.5, -0.4, 0]))
        a = ValueTracker(np.radians(25))
        R = always_redraw(lambda: self.rays(a.get_value(), 1.0, 1.5, O))
        snell = MathTex(r"\alpha'=\alpha,\qquad n_1\sin\alpha=n_2\sin\beta", font_size=40).move_to([3.6, 2.5, 0])
        with self.say("At a boundary, the fields must match along the surface, at every point and every moment. "
                      "That alone fixes the angles. The angle of reflection equals the angle of incidence, and "
                      "n one sine alpha equals n two sine beta: Snell's law. Going into the denser medium, the ray "
                      "bends towards the normal."):
            self.play(FadeIn(lower), Create(surf), Create(normal), FadeIn(l1), FadeIn(l2), run_time=1)
            self.add(R)
            self.play(Write(snell), run_time=2)
            self.play(a.animate.set_value(np.radians(70)), run_time=self.t_left(0.6))
            self.play(a.animate.set_value(np.radians(40)), run_time=self.t_left())
        nr = MathTex(r"r=\frac{n_1-n_2}{n_1+n_2},\qquad R=r^2", font_size=40).move_to([3.6, 1.0, 0])
        gl = MathTex(r"\text{glass: } R=4\%", font_size=36, color=GREY_B).next_to(nr, DOWN, buff=0.3)
        with self.say("How much is reflected follows from the same boundary conditions: the Fresnel equations, "
                      "separately for s polarisation, perpendicular to the plane of incidence, and p, parallel to it. "
                      "At normal incidence both reduce to r equals n one minus n two over n one plus n two. "
                      "Glass in air reflects four percent per surface."):
            self.play(Write(nr), run_time=2)
            self.play(a.animate.set_value(np.radians(5)), FadeIn(gl), run_time=2)
        self.clear_all()

        ax = Axes(x_range=[0, 90, 15], y_range=[0, 1, 0.25], x_length=8, y_length=4.6,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [0, 30, 60, 90]},
                  y_axis_config={"numbers_to_include": [0, 0.5, 1]}).shift(DOWN * 0.6 + LEFT * 1.5)
        xl = MathTex(r"\alpha\ (^\circ)", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1)
        cs = ax.plot(lambda d: fresnel(np.radians(d), 1, 1.5)[0], x_range=[0, 89.9, 0.2], color=TEAL_C, stroke_width=3.5)
        cp = ax.plot(lambda d: fresnel(np.radians(d), 1, 1.5)[1], x_range=[0, 89.9, 0.2], color=ORANGE, stroke_width=3.5)
        ls = MathTex(r"R_s", color=TEAL_C, font_size=34).next_to(ax.c2p(75, fresnel(np.radians(75), 1, 1.5)[0]), UL, buff=0.1)
        lp = MathTex(r"R_p", color=ORANGE, font_size=34).next_to(ax.c2p(82, fresnel(np.radians(82), 1, 1.5)[1]), RIGHT, buff=0.15)
        aB = np.degrees(np.arctan(1.5))
        bd = Dot(ax.c2p(aB, 0), color=YELLOW, radius=0.09)
        bl = MathTex(r"\alpha_B", font_size=32, color=YELLOW).next_to(bd, UP, buff=0.15)
        beq = MathTex(r"\tan\alpha_B=\frac{n_2}{n_1}", font_size=42, color=YELLOW).to_corner(UR, buff=0.6)
        bn = MathTex(r"=56.3^\circ\ \text{(glass)}", font_size=32, color=GREY_B).next_to(beq, DOWN, buff=0.2)
        why = Tex(r"reflected $\perp$ refracted:\\ dipoles don't radiate\\ along their axis", font_size=30).next_to(bn, DOWN, buff=0.5)
        with self.say("Here are the reflectances against the angle of incidence, from air into glass. R s rises "
                      "steadily. R p drops to zero at Brewster's angle, tan alpha B equals n two over n one, "
                      "fifty-six degrees for glass. There the reflected and refracted rays are perpendicular, "
                      "the dipoles in the glass oscillate along the would-be reflected direction, and a dipole "
                      "does not radiate along its axis. Light reflected at Brewster's angle is purely s polarised."):
            self.play(Create(ax), FadeIn(xl), run_time=1)
            self.play(Create(cs), FadeIn(ls), Create(cp), FadeIn(lp), run_time=2.5)
            self.play(FadeIn(bd, scale=2), FadeIn(bl), Write(beq), FadeIn(bn), run_time=2)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(why), run_time=1)
        self.clear_all()

        O2 = np.array([-3.2, 0.2, 0])
        upper = Rectangle(width=7.0, height=3.2, stroke_width=0, fill_color=GLASS, fill_opacity=0.45).move_to(O2 + UP * 1.6)
        surf2 = Line(O2 + LEFT * 3.5, O2 + RIGHT * 3.5, color=GREY_B)
        nrm2 = DashedLine(O2 + UP * 3.0, O2 + DOWN * 3.2, color=GREY_C)
        m1 = MathTex(r"n_1=1.5", font_size=32).move_to(O2 + np.array([-2.5, 0.4, 0]))
        m2 = MathTex(r"n_2=1", font_size=32).move_to(O2 + np.array([-2.6, -0.4, 0]))
        a2 = ValueTracker(np.radians(20))
        R2 = always_redraw(lambda: self.rays(a2.get_value(), 1.5, 1.0, O2, L=2.8))
        tir = MathTex(r"\sin\alpha_\text{tr}=\frac{n_2}{n_1}", font_size=42).move_to([3.7, 2.4, 0])
        tirn = MathTex(r"\alpha_\text{tr}=41.8^\circ\ \text{(glass}\to\text{air)}", font_size=32, color=GREY_B).next_to(tir, DOWN, buff=0.25)
        ev = MathTex(r"E_t\propto e^{-\gamma x},\quad 1/\gamma\sim\lambda", font_size=38, color=TEAL_C).move_to([3.7, 0.2, 0])
        evl = Tex("evanescent wave", font_size=30, color=TEAL_C).next_to(ev, DOWN, buff=0.2)
        with self.say("Now go the other way, from glass into air. The refracted ray bends away from the normal, "
                      "and beyond the critical angle, sine alpha equals n two over n one, forty-two degrees, "
                      "there is no refracted ray at all. Total internal reflection: the principle of the optical fibre."):
            self.play(FadeIn(upper), Create(surf2), Create(nrm2), FadeIn(m1), FadeIn(m2), run_time=1)
            self.add(R2)
            self.play(Write(tir), FadeIn(tirn), run_time=2)
            self.play(a2.animate.set_value(np.radians(60)), run_time=self.t_left(), rate_func=linear)
        with self.say("The field does not stop sharply at the surface, though. An evanescent wave reaches about a "
                      "wavelength into the air and decays exponentially. On average it carries no energy across, "
                      "unless you bring a second surface close enough to catch it."):
            self.play(Write(ev), FadeIn(evl), run_time=2)
        self.clear_all()
