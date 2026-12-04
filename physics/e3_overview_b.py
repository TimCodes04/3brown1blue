"""E3 Optik in 20 minutes, chapters 6-10 and summary (imaging, diffraction, layers,
polarisation, beams/lasers/photons)."""
from scipy.special import j1

from e3_overview_common import *


# =========================================================================== 6
class C06Imaging(Chapter):
    def construct(self):
        self.card(6, "Imaging", "Abbildung")
        fer = MathTex(r"\delta\int_S n(\mathbf r)\,\mathrm ds=0", font_size=56).shift(UP * 2.4)
        ferl = Tex("Fermat: the optical path length is stationary", font_size=34, color=GREY_B).next_to(fer, DOWN, buff=0.3)
        Q, P = np.array([-4.5, -0.3, 0]), np.array([4.5, -0.3, 0])
        lens = Ellipse(width=0.7, height=3.2, color=BLUE_C, fill_opacity=0.25).move_to([0, -0.3, 0])
        paths = VGroup(*[VMobject().set_points_as_corners([Q, [0, -0.3 + h, 0], P]) for h in np.linspace(-1.4, 1.4, 7)])
        paths.set_stroke(YELLOW, 2, opacity=0.8)
        q, p = Dot(Q, color=WHITE), Dot(P, color=WHITE)
        eqp = Tex("all paths $Q\\to P$: same optical length $\\Rightarrow$ arrive in phase", font_size=32).shift(DOWN * 2.6)
        with self.say("Geometrical optics follows from one principle. Fermat: light takes the path whose optical path "
                      "length, the integral of n d s, is stationary. Snell's law is Fermat's principle at a single "
                      "surface. And an image forms when every path from an object point to its image point has "
                      "the same optical length: the longer geometric path through the thin edge of a lens is "
                      "balanced by the extra glass in the middle, so all rays arrive in phase."):
            self.play(Write(fer), FadeIn(ferl), run_time=2.5)
            self.play(FadeIn(lens), FadeIn(q), FadeIn(p), run_time=1)
            self.play(LaggedStart(*[Create(m) for m in paths], lag_ratio=0.15), run_time=2.5)
            self.play(FadeIn(eqp))
        self.clear_all()

        # thin-lens ray diagram, f = 1.6, g = 3.2 -> b = 3.2 (scaled for screen)
        s = 1.0
        f, g, G = 1.8, 3.4, 1.2
        b = 1 / (1 / f - 1 / g)
        B = -G * b / g
        y0 = -0.6
        X = lambda x: x * s - 0.6
        axis = Line([-6.8, y0, 0], [6.8, y0, 0], color=GREY_C)
        lens = DoubleArrow([X(0), y0 - 2.4, 0], [X(0), y0 + 2.4, 0], buff=0, color=BLUE_C, stroke_width=4,
                           tip_length=0.2)
        F1 = Dot([X(-f), y0, 0], color=BLUE_C); F2 = Dot([X(f), y0, 0], color=BLUE_C)
        Fl1 = MathTex("F", font_size=30).next_to(F1, DOWN, buff=0.1)
        Fl2 = MathTex("F'", font_size=30).next_to(F2, DOWN, buff=0.1)
        obj = Arrow([X(-g), y0, 0], [X(-g), y0 + G, 0], buff=0, color=GREEN, stroke_width=6)
        img = Arrow([X(b), y0, 0], [X(b), y0 + B, 0], buff=0, color=GREEN_E, stroke_width=6)
        top = np.array([X(-g), y0 + G, 0])
        r1 = VMobject().set_points_as_corners([top, [X(0), y0 + G, 0], [X(b), y0 + B, 0]]).set_stroke(YELLOW, 3)
        r2 = Line(top, [X(b), y0 + B, 0]).set_stroke(ORANGE, 3)
        r3 = VMobject().set_points_as_corners([top, [X(0), y0 + B, 0], [X(b), y0 + B, 0]]).set_stroke(TEAL_C, 3)
        gl = BraceBetweenPoints([X(-g), y0 - 0.5, 0], [X(0), y0 - 0.5, 0], DOWN)
        bl = BraceBetweenPoints([X(0), y0 - 2.0, 0], [X(b), y0 - 2.0, 0], DOWN)
        glab = MathTex("g", font_size=34).next_to(gl, DOWN, buff=0.1)
        blab = MathTex("b", font_size=34).next_to(bl, DOWN, buff=0.1)
        tl = MathTex(r"\frac1g+\frac1b=\frac1f", font_size=50).to_corner(UL, buff=0.5)
        rule = MathTex(r"\alpha_b=\alpha_a-\frac{x}{f}", font_size=40, color=GREY_B).next_to(tl, RIGHT, buff=1.0)
        with self.say("For a thin lens, everything follows from one rule: a ray at height x is bent by minus x over f. "
                      "So a ray parallel to the axis goes through the focal point, a ray through the centre goes "
                      "straight on, and a ray through the front focal point leaves parallel. Where they meet is "
                      "the image. With object distance g and image distance b: one over g plus one over b equals "
                      "one over f."):
            self.play(Create(axis), GrowFromCenter(lens), FadeIn(F1), FadeIn(F2), FadeIn(Fl1), FadeIn(Fl2), GrowArrow(obj), run_time=1.5)
            self.play(FadeIn(rule))
            self.play(Create(r1), run_time=1.5)
            self.play(Create(r2), run_time=1.2)
            self.play(Create(r3), run_time=1.2)
            self.play(GrowArrow(img), FadeIn(gl), FadeIn(bl), FadeIn(glab), FadeIn(blab), run_time=1)
            self.play(Write(tl), run_time=1.5)
        mag = MathTex(r"V_T=\frac{B}{G}=-\frac{b}{g}", font_size=40).to_corner(UR, buff=0.5)
        lm = MathTex(r"\frac1f=(n-1)\Big(\frac1{R_1}-\frac1{R_2}\Big)", font_size=40).next_to(mag, DOWN, buff=0.4).align_to(mag, RIGHT)
        with self.say("This image is real and inverted, with transverse magnification minus b over g. The focal "
                      "length itself comes from the shape of the lens, the lensmaker's equation: one over f equals "
                      "n minus one, times one over R one minus one over R two."):
            self.play(Write(mag), run_time=1.5)
            self.play(Write(lm), run_time=2)
        self.clear_all()

        mats = MathTex(r"\begin{pmatrix}x\\ n\alpha\end{pmatrix}", r"\qquad",
                       r"\hat T=\begin{pmatrix}1&d/n\\0&1\end{pmatrix}", r"\qquad",
                       r"\hat D=\begin{pmatrix}1&0\\-1/f&1\end{pmatrix}", font_size=44).shift(UP * 1.8)
        prod = MathTex(r"\hat M=\hat T_3\,\hat D_2\,\hat T_2\,\hat D_1\,\hat T_1", font_size=44).next_to(mats, DOWN, buff=0.6)
        first = Tex("first element on the right", font_size=30, color=GREY_B).next_to(prod, DOWN, buff=0.2)
        ab = Tex(r"paraxial optics ignores aberrations: spherical, chromatic, astigmatism, \dots",
                 font_size=32, color=ORANGE).shift(DOWN * 2.6)
        with self.say("For several elements, write each one as a two by two matrix acting on the ray height and the "
                      "reduced angle: propagation over d is one, d over n, zero, one; a thin lens is one, zero, minus "
                      "one over f, one. Multiply them, with the first element on the right. Microscope, telescope and "
                      "the eye are this machinery applied twice. The price of spherical surfaces and real glass is "
                      "aberrations, which the paraxial formulas ignore."):
            self.play(Write(mats), run_time=3)
            self.play(Write(prod), FadeIn(first), run_time=2.5)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(ab), run_time=1)
        self.clear_all()


# =========================================================================== 7
def sinc2(x):
    return np.sinc(x / PI) ** 2


class C07Diffraction(Chapter):
    def construct(self):
        self.card(7, "Diffraction", "Beugung")
        wall_x = -1.0
        top = Rectangle(width=0.25, height=2.6, fill_color=GREY_D, fill_opacity=1, stroke_width=0).move_to([wall_x, 2.2, 0])
        bot = Rectangle(width=0.25, height=2.6, fill_color=GREY_D, fill_opacity=1, stroke_width=0).move_to([wall_x, -2.2, 0])
        r = ValueTracker(0.05)
        fronts = VGroup(*[Line([x, -3.3, 0], [x, 3.3, 0], color=BLUE_C, stroke_width=2) for x in np.arange(-6.5, -1.2, 0.7)])
        srcs = [np.array([wall_x + 0.15, y, 0]) for y in np.linspace(-0.7, 0.7, 5)]
        wavelets = always_redraw(lambda: VGroup(*[
            Arc(radius=(r.get_value() + 0.7 * j) % 3.5 + 0.02, start_angle=-PI / 2, angle=PI, arc_center=c,
                color=BLUE_C, stroke_width=1.5, stroke_opacity=0.5 * (1 - ((r.get_value() + 0.7 * j) % 3.5) / 3.5))
            for c in srcs for j in range(5)]))
        dots = VGroup(*[Dot(c, radius=0.05, color=YELLOW) for c in srcs])
        hu = Tex("every point of the opening: a spherical wave", font_size=32).to_edge(DOWN, buff=0.4)
        with self.say("When light passes an aperture, every point of the opening acts as the source of a spherical "
                      "wave. That is Huygens' principle, made precise by the Fresnel-Kirchhoff integral. "
                      "Far from the aperture, in the Fraunhofer limit, at distances much larger than D squared "
                      "over lambda, that integral becomes something you already know."):
            self.play(FadeIn(top), FadeIn(bot), Create(fronts), run_time=1.5)
            self.add(wavelets)
            self.play(FadeIn(dots), FadeIn(hu), r.animate.set_value(0.7), run_time=1.5, rate_func=linear)
            self.play(r.animate.set_value(0.7 + 0.7 * self.t_left() / 1.2), run_time=self.t_left(), rate_func=linear)
        self.clear_all()

        fr = MathTex(r"U(\theta)\ \propto\ \int\Omega(\rho)\,e^{-ik\rho\sin\theta}\,\mathrm d\rho",
                     r"=\mathrm{F.T.}\{\Omega\}", font_size=44).to_edge(UP, buff=0.4)
        bw = ValueTracker(2.0)
        axa = Axes(x_range=[-3, 3, 1], y_range=[0, 1.3, 1], x_length=4, y_length=2,
                   axis_config={"include_ticks": False}).move_to([-4.4, -0.6, 0])
        axp = Axes(x_range=[-12, 12, 4], y_range=[0, 1.1, 1], x_length=7.0, y_length=3.4,
                   axis_config={"include_ticks": False}).move_to([2.0, -0.6, 0])
        apl = MathTex(r"\Omega(\rho)", font_size=32).next_to(axa, UP, buff=0.1)
        ppl = MathTex(r"I(\theta)", font_size=32).next_to(axp, UP, buff=0.1)
        rho = MathTex(r"\rho", font_size=30).next_to(axa.x_axis, RIGHT, buff=0.1)
        th = MathTex(r"k\sin\theta", font_size=30).next_to(axp.x_axis, RIGHT, buff=0.1)
        ap = always_redraw(lambda: VMobject().set_points_as_corners([
            axa.c2p(-3, 0), axa.c2p(-bw.get_value() / 2, 0), axa.c2p(-bw.get_value() / 2, 1),
            axa.c2p(bw.get_value() / 2, 1), axa.c2p(bw.get_value() / 2, 0), axa.c2p(3, 0)]).set_stroke(YELLOW, 3))
        pat = always_redraw(lambda: axp.plot(lambda q: sinc2(q * bw.get_value() / 2), x_range=[-12, 12, 0.02],
                                             color=BLUE_C, stroke_width=3))
        ss = MathTex(r"\frac{I(\theta)}{I(0)}=\mathrm{sinc}^2\Big(\frac{\pi b\sin\theta}{\lambda}\Big),",
                     r"\quad\text{zeros: } b\sin\theta=m\lambda", font_size=38).to_edge(DOWN, buff=0.35)
        with self.say("The far-field amplitude is the Fourier transform of the aperture function, evaluated at the "
                      "spatial frequency k sine theta. So all of Fraunhofer diffraction is Fourier theorems. A slit "
                      "of width b is a rectangle, and its transform is a sinc. The intensity is sinc squared of "
                      "pi b sine theta over lambda, with zeros wherever b sine theta is a whole number of "
                      "wavelengths. Make the slit narrower, and the pattern gets wider: the similarity theorem again."):
            self.play(Write(fr), run_time=2.5)
            self.play(Create(axa), Create(axp), FadeIn(apl), FadeIn(ppl), FadeIn(rho), FadeIn(th), run_time=1)
            self.play(Create(ap), Create(pat), run_time=1.5)
            self.play(Write(ss), run_time=2)
            self.play(bw.animate.set_value(0.8), run_time=self.t_left(0.5))
            self.play(bw.animate.set_value(2.5), run_time=self.t_left())
        self.clear_all()

        axr = Axes(x_range=[-12, 12, 4], y_range=[0, 1.1, 1], x_length=7, y_length=3.2,
                   axis_config={"include_ticks": False}).move_to([-2.6, -0.4, 0])
        airy = axr.plot(lambda x: (2 * j1(x) / x) ** 2 if abs(x) > 1e-6 else 1.0, x_range=[-12, 12, 0.02],
                        color=BLUE_C, stroke_width=3)
        x1 = 3.8317
        a2 = axr.plot(lambda x: (2 * j1(x - x1) / (x - x1)) ** 2 if abs(x - x1) > 1e-6 else 1.0,
                      x_range=[-12, 12, 0.02], color=ORANGE, stroke_width=3)
        disk = VGroup(*[Circle(radius=rr, stroke_width=0, fill_color=WHITE, fill_opacity=o)
                        for rr, o in [(1.1, 0.06), (0.9, 0.0), (0.55, 1.0)]]).move_to([4.6, 1.0, 0])
        ring = Annulus(inner_radius=0.72, outer_radius=0.95, fill_color=WHITE, fill_opacity=0.25, stroke_width=0).move_to(disk)
        ae = MathTex(r"\sin\theta_\text{min}=1.22\,\frac{\lambda}{D}", font_size=40).move_to([4.3, -1.0, 0])
        dl = MathTex(r"d=1.22\,\frac{\lambda}{\mathrm{NA}}", font_size=40).next_to(ae, DOWN, buff=0.35)
        ray = Tex("Rayleigh: max on first min", font_size=30, color=ORANGE).next_to(axr, DOWN, buff=0.3)
        with self.say("A circular aperture of diameter D gives the Airy pattern, a bright disk with faint rings. "
                      "The first dark ring sits at sine theta equals one point two two lambda over D. "
                      "This is the diffraction limit: no lens can focus light to a spot smaller than about one point "
                      "two two lambda over the numerical aperture. And two point sources are just resolved when the "
                      "maximum of one falls on the first minimum of the other. That is Rayleigh's criterion."):
            self.play(Create(axr), Create(airy), FadeIn(disk), FadeIn(ring), run_time=2)
            self.play(Write(ae), run_time=1.5)
            self.play(Write(dl), run_time=1.5)
            self.wait(self.t_left(0.35))
            self.play(Create(a2), FadeIn(ray), run_time=1.5)
        self.clear_all()

        axg = Axes(x_range=[-1.2, 1.2, 1], y_range=[0, 1.1, 1], x_length=11, y_length=3.4,
                   axis_config={"include_ticks": False}).shift(DOWN * 0.9)
        xl = MathTex(r"\frac{d\sin\theta}{\lambda}", font_size=30).next_to(axg.x_axis, RIGHT, buff=0.1)

        def grating(N):
            def I(u):
                ph = PI * u * 1.0  # kd/2 sin(theta) with u = d sin(theta)/lambda
                env = sinc2(PI * u * 0.25)
                s = np.sin(ph)
                if abs(s) < 1e-6:
                    return env
                return (np.sin(N * ph) / (N * s)) ** 2 * env
            return axg.plot(I, x_range=[-1.2, 1.2, 0.002], color=BLUE_C, stroke_width=3)

        Ns = [2, 3, 5, 10]
        cur = grating(2)
        Nl = MathTex("N=2", font_size=40).to_corner(UR, buff=0.6)
        ge = MathTex(r"d\sin\theta=n\lambda", font_size=46, color=YELLOW).to_edge(UP, buff=0.4)
        with self.say("Now take many slits, N of them, spaced by d. Every slit contributes the same single-slit "
                      "pattern, multiplied by an interference factor. Principal maxima appear where neighbouring "
                      "slits differ by a whole number of wavelengths: d sine theta equals n lambda, the grating "
                      "equation. Watch what happens as N grows: the peaks get sharper, with a width proportional "
                      "to one over N."):
            self.play(Create(axg), FadeIn(xl), Create(cur), FadeIn(Nl), run_time=1.5)
            self.play(Write(ge), run_time=1.5)
            self.wait(self.t_left(0.45))
            for N in Ns[1:]:
                new = grating(N)
                self.play(Transform(cur, new), Transform(Nl, MathTex(f"N={N}", font_size=40).move_to(Nl)),
                          run_time=self.t_left(1 / max(1, 4 - Ns.index(N))) if N != Ns[-1] else self.t_left())
        rp = MathTex(r"\frac{\lambda}{\Delta\lambda}=n\,N", font_size=48).next_to(ge, DOWN, buff=0.35)
        na = Tex(r"sodium doublet: $\lambda/\Delta\lambda\approx 1000$", font_size=32, color=GREY_B).next_to(rp, RIGHT, buff=0.6)
        with self.say("That is why gratings make spectrometers. Their resolving power, lambda over delta lambda, "
                      "equals the diffraction order n times the number of illuminated slits N. Separating the "
                      "sodium doublet in first order takes about a thousand slits."):
            self.play(Write(rp), run_time=2)
            self.play(FadeIn(na))
        self.clear_all()


# =========================================================================== 8
class C08Layers(Chapter):
    def construct(self):
        self.card(8, "Interference in layers", "Interferenz an dünnen Schichten")
        film = Rectangle(width=6, height=1.0, fill_color=TEAL_E, fill_opacity=0.5, stroke_width=1).move_to([-3.1, -0.5, 0])
        sub = Tex("$n_2$", font_size=32).move_to([-5.5, -1.6, 0])
        nf = Tex("$n_f$, $d$", font_size=32).move_to([-5.3, -0.5, 0])
        n1 = Tex("$n_1$", font_size=32).move_to([-5.5, 0.6, 0])
        th, tf = np.radians(35), np.arcsin(np.sin(np.radians(35)) / 1.4)
        A = np.array([-3.4, 0.0, 0])
        Bp = A + np.array([np.tan(tf), -1.0, 0])
        C = Bp + np.array([np.tan(tf), 1.0, 0])
        inc = Line(A + 2.6 * np.array([-np.sin(th), np.cos(th), 0]), A, color=RAY, stroke_width=4)
        r1 = Arrow(A, A + 2.6 * np.array([np.sin(th), np.cos(th), 0]), buff=0, color=RAY, stroke_width=4)
        inside = VMobject().set_points_as_corners([A, Bp, C]).set_stroke(RAY, 3, opacity=0.8)
        r2 = Arrow(C, C + 2.6 * np.array([np.sin(th), np.cos(th), 0]), buff=0, color=ORANGE, stroke_width=4)
        pd = MathTex(r"L=2n_fd\cos\theta_f", r"\ \,(+\tfrac{\lambda}{2}\text{ per reflection at a denser medium})",
                     font_size=36).to_edge(UP, buff=0.4)
        pd[1].set_color(GREY_B)
        with self.say("A thin film splits light into two reflected beams, one from each surface. Their path "
                      "difference is two n f d cosine theta f, with the angle measured inside the film. Add a phase "
                      "jump of pi for every reflection off a denser medium. Whether the two beams add or cancel "
                      "depends on the wavelength, which is why soap bubbles and oil films are coloured."):
            self.play(FadeIn(film), FadeIn(sub), FadeIn(nf), FadeIn(n1), run_time=1)
            self.play(Create(inc), run_time=0.8)
            self.play(GrowArrow(r1), Create(inside), run_time=1.2)
            self.play(GrowArrow(r2), run_time=1)
            self.play(Write(pd), run_time=2.5)
        ar = MathTex(r"d=\frac{\lambda}{4n_f},\qquad n_f=\sqrt{n_1n_2}", font_size=44).move_to([3.6, -0.4, 0])
        arl = Tex(r"glass: $\sqrt{1.5}=1.22$, MgF$_2$: $1.38$", font_size=30, color=GREY_B).next_to(ar, DOWN, buff=0.3)
        arh = Tex("anti-reflection coating", font_size=34, color=YELLOW).next_to(ar, UP, buff=0.3)
        with self.say("Now use it on purpose. A layer a quarter wavelength thick makes the two reflections leave half "
                      "a wavelength apart, and both pick up the same phase jump, so they cancel. They cancel "
                      "completely if their amplitudes match, which needs n f equal to the square root of n one n two. "
                      "For glass that is one point two two; magnesium fluoride, at one point three eight, comes close. "
                      "Every camera lens carries coatings like this."):
            self.play(FadeIn(arh), Write(ar), run_time=2.5)
            self.play(FadeIn(arl))
        self.clear_all()

        ax = Axes(x_range=[0, 4 * PI, PI], y_range=[0, 1.1, 0.5], x_length=9, y_length=3.2,
                  axis_config={"include_ticks": False}).shift(DOWN * 0.45 + LEFT * 1.6)
        xl = MathTex(r"\delta", font_size=34).next_to(ax.x_axis, RIGHT, buff=0.1)
        yl = MathTex(r"I_t/I_0", font_size=32).next_to(ax.y_axis, UP, buff=0.1)
        Fc = lambda R: 4 * R / (1 - R) ** 2
        curves = VGroup()
        labs = VGroup()
        cols = [GREY_B, TEAL_C, YELLOW]
        for i, Rv in enumerate([0.3, 0.7, 0.95]):
            c = ax.plot(lambda d, Rv=Rv: 1 / (1 + Fc(Rv) * np.sin(d / 2) ** 2), x_range=[0, 4 * PI, 0.005],
                        color=cols[i], stroke_width=3)
            curves.add(c)
            labs.add(MathTex(f"R={Rv}", font_size=32, color=cols[i]))
        labs.arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(ax, RIGHT, buff=0.4).shift(UP * 0.6)
        airy = MathTex(r"\frac{I_t}{I_0}=\frac{1}{1+F\sin^2(\delta/2)},\qquad F=\frac{4R}{(1-R)^2},\qquad",
                       r"\delta=\frac{4\pi n_fd}{\lambda}\cos\theta", font_size=36).to_edge(UP, buff=0.4)
        with self.say("Now make both surfaces highly reflective. Light bounces back and forth many times, and all the "
                      "transmitted partial waves add up. The result is the Airy function: transmission equals one over "
                      "one plus F sine squared delta over two, with F equal to four R over one minus R squared. "
                      "As R approaches one, the transmission peaks become extremely narrow."):
            self.play(Write(airy), run_time=3)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=1)
            for c, l in zip(curves, labs):
                self.play(Create(c), FadeIn(l), run_time=1.3)
        fsr = MathTex(r"\Delta\nu_\text{FSR}=\frac{c}{2n_fd},\qquad \tilde F=\frac{\Delta\nu_\text{FSR}}{\Delta\nu_\text{FWHM}}"
                      r"=\frac{\pi\sqrt R}{1-R}", font_size=38).to_edge(DOWN, buff=0.3)
        b = BraceBetweenPoints(ax.c2p(0, 1.05), ax.c2p(2 * PI, 1.05), UP, buff=0.05)
        bt = MathTex(r"\text{FSR}", font_size=30).next_to(b, UP, buff=0.05)
        with self.say("The peaks repeat every free spectral range, c over two n d, and their width is the free spectral "
                      "range divided by the finesse, pi root R over one minus R. With ninety-five percent mirrors the "
                      "finesse is about sixty. So a Fabry-Perot is a high-resolution spectrometer, and it is exactly "
                      "the resonator inside every laser."):
            self.play(FadeIn(b), FadeIn(bt), Write(fsr), run_time=3)
        self.clear_all()


# =========================================================================== 9
class C09Polarisation(Chapter):
    def construct(self):
        self.card(9, "Polarisation", "Polarisation")
        C = np.array([-3.3, -0.3, 0])
        S = 2.0
        eps = ValueTracker(0.0)
        t = ValueTracker(0.0)
        axes = VGroup(Line(C + LEFT * 2.6, C + RIGHT * 2.6), Line(C + DOWN * 2.6, C + UP * 2.6)).set_stroke(GREY_C, 2)
        exl = MathTex("E_x", font_size=30).next_to(C + RIGHT * 2.6, DOWN, buff=0.1)
        eyl = MathTex("E_y", font_size=30).next_to(C + UP * 2.6, LEFT, buff=0.1)
        ell = always_redraw(lambda: ParametricFunction(
            lambda p: C + S * np.array([np.cos(p), np.cos(p + eps.get_value()), 0]), t_range=[0, TAU, 0.02],
            color=YELLOW, stroke_width=3))
        vec = always_redraw(lambda: Arrow(C, C + S * np.array([np.cos(t.get_value()), np.cos(t.get_value() + eps.get_value()), 0]),
                                          buff=0, color=EC, stroke_width=5, max_tip_length_to_length_ratio=0.15))
        eq = MathTex(r"E_x=E_{x0}\cos\omega t,\qquad E_y=E_{y0}\cos(\omega t+\epsilon)", font_size=36).move_to([2.9, 2.6, 0])
        kinds = VGroup(Tex(r"$\epsilon=0,\pi$: linear", font_size=32),
                       Tex(r"$\epsilon=\pm\pi/2$, $E_{x0}=E_{y0}$: circular", font_size=32),
                       Tex(r"otherwise: elliptical", font_size=32)).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.0, 0.4, 0])
        with self.say("Light is transverse, so its field has two independent directions. Write E x as E x zero cosine "
                      "omega t, and E y as E y zero cosine of omega t plus epsilon. The tip of the field vector traces "
                      "an ellipse. A relative phase of zero or pi gives linear polarisation. Equal amplitudes and a "
                      "quarter period of phase give circular polarisation. Anything else is elliptical."):
            self.play(Create(axes), FadeIn(exl), FadeIn(eyl), Write(eq), run_time=1.5)
            self.add(ell, vec)
            self.play(t.animate.set_value(TAU), run_time=2, rate_func=linear)
            self.play(FadeIn(kinds[0]), t.animate.set_value(2 * TAU), run_time=2, rate_func=linear)
            self.play(eps.animate.set_value(PI / 2), t.animate.set_value(3.5 * TAU), run_time=3, rate_func=linear)
            self.play(FadeIn(kinds[1]), t.animate.set_value(4.5 * TAU), run_time=2, rate_func=linear)
            self.play(eps.animate.set_value(PI / 4), FadeIn(kinds[2]),
                      t.animate.set_value(4.5 * TAU + self.t_left()), run_time=self.t_left(), rate_func=linear)
        self.clear_all()

        P = np.array([-3.3, -0.2, 0])
        thv = ValueTracker(0.0)
        pol_axis = always_redraw(lambda: DashedLine(P - 2.4 * np.array([np.sin(thv.get_value()), np.cos(thv.get_value()), 0]),
                                                    P + 2.4 * np.array([np.sin(thv.get_value()), np.cos(thv.get_value()), 0]),
                                                    color=GREY_B))
        Ein = Arrow(P, P + UP * 2.0, buff=0, color=EC, stroke_width=5)
        proj = always_redraw(lambda: Arrow(P, P + 2.0 * np.cos(thv.get_value()) * np.array([np.sin(thv.get_value()), np.cos(thv.get_value()), 0]),
                                           buff=0, color=YELLOW, stroke_width=6, max_tip_length_to_length_ratio=0.2))
        barax = Line([0.0, -2.2, 0], [0.0, 1.8, 0], color=GREY_C)
        bar = always_redraw(lambda: Rectangle(width=0.6, height=max(0.01, 3.8 * np.cos(thv.get_value()) ** 2),
                                              fill_color=YELLOW, fill_opacity=0.8, stroke_width=0).move_to([0.0, -2.2, 0], aligned_edge=DOWN))
        bl = MathTex("I", font_size=32).next_to(barax, UP, buff=0.1)
        mal = MathTex(r"I(\theta)=I_0\cos^2\theta", font_size=48).move_to([3.9, 2.0, 0])
        notes = VGroup(Tex("unpolarised light: $I_0/2$", font_size=32),
                       Tex(r"crossed polarisers: $0$", font_size=32),
                       Tex(r"third one at $45^\circ$ between: $I_0/8$", font_size=32)).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([4.0, 0.0, 0])
        with self.say("A polariser transmits only the field component along its axis. For linearly polarised light at "
                      "angle theta to the axis, the transmitted intensity is I zero cosine squared theta: Malus's law. "
                      "Unpolarised light loses half. Two crossed polarisers block everything, but slide a third one "
                      "between them at forty-five degrees, and an eighth of the light gets through again."):
            self.play(FadeIn(Ein), Create(pol_axis), FadeIn(proj), Create(barax), FadeIn(bar), FadeIn(bl), Write(mal), run_time=2)
            self.play(thv.animate.set_value(PI / 2), run_time=3)
            self.play(thv.animate.set_value(PI / 4), run_time=1.5)
            for nmo in notes:
                self.play(FadeIn(nmo, shift=UP * 0.2), run_time=self.t_left(0.3))
        self.clear_all()

        wp = MathTex(r"\Delta\varphi=\frac{2\pi d}{\lambda}\,(n_e-n_o)", font_size=48).shift(UP * 2.4)
        jm = MathTex(r"W_{\lambda/4}=\begin{pmatrix}1&0\\0&i\end{pmatrix}", r"\qquad",
                     r"W_{\lambda/2}=\begin{pmatrix}1&0\\0&-1\end{pmatrix}", font_size=42).shift(UP * 0.5)
        q = Tex(r"$\lambda/4$, axes at $45^\circ$: linear $\to$ circular", font_size=34).shift(DOWN * 1.2)
        h = Tex(r"$\lambda/2$ turned by $\theta$: polarisation turns by $2\theta$", font_size=34).next_to(q, DOWN, buff=0.35)
        gl = Tex(r"glare is mostly $s$-polarised (Brewster) $\Rightarrow$ polarising sunglasses", font_size=30, color=GREY_B).to_edge(DOWN, buff=0.4)
        with self.say("Birefringent crystals have two refractive indices, ordinary and extraordinary. A plate of "
                      "thickness d delays one component by delta phi equals two pi d over lambda, times n e minus n o. "
                      "In the Jones formalism, wave plates are just two by two matrices. A quarter-wave plate with its "
                      "axes at forty-five degrees to linear polarisation makes circular light. A half-wave plate "
                      "mirrors the polarisation about its axis: turn the plate by theta, and the polarisation "
                      "turns by two theta."):
            self.play(Write(wp), run_time=2.5)
            self.play(Write(jm), run_time=2.5)
            self.play(FadeIn(q), run_time=1)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(h), run_time=1)
        with self.say("And recall Brewster from chapter five: reflected glare is mostly s polarised, which is why "
                      "polarising sunglasses cut it."):
            self.play(FadeIn(gl))
        self.clear_all()


# ========================================================================== 10
class C10Lasers(Chapter):
    def construct(self):
        self.card(10, "Beams, lasers and photons", "Gaußstrahlen, Laser, Photonen")
        ax = Axes(x_range=[-3, 3, 1], y_range=[-3.2, 3.2, 1], x_length=10, y_length=4.2,
                  axis_config={"include_ticks": False, "stroke_opacity": 0}).shift(DOWN * 0.9)
        w = lambda z: np.sqrt(1 + z ** 2)
        beam = ax.get_area(ax.plot(w, x_range=[-3, 3, 0.02]), x_range=[-3, 3],
                           bounded_graph=ax.plot(lambda z: -w(z), x_range=[-3, 3, 0.02]), color=RED, opacity=0.25)
        up = ax.plot(w, x_range=[-3, 3, 0.02], color=RED_C, stroke_width=3)
        dn = ax.plot(lambda z: -w(z), x_range=[-3, 3, 0.02], color=RED_C, stroke_width=3)
        axis = DashedLine(ax.c2p(-3, 0), ax.c2p(3, 0), color=GREY_C)
        asy = VGroup(DashedLine(ax.c2p(-3, -3), ax.c2p(3, 3), color=GREY_B, stroke_width=2),
                     DashedLine(ax.c2p(-3, 3), ax.c2p(3, -3), color=GREY_B, stroke_width=2))
        waist = DoubleArrow(ax.c2p(0, -1), ax.c2p(0, 1), buff=0, color=YELLOW, tip_length=0.15)
        wl = MathTex(r"2w_0", font_size=32, color=YELLOW).next_to(waist, RIGHT, buff=0.1).shift(UP * 0.3)
        zr = VGroup(DashedLine(ax.c2p(1, -1.6), ax.c2p(1, 1.6), color=TEAL_C), DashedLine(ax.c2p(-1, -1.6), ax.c2p(-1, 1.6), color=TEAL_C))
        zl = MathTex(r"z_0", font_size=30, color=TEAL_C).next_to(ax.c2p(1, -1.6), DOWN, buff=0.1)
        fronts = VGroup()
        for z in [-2.4, -1.2, 1.2, 2.4]:
            R = z * (1 + 1 / z ** 2)
            ys = np.linspace(-w(z), w(z), 30)
            pts = [ax.c2p(z - (y ** 2) / (2 * R) * 0.35, y) for y in ys]
            fronts.add(VMobject().set_points_smoothly(pts).set_stroke(WHITE, 2, opacity=0.6))
        fronts.add(Line(ax.c2p(0.0, -1), ax.c2p(0.0, 1)).set_stroke(WHITE, 2, opacity=0.0))
        geq = MathTex(r"w(z)=w_0\sqrt{1+\Big(\frac{z}{z_0}\Big)^2},\qquad z_0=\frac{\pi w_0^2}{\lambda}",
                      font_size=40).to_edge(UP, buff=0.35)
        with self.say("A laser beam is not a plane wave. Its fundamental mode is the Gaussian beam: a Gaussian intensity "
                      "profile whose radius, w of z, equals w zero times the square root of one plus z over z zero, "
                      "squared. The narrowest point is the waist, w zero, and the Rayleigh length, z zero equals pi w zero "
                      "squared over lambda, is where the cross-section has doubled. The wavefronts are flat at the waist "
                      "and curved elsewhere."):
            self.play(Write(geq), run_time=2.5)
            self.play(Create(axis), FadeIn(beam), Create(up), Create(dn), run_time=2)
            self.play(GrowFromCenter(waist), FadeIn(wl), run_time=1)
            self.play(Create(zr), FadeIn(zl), run_time=1)
            self.play(Create(fronts), run_time=1.5)
        div = MathTex(r"\theta_0=\frac{\lambda}{\pi w_0},\qquad w_0\,\theta_0=\frac{\lambda}{\pi}", font_size=40, color=GREY_A)
        div.next_to(geq, DOWN, buff=0.25)
        hene = Tex(r"HeNe, $w_0=0.5$ mm: $z_0\approx1.2$ m, $\theta_0\approx0.4$ mrad", font_size=30, color=GREY_B).to_edge(DOWN, buff=0.2)
        with self.say("Far away, the beam spreads with the half-angle theta zero equals lambda over pi w zero. The product "
                      "of waist and divergence is fixed at lambda over pi: focus tighter and the beam diverges faster. "
                      "That is the diffraction limit again, in beam form. A helium-neon beam with a half-millimetre waist "
                      "has a Rayleigh length of more than a metre, and diverges by less than half a milliradian."):
            self.play(Create(asy), Write(div), run_time=2.5)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(hene))
        self.clear_all()

        h, c, kB = 6.626e-34, 2.998e8, 1.381e-23
        u = lambda lam_um, T: (1 / (lam_um ** 5)) / (np.exp(h * c / (lam_um * 1e-6 * kB * T)) - 1)
        umax = u(2898 / 6000, 6000)
        axp = Axes(x_range=[0.1, 2.5, 0.5], y_range=[0, 1.1, 0.5], x_length=6.6, y_length=3.6,
                   axis_config={"include_ticks": False}).move_to([-3.0, -0.8, 0])
        xl = MathTex(r"\lambda\ (\mu\text{m})", font_size=28).next_to(axp.x_axis, DOWN, buff=0.15).align_to(axp.x_axis, RIGHT)
        cols = {6000: BLUE_C, 5000: YELLOW, 4000: RED_C}
        planck = VGroup()
        for T, col in cols.items():
            planck.add(axp.plot(lambda l, T=T: u(l, T) / umax, x_range=[0.12, 2.5, 0.01], color=col, stroke_width=3))
            planck.add(MathTex(f"{T}\\,\\text{{K}}", font_size=26, color=col).next_to(
                axp.c2p(2898 / T, u(2898 / T, T) / umax), UR, buff=0.05))
        pe = MathTex(r"u(\nu,T)=\frac{8\pi h}{c^3}\,\frac{\nu^3}{e^{h\nu/k_BT}-1}", font_size=38).move_to([3.6, 2.4, 0])
        wien = MathTex(r"\lambda_\text{max}T=2898\ \mu\text{m\,K}", font_size=36).next_to(pe, DOWN, buff=0.4)
        ph = MathTex(r"E=h\nu=\hbar\omega,\qquad \mathbf p=\hbar\mathbf k", font_size=38, color=YELLOW).next_to(wien, DOWN, buff=0.5)
        with self.say("Where does laser light come from? Start with thermal light. Planck explained the black-body "
                      "spectrum by assuming that energy is exchanged in quanta, h nu. The spectrum peaks where lambda max "
                      "times T equals two thousand nine hundred micrometre kelvin: half a micron for the Sun, about ten "
                      "microns for you. The photoelectric effect and Compton scattering confirm the picture: light comes "
                      "in photons, with energy h bar omega and momentum h bar k."):
            self.play(Write(pe), run_time=2.5)
            self.play(Create(axp), FadeIn(xl), LaggedStart(*[FadeIn(m) for m in planck], lag_ratio=0.2), run_time=3)
            self.play(Write(wien), run_time=1.5)
            self.wait(self.t_left(0.35))
            self.play(Write(ph), run_time=1.5)
        self.clear_all()

        def levels(x, label, kind):
            g = VGroup(Line([x - 1.1, 1.2, 0], [x + 1.1, 1.2, 0]), Line([x - 1.1, -0.4, 0], [x + 1.1, -0.4, 0])).set_stroke(WHITE, 3)
            if kind == "abs":
                g.add(Arrow([x, -0.4, 0], [x, 1.2, 0], buff=0.05, color=BLUE_C))
                g.add(Tex(r"$\sim$", font_size=60, color=YELLOW).move_to([x - 1.5, 0.4, 0]))
            elif kind == "spont":
                g.add(Arrow([x, 1.2, 0], [x, -0.4, 0], buff=0.05, color=RED_C))
                g.add(Tex(r"$\sim$", font_size=60, color=YELLOW).move_to([x + 1.5, 0.4, 0]))
            else:
                g.add(Arrow([x, 1.2, 0], [x, -0.4, 0], buff=0.05, color=RED_C))
                g.add(Tex(r"$\sim$", font_size=60, color=YELLOW).move_to([x - 1.5, 0.4, 0]))
                g.add(VGroup(Tex(r"$\sim$", font_size=60, color=YELLOW), Tex(r"$\sim$", font_size=60, color=YELLOW)).arrange(DOWN, buff=0.0).move_to([x + 1.5, 0.4, 0]))
            g.add(Tex(label, font_size=30).move_to([x, -1.0, 0]))
            return g

        lv = VGroup(levels(-4.4, "absorption", "abs"), levels(0, "spontaneous", "spont"),
                    levels(4.4, "stimulated", "stim")).shift(UP * 1.6)
        thr = VGroup(MathTex(r"N_2>N_1\ \ \text{(population inversion)}", font_size=38),
                     MathTex(r"g\ \ge\ \alpha+\frac{1}{2L}\ln\frac{1}{R_1R_2}", font_size=40),
                     MathTex(r"\nu_m=m\,\frac{c}{2L}", font_size=40)).arrange(DOWN, buff=0.35).shift(DOWN * 1.9)
        with self.say("Einstein added the processes between two levels: absorption, spontaneous emission, and stimulated "
                      "emission, which produces a second photon identical to the first, same direction, same phase. "
                      "In thermal equilibrium the lower level is always more populated, so absorption wins."):
            self.play(LaggedStart(*[FadeIn(m) for m in lv], lag_ratio=0.5), run_time=self.t_left(0.8))
        with self.say("A laser therefore needs a population inversion, N two greater than N one, and enough gain per "
                      "length to beat the losses, including those through the mirrors: the threshold condition. The "
                      "resonator is a Fabry-Perot, so the laser emits at its modes, spaced by c over two L. Coherent, "
                      "directional, narrow-band: everything from the earlier chapters, in one device."):
            self.play(Write(thr[0]), run_time=1.5)
            self.wait(self.t_left(0.15))
            self.play(Write(thr[1]), run_time=2)
            self.wait(self.t_left(0.3))
            self.play(Write(thr[2]), run_time=1.5)
        self.clear_all()


# ========================================================================== 11
class C11Summary(Chapter):
    def construct(self):
        title = Tex("E3 on one screen", font_size=54).to_edge(UP, buff=0.3)
        fs = 30
        items = [
            r"v_\text{ph}=\frac{c}{n},\ \ I=\tfrac12cn\varepsilon_0|E_0|^2",
            r"\Delta t\,\Delta\nu\approx0.44,\ \ v_\text{gr}=\frac{\partial\omega}{\partial k}",
            r"L_c\approx\frac{\lambda^2}{\Delta\lambda}",
            r"\chi=\frac{\omega_p^2}{\omega_0^2-\omega^2-i\gamma\omega},\ \ n^2=1+\chi",
            r"n_1\sin\alpha=n_2\sin\beta,\ \ \tan\alpha_B=\frac{n_2}{n_1}",
            r"\frac1g+\frac1b=\frac1f",
            r"U(\theta)=\mathrm{F.T.}\{\Omega\},\ \ 1.22\,\frac{\lambda}{D}",
            r"d\sin\theta=n\lambda,\ \ \frac{\lambda}{\Delta\lambda}=nN",
            r"\frac{1}{1+F\sin^2(\delta/2)},\ \ \tilde F=\frac{\pi\sqrt R}{1-R}",
            r"I_0\cos^2\theta,\ \ \Delta\varphi=\frac{2\pi d}{\lambda}(n_e-n_o)",
            r"z_0=\frac{\pi w_0^2}{\lambda},\ \ \theta_0=\frac{\lambda}{\pi w_0}",
            r"N_2>N_1,\ \ \nu_m=m\frac{c}{2L}",
        ]
        cells = VGroup(*[MathTex(s, font_size=fs) for s in items])
        grid = VGroup(*[VGroup(*cells[i::2]).arrange(DOWN, buff=0.38, aligned_edge=LEFT) for i in (0, 1)])
        grid.arrange(RIGHT, buff=0.9, aligned_edge=UP).next_to(title, DOWN, buff=0.45)
        grid.scale_to_fit_width(12.8)
        if grid.height > 6.2:
            grid.scale_to_fit_height(6.2)
        grid.next_to(title, DOWN, buff=0.45)
        with self.say("Here is the course on one screen. Waves, with v equals c over n, and intensity going with the field "
                      "squared. Fourier pairs everywhere: pulse and spectrum, linewidth and coherence, aperture and far "
                      "field. The Lorentz oscillator behind n of omega. Snell, Fresnel and Brewster at interfaces. "
                      "The thin-lens equation. The Airy disk and the grating. Thin films and the Fabry-Perot. "
                      "Malus and wave plates. The Gaussian beam and the laser."):
            self.play(Write(title), run_time=1)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cells], lag_ratio=0.35), run_time=self.t_left())
        with self.say("If you can derive each of these, and say when it stops being valid, you know E3. Pause here and "
                      "check which ones you can't write down yet. Those are your next lessons."):
            self.play(Circumscribe(grid, color=YELLOW, buff=0.2), run_time=2)
        self.wait(1.5)
        self.play(FadeOut(Group(*self.mobjects)))
