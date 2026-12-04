"""E3 Optik, 3-minute chapter videos for chapters 11-15:
instruments, diffraction, apertures and gratings, layer systems, holography.

Numbers follow the lessons in Physik_Semester2627/content/e3/lessons (checked with numpy/scipy);
the errata of content/e3/ERRATA.md are corrected, never reproduced."""
from scipy.special import j1

from chapter_common import *


# ---------------------------------------------------------------- shared helpers
def lens_sym(x, y0, h, conv=True, color=BLUE_C):
    """Thin-lens symbol: converging = outward tips, diverging = inward V's."""
    if conv:
        return DoubleArrow([x, y0 - h, 0], [x, y0 + h, 0], buff=0, color=color, stroke_width=4,
                           tip_length=0.18)
    g = VGroup(Line([x, y0 - h, 0], [x, y0 + h, 0]))
    for s in (1, -1):
        e = np.array([x, y0 + s * h, 0])
        g.add(Line(e + np.array([-0.16, s * 0.16, 0]), e), Line(e + np.array([0.16, s * 0.16, 0]), e))
    return g.set_stroke(color, 4)


def poly(*pts, color=RAY, width=3, opacity=1.0):
    return VMobject().set_points_as_corners([np.array([p[0], p[1], 0]) for p in pts]).set_stroke(
        color, width, opacity=opacity)


def angle_arc(vertex, a0, a1, r=0.8, color=YELLOW):
    return Arc(radius=r, start_angle=a0, angle=a1 - a0, arc_center=vertex, color=color, stroke_width=3)


def sinc2(x):
    return np.sinc(x / PI) ** 2


def airy(x):
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    m = np.abs(x) > 1e-6
    out[m] = (2 * j1(x[m]) / x[m]) ** 2
    return out


def gray_image(arr, height):
    """numpy array in [0,1] -> ImageMobject of the given height."""
    a = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    img = ImageMobject(np.dstack([a, a, a, np.full_like(a, 255)]))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["linear"])
    img.height = height
    return img


# ========================================================================== c11
class E3Ch11Instruments(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c11"
    TITLE = "Optical instruments"

    def construct(self):
        self.intro("Optische Instrumente",
                   "Eye, glasses, magnifier, microscope and telescope are the lens equation put to work. "
                   "The one new idea: what counts is the angle under which your eye sees the image.")
        self.eye()
        self.magnifier()
        self.microscope()
        self.telescope()
        self.outro([
            (r"angular magnification $V=\epsilon_I/\epsilon_0$, not $V_T$",
             "Angular magnification is a ratio of visual angles, not of image sizes."),
            (r"magnifier $\frac{s_0}{f}$, \ microscope $\frac{t\,s_0}{f_\mathrm{ob}f_\mathrm{ok}}$, "
             r"\ telescope $\frac{f_\mathrm{ob}}{f_\mathrm{ok}}$, \ $s_0=25$ cm",
             "Magnifier s zero over f, microscope t s zero over f objective f eyepiece, telescope f objective "
             "over f eyepiece."),
            (r"glasses: virtual image at the far point or near point, $\frac1f=\frac1g+\frac1{b'}$, $b'<0$",
             "Glasses put a virtual image where the eye sees sharply."),
        ])

    # -------------------------------------------------------------- eye + glasses
    def eye(self):
        E = np.array([3.6, -0.7, 0])
        r = 1.5
        ball = Circle(radius=r, color=GREY_B, stroke_width=3).move_to(E)
        top = E + r * np.array([np.cos(2.5), np.sin(2.5), 0])
        bot = E + r * np.array([np.cos(-2.5), np.sin(-2.5), 0])
        cornea = VMobject().set_points_smoothly([top, E + LEFT * 1.78, bot]).set_stroke(TEAL_C, 4)
        lensE = Ellipse(width=0.32, height=1.05, color=BLUE_C, fill_opacity=0.3).move_to(E + LEFT * 0.85)
        retina = Arc(radius=r, start_angle=-PI / 3, angle=2 * PI / 3, arc_center=E, color=RED_C, stroke_width=7)
        labs = VGroup(Tex(r"cornea $\approx+43$ dpt", font_size=30, color=TEAL_C),
                      Tex(r"lens $\approx+19$ dpt, adjustable", font_size=30, color=BLUE_C)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([3.3, 1.75, 0])
        rl = Tex("retina", font_size=28, color=RED_C).move_to(E + RIGHT * 2.15 + UP * 0.9)
        xc = E[0] - 1.3

        def hit_circle(P, Q):
            d = Q - P
            d = d / np.linalg.norm(d)
            b = np.dot(P - E, d)
            c = np.dot(P - E, P - E) - r ** 2
            t = -b + np.sqrt(max(b * b - c, 0))
            return P + t * d

        def bundle(focus, start_x=-6.6, h=0.55):
            g = VGroup()
            for s in (1, -1):
                A = np.array([start_x, E[1] + s * h, 0])
                B = np.array([xc, E[1] + s * h, 0])
                g.add(poly(A, B, hit_circle(B, focus)))
            return g

        normal = bundle(E + RIGHT * r)
        myop = bundle(E + RIGHT * 0.65)
        myl = Tex("short-sighted: focus in front of the retina", font_size=30, color=ORANGE).move_to([-1.6, -2.9, 0])
        with self.say("Start with the eye, a camera with the retina as its sensor. The cornea, Hornhaut, does most "
                      "of the refracting, about forty-three dioptres, because air to cornea is the biggest index "
                      "step. The lens adds about nineteen and adjusts: accommodation. In a short-sighted eye the "
                      "eyeball is too long, and parallel light focuses in front of the retina."):
            self.play(Create(ball), Create(cornea), FadeIn(lensE), Create(retina), FadeIn(rl), run_time=1.5)
            self.play(FadeIn(labs[0]), run_time=0.8)
            self.play(Create(normal), run_time=1.5)
            self.play(FadeIn(labs[1]), run_time=0.8)
            self.wait(self.t_left(0.45))
            self.play(Transform(normal, myop), FadeIn(myl), run_time=1.5)

        # diverging lens: the far point S_F is imaged to infinity
        xl, xF = -0.6, -4.8
        SF = np.array([xF, E[1], 0])
        dl = lens_sym(xl, E[1], 1.2, conv=False)
        rays, back = VGroup(), VGroup()
        for s in (1, -1):
            A = np.array([-6.6, E[1] + s * 0.5, 0])
            L = np.array([xl, E[1] + s * 0.5, 0])
            d = (L - SF) / np.linalg.norm(L - SF)
            C = L + d * (xc - xl) / d[0]
            rays.add(poly(A, L, C, hit_circle(C, E + RIGHT * r)))
            back.add(DashedLine(SF, L, color=RAY, stroke_width=2, stroke_opacity=0.7))
        sfd = Dot(SF, color=ORANGE)
        sfl = Tex("far point", font_size=28, color=ORANGE).next_to(sfd, DOWN, buff=0.15)
        eqs = VGroup(MathTex(r"\frac1f=\frac1g+\frac1{b'}", font_size=42),
                     Tex(r"far point $2$ m: \ $g=\infty,\ b'=-2$ m $\Rightarrow -0.5$ dpt", font_size=30),
                     Tex(r"near point $1.25$ m: \ $\frac{1}{0.25\,\mathrm m}-\frac{1}{1.25\,\mathrm m}=+3.2$ dpt",
                         font_size=30)).arrange(DOWN, aligned_edge=LEFT, buff=0.25).to_corner(UL, buff=0.45)
        with self.say("The fix is always the same: the glasses form a virtual intermediate image where the eye sees "
                      "sharply. Far point at two metres: g is infinity, b is minus two metres, so minus zero point five "
                      "dioptres, diverging. A near point at one hundred twenty-five centimetres needs plus three point "
                      "two dioptres to read at twenty-five."):
            self.play(FadeOut(normal), FadeOut(myl), Create(dl), run_time=1)
            self.play(Create(rays), run_time=1.5)
            self.play(Create(back), FadeIn(sfd), FadeIn(sfl), run_time=1)
            self.play(Write(eqs[0]), run_time=1)
            self.play(FadeIn(eqs[1]), run_time=1)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(eqs[2]), run_time=1)
        self.clear_all()

    # -------------------------------------------------------------- magnifier
    def magnifier(self):
        y0 = -1.3
        Ep = np.array([5.0, y0, 0])
        G = 1.0
        axis = Line([-6.8, y0, 0], [6.6, y0, 0], color=GREY_C, stroke_width=2)
        eye = VGroup(Ellipse(width=0.55, height=0.36, color=WHITE, stroke_width=2),
                     Dot(radius=0.07, color=WHITE)).move_to(Ep + RIGHT * 0.3)
        xo = ValueTracker(-2.5)
        obj = always_redraw(lambda: Arrow([xo.get_value(), y0, 0], [xo.get_value(), y0 + G, 0], buff=0,
                                          color=GREEN, stroke_width=6, max_tip_length_to_length_ratio=0.25))
        ray0 = always_redraw(lambda: Line([xo.get_value(), y0 + G, 0], Ep, color=RAY, stroke_width=3))

        def arc0():
            a = np.arctan2(G, Ep[0] - xo.get_value())
            return angle_arc(Ep, PI - a, PI, r=1.4, color=YELLOW)
        a0 = always_redraw(arc0)
        e0l = MathTex(r"\epsilon_0", font_size=34, color=YELLOW).move_to(Ep + LEFT * 1.75 + UP * 0.12)
        s0b = BraceBetweenPoints([-2.5, y0 - 0.15, 0], [5.0, y0 - 0.15, 0], DOWN)
        s0l = MathTex(r"s_0=25\ \text{cm}", font_size=32).next_to(s0b, DOWN, buff=0.1)
        eq0 = MathTex(r"V=\frac{\epsilon_I}{\epsilon_0},\qquad \epsilon_0=\frac{G}{s_0}", font_size=42).to_corner(UL, buff=0.5)
        with self.say("Instruments you look through are judged by angle. How big something looks is set by the "
                      "visual angle, Sehwinkel. The angular magnification is the angle with the instrument divided "
                      "by the angle without, with the object at the reference distance s zero, twenty-five "
                      "centimetres."):
            self.play(Create(axis), FadeIn(eye), GrowArrow(obj), run_time=1)
            self.add(obj)
            self.play(Create(ray0), Create(a0), FadeIn(e0l), FadeIn(s0b), FadeIn(s0l), run_time=1.5)
            self.play(Write(eq0), run_time=1.5)

        f = 2.5
        xl = Ep[0] - f
        lens = lens_sym(xl, y0, 1.9)
        ghost = DashedLine([-2.5, y0 + G, 0], Ep, color=GREY_B, stroke_width=2)
        tip = np.array([0.0, y0 + G, 0])
        slope = -G / f
        end = lambda P: np.array([6.4, P[1] + slope * (6.4 - P[0]), 0])
        rays = VGroup(poly(tip, [xl, y0 + G], end(np.array([xl, y0 + G, 0]))),
                      poly(tip, [xl, y0 + G / 2], end(np.array([xl, y0 + G / 2, 0]))),
                      poly(tip, [xl, y0], end(np.array([xl, y0, 0]))))
        aI = angle_arc(Ep, PI - np.arctan(G / f), PI, r=1.0, color=ORANGE)
        eIl = MathTex(r"\epsilon_I", font_size=34, color=ORANGE).move_to(Ep + LEFT * 1.3 + UP * 0.42)
        fb = BraceBetweenPoints([0.0, y0 - 0.15, 0], [xl, y0 - 0.15, 0], DOWN)
        fl = MathTex("f", font_size=34).next_to(fb, DOWN, buff=0.1)
        eq1 = MathTex(r"\epsilon_I=\frac{G}{f}\quad\Rightarrow\quad V=\frac{s_0}{f}", font_size=42).next_to(eq0, DOWN, buff=0.35, aligned_edge=LEFT)
        note = Tex(r"image at $\infty$: $|V_T|\to\infty$, but $V$ is finite", font_size=30, color=GREY_B).to_corner(UR, buff=0.5)
        with self.say("A magnifier lets the relaxed eye view the object from its focal length. With the object in the "
                      "focal plane the rays leave parallel, at the angle G over f, so V equals s zero over f: five "
                      "centimetres magnify five times. The transverse magnification is infinite here. V is not V T."):
            self.play(FadeOut(s0b), FadeOut(s0l), FadeIn(ghost), Create(lens), run_time=1)
            self.play(xo.animate.set_value(0.0), run_time=1.5)
            for m in (ray0, a0):
                m.clear_updaters()
            self.play(FadeOut(ray0), FadeOut(a0), FadeOut(e0l), run_time=0.4)
            self.play(Create(rays), FadeIn(fb), FadeIn(fl), run_time=1.5)
            self.play(Create(aI), FadeIn(eIl), Write(eq1), run_time=1.5)
            self.wait(self.t_left(0.5))
            self.play(FadeIn(note))
        self.clear_all()

    # -------------------------------------------------------------- microscope
    def microscope(self):
        y0 = -0.4
        xo_, f1 = -4.6, 0.8
        g = 0.95
        b = 1 / (1 / f1 - 1 / g)
        G = 0.25
        B = -G * b / g
        xi = xo_ + b
        f2 = 1.5
        xe = xi + f2
        axis = Line([-6.8, y0, 0], [6.0, y0, 0], color=GREY_C, stroke_width=2)
        L1 = lens_sym(xo_, y0, 1.5)
        L2 = lens_sym(xe, y0, 2.15)
        obj = Arrow([xo_ - g, y0, 0], [xo_ - g, y0 + G, 0], buff=0, color=GREEN, stroke_width=5,
                    max_tip_length_to_length_ratio=0.4)
        img = Arrow([xi, y0, 0], [xi, y0 + B, 0], buff=0, color=GREEN_E, stroke_width=6)
        T = np.array([xo_ - g, y0 + G, 0])
        It = np.array([xi, y0 + B, 0])
        so = -B / f2  # exit slope of all rays (parallel bundle)

        def through(P, Q, x):
            return P + (Q - P) * (x - P[0]) / (Q[0] - P[0])
        xend = 4.7
        r_a = [T, [xo_, y0 + G], It]
        r_b = [T, [xo_, y0], It]
        r_c = [T, [xo_, y0 + B], It]
        rays = VGroup()
        for pts in (r_a, r_b, r_c):
            P = np.array([pts[1][0], pts[1][1], 0.0])
            He = through(P, It, xe)
            rays.add(poly(*pts, He, [xend, He[1] + so * (xend - xe)]))
        F1 = Dot([xo_ + f1, y0, 0], color=BLUE_C, radius=0.06)
        F1f = Dot([xo_ - f1, y0, 0], color=BLUE_C, radius=0.06)
        yb = y0 - 2.55
        br = VGroup()
        for a_, b_, lab in [(xo_, xo_ + f1, r"f_\text{ob}"), (xo_ + f1, xi, "t"), (xi, xe, r"f_\text{ok}")]:
            bb = BraceBetweenPoints([a_, yb, 0], [b_, yb, 0], DOWN, buff=0.02)
            br.add(bb, MathTex(lab, font_size=30).next_to(bb, DOWN, buff=0.08))
        names = VGroup(Tex("objective", font_size=28).next_to(L1, UP, buff=0.1),
                       Tex("eyepiece", font_size=28).next_to(L2, UP, buff=0.1),
                       Tex("intermediate image", font_size=26, color=GREEN_E).next_to(img, LEFT, buff=0.1).shift(DOWN * 0.35))
        eq = MathTex(r"V_T^{(\text{ob})}=-\frac{t}{f_\text{ob}}", r"\qquad V=|V_T|\cdot\frac{s_0}{f_\text{ok}}"
                     r"=\frac{t\,s_0}{f_\text{ob}\,f_\text{ok}}", font_size=40).to_edge(UP, buff=0.35)
        ex = Tex(r"$f_\text{ob}=4$ mm, $f_\text{ok}=25$ mm, $t=160$ mm: \ $V=40\cdot10=400$", font_size=30,
                 color=GREY_A).next_to(eq, DOWN, buff=0.3)
        with self.say("The microscope magnifies in two stages. The objective, with a short focal length, has the "
                      "object just outside its focal point and throws a real, inverted, enlarged intermediate "
                      "image, Zwischenbild, a tube length t beyond its focal point: transverse magnification minus "
                      "t over f objective."):
            self.play(Create(axis), Create(L1), Create(L2), FadeIn(F1), FadeIn(F1f), GrowArrow(obj),
                      FadeIn(names[0]), FadeIn(names[1]), run_time=1.5)
            self.play(LaggedStart(*[Create(m) for m in rays], lag_ratio=0.25), run_time=3)
            self.play(GrowArrow(img), FadeIn(names[2]), FadeIn(br), run_time=1.2)
            self.play(Write(eq[0]), run_time=1.2)
        with self.say("The eyepiece is a magnifier for that image, s zero over f eyepiece. Multiply: V equals t s zero "
                      "over f objective times f eyepiece. Four millimetres, twenty-five millimetres and a one "
                      "hundred sixty millimetre tube give forty times ten: four hundred."):
            self.play(Write(eq[1]), run_time=2)
            self.play(Indicate(L2, color=YELLOW), run_time=1)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(ex), run_time=1)
        self.clear_all()

    # -------------------------------------------------------------- telescope
    def telescope(self):
        y0 = -0.5
        fo, fk = 5.0, 1.25
        xo_ = -4.6
        xf = xo_ + fo
        xk = xf + fk
        eps = ValueTracker(0.06)
        axis = Line([-6.9, y0, 0], [6.4, y0, 0], color=GREY_C, stroke_width=2)
        L1 = lens_sym(xo_, y0, 1.3)
        L2 = lens_sym(xk, y0, 1.6)
        plane = DashedLine([xf, y0 - 1.7, 0], [xf, y0 + 1.0, 0], color=GREY_B, stroke_width=2)

        def rays():
            e = eps.get_value()
            Bp = -e * fo
            so = -Bp / fk
            g = VGroup()
            for h in (-0.9, 0.0, 0.9):
                A = [-6.9, y0 + h + e * (xo_ + 6.9)]
                P = [xo_, y0 + h]
                Q = [xf, y0 + Bp]
                yk = y0 + h + (Bp - h) * (xk - xo_) / fo
                g.add(poly(A, P, Q, [xk, yk], [6.3, yk + so * (6.3 - xk)], width=2.5))
            return g
        R = always_redraw(rays)
        img = always_redraw(lambda: Arrow([xf, y0, 0], [xf, y0 - eps.get_value() * fo, 0], buff=0, color=GREEN_E,
                                          stroke_width=5, max_tip_length_to_length_ratio=0.3))
        a0 = always_redraw(lambda: angle_arc(np.array([xo_, y0, 0]), PI - np.arctan(eps.get_value()), PI,
                                             r=1.4, color=YELLOW))
        aI = always_redraw(lambda: angle_arc(np.array([xk, y0, 0]), 0, np.arctan(eps.get_value() * fo / fk), r=1.4,
                                             color=ORANGE))
        e0l = MathTex(r"\epsilon_0", font_size=32, color=YELLOW).move_to([xo_ - 1.8, y0 + 0.28, 0])
        eIl = MathTex(r"\epsilon_I", font_size=32, color=ORANGE).move_to([xk + 1.75, y0 + 0.5, 0])
        br = VGroup()
        for a_, b_, lab in [(xo_, xf, r"f_\text{ob}"), (xf, xk, r"f_\text{ok}")]:
            bb = BraceBetweenPoints([a_, y0 - 1.9, 0], [b_, y0 - 1.9, 0], DOWN, buff=0.02)
            br.add(bb, MathTex(lab, font_size=30).next_to(bb, DOWN, buff=0.08))
        eq = MathTex(r"\epsilon_0=\frac{B'}{f_\text{ob}},\quad \epsilon_I=\frac{B'}{f_\text{ok}}\quad\Rightarrow\quad"
                     r"V=\frac{f_\text{ob}}{f_\text{ok}}", font_size=40).to_edge(UP, buff=0.35)
        with self.say("A Kepler telescope looks at objects at infinity. A long-focus objective and a short-focus "
                      "eyepiece share a focal point. A parallel bundle entering at the angle epsilon zero is focused "
                      "to the height epsilon zero f objective, and the eyepiece sends it out parallel again, much "
                      "steeper. So V equals f objective over f eyepiece, and the image is upside down."):
            self.play(Create(axis), Create(L1), Create(L2), Create(plane), FadeIn(br), run_time=1.2)
            self.add(R)
            self.play(Create(R), run_time=1.5)
            self.add(img, a0, aI)
            self.play(FadeIn(e0l), FadeIn(eIl), run_time=0.6)
            self.play(Write(eq), run_time=2)
            self.play(eps.animate.set_value(0.13), run_time=self.t_left(0.6))
            self.play(eps.animate.set_value(0.09), run_time=self.t_left())
        more = VGroup(Tex(r"Galilei: diverging eyepiece, image upright, tube $f_\text{ob}-|f_\text{ok}|$", font_size=30),
                      Tex(r"light $\propto D_\text{ob}^2$, \ smallest angle $1.22\,\lambda/D_\text{ob}$", font_size=30),
                      Tex(r"$900/20=45$; \ $D=10$ cm: $1.22\cdot550$ nm$/0.1$ m $=6.7\ \mu$rad $\approx1.4''$",
                          font_size=30, color=GREY_A)
                      ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).to_corner(DL, buff=0.3)
        with self.say("A Galilean telescope uses a diverging eyepiece: upright image, shorter tube. Big objectives "
                      "collect light as D squared and resolve angles down to one point two two lambda over D. Nine "
                      "hundred over twenty millimetres magnifies forty-five times."):
            self.play(FadeOut(br), run_time=0.5)
            for m in more:
                self.play(FadeIn(m, shift=UP * 0.2), run_time=1)
                self.wait(self.t_left(0.3))
        self.clear_all()


# ========================================================================== c12
class E3Ch12Diffraction(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c12"
    TITLE = "Diffraction"

    def construct(self):
        self.intro("Beugung",
                   "Light spreads behind small openings and into shadows. This chapter builds the tool for it, "
                   "and its far-field limit, where the pattern is the Fourier transform of the aperture.")
        self.huygens()
        self.zones()
        self.fraunhofer()
        self.lens_babinet()
        self.outro([
            (r"Huygens: every point of the opening radiates, the secondary waves interfere",
             "Every point of the opening radiates, and the secondary waves interfere."),
            (r"Fresnel zones $x_m\approx\sqrt{mR\lambda}$: odd number bright, even number dark",
             "Fresnel zones: an odd number gives a bright centre, an even number a dark one."),
            (r"far field $R\gg D^2/\lambda$: \ $U_P(\alpha,\beta)\sim\mathrm{F.T.}\{\Omega\}$ at $k\alpha,\,k\beta$",
             "In the far field, the amplitude is the Fourier transform of the aperture."),
            (r"Babinet: complementary apertures, same pattern off the axis",
             "Complementary apertures give the same pattern off the axis."),
        ])

    # -------------------------------------------------------------- Huygens
    def huygens(self):
        wx = -1.0
        hw = ValueTracker(1.3)
        r = ValueTracker(0.05)

        def walls():
            h = hw.get_value()
            return VGroup(*[Rectangle(width=0.25, height=3.7 - h, fill_color=GREY_D, fill_opacity=1, stroke_width=0)
                            .move_to([wx, s * (3.7 + h) / 2, 0]) for s in (1, -1)])

        def srcs():
            h = hw.get_value()
            n = max(1, int(round(h / 0.18)) * 2 + 1) if h > 0.25 else 1
            return [np.array([wx + 0.15, y, 0]) for y in (np.linspace(-h + 0.08, h - 0.08, n) if n > 1 else [0.0])]

        def wavelets():
            g = VGroup()
            ss = srcs()
            op = 0.55 if len(ss) == 1 else 0.3
            for c in ss:
                for j in range(5):
                    rr = (r.get_value() + 0.75 * j) % 3.75
                    g.add(Arc(radius=rr + 0.02, start_angle=-PI / 2, angle=PI, arc_center=c, color=BLUE_C,
                              stroke_width=1.6, stroke_opacity=op * (1 - rr / 3.75)))
            return g
        W = always_redraw(walls)
        WL = always_redraw(wavelets)
        D = always_redraw(lambda: VGroup(*[Dot(c, radius=0.045, color=YELLOW) for c in srcs()]))
        fronts = VGroup(*[Line([x, -3.3, 0], [x, 3.3, 0], color=BLUE_C, stroke_width=2) for x in np.arange(-6.6, -1.3, 0.75)])
        eq = Tex("every point of the wavefront: a spherical wave", font_size=34).to_edge(DOWN, buff=0.35)
        with self.say("Huygens' principle: every point of a wavefront is the source of a spherical wave, and, as "
                      "Fresnel added, these secondary waves interfere. Unobstructed, they rebuild the plane wave. An "
                      "aperture removes some of them, the cancellation is incomplete, and light spreads into the "
                      "shadow. The narrower the opening, the stronger the spreading."):
            self.play(FadeIn(W), Create(fronts), run_time=1.2)
            self.add(WL, D)
            self.play(FadeIn(eq), r.animate.set_value(1.5), run_time=2.5, rate_func=linear)
            t = self.t_left()
            self.play(r.animate.set_value(1.5 + 0.75 * t / 1.1), hw.animate.set_value(0.12), run_time=t,
                      rate_func=linear)
        self.clear_all()

    # -------------------------------------------------------------- Fresnel zones + vibration spiral
    def zones(self):
        Z = np.array([-4.7, -0.5, 0])
        rz = lambda m: 0.6 * np.sqrt(max(m, 0))
        N = ValueTracker(0.0)
        gam = 0.025
        O = np.array([0.1, -2.7, 0])
        s = 1.45

        def U(n):
            z = complex(-gam, 1.0)
            return (np.exp(z * PI * n) - 1) / z

        def P(n):
            u = U(n)
            return O + s * np.array([u.real, u.imag, 0])
        Uinf2 = 1 / (1 + gam ** 2)
        outl = VGroup(*[Circle(radius=rz(m), color=GREY_B, stroke_width=1.5) for m in range(1, 9)]).move_to(Z)
        pdot = Dot(Z, radius=0.06, color=WHITE)

        def zone_fill():
            n = N.get_value()
            g = VGroup()
            m = 1
            while m - 1 < n and m <= 8:
                ri, ro = rz(m - 1), rz(min(m, n))
                col = YELLOW if m % 2 else BLUE_D
                if ro - ri > 0.005:
                    if ri < 1e-6:
                        g.add(Circle(radius=ro, fill_color=col, fill_opacity=0.65, stroke_width=0).move_to(Z))
                    else:
                        g.add(Annulus(inner_radius=ri, outer_radius=ro, fill_color=col, fill_opacity=0.65,
                                      stroke_width=0).move_to(Z))
                m += 1
            return g
        ZF = always_redraw(zone_fill)
        edge = always_redraw(lambda: Circle(radius=max(rz(N.get_value()), 0.01), color=WHITE, stroke_width=2.5).move_to(Z))
        spiral = always_redraw(lambda: ParametricFunction(P, t_range=[0, max(N.get_value(), 0.01), 0.01],
                                                          color=YELLOW, stroke_width=3))

        def resultant():
            A, B = O, P(N.get_value())
            if np.linalg.norm(B - A) < 0.15:
                return VMobject()
            return Arrow(A, B, buff=0, color=RED_C, stroke_width=6, max_tip_length_to_length_ratio=0.12)
        RES = always_redraw(resultant)
        ax = Axes(x_range=[0, 6.2, 1], y_range=[0, 4.4, 1], x_length=3.6, y_length=2.6,
                  axis_config={"include_ticks": True, "tick_size": 0.05, "font_size": 20}).move_to([4.75, -1.2, 0])
        ax.add_coordinates(x_values=[1, 2, 3, 4, 5, 6], y_values=[4])
        axl = VGroup(MathTex("N", font_size=28).next_to(ax.x_axis, DOWN, buff=0.35).align_to(ax.x_axis, RIGHT),
                     MathTex(r"I_P/I_0", font_size=28).next_to(ax.y_axis, UP, buff=0.1))
        Icurve = always_redraw(lambda: ax.plot(lambda n: abs(U(n)) ** 2 / Uinf2, x_range=[0, max(N.get_value(), 0.02), 0.01],
                                               color=RED_C, stroke_width=3))
        Idot = always_redraw(lambda: Dot(ax.c2p(N.get_value(), abs(U(N.get_value())) ** 2 / Uinf2), color=RED_C, radius=0.06))
        zl = MathTex(r"x_m=\sqrt{Rm\lambda+\tfrac{m^2\lambda^2}{4}}\approx\sqrt{mR\lambda}", font_size=36).to_corner(UL, buff=0.4)
        zsub = Tex(r"path to $P$ grows by $\lambda/2$ per zone", font_size=28, color=GREY_B).next_to(zl, DOWN, buff=0.15, aligned_edge=LEFT)
        ztop = Tex("aperture seen from $P$", font_size=28, color=GREY_B).next_to(outl, DOWN, buff=0.25)
        with self.say("How do the secondary waves add up on the axis, a distance R behind the wavefront? Draw circles "
                      "where the path to P grows by half a wavelength each time: the Fresnel zones, with radii x m "
                      "approximately the square root of m R lambda. All zones have the same area, and neighbouring "
                      "zones arrive with opposite sign."):
            self.play(Write(zl), FadeIn(zsub), run_time=2)
            self.play(LaggedStart(*[Create(c) for c in outl], lag_ratio=0.2), FadeIn(pdot), FadeIn(ztop), run_time=2.5)
            self.add(ZF, edge)
            self.play(N.animate.set_value(8), run_time=self.t_left(0.6), rate_func=linear)
            self.play(N.animate.set_value(0), run_time=self.t_left(), rate_func=linear)
        lab1 = Tex(r"1 zone: $U=2U_\text{free}$, $I=4I_0$", font_size=30, color=YELLOW).move_to([4.7, 1.1, 0])
        lab2 = Tex(r"2 zones: $U\approx0$", font_size=30, color=BLUE_C).next_to(lab1, DOWN, buff=0.15, aligned_edge=LEFT)
        free = DashedLine(O, O + s * np.array([gam, 1, 0]) * Uinf2, color=GREY_A, stroke_width=3)
        freel = Tex("free wave", font_size=26, color=GREY_A).next_to(free.get_end(), LEFT, buff=0.15)
        with self.say("Now add the contributions as arrows while the hole opens. They curl around a slowly shrinking "
                      "circle. Exactly one zone: twice the free field, four times the intensity. Two zones: almost "
                      "dark. The free wave is only half of the first zone."):
            self.play(Create(ax), FadeIn(axl), run_time=1)
            self.add(spiral, RES, Icurve, Idot)
            self.play(N.animate.set_value(1), run_time=2.5, rate_func=linear)
            self.play(FadeIn(lab1), run_time=0.6)
            self.play(N.animate.set_value(2), run_time=2, rate_func=linear)
            self.play(FadeIn(lab2), run_time=0.6)
            self.play(N.animate.set_value(6), run_time=max(1.0, self.t_left(0.6)), rate_func=linear)
            self.play(Create(free), FadeIn(freel), run_time=1)
        ex = Tex(r"$a=1$ mm, $\lambda=633$ nm: \ $N=\frac{a^2}{R\lambda}=1$ at $1.58$ m, \ $N=2$ at $0.79$ m",
                 font_size=30).to_edge(DOWN, buff=0.25)
        plate = VGroup(*[Annulus(inner_radius=rz(m - 1), outer_radius=rz(m), fill_color=BLACK, fill_opacity=1,
                                 stroke_width=0).move_to(Z) for m in (2, 4, 6, 8)])
        zp = MathTex(r"\text{zone plate: } f=\frac{x_1^2}{\lambda}", font_size=36, color=YELLOW).move_to([4.7, 2.5, 0])
        with self.say("With a one millimetre hole and a red helium-neon laser, one zone is exposed at one point five "
                      "eight metres, two at seventy-nine centimetres: the centre blinks as the screen moves. Block every "
                      "second zone and the rest add in phase: a zone plate, a lens for X-rays, with focal length x one "
                      "squared over lambda."):
            self.play(FadeIn(ex), run_time=1)
            self.play(N.animate.set_value(1), run_time=self.t_left(0.25))
            self.play(N.animate.set_value(2), run_time=self.t_left(0.3))
            self.play(N.animate.set_value(8), run_time=1.2)
            self.play(FadeIn(plate), Write(zp), run_time=1.5)
        self.clear_all()

    # -------------------------------------------------------------- Fraunhofer = Fourier
    def fraunhofer(self):
        e1 = MathTex(r"r\approx R-\alpha\rho-\beta\eta", r"+\frac{\rho^2+\eta^2}{2R}", font_size=44).to_edge(UP, buff=0.35).shift(LEFT * 2.6)
        cross = Cross(e1[1], stroke_color=RED_C, stroke_width=5)
        cond = MathTex(r"R,\,R_0\gg\frac{D^2}{\lambda}", font_size=44, color=YELLOW).next_to(e1, RIGHT, buff=0.8)
        ft = MathTex(r"U_P(\alpha,\beta)\sim\iint\Omega(\rho,\eta)\,e^{-ik(\alpha\rho+\beta\eta)}\,\mathrm d\rho\,\mathrm d\eta",
                     r"=\mathrm{F.T.}\{\Omega\}", font_size=40).next_to(VGroup(e1, cond), DOWN, buff=0.4)
        ft[1].set_color(YELLOW)
        exn = Tex(r"$D=1$ mm, $\lambda=633$ nm: far field for $R\gg1.6$ m", font_size=30, color=GREY_A).next_to(ft, DOWN, buff=0.25)
        with self.say("Far from the aperture, the path from the aperture point rho to P is R minus alpha rho, plus a "
                      "term rho squared over two R. Drop that term, allowed when R is much larger than D squared over "
                      "lambda, and the diffraction integral becomes a Fourier transform: the far-field amplitude in the "
                      "direction alpha is the Fourier transform of the aperture function, at k alpha. A one millimetre "
                      "hole in red light reaches the far field beyond about one point six metres."):
            self.play(Write(e1), run_time=2)
            self.play(Create(cross), Write(cond), run_time=1.5)
            self.wait(self.t_left(0.25))
            self.play(Write(ft), run_time=2.5)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(exn))
        bw = ValueTracker(2.0)
        axa = Axes(x_range=[-3, 3, 1], y_range=[0, 1.3, 1], x_length=3.6, y_length=1.6,
                   axis_config={"include_ticks": False}).move_to([-4.6, -2.2, 0])
        axp = Axes(x_range=[-12, 12, 4], y_range=[0, 1.1, 1], x_length=7.0, y_length=2.3,
                   axis_config={"include_ticks": False}).move_to([2.6, -2.2, 0])
        apl = MathTex(r"\Omega(\rho)", font_size=30).next_to(axa, UP, buff=0.05)
        ppl = MathTex(r"I(\alpha)", font_size=30).next_to(axp, UP, buff=0.05)
        rho = MathTex(r"\rho", font_size=28).next_to(axa.x_axis, RIGHT, buff=0.1)
        th = MathTex(r"k\alpha", font_size=28).next_to(axp.x_axis, RIGHT, buff=0.1)
        ap = always_redraw(lambda: VMobject().set_points_as_corners([
            axa.c2p(-3, 0), axa.c2p(-bw.get_value() / 2, 0), axa.c2p(-bw.get_value() / 2, 1),
            axa.c2p(bw.get_value() / 2, 1), axa.c2p(bw.get_value() / 2, 0), axa.c2p(3, 0)]).set_stroke(YELLOW, 3))
        pat = always_redraw(lambda: axp.plot(lambda q: sinc2(q * bw.get_value() / 2), x_range=[-12, 12, 0.03],
                                             color=BLUE_C, stroke_width=3))
        wl = MathTex(r"\Delta\alpha\sim\frac{\lambda}{D}", font_size=36).move_to([-4.6, -0.75, 0])
        with self.say("So every Fourier theorem applies. A slit is a rectangle, and its far field is a sinc. Halve the "
                      "width, and the pattern doubles in angle: its width is lambda over D."):
            self.play(Create(axa), Create(axp), FadeIn(apl), FadeIn(ppl), FadeIn(rho), FadeIn(th), Create(ap),
                      Create(pat), run_time=1.5)
            self.play(bw.animate.set_value(1.0), FadeIn(wl), run_time=self.t_left(0.5))
            self.play(bw.animate.set_value(2.4), run_time=self.t_left())
        self.clear_all()

    # -------------------------------------------------------------- lens = Fourier plane, Babinet
    def lens_babinet(self):
        y0 = 0.0
        xl, f = -5.0, 3.2
        xf = xl + f
        al = ValueTracker(0.0)
        L = lens_sym(xl, y0, 1.6)
        axis = Line([-6.9, y0, 0], [xf + 0.6, y0, 0], color=GREY_C, stroke_width=2)
        fp = Line([xf, -2.0, 0], [xf, 2.0, 0], color=GREY_B, stroke_width=3)
        fpl = Tex("Fourier plane", font_size=28, color=GREY_B).next_to(fp, DOWN, buff=0.15)

        def bundle():
            a = al.get_value()
            g = VGroup()
            F = np.array([xf, y0 + f * np.tan(a), 0])
            for h in np.linspace(-1.2, 1.2, 5):
                A = np.array([-6.9, y0 + h - np.tan(a) * (xl + 6.9), 0])
                g.add(poly(A, [xl, y0 + h], F, width=2.5))
            g.add(Dot(F, color=RED_C, radius=0.08))
            return g
        Bn = always_redraw(bundle)
        xeq = MathTex(r"x_f=f\,\alpha", font_size=40).move_to([-3.4, 2.7, 0])
        # Babinet: slit vs hair of the same width, in a finite Gaussian beam (computed, not sketched)
        rho = np.linspace(-30, 30, 3001)
        beam = np.exp(-(rho / 12) ** 2)
        slit = beam * (np.abs(rho) < 1)
        wire = beam * (np.abs(rho) >= 1)
        q = np.linspace(-9, 9, 721)
        M = np.exp(-1j * np.outer(q, rho)) * (rho[1] - rho[0])
        Is, Iw = np.abs(M @ slit) ** 2, np.abs(M @ wire) ** 2
        Iw, Is = Iw / Is.max(), Is / Is.max()
        ax = Axes(x_range=[-9, 9, 3], y_range=[0, 1.15, 1], x_length=6.0, y_length=3.0,
                  axis_config={"include_ticks": False}).move_to([3.6, -0.9, 0])
        cs = ax.plot_line_graph(q, Is, add_vertex_dots=False, line_color=BLUE_C, stroke_width=4)
        cw = ax.plot_line_graph(q, np.minimum(Iw, 1.12), add_vertex_dots=False, line_color=ORANGE, stroke_width=2.5)
        leg = VGroup(Tex("slit", font_size=28, color=BLUE_C), Tex("hair, same width", font_size=28, color=ORANGE)
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.1).move_to([5.6, 1.4, 0])
        kal = MathTex(r"k\alpha", font_size=28).next_to(ax.x_axis, RIGHT, buff=0.1)
        bab = MathTex(r"U_P+U'_P=U_\text{free}=0\ \ \text{for }(\alpha,\beta)\neq0", font_size=34).move_to([3.4, 2.7, 0])
        fwd = Tex("direct beam", font_size=24, color=ORANGE).next_to(ax.c2p(0, 1.12), RIGHT, buff=0.1)
        with self.say("A lens brings this far field close: every direction alpha ends at one point of its focal "
                      "plane, x equals f alpha. That plane is a Fourier plane, and a mask there filters spatial "
                      "frequencies."):
            self.play(Create(axis), Create(L), Create(fp), FadeIn(fpl), run_time=1)
            self.add(Bn)
            self.play(Write(xeq), run_time=1)
            self.play(al.animate.set_value(0.17), run_time=self.t_left(0.45))
            self.play(al.animate.set_value(-0.17), run_time=self.t_left(0.75))
            self.play(al.animate.set_value(0.0), run_time=self.t_left())
        with self.say("And Babinet's principle: complementary apertures, like a slit and a hair of the same width, give "
                      "the same far-field pattern everywhere except straight ahead, in the direct beam."):
            self.play(Create(ax), FadeIn(kal), Write(bab), run_time=1.5)
            self.play(Create(cs), FadeIn(leg[0]), run_time=1.2)
            self.play(Create(cw), FadeIn(leg[1]), run_time=1.5)
            self.play(FadeIn(fwd))
        self.clear_all()


# ========================================================================== c13
class E3Ch13Gratings(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c13"
    TITLE = "Diffraction at apertures and gratings"

    def construct(self):
        self.intro("Beugung an Blenden und Gittern",
                   "Now the far-field formula meets the apertures that matter: the slit, the circular hole and the "
                   "grating. Out come the diffraction limit of every lens and the resolving power of every "
                   "spectrometer.")
        self.single_slit()
        self.hair()
        self.circular()
        self.grating()
        self.resolving()
        self.outro([
            (r"slit: $\frac{I}{I_0}=\mathrm{sinc}^2\frac{\pi b\sin\theta}{\lambda}$, dark at $b\sin\theta=n\lambda$",
             "Single slit: sinc squared, dark where b sine theta is n lambda."),
            (r"circle: $\sin\theta_\mathrm{min}=1.22\,\lambda/D$, \ focus $d=1.22\,\lambda/\mathrm{NA}$",
             "Circular aperture: one point two two lambda over D, the diffraction limit."),
            (r"grating: bright at $d\sin\theta=n\lambda$, peaks narrow as $1/N$",
             "Grating: bright where d sine theta is n lambda, sharper with more slits."),
            (r"resolving power $\lambda/\Delta\lambda=nN$", "Resolving power: order times illuminated slits."),
        ])

    # -------------------------------------------------------------- phasor chain
    def single_slit(self):
        S = np.array([-5.0, -0.2, 0])
        Lc = 3.0
        M = 30
        Bt = ValueTracker(0.0)

        def chain_pts():
            B = Bt.get_value()
            pts = [S]
            for j in range(M):
                a = -B + 2 * B * (j + 0.5) / M
                pts.append(pts[-1] + Lc / M * np.array([np.cos(a), np.sin(a), 0]))
            return pts

        def chain():
            pts = chain_pts()
            g = VGroup()
            for a, b in zip(pts[:-1], pts[1:]):
                g.add(Line(a, b, color=BLUE_C, stroke_width=3))
                g.add(Dot(b, radius=0.025, color=BLUE_B))
            return g

        def res():
            e = chain_pts()[-1]
            if np.linalg.norm(e - S) < 0.15:
                return Dot(S, radius=0.06, color=YELLOW)
            return Arrow(S, e, buff=0, color=YELLOW, stroke_width=6, max_tip_length_to_length_ratio=0.12)
        C = always_redraw(chain)
        R = always_redraw(res)
        ax = Axes(x_range=[-3.5, 3.5, 1], y_range=[0, 1.1, 0.5], x_length=6.4, y_length=3.0,
                  axis_config={"include_ticks": True, "tick_size": 0.05, "font_size": 22}).move_to([3.25, -1.0, 0])
        ax.x_axis.add_numbers(x_values=[-3, -2, -1, 1, 2, 3], font_size=22)
        xl = MathTex(r"\frac{b\sin\theta}{\lambda}", font_size=28).next_to(ax.x_axis, DOWN, buff=0.4).align_to(ax.x_axis, RIGHT)
        curve = ax.plot(lambda u: sinc2(PI * u), x_range=[-3.5, 3.5, 0.01], color=BLUE_C, stroke_width=3)
        dot = always_redraw(lambda: Dot(ax.c2p(Bt.get_value() / PI, sinc2(Bt.get_value())), color=YELLOW, radius=0.08))
        pcts = VGroup(Tex(r"4.7\%", font_size=24, color=GREY_A).next_to(ax.c2p(1.43, 0.047), UP, buff=0.12),
                      Tex(r"1.7\%", font_size=24, color=GREY_A).next_to(ax.c2p(2.46, 0.017), UP, buff=0.12))
        eq = MathTex(r"\frac{I(\theta)}{I(0)}=\mathrm{sinc}^2\Big(\frac{\pi b\sin\theta}{\lambda}\Big)", font_size=42).to_edge(UP, buff=0.35)
        mins = MathTex(r"\text{minima: } b\sin\theta=n\lambda,\ n\neq0", font_size=34, color=YELLOW).next_to(eq, DOWN, buff=0.2)
        cl = Tex(r"edges differ by $\lambda$: chain closes", font_size=28, color=YELLOW).move_to([-4.6, -2.6, 0])
        with self.say("Divide a slit of width b into many strips. In the direction theta, each strip's wave is a small "
                      "arrow, turned a little against its neighbour. At theta zero they line up. As theta grows, the "
                      "chain curls, and when the two edges of the slit differ by one wavelength, it closes into a "
                      "circle: the first minimum."):
            self.play(Write(eq), Create(ax), FadeIn(xl), Create(curve), run_time=2)
            self.add(C, R, dot)
            self.wait(0.8)
            self.play(Bt.animate.set_value(PI), run_time=self.t_left(0.75), rate_func=smooth)
            self.play(FadeIn(cl), run_time=0.6)
        with self.say("So the intensity is sinc squared of pi b sine theta over lambda, with minima at b sine theta "
                      "equals n lambda, and side maxima of only four point seven and one point seven percent."):
            self.play(Write(mins), FadeOut(cl), run_time=1.5)
            self.play(Bt.animate.set_value(1.4303 * PI), run_time=1.5)
            self.play(FadeIn(pcts[0]), run_time=0.5)
            self.play(Bt.animate.set_value(2.459 * PI), run_time=self.t_left(0.6))
            self.play(FadeIn(pcts[1]), run_time=0.5)
            self.play(Bt.animate.set_value(3.0 * PI), run_time=self.t_left())
        self.clear_all()

    def hair(self):
        ys = -0.3
        Xm = 1.7  # screen position of the first minimum (drawing units)
        n = 240
        xs = np.linspace(-6.4, 6.4, n + 1)
        band = VGroup()
        for a, b in zip(xs[:-1], xs[1:]):
            I = sinc2(PI * ((a + b) / 2) / Xm)
            band.add(Rectangle(width=b - a + 0.005, height=1.1, stroke_width=0, fill_color=RED_C,
                               fill_opacity=min(1.0, I ** 0.45)).move_to([(a + b) / 2, ys, 0]))
        frame = Rectangle(width=12.8, height=1.1, color=GREY_C, stroke_width=1).move_to([0, ys, 0])
        br = BraceBetweenPoints([-Xm, ys - 0.6, 0], [Xm, ys - 0.6, 0], DOWN)
        brl = Tex(r"$8.5$ cm between the first minima", font_size=28).next_to(br, DOWN, buff=0.1)
        top = Tex(r"hair in a laser beam (Babinet: like a slit), $\lambda=633$ nm, screen at $R=3.5$ m",
                  font_size=32).to_edge(UP, buff=0.5)
        res = MathTex(r"b=\frac{\lambda R}{y_1}=\frac{633\,\text{nm}\cdot3.5\,\text{m}}{4.25\,\text{cm}}=52\ \mu\text{m}",
                      font_size=40).next_to(top, DOWN, buff=0.35)
        er = Tex(r"(the script prints $67\ \mu$m)", font_size=26, color=GREY_B).next_to(res, RIGHT, buff=0.3)
        pit = Tex(r"slit: $b\sin\theta=n\lambda$ is \textbf{dark} \qquad double slit, grating: $d\sin\theta=m\lambda$ is \textbf{bright}",
                  font_size=32, color=ORANGE).to_edge(DOWN, buff=0.45)
        with self.say("By Babinet, a hair gives the same pattern as a slit. Red light, a screen three and a half metres "
                      "away, first minima eight point five centimetres apart: the hair is fifty-two micrometres thick; "
                      "the script's sixty-seven is a slip. And mind the trap: for one slit this condition means dark, "
                      "for two slits or a grating the same-looking condition means bright."):
            self.play(FadeIn(top), FadeIn(frame), LaggedStart(*[FadeIn(r) for r in band], lag_ratio=0.004), run_time=2)
            self.play(FadeIn(br), FadeIn(brl), run_time=1)
            self.play(Write(res), run_time=2)
            self.play(FadeIn(er), run_time=0.6)
            self.wait(self.t_left(0.45))
            self.play(FadeIn(pit, shift=UP * 0.2), run_time=1)
        self.clear_all()

    # -------------------------------------------------------------- Airy + Rayleigh
    def circular(self):
        npx = 181
        ext = 13.0
        g = np.linspace(-ext, ext, npx)
        X, Y = np.meshgrid(g, g)
        sep = ValueTracker(0.0)

        def arr(s):
            I = airy(np.hypot(X + s / 2, Y)) + airy(np.hypot(X - s / 2, Y))
            return (I / I.max()) ** 0.4
        img = gray_image(arr(0.0), 3.4).move_to([-4.4, -0.6, 0])

        def upd(m):
            a = (np.clip(arr(sep.get_value()), 0, 1) * 255).astype(np.uint8)
            m.pixel_array = np.dstack([a, a, a, np.full_like(a, 255)])
        ax = Axes(x_range=[-9, 9, 3], y_range=[0, 1.15, 0.5], x_length=6.8, y_length=3.0,
                  axis_config={"include_ticks": False}).move_to([3.1, -1.0, 0])
        xl = MathTex(r"x=\frac{\pi D\sin\theta}{\lambda}", font_size=28).next_to(ax.x_axis, DOWN, buff=0.15).align_to(ax.x_axis, RIGHT)
        c1 = always_redraw(lambda: ax.plot(lambda x: float(airy(np.array([x + sep.get_value() / 2]))[0]), x_range=[-9, 9, 0.03],
                                           color=BLUE_C, stroke_width=3))
        c2 = always_redraw(lambda: ax.plot(lambda x: float(airy(np.array([x - sep.get_value() / 2]))[0]), x_range=[-9, 9, 0.03],
                                           color=ORANGE, stroke_width=3))
        eq = MathTex(r"\frac{I}{I_0}=\Big(\frac{2J_1(x)}{x}\Big)^2,\qquad \sin\theta_\text{min}=1.22\,\frac{\lambda}{D}",
                     font_size=40).to_edge(UP, buff=0.35)
        mark = DashedLine(ax.c2p(3.8317, 0), ax.c2p(3.8317, 0.6), color=YELLOW, stroke_width=2)
        markl = MathTex(r"3.83=1.22\pi", font_size=26, color=YELLOW).next_to(mark, UP, buff=0.05)
        with self.say("A circular hole of diameter D gives the Airy pattern: a bright disc with faint rings, two J one "
                      "of x over x, squared. Its first dark ring sits at sine theta equals one point two two lambda "
                      "over D."):
            self.add(img)
            self.play(FadeIn(img), Write(eq), run_time=2)
            self.play(Create(ax), FadeIn(xl), Create(c1), run_time=1.5)
            self.play(Create(mark), FadeIn(markl), run_time=1)
        img.add_updater(upd)
        ray = Tex(r"Rayleigh: maximum on first minimum", font_size=30, color=ORANGE).move_to([3.1, 1.25, 0])
        dl = MathTex(r"d=1.22\,\frac{\lambda}{\mathrm{NA}},\quad \mathrm{NA}=n\sin\alpha_\text{max}", font_size=36).next_to(eq, DOWN, buff=0.25)
        hub = Tex(r"Hubble, $D=2.4$ m, $500$ nm: $2.5\times10^{-7}$ rad $\to$ 100 m on the Moon", font_size=30).to_edge(DOWN, buff=0.25)
        hube = Tex(r"(the script's 200 m is the full disc, $2.44\,\lambda/D$)", font_size=26, color=GREY_B).next_to(hub, UP, buff=0.12)
        with self.say("Two point sources are just resolved when the maximum of one falls on the first minimum of the "
                      "other: the Rayleigh criterion. So every lens has a smallest focal spot, one point two two lambda "
                      "over the numerical aperture. Hubble, two point four metres at five hundred nanometres, resolves "
                      "two point five times ten to the minus seven radians: a hundred metres on the Moon. The script's "
                      "two hundred metres is the full disc."):
            self.add(c2)
            self.play(FadeOut(mark), FadeOut(markl), sep.animate.set_value(7.0), run_time=2.5)
            self.play(sep.animate.set_value(3.8317), FadeIn(ray), run_time=2)
            self.play(Write(dl), run_time=2)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(hub), run_time=1)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(hube))
        img.clear_updaters()
        self.clear_all()

    # -------------------------------------------------------------- double slit -> grating
    def grating(self):
        ax = Axes(x_range=[-4.4, 4.4, 1], y_range=[0, 1.1, 1], x_length=12, y_length=3.6,
                  axis_config={"include_ticks": True, "tick_size": 0.05}).shift(DOWN * 1.2)
        ax.x_axis.add_numbers(x_values=[-4, -3, -2, -1, 1, 2, 3, 4], font_size=22)
        xl = MathTex(r"\frac{d\sin\theta}{\lambda}", font_size=28).next_to(ax.x_axis, DOWN, buff=0.45).align_to(ax.x_axis, RIGHT)
        db = 4.0  # d/b

        def env(u):
            return sinc2(PI * u / db)

        def I(N):
            def f(u):
                s = np.sin(PI * u)
                if abs(s) < 1e-7:
                    return env(u)
                return (np.sin(N * PI * u) / (N * s)) ** 2 * env(u)
            return f
        envc = ax.plot(env, x_range=[-4.4, 4.4, 0.01], color=YELLOW, stroke_width=2).set_stroke(opacity=0.8)
        envc = DashedVMobject(envc, num_dashes=90)
        cur = ax.plot(I(2), x_range=[-4.4, 4.4, 0.002], color=BLUE_C, stroke_width=3)
        Nl = MathTex("N=2", font_size=40).to_corner(UR, buff=0.5).shift(DOWN * 0.8)
        eq = MathTex(r"\frac{I}{I_0}=\frac{\sin^2(N\frac{kd}{2}\sin\theta)}{N^2\sin^2(\frac{kd}{2}\sin\theta)}\cdot"
                     r"\mathrm{sinc}^2\Big(\frac{kb}{2}\sin\theta\Big)", font_size=38).to_edge(UP, buff=0.3)
        ge = MathTex(r"d\sin\theta=n\lambda", font_size=40, color=YELLOW).next_to(eq, DOWN, buff=0.25)
        miss = Tex(r"$d=4b$: order 4 missing", font_size=26, color=GREY_A).next_to(ax.c2p(4, 0.0), UP, buff=0.5)
        with self.say("Two slits a distance d apart give cosine squared fringes under the single-slit envelope, sinc "
                      "squared. Now take N slits. The bright principal maxima stay where d sine theta equals n lambda, "
                      "the grating equation, but they sharpen as one over N, with N minus two weak maxima in between."):
            self.play(Create(ax), FadeIn(xl), Create(envc), run_time=1.5)
            self.play(Create(cur), FadeIn(Nl), run_time=1.5)
            self.play(FadeIn(miss), run_time=0.6)
            self.play(Write(eq), run_time=2)
            self.play(Write(ge), run_time=1)
            for N in (3, 5, 10):
                self.play(Transform(cur, ax.plot(I(N), x_range=[-4.4, 4.4, 0.002], color=BLUE_C, stroke_width=3)),
                          Transform(Nl, MathTex(f"N={N}", font_size=40).move_to(Nl)),
                          run_time=max(0.8, self.t_left(1 / (4 - (3, 5, 10).index(N)))))
        self.clear_all()

    # -------------------------------------------------------------- resolving power
    def resolving(self):
        dl = 0.1  # toy Delta lambda / lambda, so that N = 10 resolves
        Nt = ValueTracker(3.0)
        ax = Axes(x_range=[0.6, 1.5, 0.1], y_range=[0, 1.1, 1], x_length=10, y_length=3.4,
                  axis_config={"include_ticks": False}).shift(DOWN * 1.1)
        xl = MathTex(r"\frac{d\sin\theta}{\lambda}", font_size=28).next_to(ax.x_axis, DOWN, buff=0.15).align_to(ax.x_axis, RIGHT)
        pk = lambda c: (lambda u: sinc2(Nt.get_value() * PI * (u - c)))
        c1 = always_redraw(lambda: ax.plot(pk(1.0), x_range=[0.6, 1.5, 0.002], color=BLUE_C, stroke_width=3))
        c2 = always_redraw(lambda: ax.plot(pk(1.0 + dl), x_range=[0.6, 1.5, 0.002], color=ORANGE, stroke_width=3))
        Nlab = always_redraw(lambda: MathTex(f"N={Nt.get_value():.0f}", font_size=40).move_to([5.2, 1.3, 0]))
        leg = VGroup(MathTex(r"\lambda", font_size=34, color=BLUE_C),
                     MathTex(r"\lambda+\Delta\lambda", font_size=34, color=ORANGE)).arrange(RIGHT, buff=0.5).move_to([-4.2, 1.3, 0])
        eq = MathTex(r"\frac{\lambda}{\Delta\lambda}=n\,N", font_size=52, color=YELLOW).to_edge(UP, buff=0.4)
        na = Tex(r"Na: $589.0$ and $589.6$ nm $\Rightarrow \lambda/\Delta\lambda=982$: about 1000 slits in first order",
                 font_size=30, color=GREY_A).next_to(eq, DOWN, buff=0.3)
        just = Tex("just resolved", font_size=30, color=YELLOW).move_to(ax.c2p(1.05, 1.05) + UP * 0.25)
        with self.say("That is why gratings make spectrometers. Two lines are resolved when the maximum of one falls on "
                      "the first minimum of the other, which happens when lambda over delta lambda equals n times N, "
                      "the order times the number of illuminated slits. The sodium doublet needs about a thousand "
                      "slits in first order."):
            self.play(Create(ax), FadeIn(xl), FadeIn(leg), run_time=1)
            self.add(c1, c2, Nlab)
            self.play(Nt.animate.set_value(10), run_time=self.t_left(0.35), rate_func=linear)
            self.play(Write(eq), FadeIn(just), run_time=1.5)
            self.play(Nt.animate.set_value(25), FadeOut(just), run_time=self.t_left(0.45), rate_func=linear)
            self.play(FadeIn(na), run_time=1)
        self.clear_all()


# ========================================================================== c14
class E3Ch14Layers(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c14"
    TITLE = "Interference in layer systems"

    def construct(self):
        self.intro("Interferenz an Schichtsystemen",
                   "Waves reflected at stacked surfaces interfere. That one idea explains Bragg reflection, soap-film "
                   "colours, anti-reflection coatings and the Fabry-Perot interferometer.")
        self.bragg()
        self.thin_film()
        self.ar_coating()
        self.fabry_perot()
        self.outro([
            (r"path difference $2n_fd\cos\theta_f$, \ $+\lambda/2$ per reflection at a denser medium",
             "Path difference two n f d cosine theta f, plus half a wavelength per reflection at a denser medium."),
            (r"Bragg: $2d\sin\varphi=n\lambda$, $\varphi$ from the planes",
             "Bragg: the angle is measured from the planes."),
            (r"AR coating: $d=\frac{\lambda}{4n_f}$, \ $n_f=\sqrt{n_1n_2}$",
             "Anti-reflection: a quarter wave, with n f the root of n one n two."),
            (r"Fabry--P\'erot: $\Delta\nu_\mathrm{FSR}=\frac{c}{2n_fd}$, \ $\tilde F=\frac{\pi\sqrt R}{1-R}$, "
             r"\ $F=\frac{4R}{(1-R)^2}$",
             "Fabry-Perot: free spectral range c over two n d, and the finesse, pi root R over one minus R."),
        ])

    # -------------------------------------------------------------- Bragg
    def bragg(self):
        d = 1.0
        rows = VGroup()
        for i in range(4):
            y = -0.2 - i * d
            rows.add(VGroup(*[Dot([x, y, 0], radius=0.07, color=GREY_B) for x in np.arange(-6.4, -0.5, 0.5)]))
            rows.add(Line([-6.6, y, 0], [-0.4, y, 0], color=GREY_D, stroke_width=1.5))
        ph = ValueTracker(np.radians(30))
        P1 = np.array([-3.5, -0.2, 0])
        P2 = P1 + DOWN * d

        def rays():
            a = ph.get_value()
            u = np.array([np.cos(a), -np.sin(a), 0])
            v = np.array([np.cos(a), np.sin(a), 0])
            Fi = P2 + np.dot(P1 - P2, u) * u
            Fo = P2 + np.dot(P1 - P2, v) * v
            g = VGroup(poly(P1 - 3.0 * u, P1, P1 + 3.0 * v), poly(P2 - 4.0 * u, P2, P2 + 4.0 * v, color=RAY, opacity=0.8),
                       Line(Fi, P2, color=ORANGE, stroke_width=7), Line(P2, Fo, color=ORANGE, stroke_width=7),
                       DashedLine(P1, Fi, color=GREY_B, stroke_width=1.5), DashedLine(P1, Fo, color=GREY_B, stroke_width=1.5),
                       angle_arc(P1, PI - a, PI, r=0.9, color=TEAL_C))
            return g
        R = always_redraw(rays)
        phl = always_redraw(lambda: MathTex(r"\varphi", font_size=32, color=TEAL_C).move_to(
            P1 + 1.2 * np.array([-np.cos(ph.get_value() / 2), np.sin(ph.get_value() / 2), 0])))
        dbr = BraceBetweenPoints(P1 + RIGHT * 2.3, P2 + RIGHT * 2.3, RIGHT, buff=0.05)
        dl = MathTex("d", font_size=32).next_to(dbr, RIGHT, buff=0.08)
        eq = MathTex(r"2d\sin\varphi=n\lambda", font_size=50, color=YELLOW).move_to([3.6, 1.2, 0])
        sub = Tex(r"extra path $2d\sin\varphi$ (orange)", font_size=30, color=ORANGE).next_to(eq, DOWN, buff=0.3)
        ex = Tex(r"Cu K$\alpha$ ($154$ pm) on NaCl ($d=282$ pm):", font_size=28).next_to(sub, DOWN, buff=0.45)
        ex2 = MathTex(r"\varphi=15.8^\circ,\ 33.1^\circ,\ 55.0^\circ", font_size=32).next_to(ex, DOWN, buff=0.15)
        with self.say("Start with many parallel planes: the lattice planes of a crystal. An X-ray reflected from the "
                      "next plane down travels an extra two d sine phi, with phi measured from the planes, not from the "
                      "normal. The reflections add up when that is a whole number of wavelengths: the Bragg condition. "
                      "Copper K alpha on rock salt reflects first at fifteen point eight degrees."):
            self.play(LaggedStart(*[FadeIn(r) for r in rows], lag_ratio=0.15), run_time=1.2)
            self.add(R, phl)
            self.play(FadeIn(R), FadeIn(phl), FadeIn(dbr), FadeIn(dl), run_time=1.2)
            self.play(Write(eq), FadeIn(sub), run_time=1.5)
            self.play(ph.animate.set_value(np.radians(45)), run_time=self.t_left(0.35))
            self.play(ph.animate.set_value(np.radians(22)), FadeIn(ex), FadeIn(ex2), run_time=self.t_left())
        self.clear_all()

    # -------------------------------------------------------------- thin film
    def thin_film(self):
        film = Rectangle(width=5.6, height=1.0, fill_color=TEAL_E, fill_opacity=0.5, stroke_width=1).move_to([-3.5, -0.9, 0])
        n1 = MathTex("n_1", font_size=30).move_to([-6.0, 0.2, 0])
        nf = MathTex("n_f,\\ d", font_size=30).move_to([-5.7, -0.9, 0])
        n2 = MathTex("n_2", font_size=30).move_to([-6.0, -2.0, 0])
        th = np.radians(35)
        tf = np.arcsin(np.sin(th) / 1.33)
        A = np.array([-3.9, -0.4, 0])
        Bp = A + np.array([np.tan(tf), -1.0, 0])
        C = Bp + np.array([np.tan(tf), 1.0, 0])
        inc = Line(A + 2.4 * np.array([-np.sin(th), np.cos(th), 0]), A, color=RAY, stroke_width=4)
        r1 = Arrow(A, A + 2.4 * np.array([np.sin(th), np.cos(th), 0]), buff=0, color=RAY, stroke_width=4)
        inside = VMobject().set_points_as_corners([A, Bp, C]).set_stroke(ORANGE, 4)
        r2 = Arrow(C, C + 2.4 * np.array([np.sin(th), np.cos(th), 0]), buff=0, color=ORANGE, stroke_width=4)
        tfa = angle_arc(A, -PI / 2, -PI / 2 + tf, r=0.55, color=GREY_A)
        tfl = MathTex(r"\theta_f", font_size=26).move_to(A + np.array([0.28, -0.8, 0]))
        pd = MathTex(r"L=2n_fd\cos\theta_f", r"\ +\tfrac{\lambda}{2}\ \text{per reflection at a denser medium}",
                     font_size=36).to_edge(UP, buff=0.35)
        pd[1].set_color(GREY_B)
        dt = ValueTracker(300.0)
        ax = Axes(x_range=[380, 780, 100], y_range=[0, 1.1, 0.5], x_length=5.4, y_length=2.6,
                  axis_config={"include_ticks": True, "tick_size": 0.05}).move_to([3.7, -0.9, 0])
        ax.x_axis.add_numbers(x_values=[400, 500, 600, 700], font_size=22)
        xl = MathTex(r"\lambda\ (\text{nm})", font_size=26).next_to(ax.x_axis, DOWN, buff=0.4).align_to(ax.x_axis, RIGHT)
        yl = Tex("reflected", font_size=26).next_to(ax.y_axis, UP, buff=0.1)
        spec = always_redraw(lambda: ax.plot(lambda l: (1 - np.cos(4 * PI * 1.33 * dt.get_value() / l)) / 2,
                                             x_range=[380, 780, 1], stroke_width=4).set_color_by_gradient(
            PURPLE, BLUE, TEAL, GREEN, YELLOW, ORANGE, RED))
        dlab = always_redraw(lambda: MathTex(f"d={dt.get_value():.0f}\\ \\text{{nm}}", font_size=32).next_to(ax, UP, buff=0.25))
        mk = DashedLine(ax.c2p(532, 0), ax.c2p(532, 1.0), color=WHITE, stroke_width=2)
        mkl = MathTex(r"532\ \text{nm}", font_size=26).next_to(mk, DOWN, buff=0.45)
        soap = MathTex(r"2n_fd=\big(m-\tfrac12\big)\lambda\ \Rightarrow\ \lambda=\frac{4\cdot1.33\cdot300\ \text{nm}}{3}=532\ \text{nm}",
                       font_size=32).to_edge(DOWN, buff=0.35)
        with self.say("A thin film does the same with two surfaces. The beam reflected at the bottom travels the extra "
                      "optical path two n f d cosine theta f, with the angle inside the film. Add half a wavelength for "
                      "every reflection at an optically denser medium, optisch dichter."):
            self.play(FadeIn(film), FadeIn(n1), FadeIn(nf), FadeIn(n2), run_time=1)
            self.play(Create(inc), run_time=0.8)
            self.play(GrowArrow(r1), Create(inside), FadeIn(tfa), FadeIn(tfl), run_time=1.2)
            self.play(GrowArrow(r2), run_time=0.8)
            self.play(Write(pd[0]), run_time=1.5)
            self.play(FadeIn(pd[1]), run_time=1)
        with self.say("A soap film in air has one such jump. Three hundred nanometres of soapy water, index one point "
                      "three three, reflects best at five hundred thirty-two nanometres: it looks green. As the film "
                      "thins, the colours shift."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=1)
            self.add(spec, dlab)
            self.play(Create(mk), FadeIn(mkl), Write(soap), run_time=2)
            self.play(FadeOut(mk), FadeOut(mkl), dt.animate.set_value(380), run_time=self.t_left(0.4))
            self.play(dt.animate.set_value(150), run_time=self.t_left())
        self.clear_all()

    # -------------------------------------------------------------- anti-reflection coating
    def ar_coating(self):
        def Rcoat(lam, nf, d, n1=1.0, n2=1.5):
            r1 = (n1 - nf) / (n1 + nf)
            r2 = (nf - n2) / (nf + n2)
            e = np.exp(-1j * 4 * PI * nf * d / lam)
            return abs((r1 + r2 * e) / (1 + r1 * r2 * e)) ** 2
        t = ValueTracker(0.0)
        axw = Axes(x_range=[0, 4 * PI, PI], y_range=[-1.2, 1.2, 1], x_length=5.0, y_length=1.8,
                   axis_config={"include_ticks": False, "stroke_opacity": 0.4}).move_to([-3.8, 0.9, 0])
        w1 = always_redraw(lambda: axw.plot(lambda x: np.sin(x - t.get_value()), color=RAY, stroke_width=3))
        w2 = always_redraw(lambda: axw.plot(lambda x: -np.sin(x - t.get_value()), color=ORANGE, stroke_width=3))
        ws = always_redraw(lambda: axw.plot(lambda x: 0 * x, color=WHITE, stroke_width=5))
        wl = VGroup(Tex("top reflection", font_size=26, color=RAY), Tex(r"bottom, $\lambda/2$ later", font_size=26, color=ORANGE),
                    Tex("sum", font_size=26)).arrange(RIGHT, buff=0.4).next_to(axw, DOWN, buff=0.15)
        eq = MathTex(r"d=\frac{\lambda}{4n_f},\qquad n_f=\sqrt{n_1n_2}", font_size=46, color=YELLOW).move_to([3.4, 2.2, 0])
        sub = Tex(r"glass: $\sqrt{1.5}=1.22$", font_size=30).next_to(eq, DOWN, buff=0.25)
        ax = Axes(x_range=[400, 800, 100], y_range=[0, 0.05, 0.01], x_length=6.0, y_length=2.6,
                  axis_config={"include_ticks": True, "tick_size": 0.05}).move_to([2.7, -1.9, 0])
        ax.x_axis.add_numbers(x_values=[400, 500, 600, 700, 800], font_size=22)
        ax.y_axis.add_numbers(x_values=[0.01, 0.02, 0.03, 0.04], font_size=20,
                              num_decimal_places=2)
        xl = MathTex(r"\lambda\ (\text{nm})", font_size=26).next_to(ax.x_axis, DOWN, buff=0.4).align_to(ax.x_axis, RIGHT)
        yl = MathTex("R", font_size=28).next_to(ax.y_axis, UP, buff=0.1)
        bare = ax.plot(lambda l: 0.04, x_range=[400, 800, 5], color=GREY_B, stroke_width=3)
        mg = ax.plot(lambda l: Rcoat(l, 1.38, 550 / (4 * 1.38)), x_range=[400, 800, 2], color=TEAL_C, stroke_width=3)
        idl = ax.plot(lambda l: Rcoat(l, np.sqrt(1.5), 550 / (4 * np.sqrt(1.5))), x_range=[400, 800, 2], color=YELLOW, stroke_width=3)
        labs = VGroup(Tex(r"bare glass $4\%$", font_size=26, color=GREY_B),
                      Tex(r"MgF$_2$, $\lambda/4$ at 550 nm: $1.4\%$", font_size=26, color=TEAL_C),
                      Tex(r"$n_f=1.22$: zero at 550 nm", font_size=26, color=YELLOW)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        labs.move_to([-3.9, -2.2, 0])
        with self.say("Now use it on purpose. A coating a quarter wavelength thick sends the second reflection back half "
                      "a wavelength later, and both reflections have the same phase jump, so they cancel. They cancel "
                      "completely if the amplitudes match: n f equal to the square root of n one n two, one point two "
                      "two for glass. Magnesium fluoride, one point three eight, still cuts four percent to one point "
                      "four."):
            self.play(Create(axw), FadeIn(wl), run_time=1)
            self.add(w1, w2, ws)
            self.play(t.animate.set_value(TAU), run_time=2.5, rate_func=linear)
            self.play(Write(eq), t.animate.set_value(2 * TAU), run_time=2, rate_func=linear)
            self.play(FadeIn(sub), t.animate.set_value(2.5 * TAU), run_time=1.2, rate_func=linear)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(bare), FadeIn(labs[0]), t.animate.set_value(3 * TAU),
                      run_time=1.2, rate_func=linear)
            self.play(Create(idl), FadeIn(labs[2]), run_time=1.2)
            self.play(Create(mg), FadeIn(labs[1]), t.animate.set_value(3 * TAU + self.t_left()), run_time=self.t_left(),
                      rate_func=linear)
        self.clear_all()

    # -------------------------------------------------------------- Fabry-Perot
    def fabry_perot(self):
        xa, xb = -5.6, -3.4
        m1 = Rectangle(width=0.14, height=4.0, fill_color=GREY_A, fill_opacity=1, stroke_width=0).move_to([xa, -0.6, 0])
        m2 = m1.copy().move_to([xb, -0.6, 0])
        y = 1.0
        dy = 0.42
        pts = [np.array([-6.9, y + dy * 1.3 / (xb - xa), 0]), np.array([xa, y, 0])]
        outs = VGroup()
        side = 1
        amp = 1.0
        for k in range(7):
            y -= dy
            x = xb if side == 1 else xa
            pts.append(np.array([x, y, 0]))
            if side == 1:
                outs.add(Arrow([xb, y, 0], [xb + 2.0, y - dy * 2.0 / (xb - xa), 0], buff=0, color=RAY,
                               stroke_width=4, max_tip_length_to_length_ratio=0.12).set_opacity(amp))
                amp *= 0.62
            side *= -1
        zig = VMobject().set_points_as_corners(pts).set_stroke(RAY, 2.5, opacity=0.8)
        Rt = ValueTracker(0.3)
        ax = Axes(x_range=[0, 4 * PI, PI], y_range=[0, 1.1, 0.5], x_length=6.8, y_length=3.0,
                  axis_config={"include_ticks": False}).move_to([3.15, -0.9, 0])
        xl = MathTex(r"\delta", font_size=32).next_to(ax.x_axis, RIGHT, buff=0.1)
        yl = MathTex(r"I_t/I_0", font_size=30).next_to(ax.y_axis, UP, buff=0.1)
        Fc = lambda R: 4 * R / (1 - R) ** 2
        air = always_redraw(lambda: ax.plot(lambda dd: 1 / (1 + Fc(Rt.get_value()) * np.sin(dd / 2) ** 2),
                                            x_range=[0, 4 * PI, 0.004], color=YELLOW, stroke_width=3))
        Rl = always_redraw(lambda: MathTex(f"R={Rt.get_value():.2f}", font_size=34).move_to([5.6, 1.3, 0]))
        airy_eq = MathTex(r"\frac{I_t}{I_0}=\frac{1}{1+F\sin^2(\delta/2)},\quad F=\frac{4R}{(1-R)^2},\quad",
                          r"\delta=\frac{4\pi n_fd}{\lambda}\cos\theta", font_size=36).to_edge(UP, buff=0.35)
        geo = Tex("partial waves add:\\\\geometric series", font_size=26, color=GREY_B).move_to([-4.5, -3.1, 0])
        res = MathTex(r"d=m\frac{\lambda}{2n_f}:\ I_t=I_0", font_size=30).move_to([1.2, 1.3, 0])
        with self.say("Now make both surfaces highly reflective: a Fabry-Perot. Light bounces back and forth, and all "
                      "the transmitted partial waves add, a geometric series. The result is the Airy function: one over "
                      "one plus F sine squared of delta over two, with the round-trip phase delta and F equal to four R "
                      "over one minus R squared. On resonance everything is transmitted, for any R."):
            self.play(FadeIn(m1), FadeIn(m2), run_time=0.8)
            self.play(Create(zig), run_time=1.5)
            self.play(LaggedStart(*[GrowArrow(a) for a in outs], lag_ratio=0.3), FadeIn(geo), run_time=1.5)
            self.play(Write(airy_eq), run_time=2.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=0.8)
            self.add(air, Rl)
            self.play(Rt.animate.set_value(0.95), run_time=self.t_left(0.6))
            self.play(FadeIn(res), run_time=0.8)
        b = BraceBetweenPoints(ax.c2p(0, 1.05), ax.c2p(2 * PI, 1.05), UP, buff=0.05)
        bt = Tex("FSR", font_size=28).next_to(b, UP, buff=0.05)
        fsr = MathTex(r"\Delta\nu_\text{FSR}=\frac{c}{2n_fd},\qquad \tilde F=\frac{\Delta\nu_\text{FSR}}{\Delta\nu_\text{FWHM}}"
                      r"=\frac{\pi\sqrt R}{1-R}\ \ (\neq F)", font_size=36).to_edge(DOWN, buff=0.75)
        ex = Tex(r"$d=5$ mm, $R=0.95$: \ FSR $30$ GHz, \ $\tilde F=61$, \ width $0.49$ GHz, \ inside $1/(1-R)=20\times$",
                 font_size=28, color=GREY_A).to_edge(DOWN, buff=0.2)
        with self.say("The peaks repeat every free spectral range, c over two n d, and their width is that divided by the "
                      "finesse, pi root R over one minus R. Don't confuse the finesse with F. Five millimetres of air "
                      "with ninety-five percent mirrors: thirty gigahertz, finesse sixty-one, half a gigahertz wide, "
                      "and twenty times the input power circulating inside."):
            self.play(FadeOut(res), FadeIn(b), FadeIn(bt), Write(fsr), run_time=3)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(ex), run_time=1.2)
        self.clear_all()


# ========================================================================== c15
def clip_line(khat, p, box):
    """Segment of the line {r: khat.r = p} inside box = (x0, x1, y0, y1), or None."""
    x0, x1, y0, y1 = box
    kx, ky = khat
    # r(s) = p*khat + s*(-ky, kx)
    lo, hi = -1e9, 1e9
    for c, dcoef, a, b in ((p * kx, -ky, x0, x1), (p * ky, kx, y0, y1)):
        if abs(dcoef) < 1e-9:
            if not (a <= c <= b):
                return None
            continue
        s1, s2 = (a - c) / dcoef, (b - c) / dcoef
        lo, hi = max(lo, min(s1, s2)), min(hi, max(s1, s2))
    if hi - lo < 0.05:
        return None
    pt = lambda s: np.array([p * kx - s * ky, p * ky + s * kx, 0])
    return pt(lo), pt(hi)


def fronts(khat, lam, shift, box, color, width=2, opacity=0.75):
    xs = [box[0], box[1]]
    ys = [box[2], box[3]]
    proj = [khat[0] * x + khat[1] * y for x in xs for y in ys]
    g = VGroup()
    p = np.floor((min(proj) - shift) / lam) * lam + shift
    while p <= max(proj):
        seg = clip_line(khat, p, box)
        if seg is not None:
            g.add(Line(*seg, color=color, stroke_width=width, stroke_opacity=opacity))
        p += lam
    return g


class E3Ch15Holography(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c15"
    TITLE = "Holography"

    def construct(self):
        self.intro("Holographie",
                   "A photograph stores only intensity. A hologram stores the whole wave, amplitude and phase, and "
                   "gives it back: a truly three-dimensional image.")
        self.two_waves()
        self.reconstruct()
        self.points()
        self.three_terms()
        self.outro([
            (r"record $|E_O+E_R|^2$: the cross terms store the phase $\phi_O$",
             "The cross terms of the recorded intensity store the object phase."),
            (r"two plane waves: cosine grating, $\Lambda=\lambda/\sin\theta$; a point: a zone plate",
             "Two plane waves write a cosine grating; a point writes a zone plate."),
            (r"lit by $E_R$: reference, object wave $\propto e^{i\phi_O}$, conjugate $\propto e^{-i\phi_O+2i\phi_R}$",
             "Lit by the reference: the reference, the object wave, and its conjugate."),
            (r"every piece of the film shows the whole object",
             "And every piece of the film shows the whole object."),
        ])

    # -------------------------------------------------------------- two plane waves -> cosine grating
    def two_waves(self):
        box = (-6.7, 1.3, -3.0, 2.2)
        lam = 0.6
        th = np.radians(30)
        kR = np.array([1.0, 0.0])
        kO = np.array([np.cos(th), np.sin(th)])
        t = ValueTracker(0.0)
        ref = always_redraw(lambda: fronts(kR, lam, t.get_value() % lam, box, BLUE_C))
        obj = always_redraw(lambda: fronts(kO, lam, t.get_value() % lam, box, GREEN))
        xF = 1.45
        film = Rectangle(width=0.1, height=5.2, fill_color=GREY_C, fill_opacity=1, stroke_width=0).move_to([xF, -0.4, 0])
        ys = np.linspace(-3.0, 2.2, 161)
        phi = lambda yy: 2 * PI / lam * (xF * (np.cos(th) - 1) + yy * np.sin(th))
        strip = VGroup(*[Rectangle(width=0.45, height=ys[1] - ys[0] + 0.004, stroke_width=0, fill_color=WHITE,
                                   fill_opacity=(1 + np.cos(phi((a + b) / 2))) / 2).move_to([xF + 0.35, (a + b) / 2, 0])
                         for a, b in zip(ys[:-1], ys[1:])])
        prof = ParametricFunction(lambda s: np.array([2.15 + 0.9 * (1 + np.cos(phi(s))) / 2, s, 0]), t_range=[-3.0, 2.2, 0.01],
                                  color=YELLOW, stroke_width=3)
        profl = MathTex(r"I=2I_0(1+\cos\varphi)", font_size=28, color=YELLOW).move_to([2.6, 2.6, 0])
        top = Tex(r"film records only $|E|^2$: the phase is lost", font_size=32).move_to([-2.7, 3.5, 0])
        lr = Tex("reference", font_size=28, color=BLUE_C).move_to([-5.7, -3.35, 0])
        lo = Tex("object wave", font_size=28, color=GREEN).move_to([-3.6, -3.35, 0])
        tha = MathTex(r"\theta=30^\circ", font_size=28, color=GREEN).move_to([-1.6, -3.35, 0])
        eqs = VGroup(MathTex(r"\varphi(x)=\frac{2\pi x\sin\theta}{\lambda}", font_size=32),
                     MathTex(r"\Lambda=\frac{\lambda}{\sin\theta}", font_size=40, color=YELLOW),
                     Tex(r"$633$ nm, $30^\circ$:", font_size=28),
                     Tex(r"$\Lambda=1.27\ \mu$m", font_size=28),
                     Tex(r"$\approx 790$ lines/mm", font_size=28),
                     Tex(r"grain must be finer", font_size=26, color=GREY_B)).arrange(DOWN, buff=0.22).move_to([5.3, -0.4, 0])
        with self.say("A film records only intensity, the square of the field. The phase, which carries the shape of the "
                      "wavefront, is lost. Holography, Holographie, rescues it with a coherent reference wave. Take "
                      "the simplest case: two plane waves meeting at the angle theta."):
            self.play(FadeIn(top), FadeIn(film), run_time=1)
            self.add(ref)
            self.play(FadeIn(ref), FadeIn(lr), t.animate.set_value(1.2), run_time=2, rate_func=linear)
            self.add(obj)
            self.play(FadeIn(obj), FadeIn(lo), FadeIn(tha), t.animate.set_value(2.4), run_time=2, rate_func=linear)
            self.play(t.animate.set_value(2.4 + self.t_left() * 0.6), run_time=self.t_left(), rate_func=linear)
        with self.say("Where crests meet crests the film is exposed: a cosine grating with period lambda over sine theta. "
                      "At thirty degrees and six hundred thirty-three nanometres that is one point two seven "
                      "micrometres, nearly eight hundred lines per millimetre, so the film grain must be much finer than "
                      "in ordinary film."):
            self.play(FadeIn(strip), Create(prof), FadeIn(profl), t.animate.increment_value(1.5), run_time=2, rate_func=linear)
            for m in eqs:
                self.play(FadeIn(m, shift=UP * 0.15), t.animate.increment_value(0.75), run_time=1, rate_func=linear)
            self.play(t.animate.increment_value(self.t_left() * 0.6), run_time=self.t_left(), rate_func=linear)
        self.clear_all()

    # -------------------------------------------------------------- the grating diffracts the reference into the object wave
    def reconstruct(self):
        xF = -1.5
        lam = 0.6
        th = np.radians(30)
        Lam = lam / np.sin(th)
        ys = np.linspace(-2.6, 2.6, 161)
        strip = VGroup(*[Rectangle(width=0.35, height=ys[1] - ys[0] + 0.004, stroke_width=0, fill_color=WHITE,
                                   fill_opacity=(1 + np.cos(2 * PI * (a + b) / 2 / Lam)) / 2).move_to([xF, (a + b) / 2, 0])
                         for a, b in zip(ys[:-1], ys[1:])])
        t = ValueTracker(0.0)
        ref = always_redraw(lambda: fronts(np.array([1.0, 0.0]), lam, t.get_value() % lam, (-6.8, xF - 0.25, -2.6, 2.6),
                                           BLUE_C))
        O = np.array([xF + 0.2, 0, 0])
        beams = VGroup()
        for ang, col, lab in [(0, BLUE_C, r"$0$: reference"), (th, GREEN, r"$+1$: the object wave, recreated"),
                              (-th, GREY_B, r"$-1$")]:
            d = np.array([np.cos(ang), np.sin(ang), 0])
            a = Arrow(O, O + 4.6 * d, buff=0, color=col, stroke_width=8, max_tip_length_to_length_ratio=0.06)
            l = Tex(lab, font_size=28, color=col).next_to(O + 4.6 * d, RIGHT if ang == 0 else (UP if ang > 0 else DOWN), buff=0.15)
            if ang > 0:
                l.shift(LEFT * 1.2)
            beams.add(VGroup(a, l))
        eq = MathTex(r"\sin\theta_1=\frac{\lambda}{\Lambda}=\sin\theta", font_size=42, color=YELLOW).to_corner(UL, buff=0.4)
        idea = Tex(r"two coherent fields write a grating\\ that diffracts one into the other", font_size=32).to_edge(DOWN, buff=0.3)
        box = SurroundingRectangle(idea, color=YELLOW, buff=0.15)
        with self.say("Develop it and light it with the reference wave alone. The first diffraction order leaves at sine "
                      "theta one equals lambda over Lambda: exactly the direction of the object wave, although the "
                      "object is gone. A cosine grating has only the orders zero and plus or minus one. The idea in one "
                      "sentence: two coherent fields write a grating that diffracts one into the other."):
            self.play(FadeIn(strip), run_time=0.8)
            self.add(ref)
            self.play(FadeIn(ref), t.animate.set_value(1.2), run_time=1.5, rate_func=linear)
            self.play(GrowArrow(beams[0][0]), FadeIn(beams[0][1]), t.animate.increment_value(1.0), run_time=1.2, rate_func=linear)
            self.play(GrowArrow(beams[1][0]), FadeIn(beams[1][1]), Write(eq), t.animate.increment_value(1.6), run_time=2,
                      rate_func=linear)
            self.play(GrowArrow(beams[2][0]), FadeIn(beams[2][1]), t.animate.increment_value(1.0), run_time=1.2, rate_func=linear)
            self.play(t.animate.increment_value(self.t_left(0.4) * 0.8), run_time=self.t_left(0.4), rate_func=linear)
            self.play(FadeIn(idea), Create(box), t.animate.increment_value(self.t_left() * 0.8), run_time=self.t_left(),
                      rate_func=linear)
        self.clear_all()

    # -------------------------------------------------------------- point -> zone plate, object -> many zone plates
    def points(self):
        npx = 301
        g = np.linspace(-1.6, 1.6, npx)
        X, Y = np.meshgrid(g, g)
        c = 0.36  # sqrt(lambda z0) in drawing units: bright rings at r = sqrt(2m) c
        zp = (1 + np.cos(PI * (X ** 2 + Y ** 2) / c ** 2)) / 2
        img1 = gray_image(zp, 3.6).move_to([-3.6, -0.6, 0])
        E = np.ones_like(X, dtype=complex)
        for (x0, y0, cc) in [(-0.5, 0.35, 0.30), (0.45, 0.2, 0.40), (0.0, -0.5, 0.48)]:
            E = E + 0.45 * np.exp(1j * PI * ((X - x0) ** 2 + (Y - y0) ** 2) / cc ** 2)
        I = np.abs(E) ** 2
        img2 = gray_image(I / I.max(), 3.6).move_to([3.4, -0.6, 0])
        l1 = Tex("hologram of one point", font_size=30).next_to(img1, UP, buff=0.2)
        l2 = Tex("of three points at different depths", font_size=30).next_to(img2, UP, buff=0.2)
        eq = MathTex(r"r_m=\sqrt{2m\lambda z_0}", font_size=40, color=YELLOW).next_to(img1, DOWN, buff=0.25)
        zl = Tex("= a Fresnel zone plate", font_size=30, color=YELLOW).next_to(eq, RIGHT, buff=0.2)
        VGroup(eq, zl).next_to(img1, DOWN, buff=0.25)
        dl = Tex("ring scale $\\to$ depth", font_size=30, color=YELLOW).next_to(img2, DOWN, buff=0.3)
        with self.say("A point of the object sends a spherical wave. With a plane reference wave it writes rings at radii "
                      "the square root of two m lambda z zero: a Fresnel zone plate, which focuses light back to that "
                      "point. A real object is many points, so its hologram is many overlapping zone plates, each scaled "
                      "by the distance of its point. That is where the depth comes from."):
            self.play(FadeIn(img1), FadeIn(l1), run_time=1.5)
            self.play(Write(eq), FadeIn(zl), run_time=1.5)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(img2), FadeIn(l2), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(dl), run_time=1)
        self.clear_all()

    # -------------------------------------------------------------- the three reconstructed fields
    def three_terms(self):
        e1 = MathTex(r"I\sim|E_O+E_R|^2=E_{O,0}^2+E_{R,0}^2", r"+E_{R,0}E_{O,0}\,e^{i(\phi_O-\phi_R)}",
                     r"+E_{R,0}E_{O,0}\,e^{-i(\phi_O-\phi_R)}", font_size=36).to_edge(UP, buff=0.35)
        e1[1].set_color(GREEN)
        e1[2].set_color(RED_C)
        e2 = MathTex(r"E_R\,\alpha I=", r"\underbrace{\alpha(E_{O,0}^2+E_{R,0}^2)E_{R,0}e^{i\phi_R}}_{E_1}",
                     r"+\underbrace{\alpha E_{R,0}^2E_{O,0}\,e^{i\phi_O}}_{E_2}",
                     r"+\underbrace{\alpha E_{R,0}^2E_{O,0}\,e^{-i\phi_O+2i\phi_R}}_{E_3}", font_size=34)
        e2[2].set_color(GREEN)
        e2[3].set_color(RED_C)
        if e2.width > 13.2:
            e2.scale_to_fit_width(13.2)
        e2.next_to(e1, DOWN, buff=0.35)
        xp = -0.6
        plate = Rectangle(width=0.16, height=2.4, fill_color=GREY_B, fill_opacity=1, stroke_width=0).move_to([xp, -2.4, 0])
        hp = [-1.6, -2.4, -3.2]
        refs = VGroup(*[Arrow([-3.2, y, 0], [xp - 0.1, y, 0], buff=0, color=BLUE_C, stroke_width=4,
                              max_tip_length_to_length_ratio=0.12) for y in hp])
        rl = MathTex("E_R", font_size=30, color=BLUE_C).next_to(refs, UP, buff=0.1)
        E1 = VGroup(*[Line([xp + 0.1, y, 0], [1.9, y, 0], color=GREY_B, stroke_width=2.5) for y in hp])
        V = np.array([-3.6, -3.75, 0])
        Ri = np.array([2.6, -3.75, 0])
        E2, E2b, E3 = VGroup(), VGroup(), VGroup()
        for y in hp:
            P = np.array([xp, y, 0])
            d = (P - V) / np.linalg.norm(P - V)
            E2.add(Line(P, P + d * 2.4 / d[0], color=GREEN, stroke_width=3))
            E2b.add(DashedLine(V, P, color=GREEN, stroke_width=1.5, stroke_opacity=0.6))
            E3.add(Line(P, Ri, color=RED_C, stroke_width=3))
        Vd = Dot(V, color=GREEN)
        Vl = Tex("virtual image, where the object was", font_size=24, color=GREEN).next_to(Vd, RIGHT, buff=0.15)
        Rd = Dot(Ri, color=RED_C)
        Rl = Tex("real image, depth inverted", font_size=24, color=RED_C).next_to(Rd, RIGHT, buff=0.15)
        l1 = MathTex("E_1", font_size=28, color=GREY_B).next_to(E1, RIGHT, buff=0.1)
        l2 = MathTex("E_2", font_size=28, color=GREEN).next_to(E2[0].get_end(), RIGHT, buff=0.1)
        l3 = MathTex("E_3", font_size=28, color=RED_C).next_to(Ri, UP, buff=0.25)
        with self.say("In general the film records the summed field squared, and its two cross terms carry the object "
                      "phase. Its transmission is proportional to that intensity. Lit by the reference wave, it gives "
                      "three fields: the attenuated reference; the object wave itself, so you see a virtual image exactly "
                      "where the object was; and the conjugate wave, which converges to a real image with inverted "
                      "depth, called pseudoscopic."):
            self.play(Write(e1), run_time=2.5)
            self.play(Write(e2), run_time=2.5)
            self.play(FadeIn(plate), LaggedStart(*[GrowArrow(a) for a in refs], lag_ratio=0.2), FadeIn(rl), run_time=1.2)
            self.play(Create(E1), FadeIn(l1), run_time=1)
            self.play(Create(E2), Create(E2b), FadeIn(Vd), FadeIn(Vl), FadeIn(l2), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(Create(E3), FadeIn(Rd), FadeIn(Rl), FadeIn(l3), run_time=1.5)
        note = Tex(r"script: ``$E_3$ very weak'' --- no, same amplitude as $E_2$, only another direction",
                   font_size=28, color=ORANGE).next_to(e2, DOWN, buff=0.3)
        piece = Rectangle(width=0.3, height=0.6, color=YELLOW, stroke_width=4).move_to([xp, -2.4, 0])
        with self.say("Careful: the script calls the conjugate image very weak, but it has the same amplitude; it just "
                      "travels in another direction. And since every point of the film saw every point of the object, "
                      "any piece of a hologram shows the whole scene, from its own viewpoint, at lower resolution."):
            self.play(FadeIn(note), Indicate(e2[3], color=RED_C), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(Create(piece), run_time=1)
            self.play(piece.animate.shift(UP * 0.6), run_time=1)
            self.play(piece.animate.shift(DOWN * 1.2), run_time=1.2)
        self.clear_all()
