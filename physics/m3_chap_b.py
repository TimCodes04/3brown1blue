"""M3 Mathematik (Deckert), 3-minute chapter videos for chapters 6-11
(curve integrals, complex function theory, singularities and residues, real integrals by residues,
Fourier techniques, probability spaces and standard distributions).
Visuals partly copied from m3_overview_a.py / m3_overview_b.py."""
from math import comb, factorial

from chapter_common import *
from scipy.optimize import brentq

FC = BLUE_C       # the function / integrand
LOW = TEAL_C      # second path, second quantity
UPC = ORANGE
HI = YELLOW       # highlights, contours
POLE = RED_C


def ax_plain(xr, yr, xl, yl, **kw):
    return Axes(x_range=xr, y_range=yr, x_length=xl, y_length=yl,
                axis_config={"include_ticks": False}, **kw)


def box(ax, a, b, h, color, op=0.4, sw=1):
    return Polygon(ax.c2p(a, 0), ax.c2p(b, 0), ax.c2p(b, h), ax.c2p(a, h),
                   stroke_color=color, stroke_width=sw, fill_color=color, fill_opacity=op)


def cross(p, color=POLE, s=0.13):
    return VGroup(Line(p + np.array([-s, -s, 0]), p + np.array([s, s, 0])),
                  Line(p + np.array([-s, s, 0]), p + np.array([s, -s, 0]))).set_stroke(color, 5)


def plane(center, unit, xr, yr):
    """Faint complex plane: returns (group, z -> point)."""
    c = np.array(center, dtype=float)
    to = lambda z: c + unit * np.array([np.real(z), np.imag(z), 0])
    g = VGroup(Line(to(xr[0]), to(xr[1]), color=GREY_B, stroke_width=2),
               Line(to(1j * yr[0]), to(1j * yr[1]), color=GREY_B, stroke_width=2))
    return g, to


def blob(to, z0, r0, wig, phase=0.0):
    return ParametricFunction(lambda t: to(z0 + (r0 + wig * np.sin(3 * t + phase) + 0.5 * wig * np.cos(5 * t))
                                           * np.exp(1j * t)), t_range=[0, TAU], color=HI, stroke_width=4)


def fit(m, lo, hi):
    """Scale m down to fit between x = lo and x = hi, then shift it inside."""
    if m.width > hi - lo:
        m.scale_to_fit_width(hi - lo)
    if m.get_left()[0] < lo:
        m.shift(RIGHT * (lo - m.get_left()[0]))
    if m.get_right()[0] > hi:
        m.shift(LEFT * (m.get_right()[0] - hi))
    return m


def fmt(v, d=2):
    v = 0.0 if abs(v) < 0.5 * 10 ** -d else v
    return f"{v:.{d}f}"


# =========================================================================== c06
class M3Ch06CurveIntegrals(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c06"
    TITLE = "Curve integrals"

    def construct(self):
        self.intro("Kurvenintegrale",
                   "In one dimension, the integral of a derivative only sees the end points. In the plane, many "
                   "paths join two points. When does a curve integral depend only on its ends? The answer is "
                   "the real half of complex analysis.")

        # ---- definition, a path-dependent example
        C = np.array([-5.8, -3.0, 0])
        u = 3.2
        to = lambda x, y: C + u * np.array([x, y, 0])
        fld = lambda p: (lambda q: np.array([q[1], -q[0], 0]))((p - C) / u)
        vf = ArrowVectorField(fld, x_range=[C[0] - 0.4, C[0] + 4.2, 0.65], y_range=[C[1] - 0.4, C[1] + 4.2, 0.65],
                              length_func=lambda n: 0.45 * np.tanh(n), colors=[GREY_C, GREY_A])
        axl = VGroup(Line(to(-0.15, 0), to(1.35, 0), color=GREY_B, stroke_width=2),
                     Line(to(0, -0.15), to(0, 1.35), color=GREY_B, stroke_width=2))
        P, Q = to(1, 0), to(0, 1)
        pts = VGroup(Dot(P), Dot(Q), MathTex("(1,0)", font_size=28).next_to(P, DOWN, buff=0.12),
                     MathTex("(0,1)", font_size=28).next_to(Q, LEFT, buff=0.12))
        arc = ParametricFunction(lambda t: to(np.cos(t), np.sin(t)), t_range=[0, PI / 2], color=HI, stroke_width=5)
        seg = Line(P, Q, color=LOW, stroke_width=5)
        sT = ValueTracker(0.0)
        dA = always_redraw(lambda: Dot(to(np.cos(sT.get_value() * PI / 2), np.sin(sT.get_value() * PI / 2)),
                                       color=HI, radius=0.1))
        dS = always_redraw(lambda: Dot(to(1 - sT.get_value(), sT.get_value()), color=LOW, radius=0.1))
        d1 = MathTex(r"\omega=\sum_i f_i\,\mathrm dx_i", font_size=38).move_to([3.0, 3.1, 0])
        d2 = MathTex(r"\int_\gamma\omega=\int_a^b\sum_i f_i(\gamma(t))\,\gamma_i'(t)\,\mathrm dt", font_size=38
                     ).next_to(d1, DOWN, buff=0.3)
        rem = Tex(r"independent of the parametrisation;\\ reversed path: the sign flips", font_size=30,
                  color=GREY_B).next_to(d2, DOWN, buff=0.3)
        ex = MathTex(r"\omega=x_2\,\mathrm dx_1-x_1\,\mathrm dx_2", font_size=38).next_to(rem, DOWN, buff=0.45)
        r1 = MathTex(r"\gamma(t)=(\cos t,\sin t):\ \ \text{integrand}\ -1", font_size=32, color=HI)
        r2 = MathTex(r"\tilde\gamma(t)=(1-t,\,t):\ \ \text{integrand}\ -1", font_size=32, color=LOW)
        VGroup(r1, r2).arrange(DOWN, aligned_edge=LEFT, buff=0.25).next_to(ex, DOWN, buff=0.3)
        vA = always_redraw(lambda: MathTex(rf"\int_\gamma\omega={fmt(-sT.get_value() * PI / 2)}", font_size=36,
                                           color=HI).move_to([1.6, -3.1, 0]))
        vS = always_redraw(lambda: MathTex(rf"\int_{{\tilde\gamma}}\omega={fmt(-sT.get_value())}", font_size=36,
                                           color=LOW).move_to([4.6, -3.1, 0]))
        with self.say("A one form, Differentialform, is a sum of coefficient functions f i times d x i. To integrate "
                      "it along a path gamma, insert the path: x becomes gamma of t, and d x i becomes gamma i prime "
                      "of t, d t. The result does not depend on the parametrisation, and it flips sign when you run "
                      "the path backwards."):
            self.play(Create(axl), Create(vf), Write(d1), run_time=2)
            self.play(Write(d2), run_time=2.5)
            self.play(FadeIn(rem), run_time=self.t_left(0.8, 0.8))
        with self.say("Example: omega equals x two d x one minus x one d x two, from the point one zero to the point "
                      "zero one. Along the quarter circle, the integrand is constant minus one, so the integral is "
                      "minus pi over two. Along the straight line, it is minus one. Two paths, two values."):
            self.play(Write(ex), FadeIn(pts), run_time=1.5)
            self.play(Create(arc), Create(seg), FadeIn(r1), FadeIn(r2), run_time=1.5)
            self.add(dA, dS, vA, vS)
            self.play(sT.animate.set_value(1), run_time=self.t_left(0.9), rate_func=linear)
        self.clear_all()

        # ---- exact and closed; path independence for an exact form
        C2 = np.array([-6.4, -3.3, 0])
        u2 = 4.4
        t2 = lambda x, y: C2 + u2 * np.array([x, y, 0])
        ax2 = VGroup(Line(t2(-0.05, 0), t2(1.3, 0), color=GREY_B, stroke_width=2),
                     Line(t2(0, -0.05), t2(0, 1.3), color=GREY_B, stroke_width=2))
        levels = VGroup()
        for c in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25):
            y0 = np.sqrt(max(0.0, c / 1.28 - 1))
            levels.add(ParametricFunction(lambda y, c=c: t2(c / (y * y + 1), y), t_range=[y0, 1.28],
                                          color=BLUE_D, stroke_width=2.5, stroke_opacity=0.8))
        lvl = Tex(r"level lines of $F$", font_size=26, color=BLUE_C).next_to(t2(1.3, 1.3), DOWN, buff=0.1).shift(LEFT * 0.6)
        g1 = lambda t: (t * t, np.sin(PI * t / 2))
        p1 = ParametricFunction(lambda t: t2(*g1(t)), t_range=[0, 1], color=HI, stroke_width=5)
        p2 = Line(t2(0, 0), t2(1, 1), color=LOW, stroke_width=5)
        F = lambda x, y: x * y * y + x
        qT = ValueTracker(0.0)
        q1 = always_redraw(lambda: Dot(t2(*g1(qT.get_value())), color=HI, radius=0.1))
        q2 = always_redraw(lambda: Dot(t2(qT.get_value(), qT.get_value()), color=LOW, radius=0.1))
        e1 = MathTex(r"\omega=\mathrm dF:\ \ \int_\gamma\mathrm dF=F(\gamma(b))-F(\gamma(a))", font_size=36
                     ).move_to([3.2, 3.2, 0])
        e2 = Tex(r"exact $\Leftrightarrow$ path-independent $\Leftrightarrow$ $\oint\omega=0$ on every loop",
                 font_size=30, color=GREY_B).next_to(e1, DOWN, buff=0.25)
        e3 = MathTex(r"\text{closed:}\ \ \partial_if_j=\partial_jf_i", font_size=36).next_to(e2, DOWN, buff=0.35)
        e4 = Tex(r"exact ($C^1$) $\Rightarrow$ closed (Schwarz): \emph{not closed $\Rightarrow$ not exact}",
                 font_size=30, color=HI).next_to(e3, DOWN, buff=0.25)
        e5 = MathTex(r"x_2\,\mathrm dx_1-x_1\,\mathrm dx_2:\ \ \partial_2f_1=1\ne-1=\partial_1f_2", font_size=32,
                     color=GREY_B).next_to(e4, DOWN, buff=0.25)
        e6 = MathTex(r"\omega=(x_2^2+1)\,\mathrm dx_1+2x_1x_2\,\mathrm dx_2", font_size=34).move_to([3.2, -1.2, 0])
        e7 = MathTex(r"F=x_1x_2^2+x_1,\quad \int_\gamma\omega=F(1,1)-F(0,0)=2", font_size=34,
                     color=HI).next_to(e6, DOWN, buff=0.3)
        for m_ in (e1, e2, e3, e4, e5, e6, e7):
            fit(m_, -0.4, 6.9)
        w1 = always_redraw(lambda: MathTex(rf"F={fmt(F(*g1(qT.get_value())))}", font_size=32, color=HI
                                           ).move_to([1.6, -3.3, 0]))
        w2 = always_redraw(lambda: MathTex(rf"F={fmt(F(qT.get_value(), qT.get_value()))}", font_size=32, color=LOW
                                           ).move_to([4.4, -3.3, 0]))
        with self.say("A form is exact, exakt, if it is the differential of a function F. Then the integral is F at "
                      "the end minus F at the start: independent of the path, and zero around every loop. Exact forms "
                      "are closed, geschlossen: d i f j equals d j f i, by Schwarz. That is the first test. Not closed "
                      "means not exact, as in our example, where one is not minus one."):
            self.play(Create(ax2), Create(levels), FadeIn(lvl), Write(e1), run_time=2)
            self.play(Create(p1), Create(p2), FadeIn(e2), run_time=1.5)
            self.play(Write(e3), run_time=1.5)
            self.play(FadeIn(e4), run_time=1.2)
            self.play(FadeIn(e5), run_time=self.t_left(0.8, 0.8))
        with self.say("This form is closed, and its potential is x one x two squared plus x one. So along any path "
                      "from the origin to the point one one, the wiggly one or the straight one, the integral is two."):
            self.play(Write(e6), run_time=2)
            self.play(Write(e7), run_time=2)
            self.add(q1, q2, w1, w2)
            self.play(qT.animate.set_value(1), run_time=self.t_left(0.9), rate_func=smooth)
        self.clear_all()

        # ---- Poincare lemma on a star-shaped set
        O = np.array([-3.8, -0.4, 0])
        star = Polygon(*[O + (2.6 if k % 2 == 0 else 1.15) * np.array([np.cos(PI / 2 + k * PI / 5),
                                                                        np.sin(PI / 2 + k * PI / 5), 0])
                         for k in range(10)], color=FC, fill_color=FC, fill_opacity=0.18, stroke_width=3)
        zc = Dot(O, color=WHITE)
        zl = MathTex("z", font_size=32).next_to(O, DL, buff=0.08)
        aT = ValueTracker(0.0)
        rT = ValueTracker(0.85)
        xp = lambda: O + rT.get_value() * np.array([np.cos(PI / 2 + aT.get_value()), np.sin(PI / 2 + aT.get_value()), 0])
        ray = always_redraw(lambda: Line(O, xp(), color=HI, stroke_width=5))
        xd = always_redraw(lambda: Dot(xp(), color=HI, radius=0.1))
        xl = always_redraw(lambda: MathTex("x", font_size=32, color=HI).next_to(xp(), RIGHT, buff=0.1))
        pc = MathTex(r"F(x)=\int_0^1\sum_i f_i\big(z+t(x-z)\big)\,(x_i-z_i)\,\mathrm dt", font_size=36
                     ).move_to([3.3, 2.4, 0])
        pcl = Tex(r"closed on star-shaped $S$ $\Rightarrow$ exact on $S$\\ (Poincaré lemma)", font_size=32,
                  color=HI).next_to(pc, DOWN, buff=0.35)
        pcm = Tex(r"every ball is star-shaped:\\ closed forms are \emph{locally} exact", font_size=30,
                  color=GREY_B).next_to(pcl, DOWN, buff=0.45)
        with self.say("Does closed imply exact? On a star-shaped set, sternförmig, yes: that is the Poincaré lemma. "
                      "Integrate the form along the straight segment from the centre z to x, and you get a potential. "
                      "Every ball is star-shaped, so closed forms are always exact locally."):
            self.play(FadeIn(star), FadeIn(zc), FadeIn(zl), Write(pc), run_time=2)
            self.add(ray, xd, xl)
            self.play(FadeIn(pcl), aT.animate.set_value(PI), run_time=self.t_left(0.45))
            self.play(rT.animate.set_value(2.25), aT.animate.set_value(2 * PI), run_time=self.t_left(0.6))
            self.play(FadeIn(pcm), rT.animate.set_value(1.0), run_time=self.t_left(0.9))
        self.clear_all()

        # ---- winding form: closed, not exact; homotopy invariance
        O = np.array([-3.6, -0.5, 0])
        wf = lambda p: (lambda d, r2: np.array([-d[1], d[0], 0]) / max(r2, 0.25))(p - O, np.sum((p - O)[:2] ** 2))
        vf3 = ArrowVectorField(wf, x_range=[O[0] - 3.0, O[0] + 3.0, 0.75], y_range=[O[1] - 2.8, O[1] + 2.8, 0.75],
                               length_func=lambda n: 0.5 * np.tanh(1.5 * n), colors=[GREY_C, GREY_A])
        hole = Circle(radius=0.12, color=WHITE, fill_color=BLACK, fill_opacity=1).move_to(O)
        phT = ValueTracker(0.0)
        circ = always_redraw(lambda: Arc(radius=1.9, start_angle=0, angle=max(phT.get_value(), 0.01), arc_center=O,
                                         color=HI, stroke_width=6))
        cd = always_redraw(lambda: Dot(O + 1.9 * np.array([np.cos(phT.get_value()), np.sin(phT.get_value()), 0]),
                                       color=HI))
        val = always_redraw(lambda: MathTex(rf"\oint\omega={phT.get_value():.2f}", font_size=36, color=HI
                                            ).move_to([3.3, 0.2, 0]))
        w = MathTex(r"\omega=\frac{-x_2\,\mathrm dx_1+x_1\,\mathrm dx_2}{x_1^2+x_2^2}\ \ \text{on}\ \mathbb R^2\setminus\{0\}",
                    font_size=36).move_to([3.0, 2.7, 0])
        w2 = Tex(r"closed, but $\oint_{|x|=r}\omega=2\pi\ne0$: not exact", font_size=32).next_to(w, DOWN, buff=0.35)
        with self.say("Globally, holes matter. The winding form, minus x two d x one plus x one d x two, over x one "
                      "squared plus x two squared, is closed on the plane without the origin. Yet once around the "
                      "circle it gives two pi, not zero. So it is not exact."):
            self.play(Create(vf3), FadeIn(hole), Write(w), run_time=2)
            self.play(FadeIn(w2), run_time=1)
            self.add(circ, cd, val)
            self.play(phT.animate.set_value(TAU), run_time=self.t_left(0.9), rate_func=linear)
        sT = ValueTracker(0.0)
        A, B, R0 = 2.7, 0.9, 1.9

        def ell():
            s = sT.get_value()
            a, b = (1 - s) * A + s * R0, (1 - s) * B + s * R0
            return ParametricFunction(lambda t: O + np.array([a * np.cos(t), b * np.sin(t), 0]), t_range=[0, TAU],
                                      color=LOW, stroke_width=6)

        el = always_redraw(ell)
        h1 = Tex(r"closed $\omega$: $\oint$ unchanged under homotopy\\ in the domain; $\oint_\gamma\omega=2\pi\,n_\gamma(0)$",
                 font_size=30).move_to([3.2, -1.1, 0])
        h2 = MathTex(r"ab\int_0^{2\pi}\frac{\mathrm d\varphi}{a^2\sin^2\varphi+b^2\cos^2\varphi}=2\pi", font_size=32,
                     color=LOW).next_to(h1, DOWN, buff=0.3)
        h3 = Tex(r"simply connected: closed $\Leftrightarrow$ exact", font_size=32, color=HI).next_to(h2, DOWN, buff=0.3)
        with self.say("What survives is homotopy invariance: the integral of a closed form does not change when the "
                      "path is deformed inside the domain. An ellipse with half axes a and b deforms into the circle, "
                      "so it also gives two pi, which evaluates a hard looking real integral. On simply connected "
                      "sets, closed and exact are the same."):
            self.play(FadeOut(circ), FadeOut(cd), FadeIn(el), FadeIn(h1), run_time=1.5)
            self.play(sT.animate.set_value(1), run_time=self.t_left(0.4))
            self.play(Write(h2), sT.animate.set_value(0.0), run_time=self.t_left(0.6))
            self.play(FadeIn(h3), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        self.outro([
            (r"$\int_\gamma\mathrm dF=F(\mathrm{end})-F(\mathrm{start})$: exact $\Leftrightarrow$ path-independent",
             "An exact form integrates to F at the end minus F at the start, on every path."),
            (r"closed: $\partial_if_j=\partial_jf_i$; \ not closed $\Rightarrow$ not exact",
             "Test closedness first: not closed means not exact."),
            (r"closed $\Rightarrow$ exact on star-shaped and simply connected sets, not around a hole",
             "Closed implies exact on star-shaped and simply connected sets, but not around a hole."),
        ])


# =========================================================================== c07
class M3Ch07ComplexFunctions(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c07"
    TITLE = "Introduction to complex function theory"

    def construct(self):
        self.intro("Einführung in die Funktionentheorie",
                   "A function with a complex derivative is astonishingly rigid. From the Cauchy-Riemann equations "
                   "follow Cauchy's theorem, the integral formula, and power series.")

        # ---- holomorphy, Cauchy-Riemann; z -> z^2 keeps right angles
        hd = MathTex(r"f'(z)=\lim_{h\to0,\ h\in\mathbb C}\frac{f(z+h)-f(z)}{h}", font_size=38)
        hdl = Tex(r"exists at every point of open $U$: holomorphic", font_size=30, color=GREY_B)
        cr = MathTex(r"f=u+iv:\quad \partial_xu=\partial_yv,\quad \partial_yu=-\partial_xv", font_size=38, color=HI)
        crl = Tex(r"Cauchy--Riemann equations", font_size=28, color=GREY_B)
        ex = VGroup(MathTex(r"z^2,\ e^z:\ \checkmark", font_size=36, color=GREEN),
                    MathTex(r"\overline z:\ \partial_xu=1\ne-1=\partial_yv", font_size=36, color=RED),
                    MathTex(r"|z|^2:\ 2x=0,\ 2y=0\ \text{only at } 0", font_size=36, color=RED))
        ex.arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        col = VGroup(hd, hdl, cr, crl, ex).arrange(DOWN, aligned_edge=LEFT, buff=0.3).to_edge(LEFT, buff=0.5)
        hdl.shift(UP * 0.12)
        crl.shift(UP * 0.12)
        G = np.array([3.4, -2.6, 0])
        s = 1.1

        def gl_(a, b):
            return Line(G + s * np.array([*a, 0]), G + s * np.array([*b, 0]), stroke_width=2.5).insert_n_curves(40)

        grid = VGroup(*[gl_((x, 0.4), (x, 1.5)).set_color(FC) for x in np.linspace(0.4, 1.5, 6)],
                      *[gl_((0.4, y), (1.5, y)).set_color(UPC) for y in np.linspace(0.4, 1.5, 6)])
        zl = MathTex(r"z\mapsto z^2:\ \text{right angles stay right}", font_size=30).move_to([3.6, 3.2, 0])

        def sq(p):
            z = complex(*((p - G) / s)[:2])
            w = z * z
            return G + s * np.array([w.real, w.imag, 0]) * 0.85

        with self.say("f is holomorphic, holomorph, on an open set if the complex derivative exists at every point. "
                      "Here h may approach zero from every direction in the plane. Comparing the real and the "
                      "imaginary direction gives the Cauchy-Riemann equations: d x u equals d y v, and d y u equals "
                      "minus d x v. z squared and e to the z pass. z bar fails everywhere. The absolute value of z, "
                      "squared, satisfies them only at zero, so it is holomorphic nowhere."):
            self.play(Write(hd), FadeIn(hdl), Create(grid), FadeIn(zl), run_time=2.5)
            self.play(ApplyPointwiseFunction(sq, grid), Write(cr), FadeIn(crl), run_time=3)
            self.play(FadeIn(ex[0]), run_time=1)
            self.play(FadeIn(ex[1]), run_time=self.t_left(0.4))
            self.play(FadeIn(ex[2]), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- the workhorse: running integral of (z - z0)^n around a circle
        O = np.array([-4.4, -0.6, 0])
        Rs = 1.9
        rr = 1.5        # radius in the maths
        circle = Circle(radius=Rs, color=GREY_B, stroke_width=3).move_to(O)
        z0 = cross(O, color=POLE)
        z0l = MathTex("z_0", font_size=30).next_to(O, DL, buff=0.1)
        phT = ValueTracker(0.0)
        nT = ValueTracker(1)
        dot = always_redraw(lambda: Dot(O + Rs * np.array([np.cos(phT.get_value()), np.sin(phT.get_value()), 0]),
                                        color=HI, radius=0.1))
        P0 = np.array([2.6, -2.9, 0])
        us = 0.7
        iax = VGroup(Line(P0 + us * np.array([-2.6, 0, 0]), P0 + us * np.array([1.6, 0, 0]), color=GREY_B, stroke_width=2),
                     Line(P0 + us * np.array([0, -0.4, 0]), P0 + us * np.array([0, 6.6, 0]), color=GREY_B, stroke_width=2))
        tpi = VGroup(Line(P0 + us * np.array([-0.12, TAU, 0]), P0 + us * np.array([0.12, TAU, 0]), color=GREY_B),
                     MathTex(r"2\pi i", font_size=28).next_to(P0 + us * np.array([0.1, TAU, 0]), RIGHT, buff=0.1))
        ilab = Tex(r"running value of\\ $\int_0^\varphi(z-z_0)^n\,\mathrm dz$", font_size=28,
                   color=GREY_B).move_to([5.0, -1.6, 0])

        def J(phi, n):
            if n == -1:
                return 1j * phi
            return rr ** (n + 1) * (np.exp(1j * (n + 1) * phi) - 1) / (n + 1)

        run = always_redraw(lambda: ParametricFunction(
            lambda t: P0 + us * np.array([J(t, int(nT.get_value())).real, J(t, int(nT.get_value())).imag, 0]),
            t_range=[0, max(phT.get_value(), 0.01)], color=HI, stroke_width=5))
        nl = always_redraw(lambda: MathTex(rf"n={int(nT.get_value())}", font_size=36, color=HI).next_to(O, UP, buff=2.2))
        wh = MathTex(r"\oint_{\partial B_r(z_0)}(z-z_0)^n\,\mathrm dz=\begin{cases}2\pi i,& n=-1\\ 0,& n\ne-1\end{cases}",
                     font_size=40).move_to([3.4, 2.75, 0])
        ci = MathTex(r"\int_\gamma f(z)\,\mathrm dz=\int_a^b f(\gamma(t))\,\gamma'(t)\,\mathrm dt", font_size=34,
                     color=GREY_B).move_to([-3.6, 3.3, 0])
        fit(wh, -0.1, 6.9)
        fit(ci, -6.9, -0.3)
        with self.say("Complex curve integrals work as before: insert the path, f of gamma of t, times gamma prime of t. "
                      "The one integral to know by heart: around a circle, z minus z zero to the n gives zero for every "
                      "integer n except minus one, where it gives two pi i. Watch the running integral. For n equal to "
                      "one it loops back to zero. For n equal to minus one it climbs straight up to two pi i."):
            self.play(Create(circle), FadeIn(z0), FadeIn(z0l), Write(ci), run_time=2)
            self.play(Write(wh), Create(iax), FadeIn(tpi), FadeIn(ilab), run_time=2.5)
            self.add(run, dot, nl)
            self.play(phT.animate.set_value(TAU), run_time=self.t_left(0.45), rate_func=linear)
            self.remove(run)
            phT.set_value(0)
            nT.set_value(-1)
            self.add(run)
            self.play(phT.animate.set_value(TAU), run_time=self.t_left(0.9), rate_func=linear)
        self.clear_all()

        # ---- Cauchy's integral theorem: deform freely where f is holomorphic
        axes, to = plane([-3.0, -0.6, 0], 1.0, (-3.8 + 0j, 3.8 + 0j), (-3.0, 3.0))
        sg = 0.3 + 0.2j
        reg = Circle(radius=3.0, stroke_width=0, fill_color=FC, fill_opacity=0.12).move_to(to(0))
        regl = Tex(r"$f$ holomorphic", font_size=28, color=FC).move_to(to(-2.3 + 2.6j))
        sing = cross(to(sg))
        b1 = blob(to, sg, 1.9, 0.35)
        small = ParametricFunction(lambda t: to(sg + 0.7 * np.exp(1j * t)), t_range=[0, TAU], color=HI, stroke_width=4)
        b2 = blob(to, -1.6 - 1.4j, 0.7, 0.12, 1.0).set_color(LOW)
        pt = Dot(to(-1.6 - 1.4j), color=LOW, radius=0.05)
        c0 = MathTex(r"f\,\mathrm dz\ \text{closed}\iff\text{Cauchy--Riemann}", font_size=34).move_to([3.6, 2.6, 0])
        t1 = Tex(r"homotopic paths: same integral", font_size=32).next_to(c0, DOWN, buff=0.45)
        t2 = Tex(r"null-homotopic loop: $\oint_\gamma f\,\mathrm dz=0$", font_size=32).next_to(t1, DOWN, buff=0.4)
        t3 = Tex(r"simply connected $U$: antiderivative $F'=f$", font_size=32).next_to(t2, DOWN, buff=0.4)
        t4 = Tex(r"$\oint\frac{\mathrm dz}{z-z_0}=2\pi i$: the loop\\ cannot be pulled past $z_0$", font_size=30,
                 color=GREY_B).next_to(t3, DOWN, buff=0.4)
        hdr = Tex(r"Cauchy's integral theorem", font_size=34, color=HI).to_edge(UP, buff=0.2).shift(LEFT * 3)
        for m_ in (c0, t1, t2, t3, t4):
            fit(m_, 0.4, 6.9)
        with self.say("Cauchy-Riemann says exactly that f d z is a closed form. So the homotopy invariance of the "
                      "previous chapter becomes Cauchy's integral theorem, Cauchyscher Integralsatz. Integrals of a "
                      "holomorphic function do not change when the path is deformed inside the domain; a loop that "
                      "contracts to a point gives zero; and on simply connected sets, f has an antiderivative. The "
                      "circle around z zero cannot be contracted past z zero, which is why it gives two pi i."):
            self.play(FadeIn(hdr), FadeIn(reg), FadeIn(regl), Create(axes), FadeIn(sing), Write(c0), run_time=2)
            self.play(Create(b1), FadeIn(t1), run_time=1.5)
            self.play(Transform(b1, small), run_time=2.5)
            self.play(Create(b2), FadeIn(t2), run_time=1.5)
            self.play(Transform(b2, pt), run_time=2)
            self.play(FadeIn(t3), run_time=self.t_left(0.5))
            self.play(FadeIn(t4), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- Cauchy's integral formula, with an exam-type example
        O = np.array([-3.6, -0.3, 0])
        R = 2.3
        disc = Circle(radius=R, color=HI, stroke_width=5, fill_color=FC, fill_opacity=0.12).move_to(O)
        zz = O + np.array([0.6, 0.5, 0])
        zd = Dot(zz, color=WHITE)
        zl = MathTex("z", font_size=34).next_to(zd, DR, buff=0.05)
        al = MathTex(r"\partial B_r(a)", font_size=32, color=HI).next_to(disc, UP, buff=0.1)
        tT = ValueTracker(0.3)
        xi = always_redraw(lambda: Dot(O + R * np.array([np.cos(tT.get_value()), np.sin(tT.get_value()), 0]), color=UPC))
        ln = always_redraw(lambda: DashedLine(zz, O + R * np.array([np.cos(tT.get_value()), np.sin(tT.get_value()), 0]),
                                              color=UPC))
        xl = always_redraw(lambda: MathTex(r"\xi", font_size=32, color=UPC).move_to(
            O + (R + 0.35) * np.array([np.cos(tT.get_value()), np.sin(tT.get_value()), 0])))
        cf = MathTex(r"f(z)=\frac1{2\pi i}\oint_{\partial B_r(a)}\frac{f(\xi)}{\xi-z}\,\mathrm d\xi", font_size=38
                     ).move_to([3.4, 2.7, 0])
        cfl = Tex(r"$\overline B_r(a)\subset U$, $\ z\in B_r(a)$", font_size=28, color=GREY_B).next_to(cf, DOWN, buff=0.2)
        cfd = MathTex(r"f^{(k)}(z)=\frac{k!}{2\pi i}\oint\frac{f(\xi)}{(\xi-z)^{k+1}}\,\mathrm d\xi", font_size=36
                      ).next_to(cfl, DOWN, buff=0.35)
        exm = MathTex(r"\oint_{|z|=2}\frac{e^{2z}}{(z-1)^3}\,\mathrm dz=\frac{2\pi i}{2!}\,\big(e^{2z}\big)''\Big|_{z=1}"
                      r"=4\pi i\,e^2", font_size=34, color=HI).move_to([3.0, -1.8, 0])
        for m_ in (cf, cfl, cfd, exm):
            fit(m_, -0.6, 6.9)
        with self.say("From it follows Cauchy's integral formula. If the closed disc lies in the domain, f at any inner "
                      "point z is one over two pi i times the integral of f of xi over xi minus z. The derivatives "
                      "follow: k factorial over two pi i, with xi minus z to the k plus one. Read backwards, it "
                      "computes integrals. Around the circle of radius two, e to the two z over z minus one cubed "
                      "gives two pi i over two factorial, times four e squared: four pi i e squared."):
            self.play(FadeIn(disc), FadeIn(al), FadeIn(zd), FadeIn(zl), run_time=1)
            self.add(ln, xi, xl)
            self.play(Write(cf), FadeIn(cfl), tT.animate.set_value(0.3 + PI), run_time=3, rate_func=linear)
            self.play(Write(cfd), tT.animate.set_value(0.3 + 2 * PI), run_time=self.t_left(0.4), rate_func=linear)
            self.play(Write(exm), tT.animate.set_value(0.3 + 4 * PI), run_time=self.t_left(0.9), rate_func=linear)
        self.clear_all()

        # ---- power series: radius = distance to the nearest singularity; identity theorem
        axes, to = plane([-3.2, -0.4, 0], 1.6, (-2.3 + 0j, 2.6 + 0j), (-2.1, 2.1))
        poles = VGroup(cross(to(1j)), cross(to(-1j)))
        pl = VGroup(MathTex("i", font_size=32).next_to(to(1j), LEFT, buff=0.15),
                    MathTex("-i", font_size=32).next_to(to(-1j), LEFT, buff=0.15))
        rT = ValueTracker(0.15)
        disc = always_redraw(lambda: Circle(radius=1.6 * rT.get_value(), color=HI, stroke_width=4, fill_color=HI,
                                            fill_opacity=0.15).move_to(to(0)))
        d2 = DashedVMobject(Circle(radius=1.6 * np.sqrt(2), color=LOW, stroke_width=4).move_to(to(1)), num_dashes=40)
        d2l = MathTex(r"\rho=\sqrt2", font_size=30, color=LOW).move_to(to(1 + 1.55j)).shift(RIGHT * 0.6)
        seg = Line(to(-1), to(1), color=UPC, stroke_width=8)
        ps = MathTex(r"\frac1{1+z^2}=\sum_{n=0}^\infty(-1)^nz^{2n},\quad |z|<1", font_size=36).move_to([3.6, 2.6, 0])
        an = MathTex(r"a_n=\frac{f^{(n)}(a)}{n!}=\frac1{2\pi i}\oint\frac{f(\xi)}{(\xi-a)^{n+1}}\,\mathrm d\xi",
                     font_size=32).next_to(ps, DOWN, buff=0.35)
        rad = Tex(r"radius of convergence $=$ distance\\ to the nearest singularity", font_size=30,
                  color=HI).next_to(an, DOWN, buff=0.35)
        idt = Tex(r"identity theorem: $f=g$ on a set with an\\ accumulation point in connected $U$\\ "
                  r"$\Rightarrow f=g$ on all of $U$", font_size=28, color=GREY_B).next_to(rad, DOWN, buff=0.4)
        for m_ in (ps, an, rad, idt):
            fit(m_, 0.3, 6.9)
        with self.say("So holomorphic functions are power series, with radius of convergence equal to the distance to "
                      "the nearest singularity. One over one plus z squared has poles at plus and minus i, so its series "
                      "around zero stops at radius one, even on the real line. Around one, the radius is root two. And "
                      "by the identity theorem, two holomorphic functions on a connected set that agree on a set with "
                      "an accumulation point agree everywhere."):
            self.play(Create(axes), FadeIn(poles), FadeIn(pl), Write(an), run_time=2)
            self.add(disc)
            self.play(rT.animate.set_value(1.0), FadeIn(rad), run_time=self.t_left(0.25),
                      rate_func=rate_functions.ease_out_sine)
            self.play(Write(ps), Create(seg), run_time=2)
            self.play(Create(d2), FadeIn(d2l), run_time=self.t_left(0.35))
            self.play(FadeIn(idt), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        self.outro([
            (r"holomorphic $\Leftrightarrow$ Cauchy--Riemann on an open set: $\partial_xu=\partial_yv,\ \partial_yu=-\partial_xv$",
             "Holomorphic means the Cauchy-Riemann equations hold on an open set."),
            (r"$\oint(z-z_0)^n\,\mathrm dz=2\pi i\,\delta_{n,-1}$; deform freely where $f$ is holomorphic",
             "Know the circle integral by heart, and deform contours freely where f is holomorphic."),
            (r"$\oint\frac{g(z)}{(z-z_0)^{k+1}}\,\mathrm dz=\frac{2\pi i}{k!}\,g^{(k)}(z_0)$ for $z_0$ inside",
             "Read backwards, Cauchy's formula turns contour integrals into derivatives."),
        ])


# =========================================================================== c08
class M3Ch08Residues(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c08"
    TITLE = "Isolated singularities and the residue theorem"

    def construct(self):
        self.intro("Isolierte Singularitäten und Residuensatz",
                   "Where a function stops being holomorphic, the Laurent series takes over. One of its "
                   "coefficients, the residue, is all that a closed contour integral sees.")

        # ---- classification, seen along the real axis
        f1 = lambda x: abs(np.sinc(x / PI))
        f2 = lambda x: abs(np.expm1(x) / x ** 3)
        f3 = lambda x: np.exp(1 / x)
        xc2 = brentq(lambda x: f2(x) - 5.5, 0.2, 1.0)
        xm2 = -brentq(lambda x: f2(-x) - 5.5, 0.2, 1.0)
        xc3 = 1 / np.log(5.5)
        panels = []
        for k, cx in enumerate((-4.7, 0.0, 4.7)):
            a = ax_plain([-1, 1, 1], [0, 6, 1], 3.6, 3.0).move_to([cx, -1.3, 0])
            a.add(MathTex("0", font_size=24).next_to(a.c2p(0, 0), DOWN, buff=0.1))
            panels.append(a)
        g1 = panels[0].plot(f1, x_range=[-1, 1, 0.01], color=GREEN, stroke_width=4)
        g1d = Dot(panels[0].c2p(0, 1), color=GREEN)
        g2 = VGroup(panels[1].plot(f2, x_range=[-1, xm2, 0.005], color=UPC, stroke_width=4),
                    panels[1].plot(f2, x_range=[xc2, 1, 0.005], color=UPC, stroke_width=4))
        g3 = VGroup(panels[2].plot(f3, x_range=[-1, -0.01, 0.005], color=RED, stroke_width=4),
                    panels[2].plot(f3, x_range=[xc3, 1, 0.005], color=RED, stroke_width=4))
        heads = VGroup(MathTex(r"\frac{\sin z}{z}", font_size=38, color=GREEN),
                       MathTex(r"\frac{e^z-1}{z^3}", font_size=38, color=UPC),
                       MathTex(r"e^{1/z}", font_size=38, color=RED))
        types = VGroup(Tex(r"bounded: \emph{removable}", font_size=30, color=GREEN),
                       Tex(r"$|f|\to\infty$: \emph{pole}, order 2", font_size=30, color=UPC),
                       Tex(r"neither: \emph{essential}", font_size=30, color=RED))
        for h, t, a in zip(heads, types, panels):
            h.next_to(a, UP, buff=0.2)
            t.next_to(a, DOWN, buff=0.35)
        top = Tex(r"$f$ holomorphic on a punctured disc around $s$; $\ |f(x)|$ along the real axis near $s=0$",
                  font_size=30, color=GREY_B).to_edge(UP, buff=0.35)
        crit = MathTex(r"\text{pole of order }k:\ f(z)=\frac{g(z)}{(z-s)^k},\ g(s)\ne0", font_size=32
                       ).next_to(top, DOWN, buff=0.25)
        with self.say("Let f be holomorphic on a punctured disc around s. The singularity is removable, hebbar, if f "
                      "stays bounded: sine z over z tends to one. It is a pole of order k, Pol, if f is g over z minus s "
                      "to the k, with g of s not zero. Then f blows up, like e to the z minus one, over z cubed: a pole "
                      "of order two. Otherwise it is essential, wesentlich: e to the one over z tends to infinity from "
                      "the right, and to zero from the left."):
            self.play(FadeIn(top), *[Create(a) for a in panels], run_time=1.5)
            self.play(Create(g1), FadeIn(g1d), FadeIn(heads[0]), run_time=1.5)
            self.play(FadeIn(types[0]), run_time=self.t_left(0.2))
            self.play(Write(crit), Create(g2), FadeIn(heads[1]), run_time=2)
            self.play(FadeIn(types[1]), run_time=self.t_left(0.35))
            self.play(Create(g3), FadeIn(heads[2]), run_time=2)
            self.play(FadeIn(types[2]), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- Laurent series on the annuli of 1/((z-1)(z-3))
        u = 0.72
        axes, to = plane([-4.1, -0.4, 0], u, (-3.8 + 0j, 3.8 + 0j), (-3.8, 3.8))
        r1 = Circle(radius=u, stroke_width=0, fill_color=GREEN, fill_opacity=0.35).move_to(to(0))
        r2 = Annulus(inner_radius=u, outer_radius=3 * u, stroke_width=0, fill_color=FC, fill_opacity=0.35).move_to(to(0))
        r3 = Annulus(inner_radius=3 * u, outer_radius=3.75 * u, stroke_width=0, fill_color=UPC,
                     fill_opacity=0.35).move_to(to(0))
        rim = VGroup(DashedVMobject(Circle(radius=u).move_to(to(0)), num_dashes=20),
                     DashedVMobject(Circle(radius=3 * u).move_to(to(0)), num_dashes=50)).set_stroke(GREY_B, 2)
        ps = VGroup(Dot(to(1), color=POLE, radius=0.09), Dot(to(3), color=POLE, radius=0.09),
                    MathTex("1", font_size=28).next_to(to(1), DOWN, buff=0.12),
                    MathTex("3", font_size=28).next_to(to(3), DR, buff=0.08))
        r4 = Circle(radius=2 * u, stroke_width=0, fill_color=RED, fill_opacity=0.3).move_to(to(1))
        hd = MathTex(r"f(z)=\frac1{(z-1)(z-3)}=\frac12\Big(\frac1{z-3}-\frac1{z-1}\Big)", font_size=36
                     ).move_to([3.0, 3.1, 0])
        rows = VGroup(
            MathTex(r"|z|<1:\ \ \sum_{n\ge0}\tfrac12\big(1-3^{-n-1}\big)z^n", font_size=32, color=GREEN),
            MathTex(r"1<|z|<3:\ \ -\sum_{n\ge0}\frac{z^n}{2\cdot3^{n+1}}-\sum_{n\ge1}\frac1{2z^n}", font_size=32,
                    color=FC),
            MathTex(r"|z|>3:\ \ \frac1{z^2}+\frac4{z^3}+\frac{13}{z^4}+\dots", font_size=32, color=UPC),
            MathTex(r"0<|z-1|<2:\ \ -\frac1{2(z-1)}-\frac14-\frac{z-1}8-\dots", font_size=32, color=RED),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32).next_to(hd, DOWN, buff=0.4)
        note = Tex(r"type of $s$: read the principal part (\emph{Hauptteil})\\ on the punctured disc around $s$ only",
                   font_size=28, color=HI).next_to(rows, DOWN, buff=0.35)
        for m_ in (hd, rows, note):
            fit(m_, -0.6, 6.9)
        with self.say("Around a singularity, f has a Laurent series, Laurent-Reihe, with negative powers too. It "
                      "converges on an annulus, and on each annulus it is unique. For rational functions: partial "
                      "fractions, then the geometric series in the right direction. One over z minus one, times z minus "
                      "three. Inside the unit circle: a power series. Between one and three: negative powers from the "
                      "pole at one. Beyond three: only negative powers."):
            self.play(Create(axes), FadeIn(rim), FadeIn(ps), Write(hd), run_time=2)
            self.play(FadeIn(r1), FadeIn(rows[0]), run_time=self.t_left(0.35))
            self.play(FadeOut(r1), FadeIn(r2), FadeIn(rows[1]), run_time=self.t_left(0.5))
            self.play(FadeOut(r2), FadeIn(r3), FadeIn(rows[2]), run_time=self.t_left(0.9))
        with self.say("Careful: the type of a singularity is read only on the punctured disc around it. Around one, the "
                      "principal part, Hauptteil, has a single term, minus one half over z minus one: a simple pole."):
            self.play(FadeOut(r3), FadeIn(r4), FadeIn(rows[3]), run_time=2)
            self.play(FadeIn(note), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- residues
        rd = MathTex(r"\operatorname{Res}_sf=\frac1{2\pi i}\oint_{\partial B_\rho(s)}f(z)\,\mathrm dz=a_{-1}",
                     font_size=46).to_edge(UP, buff=0.5)
        lt = MathTex(r"\oint\sum_n a_n(z-s)^n\,\mathrm dz=\sum_n a_n\cdot2\pi i\,\delta_{n,-1}", font_size=36,
                     color=GREY_B).next_to(rd, DOWN, buff=0.35)
        rules = VGroup(
            MathTex(r"\text{simple pole:}\ \ \lim_{z\to s}(z-s)f(z)\ \ \text{or}\ \ \frac{g(s)}{h'(s)}", font_size=36),
            MathTex(r"\text{pole of order } k:\ \ \frac{1}{(k-1)!}\frac{\mathrm d^{k-1}}{\mathrm dz^{k-1}}"
                    r"\Big[(z-s)^kf(z)\Big]_{z=s}", font_size=36),
            MathTex(r"\text{essential: read } a_{-1}\text{ off the Laurent series}", font_size=36),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).next_to(lt, DOWN, buff=0.5)
        exs = MathTex(r"\operatorname{Res}_i\frac1{1+z^2}=\frac1{2i},\qquad \operatorname{Res}_0\frac{e^z}{z^3}=\frac12",
                      font_size=34, color=HI).next_to(rules, DOWN, buff=0.45)
        with self.say("Integrate the Laurent series around the singularity. By the circle integral, only a minus one "
                      "survives: the residue, Residuum. At a simple pole it is the limit of z minus s times f, or g over "
                      "h prime. At a pole of order k, differentiate z minus s to the k times f, k minus one times, and "
                      "divide by k minus one factorial."):
            self.play(Write(rd), run_time=2.5)
            self.play(FadeIn(lt), run_time=1.5)
            for r in rules:
                self.play(FadeIn(r, shift=UP * 0.2), run_time=1.0)
                self.wait(self.t_left(0.25))
            self.play(FadeIn(exs), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- residue theorem with a worked example
        u = 1.25
        axes, to = plane([-3.7, -0.4, 0], u, (-2.6 + 0j, 2.6 + 0j), (-2.6, 2.6))
        p0, p1 = cross(to(0)), cross(to(1))
        pl = VGroup(MathTex("0", font_size=28).next_to(to(0), DL, buff=0.1),
                    MathTex("1", font_size=28).next_to(to(1), DR, buff=0.1))
        big = Circle(radius=2 * u, color=HI, stroke_width=5).move_to(to(0))
        bigl = MathTex(r"|z|=2", font_size=30, color=HI).next_to(to(1.45 + 1.45j), UR, buff=0.05)
        smalls = VGroup(Circle(radius=0.4, color=HI, stroke_width=5).move_to(to(0)),
                        Circle(radius=0.4, color=HI, stroke_width=5).move_to(to(1)))
        half = Circle(radius=0.5 * u, color=LOW, stroke_width=5).move_to(to(0))
        halfl = MathTex(r"|z|=\tfrac12", font_size=30, color=LOW).next_to(to(-0.4 - 0.4j), DL, buff=0.05)
        rt = MathTex(r"\oint_\gamma f\,\mathrm dz=2\pi i\sum_{s}n_\gamma(s)\,\operatorname{Res}_sf", font_size=40,
                     color=HI).move_to([3.4, 2.9, 0])
        rtl = Tex(r"$\gamma$ closed, null-homotopic in $U$, avoiding the singularities", font_size=28,
                  color=GREY_B).next_to(rt, DOWN, buff=0.25)
        ex1 = MathTex(r"f(z)=\frac{e^z}{z^2(z-1)}", font_size=38).next_to(rtl, DOWN, buff=0.45)
        ex2 = MathTex(r"\operatorname{Res}_1f=\frac{e^1}{1^2}=e", font_size=34).next_to(ex1, DOWN, buff=0.3)
        ex3 = MathTex(r"\operatorname{Res}_0f=\frac{\mathrm d}{\mathrm dz}\frac{e^z}{z-1}\Big|_0=-2", font_size=34
                      ).next_to(ex2, DOWN, buff=0.25)
        ex4 = MathTex(r"\oint_{|z|=2}f\,\mathrm dz=2\pi i\,(e-2)", font_size=36, color=HI).next_to(ex3, DOWN, buff=0.35)
        ex5 = MathTex(r"\oint_{|z|=1/2}f\,\mathrm dz=-4\pi i", font_size=36, color=LOW).next_to(ex4, DOWN, buff=0.25)
        for m_ in (rt, rtl, ex1, ex2, ex3, ex4, ex5):
            fit(m_, 0.1, 6.9)
        with self.say("The residue theorem, Residuensatz. For a closed path that is null-homotopic in the domain and "
                      "avoids the singularities, the integral is two pi i times the sum of the residues, each weighted "
                      "by its winding number. Shrink the contour onto small circles around the poles inside."):
            self.play(Create(axes), FadeIn(p0), FadeIn(p1), FadeIn(pl), Write(rt), FadeIn(rtl), run_time=2.5)
            self.play(Create(big), FadeIn(bigl), run_time=1.5)
            self.play(ReplacementTransform(big.copy(), smalls), run_time=self.t_left(0.8, 0.8))
        with self.say("Example: e to the z, over z squared times z minus one. The simple pole at one has residue e. The "
                      "double pole at zero has residue minus two. Around the circle of radius two, the integral is two "
                      "pi i times e minus two. Around the circle of radius one half, only zero is inside: minus four "
                      "pi i."):
            self.play(Write(ex1), FadeOut(smalls), run_time=1.5)
            self.play(FadeIn(ex2), Indicate(p1, color=HI), run_time=self.t_left(0.25))
            self.play(FadeIn(ex3), Indicate(p0, color=HI), run_time=self.t_left(0.35))
            self.play(Write(ex4), run_time=self.t_left(0.45))
            self.play(Create(half), FadeIn(halfl), Write(ex5), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        self.outro([
            (r"removable / pole / essential: no / finitely many / infinitely many negative powers",
             "Classify a singularity by the principal part of its Laurent series on the punctured disc."),
            (r"$\operatorname{Res}_sf=a_{-1}$: $\ \lim(z-s)f$, $\ g(s)/h'(s)$, or the order-$k$ formula",
             "Compute residues with the cheapest formula: the limit, g over h prime, or the derivative formula."),
            (r"$\oint_\gamma f\,\mathrm dz=2\pi i\sum_s n_\gamma(s)\operatorname{Res}_sf$",
             "A closed contour integral is two pi i times the residues inside."),
        ])


# =========================================================================== c09
class M3Ch09RealIntegrals(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c09"
    TITLE = "Evaluating real integrals with residues"

    def construct(self):
        self.intro("Berechnung reeller Integrale mit dem Residuensatz",
                   "Many real integrals that resist every substitution become a finite sum of residues. Continue "
                   "the integrand into the complex plane, close the path, and prove that the added piece does not "
                   "matter.")

        # ---- type 1: full period, z = e^{i phi}
        u = 1.15
        axes, to = plane([-4.9, -0.2, 0], u, (-1.6 + 0j, 2.5 + 0j), (-1.6, 1.6))
        uc = Circle(radius=u, color=GREY_B, stroke_width=3).move_to(to(0))
        pin, pout = cross(to(0.5)), cross(to(2), color=GREY_B)
        pinl = MathTex(r"\tfrac12", font_size=28, color=POLE).next_to(to(0.5), UP, buff=0.15)
        poutl = MathTex("2", font_size=28, color=GREY_B).next_to(to(2), UP, buff=0.15)
        phT = ValueTracker(0.0)
        zd = always_redraw(lambda: Dot(to(np.exp(1j * phT.get_value())), color=HI, radius=0.1))
        zdl = always_redraw(lambda: MathTex(r"e^{i\varphi}", font_size=28, color=HI).move_to(
            to(1.45 * np.exp(1j * phT.get_value()))))
        ax = ax_plain([0, TAU, PI], [0, 1.1, 0.5], 6.2, 2.4).move_to([3.2, -2.2, 0])
        g = lambda p: 1 / (5 - 4 * np.cos(p))
        gr = ax.plot(g, x_range=[0, TAU, 0.01], color=FC, stroke_width=4)
        xl = VGroup(MathTex(r"\pi", font_size=26).next_to(ax.c2p(PI, 0), DOWN, buff=0.1),
                    MathTex(r"2\pi", font_size=26).next_to(ax.c2p(TAU, 0), DOWN, buff=0.1),
                    MathTex(r"\varphi", font_size=28).next_to(ax.c2p(TAU, 0), RIGHT, buff=0.15))
        area = always_redraw(lambda: ax.get_area(gr, x_range=[0, max(phT.get_value(), 0.001)], color=FC, opacity=0.4))
        al = always_redraw(lambda: MathTex(
            rf"\int_0^\varphi={integrate_g(phT.get_value()):.3f}", font_size=30, color=FC).move_to(ax.c2p(4.9, 0.85)))
        s1 = MathTex(r"z=e^{i\varphi}:\ \ \cos\varphi=\tfrac12\big(z+\tfrac1z\big),\ \ \mathrm d\varphi=\frac{\mathrm dz}{iz}",
                     font_size=34).move_to([2.6, 3.2, 0])
        s2 = MathTex(r"\int_0^{2\pi}\frac{\mathrm d\varphi}{5-4\cos\varphi}=\oint_{|z|=1}\frac{i\,\mathrm dz}{(2z-1)(z-2)}",
                     font_size=34).next_to(s1, DOWN, buff=0.35)
        s3 = MathTex(r"=2\pi i\operatorname{Res}_{1/2}=2\pi i\cdot\big(-\tfrac i3\big)=\frac{2\pi}3\approx2.094",
                     font_size=34, color=HI).next_to(s2, DOWN, buff=0.3)
        for m_ in (s1, s2, s3):
            fit(m_, -1.3, 6.9)
        with self.say("Type one: a rational function of cosine and sine, over a full period. Substitute z equals e to "
                      "the i phi. Cosine phi is one half of z plus one over z, and d phi is d z over i z. The integral "
                      "becomes a contour integral around the unit circle, with no arc to estimate. Example: d phi over "
                      "five minus four cosine phi. The new integrand is i over two z minus one, times z minus two. Only "
                      "the pole at one half lies inside, with residue minus i over three. So the integral is two pi "
                      "over three."):
            self.play(Create(axes), Create(uc), Write(s1), run_time=2)
            self.play(Create(ax), Create(gr), FadeIn(xl), run_time=1.5)
            self.add(area, al, zd, zdl)
            self.play(phT.animate.set_value(TAU), Write(s2), run_time=self.t_left(0.5), rate_func=linear)
            self.play(FadeIn(pin), FadeIn(pinl), FadeIn(pout), FadeIn(poutl), run_time=1.5)
            self.play(Write(s3), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- type 2: rational function over R, semicircle and arc estimate
        u = 0.55
        axes, to = plane([-3.2, -2.4, 0], u, (-6.6 + 0j, 6.6 + 0j), (-2.6, 6.4))
        crs = VGroup(*[cross(to(z), s=0.1) for z in (1j, 2j)], *[cross(to(z), color=GREY_B, s=0.1) for z in (-1j, -2j)])
        crl = VGroup(MathTex("i", font_size=26).next_to(to(1j), RIGHT, buff=0.12),
                     MathTex("2i", font_size=26).next_to(to(2j), RIGHT, buff=0.12))
        RT = ValueTracker(3.0)

        def contour():
            R = RT.get_value()
            return VGroup(Line(to(-R), to(R), color=HI, stroke_width=5),
                          Arc(radius=u * R, start_angle=0, angle=PI, arc_center=to(0), color=UPC, stroke_width=5))

        cont = always_redraw(contour)
        Rl = always_redraw(lambda: MathTex("R", font_size=30, color=UPC).next_to(to(RT.get_value() * np.exp(0.75j)), UR,
                                                                                    buff=0.06))
        top = Tex(r"$\int_{\mathbb R}\frac{p}{q}\,\mathrm dx$: no real pole, $\deg q\ge\deg p+2$; close in the upper half-plane",
                  font_size=30, color=GREY_B).to_edge(UP, buff=0.3)
        ex = MathTex(r"\int_{-\infty}^{\infty}\frac{x^2}{(x^2+1)(x^2+4)}\,\mathrm dx", font_size=36).move_to([3.6, 2.2, 0])
        bnd = always_redraw(lambda: MathTex(
            rf"\Big|\int_{{\text{{arc}}}}\Big|\le\pi R\cdot\frac4{{R^2}}=\frac{{4\pi}}R={4 * PI / RT.get_value():.2f}",
            font_size=34, color=UPC).move_to([3.6, 0.9, 0]))
        bl = Tex(r"$|z^2+a^2|\ge R^2-a^2$ on $|z|=R$", font_size=28, color=GREY_B).move_to([3.6, -0.05, 0])
        res = MathTex(r"\operatorname{Res}_i=\frac i6,\qquad\operatorname{Res}_{2i}=-\frac i3", font_size=34
                      ).move_to([3.6, -1.1, 0])
        tot = MathTex(r"I=2\pi i\Big(\frac i6-\frac i3\Big)=\frac\pi3", font_size=38, color=HI).move_to([3.6, -2.3, 0])
        fit(top, -6.9, 6.9)
        with self.say("Type two: an integral over the whole real line of a function that decays faster than one over x, "
                      "like a rational function whose denominator has degree at least two more than the numerator, "
                      "with no real poles. Close with a semicircle of radius R in the upper half plane. The marks are in "
                      "the arc estimate: length pi R, times the maximum, here at most four over R squared, gives four pi "
                      "over R, which tends to zero."):
            self.play(FadeIn(top), Create(axes), FadeIn(crs), FadeIn(crl), Write(ex), run_time=2)
            self.add(cont, Rl)
            self.play(FadeIn(bl), run_time=1)
            self.add(bnd)
            self.play(RT.animate.set_value(6.0), run_time=self.t_left(0.9), rate_func=linear)
        with self.say("What remains is two pi i times the residues in the upper half plane: i over six at i, minus i "
                      "over three at two i. The integral is pi over three."):
            self.play(Write(res), run_time=self.t_left(0.5))
            self.play(Write(tot), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- type 3: Fourier integrals, where e^{i omega z} decays
        u = 0.75
        axes, to = plane([-3.6, -0.4, 0], u, (-3.8 + 0j, 3.8 + 0j), (-3.8, 3.8))
        wT = ValueTracker(1.0)

        def stripes():
            g = VGroup()
            w = wT.get_value()
            for j in range(30):
                y0 = -3.75 + j * 0.25
                yc = y0 + 0.125
                op = 0.45 * (1 - np.exp(-max(0.0, w * yc)))
                if op > 0.01:
                    g.add(Rectangle(width=7.5 * u, height=0.25 * u, stroke_width=0, fill_color=LOW,
                                    fill_opacity=op).move_to(to(1j * yc)))
            return g

        st = always_redraw(stripes)
        arc = always_redraw(lambda: Arc(radius=3.5 * u, start_angle=0, angle=PI if wT.get_value() >= 0 else -PI,
                                        arc_center=to(0), color=UPC, stroke_width=5))
        line = Line(to(-3.5), to(3.5), color=HI, stroke_width=5)
        crs = VGroup(cross(to(1j)), cross(to(-1j)))
        wl = always_redraw(lambda: MathTex(rf"\omega={wT.get_value():+.2f}", font_size=34, color=LOW
                                           ).move_to(to(-2.6 + 3.3j)))
        decl = Tex(r"shaded: $|e^{i\omega z}|$ small", font_size=26, color=LOW).move_to(to(2.2 - 3.4j))
        f1 = MathTex(r"|e^{i\omega z}|=e^{-\omega y}", font_size=40).move_to([3.4, 3.0, 0])
        f2 = Tex(r"$\omega>0$: close in $\mathbb H^+$; \ $\omega<0$: close in $\mathbb H^-$", font_size=30
                 ).next_to(f1, DOWN, buff=0.3)
        f3 = MathTex(r"\text{Jordan:}\ \Big|\int_{\text{arc}}f\,e^{i\omega z}\,\mathrm dz\Big|\le\frac\pi{|\omega|}"
                     r"\max_{\text{arc}}|f|", font_size=32).next_to(f2, DOWN, buff=0.35)
        f4 = MathTex(r"\int_{\mathbb R}\frac{\cos x}{1+x^2}\,\mathrm dx=\operatorname{Re}\,2\pi i\operatorname{Res}_i"
                     r"\frac{e^{iz}}{1+z^2}=\frac\pi e", font_size=32, color=HI).next_to(f3, DOWN, buff=0.4)
        f5 = Tex(r"never continue $\cos\omega z$: it grows in both half-planes", font_size=30,
                 color=RED_B).next_to(f4, DOWN, buff=0.4)
        for m_ in (f1, f2, f3, f4, f5):
            fit(m_, 0.0, 6.9)
        with self.say("Type three: Fourier integrals, f of x times e to the i omega x. The exponential has modulus e to "
                      "the minus omega y. So for positive omega, close in the upper half plane; for negative omega, in "
                      "the lower one. Jordan's lemma bounds the arc by pi over omega times the maximum of f, so any decay "
                      "of f is enough. Example: cosine x over one plus x squared gives pi over e. Never continue the "
                      "cosine itself: it grows in both half planes."):
            self.play(Create(axes), Create(line), FadeIn(crs), Write(f1), run_time=1.5)
            self.add(st, arc, wl)
            self.play(FadeIn(decl), FadeIn(f2), run_time=1.5)
            self.play(wT.animate.set_value(-1.0), run_time=3)
            self.play(wT.animate.set_value(1.0), Write(f3), run_time=2.5)
            self.play(Write(f4), run_time=self.t_left(0.6))
            self.play(FadeIn(f5), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- type 4: a pole on the axis, principal value
        u = 1.0
        axes, to = plane([-3.6, -1.9, 0], u, (-3.6 + 0j, 3.6 + 0j), (-0.6, 3.4))
        rT = ValueTracker(0.9)
        Rb = 3.0

        def ind():
            r = rT.get_value()
            return VGroup(Line(to(-Rb), to(-r), color=HI, stroke_width=5),
                          Arc(radius=u * r, start_angle=PI, angle=-PI, arc_center=to(0), color=LOW, stroke_width=5),
                          Line(to(r), to(Rb), color=HI, stroke_width=5),
                          Arc(radius=u * Rb, start_angle=0, angle=PI, arc_center=to(0), color=UPC, stroke_width=5))

        cont = always_redraw(ind)
        p0 = Dot(to(0), color=POLE, radius=0.08)
        rl = always_redraw(lambda: MathTex(rf"r={rT.get_value():.2f}", font_size=30, color=LOW).move_to(to(-1.6 + 1.0j)))
        d1 = MathTex(r"\mathcal P\!\!\int_{\mathbb R}\frac{f(x)}x\,\mathrm dx=\lim_{r\downarrow0}\int_{|x|>r}"
                     r"\frac{f(x)}x\,\mathrm dx", font_size=34).move_to([3.4, 3.0, 0])
        d2 = MathTex(r"\int_{\text{small arc}}\frac{f(z)}z\,\mathrm dz\ \to\ -i\pi f(0)", font_size=34, color=LOW
                     ).next_to(d1, DOWN, buff=0.4)
        d2l = Tex(r"half a residue, clockwise", font_size=28, color=GREY_B).next_to(d2, DOWN, buff=0.15)
        d3 = MathTex(r"\mathcal P\!\!\int_{\mathbb R}\frac{f(x)}x\,\mathrm dx=2\pi i\sum_{s\in\mathbb H^+}"
                     r"\operatorname{Res}_s\frac fz+i\pi f(0)", font_size=34, color=HI).next_to(d2l, DOWN, buff=0.4)
        d4 = MathTex(r"f=e^{iz}:\ \ \mathcal P\!\!\int\frac{e^{ix}}x\,\mathrm dx=i\pi\ \Rightarrow\ "
                     r"\int_{\mathbb R}\frac{\sin x}x\,\mathrm dx=\pi", font_size=32).next_to(d3, DOWN, buff=0.4)
        for m_ in (d1, d2, d2l, d3, d4):
            fit(m_, -0.2, 6.9)
        with self.say("Type four: a simple pole on the real axis. The Cauchy principal value cuts out a symmetric "
                      "interval around it and lets it shrink. Indent the contour with a small semicircle over the pole. "
                      "As its radius shrinks, it contributes minus i pi times the residue: half a residue. With f equal "
                      "to e to the i z, there are no poles above, and the integral of sine x over x is pi."):
            self.play(Create(axes), FadeIn(p0), Write(d1), run_time=2)
            self.add(cont, rl)
            self.play(rT.animate.set_value(0.12), FadeIn(d2), FadeIn(d2l), run_time=self.t_left(0.45))
            self.play(Write(d3), run_time=self.t_left(0.5))
            self.play(Write(d4), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        self.outro([
            (r"full period: $z=e^{i\varphi}$, residues inside $|z|=1$",
             "Over a full period, substitute z equals e to the i phi, and sum the residues inside the unit circle."),
            (r"over $\mathbb R$: close with a semicircle, \emph{write the arc estimate}, $2\pi i\sum_{\mathbb H^+}\operatorname{Res}$",
             "Over the real line, close with a semicircle, write down the arc estimate, and sum the residues above."),
            (r"$e^{i\omega x}$: close where $e^{-\omega y}$ decays; a simple real pole counts half",
             "With e to the i omega x, close where it decays. A simple pole on the axis counts half."),
        ])


def integrate_g(phi):
    """Exact antiderivative of 1/(5 - 4 cos t) from 0 to phi (continuous branch)."""
    # tan-half-angle: int dt/(5-4cos t) = (2/3) arctan(3 tan(t/2)), continuous form for 0 <= phi <= 2 pi
    return (2 / 3) * np.arctan2(3 * max(0.0, np.sin(phi / 2)), np.cos(phi / 2))


# =========================================================================== c10
class M3Ch10Fourier(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c10"
    TITLE = "Fourier techniques"

    def construct(self):
        self.intro("Fourier-Techniken",
                   "Fourier coefficients are coordinates: the functions e to the i k x form a complete orthonormal "
                   "basis of L two. Derivatives become multiplications, so series can be summed and differential "
                   "equations split into one equation per mode.")

        # ---- basis, coefficients, partial sums of an indicator
        ax = ax_plain([0, TAU, PI], [-0.35, 1.35, 1], 7.6, 3.6).move_to([-2.6, -1.4, 0])
        xl = VGroup(MathTex(r"\pi", font_size=28).next_to(ax.c2p(PI, -0.35), DOWN, buff=0.1),
                    MathTex(r"2\pi", font_size=28).next_to(ax.c2p(TAU, -0.35), DOWN, buff=0.1))
        sq = VGroup(Line(ax.c2p(0, 1), ax.c2p(PI, 1)), Line(ax.c2p(PI, 0), ax.c2p(TAU, 0))).set_stroke(FC, 4)
        NT = ValueTracker(1)

        def PN(x, N):
            s = 0.5 + 0 * x
            for k in range(1, N + 1, 2):
                s = s + 2 / (PI * k) * np.sin(k * x)
            return s

        ps = always_redraw(lambda: ax.plot(lambda x: PN(x, int(NT.get_value())), x_range=[0, TAU, 0.01], color=HI,
                                           stroke_width=3))
        nl = always_redraw(lambda: MathTex(rf"P_N f,\ N={int(NT.get_value())}", font_size=32, color=HI
                                           ).move_to(ax.c2p(4.9, 1.2)))
        fl = MathTex(r"f=1_{[0,\pi]}", font_size=32, color=FC).move_to(ax.c2p(1.5, 1.28))
        d = VGroup(
            MathTex(r"e_k(x)=\frac{e^{ikx}}{\sqrt{2\pi}},\ \ k\in\mathbb Z", font_size=34),
            MathTex(r"c_k(f)=\langle e_k,f\rangle_2", font_size=34),
            MathTex(r"P_Nf=\sum_{|k|\le N}c_k(f)\,e_k", font_size=34),
            Tex(r"best approximation of degree $N$", font_size=28, color=GREY_B),
            MathTex(r"\|f-P_Nf\|_2\to0", font_size=34, color=HI),
            MathTex(r"\|f\|_2^2=\sum_{k\in\mathbb Z}|c_k(f)|^2", font_size=34, color=HI),
            Tex(r"(Parseval)", font_size=28, color=GREY_B),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.28).move_to([4.5, -0.2, 0])
        hdr = Tex(r"complete orthonormal basis of $L^2([0,2\pi])$", font_size=34, color=HI).to_edge(UP, buff=0.3)
        with self.say("On zero to two pi, e k is e to the i k x over root two pi. The Fourier coefficient c k of f is the "
                      "inner product of e k with f, and the partial sum P N f is the orthogonal projection: the best "
                      "approximation by trigonometric polynomials of degree N. As N grows, it converges to f in the L two "
                      "norm, even across jumps. And Parseval: the squared norm of f is the sum of the squared moduli of "
                      "its coefficients."):
            self.play(FadeIn(hdr), Create(ax), FadeIn(xl), Create(sq), FadeIn(fl), run_time=1.5)
            self.play(FadeIn(d[0]), FadeIn(d[1]), run_time=1.5)
            self.add(ps, nl)
            self.play(FadeIn(d[2]), FadeIn(d[3]), run_time=1.5)
            self.play(NT.animate.set_value(41), FadeIn(d[4]), run_time=self.t_left(0.7),
                      rate_func=rate_functions.ease_in_quad)
            self.play(FadeIn(d[5]), FadeIn(d[6]), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- sheet 7: (x - pi)^2, series values
        ax = ax_plain([0, TAU, PI], [0, 10.5, 5], 6.0, 3.2).move_to([-3.6, -1.0, 0])
        xl = VGroup(MathTex(r"\pi", font_size=26).next_to(ax.c2p(PI, 0), DOWN, buff=0.1),
                    MathTex(r"2\pi", font_size=26).next_to(ax.c2p(TAU, 0), DOWN, buff=0.1))
        g = ax.plot(lambda x: (x - PI) ** 2, x_range=[0, TAU, 0.02], color=FC, stroke_width=5)
        MT = ValueTracker(1)
        gN = always_redraw(lambda: ax.plot(
            lambda x: PI ** 2 / 3 + sum(4 * np.cos(k * x) / k ** 2 for k in range(1, int(MT.get_value()) + 1)),
            x_range=[0, TAU, 0.02], color=HI, stroke_width=3))
        gNl = always_redraw(lambda: MathTex(rf"N={int(MT.get_value())}", font_size=30, color=HI
                                            ).move_to(ax.c2p(PI, 9.0)))
        gl = MathTex(r"(x-\pi)^2", font_size=32, color=FC).move_to(ax.c2p(1.2, 9.6))
        s1 = MathTex(r"(x-\pi)^2=\frac{\pi^2}3+4\sum_{k\ge1}\frac{\cos kx}{k^2}", font_size=36).move_to([3.4, 2.6, 0])
        s1b = Tex(r"$\sum_k|c_k|<\infty$: uniform convergence, valid at every $x$", font_size=28,
                  color=GREY_B).next_to(s1, DOWN, buff=0.25)
        s2 = MathTex(r"x=0:\ \ \pi^2=\frac{\pi^2}3+4\sum_{k\ge1}\frac1{k^2}\ \Rightarrow\ \sum_{k\ge1}\frac1{k^2}=\frac{\pi^2}6",
                     font_size=32, color=HI).next_to(s1b, DOWN, buff=0.4)
        s3 = MathTex(r"\text{Parseval}:\ \ \sum_{k\ge1}\frac1{k^4}=\frac{\pi^4}{90}", font_size=34,
                     color=HI).next_to(s2, DOWN, buff=0.4)
        for m_ in (s1, s1b, s2, s3):
            fit(m_, -0.4, 6.9)
        with self.say("Sheet seven computes the series of x minus pi, squared: pi squared over three, plus four times the "
                      "sum of cosine k x over k squared. The coefficients are absolutely summable, so the series "
                      "converges uniformly and may be evaluated at a point. At x equal to zero, it gives the sum of one "
                      "over k squared: pi squared over six. Parseval gives the sum of one over k to the fourth: pi to the "
                      "fourth over ninety."):
            self.play(Create(ax), FadeIn(xl), Create(g), FadeIn(gl), Write(s1), run_time=2.5)
            self.add(gN, gNl)
            self.play(MT.animate.set_value(6), FadeIn(s1b), run_time=self.t_left(0.35), rate_func=linear)
            self.play(Write(s2), run_time=self.t_left(0.55))
            self.play(Write(s3), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- smoothness and decay: kink vs jump of the periodic extension
        a1 = ax_plain([-TAU, 2 * TAU, PI], [0, 10.5, 5], 5.8, 1.5).move_to([-3.6, 2.4, 0])
        a2 = ax_plain([-TAU, 2 * TAU, PI], [0, 1.05, 0.5], 5.8, 1.5).move_to([-3.6, 0.2, 0])
        per = lambda x: np.mod(x, TAU)
        k1 = a1.plot(lambda x: (per(x) - PI) ** 2, x_range=[-TAU, 2 * TAU - 0.001, 0.02], color=LOW, stroke_width=3.5)
        j2 = VGroup(*[a2.plot(lambda x, m=m: np.exp(x - m * TAU) / np.exp(TAU), x_range=[m * TAU + 0.001, (m + 1) * TAU - 0.001, 0.02],
                              color=UPC, stroke_width=3.5) for m in (-1, 0, 1)])
        k1l = Tex(r"$(x-\pi)^2$ repeated: kinks", font_size=28, color=LOW).next_to(a1, RIGHT, buff=0.2)
        j2l = Tex(r"$e^x$ repeated: jumps", font_size=28, color=UPC).next_to(a2, RIGHT, buff=0.2)
        ab = ax_plain([0, 12.5, 1], [0, 1.1, 0.5], 6.2, 2.4).move_to([-3.4, -2.4, 0])
        cK = lambda k: 1 / k ** 2
        cJ = lambda k: np.sqrt(2) / np.sqrt(1 + k * k)
        barsK = VGroup(*[box(ab, k + 0.03, k + 0.43, cK(k), LOW, op=0.75) for k in range(1, 13)])
        barsJ = VGroup(*[box(ab, k - 0.43, k - 0.03, cJ(k), UPC, op=0.75) for k in range(1, 13)])
        abl = Tex(r"$|c_k|$, scaled to $1$ at $k=1$", font_size=26, color=GREY_B).next_to(ab, RIGHT, buff=0.15).shift(UP * 0.6)
        kl = MathTex("k", font_size=28).next_to(ab.x_axis, RIGHT, buff=0.1).shift(DOWN * 0.25)
        r1 = MathTex(r"c_k(f')=ik\,c_k(f)\quad(f\in C^1_{\mathrm{per}})", font_size=36).move_to([3.6, -0.9, 0])
        r2 = Tex(r"kink: $|c_k|\sim1/k^2$, \ jump: $|c_k|\sim1/k$, $\ \sum_k|c_k|=\infty$", font_size=30,
                 color=HI).next_to(r1, DOWN, buff=0.3)
        r3 = Tex(r"jump: no uniform convergence,\\ no evaluation at a point", font_size=28, color=GREY_B
                 ).next_to(r2, DOWN, buff=0.3)
        for m_ in (r1, r2, r3):
            fit(m_, 0.6, 6.9)
        k1l.set_x(max(k1l.get_x(), 0))
        with self.say("The reason: for periodic C one functions, c k of f prime is i k times c k of f, so every "
                      "continuous periodic derivative buys a power of k. A kink, like x minus pi squared repeated, gives "
                      "one over k squared. A jump, like e to the x repeated, gives only one over k. Then the sum of the "
                      "moduli diverges, and the series cannot converge uniformly."):
            self.play(Create(a1), Create(k1), FadeIn(k1l), Write(r1), run_time=2)
            self.play(Create(a2), Create(j2), FadeIn(j2l), run_time=1.5)
            self.play(Create(ab), FadeIn(kl), FadeIn(abl), LaggedStart(*[GrowFromEdge(b, DOWN) for b in barsK],
                                                                       lag_ratio=0.1), run_time=2)
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in barsJ], lag_ratio=0.1), FadeIn(r2),
                      run_time=self.t_left(0.5))
            self.play(FadeIn(r3), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- Schroedinger equation on the ring
        O = np.array([-3.7, -0.5, 0])
        R0 = 1.6
        tT = ValueTracker(0.0)
        ring = Circle(radius=R0, color=GREY_B, stroke_width=3).move_to(O)

        def dens():
            t = tT.get_value()
            return ParametricFunction(lambda x: O + (R0 + 0.6 * (1 + np.cos(x - 3 * t))) * np.array([np.cos(x), np.sin(x), 0]),
                                      t_range=[0, TAU], color=FC, stroke_width=5)

        dc = always_redraw(dens)
        mx = always_redraw(lambda: Dot(O + (R0 + 1.2) * np.array([np.cos(3 * tT.get_value()), np.sin(3 * tT.get_value()), 0]),
                                       color=HI, radius=0.09))
        tl = always_redraw(lambda: MathTex(rf"t={tT.get_value():.2f}", font_size=32).move_to(O + np.array([0, 0, 0])))
        dl = MathTex(r"|\psi(t,x)|^2=\frac{1+\cos(x-3t)}{2\pi}", font_size=30, color=FC).move_to(O + np.array([0, -3.15, 0]))
        q = VGroup(
            MathTex(r"-\Delta e_k=k^2e_k", font_size=36),
            MathTex(r"i\partial_t\psi=-\Delta\psi:\quad i\,\dot c_k=k^2c_k", font_size=36),
            MathTex(r"c_k(t)=e^{-itk^2}\,c_k(0)", font_size=40, color=HI),
            Tex(r"unitary, $\|\psi(t)\|_2=\|\psi_0\|_2$, $\ U(2\pi)=\mathrm{id}$", font_size=30, color=GREY_B),
            MathTex(r"\psi_0=\tfrac1{\sqrt2}(e_1+e_2):\ \text{bump moves with speed }3", font_size=30, color=FC),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.4, 0.2, 0])
        for m_ in q:
            fit(m_, 0.2, 6.9)
        with self.say("Differential equations decouple. e k is an eigenfunction of minus the Laplacian, with eigenvalue "
                      "k squared. So the Schrödinger equation on a ring becomes one equation per mode, solved by c k of t "
                      "equals e to the minus i t k squared, times c k of zero. Each coefficient only rotates: the "
                      "evolution is unitary, conserves the norm, and returns to the start at t equal to two pi. For e "
                      "one plus e two, the density bump circles the ring with speed three."):
            self.play(Create(ring), Write(q[0]), run_time=1.5)
            self.play(Write(q[1]), run_time=2)
            self.play(Write(q[2]), run_time=2)
            self.play(FadeIn(q[3]), run_time=self.t_left(0.3))
            self.add(dc, mx, tl)
            self.play(FadeIn(q[4]), FadeIn(dl), run_time=1)
            self.play(tT.animate.set_value(TAU), run_time=self.t_left(0.9), rate_func=linear)
        self.clear_all()

        # ---- Fourier transform on R^d, Gaussian pair
        ft = MathTex(r"\hat f(k)=\frac1{(2\pi)^{d/2}}\int_{\mathbb R^d}e^{-ik\cdot x}f(x)\,\mathrm dx", font_size=42
                     ).to_edge(UP, buff=0.35)
        props = Tex(r"$L^1$: $\hat f$ continuous, $\to0$ at $\infty$;\ \ inverse if $\hat f\in L^1$;\ \ "
                    r"Plancherel: unitary on $L^2$", font_size=30, color=GREY_B).next_to(ft, DOWN, buff=0.25)
        a1 = ax_plain([-4, 4, 1], [0, 1.9, 1], 5.6, 2.8).move_to([-3.5, -1.4, 0])
        a2 = ax_plain([-4, 4, 1], [0, 1.9, 1], 5.6, 2.8).move_to([3.5, -1.4, 0])
        aT = ValueTracker(1.0)
        g1 = always_redraw(lambda: a1.plot(lambda x: np.exp(-aT.get_value() * x * x / 2), color=FC, stroke_width=4))
        g2 = always_redraw(lambda: a2.plot(lambda k: np.exp(-k * k / (2 * aT.get_value())) / np.sqrt(aT.get_value()),
                                           color=UPC, stroke_width=4))
        l1 = MathTex(r"e^{-ax^2/2}", font_size=34, color=FC).next_to(a1, UP, buff=0.05)
        l2 = MathTex(r"\tfrac{1}{\sqrt a}\,e^{-k^2/(2a)}", font_size=34, color=UPC).next_to(a2, UP, buff=0.05)
        arr = MathTex(r"\xrightarrow{\ \mathcal F\ }", font_size=44).move_to([0, -1.2, 0])
        al = always_redraw(lambda: MathTex(rf"a={aT.get_value():.2f}", font_size=30).move_to([0, -2.4, 0]))
        with self.say("On the whole line, the sum becomes an integral: the Fourier transform, f hat of k, is one over two "
                      "pi to the d over two, times the integral of e to the minus i k x, times f. It is continuous and "
                      "vanishes at infinity, and by Plancherel it extends to a unitary map of L two. A Gaussian goes to "
                      "a Gaussian: squeeze one, and the other widens."):
            self.play(Write(ft), run_time=2.5)
            self.play(FadeIn(props), Create(a1), Create(a2), FadeIn(l1), FadeIn(l2), FadeIn(arr), run_time=1.5)
            self.add(g1, g2, al)
            self.play(aT.animate.set_value(3.0), run_time=self.t_left(0.5))
            self.play(aT.animate.set_value(0.45), run_time=self.t_left(0.9))
        self.clear_all()

        self.outro([
            (r"$c_k(f)=\langle e_k,f\rangle_2$: $P_Nf\to f$ in $L^2$, $\ \|f\|_2^2=\sum_k|c_k|^2$",
             "The coefficients are coordinates: partial sums converge in L two, and Parseval holds."),
            (r"series values: Parseval always; at a point only if $\sum_k|c_k|<\infty$",
             "Sum series with Parseval, or at a point, but only when the coefficients are absolutely summable."),
            (r"$c_k(f')=ik\,c_k(f)$: equations split mode by mode, $c_k(t)=e^{-itk^2}c_k(0)$",
             "Derivatives become factors i k, so equations split mode by mode."),
        ])


# =========================================================================== c11
class M3Ch11Distributions(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c11"
    TITLE = "Probability spaces and standard distributions"

    def construct(self):
        self.intro("Wahrscheinlichkeitsräume und wichtige Verteilungen",
                   "A probability space is a measure space of total mass one. The sheets keep asking the same thing: "
                   "model the experiment, name the distribution, and check that it really is one.")

        # ---- discrete spaces; hypergeometric vs binomial
        top = MathTex(r"\Omega\ \text{countable},\ \ \mathcal A=\mathcal P(\Omega),\ \ p(\omega)\ge0,\ \ "
                      r"\sum_{\omega\in\Omega}p(\omega)=1", font_size=38).to_edge(UP, buff=0.35)
        topl = Tex(r"point masses (\emph{Zähldichte}) define $P(A)=\sum_{\omega\in A}p(\omega)$", font_size=28,
                   color=GREY_B).next_to(top, DOWN, buff=0.2)
        ax = ax_plain([-0.6, 5.6, 1], [0, 0.48, 0.1], 6.2, 3.4).move_to([-3.5, -1.7, 0])
        nums = VGroup(*[MathTex(str(k), font_size=26).next_to(ax.c2p(k, 0), DOWN, buff=0.12) for k in range(6)])
        hyp = [comb(5, k) * comb(45, 8 - k) / comb(50, 8) for k in range(6)]
        bino = [comb(8, k) * 0.1 ** k * 0.9 ** (8 - k) for k in range(6)]
        bh = VGroup(*[box(ax, k - 0.36, k - 0.02, hyp[k], FC, op=0.75) for k in range(6)])
        bb = VGroup(*[box(ax, k + 0.02, k + 0.36, bino[k], UPC, op=0.75) for k in range(6)])
        exl = Tex(r"8 chips from 50, 5 defective:\\ number of defective ones", font_size=28).move_to(ax.c2p(3.6, 0.42))
        lh = Tex(r"without replacement: hypergeometric", font_size=26, color=FC).move_to(ax.c2p(3.6, 0.31))
        lb = Tex(r"with replacement: Bin$(8,\,0.1)$", font_size=26, color=UPC).move_to(ax.c2p(3.6, 0.25))
        v2 = MathTex(r"P(\{2\})=\frac{\binom52\binom{45}6}{\binom{50}8}=\frac{164}{1081}\approx0.152\ \ \text{vs}\ \ 0.149",
                     font_size=30).move_to([0.0, -3.65, 0])
        kw = VGroup(
            Tex(r"independent repetitions $\to$ binomial", font_size=30),
            Tex(r"drawing without replacement $\to$ hypergeometric", font_size=30),
            Tex(r"waiting for the first success $\to$ geometric", font_size=30),
            Tex(r"many rare events $\to$ Poisson", font_size=30),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([3.8, 0.4, 0])
        for m_ in kw:
            fit(m_, 0.4, 6.9)
        fit(v2, -6.9, 6.9)
        with self.say("With countably many outcomes, take all subsets as events and give each outcome a weight, the "
                      "Zähldichte. Non-negative weights that add up to one define a probability measure. Key words pick "
                      "the distribution: independent repetitions, binomial; drawing without replacement, hypergeometric; "
                      "waiting for the first success, geometric; many rare events, Poisson."):
            self.play(Write(top), FadeIn(topl), run_time=2.5)
            for m_ in kw:
                self.play(FadeIn(m_, shift=RIGHT * 0.2), run_time=1.0)
                self.wait(self.t_left(0.2))
        with self.say("Example: eight chips from fifty, five of them defective. Without replacement, two defective chips "
                      "have probability zero point one five two. With replacement, it is binomial: zero point one four "
                      "nine."):
            self.play(Create(ax), FadeIn(nums), FadeIn(exl), run_time=1.2)
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bh], lag_ratio=0.15), FadeIn(lh), run_time=2)
            self.play(LaggedStart(*[GrowFromEdge(b, DOWN) for b in bb], lag_ratio=0.15), FadeIn(lb), run_time=2)
            self.play(Write(v2), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- Poisson limit theorem
        pl = MathTex(r"\binom mn p_m^n(1-p_m)^{m-n}\ \xrightarrow{\,m p_m\to\lambda\,}\ e^{-\lambda}\frac{\lambda^n}{n!}",
                     font_size=42).to_edge(UP, buff=0.35)
        pf = MathTex(r"=\frac1{n!}\cdot\underbrace{\frac{m(m-1)\cdots(m-n+1)}{m^n}}_{\to1}\cdot\underbrace{(mp_m)^n}_{\to\lambda^n}"
                     r"\cdot\underbrace{\Big(1-\frac{mp_m}m\Big)^m}_{\to e^{-\lambda}}\cdot\underbrace{(1-p_m)^{-n}}_{\to1}",
                     font_size=32).next_to(pl, DOWN, buff=0.25)
        ax = ax_plain([-0.5, 10.5, 1], [0, 0.42, 0.1], 8.4, 3.2).move_to([-2.0, -2.0, 0])
        nums = VGroup(*[MathTex(str(n), font_size=24).next_to(ax.c2p(n, 0), DOWN, buff=0.12) for n in range(11)])
        lam = 3.0
        mT = ValueTracker(np.log(5))

        def bars():
            m = int(round(np.exp(mT.get_value())))
            p = lam / m
            g = VGroup()
            for n in range(11):
                h = comb(m, n) * p ** n * (1 - p) ** (m - n) if n <= m else 0
                if h > 1e-4:
                    g.add(box(ax, n - 0.35, n + 0.35, h, FC, op=0.6))
            return g

        pois = VGroup(*[Line(ax.c2p(n - 0.42, np.exp(-lam) * lam ** n / factorial(n)),
                             ax.c2p(n + 0.42, np.exp(-lam) * lam ** n / factorial(n)), color=HI, stroke_width=5)
                        for n in range(11)])
        bbars = always_redraw(bars)
        ml = always_redraw(lambda: MathTex(rf"\text{{Bin}}(m,\,3/m),\ m={int(round(np.exp(mT.get_value())))}",
                                           font_size=32, color=FC).move_to([4.6, -0.6, 0]))
        pll = MathTex(r"\text{Poi}(3)", font_size=32, color=HI).move_to([4.6, -1.3, 0])
        num = MathTex(r"m=1000,\ p=0.003:\ \ 0.22415\ \text{vs}\ 0.22404", font_size=28, color=GREY_B
                      ).move_to([4.4, -2.3, 0])
        fit(num, 2.0, 6.9)
        fit(pf, -6.9, 6.9)
        with self.say("Let the number of trials m grow while m times p stays at lambda. Then the binomial weights tend to "
                      "the Poisson weights, e to the minus lambda, lambda to the n, over n factorial: the law of rare "
                      "events. The proof splits the weight into four factors; one minus lambda over m, to the m, gives "
                      "e to the minus lambda. Already for a thousand trials with p equal to zero point zero zero three, "
                      "the probability of two agrees to three digits."):
            self.play(Write(pl), Create(ax), FadeIn(nums), run_time=2)
            self.add(bbars, ml)
            self.play(FadeIn(pois), FadeIn(pll), run_time=1.5)
            self.play(Write(pf), mT.animate.set_value(np.log(1000)), run_time=self.t_left(0.75),
                      rate_func=rate_functions.ease_in_out_sine)
            self.play(FadeIn(num), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- continuous densities
        specs = [
            ("uniform: rounding error", lambda x: np.where(np.abs(x) <= 1, 0.5, 0.0), [-2.5, 2.5], 0.7, GREEN),
            ("exponential: lifetime", lambda x: np.exp(-x), [0, 4.5], 1.15, UPC),
            ("Cauchy: Lorentz line", lambda x: 1 / (PI * (1 + x * x)), [-5, 5], 0.45, RED_B),
            ("normal: gas velocity", lambda x: np.exp(-x * x / 2) / np.sqrt(TAU), [-4, 4], 0.5, FC),
        ]
        plots = VGroup()
        for i, (name, f, xr, ym, col) in enumerate(specs):
            a = ax_plain([xr[0], xr[1], 1], [0, ym, ym], 2.9, 1.5)
            a.move_to([-5.0 + 3.3 * (i % 2), 1.0 - 2.9 * (i // 2), 0])
            if i == 0:
                gph = VGroup(a.plot(lambda x: 0.5, x_range=[-1, 1], color=col, stroke_width=4),
                             DashedLine(a.c2p(-1, 0), a.c2p(-1, 0.5), color=col), DashedLine(a.c2p(1, 0), a.c2p(1, 0.5), color=col))
            else:
                gph = a.plot(f, x_range=[xr[0], xr[1], 0.02], color=col, stroke_width=4)
            area = a.get_area(a.plot(f, x_range=[max(xr[0], -1) if i == 0 else xr[0], 1 if i == 0 else xr[1], 0.02]),
                              x_range=[-1, 1] if i == 0 else xr, color=col, opacity=0.3)
            lab = Tex(name, font_size=26, color=col).next_to(a, UP, buff=0.12)
            plots.add(VGroup(a, area, gph, lab))
        c1 = MathTex(r"f\ge0\ \text{measurable},\ \ \int_{\mathbb R}f\,\mathrm d\lambda=1", font_size=34).move_to([3.6, 2.9, 0])
        c2 = MathTex(r"\Rightarrow\ P(A)=\int_Af\,\mathrm d\lambda\ \text{is a probability measure}", font_size=32
                     ).next_to(c1, DOWN, buff=0.3)
        c3 = Tex(r"$\sigma$-additive by monotone convergence", font_size=28, color=GREY_B).next_to(c2, DOWN, buff=0.2)
        c4 = Tex(r"normalise by substitution:\\ $\int_0^\infty e^{-x}\mathrm dx=1$, $\int\frac{\mathrm dx}{1+x^2}=\pi$, "
                 r"$\int e^{-x^2}\mathrm dx=\sqrt\pi$", font_size=28).next_to(c3, DOWN, buff=0.4)
        c5 = Tex(r"Pitfall: Cauchy has no mean,\\ $|x|f(x)\sim\frac{1}{\pi|x|}$ is not integrable", font_size=30,
                 color=RED_B).next_to(c4, DOWN, buff=0.45)
        for m_ in (c1, c2, c3, c4, c5):
            fit(m_, 0.0, 6.9)
        with self.say("On the real line, a measurable density f, non-negative with integral one, defines a probability: P "
                      "of A is the integral of f over A, and monotone convergence gives sigma additivity. Four densities "
                      "to know: uniform, for a rounding error; exponential, for the lifetime of a nucleus; Cauchy, the "
                      "Lorentz line of a decaying atom; and normal, for a velocity component in a gas. Each is "
                      "normalised by a substitution. Pitfall: the Cauchy distribution has no mean, because x times f "
                      "decays only like one over x."):
            self.play(Write(c1), run_time=2)
            self.play(FadeIn(c2), FadeIn(c3), run_time=self.t_left(0.2))
            for pg in plots:
                self.play(Create(pg[0]), Create(pg[2]), FadeIn(pg[1]), FadeIn(pg[3]), run_time=1.3)
                self.wait(self.t_left(0.12))
            self.play(FadeIn(c4), run_time=self.t_left(0.5))
            self.play(FadeIn(c5), Indicate(plots[2], color=RED_B, scale_factor=1.05), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- marginal density of the uniform distribution on a disc
        O = np.array([-4.2, -0.6, 0])
        Rd = 2.0
        disc = Circle(radius=Rd, color=FC, fill_color=FC, fill_opacity=0.25, stroke_width=3).move_to(O)
        dl = MathTex(r"f=\tfrac1\pi\,1_D", font_size=32, color=FC).next_to(disc, UP, buff=0.2)
        xT = ValueTracker(-0.98)
        sl = always_redraw(lambda: Line(O + Rd * np.array([xT.get_value(), -np.sqrt(max(0, 1 - xT.get_value() ** 2)), 0]),
                                        O + Rd * np.array([xT.get_value(), np.sqrt(max(0, 1 - xT.get_value() ** 2)), 0]),
                                        color=HI, stroke_width=6))
        ax = ax_plain([-1.1, 1.1, 1], [0, 0.8, 0.5], 5.2, 2.6).move_to([3.4, -1.9, 0])
        axl = VGroup(MathTex("-1", font_size=26).next_to(ax.c2p(-1, 0), DOWN, buff=0.1),
                     MathTex("1", font_size=26).next_to(ax.c2p(1, 0), DOWN, buff=0.1),
                     MathTex("x_1", font_size=28).next_to(ax.c2p(1.1, 0), RIGHT, buff=0.1))
        f1 = lambda x: 2 / PI * np.sqrt(max(0.0, 1 - x * x))
        tr = always_redraw(lambda: ax.plot(f1, x_range=[-1, max(xT.get_value(), -0.97), 0.01], color=HI, stroke_width=5))
        tdot = always_redraw(lambda: Dot(ax.c2p(xT.get_value(), f1(xT.get_value())), color=HI))
        uni = DashedLine(ax.c2p(-1, 0.5), ax.c2p(1, 0.5), color=GREY_B)
        unil = Tex(r"uniform would be $\tfrac12$", font_size=24, color=GREY_B).next_to(ax.c2p(-1, 0.5), UL, buff=0.05).shift(RIGHT*0.6)
        m1 = MathTex(r"f_1(x_1)=\int_{\mathbb R}f(x_1,x_2)\,\mathrm dx_2", font_size=38).move_to([3.3, 2.8, 0])
        m1l = Tex(r"marginal density (\emph{Randdichte}), by Tonelli", font_size=28, color=GREY_B).next_to(m1, DOWN, buff=0.2)
        m2 = MathTex(r"f_1(x_1)=\frac2\pi\sqrt{1-x_1^2}\quad(|x_1|<1)", font_size=36, color=HI).next_to(m1l, DOWN, buff=0.35)
        m3 = Tex(r"energy sphere in $\mathbb R^{3N}$, $N\to\infty$: marginal $\to$ Gaussian (Maxwell)", font_size=26,
                 color=GREY_B).next_to(m2, DOWN, buff=0.3)
        for m_ in (m1, m1l, m2, m3):
            fit(m_, -0.6, 6.9)
        with self.say("For a joint density of two variables, integrate out the second one, and you get the marginal "
                      "density, Randdichte, of the first; Tonelli justifies it. A point chosen uniformly in the unit "
                      "disc: the first coordinate has density two over pi, times the root of one minus x squared. Not "
                      "uniform, because the disc is widest in the middle. The same slicing, applied to the energy sphere in "
                      "many dimensions, gives Maxwell's normal distribution of one velocity component."):
            self.play(FadeIn(disc), FadeIn(dl), Write(m1), FadeIn(m1l), run_time=2.5)
            self.play(Create(ax), FadeIn(axl), run_time=1)
            self.add(sl, tr, tdot)
            self.play(xT.animate.set_value(0.98), Write(m2), run_time=self.t_left(0.75), rate_func=linear)
            self.play(Create(uni), FadeIn(unil), run_time=self.t_left(0.4))
            self.play(FadeIn(m3), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        self.outro([
            (r"discrete: $p\ge0$, $\sum p=1$; name the identity that sums it",
             "For a discrete model, check non-negative weights that sum to one, and name the identity you used."),
            (r"$mp_m\to\lambda$: Bin$(m,p_m)\to$ Poi$(\lambda)$, the law of rare events",
             "Binomial with m p fixed tends to Poisson: the law of rare events."),
            (r"density: $f\ge0$ measurable, $\int f\,\mathrm d\lambda=1$; marginal $f_1=\int f\,\mathrm dx_2$",
             "A density needs measurability, non-negativity and integral one. Marginals integrate out the other variable."),
        ])
