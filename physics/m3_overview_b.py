"""M3 Mathematik in 20 minutes, chapters 6-10 and summary (L^p spaces, curve integrals and
holomorphy, Cauchy's theorem and formula, Laurent series and residues, Fourier techniques)."""
from e3_overview_common import *

FC = BLUE_C
LOW = TEAL_C
UPC = ORANGE
HI = YELLOW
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


# =========================================================================== 6
class M3C06Lp(Chapter):
    TITLE = "Lebesgue spaces"

    def construct(self):
        self.card(6, "Lebesgue spaces", "Lebesgue-Räume $L^p$")
        d1 = MathTex(r"\|f\|_p=\Big(\int|f|^p\,\mathrm d\mu\Big)^{1/p}\ \ (1\le p<\infty),\qquad"
                     r"\|f\|_\infty=\inf\big\{\lambda:\ \mu(\{|f|>\lambda\})=0\big\}", font_size=38).to_edge(UP, buff=0.4)
        d2 = MathTex(r"L^p=\mathcal L^p/\!\sim,\qquad f\sim g\iff f=g\ \ \text{a.e.}", font_size=40).next_to(d1, DOWN, buff=0.4)
        ax = ax_plain([0, 6, 1], [0, 2.4, 1], 8, 2.8).shift(DOWN * 1.9 + LEFT * 1.8)
        f = lambda x: 1.2 + 0.7 * np.sin(1.1 * x)
        gr = ax.plot(f, x_range=[0, 6, 0.01], color=FC, stroke_width=4)
        holes = VGroup(*[Circle(radius=0.07, color=FC, stroke_width=3).move_to(ax.c2p(x, f(x))) for x in (1.3, 3.1, 4.6)])
        moved = VGroup(*[Dot(ax.c2p(x, y), color=UPC) for x, y in ((1.3, 0.3), (3.1, 2.2), (4.6, 2.1))])
        same = Tex(r"same element of $L^p$:\\ $\|\cdot\|_p$ is now a norm", font_size=30, color=UPC).next_to(ax, RIGHT, buff=0.1).shift(UP * 0.6)
        with self.say("Integrability comes in grades. For p from one to infinity, the p norm of f is the integral of "
                      "the absolute value of f to the p, to the power one over p; for p equal to infinity, it is the "
                      "essential supremum, the smallest bound that holds almost everywhere. Functions that agree almost "
                      "everywhere are identified, and on these classes, L p, the p norm is a true norm."):
            self.play(Write(d1), run_time=3)
            self.play(Create(ax), Create(gr), run_time=1.2)
            self.play(Write(d2), run_time=1.5)
            self.play(FadeIn(holes), FadeIn(moved), run_time=1)
            self.play(FadeIn(same), run_time=1)
        self.clear_all()

        # ---- power-law test
        ax = ax_plain([0, 5, 1], [0, 3.2, 1], 5.6, 3.6).move_to([-3.6, -0.3, 0])
        aT = ValueTracker(0.5)
        gr = always_redraw(lambda: ax.plot(lambda x: x ** -aT.get_value(), x_range=[3.2 ** (-1 / aT.get_value()), 5, 0.005],
                                           color=FC, stroke_width=4))
        gl = always_redraw(lambda: MathTex(rf"|x|^{{-\alpha}},\ \alpha={aT.get_value():.2f}", font_size=32,
                                           color=FC).move_to(ax.c2p(3.2, 2.4)))
        z0 = Tex(r"near $0$:\\ $\alpha p<1$", font_size=28, color=LOW).next_to(ax.c2p(0.7, 0), DOWN, buff=0.3)
        zi = Tex(r"at $\infty$: $\alpha p>1$", font_size=28, color=UPC).next_to(ax.c2p(4.2, 0), DOWN, buff=0.3)
        pl = NumberLine(x_range=[1, 6, 1], length=4.8, include_numbers=True, font_size=26).move_to([3.3, -0.6, 0])
        pinf = MathTex(r"p\to\infty", font_size=26).next_to(pl, RIGHT, buff=0.15)
        b0 = always_redraw(lambda: Line(pl.n2p(1), pl.n2p(min(6, 1 / aT.get_value())), color=LOW, stroke_width=10).shift(UP * 0.45))
        bi = always_redraw(lambda: Line(pl.n2p(min(6, 1 / aT.get_value())), pl.n2p(6), color=UPC, stroke_width=10).shift(UP * 0.85))
        lb = MathTex(r"p<1/\alpha", font_size=28, color=LOW).move_to([2.3, 0.9, 0])
        li = MathTex(r"p>1/\alpha", font_size=28, color=UPC).move_to([5.4, 1.3, 0])
        rule = Tex(r"large $p$ punishes singularities, small $p$ punishes slow decay", font_size=32,
                   color=HI).to_edge(UP, buff=0.4)
        fin = MathTex(r"\mu(\Omega)<\infty,\ p\le q:\ \ L^q\subseteq L^p", font_size=34).move_to([3.6, -2.4, 0])
        with self.say("Which p? Power laws decide. The absolute value of x to the minus alpha is p integrable near zero "
                      "exactly when alpha p is below one, and at infinity exactly when alpha p is above one. Large p "
                      "punishes singularities, small p punishes slow decay. On the real line, neither space contains "
                      "the other; on a space of finite measure, larger p is the stronger condition."):
            self.play(Create(ax), FadeIn(rule), run_time=1.2)
            self.add(gr, gl)
            self.play(FadeIn(z0), FadeIn(zi), Create(pl), FadeIn(pinf), run_time=1.5)
            self.add(b0, bi)
            self.play(FadeIn(lb), FadeIn(li), run_time=1)
            self.play(aT.animate.set_value(0.3), run_time=self.t_left(0.5))
            self.play(FadeIn(fin), run_time=1.2)
        self.clear_all()

        # ---- Hoelder, Minkowski, Riesz-Fischer
        h = MathTex(r"\|fg\|_1\le\|f\|_p\,\|g\|_q,\qquad \frac1p+\frac1q=1", font_size=48)
        hl = Tex(r"Hölder ($p=q=2$: Cauchy--Schwarz)", font_size=32, color=GREY_B)
        m = MathTex(r"\|f+g\|_p\le\|f\|_p+\|g\|_p", font_size=48)
        ml = Tex("Minkowski", font_size=32, color=GREY_B)
        rf = MathTex(r"(L^p,\|\cdot\|_p)\ \text{is complete for } 1\le p\le\infty", font_size=44, color=HI)
        rfl = Tex(r"Riesz--Fischer: a Banach space (\emph{Banachraum})", font_size=32, color=GREY_B)
        grp = VGroup(h, hl, m, ml, rf, rfl).arrange(DOWN, buff=0.28)
        for a, b in ((hl, h), (ml, m), (rfl, rf)):
            a.next_to(b, DOWN, buff=0.15)
        grp.arrange(DOWN, buff=0.3)
        VGroup(h, hl).shift(UP * 0.2)
        with self.say("Two inequalities do most of the work. Hölder: the one norm of f times g is at most the p norm of "
                      "f times the q norm of g, for conjugate exponents, one over p plus one over q equal to one; for p "
                      "and q equal to two, that is Cauchy-Schwarz. Minkowski is the triangle inequality for the p norm. "
                      "And Riesz-Fischer: every L p is complete, a Banach space, which repairs the defect of the "
                      "Riemann integral."):
            self.play(Write(h), FadeIn(hl), run_time=3)
            self.wait(self.t_left(0.45))
            self.play(Write(m), FadeIn(ml), run_time=2)
            self.wait(self.t_left(0.4))
            self.play(Write(rf), FadeIn(rfl), run_time=2)
        self.clear_all()

        # ---- L^p convergence vs a.e. convergence
        nT = ValueTracker(1)
        a1 = ax_plain([0, 1, 1], [0, 4.4, 1], 5.2, 3.6).move_to([-3.5, -0.1, 0])
        pk = always_redraw(lambda: box(a1, 0, 1 / nT.get_value(), np.sqrt(nT.get_value()), UPC, op=0.55, sw=2))
        l1 = MathTex(r"\sqrt n\,1_{(0,1/n)}:\ \ \to0\ \text{a.e.},\ \ \|f_n\|_2=1", font_size=32, color=UPC).next_to(a1, UP, buff=0.2)
        a2 = ax_plain([0, 1, 1], [0, 1.6, 1], 5.2, 3.6).move_to([3.5, -0.1, 0])
        mT = ValueTracker(2)

        def tw():
            m = int(mT.get_value())
            k = int(np.floor(np.log2(m)))
            j = m - 2 ** k
            return box(a2, j / 2 ** k, (j + 1) / 2 ** k, 1, LOW, op=0.55, sw=2)

        tb = always_redraw(tw)
        x0 = 0.37
        probe = DashedLine(a2.c2p(x0, 0), a2.c2p(x0, 1.45), color=HI)
        pv = always_redraw(lambda: MathTex(
            rf"f_m(x_0)={1 if tw().get_left()[0] <= a2.c2p(x0, 0)[0] <= tw().get_right()[0] else 0}",
            font_size=30, color=HI).move_to(a2.c2p(0.62, 1.35)))
        l2 = MathTex(r"\text{sliding blocks: }\|f_m\|_p\to0,\ \text{no point converges}", font_size=30,
                     color=LOW).next_to(a2, UP, buff=0.2)
        link = Tex(r"$L^p$-convergence $\Rightarrow$ a subsequence converges a.e.;\ \ "
                   r"a.e.\ + majorant $\Rightarrow$ $L^p$", font_size=32).to_edge(DOWN, buff=0.35)
        with self.say("Convergence in L p and almost everywhere are different. The peak root n on zero to one over n "
                      "tends to zero almost everywhere but keeps two norm one. The sliding blocks sweep across the "
                      "interval, ever narrower: their norm tends to zero, yet no point converges. The link: an L p "
                      "convergent sequence has an almost everywhere convergent subsequence, and dominated convergence "
                      "gives the way back."):
            self.play(Create(a1), Create(a2), FadeIn(l1), FadeIn(l2), Create(probe), run_time=1.5)
            self.add(pk, tb, pv)
            self.play(nT.animate.set_value(16), mT.animate.set_value(31.99), run_time=self.t_left(0.65), rate_func=linear)
            self.play(FadeIn(link), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        ip = MathTex(r"\langle f,g\rangle_2=\int\overline f\,g\,\mathrm d\mu", font_size=48).shift(UP * 1.6)
        hs = Tex(r"$L^2$ is a Hilbert space (\emph{Hilbertraum}); orthonormal basis $(f_k)$:", font_size=36).next_to(ip, DOWN, buff=0.5)
        pa = MathTex(r"f=\sum_k\langle f_k,f\rangle f_k,\qquad \|f\|^2=\sum_k|\langle f_k,f\rangle|^2\ \ \text{(Parseval)}",
                     font_size=42, color=HI).next_to(hs, DOWN, buff=0.5)
        with self.say("For p equal to two there is an inner product, the integral of f bar times g. L two is a Hilbert "
                      "space, with orthonormal bases and Parseval's identity; its most important basis comes in chapter "
                      "ten."):
            self.play(Write(ip), run_time=2)
            self.play(FadeIn(hs), run_time=1)
            self.play(Write(pa), run_time=2.5)
        self.clear_all()


# =========================================================================== 7
class M3C07Holomorphic(Chapter):
    TITLE = "Curve integrals and holomorphy"

    def construct(self):
        self.card(7, "Curve integrals and holomorphy", "Kurvenintegrale, holomorphe Funktionen")
        C = np.array([-3.6, -0.6, 0])
        field = lambda p: np.array([0.55 * np.sin((p[1] - C[1]) / 1.1) + 0.2, 0.5 * np.cos((p[0] - C[0]) / 1.3), 0])
        vf = ArrowVectorField(field, x_range=[C[0] - 3.2, C[0] + 3.2, 0.8], y_range=[C[1] - 2.6, C[1] + 2.6, 0.8],
                              length_func=lambda n: 0.55 * np.tanh(n), colors=[GREY_C, GREY_A])
        gam = CubicBezier(C + np.array([-2.6, -2.0, 0]), C + np.array([-1.5, 1.8, 0]), C + np.array([1.0, -2.2, 0]),
                          C + np.array([2.6, 1.9, 0])).set_stroke(HI, 5)
        tT = ValueTracker(0.02)
        dot = always_redraw(lambda: Dot(gam.point_from_proportion(tT.get_value()), color=HI))

        def tangent():
            t = tT.get_value()
            p0, p1 = gam.point_from_proportion(max(0, t - 0.01)), gam.point_from_proportion(min(1, t + 0.01))
            d = (p1 - p0) / max(1e-6, np.linalg.norm(p1 - p0))
            p = gam.point_from_proportion(t)
            return Arrow(p, p + 0.9 * d, buff=0, color=UPC, stroke_width=5, max_tip_length_to_length_ratio=0.3)

        tan = always_redraw(tangent)
        gl = MathTex(r"\gamma", font_size=36, color=HI).next_to(gam.get_end(), UP, buff=0.1)
        ci = MathTex(r"\int_\gamma\omega=\int_a^b\big\langle f(\gamma(t)),\gamma'(t)\big\rangle\,\mathrm dt",
                     font_size=38).move_to([3.4, 2.4, 0])
        om = MathTex(r"\omega=f_1\,\mathrm dx_1+f_2\,\mathrm dx_2", font_size=36).next_to(ci, DOWN, buff=0.35)
        rem = Tex(r"independent of the parametrisation\\ reversed path: sign flips", font_size=30, color=GREY_B).next_to(om, DOWN, buff=0.35)
        with self.say("Complex analysis rests on curve integrals, Kurvenintegrale. A one form, f one d x one plus f "
                      "two d x two, is integrated along a path gamma by inserting the path: the integral over t of "
                      "f at gamma of t, paired with the velocity gamma prime of t. It does not depend on the "
                      "parametrisation, and it changes sign when the path is reversed. For a force field, it is "
                      "the work."):
            self.play(Create(vf), Write(ci), run_time=2)
            self.play(Create(gam), FadeIn(gl), Write(om), run_time=1.5)
            self.add(dot, tan)
            self.play(tT.animate.set_value(0.98), FadeIn(rem), run_time=self.t_left(0.9), rate_func=linear)
        self.clear_all()

        # ---- exact and closed
        P, Q = C + np.array([-2.4, -1.8, 0]), C + np.array([2.4, 1.6, 0])
        Phi = lambda p: 0.25 * ((p[0] - C[0]) ** 2 - (p[1] - C[1]) ** 2)
        grad = lambda p: np.array([0.5 * (p[0] - C[0]), -0.5 * (p[1] - C[1]), 0]) * 0.5
        vf2 = ArrowVectorField(grad, x_range=[C[0] - 3.2, C[0] + 3.2, 0.8], y_range=[C[1] - 2.6, C[1] + 2.6, 0.8],
                               length_func=lambda n: 0.55 * np.tanh(n), colors=[GREY_C, GREY_A])
        p1 = CubicBezier(P, P + np.array([0.5, 3.2, 0]), Q + np.array([-2.5, 0.3, 0]), Q).set_stroke(HI, 5)
        p2 = CubicBezier(P, P + np.array([3.5, -0.6, 0]), Q + np.array([0.6, -2.8, 0]), Q).set_stroke(LOW, 5)
        dots = VGroup(Dot(P), Dot(Q), MathTex("p", font_size=32).next_to(P, DL, buff=0.05),
                      MathTex("q", font_size=32).next_to(Q, UR, buff=0.05))
        e1 = MathTex(r"\omega=\mathrm dF:\ \ \int_\gamma\mathrm dF=F(q)-F(p)", font_size=38).move_to([3.4, 2.5, 0])
        e2 = Tex(r"path independent, $\oint=0$", font_size=32, color=GREY_B).next_to(e1, DOWN, buff=0.25)
        e3 = MathTex(r"\text{closed:}\ \ \partial_1f_2=\partial_2f_1", font_size=38).next_to(e2, DOWN, buff=0.45)
        e4 = Tex(r"exact $\Rightarrow$ closed;\\ closed $\Rightarrow$ exact on star-shaped sets (Poincaré)",
                 font_size=30, color=HI).next_to(e3, DOWN, buff=0.35)
        with self.say("If the form is exact, the differential of a function F, the integral is F at the end minus "
                      "F at the start: independent of the path, and zero around every closed path. Exact forms "
                      "are closed: they satisfy the integrability condition, d one f two equals d two f one. The "
                      "Poincaré lemma gives the converse on star-shaped sets."):
            self.play(Create(vf2), FadeIn(dots), Write(e1), run_time=2)
            self.play(Create(p1), Create(p2), FadeIn(e2), run_time=2)
            self.play(Write(e3), run_time=1.5)
            self.play(FadeIn(e4), run_time=1.2)
        self.clear_all()

        # ---- winding form
        O = np.array([-3.6, -0.5, 0])
        wf = lambda p: (lambda d, r2: np.array([-d[1], d[0], 0]) / max(r2, 0.25))(p - O, np.sum((p - O)[:2] ** 2))
        vf3 = ArrowVectorField(wf, x_range=[O[0] - 3.0, O[0] + 3.0, 0.75], y_range=[O[1] - 2.8, O[1] + 2.8, 0.75],
                               length_func=lambda n: 0.5 * np.tanh(1.5 * n), colors=[GREY_C, GREY_A])
        hole = Circle(radius=0.12, color=WHITE, fill_color=BLACK, fill_opacity=1).move_to(O)
        phT = ValueTracker(0.0)
        circ = always_redraw(lambda: Arc(radius=1.9, start_angle=0, angle=max(phT.get_value(), 0.01), arc_center=O,
                                         color=HI, stroke_width=6))
        cd = always_redraw(lambda: Dot(O + 1.9 * np.array([np.cos(phT.get_value()), np.sin(phT.get_value()), 0]), color=HI))
        val = always_redraw(lambda: MathTex(rf"\int\omega={phT.get_value():.2f}", font_size=36, color=HI).move_to([3.3, -1.2, 0]))
        w = MathTex(r"\omega=\frac{-x_2\,\mathrm dx_1+x_1\,\mathrm dx_2}{x_1^2+x_2^2}\ \ \text{on}\ \mathbb R^2\setminus\{0\}",
                    font_size=36).move_to([3.0, 2.6, 0])
        w2 = Tex(r"closed, but $\oint_{|x|=r}\omega=2\pi\ne0$", font_size=34).next_to(w, DOWN, buff=0.35)
        w3 = MathTex(r"\oint_\gamma\omega=2\pi\cdot n_\gamma(0)\quad\text{(winding number)}", font_size=34,
                     color=GREY_B).move_to([3.3, -2.4, 0])
        with self.say("But not on every set. The winding form, minus x two d x one plus x one d x two, over x "
                      "squared, on the plane without the origin, is closed. Yet once around the circle it gives "
                      "two pi, not zero. Closed implies exact only where there is no hole. Around any closed path "
                      "it counts the turns: two pi times the winding number."):
            self.play(Create(vf3), FadeIn(hole), Write(w), run_time=2)
            self.play(FadeIn(w2), run_time=1)
            self.add(circ, cd, val)
            self.play(phT.animate.set_value(TAU), run_time=self.t_left(0.6), rate_func=linear)
            self.play(FadeIn(w3), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- holomorphic, Cauchy-Riemann
        hd = MathTex(r"f'(z)=\lim_{h\to0,\ h\in\mathbb C}\frac{f(z+h)-f(z)}{h}", font_size=38).move_to([-3.3, 2.5, 0])
        hdl = Tex(r"exists on open $U$: holomorphic (\emph{holomorph})", font_size=30, color=GREY_B).next_to(hd, DOWN, buff=0.2)
        cr = MathTex(r"f=u+iv:\quad \partial_xu=\partial_yv,\quad \partial_yu=-\partial_xv", font_size=38,
                     color=HI).move_to([-3.3, 0.6, 0])
        crl = Tex(r"Cauchy--Riemann (\emph{Cauchy-Riemannsche Differentialgleichungen})", font_size=26,
                  color=GREY_B).next_to(cr, DOWN, buff=0.2)
        ex = VGroup(MathTex(r"z^n,\ e^z,\ \sin z:\ \checkmark", font_size=36, color=GREEN),
                    MathTex(r"\overline z:\ \partial_xu=1\ne-1=\partial_yv", font_size=36, color=RED)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([-3.3, -1.5, 0])
        cl = MathTex(r"\text{CR}\iff f(z)\,\mathrm dz\ \text{closed}", font_size=38).move_to([-3.3, -3.1, 0])
        for m_ in (hd, hdl, cr, crl, ex, cl):
            m_.to_edge(LEFT, buff=0.5)
        # z -> z^2 bends a grid but keeps right angles
        G = np.array([3.6, -2.4, 0])
        s = 1.05

        def gl_(a, b):
            return Line(G + s * np.array([*a, 0]), G + s * np.array([*b, 0]), stroke_width=2.5).insert_n_curves(40)

        grid = VGroup(*[gl_((x, 0.4), (x, 1.5)).set_color(FC) for x in np.linspace(0.4, 1.5, 6)],
                      *[gl_((0.4, y), (1.5, y)).set_color(UPC) for y in np.linspace(0.4, 1.5, 6)])
        grid.shift(LEFT * 1.0 + UP * 0.2)
        zl = MathTex(r"z\mapsto z^2", font_size=34).move_to([5.6, 2.8, 0])

        def sq(p):
            z = complex(*((p - G) / s)[:2])
            w = z * z
            return G + s * np.array([w.real, w.imag, 0]) * 0.85
        with self.say("Now the complex plane. f is holomorphic, holomorph, if the complex derivative, the limit of the "
                      "difference quotient over complex h, exists at every point of an open set. For f equal to u plus "
                      "i v, that means real differentiability plus the Cauchy-Riemann equations: d x u equals d y v, "
                      "and d y u equals minus d x v. Powers of z and the exponential pass; z bar fails. And "
                      "Cauchy-Riemann says exactly that f of z d z is a closed form."):
            self.play(Write(hd), FadeIn(hdl), run_time=2)
            self.play(Create(grid), FadeIn(zl), run_time=1)
            self.play(grid.animate.shift(RIGHT * 1.0 + DOWN * 0.2), run_time=0.5)
            self.play(ApplyPointwiseFunction(sq, grid), Write(cr), FadeIn(crl), run_time=3)
            self.play(FadeIn(ex[0]), run_time=1)
            self.play(FadeIn(ex[1]), run_time=1.5)
            self.play(Write(cl), run_time=self.t_left(0.8, 0.8))
        self.clear_all()


# =========================================================================== 8
class M3C08Cauchy(Chapter):
    TITLE = "Cauchy's theorem and formula"

    def construct(self):
        self.card(8, "Cauchy's theorem and formula", "Cauchyscher Integralsatz und Integralformel")
        axes, to = plane([-3.0, -0.6, 0], 1.0, (-3.8 + 0j, 3.8 + 0j), (-3.0, 3.0))
        s = 0.3 + 0.2j
        reg = Circle(radius=3.0, stroke_width=0, fill_color=FC, fill_opacity=0.12).move_to(to(0))
        regl = Tex(r"$f$ holomorphic", font_size=28, color=FC).move_to(to(-2.3 + 2.6j))
        sing = cross(to(s))
        b1 = blob(to, s, 1.9, 0.35)
        small = ParametricFunction(lambda t: to(s + 0.7 * np.exp(1j * t)), t_range=[0, TAU], color=HI, stroke_width=4)
        b2 = blob(to, -1.6 - 1.4j, 0.7, 0.12, 1.0).set_color(LOW)
        pt = Dot(to(-1.6 - 1.4j), color=LOW, radius=0.05)
        t1 = Tex(r"homotopic paths: same integral", font_size=34).move_to([3.6, 2.4, 0])
        t2 = Tex(r"null-homotopic closed path: $\oint_\gamma f\,\mathrm dz=0$", font_size=34).next_to(t1, DOWN, buff=0.5)
        t3 = Tex(r"simply connected $U$: $f$ has an\\ antiderivative, $F'=f$", font_size=34).next_to(t2, DOWN, buff=0.5)
        hdr = Tex(r"Cauchy's integral theorem (\emph{Cauchyscher Integralsatz})", font_size=34, color=HI).to_edge(UP, buff=0.2)
        with self.say("Integrals of closed forms do not change under homotopy, and f d z is closed for holomorphic f. "
                      "That is Cauchy's integral theorem, Cauchyscher Integralsatz: deform the path freely, as long as "
                      "you stay where f is holomorphic. A closed path that contracts to a point inside that region "
                      "gives zero. On a simply connected set, every holomorphic function has an antiderivative."):
            self.play(FadeIn(hdr), FadeIn(reg), FadeIn(regl), Create(axes), FadeIn(sing), run_time=1.2)
            self.play(Create(b1), FadeIn(t1), run_time=1.5)
            self.play(Transform(b1, small), run_time=2.5)
            self.play(Create(b2), FadeIn(t2), run_time=1.5)
            self.play(Transform(b2, pt), run_time=2)
            self.play(FadeIn(t3), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        wh = MathTex(r"\oint_{\partial B_r(z_0)}(z-z_0)^n\,\mathrm dz=\begin{cases}2\pi i,& n=-1\\ 0,& n\ne-1\end{cases}",
                     font_size=54)
        whb = self.boxed(wh)
        whl = Tex(r"$\gamma(\varphi)=z_0+re^{i\varphi}$: $\ \int_0^{2\pi}r^{n+1}e^{i(n+1)\varphi}\,i\,\mathrm d\varphi$",
                  font_size=34, color=GREY_B).next_to(whb, DOWN, buff=0.4)
        with self.say("The one integral to know by heart: around a circle about z zero, z minus z zero to the n "
                      "integrates to two pi i if n is minus one, and to zero for every other integer n. Insert the "
                      "circle, and only for n equal to minus one does the phase stop rotating."):
            self.play(Write(wh), run_time=3)
            self.play(Create(whb[1]), FadeIn(whl), run_time=1.5)
        self.clear_all()

        # ---- Cauchy's integral formula
        O = np.array([-3.4, -0.6, 0])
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
        cf = MathTex(r"f(z)=\frac1{2\pi i}\oint_{\partial B_r(a)}\frac{f(\xi)}{\xi-z}\,\mathrm d\xi", font_size=40).move_to([3.5, 1.9, 0])
        cfd = MathTex(r"f^{(k)}(z)=\frac{k!}{2\pi i}\oint_{\partial B_r(a)}\frac{f(\xi)}{(\xi-z)^{k+1}}\,\mathrm d\xi",
                      font_size=36).move_to([3.5, -0.2, 0])
        cfl = Tex(r"$\overline B_r(a)\subset U$, $\ z\in B_r(a)$", font_size=30, color=GREY_B).next_to(cf, DOWN, buff=0.25)
        cfk = Tex(r"boundary values fix everything inside;\\ holomorphic functions are $C^\infty$", font_size=30,
                  color=HI).move_to([3.3, -2.2, 0])
        with self.say("From it follows Cauchy's integral formula. If the closed disc lies in the domain, then f at an "
                      "inner point z is one over two pi i times the integral of f of xi over xi minus z around the "
                      "circle. The values on the boundary fix the values inside. Differentiating under the integral "
                      "gives every derivative: k factorial over two pi i, times the integral of f of xi over xi "
                      "minus z, to the k plus one."):
            self.play(FadeIn(disc), FadeIn(al), FadeIn(zd), FadeIn(zl), run_time=1)
            self.add(ln, xi, xl)
            self.play(Write(cf), FadeIn(cfl), tT.animate.set_value(0.3 + PI), run_time=3, rate_func=linear)
            self.play(Write(cfd), tT.animate.set_value(0.3 + 2 * PI), run_time=self.t_left(0.6), rate_func=linear)
            self.play(FadeIn(cfk), tT.animate.set_value(0.3 + 3 * PI), run_time=self.t_left(0.9), rate_func=linear)
        self.clear_all()

        # ---- power series: radius = distance to nearest singularity
        axes, to = plane([-2.8, -0.4, 0], 1.7, (-2.3 + 0j, 2.3 + 0j), (-2.0, 2.0))
        poles = VGroup(cross(to(1j)), cross(to(-1j)))
        pl = VGroup(MathTex("i", font_size=32).next_to(to(1j), RIGHT, buff=0.15),
                    MathTex("-i", font_size=32).next_to(to(-1j), RIGHT, buff=0.15))
        rT = ValueTracker(0.15)
        disc = always_redraw(lambda: Circle(radius=1.7 * rT.get_value(), color=HI, stroke_width=4, fill_color=HI,
                                            fill_opacity=0.15).move_to(to(0)))
        seg = Line(to(-1), to(1), color=LOW, stroke_width=8)
        segl = MathTex(r"(-1,1)", font_size=30, color=LOW).next_to(to(-1.5), DOWN, buff=0.2)
        ps = MathTex(r"\frac1{1+z^2}=\sum_{n=0}^\infty(-1)^nz^{2n},\quad |z|<1", font_size=40).move_to([3.5, 2.2, 0])
        an = MathTex(r"a_n=\frac{f^{(n)}(a)}{n!}=\frac1{2\pi i}\oint\frac{f(\xi)}{(\xi-a)^{n+1}}\,\mathrm d\xi",
                     font_size=34).move_to([3.7, 0.6, 0])
        idt = Tex(r"identity theorem: $f=g$ on a set with an\\ accumulation point in connected $U$\\ $\Rightarrow f=g$ on $U$",
                  font_size=30, color=GREY_B).move_to([3.5, -1.6, 0])
        with self.say("So holomorphic functions are analytic: on every disc inside the domain, they equal their "
                      "Taylor series, and the radius of convergence reaches out to the nearest singularity. One "
                      "over one plus z squared has poles at plus and minus i. Its series around zero has radius "
                      "one, which is why the real Taylor series of one over one plus x squared stops at one. And by "
                      "the identity theorem, two holomorphic functions on a connected set agree everywhere once "
                      "they agree on a set with an accumulation point."):
            self.play(Create(axes), FadeIn(poles), FadeIn(pl), Write(an), run_time=2)
            self.add(disc)
            self.play(rT.animate.set_value(1.0), run_time=self.t_left(0.3), rate_func=rate_functions.ease_out_sine)
            self.play(Write(ps), Create(seg), FadeIn(segl), run_time=2.5)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(idt), run_time=1.5)
        self.clear_all()


# =========================================================================== 9
class M3C09Residues(Chapter):
    TITLE = "Laurent series and residues"

    def construct(self):
        self.card(9, "Laurent series and residues", "Laurent-Reihen, Residuensatz")
        O = np.array([-4.4, 0.2, 0])
        ann = Annulus(inner_radius=0.7, outer_radius=2.0, fill_color=FC, fill_opacity=0.25, stroke_width=0).move_to(O)
        c1 = Circle(radius=0.7, color=FC).move_to(O)
        c2 = Circle(radius=2.0, color=FC).move_to(O)
        ad = cross(O)
        lf = MathTex(r"f(z)=\sum_{n=-\infty}^{\infty}a_n(z-a)^n", font_size=40).move_to([2.6, 2.7, 0])
        lp = Tex(r"negative powers: principal part (\emph{Hauptteil})", font_size=30, color=GREY_B).next_to(lf, DOWN, buff=0.2)
        rows = VGroup(
            Tex(r"removable (\emph{hebbar}): no negative powers, e.g.\ $\frac{\sin z}{z}$", font_size=32),
            Tex(r"pole of order $k$ (\emph{Pol}): $a_{-k}\ne0$, nothing below, e.g.\ $\frac1{z^2}$", font_size=32),
            Tex(r"essential (\emph{wesentlich}): infinitely many, e.g.\ $e^{1/z}$", font_size=32),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([2.0, -0.5, 0])
        rows[0].set_color(GREEN)
        rows[1].set_color(UPC)
        rows[2].set_color(RED)
        lu = Tex(r"unique on each annulus", font_size=30, color=FC).next_to(c2, DOWN, buff=0.25)
        with self.say("Around an isolated singularity, a holomorphic function has a Laurent series, Laurent-Reihe, with "
                      "negative powers too, unique on each annulus. Its principal part, the Hauptteil, classifies the "
                      "singularity. No negative powers: removable, hebbar. Finitely many, down to minus k: a pole of "
                      "order k. Infinitely many: essential, wesentlich, like e to the one over z at zero."):
            self.play(FadeIn(ann), Create(c1), Create(c2), FadeIn(ad), Write(lf), run_time=2)
            self.play(FadeIn(lp), FadeIn(lu), run_time=1)
            for r in rows:
                self.play(FadeIn(r, shift=RIGHT * 0.2), run_time=1)
                self.wait(self.t_left(0.25))
        self.clear_all()

        rd = MathTex(r"\operatorname{Res}_sf=\frac1{2\pi i}\oint_{\partial B_\rho(s)}f(z)\,\mathrm dz=a_{-1}",
                     font_size=48).to_edge(UP, buff=0.5)
        rules = VGroup(
            MathTex(r"\text{simple pole:}\ \ \lim_{z\to s}(z-s)f(z)\ \ \text{or}\ \ \frac{g(s)}{h'(s)}", font_size=38),
            MathTex(r"\text{pole of order } k:\ \ \frac{1}{(k-1)!}\frac{\mathrm d^{k-1}}{\mathrm dz^{k-1}}\Big[(z-s)^kf(z)\Big]_{z=s}",
                    font_size=38),
            MathTex(r"\text{essential: read } a_{-1}\text{ off the Laurent series}", font_size=38),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45).shift(DOWN * 0.6)
        with self.say("Integrate the Laurent series term by term around the singularity. By the workhorse integral, "
                      "only a minus one survives: the residue, Residuum. At a simple pole it is the limit of z minus s "
                      "times f, or g over h prime for a quotient. At a pole of order k, differentiate z minus s to the "
                      "k times f, k minus one times, and divide by k minus one factorial."):
            self.play(Write(rd), run_time=3)
            for r in rules:
                self.play(FadeIn(r, shift=UP * 0.2), run_time=1.2)
                self.wait(self.t_left(0.3))
        self.clear_all()

        # ---- residue theorem: shrink the contour onto the poles
        axes, to = plane([-2.6, -0.5, 0], 1.0, (-4.2 + 0j, 4.0 + 0j), (-3.2, 3.2))
        ps = [-1.2 + 0.8j, 0.9 + 1.1j, 0.2 - 1.0j]
        out = 2.6 - 2.2j
        crs = VGroup(*[cross(to(p)) for p in ps], cross(to(out), color=GREY_B))
        big = ParametricFunction(lambda t: to(-0.05 + 0.2j + (2.5 + 0.3 * np.sin(2 * t) + 0.15 * np.cos(3 * t)) * np.exp(1j * t)),
                                 t_range=[0, TAU], color=HI, stroke_width=4)
        smalls = VGroup(*[Circle(radius=0.38, color=HI, stroke_width=4).move_to(to(p)) for p in ps])
        labs = VGroup(*[MathTex(rf"\operatorname{{Res}}_{{s_{i + 1}}}", font_size=28, color=HI).next_to(to(p), UR, buff=0.25)
                        for i, p in enumerate(ps)])
        rt = MathTex(r"\oint_\gamma f\,\mathrm dz=2\pi i\sum_{s}n_\gamma(s)\,\operatorname{Res}_sf", font_size=42,
                     color=HI).move_to([3.6, 2.2, 0])
        rtl = Tex(r"$\gamma$ closed, null-homotopic in $U$,\\ avoiding the singularities\\ (\emph{Residuensatz})",
                  font_size=30, color=GREY_B).next_to(rt, DOWN, buff=0.35)
        with self.say("The residue theorem, Residuensatz. For a closed path that is null-homotopic in the domain "
                      "and avoids the singularities, the integral of f is two pi i times the sum of the residues, "
                      "each weighted by its winding number. Picture it as shrinking the contour onto small circles "
                      "around the poles inside; the pole outside never contributes."):
            self.play(Create(axes), FadeIn(crs), Create(big), run_time=1.5)
            self.play(Write(rt), FadeIn(rtl), run_time=2.5)
            self.play(ReplacementTransform(big, smalls), run_time=2.5)
            self.play(FadeIn(labs), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- real integrals: the semicircle
        u = 1.3
        axes, to = plane([-2.6, -1.6, 0], u, (-3.4 + 0j, 3.4 + 0j), (-0.9, 3.2))
        pu, pd = cross(to(1j)), cross(to(-1j))
        pul = MathTex("i", font_size=30).next_to(to(1j), RIGHT, buff=0.15)
        RT = ValueTracker(1.4)

        def contour():
            R = RT.get_value()
            seg = Line(to(-R), to(R), color=HI, stroke_width=5)
            arc = Arc(radius=u * R, start_angle=0, angle=PI, arc_center=to(0), color=UPC, stroke_width=5)
            return VGroup(seg, arc)

        cont = always_redraw(contour)
        Rl = always_redraw(lambda: MathTex("R", font_size=30, color=UPC).next_to(to(RT.get_value() * np.exp(0.8j)), UR, buff=0.08))
        bnd = always_redraw(lambda: MathTex(rf"\Big|\int_{{\text{{arc}}}}\Big|\le\pi R\cdot\frac1{{R^2-1}}={PI * RT.get_value() / (RT.get_value() ** 2 - 1):.2f}",
                                            font_size=32, color=UPC).move_to([3.8, 0.9, 0]))
        r1 = MathTex(r"\int_{-\infty}^\infty\frac{\mathrm dx}{1+x^2}=2\pi i\operatorname{Res}_i=2\pi i\cdot\frac1{2i}=\pi",
                     font_size=34).move_to([3.4, 2.6, 0])
        r1.scale_to_fit_width(min(r1.width, 7.0))
        r2 = MathTex(r"\int_{-\infty}^\infty\frac{\cos x}{1+x^2}\,\mathrm dx=\operatorname{Re}\,2\pi i\operatorname{Res}_i\frac{e^{iz}}{1+z^2}=\frac\pi e",
                     font_size=32).move_to([3.3, -0.5, 0])
        r2.scale_to_fit_width(min(r2.width, 7.0))
        jl = Tex(r"Jordan: $\big|\int_{\text{arc}}f e^{i\omega z}\,\mathrm dz\big|\le\frac{\pi}{\omega}\max_{\text{arc}}|f|$", font_size=30,
                 color=GREY_B).next_to(r2, DOWN, buff=0.25)
        tr = MathTex(r"\int_0^{2\pi}\!f(\cos\varphi,\sin\varphi)\,\mathrm d\varphi:\ \ z=e^{i\varphi},\ "
                     r"\cos\varphi=\tfrac12(z+\tfrac1z),\ \mathrm d\varphi=\tfrac{\mathrm dz}{iz}", font_size=30)
        tr.scale_to_fit_width(min(tr.width, 8.4)).to_corner(DR, buff=0.3)
        with self.say("This evaluates real integrals. If the denominator of a rational function has degree at least two "
                      "more than the numerator, close the real line with a semicircle in the upper half plane. On the "
                      "arc, f falls like one over R squared while the arc is only pi R long, so its contribution "
                      "vanishes. The line integral is two pi i times the residues in the upper half plane. For one over "
                      "one plus x squared, the residue at i is one over two i, and the integral is pi."):
            self.play(Create(axes), FadeIn(pu), FadeIn(pd), FadeIn(pul), run_time=1)
            self.add(cont, Rl, bnd)
            self.play(RT.animate.set_value(3.2), run_time=self.t_left(0.6), rate_func=linear)
            self.play(Write(r1), run_time=self.t_left(0.8, 0.8))
        with self.say("With a factor e to the i omega x and omega positive, Jordan's lemma bounds the arc by pi over "
                      "omega times the maximum of f, so slower decay suffices: the integral of cosine x over one plus x "
                      "squared is pi over e. Integrals over a full period of sine and cosine become unit circle "
                      "integrals, with z equal to e to the i phi."):
            self.play(FadeOut(bnd), RT.animate.set_value(1.6), run_time=1.2)
            self.play(Write(r2), run_time=2.0)
            self.play(FadeIn(jl), run_time=1.3)
            self.wait(self.t_left(0.35))
            self.play(FadeIn(tr), run_time=1.5)
        self.clear_all()


# =========================================================================== 10
class M3C10Fourier(Chapter):
    TITLE = "Fourier techniques"

    def construct(self):
        self.card(10, "Fourier techniques", "Fourier-Reihen und Fourier-Transformation")
        ax = ax_plain([0, TAU, PI], [-0.35, 1.35, 1], 8.6, 3.6).move_to([-2.2, -1.2, 0])
        xl = VGroup(MathTex(r"\pi", font_size=28).next_to(ax.c2p(PI, -0.35), DOWN, buff=0.1),
                    MathTex(r"2\pi", font_size=28).next_to(ax.c2p(TAU, -0.35), DOWN, buff=0.1))
        sq = VGroup(Line(ax.c2p(0, 1), ax.c2p(PI, 1)), Line(ax.c2p(PI, 0), ax.c2p(TAU, 0))).set_stroke(FC, 4)
        NT = ValueTracker(1)

        def PN(x, N):
            s = 0.5 + 0 * x
            for k in range(1, N + 1, 2):
                s = s + 2 / (PI * k) * np.sin(k * x)
            return s

        ps = always_redraw(lambda: ax.plot(lambda x: PN(x, int(NT.get_value())), x_range=[0, TAU, 0.01], color=HI, stroke_width=3))
        nl = always_redraw(lambda: MathTex(rf"P_N f,\ N={int(NT.get_value())}", font_size=34, color=HI).move_to(ax.c2p(5.0, 1.15)))
        fl = MathTex(r"f=1_{[0,\pi]}", font_size=34, color=FC).move_to(ax.c2p(1.6, 1.25))
        d = VGroup(
            MathTex(r"e_k(x)=\frac{e^{ikx}}{\sqrt{2\pi}},\ k\in\mathbb Z", font_size=36),
            MathTex(r"c_k(f)=\langle e_k,f\rangle_2", font_size=36),
            MathTex(r"P_Nf=\sum_{|k|\le N}c_k(f)\,e_k", font_size=36),
            MathTex(r"\|f-P_Nf\|_2\to0", font_size=36, color=HI),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([4.6, 0.6, 0])
        hdr = Tex(r"complete orthonormal basis of $L^2([0,2\pi])$", font_size=34, color=HI).to_edge(UP, buff=0.3)
        with self.say("On zero to two pi, the functions e k, e to the i k x over root two pi, form a complete "
                      "orthonormal basis of L two. The coefficient c k of f is the inner product of e k with f. The "
                      "partial sum up to N is the orthogonal projection onto the trigonometric polynomials, the best "
                      "approximation of that degree, and it converges to f in the L two norm, even across jumps."):
            self.play(FadeIn(hdr), Create(ax), FadeIn(xl), Create(sq), FadeIn(fl), run_time=1.5)
            self.play(FadeIn(d[0]), FadeIn(d[1]), run_time=1.5)
            self.add(ps, nl)
            self.play(FadeIn(d[2]), run_time=1)
            self.play(NT.animate.set_value(41), FadeIn(d[3]), run_time=self.t_left(0.9), rate_func=rate_functions.ease_in_quad)
        self.clear_all()

        # ---- Parseval and series
        pv = MathTex(r"\|f\|_2^2=\sum_{k\in\mathbb Z}|c_k(f)|^2", font_size=48).to_edge(UP, buff=0.5)
        pvl = Tex(r"Parseval", font_size=32, color=GREY_B).next_to(pv, RIGHT, buff=0.4)
        ax = ax_plain([0, TAU, PI], [0, 10.5, 5], 6.2, 2.9).move_to([-3.6, -1.3, 0])
        g = ax.plot(lambda x: (x - PI) ** 2, x_range=[0, TAU, 0.02], color=FC, stroke_width=5)
        g3 = ax.plot(lambda x: PI ** 2 / 3 + sum(4 * np.cos(k * x) / k ** 2 for k in range(1, 4)), x_range=[0, TAU, 0.02],
                     color=HI, stroke_width=2.5)
        gl = MathTex(r"(x-\pi)^2", font_size=32, color=FC).move_to(ax.c2p(PI, 8.0))
        s1 = MathTex(r"(x-\pi)^2=\frac{\pi^2}3+\sum_{k\ge1}\frac{4\cos kx}{k^2}", font_size=38).move_to([3.4, 0.9, 0])
        s2 = MathTex(r"x=0:\ \ \sum_{k\ge1}\frac1{k^2}=\frac{\pi^2}6", font_size=38, color=HI).next_to(s1, DOWN, buff=0.4)
        s3 = MathTex(r"\text{Parseval}:\ \ \sum_{k\ge1}\frac1{k^4}=\frac{\pi^4}{90}", font_size=38, color=HI).next_to(s2, DOWN, buff=0.4)
        with self.say("Parseval: the squared norm of f is the sum of the squared moduli of its coefficients. That "
                      "evaluates series. On zero to two pi, x minus pi squared is pi squared over three plus the sum of "
                      "four cosine k x over k squared. At x equal to zero, this gives the sum of one over k squared: pi "
                      "squared over six. Parseval gives the sum of one over k to the fourth: pi to the fourth over "
                      "ninety."):
            self.play(Write(pv), FadeIn(pvl), run_time=2)
            self.play(Create(ax), Create(g), FadeIn(gl), run_time=1.2)
            self.play(Write(s1), Create(g3), run_time=2.5)
            self.wait(self.t_left(0.3))
            self.play(Write(s2), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(Write(s3), run_time=1.5)
        self.clear_all()

        # ---- decay and derivatives
        ax = ax_plain([0, 12.5, 1], [0, 0.9, 0.1], 6.4, 3.2).move_to([-3.4, -0.9, 0])
        jump = VGroup(*[box(ax, k - 0.42, k - 0.02, abs(1 - (-1) ** k) / (np.sqrt(TAU) * k), UPC, op=0.7) for k in range(1, 13)])
        smooth = VGroup(*[box(ax, k + 0.02, k + 0.42, 2 / np.sqrt(TAU) / k ** 2, LOW, op=0.7) for k in range(1, 13)])
        kl = MathTex("k", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1)
        jl = Tex(r"jump: $|c_k|\sim 1/k$", font_size=30, color=UPC).move_to(ax.c2p(8.0, 0.8))
        sl = Tex(r"$(x-\pi)^2$: $\sim 1/k^2$ (scaled)", font_size=30, color=LOW).move_to(ax.c2p(8.0, 0.65))
        e1 = MathTex(r"c_k(f')=ik\,c_k(f)", font_size=40).move_to([3.6, 2.4, 0])
        e2 = MathTex(r"-\Delta e_k=k^2e_k", font_size=40).next_to(e1, DOWN, buff=0.4)
        e3 = MathTex(r"i\partial_t\psi=-\Delta\psi:\ \ c_k(t)=e^{-itk^2}c_k(0)", font_size=36, color=HI).next_to(e2, DOWN, buff=0.4)
        e4 = Tex(r"$\sum_k|c_k|<\infty$: uniform convergence", font_size=30, color=GREY_B).next_to(e3, DOWN, buff=0.4)
        with self.say("Smoothness gives decay. Each derivative multiplies c k by i k, so a jump leaves coefficients of "
                      "order one over k, a kink one over k squared. Derivatives become multiplications: e k is an "
                      "eigenfunction of minus the Laplacian with eigenvalue k squared, and the Schrödinger equation on "
                      "the ring is solved coefficient by coefficient: c k of t is e to the minus i t k squared, times c "
                      "k of zero."):
            self.play(Create(ax), FadeIn(kl), FadeIn(jump), FadeIn(jl), run_time=1.5)
            self.play(FadeIn(smooth), FadeIn(sl), Write(e1), run_time=2)
            self.wait(self.t_left(0.3))
            self.play(Write(e2), run_time=1.5)
            self.play(Write(e3), run_time=2)
            self.play(FadeIn(e4), run_time=1)
        self.clear_all()

        # ---- Fourier transform: Gaussian pair
        ft = MathTex(r"\hat f(k)=\frac1{(2\pi)^{d/2}}\int_{\mathbb R^d}e^{-ik\cdot x}f(x)\,\mathrm dx", font_size=42).to_edge(UP, buff=0.35)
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
        with self.say("On the whole line, sums become integrals: the Fourier transform, f hat of k, is one over root "
                      "two pi to the d, times the integral of e to the minus i k x times f. For integrable f it is "
                      "continuous and vanishes at infinity; it inverts when f hat is integrable too; and by Plancherel "
                      "it extends to a unitary map of L two. The Gaussian is its own transform: squeeze it, and the "
                      "transform widens."):
            self.play(Write(ft), run_time=2.5)
            self.play(FadeIn(props), run_time=1.2)
            self.play(Create(a1), Create(a2), FadeIn(l1), FadeIn(l2), FadeIn(arr), run_time=1)
            self.add(g1, g2, al)
            self.play(aT.animate.set_value(3.0), run_time=self.t_left(0.5))
            self.play(aT.animate.set_value(0.45), run_time=self.t_left(0.9))
        self.clear_all()


# =========================================================================== 11
class M3C11Summary(Chapter):
    TITLE = "M3 on one screen"

    def construct(self):
        title = Tex("M3 on one screen", font_size=54).to_edge(UP, buff=0.3)
        items = [
            r"\underline{\int}f=\overline{\int}f\ \ \text{(Riemann)}",
            r"\mu\big(\textstyle\bigcup_n A_n\big)=\sum_n\mu(A_n),\ \ \lambda(\mathbb Q)=0",
            r"\int f\,\mathrm d\mu=\sup_{t\le f}\int t\,\mathrm d\mu",
            r"0\le f_n\nearrow f\Rightarrow\int f_n\to\int f",
            r"\int\liminf f_n\le\liminf\int f_n",
            r"|f_n|\le g\in L^1\Rightarrow\lim\int f_n=\int\lim f_n",
            r"\int\!\!\int|f|<\infty\Rightarrow\text{any order}",
            r"\int_V f=\int_U f\circ\phi\,|\det\mathrm d\phi|",
            r"P(A)=\int_A f\,\mathrm d\lambda,\ \ \text{Bin}\to\text{Poi}",
            r"\|fg\|_1\le\|f\|_p\|g\|_q,\ \ L^p\ \text{complete}",
            r"\partial_xu=\partial_yv,\ \ \partial_yu=-\partial_xv",
            r"f(z)=\frac1{2\pi i}\oint\frac{f(\xi)}{\xi-z}\,\mathrm d\xi",
            r"\oint_\gamma f\,\mathrm dz=2\pi i\sum_s n_\gamma(s)\operatorname{Res}_sf",
            r"\|f\|_2^2=\sum_k|c_k|^2,\ \ \hat f(k)=\tfrac{1}{(2\pi)^{d/2}}\int e^{-ikx}f",
        ]
        cells = VGroup(*[MathTex(s, font_size=30) for s in items])
        grid = VGroup(*[VGroup(*cells[i * 7:(i + 1) * 7]).arrange(DOWN, buff=0.4, aligned_edge=LEFT) for i in (0, 1)])
        grid.arrange(RIGHT, buff=0.9, aligned_edge=UP)
        grid.scale_to_fit_width(min(grid.width, 12.8))
        if grid.height > 6.2:
            grid.scale_to_fit_height(6.2)
        grid.next_to(title, DOWN, buff=0.45)
        with self.say("Here is the course on one screen. Riemann and its limits. Sigma additive measures and null "
                      "sets. The Lebesgue integral as a supremum over simple functions. Monotone convergence, Fatou "
                      "and dominated convergence. Fubini, Tonelli and the change of variables, densities and the "
                      "Poisson limit. Hölder and complete L p spaces. Cauchy-Riemann, Cauchy's formula, the residue "
                      "theorem. Parseval and the Fourier transform."):
            self.play(Write(title), run_time=1)
            self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.15) for c in cells], lag_ratio=0.35), run_time=self.t_left())
        with self.say("For each line, know the hypotheses as well as the formula: most exam points are lost on a "
                      "missing majorant or a forgotten integrability check. Pause here and find the lines you cannot "
                      "state yet. Those are your next lessons."):
            self.play(Circumscribe(grid, color=YELLOW, buff=0.2), run_time=2)
        self.wait(1.5)
        self.play(FadeOut(Group(*self.mobjects)))
