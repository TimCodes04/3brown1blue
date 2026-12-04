"""M3 Mathematik (Deckert), 3-minute chapter videos for chapters 0-5
(Riemann review, measure theory, Lebesgue integral, convergence theorems, Fubini and change of
variables, Lebesgue spaces).  Visuals partly copied from m3_overview_a.py / m3_overview_b.py."""
from chapter_common import *
from scipy.special import sici

FC = BLUE_C       # the function / integrand
LOW = TEAL_C      # lower step functions, simple functions
UPC = ORANGE      # upper step functions
HI = YELLOW       # highlights


def ax_plain(xr, yr, xl, yl, **kw):
    return Axes(x_range=xr, y_range=yr, x_length=xl, y_length=yl,
                axis_config={"include_ticks": False}, **kw)


def box(ax, a, b, h, color, op=0.4, sw=1):
    return Polygon(ax.c2p(a, 0), ax.c2p(b, 0), ax.c2p(b, h), ax.c2p(a, h),
                   stroke_color=color, stroke_width=sw, fill_color=color, fill_opacity=op)


def runs(mask, xs):
    """Maximal runs [x_i, x_j] of consecutive True entries."""
    out, i, n = [], 0, len(xs)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((xs[i], xs[j]))
            i = j + 1
        else:
            i += 1
    return out


# =========================================================================== c00
class M3Ch00Riemann(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c00"
    TITLE = "Review: the Riemann integral"

    def construct(self):
        self.intro("Wiederholung: Riemann-Integral",
                   "Before Lebesgue, we revisit the integral you know: step functions that squeeze a function "
                   "from below and above. Sheet zero drills this squeeze, uniform continuity, and the limits "
                   "that Riemann cannot handle.")

        # ---- step functions, lower and upper integral, worked example f(x) = x
        ax = ax_plain([0, 1.05, 1], [0, 1.1, 1], 5.6, 5.0).move_to([-3.7, -0.7, 0])
        labs = VGroup(MathTex("0", font_size=28).next_to(ax.c2p(0, 0), DOWN, buff=0.12),
                      MathTex("1", font_size=28).next_to(ax.c2p(1, 0), DOWN, buff=0.12),
                      MathTex("1", font_size=28).next_to(ax.c2p(0, 1), LEFT, buff=0.12))
        graph = ax.plot(lambda x: x, x_range=[0, 1], color=FC, stroke_width=4)
        fl = MathTex(r"f(x)=x", font_size=32, color=FC).next_to(ax.c2p(1, 1), RIGHT, buff=0.1).shift(DOWN * 0.3)

        def steps(n, lower):
            g = VGroup()
            for k in range(1, n + 1):
                h = (k - 1) / n if lower else k / n
                g.add(box(ax, (k - 1) / n, k / n, h, LOW if lower else UPC, op=0.55 if lower else 0.2))
            return g

        d1 = MathTex(r"\underline{\int} f=\sup_{\varphi\le f}\int\varphi", font_size=36, color=LOW)
        d2 = MathTex(r"\overline{\int} f=\inf_{\psi\ge f}\int\psi", font_size=36, color=UPC)
        d3 = Tex(r"integrable $\iff\ \underline{\int} f=\overline{\int} f$", font_size=34)
        defs = VGroup(d1, d2, d3).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.0, 2.3, 0])
        tdef = MathTex(r"\varphi\in\mathcal T:\ \int\varphi=\sum_k h_k\,(x_k-x_{k-1})", font_size=34,
                       color=GREY_B).move_to([3.0, 0.4, 0])
        lo, up = steps(4, True), steps(4, False)
        with self.say("A step function, Treppenfunktion, is constant on the open pieces of a partition, and its "
                      "integral is the sum of heights times lengths. The lower integral is the supremum over step "
                      "functions below f, the upper integral the infimum over step functions above. If the two "
                      "agree, f is Riemann integrable."):
            self.play(Create(ax), FadeIn(labs), Create(graph), FadeIn(fl), run_time=1.5)
            self.play(Write(tdef), run_time=1.5)
            self.play(FadeIn(lo), Write(d1), run_time=1.5)
            self.play(FadeIn(up), Write(d2), run_time=1.5)
            self.play(Write(d3), run_time=self.t_left(0.9))

        w1 = MathTex(r"\int\varphi_n=\sum_{k=1}^n\frac{k-1}{n}\cdot\frac1n=\frac{n-1}{2n}", font_size=34, color=LOW)
        w2 = MathTex(r"\int\psi_n=\sum_{k=1}^n\frac{k}{n}\cdot\frac1n=\frac{n+1}{2n}", font_size=34, color=UPC)
        w3 = MathTex(r"\int\psi_n-\int\varphi_n=\frac1n\to0\ \Rightarrow\ \int_0^1x\,\mathrm dx=\frac12",
                     font_size=34, color=HI)
        work = VGroup(w1, w2, w3).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.0, -1.2, 0])
        nT = ValueTracker(4)
        live = always_redraw(lambda: MathTex(
            rf"n={int(nT.get_value())}:\ \ {(nT.get_value() - 1) / (2 * nT.get_value()):.4f}\le\int f\le"
            rf"{(nT.get_value() + 1) / (2 * nT.get_value()):.4f}", font_size=32).move_to([3.0, -3.3, 0]))
        with self.say("The sheet type: f of x equals x on zero to one, cut into n equal pieces. On the k-th piece "
                      "the best lower step is k minus one over n, the best upper step k over n. Summing gives n "
                      "minus one over two n below and n plus one over two n above. The gap is one over n, which "
                      "tends to zero, so f is integrable with integral one half."):
            self.play(FadeOut(tdef), FadeIn(live), run_time=0.8)
            self.play(Write(w1), run_time=2)
            self.play(Write(w2), run_time=2)
            for n in (8, 16, 32):
                nT.set_value(n)
                self.play(Transform(lo, steps(n, True)), Transform(up, steps(n, False)), run_time=self.t_left(0.22))
            self.play(Write(w3), run_time=self.t_left(0.9))
        self.clear_all()

        # ---- Dirichlet function
        axd = ax_plain([0, 1, 1], [0, 1.3, 1], 5.4, 3.2).move_to([-2.6, 0.4, 0])
        rng = np.random.default_rng(3)
        qs = sorted({i / d for d in range(1, 14) for i in range(0, d + 1)})
        rat = VGroup(*[Dot(axd.c2p(q, 1), radius=0.035, color=HI) for q in qs])
        irr = VGroup(*[Dot(axd.c2p(x, 0), radius=0.035, color=FC) for x in rng.uniform(0, 1, 70)])
        psi = Line(axd.c2p(0, 1.12), axd.c2p(1, 1.12), color=UPC, stroke_width=4)
        phi = Line(axd.c2p(0, -0.08), axd.c2p(1, -0.08), color=LOW, stroke_width=4)
        l1 = MathTex(r"1\ \text{on }\mathbb Q", font_size=30, color=HI).next_to(axd.c2p(0, 1), LEFT, buff=0.2)
        l0 = MathTex(r"0\ \text{else}", font_size=30, color=FC).next_to(axd.c2p(0, 0), LEFT, buff=0.2)
        dl = MathTex(r"D=1_{\mathbb Q\cap[0,1]}", font_size=44).move_to([3.5, 1.6, 0])
        dv = MathTex(r"\overline{\int} D=1", r"\ \ne\ ", r"\underline{\int} D=0", font_size=44).next_to(dl, DOWN, buff=0.5)
        dv[0].set_color(UPC)
        dv[2].set_color(LOW)
        unb = Tex(r"also never integrable: unbounded $f$ (no step function above)", font_size=32,
                  color=GREY_B).move_to([0, -2.6, 0])
        with self.say("The standard counterexample is the Dirichlet function, one on the rationals and zero "
                      "elsewhere. Every open interval contains both kinds of points, so every upper step "
                      "function is at least one and every lower one at most zero. Upper integral one, lower "
                      "integral zero: not integrable. Unbounded functions fail too."):
            self.play(Create(axd), FadeIn(l1), FadeIn(l0), Write(dl), run_time=1.5)
            self.play(LaggedStart(FadeIn(rat, lag_ratio=0.02), FadeIn(irr, lag_ratio=0.02), lag_ratio=0.5),
                      run_time=2.5)
            self.play(Create(psi), Create(phi), run_time=1.5)
            self.play(Write(dv), run_time=1.5)
            self.play(FadeIn(unb), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- uniform continuity: 1/x on (0, 1]
        q1 = MathTex(r"\text{continuous:}\quad", r"\forall p", r"\ \forall\varepsilon\ \exists\delta", r"\ \ \forall x:",
                     r"\ |x-p|<\delta\Rightarrow|f(x)-f(p)|<\varepsilon", font_size=34)
        q2 = MathTex(r"\text{uniformly:}\quad", r"\forall\varepsilon\ \exists\delta", r"\ \forall p",
                     r"\ \forall x:", r"\ |x-p|<\delta\Rightarrow|f(x)-f(p)|<\varepsilon", font_size=34)
        q1[1].set_color(HI)
        q2[2].set_color(HI)
        qq = VGroup(q1, q2).arrange(DOWN, aligned_edge=LEFT, buff=0.25).to_edge(UP, buff=0.3)
        ax = ax_plain([0, 1.0, 1], [0, 10.5, 2], 6.4, 4.6).move_to([-3.0, -1.4, 0])
        labs = VGroup(MathTex("0", font_size=26).next_to(ax.c2p(0, 0), DOWN, buff=0.1),
                      MathTex("1", font_size=26).next_to(ax.c2p(1, 0), DOWN, buff=0.1))
        gr = ax.plot(lambda x: 1 / x, x_range=[1 / 10.5, 1, 0.002], color=FC, stroke_width=4)
        grl = MathTex(r"f(x)=\frac1x", font_size=32, color=FC).move_to(ax.c2p(0.55, 6.5))
        eps = 1.0
        pT = ValueTracker(0.9)

        def dl_(p):
            return eps * p * p / (1 + eps * p)

        def window():
            p = pT.get_value()
            d = dl_(p)
            return Rectangle(width=abs(ax.c2p(p + d, 0)[0] - ax.c2p(p - d, 0)[0]),
                             height=abs(ax.c2p(0, 1 / p + eps)[1] - ax.c2p(0, 1 / p - eps)[1]),
                             stroke_color=HI, stroke_width=2.5, fill_color=HI, fill_opacity=0.18).move_to(
                ax.c2p(p, 1 / p))

        win = always_redraw(window)
        pd = always_redraw(lambda: Dot(ax.c2p(pT.get_value(), 1 / pT.get_value()), color=HI, radius=0.06))
        dlab = always_redraw(lambda: MathTex(rf"\varepsilon=1:\ \ \delta(p)\le {dl_(pT.get_value()):.3f}",
                                             font_size=34, color=HI).move_to([3.4, 0.2, 0]))
        seq = MathTex(r"x_n=\tfrac1n,\ p_n=\tfrac1{n+1}:\ \ |x_n-p_n|\to0,\ \ |f(x_n)-f(p_n)|=1",
                      font_size=30).move_to([3.3, -0.9, 0])
        hei = VGroup(Tex(r"Heine: $f$ continuous on $[a,b]$", font_size=32, color=LOW),
                     Tex(r"$\Rightarrow$ uniformly continuous", font_size=32, color=LOW),
                     Tex(r"$\Rightarrow\ \varphi\le f\le\psi$ with $\psi-\varphi\le\varepsilon$", font_size=32, color=LOW),
                     Tex(r"$\Rightarrow\ f\in\mathcal R([a,b])$", font_size=32, color=LOW),
                     ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([3.4, -2.6, 0])
        with self.say("Why are continuous functions integrable? Because of uniform continuity, gleichmäßige "
                      "Stetigkeit. Plain continuity lets delta depend on the point p. Uniform continuity moves "
                      "for every p behind the delta: one delta must serve all points. Take one over x on zero to "
                      "one, without the zero. Keep the values within epsilon equal to one, and the allowed delta "
                      "shrinks to nothing as p approaches zero. The proof that it fails: x n equal one over n and "
                      "p n equal one over n plus one get arbitrarily close, but their values always differ by one."):
            self.play(Write(q1), run_time=2)
            self.play(Write(q2), run_time=2)
            self.play(Create(ax), FadeIn(labs), Create(gr), FadeIn(grl), run_time=1.5)
            self.add(win, pd, dlab)
            self.play(pT.animate.set_value(0.11), run_time=self.t_left(0.6), rate_func=rate_functions.ease_in_out_sine)
            self.play(FadeIn(seq), run_time=self.t_left(0.8))
        with self.say("On a closed, bounded interval this cannot happen. Heine's theorem: a continuous function on "
                      "a b is uniformly continuous. Then one delta gives step functions below and above f that "
                      "differ by at most epsilon everywhere, and so continuous functions are Riemann integrable."):
            self.play(LaggedStart(*[FadeIn(h, shift=UP * 0.15) for h in hei], lag_ratio=0.6), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- limits: uniform vs pointwise, and incompleteness
        top = MathTex(r"\|f_n-f\|_\infty\to0\ \Rightarrow\ \Big|\int_a^bf_n-\int_a^bf\Big|\le(b-a)\,\|f_n-f\|_\infty\to0",
                      font_size=36).to_edge(UP, buff=0.35)
        a1 = ax_plain([0, 1.05, 1], [0, 1.15, 1], 5.0, 3.4).move_to([-3.4, -0.9, 0])
        a2 = ax_plain([0, 1.05, 1], [0, 9.0, 2], 5.0, 3.4).move_to([3.4, -0.9, 0])
        nT = ValueTracker(1)
        xn = always_redraw(lambda: a1.plot(lambda x: x ** nT.get_value(), x_range=[0, 1, 0.002], color=FC,
                                           stroke_width=4))
        lim1 = VGroup(DashedLine(a1.c2p(0, 0.02), a1.c2p(0.98, 0.02), color=HI),
                      Dot(a1.c2p(1, 1), color=HI, radius=0.07))
        l1 = always_redraw(lambda: MathTex(rf"x^n,\ n={int(nT.get_value())}:\ \int_0^1x^n=\tfrac1{{n+1}}"
                                           rf"={1 / (int(nT.get_value()) + 1):.3f}", font_size=30,
                                           color=FC).next_to(a1, UP, buff=0.2))
        s1 = MathTex(r"\sup_{x<1}|x^n-0|=1:\ \text{not uniform}", font_size=30, color=HI).next_to(a1, DOWN, buff=0.25)
        mT = ValueTracker(1)
        spike = always_redraw(lambda: box(a2, 0, 1 / mT.get_value(), mT.get_value(), UPC, op=0.55, sw=2))
        l2 = MathTex(r"n\,1_{(0,1/n)}:\ \int=1,\ \ \to0\ \text{pointwise}", font_size=30, color=UPC).next_to(a2, UP, buff=0.2)
        s2 = MathTex(r"\lim\int f_n=1\ne0=\int\lim f_n", font_size=30, color=UPC).next_to(a2, DOWN, buff=0.25)
        with self.say("Limits are where Riemann is weak. Uniform convergence means the supremum norm of f n minus "
                      "f tends to zero. Then, on a bounded interval, the integrals converge too, because their "
                      "difference is at most b minus a times that norm. Pointwise convergence is not enough. x to "
                      "the n tends to zero below one but to one at x equal to one, and the convergence is not "
                      "uniform. The spike of height n on zero to one over n tends to zero at every point, yet "
                      "its integral stays one."):
            self.play(Write(top), run_time=2.5)
            self.wait(self.t_left(0.35))
            self.play(Create(a1), Create(a2), FadeIn(lim1), FadeIn(l2), run_time=1.2)
            self.add(xn, l1, spike)
            self.play(nT.animate.set_value(30), mT.animate.set_value(8), FadeIn(s1), run_time=self.t_left(0.75),
                      rate_func=linear)
            self.play(FadeIn(s2), run_time=self.t_left(0.8))
        self.clear_all()

        ax = ax_plain([0, 1.05, 1], [0, 4.4, 1], 6.0, 4.6).move_to([-3.4, -0.6, 0])
        nT = ValueTracker(1)
        g = lambda x: 1 / np.sqrt(x)
        lim = DashedVMobject(ax.plot(g, x_range=[1 / 4.4 ** 2, 1, 0.002], color=FC), num_dashes=40)
        gl = MathTex(r"\tfrac{1}{\sqrt x}\notin\mathcal R([0,1])", font_size=32, color=FC).move_to(ax.c2p(0.6, 2.9))

        def gn():
            n = nT.get_value()
            gr = ax.plot(lambda x: min(g(x), np.sqrt(n)), x_range=[0.0005, 1, 0.001], color=LOW, stroke_width=3)
            return VGroup(ax.get_area(gr, x_range=[0.0005, 1], color=LOW, opacity=0.45), gr)

        ga = always_redraw(gn)
        gtx = MathTex(r"g_n=\min\big(\sqrt n,\tfrac1{\sqrt x}\big)", font_size=36, color=LOW).move_to([3.4, 2.4, 0])
        cau = MathTex(r"\|g_n-g_m\|_1\le\tfrac1{\sqrt{\min(n,m)}}\to0", font_size=34).move_to([3.4, 1.2, 0])
        inc = Tex(r"Cauchy, but no limit in $\mathcal R([0,1])$:\\ $(\mathcal R,\ \|g\|_1=\int|g|)$ is not complete",
                  font_size=32, color=HI).move_to([3.4, -0.3, 0])
        nl = always_redraw(lambda: MathTex(rf"n={nT.get_value():.0f}", font_size=32, color=LOW).move_to([3.4, -2.0, 0]))
        with self.say("One more defect. Cap one over root x at root n. These capped functions are Riemann "
                      "integrable and form a Cauchy sequence for the norm integral of the absolute value. But "
                      "their limit is unbounded, so it is not Riemann integrable: the space is not complete. "
                      "Repairing this is the job of the Lebesgue integral."):
            self.play(Create(ax), Create(lim), FadeIn(gl), Write(gtx), run_time=1.5)
            self.add(ga, nl)
            self.play(nT.animate.set_value(18), Write(cau), run_time=self.t_left(0.5))
            self.play(FadeIn(inc), run_time=self.t_left(0.8))
        self.clear_all()

        self.outro([
            (r"$\varphi_n\le f\le\psi_n$, $\int\psi_n-\int\varphi_n\to0$ $\Rightarrow$ $f$ integrable, $\int f=\lim\int\varphi_n$",
             "Squeeze f between step functions. If the gap tends to zero, f is integrable, and the limit is the integral."),
            (r"uniformly continuous: one $\delta$ for all points; Heine on $[a,b]$",
             "Uniform continuity means one delta for all points; Heine guarantees it on closed bounded intervals."),
            (r"$\lim\int f_n=\int\lim f_n$ needs uniform convergence on bounded $[a,b]$",
             "Riemann swaps limit and integral only under uniform convergence on a bounded interval."),
        ])
