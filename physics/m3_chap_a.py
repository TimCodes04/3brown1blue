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
                   "Before Lebesgue, we revisit the integral you know. Sheet zero drills the squeeze between "
                   "step functions, uniform continuity, and the limits that Riemann cannot handle.")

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
        with self.say("A step function, Treppenfunktion, is constant on the open pieces of a partition; its "
                      "integral sums heights times lengths. The lower integral is the supremum over step functions "
                      "below f, the upper integral the infimum over those above. If they agree, f is Riemann "
                      "integrable."):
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
        with self.say("The sheet type: f of x equals x on zero to one, cut into n equal pieces. The best lower "
                      "steps are k minus one over n, the upper ones k over n. Summing gives n minus one over two n, "
                      "and n plus one over two n. The gap, one over n, tends to zero: the integral is one half."):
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
        with self.say("The standard counterexample is the Dirichlet function, one on the rationals, zero "
                      "elsewhere. Every interval contains both kinds of points, so the upper integral is one and "
                      "the lower integral zero. Unbounded functions fail too."):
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
        with self.say("Why are continuous functions integrable? Uniform continuity, gleichmäßige Stetigkeit. "
                      "Plain continuity lets delta depend on the point p; uniform continuity needs one delta for "
                      "all points. Take one over x on zero to one, without the zero. For epsilon equal to one, "
                      "the allowed delta shrinks to nothing as p approaches zero. To disprove it, take x n equal "
                      "one over n and p n equal one over n plus one: arbitrarily close, but values one apart."):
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
        with self.say("Limits are where Riemann is weak. If f n converges uniformly, the integrals converge too, "
                      "because their difference is at most b minus a times the supremum norm. Pointwise "
                      "convergence is not enough. x to the n converges, but not uniformly: near x equal to one it "
                      "stays close to one. The spike of height n on zero to one over n tends to zero everywhere, "
                      "yet its integral stays one."):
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
        with self.say("One more defect. Cap one over root x at root n. These functions are Cauchy for the norm "
                      "integral of absolute value, but their limit is unbounded, not Riemann integrable: the space "
                      "is not complete. Repairing this is the job of the Lebesgue integral."):
            self.play(Create(ax), Create(lim), FadeIn(gl), Write(gtx), run_time=1.5)
            self.add(ga, nl)
            self.play(nT.animate.set_value(18), Write(cau), run_time=self.t_left(0.5))
            self.play(FadeIn(inc), run_time=self.t_left(0.8))
        self.clear_all()

        self.outro([
            (r"$\varphi_n\le f\le\psi_n$, $\int\psi_n-\int\varphi_n\to0$ $\Rightarrow$ $f$ integrable, $\int f=\lim\int\varphi_n$",
             "Squeeze f between step functions; if the gap tends to zero, the limit is the integral."),
            (r"uniformly continuous: one $\delta$ for all points; Heine on $[a,b]$",
             "Uniform continuity means one delta for all points; Heine guarantees it on closed bounded intervals."),
            (r"$\lim\int f_n=\int\lim f_n$ needs uniform convergence on bounded $[a,b]$",
             "Riemann swaps limit and integral only under uniform convergence on a bounded interval."),
        ])


# =========================================================================== c01
class M3Ch01Measures(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c01"
    TITLE = "Introduction to measure theory"

    def construct(self):
        self.intro("Einführung in die Maßtheorie",
                   "To integrate the Lebesgue way, we first have to measure sets. This chapter fixes which sets "
                   "can be measured, what a measure is, and builds the Lebesgue measure on the line.")

        # ---- sigma-algebra
        ax_ = VGroup(
            MathTex(r"(\sigma1)\quad \emptyset\in\mathcal A", font_size=40),
            MathTex(r"(\sigma2)\quad A\in\mathcal A\ \Rightarrow\ A^c\in\mathcal A", font_size=40),
            MathTex(r"(\sigma3)\quad A_1,A_2,\ldots\in\mathcal A\ \Rightarrow\ \bigcup_{n}A_n\in\mathcal A",
                    font_size=40),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([-3.4, 0.7, 0])
        head = Tex(r"$\sigma$-algebra $\mathcal A\subseteq\mathcal P(\Omega)$ (\emph{$\sigma$-Algebra})",
                   font_size=40, color=HI).next_to(ax_, UP, buff=0.5).align_to(ax_, LEFT)
        Om = Rectangle(width=4.6, height=3.4, color=GREY_B).move_to([4.0, 0.7, 0])
        oml = MathTex(r"\Omega", font_size=36).next_to(Om, UP, buff=0.1).align_to(Om, LEFT)
        A = Ellipse(width=2.0, height=1.4, color=FC, fill_opacity=0.5).move_to([3.3, 1.2, 0])
        Al = MathTex("A", font_size=34).move_to(A)
        comp = Difference(Om, A, stroke_width=0, fill_color=UPC, fill_opacity=0.45)
        cl = MathTex("A^c", font_size=34).move_to([5.4, -0.5, 0])
        blobs = VGroup(*[Circle(radius=r, color=LOW, fill_opacity=0.35).move_to(p) for r, p in
                         [(0.55, [2.6, 0.1, 0]), (0.45, [3.7, -0.2, 0]), (0.35, [4.6, 0.2, 0]),
                          (0.25, [5.3, -0.1, 0]), (0.17, [5.8, 0.1, 0])]])
        gen = MathTex(r"\sigma_\Omega(\mathcal G)=\bigcap\big\{\mathcal A\ \sigma\text{-algebra}:\ \mathcal G\subseteq\mathcal A\big\}",
                      font_size=40).move_to([0, -2.3, 0])
        genl = Tex(r"the smallest $\sigma$-algebra containing $\mathcal G$ (\emph{erzeugte $\sigma$-Algebra})",
                   font_size=30, color=GREY_B).next_to(gen, DOWN, buff=0.2)
        with self.say("Not every subset of the line can get a length: the Vitali set shows that no translation "
                      "invariant, sigma additive length exists on all subsets. So we fix a sigma algebra, "
                      "σ-Algebra. It contains the empty set, the complement of each member, and every countable "
                      "union of members. The sigma algebra generated by a family G is the smallest one containing "
                      "G: the intersection of all that do."):
            self.play(FadeIn(head), Create(Om), FadeIn(oml), run_time=1.2)
            self.wait(self.t_left(0.45))
            self.play(FadeIn(ax_[0]), run_time=0.8)
            self.play(FadeIn(ax_[1]), FadeIn(A), FadeIn(Al), run_time=1)
            self.play(FadeIn(comp), FadeIn(cl), run_time=1)
            self.play(FadeOut(comp), FadeOut(cl), FadeOut(A), FadeOut(Al), FadeIn(ax_[2]), run_time=1)
            self.play(LaggedStart(*[FadeIn(b) for b in blobs], lag_ratio=0.3), run_time=1.5)
            self.play(Write(gen), FadeIn(genl), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- Borel sets and a generator proof: open rays
        t1 = MathTex(r"\mathcal B_{\mathbb R}=\sigma\big(\text{open sets}\big)=\sigma\big(\{(a,b)\}\big)",
                     font_size=40).to_edge(UP, buff=0.3)
        t2 = Tex(r"Do the rays $(-\infty,b)$ generate $\mathcal B_{\mathbb R}$?", font_size=36, color=HI).next_to(t1, DOWN, buff=0.3)
        nl = NumberLine(x_range=[-1, 4, 1], length=11, include_numbers=True, font_size=28).move_to([0.4, 0.0, 0])
        a, b = 1.0, 3.0
        up1, dn1, dn2 = UP * 0.75, DOWN * 0.85, DOWN * 1.6
        nT = ValueTracker(1)

        def ray(c, shift, color):
            ln = Line(nl.n2p(-1) + shift, nl.n2p(c) + shift, color=color, stroke_width=8)
            tip = Triangle(color=color, fill_opacity=1).scale(0.12).rotate(PI / 2).move_to(nl.n2p(-1) + shift + LEFT * 0.1)
            return VGroup(ln, tip)

        r1 = always_redraw(lambda: VGroup(ray(a + 1 / nT.get_value(), up1, FC),
                                          Circle(radius=0.08, color=FC, stroke_width=3).move_to(
                                              nl.n2p(a + 1 / nT.get_value()) + up1)))
        r1l = always_redraw(lambda: MathTex(rf"(-\infty,a+\tfrac1n),\ n={nT.get_value():.0f}", font_size=30,
                                            color=FC).next_to(nl.n2p(a + 1 / nT.get_value()) + up1, RIGHT, buff=0.2))
        f1 = MathTex(r"(-\infty,a]=\bigcap_{n}\big(-\infty,a+\tfrac1n\big)", font_size=34, color=FC)
        r2 = VGroup(ray(b, dn1, UPC), Circle(radius=0.08, color=UPC, stroke_width=3).move_to(nl.n2p(b) + dn1))
        r2l = MathTex(r"(-\infty,b)", font_size=30, color=UPC).next_to(nl.n2p(b) + dn1, RIGHT, buff=0.2)
        iv = VGroup(Line(nl.n2p(a) + dn2, nl.n2p(b) + dn2, color=HI, stroke_width=8),
                    Circle(radius=0.08, color=HI, stroke_width=3).move_to(nl.n2p(a) + dn2),
                    Circle(radius=0.08, color=HI, stroke_width=3).move_to(nl.n2p(b) + dn2))
        ivl = MathTex(r"(a,b)=(-\infty,b)\setminus(-\infty,a]", font_size=30, color=HI).next_to(nl.n2p(b) + dn2, RIGHT, buff=0.2)
        chain = MathTex(r"\mathcal B_{\mathbb R}=\sigma(\{(a,b)\})\subseteq\sigma(\{(-\infty,b)\})\subseteq\mathcal B_{\mathbb R}",
                        font_size=36).move_to([0, -2.85, 0])
        sing = Tex(r"singletons: $\sigma(\{\{x\}\})=\{A:\ A$ or $A^c$ countable$\}\not\ni[0,1]$", font_size=32,
                   color=GREY_B).move_to([0, -3.6, 0])
        with self.say("The Borel sigma algebra is generated by the open sets; on the line the open intervals "
                      "suffice. Sheet one asks again and again: does this family generate the Borel sets? Show "
                      "both inclusions. Take the rays from minus infinity to b. The closed ray up to a is the "
                      "intersection of the rays up to a plus one over n. Remove it from the ray up to b, and the "
                      "open interval a b is left. So every open interval, and by minimality every Borel set, lies "
                      "in the generated sigma algebra. Conversely, rays are open. The singletons fail: they "
                      "generate only the countable sets and their complements."):
            self.play(Write(t1), run_time=1.5)
            self.play(FadeIn(t2), Create(nl), run_time=1.5)
            self.wait(self.t_left(0.12))
            self.add(r1, r1l)
            f1.next_to(nl.n2p(-1) + up1, UP, buff=0.35).align_to(nl, LEFT)
            self.play(nT.animate.set_value(25), FadeIn(f1), run_time=self.t_left(0.3), rate_func=rate_functions.ease_out_sine)
            self.play(FadeIn(r2), FadeIn(r2l), run_time=1)
            self.play(Create(iv), FadeIn(ivl), run_time=self.t_left(0.25))
            self.play(Write(chain), run_time=self.t_left(0.6))
            self.play(FadeIn(sing), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- measure, sigma additivity, continuity from above
        meq = MathTex(r"\mu:\mathcal A\to[0,\infty],\qquad \mu(\emptyset)=0,\qquad"
                      r"\mu\Big(\dot{\bigcup_{n}}A_n\Big)=\sum_{n}\mu(A_n)", font_size=40).to_edge(UP, buff=0.4)
        mql = Tex(r"pairwise disjoint $A_n$: $\sigma$-additivity (\emph{Maß}); $\mu(\Omega)=1$: probability space",
                  font_size=30, color=GREY_B).next_to(meq, DOWN, buff=0.25)
        line = NumberLine(x_range=[0, 1, 0.5], length=11, include_numbers=True, font_size=28).shift(UP * 0.8)
        segs = VGroup()
        for n in range(1, 9):
            lo_, hi_ = 1 - 2.0 ** (-(n - 1)), 1 - 2.0 ** (-n)
            segs.add(Line(line.n2p(lo_), line.n2p(hi_), stroke_width=14, color=[FC, LOW, HI, UPC][(n - 1) % 4]))
        ssum = MathTex(r"\lambda\big([0,1)\big)=\tfrac12+\tfrac14+\tfrac18+\dots=1", font_size=36).next_to(line, DOWN, buff=0.3)
        l2 = NumberLine(x_range=[0, 8, 1], length=11, include_numbers=True, font_size=26).shift(DOWN * 1.7)
        rT = ValueTracker(0)
        rays = always_redraw(lambda: VGroup(
            Line(l2.n2p(min(rT.get_value(), 7.6)), l2.n2p(8) + RIGHT * 0.3, color=UPC, stroke_width=9),
            Triangle(color=UPC, fill_opacity=1).scale(0.12).rotate(-PI / 2).move_to(l2.n2p(8) + RIGHT * 0.4),
            Dot(l2.n2p(min(rT.get_value(), 7.6)), color=UPC, radius=0.09)).shift(UP * 0.4))
        rl = always_redraw(lambda: MathTex(rf"A_n=[n,\infty),\ n={rT.get_value():.0f}:\ \ \lambda(A_n)=\infty",
                                           font_size=32, color=UPC).next_to(l2, UP, buff=0.75))
        rr = MathTex(r"A_n\searrow\emptyset\ \text{ but }\ \lambda(A_n)=\infty\not\to0:\ \ \text{from above needs }\mu(A_1)<\infty",
                     font_size=32).next_to(l2, DOWN, buff=0.45)
        with self.say("A measure, Maß, gives each set of the sigma algebra a size in zero to infinity: the empty "
                      "set gets zero, and for pairwise disjoint sets the measure of the union is the sum. If the "
                      "whole space has measure one, it is a probability space. Monotonicity, subadditivity and "
                      "continuity from below follow. Continuity from above needs a set of finite measure: the rays "
                      "from n to infinity shrink to the empty set, yet each has measure infinity."):
            self.play(Write(meq), FadeIn(mql), run_time=2)
            self.play(Create(line), LaggedStart(*[Create(s) for s in segs], lag_ratio=0.5), run_time=3)
            self.play(Write(ssum), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(Create(l2), run_time=0.8)
            self.add(rays, rl)
            for k in range(1, 7):
                self.play(rT.animate.set_value(k), run_time=max(0.4, self.t_left(0.6) / (8 - k)))
            self.play(FadeIn(rr), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- Lebesgue measure, null sets, Cantor set
        leb = MathTex(r"\exists!\ \lambda\ \text{on}\ \mathcal B_{\mathbb R}:\ \ \lambda\big((a,b)\big)=b-a,"
                      r"\qquad \lambda(c+\alpha B)=|\alpha|\,\lambda(B)", font_size=40).to_edge(UP, buff=0.4)
        line = NumberLine(x_range=[0, 1, 1], length=11, include_numbers=True, font_size=26).shift(UP * 1.3)
        rats = [0, 1, 1 / 2, 1 / 3, 2 / 3, 1 / 4, 3 / 4, 1 / 5, 2 / 5, 3 / 5, 4 / 5, 1 / 6, 5 / 6, 1 / 7, 2 / 7,
                3 / 7, 4 / 7, 5 / 7, 6 / 7, 1 / 8, 3 / 8, 5 / 8, 7 / 8]
        eps = ValueTracker(0.5)

        def cover():
            g = VGroup()
            for n, q in enumerate(rats, start=1):
                w = eps.get_value() / 2 ** n
                lo_, hi_ = max(0, q - w / 2), min(1, q + w / 2)
                g.add(Rectangle(width=max(0.02, line.n2p(hi_)[0] - line.n2p(lo_)[0]), height=0.36, stroke_width=0,
                                fill_color=HI, fill_opacity=0.35).move_to(line.n2p((lo_ + hi_) / 2)))
            return g

        cov = always_redraw(cover)
        qd = VGroup(*[Dot(line.n2p(q), radius=0.04, color=WHITE) for q in rats])
        epl = always_redraw(lambda: MathTex(rf"\lambda(\mathbb Q\cap[0,1])\le\varepsilon={eps.get_value():.2f}",
                                            font_size=32, color=HI).next_to(line, UP, buff=0.3))
        cantor = VGroup()
        sg = [(0.0, 1.0)]
        for k in range(6):
            row = VGroup(*[Line([-5.5 + 11 * p, 0, 0], [-5.5 + 11 * q, 0, 0], stroke_width=8, color=FC)
                           for p, q in sg]).shift(DOWN * (0.05 + 0.38 * k))
            cantor.add(row)
            sg = [s for p, q in sg for s in ((p, p + (q - p) / 3), (q - (q - p) / 3, q))]
        cn = VGroup(*[MathTex(rf"C_{k}", font_size=26, color=FC).next_to(cantor[k], LEFT, buff=0.25).set_x(-6.2)
                      for k in range(6)])
        cl = MathTex(r"\lambda(C_n)=\big(\tfrac23\big)^n,\ \ C_n\searrow C,\ \ \lambda(C_0)=1<\infty"
                     r"\ \Rightarrow\ \lambda(C)=\lim_n\big(\tfrac23\big)^n=0", font_size=32).move_to([0, -2.8, 0])
        unc = Tex(r"null set (\emph{Nullmenge}), yet uncountable", font_size=30, color=HI).move_to([0, -3.5, 0])
        with self.say("On the Borel sets there is exactly one measure that gives every interval its length: the "
                      "Lebesgue measure, lambda. It is translation invariant, and stretching by alpha multiplies "
                      "it by the absolute value of alpha. Points have measure zero, so countable sets like the "
                      "rationals are null sets, Nullmengen: cover the n-th rational by length epsilon over two "
                      "to the n. Sheet two adds the Cantor set. Each step keeps two thirds, so C n has measure "
                      "two thirds to the n. The C n decrease and C zero has finite measure, so continuity from "
                      "above gives measure zero, although C is uncountable."):
            self.play(Write(leb), run_time=2)
            self.wait(self.t_left(0.25))
            self.play(Create(line), FadeIn(qd), run_time=1)
            self.add(cov, epl)
            self.play(eps.animate.set_value(0.04), run_time=self.t_left(0.3))
            self.play(LaggedStart(*[FadeIn(r) for r in cantor], lag_ratio=0.5), FadeIn(cn), run_time=self.t_left(0.5))
            self.play(Write(cl), run_time=self.t_left(0.6))
            self.play(FadeIn(unc), run_time=self.t_left(0.8))
        self.clear_all()

        self.outro([
            (r"$\sigma$-algebra: $\emptyset$, complements, countable unions",
             "A sigma algebra contains the empty set and is closed under complements and countable unions."),
            (r"same $\sigma$-algebra: build each generator from the other, then minimality",
             "To compare generated sigma algebras, build each generator from the other, then use minimality."),
            (r"$\mu$ is $\sigma$-additive; continuity from above needs $\mu(A_1)<\infty$",
             "A measure is sigma additive; continuity from above needs a set of finite measure."),
            (r"countable sets are null; so is the Cantor set",
             "Countable sets are null sets, and so is the uncountable Cantor set."),
        ])
