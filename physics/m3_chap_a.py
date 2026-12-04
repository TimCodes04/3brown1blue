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
                      font_size=30)
        seq.scale_to_fit_width(min(seq.width, 6.3)).move_to([3.75, -0.9, 0])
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
        a1 = ax_plain([0, 1.05, 1], [0, 1.15, 1], 5.0, 3.6).move_to([-3.4, -0.5, 0])
        a2 = ax_plain([0, 1.05, 1], [0, 9.0, 2], 5.0, 3.6).move_to([3.4, -0.5, 0])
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
        gl = MathTex(r"\tfrac{1}{\sqrt x}\notin\mathcal R([0,1])", font_size=32, color=FC).move_to(ax.c2p(0.65, 3.7))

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
        vit = Tex(r"Vitali: no translation invariant, $\sigma$-additive length on all of $\mathcal P(\mathbb R)$",
                  font_size=32, color=UPC).move_to([0, -3.55, 0])
        with self.say("Not every subset of the line can get a length: the Vitali set shows that no translation "
                      "invariant, sigma additive length exists on all subsets. So we fix a sigma algebra. "
                      "It contains the empty set, the complement of each member, and every countable "
                      "union of members. The sigma algebra generated by a family G is the smallest one containing "
                      "G: the intersection of all that do."):
            self.play(FadeIn(head), Create(Om), FadeIn(oml), run_time=1.2)
            self.play(FadeIn(vit, shift=UP * 0.2), run_time=self.t_left(0.4))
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
        nl = NumberLine(x_range=[-1, 4, 1], length=11, include_numbers=True, font_size=28).move_to([-0.6, 0.0, 0])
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
                      r"\mu\Big(\dot{\bigcup}_{n}A_n\Big)=\sum_{n}\mu(A_n)", font_size=40).to_edge(UP, buff=0.4)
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
            self.play(Create(line), FadeIn(qd), run_time=1.5)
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


# =========================================================================== c02
def fL(x):
    return 1.7 + 1.1 * np.sin(1.1 * x - 0.4) + 0.4 * np.sin(2.7 * x)


class M3Ch02Lebesgue(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c02"
    TITLE = "The Lebesgue integral"

    def construct(self):
        self.intro("Das Lebesgue-Integral",
                   "Now we integrate against any measure: measurable functions, simple functions climbing up "
                   "to f, and an integral that ignores null sets.")

        # ---- measurable functions
        ax = ax_plain([0, 6.2, 1], [0, 3.4, 1], 8, 4.0).shift(DOWN * 1.2 + LEFT * 2.6)
        xs = np.linspace(0, 6, 1501)
        vals = fL(xs)
        graph = ax.plot(fL, x_range=[0, 6, 0.01], color=FC, stroke_width=4)
        aT = ValueTracker(2.2)
        hl = always_redraw(lambda: DashedLine(ax.c2p(0, aT.get_value()), ax.c2p(6.2, aT.get_value()), color=GREY_B))
        al = always_redraw(lambda: MathTex("a", font_size=32).next_to(ax.c2p(0, aT.get_value()), LEFT, buff=0.1))
        st = always_redraw(lambda: VGroup(*[Line(ax.c2p(p, 0), ax.c2p(q, 0), color=HI, stroke_width=9)
                                            for p, q in runs(vals > aT.get_value(), xs)]))
        sl = MathTex(r"\{f>a\}", font_size=34, color=HI).next_to(ax.x_axis, DOWN, buff=0.25)
        d1 = MathTex(r"f^{-1}(A')\in\mathcal A\ \ \text{for all } A'\in\mathcal A'", font_size=36)
        d2 = MathTex(r"\iff\ \{f>a\}\in\mathcal A\ \ \text{for all } a\in\mathbb R", font_size=36)
        ok = Tex(r"continuous, monotone, $1_A$ ($A\in\mathcal A$),\\ $f+g,\ fg,\ \sup_n f_n,\ \lim_n f_n$",
                 font_size=30, color=GREY_B)
        right = VGroup(d1, d2, ok).arrange(DOWN, aligned_edge=LEFT, buff=0.35).to_corner(UR, buff=0.35)
        mh = Tex(r"measurable (\emph{messbar})", font_size=38, color=HI).to_corner(UL, buff=0.4)
        with self.say("A map is measurable, messbar, if the preimage of every measurable set is measurable, and "
                      "it is enough to check a generator. For a real function: the set where f is greater than a "
                      "must be measurable, for every real a. Continuous and monotone functions, indicators of "
                      "measurable sets, and sums, products, suprema and pointwise limits of measurable functions "
                      "all pass."):
            self.play(FadeIn(mh), Create(ax), Create(graph), Write(d1), run_time=2)
            self.add(hl, al, st)
            self.play(FadeIn(sl), Write(d2), run_time=1.5)
            self.play(aT.animate.set_value(0.9), run_time=self.t_left(0.4))
            self.play(aT.animate.set_value(2.7), FadeIn(ok), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- simple functions increase to f
        ax = ax_plain([0, 6.2, 1], [0, 3.4, 1], 8.0, 4.6).shift(DOWN * 0.9 + LEFT * 2.6)
        graph = ax.plot(fL, x_range=[0, 6, 0.01], color=FC, stroke_width=4)
        fl = MathTex("f", color=FC, font_size=36).next_to(ax.c2p(6, fL(6)), RIGHT, buff=0.15)

        def tn(n):
            v = np.where(vals >= n, n, np.floor(vals * 2 ** n) / 2 ** n)
            pts = [ax.c2p(xs[0], 0)]
            for i in range(len(xs) - 1):
                pts += [ax.c2p(xs[i], v[i]), ax.c2p(xs[i + 1], v[i])]
            pts.append(ax.c2p(xs[-1], 0))
            integ = float(np.sum(v[:-1] * np.diff(xs)))
            return VMobject().set_points_as_corners(pts + [pts[0]]).set_stroke(LOW, 2).set_fill(LOW, 0.5), integ

        exact = float(np.sum(vals[:-1] * np.diff(xs)))
        t1, i1 = tn(1)
        tl = MathTex(r"t_1", font_size=36, color=LOW).move_to([4.4, -1.1, 0])
        il = MathTex(rf"\int t_1\,\mathrm d\lambda={i1:.3f}", font_size=34, color=LOW).move_to([4.4, -1.9, 0])
        ex = MathTex(rf"\int f\,\mathrm d\lambda={exact:.3f}", font_size=34, color=FC).move_to([4.4, -2.7, 0])
        s1 = MathTex(r"t=\sum_{j=1}^n\alpha_j1_{A_j},\quad \int t\,\mathrm d\mu=\sum_{j=1}^n\alpha_j\,\mu(A_j)",
                     font_size=34).to_corner(UR, buff=0.35)
        s2 = MathTex(r"\int f\,\mathrm d\mu=\sup\Big\{\int t\,\mathrm d\mu\ :\ t\le f\ \text{simple}\Big\}",
                     font_size=34).next_to(s1, DOWN, buff=0.3).align_to(s1, RIGHT)
        s3 = MathTex(r"t_n=\min\Big(n,\ \tfrac{\lfloor 2^n f\rfloor}{2^n}\Big)\nearrow f", font_size=34,
                     color=LOW).next_to(s2, DOWN, buff=0.3).align_to(s1, RIGHT)
        with self.say("A simple function, einfache Funktion, takes finitely many values alpha j on measurable sets "
                      "A j, and its integral is the sum of alpha j times mu of A j. For a measurable f that is at "
                      "least zero, the integral is the supremum over simple functions below f. In practice, round "
                      "f down to the grid of step one over two to the n, capped at n. These staircases increase to "
                      "f, and their integrals increase to the integral of f."):
            self.play(Create(ax), Create(graph), FadeIn(fl), Write(s1), run_time=2)
            self.play(FadeIn(t1), FadeIn(tl), FadeIn(il), run_time=1.2)
            self.play(Write(s2), FadeIn(ex), run_time=2)
            self.play(FadeIn(s3), run_time=1)
            dt = self.t_left(0.9) / 4
            for n in (2, 3, 4, 6):
                t, i = tn(n)
                self.play(Transform(t1, t), Transform(tl, MathTex(rf"t_{n}", font_size=36, color=LOW).move_to(tl)),
                          Transform(il, MathTex(rf"\int t_{n}\,\mathrm d\lambda={i:.3f}", font_size=34,
                                                color=LOW).move_to(il)), run_time=dt)
        self.clear_all()

        # ---- f = f+ - f-, integrability, almost everywhere
        ax = ax_plain([0, 6.4, 1], [-1.6, 1.8, 1], 9, 2.9).shift(DOWN * 0.55)
        g = lambda x: 1.3 * np.sin(1.2 * x) + 0.3
        gp = ax.plot(g, x_range=[0, 6.3, 0.01], color=WHITE, stroke_width=3)
        pos = ax.get_area(ax.plot(lambda x: max(g(x), 0), x_range=[0, 6.3, 0.01]), x_range=[0, 6.3], color=GREEN, opacity=0.5)
        neg = ax.get_area(ax.plot(lambda x: min(g(x), 0), x_range=[0, 6.3, 0.01]), x_range=[0, 6.3], color=RED, opacity=0.5)
        e1 = MathTex(r"f=", r"f_+", r"-", r"f_-", r",\qquad",
                     r"\int f\,\mathrm d\mu=\int f_+\,\mathrm d\mu-\int f_-\,\mathrm d\mu",
                     font_size=38).to_edge(UP, buff=0.3)
        e1[1].set_color(GREEN)
        e1[3].set_color(RED)
        e2 = MathTex(r"f\ \text{integrable}\iff\int|f|\,\mathrm d\mu<\infty\iff|f|\le g,\ \ g\ \text{integrable}",
                     font_size=36).next_to(e1, DOWN, buff=0.25)
        n1 = MathTex(r"\mu(N)=0:\ \text{changing } f \text{ on } N \text{ changes nothing};\qquad"
                     r"\int|f|\,\mathrm d\mu=0\iff f=0\ \text{a.e.}", font_size=32).move_to([0, -2.65, 0])
        n2 = MathTex(r"\int 1_{\mathbb Q}\,\mathrm d\lambda=\lambda(\mathbb Q)=0,\qquad"
                     r" f\in\mathcal R([a,b])\Rightarrow\int f\,\mathrm d\lambda=\int_a^bf\,\mathrm dx", font_size=32,
                     color=HI).move_to([0, -3.4, 0])
        with self.say("A function of either sign splits into its positive part minus its negative part. f is "
                      "integrable when the integral of its absolute value is finite, equivalently when it has an "
                      "integrable majorant. Null sets are invisible: changing f on a null set changes nothing, and "
                      "the integral of the absolute value vanishes exactly when f is zero almost everywhere, fast "
                      "überall. So the Dirichlet function has integral zero, and Riemann integrable functions keep "
                      "their value."):
            self.play(Create(ax), Create(gp), run_time=1.2)
            self.play(FadeIn(pos), FadeIn(neg), Write(e1), run_time=2)
            self.play(Write(e2), run_time=self.t_left(0.35))
            self.play(Write(n1), run_time=self.t_left(0.5))
            self.play(Write(n2), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- worked example: sin(x)/x, improper Riemann but not Lebesgue
        X = 6 * PI
        at = ax_plain([0, X + 0.3, PI], [0, 1.05, 0.5], 8.2, 2.3).move_to([-2.35, 1.15, 0])
        ab = ax_plain([0, X + 0.3, PI], [0, 2.3, 0.5], 8.2, 2.1).move_to([-2.35, -2.25, 0])
        ttl = MathTex(r"f(x)=\frac{\sin x}{x}\ \ \text{on}\ [0,\infty),\ f(0)=1", font_size=36).to_edge(UP, buff=0.2).shift(LEFT * 2.3)
        ab_l = MathTex(r"a\mapsto\int_0^a f\,\mathrm dx", font_size=28, color=FC).next_to(ab.c2p(3 * PI, 2.15), RIGHT, buff=0.15)
        at_l = MathTex(r"|f|", font_size=30, color=FC).move_to(at.c2p(4.5 * PI, 0.7))
        pis = VGroup(*[MathTex(s, font_size=24).next_to(at.c2p(k * PI, 0), DOWN, buff=0.1)
                       for k, s in ((1, r"\pi"), (2, r"2\pi"), (3, r"3\pi"), (6, r"6\pi"))])
        absf = at.plot(lambda x: abs(np.sinc(x / PI)), x_range=[0, X, 0.01], color=FC, stroke_width=3)
        lowb = VGroup(*[at.get_area(at.plot(lambda x, k=k: abs(np.sin(x)) / ((k + 1) * PI),
                                            x_range=[k * PI, (k + 1) * PI, 0.01]),
                                    x_range=[k * PI, (k + 1) * PI], color=[LOW, UPC][k % 2], opacity=0.6)
                        for k in range(6)])
        aT = ValueTracker(0.05)
        si = always_redraw(lambda: ab.plot(lambda x: sici(x)[0], x_range=[0, aT.get_value(), 0.02], color=FC,
                                           stroke_width=3.5))
        sid = always_redraw(lambda: Dot(ab.c2p(aT.get_value(), sici(aT.get_value())[0]), color=HI, radius=0.06))
        half = DashedLine(ab.c2p(0, PI / 2), ab.c2p(X + 0.3, PI / 2), color=HI)
        halfl = MathTex(r"\tfrac\pi2", font_size=30, color=HI).next_to(ab.c2p(0, PI / 2), LEFT, buff=0.1)
        r1 = MathTex(r"\lim_{a\to\infty}\int_0^a f\,\mathrm dx=\frac\pi2", font_size=32, color=FC).move_to([4.6, -1.7, 0])
        r1b = Tex(r"improperly Riemann integrable\\ (signs cancel)", font_size=28, color=GREY_B).next_to(r1, DOWN, buff=0.15)
        r2 = MathTex(r"\int_{k\pi}^{(k+1)\pi}|f|\,\mathrm dx\ \ge\ \frac{2}{(k+1)\pi}", font_size=32).move_to([4.6, 2.2, 0])
        r3 = MathTex(r"\int|f|\,\mathrm d\lambda\ \ge\ \frac2\pi\sum_{k\ge0}\frac1{k+1}=\infty", font_size=32).move_to([4.6, 1.1, 0])
        r4 = Tex(r"$\Rightarrow$ not Lebesgue integrable", font_size=32, color=HI).move_to([4.6, 0.25, 0])
        r5 = Tex(r"recipe: $0\le t_N\le|f|$, $\int t_N\,\mathrm d\lambda\to\infty$", font_size=28,
                 color=LOW).move_to([4.6, -0.55, 0])
        with self.say("Sheet two, task seven: sine x over x on zero to infinity. Its improper Riemann integral "
                      "exists: the integral from zero to a tends to pi over two, because the humps alternate in "
                      "sign and cancel. But Lebesgue needs the absolute value. On the hump from k pi to k plus one "
                      "pi, x is at most k plus one times pi, and the absolute sine has area two there. So the "
                      "integral of the absolute value is at least two over pi times the harmonic series: infinite. "
                      "Not Lebesgue integrable. That is the exam recipe: bound the absolute value from below by "
                      "simple functions whose integrals are unbounded."):
            self.play(Write(ttl), Create(ab), FadeIn(ab_l), Create(half), FadeIn(halfl), run_time=1.5)
            self.add(si, sid)
            self.play(aT.animate.set_value(X), FadeIn(r1), FadeIn(r1b), run_time=self.t_left(0.3), rate_func=linear)
            self.play(Create(at), FadeIn(pis), Create(absf), FadeIn(at_l), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(b) for b in lowb], lag_ratio=0.4), Write(r2), run_time=self.t_left(0.45))
            self.play(Write(r3), run_time=self.t_left(0.6))
            self.play(FadeIn(r4), run_time=self.t_left(0.35))
            self.play(FadeIn(r5), run_time=self.t_left(0.8))
        self.clear_all()

        self.outro([
            (r"measurable: $\{f>a\}\in\mathcal A$ for all $a\in\mathbb R$",
             "Measurable means measurable preimages; for a real function, check the sets where f exceeds a."),
            (r"$\int f\,\mathrm d\mu=\sup\{\int t\,\mathrm d\mu:\ t\le f\text{ simple}\}=\lim\int t_n\,\mathrm d\mu$",
             "The integral of a non-negative f is the supremum over simple functions below it."),
            (r"integrable $\iff\int|f|\,\mathrm d\mu<\infty$; null sets never matter",
             "f is integrable exactly when the integral of its absolute value is finite, and null sets never matter."),
            (r"convergence by cancellation (improper Riemann) $\ne$ Lebesgue",
             "An improper integral that converges only by cancellation is not a Lebesgue integral."),
        ])


# =========================================================================== c03
class M3Ch03Convergence(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c03"
    TITLE = "Lebesgue convergence theorems"

    def construct(self):
        self.intro("Konvergenzsätze der Lebesgue-Theorie",
                   "The payoff of the Lebesgue integral: three theorems that say when limit and integral may be "
                   "swapped, and what follows for integrals that depend on a parameter.")

        # ---- monotone convergence
        ax = ax_plain([0, 1.05, 0.5], [0, 4.4, 1], 6.0, 4.4).move_to([-3.4, -1.1, 0])
        nT = ValueTracker(1)
        f = lambda x: 1 / np.sqrt(x)
        lim = DashedVMobject(ax.plot(f, x_range=[1 / 4.4 ** 2, 1, 0.002], color=FC), num_dashes=40)
        fl = MathTex(r"f=\tfrac{1}{\sqrt x}", font_size=34, color=FC).move_to(ax.c2p(0.55, 2.6))

        def fn():
            n = nT.get_value()
            gr = ax.plot(lambda x: min(f(x), n), x_range=[0.0005, 1, 0.001], color=LOW, stroke_width=3)
            return VGroup(ax.get_area(gr, x_range=[0.0005, 1], color=LOW, opacity=0.45), gr)

        fa = always_redraw(fn)
        il = always_redraw(lambda: MathTex(rf"f_n=\min(f,n):\ \int f_n\,\mathrm d\lambda=2-\tfrac1n={2 - 1 / nT.get_value():.2f}",
                                           font_size=32, color=LOW).move_to([3.3, 0.9, 0]))
        il2 = MathTex(r"\to\int f\,\mathrm d\lambda=2", font_size=32, color=FC).move_to([3.3, 0.1, 0])
        mct = MathTex(r"f_n\ \text{measurable},\ \ 0\le f_1\le f_2\le\dots", r"\ \Rightarrow\ ",
                      r"\lim_{n\to\infty}\int f_n\,\mathrm d\mu=\int\lim_{n\to\infty}f_n\,\mathrm d\mu",
                      font_size=36).to_edge(UP, buff=0.35)
        mh = Tex(r"monotone convergence (\emph{Satz von der monotonen Konvergenz})", font_size=32,
                 color=HI).next_to(mct, DOWN, buff=0.3)
        ser = MathTex(r"\int\sum_{k=1}^\infty g_k\,\mathrm d\mu=\sum_{k=1}^\infty\int g_k\,\mathrm d\mu\quad(g_k\ge0)",
                      font_size=32).move_to([3.3, -1.6, 0])
        with self.say("First, monotone convergence, by Beppo Levi. If the f n are measurable, non-negative and "
                      "increasing, the limit of the integrals is the integral of the limit, finite or not. No "
                      "integrability is needed. Capping one over root x at n gives integrals two minus one over n, "
                      "which climb to two. So a series of non-negative functions may be integrated term by term."):
            self.play(Write(mct), FadeIn(mh), run_time=2.5)
            self.play(Create(ax), Create(lim), FadeIn(fl), run_time=1)
            self.add(fa, il)
            self.play(nT.animate.set_value(4.2), run_time=self.t_left(0.55), rate_func=linear)
            self.play(FadeIn(il2), run_time=0.8)
            self.play(Write(ser), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- escaping mass, Fatou
        nT = ValueTracker(1)
        axs = VGroup(*[ax_plain([0, 8, 1], [0, 6.3, 1], 3.9, 2.7) for _ in range(3)]).arrange(RIGHT, buff=0.55)
        axs.move_to([0, 0.9, 0])
        seqs = [lambda n: (n, n + 1, 1.0), lambda n: (0, 1 / n, n), lambda n: (0, n, 1 / n)]
        labels = [r"1_{[n,n+1]}", r"n\,1_{(0,1/n)}", r"\tfrac1n\,1_{[0,n]}"]
        cols = [FC, UPC, LOW]
        blocks = VGroup(*[always_redraw(lambda i=i: box(axs[i], *seqs[i](nT.get_value()), cols[i], op=0.55, sw=2))
                          for i in range(3)])
        ls = VGroup(*[MathTex(labels[i], font_size=32, color=cols[i]).next_to(axs[i], UP, buff=0.15)
                      for i in range(3)])
        ones = VGroup(*[MathTex(r"\int=1,\ \ f_n\to0", font_size=28).next_to(axs[i], DOWN, buff=0.2)
                        for i in range(3)])
        nl = always_redraw(lambda: MathTex(rf"n={nT.get_value():.1f}", font_size=32).to_corner(UL, buff=0.3))
        fat = MathTex(r"\int\liminf_{n\to\infty}f_n\,\mathrm d\mu\ \le\ \liminf_{n\to\infty}\int f_n\,\mathrm d\mu",
                      font_size=40).move_to([0, -2.1, 0])
        fh = Tex(r"Fatou ($f_n\ge0$ measurable): mass can be lost, never gained", font_size=32,
                 color=HI).next_to(fat, DOWN, buff=0.25)
        with self.say("Without hypotheses, mass escapes. A block runs off to infinity, a spike concentrates at a "
                      "point, a flat block spreads out. Each has integral one, yet tends to zero at every point. "
                      "Fatou's lemma says mass can only be lost: for non-negative measurable functions, the "
                      "integral of the limit inferior is at most the limit inferior of the integrals."):
            self.play(Create(axs), FadeIn(ls), FadeIn(ones), run_time=1.2)
            self.add(blocks, nl)
            self.play(nT.animate.set_value(6), run_time=self.t_left(0.5), rate_func=linear)
            self.play(Write(fat), FadeIn(fh), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- dominated convergence
        dct = VGroup(
            Tex(r"dominated convergence (\emph{majorisierte Konvergenz}):", font_size=36, color=HI),
            MathTex(r"f_n\ \text{measurable},\ \ f_n\to f\ \text{a.e.},\ \ |f_n|\le g\ \text{a.e. for all } n,"
                    r"\ \ \int g\,\mathrm d\mu<\infty", font_size=36),
            MathTex(r"\Rightarrow\ f\ \text{integrable},\ \ \lim_{n\to\infty}\int f_n\,\mathrm d\mu=\int f\,\mathrm d\mu",
                    font_size=36),
        ).arrange(DOWN, buff=0.25).to_edge(UP, buff=0.3)
        ax = ax_plain([0, 1.05, 0.5], [0, 8.5, 2], 6.4, 3.6).move_to([-2.6, -1.85, 0])
        spikes = VGroup(*[box(ax, 0, 1 / n, n, UPC, op=0.12, sw=1.5) for n in range(1, 9)])
        sup = ax.plot(lambda x: np.ceil(1 / x) - 1 if x < 1 else 1, x_range=[1 / 8.3, 1, 0.0005],
                      color=RED, stroke_width=3, use_smoothing=False)
        supa = ax.get_area(sup, x_range=[1 / 8.3, 1], color=RED, opacity=0.3)
        supl = MathTex(r"\sup_n f_n\approx\tfrac1x,\ \ \int=\infty", font_size=32, color=RED).move_to([3.5, -0.9, 0])
        nom = Tex(r"no integrable majorant\\ $\Rightarrow$ theorem does not apply", font_size=30).move_to([3.5, -1.9, 0])
        cnt = Tex(r"counting measure on $\mathbb N$:\\ $\sum_n a_n=\int a\,\mathrm dc$, same theorems for series",
                  font_size=28, color=LOW).move_to([3.5, -3.1, 0])
        with self.say("The workhorse is dominated convergence, Satz von der majorisierten Konvergenz. If f n "
                      "converges almost everywhere and one integrable g bounds every absolute value of f n, the "
                      "limit is integrable and limit and integral commute. Finding g is the whole task. For the "
                      "spikes, the smallest candidate, their supremum, behaves like one over x: no majorant, no "
                      "theorem. With the counting measure, series are integrals, so all three theorems hold for "
                      "series too."):
            self.play(FadeIn(dct[0]), Write(dct[1]), run_time=2.5)
            self.play(Write(dct[2]), run_time=2)
            self.play(Create(ax), LaggedStart(*[FadeIn(s) for s in spikes], lag_ratio=0.2), run_time=2)
            self.play(Create(sup), FadeIn(supa), FadeIn(supl), run_time=self.t_left(0.3))
            self.play(FadeIn(nom), run_time=self.t_left(0.4))
            self.play(FadeIn(cnt), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- differentiation under the integral sign
        hyp = VGroup(
            Tex(r"Differentiation under the integral (\emph{Differenzieren unter dem Integral})", font_size=34, color=HI),
            MathTex(r"F(t)=\int f(x,t)\,\mu(\mathrm dx),\quad f(\cdot,t_0)\ \text{integrable},\quad"
                    r" t\mapsto f(x,t)\ \text{differentiable}", font_size=34),
            MathTex(r"|\partial_t f(x,t)|\le g(x)\ \ \text{for all } t\in I,\ \ g\ \text{integrable}", font_size=34),
            MathTex(r"\Rightarrow\ F'(t)=\int\partial_t f(x,t)\,\mu(\mathrm dx)", font_size=40),
        ).arrange(DOWN, buff=0.35).shift(UP * 0.6)
        hyp[2].set_color(UPC)
        proof = Tex(r"proof: mean value theorem $\Rightarrow$ difference quotients $\le g$, then dominated convergence",
                    font_size=30, color=GREY_B).move_to([0, -2.4, 0])
        with self.say("Differentiation under the integral sign is dominated convergence applied to difference "
                      "quotients. You need: f integrable for one t, differentiable in t, and its t derivative "
                      "bounded by one integrable g, for all t in the interval."):
            self.play(FadeIn(hyp[0]), Write(hyp[1]), run_time=2.5)
            self.play(Write(hyp[2]), run_time=2)
            self.play(Write(hyp[3]), run_time=1.5)
            self.play(FadeIn(proof), Circumscribe(hyp[2], color=UPC), run_time=self.t_left(0.8))
        self.clear_all()

        t0 = 0.5
        ax = ax_plain([-4, 4, 1], [0, 0.85, 0.5], 7.0, 3.6).move_to([-3.2, -1.3, 0])
        xl = MathTex("x", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1)
        maj = ax.plot(lambda x: x * x * np.exp(-t0 * x * x), x_range=[-4, 4, 0.01], color=UPC, stroke_width=3)
        majd = DashedVMobject(maj, num_dashes=50)
        majl = MathTex(r"g=x^2e^{-t_0x^2}", font_size=30, color=UPC).move_to(ax.c2p(2.9, 0.78))
        tT = ValueTracker(t0)
        cur = always_redraw(lambda: ax.plot(lambda x: x * x * np.exp(-tT.get_value() * x * x), x_range=[-4, 4, 0.01],
                                            color=FC, stroke_width=4))
        curl = always_redraw(lambda: MathTex(rf"|\partial_te^{{-tx^2}}|=x^2e^{{-tx^2}},\ t={tT.get_value():.2f}",
                                             font_size=30, color=FC).next_to(ax, UP, buff=0.25))
        g1 = MathTex(r"G(t)=\int_{\mathbb R}e^{-tx^2}\,\lambda(\mathrm dx)=\sqrt{\frac\pi t}", font_size=36).move_to([0, 3.3, 0])
        rc = VGroup(
            Tex(r"$t\ge t_0>0$: majorant $g$ works", font_size=30, color=UPC),
            MathTex(r"G'(t)=-\int x^2e^{-tx^2}\,\mathrm dx", font_size=32),
            MathTex(r"G'(t)=-\frac{\sqrt\pi}{2}\,t^{-3/2}", font_size=32),
            MathTex(r"t=1:\ \int_{\mathbb R}x^2e^{-x^2}\,\mathrm dx=\frac{\sqrt\pi}2\approx0.886", font_size=32, color=HI),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.7, -0.2, 0])
        with self.say("Sheet three: G of t, the integral of e to the minus t x squared, equals root of pi over t. "
                      "The t derivative of the integrand has absolute value x squared e to the minus t x squared. "
                      "No single majorant works for all t above zero, so restrict to t at least t zero: then x "
                      "squared e to the minus t zero x squared dominates, and it never depends on t. Differentiate "
                      "both sides and set t equal to one: the integral of x squared e to the minus x squared is "
                      "root pi over two."):
            self.play(Write(g1), run_time=2)
            self.play(Create(ax), FadeIn(xl), run_time=1)
            self.add(cur, curl)
            self.play(tT.animate.set_value(2.5), run_time=self.t_left(0.25))
            self.play(Create(majd), FadeIn(majl), FadeIn(rc[0]), run_time=1.5)
            self.play(tT.animate.set_value(t0), run_time=self.t_left(0.3))
            self.play(Write(rc[1]), tT.animate.set_value(1.0), run_time=self.t_left(0.35))
            self.play(Write(rc[2]), run_time=self.t_left(0.45))
            self.play(Write(rc[3]), run_time=self.t_left(0.8))
        self.clear_all()

        self.outro([
            (r"monotone: $0\le f_n\nearrow f$ $\Rightarrow$ $\int f_n\to\int f$, no integrability needed",
             "Monotone convergence: increasing, non-negative, no integrability needed."),
            (r"dominated: $f_n\to f$ a.e., $|f_n|\le g$, $\int g<\infty$ $\Rightarrow$ $\int f_n\to\int f$",
             "Dominated convergence: one integrable majorant for all n."),
            (r"Fatou: $\int\liminf f_n\le\liminf\int f_n$", "Fatou: mass can be lost, never gained."),
            (r"$F'(t)=\int\partial_tf\,\mathrm d\mu$ if $|\partial_tf|\le g$; $g$ may depend on $t_0$, never on $t$",
             "Differentiate under the integral with one majorant; it may depend on t zero, never on t."),
        ])


# =========================================================================== c04
class M3Ch04Fubini(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c04"
    TITLE = "Product measures, Fubini and change of variables"

    def construct(self):
        self.intro("Produktmaße, Satz von Fubini und Transformationssatz",
                   "Integrals in several dimensions: slice them, swap the order of integration, or change "
                   "coordinates, and know exactly when each step is allowed.")

        # ---- Cavalieri: disc and ball by slicing
        R = 1.5
        c1, c2 = np.array([-5.0, -0.7, 0]), np.array([-1.6, -0.7, 0])
        disc = Circle(radius=R, color=FC, fill_opacity=0.25).move_to(c1)
        ball = Circle(radius=R, color=FC, fill_opacity=0.12).move_to(c2)
        equ = DashedVMobject(Ellipse(width=2 * R, height=0.5, color=FC), num_dashes=30).move_to(c2)
        dl = MathTex(r"B_r^2", font_size=30, color=FC).next_to(disc, DOWN, buff=0.2)
        bl = MathTex(r"B_r^3", font_size=30, color=FC).next_to(ball, DOWN, buff=0.2)
        xT = ValueTracker(-0.95)
        sl = always_redraw(lambda: Line(c1 + R * np.array([xT.get_value(), -np.sqrt(1 - xT.get_value() ** 2), 0]),
                                        c1 + R * np.array([xT.get_value(), np.sqrt(1 - xT.get_value() ** 2), 0]),
                                        color=HI, stroke_width=6))

        def bslice():
            h = 2 * R * np.sqrt(max(1 - xT.get_value() ** 2, 1e-4))
            return Ellipse(width=0.28 * h + 0.03, height=h, color=HI, fill_opacity=0.5,
                           stroke_width=2).move_to(c2 + RIGHT * R * xT.get_value())

        bs = always_redraw(bslice)
        hd = Tex(r"Cavalieri (\emph{Prinzip von Cavalieri}):\ \ $\lambda^d=\lambda^1\otimes\dots\otimes\lambda^1$",
                 font_size=36, color=HI).to_edge(UP, buff=0.35)
        cc = VGroup(
            MathTex(r"\lambda^d(A)=\int\lambda^{d-1}(A_x)\,\lambda(\mathrm dx)", font_size=36, color=HI),
            MathTex(r"\lambda^2(B_r)=\int_{-r}^{r}2\sqrt{r^2-x^2}\,\mathrm dx=\pi r^2", font_size=34),
            MathTex(r"\lambda^3(B_r)=\int_{-r}^{r}\pi\,(r^2-x^2)\,\mathrm dx=\tfrac43\pi r^3", font_size=34),
            Tex(r"sheet 4: $\lambda^d(B^d_r)$ by induction on $d$", font_size=30, color=GREY_B),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([3.7, -0.6, 0])
        with self.say("The Lebesgue measure on R d is the product of one-dimensional ones, and that gives "
                      "Cavalieri's principle, Prinzip von Cavalieri: a volume is the integral of the areas of its "
                      "slices. Slice a disc: the slice at x has length two root of r squared minus x squared, and "
                      "integrating gives pi r squared. Slice a ball: discs of area pi times r squared minus x "
                      "squared give four thirds pi r cubed. Sheet four runs this as an induction for the ball in d "
                      "dimensions."):
            self.play(FadeIn(hd), Create(disc), Create(ball), Create(equ), FadeIn(dl), FadeIn(bl), run_time=1.5)
            self.play(Write(cc[0]), run_time=1.5)
            self.wait(self.t_left(0.2))
            self.add(sl, bs)
            self.play(xT.animate.set_value(0.95), Write(cc[1]), run_time=self.t_left(0.4))
            self.play(xT.animate.set_value(-0.95), Write(cc[2]), run_time=self.t_left(0.6))
            self.play(xT.animate.set_value(0.2), FadeIn(cc[3]), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- Tonelli and Fubini
        ax = ax_plain([0, 4, 1], [0, 4, 1], 4.4, 4.4).move_to([-4.3, -0.9, 0])
        a1 = Line(ax.c2p(1, 0), ax.c2p(2.8, 0), color=FC, stroke_width=9)
        a2 = Line(ax.c2p(0, 1.4), ax.c2p(0, 3.2), color=UPC, stroke_width=9)
        rect = Polygon(ax.c2p(1, 1.4), ax.c2p(2.8, 1.4), ax.c2p(2.8, 3.2), ax.c2p(1, 3.2), color=HI,
                       fill_opacity=0.35)
        a1l = MathTex("A_1", font_size=30, color=FC).next_to(a1, DOWN, buff=0.15)
        a2l = MathTex("A_2", font_size=30, color=UPC).next_to(a2, LEFT, buff=0.15)
        rf = MathTex(r"(\mu_1\otimes\mu_2)(A_1\times A_2)=\mu_1(A_1)\,\mu_2(A_2)", font_size=34).to_edge(UP, buff=0.35)
        ton = VGroup(
            Tex(r"\textbf{Tonelli:} $f\ge0$ measurable, $\mu_1,\mu_2$ $\sigma$-finite:", font_size=32),
            MathTex(r"\int f\,\mathrm d(\mu_1\otimes\mu_2)=\int\!\Big(\int f\,\mathrm d\mu_2\Big)\mathrm d\mu_1"
                    r"=\int\!\Big(\int f\,\mathrm d\mu_1\Big)\mathrm d\mu_2", font_size=30),
            Tex(r"(values in $[0,\infty]$, no integrability needed)", font_size=28, color=GREY_B),
            Tex(r"\textbf{Fubini:} the same for $f$ of either sign, if $\int|f|\,\mathrm d(\mu_1\otimes\mu_2)<\infty$",
                font_size=32),
            Tex(r"$\Rightarrow$ check $\int|f|<\infty$ with Tonelli first", font_size=32, color=HI),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        if ton.width > 8.2:
            ton.scale_to_fit_width(8.2)
        ton.move_to([2.45, -0.6, 0])
        with self.say("The product measure is fixed by the rectangle formula: the measure of A one times A two is "
                      "the product of the measures. Tonelli: for a non-negative measurable f on a product of sigma "
                      "finite spaces, the double integral equals both iterated integrals, finite or not. Fubini: "
                      "for f of either sign the same holds, if f is integrable. So check that first, with Tonelli "
                      "applied to the absolute value."):
            self.play(Write(rf), Create(ax), run_time=1.5)
            self.play(Create(a1), Create(a2), FadeIn(a1l), FadeIn(a2l), run_time=1)
            self.play(FadeIn(rect), run_time=self.t_left(0.15))
            self.play(FadeIn(ton[0]), FadeIn(ton[1]), run_time=self.t_left(0.3))
            self.play(FadeIn(ton[2]), run_time=self.t_left(0.2))
            self.play(FadeIn(ton[3]), run_time=self.t_left(0.4))
            self.play(FadeIn(ton[4]), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- worked example: sin(y)/y over the triangle 0 < x < y < pi
        ax = ax_plain([0, 3.5, 1], [0, 3.5, 1], 4.6, 4.6).move_to([-4.0, -0.9, 0])
        labs = VGroup(MathTex("x", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1),
                      MathTex("y", font_size=30).next_to(ax.y_axis, UP, buff=0.1),
                      MathTex(r"\pi", font_size=28).next_to(ax.c2p(PI, 0), DOWN, buff=0.1),
                      MathTex(r"\pi", font_size=28).next_to(ax.c2p(0, PI), LEFT, buff=0.1))
        tri = Polygon(ax.c2p(0, 0), ax.c2p(PI, PI), ax.c2p(0, PI), stroke_color=FC, fill_color=FC, fill_opacity=0.25)
        dlab = MathTex("D", font_size=32, color=FC).move_to(ax.c2p(0.9, 2.3))
        yT = ValueTracker(0.1)
        hsl = always_redraw(lambda: Line(ax.c2p(0, yT.get_value()), ax.c2p(yT.get_value(), yT.get_value()),
                                         color=HI, stroke_width=7))
        hll = always_redraw(lambda: MathTex(r"\text{length } y", font_size=28, color=HI).next_to(
            ax.c2p(yT.get_value(), yT.get_value()), RIGHT, buff=0.15))
        q = MathTex(r"\int_D\frac{\sin y}{y}\,\lambda^2(\mathrm d(x,y)),\quad D=\{0<x<y<\pi\}", font_size=36).to_edge(UP, buff=0.35)
        bad = MathTex(r"\int_0^\pi\!\Big(\int_x^\pi\frac{\sin y}{y}\,\mathrm dy\Big)\mathrm dx:\ \text{no elementary antiderivative}",
                      font_size=30, color=GREY_B)
        bad.scale_to_fit_width(min(bad.width, 7.6)).move_to([2.7, 1.9, 0])
        good = VGroup(
            Tex(r"$f\ge0$ on $D$: Tonelli, any order", font_size=30, color=LOW),
            MathTex(r"=\int_0^\pi\Big(\int_0^y\mathrm dx\Big)\frac{\sin y}{y}\,\mathrm dy", font_size=34),
            MathTex(r"=\int_0^\pi y\,\frac{\sin y}{y}\,\mathrm dy=\int_0^\pi\sin y\,\mathrm dy=2", font_size=34, color=HI),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([2.6, -0.8, 0])
        with self.say("Sheet four: sine y over y on the triangle where x runs from zero to y, and y from zero to "
                      "pi. The integrand is not negative there, so Tonelli lets us pick the order. Integrating "
                      "over y first needs an antiderivative of sine y over y, which has no elementary form. "
                      "Integrate over x first: at height y the slice has length y, which cancels the denominator, "
                      "and what remains is the integral of sine y from zero to pi: two."):
            self.play(Write(q), Create(ax), FadeIn(labs), run_time=1.5)
            self.play(FadeIn(tri), FadeIn(dlab), run_time=1)
            self.play(FadeIn(bad), run_time=self.t_left(0.3))
            self.play(FadeIn(good[0]), run_time=self.t_left(0.15))
            self.add(hsl, hll)
            self.play(yT.animate.set_value(3.0), Write(good[1]), run_time=self.t_left(0.5), rate_func=linear)
            self.play(Write(good[2]), yT.animate.set_value(1.6), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- counterexample
        N = 28
        ax = ax_plain([0, 1, 1], [0, 1, 1], 4.6, 4.6).move_to([-3.9, -0.5, 0])
        cells = VGroup()
        for i in range(N):
            for j in range(N):
                x, y = (i + 0.5) / N, (j + 0.5) / N
                v = (x * x - y * y) / (x * x + y * y) ** 2
                c = interpolate_color(BLACK, RED_C if v > 0 else BLUE_C, min(1, abs(v) / 6) ** 0.5)
                cells.add(Square(side_length=4.6 / N, stroke_width=0, fill_color=c, fill_opacity=1)
                          .move_to(ax.c2p(x, y)))
        cl = VGroup(MathTex("x", font_size=28).next_to(ax.c2p(1, 0), DOWN, buff=0.1),
                    MathTex("y", font_size=28).next_to(ax.c2p(0, 1), LEFT, buff=0.1))
        fx = MathTex(r"f(x,y)=\frac{x^2-y^2}{(x^2+y^2)^2}\ \ \text{on}\ (0,1)^2", font_size=40).move_to([2.6, 2.4, 0])
        r1 = MathTex(r"\int_0^1\!\!\int_0^1 f\,\mathrm dy\,\mathrm dx=\int_0^1\frac{\mathrm dx}{1+x^2}=+\frac\pi4",
                     font_size=36, color=RED_C).move_to([2.6, 0.9, 0])
        r2 = MathTex(r"\int_0^1\!\!\int_0^1 f\,\mathrm dx\,\mathrm dy=-\frac\pi4", font_size=36, color=BLUE_C).move_to([2.6, -0.5, 0])
        r3 = MathTex(r"\int\!\!\int|f|=\infty\ \Rightarrow\ \text{Fubini makes no promise}", font_size=34,
                     color=HI).move_to([2.6, -2.0, 0])
        with self.say("Skip the check, and this happens. Take x squared minus y squared, over x squared plus y "
                      "squared, squared, on the unit square. Integrating over y first gives pi over four, over x "
                      "first minus pi over four. The absolute value has infinite integral near the corner, so "
                      "Fubini makes no promise."):
            self.play(FadeIn(cells, lag_ratio=0.002), FadeIn(cl), Write(fx), run_time=2.5)
            self.play(Write(r1), run_time=self.t_left(0.4))
            self.play(Write(r2), run_time=self.t_left(0.5))
            self.play(FadeIn(r3), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- change of variables: polar coordinates
        lp = NumberPlane(x_range=[0, 2, 0.5], y_range=[0, 2 * PI, PI / 4], x_length=2.8, y_length=4.4,
                         background_line_style={"stroke_color": FC, "stroke_width": 2, "stroke_opacity": 0.8},
                         axis_config={"stroke_opacity": 0})
        lp.move_to([-5.0, -0.8, 0])
        rl = MathTex("r", font_size=30).next_to(lp, DOWN, buff=0.1)
        tl = MathTex(r"\varphi", font_size=30).next_to(lp, LEFT, buff=0.1)
        grid = VGroup()
        for r in np.linspace(0.25, 2, 8):
            grid.add(ParametricFunction(lambda t, r=r: [r * np.cos(t), r * np.sin(t), 0], t_range=[0, 2 * PI],
                                        color=FC, stroke_width=2))
        for t in np.linspace(0, 2 * PI, 17)[:-1]:
            grid.add(Line([0, 0, 0], [2 * np.cos(t), 2 * np.sin(t), 0], color=FC, stroke_width=2))
        grid.move_to([-0.2, -0.8, 0])
        cut = Line([-0.2, -0.8, 0], [1.8, -0.8, 0], color=RED, stroke_width=5)
        arr = Arrow([-3.3, -0.8, 0], [-2.4, -0.8, 0], buff=0, color=GREY_B)
        phl = MathTex(r"\phi", font_size=32).next_to(arr, UP, buff=0.1)
        cell = Polygon(*[[-0.2 + r * np.cos(t), -0.8 + r * np.sin(t), 0] for r, t in
                         [(1.25, PI / 8), (1.5, PI / 8), (1.5, PI / 4), (1.25, PI / 4)]],
                       color=HI, fill_opacity=0.6, stroke_width=0)
        cel = MathTex(r"r\,\mathrm dr\,\mathrm d\varphi", font_size=30, color=HI).move_to([1.15, 0.35, 0])
        tf = MathTex(r"\int_V f\,\mathrm d\lambda^d=\int_U f(\phi(y))\,|\det\mathrm d\phi_y|\,\lambda^d(\mathrm dy)",
                     font_size=36).to_edge(UP, buff=0.3)
        tfl = Tex(r"$\phi:U\to V$ a $C^1$-diffeomorphism of open sets, new $\to$ old variables (\emph{Transformationssatz})",
                  font_size=28, color=GREY_B).next_to(tf, DOWN, buff=0.2)
        ga = VGroup(MathTex(r"\int_{\mathbb R^2}e^{-x^2-y^2}\,\mathrm d\lambda^2", font_size=32),
                    MathTex(r"=\int_0^{2\pi}\!\!\int_0^\infty e^{-r^2}\,r\,\mathrm dr\,\mathrm d\varphi=\pi", font_size=32),
                    Tex(r"ray $\{\varphi=0\}$: null set, remove it", font_size=28, color=RED)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        ga.scale_to_fit_width(min(ga.width, 4.6)).move_to([4.45, -1.7, 0])
        with self.say("Finally the change of variables formula, Transformationssatz. For a C one diffeomorphism "
                      "phi between open sets, the integral of f over the image equals the integral of f of phi "
                      "times the absolute Jacobian determinant. The factor belongs to the map from the new "
                      "variables to the old ones: in polar coordinates it is r, a small cell has area r d r d phi, "
                      "and the Gaussian over the plane gives pi. The ray where polar coordinates fail is a null "
                      "set, so we simply remove it."):
            self.play(Write(tf), FadeIn(tfl), run_time=2)
            self.play(Create(lp), FadeIn(rl), FadeIn(tl), run_time=1)
            self.play(GrowArrow(arr), FadeIn(phl), TransformFromCopy(lp, grid), run_time=2.5)
            self.play(FadeIn(cell), FadeIn(cel), run_time=1)
            self.play(Write(ga[0]), Write(ga[1]), run_time=self.t_left(0.5))
            self.play(Create(cut), FadeIn(ga[2]), run_time=self.t_left(0.8))
        self.clear_all()

        self.outro([
            (r"Cavalieri: $\lambda^d(A)=\int\lambda^{d-1}(A_x)\,\mathrm dx$", "Cavalieri: a volume is the integral of its slice areas."),
            (r"Tonelli for $f\ge0$; Fubini only after $\int|f|<\infty$ (by Tonelli)",
             "Tonelli for non-negative functions; Fubini only after checking integrability with Tonelli."),
            (r"choose the order that makes the inner integral easy",
             "Choose the order of integration that makes the inner integral easy."),
            (r"$\int_Vf=\int_U f\circ\phi\,|\det\mathrm d\phi|$; polar: $r\,\mathrm dr\,\mathrm d\varphi$",
             "Change variables with the absolute Jacobian of the map from new to old variables."),
        ])


# =========================================================================== c05
class M3Ch05Lp(ChapterVideo):
    COURSE = "m3"
    CHAPTER = "c05"
    TITLE = "Lebesgue spaces"

    def construct(self):
        self.intro("Lebesgue-Räume ($L^p$-Räume)",
                   "Integrability comes in grades. The L p spaces measure how integrable a function is, and L "
                   "two adds geometry: inner products, orthonormal bases and projections.")

        # ---- definition, classes
        d1 = MathTex(r"\|f\|_p=\Big(\int|f|^p\,\mathrm d\mu\Big)^{1/p}\ \ (1\le p<\infty),\qquad"
                     r"\|f\|_\infty=\inf\big\{\lambda:\ \mu(\{|f|>\lambda\})=0\big\}", font_size=36).to_edge(UP, buff=0.4)
        d2 = MathTex(r"L^p=\mathcal L^p/\!\sim,\qquad f\sim g\iff f=g\ \ \text{a.e.}", font_size=38).next_to(d1, DOWN, buff=0.4)
        ax = ax_plain([0, 6, 1], [0, 2.4, 1], 8, 2.8).shift(DOWN * 1.9 + LEFT * 1.8)
        f = lambda x: 1.2 + 0.7 * np.sin(1.1 * x)
        gr = ax.plot(f, x_range=[0, 6, 0.01], color=FC, stroke_width=4)
        holes = VGroup(*[Circle(radius=0.07, color=FC, stroke_width=3).move_to(ax.c2p(x, f(x))) for x in (1.3, 3.1, 4.6)])
        moved = VGroup(*[Dot(ax.c2p(x, y), color=UPC) for x, y in ((1.3, 0.3), (3.1, 2.2), (4.6, 2.1))])
        same = Tex(r"same element of $L^p$:\\ $\|\cdot\|_p$ is now a norm", font_size=30, color=UPC).next_to(ax, RIGHT, buff=0.1).shift(UP * 0.6)
        with self.say("For p from one to infinity, the p norm of f is the integral of the absolute value of f to "
                      "the p, to the power one over p; for p equal to infinity it is the essential supremum, the "
                      "smallest bound that holds almost everywhere. Functions that agree almost everywhere are "
                      "identified, and on these classes, L p, the p norm is a true norm."):
            self.play(Write(d1), run_time=3)
            self.play(Create(ax), Create(gr), run_time=1.2)
            self.play(Write(d2), run_time=1.5)
            self.play(FadeIn(holes), FadeIn(moved), run_time=1)
            self.play(FadeIn(same), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- power-law test and the sheet example
        ax = ax_plain([0, 5, 1], [0, 3.2, 1], 5.6, 3.4).move_to([-3.6, 0.2, 0])
        aT = ValueTracker(0.5)
        gr = always_redraw(lambda: ax.plot(lambda x: x ** -aT.get_value(), x_range=[3.2 ** (-1 / aT.get_value()), 5, 0.005],
                                           color=FC, stroke_width=4))
        gl = always_redraw(lambda: MathTex(rf"|x|^{{-\alpha}},\ \alpha={aT.get_value():.2f}", font_size=32,
                                           color=FC).move_to(ax.c2p(3.2, 2.4)))
        z0 = Tex(r"near $0$:\\ $\alpha p<1$", font_size=28, color=LOW).next_to(ax.c2p(0.7, 0), DOWN, buff=0.3)
        zi = Tex(r"at $\infty$: $\alpha p>1$", font_size=28, color=UPC).next_to(ax.c2p(4.2, 0), DOWN, buff=0.3)
        pl = NumberLine(x_range=[1, 6, 1], length=4.8, include_numbers=True, font_size=26).move_to([3.3, 0.9, 0])
        pinf = MathTex(r"p\to\infty", font_size=26).next_to(pl, RIGHT, buff=0.15)
        b0 = always_redraw(lambda: Line(pl.n2p(1), pl.n2p(min(6, 1 / aT.get_value())), color=LOW, stroke_width=10).shift(UP * 0.45))
        bi = always_redraw(lambda: Line(pl.n2p(min(6, 1 / aT.get_value())), pl.n2p(6), color=UPC, stroke_width=10).shift(UP * 0.85))
        lb = MathTex(r"p<1/\alpha", font_size=28, color=LOW).move_to([2.3, 2.45, 0])
        li = MathTex(r"p>1/\alpha", font_size=28, color=UPC).move_to([5.4, 2.45, 0])
        rule = Tex(r"large $p$ punishes singularities, small $p$ punishes slow decay", font_size=32,
                   color=HI).to_edge(UP, buff=0.4)
        with self.say("Which p? Power laws decide. The absolute value of x to the minus alpha is p integrable near "
                      "zero exactly when alpha p is below one, and at infinity exactly when alpha p is above one. "
                      "Large p punishes singularities, small p punishes slow decay."):
            self.play(Create(ax), FadeIn(rule), run_time=1.2)
            self.add(gr, gl)
            self.play(FadeIn(z0), FadeIn(zi), Create(pl), FadeIn(pinf), run_time=1.5)
            self.add(b0, bi)
            self.play(FadeIn(lb), FadeIn(li), run_time=1)
            self.play(aT.animate.set_value(0.3), run_time=self.t_left(0.9))
        ex = VGroup(
            MathTex(r"e^{-x^2}:\ \ p\in[1,\infty]", font_size=32),
            MathTex(r"\tfrac1{1+x^2}\le\min(1,x^{-2}):\ \ p\in[1,\infty]", font_size=32),
            MathTex(r"\tfrac{\sin x}{x}:\ |f|\le\min(1,|x|^{-1})\ \Rightarrow\ p\in(1,\infty]", font_size=32, color=HI),
            Tex(r"$p=1$: humps $\ge\frac{2}{(k+1)\pi}$, harmonic series", font_size=28, color=GREY_B),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        ex.scale_to_fit_width(min(ex.width, 6.4)).move_to([3.65, -1.7, 0])
        with self.say("Sheet six. The Gaussian and one over one plus x squared are bounded and decay fast enough "
                      "for every p. Sine x over x is bounded and its tail is at most one over x, so it lies in L p "
                      "for every p above one, infinity included. For p equal to one, its humps add up like the "
                      "harmonic series."):
            self.play(FadeIn(ex[0]), aT.animate.set_value(0.6), run_time=self.t_left(0.25))
            self.play(FadeIn(ex[1]), run_time=self.t_left(0.3))
            self.play(FadeIn(ex[2]), aT.animate.set_value(1.0), run_time=self.t_left(0.5))
            self.play(FadeIn(ex[3]), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- Hoelder, Minkowski, inclusion, Riesz-Fischer
        h = MathTex(r"\|fg\|_1\le\|f\|_p\,\|g\|_q,\quad \frac1p+\frac1q=1", font_size=40)
        hl = Tex(r"Hölder ($p=q=2$: Cauchy--Schwarz)", font_size=28, color=GREY_B)
        m = MathTex(r"\|f+g\|_p\le\|f\|_p+\|g\|_p", font_size=40)
        ml = Tex("Minkowski", font_size=28, color=GREY_B)
        inc = MathTex(r"\mu(\Omega)<\infty,\ p\le q:\ \ \|f\|_p\le\mu(\Omega)^{\frac1p-\frac1q}\|f\|_q", font_size=36)
        incl = Tex(r"so $L^q\subseteq L^p$; on $\mathbb R$ no inclusion either way", font_size=28, color=GREY_B)
        rf = MathTex(r"L^p\ \text{complete},\ 1\le p\le\infty", font_size=38, color=HI)
        rfl = Tex(r"Riesz--Fischer: a Banach space (\emph{Banachraum})", font_size=28, color=GREY_B)
        col = VGroup(VGroup(h, hl).arrange(DOWN, buff=0.12), VGroup(m, ml).arrange(DOWN, buff=0.12),
                     VGroup(inc, incl).arrange(DOWN, buff=0.12), VGroup(rf, rfl).arrange(DOWN, buff=0.12)
                     ).arrange(DOWN, buff=0.45)
        col.scale_to_fit_width(min(col.width, 7.0)).move_to([3.2, 0, 0])
        ax = ax_plain([1, 3.2, 1], [0, 6.0, 2], 5.0, 4.6).move_to([-4.0, -0.4, 0])
        pls = VGroup(*[MathTex(str(k), font_size=26).next_to(ax.c2p(k, 0), DOWN, buff=0.12) for k in (1, 2, 3)])
        pxl = MathTex("p", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1)
        asy = DashedLine(ax.c2p(3, 0), ax.c2p(3, 6), color=RED)
        pT = ValueTracker(1.0)
        nrm = always_redraw(lambda: ax.plot(lambda p: (3 / (3 - p)) ** (1 / p), x_range=[1, pT.get_value(), 0.005],
                                            color=FC, stroke_width=4))
        nd = always_redraw(lambda: Dot(ax.c2p(pT.get_value(), (3 / (3 - pT.get_value())) ** (1 / pT.get_value())),
                                       color=HI, radius=0.06))
        nl = always_redraw(lambda: MathTex(rf"\|x^{{-1/3}}\|_{{L^p[0,1]}}={(3 / (3 - pT.get_value())) ** (1 / pT.get_value()):.2f}",
                                           font_size=30, color=FC).next_to(ax, UP, buff=0.2))
        with self.say("Two inequalities do most of the work. Hölder: the one norm of f g is at most the p norm of f "
                      "times the q norm of g, for conjugate exponents; with p and q equal to two it is "
                      "Cauchy-Schwarz. Minkowski is the triangle inequality. On a space of finite measure, Hölder "
                      "gives the inclusion: L q lies inside L p when p is below q. On zero to one, the p norm of x "
                      "to the minus one third grows with p and blows up at three. And Riesz-Fischer: every L p is "
                      "complete."):
            self.play(Write(h), FadeIn(hl), run_time=2.5)
            self.play(Write(m), FadeIn(ml), run_time=self.t_left(0.2))
            self.play(Write(inc), FadeIn(incl), run_time=self.t_left(0.3))
            self.play(Create(ax), FadeIn(pls), FadeIn(pxl), Create(asy), run_time=1)
            self.add(nrm, nd, nl)
            self.play(pT.animate.set_value(2.93), run_time=self.t_left(0.75), rate_func=rate_functions.ease_in_sine)
            self.play(Write(rf), FadeIn(rfl), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- L^p convergence vs a.e. convergence
        nT = ValueTracker(1)
        a1 = ax_plain([0, 1, 1], [0, 4.4, 1], 5.2, 3.6).move_to([-3.5, -0.1, 0])
        pk = always_redraw(lambda: box(a1, 0, 1 / nT.get_value(), np.sqrt(nT.get_value()), UPC, op=0.55, sw=2))
        l1 = MathTex(r"\sqrt n\,1_{(0,1/n)}:\ \ \to0\ \text{everywhere},\ \ \|f_n\|_2=1", font_size=30, color=UPC).next_to(a1, UP, buff=0.2)
        a2 = ax_plain([0, 1, 1], [0, 1.6, 1], 5.2, 3.6).move_to([3.5, -0.1, 0])
        mT = ValueTracker(2)

        def tw():
            mm = int(mT.get_value())
            k = int(np.floor(np.log2(mm)))
            j = mm - 2 ** k
            return box(a2, j / 2 ** k, (j + 1) / 2 ** k, 1, LOW, op=0.55, sw=2)

        tb = always_redraw(tw)
        x0 = 0.37
        probe = DashedLine(a2.c2p(x0, 0), a2.c2p(x0, 1.45), color=HI)
        pv = always_redraw(lambda: MathTex(
            rf"h_n(x_0)={1 if tw().get_left()[0] <= a2.c2p(x0, 0)[0] <= tw().get_right()[0] else 0}",
            font_size=30, color=HI).move_to(a2.c2p(0.66, 1.35)))
        l2 = MathTex(r"\text{sliding blocks: }\|h_n\|_p\to0,\ \text{no point converges}", font_size=30,
                     color=LOW).next_to(a2, UP, buff=0.2)
        link = Tex(r"$L^p$-convergence $\Rightarrow$ a subsequence converges a.e.;\ \ "
                   r"a.e.\ + majorant $\Rightarrow$ $L^p$", font_size=32).to_edge(DOWN, buff=0.35)
        with self.say("Convergence in L p and pointwise convergence differ. The peak root n on zero to one over n "
                      "tends to zero at every point but keeps two norm one, so it converges to nothing in L two. "
                      "The sliding dyadic blocks have norms tending to zero, yet converge at no point. The link: "
                      "an L p convergent sequence has an almost everywhere convergent subsequence."):
            self.play(Create(a1), Create(a2), FadeIn(l1), FadeIn(l2), Create(probe), run_time=1.5)
            self.add(pk, tb, pv)
            self.play(nT.animate.set_value(16), mT.animate.set_value(31.99), run_time=self.t_left(0.7), rate_func=linear)
            self.play(FadeIn(link), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- L^2: inner product, bases, Gram-Schmidt -> Legendre
        ip = MathTex(r"\langle f,g\rangle_2=\int\overline f\,g\,\mathrm d\mu", font_size=40).move_to([-3.4, 3.2, 0])
        ipl = Tex(r"antilinear in the first slot", font_size=26, color=GREY_B).next_to(ip, DOWN, buff=0.12)
        pa = MathTex(r"f=\sum_k\langle f_k,f\rangle f_k\iff\|f\|_2^2=\sum_k|\langle f_k,f\rangle|^2", font_size=34,
                     color=HI).move_to([3.3, 3.2, 0])
        pal = Tex(r"complete orthonormal basis $\iff$ Parseval", font_size=26, color=GREY_B).next_to(pa, DOWN, buff=0.12)
        ax = ax_plain([-1, 1, 0.5], [-2.1, 2.1, 1], 6.0, 4.6).move_to([-3.0, -1.4, 0])
        xl = VGroup(MathTex("-1", font_size=24).next_to(ax.c2p(-1, 0), DL, buff=0.05),
                    MathTex("1", font_size=24).next_to(ax.c2p(1, 0), DR, buff=0.05))
        Ps = [lambda x: 1 + 0 * x, lambda x: x, lambda x: (3 * x * x - 1) / 2, lambda x: (5 * x ** 3 - 3 * x) / 2]
        cols = [FC, LOW, UPC, PINK]
        mons = [ax.plot(lambda x, n=n: x ** n, x_range=[-1, 1, 0.01], color=cols[n], stroke_width=3) for n in range(4)]
        qs = [ax.plot(lambda x, n=n: np.sqrt((2 * n + 1) / 2) * Ps[n](x), x_range=[-1, 1, 0.01], color=cols[n],
                      stroke_width=4) for n in range(4)]
        mlab = MathTex(r"1,\ x,\ x^2,\ x^3", font_size=32).move_to([3.3, 0.9, 0])
        gs = MathTex(r"v_n=m_n-\sum_{j<n}\langle q_j,m_n\rangle q_j,\quad q_n=\frac{v_n}{\|v_n\|_2}", font_size=32).move_to([3.3, 0.0, 0])
        qlab = VGroup(
            MathTex(r"q_n=\sqrt{\tfrac{2n+1}{2}}\,P_n", font_size=32, color=HI),
            MathTex(r"P_2=\tfrac{3x^2-1}2,\ \ P_3=\tfrac{5x^3-3x}2", font_size=30),
            Tex(r"Legendre polynomials, complete in $L^2([-1,1])$", font_size=28, color=GREY_B),
        ).arrange(DOWN, buff=0.22).move_to([3.3, -1.9, 0])
        with self.say("For p equal to two there is an inner product, the integral of f bar times g, antilinear in "
                      "the first slot: L two is a Hilbert space. An orthonormal basis is complete when every f is "
                      "the sum of its coefficients times the basis vectors, equivalently when Parseval's identity "
                      "holds. Sheet seven runs Gram-Schmidt on one, x, x squared, x cubed over minus one to one: "
                      "out come the normalised Legendre polynomials."):
            self.play(Write(ip), FadeIn(ipl), run_time=1.5)
            self.play(Write(pa), FadeIn(pal), run_time=self.t_left(0.3))
            self.play(Create(ax), FadeIn(xl), *[Create(c) for c in mons], FadeIn(mlab), run_time=1.5)
            self.play(Write(gs), run_time=1.5)
            dt = self.t_left(0.7) / 4
            for n in range(4):
                self.play(Transform(mons[n], qs[n]), run_time=dt)
            self.play(FadeIn(qlab), run_time=self.t_left(0.8))
        self.clear_all()

        self.outro([
            (r"$|x|^{-\alpha}\in L^p$: near $0$ iff $\alpha p<1$, at $\infty$ iff $\alpha p>1$",
             "Power laws decide: a singularity needs alpha p below one, a tail needs alpha p above one."),
            (r"Hölder; finite measure: $L^q\subseteq L^p$ for $p\le q$",
             "Hölder gives the inclusions on spaces of finite measure."),
            (r"$L^p$-convergence $\ne$ a.e.\ convergence; a subsequence links them",
             "Convergence in L p and almost everywhere differ; a subsequence links them."),
            (r"$L^2$: Hilbert space, Parseval, Gram--Schmidt $\to$ Legendre",
             "L two is a Hilbert space: bases, Parseval, and Gram-Schmidt."),
        ])
