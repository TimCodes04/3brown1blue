"""M3 Mathematik in 20 minutes, chapters 1-5 (Riemann's limits, measures and probability,
the Lebesgue integral, convergence theorems, Fubini and change of variables)."""
from math import comb, factorial

from e3_overview_common import *

FC = BLUE_C       # the function / integrand
LOW = TEAL_C      # lower step functions, simple functions
UPC = ORANGE      # upper step functions
HI = YELLOW       # highlights, level sets


def ax_plain(xr, yr, xl, yl, **kw):
    return Axes(x_range=xr, y_range=yr, x_length=xl, y_length=yl,
                axis_config={"include_ticks": False}, **kw)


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


def box(ax, a, b, h, color, op=0.4, sw=1):
    return Polygon(ax.c2p(a, 0), ax.c2p(b, 0), ax.c2p(b, h), ax.c2p(a, h),
                   stroke_color=color, stroke_width=sw, fill_color=color, fill_opacity=op)


def fR(x):
    return 1.55 + 0.85 * np.sin(1.3 * x) + 0.35 * np.sin(3.3 * x + 0.6)


# =========================================================================== 1
class M3C01Riemann(Chapter):
    TITLE = "Why Riemann is not enough"

    def construct(self):
        title = Tex(r"M3 in 20 minutes", font_size=72).shift(UP * 2.6)
        names = ["Why Riemann is not enough", "Measures and probability", "The Lebesgue integral",
                 "Convergence theorems", "Fubini and change of variables", "Lebesgue spaces $L^p$",
                 "Curve integrals and holomorphy", "Cauchy's theorem and formula", "Laurent series and residues",
                 "Fourier techniques"]
        items = VGroup(*[Tex(f"{i + 1}.\\ {c}", font_size=34) for i, c in enumerate(names)])
        c1 = VGroup(*items[:5]).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        c2 = VGroup(*items[5:]).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        cols = VGroup(c1, c2).arrange(RIGHT, buff=1.0, aligned_edge=UP).next_to(title, DOWN, buff=0.8)
        with self.say("This is M3 in twenty minutes. The goal is a pass, so we keep to what the exam asks: "
                      "the exact statements of the key theorems, their hypotheses, and the standard "
                      "computations. Ten short chapters. The first half builds the Lebesgue integral and its "
                      "theorems; the second half is complex analysis, the residue theorem and Fourier series."):
            self.play(Write(title), run_time=2)
            self.play(LaggedStart(*[FadeIn(m, shift=RIGHT * 0.2) for m in items], lag_ratio=0.3),
                      run_time=self.t_left(0.9))
        self.play(FadeOut(VGroup(title, cols)))
        self.card(1, "Why Riemann is not enough", "Grenzen des Riemann-Integrals")

        # ---- Riemann: squeeze between step functions
        ax = ax_plain([0, 6.2, 1], [0, 3.2, 1], 10, 4.4).shift(DOWN * 0.9)
        xl = MathTex("x", font_size=32).next_to(ax.x_axis, RIGHT, buff=0.1)
        graph = ax.plot(fR, x_range=[0, 6, 0.01], color=FC, stroke_width=4)
        fl = MathTex("f", color=FC, font_size=36).next_to(ax.c2p(6, fR(6)), RIGHT, buff=0.15)

        def steps(n, lower):
            xs = np.linspace(0, 6, n + 1)
            g = VGroup()
            for a, b in zip(xs[:-1], xs[1:]):
                v = fR(np.linspace(a, b, 60))
                g.add(box(ax, a, b, v.min() if lower else v.max(), LOW if lower else UPC,
                          op=0.55 if lower else 0.18))
            return g

        lo, up = steps(4, True), steps(4, False)
        eq = MathTex(r"\underline{\int} f=\sup_{\varphi\le f}\int\varphi", r"\ \le\ ",
                     r"\inf_{\psi\ge f}\int\psi=\overline{\int} f", font_size=40).to_edge(UP, buff=0.4)
        eq[0].set_color(LOW)
        eq[2].set_color(UPC)
        with self.say("Start with the integral you know. Riemann squeezes a function between step functions, "
                      "lower ones below and upper ones above. If the best lower and the best upper integral "
                      "agree, f is Riemann integrable, Riemann-integrierbar, and refining the partition closes "
                      "the gap. That covers continuous and monotone functions on a closed bounded interval."):
            self.play(Create(ax), FadeIn(xl), Create(graph), FadeIn(fl), run_time=1.5)
            self.play(FadeIn(up), FadeIn(lo), Write(eq), run_time=2)
            for n in (8, 16, 40):
                self.play(Transform(up, steps(n, False)), Transform(lo, steps(n, True)),
                          run_time=self.t_left(0.3))
        self.clear_all()

        # ---- Dirichlet function
        axd = ax_plain([0, 1, 1], [0, 1.3, 1], 5.4, 3.2).move_to([-2.5, 0.4, 0])
        rng = np.random.default_rng(3)
        qs = sorted({i / d for d in range(1, 14) for i in range(0, d + 1)})
        rat = VGroup(*[Dot(axd.c2p(q, 1), radius=0.035, color=HI) for q in qs])
        irr = VGroup(*[Dot(axd.c2p(x, 0), radius=0.035, color=FC) for x in rng.uniform(0, 1, 70)])
        psi = Line(axd.c2p(0, 1.12), axd.c2p(1, 1.12), color=UPC, stroke_width=4)
        phi = Line(axd.c2p(0, -0.08), axd.c2p(1, -0.08), color=LOW, stroke_width=4)
        l1 = MathTex(r"1\ \text{on }\mathbb Q", font_size=30, color=HI).next_to(axd.c2p(0, 1), LEFT, buff=0.2)
        l0 = MathTex(r"0\ \text{else}", font_size=30, color=FC).next_to(axd.c2p(0, 0), LEFT, buff=0.2)
        dl = MathTex(r"D=1_{\mathbb Q\cap[0,1]}", font_size=44).move_to([3.4, 1.6, 0])
        dv = MathTex(r"\overline{\int} D=1", r"\ \ne\ ", r"\underline{\int} D=0", font_size=44).next_to(dl, DOWN, buff=0.5)
        dv[0].set_color(UPC)
        dv[2].set_color(LOW)
        with self.say("Now the Dirichlet function: one on the rationals, zero on the irrationals. Every interval, "
                      "however small, contains both kinds of points. So every upper step function is at least "
                      "one, and every lower one at most zero. Upper integral one, lower integral zero: not "
                      "integrable, although the function vanishes outside a countable set."):
            self.play(Create(axd), FadeIn(l1), FadeIn(l0), run_time=1)
            self.play(LaggedStart(FadeIn(rat, lag_ratio=0.02), FadeIn(irr, lag_ratio=0.02), lag_ratio=0.5),
                      Write(dl), run_time=2.5)
            self.play(Create(psi), Create(phi), run_time=1.5)
            self.play(Write(dv), run_time=1.5)
        d2 = VGroup(
            Tex(r"$\lim\int f_n=\int\lim f_n$ needs uniform convergence on $[a,b]$", font_size=34),
            Tex(r"$\big(\mathcal R([a,b]),\ \|g\|_1=\int|g|\big)$ is not complete", font_size=34),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).move_to([0, -2.55, 0])
        with self.say("Two more defects. To exchange a limit with the integral, Riemann needs uniform convergence "
                      "on a bounded interval. And the Riemann integrable functions, with the integral of the "
                      "absolute value as norm, are not complete: a Cauchy sequence can converge to something "
                      "outside the space."):
            self.play(FadeIn(d2[0], shift=UP * 0.2), run_time=1.2)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(d2[1], shift=UP * 0.2), run_time=1.2)
        self.clear_all()

        # ---- Lebesgue: slice the range
        ax = ax_plain([0, 6.2, 1], [0, 3.2, 1], 10, 4.4).shift(DOWN * 0.9 + LEFT * 0.3)
        graph = ax.plot(fR, x_range=[0, 6, 0.01], color=FC, stroke_width=4)
        xs = np.linspace(0, 6, 1501)
        vals = fR(xs)
        dy = 0.25
        levels = [y for y in np.arange(0, 3.2, dy) if np.any((vals >= y) & (vals < y + dy))]

        def band(y):
            return Polygon(ax.c2p(0, y), ax.c2p(6.2, y), ax.c2p(6.2, y + dy), ax.c2p(0, y + dy),
                           stroke_width=0, fill_color=HI, fill_opacity=0.25)

        def xset(y):
            m = (vals >= y) & (vals < y + dy)
            return VGroup(*[Line(ax.c2p(a, 0), ax.c2p(b + 0.004, 0), color=HI, stroke_width=9)
                            for a, b in runs(m, xs)])

        def cols(y):
            m = (vals >= y) & (vals < y + dy)
            return VGroup(*[box(ax, a, b + 0.004, y, LOW, op=0.6, sw=0) for a, b in runs(m, xs) if y > 0])

        leq = MathTex(r"\int f\,\mathrm d\lambda\ \approx\ \sum_j y_j\;\lambda\big(f^{-1}([y_j,y_{j+1}))\big)",
                      font_size=42).to_edge(UP, buff=0.4)
        need = Tex(r"needs the size $\lambda$ of complicated sets: a measure", font_size=34, color=HI)
        need.next_to(leq, DOWN, buff=0.3)
        with self.say("Lebesgue's fix is to slice the other way. Instead of cutting the x axis into intervals, "
                      "cut the range into levels, and ask, for each level, how large the set of points is where "
                      "f lands in it. The integral becomes a sum of level heights times the sizes of these sets. "
                      "Those sets can be complicated, so first we need a way to measure them."):
            self.play(Create(ax), Create(graph), Write(leq), run_time=2)
            b = band(levels[0])
            xsg = xset(levels[0])
            self.play(FadeIn(b), FadeIn(xsg), FadeIn(cols(levels[0])), run_time=0.5)
            dt = max(0.25, (self.t_left() - 2.5) / len(levels))
            for y in levels[1:]:
                self.play(Transform(b, band(y)), Transform(xsg, xset(y)), FadeIn(cols(y)), run_time=dt)
            self.play(FadeOut(b), FadeOut(xsg), FadeIn(need), run_time=1)
        self.clear_all()


# =========================================================================== 2
class M3C02Measures(Chapter):
    TITLE = "Measures and probability spaces"

    def construct(self):
        self.card(2, "Measures and probability", "Maße und Wahrscheinlichkeitsräume")
        ax_ = VGroup(
            MathTex(r"(\sigma1)\quad \emptyset\in\mathcal A", font_size=40),
            MathTex(r"(\sigma2)\quad A\in\mathcal A\ \Rightarrow\ A^c\in\mathcal A", font_size=40),
            MathTex(r"(\sigma3)\quad A_1,A_2,\ldots\in\mathcal A\ \Rightarrow\ \bigcup_{n}A_n\in\mathcal A",
                    font_size=40),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([-3.4, 0.6, 0])
        head = Tex(r"$\sigma$-algebra $\mathcal A\subseteq\mathcal P(\Omega)$ (\emph{$\sigma$-Algebra})",
                   font_size=40, color=HI).next_to(ax_, UP, buff=0.5).align_to(ax_, LEFT)
        Om = Rectangle(width=4.6, height=3.4, color=GREY_B).move_to([4.0, 0.6, 0])
        oml = MathTex(r"\Omega", font_size=36).next_to(Om, UP, buff=0.1).align_to(Om, LEFT)
        A = Ellipse(width=2.0, height=1.4, color=FC, fill_opacity=0.5).move_to([3.3, 1.1, 0])
        Al = MathTex("A", font_size=34).move_to(A)
        comp = Difference(Om, A, stroke_width=0, fill_color=UPC, fill_opacity=0.45)
        cl = MathTex("A^c", font_size=34).move_to([5.4, -0.6, 0])
        blobs = VGroup(*[Circle(radius=r, color=LOW, fill_opacity=0.35).move_to(p) for r, p in
                         [(0.55, [2.6, 0.0, 0]), (0.45, [3.7, -0.3, 0]), (0.35, [4.6, 0.1, 0]),
                          (0.25, [5.3, -0.2, 0]), (0.17, [5.8, 0.0, 0])]])
        borel = MathTex(r"\mathcal B_{\mathbb R}=\sigma\big(\{(a,b)\}\big)\subsetneq\mathcal P(\mathbb R)",
                        font_size=40).move_to([0, -2.6, 0])
        borell = Tex("Borel sets: generated by the open intervals", font_size=30, color=GREY_B).next_to(borel, DOWN, buff=0.2)
        with self.say("Which sets can we measure? Not all of them: the Vitali set shows that no length on all subsets "
                      "of the line is translation invariant and sigma additive. So we fix a sigma algebra: a family of "
                      "sets that contains the empty set and is closed under complements and countable unions. The Borel "
                      "sigma algebra is the smallest one that contains the open sets; the open intervals already "
                      "generate it."):
            self.play(FadeIn(head), Create(Om), FadeIn(oml), run_time=1.2)
            self.play(FadeIn(ax_[0]), run_time=0.8)
            self.play(FadeIn(ax_[1]), FadeIn(A), FadeIn(Al), run_time=1)
            self.play(FadeIn(comp), FadeIn(cl), run_time=1)
            self.play(FadeOut(comp), FadeOut(cl), FadeOut(A), FadeOut(Al), FadeIn(ax_[2]), run_time=1)
            self.play(LaggedStart(*[FadeIn(b) for b in blobs], lag_ratio=0.3), run_time=1.5)
            self.play(Write(borel), FadeIn(borell), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- measure, sigma additivity
        meq = MathTex(r"\mu:\mathcal A\to[0,\infty],\qquad \mu(\emptyset)=0,\qquad"
                      r"\mu\Big(\bigcup_{n}A_n\Big)=\sum_{n}\mu(A_n)", font_size=42).to_edge(UP, buff=0.5)
        mql = Tex(r"for pairwise disjoint $A_n$: $\sigma$-additivity (\emph{Maß})", font_size=32,
                  color=GREY_B).next_to(meq, DOWN, buff=0.25)
        line = NumberLine(x_range=[0, 1, 0.5], length=11, include_numbers=True, font_size=28).shift(UP * 0.2)
        segs = VGroup()
        for n in range(1, 9):
            a, b = 1 - 2.0 ** (-(n - 1)), 1 - 2.0 ** (-n)
            segs.add(Line(line.n2p(a), line.n2p(b), stroke_width=14,
                          color=[FC, LOW, HI, UPC][(n - 1) % 4]))
        ssum = MathTex(r"\lambda\big([0,1)\big)=\tfrac12+\tfrac14+\tfrac18+\dots=1", font_size=40).shift(DOWN * 1.1)
        rules = Tex(r"monotone,\ \ $\sigma$-subadditive,\ \ continuous from below;\\ from above if $\mu(A_1)<\infty$",
                    font_size=30, color=GREY_B).shift(DOWN * 2.6)
        with self.say("A measure, Maß, gives each set in the sigma algebra a size between zero and infinity: "
                      "the empty set gets zero, and for pairwise disjoint sets the measure of the union is the "
                      "sum of the measures. Monotonicity, subadditivity and continuity from below follow; "
                      "continuity from above needs a set of finite measure."):
            self.play(Write(meq), FadeIn(mql), run_time=2)
            self.play(Create(line), run_time=0.8)
            self.play(LaggedStart(*[Create(s) for s in segs], lag_ratio=0.5), run_time=3)
            self.play(Write(ssum), run_time=1.5)
            self.play(FadeIn(rules), run_time=1)
        self.clear_all()

        # ---- Lebesgue measure, null sets
        leb = MathTex(r"\exists!\ \lambda\ \text{on}\ \mathcal B_{\mathbb R}:\ \ \lambda\big((a,b)\big)=b-a,"
                      r"\qquad \lambda(c+\alpha B)=|\alpha|\,\lambda(B)", font_size=40).to_edge(UP, buff=0.4)
        line = NumberLine(x_range=[0, 1, 1], length=11, include_numbers=True, font_size=26).shift(UP * 1.2)
        rats = [0, 1, 1 / 2, 1 / 3, 2 / 3, 1 / 4, 3 / 4, 1 / 5, 2 / 5, 3 / 5, 4 / 5, 1 / 6, 5 / 6, 1 / 7, 2 / 7,
                3 / 7, 4 / 7, 5 / 7, 6 / 7, 1 / 8, 3 / 8, 5 / 8, 7 / 8]
        eps = ValueTracker(0.5)

        def cover():
            g = VGroup()
            for n, q in enumerate(rats, start=1):
                w = eps.get_value() / 2 ** n
                a, b = max(0, q - w / 2), min(1, q + w / 2)
                g.add(Rectangle(width=max(0.02, line.n2p(b)[0] - line.n2p(a)[0]), height=0.36, stroke_width=0,
                                fill_color=HI, fill_opacity=0.35).move_to(line.n2p((a + b) / 2)))
            return g

        cov = always_redraw(cover)
        qd = VGroup(*[Dot(line.n2p(q), radius=0.04, color=WHITE) for q in rats])
        epl = always_redraw(lambda: MathTex(rf"\lambda(\mathbb Q\cap[0,1])\le\varepsilon={eps.get_value():.2f}",
                                            font_size=34, color=HI).next_to(line, UP, buff=0.35))
        cantor = VGroup()
        segs = [(0.0, 1.0)]
        for k in range(6):
            row = VGroup(*[Line([-5.5 + 11 * a, 0, 0], [-5.5 + 11 * b, 0, 0], stroke_width=8, color=FC)
                           for a, b in segs]).shift(DOWN * (0.25 + 0.42 * k))
            cantor.add(row)
            segs = [s for a, b in segs for s in ((a, a + (b - a) / 3), (b - (b - a) / 3, b))]
        cl = MathTex(r"\lambda(C_n)=\big(\tfrac23\big)^n\to0", font_size=36).next_to(cantor, DOWN, buff=0.3)
        with self.say("There is exactly one measure on the Borel sets that gives every interval its length: the "
                      "Lebesgue measure, lambda. Points have measure zero, so every countable set is a null set, "
                      "Nullmenge. For the rationals: cover the n-th rational by an interval of length epsilon "
                      "over two to the n. The total length is at most epsilon, for every epsilon. The Cantor set "
                      "is uncountable and still null: its stages have measure two thirds to the n."):
            self.play(Write(leb), run_time=2)
            self.play(Create(line), FadeIn(qd), run_time=1)
            self.add(cov, epl)
            self.play(eps.animate.set_value(0.04), run_time=self.t_left(0.35))
            self.play(LaggedStart(*[FadeIn(r) for r in cantor], lag_ratio=0.5), run_time=self.t_left(0.6))
            self.play(Write(cl), run_time=1)
        fu = Tex(r"true outside a null set: \emph{almost everywhere}, \emph{fast überall}", font_size=36,
                 color=HI).to_edge(DOWN, buff=0.25)
        with self.say("A statement that holds outside a null set holds almost everywhere, fast überall. "
                      "This phrase will be everywhere from now on."):
            self.play(FadeIn(fu, shift=UP * 0.2), run_time=1.5)
        self.clear_all()

        # ---- probability spaces: binomial to Poisson
        pe = MathTex(r"(\Omega,\mathcal A,P),\ \ P(\Omega)=1", font_size=44).to_corner(UL, buff=0.4)
        pl = MathTex(r"\binom mn p_m^n(1-p_m)^{m-n}\ \xrightarrow{\,m p_m\to\lambda\,}\ e^{-\lambda}\frac{\lambda^n}{n!}",
                     font_size=42).move_to([2.3, 2.3, 0])
        ax = ax_plain([-0.5, 10.5, 1], [0, 0.42, 0.1], 10, 4.4).shift(DOWN * 1.0)
        nums = VGroup(*[MathTex(str(n), font_size=26).next_to(ax.c2p(n, 0), DOWN, buff=0.15) for n in range(11)])
        lam = 3.0
        mT = ValueTracker(6)

        def bars():
            m = int(round(mT.get_value()))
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
        bb = always_redraw(bars)
        ml = always_redraw(lambda: MathTex(rf"\text{{binomial}},\ m={int(round(mT.get_value()))},\ p=3/m",
                                           font_size=34, color=FC).move_to(ax.c2p(7.6, 0.36)))
        pll = MathTex(r"\text{Poisson},\ \lambda=3", font_size=34, color=HI).move_to(ax.c2p(7.6, 0.29))
        with self.say("If the whole space has measure one, it is a probability space, Wahrscheinlichkeitsraum: "
                      "outcomes, events, and the probability P. A discrete distribution is a set of point weights "
                      "adding up to one. The binomial counts successes in m trials. Let m grow with m times p fixed at "
                      "lambda: the binomial weights tend to the Poisson weights, e to the minus lambda, lambda to the "
                      "n, over n factorial. The law of rare events."):
            self.play(Write(pe), Create(ax), FadeIn(nums), run_time=1.5)
            self.add(bb, ml)
            self.play(Write(pl), FadeIn(pois), FadeIn(pll), run_time=2)
            self.play(mT.animate.set_value(80), run_time=self.t_left(0.9), rate_func=rate_functions.ease_in_quad)
        self.clear_all()


# =========================================================================== 3
def fL(x):
    return 1.7 + 1.1 * np.sin(1.1 * x - 0.4) + 0.4 * np.sin(2.7 * x)


class M3C03Lebesgue(Chapter):
    TITLE = "The Lebesgue integral"

    def construct(self):
        self.card(3, "The Lebesgue integral", "Das Lebesgue-Integral")
        ax = ax_plain([0, 6.2, 1], [0, 3.4, 1], 9, 4.2).shift(DOWN * 1.0 + LEFT * 2.0)
        xs = np.linspace(0, 6, 1501)
        vals = fL(xs)
        graph = ax.plot(fL, x_range=[0, 6, 0.01], color=FC, stroke_width=4)
        aT = ValueTracker(2.2)
        hl = always_redraw(lambda: DashedLine(ax.c2p(0, aT.get_value()), ax.c2p(6.2, aT.get_value()), color=GREY_B))
        al = always_redraw(lambda: MathTex("a", font_size=32).next_to(ax.c2p(0, aT.get_value()), LEFT, buff=0.1))
        st = always_redraw(lambda: VGroup(*[Line(ax.c2p(a, 0), ax.c2p(b, 0), color=HI, stroke_width=9)
                                            for a, b in runs(vals > aT.get_value(), xs)]))
        sl = MathTex(r"\{f>a\}", font_size=34, color=HI).next_to(ax.x_axis, DOWN, buff=0.25)
        d1 = MathTex(r"f^{-1}(A')\in\mathcal A\ \ \text{for all } A'\in\mathcal A'", font_size=38)
        d2 = MathTex(r"\iff\ \{f>a\}\in\mathcal A\ \ \text{for all } a\in\mathbb R", font_size=38)
        ok = Tex(r"continuous, monotone, $1_A$,\\ $f+g,\ fg,\ \sup_n f_n,\ \lim_n f_n$", font_size=32, color=GREY_B)
        right = VGroup(d1, d2, ok).arrange(DOWN, aligned_edge=LEFT, buff=0.4).to_corner(UR, buff=0.4)
        mh = Tex(r"measurable (\emph{messbar})", font_size=38, color=HI).to_corner(UL, buff=0.4)
        with self.say("A function is measurable, messbar, if the preimage of every measurable set is measurable. "
                      "For real functions it is enough to check the sets where f is greater than a, for every "
                      "real a. Continuous and monotone functions, indicator functions of measurable sets, sums, "
                      "products, suprema and pointwise limits of measurable functions are all measurable."):
            self.play(FadeIn(mh), Create(ax), Create(graph), Write(d1), run_time=2)
            self.add(hl, al, st)
            self.play(FadeIn(sl), Write(d2), run_time=1.5)
            self.play(aT.animate.set_value(0.9), run_time=self.t_left(0.35))
            self.play(aT.animate.set_value(2.7), FadeIn(ok), run_time=self.t_left(0.8))
        self.clear_all()

        # ---- simple functions increase to f
        ax = ax_plain([0, 6.2, 1], [0, 3.4, 1], 8.4, 4.6).shift(DOWN * 0.9 + LEFT * 2.4)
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
        tl = MathTex(r"t_1", font_size=36, color=LOW).move_to([2.6, -2.9, 0])
        il = MathTex(rf"\int t_1\,\mathrm d\lambda={i1:.3f}", font_size=34, color=LOW).move_to([4.6, -0.9, 0])
        ex = MathTex(rf"\int f\,\mathrm d\lambda={exact:.3f}", font_size=34, color=FC).move_to([4.6, -1.7, 0])
        s1 = MathTex(r"t=\sum_{j=1}^n\alpha_j1_{A_j},\quad \int t\,\mathrm d\mu=\sum_{j=1}^n\alpha_j\,\mu(A_j)",
                     font_size=36).to_corner(UR, buff=0.35)
        s2 = MathTex(r"\int f\,\mathrm d\mu=\sup\Big\{\int t\,\mathrm d\mu\ :\ t\le f\ \text{simple}\Big\}",
                     font_size=36).next_to(s1, DOWN, buff=0.3).align_to(s1, RIGHT)
        s3 = MathTex(r"t_n=\min\Big(n,\ \tfrac{\lfloor 2^n f\rfloor}{2^n}\Big)\nearrow f", font_size=34,
                     color=LOW).next_to(s2, DOWN, buff=0.3).align_to(s1, RIGHT)
        with self.say("Now the integral. A simple function, einfache Funktion, takes finitely many values alpha j "
                      "on measurable sets A j, and its integral is the sum of alpha j times mu of A j. For a "
                      "measurable f that is at least zero, round it down to the grid of step one over two to the "
                      "n, and cap it at n. These staircases increase to f at every point. The integral of f is "
                      "the supremum over all simple functions below f, and it equals the limit of the staircase "
                      "integrals."):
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

        # ---- f = f+ - f-
        ax = ax_plain([0, 6.4, 1], [-1.6, 1.8, 1], 9, 3.6).shift(DOWN * 1.4)
        g = lambda x: 1.3 * np.sin(1.2 * x) + 0.3

        gp = ax.plot(g, x_range=[0, 6.3, 0.01], color=WHITE, stroke_width=3)
        pos = ax.get_area(ax.plot(lambda x: max(g(x), 0), x_range=[0, 6.3, 0.01]), x_range=[0, 6.3], color=GREEN, opacity=0.5)
        neg = ax.get_area(ax.plot(lambda x: min(g(x), 0), x_range=[0, 6.3, 0.01]), x_range=[0, 6.3], color=RED, opacity=0.5)
        e1 = MathTex(r"f=", r"f_+", r"-", r"f_-", r",\qquad",
                     r"\int f\,\mathrm d\mu=\int f_+\,\mathrm d\mu-\int f_-\,\mathrm d\mu",
                     font_size=40).to_edge(UP, buff=0.35)
        e1[1].set_color(GREEN)
        e1[3].set_color(RED)
        e2 = MathTex(r"f\ \text{integrable}\iff\int|f|\,\mathrm d\mu<\infty\iff|f|\le g,\ \ g\ \text{integrable}",
                     font_size=36).next_to(e1, DOWN, buff=0.3)
        e3 = MathTex(r"\Big|\int f\,\mathrm d\mu\Big|\le\int|f|\,\mathrm d\mu", font_size=36).next_to(e2, DOWN, buff=0.3)
        with self.say("A function of either sign is split into its positive part minus its negative part. f is "
                      "integrable if both parts have finite integral; equivalently, if the integral of the "
                      "absolute value is finite; equivalently, if f has an integrable majorant, Majorante. The "
                      "integral is linear and monotone, and its absolute value is at most the integral of the "
                      "absolute value."):
            self.play(Create(ax), Create(gp), run_time=1.2)
            self.play(FadeIn(pos), FadeIn(neg), Write(e1), run_time=2)
            self.play(Write(e2), run_time=2)
            self.play(Write(e3), run_time=1.5)
        self.clear_all()

        # ---- a.e. and the limits of the improper integral
        n1 = MathTex(r"\mu(N)=0\ \Rightarrow\ \int_N f\,\mathrm d\mu=0,\qquad"
                     r"\int|f|\,\mathrm d\mu=0\iff f=0\ \text{a.e.}", font_size=36).to_edge(UP, buff=0.35)
        n2 = MathTex(r"\int 1_{\mathbb Q}\,\mathrm d\lambda=\lambda(\mathbb Q)=0,\qquad"
                     r"\text{Riemann}\Rightarrow\text{Lebesgue, same value}", font_size=36).next_to(n1, DOWN, buff=0.3)
        ax = ax_plain([0, 6.2 * PI, PI], [0, 1.05, 0.5], 12, 2.8).shift(DOWN * 1.6)
        sinc = lambda x: np.abs(np.sinc(x / PI))
        sp = ax.plot(sinc, x_range=[0.001, 6.2 * PI, 0.02], color=FC, stroke_width=3)
        humps = VGroup(*[ax.get_area(sp, x_range=[k * PI, (k + 1) * PI], color=[LOW, UPC][k % 2], opacity=0.45)
                         for k in range(6)])
        sl = MathTex(r"\Big|\frac{\sin x}{x}\Big|", font_size=34, color=FC).move_to(ax.c2p(4.6, 0.75))
        n3 = MathTex(r"\int_{-\infty}^{\infty}\frac{\sin x}{x}\,\mathrm dx=\pi\ \text{(improper)},\qquad"
                     r"\int_{\mathbb R}\Big|\frac{\sin x}{x}\Big|\,\mathrm dx\ \ge\ \sum_{k}\frac{2}{(k+1)\pi}=\infty",
                     font_size=34).next_to(n2, DOWN, buff=0.35)
        with self.say("Null sets are invisible. Change f on a null set, and neither integrability nor the integral "
                      "changes; the integral of the absolute value is zero exactly when f is zero almost everywhere. So "
                      "the Dirichlet function now has integral zero, and every Riemann integrable function on a closed "
                      "interval is Lebesgue integrable, with the same value. One warning: sine x over x has an improper "
                      "Riemann integral, pi, but is not Lebesgue integrable. The humps of its absolute value add up "
                      "like the harmonic series."):
            self.play(Write(n1), run_time=2)
            self.play(Write(n2), run_time=2)
            self.wait(self.t_left(0.25))
            self.play(Create(ax), Create(sp), FadeIn(sl), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(h) for h in humps], lag_ratio=0.3), Write(n3), run_time=self.t_left(0.9))
        self.clear_all()


# =========================================================================== 4
class M3C04Convergence(Chapter):
    TITLE = "Convergence theorems"

    def construct(self):
        self.card(4, "Convergence theorems", "Konvergenzsätze")
        ax = ax_plain([0, 1.05, 0.5], [0, 4.4, 1], 6.0, 4.6).move_to([-3.4, -0.9, 0])
        nT = ValueTracker(1)
        f = lambda x: 1 / np.sqrt(x)
        lim = DashedVMobject(ax.plot(f, x_range=[1 / 4.4 ** 2, 1, 0.002], color=FC), num_dashes=40)
        fl = MathTex(r"f=\tfrac{1}{\sqrt x}", font_size=34, color=FC).move_to(ax.c2p(0.55, 2.6))

        def fn():
            n = nT.get_value()
            gr = ax.plot(lambda x: min(f(x), n), x_range=[0.0005, 1, 0.001], color=LOW, stroke_width=3)
            return VGroup(ax.get_area(gr, x_range=[0.0005, 1], color=LOW, opacity=0.45), gr)

        fa = always_redraw(fn)
        il = always_redraw(lambda: MathTex(rf"\int f_n\,\mathrm d\lambda=2-\tfrac1n={2 - 1 / nT.get_value():.2f}",
                                           font_size=34, color=LOW).move_to([3.4, 1.4, 0]))
        mct = MathTex(r"f_n\ \text{measurable},\ \ 0\le f_1\le f_2\le\dots", r"\ \Rightarrow\ ",
                      r"\lim_{n\to\infty}\int f_n\,\mathrm d\mu=\int\lim_{n\to\infty}f_n\,\mathrm d\mu",
                      font_size=36).to_edge(UP, buff=0.35)
        mh = Tex(r"monotone convergence (\emph{Satz von der monotonen Konvergenz})", font_size=32,
                 color=HI).next_to(mct, DOWN, buff=0.3)
        ser = MathTex(r"\int\sum_{k=1}^\infty g_k\,\mathrm d\mu=\sum_{k=1}^\infty\int g_k\,\mathrm d\mu\quad(g_k\ge0)",
                      font_size=34).move_to([3.4, -0.5, 0])
        with self.say("The payoff of the Lebesgue integral is three convergence theorems. First, monotone convergence, "
                      "by Beppo Levi: if the f n are measurable, non-negative and increasing, then the limit of the "
                      "integrals is the integral of the limit, even when it is infinite. No integrability is needed. So "
                      "a series of non-negative functions may be integrated term by term."):
            self.play(Write(mct), FadeIn(mh), run_time=2.5)
            self.play(Create(ax), Create(lim), FadeIn(fl), run_time=1)
            self.add(fa, il)
            self.play(nT.animate.set_value(4.2), run_time=self.t_left(0.6), rate_func=linear)
            self.play(Write(ser), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- escaping mass: three panels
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
        with self.say("Without hypotheses, mass escapes. The block from n to n plus one runs off to infinity. The spike "
                      "of height n on zero to one over n concentrates at a point. The block of height one over n "
                      "spreads out. Each has integral one, yet tends to zero at every point. Fatou's lemma says this is "
                      "all that can go wrong: for non-negative measurable functions, the integral of the limit inferior "
                      "is at most the limit inferior of the integrals."):
            self.play(Create(axs), FadeIn(ls), FadeIn(ones), run_time=1.2)
            self.add(blocks, nl)
            self.play(nT.animate.set_value(6), run_time=self.t_left(0.55), rate_func=linear)
            self.play(Write(fat), FadeIn(fh), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- dominated convergence
        dct = VGroup(
            Tex(r"dominated convergence (\emph{majorisierte Konvergenz}):", font_size=36, color=HI),
            MathTex(r"f_n\ \text{measurable},\ \ f_n\to f\ \text{a.e.},\ \ |f_n|\le g\ \text{a.e. for all } n,"
                    r"\ \ \int g\,\mathrm d\mu<\infty", font_size=36),
            MathTex(r"\Rightarrow\ f\ \text{integrable},\ \ \lim_{n\to\infty}\int f_n\,\mathrm d\mu=\int f\,\mathrm d\mu",
                    font_size=36),
        ).arrange(DOWN, buff=0.25).to_edge(UP, buff=0.3)
        ax = ax_plain([0, 1.05, 0.5], [0, 8.5, 2], 7, 3.9).move_to([-2.2, -1.75, 0])
        spikes = VGroup(*[box(ax, 0, 1 / n, n, UPC, op=0.12, sw=1.5) for n in range(1, 9)])
        sup = ax.plot(lambda x: np.ceil(1 / x) - 1 if x < 1 else 1, x_range=[1 / 8.3, 1, 0.0005],
                      color=RED, stroke_width=3, use_smoothing=False)
        supa = ax.get_area(sup, x_range=[1 / 8.3, 1], color=RED, opacity=0.3)
        supl = MathTex(r"\sup_n f_n\approx\tfrac1x,\ \ \int=\infty", font_size=34, color=RED).move_to([3.4, -1.2, 0])
        nom = Tex(r"no integrable majorant\\ $\Rightarrow$ theorem does not apply", font_size=32).move_to([3.4, -2.4, 0])
        with self.say("The workhorse is dominated convergence, Satz von der majorisierten Konvergenz. If the f n are "
                      "measurable, converge almost everywhere, and are bounded in absolute value by one integrable "
                      "function g, the same g for all n, then the limit is integrable, and limit and integral "
                      "commute. For the escaping spikes, the smallest candidate, the supremum of the f n, behaves "
                      "like one over x and has infinite integral. No majorant exists, and the theorem is silent."):
            self.play(FadeIn(dct[0]), Write(dct[1]), run_time=2.5)
            self.play(Write(dct[2]), run_time=2)
            self.wait(self.t_left(0.3))
            self.play(Create(ax), LaggedStart(*[FadeIn(s) for s in spikes], lag_ratio=0.2), run_time=2)
            self.play(Create(sup), FadeIn(supa), FadeIn(supl), run_time=1.5)
            self.play(FadeIn(nom), run_time=1)
        self.clear_all()

        # ---- differentiation under the integral sign
        hyp = VGroup(
            Tex(r"Differentiation under the integral (\emph{Differenzieren unter dem Integral})", font_size=34, color=HI),
            MathTex(r"F(t)=\int f(x,t)\,\mu(\mathrm dx),\quad f(\cdot,t_0)\ \text{integrable},\quad"
                    r" t\mapsto f(x,t)\ \text{differentiable}", font_size=34),
            MathTex(r"|\partial_t f(x,t)|\le g(x)\ \ \text{for all } t\in I,\ \ g\ \text{integrable}", font_size=34),
            MathTex(r"\Rightarrow\ F'(t)=\int\partial_t f(x,t)\,\mu(\mathrm dx)", font_size=40),
        ).arrange(DOWN, buff=0.35).shift(UP * 1.0)
        hyp[2].set_color(UPC)
        exm = MathTex(r"\int_0^\infty e^{-tx}\,\mathrm dx=\frac1t:\quad |\partial_t e^{-tx}|=x e^{-tx}\le x e^{-t_0x}"
                      r"\ \ (t\ge t_0>0)\ \Rightarrow\ \int_0^\infty x e^{-tx}\,\mathrm dx=\frac1{t^2}",
                      font_size=32, color=GREY_B).shift(DOWN * 2.3)
        with self.say("The same idea lets you differentiate under the integral sign. If f of x and t is integrable "
                      "for one t, differentiable in t, and its t derivative is bounded by one integrable g for "
                      "all t in the interval, then the derivative of the integral is the integral of the "
                      "derivative. If no majorant works for all t at once, restrict to t at least t zero. "
                      "The exam task is almost always the same: find the majorant."):
            self.play(FadeIn(hyp[0]), Write(hyp[1]), run_time=2.5)
            self.play(Write(hyp[2]), run_time=2)
            self.play(Write(hyp[3]), run_time=1.5)
            self.play(FadeIn(exm), run_time=1.5)
            self.play(Circumscribe(hyp[2], color=UPC), run_time=1.5)
        self.clear_all()


# =========================================================================== 5
class M3C05Fubini(Chapter):
    TITLE = "Fubini and change of variables"

    def construct(self):
        self.card(5, "Fubini and change of variables", "Fubini, Transformationssatz, Dichten")
        ax = ax_plain([0, 1.1, 1], [0, 1.1, 1], 4.4, 4.4).move_to([-4.2, -0.7, 0])
        labs = VGroup(MathTex("x", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1),
                      MathTex("y", font_size=30).next_to(ax.y_axis, UP, buff=0.1),
                      MathTex("1", font_size=26).next_to(ax.c2p(1, 0), DOWN, buff=0.1),
                      MathTex("1", font_size=26).next_to(ax.c2p(0, 1), LEFT, buff=0.1))
        tri = Polygon(ax.c2p(0, 0), ax.c2p(1, 0), ax.c2p(1, 1), stroke_color=FC, fill_color=FC, fill_opacity=0.25)
        xT = ValueTracker(0.05)
        vline = always_redraw(lambda: Line(ax.c2p(xT.get_value(), 0), ax.c2p(xT.get_value(), xT.get_value()),
                                           color=HI, stroke_width=6))
        yT = ValueTracker(0.05)
        hline = always_redraw(lambda: Line(ax.c2p(yT.get_value(), yT.get_value()), ax.c2p(1, yT.get_value()),
                                           color=UPC, stroke_width=6))
        o1 = MathTex(r"\int_0^1\Big(\int_0^x f\,\mathrm dy\Big)\mathrm dx", font_size=36, color=HI)
        o2 = MathTex(r"=\int_0^1\Big(\int_y^1 f\,\mathrm dx\Big)\mathrm dy", font_size=36, color=UPC)
        orders = VGroup(o1, o2).arrange(RIGHT, buff=0.2).move_to([2.4, -2.9, 0])
        ton = VGroup(
            MathTex(r"\lambda^{d}=\lambda^1\otimes\dots\otimes\lambda^1", font_size=36),
            Tex(r"\textbf{Tonelli:} $f\ge0$ measurable: iterated $=$ double, in $[0,\infty]$", font_size=32),
            Tex(r"\textbf{Fubini:} $f$ integrable, i.e.\ $\int\!\big(\int|f|\,\mathrm dy\big)\mathrm dx<\infty$", font_size=32),
            Tex(r"$\Rightarrow$ either order gives $\int f\,\mathrm d(\mu_1\otimes\mu_2)$", font_size=32),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([2.6, 1.3, 0])
        with self.say("In several dimensions, the Lebesgue measure is a product measure, and double integrals become "
                      "iterated integrals. Tonelli: for a non-negative measurable f, both iterated integrals equal the "
                      "double integral, finite or not. No integrability is needed. Fubini: for f of either sign, check "
                      "integrability first, with Tonelli applied to the absolute value. Then either order works, with "
                      "limits that follow the order you choose."):
            self.play(Create(ax), FadeIn(labs), FadeIn(tri), FadeIn(ton[0]), run_time=1.5)
            self.play(FadeIn(ton[1]), run_time=1.2)
            self.play(FadeIn(ton[2]), FadeIn(ton[3]), run_time=1.5)
            self.add(vline)
            self.play(Write(o1), xT.animate.set_value(0.98), run_time=self.t_left(0.45), rate_func=linear)
            self.remove(vline)
            self.add(hline)
            self.play(Write(o2), yT.animate.set_value(0.95), run_time=self.t_left(0.9), rate_func=linear)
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
        fx = MathTex(r"f(x,y)=\frac{x^2-y^2}{(x^2+y^2)^2}\ \ \text{on}\ (0,1)^2", font_size=40).move_to([2.6, 2.4, 0])
        r1 = MathTex(r"\int_0^1\!\!\int_0^1 f\,\mathrm dy\,\mathrm dx=+\frac\pi4", font_size=40, color=RED_C).move_to([2.6, 0.9, 0])
        r2 = MathTex(r"\int_0^1\!\!\int_0^1 f\,\mathrm dx\,\mathrm dy=-\frac\pi4", font_size=40, color=BLUE_C).move_to([2.6, -0.5, 0])
        r3 = MathTex(r"\int\!\!\int|f|=\infty\ \Rightarrow\ \text{no promise}", font_size=38, color=HI).move_to([2.6, -2.0, 0])
        with self.say("Skip that check, and this happens. Take x squared minus y squared, over x squared plus y "
                      "squared, squared, on the unit square. Integrating over y first gives pi over four; "
                      "integrating over x first gives minus pi over four. The function is not integrable near the "
                      "corner, and Fubini makes no promise."):
            self.play(FadeIn(cells, lag_ratio=0.002), Write(fx), run_time=2.5)
            self.play(Write(r1), run_time=1.5)
            self.play(Write(r2), run_time=1.5)
            self.play(FadeIn(r3), run_time=1)
        self.clear_all()

        # ---- change of variables: polar coordinates
        lp = NumberPlane(x_range=[0, 2, 0.5], y_range=[0, 2 * PI, PI / 4], x_length=2.8, y_length=4.4,
                         background_line_style={"stroke_color": FC, "stroke_width": 2, "stroke_opacity": 0.8},
                         axis_config={"stroke_opacity": 0})
        lp.move_to([-5.0, -0.6, 0])
        rl = MathTex("r", font_size=30).next_to(lp, DOWN, buff=0.1)
        tl = MathTex(r"\varphi", font_size=30).next_to(lp, LEFT, buff=0.1)
        grid = VGroup()
        for r in np.linspace(0.25, 2, 8):
            grid.add(ParametricFunction(lambda t, r=r: [r * np.cos(t), r * np.sin(t), 0], t_range=[0, 2 * PI],
                                        color=FC, stroke_width=2))
        for t in np.linspace(0, 2 * PI, 17)[:-1]:
            grid.add(Line([0, 0, 0], [2 * np.cos(t), 2 * np.sin(t), 0], color=FC, stroke_width=2))
        grid.move_to([-0.2, -0.6, 0])
        arr = Arrow([-3.3, -0.6, 0], [-2.4, -0.6, 0], buff=0, color=GREY_B)
        phl = MathTex(r"\phi", font_size=32).next_to(arr, UP, buff=0.1)
        cell = Polygon(*[[-0.2 + r * np.cos(t), -0.6 + r * np.sin(t), 0] for r, t in
                         [(1.25, PI / 8), (1.5, PI / 8), (1.5, PI / 4), (1.25, PI / 4)]],
                       color=HI, fill_opacity=0.6, stroke_width=0)
        cl = MathTex(r"r\,\mathrm dr\,\mathrm d\varphi", font_size=30, color=HI).move_to([1.15, 0.55, 0])
        tf = MathTex(r"\int_V f\,\mathrm d\lambda^d=\int_U f(\phi(y))\,|\det\mathrm d\phi_y|\,\lambda^d(\mathrm dy)",
                     font_size=36).to_edge(UP, buff=0.3)
        tfl = Tex(r"$\phi:U\to V$ a $C^1$-diffeomorphism of open sets (\emph{Transformationssatz})", font_size=30,
                  color=GREY_B).next_to(tf, DOWN, buff=0.2)
        ga = VGroup(MathTex(r"\int_{\mathbb R^2}e^{-x^2-y^2}\,\mathrm d\lambda^2", font_size=34),
                    MathTex(r"=\int_0^{2\pi}\!\!\int_0^\infty e^{-r^2}\,r\,\mathrm dr\,\mathrm d\varphi=\pi", font_size=34)
                    ).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([4.4, -1.4, 0])
        with self.say("The change of variables formula, Transformationssatz. For a C one diffeomorphism phi between "
                      "open sets, the integral of f over the image equals the integral of f of phi, times the "
                      "absolute value of the Jacobian determinant. In polar coordinates the determinant is r, a "
                      "small cell has area r d r d phi, and the Gaussian over the plane gives pi. The ray where "
                      "polar coordinates fail to be a diffeomorphism is a null set, so it does not matter."):
            self.play(Write(tf), FadeIn(tfl), run_time=2)
            self.play(Create(lp), FadeIn(rl), FadeIn(tl), run_time=1)
            self.play(GrowArrow(arr), FadeIn(phl), TransformFromCopy(lp, grid), run_time=2.5)
            self.play(FadeIn(cell), FadeIn(cl), run_time=1)
            self.play(Write(ga), run_time=self.t_left(0.8, 0.8))
        self.clear_all()

        # ---- densities, distribution function, marginals
        axd = ax_plain([-3.5, 3.5, 1], [0, 0.45, 0.1], 7.5, 2.4).move_to([-2.6, 1.3, 0])
        axF = ax_plain([-3.5, 3.5, 1], [0, 1.1, 0.5], 7.5, 2.0).move_to([-2.6, -2.0, 0])
        phi = lambda x: np.exp(-x * x / 2) / np.sqrt(2 * PI)
        from scipy.special import ndtr
        dg = axd.plot(phi, color=FC, stroke_width=3.5)
        Fg = axF.plot(ndtr, color=UPC, stroke_width=3.5)
        xT = ValueTracker(-3.0)
        area = always_redraw(lambda: axd.get_area(dg, x_range=[-3.5, xT.get_value()], color=FC, opacity=0.45))
        Fdot = always_redraw(lambda: Dot(axF.c2p(xT.get_value(), ndtr(xT.get_value())), color=HI))
        Ftr = always_redraw(lambda: axF.plot(ndtr, x_range=[-3.5, xT.get_value()], color=HI, stroke_width=5))
        dl = MathTex(r"f(x)=\frac{e^{-x^2/2}}{\sqrt{2\pi}}", font_size=32, color=FC).next_to(axd, UP, buff=0.05).shift(RIGHT * 2.5)
        Fl = MathTex(r"F(x)=P\big((-\infty,x]\big)", font_size=32, color=UPC).next_to(axF, UP, buff=0.05).shift(RIGHT * 2.2)
        pd = VGroup(
            MathTex(r"f\ge0,\ \int f\,\mathrm d\lambda=1", font_size=34),
            MathTex(r"P(A)=\int_A f\,\mathrm d\lambda", font_size=34),
            Tex(r"normal, exponential,\\ uniform, Cauchy", font_size=30, color=GREY_B),
            MathTex(r"f_1(x)=\int f(x,y)\,\mathrm dy", font_size=34, color=LOW),
            Tex(r"marginal density\\ (\emph{Randdichte}), by Tonelli", font_size=30, color=LOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([4.6, -0.1, 0])
        with self.say("Measures with a density are where probability enters. A measurable f, non-negative with "
                      "integral one, defines a probability measure: P of A is the integral of f over A. That is "
                      "how the normal, exponential, uniform and Cauchy distributions are given. The distribution "
                      "function F of x is the probability of minus infinity to x; it climbs from zero to one. And "
                      "by Tonelli, integrating a joint density over y gives the marginal density of x, the "
                      "Randdichte."):
            self.play(Create(axd), Create(dg), FadeIn(dl), FadeIn(pd[0]), FadeIn(pd[1]), run_time=2)
            self.play(Create(axF), Create(Fg), FadeIn(Fl), FadeIn(pd[2]), run_time=1.5)
            self.add(area, Ftr, Fdot)
            self.play(xT.animate.set_value(3.4), run_time=self.t_left(0.6))
            self.play(FadeIn(pd[3]), FadeIn(pd[4]), run_time=self.t_left(0.8, 0.8))
        self.clear_all()
