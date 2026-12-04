"""E6 Festkoerperphysik, lesson 8c: why band gaps open (nearly free electrons).

Units: k in pi/a, energies in eps = hbar^2 (pi/a)^2 / 2m, so the free energy is E = k^2
and g = 2 pi/a is 2.  Bands are computed exactly for the model potential by diagonalising
the central equation in a plane-wave basis.

Render:  manim -qh e6_band_gaps.py BandGaps
"""
import numpy as np
from manim import *

from voice import VoiceScene

VG, V2G = -0.45, -0.30          # Fourier coefficients of the potential energy (units of eps)
SYM, ANTI = BLUE, ORANGE
M = 6                            # plane waves k + 2m, m = -M..M


def bands(k, lam=1.0, n=4):
    ms = np.arange(-M, M + 1)
    H = np.diag((k + 2.0 * ms) ** 2)
    for i in range(len(ms) - 1):
        H[i, i + 1] = H[i + 1, i] = lam * VG
    for i in range(len(ms) - 2):
        H[i, i + 2] = H[i + 2, i] = lam * V2G
    return np.linalg.eigvalsh(H)[:n]


def k_axis(ax, ks=(-3, -2, -1, 0, 1, 2, 3), y=0):
    labels = {0: "0", 1: r"\tfrac{\pi}{a}", -1: r"-\tfrac{\pi}{a}", 2: r"\tfrac{2\pi}{a}",
              -2: r"-\tfrac{2\pi}{a}", 3: r"\tfrac{3\pi}{a}", -3: r"-\tfrac{3\pi}{a}"}
    g = VGroup()
    for k in ks:
        g.add(MathTex(labels[k], font_size=28).next_to(ax.c2p(k, y), DOWN, buff=0.15))
    return g


class BandGaps(VoiceScene):
    def construct(self):
        self.intro()
        self.bragg()
        self.standing_waves()
        self.two_wave()
        self.full_bands()
        self.summary()

    # ------------------------------------------------------------------ intro
    def intro(self):
        title = Tex(r"Why band gaps open", font_size=64).to_edge(UP, buff=0.5)
        sub = Tex(r"E6 Festk\"orperphysik $\cdot$ nearly free electrons", font_size=34,
                  color=GREY_B).next_to(title, DOWN, buff=0.2)
        ax = Axes(x_range=[-3, 3, 1], y_range=[0, 10, 2], x_length=9, y_length=4.6,
                  axis_config={"include_ticks": False}).shift(DOWN * 1.1)
        kl = k_axis(ax)
        el = MathTex("E", font_size=36).next_to(ax.y_axis.get_end(), LEFT)
        free = ax.plot(lambda k: k ** 2, x_range=[-3.1, 3.1], color=WHITE, stroke_width=4)
        flab = MathTex(r"E=\frac{\hbar^2k^2}{2m}", font_size=38).next_to(ax.c2p(2.2, 5), RIGHT, buff=0.4)
        with self.say("A free electron can have any energy it likes. Its energy grows with the wave number "
                      "as h bar squared k squared over two m: a smooth parabola, with no gaps."):
            self.play(Write(title), FadeIn(sub))
            self.play(Create(ax), FadeIn(kl), FadeIn(el), run_time=1.5)
            self.play(Create(free), Write(flab), run_time=2)

        lam = ValueTracker(0.0)
        curves = always_redraw(lambda: self.extended(ax, lam.get_value()))
        with self.say("Put the same electron in a crystal, and the parabola breaks. Forbidden energy ranges, "
                      "band gaps, open up, and they open exactly at k equals plus or minus pi over a, two pi "
                      "over a, and so on. Why there? And how big are they?"):
            self.add(curves)
            self.play(free.animate.set_stroke(opacity=0.25), lam.animate.set_value(1.0),
                      run_time=self.t_left(0.55))
            marks = VGroup(*[Circle(radius=0.35, color=YELLOW).move_to(ax.c2p(k, k ** 2))
                             for k in (-2, -1, 1, 2)])
            self.play(LaggedStart(*[Create(c) for c in marks], lag_ratio=0.2))
        curves.clear_updaters()
        self.play(FadeOut(VGroup(title, sub, ax, kl, el, free, flab, curves, marks)))

    def extended(self, ax, lam, nmax=3, color=YELLOW):
        g = VGroup()
        for n in range(1, nmax + 1):
            for sgn in (1, -1):
                ks = np.linspace(n - 1, n, 60) * sgn
                if n == 1:
                    ks = np.linspace(0, 1, 60) * sgn
                pts = [ax.c2p(k, bands(k, lam, n)[n - 1]) for k in ks]
                g.add(VMobject(stroke_color=color, stroke_width=4).set_points_smoothly(pts))
        return g

    # ------------------------------------------------------------------ Bragg
    def bragg(self):
        ax = Axes(x_range=[0, 5, 1], y_range=[-1.5, 1.5], x_length=11, y_length=1.6,
                  axis_config={"stroke_opacity": 0}).shift(DOWN * 2.2)
        ions = VGroup(*[Dot(ax.c2p(x, 0), radius=0.13, color=GREY_A) for x in range(6)])
        pot = ax.plot(lambda x: 2 * VG * np.cos(2 * np.pi * x) / 0.9, color=GREEN_C, stroke_width=3)
        plab = MathTex(r"V(x)", color=GREEN_C, font_size=32).next_to(ax, LEFT, buff=0.1)
        a_br = BraceBetweenPoints(ax.c2p(1, -0.9), ax.c2p(2, -0.9), DOWN, color=GREY_B)
        a_lab = MathTex("a", font_size=34).next_to(a_br, DOWN, buff=0.1)
        with self.say("Here is a chain of ions, spaced a apart. Below them is the potential energy an electron "
                      "feels: lowest right at each ion, where the positive charge attracts it."):
            self.play(LaggedStart(*[GrowFromCenter(d) for d in ions], lag_ratio=0.1))
            self.play(Create(pot), FadeIn(plab), GrowFromCenter(a_br), FadeIn(a_lab))

        wax = Axes(x_range=[0, 5, 1], y_range=[-1, 1], x_length=11, y_length=1.2,
                   axis_config={"stroke_opacity": 0}).shift(UP * 0.3)
        t = ValueTracker(0)
        kk = 2 * np.pi / 1.7
        inc = always_redraw(lambda: wax.plot(lambda x: np.cos(kk * x - 2 * t.get_value()), color=BLUE_C,
                                             stroke_width=3))
        arr = Arrow(wax.c2p(0, 1.6), wax.c2p(1.2, 1.6), color=BLUE_C, buff=0)
        ilab = MathTex(r"e^{ikx}", color=BLUE_C, font_size=34).next_to(arr, RIGHT)
        with self.say("An electron wave travels to the right through this chain. Every ion scatters a "
                      "little bit of it back."):
            self.play(Create(inc), GrowArrow(arr), FadeIn(ilab))
            self.play(t.animate.set_value(self.t_left()), rate_func=linear, run_time=self.t_left())
        inc.clear_updaters()

        # two reflected rays
        y_in, y_out = 2.6, 2.0
        p1, p2 = ax.c2p(1, 0), ax.c2p(2, 0)
        r1 = VGroup(Line([p1[0] - 1.6, y_in, 0], [p1[0], y_in, 0]),
                    Line([p1[0], y_in, 0], [p1[0], y_out, 0]),
                    Arrow([p1[0], y_out, 0], [p1[0] - 1.6, y_out, 0], buff=0)).set_color(TEAL_C)
        r2 = VGroup(Line([p1[0] - 1.6, y_in + 0.25, 0], [p2[0], y_in + 0.25, 0]),
                    Line([p2[0], y_in + 0.25, 0], [p2[0], y_out - 0.25, 0]),
                    Arrow([p2[0], y_out - 0.25, 0], [p1[0] - 1.6, y_out - 0.25, 0], buff=0)).set_color(YELLOW)
        guide = VGroup(DashedLine([p1[0], y_out, 0], p1, stroke_opacity=0.4),
                       DashedLine([p2[0], y_out - 0.25, 0], p2, stroke_opacity=0.4))
        extra = Tex(r"extra path: $a$ there $+$ $a$ back $=2a$", font_size=36,
                    color=YELLOW).move_to([3.2, 2.35, 0])
        with self.say("Compare the waves reflected by two neighbouring ions. The one from the second ion "
                      "travels an extra distance a there and a back: two a in total."):
            self.play(FadeOut(VGroup(arr, ilab)), inc.animate.set_stroke(opacity=0.3))
            self.play(Create(r1), Create(guide[0]), run_time=1.3)
            self.play(Create(r2), Create(guide[1]), run_time=1.3)
            self.play(Write(extra))

        cond = MathTex(r"2a=n\lambda", r"\quad\Longleftrightarrow\quad", r"k=\frac{2\pi}{\lambda}=n\,\frac{\pi}{a}",
                       font_size=46).move_to([0, 1.0, 0])
        box = SurroundingRectangle(cond[2], color=YELLOW, buff=0.15)
        note = Tex(r"Bragg reflection $=$ zone boundary", font_size=36, color=YELLOW).next_to(box, DOWN, buff=0.25)
        with self.say("All the reflections add up in phase when two a is a whole number of wavelengths. "
                      "With k equal to two pi over lambda, that happens at k equals n pi over a. "
                      "So the electron is Bragg reflected exactly at the zone boundaries, where the gaps appear."):
            self.play(FadeOut(inc), FadeOut(guide), Write(cond), run_time=2.5)
            self.play(Create(box), FadeIn(note))
        self.play(FadeOut(VGroup(r1, r2, extra, cond, box, note)))
        self.lattice = VGroup(ax, ions, pot, plab, a_br, a_lab)
        self.lat_ax = ax

    # --------------------------------------------------------- standing waves
    def standing_waves(self):
        ax = self.lat_ax
        wax = Axes(x_range=[0, 5, 1], y_range=[-2.2, 2.2], x_length=11, y_length=2.0,
                   axis_config={"stroke_opacity": 0}).shift(UP * 2.3)
        t = ValueTracker(0)
        kk = np.pi        # k = pi/a with a = 1
        right = always_redraw(lambda: wax.plot(lambda x: np.cos(kk * x - 2 * t.get_value()), color=BLUE_C,
                                               stroke_width=2.5, stroke_opacity=0.7))
        left = always_redraw(lambda: wax.plot(lambda x: np.cos(-kk * x - 2 * t.get_value()), color=TEAL_C,
                                              stroke_width=2.5, stroke_opacity=0.7))
        lab = MathTex(r"e^{i\pi x/a}", r"+", r"e^{-i\pi x/a}", font_size=34).next_to(wax, UP, buff=0.05)
        lab[0].set_color(BLUE_C)
        lab[2].set_color(TEAL_C)
        with self.say("At k equals pi over a, the reflected wave is just as strong as the incoming one. "
                      "A wave running right and a wave running left, with equal amplitude."):
            self.play(Create(right), Create(left), FadeIn(lab))
            self.play(t.animate.set_value(self.t_left()), rate_func=linear, run_time=self.t_left())

        total = always_redraw(lambda: wax.plot(lambda x: np.cos(kk * x - 2 * t.get_value())
                                               + np.cos(-kk * x - 2 * t.get_value()), color=WHITE, stroke_width=3.5))
        with self.say("Together they form a standing wave. It no longer travels: its nodes stay put."):
            self.play(Create(total), right.animate.set_stroke(opacity=0.2), left.animate.set_stroke(opacity=0.2))
            self.play(t.animate.set_value(t.get_value() + self.t_left()), rate_func=linear, run_time=self.t_left())
        for m in (right, left, total):
            m.clear_updaters()

        # the two standing waves and their densities
        dax = Axes(x_range=[0, 5, 1], y_range=[0, 1.1], x_length=11, y_length=2.4,
                   axis_config={"stroke_opacity": 0}).shift(DOWN * 0.05)
        psi_s = wax.plot(lambda x: 1.6 * np.cos(np.pi * x), color=SYM, stroke_width=3.5)
        psi_a = wax.plot(lambda x: 1.6 * np.sin(np.pi * x), color=ANTI, stroke_width=3.5)
        lab2 = MathTex(r"\psi_s\propto\cos\frac{\pi x}{a}", r"\qquad", r"\psi_a\propto\sin\frac{\pi x}{a}",
                       font_size=36).next_to(wax, UP, buff=0.05)
        lab2[0].set_color(SYM)
        lab2[2].set_color(ANTI)
        with self.say("And there are two ways to build it. Add the two waves, and you get a cosine. "
                      "Subtract them, and you get a sine. Same k, same kinetic energy, so far."):
            self.play(FadeOut(VGroup(right, left)), ReplacementTransform(total, psi_s),
                      ReplacementTransform(lab, lab2[0]), run_time=1.5)
            self.play(TransformFromCopy(psi_s, psi_a), FadeIn(lab2[1:]), run_time=1.5)

        rho_s = dax.plot(lambda x: np.cos(np.pi * x) ** 2, color=SYM, stroke_width=3.5)
        rho_a = DashedVMobject(dax.plot(lambda x: np.sin(np.pi * x) ** 2, color=ANTI, stroke_width=3.5),
                               num_dashes=70)
        rho_t = DashedVMobject(dax.plot(lambda x: 0.5, color=GREY_B, stroke_width=2), num_dashes=40,
                               dashed_ratio=0.25)
        fill_s = dax.get_area(dax.plot(lambda x: np.cos(np.pi * x) ** 2), x_range=[0, 5], color=SYM, opacity=0.25)
        fill_a = dax.get_area(dax.plot(lambda x: np.sin(np.pi * x) ** 2), x_range=[0, 5], color=ANTI, opacity=0.2)
        rl = MathTex(r"|\psi|^2", font_size=34).next_to(dax.c2p(0, 0.95), LEFT, buff=0.15)
        tl = Tex(r"travelling\\wave", font_size=26, color=GREY_B).next_to(dax.c2p(0, 0.4), LEFT, buff=0.15)
        with self.say("But look at where each one puts the electron. The cosine squared piles the charge right "
                      "on top of the ions, where the potential energy is lowest. The sine squared puts it in "
                      "between, where the potential energy is highest. A travelling wave, for comparison, "
                      "spreads the charge out evenly."):
            self.play(TransformFromCopy(psi_s, rho_s), FadeIn(fill_s), FadeIn(rl), run_time=1.5)
            self.play(Indicate(self.lattice[1], color=SYM), run_time=1.2)
            self.wait(self.t_left(0.4))
            self.play(TransformFromCopy(psi_a, rho_a), FadeIn(fill_a), run_time=1.5)
            self.play(Create(rho_t), FadeIn(tl))

        # energy level splitting
        self.play(FadeOut(VGroup(psi_s, psi_a, lab2, rho_s, rho_a, rho_t, fill_s, fill_a, rl, tl)),
                  VGroup(*self.lattice[1:]).animate.shift(DOWN * 0.2).fade(0.6))
        exp = MathTex(r"\tilde V(x)=2\tilde V_g\cos\frac{2\pi x}{a}", r",\quad \tilde V_g<0", font_size=40)
        ev = MathTex(r"\langle\tilde V\rangle_s=+\tilde V_g", r"\qquad", r"\langle\tilde V\rangle_a=-\tilde V_g",
                     font_size=40)
        ev[0].set_color(SYM)
        ev[2].set_color(ANTI)
        VGroup(exp, ev).arrange(DOWN, buff=0.45).to_edge(UP, buff=0.5).shift(LEFT * 2.5)
        lev_x = 3.0
        e0 = DashedLine([lev_x - 1, 0.9, 0], [lev_x + 1, 0.9, 0], color=GREY_B)
        e0l = MathTex(r"E^0", font_size=34, color=GREY_B).next_to(e0, LEFT)
        lo = Line([lev_x - 1, -0.2, 0], [lev_x + 1, -0.2, 0], color=SYM, stroke_width=5)
        hi = Line([lev_x - 1, 2.0, 0], [lev_x + 1, 2.0, 0], color=ANTI, stroke_width=5)
        lol = MathTex(r"\psi_s:\ E^0-|\tilde V_g|", font_size=32, color=SYM).next_to(lo, DOWN, buff=0.15)
        hil = MathTex(r"\psi_a:\ E^0+|\tilde V_g|", font_size=32, color=ANTI).next_to(hi, UP, buff=0.15)
        gap = DoubleArrow([lev_x + 1.3, -0.2, 0], [lev_x + 1.3, 2.0, 0], buff=0, color=YELLOW)
        gl = MathTex(r"E_g=2|\tilde V_g|", font_size=38, color=YELLOW).next_to(gap, RIGHT, buff=0.1)
        with self.say("So the two states with the same k now have different energies. Keep only the lowest "
                      "Fourier component of the potential, two V g cosine of two pi x over a. Averaging it over "
                      "the two standing waves gives plus V g for the cosine and minus V g for the sine. "
                      "With attractive ions, V g is negative, so the cosine state is pushed down and the sine "
                      "state up. Between them lies the gap: two times the magnitude of V g."):
            self.play(Write(exp), run_time=2)
            self.play(Create(e0), FadeIn(e0l))
            self.wait(self.t_left(0.55))
            self.play(Write(ev), run_time=2)
            self.play(TransformFromCopy(e0, lo), TransformFromCopy(e0, hi), FadeIn(lol), FadeIn(hil), run_time=1.5)
            self.play(GrowFromCenter(gap), Write(gl))
        self.play(FadeOut(VGroup(exp, ev, e0, e0l, lo, hi, lol, hil, gap, gl, self.lattice)))

    # ------------------------------------------------------- two-wave picture
    def two_wave(self):
        mat = MathTex(r"\begin{pmatrix} E^0_k-E & \tilde V_g\\ \tilde V_g & E^0_{k-g}-E\end{pmatrix}"
                      r"\begin{pmatrix} c_k\\ c_{k-g}\end{pmatrix}=0", font_size=40)
        sol = MathTex(r"E_\pm=\tfrac12\big(E^0_k+E^0_{k-g}\big)\pm\sqrt{\tfrac14\big(E^0_k-E^0_{k-g}\big)^2"
                      r"+\tilde V_g^2}", font_size=38)
        VGroup(mat, sol).arrange(DOWN, buff=0.4).to_edge(UP, buff=0.35)
        ax = Axes(x_range=[0, 2, 1], y_range=[0, 2.4, 1], x_length=7.5, y_length=3.8,
                  axis_config={"include_ticks": False}).to_edge(DOWN, buff=0.6).shift(LEFT * 1.5)
        kl = k_axis(ax, ks=(0, 1, 2))
        el = MathTex("E", font_size=34).next_to(ax.y_axis.get_end(), LEFT)
        p1 = ax.plot(lambda k: k ** 2, x_range=[0, 1.55], color=BLUE_C, stroke_width=3)
        p2 = ax.plot(lambda k: (k - 2) ** 2, x_range=[0.45, 2], color=TEAL_C, stroke_width=3)
        l1 = MathTex(r"E^0_k", color=BLUE_C, font_size=32).next_to(p1.get_end(), UP, buff=0.1)
        l2 = MathTex(r"E^0_{k-g}", color=TEAL_C, font_size=32).next_to(p2.get_start(), UP, buff=0.1)
        zb = DashedLine(ax.c2p(1, 0), ax.c2p(1, 2.4), stroke_opacity=0.5)
        with self.say("Now the same thing as an equation. Near the zone boundary, only two plane waves matter: "
                      "k, and k minus g, with g equal to two pi over a. On their own, their energies are two "
                      "parabolas, and those cross exactly at the zone boundary."):
            self.play(Create(ax), FadeIn(kl), FadeIn(el), Create(zb))
            self.play(Create(p1), FadeIn(l1), Create(p2), FadeIn(l2), run_time=2)

        lam = ValueTracker(0.0)

        def two_band(sign):
            def f(k):
                a, b = k ** 2, (k - 2) ** 2
                return (a + b) / 2 + sign * np.sqrt((a - b) ** 2 / 4 + (lam.get_value() * VG) ** 2)
            return ax.plot(f, x_range=[0.45, 1.55], color=YELLOW, stroke_width=4.5)

        lower = always_redraw(lambda: two_band(-1))
        upper = always_redraw(lambda: two_band(+1))
        with self.say("The potential couples them, with strength V g. Setting the determinant of this two by "
                      "two system to zero gives two energies, E plus and E minus. Watch what happens as we "
                      "turn the coupling on."):
            self.play(Write(mat), run_time=2.5)
            self.play(Write(sol), run_time=2.5)
            self.add(lower, upper)
            self.play(p1.animate.set_stroke(opacity=0.3), p2.animate.set_stroke(opacity=0.3),
                      lam.animate.set_value(1.0), run_time=self.t_left(0.9))
        lower.clear_updaters()
        upper.clear_updaters()
        gap = DoubleArrow(ax.c2p(1.12, 1 + VG), ax.c2p(1.12, 1 - VG), buff=0, color=WHITE, stroke_width=3,
                          max_tip_length_to_length_ratio=0.2)
        gl = MathTex(r"2|\tilde V_g|", font_size=34).next_to(gap, RIGHT, buff=0.1)
        flat = VGroup(*[Line(ax.c2p(0.85, 1 + s * VG), ax.c2p(1.15, 1 + s * VG), color=RED_C, stroke_width=3)
                        for s in (1, -1)])
        side = VGroup(
            Tex(r"crossing $\to$ avoided crossing", font_size=32),
            Tex(r"gap $E_g=2|\tilde V_g|$ at $k=\pi/a$", font_size=32),
            Tex(r"bands meet the boundary\\ horizontally: $v_g=0$", font_size=32, color=RED_C),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35).next_to(ax, RIGHT, buff=0.6).shift(UP * 0.3)
        with self.say("The crossing becomes an avoided crossing. At the boundary the two energies are E zero "
                      "plus and minus V g: a gap of two V g, the same answer as before. And both bands arrive "
                      "at the boundary horizontally. That makes sense: standing waves have zero group velocity."):
            self.play(GrowFromCenter(gap), FadeIn(gl), FadeIn(side[0]), FadeIn(side[1]), run_time=1.5)
            self.wait(self.t_left(0.35))
            self.play(Create(flat), FadeIn(side[2]))
        self.play(FadeOut(VGroup(mat, sol, ax, kl, el, p1, p2, l1, l2, zb, lower, upper, gap, gl, flat, side)))

    # -------------------------------------------------------- whole structure
    def full_bands(self):
        ax = Axes(x_range=[-3, 3, 1], y_range=[0, 10, 2], x_length=10, y_length=5.6,
                  axis_config={"include_ticks": False}).shift(DOWN * 0.5)
        kl = k_axis(ax)
        el = MathTex("E", font_size=36).next_to(ax.y_axis.get_end(), LEFT)
        free = DashedVMobject(ax.plot(lambda k: k ** 2, x_range=[-3.15, 3.15], color=GREY_B), num_dashes=80)
        head = Tex("extended zone scheme", font_size=40).to_edge(UP, buff=0.4)
        zones = VGroup(*[DashedLine(ax.c2p(k, 0), ax.c2p(k, 10), stroke_opacity=0.35) for k in (-3, -2, -1, 1, 2, 3)])
        lam = ValueTracker(0.0)
        cols = [BLUE, GREEN, ORANGE]

        def ext():
            g = VGroup()
            for n in (1, 2, 3):
                for sgn in (1, -1):
                    ks = (np.linspace(0, 1, 60) if n == 1 else np.linspace(n - 1, n, 60)) * sgn
                    pts = [ax.c2p(k, bands(k, lam.get_value(), n)[n - 1]) for k in ks]
                    g.add(VMobject(stroke_color=cols[n - 1], stroke_width=4.5).set_points_smoothly(pts))
            return g

        curves = always_redraw(ext)
        with self.say("Repeat this at every zone boundary. At plus and minus pi over a, the gap is set by V g. "
                      "At two pi over a, by the next Fourier coefficient, V two g, and so on. "
                      "The parabola breaks into bands."):
            self.play(Create(ax), FadeIn(kl), FadeIn(el), FadeIn(head), Create(free), Create(zones))
            self.add(curves)
            self.play(lam.animate.set_value(1.0), run_time=self.t_left(0.9))
        curves.clear_updaters()

        # fold into the first zone: piece (n, sign) shifts by a multiple of g = 2
        shifts = {(1, 1): 0, (1, -1): 0, (2, 1): -2, (2, -1): 2, (3, 1): -2, (3, -1): 2}
        order = [(n, s) for n in (1, 2, 3) for s in (1, -1)]
        unit = ax.c2p(1, 0) - ax.c2p(0, 0)
        head2 = Tex("reduced zone scheme", font_size=40).to_edge(UP, buff=0.4)
        anims = [curves[i].animate.shift(shifts[key] * unit) for i, key in enumerate(order) if shifts[key]]
        with self.say("Every piece can be shifted by a multiple of g, two pi over a, without changing anything "
                      "physical. Fold them all back into the first Brillouin zone, and you get the reduced zone "
                      "scheme: the band structure you will draw in the exam."):
            self.play(FadeOut(free), FadeOut(zones[0]), FadeOut(zones[1]), FadeOut(zones[4]), FadeOut(zones[5]),
                      ReplacementTransform(head, head2))
            self.play(*anims, run_time=3)

        # shade the gaps
        ks = np.linspace(-1, 1, 201)
        E = np.array([bands(k) for k in ks])
        gaps = []
        for n in range(2):
            lo, hi = E[:, n].max(), E[:, n + 1].min()
            gaps.append((lo, hi))
        shades = VGroup(*[Rectangle(width=(ax.c2p(1, 0) - ax.c2p(-1, 0))[0], height=(ax.c2p(0, hi) - ax.c2p(0, lo))[1],
                                    stroke_width=0, fill_color=RED_E, fill_opacity=0.45)
                          .move_to(ax.c2p(0, (lo + hi) / 2)) for lo, hi in gaps])
        g1 = MathTex(r"2|\tilde V_g|", font_size=32).next_to(ax.c2p(1, sum(gaps[0]) / 2), RIGHT, buff=0.2)
        g2 = MathTex(r"\approx2|\tilde V_{2g}|", font_size=32).next_to(ax.c2p(1, sum(gaps[1]) / 2), RIGHT, buff=0.2)
        with self.say("The forbidden ranges are the band gaps: two V g between the first and second band, at "
                      "the zone boundary, and about two V two g between the second and third, at the zone "
                      "centre. Every band meets the zone boundary and the zone centre horizontally."):
            self.play(FadeIn(shades), Write(g1), Write(g2), run_time=2)
        self.play(FadeOut(VGroup(ax, kl, el, head2, zones[2], zones[3], curves, shades, g1, g2)))

    # ---------------------------------------------------------------- summary
    def summary(self):
        head = Tex("Summary", font_size=56).to_edge(UP, buff=0.6)
        rows = VGroup(
            Tex(r"Bragg reflection at $k=n\pi/a$ $\Rightarrow$ two standing waves", font_size=42),
            Tex(r"$\cos^2$: charge on the ions (low),\quad $\sin^2$: between them (high)", font_size=38),
            MathTex(r"E_g=2|\tilde V_{G}|,\qquad \tilde V_{G}=\frac1a\int_0^a\tilde V(x)\,e^{-iGx}\,\mathrm dx",
                    font_size=42, color=YELLOW),
            Tex(r"Trap: $2V_1\cos gx$ has $\tilde V_g=V_1$, not $2V_1$", font_size=38, color=RED_C),
        ).arrange(DOWN, buff=0.8).next_to(head, DOWN, buff=0.9)
        with self.say("To sum up. At k equals n pi over a, the electron is Bragg reflected and the stationary "
                      "states are two standing waves. One puts its charge on the ions and is lowered, the other "
                      "puts it between them and is raised. The gap is twice the Fourier coefficient of the "
                      "potential for that zone boundary. And one exam trap: two V one cosine g x has a Fourier "
                      "coefficient V one, not two V one."):
            self.play(Write(head))
            for r in rows:
                self.play(FadeIn(r, shift=UP * 0.2), run_time=1.2)
                self.wait(self.t_left(0.2, minimum=0.3))
        self.wait(1)
        self.play(FadeOut(VGroup(head, rows)))
