"""T4 Statistische Physik, lesson 9a: the Legendre transformation.

Model function f(x) = (x - a)^2 / 2 + c, so xi = f'(x) = x - a, x = xi + a and
  Legendre transform   g(xi) = x xi - f(x) = xi^2/2 + a xi - c   (depends on the shift a)
  plain substitution   g~(xi) = f(x(xi)) = xi^2/2 + c            (does not)

Render:  manim -qh t4_legendre.py Legendre
"""
import numpy as np
from manim import *

from voice import VoiceScene

C0 = 1.0
FCOL, GCOL, TCOL, SCOL = BLUE, YELLOW, GREEN_C, RED_C


def f(x, a):
    return 0.5 * (x - a) ** 2 + C0


def g(xi, a):
    return 0.5 * xi ** 2 + a * xi - C0


def g_sub(xi):
    return 0.5 * xi ** 2 + C0


def frange(a, ytop=5.0):
    """x range on which f stays inside the plot."""
    w = np.sqrt(2 * (ytop - C0))
    return [max(-2, a - w), min(5, a + w)]


def clipped_tangent(ax, x0, y0, s, xa, xb, **kw):
    """Line through (x0, y0) with slope s for x in [xa, xb], cut to the axes' y range."""
    ylo, yhi = ax.y_range[0], ax.y_range[1]
    if abs(s) > 1e-9:
        xs = sorted([x0 + (ylo - y0) / s, x0 + (yhi - y0) / s])
        xa, xb = max(xa, xs[0]), min(xb, xs[1])
    return Line(ax.c2p(xa, y0 + s * (xa - x0)), ax.c2p(xb, y0 + s * (xb - x0)), **kw)


class Legendre(VoiceScene):
    def construct(self):
        self.intro()
        self.make_axes()
        self.substitution_fails()
        self.tangents()
        self.shift_test()
        self.properties()
        self.thermo()
        self.recipe()

    # ------------------------------------------------------------------ intro
    def intro(self):
        title = Tex("The Legendre transformation", font_size=64).to_edge(UP, buff=0.7)
        sub = Tex(r"T4 Statistische Physik $\cdot$ Chapter 9", font_size=34, color=GREY_B).next_to(title, DOWN)
        e = MathTex(r"E(S,V,N)", font_size=60)
        tq = MathTex(r"T=\frac{\partial E}{\partial S}", font_size=44, color=TCOL)
        q = MathTex(r"?\,(T,V,N)", font_size=60)
        row = VGroup(e, Arrow(LEFT, RIGHT), q).arrange(RIGHT, buff=0.6).shift(DOWN * 0.4)
        tq.next_to(row[1], UP, buff=0.3)
        with self.say("The energy as a function of entropy, volume and particle number contains everything "
                      "there is to know about a system in equilibrium. But entropy is hard to control in the "
                      "lab. Its conjugate, the temperature, is easy. So we want a function of T instead of S, "
                      "without losing any information. That's what the Legendre transformation does."):
            self.play(Write(title), FadeIn(sub))
            self.play(Write(e))
            self.wait(self.t_left(0.35))
            self.play(GrowArrow(row[1]), Write(tq))
            self.play(Write(q))
        self.play(FadeOut(VGroup(title, sub, row, tq)))

    def make_axes(self):
        self.fax = Axes(x_range=[-2, 5, 1], y_range=[-6, 5, 1], x_length=6, y_length=6.4,
                        axis_config={"include_ticks": False}).to_edge(LEFT, buff=0.5).shift(DOWN * 0.3)
        self.gax = Axes(x_range=[-2.5, 2.5, 1], y_range=[-6, 5, 1], x_length=5, y_length=6.4,
                        axis_config={"include_ticks": False}).to_edge(RIGHT, buff=0.7).shift(DOWN * 0.3)
        self.flabs = VGroup(MathTex("x", font_size=34).next_to(self.fax.x_axis.get_end(), DOWN, buff=0.15),
                            MathTex("f", font_size=34).next_to(self.fax.y_axis.get_end(), LEFT, buff=0.15))
        self.glabs = VGroup(MathTex(r"\xi", font_size=34).next_to(self.gax.x_axis.get_end(), DOWN, buff=0.15))
        self.a = ValueTracker(1.0)

    # ---------------------------------------------------- naive substitution
    def substitution_fails(self):
        fax, gax, a = self.fax, self.gax, self.a
        fc = always_redraw(lambda: fax.plot(lambda x: f(x, a.get_value()), x_range=frange(a.get_value()),
                                            color=FCOL, stroke_width=4).set_z_index(2))
        flab = MathTex(r"f(x)", color=FCOL, font_size=36).next_to(fax.c2p(3.83, 5), RIGHT, buff=0.1)
        xi = 1.4

        def slope_marker():
            x0 = xi + a.get_value()
            p = fax.c2p(x0, f(x0, a.get_value()))
            d = Dot(p, color=WHITE).set_z_index(3)
            seg = Line(fax.c2p(x0 - 0.8, f(x0, a.get_value()) - 0.8 * xi),
                       fax.c2p(x0 + 0.8, f(x0, a.get_value()) + 0.8 * xi), color=TCOL, stroke_width=3)
            h = DashedLine(p, fax.c2p(-2, f(x0, a.get_value())), color=GREY_B, stroke_width=2)
            return VGroup(seg, h, d)

        mk = always_redraw(slope_marker)
        slab = MathTex(r"\xi=f'(x)", color=TCOL, font_size=36).move_to(fax.c2p(3.0, -2.5))
        with self.say("Take a convex function f of x, a stand-in for the energy as a function of entropy. "
                      "Its slope, xi, equals f prime of x, and plays the role of the temperature."):
            self.play(Create(fax), FadeIn(self.flabs), Create(fc), FadeIn(flab), run_time=2)
            self.play(FadeIn(mk), Write(slab))

        sub_f = MathTex(r"\tilde g(\xi)=f\big(x(\xi)\big)", font_size=36, color=SCOL).next_to(gax, UP, buff=0.1)
        gsub = gax.plot(g_sub, x_range=[-2.5, 2.5], color=SCOL, stroke_width=4)
        gdot = always_redraw(lambda: Dot(gax.c2p(xi, f(xi + a.get_value(), a.get_value())), color=WHITE))
        with self.say("The naive idea: describe the curve by its slope. For each slope xi, find the point on "
                      "the curve with that slope, and record its height. Call that g tilde of xi."):
            self.play(Create(gax), FadeIn(self.glabs), Write(sub_f))
            self.play(FadeIn(gdot), Create(gsub), run_time=2)

        ghosts = VGroup(*[fax.plot(lambda x, s=s: f(x, s), x_range=frange(s), color=FCOL, stroke_width=2,
                                   stroke_opacity=0.25) for s in (-0.5, 2.5)])
        with self.say("Now slide the curve sideways. The point with any given slope slides along with it, but "
                      "its height does not change. Every shifted copy gives exactly the same g tilde."):
            self.play(a.animate.set_value(2.5), run_time=2.5)
            self.play(a.animate.set_value(-0.5), run_time=3)
            self.play(a.animate.set_value(1.0), run_time=1.5)
            self.add(ghosts)
        forgot = Tex(r"a derivative forgets constants:\\ $\tilde g$ cannot tell the copies apart",
                     font_size=34, color=SCOL).move_to(gax.c2p(0, -4.6))
        with self.say("So g tilde cannot tell them apart. Taking a derivative forgot where the curve sits, and "
                      "that information is gone. For the energy, this means you could no longer get the "
                      "entropy, the pressure, or the chemical potential back."):
            self.play(Write(forgot), run_time=2)
        self.play(FadeOut(VGroup(ghosts, sub_f, gsub, gdot, forgot, mk, slab)))
        self.fc, self.flab = fc, flab

    # --------------------------------------------------------------- tangents
    def tangents(self):
        fax, gax, a = self.fax, self.gax, self.a
        xi = ValueTracker(1.4)

        def tangent():
            s, av = xi.get_value(), a.get_value()
            x0 = s + av
            y0 = f(x0, av)
            return clipped_tangent(fax, x0, y0, s, -2, min(5, x0 + 2.2), color=TCOL, stroke_width=3)

        tan = always_redraw(tangent)
        touch = always_redraw(lambda: Dot(fax.c2p(xi.get_value() + a.get_value(),
                                                  f(xi.get_value() + a.get_value(), a.get_value())), color=WHITE))
        icpt = always_redraw(lambda: Dot(fax.c2p(0, -g(xi.get_value(), a.get_value())), color=GCOL,
                                         radius=0.1).set_z_index(4))
        ilab = always_redraw(lambda: MathTex(r"-g(\xi)", color=GCOL, font_size=32)
                             .next_to(fax.c2p(0, -g(xi.get_value(), a.get_value())), LEFT, buff=0.15))
        with self.say("Here is the fix. A straight line is fixed by two numbers: its slope and where it crosses "
                      "the vertical axis. A convex curve has exactly one tangent for every slope. So for each "
                      "slope xi, take the tangent, and record its intercept. By convention, call the intercept "
                      "minus g of xi."):
            self.play(Create(tan), FadeIn(touch))
            self.wait(self.t_left(0.45))
            self.play(FadeIn(icpt, scale=2), FadeIn(ilab))

        gdot = always_redraw(lambda: Dot(gax.c2p(xi.get_value(), g(xi.get_value(), a.get_value())), color=GCOL))
        trace = TracedPath(gdot.get_center, stroke_color=GCOL, stroke_width=4)
        glab = MathTex(r"g(\xi)", color=GCOL, font_size=36).move_to(gax.c2p(1.6, 4.4))
        with self.say("Now sweep the slope, and plot g against xi on the right."):
            self.add(trace, gdot)
            self.play(xi.animate.set_value(-2.2), run_time=self.t_left(0.6))
            self.play(xi.animate.set_value(2.0), run_time=self.t_left())
        gcurve = gax.plot(lambda s: g(s, 1.0), x_range=[-2.2, 2.0], color=GCOL, stroke_width=4)
        self.add(gcurve)
        self.remove(trace, gdot)
        self.play(FadeIn(glab))

        self.fc.clear_updaters()
        many_c = VGroup(*[clipped_tangent(fax, s + 1, f(s + 1, 1), s, -2, 5, color=TCOL, stroke_width=1.5,
                                          stroke_opacity=0.6) for s in np.linspace(-2.2, 2.0, 22)])
        with self.say("Draw all of these tangents at once, and hide the original curve. It comes right back, as "
                      "the envelope of its tangents. So g of xi contains everything that f of x did."):
            self.play(FadeOut(tan), FadeOut(touch), FadeOut(icpt), FadeOut(ilab), self.fc.animate.set_stroke(opacity=0),
                      FadeOut(self.flab))
            self.play(LaggedStart(*[Create(l) for l in many_c], lag_ratio=0.08), run_time=3)
            self.wait(self.t_left(0.5))
            self.play(self.fc.animate.set_stroke(opacity=1), FadeIn(self.flab))
        self.play(FadeOut(many_c))

        form = MathTex(r"-g(\xi)=f(x)-\xi x", r"\;\Rightarrow\;", r"g(\xi)=x\,\xi-f(x),", r"\quad\xi=f'(x)",
                       font_size=40).to_edge(UP, buff=0.25)
        form[2].set_color(GCOL)
        form[3].set_color(TCOL)
        with self.say("The tangent at x has slope xi and passes through the point x, f of x. So its intercept is "
                      "f of x minus xi times x. That gives the Legendre transform: g of xi equals x times xi minus "
                      "f of x, where x has to be expressed through xi by inverting xi equals f prime of x."):
            self.play(Write(form[0]), run_time=2)
            self.wait(self.t_left(0.4))
            self.play(Write(form[1:]), run_time=2.5)
        self.gcurve, self.glab, self.form = gcurve, glab, form
        self.xi = xi

    # ------------------------------------------------------------- shift test
    def shift_test(self):
        fax, gax, a = self.fax, self.gax, self.a
        self.remove(self.gcurve, self.fc)
        self.fc = always_redraw(lambda: fax.plot(lambda x: f(x, a.get_value()), x_range=frange(a.get_value()),
                                                 color=FCOL, stroke_width=4))
        self.add(self.fc)
        gc = always_redraw(lambda: gax.plot(lambda s: g(s, a.get_value()), x_range=[-2.2, 2.0],
                                            color=GCOL, stroke_width=4))
        gs = DashedVMobject(gax.plot(g_sub, x_range=[-2.5, 2.5], color=SCOL, stroke_width=3), num_dashes=40)
        gsl = MathTex(r"\tilde g", color=SCOL, font_size=34).next_to(gax.c2p(-2.5, g_sub(-2.5)), UP, buff=0.1)
        self.add(gc)
        with self.say("Now repeat the test that killed the naive version. Slide the curve sideways. "
                      "The tangent with a given slope now crosses the axis somewhere else, so g changes with "
                      "the shift, while g tilde, dashed, stays put. The Legendre transform remembers where the "
                      "curve is."):
            self.play(Create(gs), FadeIn(gsl))
            self.play(a.animate.set_value(2.0), run_time=self.t_left(0.35))
            self.play(a.animate.set_value(0.0), run_time=self.t_left(0.5))
            self.play(a.animate.set_value(1.0), run_time=self.t_left())
        gc.clear_updaters()
        ex = MathTex(r"f=\tfrac12(x-a)^2+c", r"\;\Rightarrow\;", r"g=\tfrac12\xi^2+a\,\xi-c,", r"\quad",
                     r"\tilde g=\tfrac12\xi^2+c", font_size=36).to_edge(DOWN, buff=0.15)
        ex.add_background_rectangle(opacity=1, buff=0.12)
        ex[2].set_color(GCOL)
        ex[4].set_color(SCOL)
        with self.say("For this example, the parabola one half x minus a squared plus c, the transform is one "
                      "half xi squared plus a xi minus c. The shift a is there. In g tilde it is not."):
            self.play(FadeIn(ex, shift=UP * 0.2), run_time=1.5)
        self.fc.clear_updaters()
        self.play(FadeOut(VGroup(fax, gax, self.flabs, self.glabs, self.fc, self.flab, gc, gs, gsl,
                                 self.glab, self.form, ex)))

    # ------------------------------------------------------------- properties
    def properties(self):
        rows = VGroup(
            MathTex(r"g'(\xi)=x", r"\qquad\xi=f'(x)", font_size=46),
            MathTex(r"f''(x)\;g''(\xi)=1", font_size=46),
            MathTex(r"f(x)+g(\xi)=x\,\xi", font_size=50, color=GCOL),
        ).arrange(DOWN, buff=0.6).shift(UP * 0.6)
        notes = VGroup(
            Tex("symmetric", font_size=32, color=GREY_B),
            Tex(r"$g$ is convex too", font_size=32, color=GREY_B),
            Tex("transform twice: back to $f$", font_size=32, color=GREY_B),
        )
        for n, r in zip(notes, rows):
            n.next_to(r, RIGHT, buff=0.7)
        mech = MathTex(r"L(q,\dot q)+H(q,p)=\dot q\,p,\qquad p=\frac{\partial L}{\partial\dot q},\quad"
                       r"\dot q=\frac{\partial H}{\partial p}", font_size=40).next_to(rows, DOWN, buff=0.9)
        mlab = Tex("you already know one pair:", font_size=32, color=GREY_B).next_to(mech, UP, buff=0.2)
        with self.say("Differentiate g, and the terms with d x by d xi cancel: g prime of xi is just x. "
                      "The relation is perfectly symmetric. Differentiating once more, the curvatures multiply "
                      "to one, so g is convex too. And transforming g gives back f. In symmetric form: f plus g "
                      "equals x times xi."):
            for r, n in zip(rows, notes):
                self.play(Write(r), FadeIn(n), run_time=1.6)
                self.wait(self.t_left(0.15, minimum=0.3))
        with self.say("You have met this before. The Lagrangian and the Hamiltonian are Legendre transforms of "
                      "each other, in the velocity and the momentum. That's why both formalisms carry the same "
                      "information."):
            self.play(FadeIn(mlab), Write(mech), run_time=2.5)
        self.play(FadeOut(VGroup(rows, notes, mech, mlab)))

    # ----------------------------------------------------------------- thermo
    def thermo(self):
        conv = MathTex(r"g(\xi)=f(x)-x\,\xi,", r"\quad\xi=f'(x),", r"\quad x=-g'(\xi)", font_size=44)
        head = Tex("Thermodynamic convention: opposite sign", font_size=40).to_edge(UP, buff=0.7)
        conv.next_to(head, DOWN, buff=0.5)
        F = MathTex(r"F(T,V,N)", r"=E-TS", r",\qquad", r"S=-\frac{\partial F}{\partial T}", font_size=46)
        H = MathTex(r"H(S,P,N)", r"=E+PV", r",\qquad", r"V=\frac{\partial H}{\partial P}", font_size=46)
        G = MathTex(r"G(T,P,N)", r"=E-TS+PV", font_size=46)
        for m in (F, H, G):
            m[0].set_color(GCOL)
        VGroup(F, H, G).arrange(DOWN, aligned_edge=LEFT, buff=0.5).next_to(conv, DOWN, buff=0.8)
        with self.say("Thermodynamics uses the opposite overall sign: g equals f minus x xi, and then x equals "
                      "minus g prime. It looks odd, but it makes every extremum principle built on these "
                      "potentials a minimum principle."):
            self.play(Write(head))
            self.play(Write(conv), run_time=3)
        with self.say("Apply it to the energy in the entropy, whose slope is the temperature, and you get the "
                      "free energy, F equals E minus T S, with S equal to minus d F by d T. "
                      "Transform in the volume instead, whose slope is minus the pressure, and you get the "
                      "enthalpy, E plus P V. Do both, and you get the Gibbs free energy."):
            self.play(Write(F), run_time=2.5)
            self.wait(self.t_left(0.45))
            self.play(Write(H), run_time=2.5)
            self.play(Write(G), run_time=2)
        warn = Tex(r"Book eq.\ (9.18) prints $x=g'(\xi)$; with this sign it must be $x=-g'(\xi)$.",
                   font_size=32, color=RED_C).to_edge(DOWN, buff=0.4)
        with self.say("One warning from your lesson: the book prints x equals g prime of xi next to this "
                      "convention. With this sign it has to be minus g prime, as S equals minus d F by d T shows."):
            self.play(FadeIn(warn, shift=UP * 0.2))
        self.play(FadeOut(VGroup(head, conv, F, H, G, warn)))

    # ----------------------------------------------------------------- recipe
    def recipe(self):
        head = Tex("Exam recipe", font_size=56).to_edge(UP, buff=0.6)
        steps = VGroup(
            Tex(r"1.\ Write $g=f-x\xi$ (or $x\xi-f$, as the task defines it)", font_size=38),
            Tex(r"2.\ Compute $\xi=f'(x)$", font_size=38),
            Tex(r"3.\ Invert: $x=x(\xi)$", font_size=38),
            Tex(r"4.\ Substitute, so that only $\xi$ is left", font_size=38),
            Tex(r"5.\ Check: $g'(\xi)=\mp x$", font_size=38),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45).next_to(head, DOWN, buff=0.6)
        why = Tex(r"``Why not just substitute?'' $\to$ derivatives forget constants;\\ "
                  r"the tangent's intercept keeps them.", font_size=34, color=GCOL).next_to(steps, DOWN, buff=0.6)
        with self.say("For the exam: write down g, compute the slope, invert it, substitute so that only xi is "
                      "left, and check with the derivative of g. And if you are asked why you can't simply "
                      "substitute: derivatives forget constants, and the intercept of the tangent keeps them."):
            self.play(Write(head))
            for s in steps:
                self.play(FadeIn(s, shift=RIGHT * 0.2), run_time=0.9)
            self.play(FadeIn(why))
        self.wait(1)
        self.play(FadeOut(VGroup(head, steps, why)))
