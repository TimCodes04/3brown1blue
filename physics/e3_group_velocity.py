"""E3 Optik, chapter 3: phase velocity, group velocity and group-velocity dispersion.

Render:  manim -qh e3_group_velocity.py GroupVelocity
"""
import numpy as np
from manim import *

from voice import VoiceScene

ENV = YELLOW          # envelope / group
CAR = RED_C           # carrier / phase
A_DISP = 2.86         # toy dispersion relation omega = A sqrt(k): v_ph = 2 v_gr (concave, glass-like)


def omega(k):
    return A_DISP * np.sqrt(k)


class GroupVelocity(VoiceScene):
    def construct(self):
        self.intro()
        self.two_waves()
        self.packet()
        self.dispersion_picture()
        self.glass_numbers()
        self.gvd()
        self.summary()

    # ------------------------------------------------------------------ intro
    def intro(self):
        title = Tex(r"Phase velocity vs.\ group velocity", font_size=64).to_edge(UP, buff=0.8)
        sub = Tex(r"E3 Optik $\cdot$ Chapter 3", font_size=34, color=GREY_B).next_to(title, DOWN)
        ax = Axes(x_range=[0, 14], y_range=[-1.2, 1.2], x_length=12, y_length=2.4,
                  axis_config={"stroke_opacity": 0}).shift(DOWN * 1.6)
        t = ValueTracker(0)
        k0, vph, vg = 5.7, omega(5.7) / 5.7, A_DISP / (2 * np.sqrt(5.7))

        def wave():
            tt = t.get_value()
            return ax.plot(lambda x: np.exp(-(x - 4 - vg * tt) ** 2 / 2.2) * np.cos(k0 * (x - 4 - vph * tt)),
                           color=BLUE, stroke_width=3)

        curve = always_redraw(wave)
        with self.say("A short pulse of light in glass carries two different speeds. "
                      "The ripples inside it move at one speed, and the bump that carries the energy "
                      "moves at another. Let's see where that comes from, and why it matters."):
            self.play(Write(title), FadeIn(sub, shift=UP * 0.2), Create(curve), run_time=2)
            self.play(t.animate.set_value(self.t_left()), rate_func=linear, run_time=self.t_left())
        curve.clear_updaters()
        self.play(FadeOut(VGroup(title, sub, curve)))

    # -------------------------------------------------------------- two waves
    def two_waves(self):
        k1, k2 = 5.0, 6.4
        w1, w2 = omega(k1), omega(k2)
        t = ValueTracker(0)

        def mk_axes(y):
            return Axes(x_range=[0, 14], y_range=[-2.2, 2.2], x_length=11, y_length=1.5,
                        axis_config={"stroke_opacity": 0.4, "include_ticks": False}).move_to([0.6, y, 0])

        a1, a2, a3 = mk_axes(2.6), mk_axes(0.9), mk_axes(-1.6)
        a3.stretch(1.6, 1)
        f1 = lambda x, tt: np.cos(k1 * x - w1 * tt)
        f2 = lambda x, tt: np.cos(k2 * x - w2 * tt)
        c1 = always_redraw(lambda: a1.plot(lambda x: f1(x, t.get_value()), color=BLUE_C, stroke_width=2.5))
        c2 = always_redraw(lambda: a2.plot(lambda x: f2(x, t.get_value()), color=TEAL_C, stroke_width=2.5))
        l1 = MathTex(r"\omega_1,\,k_1", font_size=32, color=BLUE_C).next_to(a1, LEFT, buff=0.2)
        l2 = MathTex(r"\omega_2,\,k_2", font_size=32, color=TEAL_C).next_to(a2, LEFT, buff=0.2)
        plus = MathTex("+", font_size=40).move_to([0.6, 1.75, 0])
        with self.say("Start with the simplest thing that looks like a pulse: two waves with slightly "
                      "different frequencies, omega one and omega two, and wave numbers k one and k two."):
            self.play(Create(c1), FadeIn(l1), run_time=1.5)
            self.play(Create(c2), FadeIn(l2), FadeIn(plus), run_time=1.5)

        dk, dw = k2 - k1, w2 - w1
        kb, wb = (k1 + k2) / 2, (w1 + w2) / 2
        fs = lambda x, tt: f1(x, tt) + f2(x, tt)
        env = lambda x, tt: 2 * np.cos(dk / 2 * x - dw / 2 * tt)
        c3 = always_redraw(lambda: a3.plot(lambda x: fs(x, t.get_value()), color=WHITE, stroke_width=2.5))
        e_up = always_redraw(lambda: DashedVMobject(a3.plot(lambda x: abs(env(x, t.get_value())), color=ENV),
                                                    num_dashes=60))
        e_dn = always_redraw(lambda: DashedVMobject(a3.plot(lambda x: -abs(env(x, t.get_value())), color=ENV),
                                                    num_dashes=60))
        eq = MathTex("=", font_size=40).move_to([0.6, -0.15, 0])
        with self.say("Add them, and you get beats: fast ripples inside a slowly varying envelope."):
            self.play(TransformFromCopy(VGroup(c1, c2), c3), FadeIn(eq), run_time=2)
            self.play(Create(e_up), Create(e_dn), run_time=1.5)

        ident = MathTex(r"\cos(k_1x-\omega_1t)+\cos(k_2x-\omega_2t)", r"=",
                        r"2\cos\!\Big(\tfrac{\Delta k}{2}x-\tfrac{\Delta\omega}{2}t\Big)",
                        r"\cos(\bar k x-\bar\omega t)", font_size=38).to_edge(UP, buff=0.4)
        ident[2].set_color(ENV)
        ident[3].set_color(CAR)
        b_env = Brace(ident[2], DOWN, buff=0.1, color=ENV)
        b_car = Brace(ident[3], DOWN, buff=0.1, color=CAR)
        t_env = b_env.get_text("envelope").scale(0.75).set_color(ENV)
        t_car = b_car.get_text("carrier").scale(0.75).set_color(CAR)
        top = VGroup(a1, a2, c1, c2, l1, l2, plus, eq)
        with self.say("The sum-to-product identity splits this cleanly into two factors. A fast carrier, "
                      "with the mean wave number k bar and the mean frequency omega bar. And a slow envelope, "
                      "which depends only on the differences, delta k and delta omega."):
            self.play(FadeOut(top), run_time=1)
            self.play(Write(ident), run_time=2.5)
            self.play(GrowFromCenter(b_car), FadeIn(t_car))
            self.play(GrowFromCenter(b_env), FadeIn(t_env))

        vph = MathTex(r"v_\text{ph}=\frac{\bar\omega}{\bar k}", font_size=44, color=CAR)
        vgr = MathTex(r"v_\text{gr}=\frac{\Delta\omega}{\Delta k}", r"\;\longrightarrow\;",
                      r"\frac{\mathrm d\omega}{\mathrm dk}", font_size=44, color=ENV)
        vels = VGroup(vph, vgr).arrange(RIGHT, buff=1.4).move_to([0, 1.05, 0])
        with self.say("Each factor is a wave in its own right, so each has its own speed. The carrier moves at "
                      "omega bar over k bar. That is the phase velocity. The envelope moves at delta omega over "
                      "delta k, which, for a narrow spectrum, becomes the derivative d omega by d k. "
                      "That is the group velocity."):
            self.play(Write(vph), run_time=1.5)
            self.wait(self.t_left(0.25))
            self.play(Write(vgr[0]), run_time=1.5)
            self.wait(self.t_left(0.35))
            self.play(Write(vgr[1:]), run_time=1.5)

        # moving dots: one on every carrier crest, one on every envelope maximum
        def crest_dots():
            tt = t.get_value()
            g = VGroup()
            for m in range(-5, 30):
                x = (2 * np.pi * m + wb * tt) / kb
                if 0.1 < x < 13.9:
                    a = abs(env(x, tt)) / 2
                    g.add(Dot(a3.c2p(x, fs(x, tt)), radius=0.07, color=CAR).set_opacity(a ** 2))
            return g

        def env_dots():
            tt = t.get_value()
            g = VGroup()
            for m in range(-5, 10):
                x = (np.pi * m + dw / 2 * tt) / (dk / 2)
                if 0.1 < x < 13.9:
                    g.add(Dot(a3.c2p(x, abs(env(x, tt))), radius=0.09, color=ENV))
            return g

        cd, ed = always_redraw(crest_dots), always_redraw(env_dots)
        with self.say("Now watch them move. The red dots sit on crests of the carrier. The yellow dots ride "
                      "the tops of the envelope. Here the crests outrun the envelope: they appear at the back "
                      "of each group, slide forward through it, and fade out at the front. "
                      "That is exactly what happens in glass."):
            self.play(FadeIn(cd), FadeIn(ed))
            self.play(t.animate.set_value(t.get_value() + self.t_left()), rate_func=linear,
                      run_time=self.t_left())
        for m in (c3, e_up, e_dn, cd, ed):
            m.clear_updaters()
        self.play(FadeOut(VGroup(a3, c3, e_up, e_dn, cd, ed, ident, b_env, b_car, t_env, t_car, vph, vgr)))

    # ---------------------------------------------------------------- packet
    def packet(self):
        ks = np.linspace(4.5, 6.9, 9)
        k0, sk = 5.7, 0.6
        amps = np.exp(-(ks - k0) ** 2 / (2 * sk ** 2))
        t = ValueTracker(0)
        x0 = 3.2
        comp_axes = VGroup(*[
            Axes(x_range=[0, 14], y_range=[-1, 1], x_length=10.4, y_length=0.42,
                 axis_config={"stroke_opacity": 0}).move_to([1.1, 3.35 - 0.47 * i, 0])
            for i in range(len(ks))])
        comps = VGroup(*[
            comp_axes[i].plot(lambda x, i=i: amps[i] * np.cos(ks[i] * (x - x0)),
                              color=interpolate_color(RED_C, BLUE_C, i / (len(ks) - 1)), stroke_width=2)
            for i in range(len(ks))])
        spec_ax = Axes(x_range=[4, 7.4, 1], y_range=[0, 1.2], x_length=2.2, y_length=1.6,
                       axis_config={"include_ticks": False, "stroke_width": 2}).move_to([-5.9, 1.2, 0])
        bars = VGroup(*[Line(spec_ax.c2p(k, 0), spec_ax.c2p(k, a), stroke_width=5,
                             color=interpolate_color(RED_C, BLUE_C, i / (len(ks) - 1)))
                        for i, (k, a) in enumerate(zip(ks, amps))])
        spec_lab = MathTex(r"\tilde E(\omega)", font_size=30).next_to(spec_ax, UP, buff=0.1)
        with self.say("A real pulse contains a whole band of frequencies around a carrier, omega zero. "
                      "Here are nine of them, with weights given by the spectrum."):
            self.play(LaggedStart(*[Create(c) for c in comps], lag_ratio=0.15), run_time=3)
            self.play(Create(spec_ax), LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.1),
                      FadeIn(spec_lab))

        ax = Axes(x_range=[0, 14], y_range=[-1, 1], x_length=11, y_length=2.6,
                  axis_config={"stroke_opacity": 0.35, "include_ticks": False},
                  y_axis_config={"stroke_opacity": 0}).move_to([0.4, -1.9, 0])
        norm = amps.sum()

        # every component starts in phase at x0 (t = 0)
        def field_t(x, tt):
            return sum(a * np.cos(k * (x - x0) - omega(k) * tt) for k, a in zip(ks, amps)) / norm

        packet = always_redraw(lambda: ax.plot(lambda x: field_t(x, t.get_value()), color=WHITE,
                                               stroke_width=2.5, x_range=[0, 14, 0.02]))
        with self.say("Add all of them, and the periodic beats merge into a single wave packet. "
                      "Expanding k of omega around the carrier to first order gives the same result as before: "
                      "the envelope moves with d omega by d k, taken at omega zero."):
            self.play(TransformFromCopy(comps, packet), run_time=2.5)
            self.wait(self.t_left(0.3))
            self.play(FadeOut(comps), run_time=1)

        w0 = omega(k0)
        vg = A_DISP / (2 * np.sqrt(k0))

        def crests():
            tt = t.get_value()
            g = VGroup()
            for m in range(-10, 40):
                x = x0 + (2 * np.pi * m + w0 * tt) / k0
                if 0.1 < x < 13.9:
                    a = np.exp(-(x - x0 - vg * tt) ** 2 * sk ** 2 / 2)
                    if a > 0.05:
                        g.add(Dot(ax.c2p(x, field_t(x, tt)), radius=0.07, color=CAR).set_opacity(a))
            return g

        peak = always_redraw(lambda: Dot(ax.c2p(x0 + vg * t.get_value(), 1.0), radius=0.1, color=ENV))
        env_curve = always_redraw(lambda: DashedVMobject(ax.plot(
            lambda x: np.exp(-(x - x0 - vg * t.get_value()) ** 2 * sk ** 2 / 2), color=ENV, stroke_width=2),
            num_dashes=50))
        cd = always_redraw(crests)
        lab_g = MathTex(r"v_\text{gr}=\Big(\frac{\mathrm d\omega}{\mathrm dk}\Big)_{\omega_0}",
                        font_size=40, color=ENV)
        lab_p = MathTex(r"v_\text{ph}=\frac{\omega_0}{k_0}", font_size=40, color=CAR)
        VGroup(lab_p, lab_g).arrange(RIGHT, buff=1.2).move_to([1.0, 1.6, 0])
        with self.say("Run time forward. The envelope, in yellow, glides along at the group velocity. "
                      "The crests, in red, move at the phase velocity, twice as fast in this example. "
                      "They are born at the tail of the pulse and die at its head. The energy, and any "
                      "information the pulse carries, travels with the envelope."):
            self.play(FadeIn(cd), Create(env_curve), FadeIn(peak), FadeIn(lab_g), FadeIn(lab_p))
            self.play(t.animate.set_value(13), rate_func=linear, run_time=self.t_left())
        for m in (packet, cd, peak, env_curve):
            m.clear_updaters()
        self.play(FadeOut(VGroup(packet, cd, peak, env_curve, lab_g, lab_p, spec_ax, bars, spec_lab, ax)))

    # ------------------------------------------------------ dispersion picture
    def dispersion_picture(self):
        ax = Axes(x_range=[0, 9, 1], y_range=[0, 9, 1], x_length=6.5, y_length=6.2,
                  axis_config={"include_ticks": False}).to_edge(LEFT, buff=0.8).shift(DOWN * 0.2)
        labs = ax.get_axis_labels(MathTex("k"), MathTex(r"\omega"))
        curve = ax.plot(omega, x_range=[0.001, 9], color=BLUE, stroke_width=4)
        clab = MathTex(r"\omega(k)", color=BLUE, font_size=34).next_to(ax.c2p(9, omega(9)), DOWN, buff=0.25)
        kt = ValueTracker(5.7)
        pt = always_redraw(lambda: Dot(ax.c2p(kt.get_value(), omega(kt.get_value())), color=WHITE))
        chord = always_redraw(lambda: DashedLine(ax.c2p(0, 0), ax.c2p(9, omega(kt.get_value()) / kt.get_value() * 9)
                                                 if omega(kt.get_value()) / kt.get_value() * 9 <= 9 else
                                                 ax.c2p(9 * kt.get_value() / omega(kt.get_value()), 9),
                                                 color=CAR, stroke_width=3))

        def tangent():
            k = kt.get_value()
            s = A_DISP / (2 * np.sqrt(k))
            x_a, x_b = max(0, k - 4), min(9, k + 3.3)
            return Line(ax.c2p(x_a, omega(k) + s * (x_a - k)), ax.c2p(x_b, omega(k) + s * (x_b - k)),
                        color=ENV, stroke_width=3)

        tan = always_redraw(tangent)
        r1 = MathTex(r"v_\text{ph}", r"=\frac{\omega}{k}", r"=\text{slope of }", r"\text{chord}",
                     font_size=38).set_color(CAR)
        r2 = MathTex(r"v_\text{gr}", r"=\frac{\mathrm d\omega}{\mathrm dk}", r"=\text{slope of }",
                     r"\text{tangent}", font_size=38).set_color(ENV)
        rel = VGroup(r1, r2).arrange(DOWN, aligned_edge=LEFT, buff=0.6).to_edge(RIGHT, buff=0.7).shift(UP * 1.5)
        with self.say("There is a neat picture for this. Plot the dispersion relation, omega of k. "
                      "The phase velocity, omega over k, is the slope of the line from the origin to your "
                      "working point. The group velocity, d omega by d k, is the slope of the tangent there."):
            self.play(Create(ax), FadeIn(labs), Create(curve), FadeIn(clab), run_time=2)
            self.play(FadeIn(pt), Create(chord), Write(r1), run_time=2)
            self.wait(self.t_left(0.4))
            self.play(Create(tan), Write(r2), run_time=2)

        note = Tex(r"curve bends down\\ $\Rightarrow$ tangent flatter than chord\\ $\Rightarrow v_\text{gr}<v_\text{ph}$",
                   font_size=34).next_to(rel, DOWN, buff=0.7)
        with self.say("Whenever the curve bends downward, as it does for glass in the visible, the tangent is "
                      "flatter than the chord, so the group velocity is smaller than the phase velocity. "
                      "Without dispersion, omega of k is a straight line, and the two speeds are equal."):
            self.play(FadeIn(note, shift=UP * 0.2))
            self.play(kt.animate.set_value(2.2), run_time=self.t_left(0.45))
            self.play(kt.animate.set_value(7.5), run_time=self.t_left(0.8))
        for m in (pt, chord, tan):
            m.clear_updaters()
        self.play(FadeOut(VGroup(ax, labs, curve, clab, pt, chord, tan, rel, note)))

    # ---------------------------------------------------------- glass numbers
    def glass_numbers(self):
        l1 = MathTex(r"k=\frac{n(\omega)\,\omega}{c}", r"\quad\Rightarrow\quad",
                     r"\frac{1}{v_\text{gr}}=\frac{\mathrm dk}{\mathrm d\omega}=\frac{1}{c}",
                     r"\Big(n+\omega\frac{\mathrm dn}{\mathrm d\omega}\Big)", font_size=44)
        l2 = MathTex(r"v_\text{gr}=\frac{c}{n_g},\qquad n_g=n+\omega\frac{\mathrm dn}{\mathrm d\omega}"
                     r"=n-\lambda\frac{\mathrm dn}{\mathrm d\lambda}", font_size=44)
        VGroup(l1, l2).arrange(DOWN, buff=0.7).to_edge(UP, buff=0.8)
        box = SurroundingRectangle(l2, color=ENV, buff=0.2)
        with self.say("For light, k equals n of omega, times omega over c. Differentiate, and the group velocity "
                      "becomes c over the group index, n g, which is n plus omega d n by d omega. "
                      "Equivalently, n minus lambda d n by d lambda."):
            self.play(Write(l1[0]), run_time=1.5)
            self.play(Write(l1[1:]), run_time=2.5)
            self.play(Write(l2), run_time=2.5)
            self.play(Create(box))

        tab = MobjectTable(
            [[MathTex("n"), MathTex("1.5108")],
             [MathTex("n_g"), MathTex("1.527")],
             [MathTex(r"\Delta t\text{ after }1\,\text{cm}"), MathTex(r"0.53\ \text{ps}\approx 200\text{ cycles}")]],
            include_outer_lines=False, line_config={"stroke_width": 1, "stroke_opacity": 0.4},
            h_buff=0.8, v_buff=0.35).scale(0.8)
        head = Tex(r"BK7 glass, $\lambda=800$ nm", font_size=38, color=GREY_A)
        grp = VGroup(head, tab).arrange(DOWN, buff=0.35).next_to(box, DOWN, buff=0.7)
        with self.say("A concrete number. In BK7 glass at 800 nanometres, n is 1.511, but the group index is "
                      "1.527. After one centimetre, the envelope lags behind a point of constant carrier phase "
                      "by about half a picosecond. That's two hundred optical cycles."):
            self.play(FadeIn(head), Create(tab), run_time=self.t_left(0.6))
        self.play(FadeOut(VGroup(l1, l2, box, grp)))

    # -------------------------------------------------------------------- GVD
    def gvd(self):
        tay = MathTex(r"k(\omega)=k_0", r"+k'\,\Omega", r"+\tfrac12 k''\,\Omega^2", r"+\dots",
                      font_size=46).to_edge(UP, buff=0.5)
        tay[1].set_color(ENV)
        tay[2].set_color(PINK)
        b1 = Brace(tay[1], DOWN, color=ENV)
        b2 = Brace(tay[2], DOWN, color=PINK)
        t1 = b1.get_text(r"group delay").scale(0.7).set_color(ENV)
        t2 = b2.get_text(r"GVD").scale(0.7).set_color(PINK)
        with self.say("So far we kept only the first-order term of k of omega around the carrier. "
                      "That term gives the group delay. The next term, with k double prime, is the "
                      "group-velocity dispersion. It means the group velocity itself depends on frequency."):
            self.play(Write(tay), run_time=2.5)
            self.play(GrowFromCenter(b1), FadeIn(t1))
            self.wait(self.t_left(0.35))
            self.play(GrowFromCenter(b2), FadeIn(t2))

        # complex Gaussian envelope in the retarded time t' (moves with the pulse); tau0 = 1, carrier w0
        w0, tau0 = 9.0, 1.0
        beta = ValueTracker(0.0)   # beta = k'' x
        ax = Axes(x_range=[-11, 11, 2], y_range=[-1.1, 1.1], x_length=12, y_length=3.2,
                  axis_config={"include_ticks": False, "stroke_opacity": 0.5},
                  y_axis_config={"stroke_opacity": 0}).shift(DOWN * 1.2)
        xl = MathTex(r"t'", font_size=34).next_to(ax.x_axis.get_end(), DOWN, buff=0.25)

        def pulse():
            b = beta.get_value()
            q = tau0 ** 2 + 1j * b
            ts = np.linspace(-11, 11, 1400)
            A = tau0 / np.sqrt(q) * np.exp(-ts ** 2 / (2 * q))
            E = np.real(A * np.exp(1j * w0 * ts))
            winst = w0 + b * ts / (tau0 ** 4 + b ** 2)          # instantaneous frequency
            g = VGroup()
            pts = np.array([ax.c2p(t_, e_) for t_, e_ in zip(ts, E)])
            for i in range(0, len(ts) - 1, 6):
                s = np.clip((winst[i + 3 if i + 3 < len(ts) else i] - w0) / 1.6, -1, 1)
                col = interpolate_color(WHITE, BLUE_C if s > 0 else RED_C, abs(s))
                g.add(VMobject(stroke_width=2.5, stroke_color=col).set_points_as_corners(pts[i:i + 7]))
            return g

        P = always_redraw(pulse)
        front = Tex("front", font_size=30, color=GREY_B).next_to(ax.c2p(-9, 1.1), UP, buff=0.05)
        back = Tex("back", font_size=30, color=GREY_B).next_to(ax.c2p(9, 1.1), UP, buff=0.05)
        lab = always_redraw(lambda: MathTex(r"x\,k''=" + f"{beta.get_value():.1f}" + r"\,\tau_0^2",
                                            font_size=34).to_corner(DR, buff=0.4))
        with self.say("Here is a pulse in a frame that moves along with it, so time t prime runs to the right "
                      "and the front of the pulse is on the left. As it travels through glass, where k double "
                      "prime is positive, red components outrun blue ones. The pulse stretches, red in front, "
                      "blue behind, and its peak drops, because the energy is conserved. "
                      "The pulse is now chirped."):
            self.play(Create(ax), FadeIn(xl), FadeIn(P), FadeIn(front), FadeIn(back), FadeIn(lab))
            self.wait(1.5)
            self.play(beta.animate.set_value(5.0), run_time=self.t_left(0.9), rate_func=smooth)
        P.clear_updaters()
        lab.clear_updaters()

        res = MathTex(r"\tau(x)=\tau_0\sqrt{1+\Big(\frac{x\,k''}{\tau_0^2}\Big)^2}", font_size=44)
        res.move_to(VGroup(b1, t1, b2, t2)).shift(DOWN * 0.3)
        with self.say("For a Gaussian pulse the width grows as tau zero times the square root of one plus "
                      "x k double prime over tau zero squared, squared. Short pulses broaden fastest: a ten "
                      "femtosecond pulse comes out of one centimetre of BK7 about twelve times longer, while "
                      "a hundred femtosecond pulse barely changes."):
            self.play(FadeOut(VGroup(b1, t1, b2, t2)), run_time=0.6)
            self.play(Write(res), run_time=2.2)
        self.play(FadeOut(VGroup(tay, res, ax, xl, P, front, back, lab)))

    # ---------------------------------------------------------------- summary
    def summary(self):
        rows = VGroup(
            MathTex(r"v_\text{ph}=\frac{\omega}{k}", r"\quad\text{carrier crests}", font_size=44, color=CAR),
            MathTex(r"v_\text{gr}=\frac{\mathrm d\omega}{\mathrm dk}=\frac{c}{n_g}",
                    r"\quad\text{envelope, energy}", font_size=44, color=ENV),
            MathTex(r"k''=\frac{\mathrm d}{\mathrm d\omega}\frac{1}{v_\text{gr}}",
                    r"\quad\text{broadening and chirp}", font_size=44, color=PINK),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.7)
        head = Tex("Summary", font_size=56).to_edge(UP, buff=0.7)
        with self.say("To sum up. The phase velocity, omega over k, moves the crests. The group velocity, "
                      "d omega by d k, moves the envelope and the energy. And the group-velocity dispersion, "
                      "k double prime, makes the pulse spread out and chirp. Normal dispersion means the "
                      "crests outrun the envelope; which colour arrives first is a separate question, decided "
                      "by the sign of k double prime."):
            self.play(Write(head))
            for r in rows:
                self.play(FadeIn(r, shift=RIGHT * 0.3), run_time=1.2)
        self.wait(1)
        self.play(FadeOut(VGroup(head, rows)))
