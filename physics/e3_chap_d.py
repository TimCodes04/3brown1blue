"""E3 Optik, 3-minute chapter videos 16-21: Gaussian beams, polarisation and birefringence,
nonlinear optics, quantum phenomena of light, thermal radiation, laser.

Conventions follow the app's lessons (content/e3/lessons/e3-16 ... e3-21), with the script's
errata (content/e3/ERRATA.md) corrected.  Every number shown or spoken was checked with numpy/scipy."""
from chapter_common import *  # noqa: F401,F403

# ----------------------------------------------------------------------------- helpers


def arrow_or_dot(start, end, color, sw=5, tip=0.2):
    """Arrow from start to end, or a small dot if it would be (nearly) zero length."""
    start, end = np.array(start, dtype=float), np.array(end, dtype=float)
    if np.linalg.norm(end - start) < 0.1:
        return Dot(start, radius=0.04, color=color)
    return Arrow(start, end, buff=0, color=color, stroke_width=sw, max_tip_length_to_length_ratio=tip)


def photon(start, end, color=YELLOW, waves=4, amp=0.12, sw=3):
    """Wavy arrow for a photon."""
    start, end = np.array(start, dtype=float), np.array(end, dtype=float)
    d = end - start
    L = np.linalg.norm(d)
    u = d / L
    nrm = np.array([-u[1], u[0], 0.0])
    ss = np.linspace(0, 0.8 * L, 90)
    pts = [start + u * s + nrm * amp * np.sin(2 * np.pi * waves * s / (0.8 * L)) for s in ss]
    path = VMobject().set_points_smoothly(pts).set_stroke(color, sw)
    tip = Arrow(start + u * 0.78 * L, end, buff=0, color=color, stroke_width=sw, max_tip_length_to_length_ratio=0.6)
    return VGroup(path, tip)


def readout(label, value, decimals=2, fs=30, unit=None, color=WHITE):
    """Label + DecimalNumber (+ unit) in a row.  Returns (group, number)."""
    lab = MathTex(label, font_size=fs, color=color)
    num = DecimalNumber(value, num_decimal_places=decimals, font_size=fs, color=color, group_with_commas=False)
    parts = [lab, num]
    if unit:
        parts.append(MathTex(unit, font_size=fs, color=color))
    g = VGroup(*parts).arrange(RIGHT, buff=0.12)
    if unit and unit.startswith("^"):
        parts[2].add_updater(lambda m: m.next_to(num, RIGHT, buff=0.05).align_to(num, UP).shift(UP * 0.05))
    elif unit:
        parts[2].add_updater(lambda m: m.next_to(num, RIGHT, buff=0.12))
    return g, num


def wl_color(nm):
    if nm < 440:
        rgb = ((440 - nm) / 60, 0, 1)
    elif nm < 490:
        rgb = (0, (nm - 440) / 50, 1)
    elif nm < 510:
        rgb = (0, 1, (510 - nm) / 20)
    elif nm < 580:
        rgb = ((nm - 510) / 70, 1, 0)
    elif nm < 645:
        rgb = (1, (645 - nm) / 65, 0)
    else:
        rgb = (1, 0, 0)
    return ManimColor.from_rgb(tuple(float(np.clip(c, 0, 1)) for c in rgb))


# ============================================================================== 16
class E3Ch16GaussianBeams(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c16"
    TITLE = "Laser optics – Gaussian beams"

    def construct(self):
        self.intro("Laseroptik – Gaußsche Strahlenoptik",
                   "A laser beam is neither a ray nor a plane wave. Two numbers, the wavelength and the Rayleigh "
                   "length, fix its width, the curvature of its wavefronts, and how tightly any lens can focus it.")
        self.anatomy()
        self.divergence()
        self.lens()
        self.outro([
            (r"$z_0=\pi w_0^2/\lambda$, $w(z)=w_0\sqrt{1+(z/z_0)^2}$; $R$ is smallest ($2z_0$) at $z=z_0$",
             "The Rayleigh length is pi w zero squared over lambda, and the wavefront radius is smallest, two z zero, "
             "at one Rayleigh length."),
            (r"$w_0\,\theta_0=\lambda/\pi$: a small focus means a large divergence",
             "Waist times divergence is lambda over pi: a small focus means a large divergence."),
            (r"$q_2=(Aq_1+B)/(Cq_1+D)$; start at a waist with $q=iz_0$",
             "Push q through any system with the ABCD law, starting at a waist where q equals i z zero."),
        ])

    # --------------------------------------------------------------------------
    def anatomy(self):
        f1 = MathTex(r"q(z)=z+iz_0,\qquad \frac{1}{q}=\frac{1}{R}-\frac{i\lambda}{\pi w^2}", font_size=40)
        f1.to_edge(UP, buff=0.3)
        f2 = MathTex(r"w(z)=w_0\sqrt{1+(z/z_0)^2},\qquad z_0=\frac{\pi w_0^2}{\lambda}", font_size=40)
        f2.next_to(f1, DOWN, buff=0.25)
        ax = Axes(x_range=[-2.6, 2.6, 1], y_range=[-2.9, 2.9, 1], x_length=8.2, y_length=4.0,
                  axis_config={"include_ticks": False, "stroke_opacity": 0}).move_to([-2.5, -1.45, 0])
        w = lambda z: np.sqrt(1 + z ** 2)
        up = ax.plot(w, x_range=[-2.6, 2.6, 0.02], color=RED_C, stroke_width=3)
        dn = ax.plot(lambda z: -w(z), x_range=[-2.6, 2.6, 0.02], color=RED_C, stroke_width=3)
        fill = ax.get_area(up, x_range=[-2.6, 2.6], bounded_graph=dn, color=RED, opacity=0.22)
        axis = DashedLine(ax.c2p(-2.6, 0), ax.c2p(2.6, 0), color=GREY_C)
        zlab = MathTex("z", font_size=30).next_to(ax.c2p(2.6, 0), RIGHT, buff=0.1)
        waist = Line(ax.c2p(0, -1), ax.c2p(0, 1), color=YELLOW, stroke_width=4)
        wl = MathTex("2w_0", font_size=30, color=YELLOW).next_to(ax.c2p(0, 0.45), RIGHT, buff=0.12)
        zr = VGroup(*[DashedLine(ax.c2p(s, -1.55), ax.c2p(s, 1.55), color=TEAL_C) for s in (-1, 1)])
        zrl = VGroup(MathTex("-z_0", font_size=28, color=TEAL_C).next_to(ax.c2p(-1, -1.55), DOWN, buff=0.1),
                     MathTex("z_0", font_size=28, color=TEAL_C).next_to(ax.c2p(1, -1.55), DOWN, buff=0.1))

        with self.say("Write the field as a slowly varying envelope times a plane wave, e to the i omega t minus k z. "
                      "The paraxial wave equation then has a Gaussian solution, fixed by one complex number: the beam "
                      "parameter q equals z plus i z zero. The real and imaginary parts of one over q give the "
                      "wavefront radius R and the beam radius w."):
            self.play(Write(f1), run_time=2.5)
            self.play(Create(axis), FadeIn(zlab), FadeIn(fill), Create(up), Create(dn), run_time=2.5)
            self.play(Write(f2), run_time=2.5)
            self.play(GrowFromCenter(waist), FadeIn(wl), run_time=self.t_left(0.5))
            self.play(Create(zr), FadeIn(zrl), run_time=self.t_left())

        zz = ValueTracker(-2.4)
        cut = always_redraw(lambda: Line(ax.c2p(zz.get_value(), -w(zz.get_value())),
                                         ax.c2p(zz.get_value(), w(zz.get_value())), color=YELLOW, stroke_width=5))
        ins = Axes(x_range=[-2.6, 2.6, 1], y_range=[0, 1.1, 0.5], x_length=3.3, y_length=2.0,
                   axis_config={"include_ticks": False}).move_to([5.15, -0.75, 0])
        insl = MathTex(r"I(\rho,z)", font_size=28).next_to(ins, UP, buff=0.1)
        rhol = MathTex(r"\rho", font_size=28).next_to(ins.x_axis, DOWN, buff=0.12)
        prof = always_redraw(lambda: ins.plot(
            lambda r: np.exp(-2 * r ** 2 / w(zz.get_value()) ** 2) / w(zz.get_value()) ** 2,
            x_range=[-2.6, 2.6, 0.02], color=YELLOW, stroke_width=3))
        r1, n1 = readout(r"w/w_0=", 1.0)
        r2, n2 = readout(r"I(0,z)/I_0=", 1.0)
        VGroup(r1, r2).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([5.1, -2.65, 0])
        n1.add_updater(lambda m: m.set_value(w(zz.get_value())))
        n2.add_updater(lambda m: m.set_value(1 / w(zz.get_value()) ** 2))
        with self.say("The beam is narrowest at the waist, w zero, the Strahltaille. At one Rayleigh length, z zero "
                      "equals pi w zero squared over lambda, the radius has grown by root two, and the on-axis "
                      "intensity has halved."):
            self.add(cut, prof)
            self.play(FadeIn(ins), FadeIn(insl), FadeIn(rhol), FadeIn(r1), FadeIn(r2), run_time=1)
            self.play(zz.animate.set_value(0), run_time=self.t_left(0.35))
            self.play(zz.animate.set_value(1), run_time=self.t_left(0.4))
            self.wait(self.t_left(0.3))
            self.play(zz.animate.set_value(2.4), run_time=self.t_left())

        # R(z) plot replaces the profile inset
        n1.clear_updaters()
        n2.clear_updaters()
        prof.clear_updaters()
        ax2 = Axes(x_range=[0, 2.6, 1], y_range=[0, 5.2, 1], x_length=3.3, y_length=2.8,
                   axis_config={"include_ticks": False}).move_to([5.15, -0.6, 0])
        Rl = MathTex(r"R/z_0", font_size=28).next_to(ax2.c2p(0, 5.2), UP, buff=0.1)
        zl2 = MathTex(r"z/z_0", font_size=28).next_to(ax2.c2p(2.6, 0), DOWN, buff=0.15).shift(LEFT * 0.35)
        Rc = ax2.plot(lambda z: z + 1 / z, x_range=[0.21, 2.6, 0.01], color=TEAL_C, stroke_width=3)
        diag = DashedLine(ax2.c2p(0, 0), ax2.c2p(2.6, 2.6), color=GREY_B, stroke_width=2)
        diagl = MathTex("R=z", font_size=26, color=GREY_B).move_to(ax2.c2p(1.7, 0.85))
        mind = Dot(ax2.c2p(1, 2), color=YELLOW, radius=0.06)
        minl = MathTex("2z_0", font_size=26, color=YELLOW).next_to(mind, DOWN, buff=0.12)
        rdot = always_redraw(lambda: Dot(ax2.c2p(max(zz.get_value(), 0.21), max(zz.get_value(), 0.21) + 1 / max(zz.get_value(), 0.21)),
                                         color=RED_C, radius=0.07))
        gouy = VGroup(MathTex(r"\zeta(z)=\arctan\frac{z}{z_0}", font_size=28),
                      Tex(r"Gouy phase: $\pi$ through the focus", font_size=26, color=GREY_B)).arrange(DOWN, buff=0.15)
        gouy.move_to([5.0, -2.95, 0])
        with self.say("A classic trap: R is not the distance from the waist. The wavefront is flat at the waist, most "
                      "curved at one Rayleigh length, where R equals two z zero, and only far away does R approach z. "
                      "Through the focus the beam also collects an extra phase of pi, the Gouy phase."):
            self.play(FadeOut(VGroup(ins, insl, rhol, r1, r2, prof)), zz.animate.set_value(0.25), run_time=1)
            self.play(Create(ax2), FadeIn(Rl), FadeIn(zl2), Create(diag), FadeIn(diagl), run_time=1)
            self.play(Create(Rc), run_time=1.2)
            self.add(rdot)
            self.play(zz.animate.set_value(2.5), run_time=self.t_left(0.35))
            self.play(zz.animate.set_value(1.0), FadeIn(mind), FadeIn(minl), run_time=self.t_left(0.4))
            self.play(FadeIn(gouy), zz.animate.set_value(-1.0), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def divergence(self):
        top = MathTex(r"\theta_0=\frac{w_0}{z_0}=\frac{\lambda}{\pi w_0},\qquad w_0\,\theta_0=\frac{\lambda}{\pi}",
                      font_size=42).to_edge(UP, buff=0.35)
        ax = Axes(x_range=[-4, 4, 1], y_range=[-4.4, 4.4, 1], x_length=7.4, y_length=4.6,
                  axis_config={"include_ticks": False, "stroke_opacity": 0}).move_to([-3.2, -1.3, 0])
        s = ValueTracker(1.0)

        def W(z, sv):
            return min(4.3, sv * np.sqrt(1 + (z / sv ** 2) ** 2))

        def beam():
            sv = s.get_value()
            zs = np.linspace(-4, 4, 161)
            upp = [ax.c2p(z, W(z, sv)) for z in zs]
            low = [ax.c2p(z, -W(z, sv)) for z in zs]
            fill = Polygon(*upp, *low[::-1], stroke_width=0, fill_color=RED, fill_opacity=0.22)
            e1 = VMobject().set_points_as_corners(upp).set_stroke(RED_C, 3)
            e2 = VMobject().set_points_as_corners(low).set_stroke(RED_C, 3)
            ze = min(4.0, 4.3 * sv)
            a1 = DashedLine(ax.c2p(-ze, ze / sv), ax.c2p(ze, -ze / sv), color=GREY_B, stroke_width=2)
            a2 = DashedLine(ax.c2p(-ze, -ze / sv), ax.c2p(ze, ze / sv), color=GREY_B, stroke_width=2)
            wst = Line(ax.c2p(0, -sv), ax.c2p(0, sv), color=YELLOW, stroke_width=4)
            zd = VGroup(*[Dot(ax.c2p(sg * sv ** 2, 0), radius=0.05, color=TEAL_C) for sg in (-1, 1)])
            return VGroup(fill, e1, e2, a1, a2, wst, zd)

        axis = DashedLine(ax.c2p(-4, 0), ax.c2p(4, 0), color=GREY_C)
        bm = always_redraw(beam)
        leg = VGroup(Tex(r"waist $w_0$", font_size=28, color=YELLOW),
                     Tex(r"$\pm z_0$", font_size=28, color=TEAL_C),
                     Tex(r"asymptotes $w=\theta_0 z$", font_size=28, color=GREY_B)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        leg.move_to([4.0, 1.3, 0])
        with self.say("Far from the waist the beam becomes a spherical wave, and its radius grows linearly, with the "
                      "divergence angle theta zero equals lambda over pi w zero. The product of waist and divergence "
                      "is fixed at lambda over pi: squeeze the waist, and the beam spreads faster. That is "
                      "diffraction again."):
            self.play(Write(top), run_time=2.5)
            self.play(Create(axis), FadeIn(bm), FadeIn(leg), run_time=1.5)
            self.play(s.animate.set_value(0.7), run_time=self.t_left(0.45))
            self.play(s.animate.set_value(1.6), run_time=self.t_left())
        ex = VGroup(Tex(r"HeNe, $\lambda=633$ nm, $w_0=0.5$ mm:", font_size=30),
                    Tex(r"$z_0=1.24$ m, \ $\theta_0=0.40$ mrad", font_size=30),
                    Tex(r"after 30 m: \ $w=1.2$ cm", font_size=30),
                    Tex(r"to the Moon ($3\times10^8$ m):", font_size=30, color=GREY_A),
                    Tex(r"$w_0=1$ cm $\Rightarrow$ $w\approx6$ km", font_size=30),
                    Tex(r"$w_0=1$ m \ $\Rightarrow$ $w\approx60$ m", font_size=30, color=YELLOW))
        ex.arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([4.0, -1.6, 0])
        ex[3].shift(DOWN * 0.15)
        ex[4:].shift(DOWN * 0.15)
        with self.say("Numbers: a helium-neon beam with a half-millimetre waist has a Rayleigh length of one point two "
                      "four metres and diverges by zero point four milliradians; thirty metres away it is one point "
                      "two centimetres wide. Aimed at the Moon, a one-centimetre waist arrives six kilometres wide, a "
                      "one-metre waist only sixty metres. To send a beam far, first make it wide."):
            for i in range(3):
                self.play(FadeIn(ex[i], shift=UP * 0.1), run_time=self.t_left(0.17))
            self.play(FadeIn(ex[3]), FadeIn(ex[4]), s.animate.set_value(0.8), run_time=self.t_left(0.45))
            self.play(FadeIn(ex[5]), s.animate.set_value(2.0), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def lens(self):
        top = MathTex(r"q_2=\frac{Aq_1+B}{Cq_1+D},\qquad \text{thin lens:}\ \ \frac{1}{q_2}=\frac{1}{q_1}-\frac{1}{f}",
                      font_size=40).to_edge(UP, buff=0.3)
        XL, yc, f, g, a, clamp = -1.5, -1.3, 2.0, 4.0, 0.25, 1.85
        z01 = ValueTracker(0.3)

        def wq(x, zr):
            ql = g + 1j * zr
            if x <= XL:
                q = ql + (x - XL)
            else:
                q = 1 / (1 / ql - 1 / f) + (x - XL)
            return min(clamp, a * np.sqrt(abs(q) ** 2 / q.imag))

        def bpos(zr):
            N = (f - g) ** 2 + zr ** 2
            return f * (1 - f * (f - g) / N)

        def z02(zr):
            return zr * f ** 2 / ((f - g) ** 2 + zr ** 2)

        def beam():
            zr = z01.get_value()
            xs = np.linspace(-6.6, 4.6, 281)
            upp = [np.array([x, yc + wq(x, zr), 0]) for x in xs]
            low = [np.array([x, yc - wq(x, zr), 0]) for x in xs]
            fill = Polygon(*upp, *low[::-1], stroke_width=0, fill_color=RED, fill_opacity=0.22)
            e1 = VMobject().set_points_as_corners(upp).set_stroke(RED_C, 3)
            e2 = VMobject().set_points_as_corners(low).set_stroke(RED_C, 3)
            b = bpos(zr)
            w2 = a * np.sqrt(z02(zr))
            foc = VGroup(Line([XL + b, yc - w2, 0], [XL + b, yc + w2, 0], color=YELLOW, stroke_width=4),
                         Dot([XL + b, yc, 0], radius=0.05, color=YELLOW))
            return VGroup(fill, e1, e2, foc)

        axis = DashedLine([-6.8, yc, 0], [4.8, yc, 0], color=GREY_C)
        lensm = DoubleArrow([XL, yc - 2.1, 0], [XL, yc + 2.1, 0], buff=0, color=BLUE_C, stroke_width=4, tip_length=0.2)
        Fp = DashedLine([XL + f, yc - 2.0, 0], [XL + f, yc + 1.9, 0], color=BLUE_C, stroke_width=2)
        geo = DashedLine([XL + 4.0, yc - 2.0, 0], [XL + 4.0, yc + 1.9, 0], color=GREY_B, stroke_width=2)
        labs = VGroup(MathTex("F'", font_size=30, color=BLUE_C).move_to([XL + f, yc - 2.3, 0]),
                      Tex("lens equation", font_size=26, color=GREY_B).move_to([XL + 4.0, yc - 2.3, 0]),
                      Tex(r"waist $w_{01}$", font_size=26).move_to([XL - g, yc - 2.3, 0]))
        bm = always_redraw(beam)
        gtx = MathTex(r"g=2f", font_size=30)
        rz, nz = readout(r"z_{01}=", 0.15, unit="f")
        rb, nb = readout(r"b=", bpos(0.3) / f, unit="f", color=YELLOW)
        col = VGroup(gtx, rz, rb).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([5.85, -0.6, 0])
        nz.add_updater(lambda m: m.set_value(z01.get_value() / f))
        nb.add_updater(lambda m: m.set_value(bpos(z01.get_value()) / f))
        with self.say("Lenses act on q just as ray matrices act on rays: q two equals A q one plus B, over C q one "
                      "plus D. For a thin lens, one over q two equals one over q one minus one over f. If the incoming "
                      "waist is tiny, you get back the lens equation. But a well-collimated beam is focused near the "
                      "focal point, not where the lens equation says."):
            self.play(Write(top), run_time=2.5)
            self.play(Create(axis), GrowFromCenter(lensm), FadeIn(bm), FadeIn(Fp), FadeIn(geo), FadeIn(labs),
                      FadeIn(col), run_time=2)
            self.wait(self.t_left(0.45))
            self.play(z01.animate.set_value(6.0), run_time=self.t_left(), rate_func=smooth)
        ex = VGroup(Tex(r"HeNe, $w_{01}=0.5$ mm, \ $g=30$ cm, \ $f=10$ cm: \ lens equation $b=15$ cm", font_size=30),
                    Tex(r"Gaussian beam: \ $b=10.1$ cm, \ $w_{02}=40\ \mu$m $\approx\lambda f/\pi w_{01}$",
                        font_size=30, color=YELLOW))
        ex.arrange(DOWN, buff=0.2).move_to([0, 1.5, 0])
        with self.say("Example: a helium-neon beam with a half-millimetre waist, thirty centimetres in front of a "
                      "ten-centimetre lens. The lens equation predicts fifteen centimetres. The ABCD law gives ten "
                      "point one centimetres, with a focal radius of forty micrometres, close to lambda f over pi w."):
            self.play(FadeIn(ex[0]), run_time=1)
            self.play(FadeIn(ex[1]), run_time=self.t_left(0.4))
            self.play(z01.animate.set_value(0.6), run_time=self.t_left(0.5))
            self.play(z01.animate.set_value(6.0), run_time=self.t_left())
        self.clear_all()


# ============================================================================== 17
class E3Ch17Polarisation(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c17"
    TITLE = "Polarisation and birefringence"

    def construct(self):
        self.intro("Polarisation und Doppelbrechung",
                   "Light's field has two transverse components. How they combine is the polarisation, and crystals "
                   "with two refractive indices turn one state into another without loss.")
        self.states()
        self.malus()
        self.ellipsoid()
        self.waveplate()
        self.outro([
            (r"relative phase $\epsilon$: $0,\pi$ linear; $\pm\pi/2$ with $E_{x0}=E_{y0}$ circular; else elliptical",
             "The relative phase decides: linear, circular or elliptical."),
            (r"Malus: $I=I(0)\cos^2\theta$; unpolarised light: $I_0/2$",
             "Malus: cosine squared, and unpolarised light loses half."),
            (r"$1/n_e^2(\theta)=\cos^2\theta/n_o^2+\sin^2\theta/n_\parallel^2$",
             "The extraordinary index depends on the angle to the optic axis."),
            (r"$\Delta\varphi=2\pi d\,(n_e-n_o)/\lambda$: $\lambda/4$ at $45^\circ$ gives circular, $\lambda/2$ turns by $2\alpha$",
             "Quarter-wave plate at forty-five degrees: circular. Half-wave plate: rotation by two alpha."),
        ])

    # --------------------------------------------------------------------------
    def states(self):
        C = np.array([-3.3, -0.4, 0])
        S = 2.0
        eps = ValueTracker(0.0)
        ay = ValueTracker(1.0)
        t = ValueTracker(0.0)
        axes = VGroup(Line(C + LEFT * 2.6, C + RIGHT * 2.6), Line(C + DOWN * 2.6, C + UP * 2.6)).set_stroke(GREY_C, 2)
        exl = MathTex("E_x", font_size=30).next_to(C + RIGHT * 2.6, DOWN, buff=0.1)
        eyl = MathTex("E_y", font_size=30).next_to(C + UP * 2.6, LEFT, buff=0.1)

        def tipf(p):
            return C + S * np.array([np.cos(p), ay.get_value() * np.cos(p - eps.get_value()), 0])

        ell = always_redraw(lambda: ParametricFunction(tipf, t_range=[0, TAU, 0.02], color=YELLOW, stroke_width=3))
        vec = always_redraw(lambda: arrow_or_dot(C, tipf(t.get_value()), EC, sw=5, tip=0.15))
        eq = VGroup(MathTex(r"E_x=E_{x0}\cos(kz-\omega t)", font_size=36),
                    MathTex(r"E_y=E_{y0}\cos(kz-\omega t+\epsilon)", font_size=36)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        eq.move_to([3.4, 2.3, 0])
        kinds = VGroup(Tex(r"$\epsilon=0,\pi$: linear", font_size=32),
                       Tex(r"$\epsilon=\pm\pi/2$, $E_{x0}=E_{y0}$: circular", font_size=32),
                       Tex(r"otherwise: elliptical", font_size=32)).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        kinds.move_to([3.3, -0.2, 0])
        with self.say("Write E x as E x zero cosine of k z minus omega t, and E y the same with an extra relative "
                      "phase epsilon. At a fixed point, the tip of the field traces an ellipse. Epsilon zero or pi "
                      "gives linear polarisation. Plus or minus pi over two, with equal amplitudes, gives circular. "
                      "Anything else is elliptical."):
            self.play(Create(axes), FadeIn(exl), FadeIn(eyl), Write(eq), run_time=2)
            self.add(ell, vec)
            self.play(t.animate.set_value(TAU), run_time=2, rate_func=linear)
            self.play(FadeIn(kinds[0]), t.animate.set_value(2 * TAU), run_time=2, rate_func=linear)
            self.play(eps.animate.set_value(PI / 2), t.animate.set_value(3.5 * TAU), run_time=2.5, rate_func=linear)
            self.play(FadeIn(kinds[1]), t.animate.set_value(4.5 * TAU), run_time=2, rate_func=linear)
            tl = self.t_left()
            self.play(eps.animate.set_value(PI / 4), ay.animate.set_value(0.6), FadeIn(kinds[2]),
                      t.animate.set_value(4.5 * TAU + 1.6 * tl), run_time=tl, rate_func=linear)
        self.clear_all()

        # linear = sum of two circular waves
        C = np.array([-3.0, -0.6, 0])
        r = 1.2
        t = ValueTracker(0.0)
        guide = Line(C + LEFT * 2 * r, C + RIGHT * 2 * r, color=GREY_D, stroke_width=2)
        circ = Circle(radius=r, color=GREY_D, stroke_width=1.5).move_to(C)

        def tip1():
            return C + r * np.array([np.cos(t.get_value()), np.sin(t.get_value()), 0])

        v1 = always_redraw(lambda: arrow_or_dot(C, tip1(), BLUE_C, sw=4, tip=0.25))
        v2 = always_redraw(lambda: arrow_or_dot(tip1(), tip1() + r * np.array([np.cos(t.get_value()), -np.sin(t.get_value()), 0]),
                                                GREEN_C, sw=4, tip=0.25))
        vs = always_redraw(lambda: arrow_or_dot(C, C + np.array([2 * r * np.cos(t.get_value()), 0, 0]), EC, sw=6, tip=0.15))
        dec = MathTex(r"E_0\begin{pmatrix}\cos\tau\\ \sin\tau\end{pmatrix}", r"+",
                      r"E_0\begin{pmatrix}\cos\tau\\ -\sin\tau\end{pmatrix}", r"=",
                      r"\begin{pmatrix}2E_0\cos\tau\\ 0\end{pmatrix}", font_size=34).move_to([3.1, 1.9, 0])
        dec[0].set_color(BLUE_C)
        dec[2].set_color(GREEN_C)
        dec[4].set_color(EC)
        notes = VGroup(Tex(r"photons: $L_z=\pm\hbar$ along $\mathbf k$, never $0$", font_size=30),
                       Tex(r"which one is ``right'': a convention ---", font_size=30, color=ORANGE),
                       Tex(r"always state the viewing direction", font_size=30, color=ORANGE)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        notes.move_to([3.4, -1.3, 0])
        with self.say("Read backwards, linear light is the sum of a right- and a left-circular wave of equal "
                      "amplitude, and circular photons carry angular momentum, plus or minus h bar along the beam. "
                      "Which one you call right-circular is a convention: always say from which side you look."):
            self.play(FadeIn(guide), FadeIn(circ), Write(dec), run_time=2)
            self.add(v1, v2, vs)
            self.play(t.animate.set_value(1.5 * TAU), run_time=self.t_left(0.45), rate_func=linear)
            self.play(FadeIn(notes[0]), t.animate.set_value(2.5 * TAU), run_time=self.t_left(0.4), rate_func=linear)
            tl = self.t_left()
            self.play(FadeIn(notes[1]), FadeIn(notes[2]), t.animate.set_value(2.5 * TAU + 1.3 * tl), run_time=tl, rate_func=linear)
        self.clear_all()

    # --------------------------------------------------------------------------
    def malus(self):
        P = np.array([-3.3, -0.4, 0])
        thv = ValueTracker(0.0)
        pol_axis = always_redraw(lambda: DashedLine(P - 2.4 * np.array([np.sin(thv.get_value()), np.cos(thv.get_value()), 0]),
                                                    P + 2.4 * np.array([np.sin(thv.get_value()), np.cos(thv.get_value()), 0]),
                                                    color=GREY_B))
        Ein = Arrow(P, P + UP * 2.0, buff=0, color=EC, stroke_width=5)
        proj = always_redraw(lambda: arrow_or_dot(P, P + 2.0 * np.cos(thv.get_value()) * np.array(
            [np.sin(thv.get_value()), np.cos(thv.get_value()), 0]), YELLOW, sw=6, tip=0.2))
        barax = Line([0.0, -2.6, 0], [0.0, 1.4, 0], color=GREY_C)
        bar = always_redraw(lambda: Rectangle(width=0.6, height=max(0.01, 3.8 * np.cos(thv.get_value()) ** 2),
                                              fill_color=YELLOW, fill_opacity=0.8, stroke_width=0).move_to([0.0, -2.6, 0], aligned_edge=DOWN))
        bl = MathTex("I", font_size=32).next_to(barax, UP, buff=0.1)
        thl = MathTex(r"\theta", font_size=30, color=GREY_B).move_to(P + np.array([0.45, 1.35, 0]))
        mal = MathTex(r"I(\theta)=I(0)\cos^2\theta", font_size=46).move_to([4.1, 2.2, 0])
        notes = VGroup(Tex("unpolarised light: $I_0/2$", font_size=32),
                       Tex(r"crossed polarisers: $0$", font_size=32),
                       Tex(r"third one at $\theta$ between them:", font_size=32),
                       MathTex(r"I=\frac{I_0}{2}\cos^2\theta\,\sin^2\theta=\frac{I_0}{8}\sin^22\theta", font_size=34))
        notes.arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([4.0, -0.5, 0])
        with self.say("A polariser projects the field onto its axis, so the transmitted intensity is I zero cosine "
                      "squared theta: Malus's law. Unpolarised light loses half. Crossed polarisers block everything, "
                      "but a third one at forty-five degrees between them passes an eighth, because each polariser "
                      "prepares a new state."):
            self.play(FadeIn(Ein), Create(pol_axis), FadeIn(proj), Create(barax), FadeIn(bar), FadeIn(bl), Write(mal), run_time=2)
            self.play(thv.animate.set_value(PI / 2), FadeIn(thl), run_time=3)
            self.play(FadeIn(notes[0]), thv.animate.set_value(PI / 4), run_time=self.t_left(0.25))
            self.play(FadeIn(notes[1]), run_time=self.t_left(0.25))
            self.play(FadeIn(notes[2]), FadeIn(notes[3]), thv.animate.set_value(PI / 2), run_time=self.t_left(0.5))
            self.play(thv.animate.set_value(PI / 4), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def ellipsoid(self):
        no, npar = 1.6584, 1.4864
        O = np.array([-3.4, -0.8, 0])
        K = 1.4
        th = ValueTracker(0.0)
        ne = lambda t: 1 / np.sqrt(np.cos(t) ** 2 / no ** 2 + np.sin(t) ** 2 / npar ** 2)
        oax = DashedLine(O + DOWN * 2.35, O + UP * 2.7, color=GREY_B, stroke_width=2)
        oaxl = Tex("optic axis", font_size=26, color=GREY_B).next_to(O + UP * 2.7, LEFT, buff=0.1)
        circ = DashedVMobject(Circle(radius=K * no, color=BLUE_C, stroke_width=2.5).move_to(O), num_dashes=60)
        ell = Ellipse(width=2 * K * no, height=2 * K * npar, color=YELLOW, stroke_width=3).move_to(O)
        kv = always_redraw(lambda: Arrow(O, O + 3.1 * np.array([np.sin(th.get_value()), np.cos(th.get_value()), 0]),
                                         buff=0, color=WHITE, stroke_width=4, max_tip_length_to_length_ratio=0.08))
        kl = always_redraw(lambda: MathTex(r"\mathbf k", font_size=32).move_to(
            O + 3.45 * np.array([np.sin(th.get_value()), np.cos(th.get_value()), 0])))
        dseg = always_redraw(lambda: Line(O, O + K * ne(th.get_value()) * np.array([np.cos(th.get_value()), -np.sin(th.get_value()), 0]),
                                          color=EC, stroke_width=6))
        dl = always_redraw(lambda: MathTex(r"n_e(\theta)", font_size=28, color=EC).move_to(
            O + (K * ne(th.get_value()) + 0.65) * np.array([np.cos(th.get_value()), -np.sin(th.get_value()), 0])))
        top = Tex(r"anisotropic crystal: $\mathbf D=\varepsilon_0\hat\varepsilon_r\mathbf E$, \ $\mathbf D\not\parallel\mathbf E$",
                  font_size=30).move_to([3.7, 3.2, 0])
        form = MathTex(r"\frac{1}{n_e^2(\theta)}=\frac{\cos^2\theta}{n_o^2}+\frac{\sin^2\theta}{n_\parallel^2}",
                       font_size=40).move_to([3.7, 1.9, 0])
        rt, nt = readout(r"\theta=", 0, decimals=0, unit=r"^\circ")
        rn, nn = readout(r"n_e(\theta)=", no, decimals=3, color=EC)
        VGroup(rt, rn).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([3.0, 0.45, 0])
        nt.add_updater(lambda m: m.set_value(np.degrees(th.get_value())))
        nn.add_updater(lambda m: m.set_value(ne(th.get_value())))
        leg = VGroup(Tex(r"o-wave ($\mathbf E\perp$ optic axis): $n_o$ always", font_size=28, color=BLUE_C),
                     Tex(r"e-wave: $n_e(\theta)$, its ray walks off", font_size=28, color=YELLOW),
                     Tex(r"calcite: $n_o=1.658$, $n_\parallel=1.486$ (negative)", font_size=28),
                     Tex(r"quartz: $n_e-n_o=+0.009$ (positive)", font_size=28)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        leg.move_to([3.7, -2.2, 0])
        with self.say("In an anisotropic crystal, D is not parallel to E, and the index depends on direction: "
                      "birefringence, Doppelbrechung. In a uniaxial crystal, the ordinary wave, with E perpendicular "
                      "to the optic axis, always sees n o. The extraordinary wave sees n e of theta, read off the index "
                      "ellipsoid: one over n e squared equals cosine squared theta over n o squared, plus sine squared "
                      "theta over n parallel squared."):
            self.play(FadeIn(top), Create(oax), FadeIn(oaxl), run_time=1.5)
            self.play(Create(circ), Create(ell), FadeIn(leg[0]), FadeIn(leg[1]), run_time=2)
            self.play(Write(form), FadeIn(kv), FadeIn(kl), FadeIn(dseg), FadeIn(dl), FadeIn(rt), FadeIn(rn), run_time=2)
            self.play(th.animate.set_value(PI / 2), run_time=self.t_left(), rate_func=smooth)
        with self.say("Along the optic axis there is no birefringence. Calcite is negative, n e smaller than n o, "
                      "and its extraordinary ray walks off sideways, which is why calcite shows two images. "
                      "Quartz is positive."):
            self.play(th.animate.set_value(0), FadeIn(leg[2]), run_time=self.t_left(0.5))
            self.play(th.animate.set_value(PI / 4), FadeIn(leg[3]), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def waveplate(self):
        top = MathTex(r"\Delta\varphi=\frac{2\pi d}{\lambda}\,(n_e-n_o)", font_size=44).to_edge(UP, buff=0.35)
        x0, x1, yb = -6.3, -2.3, -0.7
        slab = Rectangle(width=x1 - x0, height=3.4, fill_color=TEAL_E, fill_opacity=0.35, stroke_color=TEAL_C,
                         stroke_width=2).move_to([(x0 + x1) / 2, yb, 0])
        beam = Arrow([-6.9, yb, 0], [-1.6, yb, 0], buff=0, color=RED_C, stroke_width=4, max_tip_length_to_length_ratio=0.05)
        mid = DashedLine([(x0 + x1) / 2, yb - 1.7, 0], [(x0 + x1) / 2, yb + 1.7, 0], color=GREY_B, stroke_width=2)
        tl = VGroup(MathTex(r"\lambda/4", font_size=30).next_to([(x0 + x1) / 2, yb - 1.7, 0], DOWN, buff=0.15),
                    MathTex(r"\lambda/2", font_size=30).next_to([x1, yb - 1.7, 0], DOWN, buff=0.15),
                    Tex("crystal plate, optic axis in the surface", font_size=26, color=GREY_B).next_to(slab, UP, buff=0.15))
        p = ValueTracker(0.0)          # depth in units of a quarter-wave thickness
        al = ValueTracker(PI / 4)      # input polarisation angle to the plate axis (here: x)
        depth = always_redraw(lambda: Line([x0 + 2 * p.get_value(), yb - 1.7, 0], [x0 + 2 * p.get_value(), yb + 1.7, 0],
                                           color=YELLOW, stroke_width=4))
        C = np.array([3.4, -0.9, 0])
        S = 1.9
        tt = ValueTracker(0.0)
        ax = VGroup(Line(C + LEFT * 2.4, C + RIGHT * 2.4), Line(C + DOWN * 2.4, C + UP * 2.4)).set_stroke(GREY_C, 2)
        axl = VGroup(MathTex("n_o", font_size=28, color=GREY_B).next_to(C + RIGHT * 2.4, DOWN, buff=0.1),
                     Tex(r"optic axis, $n_e$", font_size=26, color=GREY_B).next_to(C + UP * 2.4, RIGHT, buff=0.1))

        def tipf(s):
            a, e = al.get_value(), PI / 2 * p.get_value()
            return C + S * np.array([np.cos(a) * np.cos(s), np.sin(a) * np.cos(s - e), 0])

        inp = always_redraw(lambda: DashedLine(C - S * np.array([np.cos(al.get_value()), np.sin(al.get_value()), 0]),
                                               C + S * np.array([np.cos(al.get_value()), np.sin(al.get_value()), 0]),
                                               color=GREY_B, stroke_width=2))
        ell = always_redraw(lambda: ParametricFunction(tipf, t_range=[0, TAU, 0.02], color=YELLOW, stroke_width=3))
        vec = always_redraw(lambda: arrow_or_dot(C, tipf(tt.get_value()), EC, sw=5, tip=0.15))
        rp, npv = readout(r"\Delta\varphi/\pi=", 0.0)
        rp.move_to([-4.3, -3.25, 0])
        npv.add_updater(lambda m: m.set_value(p.get_value() / 2))
        st = VGroup(Tex("linear", font_size=30), Tex("circular", font_size=30, color=YELLOW),
                    Tex(r"linear, mirrored at the axis", font_size=30, color=YELLOW))
        for m in st:
            m.move_to([3.4, 2.15, 0])
        with self.say("A wave plate is a crystal slice with the optic axis in its surface. It delays one component by "
                      "delta phi equals two pi d over lambda, times n e minus n o, and leaves the amplitudes alone. "
                      "Send in linear light at forty-five degrees to the axis. After a quarter-wave of delay the light "
                      "is circular."):
            self.play(Write(top), FadeIn(slab), FadeIn(beam), FadeIn(mid), FadeIn(tl), run_time=2.5)
            self.add(depth)
            self.play(Create(ax), FadeIn(axl), FadeIn(inp), FadeIn(rp), FadeIn(st[0]), run_time=1)
            self.add(ell, vec)
            self.play(tt.animate.set_value(2 * TAU), run_time=self.t_left(0.35), rate_func=linear)
            tl_ = self.t_left()
            self.play(p.animate.set_value(1.0), tt.animate.set_value(2 * TAU + 2.2 * tl_), Transform(st[0], st[1]),
                      run_time=tl_, rate_func=linear)
        with self.say("After half a wave it is linear again, mirrored at the axis: a half-wave plate turned by alpha "
                      "turns the polarisation by two alpha. In quartz, a quarter-wave plate for sodium light is just "
                      "sixteen micrometres thick."):
            t0 = tt.get_value()
            tl_ = self.t_left(0.4)
            self.play(p.animate.set_value(2.0), tt.animate.set_value(t0 + 2.2 * tl_), Transform(st[0], st[2]),
                      run_time=tl_, rate_func=linear)
            ex = Tex(r"quartz, 589 nm: $d_{\lambda/4}=16\ \mu$m, \ $d_{\lambda/2}=32\ \mu$m", font_size=30)
            ex.move_to([3.4, -3.6, 0])
            t0 = tt.get_value()
            tl_ = self.t_left(0.5)
            self.play(al.animate.set_value(PI / 9), tt.animate.set_value(t0 + 2.2 * tl_), run_time=tl_, rate_func=linear)
            t0 = tt.get_value()
            tl_ = self.t_left()
            self.play(FadeIn(ex), tt.animate.set_value(t0 + 2.2 * tl_), run_time=tl_, rate_func=linear)
        self.clear_all()


# ============================================================================== 18
class E3Ch18NonlinearOptics(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c18"
    TITLE = "Nonlinear optics"

    def construct(self):
        self.intro("Nichtlineare Optik",
                   "At laser intensities, matter stops responding linearly. Light then makes new colours, like the "
                   "green of a laser pointer, and changes its own refractive index.")
        self.harmonics()
        self.pulses()
        self.phase_matching()
        self.kerr()
        self.outro([
            (r"$\chi^{(2)}$: $0$ and $2\omega$; \ $\chi^{(3)}$: $\omega$ and $3\omega$; \ $\chi^{(2)}=0$ with inversion symmetry",
             "Chi two gives zero and two omega, chi three gives omega and three omega."),
            (r"phase matching: $k_1+k_2=k_3$; doubling: $n(\omega)=n(2\omega)$ via birefringence",
             "Phase matching is photon momentum conservation, achieved with birefringence."),
            (r"Kerr: $n=n_0+n_2I$ $\Rightarrow$ self-focusing, self-phase modulation",
             "The Kerr effect, n zero plus n two I, gives self-focusing and self-phase modulation."),
        ])

    # --------------------------------------------------------------------------
    def harmonics(self):
        top = MathTex(r"P=\varepsilon_0\big(\chi^{(1)}E+\chi^{(2)}E^2+\chi^{(3)}E^3+\dots\big)", font_size=42)
        top.to_edge(UP, buff=0.35)
        c2 = ValueTracker(0.0)
        c3 = ValueTracker(0.0)
        axE = Axes(x_range=[0, 4 * PI, PI], y_range=[-1.2, 1.2, 1], x_length=6.0, y_length=1.5,
                   axis_config={"include_ticks": False}).move_to([-3.1, 1.3, 0])
        axP = Axes(x_range=[0, 4 * PI, PI], y_range=[-1.6, 2.2, 1], x_length=6.0, y_length=2.7,
                   axis_config={"include_ticks": False}).move_to([-3.1, -1.65, 0])
        El = MathTex("E(t)", font_size=30).next_to(axE, LEFT, buff=0.1)
        Pl = MathTex("P(t)", font_size=30).next_to(axP, LEFT, buff=0.1)
        Ec = axE.plot(np.cos, x_range=[0, 4 * PI, 0.03], color=RED_C, stroke_width=3)
        Pc = always_redraw(lambda: axP.plot(
            lambda x: np.cos(x) + c2.get_value() * np.cos(x) ** 2 + c3.get_value() * np.cos(x) ** 3,
            x_range=[0, 4 * PI, 0.03], color=YELLOW, stroke_width=3))
        axS = Axes(x_range=[0, 3.6, 1], y_range=[0, 1.4, 0.5], x_length=5.2, y_length=2.6,
                   axis_config={"include_ticks": False}).move_to([3.7, 0.6, 0])
        Sl = Tex("spectrum of $P$", font_size=28).next_to(axS, UP, buff=0.1)
        fl = VGroup(*[MathTex(s, font_size=30).next_to(axS.c2p(i, 0), DOWN, buff=0.12)
                      for i, s in enumerate(["0", r"\omega", r"2\omega", r"3\omega"])])
        cols = [GREEN_C, RED_C, BLUE_C, PURPLE_B]

        def bars():
            a2, a3 = c2.get_value(), c3.get_value()
            hs = [a2 / 2, 1 + 0.75 * a3, a2 / 2, a3 / 4]
            g = VGroup()
            for i, h in enumerate(hs):
                if True:
                    g.add(Rectangle(width=0.32, height=max(0.01, h * axS.y_length / 1.4), fill_color=cols[i], fill_opacity=0.85,
                                    stroke_width=0).move_to(axS.c2p(i, 0), aligned_edge=DOWN))
            return g

        br = always_redraw(bars)
        ex2 = MathTex(r"\cos^2\omega t=\tfrac12\,(1+\cos2\omega t)", font_size=32).move_to([3.7, -1.55, 0])
        ex3 = MathTex(r"\cos^3\omega t=\tfrac14\,(3\cos\omega t+\cos3\omega t)", font_size=32).next_to(ex2, DOWN, buff=0.3)
        inv = Tex(r"inversion symmetry (glass, gases): $\chi^{(2)}=0$", font_size=30, color=ORANGE).move_to([3.4, -3.4, 0])
        with self.say("In the oscillator model of chapter five, electrons sit in a parabolic potential, and the "
                      "polarisation follows the field linearly. A strong field drives them into the anharmonic part, "
                      "and the polarisation picks up higher powers: P equals epsilon zero, times chi one E plus chi two "
                      "E squared plus chi three E cubed."):
            self.play(Write(top), run_time=2.5)
            self.play(Create(axE), Create(axP), FadeIn(El), FadeIn(Pl), Create(Ec), run_time=1.5)
            self.add(Pc)
            self.play(Create(axS), FadeIn(Sl), FadeIn(fl), FadeIn(br), run_time=1)
            self.play(c2.animate.set_value(0.6), run_time=self.t_left(), rate_func=smooth)
        with self.say("Square a cosine and you get a constant and a cosine at twice the frequency: chi two makes the "
                      "second harmonic. Chi three makes the third harmonic, plus a term at omega itself. With two "
                      "input waves you also get sum and difference frequencies. In media with inversion symmetry, "
                      "like glass, chi two vanishes."):
            self.play(Write(ex2), Indicate(fl[2]), run_time=self.t_left(0.25))
            self.play(Write(ex3), c3.animate.set_value(0.4), run_time=self.t_left(0.4))
            self.wait(self.t_left(0.4))
            self.play(FadeIn(inv), c2.animate.set_value(0.0), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def pulses(self):
        top = MathTex(r"I_\text{peak}=\frac{T}{\tau}\,\langle I\rangle", font_size=46).move_to([3.6, 2.6, 0])
        ax = Axes(x_range=[0, 3, 1], y_range=[0, 3.2, 1], x_length=6.4, y_length=4.4,
                  axis_config={"include_ticks": False}).move_to([-3.4, -0.6, 0])
        tl = MathTex("t", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1)
        Il = MathTex("I", font_size=30).next_to(ax.y_axis, UP, buff=0.1)
        avg = 0.35
        d = ValueTracker(1.0)

        def train():
            dv = d.get_value()
            h = avg / dv
            g = VGroup()
            for n in range(3):
                hh = min(h, 3.1)
                g.add(Polygon(ax.c2p(n + 0.5 - dv / 2, 0), ax.c2p(n + 0.5 - dv / 2, hh), ax.c2p(n + 0.5 + dv / 2, hh),
                              ax.c2p(n + 0.5 + dv / 2, 0), stroke_color=YELLOW, stroke_width=2, fill_color=YELLOW,
                              fill_opacity=0.6))
            return g

        tr = always_redraw(train)
        mean = DashedLine(ax.c2p(0, avg), ax.c2p(3, avg), color=GREY_B, stroke_width=2)
        meanl = MathTex(r"\langle I\rangle", font_size=28, color=GREY_B).next_to(ax.c2p(3, avg), RIGHT, buff=0.1)
        Tb = BraceBetweenPoints(ax.c2p(0.5, -0.05), ax.c2p(1.5, -0.05), DOWN, buff=0.05)
        Tbl = MathTex("T", font_size=28).next_to(Tb, DOWN, buff=0.05)
        rr, nr = readout(r"T/\tau=", 1.0, decimals=1)
        rr.next_to(top, DOWN, buff=0.4)
        nr.add_updater(lambda m: m.set_value(1 / d.get_value()))
        ex = VGroup(Tex(r"0.5 W, 80 MHz, $\tau=50$ fs, $w_0=5\ \mu$m:", font_size=30),
                    Tex(r"$T/\tau=2.5\times10^5$", font_size=30),
                    Tex(r"$I_\text{peak}\approx3\times10^{11}$ W/cm$^2$", font_size=30, color=YELLOW),
                    Tex(r"$E_0\approx1.5\times10^9$ V/m", font_size=30)).arrange(DOWN, aligned_edge=LEFT, buff=0.22)
        ex.move_to([3.6, -1.4, 0])
        with self.say("These terms matter only as the field approaches atomic field strengths, so you need short "
                      "pulses. The peak intensity is the mean intensity times T over tau, the pulse period over the "
                      "pulse duration. A femtosecond oscillator with half a watt, eighty megahertz and fifty "
                      "femtoseconds, focused to a five micrometre waist, reaches three times ten to the eleven watts "
                      "per square centimetre."):
            self.play(Create(ax), FadeIn(tl), FadeIn(Il), FadeIn(tr), Create(mean), FadeIn(meanl), FadeIn(Tb), FadeIn(Tbl), run_time=1.5)
            self.play(Write(top), FadeIn(rr), run_time=1.5)
            self.play(d.animate.set_value(0.11), run_time=self.t_left(0.4), rate_func=smooth)
            for m in ex:
                self.play(FadeIn(m, shift=UP * 0.1), run_time=self.t_left(0.25))
        self.clear_all()

    # --------------------------------------------------------------------------
    def phase_matching(self):
        top = MathTex(r"\Delta k=k_1+k_2-k_3=0", r"\qquad\text{doubling: } n(\omega)=n(2\omega)", font_size=40)
        top.to_edge(UP, buff=0.35)
        L = ValueTracker(0.0)          # crystal length in units of the coherence length L_c
        nps = 12                        # slices per L_c
        ell = 0.13
        S1 = np.array([-6.4, 1.2, 0])
        S2 = np.array([-5.6, -2.2, 0])

        def chain(start, dk):
            n = L.get_value() * nps
            pts = [start]
            ang = 0.0
            p = start.copy()
            full = int(np.floor(n))
            for i in range(full + 1):
                frac = 1.0 if i < full else n - full
                if frac <= 1e-6:
                    break
                p = p + ell * frac * np.array([np.cos(ang), np.sin(ang), 0])
                pts.append(p)
                ang += dk
            g = VGroup()
            if len(pts) > 1:
                g.add(VMobject().set_points_as_corners(pts).set_stroke(BLUE_C, 3))
            g.add(arrow_or_dot(start, pts[-1], YELLOW, sw=4, tip=0.12))
            return g

        ch1 = always_redraw(lambda: chain(S1, 0.0))
        ch2 = always_redraw(lambda: chain(S2, PI / nps))
        lab1 = Tex(r"$\Delta k=0$: contributions add up", font_size=28, color=GREEN_C).move_to([-4.2, 2.0, 0])
        lab2 = Tex(r"$\Delta k\neq0$: they curl up", font_size=28, color=ORANGE).move_to([-4.2, -0.4, 0])
        ax = Axes(x_range=[0, 2, 1], y_range=[0, 4.2, 1], x_length=5.2, y_length=4.2,
                  axis_config={"include_ticks": False}).move_to([3.7, -0.9, 0])
        xl = MathTex(r"L/L_c", font_size=28).next_to(ax.c2p(2, 0), DOWN, buff=0.15)
        yl = MathTex(r"I(2\omega)", font_size=28).next_to(ax.c2p(0, 4.2), UP, buff=0.1)
        m1 = always_redraw(lambda: ax.plot(lambda x: x ** 2, x_range=[0, max(L.get_value(), 0.01), 0.01],
                                           color=GREEN_C, stroke_width=3))
        m2 = always_redraw(lambda: ax.plot(lambda x: (np.sin(PI * x / 2) / (PI / 2)) ** 2,
                                           x_range=[0, max(L.get_value(), 0.01), 0.01], color=ORANGE, stroke_width=3))
        lc = Tex(r"$L_c=\pi/|\Delta k|\approx13\ \mu$m", font_size=28, color=ORANGE)
        lc.move_to(ax.c2p(1.15, 0.7), aligned_edge=LEFT)
        with self.say("Making the polarisation is not enough: the harmonic generated in each slice of the crystal must "
                      "add in phase with what came before. That requires k one plus k two equals k three, photon "
                      "momentum conservation; for doubling, n of omega equals n of two omega. Otherwise the slices "
                      "cancel, and the signal never exceeds what one coherence length makes, in the lesson's example "
                      "about thirteen micrometres."):
            self.play(Write(top), run_time=2.5)
            self.play(FadeIn(lab1), FadeIn(lab2), Create(ax), FadeIn(xl), FadeIn(yl), run_time=1)
            self.add(ch1, ch2, m1, m2)
            self.play(L.animate.set_value(2.0), run_time=self.t_left(0.8), rate_func=linear)
            self.play(FadeIn(lc), run_time=self.t_left())
        self.clear_all()

        # birefringent phase matching: index surfaces (radial scale stretched)
        no1, no2, ne2 = 1.6551, 1.6749, 1.5555
        O = np.array([-3.0, -3.0, 0])
        rad = lambda n: 0.3 + 20 * (n - 1.55)
        ne2t = lambda t: 1 / np.sqrt(np.cos(t) ** 2 / no2 ** 2 + np.sin(t) ** 2 / ne2 ** 2)
        polar = lambda f, col, sw=3: ParametricFunction(
            lambda t: O + rad(f(t)) * np.array([np.sin(t), np.cos(t), 0]), t_range=[-PI / 2, PI / 2, 0.01],
            color=col, stroke_width=sw)
        c1 = polar(lambda t: no1, RED_C)
        c2 = DashedVMobject(polar(lambda t: no2, BLUE_B, 2), num_dashes=50)
        c3 = polar(ne2t, BLUE_C)
        base = Line(O + LEFT * 3.2, O + RIGHT * 3.2, color=GREY_C, stroke_width=2)
        oax = DashedLine(O, O + UP * 3.3, color=GREY_B, stroke_width=2)
        oaxl = Tex("optic axis", font_size=26, color=GREY_B).next_to(O + UP * 3.3, UP, buff=0.08)
        thpm = np.arcsin(np.sqrt((no1 ** -2 - no2 ** -2) / (ne2 ** -2 - no2 ** -2)))
        th = ValueTracker(0.0)
        kv = always_redraw(lambda: Arrow(O, O + 3.0 * np.array([np.sin(th.get_value()), np.cos(th.get_value()), 0]),
                                         buff=0, color=WHITE, stroke_width=4, max_tip_length_to_length_ratio=0.08))
        hit = Dot(O + rad(no1) * np.array([np.sin(thpm), np.cos(thpm), 0]), color=YELLOW, radius=0.08)
        leg = VGroup(Tex(r"$n_o(\omega)$, fundamental (o-wave)", font_size=28, color=RED_C),
                     Tex(r"$n_o(2\omega)$", font_size=28, color=BLUE_B),
                     Tex(r"$n_e(2\omega,\theta)$, harmonic (e-wave)", font_size=28, color=BLUE_C),
                     Tex(r"radial scale stretched", font_size=24, color=GREY_B)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        leg.move_to([3.9, 1.6, 0])
        cond = MathTex(r"n_e(2\omega,\theta)=n_o(\omega)", font_size=40).move_to([3.7, -0.6, 0])
        bbo = Tex(r"BBO, $1064\to532$ nm: \ $\theta=22.9^\circ$", font_size=32, color=YELLOW).move_to([3.7, -1.6, 0])
        thr, thn = readout(r"\theta=", 0, decimals=1, unit=r"^\circ")
        thr.move_to([3.7, -2.6, 0])
        thn.add_updater(lambda m: m.set_value(np.degrees(th.get_value())))
        with self.say("Normal dispersion forbids equal indices. The way out is birefringence: send the fundamental as "
                      "an ordinary wave, and let the harmonic travel as an extraordinary wave, at the angle where n e "
                      "of two omega equals n o of omega. For doubling ten sixty-four nanometres in beta barium borate, "
                      "that angle is twenty-three degrees."):
            self.play(Create(base), Create(oax), FadeIn(oaxl), Create(c1), Create(c2), FadeIn(leg[0]), FadeIn(leg[1]),
                      FadeIn(leg[3]), run_time=2)
            self.play(Create(c3), FadeIn(leg[2]), FadeIn(kv), FadeIn(thr), run_time=1.5)
            self.play(Write(cond), th.animate.set_value(PI / 2 * 0.8), run_time=self.t_left(0.45))
            self.play(th.animate.set_value(thpm), FadeIn(hit), run_time=self.t_left(0.6))
            self.play(FadeIn(bbo), Flash(hit, color=YELLOW), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def kerr(self):
        top = MathTex(r"n(I)=n_0+n_2I,\qquad n_2=\frac{3\chi^{(3)}}{4\varepsilon_0cn_0^2}", font_size=40).to_edge(UP, buff=0.35)
        ax = Axes(x_range=[-3, 3, 1], y_range=[-1.2, 1.2, 1], x_length=11.0, y_length=3.2,
                  axis_config={"include_ticks": False}).move_to([0, -1.2, 0])
        tl = MathTex("t", font_size=30).next_to(ax.x_axis, RIGHT, buff=0.1)
        kap = ValueTracker(0.0)
        I = lambda t: np.exp(-t ** 2)
        env = VGroup(ax.plot(lambda t: np.sqrt(I(t)), x_range=[-3, 3, 0.02], color=GREY_B, stroke_width=2),
                     ax.plot(lambda t: -np.sqrt(I(t)), x_range=[-3, 3, 0.02], color=GREY_B, stroke_width=2))
        car = always_redraw(lambda: ax.plot(lambda t: np.sqrt(I(t)) * np.cos(14 * t - kap.get_value() * I(t)),
                                            x_range=[-3, 3, 0.005], color=YELLOW, stroke_width=2.5))
        lo = Tex(r"rising edge: lower $\omega$", font_size=30, color=RED_C).move_to(ax.c2p(-1.9, 1.45))
        hi = Tex(r"falling edge: higher $\omega$", font_size=30, color=BLUE_C).move_to(ax.c2p(1.9, 1.45))
        spm = MathTex(r"\omega_\text{inst}=\omega-\frac{\omega}{c}\,n_2\,x\,\frac{\mathrm dI}{\mathrm dt}", font_size=36).move_to([0, 1.6, 0])
        sf = Tex(r"beam brightest on its axis $\Rightarrow$ $n$ highest there: a Kerr lens (self-focusing)",
                 font_size=30, color=GREY_A).move_to([0, -3.55, 0])
        with self.say("Chi three also changes the index at the original frequency: n equals n zero plus n two I, the "
                      "optical Kerr effect. A beam is brightest on its axis, so it writes itself a converging lens: "
                      "self-focusing."):
            self.play(Write(top), run_time=2.5)
            self.play(Create(ax), FadeIn(tl), Create(env), run_time=1)
            self.add(car)
            self.play(FadeIn(sf), run_time=self.t_left())
        with self.say("And a pulse whose intensity changes in time modulates its own phase. Self-phase modulation "
                      "creates lower frequencies on the rising edge and higher ones on the falling edge."):
            self.play(Write(spm), run_time=2)
            self.play(kap.animate.set_value(9.0), FadeIn(lo), FadeIn(hi), run_time=self.t_left(), rate_func=smooth)
        self.wait(0.5)
        self.clear_all()


# ============================================================================== 19
class E3Ch19QuantumLight(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c19"
    TITLE = "Quantum phenomena of light"

    def construct(self):
        self.intro("Quantenphänomene",
                   "Light propagates as a wave but exchanges energy and momentum in quanta. Three experiments prove "
                   "it: the photoelectric effect, the X-ray tube and the Compton effect.")
        self.photoeffect()
        self.xrays()
        self.compton()
        self.outro([
            (r"$E_\text{kin,max}=h\nu-W_A$, \ $hc=1240$ eV nm; intensity changes only the current",
             "The fastest electrons have h nu minus the work function; intensity changes only the current."),
            (r"$p=h/\lambda=\hbar k$; \ X-ray limit $\lambda_g=hc/eU_B$",
             "The photon momentum is h over lambda, and the X-ray cut-off is h c over e U B."),
            (r"Compton: $\lambda_2-\lambda_1=\frac{h}{m_ec}(1-\cos\Theta)$, \ $\frac{h}{m_ec}=2.43$ pm",
             "Compton: the shift is two point four three picometres times one minus cosine theta."),
        ])

    # --------------------------------------------------------------------------
    def photoeffect(self):
        top = MathTex(r"E_\text{kin,max}=h\nu-W_A,\qquad hc=1240\ \text{eV\,nm}", font_size=42).to_edge(UP, buff=0.35)
        h = 4.1357e-15 * 1e14   # eV per 10^14 Hz
        WA = 2.3
        sc = 0.8                 # screen units per eV
        yF = -2.7
        metal = Rectangle(width=2.0, height=1.0, fill_color=GREY_D, fill_opacity=1, stroke_width=0).move_to([-5.6, yF - 0.5, 0])
        fermi = Line([-6.6, yF, 0], [-4.6, yF, 0], color=GREY_A, stroke_width=3)
        vac = DashedLine([-6.6, yF + sc * WA, 0], [-1.6, yF + sc * WA, 0], color=GREY_B, stroke_width=2)
        vacl = Tex("vacuum level", font_size=24, color=GREY_B).next_to([-1.6, yF + sc * WA, 0], DOWN, buff=0.1).shift(LEFT * 0.75)
        wab = DoubleArrow([-6.85, yF, 0], [-6.85, yF + sc * WA, 0], buff=0, color=GREY_B, stroke_width=2, tip_length=0.15)
        wal = MathTex("W_A", font_size=28, color=GREY_B).next_to(wab, RIGHT, buff=0.05).shift(UP * 0.3)
        nu = ValueTracker(4.5)

        def jump():
            E = h * nu.get_value()
            x = -4.0
            g = VGroup(Arrow([x, yF, 0], [x, yF + sc * E, 0], buff=0, color=YELLOW, stroke_width=5,
                             max_tip_length_to_length_ratio=0.12))
            g.add(photon([-6.2, yF + sc * E + 0.5, 0], [x - 0.15, yF + 0.2, 0], color=wl_color(min(700, 2998 / nu.get_value())), waves=5, amp=0.08))
            if E > WA:
                g.add(Line([x + 0.25, yF + sc * WA, 0], [x + 0.25, yF + sc * E, 0], color=GREEN_C, stroke_width=8))
                g.add(MathTex(r"E_\text{kin}", font_size=28, color=GREEN_C).next_to([x + 0.3, yF + sc * (WA + E) / 2, 0], RIGHT, buff=0.1))
            return g

        jp = always_redraw(jump)
        hvl = always_redraw(lambda: MathTex(r"h\nu", font_size=28, color=YELLOW).next_to(
            [-4.0, yF + sc * min(h * nu.get_value(), WA) / 2, 0], RIGHT, buff=0.15))
        ax = Axes(x_range=[0, 10, 2], y_range=[-3.2, 2.2, 1], x_length=6.2, y_length=4.6,
                  axis_config={"include_ticks": False}).move_to([3.6, -0.75, 0])
        xl = MathTex(r"\nu\ (10^{14}\,\text{Hz})", font_size=26).next_to(ax.c2p(10, 0), DOWN, buff=0.2).shift(LEFT * 0.6)
        yl = MathTex(r"eU_g\ (\text{eV})", font_size=26).next_to(ax.c2p(0, 2.2), RIGHT, buff=0.15)
        nug = WA / h
        lK = ax.plot(lambda v: h * v - WA, x_range=[nug, 10], color=YELLOW, stroke_width=3)
        lKd = DashedLine(ax.c2p(0, -WA), ax.c2p(nug, 0), color=YELLOW, stroke_width=2)
        W2 = 3.0
        lO = ax.plot(lambda v: h * v - W2, x_range=[W2 / h, 10], color=TEAL_C, stroke_width=3)
        lOd = DashedLine(ax.c2p(0, -W2), ax.c2p(W2 / h, 0), color=TEAL_C, stroke_width=2)
        pts = VGroup(Dot(ax.c2p(8.21, 1.10), color=WHITE, radius=0.06), Dot(ax.c2p(6.88, 0.55), color=WHITE, radius=0.06))
        labs = VGroup(Tex("slope $h$", font_size=28).move_to(ax.c2p(7.4, 1.65)),
                      MathTex(r"-W_A", font_size=28, color=YELLOW).next_to(ax.c2p(0, -WA), LEFT, buff=0.15),
                      MathTex(r"\nu_g", font_size=28, color=YELLOW).next_to(ax.c2p(nug, 0), UP, buff=0.12).shift(LEFT * 0.15),
                      Tex("other metal: parallel", font_size=26, color=TEAL_C).move_to(ax.c2p(7.3, -1.3)))
        mdot = always_redraw(lambda: Dot(ax.c2p(nu.get_value(), max(0.0, h * nu.get_value() - WA)), color=RED_C, radius=0.08))
        with self.say("Light falling on a metal knocks out electrons: the photoelectric effect, Photoeffekt. The wave "
                      "picture fails. The electron energy does not depend on the intensity, and below a threshold "
                      "frequency nothing comes out, however bright the light. Einstein: light comes in photons of "
                      "energy h nu, and each photon frees one electron, which pays the work function W A. So E kin max "
                      "equals h nu minus W A."):
            self.play(FadeIn(metal), Create(fermi), Create(vac), FadeIn(vacl), FadeIn(wab), FadeIn(wal), run_time=1.5)
            self.add(jp, hvl)
            self.play(nu.animate.set_value(5.2), run_time=self.t_left(0.3))
            self.play(Write(top), run_time=2)
            self.play(nu.animate.set_value(8.5), run_time=self.t_left(0.5))
            self.play(nu.animate.set_value(6.5), run_time=self.t_left())
        with self.say("Millikan stopped the electrons with a retarding voltage. Plot e U g against nu: a straight line "
                      "whose slope is h for every metal, whose zero crossing is the threshold frequency, and whose "
                      "intercept is minus W A."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=1)
            self.add(mdot)
            self.play(Create(lK), FadeIn(pts), FadeIn(labs[0]), nu.animate.set_value(9.5), run_time=self.t_left(0.35))
            self.play(Create(lKd), FadeIn(labs[1]), FadeIn(labs[2]), nu.animate.set_value(4.0), run_time=self.t_left(0.5))
            self.play(Create(lO), Create(lOd), FadeIn(labs[3]), nu.animate.set_value(7.4), run_time=self.t_left())
        ex = VGroup(Tex(r"potassium, $W_A=2.3$ eV, $\lambda=405$ nm:", font_size=30),
                    Tex(r"$h\nu=3.06$ eV $\Rightarrow$ $E_\text{kin,max}=0.76$ eV", font_size=30, color=YELLOW),
                    Tex(r"more intensity: more current, same $E_\text{kin}$", font_size=30, color=ORANGE))
        ex.arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([-0.6, 2.75, 0])
        with self.say("Example: potassium, with W A two point three electron volts, under violet light of four hundred "
                      "and five nanometres. Each photon carries three point oh six electron volts, so the fastest "
                      "electrons have zero point seven six. More intensity only means more current."):
            self.play(FadeOut(top), FadeIn(ex[0]), nu.animate.set_value(2998 / 405 / 1.0), run_time=self.t_left(0.35))
            self.play(FadeIn(ex[1]), run_time=self.t_left(0.5))
            self.play(FadeIn(ex[2]), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def xrays(self):
        mom = MathTex(r"E=pc\ \Rightarrow\ p=\frac{h}{\lambda}=\hbar k,\qquad \lambda_\text{dB}=\frac{h}{p}", font_size=40)
        mom.to_edge(UP, buff=0.35)
        lg_f = MathTex(r"\lambda_g=\frac{hc}{eU_B}=\frac{1240\ \text{pm}}{U_B/\text{kV}}", font_size=38).move_to([4.3, 1.3, 0])
        ax = Axes(x_range=[0, 120, 20], y_range=[0, 1.65, 0.5], x_length=7.6, y_length=4.2,
                  axis_config={"include_ticks": False}).move_to([-2.6, -1.2, 0])
        xl = MathTex(r"\lambda\ (\text{pm})", font_size=28).next_to(ax.c2p(120, 0), DOWN, buff=0.15).shift(LEFT * 0.4)
        yl = MathTex(r"I(\lambda)", font_size=28).next_to(ax.c2p(0, 1.65), RIGHT, buff=0.15)
        U = ValueTracker(25.0)
        K = 0.8 / (1 / (4 * (1239.84 / 50) ** 2))

        def spec(lam, Uk):
            lg = 1239.84 / Uk
            c = K * (lam / lg - 1) / lam ** 2 if lam > lg else 0.0
            c += 0.7 * np.exp(-((lam - 71.1) / 0.7) ** 2) + 0.35 * np.exp(-((lam - 63.2) / 0.7) ** 2)
            return c

        sp = always_redraw(lambda: ax.plot(lambda l: spec(l, U.get_value()), x_range=[1, 120, 0.1],
                                           color=BLUE_C, stroke_width=3))
        lgl = always_redraw(lambda: VGroup(
            DashedLine(ax.c2p(1239.84 / U.get_value(), 0), ax.c2p(1239.84 / U.get_value(), 1.0), color=YELLOW, stroke_width=2),
            MathTex(r"\lambda_g", font_size=28, color=YELLOW).next_to(ax.c2p(1239.84 / U.get_value(), 1.0), UP, buff=0.08)))
        kl = VGroup(MathTex(r"K_\alpha", font_size=28, color=RED_C).move_to(ax.c2p(78, 1.5)),
                    MathTex(r"K_\beta", font_size=28, color=RED_C).move_to(ax.c2p(58.5, 1.35)))
        ru, nU = readout(r"U_B=", 25, decimals=0, unit=r"\text{kV}")
        rl, nL = readout(r"\lambda_g=", 1239.84 / 25, decimals=1, unit=r"\text{pm}", color=YELLOW)
        VGroup(ru, rl).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([4.3, -0.3, 0])
        nU.add_updater(lambda m: m.set_value(U.get_value()))
        nL.add_updater(lambda m: m.set_value(1239.84 / U.get_value()))
        notes = VGroup(Tex("continuum: bremsstrahlung", font_size=28, color=BLUE_C),
                       Tex("lines: the anode element (here Mo)", font_size=28, color=RED_C),
                       MathTex(r"\text{Bragg: }2d\sin\varphi=n\lambda", font_size=30)).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        notes.move_to([4.3, -2.3, 0])
        with self.say("A particle without rest mass has E equals p c, so the photon carries momentum h over lambda, "
                      "h bar k. Turn it around, and every particle has a wavelength, h over p: de Broglie."):
            self.play(Write(mom), run_time=self.t_left(0.6))
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=self.t_left())
        with self.say("In an X-ray tube, electrons accelerated through U B are braked in the anode. The bremsstrahlung "
                      "spectrum ends sharply at lambda g equals h c over e U B, where one electron puts all its energy "
                      "into one photon. At thirty kilovolts that is forty-one picometres, whatever the anode. The "
                      "characteristic lines on top belong to the anode element, and Bragg reflection, two d sine phi "
                      "equals n lambda, measures them."):
            self.add(sp, lgl)
            self.play(Write(lg_f), FadeIn(ru), FadeIn(rl), FadeIn(notes[0]), run_time=2)
            self.play(U.animate.set_value(50), run_time=self.t_left(0.3))
            self.play(U.animate.set_value(30), run_time=self.t_left(0.3))
            self.play(FadeIn(kl), FadeIn(notes[1]), run_time=self.t_left(0.4))
            self.play(FadeIn(notes[2]), U.animate.set_value(40), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def compton(self):
        top = MathTex(r"\lambda_2-\lambda_1=\frac{h}{m_ec}\,(1-\cos\Theta),\qquad \frac{h}{m_ec}=2.426\ \text{pm}",
                      font_size=40).to_edge(UP, buff=0.35)
        E0 = np.array([-3.9, -0.9, 0])
        p1 = 2.2
        Th = ValueTracker(np.radians(30))
        inc = photon([-6.9, -0.9, 0], E0 + LEFT * 0.15, color=YELLOW, waves=5, amp=0.1)
        el = Dot(E0, color=BLUE_C, radius=0.12)
        ell = MathTex("e^-", font_size=28, color=BLUE_C).next_to(E0, DL, buff=0.1)

        def p2v():
            t = Th.get_value()
            p2 = p1 / (2 - np.cos(t))          # drawn for lambda_1 = lambda_C
            return p2 * np.array([np.cos(t), np.sin(t), 0])

        sc = always_redraw(lambda: photon(E0 + 0.15 * p2v() / np.linalg.norm(p2v()), E0 + p2v(), color=ORANGE, waves=4, amp=0.09))
        pe = always_redraw(lambda: arrow_or_dot(E0, E0 + p1 * RIGHT - p2v(), BLUE_C, sw=5, tip=0.15))
        arc = always_redraw(lambda: Arc(radius=0.6, start_angle=0, angle=Th.get_value(), arc_center=E0, color=GREY_B))
        thl = always_redraw(lambda: MathTex(r"\Theta", font_size=28).move_to(
            E0 + 0.95 * np.array([np.cos(Th.get_value() / 2), np.sin(Th.get_value() / 2), 0])))
        guide = DashedLine(E0, E0 + RIGHT * 2.6, color=GREY_D, stroke_width=2)
        note = Tex(r"drawn for $\lambda_1=h/m_ec$", font_size=24, color=GREY_B).move_to([-3.9, -3.5, 0])
        ax = Axes(x_range=[0, 180, 45], y_range=[0, 2.2, 1], x_length=5.4, y_length=3.4,
                  axis_config={"include_ticks": False}).move_to([3.7, -0.5, 0])
        xl = MathTex(r"\Theta", font_size=28).next_to(ax.x_axis, RIGHT, buff=0.1)
        yl = MathTex(r"\Delta\lambda/\lambda_C", font_size=28).next_to(ax.c2p(0, 2.2), RIGHT, buff=0.15)
        ticks = VGroup(*[MathTex(s, font_size=24).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                         for v, s in [(90, r"90^\circ"), (180, r"180^\circ")]])
        cur = ax.plot(lambda d: 1 - np.cos(np.radians(d)), x_range=[0, 180, 1], color=ORANGE, stroke_width=3)
        dd = always_redraw(lambda: Dot(ax.c2p(np.degrees(Th.get_value()), 1 - np.cos(Th.get_value())), color=YELLOW, radius=0.08))
        ex = VGroup(Tex(r"Mo K$_\alpha$, $71.1$ pm, at $90^\circ$:", font_size=30),
                    Tex(r"$\lambda_2=71.1+2.43=73.5$ pm", font_size=30, color=YELLOW)).arrange(DOWN, aligned_edge=LEFT, buff=0.18)
        ex.move_to([3.6, -3.15, 0])
        with self.say("The Compton effect shows the momentum directly. An X-ray photon scatters off a nearly free "
                      "electron and comes out with a longer wavelength. Energy and momentum conservation give lambda "
                      "two minus lambda one equals h over m e c, times one minus cosine theta."):
            self.play(FadeIn(inc), FadeIn(el), FadeIn(ell), Create(guide), FadeIn(note), run_time=1.5)
            self.add(sc, pe, arc, thl)
            self.play(Write(top), run_time=2.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(ticks), Create(cur), run_time=1.5)
            self.add(dd)
            self.play(Th.animate.set_value(np.radians(165)), run_time=self.t_left(), rate_func=smooth)
        with self.say("The Compton wavelength, h over m e c, is two point four three picometres. Molybdenum K alpha, at "
                      "seventy-one point one picometres, scattered through ninety degrees, comes out at seventy-three "
                      "point five. For the derivation: isolate the electron momentum before squaring."):
            self.play(Th.animate.set_value(PI / 2), FadeIn(ex[0]), run_time=self.t_left(0.4))
            self.play(FadeIn(ex[1]), run_time=self.t_left(0.4))
            self.play(Th.animate.set_value(np.radians(60)), run_time=self.t_left())
        self.clear_all()


# ============================================================================== 20
class E3Ch20ThermalRadiation(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c20"
    TITLE = "Thermal radiation"

    def construct(self):
        self.intro("Wärmestrahlung",
                   "Every body glows with a spectrum set by its temperature alone. Explaining that spectrum forced "
                   "Planck to quantise energy, and Einstein's version of the argument already contains the laser.")
        self.blackbody()
        self.planck()
        self.wien()
        self.einstein()
        self.outro([
            (r"$u(\nu,T)=\frac{8\pi\nu^2}{c^3}\cdot\frac{h\nu}{e^{h\nu/k_BT}-1}$: modes $\times$ mean energy",
             "Planck's law is the mode density times the mean energy of a quantised mode."),
            (r"Wien: $\lambda_{\max}T=2898\ \mu$m K; \ Stefan-Boltzmann: $\mathcal L=\sigma T^4$",
             "Wien: lambda max times T is constant. Stefan-Boltzmann: sigma T to the fourth."),
            (r"Einstein: $B_{12}=B_{21}$, \ $A_{21}/B_{21}=8\pi h\nu^3/c^3$",
             "Einstein: equal B coefficients, and A over B grows as nu cubed."),
        ])

    # --------------------------------------------------------------------------
    def blackbody(self):
        O = np.array([-3.4, -0.6, 0])
        Rc = 2.2
        gap = 0.12
        glow = ValueTracker(0.0)
        inside = always_redraw(lambda: Circle(radius=Rc, stroke_width=0, fill_color=ORANGE,
                                              fill_opacity=glow.get_value()).move_to(O))
        wall = Arc(radius=Rc, start_angle=PI + gap, angle=TAU - 2 * gap, arc_center=O, color=GREY_B, stroke_width=10)
        # ray entering through the hole and bouncing (reflection in a circle)
        d = np.array([np.cos(-0.33), np.sin(-0.33), 0])
        p = O + Rc * np.array([np.cos(PI - 0.04), np.sin(PI - 0.04), 0])
        start = p - 1.3 * d
        segs = [Line(start, p)]
        for i in range(9):
            rel = p - O
            t = -2 * np.dot(rel, d)
            q = p + t * d
            segs.append(Line(p, q))
            n = (q - O) / Rc
            d = d - 2 * np.dot(d, n) * n
            p = q
        rays = VGroup(*[s.set_stroke(YELLOW, 3, opacity=0.95 * 0.72 ** i) for i, s in enumerate(segs)])
        Tl = MathTex("T", font_size=40).move_to(O + DOWN * 1.2 + RIGHT * 0.9)
        kir = VGroup(Tex("Kirchhoff:", font_size=32, color=GREY_A),
                     MathTex(r"\varepsilon(\nu,T)=\alpha(\nu,T)", font_size=42),
                     Tex(r"emitted per area and $\mathrm d\nu$:", font_size=30, color=GREY_A),
                     MathTex(r"L(\nu,T)=\frac{c}{4}\,u(\nu,T)", font_size=40)).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        kir.move_to([3.6, 0.2, 0])
        bb = Tex(r"black body: absorbs everything ($\alpha=1$)", font_size=32).to_edge(UP, buff=0.4)
        with self.say("A black body absorbs all light that falls on it. The best realisation is a small hole in a "
                      "cavity: light that enters bounces around until it is absorbed."):
            self.play(FadeIn(bb), Create(wall), FadeIn(inside), run_time=1.5)
            self.play(LaggedStart(*[Create(s) for s in rays], lag_ratio=0.6), run_time=self.t_left())
        with self.say("In equilibrium the radiation inside depends only on the temperature. And by Kirchhoff's law, a "
                      "good absorber is an equally good emitter: emissivity equals absorptivity at every frequency, so "
                      "the black body emits the most."):
            self.play(glow.animate.set_value(0.45), FadeIn(Tl), FadeOut(rays), run_time=self.t_left(0.35))
            self.play(FadeIn(kir[0]), Write(kir[1]), run_time=self.t_left(0.45))
            self.play(FadeIn(kir[2]), Write(kir[3]), glow.animate.set_value(0.7), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def planck(self):
        top = MathTex(r"u(\nu,T)=", r"\frac{8\pi\nu^2}{c^3}", r"\cdot", r"\frac{h\nu}{e^{h\nu/k_BT}-1}", font_size=44)
        top.to_edge(UP, buff=0.3)
        b1 = Brace(top[1], DOWN, buff=0.1)
        b1l = Tex("modes", font_size=26).next_to(b1, DOWN, buff=0.05)
        b2 = Brace(top[3], DOWN, buff=0.1)
        b2l = MathTex(r"\langle E\rangle", font_size=28).next_to(b2, DOWN, buff=0.05)
        ax = Axes(x_range=[0, 10, 2], y_range=[0, 2.2, 0.5], x_length=10.0, y_length=4.2,
                  axis_config={"include_ticks": False}).move_to([-0.6, -1.3, 0])
        xl = MathTex(r"x=h\nu/k_BT", font_size=28).next_to(ax.c2p(10, 0), DOWN, buff=0.15).shift(LEFT * 0.5)
        yl = Tex(r"$u$ (arb.)", font_size=26).next_to(ax.c2p(0, 2.2), RIGHT, buff=0.15)
        rj = ax.plot(lambda x: x ** 2, x_range=[0, np.sqrt(2.2), 0.01], color=RED_C, stroke_width=3)
        rja = Arrow(ax.c2p(np.sqrt(2.2), 1.85), ax.c2p(np.sqrt(2.2), 2.35), buff=0, color=RED_C, stroke_width=3,
                    max_tip_length_to_length_ratio=0.4)
        meanE = ax.plot(lambda x: x / np.expm1(x) if x > 1e-6 else 1.0, x_range=[0, 10, 0.02], color=GREEN_C, stroke_width=3)
        pl = ax.plot(lambda x: x ** 3 / np.expm1(x) if x > 1e-6 else 0.0, x_range=[0, 10, 0.02], color=BLUE_C, stroke_width=4)
        leg = VGroup(Tex(r"modes $\times\,k_BT$: Rayleigh-Jeans $\to\infty$", font_size=28, color=RED_C),
                     Tex(r"$\langle E\rangle/k_BT=x/(e^x-1)$", font_size=28, color=GREEN_C),
                     Tex(r"Planck: $\propto x^3/(e^x-1)$", font_size=28, color=BLUE_C)).arrange(DOWN, aligned_edge=LEFT, buff=0.2)
        leg.move_to(ax.c2p(7.3, 1.75))
        with self.say("To find the spectrum, count the standing waves in the cavity: eight pi nu squared over c cubed "
                      "modes per volume and frequency interval. Classically, every mode holds k B T. That is the "
                      "Rayleigh-Jeans law, and it grows without limit at high frequency: the ultraviolet catastrophe."):
            self.play(Write(top[0:2]), FadeIn(b1), FadeIn(b1l), run_time=2)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), run_time=1)
            self.play(Create(rj), GrowArrow(rja), FadeIn(leg[0]), run_time=self.t_left(0.5))
            self.play(Indicate(rja, color=RED_C), run_time=self.t_left())
        with self.say("Planck: a mode can only take energy in steps of h nu. Its mean energy, h nu over e to the h nu "
                      "over k B T minus one, freezes out the high modes. Mode density times mean energy is Planck's law."):
            self.play(Write(top[2:]), FadeIn(b2), FadeIn(b2l), run_time=2)
            self.play(Create(meanE), FadeIn(leg[1]), run_time=self.t_left(0.45))
            self.play(Create(pl), FadeIn(leg[2]), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def wien(self):
        hc_k = 14387.77  # um K
        u = lambda l, T: 1 / (l ** 5 * np.expm1(hc_k / (l * T)))
        umax = u(2897.77 / 6000, 6000)
        ax = Axes(x_range=[0, 3, 0.5], y_range=[0, 1.1, 0.5], x_length=7.0, y_length=4.4,
                  axis_config={"include_ticks": False}).move_to([-2.9, -0.9, 0])
        xl = MathTex(r"\lambda\ (\mu\text{m})", font_size=28).next_to(ax.c2p(3, 0), UP, buff=0.35)
        yl = MathTex(r"u(\lambda,T)", font_size=28).next_to(ax.c2p(0, 1.1), RIGHT, buff=0.15)
        ticks = VGroup(*[MathTex(s, font_size=24).next_to(ax.c2p(v, 0), DOWN, buff=0.35)
                         for v, s in [(1, "1"), (2, "2"), (3, "3")]])
        band = VGroup(*[Rectangle(width=ax.x_length / 3 * 0.01, height=0.16, stroke_width=0, fill_color=wl_color(nm),
                                  fill_opacity=1).move_to(ax.c2p(nm / 1000 + 0.005, 0) + DOWN * 0.12)
                        for nm in range(380, 780, 10)])
        T = ValueTracker(4000.0)
        ghosts = VGroup(*[ax.plot(lambda l, TT=TT: u(l, TT) / umax, x_range=[0.12, 3, 0.01], color=GREY_D, stroke_width=2)
                          for TT in (4000, 5000)])
        cur = always_redraw(lambda: ax.plot(lambda l: u(l, T.get_value()) / umax, x_range=[0.12, 3, 0.01],
                                            color=YELLOW, stroke_width=4))
        pk = always_redraw(lambda: VGroup(
            DashedLine(ax.c2p(2897.77 / T.get_value(), 0), ax.c2p(2897.77 / T.get_value(), u(2897.77 / T.get_value(), T.get_value()) / umax),
                       color=RED_C, stroke_width=2),
            Dot(ax.c2p(2897.77 / T.get_value(), u(2897.77 / T.get_value(), T.get_value()) / umax), color=RED_C, radius=0.07)))
        wf = MathTex(r"\lambda_{\max}T=2898\ \mu\text{m\,K}", font_size=40).move_to([3.9, 2.9, 0])
        sb = MathTex(r"\mathcal L=\sigma T^4,\ \ \sigma=5.67\times10^{-8}\,\tfrac{\text{W}}{\text{m}^2\text{K}^4}", font_size=34).move_to([3.9, 2.0, 0])
        rT, nT = readout(r"T=", 4000, decimals=0, unit=r"\text{K}")
        rL, nL = readout(r"\lambda_{\max}=", 2897.77 / 4000 * 1000, decimals=0, unit=r"\text{nm}", color=RED_C)
        rS, nS = readout(r"\sigma T^4=", 5.670e-8 * 4000 ** 4 / 1e6, decimals=1, unit=r"\text{MW/m}^2")
        VGroup(rT, rL, rS).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([3.9, 0.5, 0])
        nT.add_updater(lambda m: m.set_value(T.get_value()))
        nL.add_updater(lambda m: m.set_value(2897.77 / T.get_value() * 1000))
        nS.add_updater(lambda m: m.set_value(5.670e-8 * T.get_value() ** 4 / 1e6))
        sun = VGroup(Tex(r"Sun, 5800 K: 500 nm, $64$ MW/m$^2$", font_size=28),
                     Tex(r"at the Earth: $\sigma T^4(R_\odot/r)^2=1.39$ kW/m$^2$", font_size=28)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        sun.move_to([3.9, -1.2, 0])
        pit = VGroup(Tex(r"peak of $u(\nu,T)$: $h\nu_{\max}=2.82\,k_BT$,", font_size=28, color=ORANGE),
                     Tex(r"not $c/\lambda_{\max}$ ($hc/\lambda_{\max}=4.97\,k_BT$)", font_size=28, color=ORANGE)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        pit.move_to([3.9, -2.7, 0])
        with self.say("Plotted against wavelength, the peak moves with temperature: lambda max times T equals two "
                      "thousand nine hundred micrometre kelvin, Wien's displacement law. Integrating over all "
                      "frequencies gives the Stefan-Boltzmann law, sigma T to the fourth."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(ticks), FadeIn(band), FadeIn(ghosts), run_time=1.5)
            self.add(cur, pk)
            self.play(Write(wf), FadeIn(rT), FadeIn(rL), run_time=2)
            self.play(T.animate.set_value(6000), run_time=self.t_left(0.45))
            self.play(Write(sb), FadeIn(rS), T.animate.set_value(4500), run_time=self.t_left())
        with self.say("The Sun, at fifty-eight hundred kelvin, peaks at five hundred nanometres and emits sixty-four "
                      "megawatts per square metre; diluted to the Earth's distance, that is one point four kilowatts "
                      "per square metre. Pitfall: the peak of the frequency spectrum is not at c over lambda max, but "
                      "at h nu equals two point eight two k B T."):
            self.play(T.animate.set_value(5800), FadeIn(sun[0]), run_time=self.t_left(0.3))
            self.play(FadeIn(sun[1]), run_time=self.t_left(0.35))
            self.play(FadeIn(pit), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def einstein(self):
        y1, y2 = -2.3, 0.7
        lv = VGroup(Line([-6.6, y1, 0], [-3.0, y1, 0]), Line([-6.6, y2, 0], [-3.0, y2, 0])).set_stroke(WHITE, 3)
        lvl = VGroup(MathTex("1", font_size=28).next_to([-6.6, y1, 0], LEFT, buff=0.1),
                     MathTex("2", font_size=28).next_to([-6.6, y2, 0], LEFT, buff=0.1))
        ab = Arrow([-6.0, y1, 0], [-6.0, y2, 0], buff=0.05, color=BLUE_C, stroke_width=5)
        spn = Arrow([-4.8, y2, 0], [-4.8, y1, 0], buff=0.05, color=RED_C, stroke_width=5)
        st = Arrow([-3.6, y2, 0], [-3.6, y1, 0], buff=0.05, color=RED_C, stroke_width=5)
        rl = VGroup(MathTex(r"B_{12}N_1u", font_size=26, color=BLUE_C).next_to([-6.0, y1, 0], DOWN, buff=0.2),
                    MathTex(r"A_{21}N_2", font_size=26, color=RED_C).next_to([-4.8, y1, 0], DOWN, buff=0.2),
                    MathTex(r"B_{21}N_2u", font_size=26, color=RED_C).next_to([-3.6, y1, 0], DOWN, buff=0.2))
        names = VGroup(Tex("absorption", font_size=24), Tex("spontaneous", font_size=24), Tex("stimulated", font_size=24))
        for nm, x in zip(names, (-6.0, -4.8, -3.6)):
            nm.next_to([x, y2, 0], UP, buff=0.15)
        names[1].shift(UP * 0.3)
        x = ValueTracker(3.0)

        def pops():
            e = np.exp(-x.get_value())
            N1, N2 = 1 / (1 + e), e / (1 + e)
            g = VGroup()
            for N, y, c in ((N1, y1, BLUE_C), (N2, y2, RED_C)):
                g.add(Rectangle(width=max(0.02, 2.0 * N), height=0.22, stroke_width=0, fill_color=c, fill_opacity=0.8)
                      .move_to([-2.7, y + 0.13, 0], aligned_edge=LEFT))
            return g

        pb = always_redraw(pops)
        pbl = VGroup(MathTex("N_1", font_size=26).move_to([-2.4, y1 - 0.3, 0]),
                     MathTex("N_2", font_size=26).move_to([-2.4, y2 - 0.3, 0]))
        eqs = VGroup(MathTex(r"B_{12}N_1u=A_{21}N_2+B_{21}N_2u", font_size=36),
                     MathTex(r"\frac{N_2}{N_1}=e^{-h\nu/k_BT}", font_size=36),
                     MathTex(r"\Rightarrow\ u=\frac{A_{21}/B_{21}}{(B_{12}/B_{21})\,e^{h\nu/k_BT}-1}", font_size=36),
                     MathTex(r"T\to\infty:\ \ B_{12}=B_{21}", font_size=36, color=YELLOW),
                     MathTex(r"h\nu\ll k_BT:\ \ \frac{A_{21}}{B_{21}}=\frac{8\pi h\nu^3}{c^3}", font_size=36, color=YELLOW))
        eqs.arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([3.4, 0.0, 0])
        with self.say("Einstein derived Planck's law from atoms. Between two levels there are three processes: "
                      "absorption, B one two N one u; spontaneous emission, A two one N two; and stimulated emission, "
                      "B two one N two u."):
            self.play(Create(lv), FadeIn(lvl), FadeIn(pb), FadeIn(pbl), run_time=1)
            for a, r, nm in zip((ab, spn, st), rl, names):
                self.play(GrowArrow(a), FadeIn(r), FadeIn(nm), run_time=self.t_left(0.3))
        with self.say("In equilibrium, with Boltzmann populations, the rates balance. That reproduces Planck's law only "
                      "if B one two equals B two one, and A over B equals eight pi h nu cubed over c cubed. Stimulated "
                      "emission is essential, and it is exactly what a laser uses."):
            self.play(Write(eqs[0]), run_time=1.5)
            self.play(Write(eqs[1]), x.animate.set_value(0.6), run_time=2)
            self.play(Write(eqs[2]), x.animate.set_value(2.0), run_time=self.t_left(0.3))
            self.play(Write(eqs[3]), x.animate.set_value(0.2), run_time=self.t_left(0.4))
            self.play(Write(eqs[4]), Indicate(st, color=YELLOW), x.animate.set_value(1.5), run_time=self.t_left())
        self.clear_all()


# ============================================================================== 21
class E3Ch21Laser(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c21"
    TITLE = "Laser"

    def construct(self):
        self.intro("Laser",
                   "A laser is a light amplifier inside a mirror box. The chapter is bookkeeping: when the light grows, "
                   "why that needs a population inversion, and which frequencies come out.")
        self.growth()
        self.levels()
        self.condition()
        self.modes()
        self.outro([
            (r"$\gamma=\frac{h\nu}{\Delta\nu}B_{12}(N_2-N_1)-\frac{1}{t_0}>0$ needs an inversion $N_2>N_1$",
             "Growth needs a population inversion above threshold."),
            (r"two levels: never inverted; three: pump more than half; four: inverted at once",
             "Two levels never invert, and four levels beat three."),
            (r"$g\ge\alpha+\frac{1}{2L}\ln\frac{1}{R_1R_2}$, \quad $\nu_m=m\,\frac{c}{2L}$",
             "Gain must beat the losses, and the modes are spaced by c over two L."),
        ])

    # --------------------------------------------------------------------------
    def growth(self):
        top = MathTex(r"n(t)=n(0)\,e^{\gamma t},\qquad \gamma=\frac{h\nu}{\Delta\nu}\,B_{12}\,(N_2-N_1)-\frac{1}{t_0}",
                      font_size=40).to_edge(UP, buff=0.3)
        yr = 0.9
        mL = Line([1.0, yr - 0.8, 0], [1.0, yr + 0.8, 0], color=GREY_A, stroke_width=10)
        mR = Line([6.0, yr - 0.8, 0], [6.0, yr + 0.8, 0], color=GREY_B, stroke_width=5)
        rod = Rectangle(width=3.4, height=0.7, fill_color=PINK, fill_opacity=0.35, stroke_color=PINK, stroke_width=2).move_to([3.5, yr, 0])
        pumps = VGroup(*[photon([x, 2.25, 0], [x, yr + 0.4, 0], color=BLUE_B, waves=3, amp=0.07, sw=2) for x in (2.4, 3.5, 4.6)])
        labs = VGroup(MathTex("R_1=1", font_size=26).next_to(mL, DOWN, buff=0.1),
                      Tex("output coupler", font_size=24).next_to(mR, DOWN, buff=0.1),
                      Tex("active medium", font_size=24, color=PINK).next_to(rod, DOWN, buff=0.12),
                      Tex("pump", font_size=24, color=BLUE_B).move_to([1.4, 2.0, 0]))
        outb = Arrow([6.05, yr, 0], [6.95, yr, 0], buff=0, color=RED_C, stroke_width=5, max_tip_length_to_length_ratio=0.3)
        s = ValueTracker(0.0)

        def packet():
            sv = s.get_value()
            ph = sv % 2
            tri = ph if ph < 1 else 2 - ph
            x = 1.45 + 4.1 * tri
            return Line([x - 0.35, yr, 0], [x + 0.35, yr, 0], color=RED_C,
                        stroke_width=min(16, 2.5 * np.exp(0.22 * sv)))

        pk = always_redraw(packet)
        ax = Axes(x_range=[0, 5, 1], y_range=[0, 3, 1], x_length=5.6, y_length=3.8,
                  axis_config={"include_ticks": False}).move_to([-3.6, -1.0, 0])
        xl = MathTex("t", font_size=28).next_to(ax.c2p(5, 0), DOWN, buff=0.12)
        yl = MathTex("n/n(0)", font_size=28).next_to(ax.c2p(0, 3), RIGHT, buff=0.15)
        one = DashedLine(ax.c2p(0, 1), ax.c2p(5, 1), color=GREY_C, stroke_width=2)
        gam = ValueTracker(-0.5)

        def curve():
            gv = gam.get_value()
            tmax = 5.0 if gv <= 0 else min(5.0, np.log(3) / gv)
            return ax.plot(lambda t: np.exp(gv * t), x_range=[0, tmax, 0.02], color=YELLOW, stroke_width=4)

        cv = always_redraw(curve)
        rg, ng = readout(r"\gamma=", -0.5, decimals=2)
        rg.move_to([-1.9, 1.3, 0])
        ng.add_updater(lambda m: m.set_value(gam.get_value()))
        thr = MathTex(r"N_2-N_1>\frac{8\pi\nu^2\,\Delta\nu\,\tau}{c^3\,t_0}", font_size=40).move_to([3.6, -1.3, 0])
        inv = Tex(r"population inversion (Besetzungsinversion)", font_size=30, color=YELLOW).move_to([3.6, -2.55, 0])
        with self.say("A laser needs three parts: an active medium, a pump that excites it, and a resonator of two "
                      "mirrors, one of them partly transmitting, the output coupler. Stimulated photons copy frequency, "
                      "phase and direction, which is why the light is coherent."):
            self.play(FadeIn(mL), FadeIn(mR), FadeIn(rod), FadeIn(labs), run_time=1.5)
            self.play(LaggedStart(*[FadeIn(p) for p in pumps], lag_ratio=0.3), run_time=1.5)
            self.add(pk)
            self.play(FadeIn(outb), s.animate.set_value(3), run_time=self.t_left(0.4), rate_func=linear)
            self.play(s.animate.set_value(3 + 1.3 * self.t_left()), run_time=self.t_left(), rate_func=linear)
        with self.say("Stimulated emission multiplies the photons, absorption removes them, and the mirrors leak them "
                      "out after the photon lifetime t zero. So the photon density grows as e to the gamma t, where "
                      "gamma is proportional to N two minus N one, minus one over t zero. Growth needs N two minus N "
                      "one above a threshold: a population inversion, Besetzungsinversion."):
            pk.clear_updaters()
            self.play(Write(top), FadeOut(pk), run_time=2.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(one), FadeIn(rg), run_time=1)
            self.add(cv)
            self.play(gam.animate.set_value(0.0), run_time=self.t_left(0.3))
            self.play(Write(thr), gam.animate.set_value(0.45), run_time=self.t_left(0.6))
            self.play(FadeIn(inv), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def levels(self):
        W = ValueTracker(0.0)
        base = -2.6

        def diagram(x0, ys, pops, pump, laser, extra=None):
            g = VGroup()
            for y in ys:
                g.add(Line([x0 - 1.4, base + y, 0], [x0 + 0.6, base + y, 0], color=WHITE, stroke_width=3))
            for y, N in zip(ys, pops):
                if True:
                    g.add(Rectangle(width=max(0.02, 1.8 * N), height=0.2, stroke_width=0, fill_color=TEAL_C,
                                    fill_opacity=0.85 if N > 0.01 else 0.0)
                          .move_to([x0 - 1.35, base + y + 0.12, 0], aligned_edge=LEFT))
            a, b = pump
            g.add(Arrow([x0 + 0.9, base + ys[a], 0], [x0 + 0.9, base + ys[b], 0], buff=0.03, color=BLUE_C, stroke_width=4,
                        max_tip_length_to_length_ratio=0.12))
            u, l = laser
            ok = pops[u] > pops[l] + 1e-3
            g.add(Arrow([x0 + 1.35, base + ys[u], 0], [x0 + 1.35, base + ys[l], 0], buff=0.03,
                        color=GREEN_C if ok else RED_C, stroke_width=5, max_tip_length_to_length_ratio=0.15))
            if extra:
                for (p, q) in extra:
                    g.add(DashedLine([x0 + 0.55, base + ys[p], 0], [x0 + 0.55, base + ys[q], 0], color=GREY_B, stroke_width=2))
            return g

        def two():
            w = W.get_value()
            return diagram(-4.6, [0, 2.4], [(1 + w) / (1 + 2 * w), w / (1 + 2 * w)], (0, 1), (1, 0))

        def three():
            w = W.get_value()
            return diagram(-0.3, [0, 2.0, 2.8], [1 / (1 + w), w / (1 + w), 0.0], (0, 2), (1, 0), extra=[(2, 1)])

        def four():
            w = W.get_value()
            return diagram(4.0, [0, 0.8, 2.0, 2.8], [1 / (1 + w), 0.0, w / (1 + w), 0.0], (0, 3), (2, 1), extra=[(3, 2), (1, 0)])

        d2, d3, d4 = always_redraw(two), always_redraw(three), always_redraw(four)
        titles = VGroup(Tex("two levels", font_size=32).move_to([-4.6, 1.2, 0]),
                        Tex("three levels (ruby)", font_size=32).move_to([-0.3, 1.2, 0]),
                        Tex("four levels (HeNe)", font_size=32).move_to([4.0, 1.2, 0]))
        verdict = VGroup(Tex(r"at best $N_2\to N_1$", font_size=28, color=RED_C).move_to([-4.6, -3.35, 0]),
                         Tex(r"inversion if $>\tfrac12$ pumped", font_size=28, color=YELLOW).move_to([-0.3, -3.35, 0]),
                         Tex(r"inversion at once", font_size=28, color=GREEN_C).move_to([4.0, -3.35, 0]))
        heat = MathTex(r"\text{thermal: }\frac{N_2}{N_1}=e^{-h\nu/k_BT}<1", font_size=38).to_edge(UP, buff=0.4)
        leg = VGroup(Line(ORIGIN, RIGHT * 0.4, color=BLUE_C, stroke_width=4), Tex("pump", font_size=26),
                     Line(ORIGIN, RIGHT * 0.4, color=GREEN_C, stroke_width=4), Tex("laser transition", font_size=26),
                     Rectangle(width=0.4, height=0.18, stroke_width=0, fill_color=TEAL_C, fill_opacity=0.85),
                     Tex("population", font_size=26)).arrange(RIGHT, buff=0.15).move_to([0, 2.15, 0])
        leg[2].shift(RIGHT * 0.3); leg[3].shift(RIGHT * 0.3); leg[4].shift(RIGHT * 0.6); leg[5].shift(RIGHT * 0.6)
        with self.say("Heating never inverts, since Boltzmann keeps N two below N one. Pumping two levels optically "
                      "does not either: absorption and stimulated emission share the same B coefficient, so at best "
                      "the populations equalise."):
            self.play(Write(heat), run_time=2)
            self.play(FadeIn(titles[0]), FadeIn(d2), FadeIn(leg), run_time=1)
            self.play(W.animate.set_value(1.5), run_time=self.t_left(0.5))
            self.play(FadeIn(verdict[0]), W.animate.set_value(6.0), run_time=self.t_left())
        with self.say("A three-level laser, like ruby, must lift more than half of all atoms out of the ground state. "
                      "A four-level laser, like helium-neon, lases down to a level that empties at once, so every "
                      "excited atom counts as inversion."):
            self.play(W.animate.set_value(0.0), FadeIn(titles[1]), FadeIn(titles[2]), FadeIn(d3), FadeIn(d4),
                      run_time=self.t_left(0.2))
            self.play(W.animate.set_value(0.6), FadeIn(verdict[2]), run_time=self.t_left(0.4))
            self.play(W.animate.set_value(3.0), FadeIn(verdict[1]), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def condition(self):
        top = MathTex(r"g\ \ge\ \alpha+\frac{1}{2L}\ln\frac{1}{R_1R_2}", font_size=46).to_edge(UP, buff=0.35)
        ax = Axes(x_range=[0, 6, 1], y_range=[0, 2.2, 1], x_length=10.5, y_length=3.6,
                  axis_config={"include_ticks": False}).move_to([0, 0.0, 0])
        xl = Tex("round trips", font_size=28).next_to(ax.c2p(6, 0), DOWN, buff=0.15).shift(LEFT * 0.6)
        yl = MathTex("I", font_size=30).next_to(ax.c2p(0, 2.2), RIGHT, buff=0.15)
        R2 = 0.6
        G = ValueTracker(0.12)
        mir = VGroup(*[DashedLine(ax.c2p(k, 0), ax.c2p(k, 2.1), color=GREY_B if k % 2 else GREY_D, stroke_width=2)
                       for k in range(1, 6)])
        ml = VGroup(*[MathTex("R_2" if k % 2 else "R_1", font_size=24, color=GREY_B).next_to(ax.c2p(k, 0), DOWN, buff=0.12)
                      for k in range(1, 6)])

        def path():
            gv = G.get_value()
            pts = []
            I0 = 1.0
            for k in range(6):
                xs = np.linspace(k, k + 1, 30)
                for xv in xs:
                    pts.append(ax.c2p(xv, min(1.9, I0 * np.exp(gv * (xv - k)))))
                I0 = I0 * np.exp(gv) * (R2 if k % 2 == 0 else 1.0)
            return VMobject().set_points_as_corners(pts).set_stroke(YELLOW, 4)

        pa = always_redraw(path)
        one = DashedLine(ax.c2p(0, 1), ax.c2p(6, 1), color=GREY_C, stroke_width=2)
        disp = Tex(r"drawn with $R_2=0.6$, $\alpha=0$, so that it is visible", font_size=24, color=GREY_B).move_to(ax.c2p(4.6, 2.1))
        ex = VGroup(Tex(r"HeNe: $L=30$ cm, $R_1=1$, $R_2=0.98$:", font_size=30),
                    Tex(r"$g\ge\frac{1}{0.6\ \mathrm m}\ln\frac{1}{0.98}=0.034$ m$^{-1}$, \ i.e. 3.4\,\% per metre", font_size=30, color=YELLOW),
                    Tex(r"photon lifetime $t_0=1/(cg)\approx100$ ns $\approx50$ round trips", font_size=30)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        ex.move_to([0, -3.15, 0])
        with self.say("Per unit length, the gain g must beat the internal losses alpha, plus the mirror losses spread "
                      "over a round trip: g at least alpha plus one over two L, log of one over R one R two. Below "
                      "threshold, each round trip ends weaker; at threshold it closes on itself."):
            self.play(Write(top), run_time=2)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(mir), FadeIn(ml), Create(one), FadeIn(disp), run_time=1.2)
            self.add(pa)
            self.wait(self.t_left(0.35))
            self.play(G.animate.set_value(0.5 * np.log(1 / R2)), run_time=self.t_left(0.6))
            self.play(G.animate.set_value(0.32), run_time=self.t_left())
        with self.say("A thirty-centimetre helium-neon laser with a ninety-eight percent mirror needs only three point "
                      "four percent gain per metre. A photon then lives about a hundred nanoseconds, some fifty round "
                      "trips."):
            self.play(FadeIn(ex[0]), G.animate.set_value(0.5 * np.log(1 / R2)), run_time=self.t_left(0.3))
            self.play(FadeIn(ex[1]), run_time=self.t_left(0.5))
            self.play(FadeIn(ex[2]), run_time=self.t_left())
        self.clear_all()

    # --------------------------------------------------------------------------
    def modes(self):
        top = MathTex(r"L=m\,\frac{\lambda}{2}\ \Rightarrow\ \nu_m=m\,\frac{c}{2L},\qquad \Delta\nu=\frac{c}{2L}", font_size=40)
        top.to_edge(UP, buff=0.3)
        typo = Tex(r"script eq.~21.10 prints $\nu/2L$: a typo for $c/2L$", font_size=28, color=ORANGE).next_to(top, DOWN, buff=0.25)
        ax = Axes(x_range=[-2, 2, 0.5], y_range=[0, 1.15, 0.5], x_length=10.5, y_length=3.8,
                  axis_config={"include_ticks": False}).move_to([-0.3, -1.3, 0])
        xl = Tex(r"$\nu-\nu_0$ (GHz)", font_size=28).next_to(ax.c2p(2, 0), DOWN, buff=0.15).shift(LEFT * 0.4)
        ticks = VGroup(*[MathTex(s, font_size=24).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                         for v, s in [(-1, "-1"), (0, "0"), (1, "1")]])
        gain = lambda v: np.exp(-4 * np.log(2) * (v / 1.5) ** 2)
        gc = ax.plot(gain, x_range=[-2, 2, 0.01], color=PINK, stroke_width=3)
        gl = Tex(r"gain, 1.5 GHz wide", font_size=26, color=PINK).move_to(ax.c2p(1.45, 0.75))
        thr = DashedLine(ax.c2p(-2, 0.5), ax.c2p(2, 0.5), color=GREY_B, stroke_width=2)
        thrl = Tex("threshold", font_size=24, color=GREY_B).next_to(ax.c2p(-2, 0.5), UP, buff=0.08).shift(RIGHT * 0.6)
        Lm = ValueTracker(0.30)
        off = ValueTracker(0.0)                       # where the comb sits relative to the line centre

        def comb():
            sp = 0.299792458 / (2 * Lm.get_value())   # GHz
            g = VGroup()
            k = int(2 / sp) + 1
            for m in range(-k, k + 1):
                v = m * sp + off.get_value() * sp
                if abs(v) > 2:
                    continue
                h = gain(v)
                col = RED_C if h > 0.5 else GREY_C
                g.add(Line(ax.c2p(v, 0), ax.c2p(v, max(h, 0.03)), color=col, stroke_width=5 if h > 0.5 else 3))
            return g

        cm = always_redraw(comb)
        rL, nL = readout(r"L=", 30, decimals=1, unit=r"\text{cm}")
        rS, nS = readout(r"c/2L=", 500, decimals=0, unit=r"\text{MHz}")
        VGroup(rL, rS).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([-4.6, 1.15, 0])
        nL.add_updater(lambda m: m.set_value(100 * Lm.get_value()))
        nS.add_updater(lambda m: m.set_value(299.792458 / (2 * Lm.get_value())))
        with self.say("The resonator is a Fabry-Perot, so only standing waves with L equals m lambda over two survive: "
                      "nu m equals m c over two L, spaced by c over two L. The script prints nu over two L here, a typo."):
            self.play(Write(top), run_time=2.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(ticks), FadeIn(cm), FadeIn(rL), FadeIn(rS), run_time=1.5)
            self.play(FadeIn(typo), run_time=self.t_left())
        with self.say("Thirty centimetres give five hundred megahertz. Under a gain profile one point five gigahertz wide, "
                      "the modes above threshold lase, about three of them. Once the spacing exceeds the gain "
                      "bandwidth, below ten centimetres, only one mode can lase, wherever the comb sits."):
            self.play(Create(gc), FadeIn(gl), Create(thr), FadeIn(thrl), run_time=self.t_left(0.3))
            self.play(off.animate.set_value(0.35), run_time=self.t_left(0.3))
            self.play(Lm.animate.set_value(0.095), off.animate.set_value(0.0), run_time=self.t_left(0.6))
            self.play(off.animate.set_value(0.45), run_time=self.t_left())
        self.wait(0.5)
        self.clear_all()
