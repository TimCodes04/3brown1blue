"""E3 Optik, 3-minute chapter videos for chapters 6-10 (interfaces, waveguides, scattering,
geometric optics, aberrations).  Conventions follow the lessons in
Physik_Semester2627/content/e3/lessons (e3-06-* ... e3-10-*); every number shown or spoken was
checked with numpy/scipy."""
from scipy.optimize import brentq, minimize_scalar

from chapter_common import *


# =========================================================================== helpers
def poly(pts, color=YELLOW, width=3, opacity=1.0):
    return VMobject().set_points_as_corners([np.array([p[0], p[1], 0.0]) for p in pts]).set_stroke(
        color, width, opacity)


def clip_end(p, d, xmin=-6.95, xmax=6.95, ymin=-3.9, ymax=3.9):
    """Point where the ray p + s d (s > 0) leaves the frame."""
    p, d = np.asarray(p, float), np.asarray(d, float)
    s = []
    for c, lo, hi in ((0, xmin, xmax), (1, ymin, ymax)):
        if d[c] > 1e-9:
            s.append((hi - p[c]) / d[c])
        elif d[c] < -1e-9:
            s.append((lo - p[c]) / d[c])
    return p + min(s) * d


def field_rgba(v, vmax=1.0, gamma=0.8):
    """Signed field -> RGBA (red positive, blue negative, transparent at zero)."""
    v = np.clip(v / vmax, -1, 1)
    a = np.zeros(v.shape + (4,), dtype=np.uint8)
    pos = v > 0
    a[..., 0] = np.where(pos, 252, 88)
    a[..., 1] = np.where(pos, 98, 196)
    a[..., 2] = np.where(pos, 85, 221)
    a[..., 3] = (np.abs(v) ** gamma * 245).astype(np.uint8)
    return a


def field_image(arr, width, height, center):
    img = ImageMobject(arr)
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear"])
    img.stretch_to_fit_width(width)
    img.stretch_to_fit_height(height)
    img.move_to(center)
    return img


def readout(label, fn, unit="", decimals=1, font_size=32, color=WHITE):
    """'label = <number> unit' with a live number."""
    lab = MathTex(label, font_size=font_size, color=color)
    num = DecimalNumber(fn(), num_decimal_places=decimals, font_size=font_size, color=color)
    num.next_to(lab, RIGHT, buff=0.12)
    g = VGroup(lab, num)
    if unit:
        u = MathTex(unit, font_size=font_size, color=color).next_to(num, RIGHT, buff=0.1)
        g.add(u)
        u.add_updater(lambda m: m.next_to(num, RIGHT, buff=0.1))
    num.add_updater(lambda m: m.set_value(fn()).next_to(lab, RIGHT, buff=0.12))
    return g


def fresnel(a, n1, n2):
    s = n1 * np.sin(a) / n2
    if s >= 1:
        return 1.0, 1.0
    b = np.arcsin(s)
    rs = (n1 * np.cos(a) - n2 * np.cos(b)) / (n1 * np.cos(a) + n2 * np.cos(b))
    rp = (n2 * np.cos(a) - n1 * np.cos(b)) / (n2 * np.cos(a) + n1 * np.cos(b))
    return rs ** 2, rp ** 2


def arrow(p, q, color=RAY, width=5, tip=0.08):
    return Arrow(np.array([p[0], p[1], 0.0]), np.array([q[0], q[1], 0.0]), buff=0, color=color,
                 stroke_width=width, max_tip_length_to_length_ratio=tip)


class Ticker:
    """A ValueTracker that runs continuously (phase of a wave)."""

    def __init__(self, scene, speed):
        self.t = ValueTracker(0.0)
        self.t.add_updater(lambda m, dt: m.increment_value(speed * dt))
        self.scene = scene
        scene.add(self.t)

    def __call__(self):
        return self.t.get_value()

    def stop(self):
        self.t.clear_updaters()
        self.scene.remove(self.t)


# =========================================================================== 6
class E3Ch06Interfaces(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c06"
    TITLE = "Electromagnetic waves at interfaces"

    def construct(self):
        self.intro("Elektromagnetische Wellen an Grenzflächen",
                   "At a boundary, light splits into a reflected and a transmitted wave. This chapter says "
                   "where each one goes, how much light it carries, and what happens when nothing can get through.")
        self.directions()
        self.amplitudes()
        self.evanescent()
        self.outro([
            (r"phase matching: $\alpha'=\alpha$, $\ n_1\sin\alpha=n_2\sin\beta$; total reflection for "
             r"$\sin\alpha>n_2/n_1$",
             "Equal frequency and equal tangential k give the law of reflection and Snell's law; "
             "total internal reflection starts at sine alpha t r equals n two over n one."),
            (r"$r=\frac{n_1-n_2}{n_1+n_2}$: $R=4\%$ for glass, phase jump $\pi$ at the denser medium",
             "At normal incidence r is n one minus n two over n one plus n two: four percent for glass, "
             "with a phase jump of pi at the denser medium."),
            (r"Brewster: $\tan\alpha_B=n_2/n_1$, reflected light purely $s$",
             "At Brewster's angle, tan alpha B equals n two over n one, the reflected light is purely s polarised."),
            (r"beyond $\alpha_\text{tr}$: evanescent wave, depth $1/\gamma\sim\lambda$, no mean flux across",
             "Beyond the critical angle the field decays within about a wavelength and carries no energy across."),
        ])

    # ------------------------------------------------------------------ directions: k-space picture
    def directions(self):
        O = np.array([-3.6, -0.4, 0])
        K = np.array([3.6, -0.5, 0])
        s, L = 1.4, 2.4
        a = ValueTracker(np.radians(30))
        med = {"n1": 1.0, "n2": 1.5}

        lower = Rectangle(width=6.4, height=3.2, stroke_width=0, fill_color=GLASS, fill_opacity=0.45)
        lower.move_to(O + DOWN * 1.6)
        upper = Rectangle(width=6.4, height=2.6, stroke_width=0, fill_color=GLASS, fill_opacity=0.45)
        upper.move_to(O + UP * 1.3)
        surf = Line(O + LEFT * 3.2, O + RIGHT * 3.2, color=GREY_B)
        normal = DashedLine(O + UP * 2.6, O + DOWN * 3.0, color=GREY_C)
        nl = always_redraw(lambda: VGroup(
            MathTex(rf"n_1={med['n1']:g}", font_size=30).move_to(O + np.array([-2.75, 0.35, 0])),
            MathTex(rf"n_2={med['n2']:g}", font_size=30).move_to(O + np.array([-2.75, -0.35, 0]))))
        aread = readout(r"\alpha=", lambda: np.degrees(a.get_value()), r"{}^\circ", decimals=0, font_size=32)
        aread.move_to([-5.6, 2.45, 0])

        def real_rays():
            n1, n2 = med["n1"], med["n2"]
            al = a.get_value()
            din = np.array([np.sin(al), -np.cos(al), 0])
            Rs, Rp = fresnel(al, n1, n2)
            R = (Rs + Rp) / 2
            g = VGroup(arrow(O - L * din, O),
                       arrow(O, O + L * np.array([np.sin(al), np.cos(al), 0])).set_opacity(0.3 + 0.7 * np.sqrt(R)),
                       Arc(radius=0.7, start_angle=PI / 2, angle=al, arc_center=O, color=WHITE))
            sb = n1 * np.sin(al) / n2
            if sb < 1:
                b = np.arcsin(sb)
                g.add(arrow(O, O + L * np.array([np.sin(b), -np.cos(b), 0])).set_opacity(0.3 + 0.7 * np.sqrt(1 - R)),
                      Arc(radius=0.7, start_angle=-PI / 2, angle=b, arc_center=O, color=WHITE))
            else:
                g.add(Tex("total internal reflection", font_size=30, color=YELLOW).move_to(O + np.array([0.3, -2.2, 0])))
            return g

        def kspace():
            n1, n2 = med["n1"], med["n2"]
            al = a.get_value()
            kx = s * n1 * np.sin(al)
            ky = s * n1 * np.cos(al)
            bottom = K[1] - s * max(n1, n2) - 0.3
            g = VGroup(
                Arc(radius=s * n1, start_angle=0, angle=PI, arc_center=K, color=GREY_B, stroke_width=2.5),
                Arc(radius=s * n2, start_angle=PI, angle=PI, arc_center=K, color=BLUE_C, stroke_width=2.5),
                MathTex(r"n_1k_0", font_size=28, color=GREY_B).move_to(K + np.array([-s * n1 - 0.45, 0.25, 0])),
                MathTex(r"n_2k_0", font_size=28, color=BLUE_C).move_to(K + np.array([-s * n2 - 0.45, -0.25, 0])),
                Line(K, K + RIGHT * kx, color=YELLOW, stroke_width=7),
                DashedLine(K + np.array([kx, ky, 0]), np.array([K[0] + kx, bottom, 0]), color=YELLOW),
                MathTex(r"k_\parallel", font_size=30, color=YELLOW).next_to(np.array([K[0] + kx, bottom, 0]), DOWN, buff=0.08),
                arrow(K + np.array([-kx, ky, 0]), K, width=4, tip=0.1),
                arrow(K, K + np.array([kx, ky, 0]), width=4, tip=0.1))
            if kx < s * n2 - 1e-3:
                g.add(arrow(K, K + np.array([kx, -np.sqrt((s * n2) ** 2 - kx ** 2), 0]), width=4, tip=0.1))
            else:
                g.add(Tex(r"no $k_t$ fits", font_size=28, color=RED_C).move_to(K + np.array([-1.9, -1.85, 0])))
            return g

        kaxis = Line(K + LEFT * 3.0, K + RIGHT * 3.0, color=GREY_C, stroke_width=2)
        kcap = Tex(r"wave vectors", font_size=28, color=GREY_B).move_to([5.9, 2.15, 0])
        pm = MathTex(r"\omega_e=\omega_r=\omega_t,\qquad k_{e\parallel}=k_{r\parallel}=k_{t\parallel}",
                     font_size=40).to_edge(UP, buff=0.3)
        sn = MathTex(r"\alpha'=\alpha,\qquad n_1\sin\alpha=n_2\sin\beta", font_size=40, color=YELLOW).move_to([0.4, 2.7, 0])
        R = always_redraw(real_rays)
        KS = always_redraw(kspace)
        with self.say("Everything follows from the boundary conditions: the tangential E and H fields are continuous, "
                      "at every point of the surface and at every moment. So all three waves share the frequency "
                      "and the wave-vector component along the surface. On the right, each wave vector ends on a "
                      "circle of radius n k zero, and the yellow line is their common tangential part. Reading off "
                      "the angles gives the law of reflection and Snell's law, n one sine alpha equals n two sine beta."):
            self.play(FadeIn(lower), Create(surf), Create(normal), FadeIn(nl), FadeIn(aread), Write(pm), run_time=1.5)
            self.add(R)
            self.play(Create(kaxis), FadeIn(kcap), run_time=0.6)
            self.add(KS)
            self.play(a.animate.set_value(np.radians(65)), run_time=self.t_left(0.45))
            self.play(a.animate.set_value(np.radians(20)), run_time=self.t_left(0.6))
            self.play(Write(sn), run_time=min(2.0, self.t_left()))

        tir = MathTex(r"\sin\alpha_\text{tr}=\frac{n_2}{n_1}:\ \ \alpha_\text{tr}=41.8^\circ\ \ (\text{glass}\to\text{air})",
                      font_size=38, color=YELLOW).move_to(sn)
        with self.say("Now go from glass into air. As alpha grows, the tangential component grows, until it is longer "
                      "than the radius of the small circle. No transmitted wave can match it any more. That is total "
                      "internal reflection, Totalreflexion, above the critical angle: sine alpha t r equals n two over "
                      "n one, forty-one point eight degrees for glass to air."):
            med["n1"], med["n2"] = 1.5, 1.0
            self.play(FadeOut(lower), FadeIn(upper), FadeOut(sn), run_time=1)
            self.play(a.animate.set_value(np.radians(38)), run_time=self.t_left(0.35))
            self.play(a.animate.set_value(np.radians(55)), Write(tir), run_time=self.t_left(0.7))
        self.wait(0.5)
        self.clear_all()

    # ------------------------------------------------------------------ amplitudes: Fresnel curves
    def amplitudes(self):
        ax = Axes(x_range=[0, 90, 15], y_range=[0, 1, 0.25], x_length=7.2, y_length=4.4,
                  axis_config={"include_ticks": True, "font_size": 24},
                  x_axis_config={"numbers_to_include": [0, 30, 60, 90]},
                  y_axis_config={"numbers_to_include": [0, 0.5, 1]}).move_to([-2.7, -0.7, 0])
        xl = MathTex(r"\alpha\ (^\circ)", font_size=28).next_to(ax.x_axis, RIGHT, buff=0.12)
        yl = MathTex(r"R", font_size=30).next_to(ax.y_axis, UP, buff=0.12)
        cs = ax.plot(lambda d: fresnel(np.radians(d), 1, 1.5)[0], x_range=[0, 89.9, 0.2], color=TEAL_C, stroke_width=3.5)
        cp = ax.plot(lambda d: fresnel(np.radians(d), 1, 1.5)[1], x_range=[0, 89.9, 0.2], color=ORANGE, stroke_width=3.5)
        cs2 = ax.plot(lambda d: fresnel(np.radians(d), 1.5, 1)[0], x_range=[0, 89.9, 0.1], color=TEAL_C, stroke_width=3.5)
        cp2 = ax.plot(lambda d: fresnel(np.radians(d), 1.5, 1)[1], x_range=[0, 89.9, 0.1], color=ORANGE, stroke_width=3.5)
        ls = MathTex(r"R_s", color=TEAL_C, font_size=32).move_to(ax.c2p(62, 0.42))
        lp = MathTex(r"R_p", color=ORANGE, font_size=32).move_to(ax.c2p(80, 0.18))
        head = Tex(r"air $\to$ glass", font_size=34).move_to(ax.c2p(45, 1.12))
        head2 = Tex(r"glass $\to$ air", font_size=34).move_to(head)

        col = 4.3
        nr = MathTex(r"r=\frac{n_1-n_2}{n_1+n_2}", font_size=42).move_to([col, 2.7, 0])
        nrv = MathTex(r"\text{air}\to\text{glass: } r=-0.2,\ \ R=4\%", font_size=32).move_to([col, 1.75, 0])
        jump = Tex(r"phase jump $\pi$ at the denser medium", font_size=30, color=GREY_B).move_to([col, 1.15, 0])
        with self.say("How much is reflected follows from the same conditions: the Fresnel equations, separately for "
                      "s polarisation, perpendicular to the plane of incidence, and p, parallel to it. At normal "
                      "incidence both reduce to r equals n one minus n two over n one plus n two. From air into glass "
                      "r is minus zero point two: a phase jump of pi, and R equals four percent."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(head), run_time=1.2)
            self.play(Create(cs), Create(cp), FadeIn(ls), FadeIn(lp), run_time=2.5)
            self.play(Write(nr), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(nrv), FadeIn(jump), run_time=1)

        aB = np.degrees(np.arctan(1.5))
        bd = Dot(ax.c2p(aB, 0), color=YELLOW, radius=0.09)
        bl = MathTex(r"\alpha_B", font_size=30, color=YELLOW).next_to(bd, UP, buff=0.15)
        beq = MathTex(r"\tan\alpha_B=\frac{n_2}{n_1}", font_size=42, color=YELLOW).move_to([col, -0.1, 0])
        bn = MathTex(r"56.3^\circ\ \ (\text{air}\to\text{glass})", font_size=32).move_to([col, -1.0, 0])
        bn2 = MathTex(r"33.7^\circ,\ \ \alpha_\text{tr}=41.8^\circ\ \ (\text{glass}\to\text{air})", font_size=30)
        bn2.move_to([col, -1.7, 0])
        crit = DashedLine(ax.c2p(41.8, 0), ax.c2p(41.8, 1), color=RED_C)
        critl = MathTex(r"\alpha_\text{tr}", font_size=28, color=RED_C).next_to(ax.c2p(41.8, 1), RIGHT, buff=0.1)
        with self.say("Against the angle, R s rises steadily, but R p falls to zero at Brewster's angle, Brewsterwinkel: "
                      "tan alpha B equals n two over n one, fifty-six point three degrees. There the reflected and "
                      "refracted rays are perpendicular, so the reflected light is purely s polarised."):
            self.play(Indicate(cp, color=YELLOW), run_time=1.5)
            self.play(FadeIn(bd, scale=2), FadeIn(bl), Write(beq), run_time=2)
            self.play(FadeIn(bn), run_time=1)
        with self.say("From inside the glass, Brewster's angle is thirty-three point seven degrees, and above "
                      "forty-one point eight degrees every polarisation is totally reflected."):
            bl.add_updater(lambda m: m.next_to(bd, UP, buff=0.15))
            self.play(Transform(head, head2), Transform(cs, cs2), Transform(cp, cp2),
                      bd.animate.move_to(ax.c2p(90 - aB, 0)), ls.animate.move_to(ax.c2p(24, 0.33)),
                      lp.animate.move_to(ax.c2p(20, 0.1)), run_time=2.5)
            self.play(Create(crit), FadeIn(critl), FadeIn(bn2), run_time=1.5)
        self.wait(0.6)
        self.clear_all()

    # ------------------------------------------------------------------ evanescent wave: field map
    def evanescent(self):
        lam, n1, n2 = 1.2, 1.5, 1.0
        k0 = 2 * PI / lam
        mw, gh, ah = 7.4, 3.0, 2.0
        C = np.array([-3.0, -0.5, 0])
        yI = C[1] - (gh + ah) / 2 + ah          # interface height on screen
        Wp, Hp = 370, 250
        X, Y = np.meshgrid(np.linspace(0, mw, Wp), np.linspace(gh, -ah, Hp))
        a = ValueTracker(np.radians(30))
        ph = Ticker(self, 4.0)

        def arr():
            al = a.get_value()
            c = np.cos(al)
            kx = k0 * n1 * np.sin(al)
            q = np.sqrt(complex(n2 ** 2 - (n1 * np.sin(al)) ** 2))
            r = (n1 * c - q) / (n1 * c + q)
            E1 = np.exp(1j * (kx * X - k0 * n1 * c * Y)) + r * np.exp(1j * (kx * X + k0 * n1 * c * Y))
            E2 = (1 + r) * np.exp(1j * (kx * X - k0 * q * np.minimum(Y, 0)))
            return field_rgba(np.real(np.where(Y >= 0, E1, E2) * np.exp(-1j * ph())), vmax=2.0)

        img = field_image(arr(), mw, gh + ah, C)
        img.add_updater(lambda m: setattr(m, "pixel_array", arr()))
        glass = Rectangle(width=mw, height=gh, stroke_width=0, fill_color=GLASS, fill_opacity=0.35)
        glass.move_to([C[0], yI + gh / 2, 0])
        surf = Line([C[0] - mw / 2, yI, 0], [C[0] + mw / 2, yI, 0], color=WHITE, stroke_width=2)
        lab1 = Tex(r"glass, $n_1=1.5$", font_size=28).move_to([C[0] - 2.3, yI + 0.3, 0])
        lab2 = Tex(r"air, $n_2=1$", font_size=28).move_to([C[0] - 2.6, yI - 0.3, 0])
        for m in (lab1, lab2):
            m.add_background_rectangle(opacity=0.75, buff=0.06)
        P0 = np.array([C[0] - mw / 2 + 0.5, yI + gh - 0.35, 0])
        inc = always_redraw(lambda: arrow(P0, P0 + 1.3 * np.array([np.sin(a.get_value()), -np.cos(a.get_value()), 0]),
                                          color=YELLOW, width=5, tip=0.2))
        aread = readout(r"\alpha=", lambda: np.degrees(a.get_value()), r"{}^\circ", decimals=0, font_size=30)
        aread.move_to([C[0] + 2.6, yI + gh - 0.35, 0])
        aread.add_background_rectangle(opacity=0.75, buff=0.06)

        def depth_screen():
            g = np.sqrt(max((n1 * np.sin(a.get_value())) ** 2 - n2 ** 2, 0.0))
            return lam / (2 * PI * g) if g > 1e-6 else 99.0

        def bracket():
            dd = depth_screen()
            if dd > ah - 0.15:
                return VGroup()
            x = C[0] + mw / 2 - 0.35
            return VGroup(DoubleArrow([x, yI, 0], [x, yI - dd, 0], buff=0, color=WHITE, stroke_width=3,
                                      tip_length=0.12, max_tip_length_to_length_ratio=0.4),
                          MathTex(r"1/\gamma", font_size=26).next_to([x, yI - dd / 2, 0], LEFT, buff=0.1)
                          .add_background_rectangle(opacity=0.75, buff=0.04))

        br = always_redraw(bracket)
        geq = MathTex(r"\gamma=\frac{\omega}{c}\sqrt{n_1^2\sin^2\alpha-n_2^2}", font_size=38).move_to([4.15, 2.9, 0])
        eeq = MathTex(r"E_t\propto e^{-\gamma x}\,e^{i(k_zz-\omega t)}", font_size=36).move_to([4.15, 1.85, 0])

        dax = Axes(x_range=[40, 90, 10], y_range=[0, 600, 200], x_length=4.6, y_length=2.6,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [40, 60, 80]},
                   y_axis_config={"numbers_to_include": [200, 400, 600]}).move_to([4.35, -1.15, 0])
        dxl = MathTex(r"\alpha\ (^\circ)", font_size=24).next_to(dax.x_axis, DOWN, buff=0.4).align_to(dax.x_axis, RIGHT)
        dyl = Tex(r"$1/\gamma$ (nm), $\lambda_0=500$ nm", font_size=24).next_to(dax, UP, buff=0.12)

        def depth_nm(deg):
            return 500 / (2 * PI * np.sqrt((n1 * np.sin(np.radians(deg))) ** 2 - n2 ** 2))

        x0 = brentq(lambda d: depth_nm(d) - 600, 41.9, 50)
        dcurve = dax.plot(depth_nm, x_range=[x0, 90, 0.1], color=TEAL_C, stroke_width=3)
        dcrit = DashedLine(dax.c2p(41.81, 0), dax.c2p(41.81, 600), color=RED_C, stroke_width=2)
        ddot = always_redraw(lambda: Dot(dax.c2p(np.degrees(a.get_value()), depth_nm(np.degrees(a.get_value()))),
                                         color=YELLOW, radius=0.08)
                             if np.degrees(a.get_value()) > x0 + 0.05 else VGroup())
        p45 = MathTex(r"45^\circ\!:\ 225\ \text{nm}", font_size=26, color=YELLOW).move_to(dax.c2p(70, 450))
        p60 = MathTex(r"60^\circ\!:\ 96\ \text{nm}", font_size=26, color=YELLOW).move_to(dax.c2p(70, 330))
        ftir = MathTex(r"\text{gap } d:\ \ T\sim e^{-2\gamma d}", font_size=30, color=GREY_B).move_to([4.2, -3.35, 0])

        with self.say("What does the field do beyond the critical angle? Here it is, computed for glass to air. Below "
                      "the critical angle part of the wave crosses into the air. Above it, phase matching demands more "
                      "tangential k than the air can carry, so the normal component becomes imaginary. The field decays "
                      "as e to the minus gamma x, with gamma equal to omega over c times the square root of n one "
                      "squared sine squared alpha minus n two squared, while it runs along the surface."):
            self.add(img)
            self.play(FadeIn(img), FadeIn(glass), Create(surf), FadeIn(lab1), FadeIn(lab2), FadeIn(inc),
                      FadeIn(aread), run_time=1.5)
            self.wait(self.t_left(0.2))
            self.play(a.animate.set_value(np.radians(45)), run_time=self.t_left(0.45), rate_func=linear)
            self.add(br)
            self.play(Write(geq), run_time=2)
            self.play(FadeIn(eeq), run_time=self.t_left())
        with self.say("At forty-five degrees and five hundred nanometres, one over gamma is two hundred twenty-five "
                      "nanometres; at sixty degrees only ninety-six. Towards the critical angle the depth diverges. "
                      "On average no energy crosses the surface, unless a second prism comes within a fraction of a "
                      "wavelength: then light tunnels across, frustrated total reflection, weakening like e to the "
                      "minus two gamma d."):
            self.play(Create(dax), FadeIn(dxl), FadeIn(dyl), Create(dcurve), Create(dcrit), run_time=1.5)
            self.add(ddot)
            self.play(FadeIn(p45), run_time=0.8)
            self.play(a.animate.set_value(np.radians(60)), run_time=self.t_left(0.25))
            self.play(FadeIn(p60), run_time=0.8)
            self.play(a.animate.set_value(np.radians(42.6)), run_time=self.t_left(0.45))
            self.play(FadeIn(ftir), a.animate.set_value(np.radians(50)), run_time=self.t_left())
        ph.stop()
        self.clear_all()
