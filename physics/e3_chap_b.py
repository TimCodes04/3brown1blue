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
        kw = {"aligned_edge": UP} if "circ" in unit else {}
        bf = 0.04 if "circ" in unit else 0.1
        u = MathTex(unit, font_size=font_size, color=color).next_to(num, RIGHT, buff=bf, **kw)
        g.add(u)
        u.add_updater(lambda m: m.next_to(num, RIGHT, buff=bf, **kw))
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
             "Phase matching gives the law of reflection, Snell's law, and total reflection above the critical "
             "angle."),
            (r"$r=\frac{n_1-n_2}{n_1+n_2}$: $R=4\%$ for glass, phase jump $\pi$ at the denser medium",
             "At normal incidence glass reflects four percent, with a phase jump of pi at the denser medium."),
            (r"Brewster: $\tan\alpha_B=n_2/n_1$, reflected light purely $s$",
             "At Brewster's angle the reflected light is purely s polarised."),
            (r"beyond $\alpha_\text{tr}$: evanescent wave, depth $1/\gamma\sim\lambda$, no mean flux across",
             "Beyond the critical angle the field decays within about a wavelength."),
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

        tir_lab = Tex("total internal reflection", font_size=26, color=YELLOW).move_to(O + np.array([1.75, -1.9, 0]))
        kl = {"n1": MathTex(r"n_1k_0", font_size=28, color=GREY_B), "n2": MathTex(r"n_2k_0", font_size=28, color=BLUE_C),
              "kp": MathTex(r"k_\parallel", font_size=30, color=YELLOW),
              "no": Tex(r"no $k_t$ fits", font_size=28, color=RED_C).move_to(K + np.array([-1.9, -1.85, 0]))}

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
                g.add(tir_lab.copy())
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
                kl["n1"].copy().move_to(K + np.array([-s * n1 - 0.45, 0.25, 0])),
                kl["n2"].copy().move_to(K + np.array([-s * n2 - 0.45, -0.25, 0])),
                Line(K, K + RIGHT * kx, color=YELLOW, stroke_width=7),
                DashedLine(K + np.array([kx, ky, 0]), np.array([K[0] + kx, bottom, 0]), color=YELLOW),
                kl["kp"].copy().next_to(np.array([K[0] + kx, bottom, 0]), DOWN, buff=0.08),
                arrow(K + np.array([-kx, ky, 0]), K, width=4, tip=0.1),
                arrow(K, K + np.array([kx, ky, 0]), width=4, tip=0.1))
            if kx < s * n2 - 1e-3:
                g.add(arrow(K, K + np.array([kx, -np.sqrt((s * n2) ** 2 - kx ** 2), 0]), width=4, tip=0.1))
            else:
                g.add(kl["no"].copy())
            return g

        kaxis = Line(K + LEFT * 3.0, K + RIGHT * 3.0, color=GREY_C, stroke_width=2)
        kcap = Tex(r"wave vectors", font_size=28, color=GREY_B).move_to([5.9, 2.15, 0])
        pm = MathTex(r"\omega_e=\omega_r=\omega_t,\qquad k_{e\parallel}=k_{r\parallel}=k_{t\parallel}",
                     font_size=40).to_edge(UP, buff=0.3)
        sn = MathTex(r"\alpha'=\alpha,\qquad n_1\sin\alpha=n_2\sin\beta", font_size=40, color=YELLOW).move_to([0.4, 2.7, 0])
        R = always_redraw(real_rays)
        KS = always_redraw(kspace)
        with self.say("Everything follows from the boundary conditions: tangential E and H are continuous everywhere on the "
                      "surface, at every moment. So all three waves share the frequency and the wave-vector component along "
                      "the surface. On the right, each wave vector ends on a circle of radius n k zero; the yellow line is "
                      "their common tangential part. That gives the law of reflection and Snell's law."):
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
        al, w = ValueTracker(0.0), ValueTracker(0.0)

        def Rv(k):
            a = np.radians(al.get_value())
            return (1 - w.get_value()) * fresnel(a, 1, 1.5)[k] + w.get_value() * fresnel(a, 1.5, 1)[k]

        dS = always_redraw(lambda: Dot(ax.c2p(al.get_value(), Rv(0)), color=TEAL_C, radius=0.09))
        dP = always_redraw(lambda: Dot(ax.c2p(al.get_value(), Rv(1)), color=ORANGE, radius=0.09))
        ra = readout(r"\alpha=", lambda: al.get_value(), r"{}^\circ", decimals=1, font_size=30).move_to([2.3, -3.45, 0])
        rs_ = readout(r"R_s=", lambda: Rv(0), decimals=3, font_size=30, color=TEAL_C).move_to([4.3, -3.45, 0])
        rp_ = readout(r"R_p=", lambda: Rv(1), decimals=3, font_size=30, color=ORANGE).move_to([6.2, -3.45, 0])
        with self.say("How much is reflected follows from the same conditions: the Fresnel equations, separately for "
                      "s polarisation, perpendicular to the plane of incidence, and p, parallel to it. At normal "
                      "incidence both reduce to r equals n one minus n two over n one plus n two. From air into glass "
                      "r is minus zero point two: a phase jump of pi, and R equals four percent."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(head), run_time=1.2)
            self.play(Create(cs), Create(cp), FadeIn(ls), FadeIn(lp), run_time=2.5)
            self.add(dS, dP)
            self.play(FadeIn(ra), FadeIn(rs_), FadeIn(rp_), run_time=0.6)
            self.play(al.animate.set_value(85.0), run_time=self.t_left(0.25))
            self.play(al.animate.set_value(0.0), run_time=self.t_left(0.25))
            self.play(Write(nr), run_time=1.5)
            self.play(FadeIn(nrv), FadeIn(jump), Indicate(rs_), run_time=min(1.5, self.t_left()))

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
            self.play(al.animate.set_value(aB), run_time=self.t_left(0.35))
            self.play(FadeIn(bd, scale=2), FadeIn(bl), Write(beq), run_time=2)
            self.play(FadeIn(bn), run_time=1)
            self.play(al.animate.set_value(70.0), run_time=self.t_left(0.5))
            self.play(al.animate.set_value(aB), run_time=self.t_left())
        with self.say("From inside the glass, Brewster's angle is thirty-three point seven degrees, and above "
                      "forty-one point eight degrees every polarisation is totally reflected."):
            bl.add_updater(lambda m: m.next_to(bd, UP, buff=0.15))
            self.play(Transform(head, head2), Transform(cs, cs2), Transform(cp, cp2),
                      bd.animate.move_to(ax.c2p(90 - aB, 0)), ls.animate.move_to(ax.c2p(24, 0.33)),
                      lp.animate.move_to(ax.c2p(20, 0.1)), w.animate.set_value(1.0), al.animate.set_value(90 - aB), run_time=2.5)
            self.play(Create(crit), FadeIn(critl), FadeIn(bn2), run_time=1.5)
            self.play(al.animate.set_value(60.0), run_time=self.t_left(), rate_func=linear)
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

        glab = MathTex(r"1/\gamma", font_size=26).add_background_rectangle(opacity=0.75, buff=0.04)

        def bracket():
            dd = depth_screen()
            if dd > ah - 0.15:
                return VGroup()
            x = C[0] + mw / 2 - 0.35
            return VGroup(DoubleArrow([x, yI, 0], [x, yI - dd, 0], buff=0, color=WHITE, stroke_width=3,
                                      tip_length=0.12, max_tip_length_to_length_ratio=0.4),
                          glab.copy().next_to([x, yI - dd / 2, 0], LEFT, buff=0.1))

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
                      "the critical angle part of the wave crosses into the air. Above it, the air cannot carry that much tangential k, so the normal component becomes imaginary: "
                                                                                "the field decays as e to the minus gamma x, with gamma equal to omega over c, times the square root "
                                                                                "of n one squared sine squared alpha minus n two squared."):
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


# =========================================================================== 7
# fundamental mode of the lesson's dielectric slab: d = 5 um, lambda0 = 1.55 um, n_k = 1.46, n_m = 1.44
V_SLAB = np.pi * 5.0 / 1.55 * np.sqrt(1.46 ** 2 - 1.44 ** 2)                       # 2.44
U_SLAB = brentq(lambda u: u * np.tan(u) - np.sqrt(V_SLAB ** 2 - u ** 2), 1e-6, PI / 2 - 1e-6)
W_SLAB = np.sqrt(V_SLAB ** 2 - U_SLAB ** 2)
BITS = [0, 1, 0, 0, 1, 1, 0, 1, 0, 1]


def bits_cum(t):
    """Integral of the bit pattern (bit period 1) from 0 to t."""
    t = np.clip(t, 0, len(BITS))
    full = np.floor(t).astype(int)
    cs = np.concatenate([[0], np.cumsum(BITS)])
    part = np.where(full < len(BITS), np.array(BITS + [0])[np.minimum(full, len(BITS))] * (t - full), 0)
    return cs[full] + part


class E3Ch07Waveguides(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c07"
    TITLE = "Waveguides"

    def construct(self):
        self.intro("Wellenleiter",
                   "Total internal reflection traps light in a fibre, but rays at different angles arrive at "
                   "different times. Shrink the core to a few wavelengths, and only a few field patterns survive: "
                   "the modes.")
        self.modal_dispersion()
        self.slab_modes()
        self.mode_count()
        self.metal_guide()
        self.outro([
            (r"ray fibre: $\Delta t=\frac{n_kL}{c}\big(\frac{n_k}{n_m}-1\big)$ limits the bit rate",
             "In a ray fibre, the steepest ray arrives delta t late, and that limits the bit rate."),
            (r"slab mode: oscillating in the core, $e^{-\gamma|x|}$ outside; $\gamma=k_x\tan\frac{k_xd}{2}$",
             "A mode oscillates in the core and decays in the cladding."),
            (r"hard walls: $k_x=m\pi/d$, $\ m<2d/\lambda_k$; one mode, no modal dispersion",
             "With hard walls, m stays below two d over lambda k; a single mode has no modal dispersion."),
        ])

    # ------------------------------------------------------------------ rays in a fibre
    def modal_dispersion(self):
        yc, hc, hm = 1.3, 0.85, 1.4
        x0, x1 = -6.4, 6.4
        clad = Rectangle(width=x1 - x0, height=2 * hm, stroke_width=0, fill_color=GLASS, fill_opacity=0.22).move_to([0, yc, 0])
        core = Rectangle(width=x1 - x0, height=2 * hc, stroke_width=0, fill_color=GLASS, fill_opacity=0.55).move_to([0, yc, 0])
        walls = VGroup(*[Line([x0, yc + s * hc, 0], [x1, yc + s * hc, 0], color=GREY_B, stroke_width=1.5) for s in (1, -1)])
        lab = Tex(r"core $n_k$ inside cladding $n_m<n_k$ \quad (angles exaggerated)", font_size=28, color=GREY_B)
        lab.move_to([0, yc + hm + 0.3, 0])
        beta = np.radians(21)
        pts = [np.array([x0, yc])]
        y, sgn = yc, 1
        while True:
            xn = pts[-1][0] + (hc - sgn * (pts[-1][1] - yc)) / np.tan(beta)
            if xn >= x1:
                pts.append(np.array([x1, pts[-1][1] + sgn * (x1 - pts[-1][0]) * np.tan(beta)]))
                break
            pts.append(np.array([xn, yc + sgn * hc]))
            sgn = -sgn
        zig = poly(pts, color=ORANGE, width=3)
        axial = poly([[x0, yc], [x1, yc]], color=YELLOW, width=3)
        seglen = [np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)]

        def along(sv):
            for i, l in enumerate(seglen):
                if sv <= l:
                    p = pts[i] + (pts[i + 1] - pts[i]) * sv / l
                    return np.array([p[0], p[1], 0])
                sv -= l
            return np.array([pts[-1][0], pts[-1][1], 0])

        s = ValueTracker(0.0)
        d1 = always_redraw(lambda: Dot([min(x0 + s.get_value(), x1), yc, 0], color=YELLOW, radius=0.12))
        d2 = always_redraw(lambda: Dot(along(s.get_value()), color=ORANGE, radius=0.12))
        na = MathTex(r"\mathrm{NA}=n_e\sin\alpha_\text{max}=\sqrt{n_k^2-n_m^2}", font_size=36).move_to([-3.3, -0.95, 0])
        with self.say("In a step-index fibre, a core of index n k sits inside a cladding of slightly lower index n m. Light "
                      "inside the acceptance cone, set by the numerical aperture, is totally reflected at the wall. But the "
                      "steepest guided ray zig-zags along a longer path."):
            self.play(FadeIn(clad), FadeIn(core), Create(walls), FadeIn(lab), run_time=1)
            self.play(Create(axial), Create(zig), run_time=2)
            self.play(Write(na), run_time=1.5)
            self.add(d1, d2)
            self.play(s.animate.set_value(x1 - x0), run_time=self.t_left(), rate_func=linear)
        gap = BraceBetweenPoints(along(x1 - x0), np.array([x1, yc, 0]), UP, buff=0.05)
        gapl = MathTex(r"\Delta t", font_size=30).next_to(gap, UP, buff=0.05)

        dt = MathTex(r"\Delta t=\frac{n_kL}{c}\Big(\frac{n_k}{n_m}-1\Big)\approx\frac{n_kL}{2c}\,\frac{n_k^2-n_m^2}{n_k^2}",
                     font_size=34).move_to([-3.3, -1.85, 0])
        ex1 = MathTex(r"n_k=1.46,\ n_m=1.44:\ \ \Delta t/L=68\ \text{ps/m}", font_size=30, color=GREY_B).move_to([-3.3, -2.75, 0])
        ex2 = MathTex(r"\delta t=1\ \text{ns}\ \Rightarrow\ L_\text{max}\approx15\ \text{m}", font_size=30, color=YELLOW).move_to([-3.3, -3.4, 0])
        bax = Axes(x_range=[0, 11, 1], y_range=[0, 1.2, 1], x_length=5.4, y_length=1.6,
                   axis_config={"include_ticks": False, "stroke_opacity": 0.5}).move_to([3.9, -2.45, 0])
        btl = MathTex(r"t\ (\text{ns})", font_size=24).next_to(bax.x_axis, DOWN, buff=0.08).align_to(bax.x_axis, RIGHT)
        Lm = ValueTracker(0.0)

        def out(t):
            D = Lm.get_value() * 0.0676
            if D < 1e-3:
                return float(BITS[int(t)]) if 0 <= t < 10 else 0.0
            return float((bits_cum(t) - bits_cum(t - D)) / D)

        inp = DashedVMobject(bax.plot(lambda t: float(BITS[int(t)]) if 0 <= t < 10 else 0.0, x_range=[0, 10.99, 0.01],
                                      use_smoothing=False, color=GREY_B, stroke_width=2), num_dashes=60)
        outc = always_redraw(lambda: bax.plot(out, x_range=[0, 10.99, 0.01], use_smoothing=False, color=WHITE,
                                              stroke_width=3))
        lread = readout(r"L=", lambda: Lm.get_value(), r"\text{m}", decimals=0, font_size=30).move_to([3.0, -1.2, 0])
        bitl = Tex(r"0100110101", font_size=28, color=GREY_B).move_to([5.3, -1.2, 0])
        with self.say("Over a length L it arrives later by delta t equals n k L over c, times n k over n m minus one. "
                      "For indices of one point four six and one point four four, that is sixty-eight picoseconds per "
                      "metre. Bits one nanosecond apart smear into each other after about fifteen metres. This is "
                      "modal dispersion, Modendispersion."):
            self.play(GrowFromCenter(gap), FadeIn(gapl), Write(dt), run_time=2)
            self.play(FadeIn(ex1), Create(bax), FadeIn(btl), Create(inp), FadeIn(bitl), run_time=1.5)
            self.add(outc)
            self.play(FadeIn(lread), run_time=0.5)
            self.play(Lm.animate.set_value(15), run_time=self.t_left(0.55))
            self.play(FadeIn(ex2), run_time=0.8)
            self.play(Lm.animate.set_value(30), run_time=self.t_left())
        self.wait(0.5)
        self.clear_all()

    # ------------------------------------------------------------------ slab modes: field map
    def slab_modes(self):
        C = np.array([-2.2, -0.9, 0])
        mw, mh = 8.4, 3.4
        Wp, Hp = 420, 170
        Z, Xv = np.meshgrid(np.linspace(0, mw, Wp), np.linspace(mh / 2, -mh / 2, Hp))
        kk = 2 * PI / 0.8                    # k in the core (screen units, d = 2)

        def real_mode(x):
            x = np.asarray(x, float)
            return np.where(np.abs(x) <= 1, np.cos(U_SLAB * x), np.cos(U_SLAB) * np.exp(-W_SLAB * (np.abs(x) - 1)))

        def hard(m):
            def f(x):
                x = np.asarray(x, float)
                v = np.cos(m * PI * x / 2) if m % 2 else np.sin(m * PI * x / 2)
                return np.where(np.abs(x) <= 1, v, 0.0)
            return f

        st = {"fa": real_mode, "ka": U_SLAB, "fb": real_mode, "kb": U_SLAB}
        mu = ValueTracker(0.0)
        ph = Ticker(self, 5.0)

        def arr():
            m = mu.get_value()
            kza, kzb = np.sqrt(kk ** 2 - st["ka"] ** 2), np.sqrt(kk ** 2 - st["kb"] ** 2)
            v = (1 - m) * st["fa"](Xv) * np.cos(kza * Z - ph()) + m * st["fb"](Xv) * np.cos(kzb * Z - ph())
            return field_rgba(v)

        img = field_image(arr(), mw, mh, C)
        img.add_updater(lambda m: setattr(m, "pixel_array", arr()))
        walls = VGroup(*[DashedLine([C[0] - mw / 2, C[1] + s, 0], [6.1, C[1] + s, 0], color=GREY_B, stroke_width=2)
                         for s in (1, -1)])
        border = Rectangle(width=mw, height=mh, stroke_color=GREY_D, stroke_width=1.5).move_to(C)
        lcore = Tex(r"core $n_k$", font_size=26).move_to([C[0] - 3.4, C[1] + 0.55, 0]).add_background_rectangle(opacity=0.75, buff=0.05)
        lclad = Tex(r"cladding $n_m$", font_size=26).move_to([C[0] - 3.1, C[1] + 1.35, 0]).add_background_rectangle(opacity=0.75, buff=0.05)
        zarr = Arrow([C[0] - 3.2, C[1] - mh / 2 - 0.35, 0], [C[0] - 1.8, C[1] - mh / 2 - 0.35, 0], buff=0, color=GREY_B, stroke_width=3)
        zl = MathTex("z", font_size=28, color=GREY_B).next_to(zarr, RIGHT, buff=0.1)
        pax = Axes(x_range=[-1.3, 1.3, 1], y_range=[-1.7, 1.7, 1], x_length=2.4, y_length=mh,
                   axis_config={"include_ticks": False, "stroke_opacity": 0.6}).move_to([4.75, C[1], 0])
        pl = MathTex(r"E(x)", font_size=28).next_to(pax, DOWN, buff=0.1)
        xl = MathTex(r"x", font_size=28).next_to(pax.y_axis, UP, buff=0.05)
        prof = always_redraw(lambda: ParametricFunction(
            lambda x: pax.c2p((1 - mu.get_value()) * float(st["fa"](x)) + mu.get_value() * float(st["fb"](x)), x),
            t_range=[-1.7, 1.7, 0.01], color=YELLOW, stroke_width=3.5))
        mlab = Tex("fundamental mode", font_size=28, color=YELLOW).move_to([4.75, 1.25, 0])

        eq1 = MathTex(r"E_y=E(x)\,e^{i(\omega t-k_zz)}:\qquad E''+\big(k_l^2-k_z^2\big)E=0", font_size=36).move_to([0, 3.3, 0])
        eq2 = MathTex(r"E,\ \partial_xE\ \text{continuous}\ \Rightarrow\ \gamma=k_x\tan\frac{k_xd}{2}\ \ (\text{even modes})",
                      font_size=34).move_to([0, 2.3, 0])
        with self.say("Wave optics fixes this. Take a slab of thickness d, field along y, travelling along z. In each "
                      "layer, E double prime plus k l squared minus k z squared, times E, is zero, with E and its slope "
                      "continuous at the walls. A guided mode oscillates in the core and decays "
                      "as e to the minus gamma x outside. Matching gives gamma equals k x tan of k x d over two."):
            self.add(img)
            self.play(FadeIn(img), Create(border), Create(walls), FadeIn(lcore), FadeIn(lclad), GrowArrow(zarr),
                      FadeIn(zl), Write(eq1), run_time=2)
            self.play(Create(pax), FadeIn(pl), FadeIn(xl), Create(prof), FadeIn(mlab), run_time=1.5)
            self.wait(self.t_left(0.5))
            self.play(Write(eq2), run_time=2)

        eq3 = MathTex(r"\gamma\to\infty:\quad k_x=\frac{m\pi}{d},\qquad \sin\beta_m=\frac{m\lambda_k}{2d}",
                      font_size=36, color=YELLOW).move_to(eq2)

        def zigzag(m):
            b = np.arcsin(m * 0.8 / 4)
            xs, pts, sgn = C[0] - mw / 2, [], 1
            pts.append([xs, C[1] - 1])
            while pts[-1][0] < C[0] + mw / 2:
                xn = pts[-1][0] + 2 / np.tan(b)
                yn = C[1] + sgn
                if xn > C[0] + mw / 2:
                    xe = C[0] + mw / 2
                    pts.append([xe, pts[-1][1] + sgn * (xe - pts[-1][0]) * np.tan(b)])
                    break
                pts.append([xn, yn])
                sgn = -sgn
            return poly(pts, color=WHITE, width=2.5, opacity=0.85)

        def go_to(m, rt):
            st["fb"], st["kb"] = hard(m), m * PI / 2
            self.play(mu.animate.set_value(1), run_time=rt)
            st["fa"], st["ka"] = st["fb"], st["kb"]
            mu.set_value(0)

        with self.say("If gamma is very large, the field must vanish at the walls, as in a box potential, and k x "
                      "equals m pi over d. Each mode is two plane waves: standing across the guide, travelling along "
                      "it. In ray language that is a zig-zag ray, but only at the angles where sine beta m equals m "
                      "lambda k over two d."):
            self.play(FadeOut(eq2), FadeIn(eq3), run_time=0.8)
            ml = MathTex("m=1", font_size=32, color=YELLOW).move_to(mlab)
            self.play(FadeOut(mlab), FadeIn(ml), run_time=0.4)
            go_to(1, 1.2)
            z = zigzag(1)
            self.play(Create(z), run_time=1.2)
            for m in (2, 3):
                self.wait(self.t_left(0.15))
                self.play(FadeOut(z), Transform(ml, MathTex(f"m={m}", font_size=32, color=YELLOW).move_to(mlab)), run_time=0.4)
                go_to(m, 1.2)
                z = zigzag(m)
                self.play(Create(z), run_time=1.2)
        self.wait(1.0)
        ph.stop()
        self.clear_all()

    # ------------------------------------------------------------------ counting modes
    def mode_count(self):
        G = np.array([-3.7, 0.3, 0])
        rho = ValueTracker(0.4)
        cols = [YELLOW, TEAL_C, ORANGE]
        mlabs = [MathTex(f"m={m}", font_size=26, color=cols[m - 1]) for m in (1, 2, 3)]

        def guide():
            h = 0.5 * rho.get_value()
            g = VGroup(Line([-6.6, G[1] + h, 0], [-0.8, G[1] + h, 0], color=GREY_A, stroke_width=6),
                       Line([-6.6, G[1] - h, 0], [-0.8, G[1] - h, 0], color=GREY_A, stroke_width=6))
            for m in (1, 2, 3):
                op = np.clip((rho.get_value() - m) / 0.15, 0, 1)
                if op <= 0:
                    continue
                xo = -5.6 + 1.45 * (m - 1)
                f = (lambda y, m=m: np.cos(m * PI * y / (2 * h))) if m % 2 else (lambda y, m=m: np.sin(m * PI * y / (2 * h)))
                g.add(ParametricFunction(lambda y, f=f, xo=xo: np.array([xo + 0.5 * f(y), G[1] + y, 0]),
                                         t_range=[-h, h, h / 40], color=cols[m - 1], stroke_width=3.5, stroke_opacity=op))
                g.add(mlabs[m - 1].copy().move_to([xo, G[1] - h - 0.3, 0]).set_opacity(op))
            return g

        gd = always_redraw(guide)
        nl = NumberLine(x_range=[0, 4, 1], length=5.6, include_numbers=True, font_size=26).move_to([-3.7, -2.95, 0])
        nll = MathTex(r"\frac{2d}{\lambda_k}", font_size=30).next_to(nl, RIGHT, buff=0.2)
        nd = always_redraw(lambda: Dot(nl.n2p(rho.get_value()), color=YELLOW, radius=0.1))
        cnt = Integer(0, font_size=34)
        cnt.add_updater(lambda m: m.set_value(int(np.ceil(rho.get_value()) - 1) if rho.get_value() > 1 else 0))
        cntl = VGroup(Tex("guided modes:", font_size=30), cnt).arrange(RIGHT, buff=0.15).move_to([-3.7, 3.3, 0])
        cnt.add_updater(lambda m: m.next_to(cntl[0], RIGHT, buff=0.15))

        cx = 3.7
        r1 = MathTex(r"k_z=\sqrt{k_k^2-\Big(\frac{m\pi}{d}\Big)^2}\ \text{real}\ \Rightarrow\ m<\frac{2d}{\lambda_k}",
                     font_size=34).move_to([cx, 2.9, 0])
        r2 = MathTex(r"\lambda_k=\lambda_0/n_k\quad(\text{in the core})", font_size=30, color=GREY_B).move_to([cx, 1.85, 0])
        r3 = MathTex(r"\text{single mode: }\ 1<\frac{2dn_k}{\lambda_0}<2", font_size=34, color=YELLOW).move_to([cx, 0.95, 0])
        r4 = Tex(r"model ignores $n_m$: a real slab\\always guides its lowest mode", font_size=28, color=ORANGE).move_to([cx, -0.2, 0])
        r5 = MathTex(r"\text{round fibre: }\ d<\frac{0.76\,\lambda_0}{\sqrt{n_k^2-n_m^2}}", font_size=34).move_to([cx, -1.55, 0])
        r6 = MathTex(r"1.55\ \mu\text{m},\ \mathrm{NA}=0.24:\ \ d<4.9\ \mu\text{m}", font_size=30, color=GREY_B).move_to([cx, -2.6, 0])
        with self.say("Requiring k z to be real limits the modes: m stays below two d over lambda k, the wavelength in the "
                      "core. Between half a lambda k and one lambda k only one mode runs. This count ignores the cladding; "
                      "a real slab always guides its lowest mode. One mode means no modal dispersion. A round fibre is "
                      "single mode for d below zero point seven six lambda zero over the numerical aperture: about five "
                      "micrometres."):
            self.play(Create(nl), FadeIn(nll), FadeIn(cntl), Write(r1), run_time=1.5)
            self.add(gd, nd)
            self.play(rho.animate.set_value(1.5), FadeIn(r2), run_time=self.t_left(0.2))
            self.play(FadeIn(r3), run_time=0.8)
            self.play(rho.animate.set_value(3.6), run_time=self.t_left(0.3))
            self.play(FadeIn(r4), run_time=0.8)
            self.wait(self.t_left(0.35))
            self.play(Write(r5), rho.animate.set_value(1.6), run_time=1.5)
            self.play(FadeIn(r6), run_time=0.8)
        self.wait(0.4)
        self.clear_all()

    # ------------------------------------------------------------------ worked example: metal guide
    def metal_guide(self):
        Rc = np.array([-4.3, 1.7, 0])
        rect = Rectangle(width=22.9 * 0.12, height=10.2 * 0.12, stroke_color=GREY_A, stroke_width=7).move_to(Rc)
        Ev = Arrow(Rc + DOWN * 0.45, Rc + UP * 0.45, buff=0, color=EC, stroke_width=6, max_tip_length_to_length_ratio=0.3)
        El = MathTex(r"\mathbf E", font_size=30, color=EC).next_to(Ev, RIGHT, buff=0.08)
        br = Brace(rect, DOWN, buff=0.12)
        brl = MathTex(r"d=22.9\ \text{mm}", font_size=28).next_to(br, DOWN, buff=0.08)
        cx = 3.3
        rows = [MathTex(r"10\ \text{GHz}:\ \ \lambda_0=3.00\ \text{cm}", font_size=32),
                MathTex(r"\frac{2d}{\lambda_0}=1.53\ \Rightarrow\ \text{only } m=1", font_size=32),
                MathTex(r"\sin\beta_1=\frac{\lambda_0}{2d}=0.655,\quad \beta_1=40.9^\circ", font_size=32),
                MathTex(r"d=10.2\ \text{mm}<\frac{\lambda_0}{2}:\ \ k_z=-i\kappa", font_size=32, color=YELLOW),
                MathTex(r"\kappa=\sqrt{(\pi/d)^2-k_0^2}=226\ \text{m}^{-1}", font_size=32),
                MathTex(r"1/\kappa=4.4\ \text{mm},\qquad 8.69\,\kappa=19.6\ \text{dB/cm}", font_size=32, color=YELLOW)]
        for r, y in zip(rows, [2.95, 2.0, 1.05, -0.2, -1.15, -2.05]):
            r.move_to([cx, y, 0])
        # top view of the 22.9 mm guide: TE mode m = 1, E ~ sin(pi x/d) cos(k_z z - w t), zig-zag at 40.9 deg to z
        sc = 0.12
        Wv, Hv = 5.2, 22.9 * sc
        Cv = np.array([-4.1, -0.6 - Hv / 2, 0])
        kzv = 2 * PI / (30.0 / np.cos(np.radians(40.9)) * sc)
        Zg, Xg = np.meshgrid(np.linspace(0, Wv, 260), np.linspace(Hv, 0, 140))
        ph = Ticker(self, 4.0)
        tv = lambda: field_rgba(np.sin(PI * Xg / Hv) * np.cos(kzv * Zg - ph()))
        timg = field_image(tv(), Wv, Hv, Cv)
        timg.add_updater(lambda m: setattr(m, "pixel_array", tv()))
        tw = VGroup(*[Line([Cv[0] - Wv / 2, Cv[1] + s * Hv / 2, 0], [Cv[0] + Wv / 2, Cv[1] + s * Hv / 2, 0], color=GREY_A, stroke_width=5)
                      for s in (1, -1)])
        z0, zz, up = Cv[0] - Wv / 2, [], True
        tz = Hv / np.tan(np.radians(40.9))
        pts = [[z0, Cv[1] - Hv / 2]]
        while pts[-1][0] < Cv[0] + Wv / 2 - 1e-6:
            zn = min(pts[-1][0] + tz, Cv[0] + Wv / 2)
            frac = (zn - pts[-1][0]) / tz
            yn = pts[-1][1] + (1 if up else -1) * frac * Hv
            pts.append([zn, yn])
            up = not up
        tzig = poly(pts, color=WHITE, width=2.5)
        tlab = Tex(r"top view along $z$: mode $m=1$", font_size=22, color=GREY_B).move_to([Cv[0], -0.35, 0])
        with self.say("With metal walls the hard-wall model is exact. Microwaves at ten gigahertz, lambda three "
                      "centimetres, in a guide twenty-two point nine millimetres wide: two d over lambda is one point "
                      "five three, so only m equals one runs, zig-zagging at forty-one degrees."):
            self.play(Create(rect), GrowArrow(Ev), FadeIn(El), GrowFromCenter(br), FadeIn(brl), FadeIn(rows[0]), run_time=1.5)
            self.add(timg)
            self.play(FadeIn(timg), Create(tw), FadeIn(tlab), FadeIn(rows[1]), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(rows[2]), Create(tzig), run_time=min(1.5, self.t_left()))
            self.wait(self.t_left())
        ph.stop()
        timg.clear_updaters()

        kap = PI / 10.2 * np.sqrt(1 - (2 * 10.2 / 30.0) ** 2)          # 1/mm
        dax = Axes(x_range=[0, 20, 5], y_range=[0, 1, 0.5], x_length=5.4, y_length=1.9,
                   axis_config={"include_ticks": True, "font_size": 22},
                   x_axis_config={"numbers_to_include": [0, 5, 10, 15, 20]},
                   y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([-3.6, -2.1, 0])
        dxl = MathTex(r"z\ (\text{mm})", font_size=24).next_to(dax.x_axis, RIGHT, buff=0.1)
        dyl = MathTex(r"P/P_0", font_size=26).next_to(dax.y_axis, UP, buff=0.1)
        dc = dax.plot(lambda z: np.exp(-2 * kap * z), x_range=[0, 20, 0.05], color=TEAL_C, stroke_width=3.5)
        mk = DashedLine(dax.c2p(1 / kap, 0), dax.c2p(1 / kap, np.exp(-2)), color=YELLOW)
        mkl = MathTex(r"1/\kappa", font_size=24, color=YELLOW).next_to(dax.c2p(1 / kap, np.exp(-2)), UR, buff=0.08)
        with self.say("Turn the guide by ninety degrees. Now d is ten point two millimetres, less than half a "
                      "wavelength. k z becomes imaginary: the field decays over four point four millimetres, and the "
                      "power drops by almost twenty decibels per centimetre."):
            br2 = Brace(Rectangle(width=10.2 * 0.12, height=22.9 * 0.12).move_to(Rc), DOWN, buff=0.12)
            brl2 = MathTex(r"d=10.2\ \text{mm}", font_size=28).next_to(br2, DOWN, buff=0.08)
            self.play(Rotate(rect, PI / 2), Transform(br, br2), Transform(brl, brl2),
                      FadeOut(timg), FadeOut(tw), FadeOut(tzig), FadeOut(tlab), run_time=1.5)
            self.play(FadeIn(rows[3]), run_time=0.8)
            self.play(Create(dax), FadeIn(dxl), FadeIn(dyl), Create(dc), FadeIn(rows[4]), run_time=1.5)
            self.play(Create(mk), FadeIn(mkl), FadeIn(rows[5]), run_time=1)
        self.wait(0.8)
        self.clear_all()


# =========================================================================== 8
def sigma_rel(x, g=0.1):
    """Dipole cross-section in units of the Thomson value, x = omega/omega0, gamma = g*omega0."""
    return x ** 4 / ((x ** 2 - 1) ** 2 + (g * x) ** 2)


class E3Ch08Scattering(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c08"
    TITLE = "Scattering"

    def construct(self):
        self.intro("Streuung",
                   "A driven electron re-radiates the light that drives it. Where that light goes, and how strongly "
                   "it depends on colour, explains the blue sky, the red sunset and the polarisation of skylight.")
        self.dipole()
        self.regimes()
        self.sky()
        self.polarisation()
        self.outro([
            (r"$\frac{\mathrm dP}{\mathrm d\Omega}\propto\omega^4\sin^2\theta$ far below resonance: Rayleigh, "
             r"$\propto\lambda^{-4}$",
             "Far below resonance a small scatterer radiates as omega to the fourth, sine squared theta: "
             "Rayleigh scattering."),
            (r"$\sigma=P_\text{scat}/I_\text{in}$; free electron: $\sigma_T=\frac{8\pi}{3}r_e^2=0.67$ barn",
             "The cross-section is scattered power over incident intensity; a free electron has the Thomson value."),
            (r"direct beam $I_0e^{-\tau}$, $\tau=N\sigma L$: blue sky, red sunset",
             "The direct beam falls as e to the minus N sigma L: the sky is blue, the setting Sun red."),
            (r"scattered through $90^\circ$: fully polarised; $P=\frac{\sin^2\varphi}{1+\cos^2\varphi}$",
             "Light scattered through ninety degrees is fully polarised."),
        ])

    # ------------------------------------------------------------------ the radiating dipole
    def dipole(self):
        D = np.array([-3.6, -0.7, 0])
        ph = Ticker(self, 4.0)
        lam = 0.8
        inc = always_redraw(lambda: ParametricFunction(
            lambda x: np.array([x, D[1] + 0.4 * np.cos(2 * PI * x / lam - ph()), 0]),
            t_range=[-6.9, D[0] - 0.45, 0.02], color=EC, stroke_width=3))
        incl = Tex(r"incident, $\mathbf E$ vertical", font_size=26, color=EC).move_to([-5.6, D[1] - 0.75, 0])
        axisl = DashedLine(D + DOWN * 1.2, D + UP * 1.2, color=GREY_B, stroke_width=2)
        el = always_redraw(lambda: Dot(D + UP * 0.35 * np.cos(ph()), color=BLUE_C, radius=0.11))

        def rings():
            g = VGroup()
            nseg = 40
            for j in range(3):
                rr = 0.4 + ((ph() / (2 * PI)) * lam + lam * j) % 2.4
                fade = 1 - (rr - 0.4) / 2.4
                for i in range(nseg):
                    a0 = TAU * i / nseg
                    op = np.cos(a0 + PI / nseg) ** 2 * fade
                    if op > 0.03:
                        g.add(Arc(radius=rr, start_angle=a0, angle=TAU / nseg, arc_center=D, color=YELLOW,
                                  stroke_width=3, stroke_opacity=op))
            return g

        rg = always_redraw(rings)
        P = np.array([3.5, -0.7, 0])
        lobe = ParametricFunction(lambda t: P + 2.1 * np.cos(t) ** 2 * np.array([np.cos(t), np.sin(t), 0]),
                                  t_range=[0, TAU, 0.01], color=TEAL_C, stroke_width=3.5)
        lobe.set_fill(TEAL_C, opacity=0.2)
        pax = DashedLine(P + DOWN * 1.6, P + UP * 1.6, color=GREY_B, stroke_width=2)
        paxl = Tex(r"dipole axis\\$=$ polarisation", font_size=24, color=GREY_B).next_to(P + UP * 1.6, UP, buff=0.08)
        th0 = np.radians(55)
        dirv = np.array([np.sin(th0), np.cos(th0), 0])
        rv = Arrow(P, P + 2.1 * np.sin(th0) ** 2 * dirv, buff=0, color=WHITE, stroke_width=3, max_tip_length_to_length_ratio=0.15)
        tharc = Arc(radius=0.55, start_angle=PI / 2, angle=-th0, arc_center=P, color=WHITE)
        thl = MathTex(r"\theta", font_size=28).move_to(P + 0.8 * np.array([np.sin(th0 / 2), np.cos(th0 / 2), 0]))
        s2 = MathTex(r"\propto\sin^2\theta", font_size=32, color=TEAL_C).move_to(P + np.array([1.9, -1.7, 0]))
        eq = MathTex(r"\frac{\mathrm dP}{\mathrm d\Omega}\propto\frac{\omega^4\,\sin^2\theta}{(\omega^2-\omega_0^2)^2+\gamma^2\omega^2}",
                     font_size=42).move_to([0, 3.1, 0])
        with self.say("For a scatterer much smaller than the wavelength, the light field drives a bound electron, "
                      "the Lorentz oscillator. The oscillating dipole radiates with the pattern sine squared theta, "
                      "where theta is measured from the dipole axis, the polarisation of the incoming light: nothing "
                      "along the axis, most perpendicular to it. And since the radiated field follows the acceleration, "
                      "the power carries omega to the fourth, divided by the resonance denominator of the oscillator."):
            self.add(inc, el)
            self.play(FadeIn(incl), Create(axisl), run_time=1)
            self.add(rg)
            self.wait(self.t_left(0.25))
            self.play(Create(pax), FadeIn(paxl), Create(lobe), run_time=2)
            self.play(GrowArrow(rv), Create(tharc), FadeIn(thl), FadeIn(s2), run_time=1.5)
            self.wait(self.t_left(0.45))
            self.play(Write(eq), run_time=min(3.0, self.t_left()))
        self.wait(0.5)
        ph.stop()
        self.clear_all()

    # ------------------------------------------------------------------ Rayleigh, resonance, Thomson
    def regimes(self):
        ax = Axes(x_range=[-1.5, 1.5, 0.5], y_range=[-6, 3, 1], x_length=7.4, y_length=5.2,
                  axis_config={"include_ticks": False}).move_to([-2.4, -0.4, 0])
        xt = VGroup(*[MathTex(t, font_size=26).next_to(ax.c2p(v, -6), DOWN, buff=0.15)
                      for v, t in [(-1, "0.1"), (0, "1"), (1, "10")]])
        yt = VGroup(*[MathTex(rf"10^{{{v}}}", font_size=24).next_to(ax.c2p(-1.5, v), LEFT, buff=0.12)
                      for v in (-6, -4, -2, 0, 2)])
        xl = MathTex(r"\omega/\omega_0", font_size=28).next_to(ax.c2p(1.5, -6), UR, buff=0.1)
        yl = MathTex(r"\sigma/\sigma_T", font_size=28).next_to(ax.c2p(-1.5, 3), RIGHT, buff=0.15)
        lf = lambda x: np.log10(sigma_rel(10 ** x))
        cur = ax.plot(lf, x_range=[-1.5, 1.5, 0.004], color=BLUE_C, stroke_width=3.5)
        th = DashedLine(ax.c2p(-1.5, 0), ax.c2p(1.5, 0), color=GREY_B, stroke_width=2)
        xv = ValueTracker(-1.45)
        dot = always_redraw(lambda: Dot(ax.c2p(xv.get_value(), lf(xv.get_value())), color=YELLOW, radius=0.1))
        lr = Tex(r"Rayleigh $\propto\omega^4$", font_size=28, color=YELLOW).move_to(ax.c2p(-0.75, -4.6))
        lres = Tex(r"resonance $(\omega_0/\gamma)^2$", font_size=28, color=YELLOW).move_to(ax.c2p(0.55, 2.6))
        lt = Tex(r"Thomson", font_size=28, color=YELLOW).move_to(ax.c2p(1.05, 0.55))
        cx = 4.6
        r1 = MathTex(r"\sigma=\frac{P_\text{scat}}{I_\text{in}}", font_size=40).move_to([cx, 2.7, 0])
        r1l = Tex("cross-section: an area", font_size=26, color=GREY_B).next_to(r1, DOWN, buff=0.15)
        r2 = MathTex(r"\sigma_T=\frac{8\pi}{3}\,r_e^2=0.67\ \text{barn}", font_size=36).move_to([cx, 0.9, 0])
        r3 = MathTex(r"r_e=\frac{e^2}{4\pi\varepsilon_0m_ec^2}=2.8\ \text{fm}", font_size=32).move_to([cx, -0.1, 0])
        r4 = MathTex(r"\text{Rayleigh: }\ \sigma=\sigma_T\Big(\frac{\omega}{\omega_0}\Big)^4", font_size=32).move_to([cx, -1.4, 0])
        r5 = MathTex(r"1\ \text{barn}=10^{-28}\ \text{m}^2", font_size=26, color=GREY_B).move_to([cx, -2.4, 0])
        with self.say("Divide the scattered power by the incident intensity and you get the cross-section, "
                      "Streuquerschnitt: an area. Far below resonance, sigma grows as omega to the fourth: Rayleigh "
                      "scattering. At resonance it peaks; that is how atoms in the Sun's atmosphere carve out the "
                      "Fraunhofer lines. Far above, the electron is effectively free, and sigma levels off at the "
                      "Thomson value, eight pi over three r e squared, zero point six seven barn."):
            self.play(Create(ax), FadeIn(xt), FadeIn(yt), FadeIn(xl), FadeIn(yl), Write(r1), FadeIn(r1l), run_time=1.5)
            self.play(Create(cur), run_time=1.5)
            self.add(dot)
            self.play(xv.animate.set_value(-0.6), FadeIn(lr), FadeIn(r4), run_time=self.t_left(0.25))
            self.play(xv.animate.set_value(0.0), FadeIn(lres), run_time=self.t_left(0.35))
            self.play(xv.animate.set_value(1.4), Create(th), FadeIn(lt), run_time=self.t_left(0.5))
            self.play(Write(r2), FadeIn(r3), FadeIn(r5), run_time=min(2.5, self.t_left()))
        self.wait(0.5)
        self.clear_all()

    # ------------------------------------------------------------------ blue sky, red sunset
    def sky(self):
        tau = lambda lam: 0.09 * (550 / lam) ** 4
        m = ValueTracker(1.0)
        ax = Axes(x_range=[400, 700, 50], y_range=[0, 1.1, 0.5], x_length=6.0, y_length=3.3,
                  axis_config={"include_ticks": True, "font_size": 22},
                  x_axis_config={"numbers_to_include": [400, 500, 600, 700]},
                  y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([-3.3, -1.2, 0])
        xl = MathTex(r"\lambda\ (\text{nm})", font_size=24).next_to(ax.x_axis, DOWN, buff=0.4).align_to(ax.x_axis, RIGHT)
        tr = always_redraw(lambda: ax.plot(lambda l: np.exp(-m.get_value() * tau(l)), x_range=[400, 700, 2],
                                           color=WHITE, stroke_width=3.5))
        sk = DashedVMobject(ax.plot(lambda l: (400 / l) ** 4, x_range=[400, 700, 2], color=BLUE_C, stroke_width=3), num_dashes=40)
        trl = Tex("direct sunlight", font_size=26).move_to(ax.c2p(470, 1.22))
        skl = Tex(r"scattered (sky) $\propto\lambda^{-4}$", font_size=26, color=BLUE_C).move_to(ax.c2p(625, 1.22))
        f1 = MathTex(r"\sigma\propto\lambda^{-4}:\ \ \Big(\frac{800}{400}\Big)^4=16", font_size=38).move_to([-3.3, 3.2, 0])
        f2 = MathTex(r"I=I_0\,e^{-\tau},\qquad \tau=N\sigma L", font_size=38).move_to([3.6, 3.2, 0])
        Ob = np.array([3.6, -1.9, 0])
        ground = Line([1.0, Ob[1], 0], [6.9, Ob[1], 0], color=GREEN_E, stroke_width=4)
        air = Rectangle(width=5.9, height=1.0, stroke_width=0, fill_color=BLUE_E, fill_opacity=0.35).move_to([3.95, Ob[1] + 0.5, 0])
        obs = Dot(Ob, color=WHITE, radius=0.08)

        def sun_color():
            t = np.array([np.exp(-m.get_value() * tau(l)) for l in (650, 550, 450)])
            t = t / t.max()
            return "#%02x%02x%02x" % tuple(int(255 * v) for v in t)

        def sun():
            e = np.arcsin(1 / m.get_value())
            p = Ob + 3.0 * np.array([np.cos(e), np.sin(e), 0])
            return VGroup(Line(p, Ob, color=YELLOW, stroke_width=2, stroke_opacity=0.7),
                          Circle(radius=0.3, stroke_width=0, fill_color=sun_color(), fill_opacity=1).move_to(p))

        sn = always_redraw(sun)
        mread = readout(r"\text{path}\times", lambda: m.get_value(), decimals=0, font_size=30).move_to([1.85, 0.75, 0])
        n1 = MathTex(r"\text{zenith: }\ 72\%\ (400\ \text{nm}),\ \ 97\%\ (700\ \text{nm})", font_size=28).move_to([3.95, -2.65, 0])
        n2 = MathTex(r"\text{path}\times10\text{: }\ 4\%\ (400\ \text{nm}),\ \ 71\%\ (700\ \text{nm})", font_size=28,
                     color=ORANGE).move_to([3.95, -3.35, 0])
        with self.say("Air molecules resonate in the ultraviolet, so visible light is Rayleigh scattered: four hundred "
                      "nanometres scatters sixteen times more than eight hundred. Away from the Sun you see only "
                      "scattered light, so the sky is blue. The direct beam loses it: I equals I zero e to the minus "
                      "tau, with the optical depth tau equals N sigma L."):
            self.play(Write(f1), Create(ax), FadeIn(xl), run_time=1.5)
            self.play(Create(sk), FadeIn(skl), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(Write(f2), Create(tr), FadeIn(trl), FadeIn(ground), FadeIn(air), FadeIn(obs), run_time=1.5)
            self.add(sn)
            self.play(FadeIn(mread), run_time=min(1.0, self.t_left()))
        with self.say("From the zenith tau is about zero point three at four hundred nanometres and zero point zero "
                      "three at seven hundred: most light gets through. With the Sun low, the path is ten times "
                      "longer: four percent survives at four hundred nanometres, seventy-one percent at seven hundred. "
                      "The setting Sun is red."):
            self.play(FadeIn(n1), run_time=1)
            self.wait(self.t_left(0.3))
            self.play(m.animate.set_value(10), run_time=self.t_left(0.6))
            self.play(FadeIn(n2), run_time=1)
        self.wait(0.5)
        self.clear_all()

    # ------------------------------------------------------------------ polarisation of skylight
    def polarisation(self):
        S = np.array([-3.6, -0.9, 0])
        phi = ValueTracker(np.radians(30))
        beam = Arrow([-6.8, S[1], 0], S + LEFT * 0.35, buff=0, color=YELLOW, stroke_width=5)
        beaml = Tex("unpolarised", font_size=26, color=YELLOW).next_to(beam, DOWN, buff=0.1)
        ppar = DoubleArrow(S + DOWN * 0.6, S + UP * 0.6, buff=0, color=RED_C, stroke_width=4, tip_length=0.15)
        pparl = MathTex(r"p_\parallel", font_size=28, color=RED_C).next_to(ppar, LEFT, buff=0.08).shift(UP * 0.35)
        pperp = VGroup(Circle(radius=0.13, color=BLUE_C, stroke_width=3), Dot(radius=0.04, color=BLUE_C)).move_to(S + RIGHT * 0.45 + DOWN * 0.3)
        pperpl = MathTex(r"p_\perp", font_size=28, color=BLUE_C).next_to(pperp, DOWN, buff=0.08)

        def obs():
            p = phi.get_value()
            d = np.array([np.cos(p), np.sin(p), 0])
            return VGroup(Arrow(S + 0.75 * d, S + 2.7 * d, buff=0, color=WHITE, stroke_width=4, max_tip_length_to_length_ratio=0.12),
                          Arc(radius=0.95, start_angle=0, angle=p, arc_center=S, color=GREY_B),
                          MathTex(r"\varphi", font_size=28).move_to(S + 1.25 * np.array([np.cos(p / 2), np.sin(p / 2), 0])))

        ob = always_redraw(obs)
        base = -3.3
        bars = always_redraw(lambda: VGroup(
            Rectangle(width=0.45, height=1.6, stroke_width=0, fill_color=BLUE_C, fill_opacity=0.85).move_to([-1.2, base, 0], aligned_edge=DOWN),
            Rectangle(width=0.45, height=max(0.01, 1.6 * np.cos(phi.get_value()) ** 2), stroke_width=0, fill_color=RED_C,
                      fill_opacity=0.85).move_to([-0.55, base, 0], aligned_edge=DOWN)))
        barl = VGroup(MathTex(r"I_\perp", font_size=26, color=BLUE_C).move_to([-1.2, base - 0.3, 0]),
                      MathTex(r"I_\parallel", font_size=26, color=RED_C).move_to([-0.55, base - 0.3, 0]))
        ax = Axes(x_range=[0, 180, 45], y_range=[0, 1, 0.5], x_length=5.2, y_length=3.0,
                  axis_config={"include_ticks": True, "font_size": 22},
                  x_axis_config={"numbers_to_include": [0, 90, 180]},
                  y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([3.9, -0.9, 0])
        xl = MathTex(r"\varphi\ (^\circ)", font_size=24).next_to(ax.x_axis, DOWN, buff=0.4).align_to(ax.x_axis, RIGHT)
        Pf = lambda d: np.sin(np.radians(d)) ** 2 / (1 + np.cos(np.radians(d)) ** 2)
        cur = ax.plot(Pf, x_range=[0, 180, 1], color=TEAL_C, stroke_width=3.5)
        pl = MathTex(r"P", font_size=28, color=TEAL_C).next_to(ax.c2p(0, 1), RIGHT, buff=0.15)
        dot = always_redraw(lambda: Dot(ax.c2p(np.degrees(phi.get_value()), Pf(np.degrees(phi.get_value()))), color=YELLOW, radius=0.09))
        eq = MathTex(r"P(\varphi)=\frac{I_\perp-I_\parallel}{I_\perp+I_\parallel}=\frac{\sin^2\varphi}{1+\cos^2\varphi}",
                     font_size=40).move_to([0, 3.0, 0])
        with self.say("Sunlight is unpolarised, so it drives dipoles in every direction across the beam. Look at "
                      "ninety degrees to the Sun: the dipole in the scattering plane points straight at you and sends "
                      "nothing, so the light is fully polarised. In general the degree of polarisation is sine squared "
                      "phi over one plus cosine squared phi."):
            self.play(GrowArrow(beam), FadeIn(beaml), GrowFromCenter(ppar), FadeIn(pparl), FadeIn(pperp), FadeIn(pperpl), run_time=1.5)
            self.add(ob, bars)
            self.play(FadeIn(barl), Create(ax), FadeIn(xl), Create(cur), FadeIn(pl), run_time=1.5)
            self.add(dot)
            self.play(phi.animate.set_value(np.radians(90)), run_time=self.t_left(0.35))
            self.play(Write(eq), run_time=2)
            self.play(phi.animate.set_value(np.radians(150)), run_time=self.t_left(0.6))
            self.play(phi.animate.set_value(np.radians(90)), run_time=self.t_left())
        self.wait(0.8)
        self.clear_all()


# =========================================================================== 9
class E3Ch09GeometricOptics(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c09"
    TITLE = "Geometric optics"

    def construct(self):
        self.intro("Geometrische Optik",
                   "When everything is much larger than the wavelength, light travels as rays. One principle and one "
                   "approximation give the imaging equation of mirrors and lenses, and two by two matrices handle "
                   "whole systems.")
        self.fermat()
        self.mirror()
        self.thin_lens()
        self.matrices()
        self.outro([
            (r"Fermat: $\delta\!\int n\,\mathrm ds=0$ $\Rightarrow$ $n_1\sin\alpha=n_2\sin\beta$",
             "Fermat's principle, a stationary optical path, gives Snell's law."),
            (r"$\frac1g+\frac1b=\frac1f$, $\ V_T=-\frac bg$; mirror $f=r/2$ (script: $f=-R/2$, $R<0$)",
             "Mirrors and lenses share one imaging equation."),
            (r"thin lens: $\Delta\alpha=\frac xf$, $\ \frac1f=(n-1)\big(\frac1{R_1}-\frac1{R_2}\big)$",
             "A thin lens bends a ray by x over f."),
            (r"matrices: first element on the right; $C=-\frac1f$, $B=0$ means imaging",
             "Matrices multiply with the first element on the right; C is minus one over f."),
        ])

    # ------------------------------------------------------------------ Fermat
    def fermat(self):
        yI, n1, n2 = 0.4, 1.0, 1.5
        Q, P = np.array([-6.1, 2.9]), np.array([-1.3, -2.9])
        W = lambda x: n1 * np.hypot(x - Q[0], Q[1] - yI) + n2 * np.hypot(P[0] - x, yI - P[1])
        xo = minimize_scalar(W, bounds=(Q[0], P[0]), method="bounded").x
        glass = Rectangle(width=6.8, height=yI + 3.9, stroke_width=0, fill_color=GLASS, fill_opacity=0.45)
        glass.move_to([-3.5, (yI - 3.9) / 2, 0])
        surf = Line([-6.9, yI, 0], [-0.1, yI, 0], color=GREY_B)
        nl = VGroup(MathTex(r"n_1=1", font_size=28).move_to([-0.8, yI + 0.3, 0]),
                    MathTex(r"n_2=1.5", font_size=28).move_to([-0.8, yI - 0.3, 0]))
        q, p = Dot([*Q, 0]), Dot([*P, 0])
        ql = MathTex("Q", font_size=30).next_to(q, LEFT, buff=0.1)
        pl = MathTex("P", font_size=30).next_to(p, LEFT, buff=0.1)
        straight = DashedLine([*Q, 0], [*P, 0], color=GREY_C, stroke_width=2)
        x = ValueTracker(-5.4)

        def path():
            X = np.array([x.get_value(), yI, 0])
            al = np.arctan2(X[0] - Q[0], Q[1] - yI)
            be = np.arctan2(P[0] - X[0], yI - P[1])
            return VGroup(poly([Q, X, P], color=YELLOW, width=4),
                          DashedLine(X + UP * 1.2, X + DOWN * 1.2, color=GREY_B, stroke_width=2),
                          Arc(radius=0.55, start_angle=PI / 2, angle=al, arc_center=X, color=WHITE),
                          Arc(radius=0.55, start_angle=-PI / 2, angle=be, arc_center=X, color=WHITE))

        pa = always_redraw(path)
        xs = np.linspace(-5.6, -1.6, 200)
        Ws = W(xs)
        ax = Axes(x_range=[0, 4, 1], y_range=[np.floor(Ws.min() * 10) / 10 - 0.1, Ws.max() + 0.1, 0.5],
                  x_length=5.6, y_length=3.2, axis_config={"include_ticks": False}).move_to([3.6, -1.0, 0])
        axl = Tex("crossing point on the surface", font_size=24, color=GREY_B).next_to(ax.x_axis, DOWN, buff=0.15)
        ayl = MathTex(r"W=\int n\,\mathrm ds", font_size=28).next_to(ax.y_axis, UP, buff=0.1).shift(RIGHT * 0.7)
        cur = ax.plot(lambda u: W(u - 5.6), x_range=[0, 4, 0.02], color=TEAL_C, stroke_width=3.5)
        dot = always_redraw(lambda: Dot(ax.c2p(x.get_value() + 5.6, W(x.get_value())), color=YELLOW, radius=0.09))
        fer = MathTex(r"\delta\!\int_S n(\mathbf r)\,\mathrm ds=0", font_size=44).move_to([3.6, 3.1, 0])

        def sines():
            X = x.get_value()
            sa = (X - Q[0]) / np.hypot(X - Q[0], Q[1] - yI)
            sb = (P[0] - X) / np.hypot(P[0] - X, yI - P[1])
            return n1 * sa, n2 * sb

        ra = readout(r"n_1\sin\alpha=", lambda: sines()[0], decimals=3, font_size=30).move_to([2.5, 1.95, 0])
        rb = readout(r"n_2\sin\beta=", lambda: sines()[1], decimals=3, font_size=30).move_to([5.3, 1.95, 0])
        with self.say("Fermat's principle: light takes the path whose optical length, the integral of n d s, is stationary. "
                      "Slide the crossing point along the surface and watch the optical length. It is smallest exactly "
                      "where n one sine alpha equals n two sine beta: Snell's law is Fermat's principle at one surface."):
            self.play(FadeIn(glass), Create(surf), FadeIn(nl), FadeIn(q), FadeIn(p), FadeIn(ql), FadeIn(pl),
                      Create(straight), Write(fer), run_time=1.5)
            self.add(pa)
            self.play(Create(ax), FadeIn(axl), FadeIn(ayl), Create(cur), FadeIn(ra), FadeIn(rb), run_time=1.5)
            self.add(dot)
            self.play(x.animate.set_value(-1.8), run_time=self.t_left(0.35))
            self.play(x.animate.set_value(xo), run_time=self.t_left(0.35), rate_func=smooth)
            self.play(Circumscribe(VGroup(ra, rb), color=YELLOW), run_time=1.5)
        self.wait(0.4)
        self.clear_all()

    # ------------------------------------------------------------------ the spherical mirror, exactly
    def mirror(self):
        M, r = np.array([-2.0, -0.3]), 5.0
        S = M + np.array([r, 0])
        F = M + np.array([r / 2, 0])
        axis = Line([-6.8, M[1], 0], [S[0] + 0.3, M[1], 0], color=GREY_C)
        arc = Arc(radius=r, start_angle=-0.72, angle=1.44, arc_center=[*M, 0], color=GREY_A, stroke_width=7)
        md, fd = Dot([*M, 0], color=WHITE), Dot([*F, 0], color=BLUE_C, radius=0.09)
        ml = MathTex("M", font_size=28).next_to(md, DOWN, buff=0.12)
        fl = MathTex("F", font_size=28, color=BLUE_C).next_to(fd, DOWN, buff=0.12)

        def ray(h):
            th = np.arcsin(h / r)
            Pm = M + r * np.array([np.cos(th), np.sin(th)])
            d = np.array([-np.cos(2 * th), -np.sin(2 * th)])
            tc = h / np.sin(2 * th)
            col = interpolate_color(YELLOW, RED_C, (abs(h) - 0.6) / 2.4)
            return poly([[-6.7, M[1] + h], Pm, Pm + 1.3 * tc * d], color=col, width=2.5)

        hs = [0.6, 1.2, 1.8, 2.4, 3.0]
        inner = VGroup(*[ray(s * h) for h in hs[:1] for s in (1, -1)])
        outer = VGroup(*[ray(s * h) for h in hs[1:] for s in (1, -1)])
        ex = MathTex(r"z_s=r\Big(1-\frac{1}{2\cos\theta}\Big),\quad \sin\theta=\frac hr", font_size=36).move_to([-2.6, 3.35, 0])
        cx = 5.3
        sh = MathTex(r"f-z_s\approx\frac{h^2}{4r}", font_size=34).move_to([cx, 2.2, 0])
        par = MathTex(r"h\to0:\ \ f=\frac r2", font_size=34, color=BLUE_C).move_to([cx, 1.0, 0])
        ie = MathTex(r"\frac1g+\frac1b=\frac1f", font_size=40, color=YELLOW).move_to([cx, -1.0, 0])
        pit = Tex(r"script: $R<0$ for a concave\\mirror, $f=-R/2$; sheets: $f=r/2$", font_size=24, color=ORANGE).move_to([4.75, -2.4, 0])
        with self.say("Now a concave mirror of radius r, traced exactly. A ray at height h crosses the axis at r times one "
                      "minus one over two cosine theta, with sine theta equal to h over r. Outer rays cross too close to "
                      "the mirror, short of the focus by about h squared over four r."):
            self.play(Create(axis), Create(arc), FadeIn(md), FadeIn(ml), run_time=1.2)
            self.play(LaggedStart(*[Create(m) for m in [*inner, *outer]], lag_ratio=0.12), run_time=3)
            self.play(Write(ex), run_time=2)
            self.play(FadeIn(sh), run_time=min(1.0, self.t_left()))
        with self.say("Close to the axis all rays meet in the focus, f equals r over two, and an object at distance g is "
                      "imaged at b, with one over g plus one over b equals one over f. Careful: the script counts a concave "
                      "radius negative, so f equals minus R over two."):
            self.play(outer.animate.set_stroke(opacity=0.15), FadeIn(fd), FadeIn(fl), FadeIn(par), run_time=1.5)
            self.wait(self.t_left(0.35))
            self.play(Write(ie), run_time=1.5)
            self.play(FadeIn(pit), run_time=min(1.0, self.t_left()))
        self.wait(0.4)
        self.clear_all()

    # ------------------------------------------------------------------ the thin lens, live
    def thin_lens(self):
        LX, AY, s, f, G = -1.6, 0.2, 0.16, 10.0, 0.8       # s: screen units per cm
        fs = f * s
        axis = Line([-6.9, AY, 0], [6.9, AY, 0], color=GREY_C)
        lens = DoubleArrow([LX, AY - 2.5, 0], [LX, AY + 2.5, 0], buff=0, color=BLUE_C, stroke_width=4, tip_length=0.2)
        F1, F2 = Dot([LX - fs, AY, 0], color=BLUE_C), Dot([LX + fs, AY, 0], color=BLUE_C)
        Fl = VGroup(MathTex("F", font_size=28).next_to(F1, DOWN, buff=0.1), MathTex("F'", font_size=28).next_to(F2, DOWN, buff=0.1))

        # deflection rule: a parallel bundle meets in the focal plane
        def bundle_fn(aa):
            g = VGroup()
            for xh in (-1.6, -0.8, 0.0, 0.8, 1.6):
                hit = np.array([LX, AY + xh])
                foc = np.array([LX + fs, AY + fs * aa])
                d = (foc - hit) / np.linalg.norm(foc - hit)
                g.add(poly([hit - np.array([LX + 6.8, aa * (LX + 6.8)]), hit, foc + 1.6 * d], color=YELLOW, width=2.5))
            return g

        tilt = ValueTracker(0.12)
        bundle = bundle_fn(0.12)
        live_b = always_redraw(lambda: bundle_fn(tilt.get_value()))
        fdot_t = always_redraw(lambda: Dot([LX + fs, AY + fs * tilt.get_value(), 0], color=RED_C, radius=0.08))
        fpl = DashedLine([LX + fs, AY - 2.3, 0], [LX + fs, AY + 2.3, 0], color=GREY_B)
        fpll = Tex("focal plane", font_size=24, color=GREY_B).next_to([LX + fs, AY + 2.3, 0], UP, buff=0.08)
        rule = MathTex(r"\Delta\alpha=\alpha_a-\alpha_b=\frac{x}{f}", font_size=40).move_to([-4.3, 3.3, 0])
        lm = MathTex(r"\frac1f=(n-1)\Big(\frac{1}{R_1}-\frac{1}{R_2}\Big)", font_size=38).move_to([3.6, 3.3, 0])
        lml = Tex(r"$R>0$ if its centre lies to the right", font_size=24, color=GREY_B).next_to(lm, DOWN, buff=0.1)
        with self.say("A thin lens bends a paraxial ray by x over f, where x is the height at which it hits, whatever its "
                      "angle. So a parallel bundle meets in one point of the focal plane. The lensmaker's equation gives f: "
                      "one over f equals n minus one, times one over R one minus one over R two."):
            self.play(Create(axis), GrowFromCenter(lens), FadeIn(F1), FadeIn(F2), FadeIn(Fl), Write(rule), run_time=1.5)
            self.play(LaggedStart(*[Create(m) for m in bundle], lag_ratio=0.15), Create(fpl), FadeIn(fpll), run_time=2.5)
            self.remove(bundle)
            self.add(live_b, fdot_t)
            self.play(tilt.animate.set_value(-0.15), run_time=self.t_left(0.25))
            self.play(tilt.animate.set_value(0.05), run_time=self.t_left(0.3))
            self.play(Write(lm), FadeIn(lml), run_time=min(2.5, self.t_left()))
        self.play(FadeOut(live_b), FadeOut(fdot_t), FadeOut(fpl), FadeOut(fpll), FadeOut(rule), FadeOut(lm), FadeOut(lml), run_time=0.6)

        g = ValueTracker(30.0)
        X = lambda cm: LX - cm * s

        def scene():
            gv = g.get_value()
            b = f * gv / (gv - f)
            V = -b / gv
            T = np.array([X(gv), AY + G])
            I = np.array([LX + b * s, AY + V * G])
            hitI, hitII, hitIII = np.array([LX, AY + G]), np.array([LX, AY]), np.array([LX, AY + V * G])
            grp = VGroup(Arrow([T[0], AY, 0], [T[0], AY + G, 0], buff=0, color=GREEN, stroke_width=6, max_tip_length_to_length_ratio=0.3))
            cols = [YELLOW, ORANGE, TEAL_C]
            if b > 0:
                for hit, c in zip((hitI, hitII, hitIII), cols):
                    d = (I - hit) / np.linalg.norm(I - hit)
                    end = clip_end(I, d) if np.linalg.norm(clip_end(I, d) - I) < 0.8 else I + 0.8 * d
                    grp.add(poly([T, hit, end], color=c, width=3))
                grp.add(Arrow([I[0], AY, 0], [I[0], I[1], 0], buff=0, color=GREEN_E, stroke_width=6, max_tip_length_to_length_ratio=0.3))
            else:
                dirs = [np.array([LX + fs, AY]) - hitI, hitII - T, np.array([1.0, 0.0])]
                for hit, d, c in zip((hitI, hitII, hitIII), dirs, cols):
                    d = d / np.linalg.norm(d)
                    end = hit + d * (1.2 - LX) / d[0]
                    grp.add(poly([T, hit, end], color=c, width=3))
                    grp.add(DashedLine([*hit, 0], [*I, 0], color=c, stroke_width=2, dash_length=0.08))
                grp.add(Arrow([I[0], AY, 0], [I[0], I[1], 0], buff=0, color=GREEN_E, stroke_width=6,
                              max_tip_length_to_length_ratio=0.3).set_opacity(0.6))
            return grp

        def kind():
            gv = g.get_value()
            if gv > 2 * f + 0.3:
                return 0
            if gv > 2 * f - 0.3:
                return 1
            return 2 if gv > f else 3

        kinds = [Tex(t, font_size=30, color=YELLOW).move_to([4.3, -3.45, 0]) for t in
                 ("real, inverted, reduced", "real, inverted, same size", "real, inverted, magnified",
                  "virtual, upright, magnified")]
        kd = always_redraw(lambda: kinds[kind()].copy())
        sc = always_redraw(scene)
        rg = readout(r"g=", lambda: g.get_value(), r"\text{cm}", decimals=1, font_size=30).move_to([-5.6, -2.35, 0])
        rb = readout(r"b=", lambda: f * g.get_value() / (g.get_value() - f), r"\text{cm}", decimals=1, font_size=30).move_to([-5.6, -2.95, 0])
        rv = readout(r"V_T=", lambda: -f / (g.get_value() - f), decimals=2, font_size=30).move_to([-5.6, -3.55, 0])
        for m in (rg, rb, rv):
            m.align_to(np.array([-6.7, 0, 0]), LEFT)
        ie = MathTex(r"\frac1g+\frac1b=\frac1f,\qquad V_T=\frac BG=-\frac bg", font_size=40).move_to([2.6, 3.3, 0])
        fl = MathTex(r"f=10\ \text{cm}", font_size=30, color=BLUE_C).move_to([5.6, 2.4, 0])
        with self.say("Now move an object towards a lens with f equals ten centimetres, with V equal to minus b over g. "
                      "Beyond two f the image is real, inverted and smaller; at two f, the same size; closer, larger. At g "
                      "equals fifteen centimetres, b is thirty and V is minus two."):
            self.add(sc)
            self.play(FadeIn(rg), FadeIn(rb), FadeIn(rv), Write(ie), FadeIn(fl), FadeIn(kd), run_time=1.5)
            self.play(g.animate.set_value(20.0), run_time=self.t_left(0.3))
            self.wait(self.t_left(0.15))
            self.play(g.animate.set_value(15.0), run_time=self.t_left(0.5))
        with self.say("Inside the focal length the rays leave diverging. Extended backwards, they meet in a virtual, "
                      "upright image: at g equals six, b is minus fifteen and V plus two point five. That is the "
                      "magnifying glass."):
            self.play(g.animate.set_value(13.6), run_time=1.0)
            self.play(Flash(lens.get_center(), color=WHITE), run_time=0.5)
            g.set_value(4.5)
            self.play(g.animate.set_value(6.0), run_time=self.t_left(0.5))
            self.wait(self.t_left())
        self.wait(0.6)
        self.clear_all()

    # ------------------------------------------------------------------ ray-transfer matrices
    def matrices(self):
        s = 1 / 20.0                                   # screen units per mm
        f1, f2, d = 50.0, 100.0, 30.0
        L1, L2, AY = -4.4, -4.4 + d * s, -1.9
        Mx = np.array([[1, 0], [-1 / f2, 1]]) @ np.array([[1, d], [0, 1]]) @ np.array([[1, 0], [-1 / f1, 1]])
        A, B, Cc, D = Mx.ravel()
        fsys, bf = -1 / Cc, -A / Cc
        h2 = (A - 1) * fsys
        Fx, H2x = L2 + bf * s, L2 + h2 * s
        top = VGroup(
            MathTex(r"\mathbf S=\begin{pmatrix}x\\ n\alpha\end{pmatrix}", font_size=36),
            MathTex(r"\hat T=\begin{pmatrix}1&d/n\\0&1\end{pmatrix}", font_size=36),
            MathTex(r"\hat D=\begin{pmatrix}1&0\\-1/f&1\end{pmatrix}", font_size=36)).arrange(RIGHT, buff=0.9).move_to([0, 2.95, 0])
        prod = MathTex(r"\hat M=\hat D_2\,\hat T\,\hat D_1=\begin{pmatrix}1-\frac{d}{f_1}&d\\[2pt]"
                       r"-\Big(\frac1{f_1}+\frac1{f_2}-\frac{d}{f_1f_2}\Big)&1-\frac{d}{f_2}\end{pmatrix}", font_size=34).move_to([0, 1.15, 0])
        first = Tex("first element on the right", font_size=26, color=GREY_B).next_to(prod, DOWN, buff=0.12)
        axis = Line([-6.9, AY, 0], [-0.6, AY, 0], color=GREY_C)
        lenses = VGroup(*[DoubleArrow([x, AY - 1.25, 0], [x, AY + 1.25, 0], buff=0, color=BLUE_C, stroke_width=4, tip_length=0.16)
                          for x in (L1, L2)])
        ll = VGroup(MathTex("f_1", font_size=26).next_to([L1, AY + 1.15, 0], LEFT, buff=0.1),
                    MathTex("f_2", font_size=26).next_to([L2, AY + 1.15, 0], RIGHT, buff=0.1))
        rays = VGroup()
        for h in (1.0, 0.5, -0.5, -1.0):
            y1 = h
            a1 = -y1 / (f1 * s)
            y2 = y1 + a1 * d * s
            a2 = a1 - y2 / (f2 * s)
            xe = Fx + 0.9
            rays.add(poly([[-6.8, AY + y1], [L1, AY + y1], [L2, AY + y2], [xe, AY + y2 + a2 * (xe - L2)]], color=YELLOW, width=2.5))
        fdot = Dot([Fx, AY, 0], color=RED_C, radius=0.08)
        y2o = 0.8 - 0.8 / (f1 * s) * d * s
        a2o = -0.8 / (f1 * s) - y2o / (f2 * s)
        one = VGroup(Line([-6.8, AY + 0.8, 0], [-5.6, AY + 0.8, 0], color=WHITE, stroke_width=3.5),
                     Line([-5.6, AY + 0.8, 0], [L1, AY + 0.8, 0], color=WHITE, stroke_width=3.5),
                     Line([L1, AY + 0.8, 0], [L2, AY + y2o, 0], color=WHITE, stroke_width=3.5),
                     Line([L2, AY + y2o, 0], [Fx + 0.9, AY + y2o + a2o * (Fx + 0.9 - L2), 0], color=WHITE, stroke_width=3.5))
        y2t = 1.0 + (-1.0 / (f1 * s)) * d * s
        ext = VGroup(DashedLine([L1, AY + 1.0, 0], [H2x, AY + 1.0, 0], color=GREY_B, stroke_width=2),
                     DashedLine([L2, AY + y2t, 0], [H2x, AY + 1.0, 0], color=GREY_B, stroke_width=2),
                     DashedLine([H2x, AY - 1.25, 0], [H2x, AY + 1.35, 0], color=PURPLE_B, stroke_width=2.5))
        h2l = MathTex("H_2", font_size=26, color=PURPLE_B).next_to([H2x, AY + 1.35, 0], RIGHT, buff=0.08)
        bf_br = BraceBetweenPoints([H2x, AY - 1.3, 0], [Fx, AY - 1.3, 0], DOWN, buff=0.02)
        bf_l = MathTex(r"f=41.7\ \text{mm}", font_size=26, color=YELLOW).next_to(bf_br, DOWN, buff=0.04)
        cx = 3.55
        nums = VGroup(MathTex(r"f_1=50,\ f_2=100,\ d=30\ (\text{mm})", font_size=30),
                      MathTex(r"A=0.4,\quad C=-0.024\ \text{mm}^{-1}", font_size=30),
                      MathTex(r"f=-1/C=41.7\ \text{mm}\ \ (\text{from } H_2)", font_size=30, color=YELLOW),
                      MathTex(r"\text{focus: } Af=16.7\ \text{mm behind lens 2}", font_size=30))
        for m, y in zip(nums, [-0.6, -1.4, -2.2, -3.0]):
            m.move_to([cx, y, 0])
        with self.say("For several elements, describe a ray by its height x and reduced angle n alpha. Propagation "
                      "over d is the matrix one, d over n, zero, one; a thin lens is one, zero, minus one over f, one. "
                      "Multiply with the first element on the right. Two lenses give one over f equals one over "
                      "f one plus one over f two minus d over f one f two."):
            self.play(Write(top), run_time=3)
            self.play(Create(axis), GrowFromCenter(lenses), FadeIn(ll), run_time=1.2)
            self.play(Create(one[0]), Indicate(top[0]), run_time=self.t_left(0.15))
            self.play(Create(one[1]), Indicate(top[1]), run_time=self.t_left(0.2))
            self.play(Create(one[2]), Indicate(lenses[0]), Indicate(top[2]), run_time=self.t_left(0.2))
            self.play(Create(one[3]), Indicate(lenses[1]), Indicate(top[2]), run_time=self.t_left(0.25))
            self.play(Write(prod), FadeIn(first), run_time=min(3.0, self.t_left()))
        with self.say("Fifty and one hundred millimetres, thirty apart: C is minus zero point zero two four per "
                      "millimetre, so f is forty-one point seven millimetres, counted from the principal plane, and "
                      "the focus lies A f, sixteen point seven millimetres behind the second lens."):
            self.play(FadeOut(one), FadeIn(nums[0]), run_time=1.2)
            self.play(LaggedStart(*[Create(m) for m in rays], lag_ratio=0.15), FadeIn(fdot), FadeIn(nums[1]), run_time=2.5)
            self.play(Create(ext), FadeIn(h2l), GrowFromCenter(bf_br), FadeIn(bf_l), FadeIn(nums[2]), run_time=1.5)
            self.play(FadeIn(nums[3]), Indicate(fdot, scale_factor=1.8), run_time=min(1.5, self.t_left()))
        self.wait(0.8)
        self.clear_all()


# ====================================================================== c10 Aberrations
def sellmeier(B, C, lam_nm):
    l2 = (np.asarray(lam_nm, dtype=float) / 1000.0) ** 2
    return np.sqrt(1 + sum(b * l2 / (l2 - c) for b, c in zip(B, C)))


N_BK7 = lambda l: sellmeier([1.03961212, 0.231792344, 1.01046945], [0.00600069867, 0.0200179144, 103.560653], l)
N_F2 = lambda l: sellmeier([1.34533359, 0.209073176, 0.937357162], [0.00997743871, 0.0470450767, 111.886764], l)
NU1 = (N_BK7(546.1) - 1) / (N_BK7(480.0) - N_BK7(643.8))       # 63.98
NU2 = (N_F2(546.1) - 1) / (N_F2(480.0) - N_F2(643.8))          # 36.12
_K1 = NU1 / ((NU1 - NU2) * (N_BK7(546.1) - 1))                  # curvature terms for f = 1 (relative units)
_K2 = -NU2 / ((NU1 - NU2) * (N_F2(546.1) - 1))


def rel_single(l):          # (f(l) - f) / f in units of 1e-3, single BK7 lens
    return 1000 * ((N_BK7(546.1) - 1) / (N_BK7(l) - 1) - 1)


def rel_achromat(l):        # same for the BK7 + F2 doublet
    return 1000 * (1 / ((N_BK7(l) - 1) * _K1 + (N_F2(l) - 1) * _K2) - 1)


def wl_color(l):
    stops = [(430, "#5a3cff"), (470, "#2f7bff"), (500, "#20c8e0"), (530, "#3ddc4a"),
             (575, "#f2e33a"), (605, "#ff9a2a"), (640, "#ff4a2a"), (690, "#d81c1c")]
    l = float(np.clip(l, stops[0][0], stops[-1][0]))
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if l <= b:
            return interpolate_color(ManimColor(ca), ManimColor(cb), (l - a) / (b - a))
    return ManimColor(stops[-1][1])


def refract2(d, nrm, n1, n2):
    """Vector Snell's law; nrm points against the incoming direction d."""
    ci = -np.dot(nrm, d)
    eta = n1 / n2
    k = 1 - eta ** 2 * (1 - ci ** 2)
    return eta * d + (eta * ci - np.sqrt(k)) * nrm


def planoconvex_trace(h, flat_first, R=50.0, T=8.0, n=1.5):
    """Exact trace (mm, lens starts at x=0). Returns the polyline points and the axis crossing."""
    d = np.array([1.0, 0.0])
    if flat_first:
        C = np.array([T - R, 0.0])
        P1 = np.array([0.0, h])
        P2 = np.array([C[0] + np.sqrt(R ** 2 - h ** 2), h])
        t = refract2(d, -(P2 - C) / R, n, 1.0)
        pts = [P1, P2]
    else:
        C = np.array([R, 0.0])
        P1 = np.array([R - np.sqrt(R ** 2 - h ** 2), h])
        t1 = refract2(d, (P1 - C) / R, 1.0, n)
        P2 = P1 + (T - P1[0]) / t1[0] * t1
        t = refract2(t1, np.array([-1.0, 0.0]), n, 1.0)
        pts = [P1, P2]
    zc = P2[0] - P2[1] / t[1] * t[0]
    return pts, t, zc


class E3Ch10Aberrations(ChapterVideo):
    COURSE = "e3"
    CHAPTER = "c10"
    TITLE = "Aberrations"

    def construct(self):
        self.intro("Aberrationen",
                   "Real lenses do not make perfect images. Glass disperses colours, spherical surfaces fail far from "
                   "the axis, and oblique beams bring errors of their own. Here is each aberration, and how large it is.")
        self.chromatic()
        self.spherical()
        self.astigmatism()
        self.gallery()
        self.outro([
            (r"$\nu_e=\frac{n(546.1)-1}{n(480.0)-n(643.8)}$, $\ f_\mathrm{red}-f_\mathrm{blue}\approx f/\nu_e$",
             "Red and blue foci lie f over nu e apart."),
            (r"achromat: $\nu_{e,1}f_1=-\nu_{e,2}f_2$, converging crown, diverging flint",
             "An achromat pairs a converging crown and a diverging flint lens."),
            (r"spherical: $f-z_s\propto h^2$; curved side towards the parallel beam",
             "Spherical aberration grows with h squared: curved side towards the parallel beam."),
            (r"oblique: $f\cos\varphi$ and $f/\cos\varphi$; coma, field curvature, distortion",
             "Oblique beams bring astigmatism, coma, field curvature and distortion."),
        ])

    # ------------------------------------------------------------------ colour error and the achromat
    def chromatic(self):
        LX, AY, F0, EX = -5.1, 0.4, 3.6, 0.12          # EX: screen units per 1e-3 of relative focal shift
        H = 1.65
        hs = (1.3, 0.7, -0.7, -1.3)
        mode = ValueTracker(0.0)                        # 0: single lens, 1: achromat
        lam = ValueTracker(480.0)

        def rel(l):
            m = mode.get_value()
            return (1 - m) * rel_single(l) + m * rel_achromat(l)

        def xF(l):
            return LX + F0 + EX * rel(l)

        def rayset(l, col, width=3, inc=True):
            g = VGroup()
            for h in hs:
                foc = np.array([xF(l), AY])
                hit = np.array([LX, AY + h])
                dd = (foc - hit) / np.linalg.norm(foc - hit)
                pts = ([[-6.9, AY + h]] if inc else []) + [hit, foc, foc + 0.75 * dd]
                g.add(poly(pts, color=col, width=width))
            return g

        ys = np.linspace(-H, H, 41)
        single = Polygon(*[[LX - 0.32 * (1 - (y / H) ** 2), AY + y, 0] for y in ys] +
                         [[LX + 0.32 * (1 - (y / H) ** 2), AY + y, 0] for y in ys[::-1]],
                         stroke_color=BLUE_B, stroke_width=2, fill_color=GLASS, fill_opacity=0.55)
        cx = LX - 0.22
        crown = Polygon(*[[cx - 0.3 * (1 - (y / H) ** 2), AY + y, 0] for y in ys] +
                        [[cx + 0.3 * (1 - (y / H) ** 2), AY + y, 0] for y in ys[::-1]],
                        stroke_color=BLUE_B, stroke_width=2, fill_color=GLASS, fill_opacity=0.55)
        flint = Polygon(*[[cx + 0.3 * (1 - (y / H) ** 2), AY + y, 0] for y in ys] +
                        [[cx + 0.62, AY + y, 0] for y in ys[::-1]],
                        stroke_color=PURPLE_A, stroke_width=2, fill_color=PURPLE_E, fill_opacity=0.7)
        cl = Tex("crown", font_size=24, color=BLUE_B).move_to([cx - 0.35, AY + H + 0.3, 0])
        fl_ = Tex("flint", font_size=24, color=PURPLE_A).move_to([cx + 0.55, AY + H + 0.3, 0])
        axis = Line([-6.9, AY, 0], [0.5, AY, 0], color=GREY_C)
        blue, red = rayset(480.0, wl_color(480.0)), rayset(643.8, wl_color(643.8), inc=False)
        bd = Dot([xF(480.0), AY, 0], color=wl_color(480.0), radius=0.07)
        rd = Dot([xF(643.8), AY, 0], color=wl_color(643.8), radius=0.07)
        bl = MathTex(r"F_\mathrm{blue}", font_size=28, color=wl_color(480.0)).move_to([xF(480.0), AY - 1.55, 0])
        rl = MathTex(r"F_\mathrm{red}", font_size=28, color=wl_color(643.8)).move_to([xF(643.8), AY - 1.55, 0])
        exag = Tex("focal shift exaggerated", font_size=22, color=GREY_B).move_to([-5.6, -1.75, 0])

        ax = Axes(x_range=[440, 700, 40], y_range=[-16, 12, 4], x_length=5.0, y_length=3.6, tips=False,
                  axis_config={"include_ticks": True, "tick_size": 0.05}).move_to([3.7, -0.9, 0])
        xt = VGroup(*[MathTex(str(v), font_size=22).next_to(ax.c2p(v, -16), DOWN, buff=0.12) for v in (480, 560, 640)])
        xlab = MathTex(r"\lambda\ (\mathrm{nm})", font_size=24).next_to(ax.c2p(700, -16), DOWN, buff=0.12).shift(LEFT * 0.2)
        yt = VGroup(*[MathTex(str(v), font_size=22).next_to(ax.c2p(440, v), LEFT, buff=0.1) for v in (-10, 0, 10)])
        ylab = MathTex(r"\frac{f(\lambda)-f}{f}\ \ (10^{-3})", font_size=26).next_to(ax.c2p(440, 12), UP, buff=0.1).shift(RIGHT * 0.9)
        c_single = ax.plot(rel_single, x_range=[440, 680, 2], color=WHITE, stroke_width=3)
        c_ach = ax.plot(rel_achromat, x_range=[440, 680, 2], color=YELLOW, stroke_width=3.5)
        pts1 = VGroup(Dot(ax.c2p(480, rel_single(480)), color=wl_color(480.0)), Dot(ax.c2p(643.8, rel_single(643.8)), color=wl_color(643.8)))
        br = BraceBetweenPoints(ax.c2p(690, rel_single(643.8)), ax.c2p(690, rel_single(480)), RIGHT, buff=0.02)
        brl = MathTex(r"\frac1{\nu_e}", font_size=28).next_to(br, RIGHT, buff=0.06)
        g1 = VGroup(DashedLine(ax.c2p(480, rel_single(480)), ax.c2p(690, rel_single(480)), color=GREY_B, stroke_width=1.5),
                    DashedLine(ax.c2p(643.8, rel_single(643.8)), ax.c2p(690, rel_single(643.8)), color=GREY_B, stroke_width=1.5))
        pts2 = VGroup(Dot(ax.c2p(480, rel_achromat(480)), color=wl_color(480.0)), Dot(ax.c2p(643.8, rel_achromat(643.8)), color=wl_color(643.8)))
        live_rays = always_redraw(lambda: rayset(lam.get_value(), wl_color(lam.get_value()), width=3.5))
        live_dot = always_redraw(lambda: Dot(ax.c2p(lam.get_value(), rel(lam.get_value())), color=wl_color(lam.get_value()), radius=0.1))

        D_eq = MathTex(r"D(\lambda)=\frac{1}{f(\lambda)}=\big(n(\lambda)-1\big)\Big(\frac1{R_1}-\frac1{R_2}\Big)", font_size=36).move_to([-3.3, 3.3, 0])
        nu_eq = MathTex(r"\nu_e=\frac{n(546.1)-1}{n(480.0)-n(643.8)}", font_size=36).move_to([3.7, 3.25, 0])
        sep = MathTex(r"f_\mathrm{red}-f_\mathrm{blue}\approx\frac{f}{\nu_e}", font_size=34).move_to([3.7, 2.1, 0])
        bk7 = MathTex(r"\text{BK7: }\nu_e=64.0,\quad f=100\ \text{mm}\ \Rightarrow\ 1.6\ \text{mm}", font_size=30).move_to([-3.3, -2.6, 0])
        with self.say("The refractive index depends on wavelength, so by the lensmaker's equation every colour has its "
                      "own power. Blue light is refracted more strongly, and its focus lies closer to the lens. Sweep "
                      "through the spectrum and the focus slides along the axis."):
            self.play(Write(D_eq), Create(axis), DrawBorderThenFill(single), run_time=2)
            self.play(LaggedStart(*[Create(m) for m in blue], lag_ratio=0.1), FadeIn(bd), FadeIn(bl), run_time=1.5)
            self.play(LaggedStart(*[Create(m) for m in red], lag_ratio=0.1), FadeIn(rd), FadeIn(rl), FadeIn(exag), run_time=1.5)
            self.play(Create(ax), FadeIn(xt), FadeIn(xlab), FadeIn(yt), FadeIn(ylab), Create(c_single), run_time=1.5)
            lam.set_value(440.0)
            self.play(blue.animate.set_stroke(opacity=0.25), red.animate.set_stroke(opacity=0.25), run_time=0.4)
            self.add(live_rays, live_dot)
            self.play(lam.animate.set_value(680.0), run_time=self.t_left(), rate_func=linear)
        with self.say("The size of the effect is set by the Abbe number, nu e: n minus one, divided by the index "
                      "difference between four hundred eighty and six hundred forty-four nanometres. Red and blue foci "
                      "are f over nu e apart. Crown glass, B K seven, has nu e equal to sixty-four: one point six "
                      "millimetres for a one hundred millimetre lens."):
            self.play(Write(nu_eq), lam.animate.set_value(480.0), run_time=2.5)
            self.play(FadeIn(pts1), Create(g1), lam.animate.set_value(643.8), run_time=2.5)
            self.play(GrowFromCenter(br), FadeIn(brl), Write(sep), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(bk7), run_time=min(1.0, self.t_left()))

        a_eq = MathTex(r"\nu_{e,1}f_1=-\nu_{e,2}f_2,\qquad \frac1f=\frac1{f_1}+\frac1{f_2}", font_size=36).move_to([-3.3, 3.3, 0])
        a_num = Tex(r"$f=200$ mm: $f_1=+87$ mm (BK7),\\ $f_2=-154$ mm (F2)", font_size=30).move_to([3.9, 3.25, 0])
        a_txt = Tex(r"same focus at 480 and 643.8 nm,\\residual 0.1 mm instead of 3.1 mm", font_size=28, color=YELLOW).move_to([3.7, 2.1, 0])
        a_bot = Tex("achromat (Achromat): converging crown + diverging flint", font_size=28).move_to([-3.3, -2.6, 0])
        blue2, red2 = rayset(480.0, wl_color(480.0)), rayset(643.8, wl_color(643.8), inc=False)
        with self.say("The cure is the achromat: a converging crown lens cemented to a diverging flint lens. Their "
                      "colour errors cancel when nu one f one equals minus nu two f two. For a two hundred millimetre "
                      "doublet of B K seven and the flint F two, that means plus eighty-seven and minus one hundred "
                      "fifty-four millimetres. Blue and red now share one focus; only a small residual remains."):
            self.play(FadeOut(D_eq), FadeOut(nu_eq), FadeOut(sep), FadeOut(bk7), FadeOut(br), FadeOut(brl), FadeOut(g1),
                      FadeOut(bd), FadeOut(rd), FadeOut(bl), FadeOut(rl), FadeOut(exag), run_time=0.8)
            self.play(ReplacementTransform(single, crown), FadeIn(flint), FadeIn(cl), FadeIn(fl_), Write(a_eq), FadeIn(a_bot), run_time=2)
            self.wait(self.t_left(0.3))
            self.play(FadeIn(a_num), run_time=1.0)
            mode.set_value(1.0)
            b2, r2 = rayset(480.0, wl_color(480.0)), rayset(643.8, wl_color(643.8), inc=False)
            mode.set_value(0.0)
            self.play(mode.animate.set_value(1.0), Transform(blue, b2.set_stroke(opacity=0.25)),
                      Transform(red, r2.set_stroke(opacity=0.25)), Create(c_ach),
                      c_single.animate.set_stroke(opacity=0.35), pts1.animate.set_opacity(0.35), run_time=2.5)
            self.play(FadeIn(pts2), FadeIn(a_txt), run_time=1.0)
            self.play(lam.animate.set_value(440.0), run_time=self.t_left(0.5))
            self.play(lam.animate.set_value(680.0), run_time=self.t_left(), rate_func=linear)
        self.wait(0.4)
        self.clear_all()

    # ------------------------------------------------------------------ spherical aberration, exact trace
    def spherical(self):
        s, X0, AY = 1 / 12.0, -6.0, 0.6
        hs = [2.5, 5.0, 7.5, 10.0, 12.5, 15.0]

        def lens_shape(flat_first, R=50.0, T=8.0, H=20.0):
            yy = np.linspace(-H, H, 61)
            if flat_first:
                curved = [[X0 + s * (T - R + np.sqrt(R ** 2 - y ** 2)), AY + s * y, 0] for y in yy[::-1]]
                pts = [[X0, AY + s * y, 0] for y in yy] + curved
            else:
                curved = [[X0 + s * (R - np.sqrt(R ** 2 - y ** 2)), AY + s * y, 0] for y in yy]
                pts = curved + [[X0 + s * T, AY + s * y, 0] for y in yy[::-1]]
            return Polygon(*pts, stroke_color=BLUE_B, stroke_width=2, fill_color=GLASS, fill_opacity=0.55)

        def rays(flat_first):
            g = VGroup()
            for h in hs:
                for sg in (1, -1):
                    pts, t, zc = planoconvex_trace(sg * h, flat_first)
                    P2 = pts[1]
                    end = P2 + ((5.3 - X0) / s - P2[0]) / t[0] * t
                    scr = [[-6.9, AY + s * sg * h]] + [[X0 + s * p[0], AY + s * p[1]] for p in (*pts, end)]
                    col = interpolate_color(YELLOW, RED_C, (h - 2.5) / 12.5)
                    g.add(poly(scr, color=col, width=4 if h == 10.0 else 2))
            return g

        par = {True: 108.0, False: 8.0 + 100.0 - 8.0 / 1.5}           # paraxial axis crossing from the lens front (mm)
        z10 = {ff: planoconvex_trace(10.0, ff)[2] for ff in (True, False)}
        axis = Line([-6.9, AY, 0], [6.9, AY, 0], color=GREY_C)
        L = lens_shape(True)
        R_ = rays(True)

        def marks(ff):
            xp, xm = X0 + s * par[ff], X0 + s * z10[ff]
            br = BraceBetweenPoints([xm, AY + 0.55, 0], [xp, AY + 0.55, 0], UP, buff=0.0)
            lab = MathTex(r"%.1f\ \text{mm}" % (par[ff] - z10[ff]), font_size=30, color=ORANGE).next_to(br, UP, buff=0.08)
            return VGroup(Dot([xp, AY, 0], color=WHITE, radius=0.07), Dot([xm, AY, 0], color=ORANGE, radius=0.07),
                          DashedLine([xp, AY, 0], [xp, AY + 0.55, 0], color=GREY_B, stroke_width=1.5),
                          DashedLine([xm, AY, 0], [xm, AY + 0.55, 0], color=GREY_B, stroke_width=1.5), br, lab)

        mk = marks(True)
        pf = Tex("paraxial focus", font_size=24, color=GREY_B).move_to([X0 + s * par[True] + 1.2, AY - 0.55, 0])
        head = VGroup(Tex(r"spherical aberration (sph\"arische Aberration)", font_size=32).move_to([-2.2, 3.35, 0]),
                      MathTex(r"n=1.5,\ R=50\ \text{mm},\ f=100\ \text{mm}", font_size=30).move_to([4.3, 3.35, 0]))
        o1 = Tex("flat side towards the beam: only one face refracts", font_size=30, color=BLUE_B).move_to([-1.0, 2.6, 0])
        o2 = Tex("curved side towards the beam: both faces refract", font_size=30, color=BLUE_B).move_to([-1.0, 2.6, 0])
        law = MathTex(r"f-z_s\approx\frac{n^2}{2(n-1)^2}\,\frac{h^2}{f}=4.5\,\frac{h^2}{f}", font_size=34).move_to([-3.3, -2.15, 0])
        hl = MathTex(r"h=10\ \text{mm (thick ray)}", font_size=28, color=ORANGE).move_to([3.4, -2.15, 0])
        rule = Tex(r"rule: straight rays onto curved surfaces", font_size=30, color=YELLOW).move_to([-3.3, -3.2, 0])
        rem = Tex(r"also: stop down, aspheric surfaces", font_size=30).move_to([3.4, -3.2, 0])
        with self.say("Spherical aberration is the failure of sine theta equals theta. Here is an exact ray trace "
                      "through a plano-convex lens, f equals one hundred millimetres, flat side towards the beam. The "
                      "marginal rays cross the axis too early: at ten millimetres height, four point six millimetres "
                      "short of the paraxial focus, growing with h squared."):
            self.play(FadeIn(head), Create(axis), DrawBorderThenFill(L), FadeIn(o1), run_time=1.8)
            self.play(LaggedStart(*[Create(m) for m in R_], lag_ratio=0.06), run_time=3.5)
            self.play(FadeIn(mk[:4]), FadeIn(pf), FadeIn(hl), run_time=1.0)
            self.play(GrowFromCenter(mk[4]), FadeIn(mk[5]), run_time=1.0)
            self.wait(self.t_left(0.4))
            self.play(Write(law), run_time=min(2.0, self.t_left()))
        mk2 = marks(False)
        pf2 = pf.copy().move_to([X0 + s * par[False] + 1.2, AY - 0.55, 0])
        with self.say("Turn the lens around and both faces share the refraction: only one point two millimetres. The "
                      "rule: straight rays onto curved surfaces. Otherwise stop down, or use an aspheric surface."):
            self.play(Transform(L, lens_shape(False)), Transform(R_, rays(False)), Transform(mk, mk2),
                      Transform(pf, pf2), ReplacementTransform(o1, o2), run_time=3)
            self.play(Indicate(mk[5], scale_factor=1.4), FadeIn(rule), run_time=1.5)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(rem), run_time=min(1.0, self.t_left()))
        self.wait(0.4)
        self.clear_all()

    # ------------------------------------------------------------------ astigmatism
    def astigmatism(self):
        Lc = np.array([-4.6, 0.9])
        phi = np.radians(28)
        d = np.array([np.cos(phi), -np.sin(phi)])
        nperp = np.array([np.sin(phi), np.cos(phi)])          # in-plane normal to the beam, pointing up
        f = 3.2
        ft, fs_ = f * np.cos(phi), f / np.cos(phi)
        T, S = Lc + ft * d, Lc + fs_ * d
        lens = Ellipse(width=0.35, height=3.4, color=BLUE_B, fill_color=GLASS, fill_opacity=0.55).move_to([*Lc, 0])
        axis = Line([-6.9, Lc[1], 0], [-0.3, Lc[1], 0], color=GREY_C)
        rays = VGroup()
        for o in (0.6, 0.0, -0.6):
            st = Lc - 2.4 * d + o * nperp
            hit = st + (Lc[0] - st[0]) / d[0] * d
            dd = (T - hit) / np.linalg.norm(T - hit)
            end = hit + (Lc[0] + 4.3 * d[0] - hit[0]) / dd[0] * dd
            rays.add(poly([st, hit, end], color=YELLOW, width=3 if o else 2))
        td, sd = Dot([*T, 0], color=ORANGE, radius=0.08), Dot([*S, 0], color=PURPLE_B, radius=0.08)
        tl = MathTex(r"f\cos\varphi", font_size=28, color=ORANGE).move_to([*(T + 0.55 * nperp + 0.25 * d), 0])
        sl = MathTex(r"f/\cos\varphi", font_size=28, color=PURPLE_B).move_to([*(S - 0.75 * nperp + 0.45 * d), 0])
        ang = Arc(radius=1.0, start_angle=PI, angle=-phi, arc_center=[*Lc, 0], color=WHITE)
        angl = MathTex(r"\varphi", font_size=28).move_to([*(Lc + 1.3 * np.array([-np.cos(phi / 2), np.sin(phi / 2)])), 0])
        exag = Tex("angle exaggerated", font_size=22, color=GREY_B).move_to([-5.4, -2.1, 0])
        sv = ValueTracker(2.0)
        marker = always_redraw(lambda: Line([*(Lc + sv.get_value() * d - 0.6 * nperp), 0],
                                            [*(Lc + sv.get_value() * d + 0.6 * nperp), 0], color=WHITE, stroke_width=3))
        PC = np.array([3.9, 0.1, 0])
        cross = VGroup(DashedLine(PC + LEFT * 2.2, PC + RIGHT * 2.2, color=GREY_D, stroke_width=1.5),
                       DashedLine(PC + DOWN * 2.0, PC + UP * 2.0, color=GREY_D, stroke_width=1.5))
        cl = VGroup(Tex("in the tilt plane", font_size=22, color=ORANGE).next_to(PC + UP * 2.0, UP, buff=0.05),
                    Tex(r"perpendicular", font_size=22, color=PURPLE_B).next_to(PC + RIGHT * 2.2, DOWN, buff=0.08).shift(LEFT * 0.15))
        ptitle = Tex("beam cross-section at the marker", font_size=26, color=GREY_B).move_to([3.9, 2.75, 0])

        def section():
            sv_ = sv.get_value()
            wt = 3.0 * abs(1 - sv_ / ft)
            ws = 3.0 * abs(1 - sv_ / fs_)
            return Ellipse(width=max(2 * ws, 0.03), height=max(2 * wt, 0.03), color=YELLOW, stroke_width=4).move_to(PC)

        sec = always_redraw(section)
        head = MathTex(r"\text{astigmatism: }f_t=f\cos\varphi,\qquad f_s=\frac{f}{\cos\varphi}", font_size=36).move_to([-1.6, 3.35, 0])
        num = MathTex(r"f=100\ \text{mm},\ \varphi=10^\circ:\ 98.5\ \text{and}\ 101.5\ \text{mm},\ 3.1\ \text{mm apart}",
                      font_size=30).move_to([0.6, -3.2, 0])
        with self.say("Astigmatism: a beam that hits a lens obliquely, at the angle phi, sees two focal lengths. In the "
                      "plane of the tilt it focuses at f cosine phi, perpendicular to it at f over cosine phi."):
            self.play(Write(head), Create(axis), FadeIn(lens), Create(ang), FadeIn(angl), FadeIn(exag), run_time=1.8)
            self.play(LaggedStart(*[Create(m) for m in rays], lag_ratio=0.2), run_time=2)
            self.play(FadeIn(td), FadeIn(tl), FadeIn(sd), FadeIn(sl), run_time=min(1.2, self.t_left()))
            self.wait(self.t_left())
        with self.say("Follow the cross-section: an ellipse, a line, a round blur, then the perpendicular line. At ten "
                      "degrees and f equals one hundred millimetres the two lines are three point one millimetres apart."):
            self.play(FadeIn(cross), FadeIn(cl), FadeIn(ptitle), run_time=0.8)
            self.add(marker, sec)
            self.play(sv.animate.set_value(4.2), run_time=self.t_left(0.55), rate_func=linear)
            self.play(FadeIn(num), sv.animate.set_value(ft), run_time=self.t_left(0.6))
            self.play(sv.animate.set_value(fs_), run_time=self.t_left())
        self.wait(0.4)
        self.clear_all()

    # ------------------------------------------------------------------ coma, field curvature, distortion, depth of field
    def gallery(self):
        xs = (-4.7, 0.0, 4.6)
        Y = 0.45
        titles = VGroup(Tex("coma (Koma)", font_size=28), Tex(r"field curvature (Bildfeldw\"olbung)", font_size=28),
                        Tex("distortion (Verzeichnung)", font_size=28))
        for t, x in zip(titles, xs):
            t.move_to([x, 2.75, 0])
        # coma: zones image into circles of radius ~rho^2, shifted by twice their radius
        coma = VGroup()
        for k, rho in enumerate(np.linspace(0.25, 1.0, 7)):
            r = 0.55 * rho ** 2
            coma.add(Circle(radius=r, color=YELLOW, stroke_width=3).move_to([xs[0], Y - 0.9 + 2 * r, 0]).set_stroke(opacity=1 - 0.11 * k))
        cdot = Dot([xs[0], Y - 0.9, 0], color=WHITE, radius=0.05)
        clab = Tex("one off-axis point", font_size=22, color=GREY_B).move_to([xs[0], Y - 1.55, 0])
        # field curvature
        lc = np.array([xs[1] - 1.5, Y])
        flens = Ellipse(width=0.25, height=2.4, color=BLUE_B, fill_color=GLASS, fill_opacity=0.55).move_to([*lc, 0])
        Rp = 2.4
        arc = Arc(radius=Rp, start_angle=-0.5, angle=1.0, arc_center=[*lc, 0], color=TEAL_C, stroke_width=4)
        cones = VGroup()
        for th, col in zip((-0.42, 0.0, 0.42), (ORANGE, YELLOW, ORANGE)):
            P = lc + Rp * np.array([np.cos(th), np.sin(th)])
            for yo in (0.9, -0.9):
                cones.add(Line([lc[0], Y + yo, 0], [*P, 0], color=col, stroke_width=2))
        sensor = DashedLine([lc[0] + Rp, Y - 1.3, 0], [lc[0] + Rp, Y + 1.5, 0], color=WHITE, stroke_width=3)
        flab = VGroup(Tex("flat sensor", font_size=22).move_to([lc[0] + Rp + 0.15, Y + 1.75, 0]),
                      Tex("sharp only on the curve", font_size=22, color=TEAL_C).move_to([xs[1], Y - 1.55, 0]))
        # distortion
        C = np.array([xs[2], Y])

        def grid(k):
            g = VGroup()
            u = np.linspace(-1, 1, 41)
            for c in np.linspace(-1, 1, 7):
                for pts in (np.stack([u, np.full_like(u, c)], 1), np.stack([np.full_like(u, c), u], 1)):
                    r2 = (pts ** 2).sum(1, keepdims=True)
                    q = 1.25 * pts * (1 + k * r2)
                    g.add(VMobject(stroke_color=BLUE_B, stroke_width=2).set_points_smoothly([[*(C + p), 0] for p in q]))
            return g

        G = grid(0.0)
        dl = Tex("barrel", font_size=24, color=GREY_B).move_to([xs[2], Y - 1.75, 0])
        dl2 = Tex("pincushion", font_size=24, color=GREY_B).move_to([xs[2], Y - 1.75, 0])
        dof = MathTex(r"\text{depth of field: }\ \Delta g\approx\frac{B_0\,g^2}{D\,f}\ \propto\ \frac1D", font_size=36).move_to([-1.2, -2.95, 0])
        dofl = Tex(r"(Sch\"arfentiefe; not an aberration)", font_size=24, color=GREY_B).next_to(dof, RIGHT, buff=0.3)
        with self.say("Coma blurs an off-axis point into a comet. Field curvature puts the sharp image on a curved "
                      "surface, so a flat sensor cannot be sharp everywhere. Distortion keeps the image sharp but bends "
                      "straight lines, barrel or pincushion."):
            self.play(FadeIn(titles[0]), FadeIn(cdot), LaggedStart(*[Create(c) for c in coma], lag_ratio=0.25), FadeIn(clab), run_time=2.5)
            self.play(FadeIn(titles[1]), FadeIn(flens), Create(cones), Create(arc), Create(sensor), FadeIn(flab), run_time=2.5)
            self.play(FadeIn(titles[2]), Create(G), run_time=1.5)
            self.play(Transform(G, grid(-0.13)), FadeIn(dl), run_time=self.t_left(0.4))
            self.play(Transform(G, grid(0.16)), ReplacementTransform(dl, dl2), run_time=self.t_left())
        with self.say("Not an aberration, but the last limit is the depth of field: delta g is about B zero g squared "
                      "over D f. Stopping down deepens it, and costs light."):
            self.play(Write(dof), FadeIn(dofl), Transform(G, grid(0.0)), run_time=2.5)
            self.play(Circumscribe(dof, color=YELLOW), run_time=min(1.5, self.t_left()))
            self.wait(self.t_left())
        self.wait(0.4)
        self.clear_all()
