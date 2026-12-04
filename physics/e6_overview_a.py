"""E6 Festkoerperphysik in 20 minutes, chapters 1-5 (bonding, lattices, diffraction, phonons, heat capacity).

Same machinery as the E3 overview (e3_overview_common.Chapter). Render with ./make_overview.sh e6.
Formulas and conventions follow the lessons in Physik_Semester2627/content/e6 (Hunklinger)."""
from scipy import integrate, linalg, optimize

from e3_overview_common import *

ATOM_A = BLUE_C
ATOM_B = ORANGE
PLUS = RED_C
MINUS = BLUE_C


def ws_cell(center, neighbours):
    """Wigner-Seitz polygon around `center` (2D points as 3-vectors): clip a big square by bisectors."""
    poly = [center + np.array(p, dtype=float) for p in [(-9, -9, 0), (9, -9, 0), (9, 9, 0), (-9, 9, 0)]]
    for nb in neighbours:
        d = nb - center
        mid = center + d / 2
        new = []
        for i in range(len(poly)):
            P, Q = poly[i], poly[(i + 1) % len(poly)]
            fp, fq = np.dot(P - mid, d), np.dot(Q - mid, d)
            if fp <= 1e-9:
                new.append(P)
            if fp * fq < 0:
                new.append(P + fp / (fp - fq) * (Q - P))
        poly = new
    return poly


def proj(o, s, x, y, z):
    """Oblique projection of a cube point (x, y, z) in units of the cube edge s."""
    return o + s * np.array([x + 0.38 * y, z + 0.28 * y, 0.0])


# =========================================================================== 1
def lj(r):
    return 4 * (r ** -12 - r ** -6)


class E6C01Bonding(Chapter):
    TITLE = "Bonding"

    def construct(self):
        title = Tex(r"E6 in 20 minutes", font_size=72).shift(UP * 2.9)
        sub = Tex(r"Festk\"orperphysik, after Hunklinger", font_size=34, color=GREY_B).next_to(title, DOWN, buff=0.2)
        names = ["Bonding", "Lattices, reciprocal lattice", "Diffraction", "Lattice vibrations", "Heat capacity",
                 "Free electrons", "Bands", "Electrons in fields", "Semiconductors",
                 "Superconductivity, magnetism"]
        items = VGroup(*[Tex(f"{i + 1}.\\ {c}", font_size=32) for i, c in enumerate(names)])
        c1 = VGroup(*items[:5]).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        c2 = VGroup(*items[5:]).arrange(DOWN, aligned_edge=LEFT, buff=0.3)
        cols = VGroup(c1, c2).arrange(RIGHT, buff=1.2, aligned_edge=UP)
        if cols.width > 12.6:
            cols.scale_to_fit_width(12.6)
        cols.next_to(sub, DOWN, buff=1.2)
        with self.say("This is E6, solid state physics, in twenty minutes. We follow the course: what holds a "
                      "crystal together, how its atoms are arranged, how diffraction reveals that order, and how "
                      "the atoms vibrate. Then the electrons: free, in bands, in fields, and in semiconductors. "
                      "We end with superconductivity and magnetism. For each topic, the picture and the formulas "
                      "you should be able to write down without thinking."):
            self.play(Write(title), FadeIn(sub), run_time=2)
            self.play(LaggedStart(*[FadeIn(m, shift=RIGHT * 0.2) for m in items], lag_ratio=0.3),
                      run_time=self.t_left(0.9))
        self.play(FadeOut(VGroup(title, sub, cols)))
        self.card(1, "Bonding", r"Bindung im Festk\"orper")

        # ---- Lennard-Jones potential with a vibrating pair of atoms
        r0 = 2 ** (1 / 6)
        rmin = optimize.brentq(lambda r: lj(r) - 1.55, 0.9, 1.1)
        ax = Axes(x_range=[0.8, 2.6, 0.2], y_range=[-1.4, 1.6, 0.5], x_length=7.0, y_length=5.0,
                  axis_config={"include_ticks": False}).shift(LEFT * 2.7 + DOWN * 0.75)
        xl = MathTex(r"r/\sigma", font_size=32).next_to(ax.x_axis.get_end(), DOWN, buff=0.15)
        yl = MathTex(r"\varphi/\varepsilon", font_size=32).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)
        curve = ax.plot(lj, x_range=[rmin, 2.6, 0.005], color=YELLOW, stroke_width=4)
        rep = DashedVMobject(ax.plot(lambda r: 4 * r ** -12, x_range=[(4 / 1.55) ** (1 / 12), 2.6, 0.005],
                                     color=RED_C, stroke_width=2.5), num_dashes=40)
        att = DashedVMobject(ax.plot(lambda r: -4 * r ** -6, x_range=[(4 / 1.4) ** (1 / 6), 2.6, 0.005],
                                     color=BLUE_C, stroke_width=2.5), num_dashes=40)
        repl = MathTex(r"\propto r^{-12}", font_size=30, color=RED_C).next_to(ax.c2p(1.2, 4 * 1.2 ** -12), RIGHT, buff=0.15)
        attl = MathTex(r"\propto -r^{-6}", font_size=30, color=BLUE_C).next_to(ax.c2p(2.05, -4 * 2.05 ** -6), DOWN, buff=0.25)
        eq = MathTex(r"\varphi(r)=4\varepsilon\Big[\Big(\frac{\sigma}{r}\Big)^{12}-\Big(\frac{\sigma}{r}\Big)^{6}\Big]",
                     font_size=44).to_edge(UP, buff=0.3)
        rr = ValueTracker(2.4)
        A1 = always_redraw(lambda: Circle(radius=0.32, color=GREY_A, fill_opacity=0.5).move_to(
            [4.4 - 0.75 * rr.get_value(), 2.0, 0]))
        A2 = always_redraw(lambda: Circle(radius=0.32, color=GREY_A, fill_opacity=0.5).move_to(
            [4.4 + 0.75 * rr.get_value(), 2.0, 0]))
        rlab = always_redraw(lambda: MathTex("r", font_size=30).move_to([4.4, 1.45, 0]))
        rline = always_redraw(lambda: DoubleArrow([4.4 - 0.75 * rr.get_value(), 1.65, 0],
                                                  [4.4 + 0.75 * rr.get_value(), 1.65, 0], buff=0,
                                                  stroke_width=2, tip_length=0.15, color=GREY_B))
        dot = always_redraw(lambda: Dot(ax.c2p(rr.get_value(), lj(rr.get_value())), color=WHITE, radius=0.09))
        with self.say("Every solid is held together by electrostatics. The simplest case is a noble gas crystal. "
                      "A fluctuating dipole in one atom induces a dipole in its neighbour, and the two attract with "
                      "one over r to the sixth: the van der Waals force. When the closed shells overlap, the Pauli "
                      "principle pushes back, modelled as one over r to the twelfth. Together they form the "
                      "Lennard-Jones potential."):
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(A1), FadeIn(A2), FadeIn(rline), FadeIn(rlab),
                      run_time=1.2)
            self.play(Create(att), FadeIn(attl), run_time=1.5)
            self.play(Create(rep), FadeIn(repl), run_time=1.5)
            self.play(Write(eq), Create(curve), FadeIn(dot), run_time=2)
            self.play(rr.animate.set_value(r0), run_time=self.t_left(), rate_func=smooth)

        r0line = DashedLine(ax.c2p(r0, -1.4), ax.c2p(r0, 0), color=GREY_B)
        r0l = MathTex(r"r_0", font_size=30).next_to(ax.c2p(r0, -1.4), DOWN, buff=0.12)
        epsl = DashedLine(ax.c2p(0.8, -1), ax.c2p(r0, -1), color=GREY_B)
        epst = MathTex(r"-\varepsilon", font_size=30).next_to(ax.c2p(0.8, -1), LEFT, buff=0.1)
        kk = 72 / r0 ** 2
        par = ax.plot(lambda r: -1 + 0.5 * kk * (r - r0) ** 2, x_range=[r0 - 0.17, r0 + 0.17, 0.005],
                      color=GREEN_C, stroke_width=3)
        side = VGroup(
            MathTex(r"r_0=2^{1/6}\sigma=1.12\,\sigma,\quad \varphi(r_0)=-\varepsilon", font_size=32),
            MathTex(r"k=\varphi''(r_0)=\frac{72\,\varepsilon}{r_0^2},\quad \omega=\sqrt{k/\mu}", font_size=32, color=GREEN_C),
            MathTex(r"\text{fcc: } R_0=1.09\,\sigma,\quad U_B=-8.6\,N\varepsilon", font_size=32, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4).move_to([3.75, -0.6, 0])
        osc = ValueTracker(0)
        with self.say("Its minimum sits at r zero equals two to the one sixth sigma, with depth minus epsilon. "
                      "Near the minimum the curve is a parabola, with spring constant seventy-two epsilon over r "
                      "zero squared. That spring is where lattice vibrations will come from. In an fcc crystal, "
                      "summing over all neighbours gives R zero equals one point zero nine sigma, and a binding "
                      "energy of minus eight point six N epsilon."):
            self.play(Create(r0line), FadeIn(r0l), Create(epsl), FadeIn(epst), FadeIn(side[0]), run_time=1.5)
            self.play(Create(par), FadeIn(side[1]), run_time=1.5)
            n_osc = max(1, int(self.t_left() / 1.2))
            self.play(UpdateFromAlphaFunc(osc, lambda m, a: rr.set_value(r0 + 0.13 * np.sin(2 * PI * n_osc * a))),
                      FadeIn(side[2], run_time=1), run_time=self.t_left())
        self.clear_all()

        # ---- ionic chain: Madelung sum
        ions = VGroup()
        for j in range(-7, 8):
            col = PLUS if j % 2 == 0 else MINUS
            c = Circle(radius=0.3, color=col, fill_opacity=0.35).move_to([0.88 * j, 2.6, 0])
            s = MathTex("+" if j % 2 == 0 else "-", font_size=34).move_to(c)
            ions.add(VGroup(c, s))
        ref = ions[7]
        refbox = Circle(radius=0.42, color=YELLOW).move_to(ref)
        ax = Axes(x_range=[0, 12.5, 1], y_range=[0.8, 2.1, 0.5], x_length=6.6, y_length=3.6,
                  axis_config={"include_ticks": False}).move_to([-3.3, -1.5, 0])
        xl = MathTex("n", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        yl = Tex(r"partial sum", font_size=28).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)
        lim = DashedLine(ax.c2p(0, 2 * np.log(2)), ax.c2p(12.5, 2 * np.log(2)), color=YELLOW)
        liml = MathTex(r"2\ln2=1.386", font_size=30, color=YELLOW).move_to(ax.c2p(9.5, 1.85))
        terms = MathTex(r"\alpha=2\Big(1-\frac12+\frac13-\frac14+\dots\Big)", font_size=38).move_to([3.6, 0.9, 0])
        ub = MathTex(r"U_B=-\frac{N\alpha e^2}{4\pi\varepsilon_0R_0}\Big(1-\frac1n\Big)", font_size=40).move_to([3.6, -0.8, 0])
        nacl = MathTex(r"\alpha_\text{NaCl}=1.748", font_size=34, color=GREY_B).next_to(ub, DOWN, buff=0.4)
        S = np.cumsum([2 * (-1) ** (n + 1) / n for n in range(1, 13)])
        with self.say("In an ionic crystal like sodium chloride every ion feels every other ion. Along a chain "
                      "the neighbours alternate in sign, so the Coulomb sum alternates too: two, minus one, plus "
                      "two thirds, and so on. It converges to the Madelung constant, two ln two. In three "
                      "dimensions such sums converge only if you add them up in neutral cells."):
            self.play(LaggedStart(*[FadeIn(i, scale=0.5) for i in ions], lag_ratio=0.05), Create(refbox), run_time=1.5)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Write(terms), run_time=1.5)
            per = self.t_left(0.8) / 12
            for n in range(1, 13):
                anims = [FadeIn(Dot(ax.c2p(n, S[n - 1]), radius=0.07, color=WHITE))]
                if n <= 7:
                    anims.append(Indicate(VGroup(ions[7 - n], ions[7 + n]), scale_factor=1.25))
                self.play(*anims, run_time=per)
            self.play(Create(lim), FadeIn(liml), run_time=self.t_left())
        with self.say("Add a short-range repulsion, one over r to the n, and minimise. The binding energy is minus "
                      "N alpha e squared over four pi epsilon zero R zero, times one minus one over n. For sodium "
                      "chloride, alpha is one point seven four eight."):
            self.play(Write(ub), run_time=2.5)
            self.play(FadeIn(nacl))
        self.clear_all()

        # ---- the five bond types
        head = Tex("Five kinds of bonds", font_size=44).to_edge(UP, buff=0.4)
        rows = [("type", "electrons", "directional", "energy", "examples"),
                ("van der Waals", "fluctuating dipoles", "no", r"0.02--0.2 eV", "Ar, Xe"),
                ("ionic", "transferred", "no", r"6--11 eV / pair", "NaCl, LiF"),
                ("covalent", "shared pairs", "yes", r"2--8 eV", "diamond, Si"),
                ("metallic", "electron sea", "no", r"1--6 eV", "Na, Cu, Fe"),
                ("hydrogen", "proton bridge", "yes", r"0.2 eV / bond", "ice, DNA")]
        xs = [-6.6, -3.5, -0.2, 1.9, 4.7]
        table = VGroup()
        for i, row in enumerate(rows):
            y = 2.2 - 0.95 * i
            cells = VGroup()
            for j, txt in enumerate(row):
                t = Tex(txt, font_size=32, color=GREY_B if i == 0 else (YELLOW if j == 0 else WHITE))
                t.move_to([xs[j], y, 0], aligned_edge=LEFT)
                cells.add(t)
            table.add(cells)
        rule = Line([-6.7, 1.75, 0], [6.9, 1.75, 0], color=GREY_C, stroke_width=1.5)
        with self.say("Those are two of five bond types. Covalent bonds share electron pairs and are directional, "
                      "which is why diamond and silicon are tetrahedral. Metals hold together through a delocalised "
                      "electron sea. Hydrogen bonds are weak, about two tenths of an electronvolt, but they hold ice "
                      "and DNA together. For each type, know who holds the electrons, whether the bond is "
                      "directional, and its energy scale."):
            self.play(FadeIn(head), FadeIn(table[0]), Create(rule), run_time=1)
            self.play(LaggedStart(*[FadeIn(r, shift=UP * 0.15) for r in table[1:]], lag_ratio=0.5),
                      run_time=self.t_left(0.5))
            self.play(Indicate(table[3][0]), Indicate(table[3][2]), run_time=1.2)
            self.wait(self.t_left(0.5))
            self.play(Circumscribe(VGroup(table[1:]), color=YELLOW, buff=0.1), run_time=1.5)
        self.clear_all()


# =========================================================================== 2
class E6C02Lattices(Chapter):
    TITLE = "Lattices and the reciprocal lattice"

    def construct(self):
        self.card(2, "Lattices and the reciprocal lattice", r"Gitter und reziprokes Gitter")
        a1 = np.array([1.25, 0.0, 0])
        a2 = np.array([0.45, 1.05, 0])
        O = np.array([-3.6, -0.4, 0])
        u = 0.5 * a1 + 0.42 * a2
        pts = []
        for i in range(-6, 7):
            for j in range(-5, 6):
                p = O + i * a1 + j * a2
                if -6.9 < p[0] < 0.4 and -3.6 < p[1] < 3.0:
                    pts.append((i, j, p))
        big = VGroup(*[Dot(p, radius=0.17, color=ATOM_A) for _, _, p in pts])
        small = VGroup(*[Dot(p + u, radius=0.1, color=ATOM_B) for _, _, p in pts if -6.9 < (p + u)[0] < 0.4
                         and (p + u)[1] < 3.0])
        latt = VGroup(*[Dot(p, radius=0.06, color=WHITE) for _, _, p in pts])
        eq1 = Tex(r"crystal $=$ lattice $+$ basis", font_size=40).move_to([3.7, 2.6, 0])
        eq1d = Tex(r"(Kristall $=$ Gitter $+$ Basis)", font_size=30, color=GREY_B).next_to(eq1, DOWN, buff=0.15)
        Rv = MathTex(r"\mathbf R=n_1\mathbf a_1+n_2\mathbf a_2+n_3\mathbf a_3,\quad n_i\in\mathbb Z", font_size=34)
        Rv.move_to([3.7, 1.2, 0])
        va1 = Arrow(O, O + a1, buff=0, color=YELLOW, stroke_width=5, max_tip_length_to_length_ratio=0.2)
        va2 = Arrow(O, O + a2, buff=0, color=YELLOW, stroke_width=5, max_tip_length_to_length_ratio=0.2)
        la1 = MathTex(r"\mathbf a_1", font_size=30, color=YELLOW).next_to(va1, DOWN, buff=0.08)
        la2 = MathTex(r"\mathbf a_2", font_size=30, color=YELLOW).next_to(va2.get_end(), LEFT, buff=0.08)
        cell = Polygon(O, O + a1, O + a1 + a2, O + a2, color=YELLOW, fill_opacity=0.15, stroke_width=3)
        with self.say("A crystal is a lattice plus a basis. Mark one point in every repeating unit, and you get "
                      "the Bravais lattice: all vectors R equals n one a one plus n two a two plus n three a three, "
                      "with integer n. Put the same group of atoms, the basis, at every lattice point, and the "
                      "crystal is back."):
            self.play(LaggedStart(*[FadeIn(d) for d in big], lag_ratio=0.01),
                      LaggedStart(*[FadeIn(d) for d in small], lag_ratio=0.01), run_time=1.5)
            self.play(Write(eq1), FadeIn(eq1d), run_time=1.5)
            self.play(big.animate.set_opacity(0.25), small.animate.set_opacity(0.25), FadeIn(latt), run_time=1.2)
            self.play(GrowArrow(va1), GrowArrow(va2), FadeIn(la1), FadeIn(la2), Write(Rv), run_time=2)
            bA = Dot(O, radius=0.17, color=ATOM_A)
            bB = Dot(O + u, radius=0.1, color=ATOM_B)
            self.play(FadeIn(bA), FadeIn(bB), Indicate(VGroup(bA, bB), scale_factor=1.4), run_time=self.t_left(0.6))
            self.play(big.animate.set_opacity(1), small.animate.set_opacity(1), run_time=self.t_left())

        alt = Polygon(O, O + a1, O + 2 * a1 + a2, O + a1 + a2, color=TEAL_C, fill_opacity=0.15, stroke_width=3)
        cl = Tex(r"primitive cell: one lattice point,\\ $V_Z=|\mathbf a_1\cdot(\mathbf a_2\times\mathbf a_3)|$",
                 font_size=32).move_to([3.7, -0.3, 0])
        P0 = O + 2 * a1 + 1 * a2
        nbs = [P0 + i * a1 + j * a2 for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
        nbs += [P0 + 2 * a1 - a2, P0 - 2 * a1 + a2, P0 + a1 - 2 * a2, P0 - a1 + 2 * a2]
        poly = ws_cell(P0, nbs)
        spokes = VGroup(*[Line(P0, q, color=GREY_B, stroke_width=2) for q in nbs[:8]])
        ws = Polygon(*poly, color=GREEN_C, fill_opacity=0.25, stroke_width=4)
        wsl = Tex(r"Wigner--Seitz cell", font_size=32, color=GREEN_C).move_to([3.7, -1.9, 0])
        with self.say("The cell spanned by primitive vectors contains exactly one lattice point. The choice is not "
                      "unique, but every primitive cell has the same volume, a quick test for primitivity. The most "
                      "symmetric choice is the Wigner-Seitz cell: connect a point to its neighbours, bisect the "
                      "lines, and keep the region closest to the point."):
            self.play(Create(cell), FadeIn(cl), run_time=1.5)
            self.play(Transform(cell, alt), run_time=1.5)
            self.play(Create(spokes), run_time=1.5)
            self.play(DrawBorderThenFill(ws), FadeIn(wsl), FadeOut(spokes), run_time=self.t_left())
        self.clear_all()

        # ---- cubic lattices
        s = 1.75
        names = ["sc", "bcc", "fcc"]
        xs = [-3.2, 0.8, 4.8]
        cubes = VGroup()
        corners = [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
        edges = [(p, q) for p in corners for q in corners if sum(abs(np.array(p) - np.array(q))) == 1 and p < q]
        for k, (name, x0) in enumerate(zip(names, xs)):
            o = np.array([x0 - 1.1, 0.0, 0])
            g = VGroup()
            for p, q in edges:
                g.add(Line(proj(o, s, *p), proj(o, s, *q), color=GREY_B, stroke_width=2))
            for p in corners:
                g.add(Dot(proj(o, s, *p), radius=0.12, color=GREY_A))
            if name == "bcc":
                g.add(Dot(proj(o, s, 0.5, 0.5, 0.5), radius=0.14, color=YELLOW))
            if name == "fcc":
                for f in [(0.5, 0.5, 0), (0.5, 0.5, 1), (0.5, 0, 0.5), (0.5, 1, 0.5), (0, 0.5, 0.5), (1, 0.5, 0.5)]:
                    g.add(Dot(proj(o, s, *f), radius=0.13, color=YELLOW))
            g.add(Tex(name, font_size=40).move_to([x0 + 0.1, 3.0, 0]))
            cubes.add(g)
        data = [[r"points per cube", "1", "2", "4"],
                [r"nearest neighbours", "6", "8", "12"],
                [r"distance", r"$a$", r"$\frac{\sqrt3}{2}a$", r"$\frac{a}{\sqrt2}$"],
                [r"packing", "0.52", "0.68", "0.74"]]
        tab = VGroup()
        for i, row in enumerate(data):
            y = -1.0 - 0.72 * i
            tab.add(Tex(row[0], font_size=30, color=GREY_B).move_to([-6.9, y, 0], aligned_edge=LEFT))
            for j in range(3):
                tab.add(Tex(row[j + 1], font_size=32).move_to([xs[j] + 0.1, y, 0]))
        with self.say("In three dimensions, learn the three cubic lattices. Simple cubic has one point per cube and "
                      "six nearest neighbours. Body-centred cubic adds the cube centre: two points and eight "
                      "neighbours. Face-centred cubic adds the face centres: four points, twelve neighbours, and "
                      "the densest packing, seventy-four percent. Diamond, silicon and sodium chloride are fcc "
                      "lattices with a two-atom basis."):
            for c in cubes:
                self.play(Create(c), run_time=1.2)
            self.play(LaggedStart(*[FadeIn(t) for t in tab], lag_ratio=0.08), run_time=self.t_left())
        self.clear_all()

        # ---- reciprocal lattice of the hexagonal net, Brillouin zone
        A = 1.05
        h1 = A * np.array([1, 0, 0])
        h2 = A * np.array([0.5, np.sqrt(3) / 2, 0])
        Or = np.array([-4.2, -0.9, 0])
        real = VGroup(*[Dot(Or + i * h1 + j * h2, radius=0.07) for i in range(-5, 6) for j in range(-4, 5)
                        if np.linalg.norm(i * h1 + j * h2) < 2.75])
        ra1 = Arrow(Or, Or + h1, buff=0, color=YELLOW, stroke_width=4, max_tip_length_to_length_ratio=0.2)
        ra2 = Arrow(Or, Or + h2, buff=0, color=YELLOW, stroke_width=4, max_tip_length_to_length_ratio=0.2)
        lr1 = MathTex(r"\mathbf a_1", font_size=28, color=YELLOW).next_to(ra1, DOWN, buff=0.05)
        lr2 = MathTex(r"\mathbf a_2", font_size=28, color=YELLOW).next_to(ra2.get_end(), LEFT, buff=0.05)
        rt = Tex("real space", font_size=32, color=GREY_B).move_to(Or + UP * 3.1)
        # reciprocal vectors in units scaled for display: |b| = 4 pi /(sqrt3 a), drawn with scale fac
        fac = 0.18
        b1 = fac * 2 * PI / A * np.array([1, -1 / np.sqrt(3), 0])
        b2 = fac * 2 * PI / A * np.array([0, 2 / np.sqrt(3), 0])
        Ok = np.array([2.4, -0.9, 0])
        recip = VGroup(*[Dot(Ok + i * b1 + j * b2, radius=0.08, color=TEAL_C) for i in range(-4, 5)
                         for j in range(-4, 5) if np.linalg.norm(i * b1 + j * b2) < 3.0])
        rb1 = Arrow(Ok, Ok + b1, buff=0, color=TEAL_C, stroke_width=4, max_tip_length_to_length_ratio=0.12)
        rb2 = Arrow(Ok, Ok + b2, buff=0, color=TEAL_C, stroke_width=4, max_tip_length_to_length_ratio=0.12)
        lb1 = MathTex(r"\mathbf b_1", font_size=28, color=TEAL_C).next_to(rb1.get_end(), DR, buff=0.02)
        lb2 = MathTex(r"\mathbf b_2", font_size=28, color=TEAL_C).next_to(rb2.get_end(), RIGHT, buff=0.08)
        kt = Tex("reciprocal space", font_size=32, color=GREY_B).move_to(Ok + UP * 3.1)
        bnb = [Ok + i * b1 + j * b2 for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]
        bz = Polygon(*ws_cell(Ok, bnb), color=YELLOW, fill_opacity=0.2, stroke_width=3)
        bzl = Tex(r"1st Brillouin zone", font_size=28, color=YELLOW).next_to(bz, DOWN, buff=0.12)
        beq = MathTex(r"\mathbf b_1=2\pi\,\frac{\mathbf a_2\times\mathbf a_3}{V_Z},\qquad "
                      r"\mathbf a_i\cdot\mathbf b_j=2\pi\,\delta_{ij}", font_size=38).to_edge(UP, buff=0.25)
        with self.say("Everything periodic in a crystal, like the electron density, is a Fourier series. Its wave "
                      "vectors form the reciprocal lattice, spanned by b one equals two pi times a two cross a three "
                      "over the cell volume, so that a i dot b j equals two pi delta i j. The hexagonal lattice has a "
                      "hexagonal reciprocal lattice, turned by thirty degrees, and fcc and bcc are reciprocal to "
                      "each other. The Wigner-Seitz cell of the reciprocal lattice is the first Brillouin zone."):
            self.play(FadeIn(real), FadeIn(rt), GrowArrow(ra1), GrowArrow(ra2), FadeIn(lr1), FadeIn(lr2), run_time=1.5)
            self.play(Write(beq), run_time=2.5)
            self.play(FadeIn(recip), FadeIn(kt), GrowArrow(rb1), GrowArrow(rb2), FadeIn(lb1), FadeIn(lb2),
                      run_time=self.t_left(0.5))
            self.play(DrawBorderThenFill(bz), FadeIn(bzl), run_time=self.t_left())
        self.clear_all()

        # ---- lattice planes <-> reciprocal vectors (square net)
        a = 0.62
        Oq = np.array([-3.4, -0.5, 0])
        sq = VGroup(*[Dot(Oq + a * np.array([i, j, 0]), radius=0.06) for i in range(-5, 6) for j in range(-5, 6)])
        clip = Square(side_length=10 * a).move_to(Oq)

        def planes(h, k):
            g = VGroup()
            n = np.array([h, k, 0.0]) / np.hypot(h, k)
            d = a / np.hypot(h, k)
            t = np.array([-n[1], n[0], 0])
            for m in range(-12, 13):
                c = Oq + m * d * n
                ends = []
                for sgn in (-1, 1):
                    ends.append(c + sgn * 6 * t)
                seg = Line(ends[0], ends[1])
                # clip to the square of points
                ptsl = []
                for lam in np.linspace(-6, 6, 400):
                    p = c + lam * t
                    if abs(p[0] - Oq[0]) <= 5 * a + 1e-6 and abs(p[1] - Oq[1]) <= 5 * a + 1e-6:
                        ptsl.append(p)
                if len(ptsl) > 1:
                    g.add(Line(ptsl[0], ptsl[-1], color=BLUE_C, stroke_width=2.5))
            G = Arrow(Oq, Oq + 0.9 * np.array([h, k, 0]), buff=0, color=YELLOW, stroke_width=5,
                      max_tip_length_to_length_ratio=0.15)
            lab = MathTex(rf"({h}{k})", font_size=34, color=BLUE_C).next_to(clip, UP, buff=0.15)
            return VGroup(g, G, lab)

        P = planes(1, 0)
        dtxt = VGroup(
            MathTex(r"\mathbf G_{hkl}\perp(hkl)", font_size=40),
            MathTex(r"d_{hkl}=\frac{2\pi}{|\mathbf G_{hkl}|}", font_size=40),
            MathTex(r"\text{cubic: }d_{hkl}=\frac{a}{\sqrt{h^2+k^2+l^2}}", font_size=40, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.5).move_to([3.6, 0.3, 0])
        with self.say("And every reciprocal vector G h k l stands perpendicular to a family of lattice planes with "
                      "Miller indices h k l, with spacing d equals two pi over the length of G. For cubic lattices, "
                      "d is a over the square root of h squared plus k squared plus l squared. Planes in real space "
                      "are points in reciprocal space."):
            self.play(FadeIn(sq), Create(P[0]), GrowArrow(P[1]), FadeIn(P[2]), FadeIn(dtxt[0]), run_time=2)
            for hk in [(1, 1), (2, 1)]:
                Q = planes(*hk)
                self.play(Transform(P, Q), run_time=1.5)
                self.wait(0.3)
            self.play(FadeIn(dtxt[1]), run_time=1)
            self.play(FadeIn(dtxt[2]), run_time=self.t_left())
        self.clear_all()


# =========================================================================== 3
class E6C03Diffraction(Chapter):
    TITLE = "Diffraction and the structure factor"

    def construct(self):
        self.card(3, "Diffraction and the structure factor", "Strukturbestimmung")
        g = 0.78
        O = np.array([4.1, -0.5, 0])
        kmag = 3.1
        C = O + LEFT * kmag
        ang = ValueTracker(0.0)
        win = (-2.3, 6.9, -3.7, 3.3)
        base = [np.array([i * g, j * g, 0]) for i in range(-14, 6) for j in range(-10, 11)]

        def rot(v, th):
            c, s = np.cos(th), np.sin(th)
            return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], 0])

        def lattice():
            th = ang.get_value()
            grp = VGroup()
            for v in base:
                p = O + rot(v, th)
                if not (win[0] < p[0] < win[1] and win[2] < p[1] < win[3]):
                    continue
                on = abs(np.linalg.norm(p - C) - kmag) < 0.07 and np.linalg.norm(v) > 1e-6
                grp.add(Dot(p, radius=0.13 if on else 0.05, color=YELLOW if on else TEAL_C))
            return grp

        def kvecs():
            th = ang.get_value()
            grp = VGroup()
            for v in base:
                p = O + rot(v, th)
                if np.linalg.norm(v) > 1e-6 and abs(np.linalg.norm(p - C) - kmag) < 0.07 and \
                        win[0] < p[0] < win[1] and win[2] < p[1] < win[3]:
                    grp.add(Arrow(C, p, buff=0, color=YELLOW, stroke_width=3, max_tip_length_to_length_ratio=0.06))
                    grp.add(Arrow(O, p, buff=0, color=RED_C, stroke_width=3, max_tip_length_to_length_ratio=0.1))
            return grp

        L = always_redraw(lattice)
        sphere = Circle(radius=kmag, color=WHITE, stroke_width=2.5).move_to(C)
        k0 = Arrow(C, O, buff=0, color=BLUE_C, stroke_width=5, max_tip_length_to_length_ratio=0.06)
        k0l = MathTex(r"\mathbf k_0", font_size=32, color=BLUE_C).next_to(k0, DOWN, buff=0.08).shift(LEFT * 0.6)
        Ol = MathTex("0", font_size=28).next_to(O, DR, buff=0.05)
        left = VGroup(
            MathTex(r"A(\mathbf K)=\int\varrho(\mathbf r)\,e^{-i\mathbf K\cdot\mathbf r}\,\mathrm dV", font_size=32),
            MathTex(r"\mathbf K=\mathbf k-\mathbf k_0,\quad I\propto|A|^2", font_size=32),
            MathTex(r"\text{Laue: }\ \mathbf K=\mathbf G", font_size=38, color=YELLOW),
            MathTex(r"K=2k\sin\theta,\ \ G=\frac{2\pi n}{d}", font_size=32),
            MathTex(r"\Rightarrow\ 2d\sin\theta=n\lambda", font_size=38, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.38).move_to([-4.8, 0.2, 0])
        for m in left:
            m.set_z_index(3)
        shade = Rectangle(width=4.6, height=8.2, stroke_width=0, fill_color=BLACK, fill_opacity=1).move_to([-4.85, 0, 0])
        shade.set_z_index(2)
        with self.say("X-rays, neutrons or electrons with a wavelength of about an angstrom scatter elastically off "
                      "the crystal. The amplitude is the Fourier transform of the scattering density: A of K equals "
                      "the integral of rho of r, e to the minus i K dot r, with the scattering vector K equals k "
                      "minus k zero. Only the intensity, A squared, is measured."):
            self.add(shade)
            self.play(FadeIn(left[0]), run_time=1.5)
            self.play(FadeIn(left[1]), run_time=1.5)
            self.play(FadeIn(L), GrowArrow(k0), FadeIn(k0l), FadeIn(Ol), run_time=self.t_left())
        with self.say("Because rho is periodic, the amplitude vanishes unless K is a reciprocal lattice vector. That "
                      "is the Laue condition, K equals G. Ewald turned it into a picture: draw k zero ending at the "
                      "origin of the reciprocal lattice, and a sphere of radius k around its start. Every reciprocal "
                      "lattice point on that sphere gives a reflection."):
            self.play(FadeIn(left[2], scale=1.2), run_time=1.5)
            self.play(Create(sphere), run_time=2)
            K = always_redraw(kvecs)
            self.add(K)
            self.play(ang.animate.set_value(0.12), run_time=self.t_left(), rate_func=smooth)
        with self.say("For a fixed crystal and wavelength, usually no point lies on the sphere. So you rotate the "
                      "crystal, or use a powder of many crystallites, or a broad spectrum, as in the Laue method. "
                      "Since K equals two k sine theta, and G equals two pi n over d, the Laue condition is Bragg's "
                      "law: two d sine theta equals n lambda."):
            self.play(ang.animate.set_value(0.55), run_time=self.t_left(0.55), rate_func=linear)
            self.play(FadeIn(left[3]), FadeIn(left[4]), run_time=self.t_left())
        self.clear_all()

        # ---- structure factor: reflections in the (hk0) plane
        sfx = VGroup(
            MathTex(r"S_{hkl}=\sum_\alpha f_\alpha\,e^{-2\pi i(hu_\alpha+kv_\alpha+lw_\alpha)}", font_size=38),
            MathTex(r"I_{hkl}\propto|S_{hkl}|^2", font_size=36),
        ).arrange(DOWN, buff=0.3).move_to([3.5, 2.5, 0])
        sp = 0.64
        Oc = np.array([-3.4, -0.4, 0])
        grid = {}
        for h in range(-5, 6):
            for k in range(-5, 6):
                grid[(h, k)] = Dot(Oc + sp * np.array([h, k, 0]), radius=0.1, color=TEAL_C)
        G = VGroup(*grid.values())
        hl = MathTex("h", font_size=30).move_to(Oc + sp * np.array([6, 0, 0]))
        kl = MathTex("k", font_size=30).move_to(Oc + sp * np.array([0, 6, 0]))
        lab = MathTex(r"l=0", font_size=30, color=GREY_B).move_to(Oc + sp * np.array([-4.6, 6, 0]))
        tag = Tex("simple cubic: all", font_size=34).move_to([3.5, 0.8, 0])
        rules = VGroup(
            MathTex(r"\text{bcc: } S=f\big[1+e^{-i\pi(h+k+l)}\big]\ \Rightarrow\ h+k+l\ \text{even}", font_size=32),
            MathTex(r"\text{fcc: } h,k,l\ \text{all even or all odd}", font_size=32),
            MathTex(r"\text{diamond: also not }h+k+l=4n+2", font_size=32),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to([3.4, -0.9, 0])
        rules.scale_to_fit_width(min(rules.width, 6.6))
        rules.move_to([3.6, -0.9, 0])
        orig = Dot(Oc, radius=0.1, color=WHITE)
        with self.say("The lattice decides where reflections can appear, and the basis decides how strong they are. "
                      "Add up the atomic form factors f over the atoms of the cell, each with its phase: the "
                      "structure factor, S h k l. The form factor itself tends to the number of electrons, Z, in "
                      "the forward direction and falls off at large K."):
            self.play(Write(sfx[0]), run_time=2.5)
            self.play(FadeIn(sfx[1]), LaggedStart(*[FadeIn(d) for d in G], lag_ratio=0.005), FadeIn(hl), FadeIn(kl),
                      FadeIn(lab), FadeIn(orig), FadeIn(tag), run_time=self.t_left())

        def kill(pred):
            gone = [d for (h, k), d in grid.items() if pred(h, k) and d.get_fill_opacity() > 0.5]
            return [d.animate.set_fill(opacity=0.12).scale(0.6) for d in gone]

        with self.say("Here are the reflections of a cubic crystal in the plane l equals zero. Describe bcc by the "
                      "cube with two atoms: S equals f times one plus e to the minus i pi h plus k plus l, so every "
                      "reflection with odd h plus k plus l vanishes. For fcc, only reflections with h, k, l all even "
                      "or all odd survive. Diamond adds a second fcc lattice, shifted by a quarter of the diagonal, "
                      "and also kills the even ones with h plus k plus l equal to four n plus two, like two zero zero."):
            self.play(FadeIn(rules[0]), *kill(lambda h, k: (h + k) % 2 == 1),
                      Transform(tag, Tex("bcc", font_size=34).move_to(tag)), run_time=self.t_left(0.3))
            self.play(FadeIn(rules[1]), *kill(lambda h, k: h % 2 == 1 or k % 2 == 1),
                      Transform(tag, Tex("fcc", font_size=34).move_to(tag)), run_time=self.t_left(0.35))
            self.play(FadeIn(rules[2]), *kill(lambda h, k: h % 2 == 0 and k % 2 == 0 and (h + k) % 4 == 2),
                      Transform(tag, Tex("diamond", font_size=34).move_to(tag)), run_time=self.t_left())
        note = Tex(r"extinctions $=$ you indexed with a non-primitive cell", font_size=34, color=YELLOW).to_edge(DOWN, buff=0.35)
        with self.say("Such extinctions tell you that you indexed with a cell larger than the primitive one. The "
                      "surviving points are the true reciprocal lattice: fcc for a bcc crystal, bcc for an fcc one."):
            self.play(Write(note), run_time=2)
        self.clear_all()


# =========================================================================== 4
def diatomic(q, M1=1.0, M2=2.0, C=1.0):
    """q in units of 1/a. Returns (w_ac, w_opt), (vec_ac, vec_opt) with vec = (U, V)."""
    off = -C * (1 + np.exp(-1j * q))
    K = np.array([[2 * C, off], [np.conj(off), 2 * C]])
    M = np.diag([M1, M2])
    w2, vec = linalg.eigh(K, M)
    return np.sqrt(np.clip(w2, 0, None)), vec.T


class E6C04Phonons(Chapter):
    TITLE = "Lattice vibrations and phonons"

    def construct(self):
        self.card(4, "Lattice vibrations and phonons", "Gitterdynamik")
        # ---- monatomic chain + dispersion
        q = ValueTracker(0.25)         # in units of pi/a
        t = ValueTracker(0)
        t.add_updater(lambda m, dt: m.increment_value(dt))
        self.add(t)
        d = 0.82
        xs = np.arange(-7, 8) * d
        y0 = 2.3
        amp = 0.42

        def w_of(qq):
            return 2 * abs(np.sin(PI * qq / 2))

        def disp(s, qq):
            return amp * np.cos(PI * qq * s - 2.2 * w_of(qq) * t.get_value())

        chain = always_redraw(lambda: VGroup(*[Dot([x, y0 + disp(s, q.get_value()), 0], radius=0.13, color=ATOM_A)
                                               for s, x in zip(range(-7, 8), xs)]))
        springs = always_redraw(lambda: VGroup(*[Line([xs[i], y0 + disp(i - 7, q.get_value()), 0],
                                                      [xs[i + 1], y0 + disp(i - 6, q.get_value()), 0],
                                                      color=GREY_C, stroke_width=2) for i in range(len(xs) - 1)]))
        wave = always_redraw(lambda: FunctionGraph(
            lambda x: y0 + amp * np.cos(PI * q.get_value() * x / d - 2.2 * w_of(q.get_value()) * t.get_value()),
            x_range=[xs[0], xs[-1], 0.01], color=ATOM_A, stroke_width=1.5, stroke_opacity=0.5))
        ax = Axes(x_range=[-1, 1, 0.5], y_range=[0, 2.3, 1], x_length=6.0, y_length=3.4,
                  axis_config={"include_ticks": False}).move_to([-3.2, -1.9, 0])
        ql = MathTex("q", font_size=30).next_to(ax.x_axis.get_end(), RIGHT, buff=0.1)
        wl = MathTex(r"\omega", font_size=30).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        zb = VGroup(*[MathTex(s, font_size=26).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                      for s, v in [(r"-\frac{\pi}{a}", -1), (r"\frac{\pi}{a}", 1)]])
        disp_c = ax.plot(w_of, x_range=[-1, 1, 0.005], color=YELLOW, stroke_width=4)
        sound = DashedLine(ax.c2p(0, 0), ax.c2p(0.7, PI * 0.7), color=GREY_B)
        qd = always_redraw(lambda: Dot(ax.c2p(q.get_value(), w_of(q.get_value())), color=WHITE,
                                       radius=0.09))
        eq = MathTex(r"\omega(q)=2\sqrt{\frac{C}{M}}\,\Big|\sin\frac{qa}{2}\Big|", font_size=42).move_to([3.6, -0.9, 0])
        eqs = MathTex(r"q\to0:\ \ \omega=v_s\,q", font_size=34, color=GREY_B).next_to(eq, DOWN, buff=0.35)
        with self.say("Couple each atom to its neighbours with springs of constant C, the parabola at the bottom of "
                      "the potential from chapter one. A wave with wave vector q runs along the chain, and Newton's "
                      "equations give the dispersion relation: omega equals two root C over M times sine q a over "
                      "two. At long wavelengths it is linear, sound with a constant velocity. Towards the edge of the "
                      "zone it flattens."):
            self.add(springs, wave, chain)
            self.play(Create(ax), FadeIn(ql), FadeIn(wl), FadeIn(zb), run_time=1.2)
            self.play(Create(disp_c), FadeIn(qd), Write(eq), run_time=2)
            self.play(Create(sound), FadeIn(eqs), run_time=1)
            self.play(q.animate.set_value(0.9), run_time=self.t_left(), rate_func=smooth)

        alias = always_redraw(lambda: FunctionGraph(
            lambda x: y0 + amp * np.cos(PI * (q.get_value() - 2) * x / d - 2.2 * w_of(q.get_value()) * t.get_value()),
            x_range=[xs[0], xs[-1], 0.01], color=RED_C, stroke_width=2.5))
        al = MathTex(r"q-\frac{2\pi}{a}", font_size=32, color=RED_C).move_to([5.9, 3.45, 0])
        al0 = MathTex(r"q", font_size=32, color=ATOM_A).next_to(al, LEFT, buff=0.5)
        vg = MathTex(r"q=\pm\frac{\pi}{a}:\ v_g=\frac{\partial\omega}{\partial q}=0", font_size=34, color=YELLOW)
        vg.next_to(eqs, DOWN, buff=0.35)
        with self.say("Why stop at pi over a? A wave with q minus two pi over a wiggles faster between the atoms, but "
                      "between the atoms there is nothing to move. At the atoms it gives exactly the same "
                      "displacements. So all distinct waves fit into the first Brillouin zone. At its edge the group "
                      "velocity is zero: a standing wave, Bragg reflected by the lattice."):
            self.play(q.animate.set_value(0.55), run_time=1.5)
            self.play(Create(alias), FadeIn(al), FadeIn(al0), run_time=1.5)
            self.wait(self.t_left(0.45))
            self.play(FadeOut(alias), FadeOut(al), FadeOut(al0), q.animate.set_value(1.0), run_time=1.5)
            self.play(FadeIn(vg), run_time=self.t_left())
        self.clear_all()

        # ---- diatomic chain, M2 = 2 M1
        qq = ValueTracker(0.12)      # q in units of pi/a
        br = ValueTracker(0)         # 0 acoustic, 1 optical
        t = ValueTracker(0)
        t.add_updater(lambda m, dt: m.increment_value(dt))
        self.add(t)
        cell = 1.5
        ncell = 9
        x0 = -cell * (ncell - 1) / 2
        y0 = 2.45

        def positions():
            qv = qq.get_value() * PI
            w, vec = diatomic(qv)
            b = int(round(br.get_value()))
            U, V = vec[b]
            big = U if abs(U) >= abs(V) else V
            ph0 = np.conj(big) / abs(big)           # fix the arbitrary global phase
            nrm = max(abs(U), abs(V))
            U, V = U * ph0 / nrm, V * ph0 / nrm
            ph = 1.6 * w[b] * t.get_value()
            A = [(x0 + s * cell, y0 + 0.45 * np.real(U * np.exp(1j * (qv * s - ph)))) for s in range(ncell)]
            B = [(x0 + (s + 0.5) * cell, y0 + 0.45 * np.real(V * np.exp(1j * (qv * s - ph)))) for s in range(ncell - 1)]
            return A, B

        def chain2():
            A, B = positions()
            g = VGroup()
            seq = [p for pair in zip(A, B + [None]) for p in pair if p is not None]
            for (xa, ya), (xb, yb) in zip(seq[:-1], seq[1:]):
                g.add(Line([xa, ya, 0], [xb, yb, 0], color=GREY_C, stroke_width=2))
            for x, y in A:
                g.add(Dot([x, y, 0], radius=0.12, color=ATOM_A))
            for x, y in B:
                g.add(Dot([x, y, 0], radius=0.2, color=ATOM_B))
            return g

        ch = always_redraw(chain2)
        ax = Axes(x_range=[-1, 1, 0.5], y_range=[0, 1.95, 1], x_length=6.0, y_length=3.6,
                  axis_config={"include_ticks": False}).move_to([-3.3, -1.75, 0])
        ql = MathTex("q", font_size=30).next_to(ax.x_axis.get_end(), RIGHT, buff=0.1)
        wl = MathTex(r"\omega", font_size=30).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        zb = VGroup(*[MathTex(s, font_size=26).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                      for s, v in [(r"-\frac{\pi}{a}", -1), (r"\frac{\pi}{a}", 1)]])
        ks = np.linspace(-1, 1, 201)
        W = np.array([diatomic(k * PI)[0] for k in ks])
        acu = VMobject(color=BLUE_C, stroke_width=4).set_points_smoothly([ax.c2p(k, w) for k, w in zip(ks, W[:, 0])])
        opt = VMobject(color=RED_C, stroke_width=4).set_points_smoothly([ax.c2p(k, w) for k, w in zip(ks, W[:, 1])])
        gap = Rectangle(width=ax.c2p(1, 0)[0] - ax.c2p(-1, 0)[0], height=ax.c2p(0, np.sqrt(2))[1] - ax.c2p(0, 1)[1],
                        stroke_width=0, fill_color=GREY_B, fill_opacity=0.25).move_to(ax.c2p(0, (1 + np.sqrt(2)) / 2))
        gl = VGroup(MathTex(r"\sqrt{2C/M_1}", font_size=26, color=RED_C).next_to(ax.c2p(1, np.sqrt(2)), RIGHT, buff=0.1),
                    MathTex(r"\sqrt{2C/M_2}", font_size=26, color=BLUE_C).next_to(ax.c2p(1, 1), RIGHT, buff=0.1),
                    MathTex(r"\sqrt{2C/\mu}", font_size=26, color=RED_C).next_to(ax.c2p(0, np.sqrt(3)), UP, buff=0.08))
        lac = Tex("acoustic", font_size=28, color=BLUE_C).next_to(ax.c2p(-0.55, 0.62), LEFT, buff=0.1)
        lop = Tex("optical", font_size=28, color=RED_C).next_to(ax.c2p(-0.55, 1.62), UP, buff=0.1)
        qd = always_redraw(lambda: Dot(ax.c2p(qq.get_value(), diatomic(qq.get_value() * PI)[0][int(round(br.get_value()))]),
                                       radius=0.09, color=WHITE))
        eq = MathTex(r"\omega^2=C\Big(\frac1{M_1}+\frac1{M_2}\Big)\mp C\sqrt{\Big(\frac1{M_1}+\frac1{M_2}\Big)^2"
                     r"-\frac{4}{M_1M_2}\sin^2\frac{qa}{2}}", font_size=30).move_to([3.7, 0.55, 0])
        eq.scale_to_fit_width(min(eq.width, 6.4))
        mm = MathTex(r"M_2=2M_1", font_size=30, color=GREY_B).next_to(eq, DOWN, buff=0.25)
        with self.say("Now put two atoms into the cell, with masses M one and M two. The dispersion splits into two "
                      "branches. In the acoustic branch, neighbouring atoms move together, and at long wavelengths "
                      "this is again sound."):
            self.add(ch)
            self.play(Create(ax), FadeIn(ql), FadeIn(wl), FadeIn(zb), Write(eq), FadeIn(mm), run_time=2)
            self.play(Create(acu), FadeIn(lac), Create(opt), FadeIn(lop), FadeIn(qd), run_time=2)
            self.wait(self.t_left())
        bul = VGroup(
            Tex(r"optical: atoms in antiphase,\\ an oscillating dipole $\to$ infrared", font_size=30),
            Tex(r"zone boundary: one kind rests", font_size=30),
            Tex(r"$p$ atoms per cell: 3 acoustic,\\ $3p-3$ optical branches", font_size=30, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.3).move_to([3.7, -2.15, 0])
        with self.say("In the optical branch they move against each other, with omega equal to root two C over mu at "
                      "q equals zero. In an ionic crystal that is an oscillating dipole, which couples to infrared "
                      "light. At the zone boundary only one kind of atom moves, and between the two boundary "
                      "frequencies there is a gap where no wave propagates. With p atoms per primitive cell there "
                      "are three acoustic and three p minus three optical branches."):
            self.play(br.animate.set_value(1), qq.animate.set_value(0.05), FadeIn(gl[2]), FadeIn(bul[0]), run_time=1.5)
            self.wait(self.t_left(0.3))
            self.play(qq.animate.set_value(0.999), FadeIn(gap), FadeIn(gl[0]), FadeIn(gl[1]), FadeIn(bul[1]),
                      run_time=2)
            self.wait(self.t_left(0.4))
            self.play(FadeIn(bul[2]), run_time=self.t_left())
        self.clear_all()

        # ---- phonons and inelastic scattering
        ph = VGroup(
            MathTex(r"E=\Big(n+\tfrac12\Big)\hbar\omega_{\mathbf q},\qquad\text{crystal momentum }\hbar\mathbf q",
                    font_size=40),
            MathTex(r"\hbar\omega=\hbar\omega_0\pm\hbar\omega_{\mathbf q},\qquad"
                    r"\mathbf k=\mathbf k_0\pm\mathbf q+\mathbf G", font_size=40, color=YELLOW),
        ).arrange(DOWN, buff=0.6).to_edge(UP, buff=0.7)
        # scattering triangle in reciprocal space
        Oq = np.array([-1.6, -2.7, 0])
        gs = 1.1
        pts = VGroup(*[Dot(Oq + gs * np.array([i, j, 0]), radius=0.06, color=TEAL_C) for i in range(-3, 4)
                       for j in range(0, 3)])
        Gv = np.array([2, 1, 0]) * gs
        qv = np.array([0.3, -0.25, 0])
        end = Oq + Gv + qv
        mid = (Oq + end) / 2
        dd = end - Oq
        perp = np.array([-dd[1], dd[0], 0]) / np.linalg.norm(dd)
        if perp[1] < 0:
            perp = -perp
        S0 = mid + 1.0 * perp
        a_k0 = Arrow(S0, Oq, buff=0, color=BLUE_C, stroke_width=4, max_tip_length_to_length_ratio=0.12)
        a_k = Arrow(S0, end, buff=0, color=YELLOW, stroke_width=4, max_tip_length_to_length_ratio=0.12)
        a_G = Arrow(Oq, Oq + Gv, buff=0, color=WHITE, stroke_width=3, max_tip_length_to_length_ratio=0.12)
        a_q = Arrow(Oq + Gv, Oq + Gv + qv, buff=0, color=RED_C, stroke_width=4, max_tip_length_to_length_ratio=0.35)
        labs = VGroup(MathTex(r"\mathbf k_0", font_size=30, color=BLUE_C).next_to(a_k0.get_center(), DOWN, buff=0.12),
                      MathTex(r"\mathbf k", font_size=30, color=YELLOW).next_to(a_k.get_center(), UP, buff=0.12),
                      MathTex(r"\mathbf G", font_size=30).next_to(a_G.get_center(), DR, buff=0.05),
                      MathTex(r"\mathbf q", font_size=30, color=RED_C).next_to(a_q.get_end(), RIGHT, buff=0.08))
        side = Tex(r"neutrons: whole zone\\ light (Brillouin, Raman): $q\approx0$", font_size=32).move_to([4.6, -1.6, 0])
        with self.say("Quantum mechanically, each normal mode is an oscillator with energies n plus one half h bar "
                      "omega. Its quanta are the phonons. They carry crystal momentum h bar q, not true momentum. "
                      "Inelastic neutron scattering maps the whole dispersion: the neutron creates or absorbs a "
                      "phonon, with energy conserved and k equals k zero plus or minus q plus G. Light, in Brillouin "
                      "and Raman scattering, only reaches phonons near the zone centre."):
            self.play(Write(ph[0]), run_time=2.5)
            self.wait(self.t_left(0.25))
            self.play(FadeIn(pts), GrowArrow(a_k0), FadeIn(labs[0]), run_time=1)
            self.play(Write(ph[1]), GrowArrow(a_G), FadeIn(labs[2]), GrowArrow(a_q), FadeIn(labs[3]), run_time=2)
            self.play(GrowArrow(a_k), FadeIn(labs[1]), run_time=1)
            self.play(FadeIn(side), run_time=self.t_left())
        self.clear_all()


# =========================================================================== 5
def debye_c(tr):
    """C_V / 3 N k_B for T/Theta = tr."""
    if tr <= 0:
        return 0.0
    f = lambda x: x ** 4 * np.exp(x) / np.expm1(x) ** 2
    return 3 * tr ** 3 * integrate.quad(f, 1e-9, 1 / tr, limit=200)[0]


def einstein_c(tr):
    if tr <= 0:
        return 0.0
    x = 1 / tr
    return x ** 2 * np.exp(-x) / (1 - np.exp(-x)) ** 2


class E6C05HeatCapacity(Chapter):
    TITLE = "Heat capacity"

    def construct(self):
        self.card(5, "Heat capacity", r"W\"armekapazit\"at")
        # ---- mode counting and the Debye sphere (2D picture)
        Oz = np.array([-4.0, -0.55, 0])
        n = 6
        sp = 0.38
        dots = VGroup(*[Dot(Oz + sp * np.array([i, j, 0]), radius=0.05, color=TEAL_C)
                        for i in range(-n, n + 1) for j in range(-n, n + 1)])
        half = sp * (n + 0.5)
        bz = Square(side_length=2 * half, color=YELLOW, stroke_width=3).move_to(Oz)
        bzl = Tex(r"Brillouin zone: $N$ allowed $\mathbf q$", font_size=30, color=YELLOW).next_to(bz, UP, buff=0.45)
        circ = Circle(radius=2 * half / np.sqrt(PI), color=RED_C, stroke_width=4).move_to(Oz)
        circl = Tex(r"Debye: sphere, same volume", font_size=30, color=RED_C).next_to(bz, DOWN, buff=0.45)
        ax = Axes(x_range=[0, 1.35, 0.5], y_range=[0, 1.25, 0.5], x_length=5.4, y_length=3.4,
                  axis_config={"include_ticks": False}).move_to([3.3, -0.9, 0])
        wl = MathTex(r"\omega", font_size=30).next_to(ax.x_axis.get_end(), DOWN, buff=0.12)
        Dl = MathTex(r"D(\omega)", font_size=30).next_to(ax.y_axis.get_end(), LEFT, buff=0.1)
        Dd = ax.plot(lambda w: w ** 2, x_range=[0, 1, 0.01], color=RED_C, stroke_width=4)
        cut = Line(ax.c2p(1, 1), ax.c2p(1, 0), color=RED_C, stroke_width=4)
        wD = MathTex(r"\omega_D", font_size=30).next_to(ax.c2p(1, 0), DOWN, buff=0.12)
        ein = Line(ax.c2p(0.75, 0), ax.c2p(0.75, 1.2), color=GREEN_C, stroke_width=6)
        einl = Tex(r"Einstein", font_size=28, color=GREEN_C).next_to(ax.c2p(0.75, 1.2), LEFT, buff=0.1)
        deq = MathTex(r"D(\omega)=\frac{9N}{\omega_D^3}\,\omega^2,\quad \omega_D=v\Big(\frac{6\pi^2N}{V}\Big)^{1/3},"
                      r"\quad\Theta=\frac{\hbar\omega_D}{k_B}", font_size=36).to_edge(UP, buff=0.35)
        with self.say("Periodic boundary conditions allow exactly N wave vectors per branch in the Brillouin zone, one "
                      "per primitive cell. To get the heat capacity, Debye made two simplifications: every branch is "
                      "linear, omega equals v q, and the zone is replaced by a sphere holding the same number of "
                      "states. The density of states then grows like omega squared up to the Debye frequency, and "
                      "Theta equals h bar omega D over k B is the Debye temperature. Einstein, before him, put all "
                      "modes at a single frequency."):
            self.play(FadeIn(dots), Create(bz), FadeIn(bzl), run_time=1.5)
            self.wait(self.t_left(0.25))
            self.play(Create(circ), FadeIn(circl), run_time=1.5)
            self.play(Create(ax), FadeIn(wl), FadeIn(Dl), run_time=1)
            self.play(Create(Dd), Create(cut), FadeIn(wD), Write(deq), run_time=2.5)
            self.wait(self.t_left(0.5))
            self.play(Create(ein), FadeIn(einl), run_time=self.t_left())
        self.clear_all()

        # ---- C_V(T): Debye vs Einstein, linear and log-log
        cv = MathTex(r"C_V=9Nk_B\Big(\frac{T}{\Theta}\Big)^3\int_0^{\Theta/T}\frac{x^4e^x}{(e^x-1)^2}\,\mathrm dx",
                     font_size=38).to_edge(UP, buff=0.3)
        ax = Axes(x_range=[0, 1.5, 0.5], y_range=[0, 1.12, 0.5], x_length=5.6, y_length=3.2,
                  axis_config={"include_ticks": True, "font_size": 22},
                  x_axis_config={"numbers_to_include": [0.5, 1, 1.5]},
                  y_axis_config={"numbers_to_include": [0.5, 1]}).move_to([-3.6, -0.4, 0])
        xl = MathTex(r"T/\Theta", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.3)
        yl = MathTex(r"C_V/3Nk_B", font_size=28).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)
        dl = DashedLine(ax.c2p(0, 1), ax.c2p(1.5, 1), color=GREY_B)
        dll = Tex("Dulong--Petit", font_size=26, color=GREY_B).next_to(ax.c2p(1.5, 1), DOWN, buff=0.12).shift(LEFT * 0.7)
        cD = ax.plot(debye_c, x_range=[0.005, 1.5, 0.01], color=RED_C, stroke_width=4)
        cE = ax.plot(einstein_c, x_range=[0.02, 1.5, 0.01], color=GREEN_C, stroke_width=4)
        lD = Tex("Debye", font_size=28, color=RED_C).next_to(ax.c2p(0.32, debye_c(0.32)), LEFT, buff=0.15)
        lE = Tex("Einstein", font_size=28, color=GREEN_C).next_to(ax.c2p(0.42, einstein_c(0.42)), RIGHT, buff=0.15)
        # log-log panel: x = log10(T/Theta) in [-1.7, 0.3], y = log10(C) in [-4, 0.2]
        lx = Axes(x_range=[-1.7, 0.3, 1], y_range=[-4, 0.25, 1], x_length=5.2, y_length=3.2,
                  axis_config={"include_ticks": False}).move_to([3.4, -0.4, 0])
        lxl = MathTex(r"\log\,T/\Theta", font_size=28).next_to(lx.x_axis.get_end(), DOWN, buff=0.15)
        lyl = MathTex(r"\log\,C_V", font_size=28).next_to(lx.y_axis.get_end(), RIGHT, buff=0.15)
        lD_c = lx.plot(lambda u: np.log10(debye_c(10 ** u)), x_range=[-1.7, 0.3, 0.02], color=RED_C, stroke_width=4)
        umin = optimize.brentq(lambda u: np.log10(einstein_c(10 ** u)) + 4, -1.5, -0.3)
        lE_c = lx.plot(lambda u: np.log10(einstein_c(10 ** u)), x_range=[umin, 0.3, 0.01], color=GREEN_C, stroke_width=4)
        t3 = Tex(r"$\propto T^3$", font_size=30, color=RED_C).next_to(lx.c2p(-1.25, np.log10(debye_c(10 ** -1.25))),
                                                                      UL, buff=0.05)
        ex = Tex(r"$\propto e^{-\Theta_E/T}$", font_size=30, color=GREEN_C).next_to(lx.c2p(-0.62, -3.2), RIGHT, buff=0.1)
        with self.say("Fill the modes with Bose-Einstein occupation, and Debye's heat capacity follows. At high "
                      "temperature every mode holds k B T, and C approaches three N k B, the Dulong-Petit value of "
                      "about twenty-five joules per mole kelvin. At low temperature only long-wavelength phonons are "
                      "excited. Their number grows like T cubed, and so does C: the Debye T cubed law."):
            self.play(Write(cv), run_time=2)
            self.play(Create(ax), FadeIn(xl), FadeIn(yl), Create(dl), FadeIn(dll), run_time=1)
            self.play(Create(cD), FadeIn(lD), run_time=2)
            self.play(Create(lx), FadeIn(lxl), FadeIn(lyl), run_time=1)
            self.play(Create(lD_c), FadeIn(t3), run_time=self.t_left())
        lim = MathTex(r"T\ll\Theta:\ C_V=\frac{12\pi^4}{5}Nk_B\Big(\frac{T}{\Theta}\Big)^3"
                      r"=1944\ \tfrac{\mathrm J}{\mathrm{mol\,K}}\Big(\frac{T}{\Theta}\Big)^3",
                      font_size=34, color=YELLOW).to_edge(DOWN, buff=0.25)
        with self.say("That is nineteen hundred forty-four joules per mole kelvin, times T over Theta cubed. "
                      "Einstein's model falls off exponentially instead, because a single frequency freezes out "
                      "completely. Stiff, light solids have high Debye temperatures: diamond twenty-two fifty kelvin, "
                      "copper three hundred forty-seven, lead one hundred five."):
            self.play(Write(lim), run_time=2)
            self.play(Create(cE), FadeIn(lE), Create(lE_c), FadeIn(ex), run_time=2.5)
            th = MathTex(r"\Theta:\ \text{C}\ 2250\,\text{K},\ \text{Cu}\ 347\,\text{K},\ \text{Pb}\ 105\,\text{K}",
                         font_size=30, color=GREY_B).next_to(cv, DOWN, buff=0.2)
            self.play(FadeIn(th), run_time=self.t_left())
        self.clear_all()

        # ---- anharmonicity: thermal conductivity of a dielectric crystal (model curve)
        def lam(u):
            tr = 10 ** u
            lU = np.expm1(0.5 / tr)
            l = 1 / (1 / 3000.0 + 1 / lU)
            return np.log10(debye_c(tr) * l)

        us = np.linspace(-2.2, 0.5, 120)
        vals = np.array([lam(u) for u in us])
        ax = Axes(x_range=[-2.2, 0.5, 1], y_range=[vals.min() - 0.2, vals.max() + 0.4, 1], x_length=6.2, y_length=4.2,
                  axis_config={"include_ticks": False}).move_to([-3.1, -1.0, 0])
        xl = MathTex(r"\log T", font_size=28).next_to(ax.x_axis.get_end(), DOWN, buff=0.15)
        yl = MathTex(r"\log\Lambda", font_size=28).next_to(ax.y_axis.get_end(), RIGHT, buff=0.15)
        curve = VMobject(color=YELLOW, stroke_width=4).set_points_smoothly([ax.c2p(u, v) for u, v in zip(us, vals)])
        imax = int(np.argmax(vals))
        r1 = Tex(r"$T^3$: boundaries", font_size=28).next_to(ax.c2p(-1.75, lam(-1.75)), RIGHT, buff=0.25)
        r2 = Tex(r"$e^{\Theta/2T}$: umklapp\\ freezes out", font_size=28).next_to(ax.c2p(us[imax] + 0.2, vals[imax]), UR,
                                                                                buff=0.1)
        r3 = Tex(r"$1/T$", font_size=28).next_to(ax.c2p(0.3, lam(0.3)), UP, buff=0.2)
        sk = Tex("(model curve)", font_size=24, color=GREY_B).next_to(ax, DOWN, buff=0.1).align_to(ax, RIGHT)
        side = VGroup(
            MathTex(r"\Lambda=\tfrac13\,C\,v\,l,\qquad \frac1l=\sum_i\frac1{l_i}", font_size=36),
            MathTex(r"\mathbf q_1+\mathbf q_2=\mathbf q_3+\mathbf G", font_size=36, color=YELLOW),
            MathTex(r"\alpha_V=\frac{\gamma\,C_V}{B\,V}\ \ \text{(Gr\"uneisen)}", font_size=34),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.5).move_to([3.7, 0.4, 0])
        with self.say("A strictly harmonic crystal would neither expand on heating nor resist a heat current. Both "
                      "come from the anharmonic part of the potential. By the Grüneisen relation, the expansion "
                      "coefficient follows the heat capacity. Heat is carried by the phonon gas, with Lambda equal to "
                      "one third C v l. Only umklapp processes, where two phonons add up to a wave vector outside the "
                      "zone, degrade the heat current. Above Theta they make Lambda fall like one over T. On cooling "
                      "they freeze out exponentially, until the sample boundaries limit the mean free path, and "
                      "Lambda drops like T cubed."):
            self.play(FadeIn(side[2]), run_time=1.5)
            self.wait(self.t_left(0.2))
            self.play(FadeIn(side[0]), Create(ax), FadeIn(xl), FadeIn(yl), run_time=1.5)
            self.play(FadeIn(side[1]), run_time=1)
            self.play(Create(curve), FadeIn(sk), run_time=self.t_left(0.4))
            self.play(FadeIn(r3), run_time=1)
            self.play(FadeIn(r2), run_time=1)
            self.play(FadeIn(r1), run_time=self.t_left())
        self.clear_all()
