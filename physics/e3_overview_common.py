"""Shared pieces of the 20-minute E3 Optik overview (e3_overview_a.py, e3_overview_b.py).

Each chapter is its own Scene so the chapters render in parallel; `make_e3_overview.sh`
renders them and joins them into one video with chapter marks."""
import numpy as np
from manim import *

from voice import VoiceScene

EC = RED_C        # electric field
BC = BLUE_C       # magnetic field
ENV = YELLOW      # envelope / group
CAR = RED_C       # carrier / phase
RAY = YELLOW
GLASS = BLUE_E

NUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]


class Chapter(VoiceScene):
    pause = 0.3

    def card(self, num, title, de):
        n = Tex(str(num), font_size=110, color=YELLOW)
        t = Tex(title, font_size=60)
        d = Tex(f"({de})", font_size=36, color=GREY_B)
        g = VGroup(n, t, d).arrange(DOWN, buff=0.35)
        with self.say(f"Chapter {NUM[num]}. {title}."):
            self.play(FadeIn(n, shift=UP * 0.3), Write(t), FadeIn(d), run_time=min(1.6, self.t_left()))
        self.play(FadeOut(g), run_time=0.6)

    def clear_all(self, run_time=0.8):
        for m in self.mobjects:
            m.clear_updaters()
        if self.mobjects:
            self.play(FadeOut(Group(*self.mobjects)), run_time=run_time)

    @staticmethod
    def boxed(mob, color=YELLOW, buff=0.15):
        return VGroup(mob, SurroundingRectangle(mob, color=color, buff=buff, corner_radius=0.08))
