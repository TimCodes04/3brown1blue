"""Shared pieces of the 3-minute chapter videos (<course>_chap_*.py).

One Scene per course chapter.  Each class sets
    COURSE = "e3"; CHAPTER = "c12"; TITLE = "Diffraction"
and starts with `self.intro(...)`.  `make_chapters.sh <course>` renders every such
scene to videos/chapters/<course>_<chapter>.mp4."""
from e3_overview_common import *  # noqa: F401,F403  (Chapter, colours, numpy, manim)
from e3_overview_common import Chapter

WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
         "nineteen", "twenty", "twenty-one", "twenty-two", "twenty-three", "twenty-four", "twenty-five"]
SPOKEN_COURSE = {"e3": "E three", "e5": "E five", "e6": "E six", "t4": "T four", "m3": "M three"}


class ChapterVideo(Chapter):
    COURSE = ""
    CHAPTER = ""
    TITLE = ""

    def intro(self, de, hook):
        """Title card (course, chapter number, title, German title) while the narrator reads
        the chapter name and a one- or two-sentence hook that says what the chapter is for."""
        num = int(self.CHAPTER[1:])
        top = Tex(f"{self.COURSE.upper()} \\;$\\cdot$\\; Chapter {num}", font_size=40, color=GREY_B)
        t = Tex(self.TITLE, font_size=60)
        if t.width > 12.5:
            t.scale_to_fit_width(12.5)
        d = Tex(f"({de})", font_size=36, color=GREY_B)
        g = VGroup(top, t, d).arrange(DOWN, buff=0.35)
        with self.say(f"{SPOKEN_COURSE[self.COURSE]}, chapter {WORDS[num]}: {self.TITLE}. {hook}"):
            self.play(FadeIn(top, shift=UP * 0.3), Write(t), FadeIn(d), run_time=min(1.8, self.t_left()))
        self.play(FadeOut(g), run_time=0.6)

    def outro(self, points):
        """End slide: the chapter's 2-4 take-aways as a short list, read out by the narrator.
        points = [(tex, spoken), ...]"""
        head = Tex("Take with you", font_size=44, color=YELLOW).to_edge(UP, buff=0.6)
        items = VGroup(*[Tex(f"$\\bullet$\\; {p}", font_size=34) for p, _ in points]).arrange(
            DOWN, aligned_edge=LEFT, buff=0.35)
        if items.width > 12.8:
            items.scale_to_fit_width(12.8)
        items.next_to(head, DOWN, buff=0.5)
        self.play(FadeIn(head))
        for item, (_, spoken) in zip(items, points):
            with self.say(spoken):
                self.play(FadeIn(item, shift=RIGHT * 0.2), run_time=min(0.8, self.t_left()))
        self.wait(0.8)
        self.clear_all()
