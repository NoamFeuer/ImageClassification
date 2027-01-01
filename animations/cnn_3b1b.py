import math

import numpy as np
from manim import *

config.background_color = "#000000"

# 3Blue1Brown-ish palette
C_BLUE = "#58C4DD"
C_TEAL = "#5CD0B3"
C_GREEN = "#83C167"
C_YELLOW = "#F4D345"
C_ORANGE = "#FF862F"
C_RED = "#FC6255"
C_PURPLE = "#9A72AC"
C_DIM = "#9CA3AF"
C_WHITE = "#FFFFFF"

FONT = "Montserrat"
MATH_FONT = "Noto Serif"


def T(text, size=22, color=C_WHITE, font=FONT, weight=None, slant=None):
    kwargs = {"font": font, "font_size": size, "color": color}
    if weight is not None:
        kwargs["weight"] = weight
    if slant is not None:
        kwargs["slant"] = slant
    return Text(text, **kwargs)


def make_filter_grid(num_filters, cols, tile_size, spacing):
    palette = color_gradient([C_BLUE, C_TEAL, C_GREEN, C_YELLOW, C_ORANGE], num_filters)
    rows = math.ceil(num_filters / cols)
    tiles = VGroup()
    for i in range(num_filters):
        row, col = divmod(i, cols)
        tile = Square(side_length=tile_size, stroke_color=C_WHITE, stroke_width=0.6, stroke_opacity=0.25)
        tile.set_fill(palette[i], opacity=0.9)
        x = (col - (cols - 1) / 2) * spacing
        y = ((rows - 1) / 2 - row) * spacing
        tile.move_to([x, y, 0])
        tiles.add(tile)
    return tiles


def make_dot_grid(count, cols, radius, spacing):
    palette = color_gradient([C_BLUE, C_TEAL, C_GREEN, C_YELLOW, C_ORANGE], count)
    rows = math.ceil(count / cols)
    dots = VGroup()
    for i in range(count):
        row, col = divmod(i, cols)
        dot = Dot(radius=radius, color=palette[i])
        x = (col - (cols - 1) / 2) * spacing
        y = ((rows - 1) / 2 - row) * spacing
        dot.move_to([x, y, 0])
        dots.add(dot)
    return dots


def make_input_array():
    size = 32
    yy, xx = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size, 3), dtype=np.float64)
    t = yy / (size - 1)
    img[..., 0] = 0.35 * (1 - t) + 0.62 * t
    img[..., 1] = 0.55 * (1 - t) + 0.45 * t
    img[..., 2] = 0.88 * (1 - t) + 0.28 * t
    sun = (xx - 10) ** 2 + (yy - 9) ** 2 <= 22
    img[sun] = (0.98, 0.80, 0.30)
    tree = (np.abs(xx - 23) < 5) & (np.abs(yy - 21) < 6)
    img[tree] = (0.28, 0.55, 0.25)
    trunk = (np.abs(xx - 23) < 1.5) & (yy > 21) & (yy < 30)
    img[trunk] = (0.45, 0.28, 0.15)
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def make_kernel(pixel):
    colors = [C_YELLOW, C_ORANGE, C_YELLOW, C_ORANGE, C_YELLOW, C_ORANGE, C_YELLOW, C_ORANGE, C_YELLOW]
    cells = VGroup()
    for i in range(9):
        row, col = divmod(i, 3)
        cell = Square(side_length=pixel * 0.92, stroke_width=0)
        cell.set_fill(colors[i], opacity=0.85)
        cell.move_to([(col - 1) * pixel, (1 - row) * pixel, 0])
        cells.add(cell)
    outline = SurroundingRectangle(cells, buff=pixel * 0.08, color=C_YELLOW, stroke_width=2.5)
    return VGroup(cells, outline)


class CNNThreeBlueOneBrown(Scene):
    def construct(self):
        self.header_label = None
        self.shape_label = None
        self.caption_label = None
        self.left_mobjects = []
        self.right_mobjects = []

        self.intro()
        self.input_shot()
        self.stem_shot()
        self.layer1_shot()
        self.layer2_shot()
        self.layer3_shot()
        self.pool_shot()
        self.fc_shot()
        self.summary_shot()

    # ---------- UI helpers ----------

    def begin_stage(self, title, shape, caption):
        header = T(title, 25, C_WHITE, weight="BOLD")
        header.to_edge(UP, buff=0.35).to_edge(LEFT, buff=0.45)

        shape_label = VGroup(
            T("shape = ", 24, C_DIM, font=MATH_FONT),
            T(shape, 27, C_YELLOW, font=MATH_FONT),
        ).arrange(RIGHT, buff=0.12)
        shape_label.to_edge(UP, buff=0.38).to_edge(RIGHT, buff=0.45)

        cap = T(caption, 21, C_DIM)
        if cap.width > 12.6:
            cap.scale_to_fit_width(12.6)
        cap.to_edge(DOWN, buff=0.30)

        old = [m for m in (self.header_label, self.shape_label, self.caption_label) if m is not None]
        if old:
            self.play(*[FadeOut(m, shift=UP * 0.08) for m in old], run_time=0.35)
        self.play(
            FadeIn(header, shift=UP * 0.08),
            FadeIn(shape_label, shift=DOWN * 0.08),
            FadeIn(cap, shift=UP * 0.08),
            run_time=0.6,
        )
        self.header_label, self.shape_label, self.caption_label = header, shape_label, cap

    def clear_left(self):
        if self.left_mobjects:
            self.play(*[FadeOut(m) for m in self.left_mobjects], run_time=0.55)
            self.left_mobjects = []

    def set_right(self, new_mobjects, run_time=1.2):
        if self.right_mobjects:
            self.play(
                *[FadeOut(m, scale=0.92) for m in self.right_mobjects],
                *[FadeIn(m, scale=0.92) for m in new_mobjects],
                run_time=run_time,
            )
        else:
            self.play(*[FadeIn(m, scale=0.92) for m in new_mobjects], run_time=run_time)
        self.right_mobjects = list(new_mobjects)

    # ---------- shots ----------

    def intro(self):
        line1 = VGroup(
            T("Inside a ", 46, C_WHITE, font=MATH_FONT, slant="ITALIC"),
            T("Convolutional", 46, C_BLUE, font=MATH_FONT, slant="ITALIC"),
        ).arrange(RIGHT, buff=0.18)
        line2 = VGroup(
            T("Neural ", 46, C_GREEN, font=MATH_FONT, slant="ITALIC"),
            T("Network", 46, C_YELLOW, font=MATH_FONT, slant="ITALIC"),
        ).arrange(RIGHT, buff=0.18)
        title = VGroup(line1, line2).arrange(DOWN, buff=0.3).move_to([0, 0.6, 0])
        subtitle = T("CIFAR-10 · residual CNN · 2.78M parameters", 22, C_DIM).move_to([0, -1.1, 0])

        self.play(Write(line1), run_time=1.4)
        self.play(Write(line2), run_time=1.2)
        self.play(FadeIn(subtitle, shift=UP * 0.15), run_time=0.9)
        self.wait(3.0)
        self.play(FadeOut(line1), FadeOut(line2), FadeOut(subtitle), run_time=0.9)

    def input_shot(self):
        self.begin_stage(
            "Input image",
            "3 × 32 × 32",
            "An image is just numbers: red, green, and blue brightness at every pixel.",
        )

        image = ImageMobject(make_input_array())
        image.scale_to_fit_width(3.0).move_to([-4.3, 0.55, 0])
        self.left_mobjects.append(image)

        n1 = T("3", 54, C_BLUE, font=MATH_FONT)
        times1 = T("×", 44, C_DIM, font=MATH_FONT)
        n2 = T("32", 54, C_GREEN, font=MATH_FONT)
        times2 = T("×", 44, C_DIM, font=MATH_FONT)
        n3 = T("32", 54, C_YELLOW, font=MATH_FONT)
        numbers = VGroup(n1, times1, n2, times2, n3).arrange(RIGHT, buff=0.28)
        numbers.move_to([3.25, 1.0, 0])

        labels = VGroup()
        for token, word, color in [(n1, "channels", C_BLUE), (n2, "height", C_GREEN), (n3, "width", C_YELLOW)]:
            lbl = T(word, 20, color)
            lbl.next_to(token, DOWN, buff=0.32)
            labels.add(lbl)

        note = T("3 × 32 × 32 = 3,072 numbers", 28, C_WHITE, font=MATH_FONT).move_to([3.25, -0.7, 0])
        note2 = T("pixel values from 0 to 1", 19, C_DIM).move_to([3.25, -1.3, 0])
        self.left_mobjects.extend([numbers, labels, note, note2])

        self.play(FadeIn(image, scale=0.9), run_time=1.2)
        self.play(Write(numbers), run_time=1.0)
        self.play(FadeIn(labels, shift=UP * 0.1), FadeIn(note), FadeIn(note2), run_time=0.9)
        self.play(
            Indicate(n1, color=C_BLUE),
            Indicate(n2, color=C_GREEN),
            Indicate(n3, color=C_YELLOW),
            run_time=1.4,
        )
        self.wait(3.2)

    def stem_shot(self):
        self.clear_left()
        self.begin_stage(
            "Stem · first convolution",
            "64 × 32 × 32",
            "Each 3×3×3 filter slides over the image and writes one 32×32 feature map.",
        )

        image = ImageMobject(make_input_array())
        image.scale_to_fit_width(3.0).move_to([-4.3, 0.55, 0])
        pixel = 3.0 / 32

        conv_cfg = T("Conv 3×3 · padding 1 · stride 1", 22, C_BLUE, font=MATH_FONT)
        conv_cfg.move_to([-4.3, 2.55, 0])

        kernel = make_kernel(pixel)
        kernel.move_to(
            [
                image.get_left()[0] + 1.5 * pixel,
                image.get_top()[1] - 1.5 * pixel,
                0,
            ]
        )
        self.left_mobjects.extend([image, conv_cfg, kernel])

        grid = make_filter_grid(64, 8, 0.35, 0.39).move_to([3.35, 0.25, 0])
        grid_title = T("64 filters", 28, C_YELLOW, font=MATH_FONT)
        grid_title.move_to([3.35, grid.get_top()[1] + 0.42, 0])
        grid_sub = T("each feature map: 32 × 32", 20, C_DIM)
        grid_sub.move_to([3.35, grid.get_bottom()[1] - 0.38, 0])

        link = CurvedArrow(
            image.get_right() + RIGHT * 0.15 + UP * 0.45,
            grid.get_left() + LEFT * 0.15 + UP * 0.25,
            angle=-0.35,
            color=C_DIM,
            stroke_width=2.5,
            tip_length=0.15,
        )
        self.left_mobjects.append(link)

        self.play(FadeIn(image, scale=0.9), FadeIn(conv_cfg), run_time=1.0)
        self.play(FadeIn(kernel, scale=0.6), run_time=0.7)
        self.wait(0.5)
        for _ in range(4):
            self.play(kernel.animate.shift(RIGHT * 0.64), run_time=0.85)
            self.wait(0.3)
        self.play(kernel.animate.shift(DOWN * 0.55), run_time=0.75)
        self.wait(0.4)
        self.play(Create(link), run_time=0.9)
        self.play(FadeIn(grid_title), run_time=0.5)
        self.play(FadeIn(grid, scale=0.65, shift=LEFT * 0.1), FadeIn(grid_sub), run_time=1.7)
        self.right_mobjects = [grid_title, grid, grid_sub]
        self.wait(4.2)

    def layer1_shot(self):
        self.clear_left()
        self.begin_stage(
            "Layer 1 · residual block ×2",
            "64 × 32 × 32",
            "A residual block learns a correction F(x) and adds the original input back.",
        )

        eq = VGroup(
            T("y", 38, C_WHITE, font=MATH_FONT, slant="ITALIC"),
            T("=", 38, C_WHITE, font=MATH_FONT),
            T("ReLU", 38, C_GREEN, font=MATH_FONT),
            T("(", 38, C_WHITE, font=MATH_FONT),
            T("F(x)", 38, C_BLUE, font=MATH_FONT, slant="ITALIC"),
            T("+", 38, C_WHITE, font=MATH_FONT),
            T("x", 38, C_YELLOW, font=MATH_FONT, slant="ITALIC"),
            T(")", 38, C_WHITE, font=MATH_FONT),
        ).arrange(RIGHT, buff=0.14)
        eq.move_to([-3.5, 1.25, 0])

        detail = VGroup(
            T("F(x) :  Conv 3×3 → BatchNorm → ReLU → Conv 3×3 → BatchNorm", 20, C_BLUE, font=MATH_FONT),
            T("x    :  identity shortcut — added straight to the output", 20, C_YELLOW, font=MATH_FONT),
            T("shape stays the same: 64 × 32 × 32", 20, C_DIM, font=MATH_FONT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        detail.scale_to_fit_width(6.0).move_to([-3.55, -0.75, 0])

        self.left_mobjects.extend([eq, detail])
        self.play(Write(eq), run_time=1.4)
        self.play(FadeIn(detail, shift=UP * 0.1), run_time=1.0)
        self.wait(0.5)
        self.play(Indicate(eq[4], color=C_BLUE), run_time=1.0)  # F(x)
        self.play(Indicate(eq[6], color=C_YELLOW), run_time=1.0)  # x
        self.wait(3.8)

    def _show_filter_transition(self, out_ch, cols, tile_size, spacing, label_map_size):
        grid = make_filter_grid(out_ch, cols, tile_size, spacing).move_to([3.35, 0.2, 0])
        grid_title = T(f"{out_ch} filters", 28, C_YELLOW, font=MATH_FONT)
        grid_title.move_to([3.35, grid.get_top()[1] + 0.42, 0])
        grid_sub = T(f"each feature map: {label_map_size}", 20, C_DIM)
        grid_sub.move_to([3.35, grid.get_bottom()[1] - 0.38, 0])
        self.set_right([grid_title, grid, grid_sub], run_time=1.3)
        return grid

    def layer2_shot(self):
        self.clear_left()
        self.begin_stage(
            "Layer 2 · residual block ×2 (stride 2)",
            "128 × 16 × 16",
            "Stride 2 halves the spatial size, while more filters double the channels.",
        )

        row = VGroup(
            T("64 × 32 × 32", 30, C_BLUE, font=MATH_FONT),
            T("  →  ", 30, C_DIM, font=MATH_FONT),
            T("128 × 16 × 16", 30, C_YELLOW, font=MATH_FONT),
        ).arrange(RIGHT, buff=0.15)
        row.move_to([-3.5, 1.35, 0])

        detail = VGroup(
            T("channels:  64 → 128   (more filters)", 21, C_BLUE, font=MATH_FONT),
            T("spatial:   32×32 → 16×16   (stride 2)", 21, C_GREEN, font=MATH_FONT),
            T("shortcut:  1×1 conv, stride 2   (projects 64 → 128)", 20, C_YELLOW, font=MATH_FONT),
            T("block 2:  identity shortcut, shape unchanged", 20, C_DIM, font=MATH_FONT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        detail.scale_to_fit_width(6.1).move_to([-3.5, -0.9, 0])

        self.left_mobjects.extend([row, detail])
        self.play(Write(row), run_time=1.2)
        self.play(FadeIn(detail, shift=UP * 0.1), run_time=1.0)
        self.wait(0.5)
        self._show_filter_transition(128, 16, 0.23, 0.26, "16 × 16")
        self.play(Indicate(detail[0], color=C_BLUE), run_time=1.0)
        self.play(Indicate(detail[1], color=C_GREEN), run_time=1.0)
        self.wait(4.0)

    def layer3_shot(self):
        self.clear_left()
        self.begin_stage(
            "Layer 3 · residual block ×2 (stride 2)",
            "256 × 8 × 8",
            "One final stride-2 block gives 256 filters, each only 8 × 8.",
        )

        row = VGroup(
            T("128 × 16 × 16", 30, C_BLUE, font=MATH_FONT),
            T("  →  ", 30, C_DIM, font=MATH_FONT),
            T("256 × 8 × 8", 30, C_YELLOW, font=MATH_FONT),
        ).arrange(RIGHT, buff=0.15)
        row.move_to([-3.5, 1.35, 0])

        detail = VGroup(
            T("channels:  128 → 256   (more filters)", 21, C_BLUE, font=MATH_FONT),
            T("spatial:   16×16 → 8×8   (stride 2)", 21, C_GREEN, font=MATH_FONT),
            T("shortcut:  1×1 conv, stride 2   (projects 128 → 256)", 20, C_YELLOW, font=MATH_FONT),
            T("block 2:  identity shortcut, shape unchanged", 20, C_DIM, font=MATH_FONT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.32)
        detail.scale_to_fit_width(6.1).move_to([-3.5, -0.9, 0])

        self.left_mobjects.extend([row, detail])
        self.play(Write(row), run_time=1.2)
        self.play(FadeIn(detail, shift=UP * 0.1), run_time=1.0)
        self.wait(0.5)
        self._show_filter_transition(256, 16, 0.16, 0.185, "8 × 8")
        self.play(Indicate(detail[0], color=C_BLUE), run_time=1.0)
        self.play(Indicate(detail[1], color=C_GREEN), run_time=1.0)
        self.wait(4.0)

    def pool_shot(self):
        self.clear_left()
        self.begin_stage(
            "Global average pooling",
            "256 × 1 × 1 → 256",
            "Global average pooling collapses each 8 × 8 map into a single number.",
        )

        sample = make_filter_grid(64, 8, 0.30, 0.34).move_to([-4.75, 0.65, 0])
        sample_title = T("one 8×8 feature map", 22, C_BLUE, font=MATH_FONT)
        sample_title.move_to([-4.75, sample.get_top()[1] + 0.38, 0])

        center = np.array([-4.75, 0.65, 0])
        avg_dot = Dot(center, radius=0.14, color=C_YELLOW)
        avg_label = T("average = 1 number", 20, C_YELLOW, font=MATH_FONT)
        avg_label.next_to(avg_dot, DOWN, buff=0.25)

        eq = VGroup(
            T("avg", 32, C_YELLOW, font=MATH_FONT, slant="ITALIC"),
            T("=", 32, C_WHITE, font=MATH_FONT),
            T("1/64", 32, C_WHITE, font=MATH_FONT),
            T("·", 32, C_WHITE, font=MATH_FONT),
            T("Σ", 34, C_BLUE, font=MATH_FONT),
            T("x", 32, C_WHITE, font=MATH_FONT, slant="ITALIC"),
        ).arrange(RIGHT, buff=0.14)
        eq.move_to([-4.4, -1.55, 0])
        note = T("repeated for all 256 filters", 20, C_DIM)
        note.next_to(eq, DOWN, buff=0.3)

        self.left_mobjects.extend([sample_title, avg_dot, avg_label, eq, note])
        self.play(FadeIn(sample_title), FadeIn(sample, scale=0.92), run_time=1.2)
        self.wait(0.8)
        self.play(
            *[cell.animate.move_to(center).scale(0.12) for cell in sample],
            run_time=1.3,
        )
        self.play(FadeOut(sample), FadeIn(avg_dot, scale=2.0), FadeIn(avg_label), run_time=0.8)
        self.wait(0.6)
        self.play(Write(eq), FadeIn(note), run_time=1.2)

        pooled_dots = make_dot_grid(256, 16, 0.055, 0.18).move_to([3.35, 0.2, 0])
        pooled_title = T("256 pooled values", 28, C_YELLOW, font=MATH_FONT)
        pooled_title.move_to([3.35, pooled_dots.get_top()[1] + 0.45, 0])
        pooled_sub = T("flattened into a 256-dimensional vector", 20, C_DIM)
        pooled_sub.move_to([3.35, pooled_dots.get_bottom()[1] - 0.45, 0])
        self.pooled_dots = pooled_dots
        self.play(
            *[FadeOut(m, scale=0.92) for m in self.right_mobjects],
            FadeIn(pooled_title),
            FadeIn(pooled_sub),
            run_time=1.0,
        )
        self.right_mobjects = [pooled_title, pooled_sub]
        self.play(FadeIn(pooled_dots, scale=0.55), run_time=1.8)
        self.wait(4.0)

    def fc_shot(self):
        self.clear_left()
        self.begin_stage(
            "Classifier · fully connected (256 → 10)",
            "10 class scores",
            "The 256 numbers are mixed into 10 class scores; the largest score is the prediction.",
        )

        # Move the pooled vector over to the left
        self.play(
            *[FadeOut(m, scale=0.92) for m in self.right_mobjects],
            self.pooled_dots.animate.move_to([-5.15, 0.2, 0]).scale(0.85),
            run_time=1.1,
        )
        self.right_mobjects = []
        vec_title = T("256 pooled values", 20, C_YELLOW, font=MATH_FONT)
        vec_title.move_to([-5.15, self.pooled_dots.get_top()[1] + 0.35, 0])
        self.left_mobjects.extend([self.pooled_dots, vec_title])
        self.play(FadeIn(vec_title), run_time=0.5)

        class_names = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
        scores = [0.3, 0.5, 0.9, 0.4, 0.7, 2.2, 0.3, 0.8, 1.2, 0.4]
        max_score = max(scores)
        best_index = scores.index(max_score)

        lines = VGroup()
        rows = VGroup()
        y_start = 1.55
        for i, (name, score) in enumerate(zip(class_names, scores)):
            y = y_start - i * 0.38
            is_best = i == best_index
            line_start = np.array([-3.9, 0.2, 0])
            line_end = np.array([-2.65, y, 0])
            lines.add(Line(line_start, line_end, stroke_color=C_BLUE, stroke_width=1.5, stroke_opacity=0.22))

            label = T(name, 18, C_YELLOW if is_best else C_WHITE)
            label.move_to([-2.15, y, 0])
            bar_w = 2.1 * score / max_score
            bar = Rectangle(width=bar_w, height=0.20, stroke_width=0)
            bar.set_fill(C_YELLOW if is_best else C_BLUE, opacity=0.9)
            bar.move_to([-1.3 + bar_w / 2, y, 0])
            score_text = T(f"{score:.1f}", 15, C_DIM)
            score_text.move_to([1.05, y, 0])
            rows.add(VGroup(label, bar, score_text))

        highlight = SurroundingRectangle(rows[best_index], buff=0.08, corner_radius=0.06, color=C_YELLOW, stroke_width=2)

        eq = VGroup(
            T("logits", 32, C_WHITE, font=MATH_FONT, slant="ITALIC"),
            T("=", 32, C_WHITE, font=MATH_FONT),
            T("W", 32, C_BLUE, font=MATH_FONT, slant="ITALIC"),
            T("x", 32, C_YELLOW, font=MATH_FONT, slant="ITALIC"),
            T("+", 32, C_WHITE, font=MATH_FONT),
            T("b", 32, C_WHITE, font=MATH_FONT, slant="ITALIC"),
        ).arrange(RIGHT, buff=0.14)
        eq.move_to([4.35, 1.35, 0])

        rule = VGroup(
            T("softmax → argmax", 26, C_YELLOW, font=MATH_FONT),
            T("W: 256 × 10 weights", 19, C_DIM, font=MATH_FONT),
            T("b: 10 biases", 19, C_DIM, font=MATH_FONT),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.25)
        rule.move_to([4.35, -0.2, 0])

        self.left_mobjects.extend([lines, rows, highlight, eq, rule])
        self.play(FadeIn(lines), run_time=1.0)
        self.play(FadeIn(rows, shift=RIGHT * 0.2), run_time=1.5)
        self.play(Create(highlight), run_time=0.7)
        self.play(Write(eq), FadeIn(rule), run_time=1.3)
        self.play(Indicate(rows[best_index], color=C_YELLOW), run_time=1.0)
        self.wait(4.2)

    def summary_shot(self):
        self.clear_left()
        if self.right_mobjects:
            self.play(*[FadeOut(m) for m in self.right_mobjects], run_time=0.6)
            self.right_mobjects = []

        old_ui = [m for m in (self.header_label, self.shape_label, self.caption_label) if m is not None]
        if old_ui:
            self.play(*[FadeOut(m, shift=UP * 0.08) for m in old_ui], run_time=0.45)
        self.header_label = self.shape_label = self.caption_label = None

        tokens_data = [
            ("3×32×32", C_BLUE, "input"),
            ("64×32×32", C_TEAL, "stem"),
            ("64×32×32", C_TEAL, "layer 1"),
            ("128×16×16", C_GREEN, "layer 2"),
            ("256×8×8", C_YELLOW, "layer 3"),
            ("256", C_ORANGE, "pool"),
            ("10", C_RED, "fc"),
        ]
        token_mobs = VGroup()
        row = VGroup()
        for i, (label, color, _) in enumerate(tokens_data):
            token = T(label, 28, color, font=MATH_FONT)
            token_mobs.add(token)
            row.add(token)
            if i < len(tokens_data) - 1:
                row.add(T("→", 26, C_DIM, font=MATH_FONT))
        row.arrange(RIGHT, buff=0.25)
        row.scale_to_fit_width(12.6).move_to([0, 0.55, 0])

        labels = VGroup()
        for token, (_, _, name) in zip(token_mobs, tokens_data):
            lbl = T(name, 17, C_DIM)
            lbl.next_to(token, DOWN, buff=0.42)
            labels.add(lbl)

        caption = T("Same idea at every stage: more channels, smaller maps, until 10 scores remain.", 21, C_DIM)
        caption.to_edge(DOWN, buff=0.30)

        self.play(FadeIn(row, shift=DOWN * 0.15), run_time=2.0)
        self.play(FadeIn(labels, shift=UP * 0.1), FadeIn(caption), run_time=0.9)
        self.wait(4.5)
        self.play(FadeOut(row), FadeOut(labels), FadeOut(caption), run_time=1.0)
