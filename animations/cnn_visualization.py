import math

import numpy as np
from manim import *

config.background_color = "#0E1116"

PAUSE = 4.0


def boxed_text(text, color=BLUE_C, font_size=16):
    txt = Text(text, font_size=font_size, line_spacing=0.85)
    box = SurroundingRectangle(txt, buff=0.12, corner_radius=0.08, color=color, stroke_width=2)
    box.set_fill(color, opacity=0.12)
    return VGroup(box, txt)


def make_filter_grid(num_filters, cols, tile_size, spacing, palette=None):
    if palette is None:
        palette = color_gradient([BLUE_E, TEAL_D, GREEN_C, YELLOW_C, ORANGE], num_filters)
    rows = math.ceil(num_filters / cols)
    tiles = VGroup()
    for i in range(num_filters):
        row, col = divmod(i, cols)
        tile = Square(side_length=tile_size, stroke_color=WHITE, stroke_width=0.8, stroke_opacity=0.35)
        tile.set_fill(palette[i], opacity=0.88)
        x = (col - (cols - 1) / 2) * spacing
        y = ((rows - 1) / 2 - row) * spacing
        tile.move_to([x, y, 0])
        tiles.add(tile)
    return tiles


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


def stage_header(title, shape=None):
    heading = Text(title, font_size=26, weight=BOLD, color=WHITE)
    heading.to_edge(UP, buff=0.35).to_edge(LEFT, buff=0.45)
    group = VGroup(heading)
    if shape:
        shape_text = Text(shape, font_size=20, color=YELLOW)
        shape_text.to_edge(UP, buff=0.43).to_edge(RIGHT, buff=0.45)
        shape_box = SurroundingRectangle(shape_text, buff=0.12, corner_radius=0.08, color=YELLOW, stroke_width=2)
        shape_box.set_fill(YELLOW, opacity=0.08)
        group.add(shape_box, shape_text)
    return group


def make_basic_block_diagram(conv1_label, conv2_label, shortcut_label, font_size=14):
    conv1 = boxed_text(conv1_label, BLUE_C, font_size=font_size)
    conv2 = boxed_text(conv2_label, BLUE_C, font_size=font_size)
    add_circle = Circle(radius=0.23, color=YELLOW, stroke_width=2.5)
    add_sign = Text("+", font_size=26, color=YELLOW)
    add_node = VGroup(add_circle, add_sign)
    relu = boxed_text("ReLU", GREEN_C, font_size=font_size + 1)

    nodes = [conv1, conv2, add_node, relu]
    chain = VGroup(*nodes).arrange(RIGHT, buff=0.38)
    for a, b in zip(nodes[:-1], nodes[1:]):
        arrow = Arrow(a.get_right(), b.get_left(), buff=0.08, stroke_width=3, color=WHITE, tip_length=0.14)
        chain.add(arrow)

    entry_start = conv1.get_left() + LEFT * 0.45
    entry_arrow = Arrow(entry_start, conv1.get_left(), buff=0.05, stroke_width=3, color=WHITE, tip_length=0.14)
    shortcut_arrow = CurvedArrow(
        entry_start + UP * 0.02,
        add_node.get_top() + UP * 0.05,
        angle=-PI / 2.5,
        color=YELLOW,
        stroke_width=3,
        tip_length=0.16,
    )
    shortcut_text = Text(shortcut_label, font_size=15, color=YELLOW, line_spacing=0.8)
    midpoint = (entry_start + add_node.get_top()) / 2
    shortcut_text.move_to(midpoint + UP * (0.7 + shortcut_text.height / 2))

    diagram = VGroup(chain, entry_arrow, shortcut_arrow, shortcut_text)
    if diagram.width > 5.9:
        diagram.scale_to_fit_width(5.9)
    return diagram, {"conv1": conv1, "conv2": conv2, "add": add_node, "relu": relu}


class CNNWalkthrough(Scene):
    def clear_stage(self):
        if self.mobjects:
            self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.7)

    def construct(self):
        self.title_stage()
        self.clear_stage()
        self.input_stage()
        self.clear_stage()
        self.stem_stage()
        self.clear_stage()
        self.layer1_stage()
        self.clear_stage()
        self.layer2_stage()
        self.clear_stage()
        self.layer3_stage()
        self.clear_stage()
        self.pool_stage()
        self.clear_stage()
        self.fc_stage()
        self.clear_stage()
        self.summary_stage()

    def title_stage(self):
        title = Text("CIFAR-10 CNN — Visual Walkthrough", font_size=44, weight=BOLD)
        subtitle = Text("Residual network (ResNet-style) · 10 classes · 2.78M parameters", font_size=24, color=BLUE_B)
        flow = Text(
            "3×32×32  →  64×32×32  →  64×32×32  →  128×16×16  →  256×8×8  →  256  →  10",
            font_size=22,
            color=YELLOW,
        )
        legend = Text("Tensor shapes are written as [channels × height × width]", font_size=18, color=GRAY_A)
        group = VGroup(title, subtitle, flow, legend).arrange(DOWN, buff=0.45)

        self.play(Write(title), run_time=1.5)
        self.play(FadeIn(subtitle, shift=UP * 0.2), run_time=1.0)
        self.play(FadeIn(flow), run_time=1.0)
        self.play(FadeIn(legend), run_time=1.0)
        self.wait(PAUSE)

    def input_stage(self):
        header = stage_header("Input: RGB image", "Shape: 3 × 32 × 32")
        self.play(Write(header), run_time=1.0)

        image = ImageMobject(make_input_array())
        image.scale_to_fit_width(2.8)
        image.move_to([-4.4, 0.65, 0])
        caption = Text("32 × 32 pixels · 3 channels (R, G, B)", font_size=18, color=GRAY_A)
        caption.move_to([-4.4, -1.25, 0])

        info = VGroup(
            Text("A CIFAR-10 image is 32 × 32 pixels.", font_size=22),
            Text("Each pixel has 3 values: Red, Green, Blue.", font_size=22),
            Text("Total input: 3 × 32 × 32 = 3,072 numbers.", font_size=22, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.4)
        info.scale_to_fit_width(5.2).move_to([3.3, 0.3, 0])

        self.play(FadeIn(image, scale=0.9), FadeIn(caption), run_time=1.2)
        self.play(FadeIn(info, shift=LEFT * 0.2), run_time=1.0)
        self.wait(PAUSE)

    def stem_stage(self):
        header = stage_header("Stem: Conv 3×3 (3 → 64 filters), padding=1", "Shape: 64 × 32 × 32")
        self.play(Write(header), run_time=1.0)

        image = ImageMobject(make_input_array())
        image.scale_to_fit_width(2.8)
        image.move_to([-4.6, 0.55, 0])
        image_bottom = image.get_bottom()[1]

        pixel = 2.8 / 32
        kernel = Rectangle(width=3 * pixel, height=3 * pixel, stroke_width=3, color=YELLOW)
        kernel.set_fill(YELLOW, opacity=0.45)
        kernel.move_to([image.get_left()[0] + 1.5 * pixel, image.get_top()[1] - 1.5 * pixel, 0])

        kernel_label = Text("3×3 kernel", font_size=18, color=YELLOW)
        kernel_label.move_to([-4.6, image.get_top()[1] + 0.35, 0])

        caption = VGroup(
            Text("Each filter is 3×3×3 (3 input channels).", font_size=18, color=GRAY_A),
            Text("It slides over the image to produce one 32×32 feature map.", font_size=18, color=GRAY_A),
            Text("64 filters → 64 feature maps.", font_size=19, color=YELLOW),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        caption.scale_to_fit_width(4.8).move_to([-4.45, image_bottom - 0.95, 0])

        grid = make_filter_grid(64, 8, 0.35, 0.39)
        grid.move_to([3.35, 0.25, 0])
        grid_top = grid.get_top()[1]
        grid_bottom = grid.get_bottom()[1]
        grid_title = Text("All 64 filters (feature maps)", font_size=22, color=BLUE_B)
        grid_title.move_to([3.35, grid_top + 0.42, 0])
        grid_sub = Text("one tile = one 32 × 32 feature map", font_size=17, color=GRAY_A)
        grid_sub.move_to([3.35, grid_bottom - 0.38, 0])

        arrow = Arrow(image.get_right() + RIGHT * 0.1, grid.get_left() + LEFT * 0.15, buff=0.1, stroke_width=3, color=WHITE, tip_length=0.18)
        arrow_label = Text("convolution", font_size=17, color=WHITE)
        arrow_label.next_to(arrow, UP, buff=0.1)

        self.play(FadeIn(image, scale=0.9), FadeIn(kernel_label), FadeIn(kernel), run_time=1.0)
        self.wait(0.6)
        for _ in range(3):
            self.play(kernel.animate.shift(RIGHT * 0.72), run_time=1.0)
            self.wait(0.4)
        self.play(FadeIn(caption), GrowArrow(arrow), FadeIn(arrow_label), run_time=1.0)
        self.wait(0.8)
        self.play(FadeIn(grid_title), run_time=0.6)
        self.play(
            LaggedStart(*[FadeIn(tile, scale=0.7) for tile in grid], lag_ratio=0.02, run_time=2.0),
            FadeIn(grid_sub),
        )
        self.wait(PAUSE + 0.5)

    def layer1_stage(self):
        header = stage_header("Layer 1: 2 × BasicBlock (64 → 64, stride 1)", "Shape: 64 × 32 × 32")
        self.play(Write(header), run_time=1.0)

        diagram, nodes = make_basic_block_diagram(
            conv1_label="Conv 3×3\n64 filters\nBN + ReLU",
            conv2_label="Conv 3×3\n64 filters\nBN",
            shortcut_label="identity shortcut",
        )
        diagram.move_to([-3.55, 0.55, 0])
        note = Text("BasicBlock repeated ×2 · shape stays 64 × 32 × 32", font_size=17, color=GRAY_A)
        note.move_to([-3.55, -1.85, 0])

        grid = make_filter_grid(64, 8, 0.35, 39 / 100)
        grid.move_to([3.35, 0.25, 0])
        grid_title = Text("All 64 filters (feature maps)", font_size=22, color=BLUE_B)
        grid_title.move_to([3.35, grid.get_top()[1] + 0.42, 0])
        grid_sub = Text("each map: 32 × 32", font_size=17, color=GRAY_A)
        grid_sub.move_to([3.35, grid.get_bottom()[1] - 0.38, 0])

        self.play(FadeIn(diagram), run_time=1.3)
        self.play(FadeIn(note), run_time=0.6)
        self.wait(0.6)
        self.play(Indicate(nodes["conv1"], color=YELLOW), run_time=0.9)
        self.play(Indicate(nodes["conv2"], color=YELLOW), run_time=0.9)
        self.play(Indicate(nodes["add"], color=YELLOW), run_time=0.9)
        self.wait(0.8)
        self.play(FadeIn(grid_title), run_time=0.6)
        self.play(
            LaggedStart(*[FadeIn(tile, scale=0.7) for tile in grid], lag_ratio=0.02, run_time=2.0),
            FadeIn(grid_sub),
        )
        self.wait(PAUSE)

    def _residual_layer_stage(self, title, in_shape, out_shape, in_ch, out_ch, cols, tile_size, spacing):
        header = stage_header(title, f"Shape: {out_shape}")
        self.play(Write(header), run_time=1.0)

        diagram, nodes = make_basic_block_diagram(
            conv1_label=f"Conv 3×3\n{out_ch} filters\nstride 2\nBN + ReLU",
            conv2_label=f"Conv 3×3\n{out_ch} filters\nBN",
            shortcut_label=f"1×1 conv, stride 2\n({in_ch} → {out_ch})",
        )
        diagram.move_to([-3.55, 0.65, 0])
        note_lines = [
            f"Block 1: {in_shape} → {out_shape}  (stride 2, channels {in_ch} → {out_ch})",
            "Block 2: identity shortcut, shape unchanged",
        ]
        note = VGroup(
            Text(note_lines[0], font_size=16, color=GRAY_A),
            Text(note_lines[1], font_size=16, color=GRAY_A),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        note.move_to([-3.55, -1.8, 0])

        grid = make_filter_grid(out_ch, cols, tile_size, spacing)
        grid.move_to([3.35, 0.2, 0])
        grid_title = Text(f"All {out_ch} filters (feature maps)", font_size=22, color=BLUE_B)
        grid_title.move_to([3.35, grid.get_top()[1] + 0.42, 0])
        h = int(out_shape.split("×")[1].strip())
        grid_sub = Text(f"each map: {h} × {h}", font_size=17, color=GRAY_A)
        grid_sub.move_to([3.35, grid.get_bottom()[1] - 0.38, 0])

        self.play(FadeIn(diagram), run_time=1.3)
        self.play(FadeIn(note), run_time=0.6)
        self.wait(0.6)
        self.play(Indicate(nodes["conv1"], color=YELLOW), run_time=0.9)
        self.play(Indicate(nodes["conv2"], color=YELLOW), run_time=0.9)
        self.play(Indicate(nodes["add"], color=YELLOW), run_time=0.9)
        self.wait(0.8)
        self.play(FadeIn(grid_title), run_time=0.6)
        self.play(
            LaggedStart(*[FadeIn(tile, scale=0.7) for tile in grid], lag_ratio=0.01, run_time=2.2),
            FadeIn(grid_sub),
        )
        self.wait(PAUSE)

    def layer2_stage(self):
        self._residual_layer_stage(
            title="Layer 2: 2 × BasicBlock (64 → 128, stride 2)",
            in_shape="64×32×32",
            out_shape="128×16×16",
            in_ch=64,
            out_ch=128,
            cols=16,
            tile_size=0.23,
            spacing=0.26,
        )

    def layer3_stage(self):
        self._residual_layer_stage(
            title="Layer 3: 2 × BasicBlock (128 → 256, stride 2)",
            in_shape="128×16×16",
            out_shape="256×8×8",
            in_ch=128,
            out_ch=256,
            cols=16,
            tile_size=0.16,
            spacing=0.185,
        )

    def pool_stage(self):
        header = stage_header("Global Average Pooling: AdaptiveAvgPool2d(1)", "Shape: 256 × 1 × 1 → 256")
        self.play(Write(header), run_time=1.0)

        sample_map = make_filter_grid(64, 8, 0.30, 0.34)
        sample_map.move_to([-5.25, 0.55, 0])
        map_title = Text("one 8×8 feature map", font_size=18, color=WHITE)
        map_title.move_to([-5.25, sample_map.get_top()[1] + 0.35, 0])

        avg_sq = Square(side_length=0.5, stroke_width=2, color=YELLOW)
        avg_sq.set_fill(YELLOW, opacity=0.8)
        avg_sq.move_to([-2.55, 0.55, 0])
        avg_label = Text("1 average", font_size=17, color=YELLOW)
        avg_label.move_to([-2.55, avg_sq.get_bottom()[1] - 0.32, 0])

        pool_arrow = Arrow(sample_map.get_right() + RIGHT * 0.1, avg_sq.get_left() + LEFT * 0.1, buff=0.08, stroke_width=3, color=WHITE, tip_length=0.16)
        pool_note = VGroup(
            Text("Average all 64 values → 1 number", font_size=17, color=GRAY_A),
            Text("Repeated for each of the 256 filters", font_size=17, color=GRAY_A),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        pool_note.move_to([-4.2, -1.6, 0])

        vector_grid = make_filter_grid(256, 16, 0.16, 0.185)
        vector_grid.move_to([3.35, 0.2, 0])
        vec_title = Text("All 256 pooled values → 256-dim vector", font_size=21, color=BLUE_B)
        vec_title.move_to([3.35, vector_grid.get_top()[1] + 0.42, 0])
        vec_sub = Text("one value per feature map", font_size=17, color=GRAY_A)
        vec_sub.move_to([3.35, vector_grid.get_bottom()[1] - 0.38, 0])

        self.play(FadeIn(sample_map), FadeIn(map_title), run_time=1.2)
        self.play(GrowArrow(pool_arrow), FadeIn(avg_sq), FadeIn(avg_label), run_time=1.0)
        self.play(FadeIn(pool_note), run_time=0.8)
        self.wait(0.8)
        self.play(FadeIn(vec_title), run_time=0.6)
        self.play(
            LaggedStart(*[FadeIn(tile, scale=0.7) for tile in vector_grid], lag_ratio=0.01, run_time=2.2),
            FadeIn(vec_sub),
        )
        self.wait(PAUSE)

    def fc_stage(self):
        header = stage_header("Classifier: Linear (256 → 10)", "Shape: 10 class scores")
        self.play(Write(header), run_time=1.0)

        class_names = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
        scores = [0.3, 0.5, 0.9, 0.4, 0.7, 2.2, 0.3, 0.8, 1.2, 0.4]
        max_score = max(scores)
        chart_title = Text("Example class scores (logits)", font_size=20, color=WHITE)
        chart_title.move_to([-3.55, 2.25, 0])

        rows = VGroup()
        y_start = 1.65
        for i, (name, score) in enumerate(zip(class_names, scores)):
            y = y_start - i * 0.40
            is_best = score == max_score
            label = Text(name, font_size=17, color=YELLOW if is_best else WHITE)
            label.move_to([-5.7, y, 0])
            bar_w = 2.2 * score / max_score
            bar = Rectangle(width=bar_w, height=0.22, stroke_width=0)
            bar.set_fill(YELLOW if is_best else BLUE_C, opacity=0.9)
            bar.move_to([-4.55 + bar_w / 2, y, 0])
            score_text = Text(f"{score:.1f}", font_size=14, color=GRAY_A)
            score_text.move_to([-2.0, y, 0])
            rows.add(VGroup(label, bar, score_text))

        best_index = scores.index(max_score)
        best_row = rows[best_index]
        highlight = SurroundingRectangle(best_row, buff=0.08, corner_radius=0.06, color=YELLOW, stroke_width=2)
        highlight_label = Text("yellow row = argmax → predicted class ('dog')", font_size=16, color=YELLOW)
        highlight_label.move_to([-3.55, -2.5, 0])

        info = VGroup(
            Text("Fully connected layer:", font_size=22, weight=BOLD),
            Text("each of the 10 outputs is a\nweighted sum of the 256 pooled values", font_size=19, line_spacing=0.9),
            Text("Training: CrossEntropyLoss\nInference: softmax + argmax", font_size=19, color=YELLOW, line_spacing=0.9),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        info.scale_to_fit_width(4.1).move_to([2.95, 0.2, 0])

        self.play(FadeIn(chart_title), run_time=0.7)
        self.play(
            LaggedStart(*[FadeIn(row, shift=RIGHT * 0.2) for row in rows], lag_ratio=0.08, run_time=2.0),
        )
        self.play(Create(highlight), FadeIn(highlight_label), run_time=0.9)
        self.play(FadeIn(info, shift=LEFT * 0.15), run_time=1.0)
        self.wait(PAUSE + 0.5)

    def summary_stage(self):
        header = stage_header("Summary: tensor shapes through the network")
        self.play(Write(header), run_time=1.0)

        rows_data = [
            ("Input image", "3 × 32 × 32"),
            ("Stem: Conv 3×3 (3 → 64)", "64 × 32 × 32"),
            ("Layer 1: 2 × BasicBlock", "64 × 32 × 32"),
            ("Layer 2: 2 × BasicBlock (stride 2)", "128 × 16 × 16"),
            ("Layer 3: 2 × BasicBlock (stride 2)", "256 × 8 × 8"),
            ("Global Average Pooling", "256 × 1 × 1 → 256"),
            ("Fully Connected (256 → 10)", "10 class scores"),
        ]

        col_stage = Text("Stage", font_size=19, color=BLUE_B, weight=BOLD)
        col_stage.move_to([-3.4, 2.25, 0])
        col_shape = Text("Output shape", font_size=19, color=BLUE_B, weight=BOLD)
        col_shape.move_to([3.4, 2.25, 0])

        rows = VGroup()
        for i, (name, shape) in enumerate(rows_data):
            y = 1.68 - i * 0.58
            bg = RoundedRectangle(width=12.5, height=0.46, corner_radius=0.08, stroke_width=0)
            bg.set_fill(BLUE_E, opacity=0.20 if i % 2 == 0 else 0.10)
            bg.move_to([0, y, 0])
            name_text = Text(name, font_size=19, color=WHITE)
            name_text.move_to([-3.4, y, 0])
            shape_text = Text(shape, font_size=19, color=YELLOW)
            shape_text.move_to([3.4, y, 0])
            rows.add(VGroup(bg, name_text, shape_text))

        param_text = Text("Total trainable parameters: 2,777,674", font_size=18, color=GRAY_A)
        param_text.move_to([0, -2.55, 0])

        self.play(FadeIn(col_stage), FadeIn(col_shape), run_time=0.7)
        self.play(
            LaggedStart(*[FadeIn(row, shift=UP * 0.1) for row in rows], lag_ratio=0.12, run_time=2.5),
            FadeIn(param_text),
        )
        self.wait(PAUSE + 1.5)
