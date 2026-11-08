//! Does this backend blur what is *behind* a layer, at the depth a page uses?
//!
//! The depth is the whole test. A backdrop snapshot renders the scene so far
//! into a pixmap, and `render_to_pixmap` asserts no layer is open. Blitz-style
//! painters reach `push_layer` several frames deep, so on a real page the depth
//! is never zero: this backend first aborted the process there, then declined
//! every backdrop it was asked for, and both were reported as glass not
//! working. Only the nested case tells those apart from a working one, so it is
//! the case that is asserted.
//!
//! The two blur cases are compiled out under `multithreading`. vello_cpu
//! applies no filter at all while multithreaded, so this backend declines every
//! backdrop there and a blur assertion has nothing to assert. CI runs
//! `--all-features`, which is why these went red there while passing locally.
//! The stack test stays, because balancing the layer stack is not a filtering
//! question.

#![cfg(feature = "filters")]

use std::sync::Arc;

use anyrender::{
    PaintScene,
    filters::{Filter, FilterEffect},
};
use kurbo::{Affine, Rect};
use peniko::Mix;
use ps_anyrender_vello_cpu::VelloCpuImageRenderer;

#[cfg(not(feature = "multithreading"))]
use anyrender::render_to_buffer;
#[cfg(not(feature = "multithreading"))]
use peniko::{Color, Fill};

const WIDTH: u32 = 200;
const HEIGHT: u32 = 100;
/// The seam sits at the halfway mark, so a blur has to bleed across it.
#[cfg(not(feature = "multithreading"))]
const SEAM: u32 = WIDTH / 2;

#[cfg(not(feature = "multithreading"))]
fn pixel(buffer: &[u8], x: u32, y: u32) -> [u8; 3] {
    let offset = ((y * WIDTH + x) * 4) as usize;
    [buffer[offset], buffer[offset + 1], buffer[offset + 2]]
}

fn blur(std_deviation: f32) -> Arc<Filter> {
    Arc::new(Filter::single(FilterEffect::blur(std_deviation)))
}

/// A hard black/white seam, then a transparent panel over the middle carrying a
/// backdrop blur, all inside `depth` nested clip layers.
///
/// Nothing is drawn inside the panel and its alpha is 1.0, so whatever shows
/// through it is the backdrop and nothing else.
#[cfg(not(feature = "multithreading"))]
fn scene(backdrop: Option<Arc<Filter>>, depth: usize) -> Vec<u8> {
    render_to_buffer::<VelloCpuImageRenderer, _>(
        |scene| {
            let canvas = Rect::new(0.0, 0.0, f64::from(WIDTH), f64::from(HEIGHT));
            for _ in 0..depth {
                scene.push_clip_layer(Affine::IDENTITY, &canvas);
            }

            scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::BLACK,
                None,
                &Rect::new(0.0, 0.0, f64::from(SEAM), f64::from(HEIGHT)),
            );
            scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::WHITE,
                None,
                &Rect::new(f64::from(SEAM), 0.0, f64::from(WIDTH), f64::from(HEIGHT)),
            );

            if let Some(backdrop) = backdrop {
                let panel = Rect::new(40.0, 0.0, 160.0, f64::from(HEIGHT));
                scene.push_layer(
                    Mix::Normal,
                    1.0,
                    Affine::IDENTITY,
                    &panel,
                    None,
                    Some(backdrop),
                );
                scene.pop_layer();
            }

            for _ in 0..depth {
                scene.pop_layer();
            }
        },
        WIDTH,
        HEIGHT,
    )
}

/// A blur reaches across the seam: the pixels either side of it stop being
/// pure black and pure white.
///
#[cfg(not(feature = "multithreading"))]
fn assert_blurred(buffer: &[u8], depth: usize) {
    let left = pixel(buffer, SEAM - 6, HEIGHT / 2);
    let right = pixel(buffer, SEAM + 6, HEIGHT / 2);
    assert!(
        left[0] > 20,
        "at depth {depth} the dark side of the seam is still {left:?}; \
         nothing was blurred into it"
    );
    assert!(
        right[0] < 235,
        "at depth {depth} the light side of the seam is still {right:?}; \
         nothing was blurred into it"
    );
}

#[cfg(not(feature = "multithreading"))]
#[test]
fn a_backdrop_blurs_the_scene_behind_it() {
    let plain = scene(None, 0);
    assert_eq!(pixel(&plain, SEAM - 6, HEIGHT / 2), [0, 0, 0]);
    assert_eq!(pixel(&plain, SEAM + 6, HEIGHT / 2), [255, 255, 255]);

    assert_blurred(&scene(Some(blur(8.0)), 0), 0);
}

/// The case that matters, and the one that was broken.
///
/// Two clip layers is conservative: blitz-paint opens one for the document, one
/// per stacking context and one per element with overflow, so a panel in a page
/// sits far deeper than this.
#[cfg(not(feature = "multithreading"))]
#[test]
fn a_backdrop_blurs_from_inside_nested_layers() {
    for depth in 1..=3 {
        assert_blurred(&scene(Some(blur(8.0)), depth), depth);
    }
}

/// The snapshot closes every open layer and reopens it. If it reopened one too
/// few, the layers below would leak; one too many, and the context would
/// underflow. Either shows up as the painter losing track of its own depth.
#[test]
fn the_snapshot_leaves_the_layer_stack_exactly_as_it_found_it() {
    use anyrender::ImageRenderer;
    let mut renderer = VelloCpuImageRenderer::new(WIDTH, HEIGHT);
    let mut buffer = vec![0; (WIDTH * HEIGHT * 4) as usize];
    renderer.render(
        |scene| {
            let canvas = Rect::new(0.0, 0.0, f64::from(WIDTH), f64::from(HEIGHT));
            scene.push_clip_layer(Affine::IDENTITY, &canvas);
            scene.push_clip_layer(Affine::IDENTITY, &canvas);
            assert_eq!(scene.open_layers(), 2);

            scene.push_layer(
                Mix::Normal,
                1.0,
                Affine::IDENTITY,
                &canvas,
                None,
                Some(blur(4.0)),
            );
            assert_eq!(
                scene.open_layers(),
                3,
                "the backdrop snapshot did not restore the stack it unwound"
            );
            scene.pop_layer();
            scene.pop_layer();
            scene.pop_layer();
            assert_eq!(scene.open_layers(), 0);
        },
        &mut buffer,
    );
}

/// Resize used to keep the existing render context. Its reset methods retain
/// options such as the aliasing threshold, while a fresh context restores the
/// defaults. A fractional edge makes that retained option visible in pixels.
#[cfg(not(feature = "multithreading"))]
fn draw_fractional_edge(renderer: &mut VelloCpuImageRenderer, width: u32, height: u32) -> Vec<u8> {
    use anyrender::ImageRenderer;

    let mut buffer = vec![0; (width * height * 4) as usize];
    renderer.render(
        |scene| {
            scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::WHITE,
                None,
                &Rect::new(10.25, 10.0, 30.0, 30.0),
            );
        },
        &mut buffer,
    );
    buffer
}

#[cfg(not(feature = "multithreading"))]
#[test]
fn resize_restores_fresh_render_context_defaults() {
    use anyrender::ImageRenderer;

    for (width, height) in [(WIDTH, HEIGHT), (WIDTH + 1, HEIGHT + 1)] {
        let mut resized = VelloCpuImageRenderer::new(WIDTH, HEIGHT);
        let mut setup_buffer = vec![0; (WIDTH * HEIGHT * 4) as usize];
        resized.render(
            |scene| scene.set_aliasing_threshold(Some(0)),
            &mut setup_buffer,
        );

        resized.resize(width, height);
        let actual = draw_fractional_edge(&mut resized, width, height);
        let mut fresh = VelloCpuImageRenderer::new(width, height);
        let expected = draw_fractional_edge(&mut fresh, width, height);
        assert_eq!(actual, expected, "resize to {width}x{height}");
    }
}

/// Consume all eight snapshots in one frame, then confirm the next frame can
/// take its first snapshot after the painter is reset or resized.
#[cfg(all(feature = "filters", not(feature = "multithreading")))]
fn assert_backdrop_budget_recovers_after_resize_or_reset(resize: bool) {
    use anyrender::ImageRenderer;

    let mut renderer = VelloCpuImageRenderer::new(WIDTH, HEIGHT);
    let mut buffer = vec![0; (WIDTH * HEIGHT * 4) as usize];
    let panel = Rect::new(40.0, 0.0, 160.0, f64::from(HEIGHT));
    renderer.render(
        |scene| {
            for _ in 0..8 {
                scene.push_layer(
                    Mix::Normal,
                    1.0,
                    Affine::IDENTITY,
                    &panel,
                    None,
                    Some(blur(4.0)),
                );
                scene.pop_layer();
            }
        },
        &mut buffer,
    );

    if resize {
        renderer.resize(WIDTH, HEIGHT);
    } else {
        renderer.reset();
    }

    buffer.fill(0);
    renderer.render(
        |scene| {
            scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::BLACK,
                None,
                &Rect::new(0.0, 0.0, f64::from(SEAM), f64::from(HEIGHT)),
            );
            scene.fill(
                Fill::NonZero,
                Affine::IDENTITY,
                Color::WHITE,
                None,
                &Rect::new(f64::from(SEAM), 0.0, f64::from(WIDTH), f64::from(HEIGHT)),
            );
            scene.push_layer(
                Mix::Normal,
                1.0,
                Affine::IDENTITY,
                &panel,
                None,
                Some(blur(8.0)),
            );
            scene.pop_layer();
        },
        &mut buffer,
    );
    assert_blurred(&buffer, 0);
}

#[cfg(all(feature = "filters", not(feature = "multithreading")))]
#[test]
fn backdrop_budget_resets_between_frames() {
    assert_backdrop_budget_recovers_after_resize_or_reset(false);
    assert_backdrop_budget_recovers_after_resize_or_reset(true);
}

#[cfg(not(feature = "multithreading"))]
mod effect_admission {
    use anyrender::{ImageRenderer, filters::EdgeMode};
    use kurbo::Vec2;
    use ps_anyrender_vello_cpu::VelloCpuScenePainter;

    use super::*;

    fn wrap_blur() -> Arc<Filter> {
        let mut effect = FilterEffect::blur(4.0);
        if let FilterEffect::GaussianBlur(ref mut blur) = effect {
            blur.edge_mode = EdgeMode::Wrap;
        }
        Arc::new(Filter::single(effect))
    }

    fn offset() -> Arc<Filter> {
        Arc::new(Filter::single(FilterEffect::Offset(Vec2::new(8.0, 0.0))))
    }

    fn white_flood() -> Arc<Filter> {
        Arc::new(Filter::single(FilterEffect::Flood(Color::WHITE)))
    }

    fn draw_offset(scene: &mut VelloCpuScenePainter, canvas: &Rect) {
        scene.push_layer(
            Mix::Normal,
            1.0,
            Affine::IDENTITY,
            canvas,
            Some(offset()),
            None,
        );
        scene.fill(Fill::NonZero, Affine::IDENTITY, Color::WHITE, None, canvas);
    }

    #[test]
    fn cpu_effect_budget_renders_admitted_foreground_and_full_backdrop() {
        let canvas = Rect::new(0.0, 0.0, f64::from(WIDTH), f64::from(HEIGHT));
        let mut renderer = VelloCpuImageRenderer::new(WIDTH, HEIGHT);
        let mut buffer = Vec::new();
        renderer.render_to_vec(
            |scene| {
                scene.fill(Fill::NonZero, Affine::IDENTITY, Color::BLACK, None, &canvas);
                draw_offset(scene, &Rect::new(92.0, 0.0, 192.0, f64::from(HEIGHT)));
                scene.pop_layer();
                scene.push_layer(
                    Mix::Normal,
                    1.0,
                    Affine::IDENTITY,
                    &Rect::new(40.0, 0.0, 160.0, f64::from(HEIGHT)),
                    None,
                    Some(wrap_blur()),
                );
                scene.pop_layer();
            },
            &mut buffer,
        );
        // Offset moves the seam from x=92 to x=100. Wrap forces full capture.
        assert_eq!(pixel(&buffer, 85, 50), [0; 3]);
        assert_eq!(pixel(&buffer, 180, 50), [255; 3]);
        let left = pixel(&buffer, 98, 50)[0];
        let right = pixel(&buffer, 101, 50)[0];
        assert!(0 < left && left < right && right < 255, "{left}, {right}");
    }

    #[test]
    fn cpu_effect_budget_keeps_foreground_when_snapshot_does_not_fit() {
        let panel = Rect::new(0.0, 0.0, 96.0, 32.0);
        let mut painter = VelloCpuScenePainter::new(3072, 3072);
        painter.fill(Fill::NonZero, Affine::IDENTITY, Color::BLACK, None, &panel);
        painter.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::WHITE,
            None,
            &Rect::new(16.0, 0.0, 32.0, 32.0),
        );
        // The two filter surfaces and one blur scratch fit. Adding a full
        // snapshot crosses the cap once this push reserves its foreground.
        painter.push_layer(
            Mix::Normal,
            1.0,
            Affine::IDENTITY,
            &panel,
            Some(offset()),
            Some(wrap_blur()),
        );
        painter.fill(
            Fill::NonZero,
            Affine::IDENTITY,
            Color::WHITE,
            None,
            &Rect::new(64.0, 0.0, 80.0, 32.0),
        );
        painter.pop_layer();

        let output = painter.finish();
        assert_eq!(output.sample(15, 16).r, 0);
        assert_eq!(output.sample(16, 16).r, 255);
        assert_eq!(output.sample(65, 16).r, 0);
        assert_eq!(output.sample(75, 16).r, 255);
    }

    #[test]
    fn cpu_effect_budget_draws_fourth_foreground_layer_without_filter() {
        let panel = Rect::new(0.0, 0.0, 32.0, 32.0);
        let mut painter = VelloCpuScenePainter::new(3072, 3072);
        for _ in 0..3 {
            painter.push_layer(
                Mix::Normal,
                1.0,
                Affine::IDENTITY,
                &panel,
                Some(offset()),
                None,
            );
            painter.pop_layer();
        }
        draw_offset(&mut painter, &panel);
        painter.pop_layer();
        assert_eq!(painter.finish().sample(3, 16).r, 255);
    }

    #[test]
    fn cpu_effect_budget_reserves_reopened_filter_before_capture() {
        let panel = Rect::new(0.0, 0.0, 96.0, 32.0);
        let mut painter = VelloCpuScenePainter::new(3072, 3072);
        painter.push_layer(
            Mix::Normal,
            1.0,
            Affine::IDENTITY,
            &panel,
            Some(offset()),
            None,
        );
        painter.fill(Fill::NonZero, Affine::IDENTITY, Color::BLACK, None, &panel);
        // Two recorded filters plus a snapshot fit. The reopened ancestor
        // adds a third Vello pixmap and makes the same capture exceed the cap.
        painter.push_layer(
            Mix::Normal,
            1.0,
            Affine::IDENTITY,
            &panel,
            None,
            Some(white_flood()),
        );
        assert_eq!(painter.open_layers(), 2);
        painter.pop_layer();
        painter.pop_layer();
        assert_eq!(painter.finish().sample(40, 16).r, 0);
    }

    #[test]
    fn cpu_effect_budget_skips_ninth_backdrop_without_skipping_layer() {
        let mut painter = VelloCpuScenePainter::new(WIDTH as u16, HEIGHT as u16);
        let canvas = Rect::new(0.0, 0.0, f64::from(WIDTH), f64::from(HEIGHT));
        painter.fill(Fill::NonZero, Affine::IDENTITY, Color::BLACK, None, &canvas);
        for _ in 0..8 {
            painter.push_layer(
                Mix::Normal,
                1.0,
                Affine::IDENTITY,
                &canvas,
                None,
                Some(wrap_blur()),
            );
            painter.pop_layer();
        }
        painter.push_layer(
            Mix::Normal,
            1.0,
            Affine::IDENTITY,
            &canvas,
            None,
            Some(white_flood()),
        );
        assert_eq!(painter.open_layers(), 1);
        painter.pop_layer();
        assert_eq!(painter.finish().sample(100, 50).r, 0);
    }
}
