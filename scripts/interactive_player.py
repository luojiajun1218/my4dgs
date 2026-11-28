"""Desktop free-view player for an existing my4dgs experiment.

    conda activate ReConGS
    python scripts/interactive_player.py --run output/baseline/flame_steak

Mouse: left drag orbit; right/middle drag pan; wheel zoom.
Focus the player window for WASD/QE movement, Shift for faster movement,
Space for play/pause, R for reset, and P to capture a PNG.
"""

import argparse
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _desktop_display():
    """Allow launching from a terminal without DISPLAY in this desktop session."""
    if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
        sockets = sorted(Path('/tmp/.X11-unix').glob('X[0-9]*'))
        authority = Path(f'/run/user/{os.getuid()}/gdm/Xauthority')
        if len(sockets) == 1 and authority.is_file():
            os.environ['DISPLAY'] = ':' + sockets[0].name[1:]
            os.environ.setdefault('XAUTHORITY', str(authority))
        else:
            raise RuntimeError('No desktop display found. Launch from the graphical desktop terminal '
                               'or set DISPLAY and XAUTHORITY for your session.')


class DesktopPlayer:
    """Scene-only viewport with PSNR/render-FPS in the native title bar."""
    def __init__(self, args):
        import dearpygui.dearpygui as dpg
        from pipeline.interactive_player import PlayerWorker
        self.dpg, self.args = dpg, args
        self.worker = PlayerWorker(args.run, cache_mb=args.cache_mb, width=args.render_width,
            fps=args.fps, camera=args.camera, capture_dir=args.capture_dir)
        self.state = {}
        self.texture_data = np.array([0., 0., 0., 1.], dtype=np.float32)
        self.texture_shape = (1, 1)
        self.texture_buffers = {(1, 1): ('scene_texture', self.texture_data)}
        self.drag_button = None
        self.mouse_position = None
        self.loaded_run = None
        self.autoplay = not args.paused
        self.last_error = ''
        self.last_title = ''
        self._build()

    def _post(self, kind, value=None):
        self.worker.post(kind, value)

    def _toggle_play(self, *_):
        self._post('playing', not self.state.get('playing', False))

    def _hovering_view(self):
        return self.dpg.is_item_hovered('canvas_draw')

    def _mouse_down(self, sender, data, button):
        if self._hovering_view():
            self.drag_button = button
            self.mouse_position = self.dpg.get_mouse_pos(local=False)

    def _mouse_release(self, *_):
        self.drag_button = None
        self.mouse_position = None

    def _mouse_move(self, *_):
        if self.drag_button is None or self.mouse_position is None:
            return
        dpg = self.dpg
        if not dpg.is_mouse_button_down(self.drag_button):
            self._mouse_release()
            return
        position = dpg.get_mouse_pos(local=False)
        dx, dy = position[0]-self.mouse_position[0], position[1]-self.mouse_position[1]
        self.mouse_position = position
        if dx or dy:
            if self.drag_button == dpg.mvMouseButton_Left:
                self._post('orbit', (dx, dy))
            else:
                self._post('pan', (dx, dy, max(1, dpg.get_item_rect_size('canvas_draw')[1])))

    def _wheel(self, sender, steps):
        if self._hovering_view():
            self._post('zoom', steps)

    def _move(self, sender, data, direction):
        dpg = self.dpg
        multiplier = min(dpg.get_delta_time(), .1) * 15
        if dpg.is_key_down(dpg.mvKey_LShift) or dpg.is_key_down(dpg.mvKey_RShift):
            multiplier *= 4
        self._post('move', tuple(value*multiplier for value in direction))

    def _key(self, sender, data, action):
        if action == 'playing':
            self._toggle_play()
        else:
            self._post(action)

    def _build(self):
        dpg = self.dpg
        dpg.create_context()
        dpg.configure_app(manual_callback_management=True)
        font_path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
        if font_path.exists():
            with dpg.font_registry():
                font = dpg.add_font(str(font_path), 18)
            dpg.bind_font(font)
        with dpg.theme() as theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (10, 13, 18))
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0)
                dpg.add_theme_style(dpg.mvStyleVar_WindowBorderSize, 0)
        dpg.bind_theme(theme)
        with dpg.texture_registry(tag='textures'):
            dpg.add_raw_texture(1, 1, self.texture_data, format=dpg.mvFormat_Float_rgba, tag='scene_texture')
        with dpg.window(tag='main', no_title_bar=True, no_move=True, no_resize=True,
                        no_scrollbar=True, no_scroll_with_mouse=True):
            with dpg.drawlist(width=100, height=100, tag='canvas_draw'):
                dpg.draw_image('scene_texture', (0, 0), (100, 100), tag='scene_image')
        with dpg.handler_registry():
            for button in (dpg.mvMouseButton_Left, dpg.mvMouseButton_Right, dpg.mvMouseButton_Middle):
                dpg.add_mouse_click_handler(button=button, callback=self._mouse_down, user_data=button)
                dpg.add_mouse_release_handler(button=button, callback=self._mouse_release)
            dpg.add_mouse_move_handler(callback=self._mouse_move)
            dpg.add_mouse_wheel_handler(callback=self._wheel)
            for key, direction in [(dpg.mvKey_W, (0, 0, 1)), (dpg.mvKey_S, (0, 0, -1)),
                                   (dpg.mvKey_A, (-1, 0, 0)), (dpg.mvKey_D, (1, 0, 0)),
                                   (dpg.mvKey_Q, (0, -1, 0)), (dpg.mvKey_E, (0, 1, 0))]:
                dpg.add_key_down_handler(key=key, callback=self._move, user_data=direction)
            for key, action in [(dpg.mvKey_Spacebar, 'playing'), (dpg.mvKey_R, 'reset'),
                                (dpg.mvKey_P, 'capture')]:
                dpg.add_key_press_handler(key=key, callback=self._key, user_data=action)
        dpg.create_viewport(title='my4dgs - Interactive Player', width=self.args.window_width,
                            height=self.args.window_height, min_width=640, min_height=480, vsync=True)
        dpg.setup_dearpygui()
        dpg.set_primary_window('main', True)

    def _present(self, image):
        dpg = self.dpg
        height, width = image.shape[:2]
        buffer = np.ascontiguousarray(image).reshape(-1)
        shape = (height, width)
        previous = self.texture_buffers.pop(shape, None)
        if previous is None:
            texture = dpg.generate_uuid()
            dpg.add_raw_texture(width, height, buffer, format=dpg.mvFormat_Float_rgba,
                                tag=texture, parent='textures')
        else:
            texture = previous[0]
            dpg.set_value(texture, buffer)
        if shape != self.texture_shape:
            dpg.configure_item('scene_image', texture_tag=texture)
            self.texture_shape = shape
        self.texture_buffers[shape] = (texture, buffer)
        while len(self.texture_buffers) > 4:
            oldest = next(iter(self.texture_buffers))
            retired, _ = self.texture_buffers.pop(oldest)
            dpg.delete_item(retired)
        self.texture_data = buffer

    def _update(self):
        dpg = self.dpg
        state, image = self.worker.snapshot()
        self.state = state
        if image is not None:
            self._present(image)
        if state.get('run') != self.loaded_run and state.get('ready'):
            self.loaded_run = state['run']
            if state.get('warning'):
                print(state['warning'], file=sys.stderr, flush=True)
        if image is not None and self.autoplay:
            self.autoplay = False
            self._post('playing', True)
        error = state.get('error', '')
        if error and error != self.last_error:
            print(error, file=sys.stderr, flush=True)
        self.last_error = error
        psnr = state.get('test_psnr')
        fps = state.get('render_fps')
        psnr_text = f'PSNR (test): {psnr:.2f} dB' if psnr is not None else 'PSNR (test): -- dB'
        fps_text = f'FPS (render): {fps:.0f}' if fps is not None else 'FPS (render): --'
        title = f'AdaShareGS | {psnr_text} | {fps_text}'
        if title != self.last_title:
            dpg.set_viewport_title(title)
            self.last_title = title
        width, height = dpg.get_item_rect_size('main')
        if width > 0 and height > 0:
            dpg.configure_item('canvas_draw', width=width, height=height)
            image_h, image_w = self.texture_shape
            ratio = min(width/image_w, height/image_h)
            shown_w, shown_h = image_w*ratio, image_h*ratio
            left, top = (width-shown_w)/2, (height-shown_h)/2
            dpg.configure_item('scene_image', pmin=(left, top), pmax=(left+shown_w, top+shown_h))

    def run(self, tick_hook=None):
        dpg = self.dpg
        dpg.show_viewport()
        self.worker.start()
        try:
            while dpg.is_dearpygui_running():
                dpg.run_callbacks(dpg.get_callback_queue())
                self._update()
                if tick_hook is not None:
                    tick_hook(self)
                dpg.render_dearpygui_frame()
        finally:
            self.worker.close()
            dpg.destroy_context()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, default=ROOT/'output/baseline/flame_steak',
                        help='Experiment directory containing config.yaml and frame_storage/rigid_tree')
    parser.add_argument('--camera', default='cam00')
    parser.add_argument('--fps', type=float, default=30., help='Target temporal playback rate; frames are not skipped')
    parser.add_argument('--cache-mb', type=int, default=6144, help='Maximum decoded-frame RAM cache, allocated on demand')
    parser.add_argument('--render-width', type=int, default=1600, help='Maximum rendering width; capped at native camera width')
    parser.add_argument('--window-width', type=int, default=1400)
    parser.add_argument('--window-height', type=int, default=950)
    parser.add_argument('--capture-dir', type=Path, default=ROOT/'tmp/player_captures')
    parser.add_argument('--paused', action='store_true', help='Start with the first frame paused')
    args = parser.parse_args(argv)
    if not 1 <= args.fps <= 60 or args.cache_mb < 64 or args.render_width < 64:
        parser.error('fps must be 1-60, cache-mb >= 64 and render-width >= 64')
    return args


def main():
    args = parse_args()
    _desktop_display()
    try:
        app = DesktopPlayer(args)
    except ImportError as error:
        if 'dearpygui' in str(error):
            raise SystemExit('Install the player UI in ReConGS: python -m pip install -r requirements-player.txt') from error
        raise
    app.run()


if __name__ == '__main__':
    main()
