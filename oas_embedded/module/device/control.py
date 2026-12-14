import time

# from module.base.button import Button
from module.base.decorator import cached_property
from module.base.timer import Timer
from module.base.utils import *
from module.device.env import IS_WINDOWS
# from module.device.method.hermit import Hermit
# from module.device.method.maatouch import MaaTouch
from module.device.method.minitouch import Minitouch
from module.device.method.adb import Adb
from module.device.method.scrcpy import Scrcpy
from module.device.method.windows import Window
from module.device.human_click import Session, plan_move, sample_dwell, sampled_width, task_generation
from module.logger import logger
from module.exception import RequestHumanTakeover, TaskRecoveryFailed
from module.device.click_verification import before_click, after_click
from module.device.repeat_policy import chess_repeat_unrestricted


class Control(Minitouch, Adb, Scrcpy, Window):
    _human_click_session = None
    _human_click_last_point = None
    _human_click_generation = None

    @property
    def human_click_session(self):
        generation = task_generation()
        if self._human_click_session is None or self._human_click_generation != generation:
            self._human_click_session = Session()
            self._human_click_generation = generation
            self._human_click_last_point = None
        return self._human_click_session

    def handle_control_check(self, button):
        # Will be overridden in Device
        pass

    def press_escape(self):
        """Request Android back on the selected emulator (the ESC recovery action).

        An Android ESC key is not the back action, and posting a Windows key
        message does not guarantee delivery to the emulator's Android guest.
        Keep exactly one device-scoped input per recovery attempt for every
        click backend, including window_message.
        """
        _e2e_rec = getattr(self, '_e2e_recorder', None)
        if _e2e_rec is not None:
            try:
                _e2e_rec.begin_action('back', getattr(self, 'image', None), control_name='KEYCODE_BACK')
            except Exception:
                pass
        result = self.adb_shell(['input', 'keyevent', 'KEYCODE_BACK'])
        if result and str(result).strip():
            raise RuntimeError(f'Android back input returned an error: {result}')
        logger.info('ESC recovery: Android BACK dispatched to configured device; awaiting page verification')

    @staticmethod
    def _format_action_duration(duration_seconds: float) -> str:
        return f'[{duration_seconds:.2f}s] '

    def _invalidate_image_batch_cache(self) -> None:
        invalidate = getattr(self, 'invalidate_image_batch_cache', None)
        if callable(invalidate):
            invalidate()

    @cached_property
    def click_methods(self):
        methods = {
            'ADB': self.click_adb,
            'adb': self.click_adb,
            'uiautomator2': self.click_uiautomator2,
            'minitouch': self.click_minitouch,
            'scrcpy': self.click_scrcpy,
            # 'Hermit': self.click_hermit,
            # 'MaaTouch': self.click_maatouch,
        }
        if IS_WINDOWS:
            methods['window_message'] = self.click_window_message
        return methods

    @cached_property
    def long_click_methods(self):
        methods = {
            'ADB': self.long_click_adb,
            'adb': self.long_click_adb,
            'uiautomator2': self.long_click_uiautomator2,
            'minitouch': self.long_click_minitouch,
            'scrcpy': self.long_click_scrcpy
            # 'Hermit': self.click_hermit,
            # 'MaaTouch': self.click_maatouch,
        }
        if IS_WINDOWS:
            methods['window_message'] = self.long_click_window_message
        return methods

    def click(self, x: int, y: int, control_check=True, control_name='Click', *, before_dispatch=None) -> None:
        """

        :param control_name:
        :param x:
        :param y:
        :param control_check:
        :return:
        """
        if control_check and self.handle_control_check(control_name) is False:
            return False
        x, y = ensure_int(x, y)
        before = before_click(self, x, y, control_name, exploration_retry=True) if control_check else None
        self._invalidate_image_batch_cache()
        no_human_wait = (getattr(self, '_no_human_click_wait', False)
                         and chess_repeat_unrestricted(self))
        fast_owner = (getattr(self, '_task_flow_guard', None),
                      getattr(self, '_escape_generation', 0),
                      getattr(self, '_accepted_invitation_generation', 0)) if no_human_wait else None
        session = None
        start = time.perf_counter()
        if no_human_wait:
            # This is a fixed input down/up duration, not an artificial gap.
            dwell = .02
        else:
            session = self.human_click_session
            if not getattr(self, '_skip_human_click_gap', False):
                session.before_click()
            width = sampled_width((x, y))
            # Only window-message has a genuine hover channel.
            if self.config.script.device.control_method == 'window_message':
                start_point = self._human_click_last_point or (x, y)
                path = plan_move(start_point, (x, y), width=width, rng=session.rng)
                self.hover_window_message(path)
            dwell = sample_dwell(rng=session.rng)
        # before_click and hover can outlive the original frame. This pure
        # callback is the last gate, including when control_check is disabled.
        if before_dispatch is not None and before_dispatch((x, y)) is not True:
            raise TaskRecoveryFailed('Click ownership changed before physical input')
        if no_human_wait and (not chess_repeat_unrestricted(self)
                or getattr(self, '_task_flow_guard', None) is not fast_owner[0]
                or getattr(self, '_escape_generation', 0) != fast_owner[1]
                or getattr(self, '_accepted_invitation_generation', 0) != fast_owner[2]):
            raise TaskRecoveryFailed('Chess click owner changed before physical input')
        _e2e_rec = getattr(self, '_e2e_recorder', None)
        if _e2e_rec is not None:
            try:
                _e2e_rec.begin_action('click', getattr(self, 'image', None), x1=x, y1=y, control_name=str(control_name))
            except Exception:
                pass
        if self.config.script.device.control_method == 'window_message':
            # Keep the ordinary-click handle routing, which differs from long-click.
            self.click_window_message(x, y, duration=dwell)
        elif no_human_wait:
            if getattr(self, '_minitouch_fallback_adb', False):
                self.click_adb(x, y)
            else:
                method = self.click_methods.get(
                    self.config.script.device.control_method, self.click_adb)
                try:
                    method(x, y)
                except RequestHumanTakeover:
                    if getattr(self.config.script.device.control_method, 'value', self.config.script.device.control_method) == 'minitouch':
                        logger.warning('minitouch click unavailable; falling back to ADB click')
                        self._minitouch_fallback_adb = True
                        self.click_adb(x, y)
                    else:
                        raise
        else:
            # A stationary down/up sequence permits dwell without dragging.
            if getattr(self, '_minitouch_fallback_adb', False):
                self.long_click_adb(x, y, dwell)
            else:
                method = self.long_click_methods.get(
                    self.config.script.device.control_method, self.long_click_adb)
                try:
                    method(x, y, dwell)
                except RequestHumanTakeover:
                    if getattr(self.config.script.device.control_method, 'value', self.config.script.device.control_method) == 'minitouch':
                        logger.warning('minitouch long_click unavailable; falling back to ADB click')
                        self._minitouch_fallback_adb = True
                        self.long_click_adb(x, y, dwell)
                    else:
                        raise
        elapsed = time.perf_counter() - start
        self._human_click_last_point = (x, y)
        logger.info(f'{self._format_action_duration(elapsed)}Click {point2str(x, y)} @ {control_name}')
        if control_check:
            after_click(self, x, y, control_name, before, exploration_retry=True)
            if _e2e_rec is not None:
                try:
                    _e2e_rec.finish_action(getattr(self, 'image', None))
                except Exception:
                    pass
        rest = session.after_click() if session is not None else None
        if rest is not None and getattr(self, '_time_critical_clicks', False):
            # Chess rounds have live deadlines; random burst rests (up to
            # tens of seconds) can skip preparation and invalidate frames.
            logger.debug(f'Skip click-session rest during timed round: {rest:.2f}s')
            rest = None
        if rest is not None:
            logger.info(f'Human click session rest: {rest:.2f}s')
            self.sleep(rest)
            self._last_verified_click_mono = 0.0
            # Deliberate inactivity must not be mistaken for a stuck game.
            clear_stuck = getattr(self, 'stuck_record_clear', None)
            if callable(clear_stuck):
                clear_stuck()
        elif control_check:
            # 标记刚完成 after_click 双帧截屏且未经历长休眠，供主循环安全复用当前最新帧
            self._last_verified_click_mono = time.monotonic()
        else:
            self._last_verified_click_mono = 0.0


    def multi_click(self, button, n, interval=(0.1, 0.2)):
        """
        也是不能用button的逻辑
        :param button:
        :param n:
        :param interval:
        :return:
        """
        if n <= 0:
            return False
        point = button.coord() if hasattr(button, 'coord') else button
        return self.click(*point, control_name=getattr(button, 'name', 'Click'))

    def long_click(self, x: int, y: int, duration=(0.5, 2), control_name='LongClick', *, before_dispatch=None) -> None:
        """

        :param control_name:
        :param x:
        :param y:
        :param duration: 单位是s
        :return:
        """
        if self.handle_control_check(control_name) is False:
            return False
        x, y = ensure_int(x, y)
        if duration is None:
            duration = 0.8
        duration = ensure_time(duration)
        before = before_click(self, x, y, control_name)
        self._invalidate_image_batch_cache()
        method = self.long_click_methods.get(
            self.config.script.device.control_method,
            self.long_click_adb)
        if before_dispatch is not None and before_dispatch((x, y)) is not True:
            raise TaskRecoveryFailed('Long-click ownership changed before physical input')
        start = time.perf_counter()
        if getattr(self, '_minitouch_fallback_adb', False):
            self.long_click_adb(x, y, duration)
        else:
            try:
                method(x, y, duration)
            except RequestHumanTakeover:
                if getattr(self.config.script.device.control_method, 'value', self.config.script.device.control_method) == 'minitouch':
                    logger.warning('minitouch long_click unavailable; falling back to ADB click')
                    self._minitouch_fallback_adb = True
                    self.long_click_adb(x, y, duration)
                else:
                    raise
        elapsed = time.perf_counter() - start
        logger.info(f'{self._format_action_duration(elapsed)}Click {point2str(x, y)} @ {control_name} {duration}')
        after_click(self, x, y, control_name, before)

    def swipe(self, p1, p2, duration=(0.1, 0.2), control_name='SWIPE', distance_check=True):
        if self.handle_control_check(control_name) is False:
            return False
        p1, p2 = ensure_int(p1, p2)
        duration = ensure_time(duration)
        method = self.config.script.device.control_method
        swipe_log = None
        if method == 'minitouch':
            swipe_log = 'Swipe %s -> %s' % (point2str(*p1), point2str(*p2))
        elif method == 'window_message':
            swipe_log = 'Swipe %s -> %s' % (point2str(*p1), point2str(*p2))
        elif method == 'uiautomator2':
            swipe_log = 'Swipe %s -> %s, %s' % (point2str(*p1), point2str(*p2), duration)
        elif method == 'scrcpy':
            swipe_log = 'Swipe %s -> %s' % (point2str(*p1), point2str(*p2))
        # elif method == 'MaaTouch':
        #     logger.info('Swipe %s -> %s' % (point2str(*p1), point2str(*p2)))
        else:
            # ADB needs to be slow, or swipe doesn't work
            duration *= 2.5
            swipe_log = 'Swipe %s -> %s, %s ' % (point2str(*p1), point2str(*p2), duration)

        if distance_check:
            if p1[0] == p2[0]:
                logger.info('Swipe x distance is 0')
                p1[0] += 1
            if p1[1] == p2[1]:
                logger.info('Swipe y distance is 0')
                p1[1] += 1

            if np.linalg.norm(np.subtract(p1, p2)) < 10:
                # Should swipe a certain distance, otherwise AL will treat it as click.
                # uiautomator2 should >= 6px, minitouch should >= 5px
                logger.info('Swipe distance < 10px, dropped')
                return

        self._invalidate_image_batch_cache()
        _e2e_rec = getattr(self, '_e2e_recorder', None)
        if _e2e_rec is not None:
            try:
                _e2e_rec.begin_action(
                    'swipe', getattr(self, 'image', None),
                    x1=p1[0], y1=p1[1], x2=p2[0], y2=p2[1],
                    control_name=str(control_name),
                )
            except Exception:
                pass
        start = time.perf_counter()
        if method == 'minitouch' and not getattr(self, '_minitouch_fallback_adb', False):
            try:
                self.swipe_minitouch(p1, p2)
            except RequestHumanTakeover:
                logger.warning('minitouch swipe unavailable; falling back to ADB swipe')
                self._minitouch_fallback_adb = True
                self.swipe_adb(p1, p2, duration=duration * 2.5)
        elif method == 'window_message':
            self.swipe_window_message(p1, p2)
        elif method == 'uiautomator2':
            self.swipe_uiautomator2(p1, p2, duration=duration)
        elif method == 'scrcpy':
            self.swipe_scrcpy(p1, p2)
        # elif method == 'MaaTouch':
        #     self.swipe_maatouch(p1, p2)
        else:
            self.swipe_adb(p1, p2, duration=duration)
        elapsed = time.perf_counter() - start
        logger.info(f'{self._format_action_duration(elapsed)}{swipe_log}')

    def swipe_vector(self, vector, box=(123, 159, 1175, 628), random_range=(0, 0, 0, 0), padding=15,
                     duration=(0.1, 0.2), whitelist_area=None, blacklist_area=None, name='SWIPE', distance_check=True):
        """Method to swipe.

        Args:
            box (tuple): Swipe in box (upper_left_x, upper_left_y, bottom_right_x, bottom_right_y).
            vector (tuple): (x, y).
            random_range (tuple): (x_min, y_min, x_max, y_max).
            padding (int):
            duration (int, float, tuple):
            whitelist_area: (list[tuple[int]]):
                A list of area that safe to click. Swipe path will end there.
            blacklist_area: (list[tuple[int]]):
                If none of the whitelist_area satisfies current vector, blacklist_area will be used.
                Delete random path that ends in any blacklist_area.
            name (str): Swipe name
            distance_check: (bool):
        """
        p1, p2 = random_rectangle_vector_opted(
            vector,
            box=box,
            random_range=random_range,
            padding=padding,
            whitelist_area=whitelist_area,
            blacklist_area=blacklist_area
        )
        self.swipe(p1, p2, duration=duration, control_name=name, distance_check=distance_check)

    def drag(self, p1, p2, segments=1, shake=(0, 15), point_random=(-10, -10, 10, 10), shake_random=(-5, -5, 5, 5),
             swipe_duration=0.25, shake_duration=0.1, name='DRAG'):
        if self.handle_control_check(name) is False:
            return False
        p1, p2 = ensure_int(p1, p2)
        drag_log = 'Drag %s -> %s' % (point2str(*p1), point2str(*p2))
        method = getattr(getattr(self.config.script, 'device', None), 'control_method', None) or self.config.script.emulator.control_method
        _e2e_rec = getattr(self, '_e2e_recorder', None)
        if _e2e_rec is not None:
            try:
                _e2e_rec.begin_action(
                    'drag', getattr(self, 'image', None),
                    x1=p1[0], y1=p1[1], x2=p2[0], y2=p2[1],
                    control_name=str(name),
                )
            except Exception:
                pass
        start = time.perf_counter()
        if method == 'minitouch' and not getattr(self, '_minitouch_fallback_adb', False):
            try:
                self.drag_minitouch(p1, p2, point_random=point_random)
            except RequestHumanTakeover:
                logger.warning('minitouch drag unavailable; falling back to ADB swipe')
                self._minitouch_fallback_adb = True
                self.swipe_adb(p1, p2, duration=ensure_time(swipe_duration * 2))
        elif method == 'uiautomator2':
            self.drag_uiautomator2(
                p1, p2, segments=segments, shake=shake, point_random=point_random, shake_random=shake_random,
                swipe_duration=swipe_duration, shake_duration=shake_duration)
        elif method == 'scrcpy':
            self.drag_scrcpy(p1, p2, point_random=point_random)
        # elif method == 'MaaTouch':
        #     self.drag_maatouch(p1, p2, point_random=point_random)
        else:
            logger.warning(f'Control method {method} does not support drag well, '
                           f'falling back to ADB swipe may cause unexpected behaviour')
            self.swipe_adb(p1, p2, duration=ensure_time(swipe_duration * 2))
            # self.click(Button(area=(), color=(), button=area_offset(point_random, p2), name=name))
        elapsed = time.perf_counter() - start
        logger.info(f'{self._format_action_duration(elapsed)}{drag_log}')
