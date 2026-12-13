from __future__ import annotations

"""百鬼棋局局内页面的全局恢复与退出流程。"""

import base64
from functools import lru_cache
import time

import cv2
import numpy as np

from module.atom.click import RuleClick
from module.base.action_result import ActionStatus
from module.exception import GameStuckError, TaskRecoveryFailed
from module.device.escape_popup import battle_exit_confirm_point
from module.logger import logger
from tasks.Component.GeneralBattle.assets import GeneralBattleAssets
from tasks.Chess.assets import ChessAssets


_CHESS_RANK_PROGRESS_ANCHORS = (((394, 283, 47, 42), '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'), ((125, 478, 53, 26), 'iVBORw0KGgoAAAANSUhEUgAAADUAAAAaCAAAAAAyd0tPAAAEhElEQVQ4ER3BWWyUVRgG4Pc9519m2v7TznSZltKFHUIEERCqJICAbLK4UCMBFRcEkQu8ICJiNCURgxoCgQuRsBONYKIGy9IIIgGNE0xTpEChUKAtLS1IN2Y9n63Pw1KAYsQe+lLzpZp/aSlAEWJnBRWaSQ0qEtRQJh4zKSfDIsgSCGkMc2ctih8/2mhp9KL4vJBCk4ZSpHlEn6uUicdMyvEsQlhCCEVSVsHsuZFv67SGYsrADQU1m0hFleyMiuXz/KmuLmOlZTjQYDEgpEhKBSd1XGyjFogBrMws12mG0oaJNmfw9bgvwI4eUa7nOQSLAREAhk5SJw0IuDl5ra3iT8t8ICloK3HfW9paW28Y9Y9ouasyAj7N/hBA4ATz81vaH7gB2/XnDBl0tbqpvTOERzHj+tFhLVtYfeAfI7lLU5Gb95zsAAsFaa7jyx09aVxt5dmi8blFecmehzkm8kskTXX54wnLZ6Khr0Zu/jGp1JhNycojDTl57AeWPTZoYKi5bn57xZ+PP106JvphTfSd8kvb6rPvJ5+tu0GAqWlv7D0RsB7433zF3nAilM9CQcmCoqvnu5bP/fRcm1gTP25aHpV103/e6ubcDqw9Xp0n9U5cj73d6jM99FeM2lwVCrNQYHt2zH7q/ZN/zGg5Vjdl/Xc7k07F8EOHvUT34skHqqf330Z/j5uESghYOuPc5VAOCwEB0stWFm0YVlZ1NDW/fEPEFHzk7T2T1pW5BTsi86bui7iOWOaR179GdG6n5HjsJ0KmTXh5PLaPrT7VMGxJ8YqHGL2mY/clZZ5/r3bH3xPLY1tbbDct3lky8+LvRvmyPIcFAANl8/rfmvxb+NCZjllLrnwCzHyrdldrSi+bcOGnG+F5i07+cEvbJjb41ewvbkp20FIsAIsnzAyevvbZ4UFtlXefm7izEni9vOobg+jo3Ds3u/XIlaMqz9ff6zalS1/4fl9LVtBSLKA3e4Zz6ljR9tWj5/7VPf7+xrvAuukH96RntsdArYwzdtXQG5HLbbGcKXNiXx7ryg4oFnBAmV1dK+O2rKpdHBwZOrzfo6oYsOtIVr/4HSpLx3ucUStKM91UQrlE8/pIetBiAYUA/GWb1lzwVk87u61rdsCb0/51VXY+6zQAScaRPvuZER4JSOrzqmiaxXwQvbKmrl/b8Pbkuv2/2sM3Frpndl/Iy8YV9CJNUiwrPZzrWdH7d9ritquYjz7s9+Jr6wNPdp+OdNM35N2xRw/eLMjEFfQiIZIytLSGpBLGciwwH31YumThB/V2rL0LgD1wwvWaeJEPV9CHpAgAA5AKSgsYBggi8MSCPZfjQlAA5Ma6/UUWruN/JAAlFABKs08YIEBkjLj2UIQgIBToYFixASBA9KIikEhB+20NzTAAAgQh6CMECDsUUmgECYJQQq2QiCfFzvArrRgGCAgU+gggIAgnK0Q2KhCkBoVKIRYVWJ5PaYthgBCAAAEBBKTAzcwmG7VRIDUoVFpiUYHtuRpkGCAEIEBAIAJS4GYFyWYlCqCGEiqFWFTgZLga+A86INGvgMAt8wAAAABJRU5ErkJggg=='), ((639, 477, 54, 28), 'iVBORw0KGgoAAAANSUhEUgAAADYAAAAcCAAAAAAPGRNRAAAFJklEQVQ4ER3BaUycdR4H8O/3/zwz0xmgXENhplAKpbRQjh0FeyxQCxbbLrWipR4vVKzbda2SrPGNvjDRZLOJrvtik202aWJMjOLRbbe2adX17GFQsFbaytEChZaBKQzDNczBPP/fjn4+PEgA4Vvj6/ZPDFyd8+30asIEaJFUFAFoIElDAEUISAHbBUQiMODc9oj57WeupjITSaQmFUS0kKErusRj1xSCAKkEfAogJT4+klr7h+tnbI2VCnNDkynrPYoEtGgGzg5LarFvjXH7cmx1RYYNCsKnBQTU/LVQall0zLHJG16cnV6wry70rPIAorX0v50oHTa9vrTL/Yl0b8nGPDs1n0Z0ORFfDk8vOJapbWmOyBJX5QWCDrenZkNgdCnPc/OoalvuH8pIGZPqiYmMouryNGF7KBSJR2Nw5+dO3ZlyZNmdrkxv7sR1f2Dp7of+dyWypsLx1djuff7jfQbNlsyBoUDBTp/wicshl8vpyircWD32ZU9etdubGZpf9Dp/+bK/dOsxicRySuI/uzqq3v08J/eXtX9x9pwO7GgFH7+QqCwvyF0xHWycePtKUVVBTfzNG7EDe4bemW+8cmvbzVHDNB3B6ge+6K4t+yDW0uo6cnHHI+STXWH3vd6RS9Entxzpm43pqpcmX43imfqv3y1o6Exp7+rNVbfW3l5aH0SJ+X1CPVf5Xve9beTBub4FKO3a8uypgebZzwdrXzhxImF7Yf2p8xUTo62+01friv/tvPvHqLhtdxJAet3AdNNe8KCO+P1Lzpr2jLc2VFz4Bk173hjQqw6lnxgs7E15Vb//0/bGTy55NyXc4d65wl7QFV+320cewuJQwKh5YJ3xcWl391RJa97LEZQ9sXRs3hzf9/Bw57XyFufRYF7Z7wJfWzuHz1up67ZUp4J/nPIHHbWNaYPNl9I/7Zqvf6j/CFC/f+TDFeGZByv6z/nT69t6P7mdnbPkz3i44OjQyl1bMgTcPzibX3OPefH2K/8tts5P1lW+/x3Quqers8D5c1FGMCjIadt86fKNybCVt3fvhc65bdvzATYMp9TX6J4f8v76uqdpOLYp+K8QcGjr2eNVWy/MxW3Z2dODRW2Vwetjc8tp1Zvjxz7j7u0m2DDi3mSO3ETZa68P7Fi9wXXmTJYy/uQ9fq720Tv+8Ir8rIGz/oJ9xdkuJGgjZv750/a9meCBaxEL0Gb1y3+76j7g63kvXOdJ2zzzUV99CxQoiPSdmlS1d61NMwyItdzZ42vxkM/GAwuCxcWth//ub/MNnew2Cl5cY+/+T6j594AiicT4yavLlj0rO8WMzU0umS27neCfaQFTI9au/f9I3zDb1WfByG6vOXfSua8cUEIFSGzkh2tTCRIQndHQ4AH4HJLGbzgevP+tfrEinrrsU2PpVVND5Y/lCKkNCiHxaGQhtBDV9pSclStdBoSHBcDsyGTxrtM3zdWlG4vsYxd7kFi5o9kEAQIEIBARwDApAAQ8DAgToRsz+QE2luZk2mn5h0eXCys9GgQUfiWEiIZSJgQEhM8DIpSZ0Sgr78sFQCA+ZWWmUwME8RuBCEFDUQMUYQdgCe0IZ7LCbUKgRAASSVQQUQIIkqhAwtJQ0OwALKHDsDWBEGqCIgSRpAjRhgCaAJRCUkJAgB2AJXQY5n0gBEmEEEpDkaBoCJSmUJQCCEsgUOwALFF2w9wJUDQBEIChmQSIFkBpitJKgYAIhGQHoIU202xGkghAJBlCEoAklJCahFYKJAS/+j87ElTXGs/NggAAAABJRU5ErkJggg=='))

@lru_cache(maxsize=8)
def _rank_progress_template(encoded):
    return cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_GRAYSCALE)

def _rank_progress_image_visible(image):
    if getattr(image, 'shape', ()) != (720, 1280, 3):
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    for (x, y, width, height), encoded in _CHESS_RANK_PROGRESS_ANCHORS:
        template = _rank_progress_template(encoded)
        crop = gray[max(0,y-5):min(720,y+height+5), max(0,x-5):min(1280,x+width+5)]
        _, score, _, point = cv2.minMaxLoc(cv2.matchTemplate(
            crop, template, cv2.TM_CCOEFF_NORMED))
        if score < .96:
            return False
        px, py = point
        patch = crop[py:py+height, px:px+width]
        if float(np.abs(patch.astype(np.int16)-template.astype(np.int16)).mean()) > 12:
            return False
    return True


def native_chess_rank_progress_visible(task):
    """Pure local GameUi matcher predicate; never reads OCR or sends input."""
    return _rank_progress_image_visible(getattr(getattr(task, "device", None), "image", None))

class ChessBattleNavigationMixin:
    """让所有继承 GameUi 的任务都能退出遗留的百鬼棋局。"""

    CHESS_EXIT_TIMEOUT = 60.0
    CHESS_EXIT_SCREENSHOT_INTERVAL = 0.35

    def _chess_rank_progress_visible(self) -> bool:
        return native_chess_rank_progress_visible(self)

    def _chess_result_scope(self):
        device = self.device
        return (device, getattr(device, '_escape_generation', 0),
                getattr(device, '_accepted_invitation_generation', 0),
                getattr(getattr(self, 'chess_state', None), 'game_number', None))

    def _chess_result_scope_valid(self, scope, frame=None, image=None):
        current = self._chess_result_scope()
        return (current[0] is scope[0] and current[1:] == scope[1:]
                and not getattr(self.device, '_handling_invitation', False)
                and not getattr(self.device, '_await_recovery_frame', False)
                and getattr(self.device.image, 'shape', ()) == (720, 1280, 3)
                and (frame is None or getattr(self.device, 'image_frame_id', None) == frame)
                and (image is None or self.device.image is image))

    def _chess_rank_progress_successor(self):
        """An absent progress anchor alone never proves the page advanced."""
        for label, marker in (
            ('reward', ChessAssets.I_REWARD_CHESS), ('share', ChessAssets.I_SHARE),
            ('rank-button', self.I_CHESS_RANK_GOTO_LOBBY), ('rank', self.I_CHECK_CHESS_RANK),
            ('result-button', self.I_CHESS_EXIT_TO_LOBBY),
            ('result-button-2', self.I_CHESS_EXIT_TO_LOBBY_2), ('lobby', self.I_CHECK_CHESS),
        ):
            if self.appear(marker):
                return label
        return None

    def _observe_chess_rank_progress_departure(self, pending) -> bool:
        scope = pending['scope']
        if pending['receipt_deadline'] is None:
            # Device post-click verification/human rest may already have used
            # the source TTL. This fixed read-only window never renews input.
            pending['receipt_deadline'] = min(pending['outer_deadline'], time.monotonic()+12)
        deadline = pending['receipt_deadline']
        used = {getattr(self.device, 'image_frame_id', None)}
        previous, count = None, 0
        for _ in range(48):
            if time.monotonic() >= deadline:
                break
            self.screenshot()
            frame, image = getattr(self.device, 'image_frame_id', None), self.device.image
            if not self._chess_result_scope_valid(scope, frame, image):
                raise GameStuckError('Chess rank progress ownership changed with unresolved input')
            if frame is None or frame in used:
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue
            used.add(frame)
            stage = None if self._chess_rank_progress_visible() else self._chess_rank_progress_successor()
            if (not self._chess_result_scope_valid(scope, frame, image)
                    or time.monotonic() >= deadline):
                break
            count = count + 1 if stage is not None and stage == previous else (1 if stage else 0)
            previous = stage
            if count >= 2:
                if getattr(self, '_chess_rank_progress_pending', None) is not pending:
                    raise GameStuckError('Chess rank progress pending changed during observation')
                self._chess_rank_progress_pending = None
                self._chess_share_advancing = False
                logger.info(f'Chess rank progress advanced to {stage} in two fresh frames')
                return True
            time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
        raise GameStuckError('Chess rank progress single input remains unconfirmed; do not replay')

    def _continue_chess_rank_progress(self, deadline=None) -> bool:
        scope = self._chess_result_scope()
        pending = getattr(self, '_chess_rank_progress_pending', None)
        if pending:
            if not self._chess_result_scope_valid(pending['scope']):
                raise GameStuckError('Chess rank progress unresolved input belongs to an earlier context')
            if pending['sent']:
                return self._observe_chess_rank_progress_departure(pending)
        limit = min(time.monotonic()+10, deadline if deadline is not None else float('inf'))
        if pending:
            limit = min(limit, pending['input_deadline'])
        used = {getattr(self.device, 'image_frame_id', None)}
        confirmed = 0
        for _ in range(12):
            if time.monotonic() >= limit:
                return False
            self.screenshot()
            frame, image = getattr(self.device, 'image_frame_id', None), self.device.image
            if not self._chess_result_scope_valid(scope, frame, image):
                return False
            if frame is None or frame in used:
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue
            used.add(frame)
            if not self._chess_rank_progress_visible() or not self._chess_result_scope_valid(scope, frame, image):
                return False
            confirmed += 1
            if confirmed >= 2:
                break
        else:
            return False
        if pending is None:
            pending = dict(scope=scope, input_deadline=limit, receipt_deadline=None,
                           outer_deadline=deadline if deadline is not None else time.monotonic()+30,
                           sent=False)
            self._chess_rank_progress_pending = pending
        control = RuleClick(roi_front=(575,575,24,20), roi_back=(575,575,24,20),
                            name='CHESS_RANK_PROGRESS_CONTINUE')
        rejected = False
        def guard(point):
            nonlocal rejected
            previous = getattr(self.device, 'image_frame_id', None)
            self.screenshot()
            frame, image = getattr(self.device, 'image_frame_id', None), self.device.image
            allowed = (time.monotonic() < pending['input_deadline']
                and getattr(self, '_chess_rank_progress_pending', None) is pending
                and frame is not None and frame != previous
                and 575 <= point[0] <= 599 and 575 <= point[1] <= 595
                and self._chess_result_scope_valid(scope, frame, image)
                and self._chess_rank_progress_visible()
                and self._chess_result_scope_valid(scope, frame, image)
                and time.monotonic() < pending['input_deadline'])
            rejected = allowed is not True
            return allowed
        pending['sent'] = True  # Unknown backend outcomes retain the one-input fence.
        try:
            result = self.click_result(control, before_dispatch=guard)
            if rejected or getattr(result, 'status', None) is ActionStatus.BLOCKED:
                pending['sent'] = False
                if getattr(self, '_chess_rank_progress_pending', None) is pending:
                    self._chess_rank_progress_pending = None
                return False
        except Exception:
            if rejected:
                pending['sent'] = False
                if getattr(self, '_chess_rank_progress_pending', None) is pending:
                    self._chess_rank_progress_pending = None
                return False
            logger.warning('Chess rank progress input outcome unknown; observation only')
        return self._observe_chess_rank_progress_departure(pending)

    def _advance_chess_result_stage(self, deadline=None) -> bool:
        """优先处理奖励和分享阶段，避免背景被识别成大厅。"""
        if (getattr(self, '_chess_rank_progress_pending', None)
                or self._chess_rank_progress_visible()):
            self._chess_share_advancing = False
            self._continue_chess_rank_progress(deadline=deadline)
            return True
        if self.appear(ChessAssets.I_REWARD_CHESS):
            self._chess_share_advancing = False
            from tasks.GameUi.default_pages import random_click
            self.click(random_click(), interval=1.5)
            return True
        share_visible = self.appear(ChessAssets.I_SHARE)
        self._chess_share_advancing = bool(share_visible)
        if share_visible:
            # A remembered share page cannot authorize input on an unknown page.
            from tasks.GameUi.default_pages import random_click
            self.click(random_click(), interval=1.5)
            return True
        return False

    def chess_result_page_visible(self) -> bool:
        """检测百鬼棋局任一结算、分享或排名页面。"""
        return (
            self._chess_rank_progress_visible()
            or self.appear(self.I_CHESS_EXIT_TO_LOBBY)
            or self.appear(self.I_CHESS_EXIT_TO_LOBBY_2)
            or self.appear(ChessAssets.I_REWARD_CHESS)
            or self.appear(ChessAssets.I_SHARE)
            or self.appear(self.I_CHECK_CHESS_RANK)
            or self.appear(self.I_CHESS_RANK_GOTO_LOBBY)
        )

    def chess_result_flow_visible(self) -> bool:
        """检测百鬼棋局大厅或任一结算页面。"""
        return (
            self.appear(self.I_CHECK_CHESS)
            or self.chess_result_page_visible()
        )

    def return_to_chess_lobby(self) -> bool:
        """完成返回按钮、分享页与排名页流程，最终回到棋局大厅。"""
        logger.debug('Global Chess result flow: return to lobby')
        self._chess_share_advancing = False
        deadline = time.monotonic() + self.CHESS_EXIT_TIMEOUT
        share_seen = False
        exit_clicked = False
        safe_clicks = 0
        rank_recovery_started = False
        next_rank_safe_click_at = 0.0
        lobby_frames = set()
        scope = self._chess_result_scope()

        while time.monotonic() < deadline:
            self.device.stuck_record_clear()
            self.screenshot()

            if self._advance_chess_result_stage(deadline=deadline):
                exit_clicked = True
                share_seen = True
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue

            rank_page = self.appear(self.I_CHECK_CHESS_RANK)
            rank_button = self.appear(self.I_CHESS_RANK_GOTO_LOBBY)
            if rank_page or rank_button:
                rank_recovery_started = True
                if rank_button:
                    self.appear_then_click(
                        self.I_CHESS_RANK_GOTO_LOBBY,
                        interval=1.5,
                    )
                elif time.monotonic() >= next_rank_safe_click_at:
                    # 部分结算只显示“点击空白处继续”，没有返回大厅按钮。
                    logger.info(
                        'Global Chess result flow: advance rank page with '
                        'safe click'
                    )
                    self.click(GeneralBattleAssets.C_RANDOM_LEFT)
                    safe_clicks += 1
                    next_rank_safe_click_at = time.monotonic() + 1.5
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue

            frame, image = getattr(self.device, 'image_frame_id', None), self.device.image
            lobby = (self.appear(self.I_CHECK_CHESS)
                and not self.appear(self.I_CHESS_EXIT_TO_LOBBY)
                and not self.appear(self.I_CHESS_EXIT_TO_LOBBY_2))
            if not self._chess_result_scope_valid(scope, frame, image):
                raise GameStuckError('Chess result flow ownership or source frame changed')
            if lobby:
                if frame is not None:
                    lobby_frames.add(frame)
                if len(lobby_frames) >= 2:
                    logger.debug('Global Chess result flow: lobby confirmed in two fresh frames')
                    return True
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue
            lobby_frames.clear()

            if not exit_clicked:
                if self.appear(self.I_CHESS_EXIT_TO_LOBBY):
                    self.appear_then_click(
                        self.I_CHESS_EXIT_TO_LOBBY,
                        interval=1.5,
                    )
                    exit_clicked = True
                    time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                    continue
                if self.appear(self.I_CHESS_EXIT_TO_LOBBY_2):
                    self.appear_then_click(
                        self.I_CHESS_EXIT_TO_LOBBY_2,
                        interval=1.5,
                    )
                    exit_clicked = True
                    time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                    continue
                if self.appear(ChessAssets.I_SHARE):
                    exit_clicked = True
                    share_seen = True
                    if time.monotonic() >= next_rank_safe_click_at:
                        # 阶段二结算页（「第X名 — 点击空白处继续」，仅有右下角分享键而无返回大厅键）：安全点击空白处推进至积分榜
                        logger.info(
                            'Global Chess result flow: advance share rank banner with safe click'
                        )
                        self.click(GeneralBattleAssets.C_RANDOM_LEFT)
                        safe_clicks += 1
                        next_rank_safe_click_at = time.monotonic() + 1.5
                    time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                    continue
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue

            if not share_seen and self.appear(ChessAssets.I_SHARE):
                share_seen = True

            if not share_seen:
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue

            if self.appear(ChessAssets.I_SHARE) and time.monotonic() >= next_rank_safe_click_at:
                logger.info(
                    'Global Chess result flow: share rank banner still visible; safe click to advance'
                )
                self.click(GeneralBattleAssets.C_RANDOM_LEFT)
                safe_clicks += 1
                next_rank_safe_click_at = time.monotonic() + 1.5
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue

            # No remembered share page or missing return template authorizes
            # input on an unidentified transition. Wait within the same budget.
            time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)

        raise GameStuckError('Global Chess: failed to return to lobby after result')

    def exit_chess_battle(self, return_to_lobby: bool = True) -> bool:
        """主动退出当前百鬼棋局，可选择停在结算流程。"""
        logger.warning('Global Chess page handler: exit interrupted battle')
        deadline = time.monotonic() + self.CHESS_EXIT_TIMEOUT
        next_exit_click_at = 0.0
        next_confirm_click_at = 0.0
        dialog_seen = False
        confirm_clicked = False
        native_declined = False

        while time.monotonic() < deadline:
            self.device.stuck_record_clear()
            self.screenshot()

            # Gate the strict native exit on a fully steady modal: anchor count
            # >= 1 also hits mid-animation frames right after the exit click,
            # when two-frame ownership checks still fail and abort the whole
            # leave attempt. Animation frames must fall through to the flex
            # dialog loop below instead.
            from tasks.GameUi.chess_exit_native import native_exit_anchor_count, native_exit_visible, confirm_native_exit
            if native_exit_visible(self.device.image) and not native_declined:
                try:
                    return confirm_native_exit(self, deadline=deadline, return_to_lobby=return_to_lobby)
                except TaskRecoveryFailed as e:
                    logger.warning(
                        'Global Chess page handler: native leave declined, '
                        f'fallback to dialog loop ({e})'
                    )
                    # Retry every frame would loop native-decline forever in
                    # navigation context; hand the dialog to the flexible
                    # loop below and never re-enter the native path here.
                    native_declined = True
                    dialog_seen = True
                    next_confirm_click_at = 0.0
                    continue

            # 弹窗位置/配色随场景略有偏移时固定 ROI 会漏检，用整帧模板补一刀。
            confirm_point = battle_exit_confirm_point(self.device.image)
            confirm_visible = self.appear(self.I_CHESS_EXIT_CONFIRM) or confirm_point is not None
            cancel_visible = self.appear(self.I_CHESS_EXIT_CANCEL)
            if confirm_visible or cancel_visible:
                dialog_seen = True

            if dialog_seen and confirm_clicked and not confirm_visible:
                logger.debug('Global Chess page handler: exit confirmed')
                if return_to_lobby:
                    return self.return_to_chess_lobby()
                return True

            now = time.monotonic()
            if dialog_seen:
                if confirm_visible and now >= next_confirm_click_at:
                    if confirm_point is not None:
                        self.device.click(*confirm_point, control_name='CHESS_EXIT_BATTLE_CONFIRM')
                    else:
                        self.click(self.I_CHESS_EXIT_CONFIRM)
                    confirm_clicked = True
                    next_confirm_click_at = now + 2.0
                time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)
                continue

            if now >= next_exit_click_at:
                if self.appear(self.I_CHESS_EXIT):
                    self.click(self.I_CHESS_EXIT)
                next_exit_click_at = now + 2.0
            time.sleep(self.CHESS_EXIT_SCREENSHOT_INTERVAL)

        logger.warning(
            'Global Chess page handler timed out: '
            f'dialog_seen={dialog_seen}, confirm_clicked={confirm_clicked}'
        )
        return False


def handle_chess_battle_page(task) -> bool:
    """GameUi 页面边动作：退出棋局战斗并返回棋局大厅。"""
    return task.exit_chess_battle()


def handle_chess_result_page(task) -> bool:
    """GameUi 页面边动作：完成遗留结算并返回棋局大厅。"""
    return task.return_to_chess_lobby()
