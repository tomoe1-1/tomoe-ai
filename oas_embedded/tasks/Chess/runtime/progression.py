"""Observed star caps and the two-unit Qijiaoshan upgrade queue."""
import cv2
import numpy as np


class ChessProgressionMixin:
    def _is_qijiaoshan_strategy(self):
        strategy = self.get_lineup_strategy()
        return (strategy['key'] == 'qijiaoshan'
                or (strategy['key'] == 'game_recommended'
                    and strategy.get('display_name', '').strip() == '七角山'))

    def _progression_state(self):
        strategy = self.get_lineup_strategy()
        owner = (id(self.device), getattr(self.chess_state, 'game_number', 0),
                 strategy['key'], strategy.get('display_name'),
                 id(getattr(self.device, '_task_flow_guard', None)),
                 getattr(self.device, '_escape_generation', 0),
                 getattr(self.device, '_accepted_invitation_generation', 0))
        state = getattr(self, '_chess_progression', None)
        if not state or state['owner'] != owner:
            state = dict(owner=owner, observations={}, stars={}, chase=[], inventory={}, purchased={})
            self._chess_progression = state
        return state

    def _read_board_star(self, position):
        """Compare all three jade templates locally, including their color."""
        image = self.device.image
        if getattr(image, 'shape', ()) != (720, 1280, 3):
            return None
        x, y, w, h = self._set_jade_area(position)
        crop = image[y:y+h, x:x+w]
        scores = []
        for star, rule in enumerate(self.board_occupancy_rules, 1):
            rule.load_image()
            template = rule._image
            th, tw = template.shape[:2]
            if crop.shape[0] < th or crop.shape[1] < tw:
                continue
            _, score, _, point = cv2.minMaxLoc(cv2.matchTemplate(
                crop, template, cv2.TM_CCOEFF_NORMED))
            px, py = point
            actual = crop[py:py+th, px:px+tw]
            error = float(np.abs(actual.astype(np.int16)
                                 - template.astype(np.int16)).mean())
            scores.append((float(score), error, star))
        scores.sort(reverse=True)
        if not scores:
            return None
        score, error, star = scores[0]
        # Occupancy's loose threshold is insufficient to authorize a sale.
        if score < .90 or error > 20:
            return None
        if len(scores) > 1 and score - scores[1][0] < .04:
            return None
        return star

    def _observe_board_stars(self):
        """Use an already captured preparation frame; never capture or input."""
        state = self._progression_state()
        if (self._read_chess_mode() != '备' or self._is_boss_challenge_round()
                or self._observe_shop_visibility() is not False
                or getattr(self.device, '_handling_invitation', False)
                or getattr(self.device, '_await_recovery_frame', False)):
            return
        frame = getattr(self.device, 'image_frame_id', None)
        image = self.device.image
        if frame is None:
            return
        names = set(getattr(self, '_board_lineup_names', ()))
        positions = getattr(self, '_board_actual_positions', {})
        for name in list(state['stars']):
            if name not in names:
                state['stars'].pop(name, None)
                state['observations'].pop(name, None)
        for name in names:
            position = positions.get(name, self.shikigami_deploy_positions.get(name))
            if position is None:
                continue
            star = self._read_board_star(position)
            if (self.device.image is not image
                    or getattr(self.device, 'image_frame_id', None) != frame):
                return
            previous = state['observations'].get(name)
            confirmed = state['stars'].get(name)
            if confirmed and star is not None and confirmed != (position, star):
                state['stars'].pop(name, None)
            if star is None:
                state['observations'].pop(name, None)
                continue
            if previous and previous[:2] == (position, star) and previous[2] != frame:
                state['stars'][name] = (position, star)
            state['observations'][name] = (position, star, frame)
        # A single local template pass supplies the closed-hand snapshot used
        # by later shop plans; do not rescan it between individual purchases.
        if state.get('inventory_frame') != frame:
            inventory = {}
            for name in self.get_lineup_strategy()['shikigami']:
                board = state['observations'].get(name)
                observed = ((3 ** (board[1] - 1) if board else 0)
                            + self._progression_hand_count(name))
                # A template miss must not forget purchases and reopen the
                # duplicate budget. Merging preserves the base-card total.
                inventory[name] = max(observed, state['inventory'].get(name, 0)
                                      + state['purchased'].get(name, 0))
            if (self.device.image is image
                    and getattr(self.device, 'image_frame_id', None) == frame):
                state['inventory'] = inventory
                state['purchased'] = {}
                state['inventory_frame'] = frame
        self._refresh_three_star_chase()

    def _progression_hand_count(self, name):
        x, y, w, h = self.HAND_AREA
        crop = self.device.image[y:y+h, x:x+w]
        centers = []
        for candidate, rule in self.shikigami_hand_rules:
            if candidate != name:
                continue
            rule.load_image()
            template = rule._image
            th, tw = template.shape[:2]
            if crop.shape[0] < th or crop.shape[1] < tw:
                continue
            scores = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
            while True:
                _, score, _, point = cv2.minMaxLoc(scores)
                if not np.isfinite(score) or score < max(.90, rule.threshold):
                    break
                px, py = point
                center = (px + tw // 2, py + th // 2)
                if not any(abs(center[0]-p[0]) <= 28 and abs(center[1]-p[1]) <= 40
                           for p in centers):
                    centers.append(center)
                scores[max(0, py-40):py+41, max(0, px-28):px+29] = -1
        return len(centers)

    def _confirmed_star(self, name):
        state = self._progression_state()
        if name not in getattr(self, '_board_lineup_names', ()):
            return 0
        position = getattr(self, '_board_actual_positions', {}).get(
            name, self.shikigami_deploy_positions.get(name))
        confirmed = state['stars'].get(name)
        return confirmed[1] if confirmed and confirmed[0] == position else 0

    def _refresh_three_star_chase(self):
        state = self._progression_state()
        if not self._is_qijiaoshan_strategy():
            state['chase'] = []
            return ()
        members = self.get_lineup_strategy()['shikigami']
        owned = set(getattr(self, '_board_lineup_names', ())) & set(members)
        chase = [name for name in state['chase']
                 if name in owned and self._confirmed_star(name) < 3]
        candidates = sorted(owned - set(chase), key=lambda name: (
            -self._confirmed_star(name), members[name].get('deploy_weight', 99),
            members[name].get('position', 99), name))
        for name in candidates:
            if len(chase) >= 2:
                break
            if self._confirmed_star(name) < 3:
                chase.append(name)
        state['chase'] = chase
        return tuple(chase)

    def _chess_should_buy_name(self, name):
        star = self._confirmed_star(name)
        if star >= 3:
            return False
        if self._is_qijiaoshan_strategy() and star >= 2:
            return name in self._refresh_three_star_chase()
        return True

    def _chess_purchase_limit(self, name):
        """Budget duplicate cards across an entire same-frame shop plan."""
        if not self._chess_should_buy_name(name):
            return 0
        if not self._is_qijiaoshan_strategy():
            return None
        state = self._progression_state()
        goal = 9 if name in self._refresh_three_star_chase() else 3
        owned = state['inventory'].get(name, 3 ** (self._confirmed_star(name)-1)
                                       if self._confirmed_star(name) else 0)
        return max(0, goal - owned - state['purchased'].get(name, 0))

    def _chess_record_purchases(self, names):
        purchased = self._progression_state()['purchased']
        for name in names:
            purchased[name] = purchased.get(name, 0) + 1

    def _chess_can_sell_hand_name(self, name):
        if not name:
            return False
        if self._confirmed_star(name) == 3:
            return True
        if self._using_game_recommendations():
            # Confirmed purchases are only a partial roster. Absence from it
            # is not evidence that a system-provided card is off-lineup.
            return False
        return name not in self.shikigami_deploy_positions

