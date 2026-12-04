"""Opt-in game recommendations and positively observed opening realm state."""
import time
import base64

import cv2
import numpy as np

from module.atom.click import RuleClick
from module.atom.ocr import RuleOcr
from module.base.action_result import ActionStatus
from module.exception import GameStuckError, TaskRecoveryFailed
from module.logger import logger
from tasks.Chess.strategy.shikigami_catalog import SHIKIGAMI_BY_ROMAJI, build_lineup_shikigami


class ChessRecommendedMixin:
    _RECOMMENDED_BADGE_PNG = 'iVBORw0KGgoAAAANSUhEUgAAABsAAAAbCAAAAACov6uJAAACxklEQVQoFQXBbU9TZxgA4Pt+zjk9fQ44WqBQDlgQAmXDSAaYiBpxZlkWpyRGJr6ONyXrwvZp2Zd90D/ifyBa3xB72sr0A0PnDCglUYHMykswLbQ9Pc85z73rwtPNfU+iGkhXKkwtEwkPFI2ExmgdB5t64+McEADc7d2I7mxtaq2GrTNK4/mW7vtjHABRbqdWz0XUv9PUHzY5SguP9/Tduc4BUeYWp7fOnah49DjH9482KpTAgUM9d28YAGz72cxn2TeUn10U/o6JaqAEnm07dHfSAGClxdnV3T+qE05LsKo6qAAl8JLZFZ80AJCK6y8+mNl1CHSeMlUAaeFEoCs+aQBgKbv88pNXcEDpGmpVAaSFU/6v7t3gCLizkM6WvmgLckf/ul0DkEmc0g8+/okDsMJSYpH1mFIt52q/qWFAFv5idL/6TgcgL5ua6+hdyVaWtw+cb1CALBxt6v7npE5Uzq/8VfyRz/0XlO7hXgOALJxsa50d8ku3tPz048C3eiE+X3s0qtI+jkn8LdL46Ar3RNaaM84MsI1Xz3cb+Gb+hyNVKfw11Dpz1fDEs5m18EXfvY1yyVPQpWODZgrHw50Pxgzv/cMtbW/Yd/tTPeSCfTWVZoPPwlGzc/oah0QmDG+G978rVSzNBwZbuE8BC38OdUxfZrnUvgMrb0ebhXRnEubliIIupjEWisYvsMx6c3A+M9Ek8mvJ11+OhBgIlsZYfceT7yv/ZdXyZWakrry88Bb6zxgKEiQxVh9N9Ic+alohs3ma7NdLu+1Hm32oEqYwVh+12iMoyNsDc8uWm2o4oBsaSW0OY3XRZLAxUOFJ8PyFkieYykiptd2qBfzdx9/ZoJDtAAP0iBCQUPNAKeKfwAUEgopdKApVD7iu83lHANSE/AxvCgYO6FTccxBUH5Es2xKJcwXxlpDCyzvCLntMIgIgABIgIf4P5CVCURd1EnsAAAAASUVORK5CYII='
    _REALM_VOTE_HEADER_PNG = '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'
    REALM_NAMES = ('铃鹿山', '善见城', '香行域')

    def _configure_game_recommendations(self, config):
        mode = getattr(config, 'lineup_mode', '原策略')
        self._game_recommended_mode = getattr(mode, 'value', mode) == '游戏推荐'
        name = str(getattr(config, 'recommended_lineup_name', '') or '').strip()
        strategy = super().get_lineup_strategy()
        self._recommended_lineup_name = name or strategy['display_name']
        self._recommended_target_level = max(1, len(strategy['shikigami']))
        vote = getattr(config, 'realm_vote', '自动')
        self._realm_vote_preference = getattr(vote, 'value', vote)

    def _reset_game_recommendations(self):
        self._recommended_members = {}
        self._recommended_applied_game = None
        self._recommended_ui_pending = set()
        self._chess_realm_confirmed = None
        self._chess_realm_interest = None
        self._chess_realm_observation = None
        self._chess_realm_owner = None
        self._recommendation_clear_caches()

    def _using_game_recommendations(self):
        return bool(getattr(self, '_game_recommended_mode', False))

    def _recommendation_clear_caches(self):
        for key in ('lineup_shikigami_hand_rules', 'shikigami_shop_rules',
                    'hakuzosu_protect_rule', '_chess_feature_ocr_cache'):
            self.__dict__.pop(key, None)

    def get_lineup_strategy(self, lineup_key=None):
        if lineup_key is not None or not self._using_game_recommendations():
            return super().get_lineup_strategy(lineup_key)
        return dict(key='game_recommended', display_name=getattr(self, '_recommended_lineup_name', ''),
                    shikigami=dict(getattr(self, '_recommended_members', {})),
                    hakuzosu_protect_position=None, arakawa_goldfish_position=None)

    def _lineup_final_level(self):
        if self._using_game_recommendations():
            if getattr(self, '_recommended_lineup_name', '').strip() == '七角山':
                return 7
            return max(getattr(self, '_recommended_target_level', 8),
                       len(getattr(self, '_recommended_members', {})))
        return super()._lineup_final_level()

    def _register_recommended_purchase(self, name):
        if not self._using_game_recommendations() or name not in SHIKIGAMI_BY_ROMAJI:
            return
        members = getattr(self, '_recommended_members', {})
        if name in members:
            return
        # Stable positions survive disappearance from the next shop. Only real
        # confirmed purchases enter this set, never a scan or uncertain input.
        occupied = {int(v['position']) for v in members.values()}
        position = next((i for i in range(1, 13) if i not in occupied), None)
        if position is None:
            raise GameStuckError('Chess recommended lineup exceeded 12 distinct units')
        members.update(build_lineup_shikigami({name: (1, position, ())}))
        self._recommended_members = members
        self._recommendation_clear_caches()

    def _feature_owner(self):
        device = self.device
        return (device, getattr(getattr(self, 'chess_state', None), 'game_number', 0),
                getattr(device, '_escape_generation', 0),
                getattr(device, '_accepted_invitation_generation', 0))

    def _feature_owner_valid(self, owner):
        current = self._feature_owner()
        return (current[0] is owner[0] and current[1:] == owner[1:]
                and getattr(self.device.image, 'shape', ()) == (720, 1280, 3)
                and not getattr(self.device, '_handling_invitation', False)
                and not getattr(self.device, '_await_recovery_frame', False))

    def _feature_text_boxes(self):
        """One full-screen OCR per actual frame, using native 1280x720 boxes."""
        device = self.device
        key = (id(device), getattr(device, 'image_frame_id', None), id(device.image))
        cached = getattr(self, '_chess_feature_ocr_cache', None)
        if key[1] is not None and cached and cached[0] == key:
            return cached[1]
        if getattr(device.image, 'shape', ()) != (720, 1280, 3):
            return ()
        rule = getattr(self, '_chess_feature_ocr_rule', None)
        if rule is None:
            rule = RuleOcr(roi=(0, 0, 1280, 720), area=(0, 0, 1280, 720),
                mode='Full', method='Default', keyword='', name='chess_game_recommendations')
            self._chess_feature_ocr_rule = rule
        result = []
        for item in rule.detect_and_ocr(device.image):
            if float(item.score) < .8:
                continue
            text = ''.join(str(item.ocr_text).split())
            points = item.box
            xs, ys = [int(p[0]) for p in points], [int(p[1]) for p in points]
            result.append((text, (min(xs), min(ys), max(xs), max(ys))))
        value = tuple(result)
        if key != (id(self.device), getattr(self.device, 'image_frame_id', None), id(self.device.image)):
            return ()
        self._chess_feature_ocr_cache = (key, value)
        return value

    @staticmethod
    def _box_center(box):
        return ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)

    _RECOMMENDED_BADGE_VARIANTS = ('iVBORw0KGgoAAAANSUhEUgAAABsAAAAbCAAAAACov6uJAAACsElEQVQoFQ3BW09TWRgG4Pfbu7Sl0NIWQmPQKqNmxkSUBE+JI0aK7oPYYoQhejk/YS7H4K2JP2DuuJlMMkHjhRcSo2OieIga0yhGRZRWmBChHDZ0TVcP7LU+53loKFOe+5EJBAaIUWOEAvDrEo/IsYWXA0BAec3YA/m11L2T/TDUODm28HIACGrmWWQ0ir/yPYdSO0yoa+TYwssCMBrLD6eTY0fljXk/0j/aAj1Oji28LABj7vY7He8f/eeuQPvAEKDHybHFRg6AsfX4xXL3b/9OnO6Kx6MBgH8nxxZeDgBpOftmM/LRa207e6IVgLpKji28HABaL87MbqoKYF4cjANQ18ixhZcFYBTuz5QpdbC5eW3XoRQA/Qc5tvCyAIy159PfUn2xreiqPHw8DOgX5FrCywLw+cNU6diuhzJd0IOZCKAL5FpiIwfmyvqzD/vPrt5r7F9Mn0oD4HlyLeENs/LL0087L/Rw5fpC5mTcN9vCqkiuJbxhVv77mwuHh36SC/knsY7KcseVXlUk1xLeMCt/Il85ferzHVY+EXTHuawukGsJb5gbr2/9sNQ98OVP48DK5pGeWCIV1QVyLVFyUJ+gvlfxbHCJYpOzmYFkkwmeJ9eqlDKydPtCYKprpNVnvv5lLNMMaBTJteRapvxms9+7k/4lWKu+n/R+PWOCNRXJteRKZvvl7pbyVFeuqfr2wdLeiwdBABfJteTiz5HFBK3ndx711f2PoeyBMMFgzJNryU+9XboWrDXaQtVIdW53sskIkOZgns4Pypl0OtEqg75pylq9EQJUtK3Cqb/pUkdthckAiA2D69+kSdwUTzCjQSPxWDCaSkLKCoeaW7Z8+XXVTCQ72zVoLGCSEQ7C3/bZ1NUNUwmx70Q7cV3SZc2K8T/WoP8WZRiSRi4F62p7+zvZbVPRNWZYrgAAAABJRU5ErkJggg==', 'iVBORw0KGgoAAAANSUhEUgAAABsAAAAbCAAAAACov6uJAAACq0lEQVQoFQ3Ba0sUURwH4N//7M7i7urkrtVqSpk10wvtsg4kQXQhurw4vSiRKBJCjCJoN0GoLxF9htDeZDkVkZXZxcoKupFaCpqoWeNWbtje5nZOPQ8d1rb0tUgCARIg6fgIhpjvFPxR4pphpgEQYFu5TUH7x/dIY7AQIdFDXDPMNACCsAYWOhOBp0PhffF6BeIacc0wUwCYl/1wPX9yl9I3VFLqu1WSvcQ1w0wBIGvonkDLibmBKQo3ngdkL3HN6E8DoNLYg7n8FbtfbVpRWRkCZC9xzTDTAEjaC69nV01lAupWXgVA9BDXDDMNgHLznz/8FAUfbFt7DQDRS1wzzBQAlhl5knXijbFIQTEaAIg7xDXDTAGg/Ojgl7KdVSWluJTgUUB+Iq43mykAvrAePd9uvLLi+UxTuwpIi7je3J+GlKU/n4eV08XBTLUj9m4GIC3ietLsgu/lRx9nj+6B2/Oy4dBaV8TCWCSuJ80u+N7s/ZHVrTvd+bGR5TVsPtexI7xIXE+aXfC9wYeZdaf+Xs0JTzII2nckbhHXk2YX/Im7hfJfne7l/Dr/V80eVa2uZBZxPXnzDOTduQ3ux7OJGS/6+kXdiZqgAmkR15tvdRSzj2o3vJ/sjruQfYNNp1VAIENcN2532GOWXj48fVEtlaYHxnecYwSfLRLXjdsnlXfhmPN26kJEjj+bUPcflERSZojrRj9f9U0J5SZ/t5XCzz7aLbujDEzCIq4bN7avZw6JorJ6qcKdjSTCLMikCM7Q4Y3JG2vrq1QPzIvk7aIbYBDB2mURe0Ot0fKvIgACAUHhZ5YlAyqqIeBRW9lKJZyoUuxC3gmVxXJ2wVpw4pWJlQFJxyhEKAsx3/X8ACtlhSwsRw7UEewiHZfSF/hPSkGY/htgtrf1UtR2fOcfJsRDzqOS7AMAAAAASUVORK5CYII=')

    def _recommended_badge_visible(self, slot_index):
        """Native observed badge variants; each keeps .92 correlation / 20 MAE."""
        image = self.device.image
        if getattr(image, 'shape', ()) != (720, 1280, 3):
            return False
        templates = getattr(self, '_recommended_badge_templates', None)
        if templates is None:
            templates = tuple(cv2.imdecode(np.frombuffer(base64.b64decode(value),
                np.uint8), cv2.IMREAD_GRAYSCALE) for value in
                (self._RECOMMENDED_BADGE_PNG,) + self._RECOMMENDED_BADGE_VARIANTS)
            self._recommended_badge_templates = templates
        x, y, width, _ = getattr(self, f'C_SHIKIGAMI_{slot_index}').roi_back
        crop = image[max(0, y-5):min(720, y+50),
                     max(0, x+width-58):min(1280, x+width+1)]
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        for template in templates:
            if crop.shape[0] < template.shape[0] or crop.shape[1] < template.shape[1]:
                continue
            scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, point = cv2.minMaxLoc(scores)
            if score < .92:
                continue
            sx, sy = point
            actual = gray[sy:sy+template.shape[0], sx:sx+template.shape[1]]
            if float(np.abs(actual.astype(np.int16)-template.astype(np.int16)).mean()) <= 20:
                return True
        return False

    def _recommended_purchase_authorized(self, slot, rule, name, owner, context, gold, expected_price=None):
        def reject(reason):
            logger.info(f'Chess recommended purchase guard: slot={slot}, name={name}, rejected={reason}')
            return False
        if (callable(getattr(self, '_experience_burst_unresolved', None))
                and self._experience_burst_unresolved()):
            return reject('unresolved experience batch')
        device = self.device
        previous = getattr(device, 'image_frame_id', None)
        self.screenshot()
        frame = getattr(device, 'image_frame_id', None)
        if not self._feature_owner_valid(owner) or frame is None or frame == previous:
            return reject('owner or fresh frame')
        current_context = self._shop_purchase_context()
        if current_context != context:
            return reject(f'context {context[1:3]} -> {current_context[1:3]}')
        if not self._is_purchase_allowed() or self._observe_shop_visibility() is not True:
            return reject('shop or phase')
        if not self._recommended_badge_visible(slot):
            return reject('recommendation badge')
        found = self._recognize_shop_slot(slot, rule, expected_name=name)
        price, _ = self._read_shop_slot_price(slot)
        actual_gold = self._read_shop_gold()
        if found is None or found['name'] != name:
            return reject('card identity')
        if expected_price is None:
            expected_price = SHIKIGAMI_BY_ROMAJI[name].cost
        if (not isinstance(expected_price, int) or isinstance(expected_price, bool)
                or not 1 <= expected_price <= 5 or price != expected_price):
            return reject(f'price {price} != observed source price {expected_price}')
        if actual_gold != gold or gold < price:
            return reject(f'balance {gold} -> {actual_gold}, cost={price}')
        if (not self._feature_owner_valid(owner) or self._shop_purchase_context() != context
                or getattr(device, 'image_frame_id', None) != frame):
            return reject('context changed during recognition')
        if callable(getattr(self, '_experience_burst_unresolved', None)) and self._experience_burst_unresolved():
            return reject('new unresolved experience batch')
        return True

    def _recommended_empty_position(self, name):
        """Keep unknown system units; use a current, twice-empty native cell."""
        if name not in self.get_lineup_strategy()['shikigami']:
            return None
        owner, context = self._feature_owner(), self._soul_slot_context()
        if context[4] != '备' or self._is_boss_challenge_round():
            return None
        preferred = self.shikigami_deploy_positions[name]
        occupied = set(getattr(self, '_player_deployed_positions', set()))
        occupied.update(int(v['position']) for v in getattr(self, '_board_special_units', {}).values())
        candidate = None
        for pass_no in range(2):
            previous = getattr(self.device, 'image_frame_id', None)
            self.screenshot()
            if (not self._feature_owner_valid(owner) or self._soul_slot_context() != context
                    or getattr(self.device, 'image_frame_id', None) in (None, previous)
                    or self._observe_shop_visibility() is not False
                    or not self._is_preparation_mode() or self._discover_choices()
                    or self.appear(self.I_USE_SOUL) or self.appear(self.I_SELECT_GRIGRI)):
                return None
            if pass_no == 0:
                candidate = next((i for i in [preferred] + [j for j in range(1, 13) if j != preferred]
                    if i not in occupied and not self._board_set_has_shikigami_visual(i)), None)
            elif candidate is None or self._board_set_has_shikigami_visual(candidate):
                return None
            if not self._feature_owner_valid(owner) or self._soul_slot_context() != context:
                return None
        if candidate is None:
            return None
        members = self._recommended_members
        for other, config in members.items():
            if other != name and int(config['position']) == candidate:
                config['position'] = preferred
        members[name]['position'] = candidate
        self._recommendation_clear_caches()
        return candidate

    def _recommended_deploy_points(self, name, position, owner, context):
        previous = getattr(self.device, 'image_frame_id', None)
        self.screenshot()
        device, frame, image = self.device, self.device.image_frame_id, self.device.image
        observed_at = time.monotonic()
        def valid():
            remaining = self._read_remaining_time()
            work = getattr(self, '_preparation_work_deadline', None)
            return (self._feature_owner_valid(owner) and self._soul_slot_context() == context
                and frame not in (None, previous) and self.device is device
                and self.device.image is image and self.device.image_frame_id == frame
                and self._is_preparation_mode() and not self._is_boss_challenge_round()
                and not self._discover_choices() and not self.appear(self.I_USE_SOUL)
                and not self.appear(self.I_SELECT_GRIGRI)
                and remaining is not None and remaining >= 6
                and time.monotonic() < observed_at + remaining - 2
                and (work is None or time.monotonic()+2 < work)
                and self._observe_shop_visibility() is False
                and self.shikigami_deploy_positions.get(name) == position)
        if not valid() or self._board_set_has_shikigami_visual(position) or not valid():
            return None
        capacity = self._read_lineup_capacity_status()
        if capacity is None or capacity['full'] or not valid():
            return None
        fresh = self._find_best_shikigami_hand_card(
            excluded_names=set(self.shikigami_deploy_positions) - {name})
        if (fresh is None or fresh['name'] != name or not valid()):
            return None
        return fresh['position'], self._set_position(position)

    def _feature_click_once(self, key, box, owner, deadline, source):
        ledger = getattr(self, '_recommended_ui_pending', None)
        if ledger is None:
            self._recommended_ui_pending = ledger = set()
        if key in ledger:
            return False
        inflight = getattr(self, '_recommended_ui_inflight', None)
        if inflight is None:
            self._recommended_ui_inflight = inflight = set()
        if key in inflight:
            return False
        point = self._box_center(box)
        control = RuleClick(roi_front=(point[0]-2, point[1]-2, 4, 4),
            roi_back=(point[0]-2, point[1]-2, 4, 4), name='chess_' + key)
        inflight.add(key)
        try:
            for attempt in range(3):
                rejected = False
                def guard(position):
                    nonlocal rejected
                    old = getattr(self.device, 'image_frame_id', None)
                    self.screenshot()
                    frame = getattr(self.device, 'image_frame_id', None)
                    image = self.device.image
                    allowed = (self._feature_owner_valid(owner) and time.monotonic() < deadline
                        and frame not in (None, old)
                        and abs(position[0]-point[0]) <= 3 and abs(position[1]-point[1]) <= 3
                        and source() is True and self._feature_owner_valid(owner)
                        and getattr(self.device, 'image_frame_id', None) == frame
                        and self.device.image is image
                        and time.monotonic() < deadline)
                    rejected = allowed is not True
                    return allowed
                if time.monotonic() >= deadline or not self._feature_owner_valid(owner):
                    return False
                try:
                    result = self.click_result(control, before_dispatch=guard)
                    if rejected or getattr(result, 'status', None) is ActionStatus.BLOCKED:
                        continue  # Proven not dispatched: fresh source may be retried.
                    ledger.add(key)
                    return True
                except TaskRecoveryFailed:
                    if rejected:
                        continue
                    ledger.add(key)
                    raise
                except Exception:
                    ledger.add(key)
                    raise
            return False
        finally:
            inflight.discard(key)

    def _recommended_row(self, name):
        values = self._feature_text_boxes()
        names = [b for text, b in values if text == name]
        found = []
        for title in names:
            cy = self._box_center(title)[1]
            actions = [(text, b) for text, b in values if text in ('应用', '取消')
                and abs(self._box_center(b)[1]-cy) <= 35 and b[0] > title[2] + 100]
            if len(actions) == 1:
                found.append(actions[0])
        return found[0] if len(found) == 1 else None

    def _recommended_row_matches(self, name, action, source_box):
        current = self._recommended_row(name)
        if current is None or current[0] != action:
            return False
        target = current[1]
        x, y = self._box_center(source_box)
        cx, cy = self._box_center(target)
        return (abs(x-cx) <= 8 and abs(y-cy) <= 8
                and target[0]+3 <= x <= target[2]-3
                and target[1]+3 <= y <= target[3]-3)


    _PRESET_BACK_PNG = 'iVBORw0KGgoAAAANSUhEUgAAACsAAAAtCAAAAAASb80BAAAE+UlEQVQ4EVXBS2+dVxUG4PW+a+/9HdtxEjsOiRM7dZVWoKhUDBEwYcCAARKDhlIuTaECq3+In8MACQZMCiiFCqUlNIHETWznYvuc79vrwgliwvPgWw4BSaULCQ4KQZkJEmREhpv1bp6e+I6rUgCiFgqoWqgsVSG1Ypq7de9m6b3je1aqJlRBUKjUQiq1QHhVDs3PuruZee/4fpaqgJIASKWqkoC2trcz/8ejPvbw6N16xw+i1qIEARJaqCxksq6+fm3NH/7t+eQZ0afuC/ww6xJBCBWFSqWCw9ru9ozy7O/3zyIjwrov8I6U2pQKkFRlolRF27h+pWWK/fsvJ+YhbmYjfpy1FVK5pCy0bCulXrh+VTNS5Pju0yk9rJt1vItWq6JASWWhoNXVze1LjEgRmd//fMLUezeb8B5aLapKUpWFFUO58tr59EhZ8qOPhSfz0ax3/ARD1VpIFiqpK3XtzW1285BX8uSPgpOzRXeb8FMMpbRCVaoqGbf21jVGc/mv8fFnC1/0ycwnvC9Vy6qqlhQd1i++trWiZt1DBBA7+OS5L0VY77jDirZSVIvoyvmdnfUq1i0iZckP7z2aPCIyzDo+YNO6UrRQ17e3L22Ge7cMWYo8vP/ozCItIt06fsla2qwWLVs725tNR7P0TIjADh88Ph3D0yPDvONDDqWtlFKvvHltrZqNkZEJARdHD54sFmNkWEZ4dPwKrbahnN/6+vUhwyZLiYSIj18+fNmncQoPzwiPjl9L4dDOf/UbFwu6e3RZQk7HD17Ozbr1HuEZnj5iX4oOm999vUHCMt1EFP3FwfGpd+vduqVFZKSP2JfaNm59e4B4RIaHlPnh05NFXXh3m7r3tIjM8BH70trG299sIuke4SnFjw+OHAvv3rt1i/DISJ+wL0OdXX77rSbi5hEpSJ9efvli7ta7mXVPj4yIER9FqWW4uvfWuarWp0jJJO3F6cPTaZrMunuEp3uM2PdaSh3W3ti7tgafpowQAdOfPD06Gbt1X0p3jxEfRi2ltlZ2b25fqDlOHrIE4PmTx8dj774UYR4jfpFatbRa28bOjUurMnbPSCEo8a/7R2N3M09fmvBBFFWtZWjatm7urcrULVIAAfLRvePF5OGvWMcdL1RttSp1WL9+a6XGZCGvkPn4r0cL97Dw6B13Jm1sqtRWtAzrt67M0sMzRAjYwZ+PzcMjwib8fGy1VJJaKlXbub2d89rNAwlS5v+8exrhEW4jftZLLYVLpRBFZ+eu7V5Q7yFBEvHsd8/Swz36hPe8NKVSiVIrwXru8vUttcgECT/8w4twN48+4d0otUCpzDpbpfVaZpd3t2pGgMT8i7un4W7mNuK219LAJSnDSplMVWeXbnxlkAAgzz/5YvKl8D7iR1OpjQRALaoCpbJt3LiyChGJg4+feixl9Am3rRYtBISkglClalnb3V1TkZPPPp1HhGdE77htQ6FCQBAkQaWqcnbpaxeZj/701DLSI71PuG21kUJAwKVUpUoKZldvbc3vfTr3DI+InCbc7qVWAgIBFXRSS5gq2+bN/PzgrGVEunuf8E5oQYJkCAkpSmUYSWBd5lNfeGYk0h37CQheERGIDEogHQA9KYizkEwRycRvgERCBJIQkSoQSEAEmRCRnvI/+K0IJEWATIgIJUUEkiKCFJFISRGmJH4P+T8UkRSIpEBEMj0jg0TkfwCvfGLxj+h3fwAAAABJRU5ErkJggg=='
    _PRESET_TITLE_PNG = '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'

    def _recommended_back_box(self):
        """Identify the preset page and its own top-left back arrow locally."""
        image = self.device.image
        if getattr(image, 'shape', ()) != (720, 1280, 3):
            return None
        templates = getattr(self, '_recommended_back_templates', None)
        if templates is None:
            templates = tuple(cv2.imdecode(np.frombuffer(base64.b64decode(value),
                np.uint8), cv2.IMREAD_GRAYSCALE) for value in
                (self._PRESET_BACK_PNG, self._PRESET_TITLE_PNG))
            self._recommended_back_templates = templates
        gray = cv2.cvtColor(image[:80, :250], cv2.COLOR_RGB2GRAY)
        arrow, title = templates
        title_score = float(cv2.matchTemplate(gray[:, 72:240], title,
            cv2.TM_CCOEFF_NORMED).max())
        scores = cv2.matchTemplate(gray[:, :75], arrow, cv2.TM_CCOEFF_NORMED)
        _, score, _, point = cv2.minMaxLoc(scores)
        if title_score < .92 or score < .92:
            return None
        x, y = point
        return (x+6, y+6, x+arrow.shape[1]-6, y+arrow.shape[0]-6)

    def _apply_game_recommended_lineup(self):
        if not self._using_game_recommendations():
            return True
        game = getattr(self.chess_state, 'game_number', 0)
        if getattr(self, '_recommended_applied_game', None) == game:
            self.screenshot()
            if (self._recommended_back_box() is None
                    and self._is_in_chess_game() and self.appear(self.I_OPEN_LINEUP)):
                return True
        owner, deadline = self._feature_owner(), time.monotonic() + 25
        name = self._recommended_lineup_name
        self.screenshot()
        if not self._feature_owner_valid(owner):
            return False
        row = self._recommended_row(name)
        if row is None:
            if any(text in ('应用', '取消') for text, _ in self._feature_text_boxes()):
                return False  # A list is already open, but the target is not visible.
            if not self.appear(self.I_OPEN_LINEUP):
                return False
            box = self.I_OPEN_LINEUP.roi_back
            rect = (box[0], box[1], box[0]+box[2], box[1]+box[3])
            if not self._feature_click_once('open_recommended', rect, owner, deadline,
                                            lambda: bool(self.appear(self.I_OPEN_LINEUP))):
                return False
        matched_frames, last = 0, getattr(self.device, 'image_frame_id', None)
        for _ in range(12):
            self.screenshot()
            frame = getattr(self.device, 'image_frame_id', None)
            image = self.device.image
            if not self._feature_owner_valid(owner) or time.monotonic() >= deadline:
                logger.warning('Chess recommendation stopped: apply observation owner/deadline')
                return False
            row = self._recommended_row(name)
            if (not self._feature_owner_valid(owner)
                    or getattr(self.device, 'image_frame_id', None) != frame
                    or self.device.image is not image
                    or time.monotonic() >= deadline):
                logger.warning('Chess recommendation stopped: apply recognition became stale')
                return False
            if row and row[0] == '应用':
                matched_frames = 0
                source_box = row[1]
                self._feature_click_once('apply_recommended', source_box, owner, deadline,
                    lambda: self._recommended_row_matches(name, '应用', source_box))
            elif row and row[0] == '取消' and frame is not None and frame != last:
                matched_frames += 1
                if matched_frames >= 2:
                    break
            else:
                matched_frames = 0
            last = frame
        else:
            logger.warning(f'Chess recommended lineup not confirmed: {name}')
            return False
        # Applying a preset leaves this full-screen page open. Its own
        # top-left arrow returns to the board; the board's 阵容 toggle is absent.
        # Only positively confirmed cancellation opens a separate bounded back
        # phase. Never extend the deadline for an unknown open/apply input.
        close_deadline = time.monotonic() + 15
        back_box = self._recommended_back_box()
        if back_box is None:
            logger.warning('Chess recommendation stopped: preset back identity missing')
            return False
        if not self._feature_click_once('close_recommended', back_box, owner, close_deadline,
            lambda: self._recommended_back_box() == back_box
                    and self._recommended_row_matches(name, '取消', row[1])):
            logger.warning('Chess recommendation stopped: back input not authorized or pending')
            return False
        # Observe the one back input independently of the spent apply budget;
        # no retry or pending unlock is authorized by this observation window.
        return_deadline = time.monotonic() + 20
        confirmed, last = 0, getattr(self.device, 'image_frame_id', None)
        seen = {last}
        for _ in range(8):
            self.screenshot()
            frame = getattr(self.device, 'image_frame_id', None)
            if not self._feature_owner_valid(owner) or time.monotonic() >= return_deadline:
                logger.warning('Chess recommendation stopped: return observation owner/deadline')
                return False
            image = self.device.image
            returned = (frame is not None and frame not in seen and self._recommended_row(name) is None
                    and self._recommended_back_box() is None
                    and self._is_in_chess_game() and self.appear(self.I_OPEN_LINEUP))
            if (not self._feature_owner_valid(owner)
                    or getattr(self.device, 'image_frame_id', None) != frame
                    or self.device.image is not image
                    or time.monotonic() >= return_deadline):
                logger.warning('Chess recommendation stopped: return recognition became stale')
                return False
            if returned:
                confirmed += 1
                if confirmed >= 2:
                    self._recommended_applied_game = game
                    # This back action is positively complete. A later,
                    # separately opened preset page may need another back.
                    self._recommended_ui_pending.discard('close_recommended')
                    return True
            else:
                confirmed = 0
            last = frame
            seen.add(frame)
        logger.warning(f'Chess recommendation stopped: board not confirmed, fresh matches={confirmed}')
        return False

    def _realm_vote_candidate_visible(self):
        image = self.device.image
        if getattr(image, 'shape', ()) != (720, 1280, 3):
            return False
        template = getattr(self, '_realm_vote_header_template', None)
        if template is None:
            template = cv2.imdecode(np.frombuffer(base64.b64decode(
                self._REALM_VOTE_HEADER_PNG), np.uint8), cv2.IMREAD_GRAYSCALE)
            self._realm_vote_header_template = template
        gray = cv2.cvtColor(image[:44, 470:815], cv2.COLOR_RGB2GRAY)
        score = float(cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED).max())
        return score >= .92

    def _realm_vote_options(self):
        values = self._feature_text_boxes()
        texts = ''.join(t for t, _ in values)
        if '8位' not in texts or '共同决定' not in texts or '幻境' not in texts:
            return None
        options = {text: box for text, box in values if text in self.REALM_NAMES}
        return options if len(options) == 3 else None

    def _observe_chess_realm_result(self):
        if self._realm_vote_options() is not None:
            return None
        values = self._feature_text_boxes()
        titles = {text for text, box in values if text in self.REALM_NAMES and box[3] < 90}
        explicit = {name for name in self.REALM_NAMES for text, _ in values
                    if ('本局幻境' in text or '最终幻境' in text) and name in text}
        names = titles | explicit
        if len(names) != 1 or not self._is_in_chess_game():
            self._chess_realm_observation = None
            return None
        name = names.pop()
        frame = getattr(self.device, 'image_frame_id', None)
        owner = self._feature_owner()
        prior = getattr(self, '_chess_realm_observation', None)
        if (frame is not None and prior and prior[0][0] is owner[0]
                and prior[0][1:] == owner[1:] and prior[1] == name
                and prior[2] != frame and self._feature_owner_valid(owner)):
            self._chess_realm_confirmed = name
            self._chess_realm_interest = name != '善见城'
            self._chess_realm_owner = owner
            return name
        self._chess_realm_observation = (owner, name, frame)
        return None

    def _handle_opening_realm_vote(self):
        owner, deadline = self._feature_owner(), time.monotonic() + 90
        absent, last = 0, None
        for _ in range(100):
            self.screenshot()
            if not self._feature_owner_valid(owner) or time.monotonic() >= deadline:
                return False
            options = self._realm_vote_options()
            frame = getattr(self.device, 'image_frame_id', None)
            if options is None:
                self._observe_chess_realm_result()
                text = ''.join(t for t, _ in self._feature_text_boxes())
                voting = ('共同决定' in text or '幻境获得的票数' in text or '六道之门' in text)
                if (frame is not None and frame != last and not voting
                        and self._read_round_number() is not None
                        and self._read_chess_mode() in ('备', '战', '鬼', '待')
                        and self._is_in_chess_game()):
                    absent += 1
                    if absent >= 2:
                        return True
                else:
                    absent = 0
            else:
                absent = 0
                preference = getattr(self, '_realm_vote_preference', '自动')
                if preference in options:
                    box = options[preference]
                    self._feature_click_once('realm_vote', box, owner, deadline,
                        lambda: self._realm_vote_options() == options)
            last = frame
            time.sleep(self.SLOW_POLL_INTERVAL)
        return False
