"""Stateless Chess screenshot perception using copied image assets only.

No OAS Python import, task construction, strategy or device access. Unknown
measurements stay None. OCR may use an already running local service; this
module never starts one and requests no OCR log writes.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
import re
import time
from pathlib import Path

import cv2
import numpy as np


class Perception:
    def __init__(self, asset_root=None, ocr_url=None, *, ocr_reader=None):
        self.asset_root = Path(asset_root or Path(__file__).with_name('assets'))
        manifest = json.loads((self.asset_root / 'manifest.json').read_text(encoding='utf-8'))
        self.templates = {}
        for item in manifest['templates']:
            path = (self.asset_root / item['file']).resolve()
            if self.asset_root.resolve() not in path.parents:
                raise ValueError('template path escapes asset root')
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != item['sha256']:
                raise ValueError(f'template checksum mismatch: {item["id"]}')
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None or float(image.std()) < 1.0:
                raise ValueError(f'invalid template: {item["id"]}')
            self.templates[item['id']] = (item, image)
        self._ocr_reader = ocr_reader
        self._ocr_url = ocr_url
        self._client = None
        self._http_proxy = None
        self._ocr_retry_at = 0.0
        if ocr_url is not None and not re.fullmatch(r'(?:tcp|http)://127\.0\.0\.1:\d{1,5}', ocr_url):
            raise ValueError('OCR endpoint must be a local http://127.0.0.1:port or tcp://127.0.0.1:port service')

    def close(self):
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def _match(self, image, name, roi=None):
        item, template = self.templates[name]
        x, y, w, h = roi or item.get('roi', (0, 0, image.shape[1], image.shape[0]))
        if min(x, y) < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
            return None
        source = image[y:y+h, x:x+w]
        th, tw = template.shape[:2]
        if th > h or tw > w:
            return None
        result = cv2.matchTemplate(source, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, location = cv2.minMaxLoc(result)
        if not math.isfinite(score) or score < item['threshold']:
            return None
        left, top = x + location[0], y + location[1]
        patch = image[top:top+th, left:left+tw]
        # Correlation alone is invariant to brightness and can match the
        # dimmed UI underneath a modal. Reject such occluded controls.
        ratio = float(patch.mean()) / max(1.0, float(template.mean()))
        if not 0.70 <= ratio <= 1.35:
            return None
        return {'x': left + tw // 2, 'y': top + th // 2,
                'score': round(float(score), 5), 'left': left, 'top': top,
                'width': tw, 'height': th, 'brightness_ratio': round(ratio, 4)}

    def _text(self, image, roi, raw, label):
        x, y, w, h = roi
        crop = image[y:y+h, x:x+w]
        if crop.size == 0 or time.monotonic() < self._ocr_retry_at:
            return None
        try:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            if self._ocr_reader is not None:
                answer = self._ocr_reader(rgb)
            elif self._ocr_url and self._ocr_url.startswith('http://'):
                if self._http_proxy is None:
                    from vision.ocr_bridge import TomoeOcrModelProxy
                    self._http_proxy = TomoeOcrModelProxy(
                        server_url=self._ocr_url, prefer_http=True, input_color='rgb'
                    )
                answer = self._http_proxy.ocr_single_line(rgb)
            elif self._ocr_url:
                if self._client is None:
                    import zerorpc
                    self._client = zerorpc.Client(timeout=1.5, heartbeat=None)
                    self._client.connect(self._ocr_url)
                answer = self._client.ocr_single_line(pickle.dumps(rgb, protocol=4), False, 'medium')
            else:
                return None
            if not isinstance(answer, (tuple, list)) or len(answer) != 2:
                return None
            text, confidence = str(answer[0]).strip(), float(answer[1])
            raw[label] = {'text': text, 'confidence': confidence}
            if not math.isfinite(confidence) or confidence < 0.80:
                return None
            return text.translate(str.maketrans('０１２３４５６７８９', '0123456789')).replace(' ', '')
        except Exception as exc:
            raw[label] = {'error': type(exc).__name__}
            self._ocr_retry_at = time.monotonic() + 10.0
            if self._client is not None:
                self.close()
            return None

    @staticmethod
    def _integer(text, low, high):
        if text is None or not re.fullmatch(r'\d{1,3}', text):
            return None
        value = int(text)
        return value if low <= value <= high else None

    def _experience(self, image, raw):
        # Native HUD glyphs above the purchase-experience button. A wider
        # crop includes the mascot/background and can turn "0/6" into "016".
        # Read one fixed native crop without inference from level or payment.
        roi = (66, 559, 54, 25)
        text = self._text(image, roi, raw, 'experience')
        reading = raw.get('experience', {})
        if text is None or reading.get('confidence', 0) < .95:
            return None
        match = re.fullmatch(r'([0-9]{1,3})[/／]([0-9]{1,3})', text)
        if match is None:
            return None
        current, total = map(int, match.groups())
        if not 0 <= current <= total or total == 0:
            return None
        return current, total, {'kind': 'ocr', 'roi': list(roi),
                               'confidence': reading['confidence'],
                               'raw_text': reading['text']}

    def _waiting_for_battle_end(self, image, raw):
        # The round header already shows preparation while other players are
        # still fighting. Its settlement can change gold/experience under an
        # input, so an exact current-frame banner blocks all controls.
        roi = (484, 44, 345, 30)
        text = self._text(image, roi, raw, 'waiting_for_battle_end')
        reading = raw.get('waiting_for_battle_end', {})
        if text != '等待其他阴阳师战斗结束' or reading.get('confidence', 0) < .95:
            return None
        return {'kind': 'ocr', 'roi': list(roi),
                'confidence': reading['confidence'], 'raw_text': reading['text']}

    def observe(self, frame):
        out = {'frame_id': frame.frame_id, 'captured_at': frame.captured_at,
               'serial': frame.serial, 'page': 'unknown', 'phase': 'unknown',
               'round': None, 'remaining': None, 'gold': None, 'level': None,
               'rank': None,
               'level_up_cost': None, 'level_up_cost_rule_contract': 4,
               'level_up_cost_source': None, 'refresh_cost': None,
               'refresh_cost_source': None, 'experience': None,
               'experience_max': None, 'experience_source': None,
               'waiting_for_battle_end': None,
               'waiting_for_battle_end_source': None,
               'legal_candidates': [],
               'shop_open': None, 'shop_slots': [], 'buttons': {},
               'certainty': 0.0, 'reason': 'no_page_marker', 'blocked': None,
               'raw_ocr': {}, 'hand_count': None, 'board_count': None}
        image = frame.image
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (720, 1280, 3):
            out['reason'] = 'unsupported_resolution_or_pixels'
            return out
        matches = {name: self._match(image, name) for name in self.templates
                   if not name.startswith('shop:') and not name.startswith('price_icon')}
        for name, block in (('network_error', 'network_disconnect'),
                            ('network_abnormal', 'network_abnormal')):
            if matches.get(name):
                hit = matches[name]
                out.update(page='disconnected', blocked=block,
                           certainty=hit['score'], reason=block)
                if name == 'network_error':
                    out['buttons']['reconnect'] = {
                        'x': hit['left'] + 208, 'y': hit['top'] + 154,
                        'score': hit['score']}
                return out
        # Every known foreground dialog must preempt every background page,
        # including login, courtyard, town and entertainment.
        if matches.get('return_chess_cancel'):
            out.update(page='return_chess_prompt', blocked='return_chess_prompt',
                       certainty=matches['return_chess_cancel']['score'], reason='return_chess_prompt')
            return out
        for name in ('grigri', 'use_soul'):
            if matches.get(name):
                out.update(page='game', blocked=name + '_selection',
                           certainty=matches[name]['score'], reason=name + '_selection')
                return out
        login_hit = matches.get('login_enter')
        if login_hit:
            text = self._text(image, (545, 562, 186, 66), out['raw_ocr'], 'login_enter')
            if text == '进入游戏':
                confidence = min(login_hit['score'], out['raw_ocr']['login_enter']['confidence'])
                out.update(page='login', certainty=confidence, reason='enter_game_text_and_template')
                out['buttons']['enter_game'] = dict(login_hit, score=confidence)
                return out
        # Pure navigation recognition. Only the currently recognized page
        # exposes its own visible control; no cached path or old coordinate.
        if matches.get('nav_town_home') and matches.get('nav_town_garden_current'):
            home, garden = matches['nav_town_home'], matches['nav_town_garden_current']
            if min(home['score'], garden['score']) >= .95:
                out.update(page='town', certainty=min(home['score'], garden['score']),
                           reason='town_home_and_garden_labels')
                out['buttons']['go_entertainment'] = garden
                return out
        if matches.get('town') and matches.get('nav_town_home'):
            score = min(matches['town']['score'], matches['nav_town_home']['score'])
            if score >= .95:
                # The roof and the separate 庭院 sign confirm arrival even
                # while the garden lantern is swinging. The entrance itself
                # needs an exact label from this frame before being exposed.
                out.update(page='town', certainty=score, reason='town_roof_and_home_label')
                strips = [image[y:y+22, 203:233] for y in (149, 171, 193)]
                line = np.concatenate(strips, axis=1)
                text = self._text(line, (0, 0, 90, 22), out['raw_ocr'], 'town_garden_label')
                reading = out['raw_ocr'].get('town_garden_label', {})
                reading['source_crops'] = [[203, y, 30, 22] for y in (149, 171, 193)]
                reading['transform'] = 'vertical_characters_reflowed_left_to_right'
                if text not in ('鼬乐园', '融乐园') or reading.get('confidence', 0) < .95:
                    # Colored lantern backgrounds and touching character
                    # edges impair recognition at another swing angle.
                    # One fixed alternative removes that background and
                    # supplies whitespace, preserving every native glyph.
                    parts = []
                    for strip in strips:
                        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
                        _, binary = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY)
                        parts.append(cv2.copyMakeBorder(binary, 4, 4, 4, 4,
                            cv2.BORDER_CONSTANT, value=255))
                    binary_line = cv2.cvtColor(np.concatenate(parts, axis=1), cv2.COLOR_GRAY2BGR)
                    label = 'town_garden_label_binary'
                    text = self._text(binary_line, (0, 0, 114, 30), out['raw_ocr'], label)
                    reading = out['raw_ocr'].get(label, {})
                    reading['source_crops'] = [[203, y, 30, 22] for y in (149, 171, 193)]
                    reading['transform'] = 'threshold80_pad4_vertical_characters_reflow'
                # Native swinging-label samples repeatedly render 鼬 as 融
                # to this recognizer. This exact alias is accepted only
                # after both independent town anchors, never as page identity.
                if text in ('鼬乐园', '融乐园') and reading.get('confidence', 0) >= .95:
                    out['buttons']['go_entertainment'] = {
                        'x': 218, 'y': 182, 'score': min(score, reading['confidence']),
                        'source': 'exact_town_garden_label_ocr',
                        'observed_label': text, 'canonical_label': '鼬乐园',
                        'ocr_alias_used': text != '鼬乐园'}
                return out
        town_markers = [name for name in ('nav_town_home', 'nav_town_duel', 'nav_town_garden')
                        if matches.get(name)]
        if len(town_markers) >= 2:
            out.update(page='town', certainty=min(matches[n]['score'] for n in town_markers),
                       reason='multiple_town_labels')
            entrance = matches.get('nav_town_garden') or matches.get('nav_town_entertainment')
            if entrance:
                out['buttons']['go_entertainment'] = entrance
            return out
        if matches.get('nav_main17') and matches.get('nav_enter_town17') and not town_markers:
            out.update(page='courtyard',
                       certainty=min(matches['nav_main17']['score'], matches['nav_enter_town17']['score']),
                       reason='main17_two_markers')
            out['buttons']['go_town'] = matches['nav_enter_town17']
            return out
        for page, marker, button in (
            ('entertainment', 'entertainment', 'go_chess'),
            ('courtyard', 'courtyard', 'go_town'),
            ('courtyard', 'courtyard_alt', 'go_town'),
        ):
            if matches.get(marker):
                out.update(page=page, certainty=matches[marker]['score'], reason=marker + '_marker')
                if matches.get(button):
                    out['buttons'][button] = matches[button]
                elif page == 'courtyard' and matches.get('scroll_close'):
                    out['buttons']['close_scroll'] = matches['scroll_close']
                return out
        result_markers = ('result_continue', 'result_continue_2', 'rank_continue',
                          'rank', 'reward', 'share', 'game_over_1', 'game_over_2')
        result_hits = [matches[n] for n in result_markers if matches.get(n)]
        if result_hits:
            out.update(page='result', certainty=max(h['score'] for h in result_hits),
                       reason='result_marker')
            for name in ('result_continue', 'result_continue_2', 'rank_continue'):
                if matches.get(name):
                    out['buttons']['continue'] = matches[name]
                    out['buttons']['return_lobby'] = matches[name]
                    break
            rank_text = self._text(image, (443, 193, 417, 204), out['raw_ocr'], 'rank')
            rank_matches = re.findall(r'第?([1-8一二三四五六七八])名', rank_text or '')
            if len(rank_matches) == 1:
                value = rank_matches[0]
                out['rank'] = int(value) if value.isdigit() else '一二三四五六七八'.index(value) + 1
            return out
        if matches.get('lobby') and matches.get('start'):
            out.update(page='lobby', certainty=min(matches['lobby']['score'], matches['start']['score']),
                       reason='lobby_start_markers')
            out['buttons']['start'] = matches['start']
            return out
        if not matches.get('game'):
            return out
        out.update(page='game', certainty=matches['game']['score'], reason='game_marker')
        raw = out['raw_ocr']
        # The header is horizontally centered again when its round icons
        # change. Find its own glyphs in this frame before reading text;
        # a fixed wide crop also contains sword/ghost icons that OCR confuses.
        phase_hits = [(name, matches.get(name)) for name in ('hud_prep', 'hud_battle')
                      if matches.get(name)]
        mode_roi = (640, 0, 280, 32)
        if len(phase_hits) == 1:
            hit = phase_hits[0][1]
            mode_roi = (hit['left'] - 2, 0, 86, 32)
        mode = self._text(image, mode_roi, raw, 'mode')
        if mode:
            modes = re.findall(r'[备战鬼待]', mode)
            phase_match = re.fullmatch(r'([备战鬼待])(\d{1,3})', mode)
            expected = {'hud_prep': '备', 'hud_battle': '战'}
            glyph_agrees = (not phase_hits or (len(phase_hits) == 1 and phase_match
                            and phase_match[1] == expected[phase_hits[0][0]]))
            if len(modes) == 1 and phase_match and glyph_agrees:
                out['phase'] = {'备': 'prep', '战': 'battle', '鬼': 'hyakki', '待': 'unknown'}[phase_match[1]]
                out['remaining'] = self._integer(phase_match[2], 0, 180)
        round_roi = (460, 0, 130, 32)
        if matches.get('hud_round_suffix'):
            hit = matches['hud_round_suffix']
            round_roi = (hit['left'] - 35, 0, 79, 32)
        round_text = self._text(image, round_roi, raw, 'round')
        match = re.fullmatch(r'([1-9]\d?)回[目合]', round_text or '')
        if match:
            out['round'] = int(match[1])
        out['gold'] = self._integer(self._text(image, (1198, 640, 43, 32), raw, 'gold'), 0, 199)
        level_text = self._text(image, (131, 680, 47, 30), raw, 'level')
        levels = '一二三四五六七八九十'
        match = re.fullmatch(r'(10|[1-9一二三四五六七八九十])阶', level_text or '')
        if match:
            out['level'] = int(match[1]) if match[1].isdigit() else levels.index(match[1]) + 1
        # These controls are exposed only by a marker from this frame.
        for name in ('refresh', 'level_up', 'market'):
            if matches.get(name):
                out['buttons'][name] = matches[name]
        out['shop_open'] = bool(matches.get('refresh') or matches.get('refresh_disabled'))
        if matches.get('market') and not out['shop_open']:
            out['buttons']['open_shop'] = matches['market']
        # Defer exposing paid candidates until the settlement banner has been
        # checked below. Keep the existing numeric OCR order and evidence.
        paid_candidates = []
        for family, roi in (('level_up', (91, 610, 27, 33)),
                            ('refresh', (1196, 503, 28, 29))):
            button = out['buttons'].get(family)
            if button is None:
                continue
            label = family + '_cost'
            cost = self._integer(self._text(image, roi, raw, label), 0, 9)
            out[label] = cost
            if cost is not None:
                out[label + '_source'] = {'kind': 'ocr', 'roi': list(roi),
                                         'confidence': raw[label]['confidence']}
                # A rule constant is never substituted for a failed reading.
                # These are offered only during a known preparation frame.
                score = min(button['score'], raw[label]['confidence'])
                legal = (out['phase'] == 'prep' and cost > 0 and score >= .90
                         and out['gold'] is not None and out['gold'] >= cost)
                button.update(expected_cost=cost, cost_source=out[label + '_source'],
                              legal=legal)
                if legal:
                    paid_candidates.append({
                        'family': family, 'candidate_id': family, 'legal': True,
                        'x': button['x'], 'y': button['y'], 'score': score,
                        'expected_cost': cost, 'cost_source': out[label + '_source']})
        if out['phase'] == 'hyakki' or out['phase'] == 'unknown':
            out['reason'] = 'unsafe_or_unknown_phase'
        if out['shop_open']:
            out['shop_slots'] = self._shop_slots(image, raw)
        # The purchase button anchors this HUD region in the current frame.
        # A modal, other page or missing anchor leaves all experience fields
        # unknown; no cached reading or rule constant can stand in for pixels.
        if matches.get('level_up'):
            experience = self._experience(image, raw)
            if experience is not None:
                out['experience'], out['experience_max'], out['experience_source'] = experience
        waiting = self._waiting_for_battle_end(image, raw)
        if waiting is not None:
            out.update(blocked='waiting_for_battle_end',
                       reason='waiting_for_battle_end',
                       waiting_for_battle_end=True,
                       waiting_for_battle_end_source=waiting)
            out['buttons'] = {}
        else:
            # An absent or unreadable banner is unconfirmed, not a positive
            # assertion of safety. All ordinary phase/target guards still apply.
            out['legal_candidates'] = paid_candidates
        return out

    def _shop_slots(self, image, raw):
        result = []
        for index in range(1, 6):
            left = 1098 - (index - 1) * 187
            roi = (left, 61, 167, 140)
            hits = []
            for name in self.templates:
                if name.startswith('shop:'):
                    hit = self._match(image, name, roi)
                    if hit:
                        hits.append((hit['score'], name[5:]))
            hits.sort(reverse=True)
            name, score = None, 0.0
            if hits and (len(hits) == 1 or hits[0][0] - hits[1][0] >= 0.06):
                score, name = hits[0]
            price_roi = (1221 - (index - 1) * 187, 262, 52, 33)
            icon_hits = [self._match(image, key, price_roi) for key in self.templates
                         if key.startswith('price_icon')]
            icon = max((hit for hit in icon_hits if hit),
                       key=lambda hit: hit['score'], default=None)
            price = None
            if icon:
                right = price_roi[0] + price_roi[2]
                digit_left = icon['left'] + icon['width']
                if right > digit_left:
                    text = self._text(image, (digit_left, 265, right - digit_left, 28), raw, f'price_{index}')
                    price = self._integer(text, 1, 9)
            name_score = score
            if price is not None:
                score = min(score, icon['score'], raw[f'price_{index}']['confidence'])
            result.append({'index': index, 'name': name, 'x': left + 83, 'y': 131,
                           'price': price, 'score': score, 'name_score': name_score,
                           'price_source': ({'kind': 'ocr',
                               'confidence': raw[f'price_{index}']['confidence'],
                               'coin_score': icon['score']} if price is not None else None)})
        return result
