"""Plan named-unit equipment once; track hand reflow with small source patches."""

import time
from collections import Counter

import cv2
import numpy as np

from module.logger import logger
from tasks.Chess.runtime.press_and_drag import Press_and_Drag
from tasks.Chess.strategy.grigri import grigri_bond_name
from tasks.Chess.strategy.soul_catalog import SOUL_BY_CHINESE_NAME


class ChessEquipmentBatchMixin:
    """Preparation-only fast path. Unknown sent inputs remain fenced."""

    def _equipment_batch_pending(self):
        batch = getattr(self, '_chess_equipment_batch', None)
        game = getattr(getattr(self, 'chess_state', None), 'game_number', 0)
        if batch and batch['context'][0] != game:
            self._chess_equipment_batch = None
            return None
        return batch

    def equip_souls_from_hand(self, verified_names=None, max_actions=None):
        if self._equipment_batch_pending():
            return self._settle_equipment_batch()
        return super().equip_souls_from_hand(verified_names, max_actions)

    def equip_emblems_from_hand(self, verified_names, max_actions=None):
        if self._equipment_batch_pending():
            return self._settle_equipment_batch()
        return super().equip_emblems_from_hand(verified_names, max_actions)

    def _equipment_batch_owner(self, batch, *, planning=False):
        current = getattr(self, '_chess_equipment_batch', None)
        device = self.device
        context = batch['context']
        if (self.device is not batch['device']
                or time.monotonic() >= batch['deadline']
                or getattr(device, '_task_flow_guard', None) is not batch['flow_guard']
                or (current is not None if planning else current is not batch)
                or getattr(getattr(self, 'chess_state', None), 'game_number', 0) != context[0]
                or getattr(device, '_escape_generation', 0) != context[2]
                or getattr(device, '_accepted_invitation_generation', 0) != context[3]
                or getattr(device, '_handling_invitation', False)
                or getattr(device, '_await_recovery_frame', False)):
            return False
        return True

    def _equipment_batch_valid(self, batch, item=None, *, planning=False):
        if not self._equipment_batch_owner(batch, planning=planning):
            return False
        device = self.device
        context = batch['context']
        # Full phase/modal inspection once per actual frame. All final dispatch
        # checks still bind the live owner, batch identity, image and deadline.
        key = (getattr(device, 'image_frame_id', None), id(device.image))
        if batch.get('validated_frame') != key:
            if (key[0] is None or not self._soul_slot_valid(context)
                    or key != (getattr(device, 'image_frame_id', None), id(device.image))):
                return False
            batch['validated_frame'] = key
        if item is not None and (
                self._shikigami_name_at_set(item['position']) != item['target']
                or not self._board_set_has_shikigami_visual(item['position'])):
            return False
        return self._equipment_batch_owner(batch, planning=planning)

    def _equipment_patch_matches(self, patch, area):
        """Only match the already identified card, without OCR or replanning."""
        x, y, width, height = area
        source = self.device.image[y:y + height, x:x + width]
        if (patch is None or not patch.size or float(np.std(patch)) < 10
                or source.shape[0] < patch.shape[0]
                or source.shape[1] < patch.shape[1]):
            return []
        scores = cv2.matchTemplate(source, patch, cv2.TM_CCOEFF_NORMED)
        points = []
        while len(points) < 20:
            _, score, _, (px, py) = cv2.minMaxLoc(scores)
            if not np.isfinite(score) or score < .92:
                break
            points.append((x + px + patch.shape[1] // 2,
                           y + py + patch.shape[0] // 2))
            dx, dy = max(24, patch.shape[1] // 2), max(8, patch.shape[0] // 2)
            scores[max(0, py - dy):py + dy + 1,
                   max(0, px - dx):px + dx + 1] = -1
        return sorted(points)

    def _plan_equipment_batch(self, names, limit, batch):
        souls = self._soul_hand_cards(required_names=tuple(
            entry.romaji for entry in SOUL_BY_CHINESE_NAME.values()))
        texts, emblems, unknown = self._emblem_snapshot()
        batch['soul_counts'] = Counter(c['name'] for c in souls)
        batch['emblem_texts'] = texts
        batch['emblem_unknown'] = unknown
        virtual = {name: list(self._shikigami_attributes(name)[1:]) for name in names}
        plan = []
        # Reserve preferred souls before emblems compete for the same two slots.
        cards = [('soul', c) for c in sorted(souls, key=lambda c: (
            not self._is_lineup_preferred_soul(c['name']), c['position'][0]))]
        if not unknown:
            cards.extend(('emblem', c) for c in emblems if c['similarity'] == 1.0)
        for family, card in cards:
            name = card['name']
            if len(plan) >= limit:
                continue
            budget_key = (batch['context'][1], name)
            if batch['attempts'].get(budget_key, 0) >= 2:
                batch['exhausted'] = True
                continue
            if family == 'soul':
                targets = [(self._shikigami_name_at_set(pos), pos)
                           for pos, _ in self._soul_targets(name, card['category'], names)]
                roi, area = card.get('roi'), self.HAND_AREA
            else:
                targets = self._guarded_emblem_targets(name, names)
                roi, area = card.get('text_roi'), self.O_BADGE_AREA.roi
            if roi is None:
                batch['fallback_needed'] = batch.get('fallback_needed', False) or bool(targets)
                continue
            chosen = None
            for target, position in targets:
                slots = virtual.get(target, ())
                if None not in slots or name in slots:
                    continue
                bond = grigri_bond_name(name) if family == 'emblem' else None
                if bond and any(grigri_bond_name(soul) == bond for soul in slots if soul):
                    continue
                preferred = self.get_lineup_strategy()['shikigami'][target].get('preferred_souls', ())
                if (family == 'emblem' and preferred and slots.count(None) == 1
                        and not any(soul in preferred for soul in slots if soul)):
                    continue
                chosen = target, position
                break
            if chosen is None:
                continue
            x, y, width, height = roi
            patch = self.device.image[y:y + height, x:x + width].copy()
            matches = self._equipment_patch_matches(patch, area)
            # Each copy gets a different eligible unit. Source counts remain
            # relative to this one initial frame, including all duplicate copies.
            count = batch['soul_counts'][name] if family == 'soul' else texts.count(card['text'])
            if count < 1 or len(matches) != count:
                batch['fallback_needed'] = True
                continue
            target, position = chosen
            virtual[target][virtual[target].index(None)] = name
            plan.append(dict(family=family, name=name, text=card.get('text'),
                             target=target, position=position, patch=patch, area=area,
                             source=matches[0], count=count, sent=False, completed=False))
        return plan

    def _equipment_batch_drag_guard(self, batch, item, frame, image):
        if (getattr(self.device, 'image_frame_id', None) != frame
                or self.device.image is not image
                or not self._equipment_batch_valid(batch, item)
                or time.monotonic() + 2 >= batch['deadline']):
            return None
        points = self._equipment_patch_matches(item['patch'], item['area'])
        earlier_sent = sum(other['sent'] and other is not item
                           and other['name'] == item['name']
                           for other in batch['items'])
        if (len(points) != item['count'] - earlier_sent
                or not self._equipment_batch_valid(batch, item)
                or getattr(self.device, 'image_frame_id', None) != frame
                or self.device.image is not image
                or time.monotonic() + 2 >= batch['deadline']):
            return None
        return points[0], self._soul_target_position(item['position'])

    def _settle_equipment_batch(self):
        batch = self._equipment_batch_pending()
        if not batch:
            return []
        active = [item for item in batch['items'] if item['sent'] and not item['completed']]
        if not active:
            if getattr(self, '_chess_equipment_batch', None) is batch:
                self._chess_equipment_batch = None
            return []
        # A later round can award another copy of the same gear. Its count cannot
        # prove the old drag unconsumed; never unlock from that ambiguous evidence.
        current = self._soul_slot_context()
        old = batch['context']
        if (self.device is not batch['device'] or current != old
                or current[4] != '备'
                or getattr(self.device, '_task_flow_guard', None) is not batch['flow_guard']):
            return []
        deadline = time.monotonic() + 6
        work = self._equipment_work_deadline()
        if work is not None:
            deadline = min(deadline, work)
        batch['deadline'] = deadline
        previous = getattr(self.device, 'image_frame_id', None)
        observations = []
        for _ in range(2):
            self.screenshot()
            frame = getattr(self.device, 'image_frame_id', None)
            image = self.device.image
            if frame is None or frame == previous or not self._equipment_batch_valid(batch):
                return []
            previous = frame
            soul_counts = Counter(c['name'] for c in self._soul_hand_cards(
                required_names=tuple(i['name'] for i in active if i['family'] == 'soul')))
            texts, _, unknown = self._emblem_snapshot() if any(
                i['family'] == 'emblem' for i in active) else ((), (), False)
            row = []
            for item in active:
                visual = len(self._equipment_patch_matches(item['patch'], item['area']))
                count = (soul_counts[item['name']] if item['family'] == 'soul'
                         else texts.count(item['text']) if not unknown else -1)
                row.append((count, visual))
            if (self.device.image is not image
                    or getattr(self.device, 'image_frame_id', None) != frame
                    or not self._equipment_batch_valid(batch)):
                return []
            observations.append(row)
        completed = []
        for name in dict.fromkeys(item['name'] for item in active):
            group = [(index, item) for index, item in enumerate(active) if item['name'] == name]
            sent_count = sum(item['sent'] and item['name'] == name for item in batch['items'])
            initial = group[0][1]['count']
            reduced, unchanged = (initial - sent_count,) * 2, (initial,) * 2
            # Partial consumption cannot identify which same-name target got
            # equipped. Only an exact receipt for the entire sent group commits.
            consumed = all([row[index] for row in observations] == [reduced, reduced]
                           for index, _ in group)
            if consumed and all(self._equipment_batch_valid(batch, item) for _, item in group):
                if not all(None in self._shikigami_attributes(item['target'])[1:]
                           and name not in self._shikigami_attributes(item['target'])[1:]
                           for _, item in group):
                    continue
                for _, item in group:
                    if self._record_shikigami_soul(item['target'], name):
                        item['completed'] = True
                        completed.append(name)
                if all(item['completed'] for _, item in group):
                    batch['attempts'].pop((old[1], name), None)
            elif all([row[index] for row in observations] == [unchanged, unchanged]
                     for index, _ in group):
                # Proven unconsumed; retain one failed-batch attempt per name.
                for _, item in group:
                    item['sent'] = False
        if not any(i['sent'] and not i['completed'] for i in batch['items']):
            if getattr(self, '_chess_equipment_batch', None) is batch:
                self._chess_equipment_batch = None
        if completed:
            logger.info(f'Chess equipment batch confirmed: {completed}')
        return completed

    def _equip_preparation_batch(self, names):
        """None means the legacy path is needed; [] is a handled empty/deferred batch."""
        if self._equipment_batch_pending():
            return self._settle_equipment_batch()
        if not names:
            return None
        ledger = self._named_soul_ledger()
        old_emblem = getattr(self, '_chess_emblem_session', None)
        if (ledger['pending'] or getattr(self, '_chess_emblem_uncertain_targets', set())
                or (old_emblem and old_emblem['sent'] and not old_emblem['completed'])):
            return None
        if not self._ensure_shop_closed(allowed_modes=('备',)):
            return []
        self.screenshot()
        started = time.monotonic()
        device = self.device
        frame, image = getattr(device, 'image_frame_id', None), device.image
        flow_guard = getattr(device, '_task_flow_guard', None)
        owner = (getattr(getattr(self, 'chess_state', None), 'game_number', 0),
                 getattr(device, '_escape_generation', 0),
                 getattr(device, '_accepted_invitation_generation', 0))
        self._observe_board_stars()
        context = self._soul_slot_context()
        remaining = self._read_remaining_time()
        if (context[4] != '备' or remaining is None or remaining < 6
                or (context[0], context[2], context[3]) != owner
                or self.device is not device
                or getattr(device, '_task_flow_guard', None) is not flow_guard
                or getattr(device, 'image_frame_id', None) != frame or device.image is not image):
            return []
        deadline = min(started + 20, started + remaining - 2)
        work = self._equipment_work_deadline()
        if work is not None:
            deadline = min(deadline, work)
        state = getattr(self, '_equipment_batch_attempts', None)
        if not state or state[0] != context[0]:
            state = (context[0], {})
            self._equipment_batch_attempts = state
        batch = dict(context=context, device=device, deadline=deadline,
                     flow_guard=flow_guard,
                     attempts=state[1], items=[], charged_names=set())
        if frame is None or not self._equipment_batch_valid(batch, planning=True):
            return []
        batch['items'] = self._plan_equipment_batch(names, self.SOUL_EQUIP_SAFETY_LIMIT, batch)
        if (self.device.image is not image
                or getattr(self.device, 'image_frame_id', None) != frame
                or not self._equipment_batch_valid(batch, planning=True)):
            return []
        if not batch['items']:
            # Only a source that was recognized but cannot be patch-tracked needs
            # the old per-card reidentification. Budget exhaustion is not fallback.
            return None if batch.get('fallback_needed') and not batch.get('exhausted') else []
        self._chess_equipment_batch = batch
        logger.info('Chess equipment batch plan: ' + str([
            (i['name'], i['target']) for i in batch['items']]))
        for index, item in enumerate(batch['items']):
            if index:
                previous = getattr(self.device, 'image_frame_id', None)
                self.screenshot()  # Hand cards recenter; only track the next source patch.
                frame, image = getattr(self.device, 'image_frame_id', None), self.device.image
                if frame is None or frame == previous:
                    break
            if not self._equipment_batch_valid(batch, item):
                break
            key = (context[1], item['name'])
            item['sent'] = True  # Unknown backend exception must retain this reservation.
            if item['name'] not in batch['charged_names']:
                batch['attempts'][key] = batch['attempts'].get(key, 0) + 1
                batch['charged_names'].add(item['name'])
            sent = Press_and_Drag(self.device, item['source'],
                self._soul_target_position(item['position']), point_random=(-3, -3, 3, 3),
                name=f'CHESS_EQUIPMENT_BATCH_{item["name"]}',
                pre_dispatch=lambda: self._equipment_batch_drag_guard(batch, item, frame, image))
            if sent is False:
                item['sent'] = False
                if not any(other['sent'] and other['name'] == item['name']
                           for other in batch['items']):
                    batch['attempts'][key] -= 1
                    batch['charged_names'].discard(item['name'])
                break
        if getattr(self, '_chess_equipment_batch', None) is not batch:
            return []
        return self._settle_equipment_batch()
