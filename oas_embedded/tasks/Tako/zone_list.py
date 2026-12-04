"""Bounded Tako list navigation; renew swipe history only on proven row progress."""
from time import monotonic
from statistics import median

from module.atom.ocr import RuleOcr
from module.exception import TaskRecoveryFailed

SWIPE = 'TAKO_ZONE_LIST_SWIPE'
SELECT = 'TAKO_ZONE_LIST_SELECT'


class ZoneList:
    def __init__(self, task, target, name):
        self.task, self.device = task, task.device
        self.target = target
        self.name = '愤怒的石距' if name == '喷怒的石距' else name
        self.owner = (self.device, getattr(self.device, '_escape_generation', 0),
                      getattr(self.device, '_accepted_invitation_generation', 0),
                      getattr(self.device, '_task_flow_guard', None), getattr(task, 'stage', None))
        self.deadline = monotonic() + 60
        self.seen = {self.device.image_frame_id}
        self.ocr = RuleOcr(roi=target.roi_back, area=target.roi_back, mode='Full',
                           method='Default', keyword='', name='TAKO_ZONE_ROWS')

    def owned(self):
        d = self.task.device
        return (d, getattr(d, '_escape_generation', 0),
                getattr(d, '_accepted_invitation_generation', 0),
                getattr(d, '_task_flow_guard', None), getattr(self.task, 'stage', None)) == self.owner and monotonic() < self.deadline

    def observe(self):
        self.task.screenshot()
        if not self.owned():
            raise TaskRecoveryFailed('Tako list ownership changed or scan timed out')
        frame = self.device.image_frame_id
        if frame is None or frame in self.seen:
            raise TaskRecoveryFailed('Tako list requires a new capture')
        self.seen.add(frame)
        if not self.task.appear(self.task.I_CHECK_TEAM):
            raise TaskRecoveryFailed('Tako list is no longer on the team page')
        rows = []
        x, y, w, h = self.target.roi_back
        for item in self.ocr.detect_and_ocr(self.device.image):
            text = '愤怒的石距' if item.ocr_text == '喷怒的石距' else item.ocr_text
            box = item.box
            left, top = box[:, 0].min(), box[:, 1].min()
            right, bottom = box[:, 0].max(), box[:, 1].max()
            if (item.score > RuleOcr.score and text in self.target.array
                    and 0 <= left < right <= w and 3 <= top < bottom <= h - 3):
                rows.append((text, (int(x + (left + right) / 2), int(y + (top + bottom) / 2))))
        rows.sort(key=lambda row: row[1][1])
        indices = [self.target.array.index(row[0]) for row in rows]
        if len(indices) < 2 or any(a >= b for a, b in zip(indices, indices[1:])):
            raise TaskRecoveryFailed('Tako list OCR lacks ordered row anchors')
        if not self.owned() or self.device.image_frame_id != frame:
            raise TaskRecoveryFailed('Tako list changed during OCR')
        return rows

    def stable(self):
        first = self.observe()
        for _ in range(4):
            second = self.observe()
            if ([r[0] for r in first] == [r[0] for r in second]
                    and all(abs(a[1][1] - b[1][1]) <= 6 for a, b in zip(first, second))):
                return second
            first = second
        raise TaskRecoveryFailed('Tako list rows did not settle in two new frames')

    def bounds(self, rows):
        return self.target.array.index(rows[0][0]), self.target.array.index(rows[-1][0])

    def find(self, max_swipe):
        rows = self.stable()
        for attempt in range(max_swipe + 1):
            position = next((p for text, p in rows if text == self.name), None)
            if position:
                return position
            if attempt == max_swipe:
                break
            low, high = self.bounds(rows)
            index = self.target.array.index(self.name)
            if low <= index <= high:
                raise TaskRecoveryFailed('Tako target row is missing between visible anchors')
            forward = index > high
            # Three rows per swipe, preserving overlap for actual motion evidence.
            x, y, w, h = self.target.roi_back
            center = x + w // 2
            distance = min(self.target.size[1] * 3, h - 40)
            start = (center, y + h // 2 + distance // 2)
            end = (center + 1, y + h // 2 - distance // 2)
            if not forward:
                start, end = end, start
            if not self.owned() or self.device.swipe(start, end, control_name=SWIPE) is False:
                raise TaskRecoveryFailed('Tako list swipe was blocked')
            after = self.stable()
            new_low, new_high = self.bounds(after)
            progressed = (new_low >= low and new_high > high) if forward else (new_high <= high and new_low < low)
            old_y = dict(rows)
            movement = [(old_y[text][1] - point[1]) * (1 if forward else -1)
                        for text, point in after if text in old_y]
            # The target may have entered the viewport even when every earlier anchor left it.
            arrived = dict(after).get(self.name)
            if arrived:
                self.device.confirm_control_progress([SWIPE])
                return arrived
            if not progressed:
                raise TaskRecoveryFailed('Tako list swipe did not advance ordered rows')
            if movement:
                # One jittery anchor must not veto an otherwise proven scroll.
                solid = sum(1 for move in movement if move >= 15)
                if median(movement) < 20 or solid * 2 < len(movement):
                    raise TaskRecoveryFailed('Tako list swipe did not advance ordered rows')
            # No shared anchor but the window advanced: the list turned over, which is progress.
            self.device.confirm_control_progress([SWIPE])
            rows = after
        raise TaskRecoveryFailed('Tako zone not found within the bounded scan')

    def select(self):
        position = self.find(6)
        frame = self.device.image_frame_id
        captured = monotonic()
        def before_dispatch(point):
            return (self.owned() and self.device.image_frame_id == frame
                    and monotonic() - captured < 2 and tuple(point) == position)
        if self.device.click(*position, control_name=SELECT, before_dispatch=before_dispatch) is False:
            raise TaskRecoveryFailed('Tako zone selection was blocked')
        # Read only the current capture; a predicate must never take its own screenshot.
        for _ in range(12):
            text1 = self.header()
            text2 = self.header()
            expected = {self.name}
            if self.name == '愤怒的石距':
                expected.update(('喷怒的石距', '价悠的石距'))
            if text1 in expected and text2 in expected and self.owned():
                self.device.confirm_control_progress([SELECT])
                return True
        raise TaskRecoveryFailed('Tako zone header not confirmed after one selection')

    def header(self):
        self.observe()
        frame = self.device.image_frame_id
        text = self.task.O_GR_ZONES_NAME.ocr(self.device.image).strip()
        if not self.owned() or self.device.image_frame_id != frame:
            raise TaskRecoveryFailed('Tako header changed during OCR')
        return text


def find_zone(task, target, name, max_swipe=6):
    return ZoneList(task, target, name).find(min(max(0, max_swipe), 6))


def select_zone(task, name):
    return ZoneList(task, task.L_TEAM_LIST, name).select()
