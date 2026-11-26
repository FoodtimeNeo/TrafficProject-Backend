"""Unified 8-class Road Traffic Taxonomy & Holistic Rider-Vehicle Box Fusion.

Taxonomy (`road_8cls`):
    0: Person    - Walking/standing pedestrians ONLY (riders fused into two/three-wheelers)
    1: Car       - Sedan, SUV, taxi, standard police car
    2: Van       - Minivan, MPV, light passenger van, pickup, ambulance
    3: Bus       - City bus, coach, school bus
    4: Truck     - Box/heavy/dump/fire/sprinkler/engineering truck
    5: MotorBike - Motorcycle, e-bike, scooter (ENCLOSES rider + vehicle as one box)
    6: Bike      - Human-powered bicycle (ENCLOSES rider + vehicle as one box)
    7: Tricycle  - Delivery/electric/cargo/awning tricycle (ENCLOSES rider + vehicle as one box)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

CLASS_NAMES: dict[int, str] = {
    0: "Person",
    1: "Car",
    2: "Van",
    3: "Bus",
    4: "Truck",
    5: "MotorBike",
    6: "Bike",
    7: "Tricycle",
}

NAME_TO_ID: dict[str, int] = {v: k for k, v in CLASS_NAMES.items()}

PERSON_ID = 0
CAR_ID = 1
VAN_ID = 2
BUS_ID = 3
TRUCK_ID = 4
MOTORBIKE_ID = 5
BIKE_ID = 6
TRICYCLE_ID = 7

TWO_THREE_WHEELER_IDS = frozenset({MOTORBIKE_ID, BIKE_ID, TRICYCLE_ID})
ENCLOSED_VEHICLE_IDS = frozenset({CAR_ID, VAN_ID, BUS_ID, TRUCK_ID})

# COCO 80-class -> road_8cls mapping (used by auto_label.py when bootstrapping from COCO teachers)
COCO_TO_ROAD8: dict[int, int] = {
    0: PERSON_ID,
    1: BIKE_ID,
    2: CAR_ID,
    3: MOTORBIKE_ID,
    5: BUS_ID,
    7: TRUCK_ID,
}

# VisDrone-DET 10-class (0-indexed YOLO format) -> (road8_id, is_rider_candidate)
# Official VisDrone YOLO classes:
#   0: pedestrian, 1: people (seated/riding), 2: bicycle, 3: car, 4: van,
#   5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor
VISDRONE_TO_ROAD8: dict[int, int] = {
    0: PERSON_ID,
    1: PERSON_ID,  # handled specially as rider/seated-person candidate
    2: BIKE_ID,
    3: CAR_ID,
    4: VAN_ID,
    5: TRUCK_ID,
    6: TRICYCLE_ID,
    7: TRICYCLE_ID,
    8: BUS_ID,
    9: MOTORBIKE_ID,
}

# BDD100K string label -> road8_id (rider handled separately during fusion)
BDD100K_TO_ROAD8: dict[str, int] = {
    "pedestrian": PERSON_ID,
    "car": CAR_ID,
    "bus": BUS_ID,
    "truck": TRUCK_ID,
    "motorcycle": MOTORBIKE_ID,
    "bicycle": BIKE_ID,
}


@dataclass
class Box:
    """Normalized [0, 1] bounding box in xyxy coordinates."""

    cls_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    is_explicit_rider: bool = False  # True for BDD100K 'rider' or VisDrone 'people'

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) * 0.5

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) * 0.5

    @property
    def area(self) -> float:
        return self.w * self.h

    def to_yolo(self) -> tuple[int, float, float, float, float]:
        x1 = min(1.0, max(0.0, self.x1))
        y1 = min(1.0, max(0.0, self.y1))
        x2 = min(1.0, max(0.0, self.x2))
        y2 = min(1.0, max(0.0, self.y2))
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        return self.cls_id, x1 + w * 0.5, y1 + h * 0.5, w, h

    @classmethod
    def from_yolo(cls, cls_id: int, xc: float, yc: float, w: float, h: float, is_explicit_rider: bool = False) -> "Box":
        return cls(
            cls_id=cls_id,
            x1=max(0.0, xc - w * 0.5),
            y1=max(0.0, yc - h * 0.5),
            x2=min(1.0, xc + w * 0.5),
            y2=min(1.0, yc + h * 0.5),
            is_explicit_rider=is_explicit_rider,
        )


def _iou(a: Box, b: Box) -> float:
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = a.area + b.area - inter
    return inter / max(union, 1e-9)


def _ioa(inner: Box, outer: Box) -> float:
    """Intersection divided by inner box area (how much of inner sits inside outer)."""
    ix1 = max(inner.x1, outer.x1)
    iy1 = max(inner.y1, outer.y1)
    ix2 = min(inner.x2, outer.x2)
    iy2 = min(inner.y2, outer.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / max(inner.area, 1e-9)


def _rider_vehicle_match_score(rider: Box, veh: Box) -> float:
    """Return a positive affinity score if `rider` is riding `veh`, else 0.0.

    Handles both side-view / dashcam perspectives (rider sits above/overlapping vehicle)
    and elevated / overhead perspectives (rider sits inside or closely overlapping vehicle).
    """
    if rider.area <= 0.0 or veh.area <= 0.0:
        return 0.0

    # Reject absurd size mismatches (e.g., giant foreground pedestrian overlapping tiny distant bike)
    scale_ratio = max(rider.w, rider.h) / max(max(veh.w, veh.h), 1e-6)
    if scale_ratio > 3.2 or scale_ratio < 0.22:
        return 0.0

    # Horizontal overlap ratio relative to narrower box
    hx_inter = max(0.0, min(rider.x2, veh.x2) - max(rider.x1, veh.x1))
    min_w = max(min(rider.w, veh.w), 1e-6)
    hx_ratio = hx_inter / min_w

    # Horizontal center proximity
    dx = abs(rider.cx - veh.cx) / max(veh.w, rider.w, 1e-6)

    # Vertical relationship: rider should overlap vertically OR sit directly on top of vehicle
    vy_inter = max(0.0, min(rider.y2, veh.y2) - max(rider.y1, veh.y1))
    vy_gap = max(0.0, veh.y1 - rider.y2)  # positive if rider is strictly above veh
    # Rider shouldn't be standing below the vehicle bottom by much
    below_excess = (rider.y2 - veh.y2) / max(veh.h, 1e-6)

    iou = _iou(rider, veh)
    ioa_r = _ioa(rider, veh)

    if rider.is_explicit_rider:
        # Explicit rider annotation (BDD100K 'rider' / VisDrone 'people'): slightly looser match
        if iou >= 0.05 or ioa_r >= 0.15:
            return iou + 0.5 * ioa_r + 0.3 * hx_ratio
        if hx_ratio >= 0.35 and dx <= 0.65 and vy_gap <= 0.35 * max(veh.h, rider.h) and below_excess <= 0.30:
            return 0.25 + 0.3 * hx_ratio - 0.2 * dx
        return 0.0

    # Implicit person (pedestrian or COCO person): stricter criteria to avoid absorbing nearby walkers
    if below_excess > 0.20:
        return 0.0
    if iou >= 0.18 and hx_ratio >= 0.50 and dx <= 0.50:
        return iou + 0.4 * ioa_r
    if ioa_r >= 0.35 and hx_ratio >= 0.55 and rider.cy <= veh.cy + 0.15 * veh.h:
        return 0.35 + 0.5 * ioa_r
    # Sitting directly atop a bike/motorbike (horizontal center aligned, bottom half overlaps top of bike)
    if (
        hx_ratio >= 0.55
        and dx <= 0.42
        and vy_inter >= 0.12 * min(rider.h, veh.h)
        and rider.y1 <= veh.y1 + 0.25 * veh.h
        and rider.y2 <= veh.y2 + 0.15 * veh.h
    ):
        return 0.2 + 0.3 * hx_ratio + 0.3 * iou
    return 0.0


def fuse_riders_and_vehicles(
    boxes: Sequence[Box],
    *,
    drop_unmatched_explicit_riders: bool = True,
    drop_seated_in_enclosed_vehicle: bool = True,
) -> tuple[list[Box], dict[str, int]]:
    """Fuse rider/person boxes onto Bike/MotorBike/Tricycle into holistic single boxes.

    Rules:
      1. Match riders (explicit riders first, then strongly-overlapping pedestrians) to
         Bike(6), MotorBike(5), Tricycle(7). Expand the matched vehicle box to the union
         of vehicle + rider(s) and remove the consumed rider box.
      2. Optionally remove explicit rider/seated-person boxes (`VisDrone people`, `BDD100K rider`)
         that sit inside an enclosed vehicle (Car/Van/Bus/Truck) or cannot be matched to a vehicle,
         preventing false `Person` labels on drivers/riders.
      3. Walking/standing `Person` boxes remain untouched.
    """
    two_three: list[Box] = []
    enclosed: list[Box] = []
    explicit_riders: list[Box] = []
    pedestrians: list[Box] = []

    for b in boxes:
        if b.area <= 0.0:
            continue
        if b.cls_id in TWO_THREE_WHEELER_IDS:
            two_three.append(Box(b.cls_id, b.x1, b.y1, b.x2, b.y2))
        elif b.cls_id in ENCLOSED_VEHICLE_IDS:
            enclosed.append(Box(b.cls_id, b.x1, b.y1, b.x2, b.y2))
        elif b.cls_id == PERSON_ID:
            if b.is_explicit_rider:
                explicit_riders.append(b)
            else:
                pedestrians.append(b)

    stats = {
        "fused_explicit_riders": 0,
        "fused_implicit_riders": 0,
        "dropped_unmatched_riders": 0,
        "dropped_inside_vehicle": 0,
    }

    # Snapshot original vehicle geometry so multiple passengers fuse cleanly without runaway chaining
    orig_two_three = [Box(v.cls_id, v.x1, v.y1, v.x2, v.y2) for v in two_three]

    def _try_fuse(person: Box) -> bool:
        best_idx = -1
        best_score = 0.0
        for idx, veh in enumerate(orig_two_three):
            sc = _rider_vehicle_match_score(person, veh)
            if sc > best_score:
                best_score = sc
                best_idx = idx
        if best_idx >= 0:
            target = two_three[best_idx]
            target.x1 = min(target.x1, person.x1)
            target.y1 = min(target.y1, person.y1)
            target.x2 = max(target.x2, person.x2)
            target.y2 = max(target.y2, person.y2)
            return True
        return False

    kept_persons: list[Box] = []

    # 1. Explicit riders (BDD100K 'rider', VisDrone 'people')
    for r in explicit_riders:
        if _try_fuse(r):
            stats["fused_explicit_riders"] += 1
            continue
        if drop_seated_in_enclosed_vehicle and any(_ioa(r, ev) >= 0.45 for ev in enclosed):
            stats["dropped_inside_vehicle"] += 1
            continue
        if drop_unmatched_explicit_riders:
            stats["dropped_unmatched_riders"] += 1
        else:
            kept_persons.append(Box(PERSON_ID, r.x1, r.y1, r.x2, r.y2))

    # 2. Implicit pedestrians (only fuse when clearly riding a two/three-wheeler)
    for p in pedestrians:
        if _try_fuse(p):
            stats["fused_implicit_riders"] += 1
        else:
            kept_persons.append(Box(PERSON_ID, p.x1, p.y1, p.x2, p.y2))

    result = kept_persons + enclosed + two_three
    return result, stats


def format_yolo_lines(boxes: Iterable[Box]) -> str:
    lines: list[str] = []
    for b in boxes:
        cid, xc, yc, w, h = b.to_yolo()
        if w <= 1e-5 or h <= 1e-5:
            continue
        lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
    return "\n".join(lines)
