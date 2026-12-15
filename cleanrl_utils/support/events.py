#Events for SupportSystem
import numpy as np
from dataclasses import dataclass, field
import torch

X, Y, W, H, VAL = range(5) # object columns
NEVER = 255 # countdown value when the event doesn't occur before next eps end
MAX_HORIZON = 250 # higher values count as NEVER

# ============== Layout + Window =====================================================================================
@dataclass
class Layout:
    slots_of: dict # category -> slot indices (for all nonvalue objects)
    value_slot_of: dict
    player: str

    @classmethod
    def from_slots(cls, slots, player="Player"):
        slots_of, value_slot_of = {}, {}
        for index, slot in enumerate(slots):
            if slot["is_value"]:
                value_slot_of[slot["category"]] = index
            elif slot["is_hud"] and slot["category"] != player:
                continue # ignore hud objects without value
            else:
                slots_of.setdefault(slot["category"], []).append(index)
        #assert player in slots_of, f"No category {player} in the layout" #TODO not sure if games without player behave properly
        return cls(slots_of, value_slot_of, player)


@dataclass
class Window:
    objects: np.ndarray # [F, E, S, 5]
    next_objects: np.ndarray # frame t+1 (or t if episode end)
    prev_objects: np.ndarray # frame t-1 (or t if episode start)
    terminates: np.ndarray # [F, E] bool (episode resets between t, t+1)
    truncates: np.ndarray # [F, E] bool
    next_reward: np.ndarray # [F, E] reward of transition t -> t+1
    suprise: np.ndarray # [F, E] int8: TD error of transition t -> t+1 (-2, -1, 0, 1, 2)
    cache: dict = field(default_factory=dict) # cache values to avoid redundant computations

    @property
    def episode_ends(self):
        return self.terminates | self.truncates


def make_window(objects, rewards, terminations, truncations, suprise):
    terminations, truncations = terminations.astype(bool), truncations.astype(bool)
    zero_flag = np.zeros_like(terminations[:1])
    terminates = np.concatenate([terminations[1:], zero_flag], axis=0)
    truncates = np.concatenate([truncations[1:], zero_flag], axis=0)
    ends, starts = (terminates | truncates)[..., None, None], (terminations | truncations)[..., None, None]
    next_objects = np.where(ends, objects, np.concatenate([objects[1:], objects[-1:]], axis=0))
    prev_objects = np.where(starts, objects, np.concatenate([objects[:1], objects[:-1]], axis=0))
    next_reward = np.concatenate([rewards[1:], np.zeros_like(rewards[:1])], axis=0)
    return Window(objects, next_objects, prev_objects, terminates, truncates, next_reward, suprise)


# ============== geometry helpers =====================================================================================
def exists(objects):
    return objects[..., W] > 0

def count(objects, slots):
    return exists(objects)[:, :, slots].sum(axis=2)

def box_distance(a, b):
    gap_x = np.maximum(0, np.maximum(a[..., X] - b[..., X] - b[..., W], b[..., X] - a[..., X] - a[..., W]))
    gap_y = np.maximum(0, np.maximum(a[..., Y] - b[..., Y] - b[..., H], b[..., Y] - a[..., Y] - a[..., H]))
    return np.hypot(gap_x, gap_y) # 0 iff touching/overlapping

def category_distance(objects, slots_a, slots_b): # [F, E]: min dist between any 2 objects
    a = objects[:, :, slots_a][:, :, :, None, :] # [N, E, Sa, 1, 5]   
    b = objects[:, :, slots_b][:, :, None, :, :] # [N, E, 1, Sb, 5]
    present = exists(objects)
    usable = present[:, :, slots_a, None] & present[:, :, None, slots_b]
    return np.where(usable, box_distance(a, b), np.inf).min(axis=(2, 3))

def pair_distances(w, layout, category_a, category_b):
    key = ("distance", category_a, category_b)
    if key not in w.cache:
        slots_a, slots_b = layout.slots_of[category_a], layout.slots_of[category_b]
        w.cache[key] = (category_distance(w.objects, slots_a, slots_b),
                         category_distance(w.next_objects, slots_a, slots_b))
    return w.cache[key]

def centroid(objects, slots, axis): # (F, E), NaN iff category absent
    pos, size = (X, W) if axis == "x" else (Y, H)
    present = exists(objects)[:, :, slots]
    center = objects[:, :, slots, pos] + objects[:, :, slots, size] / 2
    n = present.sum(axis=2)
    return np.where(n > 0, np.where(present, center, 0.0).sum(axis=2) / np.maximum(n, 1), np.nan)

def aligned_state(objects, slots_a, slots_b, axis): # if projected onto axis, the center of any a falls inside the extend of any b
    pos, size = (X, W) if axis == "x" else (Y, H)
    center_a = objects[:, :, slots_a, pos] + objects[:, :, slots_a, size] / 2 # [F, E, Sa]
    start_b = objects[:, :, slots_b, pos]
    end_b = start_b + objects[:, :, slots_b, size] # [F, E, Sb]
    inside = (center_a[..., :, None] >= start_b[..., None, :]) & (center_a[..., :, None] <= end_b[..., None, :])
    present = exists(objects)
    usable = present[:, :, slots_a, None] & present[:, :, None, slots_b]
    return (inside & usable).any(axis=(2, 3))


# ============== primitives =====================================================================================
PRIMITIVES = {} # primitive: (window, layout, **params) -> bool [F, E]; True iff event occurs between t and t+1.

def primitive(function):
    PRIMITIVES[function.__name__] = function
    return function

@primitive
def appears(w, layout, category):
    slots = layout.slots_of[category]
    return count(w.next_objects, slots) > count(w.objects, slots)

@primitive
def disappears(w, layout, category):
    slots = layout.slots_of[category]
    return count(w.next_objects, slots) < count(w.objects, slots)


@primitive
def count_at_least(w, layout, category, n):
    slots = layout.slots_of[category]
    return (count(w.objects, slots) < n) & (count(w.next_objects, slots) >= n)

@primitive
def count_at_most(w, layout, category, n):
    slots = layout.slots_of[category]
    return (count(w.objects, slots) > n) & (count(w.next_objects, slots) <= n)

@primitive #TODO out_of_radius?
def within_radius(w, layout, category_a, category_b, radius):
    distance, next_distance = pair_distances(w, layout, category_a, category_b)
    return (distance > radius) & (next_distance <= radius)

@primitive
def value_change(w, layout, category, direction):
    slot = layout.value_slot_of[category]
    value, next_value = w.objects[:, :, slot, VAL], w.next_objects[:, :, slot, VAL]
    if direction == "increases":
        return next_value > value
    if direction == "decreases":
        return next_value < value
    if direction == "turns_zero":
        return (next_value == 0) & (value != 0)
    raise ValueError(f"Unknown direction: {direction}")

@primitive
def value_below(w, layout, category, threshold):
    slot = layout.value_slot_of[category]
    value, next_value = w.objects[:, :, slot, VAL], w.next_objects[:, :, slot, VAL]
    return (value >= threshold) & (next_value < threshold)

@primitive
def value_above(w, layout, category, threshold):
    slot = layout.value_slot_of[category]
    value, next_value = w.objects[:, :, slot, VAL], w.next_objects[:, :, slot, VAL]
    return (value <= threshold) & (next_value > threshold)

@primitive
def reward(w, _layout):
    return w.next_reward > 0

@primitive
def episode_end(w, _layout): #TODO reason
    return w.terminates | w.truncates

@primitive
def suprise(w, layout, direction, min_level):
    return w.suprise >= min_level if direction == "up" else w.suprise <= -min_level

@primitive
def direction_change(w, layout, category, axis, min_speed=1.0):
    slots = layout.slots_of[category]
    before, now, after = (centroid(a, slots, axis) for a in (w.prev_objects, w.objects, w. next_objects))
    steady = (count(w.prev_objects, slots) == count(w.objects, slots)) & (count(w.objects, slots) == count(w.next_objects, slots))
    velocity_before, velocity_after =  now - before, after - now
    with np.errstate(invalid="ignore"): #TODO
        turns = ((velocity_before * velocity_after < 0)
                 & (np.abs(velocity_before) >= min_speed) & (np.abs(velocity_after) >= min_speed))
    return turns & steady

@primitive # a passes b along axis; to: greater|smaller|any
def crosses(w, layout, category_a, category_b, axis, to="any"):
    slots_a, slots_b = layout.slots_of[category_a], layout.slots_of[category_b]
    before = centroid(w.objects, slots_a, axis) - centroid(w.objects, slots_b, axis)
    after = centroid(w.next_objects, slots_a, axis) - centroid(w.next_objects, slots_b, axis)
    steady = ((count(w.objects, slots_a) == count(w.next_objects, slots_a))
              & (count(w.objects, slots_b) == count(w.next_objects, slots_b)))
    with np.errstate(invalid="ignore"):
        if to == "greater":
            crossed = (before < 0 ) & (after > 0)
        if to == "smaller":
            crossed = (before > 0 ) & (after < 0)
        if to == "any":
            crossed = before * after < 0
    return crossed & steady

@primitive # aligned = center of any a inside the extend of any b when projected onto axis
def aligned(w, layout, category_a, category_b, axis, becomes="aligned"):
    slots_a, slots_b = layout.slots_of[category_a], layout.slots_of[category_b]
    now = aligned_state(w.objects, slots_a, slots_b, axis)
    after = aligned_state(w.next_objects, slots_a, slots_b, axis)
    return (~now & after) if becomes == "aligned" else (now & ~after)


# ============== events + pool =====================================================================================
@dataclass
class Event:
    name: str
    kind: str
    params: dict = field(default_factory=dict)

def event_from_dsl(feature):
    params = {key: value for key, value in feature["event"].items() if key != "type"}
    return Event(feature["name"], feature["event"]["type"], params)

def build_pool(layout, radii=(0, 8, 32), geometry_events=False):
    pool, player = [], layout.player

    #outcome events (death, gain, suprise)
    pool.append(Event("reward", "reward"))
    pool.append(Event("episode_end", "episode_end"))
    for direction in ("up", "down"):
        for level in (1, 2):
            pool.append(Event(f"suprise_{direction}_{level}", "suprise", 
                              {"direction": direction, "min_level": level}))
    #entity events
    for c in layout.slots_of:
        pool.append(Event(f"{c}_appears", "appears", {"category": c}))
        pool.append(Event(f"{c}_disappears", "disappears", {"category": c}))
        if c != player and player is not None:
            for r in radii:
                pool.append(Event(f"{player}_near_{c}_{r}", "within_radius", 
                                  {"category_a": player, "category_b": c, "radius": r}))
    #value events
    for c in layout.value_slot_of:
        for d in ("increases", "decreases", "turns_zero"):
            pool.append(Event(f"{c}_{d}", "value_change", {"category": c, "direction": d}))
    #geomety events (optional)
    if geometry_events:
        for axis in ("x", "y"):
            for c in layout.slots_of:
                pool.append(Event(f"{c}_reverses_{axis}", "direction_change", 
                                  {"category": c, "axis": axis}))
                if c != player and player is not None:
                    pool.append(Event(f"{c}_crosses_{player}_{axis}", "crosses",
                                      {"category_a": c, "category_b": player, "axis": axis}))
                    pool.append(Event(f"{c}_aligned_{player}_{axis}", "aligned",
                                      {"category_a": c, "category_b": player, "axis": axis}))
    return pool

def event_matrix(pool, window, layout): # bool [F, E, L]
    return np.stack([PRIMITIVES[e.kind](window, layout, **e.params) for e in pool], axis=2)



# ============== time to event =====================================================================================
def time_to_event(pool, window, layout): # -> [F, E, L] frames until next event in same episode, -1 if none.
    never = 30000
    events = event_matrix(pool, window, layout)
    frame_nr = np.arange(events.shape[0]).reshape(-1, 1, 1)
    event_frame = np.where(events, frame_nr, never)
    end_frame = np.where(window.episode_ends[..., None], frame_nr, never)
    next_event = np.minimum.accumulate(event_frame[::-1], axis=0)[::-1] #reverse, running min, reverse back
    next_end = np.minimum.accumulate(end_frame[::-1], axis=0)[::-1]
    happens = (next_event < never) & (next_event <= next_end)
    return np.where(happens, next_event - frame_nr, -1)

def pack_countdown(countdown):
    return np.where((countdown < 0) | (countdown > MAX_HORIZON), NEVER, countdown).astype(np.uint8)

def get_targets(countdown, horizon):
    if isinstance(countdown, torch.Tensor):
        horizon = torch.as_tensor(horizon, device=countdown.device)
    return countdown <= horizon



