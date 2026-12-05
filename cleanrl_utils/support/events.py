#Events for SupportSystem
import numpy as np
from dataclasses import dataclass, field

X, Y, W, H, VAL = range(5) # object columns
NEVER = 255 # countdown value when the event doesn't occur before next eps end
MAX_HORIZON = 250 # higher values count as NEVER

@dataclass
class Layout:
    slots_of: dict # category -> slot indices (for all nonvalue objects)
    value_slots_of: dict
    player: str

    @classmethod
    def from_slots(cls, slots, player="Player"):
        slots_of, value_slots_of = {}, {}
        for index, slot in enumerate(slots):
            if slot["is_value"]:
                value_slots_of[slot["category"]] = index
            elif slot["is_hud"] and slot["category"] != player:
                continue # ignore hud objects without value
            else:
                slots_of.setdefault(slot["category"], []).append(index)
        assert player in slots_of, f"No category {player} in the layout" #TODO are there atari games without player?
        return cls(slots_of, value_slots_of, player)

    #TODO