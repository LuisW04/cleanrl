import numpy as np
import os
#for metadata:
import json
from ocatari.ram.extract_ram_info import get_max_objects, get_class_dict
from ocatari.ram.game_objects import NoObject, ValueObject
from collections import Counter
import difflib
from itertools import groupby

#ms pacman: num_objects=14 -> player, 4 ghosts, fruit, 4 powerpills, num_pills, fruit, score, life

def encode_objects(objects_per_env, num_objects, obj_feature_dim=5):
    encoded = np.zeros((len(objects_per_env), num_objects, obj_feature_dim), dtype = np.int32)
    for env_idx, obj_list in enumerate(objects_per_env):
        for obj_idx, obj in enumerate(obj_list):
            (x, y, w, h) = obj.xywh
            encoded[env_idx][obj_idx] = [x, y, w, h, getattr(obj, "value", 0)] #perhaps -1 is better because value can be 0
    return encoded

def build_slots(oc_env, max_steps=50_000, patience=5000, default_player_category="Player"):
    game = oc_env.game_name
    table = get_max_objects(game, oc_env.hud)
    table_no_hud = get_max_objects(game, False)
    classes = get_class_dict(game)
    make_slot = lambda category: {"category": category, "is_hud": category not in table_no_hud,
                                  "is_value": category in classes and issubclass(classes[category], ValueObject)}
    table_categories = [category for category, n in table.items() for _ in range(n)]
    slots = [make_slot(category) for category in table_categories]
    if _layout_matches(slots, oc_env.objects):
        return slots, _find_player_category(oc_env, slots, default_player_category)
    print(f"[build slots] object layout does not match for {game}: Observe layout")

    observed = _observe_categories(oc_env, max_steps, patience)
    filled = _fill_nones(observed, Counter(table_categories))
    result = [make_slot(c) if c is not None else 
              {"category": "Unseen", "is_hud": True, "is_value": False} for c in filled]
    assert len(result) == len(oc_env.objects)
    table_count, result_count = Counter(table_categories), Counter(s["category"] for s in result)
    print(f"[build slots] {game}: only in table: {dict(table_count - result_count)}, "
          f"not in table: {dict(result_count - table_count)}, unseen: {result_count['Unseen']}")
    runs = lambda categories: [(c, len(list(g))) for c, g in groupby(categories)]
    print("observed:", runs(observed)); print("table:  ", runs(table_categories))
    return result, _find_player_category(oc_env, result, default_player_category)

def _layout_matches(slots, objects):
    return len(slots) == len(objects) and all(
        isinstance(o, NoObject) or o.category == s["category"]
        for s, o in zip(slots, objects))

# Sometimes the table layout does not match the game, then we need to observe what the slots represent during the game.
def _observe_categories(oc_env, max_steps, patience):
    oc_env.reset()
    observed, last_new = [None] * len(oc_env.objects), 0
    for step in range(max_steps):
        for i, o in enumerate(oc_env.objects):
            if observed[i] is None and not isinstance(o, NoObject):
                observed[i], last_new = o.category, step
        if all(c is not None for c in observed) or step - last_new > patience:
            end_reason = "no more patience" if step - last_new > patience else "all slots filled"
            print(f"end observation early ({step}), {end_reason}"); break
        _, _, terminated, truncated, _ = oc_env.step(oc_env.action_space.sample())
        if terminated or truncated:
            oc_env.reset()
    return observed

def _fill_nones(observed, max_per_category):
    filled, seen = list(observed), Counter(c for c in observed if c is not None)
    i, num_filled = 0, 0
    while i < len(filled):
        if filled[i] is not None:
            i += 1; continue
        end = i
        while end < len(filled) and filled[end] is None:
            end += 1
        before = filled[i - 1] if i > 0 else None
        if before is not None:
            take = max(0, min(end - i, max_per_category.get(before, 0) - seen[before]))
            filled[i:i + take] = [before] * take
            seen[before] += take
            num_filled += take
        i = end
    print(f"Filled {num_filled} Nones")
    return filled


#In some games (eg. Freeway) the player category is not named "Player" so we find it manually
def _find_player_category(oc_env, slots, default=None, steps=3000, threshold=0.05):
    if default is not None and default in [s["category"] for s in slots]:
        return default
    oc_env.reset()
    nan_row = [(np.nan, np.nan)] * len(slots)
    positions, actions = [], []
    for _ in range(steps):
        positions.append([(np.nan, np.nan) if isinstance(o, NoObject) else (o.x, o.y) for o in oc_env.objects])
        actions.append(oc_env.action_space.sample())
        _, _, terminated, truncated, _ = oc_env.step(actions[-1])
        if terminated or truncated:
            oc_env.reset(); positions.append(nan_row); actions.append(0)
    pos, act = np.array(positions, dtype=float), np.array(actions)
    delta, score = pos[1:] - pos[:-1], np.zeros(len(slots))
    for s, slot in enumerate(slots):
        if slot["is_hud"]: continue # Unseen slots are also hud
        d, a = delta[:, s], act[:-1]
        ok = ~np.isnan(d).any(axis=1)
        if ok.sum() < 200: continue
        d, a = d[ok], a[ok]
        total = ((d - d.mean(0)) ** 2).sum(0) # MSE
        between = sum((a == k).sum() * (d[a == k].mean(0) - d.mean(0)) ** 2 for k in np.unique(a))
        score[s] = np.max(between / np.maximum(total, 1e-9)) # proportion of movement variance explained by action
    best = int(score.argmax())
    result = slots[best]["category"] if score[best] > threshold else None
    print("Found player category: ", result)
    return result #TODO if there is more then one player, but only one is active (Freeway) this can be problematic when the disabled Player appears first in list -> return slot instead

class DatasetCollector: 
    def __init__(self, buffer_size, num_envs, obs_space, action_space, num_objects=14, obj_feature_dim=5):
        #self.folder_path = folder_path #folder_path, exp_name, 
        #self.exp_name = exp_name
        self.buffer_size = buffer_size
        self.num_objects = num_objects
        self.obj_feature_dim = obj_feature_dim
        self.ptr = 0
        self.dataset_chunk_counter = 0
        self.observations = np.zeros((buffer_size, num_envs)+obs_space.shape, dtype=obs_space.dtype)
        self.actions = np.zeros((buffer_size, num_envs)+action_space.shape, dtype=action_space.dtype)
        self.rewards = np.zeros((buffer_size, num_envs), dtype=np.float32)
        self.terminations = np.zeros((buffer_size, num_envs), dtype=np.bool_)
        self.truncations = np.zeros((buffer_size, num_envs), dtype=np.bool_)
        self.objects = np.zeros((buffer_size, num_envs, num_objects, obj_feature_dim), dtype=np.int16)

    def encode_ms_pacman_objects(self, objects_per_env):
        encoded = np.zeros((len(objects_per_env), self.num_objects, self.obj_feature_dim), dtype=np.int16)
        for env_idx, object_list in enumerate(objects_per_env):
            for obj_idx, obj in enumerate(object_list[:10]): #10 = player + 4 ghosts + fruit + 4 powerpills
                (x, y), (w, h) = obj.xy, obj.wh
                encoded[env_idx][obj_idx] = [x, y, w, h]
            collected_pills = 0
            uncollected_pills = 0
            for obj_idx, obj in enumerate(object_list[10:-3]):
                (w, h) = obj.wh
                if w == 0 and h == 0:
                    collected_pills += 1
                else:
                    uncollected_pills +=1
            encoded[env_idx][10] = [collected_pills,uncollected_pills,0,0]
            #print("collected: ", collected_pills, "uncollected: ", uncollected_pills)
            for obj_idx, obj in enumerate(object_list[-3:]): #-3 = fruit + score + life
                (x, y), (w, h) = obj.xy, obj.wh
                encoded[env_idx][obj_idx + 11] = [x, y, w, h]
        return encoded

    def encode_objects(self, objects_per_env):
        encode_objects(objects_per_env, self.num_objects, self.obj_feature_dim)

    def add(self, obs, action, reward, terminated, truncated, objects_per_env):
        self.observations[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.terminations[self.ptr] = terminated
        self.truncations[self.ptr] = truncated
        self.objects[self.ptr] = self.encode_objects(objects_per_env)
        self.ptr += 1

    @property
    def full(self):
        return self.ptr >= self.buffer_size

    def save(self, folder_path, exp_name):
        file_name = f"{exp_name}_dataset_{self.dataset_chunk_counter}"
        os.makedirs(folder_path, exist_ok=True)
        np.savez_compressed(
            os.path.join(folder_path, file_name),
            observations = self.observations[:self.ptr],
            actions = self.actions[:self.ptr],
            rewards = self.rewards[:self.ptr],
            terminations = self.terminations[:self.ptr],
            truncations = self.truncations[:self.ptr],
            objects = self.objects[:self.ptr]
        )
        self.ptr = 0
        self.dataset_chunk_counter += 1

    def create_metadata(self, oc_env, folder_path, exp_name):
        path = os.path.join(folder_path, f"{exp_name}_metadata.json")
        slots, _ = build_slots(oc_env)
        #check if data is correct
        objects = oc_env.objects
        assert len(slots) == self.num_objects, (len(slots), self.num_objects)

        meta_data = {
            "num_slots": len(slots),
            "slots": slots,
            "features": ["x", "y", "w", "h", "value"], #could add existence flag
            "action_meanings": oc_env.get_action_meanings(),
            "env": {"id": oc_env.game_name, "mode": oc_env.mode, "hud": oc_env.hud, "obs_mode": oc_env.obs_mode}
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2, ensure_ascii=False)
        

