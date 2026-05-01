import json
import math
import random
from pathlib import Path

import numpy as np
import pygame

from camera import PREVIEW_HEIGHT, PREVIEW_WIDTH

SCREEN_WIDTH = 960
SCREEN_HEIGHT = 540
FPS = 60
GROUND_Y = SCREEN_HEIGHT - 110
GRAVITY = 0.65
JUMP_VELOCITY = -18
CAMERA_JUMP_VELOCITY = -14.5
PLAYER_MIN_TOP = 8
INITIAL_SCROLL_SPEED = 3
MAX_SCROLL_SPEED = 5
DEATH_FRAME_STEP = 0.22
DEATH_END_DELAY_MS = 260
HIT_FLASH_MS = 130
SHAKE_MS = 220
SHAKE_STRENGTH = 10
INVULNERABILITY_MS = 1050
ACTION_HISTORY_LIMIT = 5
SOUND_SAMPLE_RATE = 22050
SHOW_DEBUG_OVERLAY = False
PLAYER_FRAME_SIZE = (160, 160)
PREVIEW_COMPACT_WIDTH = 156
PREVIEW_COMPACT_HEIGHT = 118
MAX_DUST_PARTICLES = 22
MODE_SELECT_ACTION_COOLDOWN_MS = 550
MODE_SELECT_REPEAT_GUARD_MS = 1200
TUTORIAL_START_INPUT_GUARD_MS = 650
MAX_LIVES = 3
MAX_HIT_PARTICLES = 40
HEART_SPAWN_COOLDOWN_MIN_MS = 4200
HEART_SPAWN_COOLDOWN_MAX_MS = 6800

# Kid-friendly obstacle pacing.
# These values prevent 3-4 obstacles from appearing in a tight line.
OBSTACLE_MIN_SPAWN_MS = 3400
OBSTACLE_MAX_SPAWN_MS = 4600
OBSTACLE_SPAWN_OFFSET_X = 220
MIN_OBSTACLE_DISTANCE = 760
MAX_ACTIVE_OBSTACLES = 2
PLAYER_DANGER_WIDTH = 680
EARLY_GAME_LOW_ONLY_SCORE = 1800

# ── Floating platforms ────────────────────────────────────────────────────────
PLATFORM_TILE_W = 80
PLATFORM_TILE_H = 40
PLATFORM_MIN_Y = SCREEN_HEIGHT - 110 - 270   # near max-jump height
PLATFORM_MAX_Y = SCREEN_HEIGHT - 110 - 155   # comfortable one-jump height
PLATFORM_MIN_TILES = 2
PLATFORM_MAX_TILES = 4
PLATFORM_MIN_SPAWN_MS = 5200
PLATFORM_MAX_SPAWN_MS = 9000
MAX_ACTIVE_PLATFORMS = 3
PLATFORM_UNLOCK_SCORE = 300

# ── Coins ─────────────────────────────────────────────────────────────────────
COIN_SIZE = 34
COIN_VALUE = 50
COIN_STAR_VALUE = 1
COIN_SPACING = 48
COIN_GROUP_MIN = 3
COIN_GROUP_MAX = 5
COIN_MIN_SPAWN_MS = 2000
COIN_MAX_SPAWN_MS = 4000
MAX_ACTIVE_COINS = 14

# ── Enemies ───────────────────────────────────────────────────────────────────
ENEMY_SIZE = 60
ENEMY_WALK_EXTRA = 1.0          # pixels/frame added to scroll speed
ENEMY_SQUISH_MS = 480
ENEMY_STOMP_BOUNCE = -15
MAX_ACTIVE_ENEMIES = 2
ENEMY_MIN_SPAWN_MS = 6000
ENEMY_MAX_SPAWN_MS = 10500
ENEMY_UNLOCK_SCORE = 1400

# ── Spike hazards ─────────────────────────────────────────────────────────────
SPIKE_SIZE = (88, 46)
SPIKE_MIN_SPAWN_MS = 4200
SPIKE_MAX_SPAWN_MS = 7000
MAX_ACTIVE_SPIKES = 2
SPIKE_UNLOCK_SCORE = 900

# ── Moving platforms ──────────────────────────────────────────────────────────
MOVING_PLATFORM_MIN_SPAWN_MS = 7000
MOVING_PLATFORM_MAX_SPAWN_MS = 11000
MAX_ACTIVE_MOVING_PLATFORMS = 2
MOVING_PLATFORM_UNLOCK_SCORE = 2200
MOVING_PLATFORM_BOB_AMPLITUDE = 34
MOVING_PLATFORM_BOB_SPEED = 0.055

# ── Spring pads ───────────────────────────────────────────────────────────────
SPRING_SIZE = (74, 54)
SPRING_MIN_SPAWN_MS = 5200
SPRING_MAX_SPAWN_MS = 8600
MAX_ACTIVE_SPRINGS = 2
SPRING_UNLOCK_SCORE = 1700
SPRING_BOUNCE_VELOCITY = -24

# ── Mode-based spawn tuning ──────────────────────────────────────────────────
CAMERA_SPAWN_COOLDOWN_SCALE = 1.45
KEYBOARD_SPAWN_COOLDOWN_SCALE = 0.92
CAMERA_DANGER_WIDTH_BONUS = 220
KEYBOARD_DANGER_WIDTH_BONUS = -80

# ── Stomp combo ───────────────────────────────────────────────────────────────
STOMP_COMBO_RESET_MS = 1450
STOMP_CHAIN_SCORES = (100, 200, 400, 800)

MILESTONES = (
    (PLATFORM_UNLOCK_SCORE, "Platforms unlocked"),
    (SPIKE_UNLOCK_SCORE, "Watch for spikes"),
    (ENEMY_UNLOCK_SCORE, "Stomp little runners"),
    (SPRING_UNLOCK_SCORE, "Spring pads unlocked"),
    (MOVING_PLATFORM_UNLOCK_SCORE, "Moving platforms unlocked"),
)

ASSET_DIR = Path(__file__).resolve().parent / "Images" / "FlatBoy" / "png"
KENNEY_PREVIEW_DIR = Path(__file__).resolve().parent / "Images" / "kenney_platformer-kit" / "Previews"
SAVE_FILE = Path(__file__).resolve().parent / "kidrun_save.json"


class SpriteLibrary:
    _cache = {}

    @classmethod
    def load_preview(cls, file_name: str, size: tuple[int, int]):
        key = (file_name, size)
        if key in cls._cache:
            return cls._cache[key]

        file_path = KENNEY_PREVIEW_DIR / file_name
        if not file_path.exists():
            return None

        image = pygame.image.load(file_path.as_posix()).convert_alpha()
        scaled = pygame.transform.smoothscale(image, size)
        cls._cache[key] = scaled
        return scaled


class SoundBank:
    def __init__(self):
        self.enabled = False
        self.sounds = {}

        try:
            if pygame.mixer.get_init() is None:
                pygame.mixer.init(frequency=SOUND_SAMPLE_RATE, size=-16, channels=2)
            self.enabled = True
            self.sounds = {
                "jump": self._make_chirp(520, 760, 0.16, 0.35),
                "duck": self._make_double_tone(360, 300, 0.18, 0.32),
                "hit": self._make_bounce(220, 120, 0.24, 0.38),
                "calibration": self._make_double_tone(660, 880, 0.26, 0.34),
                "coin": self._make_chirp(900, 1200, 0.11, 0.30),
                "stomp": self._make_bounce(280, 180, 0.18, 0.36),
                "spring": self._make_chirp(420, 980, 0.15, 0.34),
            }
        except pygame.error:
            self.enabled = False

    def _shape_channels(self, samples: np.ndarray):
        mixer_config = pygame.mixer.get_init()
        channels = mixer_config[2] if mixer_config is not None else 2
        if channels == 1:
            return samples
        return np.column_stack((samples, samples))

    def _make_sound(self, waveform: np.ndarray):
        clipped = np.clip(waveform * 32767, -32767, 32767).astype(np.int16)
        return pygame.sndarray.make_sound(self._shape_channels(clipped))

    def _make_chirp(self, start_freq: float, end_freq: float, duration: float, volume: float):
        sample_count = int(SOUND_SAMPLE_RATE * duration)
        freqs = np.linspace(start_freq, end_freq, sample_count)
        phase = 2 * np.pi * np.cumsum(freqs) / SOUND_SAMPLE_RATE
        envelope = np.linspace(1.0, 0.0, sample_count) ** 1.8
        waveform = np.sin(phase) * envelope * volume
        return self._make_sound(waveform)

    def _make_double_tone(self, first_freq: float, second_freq: float, duration: float, volume: float):
        half = duration / 2
        sample_count = int(SOUND_SAMPLE_RATE * half)
        t = np.linspace(0, half, sample_count, False)
        envelope = np.linspace(1.0, 0.0, sample_count) ** 2
        first = np.sin(2 * np.pi * first_freq * t) * envelope
        second = np.sin(2 * np.pi * second_freq * t) * envelope
        waveform = np.concatenate((first, second)) * volume
        return self._make_sound(waveform)

    def _make_bounce(self, start_freq: float, end_freq: float, duration: float, volume: float):
        sample_count = int(SOUND_SAMPLE_RATE * duration)
        freqs = np.linspace(start_freq, end_freq, sample_count)
        phase = 2 * np.pi * np.cumsum(freqs) / SOUND_SAMPLE_RATE
        wave_a = np.sin(phase)
        wave_b = np.sign(np.sin(phase * 1.8)) * 0.35
        envelope = np.linspace(1.0, 0.0, sample_count) ** 2.4
        waveform = (wave_a + wave_b) * envelope * volume
        return self._make_sound(waveform)

    def play(self, name: str):
        if not self.enabled:
            return
        sound = self.sounds.get(name)
        if sound is not None:
            sound.play()


class Player:
    def __init__(self, x: int, y: int):
        self.run_frames = self._load_frames("Run")
        self.jump_frames = self._load_frames("Jump")
        self.dead_frames = self._load_frames("Dead")

        self.frame_index = 0.0
        self.image = self.run_frames[0]
        self.rect = self.image.get_rect(midbottom=(x, y))
        self.velocity_y = 0.0

        self.is_jumping = False
        self.is_ducking = False
        self.is_dead = False
        self.must_land_before_death = False
        self.death_anim_finished = False
        self.death_frame_index = 0.0
        self.previous_rect = self.rect.copy()
        self.support_speed = 0.0

        self.stand_height = self.rect.height
        self.duck_height = max(20, int(self.stand_height * 0.58))

    def _load_frames(self, action: str):
        frames = []
        for i in range(1, 16):
            path = ASSET_DIR / f"{action} ({i}).png"
            if path.exists():
                raw = pygame.image.load(path.as_posix()).convert_alpha()
                scaled = pygame.transform.smoothscale(raw, PLAYER_FRAME_SIZE)
                frames.append(scaled)

        if not frames:
            fallback = pygame.Surface(PLAYER_FRAME_SIZE, pygame.SRCALPHA)
            fallback.fill((50, 180, 230))
            frames = [fallback]

        return frames

    def jump(self, velocity: float = JUMP_VELOCITY):
        if not self.is_jumping:
            self.velocity_y = velocity
            self.is_jumping = True
            self.support_speed = 0.0

    def set_duck(self, ducking: bool):
        if self.is_jumping:
            self.is_ducking = False
            return
        self.is_ducking = ducking

    def update(self):
        if self.is_dead:
            self.update_death()
            return

        self.previous_rect = self.rect.copy()
        if self.support_speed:
            self.rect.x -= int(self.support_speed)
            self.support_speed = 0.0

        self.velocity_y += GRAVITY
        self.rect.y += int(self.velocity_y)

        if self.rect.bottom >= GROUND_Y:
            self.rect.bottom = GROUND_Y
            self.velocity_y = 0
            self.is_jumping = False

        self.frame_index += 0.3
        frame_number = int(self.frame_index) % len(self.run_frames)

        if self.is_jumping:
            jump_idx = min(int(self.frame_index) % len(self.jump_frames), len(self.jump_frames) - 1)
            next_image = self.jump_frames[jump_idx]
        else:
            next_image = self.run_frames[frame_number]

        if self.is_ducking and not self.is_jumping:
            next_image = pygame.transform.smoothscale(next_image, (95, self.duck_height))

        previous_bottom = self.rect.bottom
        previous_centerx = self.rect.centerx
        self.image = next_image
        self.rect = self.image.get_rect()
        self.rect.centerx = previous_centerx
        self.rect.bottom = previous_bottom
        if self.rect.top < PLAYER_MIN_TOP:
            self.rect.top = PLAYER_MIN_TOP
            self.velocity_y = max(0, self.velocity_y)

    def start_death(self):
        if self.is_dead:
            return

        self.is_dead = True
        self.is_ducking = False
        self.death_anim_finished = False
        self.death_frame_index = 0.0
        self.must_land_before_death = self.is_jumping

        if not self.must_land_before_death:
            self.velocity_y = 0

    def update_death(self):
        previous_bottom = self.rect.bottom
        previous_centerx = self.rect.centerx

        if self.must_land_before_death:
            self.velocity_y += GRAVITY
            self.rect.y += int(self.velocity_y)

            if self.rect.bottom >= GROUND_Y:
                self.rect.bottom = GROUND_Y
                self.velocity_y = 0
                self.is_jumping = False
                self.must_land_before_death = False

            current_image = self.dead_frames[0]
        else:
            self.death_frame_index = min(self.death_frame_index + DEATH_FRAME_STEP, len(self.dead_frames) - 1)
            current_image = self.dead_frames[int(self.death_frame_index)]

            if int(self.death_frame_index) >= len(self.dead_frames) - 1:
                self.death_anim_finished = True

        self.image = current_image
        self.rect = self.image.get_rect()
        self.rect.centerx = previous_centerx
        self.rect.bottom = previous_bottom

        if self.rect.top < PLAYER_MIN_TOP:
            self.rect.top = PLAYER_MIN_TOP
            self.velocity_y = max(0, self.velocity_y)

        if self.rect.bottom > GROUND_Y:
            self.rect.bottom = GROUND_Y

    def draw(self, surface: pygame.Surface):
        surface.blit(self.image, self.rect)

    def get_hitbox(self):
        return self.rect.inflate(-95, -60)

    def get_previous_hitbox(self):
        return self.previous_rect.inflate(-64, -32)

    def land_on_platform(self, platform_rect: pygame.Rect, platform_speed: float):
        self.rect.bottom = platform_rect.top + 4
        self.velocity_y = 0
        self.is_jumping = False
        self.support_speed = platform_speed


class Obstacle:
    VARIANT_CONFIG = {
        "barrel": {
            "kind": "low",
            "size": (96, 96),
            "ground_offset": 0,
            "hitbox_inflate": (-40, -30),
            "can_land_on": True,
            "platform_inset": (10, 10, 20, 18),
            "file": "barrel.png",
        },
        "crate": {
            "kind": "low",
            "size": (110, 96),
            "ground_offset": 0,
            "hitbox_inflate": (-40, -30),
            "can_land_on": True,
            "platform_inset": (10, 8, 20, 14),
            "file": "crate.png",
        },
        "rocks": {
            "kind": "low",
            "size": (98, 68),
            "ground_offset": 2,
            "hitbox_inflate": (-40, -30),
            "can_land_on": False,
            "file": "rocks.png",
        },
        "mushrooms": {
            "kind": "low",
            "size": (92, 72),
            "ground_offset": 4,
            "hitbox_inflate": (-40, -30),
            "can_land_on": False,
            "file": "mushrooms.png",
        },
        "saw": {
            "kind": "high",
            "size": (92, 92),
            "air_offset": 124,
            "hitbox_inflate": (-40, -30),
            "can_land_on": False,
            "file": "saw.png",
        },
        "bomb": {
            "kind": "high",
            "size": (96, 96),
            "air_offset": 122,
            "hitbox_inflate": (-40, -30),
            "can_land_on": False,
            "file": "bomb.png",
        },
        "sign": {
            "kind": "high",
            "size": (104, 110),
            "air_offset": 118,
            "hitbox_inflate": (-40, -30),
            "can_land_on": False,
            "file": "sign.png",
        },
        "fence": {
            "kind": "high",
            "size": (132, 76),
            "air_offset": 112,
            "hitbox_inflate": (-40, -30),
            "can_land_on": False,
            "file": "fence-low-straight.png",
        },
    }

    def __init__(self, kind: str, x: int):
        candidates = [name for name, config in self.VARIANT_CONFIG.items() if config["kind"] == kind]
        self.variant = random.choice(candidates)
        config = self.VARIANT_CONFIG[self.variant]

        self.kind = kind
        self.speed = INITIAL_SCROLL_SPEED
        self.width, self.height = config["size"]
        self.color = (52, 176, 88) if kind == "low" else (255, 147, 67)
        self.hitbox_inflate = config["hitbox_inflate"]
        self.can_land_on = config["can_land_on"]
        self.platform_inset = config.get("platform_inset")

        if kind == "low":
            ground_offset = config.get("ground_offset", 0)
            self.rect = pygame.Rect(x, GROUND_Y - self.height + ground_offset, self.width, self.height)
        else:
            air_offset = config.get("air_offset", 120)
            self.rect = pygame.Rect(x, GROUND_Y - air_offset, self.width, self.height)

        self.image = self._build_sprite()

    def update(self):
        self.rect.x -= self.speed

    def _build_sprite(self):
        preview_sprite = SpriteLibrary.load_preview(self.VARIANT_CONFIG[self.variant]["file"], (self.width, self.height))
        if preview_sprite is not None:
            return preview_sprite

        sprite = pygame.Surface((self.width, self.height), pygame.SRCALPHA)

        if self.variant == "barrel":
            base = pygame.Rect(0, 0, self.width, self.height)
            pygame.draw.rect(sprite, (138, 92, 52), base, border_radius=16)
            ring = base.inflate(-16, -18)
            pygame.draw.rect(sprite, (188, 142, 92), ring, border_radius=14)
            for offset in (0.25, 0.5, 0.75):
                pygame.draw.line(sprite, (114, 69, 42), (int(self.width * offset), 10), (int(self.width * offset), self.height - 12), 3)
        elif self.variant == "rocks":
            base = pygame.Rect(0, 8, self.width, self.height - 8)
            pygame.draw.ellipse(sprite, (122, 129, 146), base)
            inner = base.inflate(-18, -12)
            pygame.draw.ellipse(sprite, (155, 162, 178), inner)
        elif self.variant == "crate":
            left = pygame.Rect(0, self.height // 3, self.width // 2 + 4, self.height * 2 // 3)
            right = pygame.Rect(self.width // 3, 0, self.width * 2 // 3, self.height * 2 // 3 + 2)
            pygame.draw.rect(sprite, (255, 134, 61), left, border_radius=12)
            pygame.draw.rect(sprite, (255, 220, 92), right, border_radius=12)
            for rect in (left, right):
                stud_y = rect.y + 10
                stud_xs = [rect.x + rect.width // 3, rect.x + rect.width * 2 // 3]
                for stud_x in stud_xs:
                    pygame.draw.circle(sprite, (255, 246, 214), (stud_x, stud_y), 5)
        elif self.variant == "mushrooms":
            body = pygame.Rect(0, 0, self.width, self.height)
            pygame.draw.ellipse(sprite, (234, 193, 94), body.inflate(-10, -10))
            cap_a = pygame.Rect(0, 0, self.width // 2, self.height - 12)
            cap_b = pygame.Rect(self.width // 3, 8, self.width // 2, self.height - 16)
            pygame.draw.ellipse(sprite, (255, 104, 61), cap_a)
            pygame.draw.ellipse(sprite, (255, 220, 92), cap_b)
        elif self.variant == "saw":
            body = pygame.Rect(8, 12, self.width - 18, self.height - 24)
            pygame.draw.ellipse(sprite, (182, 189, 200), body)
            center = body.center
            for angle in range(0, 360, 45):
                vector = pygame.Vector2(1, 0).rotate(angle)
                outer = (center[0] + vector.x * (self.width * 0.42), center[1] + vector.y * (self.height * 0.42))
                left = (center[0] + vector.rotate(12).x * (self.width * 0.28), center[1] + vector.rotate(12).y * (self.height * 0.28))
                right = (center[0] + vector.rotate(-12).x * (self.width * 0.28), center[1] + vector.rotate(-12).y * (self.height * 0.28))
                pygame.draw.polygon(sprite, (210, 216, 224), [outer, left, right])
            pygame.draw.circle(sprite, (92, 99, 110), center, min(self.width, self.height) // 5)
        elif self.variant == "bomb":
            bee = pygame.Rect(12, 10, self.width - 24, self.height - 18)
            pygame.draw.ellipse(sprite, (76, 82, 94), bee)
            fuse = [(bee.right - 18, bee.y + 8), (bee.right - 2, bee.y - 6), (bee.right + 10, bee.y + 2)]
            pygame.draw.lines(sprite, (224, 177, 99), False, fuse, 4)
            pygame.draw.circle(sprite, (255, 204, 77), (bee.right + 8, bee.y + 1), 6)
        elif self.variant == "sign":
            branch = pygame.Rect(0, self.height // 3, self.width, self.height // 2)
            pygame.draw.rect(sprite, (155, 104, 62), (self.width // 2 - 6, self.height // 3, 12, self.height * 2 // 3), border_radius=4)
            board = pygame.Rect(6, 0, self.width - 12, self.height // 2)
            pygame.draw.rect(sprite, (247, 208, 124), board, border_radius=10)
            pygame.draw.rect(sprite, (171, 116, 66), board, 4, border_radius=10)
            pygame.draw.line(sprite, (171, 116, 66), (18, board.centery), (board.right - 18, board.centery), 4)
        elif self.variant == "fence":
            cloud = pygame.Rect(0, 8, self.width, self.height - 10)
            plank_width = max(12, self.width // 5)
            for i in range(4):
                x = 4 + i * (plank_width + 6)
                plank = pygame.Rect(x, 6, plank_width, self.height - 10)
                pygame.draw.rect(sprite, (198, 151, 92), plank, border_radius=6)
            rail_top = pygame.Rect(0, self.height // 3, self.width, 8)
            rail_bottom = pygame.Rect(0, self.height * 2 // 3, self.width, 8)
            pygame.draw.rect(sprite, (160, 115, 74), rail_top, border_radius=4)
            pygame.draw.rect(sprite, (160, 115, 74), rail_bottom, border_radius=4)
        else:
            body = pygame.Rect(0, 0, self.width, self.height)
            pygame.draw.rect(sprite, self.color, body, border_radius=10)
            pygame.draw.rect(sprite, (255, 237, 120), body.inflate(-12, -12), border_radius=8)

        shadow = pygame.Surface((self.width, max(10, self.height // 4)), pygame.SRCALPHA)
        pygame.draw.ellipse(shadow, (0, 0, 0, 45), shadow.get_rect())
        sprite.blit(shadow, (0, self.height - shadow.get_height()))
        return sprite

    def draw(self, surface: pygame.Surface):
        surface.blit(self.image, self.rect)

    def get_hitbox(self):
        return self.rect.inflate(*self.hitbox_inflate)

    def get_platform_rect(self):
        if not self.can_land_on:
            return None
        inset_left, inset_top, inset_x, inset_bottom = self.platform_inset
        return pygame.Rect(
            self.rect.x + inset_left,
            self.rect.y + inset_top,
            self.rect.width - inset_x,
            max(10, self.rect.height - inset_bottom - inset_top),
        )

    @property
    def is_offscreen(self):
        return self.rect.right < -10


class HeartPickup:
    def __init__(self, x: int, y: int, icon: pygame.Surface | None = None):
        self.speed = INITIAL_SCROLL_SPEED
        self.rect = pygame.Rect(x, y, 40, 40)
        self.image = None
        self.phase = random.uniform(0, math.tau)
        self.base_y = float(y)
        if icon is not None:
            self.image = pygame.transform.smoothscale(icon, (40, 40))

    def update(self):
        self.rect.x -= int(self.speed)
        self.phase += 0.09
        self.rect.y = int(self.base_y + math.sin(self.phase) * 4)

    def draw(self, surface: pygame.Surface):
        if self.image is not None:
            surface.blit(self.image, self.rect)
            return

        heart_surface = pygame.Surface((40, 40), pygame.SRCALPHA)
        pygame.draw.circle(heart_surface, (255, 68, 98), (13, 14), 8)
        pygame.draw.circle(heart_surface, (255, 68, 98), (27, 14), 8)
        pygame.draw.polygon(heart_surface, (255, 68, 98), [(5, 19), (35, 19), (20, 36)])
        surface.blit(heart_surface, self.rect)

    def get_hitbox(self):
        return self.rect.inflate(-8, -8)

    @property
    def is_offscreen(self):
        return self.rect.right < -10


# ─────────────────────────────────────────────────────────────────────────────
# FloatingPlatform
# ─────────────────────────────────────────────────────────────────────────────
class FloatingPlatform:
    """A grass-block platform that scrolls in from the right.

    Built from tiled kenney grass blocks; falls back to a coloured rect if the
    preview image is missing.
    """

    TILE_W = PLATFORM_TILE_W
    TILE_H = PLATFORM_TILE_H

    def __init__(self, x: int, y: int, tiles: int = 2):
        self.tiles = tiles
        self.speed = INITIAL_SCROLL_SPEED
        width = self.TILE_W * tiles
        self.rect = pygame.Rect(x, y, width, self.TILE_H)
        self._tile_img = self._load_tile()
        self.image = self._build_image(width)

    def _load_tile(self) -> pygame.Surface:
        for fname in ("platform.png", "block-grass-low.png", "block-grass.png"):
            img = SpriteLibrary.load_preview(fname, (self.TILE_W, self.TILE_H))
            if img is not None:
                return img
        surf = pygame.Surface((self.TILE_W, self.TILE_H), pygame.SRCALPHA)
        pygame.draw.rect(surf, (82, 198, 86), surf.get_rect(), border_radius=8)
        pygame.draw.rect(surf, (108, 224, 128), surf.get_rect().inflate(-12, -12), border_radius=6)
        return surf

    def _build_image(self, width: int) -> pygame.Surface:
        surf = pygame.Surface((width, self.TILE_H), pygame.SRCALPHA)
        for i in range(self.tiles):
            surf.blit(self._tile_img, (i * self.TILE_W, 0))
        return surf

    def update(self):
        self.rect.x -= int(self.speed)

    def draw(self, surface: pygame.Surface):
        surface.blit(self.image, self.rect)

    def get_platform_rect(self) -> pygame.Rect:
        return pygame.Rect(self.rect.x + 4, self.rect.y, self.rect.width - 8, 14)

    @property
    def is_offscreen(self) -> bool:
        return self.rect.right < -10


# ─────────────────────────────────────────────────────────────────────────────
# Coin
# ─────────────────────────────────────────────────────────────────────────────
class Coin:
    """Gold coin that bobs up and down and is collected on contact."""

    SIZE = (COIN_SIZE, COIN_SIZE)

    def __init__(self, x: int, y: int):
        self.speed = INITIAL_SCROLL_SPEED
        self.rect = pygame.Rect(x, y, *self.SIZE)
        self.base_y = float(y)
        self.phase = random.uniform(0, math.tau)
        self.collected = False
        self._image = SpriteLibrary.load_preview("coin-gold.png", self.SIZE)

    def update(self):
        self.rect.x -= int(self.speed)
        self.phase += 0.10
        self.rect.y = int(self.base_y + math.sin(self.phase) * 5)

    def draw(self, surface: pygame.Surface):
        if self.collected:
            return
        if self._image is not None:
            surface.blit(self._image, self.rect)
        else:
            cx, cy = self.rect.center
            pygame.draw.circle(surface, (255, 215, 0), (cx, cy), self.SIZE[0] // 2)
            pygame.draw.circle(surface, (255, 245, 130), (cx - 4, cy - 4), self.SIZE[0] // 5)

    def get_hitbox(self) -> pygame.Rect:
        return self.rect.inflate(-10, -10)

    @property
    def is_offscreen(self) -> bool:
        return self.rect.right < -10


# ─────────────────────────────────────────────────────────────────────────────
# Enemy
# ─────────────────────────────────────────────────────────────────────────────
class Enemy:
    """Goomba-style enemy that walks left on the ground.

    Can be **stomped** (player lands on top) for bonus points, or causes the
    player to lose a life on side contact.
    """

    NORMAL_SIZE = (ENEMY_SIZE, ENEMY_SIZE)
    SQUISH_SIZE = (ENEMY_SIZE + 22, ENEMY_SIZE // 2)

    _CHAR_FILES = [
        "character-oobi.png",
        "character-oopi.png",
        "character-oodi.png",
        "character-oozi.png",
        "character-ooli.png",
    ]

    def __init__(self, x: int):
        self.speed = INITIAL_SCROLL_SPEED
        self.rect = pygame.Rect(x, GROUND_Y - self.NORMAL_SIZE[1], *self.NORMAL_SIZE)
        self.squished = False
        self.squish_at = 0
        self.dead = False

        char_file = random.choice(self._CHAR_FILES)
        self._image = SpriteLibrary.load_preview(char_file, self.NORMAL_SIZE)
        self._squish_image: pygame.Surface | None = None
        if self._image is not None:
            self._squish_image = pygame.transform.smoothscale(self._image, self.SQUISH_SIZE)

    def update(self, now: int):
        if self.dead:
            return
        self.rect.x -= int(self.speed + ENEMY_WALK_EXTRA)
        if self.squished and (now - self.squish_at) > ENEMY_SQUISH_MS:
            self.dead = True

    def stomp(self, now: int):
        self.squished = True
        self.squish_at = now

    def draw(self, surface: pygame.Surface):
        if self.dead:
            return
        if self.squished:
            img = self._squish_image
            if img is not None:
                r = img.get_rect(midbottom=self.rect.midbottom)
                surface.blit(img, r)
            else:
                pygame.draw.ellipse(
                    surface,
                    (200, 80, 60),
                    pygame.Rect(self.rect.x - 10, self.rect.bottom - self.SQUISH_SIZE[1], *self.SQUISH_SIZE),
                )
        else:
            if self._image is not None:
                surface.blit(self._image, self.rect)
            else:
                pygame.draw.rect(surface, (200, 80, 60), self.rect, border_radius=10)
                pygame.draw.circle(surface, (255, 240, 200), (self.rect.centerx, self.rect.centery - 10), 14)

    def get_hitbox(self) -> pygame.Rect:
        return self.rect.inflate(-18, -14)

    def get_stomp_zone(self) -> pygame.Rect:
        """Top strip used to detect the player stomping from above."""
        return pygame.Rect(self.rect.x + 8, self.rect.y - 2, self.rect.width - 16, 20)

    @property
    def is_offscreen(self) -> bool:
        return self.rect.right < -10


class SpikeHazard:
    """Ground spike trap that damages on contact."""

    def __init__(self, x: int):
        self.speed = INITIAL_SCROLL_SPEED
        self.width, self.height = SPIKE_SIZE
        self.rect = pygame.Rect(x, GROUND_Y - self.height + 6, self.width, self.height)
        self._image = SpriteLibrary.load_preview("trap-spikes.png", (self.width, self.height))

    def update(self):
        self.rect.x -= int(self.speed)

    def draw(self, surface: pygame.Surface):
        if self._image is not None:
            surface.blit(self._image, self.rect)
            return

        # Fallback triangular spikes.
        base = pygame.Rect(self.rect.x, self.rect.bottom - 14, self.rect.width, 14)
        pygame.draw.rect(surface, (145, 125, 95), base, border_radius=4)
        tooth_w = max(12, self.rect.width // 5)
        for i in range(5):
            x0 = self.rect.x + i * tooth_w
            points = [(x0 + 2, self.rect.bottom - 14), (x0 + tooth_w // 2, self.rect.y), (x0 + tooth_w - 2, self.rect.bottom - 14)]
            pygame.draw.polygon(surface, (206, 210, 214), points)

    def get_hitbox(self) -> pygame.Rect:
        return self.rect.inflate(-18, -12)

    @property
    def is_offscreen(self) -> bool:
        return self.rect.right < -10


class MovingPlatform:
    """Scrollable platform with a gentle vertical bobbing motion."""

    def __init__(self, x: int, y: int, tiles: int):
        self.tiles = tiles
        self.speed = INITIAL_SCROLL_SPEED
        self.base_y = float(y)
        self.phase = random.uniform(0, math.tau)
        self.width = PLATFORM_TILE_W * tiles
        self.height = PLATFORM_TILE_H
        self.rect = pygame.Rect(x, y, self.width, self.height)

        tile = SpriteLibrary.load_preview("platform-overhang.png", (PLATFORM_TILE_W, PLATFORM_TILE_H))
        if tile is None:
            tile = SpriteLibrary.load_preview("platform.png", (PLATFORM_TILE_W, PLATFORM_TILE_H))
        self._tile = tile
        self._image = self._build_image()

    def _build_image(self) -> pygame.Surface:
        surf = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        if self._tile is not None:
            for i in range(self.tiles):
                surf.blit(self._tile, (i * PLATFORM_TILE_W, 0))
            return surf

        pygame.draw.rect(surf, (138, 168, 198), surf.get_rect(), border_radius=8)
        pygame.draw.rect(surf, (186, 211, 232), surf.get_rect().inflate(-10, -10), border_radius=7)
        return surf

    def update(self):
        self.rect.x -= int(self.speed)
        self.phase += MOVING_PLATFORM_BOB_SPEED
        self.rect.y = int(self.base_y + math.sin(self.phase) * MOVING_PLATFORM_BOB_AMPLITUDE)

    def draw(self, surface: pygame.Surface):
        surface.blit(self._image, self.rect)

    def get_platform_rect(self) -> pygame.Rect:
        return pygame.Rect(self.rect.x + 5, self.rect.y, self.rect.width - 10, 14)

    @property
    def is_offscreen(self) -> bool:
        return self.rect.right < -10


class SpringPad:
    """Ground spring that launches the player upward when landed on."""

    def __init__(self, x: int):
        self.speed = INITIAL_SCROLL_SPEED
        self.width, self.height = SPRING_SIZE
        self.rect = pygame.Rect(x, GROUND_Y - self.height + 8, self.width, self.height)
        self._image = SpriteLibrary.load_preview("spring.png", (self.width, self.height))

    def update(self):
        self.rect.x -= int(self.speed)

    def draw(self, surface: pygame.Surface):
        if self._image is not None:
            surface.blit(self._image, self.rect)
            return

        base = pygame.Rect(self.rect.x + 4, self.rect.bottom - 14, self.rect.width - 8, 12)
        coil = pygame.Rect(self.rect.x + 14, self.rect.y + 10, self.rect.width - 28, self.rect.height - 18)
        pygame.draw.rect(surface, (204, 74, 74), base, border_radius=6)
        pygame.draw.rect(surface, (222, 222, 226), coil, border_radius=6)
        for i in range(3):
            y = coil.y + 6 + i * 10
            pygame.draw.line(surface, (134, 134, 140), (coil.x + 2, y), (coil.right - 2, y), 2)

    def get_bounce_rect(self) -> pygame.Rect:
        return pygame.Rect(self.rect.x + 8, self.rect.y + 2, self.rect.width - 16, 14)

    @property
    def is_offscreen(self) -> bool:
        return self.rect.right < -10


class KidRunGame:
    def __init__(self, action_source):
        self.action_source = action_source
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("KidRun - Phase 3")
        self.clock = pygame.time.Clock()
        self.sound_bank = SoundBank()

        self.title_font = pygame.font.SysFont("consolas", 54, bold=True)
        self.ui_font = pygame.font.SysFont("consolas", 30, bold=True)
        self.pose_font = pygame.font.SysFont("consolas", 22, bold=True)
        self.small_font = pygame.font.SysFont("consolas", 18, bold=True)

        self.player, self.obstacles, self.score, self.game_state, self.last_spawn_time = self.reset_game()
        self.game_state = "mode_select"
        self.previous_game_state = "running"
        self.bg_offset = 0
        self.ground_offset = 0
        self.death_finished_at = None
        self.hit_flash_until = 0
        self.shake_until = 0
        self.invulnerable_until = 0
        self.scroll_speed = INITIAL_SCROLL_SPEED
        self.current_action = "IDLE"
        self.last_action = "IDLE"
        self.last_action_change_at = 0
        self.action_history = ["IDLE"]
        self.last_calibrated_state = self.action_source.calibrated
        self.stars = 0
        self.star_progress = 0.0
        self.dust_particles = []
        self.feedback_popups = []
        self.lives = MAX_LIVES
        self.heart_pickups = []
        self.hit_particles = []
        self.last_heart_spawn_time = 0
        self.star_icon = SpriteLibrary.load_preview("star.png", (30, 30))
        self.heart_icon = SpriteLibrary.load_preview("heart.png", (28, 28))
        self.coin_icon = SpriteLibrary.load_preview("coin-gold.png", (24, 24))

        self.platforms: list[FloatingPlatform] = []
        self.moving_platforms: list[MovingPlatform] = []
        self.springs: list[SpringPad] = []
        self.coins: list[Coin] = []
        self.enemies: list[Enemy] = []
        self.spikes: list[SpikeHazard] = []
        self.last_platform_spawn_time = 0
        self.last_moving_platform_spawn_time = 0
        self.last_spring_spawn_time = 0
        self.last_coin_spawn_time = 0
        self.last_enemy_spawn_time = 0
        self.last_spike_spawn_time = 0
        self.coin_count = 0
        self.stomp_combo = 0
        self.last_stomp_at = 0
        self.unlocked_milestones = set()
        self.high_score = self.load_high_score()
        self.saved_game_over_score = None
        self.camera_tracking_lost_at = None
        self.tutorial_steps = [
            ("JUMP", "Jump once"),
            ("DUCK", "Duck once"),
            ("RUN", "Stand ready"),
        ]
        self.tutorial_index = 0
        self.tutorial_step_done_at = 0
        self.jump_action_consumed = False
        self.tutorial_input_ready_at = 0

        self.mode_choice_index = 1 if self.action_source.enabled else 0
        self.last_mode_select_action = "IDLE"
        self.last_mode_select_action_at = 0

    def load_high_score(self) -> int:
        try:
            data = json.loads(SAVE_FILE.read_text(encoding="utf-8"))
            return max(0, int(data.get("high_score", 0)))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return 0

    def save_high_score(self):
        try:
            SAVE_FILE.write_text(json.dumps({"high_score": self.high_score}, indent=2), encoding="utf-8")
        except OSError:
            pass

    def add_feedback(self, text: str, pos: tuple[int, int], color=(31, 30, 28), life: int = 54):
        self.feedback_popups.append(
            {
                "text": text,
                "x": float(pos[0]),
                "y": float(pos[1]),
                "vy": -0.55,
                "life": life,
                "max_life": life,
                "color": color,
            }
        )
        self.feedback_popups = self.feedback_popups[-8:]

    def update_feedback(self):
        updated = []
        for popup in self.feedback_popups:
            popup["y"] += popup["vy"]
            popup["life"] -= 1
            if popup["life"] > 0:
                updated.append(popup)
        self.feedback_popups = updated

    def draw_feedback(self):
        for popup in self.feedback_popups:
            alpha = int(255 * popup["life"] / popup["max_life"])
            text = self.small_font.render(popup["text"], True, popup["color"])
            surf = pygame.Surface((text.get_width() + 12, text.get_height() + 8), pygame.SRCALPHA)
            surf.fill((255, 248, 219, max(0, min(190, alpha))))
            surf.blit(text, (6, 4))
            self.screen.blit(surf, surf.get_rect(center=(int(popup["x"]), int(popup["y"]))))

    def toggle_pause(self):
        if self.game_state == "paused":
            self.game_state = self.previous_game_state
            return
        if self.game_state == "running":
            self.previous_game_state = self.game_state
            self.game_state = "paused"

    def enter_mode_select(self):
        self.game_state = "mode_select"
        if self.action_source.enabled:
            self.action_source.set_input_mode("camera")
        if not self.action_source.enabled:
            self.mode_choice_index = 0
        self.current_action = "IDLE"
        self.last_mode_select_action = "IDLE"
        self.last_mode_select_action_at = 0

    def _selected_mode(self):
        return "camera" if self.mode_choice_index == 1 else "keyboard"

    def _spawn_cooldown_scale(self) -> float:
        if self.action_source.input_mode == "camera":
            return CAMERA_SPAWN_COOLDOWN_SCALE
        return KEYBOARD_SPAWN_COOLDOWN_SCALE

    def _danger_zone_width(self) -> int:
        width_bonus = CAMERA_DANGER_WIDTH_BONUS if self.action_source.input_mode == "camera" else KEYBOARD_DANGER_WIDTH_BONUS
        return max(420, PLAYER_DANGER_WIDTH + width_bonus)

    def _scaled_cooldown(self, min_ms: int, max_ms: int) -> int:
        scale = self._spawn_cooldown_scale()
        return random.randint(int(min_ms * scale), int(max_ms * scale))

    def _next_stomp_score(self, now: int) -> int:
        if now - self.last_stomp_at > STOMP_COMBO_RESET_MS:
            self.stomp_combo = 0

        self.stomp_combo += 1
        self.last_stomp_at = now
        idx = min(self.stomp_combo - 1, len(STOMP_CHAIN_SCORES) - 1)
        return STOMP_CHAIN_SCORES[idx]

    def confirm_mode_selection(self):
        selected_mode = self._selected_mode()
        if selected_mode == "camera" and not self.action_source.enabled:
            return

        if not self.action_source.set_input_mode(selected_mode):
            return

        self.restart()
        if selected_mode == "camera":
            self.game_state = "tutorial"
            self.tutorial_input_ready_at = pygame.time.get_ticks() + TUTORIAL_START_INPUT_GUARD_MS
        self.last_calibrated_state = self.action_source.calibrated

    def update_camera_tutorial(self, now: int, action: str):
        if not self.action_source.calibrated:
            return
        if not self.action_source.body_visible:
            self.camera_tracking_lost_at = now
            return
        if now < self.tutorial_input_ready_at:
            return
        if self.tutorial_index >= len(self.tutorial_steps):
            self.game_state = "running"
            return

        expected_action = self.tutorial_steps[self.tutorial_index][0]
        matched = action == expected_action
        if expected_action == "RUN":
            matched = action in {"RUN", "IDLE"}

        if matched:
            self.tutorial_index += 1
            self.tutorial_step_done_at = now
            self.sound_bank.play("coin")

        if self.tutorial_index >= len(self.tutorial_steps):
            self.add_feedback("Go!", (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2 - 110), (31, 30, 28), 70)
            self.jump_action_consumed = action == "JUMP"
            self.game_state = "running"

    def is_camera_tracking_safe(self, now: int) -> bool:
        if self.action_source.input_mode != "camera":
            return True
        if not self.action_source.enabled or not self.action_source.calibrated:
            return False
        if self.action_source.body_visible:
            self.camera_tracking_lost_at = None
            return True
        if self.camera_tracking_lost_at is None:
            self.camera_tracking_lost_at = now
        return False

    def handle_mode_select_action(self, action: str, now: int):
        if action not in {"JUMP", "DUCK"}:
            return

        if action == self.last_mode_select_action and now - self.last_mode_select_action_at < MODE_SELECT_REPEAT_GUARD_MS:
            return

        if now - self.last_mode_select_action_at < MODE_SELECT_ACTION_COOLDOWN_MS:
            return

        self.last_mode_select_action = action
        self.last_mode_select_action_at = now

        if action == "DUCK":
            self.mode_choice_index = 0
        elif action == "JUMP":
            self.confirm_mode_selection()

    def reset_game(self):
        return Player(160, GROUND_Y), [], 0, "running", 0

    def is_invulnerable(self, now: int) -> bool:
        return now < self.invulnerable_until

    def take_hit(self, now: int, source_rect: pygame.Rect) -> bool:
        if self.is_invulnerable(now):
            return False

        self.lives -= 1
        self.stomp_combo = 0
        self.hit_flash_until = now + HIT_FLASH_MS
        self.shake_until = now + SHAKE_MS
        self.invulnerable_until = now + INVULNERABILITY_MS
        self.sound_bank.play("hit")
        self.spawn_hit_explosion(source_rect.center)
        self.add_feedback("-1 heart", (self.player.rect.centerx, self.player.rect.top + 16), (210, 72, 72), 58)

        if self.lives <= 0:
            self.game_state = "dying"
            self.player.start_death()
            return True

        return True

    def check_milestones(self):
        for threshold, message in MILESTONES:
            if self.score >= threshold and threshold not in self.unlocked_milestones:
                self.unlocked_milestones.add(threshold)
                self.add_feedback(message, (SCREEN_WIDTH // 2, 118), (31, 30, 28), 110)

    def spawn_obstacle(self, now: int):
        # 1) Hard cap: never allow a crowded line of obstacles.
        # For body/camera control, one active challenge + one upcoming challenge feels best.
        if len(self.obstacles) >= MAX_ACTIVE_OBSTACLES:
            return

        # 2) Time gap between obstacle spawns.
        if now - self.last_spawn_time < self._scaled_cooldown(
            OBSTACLE_MIN_SPAWN_MS,
            OBSTACLE_MAX_SPAWN_MS,
        ):
            return

        # 3) Do not spawn a new obstacle while the kid is already dealing with one.
        danger_zone = pygame.Rect(
            self.player.rect.x,
            0,
            self._danger_zone_width(),
            SCREEN_HEIGHT,
        )
        for obstacle in self.obstacles:
            if danger_zone.colliderect(obstacle.rect):
                return

        # 4) Keep strong horizontal distance between obstacles.
        new_spawn_x = SCREEN_WIDTH + OBSTACLE_SPAWN_OFFSET_X
        if self.obstacles:
            rightmost_obstacle = max(self.obstacles, key=lambda obs: obs.rect.x)
            if new_spawn_x - rightmost_obstacle.rect.x < MIN_OBSTACLE_DISTANCE:
                return

        # 5) Early game should teach only one action first: jump.
        kind = "low" if self.score < EARLY_GAME_LOW_ONLY_SCORE else random.choice(["low", "high"])

        obstacle = Obstacle(kind, new_spawn_x)
        obstacle.speed = self.scroll_speed
        self.obstacles.append(obstacle)
        self.last_spawn_time = now

    def draw_scrolling_background(self):
        self.screen.fill((126, 218, 255))

        pygame.draw.circle(self.screen, (255, 216, 86), (SCREEN_WIDTH - 100, 95), 52)
        pygame.draw.circle(self.screen, (255, 243, 170), (SCREEN_WIDTH - 112, 82), 18)

        hill_color = (108, 214, 128)
        hill_color_back = (155, 231, 162)
        cloud_color = (250, 253, 255)

        for i in range(4):
            hill_x = (i * 280 - self.bg_offset * 0.25) % (SCREEN_WIDTH + 320) - 160
            pygame.draw.ellipse(self.screen, hill_color_back, (hill_x, GROUND_Y - 130, 320, 180))
            pygame.draw.ellipse(self.screen, hill_color, (hill_x + 40, GROUND_Y - 92, 280, 150))

        for i in range(6):
            cloud_x = (i * 220 - self.bg_offset * 0.45) % (SCREEN_WIDTH + 140) - 70
            cloud_y = 60 + (i % 3) * 35
            pygame.draw.ellipse(self.screen, cloud_color, (cloud_x, cloud_y, 78, 28))
            pygame.draw.ellipse(self.screen, cloud_color, (cloud_x + 26, cloud_y - 10, 58, 32))

        for i in range(12):
            sparkle_x = (i * 91 - self.bg_offset * 0.35) % SCREEN_WIDTH
            sparkle_y = 40 + (i % 4) * 28
            pygame.draw.circle(self.screen, (255, 255, 255), (sparkle_x, sparkle_y), 3)

        for i in range(5):
            shrub_x = (i * 240 - self.bg_offset * 0.7) % (SCREEN_WIDTH + 180) - 90
            shrub_y = GROUND_Y - 32
            pygame.draw.ellipse(self.screen, (82, 198, 86), (shrub_x, shrub_y, 110, 54))
            pygame.draw.ellipse(self.screen, (108, 214, 128), (shrub_x + 18, shrub_y - 14, 80, 48))

    def draw_scrolling_ground(self):
        ground_rect = pygame.Rect(0, GROUND_Y, SCREEN_WIDTH, SCREEN_HEIGHT - GROUND_Y)
        pygame.draw.rect(self.screen, (244, 184, 96), ground_rect)

        grass_rect = pygame.Rect(0, GROUND_Y - 18, SCREEN_WIDTH, 24)
        pygame.draw.rect(self.screen, (82, 198, 86), grass_rect)

        stripe_color = (233, 156, 67)
        for i in range(0, SCREEN_WIDTH + 80, 42):
            x = (i - self.ground_offset) % (SCREEN_WIDTH + 42) - 21
            pygame.draw.line(self.screen, stripe_color, (x, GROUND_Y + 4), (x + 18, SCREEN_HEIGHT), 3)

    def draw_score(self):
        score_text = self.ui_font.render(f"Score: {self.score}", True, (20, 27, 39))
        self.screen.blit(score_text, (24, 20))

    def draw_best_score(self):
        panel = pygame.Rect(SCREEN_WIDTH - 188, 18, 150, 46)
        pygame.draw.rect(self.screen, (255, 248, 219), panel, border_radius=12)
        pygame.draw.rect(self.screen, (255, 189, 91), panel, 2, border_radius=12)
        label = self.small_font.render("BEST", True, (91, 82, 68))
        value = self.pose_font.render(str(max(self.high_score, self.score)), True, (31, 30, 28))
        self.screen.blit(label, (panel.x + 14, panel.y + 6))
        self.screen.blit(value, (panel.x + 68, panel.y + 12))

    def draw_top_hud(self):
        hud = pygame.Rect(300, 14, 370, 82)
        pygame.draw.rect(self.screen, (255, 248, 219), hud, border_radius=20)
        pygame.draw.rect(self.screen, (255, 189, 91), hud, 3, border_radius=20)

        score = self.pose_font.render(f"Score {self.score}", True, (31, 30, 28))
        stars = self.pose_font.render(f"Stars {self.stars}", True, (31, 30, 28))
        coins = self.pose_font.render(f"Coins {self.coin_count}", True, (31, 30, 28))
        prompt_text = self._get_prompt_text()
        prompt = self.pose_font.render(prompt_text, True, (31, 30, 28))
        speed_label = self.pose_font.render("Speed", True, (31, 30, 28))

        if self.star_icon is not None:
            self.screen.blit(self.star_icon, (hud.x + 102, hud.y + 10))

        self.screen.blit(score, (hud.x + 18, hud.y + 14))
        self.screen.blit(stars, (hud.x + 140, hud.y + 14))
        self.screen.blit(coins, (hud.x + 250, hud.y + 14))
        self.screen.blit(prompt, (hud.x + 18, hud.y + 44))
        self.screen.blit(speed_label, (hud.right - 108, hud.y + 14))

        if self.stomp_combo > 1:
            combo_text = self.pose_font.render(f"Combo x{self.stomp_combo}", True, (204, 92, 56))
            self.screen.blit(combo_text, (hud.x + 190, hud.y + 44))

        slot_size = 27
        slot_y = hud.y + 11
        slot_start_x = hud.right - 154
        for i in range(MAX_LIVES):
            slot_rect = pygame.Rect(slot_start_x + i * 30, slot_y, slot_size, slot_size)
            pygame.draw.rect(self.screen, (244, 236, 214), slot_rect, border_radius=7)
            pygame.draw.rect(self.screen, (169, 154, 130), slot_rect, 1, border_radius=7)

            if i < self.lives:
                if self.heart_icon is not None:
                    heart = pygame.transform.smoothscale(self.heart_icon, (23, 23))
                    self.screen.blit(heart, (slot_rect.x + 2, slot_rect.y + 2))
                else:
                    pygame.draw.circle(self.screen, (255, 68, 98), (slot_rect.x + 8, slot_rect.y + 10), 5)
                    pygame.draw.circle(self.screen, (255, 68, 98), (slot_rect.x + 15, slot_rect.y + 10), 5)
                    pygame.draw.polygon(self.screen, (255, 68, 98), [(slot_rect.x + 4, slot_rect.y + 13), (slot_rect.x + 19, slot_rect.y + 13), (slot_rect.x + 11, slot_rect.y + 21)])
            else:
                pygame.draw.circle(self.screen, (167, 161, 152), (slot_rect.x + 8, slot_rect.y + 10), 5)
                pygame.draw.circle(self.screen, (167, 161, 152), (slot_rect.x + 15, slot_rect.y + 10), 5)
                pygame.draw.polygon(self.screen, (167, 161, 152), [(slot_rect.x + 4, slot_rect.y + 13), (slot_rect.x + 19, slot_rect.y + 13), (slot_rect.x + 11, slot_rect.y + 21)])

        meter = pygame.Rect(hud.right - 108, hud.y + 44, 86, 18)
        fill_ratio = (self.scroll_speed - INITIAL_SCROLL_SPEED) / max(0.01, MAX_SCROLL_SPEED - INITIAL_SCROLL_SPEED)
        pygame.draw.rect(self.screen, (231, 226, 209), meter, border_radius=9)
        pygame.draw.rect(self.screen, (58, 56, 54), meter, 2, border_radius=9)
        fill = meter.inflate(-4, -4)
        fill.width = max(12, int(fill.width * min(1.0, max(0.0, fill_ratio))))
        pygame.draw.rect(self.screen, (255, 171, 76), fill, border_radius=7)

    def _get_prompt_text(self):
        if self.action_source.input_mode == "camera" and not self.action_source.body_visible:
            return "Step into camera view"
        if self.game_state == "tutorial":
            return "Practice your moves"
        if self.current_action == "IDLE":
            return "Jog to wake the jungle"
        if not self.obstacles:
            return "Collect stars while you run"

        closest = min(self.obstacles, key=lambda obstacle: obstacle.rect.x)
        if closest.rect.x - self.player.rect.x < 420:
            return "Duck now!" if closest.kind == "high" else "Jump now!"
        return "Keep moving for sparkles"

    def draw_pose_hud(self):
        calibrating = self.action_source.enabled and not self.action_source.calibrated
        waiting_for_run = self.game_state == "running" and self.current_action == "IDLE" and not calibrating
        if waiting_for_run:
            if self.action_source.input_mode == "keyboard":
                prompt_text = "Use arrows/WASD to start"
            else:
                prompt_text = "Step back into view"
            prompt = self.pose_font.render(prompt_text, True, (20, 27, 39))
            self.screen.blit(prompt, (24, 56))

        status_bg = pygame.Rect(20, SCREEN_HEIGHT - 52, 620, 34)
        pygame.draw.rect(self.screen, (247, 241, 227), status_bg, border_radius=8)
        pygame.draw.rect(self.screen, (58, 56, 54), status_bg, 2, border_radius=8)
        status = self.pose_font.render(self.action_source.status_text, True, (31, 30, 28))
        self.screen.blit(status, (30, SCREEN_HEIGHT - 45))

    def draw_big_action_prompt(self):
        if self.game_state != "running":
            return
        if not self.obstacles:
            return

        closest = min(self.obstacles, key=lambda obstacle: obstacle.rect.x)
        distance = closest.rect.x - self.player.rect.x
        if distance < 80 or distance > 520:
            return

        action = "DUCK" if closest.kind == "high" else "JUMP"
        panel = pygame.Rect(0, 0, 180, 96)
        panel.center = (SCREEN_WIDTH // 2, 126)
        fill = (255, 224, 126) if action == "JUMP" else (132, 205, 255)
        pygame.draw.rect(self.screen, fill, panel, border_radius=18)
        pygame.draw.rect(self.screen, (58, 56, 54), panel, 3, border_radius=18)

        cx = panel.left + 48
        cy = panel.centery
        if action == "JUMP":
            pygame.draw.polygon(self.screen, (31, 30, 28), [(cx, cy - 30), (cx - 24, cy + 4), (cx - 8, cy + 4), (cx - 8, cy + 28), (cx + 8, cy + 28), (cx + 8, cy + 4), (cx + 24, cy + 4)])
        else:
            pygame.draw.polygon(self.screen, (31, 30, 28), [(cx, cy + 30), (cx - 24, cy - 4), (cx - 8, cy - 4), (cx - 8, cy - 28), (cx + 8, cy - 28), (cx + 8, cy - 4), (cx + 24, cy - 4)])

        label = self.ui_font.render(action, True, (31, 30, 28))
        self.screen.blit(label, label.get_rect(midleft=(panel.left + 86, panel.centery)))

    def update_action_debug(self, action: str, now: int):
        self.current_action = action
        if action == self.last_action:
            return

        self.last_action = action
        self.last_action_change_at = now
        self.action_history.append(action)
        if len(self.action_history) > ACTION_HISTORY_LIMIT:
            self.action_history.pop(0)

        if action == "JUMP":
            self.sound_bank.play("jump")
        elif action == "DUCK":
            self.sound_bank.play("duck")

    def draw_action_debug(self, now: int):
        panel = pygame.Rect(SCREEN_WIDTH - 176, 16, 144, 78)
        pygame.draw.rect(self.screen, (247, 241, 227), panel, border_radius=10)
        pygame.draw.rect(self.screen, (58, 56, 54), panel, 2, border_radius=10)

        title = self.pose_font.render("Action", True, (31, 30, 28))
        current = self.pose_font.render(self.current_action, True, (31, 30, 28))
        age_ms = now - self.last_action_change_at
        changed = self.pose_font.render(f"{age_ms} ms", True, (31, 30, 28))

        self.screen.blit(title, (panel.x + 12, panel.y + 10))
        self.screen.blit(current, (panel.x + 12, panel.y + 40))
        self.screen.blit(changed, (panel.x + 74, panel.y + 40))

    def draw_camera_preview(self):
        calibrating = self.action_source.enabled and not self.action_source.calibrated
        preview_width = PREVIEW_WIDTH if calibrating else PREVIEW_COMPACT_WIDTH
        preview_height = PREVIEW_HEIGHT if calibrating else PREVIEW_COMPACT_HEIGHT
        panel_height = preview_height + 62
        panel = pygame.Rect(16, 16, preview_width + 8, panel_height)

        panel_surface = pygame.Surface((panel.width, panel.height), pygame.SRCALPHA)
        panel_surface.fill((247, 241, 227, 220 if calibrating else 175))
        self.screen.blit(panel_surface, panel.topleft)
        pygame.draw.rect(self.screen, (58, 56, 54), panel, 2, border_radius=14)

        label = self.pose_font.render("Camera", True, (31, 30, 28))
        self.screen.blit(label, (24, 20))

        preview_rect = pygame.Rect(20, 42, preview_width, preview_height)
        if self.action_source.preview_surface is not None:
            preview_surface = pygame.transform.smoothscale(self.action_source.preview_surface, (preview_width, preview_height))
            self.screen.blit(preview_surface, preview_rect)
        else:
            pygame.draw.rect(self.screen, (40, 40, 40), preview_rect, border_radius=6)
            no_feed = self.pose_font.render("No feed", True, (230, 230, 230))
            self.screen.blit(no_feed, no_feed.get_rect(center=preview_rect.center))

        keyboard_fallback = getattr(self.action_source, "keyboard_fallback_active", False)
        ready = keyboard_fallback or (self.action_source.enabled and self.action_source.calibrated and self.action_source.body_visible)
        badge_color = (66, 196, 102) if ready else (230, 76, 76)
        badge_text = "READY" if ready else "NOT READY"
        badge = pygame.Rect(preview_rect.x + 10, preview_rect.bottom - 34, preview_width - 20, 24)
        pygame.draw.rect(self.screen, badge_color, badge, border_radius=14)
        pygame.draw.rect(self.screen, (255, 255, 255), badge, 2, border_radius=14)

        badge_label = self.pose_font.render(badge_text, True, (255, 255, 255))
        self.screen.blit(badge_label, badge_label.get_rect(center=badge.center))

        if keyboard_fallback:
            helper_text = "Keyboard controls active"
        else:
            helper_text = "You are ready" if ready else "Move back a little"
        helper = self.pose_font.render(helper_text, True, (31, 30, 28))
        self.screen.blit(helper, (preview_rect.x, preview_rect.bottom + 10))

    def spawn_run_puff(self):
        if len(self.dust_particles) >= MAX_DUST_PARTICLES:
            self.dust_particles.pop(0)
        self.dust_particles.append(
            {
                "x": self.player.rect.left + random.randint(10, 40),
                "y": GROUND_Y - 6 + random.randint(-8, 4),
                "vx": random.uniform(-1.5, -0.4),
                "vy": random.uniform(-0.6, -0.1),
                "radius": random.randint(6, 11),
                "life": random.randint(20, 34),
            }
        )

    def update_particles(self):
        updated = []
        for particle in self.dust_particles:
            particle["x"] += particle["vx"]
            particle["y"] += particle["vy"]
            particle["life"] -= 1
            particle["radius"] = max(1, particle["radius"] - 0.08)
            if particle["life"] > 0:
                updated.append(particle)
        self.dust_particles = updated

    def draw_particles(self):
        for particle in self.dust_particles:
            alpha = min(170, particle["life"] * 6)
            puff_surface = pygame.Surface((32, 32), pygame.SRCALPHA)
            pygame.draw.circle(puff_surface, (255, 248, 230, alpha), (16, 16), int(particle["radius"]))
            self.screen.blit(puff_surface, (particle["x"] - 16, particle["y"] - 16))

    def spawn_heart_pickup(self, now: int):
        if self.lives >= MAX_LIVES:
            return
        if self.heart_pickups:
            return

        cooldown = random.randint(HEART_SPAWN_COOLDOWN_MIN_MS, HEART_SPAWN_COOLDOWN_MAX_MS)
        if now - self.last_heart_spawn_time < cooldown:
            return

        y = random.randint(GROUND_Y - 170, GROUND_Y - 84)
        pickup = HeartPickup(SCREEN_WIDTH + random.randint(40, 180), y, self.heart_icon)
        pickup.speed = self.scroll_speed
        self.heart_pickups.append(pickup)
        self.last_heart_spawn_time = now

    # ── Platform spawning ─────────────────────────────────────────────────────
    def spawn_platform(self, now: int):
        if self.score < PLATFORM_UNLOCK_SCORE:
            return
        if len(self.platforms) >= MAX_ACTIVE_PLATFORMS:
            return
        if now - self.last_platform_spawn_time < self._scaled_cooldown(PLATFORM_MIN_SPAWN_MS, PLATFORM_MAX_SPAWN_MS):
            return

        tiles = random.randint(PLATFORM_MIN_TILES, PLATFORM_MAX_TILES)
        y = random.randint(PLATFORM_MIN_Y, PLATFORM_MAX_Y)
        x = SCREEN_WIDTH + 60

        # avoid vertically stacking platforms too close together
        for plat in self.platforms:
            if abs(plat.rect.y - y) < 58 and plat.rect.right > x - 180:
                return

        platform = FloatingPlatform(x, y, tiles)
        platform.speed = self.scroll_speed
        self.platforms.append(platform)
        self.last_platform_spawn_time = now

    def spawn_moving_platform(self, now: int):
        if self.score < MOVING_PLATFORM_UNLOCK_SCORE:
            return
        if len(self.moving_platforms) >= MAX_ACTIVE_MOVING_PLATFORMS:
            return
        if now - self.last_moving_platform_spawn_time < self._scaled_cooldown(MOVING_PLATFORM_MIN_SPAWN_MS, MOVING_PLATFORM_MAX_SPAWN_MS):
            return

        if self.action_source.input_mode == "camera" and len(self.moving_platforms) >= 1:
            return

        x = SCREEN_WIDTH + random.randint(60, 160)
        y = random.randint(PLATFORM_MIN_Y + 10, PLATFORM_MAX_Y + 30)
        tiles = random.randint(2, 3)

        for existing in self.moving_platforms:
            if abs(existing.rect.y - y) < 65 and existing.rect.right > x - 220:
                return

        moving = MovingPlatform(x, y, tiles)
        moving.speed = self.scroll_speed
        self.moving_platforms.append(moving)
        self.last_moving_platform_spawn_time = now

    # ── Coin spawning ─────────────────────────────────────────────────────────
    def spawn_coins(self, now: int):
        if now - self.last_coin_spawn_time < self._scaled_cooldown(COIN_MIN_SPAWN_MS, COIN_MAX_SPAWN_MS):
            return
        active = sum(1 for c in self.coins if not c.collected)
        if active >= MAX_ACTIVE_COINS:
            return

        count = random.randint(COIN_GROUP_MIN, COIN_GROUP_MAX)

        # 50 % chance: place coins on top of a visible platform
        platform_candidates = self.platforms + self.moving_platforms
        if platform_candidates and random.random() < 0.5:
            plat = random.choice(platform_candidates)
            if plat.rect.right < SCREEN_WIDTH + 300:
                base_x = plat.rect.x + 10
                base_y = plat.rect.y - COIN_SIZE - 14
                count = min(count, plat.tiles + 1)
                for i in range(count):
                    coin = Coin(base_x + i * COIN_SPACING, base_y)
                    coin.speed = self.scroll_speed
                    self.coins.append(coin)
                self.last_coin_spawn_time = now
                return

        # free-floating arc of coins
        base_x = SCREEN_WIDTH + random.randint(40, 100)
        base_y = random.randint(GROUND_Y - 220, GROUND_Y - 90)
        for i in range(count):
            coin = Coin(base_x + i * COIN_SPACING, base_y)
            coin.speed = self.scroll_speed
            self.coins.append(coin)
        self.last_coin_spawn_time = now

    # ── Enemy spawning ────────────────────────────────────────────────────────
    def spawn_enemy(self, now: int):
        if self.score < ENEMY_UNLOCK_SCORE:
            return
        if len([e for e in self.enemies if not e.dead]) >= MAX_ACTIVE_ENEMIES:
            return
        if now - self.last_enemy_spawn_time < self._scaled_cooldown(ENEMY_MIN_SPAWN_MS, ENEMY_MAX_SPAWN_MS):
            return

        # don't stack on top of an existing obstacle/enemy in the danger zone
        danger_zone = pygame.Rect(self.player.rect.x, 0, self._danger_zone_width() + 220, SCREEN_HEIGHT)
        for obstacle in self.obstacles:
            if danger_zone.colliderect(obstacle.rect):
                return
        for enemy in self.enemies:
            if danger_zone.colliderect(enemy.rect):
                return

        enemy = Enemy(SCREEN_WIDTH + random.randint(60, 160))
        enemy.speed = self.scroll_speed
        self.enemies.append(enemy)
        self.last_enemy_spawn_time = now

    def spawn_spike_hazard(self, now: int):
        if self.score < SPIKE_UNLOCK_SCORE:
            return
        if len(self.spikes) >= MAX_ACTIVE_SPIKES:
            return
        if now - self.last_spike_spawn_time < self._scaled_cooldown(SPIKE_MIN_SPAWN_MS, SPIKE_MAX_SPAWN_MS):
            return

        if self.action_source.input_mode == "camera" and self.spikes:
            return

        spawn_x = SCREEN_WIDTH + random.randint(80, 180)
        candidate = pygame.Rect(spawn_x, GROUND_Y - SPIKE_SIZE[1], *SPIKE_SIZE)

        for obstacle in self.obstacles:
            if abs(obstacle.rect.x - spawn_x) < 170:
                return
        for enemy in self.enemies:
            if abs(enemy.rect.x - spawn_x) < 150:
                return
        for spike in self.spikes:
            if spike.rect.colliderect(candidate.inflate(120, 0)):
                return

        spike = SpikeHazard(spawn_x)
        spike.speed = self.scroll_speed
        self.spikes.append(spike)
        self.last_spike_spawn_time = now

    def spawn_spring_pad(self, now: int):
        if self.score < SPRING_UNLOCK_SCORE:
            return
        if len(self.springs) >= MAX_ACTIVE_SPRINGS:
            return
        if now - self.last_spring_spawn_time < self._scaled_cooldown(SPRING_MIN_SPAWN_MS, SPRING_MAX_SPAWN_MS):
            return

        spawn_x = SCREEN_WIDTH + random.randint(60, 160)
        candidate = pygame.Rect(spawn_x, GROUND_Y - SPRING_SIZE[1], *SPRING_SIZE)

        for obstacle in self.obstacles:
            if obstacle.rect.colliderect(candidate.inflate(120, 0)):
                return
        for spike in self.spikes:
            if spike.rect.colliderect(candidate.inflate(120, 0)):
                return

        spring = SpringPad(spawn_x)
        spring.speed = self.scroll_speed
        self.springs.append(spring)
        self.last_spring_spawn_time = now

    def spawn_hit_explosion(self, center: tuple[int, int]):
        for _ in range(18):
            angle = random.uniform(0, math.tau)
            speed = random.uniform(1.6, 4.2)
            self.hit_particles.append(
                {
                    "x": float(center[0]),
                    "y": float(center[1]),
                    "vx": math.cos(angle) * speed,
                    "vy": math.sin(angle) * speed,
                    "life": random.randint(16, 32),
                    "max_life": 32,
                    "size": random.randint(3, 7),
                    "color": random.choice([(255, 90, 70), (255, 140, 70), (255, 200, 130), (255, 245, 210)]),
                }
            )

        if len(self.hit_particles) > MAX_HIT_PARTICLES:
            self.hit_particles = self.hit_particles[-MAX_HIT_PARTICLES:]

    def update_hit_particles(self):
        updated = []
        for particle in self.hit_particles:
            particle["x"] += particle["vx"]
            particle["y"] += particle["vy"]
            particle["vy"] += 0.05
            particle["life"] -= 1
            if particle["life"] > 0:
                updated.append(particle)
        self.hit_particles = updated

    def draw_hit_particles(self):
        for particle in self.hit_particles:
            alpha = int(255 * (particle["life"] / particle["max_life"]))
            alpha = max(0, min(255, alpha))
            size = particle["size"]
            particle_surface = pygame.Surface((size * 2 + 2, size * 2 + 2), pygame.SRCALPHA)
            pygame.draw.circle(particle_surface, (*particle["color"], alpha), (size + 1, size + 1), size)
            self.screen.blit(particle_surface, (int(particle["x"] - size - 1), int(particle["y"] - size - 1)))

    def draw_calibration_screen(self):
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((255, 255, 255, 70))
        self.screen.blit(overlay, (0, 0))

        panel = pygame.Rect(0, 0, 520, 220)
        panel.center = (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
        pygame.draw.rect(self.screen, (255, 247, 200), panel, border_radius=18)
        pygame.draw.rect(self.screen, (58, 56, 54), panel, 3, border_radius=18)

        title = self.title_font.render("Stand Here", True, (31, 30, 28))
        line1 = self.ui_font.render("Keep shoulders, hips, knees, ankles visible", True, (31, 30, 28))
        line2 = self.ui_font.render("We will calibrate first, then auto-run", True, (31, 30, 28))
        self.screen.blit(title, title.get_rect(center=(panel.centerx, panel.top + 56)))
        self.screen.blit(line1, line1.get_rect(center=(panel.centerx, panel.top + 118)))
        self.screen.blit(line2, line2.get_rect(center=(panel.centerx, panel.top + 162)))

        progress = max(0.0, min(1.0, getattr(self.action_source, "calibration_progress", 0.0)))
        bar_bg = pygame.Rect(panel.left + 54, panel.bottom - 54, panel.width - 108, 20)
        pygame.draw.rect(self.screen, (228, 220, 198), bar_bg, border_radius=10)
        pygame.draw.rect(self.screen, (58, 56, 54), bar_bg, 2, border_radius=10)

        fill = bar_bg.inflate(-4, -4)
        fill.width = int(fill.width * progress)
        if fill.width > 0:
            pygame.draw.rect(self.screen, (70, 187, 91), fill, border_radius=8)

        percent = self.pose_font.render(f"Calibration {int(progress * 100)}%", True, (31, 30, 28))
        self.screen.blit(percent, percent.get_rect(midbottom=(panel.centerx, bar_bg.top - 8)))

    def draw_camera_tutorial_screen(self):
        if self.game_state != "tutorial" or not self.action_source.calibrated:
            return

        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((255, 255, 255, 68))
        self.screen.blit(overlay, (0, 0))

        panel = pygame.Rect(0, 0, 560, 250)
        panel.center = (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
        pygame.draw.rect(self.screen, (247, 241, 227), panel, border_radius=18)
        pygame.draw.rect(self.screen, (58, 56, 54), panel, 3, border_radius=18)

        title = self.title_font.render("Practice Moves", True, (31, 30, 28))
        self.screen.blit(title, title.get_rect(center=(panel.centerx, panel.top + 48)))

        for idx, (_, label) in enumerate(self.tutorial_steps):
            y = panel.top + 102 + idx * 42
            done = idx < self.tutorial_index
            active = idx == self.tutorial_index
            color = (66, 196, 102) if done else (255, 171, 76) if active else (160, 152, 138)
            pygame.draw.circle(self.screen, color, (panel.left + 108, y + 12), 13)
            if done:
                mark = self.pose_font.render("OK", True, (255, 255, 255))
                self.screen.blit(mark, mark.get_rect(center=(panel.left + 108, y + 12)))

            text_color = (31, 30, 28) if active or done else (108, 104, 98)
            step_text = self.ui_font.render(label, True, text_color)
            self.screen.blit(step_text, (panel.left + 138, y - 2))

        if not self.action_source.body_visible:
            helper_text = "Step back into view"
        else:
            helper_text = "Your character will run by itself"
        helper = self.pose_font.render(helper_text, True, (31, 30, 28))
        self.screen.blit(helper, helper.get_rect(center=(panel.centerx, panel.bottom - 28)))

    def draw_tracking_pause_screen(self, now: int):
        if self.game_state != "running":
            return
        if self.action_source.input_mode != "camera":
            return
        if self.is_camera_tracking_safe(now):
            return

        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((255, 255, 255, 86))
        self.screen.blit(overlay, (0, 0))

        panel = pygame.Rect(0, 0, 500, 150)
        panel.center = (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
        pygame.draw.rect(self.screen, (255, 247, 200), panel, border_radius=18)
        pygame.draw.rect(self.screen, (58, 56, 54), panel, 3, border_radius=18)

        title = self.ui_font.render("Step back into view", True, (31, 30, 28))
        line = self.pose_font.render("The game is waiting. No hazards will move.", True, (31, 30, 28))
        self.screen.blit(title, title.get_rect(center=(panel.centerx, panel.top + 52)))
        self.screen.blit(line, line.get_rect(center=(panel.centerx, panel.top + 102)))

    def draw_mode_select_screen(self):
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 120))
        self.screen.blit(overlay, (0, 0))

        panel = pygame.Rect(0, 0, 700, 340)
        panel.center = (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
        pygame.draw.rect(self.screen, (247, 241, 227), panel, border_radius=18)
        pygame.draw.rect(self.screen, (58, 56, 54), panel, 3, border_radius=18)

        title = self.title_font.render("Choose Play Mode", True, (31, 30, 28))
        subtitle = self.pose_font.render("Keyboard: 1/2 + Enter", True, (31, 30, 28))
        self.screen.blit(title, title.get_rect(center=(panel.centerx, panel.top + 54)))
        self.screen.blit(subtitle, subtitle.get_rect(center=(panel.centerx, panel.top + 100)))

        if self.action_source.enabled:
            cam_hint = self.pose_font.render("Camera: duck for keyboard, jump to confirm", True, (31, 30, 28))
            self.screen.blit(cam_hint, cam_hint.get_rect(center=(panel.centerx, panel.top + 126)))
        else:
            cam_hint = self.pose_font.render("Camera unavailable. Use keyboard controls.", True, (172, 78, 78))
            self.screen.blit(cam_hint, cam_hint.get_rect(center=(panel.centerx, panel.top + 126)))

        options = [
            {
                "title": "1. Keyboard",
                "desc": "Arrows or WASD, Space to jump",
                "available": True,
            },
            {
                "title": "2. Camera",
                "desc": "Auto-run, jump and duck",
                "available": self.action_source.enabled,
            },
        ]

        for idx, option in enumerate(options):
            card = pygame.Rect(panel.left + 56 + idx * 320, panel.top + 138, 268, 122)
            selected = idx == self.mode_choice_index
            available = option["available"]

            fill_color = (255, 248, 219) if available else (222, 219, 212)
            border_color = (255, 171, 76) if selected and available else (58, 56, 54)
            title_color = (31, 30, 28) if available else (118, 116, 110)
            desc_color = (31, 30, 28) if available else (136, 132, 122)

            pygame.draw.rect(self.screen, fill_color, card, border_radius=14)
            pygame.draw.rect(self.screen, border_color, card, 3 if selected else 2, border_radius=14)

            title = self.ui_font.render(option["title"], True, title_color)
            desc = self.pose_font.render(option["desc"], True, desc_color)
            self.screen.blit(title, (card.x + 16, card.y + 20))
            self.screen.blit(desc, (card.x + 16, card.y + 62))

            # Button-style key hints to make control choice obvious for younger players.
            key_hint = "Press 1" if idx == 0 else "Press 2"
            hint_bg = pygame.Rect(card.x + 16, card.y + 86, 96, 28)
            pygame.draw.rect(self.screen, (255, 255, 255), hint_bg, border_radius=8)
            pygame.draw.rect(self.screen, border_color if available else (140, 136, 130), hint_bg, 2, border_radius=8)
            hint_text = self.pose_font.render(key_hint, True, title_color)
            self.screen.blit(hint_text, hint_text.get_rect(center=hint_bg.center))

            if selected and available:
                selected_bg = pygame.Rect(card.right - 114, card.y + 86, 98, 28)
                pygame.draw.rect(self.screen, (255, 171, 76), selected_bg, border_radius=8)
                pygame.draw.rect(self.screen, (58, 56, 54), selected_bg, 2, border_radius=8)
                selected_text = self.pose_font.render("Selected", True, (31, 30, 28))
                self.screen.blit(selected_text, selected_text.get_rect(center=selected_bg.center))

            if not available:
                unavailable = self.pose_font.render("Camera unavailable", True, (172, 78, 78))
                self.screen.blit(unavailable, (card.x + 118, card.y + 90))

        helper = self.pose_font.render("Enter/JUMP: confirm  |  ESC: quit", True, (31, 30, 28))
        self.screen.blit(helper, helper.get_rect(center=(panel.centerx, panel.bottom - 34)))

    def draw_game_over(self):
        if self.saved_game_over_score is None:
            self.saved_game_over_score = self.score
            if self.score > self.high_score:
                self.high_score = self.score
                self.save_high_score()

        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 150))
        self.screen.blit(overlay, (0, 0))

        panel = pygame.Rect(0, 0, 560, 290)
        panel.center = (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
        pygame.draw.rect(self.screen, (247, 241, 227), panel, border_radius=16)
        pygame.draw.rect(self.screen, (58, 56, 54), panel, 3, border_radius=16)

        dead_sprite = self.player.dead_frames[8 % len(self.player.dead_frames)]
        dead_rect = dead_sprite.get_rect(midleft=(panel.left + 95, panel.centery + 25))
        self.screen.blit(dead_sprite, dead_rect)

        game_over_text = self.title_font.render("GAME OVER", True, (31, 30, 28))
        score_text = self.ui_font.render(f"Final Score: {self.score}", True, (31, 30, 28))
        best_text = self.pose_font.render(f"Best: {self.high_score}", True, (31, 30, 28))
        replay_text = self.pose_font.render("Jump or press R to switch mode", True, (31, 30, 28))

        self.screen.blit(game_over_text, (panel.left + 170, panel.top + 56))
        self.screen.blit(score_text, (panel.left + 170, panel.top + 120))
        self.screen.blit(best_text, (panel.left + 170, panel.top + 154))
        self.screen.blit(replay_text, (panel.left + 170, panel.top + 178))

        switch_button = pygame.Rect(panel.left + 170, panel.top + 206, 220, 38)
        pygame.draw.rect(self.screen, (255, 171, 76), switch_button, border_radius=10)
        pygame.draw.rect(self.screen, (58, 56, 54), switch_button, 2, border_radius=10)
        switch_text = self.pose_font.render("[R] Switch Mode", True, (31, 30, 28))
        self.screen.blit(switch_text, switch_text.get_rect(center=switch_button.center))

        quit_button = pygame.Rect(panel.left + 398, panel.top + 206, 122, 38)
        pygame.draw.rect(self.screen, (240, 235, 220), quit_button, border_radius=10)
        pygame.draw.rect(self.screen, (58, 56, 54), quit_button, 2, border_radius=10)
        quit_text = self.pose_font.render("[ESC] Quit", True, (31, 30, 28))
        self.screen.blit(quit_text, quit_text.get_rect(center=quit_button.center))

    def draw_pause_screen(self):
        overlay = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 95))
        self.screen.blit(overlay, (0, 0))

        panel = pygame.Rect(0, 0, 420, 170)
        panel.center = (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2)
        pygame.draw.rect(self.screen, (247, 241, 227), panel, border_radius=16)
        pygame.draw.rect(self.screen, (58, 56, 54), panel, 3, border_radius=16)

        title = self.title_font.render("PAUSED", True, (31, 30, 28))
        hint = self.ui_font.render("Press P to resume", True, (31, 30, 28))
        self.screen.blit(title, title.get_rect(center=(panel.centerx, panel.top + 58)))
        self.screen.blit(hint, hint.get_rect(center=(panel.centerx, panel.top + 118)))

    def apply_action(self, action: str):
        if action == "JUMP":
            if not self.jump_action_consumed:
                jump_velocity = CAMERA_JUMP_VELOCITY if self.action_source.input_mode == "camera" else JUMP_VELOCITY
                self.player.jump(jump_velocity)
                self.jump_action_consumed = True
            self.player.set_duck(False)
        elif action == "DUCK":
            self.jump_action_consumed = False
            self.player.set_duck(True)
        else:
            self.jump_action_consumed = False
            self.player.set_duck(False)

    def update_running(self, now, dt, action):
        if self.action_source.enabled and not self.action_source.calibrated:
            self.player.set_duck(False)
            self.player.update()
            self.update_particles()
            self.update_hit_particles()
            self.update_feedback()
            return

        if self.action_source.input_mode == "camera" and not self.is_camera_tracking_safe(now):
            self.player.set_duck(False)
            self.update_particles()
            self.update_hit_particles()
            self.update_feedback()
            return

        if action == "IDLE":
            self.player.update()
            self.update_particles()
            self.update_hit_particles()
            self.update_feedback()
            return

        self.apply_action(action)
        self.player.update()

        if now - self.last_stomp_at > STOMP_COMBO_RESET_MS:
            self.stomp_combo = 0

        if action == "RUN" and random.random() < 0.38:
            self.spawn_run_puff()

        self.spawn_obstacle(now)
        for obstacle in self.obstacles:
            obstacle.speed = self.scroll_speed
            obstacle.update()
        self.obstacles = [obs for obs in self.obstacles if not obs.is_offscreen]

        self.spawn_heart_pickup(now)
        for pickup in self.heart_pickups:
            pickup.speed = self.scroll_speed
            pickup.update()
        self.heart_pickups = [pickup for pickup in self.heart_pickups if not pickup.is_offscreen]

        # ── Platforms ─────────────────────────────────────────────────────────
        self.spawn_platform(now)
        for plat in self.platforms:
            plat.speed = self.scroll_speed
            plat.update()
        self.platforms = [p for p in self.platforms if not p.is_offscreen]

        self.spawn_moving_platform(now)
        for moving in self.moving_platforms:
            moving.speed = self.scroll_speed
            moving.update()
        self.moving_platforms = [p for p in self.moving_platforms if not p.is_offscreen]

        # ── Coins ──────────────────────────────────────────────────────────────
        self.spawn_coins(now)
        for coin in self.coins:
            coin.speed = self.scroll_speed
            coin.update()
        self.coins = [c for c in self.coins if not c.is_offscreen]

        # ── Enemies ────────────────────────────────────────────────────────────
        self.spawn_enemy(now)
        for enemy in self.enemies:
            enemy.speed = self.scroll_speed
            enemy.update(now)
        self.enemies = [e for e in self.enemies if not e.is_offscreen and not e.dead]

        self.spawn_spike_hazard(now)
        for spike in self.spikes:
            spike.speed = self.scroll_speed
            spike.update()
        self.spikes = [s for s in self.spikes if not s.is_offscreen]

        self.spawn_spring_pad(now)
        for spring in self.springs:
            spring.speed = self.scroll_speed
            spring.update()
        self.springs = [s for s in self.springs if not s.is_offscreen]

        player_hitbox = self.player.get_hitbox()
        previous_hitbox = self.player.get_previous_hitbox()
        landed = False

        obstacle_to_remove = None

        for pickup in self.heart_pickups[:]:
            if player_hitbox.colliderect(pickup.get_hitbox()):
                self.heart_pickups.remove(pickup)
                if self.lives < MAX_LIVES:
                    self.lives += 1
                    self.sound_bank.play("coin")
                    self.add_feedback("+1 heart", pickup.rect.center, (218, 76, 104), 64)

        for obstacle in self.obstacles:
            platform_rect = obstacle.get_platform_rect()
            if (
                platform_rect is not None
                and self.player.velocity_y >= 0
                and player_hitbox.colliderect(platform_rect.inflate(0, 18))
                and previous_hitbox.bottom <= platform_rect.top + 16
            ):
                self.player.land_on_platform(platform_rect, obstacle.speed)
                player_hitbox = self.player.get_hitbox()
                landed = True
                continue

            if player_hitbox.colliderect(obstacle.get_hitbox()):
                hit_taken = self.take_hit(now, player_hitbox)
                if hit_taken and self.lives > 0:
                    obstacle_to_remove = obstacle
                break

        if obstacle_to_remove is not None:
            self.obstacles.remove(obstacle_to_remove)

        # ── Platform landing ───────────────────────────────────────────────────
        for plat in self.platforms:
            plat_rect = plat.get_platform_rect()
            if (
                self.player.velocity_y >= 0
                and player_hitbox.colliderect(plat_rect.inflate(0, 18))
                and previous_hitbox.bottom <= plat_rect.top + 16
            ):
                self.player.land_on_platform(plat_rect, plat.speed)
                player_hitbox = self.player.get_hitbox()
                landed = True

        for moving in self.moving_platforms:
            moving_rect = moving.get_platform_rect()
            if (
                self.player.velocity_y >= 0
                and player_hitbox.colliderect(moving_rect.inflate(0, 18))
                and previous_hitbox.bottom <= moving_rect.top + 16
            ):
                self.player.land_on_platform(moving_rect, moving.speed)
                player_hitbox = self.player.get_hitbox()
                landed = True

        for spring in self.springs:
            bounce_rect = spring.get_bounce_rect()
            if (
                self.player.velocity_y >= 0
                and player_hitbox.colliderect(bounce_rect.inflate(0, 14))
                and previous_hitbox.bottom <= bounce_rect.top + 14
            ):
                self.player.land_on_platform(bounce_rect, spring.speed)
                self.player.velocity_y = SPRING_BOUNCE_VELOCITY
                self.player.is_jumping = True
                self.sound_bank.play("spring")
                self.spawn_hit_explosion(bounce_rect.midtop)
                player_hitbox = self.player.get_hitbox()
                landed = True

        # ── Coin collection ────────────────────────────────────────────────────
        collected_coins = [c for c in self.coins if not c.collected and player_hitbox.colliderect(c.get_hitbox())]
        for coin in collected_coins:
            coin.collected = True
            self.score += COIN_VALUE
            self.stars += COIN_STAR_VALUE
            self.coin_count += 1
            self.sound_bank.play("coin")
            self.spawn_hit_explosion(coin.rect.center)
            self.add_feedback(f"+{COIN_VALUE}", coin.rect.center, (185, 126, 22), 44)
        self.coins = [c for c in self.coins if not c.collected]

        # ── Enemy stomp / side-hit ─────────────────────────────────────────────
        enemy_to_remove = None
        for enemy in self.enemies:
            if enemy.squished or enemy.dead:
                continue
            stomp_zone = enemy.get_stomp_zone()
            if (
                self.player.velocity_y > 0
                and player_hitbox.bottom <= stomp_zone.bottom + 10
                and player_hitbox.colliderect(stomp_zone)
            ):
                enemy.stomp(now)
                self.player.velocity_y = ENEMY_STOMP_BOUNCE
                self.player.is_jumping = True
                stomp_score = self._next_stomp_score(now)
                self.score += stomp_score
                if self.stomp_combo > 1:
                    self.stars += 1
                self.sound_bank.play("stomp")
                self.spawn_hit_explosion(stomp_zone.center)
                self.add_feedback(f"+{stomp_score}", stomp_zone.center, (204, 92, 56), 50)
                player_hitbox = self.player.get_hitbox()
            elif player_hitbox.colliderect(enemy.get_hitbox()):
                hit_taken = self.take_hit(now, player_hitbox)
                if hit_taken and self.lives > 0:
                    enemy_to_remove = enemy
                break

        if enemy_to_remove is not None and enemy_to_remove in self.enemies:
            self.enemies.remove(enemy_to_remove)

        spike_to_remove = None
        for spike in self.spikes:
            if player_hitbox.colliderect(spike.get_hitbox()):
                hit_taken = self.take_hit(now, player_hitbox)
                if hit_taken and self.lives > 0:
                    spike_to_remove = spike
                break

        if spike_to_remove is not None and spike_to_remove in self.spikes:
            self.spikes.remove(spike_to_remove)

        if landed and random.random() < 0.25:
            self.spawn_run_puff()

        self.score += max(1, dt // 16)
        self.star_progress += self.scroll_speed * 0.055
        if self.star_progress >= 1:
            gained = int(self.star_progress)
            self.stars += gained
            self.star_progress -= gained
        self.scroll_speed = min(MAX_SCROLL_SPEED, INITIAL_SCROLL_SPEED + self.score / 500)
        self.check_milestones()
        self.bg_offset += int(self.scroll_speed * 0.4)
        self.ground_offset += self.scroll_speed
        self.update_particles()
        self.update_hit_particles()
        self.update_feedback()

    def update_dying(self, now):
        self.player.update_death()

        for pickup in self.heart_pickups:
            pickup.speed = self.scroll_speed
            pickup.update()
        self.heart_pickups = [pickup for pickup in self.heart_pickups if not pickup.is_offscreen]

        for obstacle in self.obstacles:
            obstacle.speed = self.scroll_speed
            obstacle.update()
        self.obstacles = [obs for obs in self.obstacles if not obs.is_offscreen]

        for plat in self.platforms:
            plat.speed = self.scroll_speed
            plat.update()
        self.platforms = [p for p in self.platforms if not p.is_offscreen]

        for moving in self.moving_platforms:
            moving.speed = self.scroll_speed
            moving.update()
        self.moving_platforms = [p for p in self.moving_platforms if not p.is_offscreen]

        for coin in self.coins:
            coin.speed = self.scroll_speed
            coin.update()
        self.coins = [c for c in self.coins if not c.is_offscreen]

        for enemy in self.enemies:
            enemy.speed = self.scroll_speed
            enemy.update(now)
        self.enemies = [e for e in self.enemies if not e.is_offscreen and not e.dead]

        for spike in self.spikes:
            spike.speed = self.scroll_speed
            spike.update()
        self.spikes = [s for s in self.spikes if not s.is_offscreen]

        for spring in self.springs:
            spring.speed = self.scroll_speed
            spring.update()
        self.springs = [s for s in self.springs if not s.is_offscreen]

        self.bg_offset += int(self.scroll_speed * 0.4)
        self.ground_offset += self.scroll_speed
        self.update_particles()
        self.update_hit_particles()

        if self.player.death_anim_finished:
            if self.death_finished_at is None:
                self.death_finished_at = now
            elif now - self.death_finished_at >= DEATH_END_DELAY_MS:
                self.game_state = "game_over"

    def restart(self):
        self.player, self.obstacles, self.score, self.game_state, self.last_spawn_time = self.reset_game()
        self.bg_offset = 0
        self.ground_offset = 0
        self.death_finished_at = None
        self.hit_flash_until = 0
        self.shake_until = 0
        self.invulnerable_until = 0
        self.scroll_speed = INITIAL_SCROLL_SPEED
        self.stars = 0
        self.star_progress = 0.0
        self.dust_particles = []
        self.feedback_popups = []
        self.lives = MAX_LIVES
        self.heart_pickups = []
        self.hit_particles = []
        self.last_heart_spawn_time = 0
        self.platforms = []
        self.moving_platforms = []
        self.springs = []
        self.coins = []
        self.enemies = []
        self.spikes = []
        self.last_platform_spawn_time = 0
        self.last_moving_platform_spawn_time = 0
        self.last_spring_spawn_time = 0
        self.last_coin_spawn_time = 0
        self.last_enemy_spawn_time = 0
        self.last_spike_spawn_time = 0
        self.coin_count = 0
        self.stomp_combo = 0
        self.last_stomp_at = 0
        self.unlocked_milestones = set()
        self.saved_game_over_score = None
        self.camera_tracking_lost_at = None
        self.tutorial_index = 0
        self.tutorial_step_done_at = 0
        self.jump_action_consumed = False
        self.tutorial_input_ready_at = 0

    def run(self):
        running = True
        self.enter_mode_select()
        while running:
            dt = self.clock.tick(FPS)
            now = pygame.time.get_ticks()
            if self.game_state == "mode_select":
                if self.action_source.enabled:
                    action = self.action_source.update(now)
                    self.handle_mode_select_action(action, now)
                else:
                    action = "IDLE"
            else:
                action = self.action_source.update(now)

            if self.game_state != "mode_select" and self.action_source.calibrated and not self.last_calibrated_state:
                self.sound_bank.play("calibration")
            self.last_calibrated_state = self.action_source.calibrated

            self.update_action_debug(action, now)

            if self.game_state == "game_over" and action == "JUMP":
                self.enter_mode_select()

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_p and self.game_state in {"running", "paused"}:
                        self.toggle_pause()
                    elif self.game_state == "mode_select":
                        if event.key in (pygame.K_1,):
                            self.mode_choice_index = 0
                        elif event.key in (pygame.K_2,) and self.action_source.enabled:
                            self.mode_choice_index = 1
                        elif event.key in (pygame.K_LEFT, pygame.K_a, pygame.K_UP, pygame.K_w):
                            self.mode_choice_index = 0
                        elif event.key in (pygame.K_RIGHT, pygame.K_d, pygame.K_DOWN, pygame.K_s):
                            if self.action_source.enabled:
                                self.mode_choice_index = 1
                        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                            self.confirm_mode_selection()
                    elif event.key == pygame.K_r and self.game_state == "game_over":
                        self.enter_mode_select()

            if self.game_state == "running":
                self.update_running(now, dt, action)
            elif self.game_state == "tutorial":
                self.update_camera_tutorial(now, action)
                self.update_particles()
                self.update_hit_particles()
                self.update_feedback()
            elif self.game_state == "dying":
                self.update_dying(now)

            self.draw_scrolling_background()
            self.draw_scrolling_ground()
            self.draw_particles()
            for plat in self.platforms:
                plat.draw(self.screen)
            for moving in self.moving_platforms:
                moving.draw(self.screen)
            self.draw_hit_particles()
            for obstacle in self.obstacles:
                obstacle.draw(self.screen)
            for coin in self.coins:
                coin.draw(self.screen)
            for enemy in self.enemies:
                enemy.draw(self.screen)
            for spike in self.spikes:
                spike.draw(self.screen)
            for spring in self.springs:
                spring.draw(self.screen)
            for pickup in self.heart_pickups:
                pickup.draw(self.screen)

            should_draw_player = True
            if self.game_state == "running" and self.is_invulnerable(now):
                should_draw_player = (now // 120) % 2 == 0
            if should_draw_player:
                self.player.draw(self.screen)
            self.draw_feedback()
            if self.game_state != "mode_select":
                self.draw_score()
                self.draw_best_score()
                self.draw_top_hud()
                self.draw_big_action_prompt()
                self.draw_pose_hud()
                self.draw_camera_preview()
            if SHOW_DEBUG_OVERLAY:
                self.draw_action_debug(now)

            if self.action_source.enabled and not self.action_source.calibrated:
                self.draw_calibration_screen()

            if self.game_state == "tutorial":
                self.draw_camera_tutorial_screen()

            self.draw_tracking_pause_screen(now)

            if self.game_state == "mode_select":
                self.draw_mode_select_screen()

            if self.game_state == "game_over":
                self.draw_game_over()

            if self.game_state == "paused":
                self.draw_pause_screen()

            if now < self.hit_flash_until:
                remaining = max(0, self.hit_flash_until - now)
                alpha = int(160 * (remaining / HIT_FLASH_MS))
                flash = pygame.Surface((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.SRCALPHA)
                flash.fill((255, 255, 255, alpha))
                self.screen.blit(flash, (0, 0))

            if now < self.shake_until:
                offset_x = random.randint(-SHAKE_STRENGTH, SHAKE_STRENGTH)
                offset_y = random.randint(-SHAKE_STRENGTH // 2, SHAKE_STRENGTH // 2)
                shaken = self.screen.copy()
                self.screen.fill((173, 216, 244))
                self.screen.blit(shaken, (offset_x, offset_y))

            pygame.display.flip()
