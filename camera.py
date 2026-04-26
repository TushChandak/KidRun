from importlib import import_module
from pathlib import Path
from urllib.request import urlretrieve

import pygame

JUMP_VELOCITY_THRESHOLD = 0.018
DUCK_SHOULDER_DROP = 0.045
DUCK_HIP_DROP = 0.05
RUN_SWITCH_THRESHOLD = 0.022
RUN_IDLE_GRACE_MS = 2500
JUMP_COOLDOWN_MS = 700
DUCK_COOLDOWN_MS = 400
DUCK_HOLD_MS = 420
CALIBRATION_HOLD_MS = 1200

PREVIEW_WIDTH = 220
PREVIEW_HEIGHT = 165
CALIBRATION_VISIBILITY_THRESHOLD = 0.45
PLAY_VISIBILITY_THRESHOLD = 0.28


class PoseActionDetector:
    def __init__(self):
        self.current_action = "IDLE"
        self.status_text = "Pose: keyboard fallback"
        self.preview_surface = None
        self.keyboard_fallback_active = False
        self.input_mode = "camera"
        self.calibration_progress = 0.0

        self.base_shoulder_y = None
        self.base_hip_y = None
        self.last_hip_y = None
        self.last_jump_ms = 0
        self.last_duck_ms = 0
        self.duck_until_ms = 0
        self.last_run_ms = 0
        self.last_switch_sign = 0
        self.calibrated = False
        self.calibration_started_at = None
        self.body_visible = False
        self.last_keyboard_jump_ms = 0
        self.last_keyboard_duck_ms = 0
        self.prev_jump_pressed = False

        self.cap = None
        self.pose = None
        self.backend = None
        self.cv2 = None
        self.mp = None
        self.vision = None
        self.tasks_python = None

        self.left_shoulder_idx = 11
        self.right_shoulder_idx = 12
        self.left_hip_idx = 23
        self.right_hip_idx = 24
        self.left_knee_idx = 25
        self.right_knee_idx = 26
        self.left_ankle_idx = 27
        self.right_ankle_idx = 28

        self.enabled = self._initialize()
        if not self.enabled:
            self.input_mode = "keyboard"

    def set_input_mode(self, mode: str):
        mode = mode.lower()
        if mode not in {"keyboard", "camera"}:
            return False

        if mode == "camera" and not self.enabled:
            self.status_text = "Camera unavailable. Choose keyboard."
            return False

        self.input_mode = mode

        if mode == "keyboard":
            self.calibrated = True
            self.body_visible = True
            self.calibration_progress = 1.0
            self.status_text = "Keyboard mode selected"
        else:
            self.calibrated = False
            self.body_visible = False
            self.calibration_progress = 0.0
            self.base_shoulder_y = None
            self.base_hip_y = None
            self.last_hip_y = None
            self.calibration_started_at = None
            self.status_text = "Stand here to calibrate"
        return True

    def _update_keyboard_fallback(self, now_ms):
        keys = pygame.key.get_pressed()
        jump_pressed = keys[pygame.K_SPACE] or keys[pygame.K_UP] or keys[pygame.K_w]
        duck_pressed = keys[pygame.K_DOWN] or keys[pygame.K_s]
        run_pressed = keys[pygame.K_LEFT] or keys[pygame.K_RIGHT] or keys[pygame.K_a] or keys[pygame.K_d] or jump_pressed or duck_pressed

        self.keyboard_fallback_active = True
        self.body_visible = True
        self.calibrated = True
        self.calibration_progress = 1.0

        jump_active = jump_pressed and not self.prev_jump_pressed and now_ms - self.last_keyboard_jump_ms >= JUMP_COOLDOWN_MS
        if jump_active:
            self.last_keyboard_jump_ms = now_ms

        duck_active = duck_pressed and now_ms - self.last_keyboard_duck_ms >= DUCK_COOLDOWN_MS
        if duck_active:
            self.last_keyboard_duck_ms = now_ms
            self.duck_until_ms = now_ms + DUCK_HOLD_MS

        self.prev_jump_pressed = jump_pressed

        if jump_active:
            self.current_action = "JUMP"
            self.status_text = "Keyboard: jump"
        elif now_ms <= self.duck_until_ms:
            self.current_action = "DUCK"
            self.status_text = "Keyboard: duck"
        elif run_pressed:
            self.current_action = "RUN"
            self.status_text = "Keyboard: run"
        else:
            self.current_action = "IDLE"
            self.status_text = "Keyboard: arrows/WASD, space to jump"

        return self.current_action

    def _initialize(self):
        try:
            self.cv2 = import_module("cv2")
            self.mp = import_module("mediapipe")
        except ImportError:
            self.status_text = "Keyboard: arrows/WASD, space to jump"
            return False

        self.cap = self.cv2.VideoCapture(0, self.cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = self.cv2.VideoCapture(0)

        if not self.cap.isOpened():
            self.status_text = "Pose: camera unavailable"
            return False

        self.cap.set(self.cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(self.cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self._init_pose_backend():
            self.status_text = "Pose: backend unavailable"
            self.cap.release()
            self.cap = None
            return False

        self.status_text = "Stand here to calibrate"
        return True

    def _init_pose_backend(self):
        mp_module = self.mp
        if mp_module is None:
            return False

        solutions_module = getattr(mp_module, "solutions", None)
        if solutions_module is not None and hasattr(solutions_module, "pose"):
            pose_module = solutions_module.pose
            self.pose = pose_module.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.backend = "solutions"
            return True

        try:
            import_module("mediapipe.python.solutions.pose")
            pose_module = import_module("mediapipe.python.solutions.pose")
            self.pose = pose_module.Pose(
                static_image_mode=False,
                model_complexity=1,
                smooth_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.backend = "solutions"
            return True
        except ImportError:
            pass

        try:
            self.tasks_python = import_module("mediapipe.tasks.python")
            self.vision = import_module("mediapipe.tasks.python.vision")
            pose_landmarker_module = import_module("mediapipe.tasks.python.vision.pose_landmarker")
        except ImportError:
            return False

        model_path = self._ensure_pose_model()
        if model_path is None:
            return False

        options = pose_landmarker_module.PoseLandmarkerOptions(
            base_options=self.tasks_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=self.vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.pose = pose_landmarker_module.PoseLandmarker.create_from_options(options)
        self.backend = "tasks"
        return True

    def _ensure_pose_model(self):
        model_dir = Path(__file__).resolve().parent / "models"
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "pose_landmarker_lite.task"
        if model_path.exists():
            return model_path

        model_url = (
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        )
        try:
            urlretrieve(model_url, str(model_path))
            return model_path
        except Exception:
            return None

    def _avg_y(self, landmarks, ids):
        return sum(landmarks[i].y for i in ids) / len(ids)

    def _visible(self, landmarks, ids, threshold=0.45):
        return all(getattr(landmarks[i], "visibility", 1.0) >= threshold for i in ids)

    def _play_visible(self, landmarks, shoulder_ids, hip_ids, knee_ids, ankle_ids):
        upper_body_ok = self._visible(landmarks, shoulder_ids + hip_ids, PLAY_VISIBILITY_THRESHOLD)
        return upper_body_ok

    def _build_preview_surface(self, rgb_frame):
        height, width = rgb_frame.shape[0], rgb_frame.shape[1]
        try:
            surface = pygame.image.frombuffer(rgb_frame.tobytes(), (width, height), "RGB").copy()
            return pygame.transform.smoothscale(surface, (PREVIEW_WIDTH, PREVIEW_HEIGHT))
        except Exception:
            return None

    def _extract_landmarks(self, rgb_frame):
        if self.pose is None:
            return None

        if self.backend == "solutions":
            process_fn = getattr(self.pose, "process", None)
            if process_fn is None:
                return None
            result = process_fn(rgb_frame)
            if not result.pose_landmarks:
                return None
            return result.pose_landmarks.landmark

        if self.backend == "tasks":
            mp_module = self.mp
            if mp_module is None:
                return None

            image_cls = getattr(mp_module, "Image", None)
            image_format = getattr(mp_module, "ImageFormat", None)
            detect_fn = getattr(self.pose, "detect", None)
            if image_cls is None or image_format is None or detect_fn is None:
                return None

            mp_image = image_cls(image_format=image_format.SRGB, data=rgb_frame)
            result = detect_fn(mp_image)
            if not result.pose_landmarks:
                return None
            return result.pose_landmarks[0]

        return None

    def update(self, now_ms):
        self.current_action = "IDLE"
        self.body_visible = False
        self.keyboard_fallback_active = False

        if self.input_mode == "keyboard":
            return self._update_keyboard_fallback(now_ms)

        self.calibration_progress = 1.0 if self.calibrated else 0.0

        if not self.enabled:
            return self._update_keyboard_fallback(now_ms)

        if self.cap is None or self.pose is None or self.cv2 is None or self.backend is None:
            self.status_text = "Pose: setup error"
            return self.current_action

        ok, frame = self.cap.read()
        if not ok:
            self.status_text = "Pose: no camera frame"
            if now_ms - self.last_run_ms <= RUN_IDLE_GRACE_MS:
                self.current_action = "RUN"
            return self.current_action

        frame = self.cv2.flip(frame, 1)
        rgb_frame = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        self.preview_surface = self._build_preview_surface(rgb_frame)

        landmarks = self._extract_landmarks(rgb_frame)
        if landmarks is None:
            if not self.calibrated:
                self.calibration_started_at = None
                self.calibration_progress = 0.0
                self.status_text = "Stand here to calibrate"
                return self.current_action
            self.status_text = "Pose: body not detected"
            if now_ms - self.last_run_ms <= RUN_IDLE_GRACE_MS:
                self.current_action = "RUN"
            return self.current_action

        shoulder_ids = [self.left_shoulder_idx, self.right_shoulder_idx]
        hip_ids = [self.left_hip_idx, self.right_hip_idx]
        knee_ids = [self.left_knee_idx, self.right_knee_idx]
        ankle_ids = [self.left_ankle_idx, self.right_ankle_idx]
        required_ids = shoulder_ids + hip_ids + knee_ids + ankle_ids

        fully_visible = self._visible(landmarks, required_ids, CALIBRATION_VISIBILITY_THRESHOLD)
        play_visible = self._play_visible(landmarks, shoulder_ids, hip_ids, knee_ids, ankle_ids)

        if not fully_visible and not self.calibrated:
            if not self.calibrated:
                self.calibration_started_at = None
                self.calibration_progress = 0.0
                self.status_text = "Stand here to calibrate"
                return self.current_action

        if not play_visible and self.calibrated:
            self.status_text = "Step back a little"
            if now_ms - self.last_run_ms <= RUN_IDLE_GRACE_MS:
                self.current_action = "RUN"
            return self.current_action

        self.body_visible = play_visible

        shoulder_y = self._avg_y(landmarks, shoulder_ids)
        hip_y = self._avg_y(landmarks, hip_ids)
        left_knee_y = landmarks[self.left_knee_idx].y
        right_knee_y = landmarks[self.right_knee_idx].y

        if self.base_shoulder_y is None or self.base_hip_y is None or self.last_hip_y is None:
            self.base_shoulder_y = shoulder_y
            self.base_hip_y = hip_y
            self.last_hip_y = hip_y
            self.calibration_started_at = now_ms
            self.calibration_progress = 0.0
            self.status_text = "Stand here to calibrate"
            return self.current_action

        if not self.calibrated:
            self.base_shoulder_y = self.base_shoulder_y * 0.92 + shoulder_y * 0.08
            self.base_hip_y = self.base_hip_y * 0.92 + hip_y * 0.08
            self.last_hip_y = hip_y

            if self.calibration_started_at is None:
                self.calibration_started_at = now_ms

            elapsed = now_ms - self.calibration_started_at
            progress = min(1.0, max(0.0, elapsed / CALIBRATION_HOLD_MS))
            self.calibration_progress = progress

            if elapsed >= CALIBRATION_HOLD_MS:
                self.calibrated = True
                self.calibration_progress = 1.0
                self.last_run_ms = now_ms
                self.status_text = "Ready to play"
            else:
                remaining_tenths = max(0, (CALIBRATION_HOLD_MS - elapsed + 99) // 100)
                self.status_text = f"Stand here... {remaining_tenths / 10:.1f}s"
            return self.current_action

        self.base_shoulder_y = self.base_shoulder_y * 0.99 + shoulder_y * 0.01
        self.base_hip_y = self.base_hip_y * 0.99 + hip_y * 0.01

        hip_up_velocity = self.last_hip_y - hip_y
        self.last_hip_y = hip_y

        shoulder_drop = shoulder_y - self.base_shoulder_y
        hip_drop = hip_y - self.base_hip_y
        duck_active = shoulder_drop > DUCK_SHOULDER_DROP or hip_drop > DUCK_HIP_DROP

        left_lift = hip_y - left_knee_y
        right_lift = hip_y - right_knee_y
        lift_diff = left_lift - right_lift
        switch_sign = 1 if lift_diff > RUN_SWITCH_THRESHOLD else -1 if lift_diff < -RUN_SWITCH_THRESHOLD else 0

        if switch_sign != 0 and self.last_switch_sign != 0 and switch_sign != self.last_switch_sign:
            self.last_run_ms = now_ms

        if abs(lift_diff) > 0.008:
            self.last_run_ms = now_ms

        if switch_sign != 0:
            self.last_switch_sign = switch_sign

        run_active = now_ms - self.last_run_ms <= RUN_IDLE_GRACE_MS

        can_jump = now_ms - self.last_jump_ms >= JUMP_COOLDOWN_MS
        jump_active = hip_up_velocity > JUMP_VELOCITY_THRESHOLD and can_jump and not duck_active
        if jump_active:
            self.last_jump_ms = now_ms

        if duck_active and now_ms - self.last_duck_ms >= DUCK_COOLDOWN_MS:
            self.last_duck_ms = now_ms
            self.duck_until_ms = now_ms + DUCK_HOLD_MS

        duck_latched = now_ms <= self.duck_until_ms

        if jump_active:
            self.current_action = "JUMP"
        elif duck_latched:
            self.current_action = "DUCK"
        elif run_active:
            self.current_action = "RUN"
        else:
            self.current_action = "IDLE"

        if self.current_action == "RUN":
            self.status_text = "Great job, keep running"
        elif self.current_action == "JUMP":
            self.status_text = "Jump"
        elif self.current_action == "DUCK":
            self.status_text = "Duck"
        else:
            self.status_text = "Move a little to play"
        return self.current_action

    def close(self):
        if self.pose is not None:
            try:
                self.pose.close()
            except Exception:
                pass
        if self.cap is not None:
            self.cap.release()
