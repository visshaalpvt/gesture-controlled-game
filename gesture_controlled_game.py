"""
gesture_ball_game.py

A simple gesture-controlled game: move the ball by moving your index finger in front of the webcam.

Dependencies:
  - mediapipe
  - opencv-python
  - pygame
  - numpy

Run:
  python gesture_ball_game.py
"""

import cv2
import mediapipe as mp
import pygame
import sys
import numpy as np
import time

# -----------------------
# Configuration
# -----------------------
CAMERA_INDEX = 0          # default webcam
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
BALL_RADIUS = 25
BALL_SPEED = 0.2          # smoothing factor (0 < BALL_SPEED <= 1). Lower == smoother/slower follow
FPS = 60

# Mediapipe config
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# -----------------------
# Initialize Pygame
# -----------------------
pygame.init()
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("Gesture-Controlled Ball")
clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 24)

# Ball state
ball_x = SCREEN_WIDTH // 2
ball_y = SCREEN_HEIGHT // 2

# -----------------------
# Initialize Webcam + MediaPipe
# -----------------------
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("ERROR: Could not open webcam.")
    pygame.quit()
    sys.exit()

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def get_index_finger_position(frame):
    """
    Returns normalized (x, y) of index fingertip if a hand is detected.
    Coordinates are normalized in [0,1] relative to the camera image (not flipped).
    If no hand found, returns None.
    """
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        # index finger tip is landmark 8
        lm = hand_landmarks.landmark[8]
        return lm.x, lm.y
    return None

def draw_text(surface, text, x, y, color=(255,255,255)):
    img = font.render(text, True, color)
    surface.blit(img, (x, y))

# -----------------------
# Main loop
# -----------------------
try:
    prev_time = time.time()
    show_fps = True
    while True:
        # Pygame event handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise KeyboardInterrupt()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    raise KeyboardInterrupt()
                elif event.key == pygame.K_f:
                    show_fps = not show_fps

        # Read frame from webcam
        ret, frame = cap.read()
        if not ret:
            print("WARNING: failed to read from webcam.")
            break

        # Flip frame horizontally so it behaves like a mirror (optional)
        frame = cv2.flip(frame, 1)

        # Get normalized index finger position (0..1)
        pos = get_index_finger_position(frame)

        if pos is not None:
            fx_norm, fy_norm = pos  # normalized relative to frame width/height
            # Note: mediapipe's origin is top-left and x increases right, y increases down.
            # We mirrored the frame, so the coordinates already match the mirrored feed.
            # Map normalized webcam coords to game screen coords:
            # Webcam frame size:
            cam_h, cam_w = frame.shape[:2]
            # Convert normalized to pixel (on camera)
            fx_px = fx_norm * cam_w
            fy_px = fy_norm * cam_h
            # Map to pygame screen
            target_x = int((fx_px / cam_w) * SCREEN_WIDTH)
            target_y = int((fy_px / cam_h) * SCREEN_HEIGHT)
        else:
            # If no hand detected, keep target at center (or could keep previous)
            target_x, target_y = ball_x, ball_y

        # Smooth movement: move ball toward target
        ball_x = int(ball_x + (target_x - ball_x) * BALL_SPEED)
        ball_y = int(ball_y + (target_y - ball_y) * BALL_SPEED)

        # Constrain ball inside screen
        ball_x = max(BALL_RADIUS, min(SCREEN_WIDTH - BALL_RADIUS, ball_x))
        ball_y = max(BALL_RADIUS, min(SCREEN_HEIGHT - BALL_RADIUS, ball_y))

        # -----------------------
        # Drawing
        # -----------------------
        screen.fill((20, 20, 40))  # background

        # Draw ball (simple circle)
        pygame.draw.circle(screen, (200, 80, 80), (ball_x, ball_y), BALL_RADIUS)

        # Show small HUD with instructions
        draw_text(screen, "Move your index finger in front of the webcam to control the ball.", 10, 10)
        draw_text(screen, "Press ESC to quit. Press 'f' to toggle FPS.", 10, 30)

        # Optionally draw a small indicator at the exact (target) position
        pygame.draw.circle(screen, (255, 255, 255), (target_x, target_y), 6, 2)

        # FPS
        if show_fps:
            cur_time = time.time()
            fps = clock.get_fps()
            draw_text(screen, f"FPS: {fps:.1f}", SCREEN_WIDTH - 110, 10)

        # Update display
        pygame.display.flip()
        clock.tick(FPS)

except KeyboardInterrupt:
    pass
finally:
    # Cleanup
    cap.release()
    hands.close()
    pygame.quit()
    print("Exited cleanly.")
