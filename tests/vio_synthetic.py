"""Synthetic camera frames for the VIO tests: a random texture lies on the
ground plane and the calibration maps every image pixel onto it, for a vehicle
at a known pose in the world."""

import math

import cv2
import numpy as np

from src.algorithms.vio.vioConfig import image_to_ground_homography

TEXTURE_RES = 0.004  # m per texture pixel
TEXTURE_SIZE = 1500  # covers 6 m x 6 m, centred on the world origin


def make_texture(seed=1):
    rng = np.random.default_rng(seed)
    noise = rng.random((TEXTURE_SIZE, TEXTURE_SIZE)).astype(np.float32)
    noise = cv2.GaussianBlur(noise, (0, 0), 1.5)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    return (noise * 255).astype(np.uint8)


def render(texture, calib, x, y, yaw):
    """Grey image seen by the camera with the vehicle at (x, y, yaw) in the world."""
    width, height = calib["image_size"]
    ys, xs = np.mgrid[0:height, 0:width]
    pixels = np.column_stack([xs.ravel(), ys.ravel(), np.ones(xs.size)])
    ground = pixels @ image_to_ground_homography(calib).T
    ground = ground[:, :2] / ground[:, 2:3]
    behind = ground[:, 0] <= calib["camera_x"]  # pixels above the horizon
    c, s = math.cos(yaw), math.sin(yaw)
    worldX = c * ground[:, 0] - s * ground[:, 1] + x
    worldY = s * ground[:, 0] + c * ground[:, 1] + y
    mapX = (worldX / TEXTURE_RES + TEXTURE_SIZE / 2).astype(np.float32)
    mapY = (worldY / TEXTURE_RES + TEXTURE_SIZE / 2).astype(np.float32)
    mapX[behind] = -1
    return cv2.remap(
        texture, mapX.reshape(height, width), mapY.reshape(height, width),
        cv2.INTER_LINEAR, borderValue=128,
    )
