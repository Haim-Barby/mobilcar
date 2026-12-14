"""Pink-board detection preprocessor (copy of tools/pink30/enhancer.py of 2026-12-14 17:23, frozen for Demo 50).

Converts a raw pink-board BGR camera frame into a shadow-invariant, neutral white-paper
frame for ASG4 (`LaneDetector`) and `CurveLane`, while rejecting off-board clutter:

1. **Pink/magenta chromatic segmentation** (`ref_h`, `R > G + 13`, `B > G + 2`, `S >= 36`):
   - Isolates the pink board even in 17:00 low light / shadows or after camera AWB drift.
   - Strictly excludes grey hallway floor tiles (`S < 36`), standing whiteboards (`S < 36`),
     and warm brown shoes/boots/wood/skin (`B <= G` or warm hue).
2. **Half-res morphological closing (no outer over-dilation)**:
   - Bridges black/blue marker dashes and solid lines inside the board silhouette without
     bleeding onto dark floor borders, and drops small distant wall/shoe blobs (`< 180 px`).
3. **Pink-only normalized convolution (`bg`)**:
   - Estimates smooth local pink-board red-channel reflectance using ONLY confirmed pink
     pixels (`blur(R * pink) / blur(pink)`), cancelling uneven hallway LED illumination and
     shadows without dark floor or black ink biasing the background estimate.
4. **Black-floor calibrated contrast stretch (`black_frac=0.15`, `gamma_ink=1.45`)**:
   - Maps pink board pixels to pure neutral white paper (`V ~ 235, S = 0, chroma = 0`).
   - Maps both black AND light-blue marker lines (including motion-blurred and low-light ink)
     to crisp neutral dark ink (`chroma = 0`) — eliminating the green-gain distortion
     (`G * 2.6`) that broke `CurveLane`'s `ink_chroma_max < 45` and raised ink `V`.
   - Paints non-board pixels warm non-paper `(60, 105, 155)` (`H ~ 14, S ~ 156, V = 155`) so
     both ASG4's `paper_guard` (`guard_warm`) and `CurveLane`'s `paper_s_max` reject floor
     tile cracks, standing whiteboards, and shoes.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import cv2
import numpy as np


@dataclass
class EnhanceResult:
    det_frame: np.ndarray      # 640x360 BGR image fed into ASG4 + CurveLane
    board_frac: float          # fraction of bottom strip classified as pink board (0..1)
    ref_r: float               # adaptive median red reflectance of the pink board
    ref_h: float               # learned pink hue (OpenCV 0..179)
    ms: float                  # processing time in milliseconds


class PinkBoardEnhancer:
    """Fast (~3 ms) shadow-invariant pink-board-to-white-paper preprocessor for Demo 30."""

    NON_PAPER_BGR = (60, 105, 155)     # H=14, S=156, V=155: warm & saturated -> rejected by paper guards
    DEFAULT_PINK_H = 167.0             # fallback hue if startup frame is unusually off-board

    def __init__(
        self,
        *,
        y_top: int = 150,
        target_v: float = 235.0,
        black_frac: float = 0.15,
        gamma_ink: float = 1.45,
        min_blob_area_sm: int = 180,
    ):
        self.y_top = int(y_top)
        self.target_v = float(target_v)
        self.black_frac = float(black_frac)
        self.gamma_ink = float(gamma_ink)
        self.min_blob_area_sm = int(min_blob_area_sm)
        self._k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
        self.reset()

    def reset(self) -> None:
        self.ref_h: float | None = None
        self.ref_r: float = 150.0
        self.frames: int = 0

    def _init_reference(self, roi: np.ndarray, rh: int) -> None:
        bot = roi[int(rh * 0.55):]
        bhsv = cv2.cvtColor(bot, cv2.COLOR_BGR2HSV)
        b_ch = bot[..., 0].astype(np.int16)
        g_ch = bot[..., 1].astype(np.int16)
        r_ch = bot[..., 2].astype(np.int16)
        H = bhsv[..., 0].astype(np.int16)
        S = bhsv[..., 1].astype(np.int16)
        V = bhsv[..., 2].astype(np.int16)

        # Prefer clearly pinkish pixels in the bright half of the bottom strip
        pink_cand = ((H >= 135) | (H <= 5)) & (S >= 36) & (V >= 40) & (r_ch > g_ch + 13) & (b_ch > g_ch + 2)
        if pink_cand.mean() >= 0.08:
            pv = V[pink_cand]
            sel = pink_cand & (V >= np.percentile(pv, 40))
            ang = bhsv[..., 0][sel].astype(np.float32) * (np.pi / 90.0)
            self.ref_h = float((np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0)
            self.ref_r = float(np.median(bot[..., 2][sel]))
        else:
            # Safe fallback if started partially off-board; will adapt once pink board enters view
            self.ref_h = self.DEFAULT_PINK_H
            self.ref_r = 150.0

    def process(self, frame: np.ndarray) -> EnhanceResult:
        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        y0 = min(max(self.y_top, 0), h - 20)
        roi = frame[y0:]
        rh = roi.shape[0]

        if self.ref_h is None:
            self._init_reference(roi, rh)

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        H = hsv[..., 0].astype(np.int16)
        S = hsv[..., 1].astype(np.int16)
        V = hsv[..., 2].astype(np.int16)
        B = roi[..., 0].astype(np.int16)
        G = roi[..., 1].astype(np.int16)
        R = roi[..., 2].astype(np.int16)

        dh = np.abs((H - int(round(self.ref_h)) + 90) % 180 - 90)
        not_warm_brown = (H >= 135) | (H <= 5)
        pink = (dh <= 20) & not_warm_brown & (S >= 36) & (V >= 38) & (R > G + 13) & (B > G + 2)

        bot_pink = pink[int(rh * 0.55):]
        board_frac = float(bot_pink.mean())

        # Gentle adaptive hue tracking when clearly on the pink board (handles camera AWB shifts)
        if board_frac >= 0.30 and (self.frames % 5 == 0):
            bh = hsv[int(rh * 0.55):, :, 0][bot_pink]
            ang = bh[::4].astype(np.float32) * (np.pi / 90.0)
            if len(ang) >= 20:
                h_now = float((np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0)
                diff = ((h_now - self.ref_h + 90.0) % 180.0) - 90.0
                if abs(diff) <= 15.0:
                    self.ref_h = float((self.ref_h + 0.05 * diff) % 180.0)

        # Half-resolution mask cleanup: open drops speckles, close fills marker lines inside the board
        sw, sh = max(w // 2, 1), max(rh // 2, 1)
        p_sm = cv2.resize(pink.astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_NEAREST)
        p_open = cv2.morphologyEx(p_sm, cv2.MORPH_OPEN, self._k_open)
        p_closed = cv2.morphologyEx(p_open, cv2.MORPH_CLOSE, self._k_close)

        n_cc, cc_lab, cc_st, _ = cv2.connectedComponentsWithStats(p_closed, 8)
        clean_sm = np.zeros_like(p_closed)
        for ci in range(1, n_cc):
            if cc_st[ci, cv2.CC_STAT_AREA] >= self.min_blob_area_sm:
                clean_sm[cc_lab == ci] = 255
        board_region = cv2.resize(clean_sm, (w, rh), interpolation=cv2.INTER_NEAREST) > 127

        # Pink-only normalized convolution for shadow-invariant local board reflectance
        lum = R.astype(np.float32)
        lum_sm = cv2.resize(lum, (sw, sh), interpolation=cv2.INTER_AREA)
        pk_sm = (p_open > 127).astype(np.float32)
        if pk_sm.sum() > 50.0:
            self.ref_r = 0.92 * self.ref_r + 0.08 * float(np.median(lum_sm[pk_sm > 0.5]))

        num = cv2.GaussianBlur(lum_sm * pk_sm, (45, 45), 0)
        den = cv2.GaussianBlur(pk_sm, (45, 45), 0)
        bg_sm = np.where(den > 0.05, num / np.maximum(den, 1e-4), self.ref_r)
        bg_sm = np.clip(bg_sm, 45.0, 255.0)
        bg = cv2.resize(bg_sm, (w, rh), interpolation=cv2.INTER_LINEAR)

        # Black-floor calibrated contrast normalization: neutral white paper + crisp neutral ink
        b0 = np.maximum(self.black_frac * bg, 12.0)
        ratio = np.clip((lum - b0) / np.maximum(bg - b0, 25.0), 0.0, 1.05)
        norm_v = np.clip((ratio ** self.gamma_ink) * self.target_v, 0.0, 255.0).astype(np.uint8)

        nb, ng, nr = self.NON_PAPER_BGR
        out = np.empty_like(frame)
        out[:y0] = self.NON_PAPER_BGR
        roi_out = np.empty_like(roi)
        roi_out[..., 0] = np.where(board_region, norm_v, nb)
        roi_out[..., 1] = np.where(board_region, norm_v, ng)
        roi_out[..., 2] = np.where(board_region, norm_v, nr)
        out[y0:] = roi_out

        self.frames += 1
        ms = (time.perf_counter() - t0) * 1000.0
        return EnhanceResult(out, board_frac, self.ref_r, self.ref_h, ms)
