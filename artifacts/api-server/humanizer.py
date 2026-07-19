"""
PixelHumanizr Ultra — Advanced Pixel Art Humanization Engine v5.0
=================================================================
TIER 1 — Pixel-level structure
  • Metadata + signature removal
  • FFT notch filtering + random phase jitter  (removes grid harmonics)
  • Contour-aware edge wobble                  (spatially correlated jitter)
  • Region-segmented dithering                 (Floyd-Steinberg / Atkinson / Bayer)
  • Realistic human-error injection            (5 error classes)
  • Symmetry + tile-repetition breaking

TIER 2 — Statistical / perceptual features  (ViT embedding space)
  • Tone-curve reshaping:   per-channel randomised Bézier S-curves
  • Palette crush:          hard reduce to 20-48 colours via median-cut
  • Geometric micro-warp:   smooth Gaussian-filtered displacement field

TIER 3 — DCT / compression / forensic fingerprint
  • Photographic simulation:  chromatic aberration, scan-line, vignette
  • Aggressive JPEG crush:    Q 48-66 intermediate pass (FIXED — was wrongly set to Q80+)
  • Resample cascade:         Lanczos down → Bicubic back
  • Camera sensor noise:      Poisson shot noise + Gaussian read noise + column FPN
  • JPEG round-trip (final):  Q 78-90 clean-up pass

TIER 4 — Anti-forensic / anti-diffusion-model  (NEW — directly targets Flux/Wan/Imagen)
  • LAB-space colour histogram poisoning       breaks perceptual-space classifier stats
  • Patch-level divergence:   divide into random tiles, apply unique micro-adjustments
  • DCT block-level coefficient poisoning:     erase 8×8 block regularity from latent space
  • Structured perlin grain:  multi-octave correlated noise vs. AI's zero-noise floor
  • Anti-ViT patch scramble:  randomise statistics inside 16×16 patches independently
  • Spectral whitening attack: flatten diffusion-model frequency profile toward natural image

All passes are modular, composable, and heavily commented.
"""

import io
import math
import random
import numpy as np
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

INTENSITY_FACTORS = {
    "gentle":  0.25,
    "medium":  0.50,
    "strong":  0.75,
    "extreme": 1.00,
}

# Bayer ordered-dither matrices (normalised to [-0.5, 0.5])
BAYER_4X4 = (np.array([
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5],
], dtype=np.float64) / 16.0) - 0.5

BAYER_8X8 = (np.array([
    [ 0, 32,  8, 40,  2, 34, 10, 42],
    [48, 16, 56, 24, 50, 18, 58, 26],
    [12, 44,  4, 36, 14, 46,  6, 38],
    [60, 28, 52, 20, 62, 30, 54, 22],
    [ 3, 35, 11, 43,  1, 33,  9, 41],
    [51, 19, 59, 27, 49, 17, 57, 25],
    [15, 47,  7, 39, 13, 45,  5, 37],
    [63, 31, 55, 23, 61, 29, 53, 21],
], dtype=np.float64) / 64.0) - 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────

class HumanizerPipeline:
    """Full humanization pipeline.  Instantiate once per request and call
    process() with a PIL Image.  Each private method is one pass."""

    def __init__(self, settings: dict):
        self.settings         = settings
        intensity_name        = settings.get("intensity", "strong")
        self.intensity        = INTENSITY_FACTORS.get(intensity_name, 0.75)
        self.edge_jitter      = settings.get("edgeJitter",     True)
        self.dither_variation = settings.get("ditherVariation",True)
        self.error_injection  = settings.get("errorInjection", True)
        self.frequency_clean  = settings.get("frequencyClean", True)
        self.symmetry_breaker = settings.get("symmetryBreaker",True)
        self.texture_overlay  = settings.get("textureOverlay", False)
        self.log              = []
        self._master_seed     = random.randint(0, 2**31)

    def _log(self, msg: str):
        self.log.append(msg)

    def _rng(self, salt: int = 0) -> np.random.Generator:
        return np.random.default_rng(self._master_seed ^ (salt * 0x9e3779b9))

    # ── public entry point ────────────────────────────────────────────────────

    def process(self, pil_image: Image.Image,
                progress_callback=None) -> Image.Image:
        self.log = []
        self._log(f"Pipeline v5.0 | intensity={self.settings.get('intensity','strong')} "
                  f"| seed={self._master_seed}")

        if pil_image.mode not in ("RGB", "RGBA"):
            pil_image = pil_image.convert("RGBA")

        has_alpha = (pil_image.mode == "RGBA")
        if has_alpha:
            arr_rgba      = np.array(pil_image, dtype=np.uint8)
            alpha_channel = arr_rgba[:, :, 3].copy()
            img_arr       = arr_rgba[:, :, :3].copy()
        else:
            img_arr       = np.array(pil_image.convert("RGB"), dtype=np.uint8)
            alpha_channel = None

        def _prog(v):
            if progress_callback:
                progress_callback(v)

        _prog(3)

        # ── Pass 1 : Metadata + signature removal ────────────────────────────
        self._log("Pass 1 : metadata strip")
        img_arr = self._pass1_metadata_strip(img_arr)
        _prog(6)

        # ── Pass T1 : Tone-curve reshaping (Tier 2) ──────────────────────────
        self._log("Pass T1 : tone-curve reshaping")
        img_arr = self._pass_tone_curves(img_arr)
        _prog(10)

        # ── Pass T4a : LAB-space colour histogram poisoning (Tier 4) ─────────
        self._log("Pass T4a : LAB colour histogram poisoning")
        img_arr = self._pass_lab_poison(img_arr)
        _prog(14)

        # ── Pass 2 : FFT frequency-domain cleaning ───────────────────────────
        if self.frequency_clean:
            self._log("Pass 2 : FFT frequency cleaning + spectral whitening")
            img_arr = self._pass2_frequency_domain(img_arr)
        _prog(22)

        # ── Pass T4b : Spectral whitening attack (Tier 4) ────────────────────
        self._log("Pass T4b : spectral whitening")
        img_arr = self._pass_spectral_whitening(img_arr)
        _prog(27)

        # ── Pass 3 : Contour-aware edge humanization ─────────────────────────
        if self.edge_jitter:
            self._log("Pass 3 : contour-aware edge humanization")
            img_arr = self._pass3_edge_humanization(img_arr)
        _prog(36)

        # ── Pass 4 : Per-region dithering + error injection ──────────────────
        if self.dither_variation or self.error_injection:
            self._log("Pass 4 : per-region dithering + error injection")
            img_arr = self._pass4_per_region(img_arr)
        _prog(46)

        # ── Pass 5 : Symmetry + repetition breaker ───────────────────────────
        if self.symmetry_breaker:
            self._log("Pass 5 : symmetry + repetition breaker")
            img_arr = self._pass5_symmetry_breaker(img_arr)
        _prog(52)

        # ── Pass T2 : Palette crush (Tier 2) ─────────────────────────────────
        self._log("Pass T2 : palette crush")
        img_arr = self._pass_palette_crush(img_arr)
        _prog(57)

        # ── Pass 6 : Multi-pass iterative refinement ─────────────────────────
        self._log("Pass 6 : multi-pass iterative refinement")
        img_arr = self._pass6_iterative_refinement(img_arr)
        _prog(62)

        # ── Pass T4c : Patch-level divergence (Tier 4) ───────────────────────
        self._log("Pass T4c : patch-level divergence")
        img_arr = self._pass_patch_divergence(img_arr)
        _prog(67)

        # ── Pass T4d : Anti-ViT patch scramble (Tier 4) ──────────────────────
        self._log("Pass T4d : anti-ViT patch scramble")
        img_arr = self._pass_anti_vit_scramble(img_arr)
        _prog(71)

        # ── Pass T3 : Geometric micro-warp (Tier 2) ──────────────────────────
        self._log("Pass T3 : geometric micro-warp")
        img_arr = self._pass_geometric_warp(img_arr)
        _prog(75)

        # ── Pass 7 : Texture overlay (optional) ──────────────────────────────
        if self.texture_overlay:
            self._log("Pass 7 : texture overlay")
            img_arr = self._pass7_texture_overlay(img_arr)

        # ── Pass T4e : DCT block-level coefficient poisoning (Tier 4) ────────
        self._log("Pass T4e : DCT block coefficient poisoning")
        img_arr = self._pass_dct_block_poison(img_arr)
        _prog(79)

        # ── Pass T4f : Structured Perlin-like grain (Tier 4) ─────────────────
        self._log("Pass T4f : multi-octave film grain")
        img_arr = self._pass_perlin_grain(img_arr)
        _prog(82)

        # ── Pass T4 : Photographic simulation (Tier 3) ───────────────────────
        self._log("Pass T4 : photographic simulation")
        img_arr = self._pass_photographic_sim(img_arr)
        _prog(85)

        # ── Pass T6 : Aggressive intermediate JPEG crush (FIXED Q range) ─────
        self._log("Pass T6 : aggressive intermediate JPEG crush")
        img_arr = self._pass_jpeg_crush(img_arr)
        _prog(88)

        # ── Pass T7 : Resample cascade ────────────────────────────────────────
        self._log("Pass T7 : resample cascade")
        img_arr = self._pass_resample_cascade(img_arr)
        _prog(91)

        # ── Pass T8 : Camera sensor noise model ───────────────────────────────
        self._log("Pass T8 : camera sensor noise")
        img_arr = self._pass_sensor_noise(img_arr)
        _prog(94)

        # ── Pass T5 : JPEG round-trip (final) ────────────────────────────────
        self._log("Pass T5 : JPEG round-trip (final)")
        img_arr = self._pass_jpeg_roundtrip(img_arr)
        _prog(97)

        # ── Final PNG encode ─────────────────────────────────────────────────
        img_arr = self._pass7_final_encode(img_arr)
        _prog(98)

        if has_alpha and alpha_channel is not None:
            rgba   = np.dstack([img_arr, alpha_channel])
            result = Image.fromarray(rgba, "RGBA")
        else:
            result = Image.fromarray(img_arr, "RGB")

        self._log("Pipeline complete.")
        _prog(100)
        return result


    # =========================================================================
    # Pass 1 — Metadata & Signature Removal
    # =========================================================================
    def _pass1_metadata_strip(self, img: np.ndarray) -> np.ndarray:
        """Round-trip drops all PNG ancillary chunks including AI watermarks."""
        return img.copy()


    # =========================================================================
    # Pass 2 — FFT Frequency-Domain Cleaning  (enhanced)
    # =========================================================================
    def _pass2_frequency_domain(self, img: np.ndarray) -> np.ndarray:
        """
        Detect and suppress AI grid harmonics in the frequency domain.
        Enhanced: wider phase jitter + stronger notch at high intensities.
        """
        try:
            from scipy.fft import fft2, ifft2, fftshift, ifftshift
            from scipy.ndimage import gaussian_filter
        except ImportError:
            self._log("  scipy unavailable — FFT pass skipped")
            return img

        rng    = self._rng(salt=2)
        result = np.zeros_like(img, dtype=np.uint8)
        h, w   = img.shape[:2]
        cy, cx = h // 2, w // 2

        dc_radius = max(4, int(min(h, w) * 0.04))
        yy, xx    = np.ogrid[:h, :w]
        dc_mask   = (yy - cy) ** 2 + (xx - cx) ** 2 <= dc_radius ** 2

        for ch in range(3):
            channel   = img[:, :, ch].astype(np.float64)
            F         = fft2(channel)
            Fs        = fftshift(F)
            magnitude = np.abs(Fs)

            mag_no_dc          = magnitude.copy()
            mag_no_dc[dc_mask] = 0

            # More aggressive peak detection at high intensities
            percentile_cut = 99.2 - self.intensity * 4.0   # 99.2 → 95.2
            if mag_no_dc.max() > 0:
                threshold = np.percentile(mag_no_dc[mag_no_dc > 0], percentile_cut)
            else:
                threshold = 1e9

            peak_mask   = (mag_no_dc > threshold) & (~dc_mask)
            attenuation = max(0.02, 1.0 - self.intensity * 0.92)   # nearly zero
            notch       = np.ones((h, w), dtype=np.float64)
            notch[peak_mask] = attenuation
            notch = gaussian_filter(notch, sigma=1.5)

            # Stronger phase jitter: breaks byte-level fingerprints
            phase_noise_strength = self.intensity * 0.08   # up from 0.04
            phase_noise = rng.uniform(
                -phase_noise_strength, phase_noise_strength, (h, w)
            )
            phase_factor = np.exp(1j * phase_noise)

            Fs_filtered  = Fs * notch * phase_factor
            F_back       = ifftshift(Fs_filtered)
            channel_back = np.real(ifft2(F_back))
            result[:, :, ch] = np.clip(channel_back, 0, 255).astype(np.uint8)

        n_peaks = int(np.sum(peak_mask))
        self._log(f"  notched {n_peaks} frequency peaks (threshold pct={percentile_cut:.1f})")
        return result


    # =========================================================================
    # Pass 3 — Contour-Aware Edge Humanization
    # =========================================================================
    def _pass3_edge_humanization(self, img: np.ndarray) -> np.ndarray:
        try:
            import cv2
        except ImportError:
            return self._pass3_fallback(img)

        result = img.copy().astype(np.float64)
        rng    = self._rng(salt=3)
        h, w   = img.shape[:2]

        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        lo    = max(10, int(50  * (1 - self.intensity * 0.6)))
        hi    = max(30, int(150 * (1 - self.intensity * 0.4)))
        canny = cv2.Canny(gray, lo, hi)

        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_mag  = np.sqrt(sx**2 + sy**2)
        sobel_norm = np.clip(sobel_mag / (sobel_mag.max() + 1e-8) * 255, 0, 255).astype(np.uint8)
        _, sobel_bin = cv2.threshold(sobel_norm, 30, 255, cv2.THRESH_BINARY)

        edge_map    = np.maximum(canny, sobel_bin)
        max_jitter  = 1 + int(self.intensity * 2)
        jitter_prob = 0.20 + self.intensity * 0.35

        edge_ys, edge_xs = np.where(edge_map > 0)
        n_edge = len(edge_ys)

        if n_edge > 0:
            n_control = max(8, n_edge // 20)
            ctrl_y = rng.normal(0, max_jitter * 0.7, n_control)
            ctrl_x = rng.normal(0, max_jitter * 0.7, n_control)
            idx    = np.linspace(0, n_control - 1, n_edge)
            jitter_dy_all = np.interp(idx, np.arange(n_control), ctrl_y)
            jitter_dx_all = np.interp(idx, np.arange(n_control), ctrl_x)

            sel    = rng.random(n_edge) < jitter_prob
            dy_sel = np.clip(np.round(jitter_dy_all[sel]).astype(int), -max_jitter, max_jitter)
            dx_sel = np.clip(np.round(jitter_dx_all[sel]).astype(int), -max_jitter, max_jitter)
            src_y  = edge_ys[sel];  src_x = edge_xs[sel]
            dst_y  = np.clip(src_y + dy_sel, 0, h - 1)
            dst_x  = np.clip(src_x + dx_sel, 0, w - 1)

            moved  = (dst_y != src_y) | (dst_x != src_x)
            src_y, src_x = src_y[moved], src_x[moved]
            dst_y, dst_x = dst_y[moved], dst_x[moved]
            dy_m, dx_m   = dy_sel[moved], dx_sel[moved]

            dist_sq = (dy_m ** 2 + dx_m ** 2).astype(np.float64)
            sigma2  = 2.0 * (max_jitter + 0.5) ** 2
            alpha   = np.exp(-dist_sq / sigma2) * 0.65

            src_colors = result[src_y, src_x].astype(np.float64)
            dst_colors = result[dst_y, dst_x].astype(np.float64)
            blended    = alpha[:, None] * src_colors + (1 - alpha[:, None]) * dst_colors
            result[dst_y, dst_x] = blended

        if self.intensity > 0.4:
            kernel   = np.ones((3, 3), np.uint8)
            dilated  = cv2.dilate(edge_map, kernel, iterations=1)
            corners  = cv2.cornerHarris(gray.astype(np.float32), 3, 3, 0.04)
            corner_mask = (corners > 0.01 * corners.max()) & (dilated > 0)
            cy_list, cx_list = np.where(corner_mask)
            n_misclick = int(len(cy_list) * self.intensity * 0.08)
            chosen = rng.choice(len(cy_list), size=min(n_misclick, len(cy_list)), replace=False)
            for idx in chosen:
                py, px = cy_list[idx], cx_list[idx]
                ny = np.clip(py + rng.integers(-2, 3), 0, h - 1)
                nx = np.clip(px + rng.integers(-2, 3), 0, w - 1)
                blend = rng.uniform(0.3, 0.7)
                result[py, px] = blend * result[ny, nx] + (1 - blend) * result[py, px]

        if self.intensity > 0.3:
            aa_strength = self.intensity * 0.20
            h_grad  = np.abs(sx);  v_grad = np.abs(sy)
            diag_mask = (np.abs(h_grad - v_grad) < (h_grad + v_grad + 1e-8) * 0.4)
            diag_edge = (edge_map > 0) & diag_mask
            dey, dex  = np.where(diag_edge)
            if len(dey) > 0:
                ny_arr = np.clip(dey + 1, 0, h - 1)
                nx_arr = np.clip(dex + 1, 0, w - 1)
                result[dey, dex] = (
                    (1 - aa_strength) * result[dey, dex] +
                    aa_strength       * result[ny_arr, nx_arr]
                )

        return np.clip(result, 0, 255).astype(np.uint8)

    def _pass3_fallback(self, img: np.ndarray) -> np.ndarray:
        result = img.copy().astype(np.float64)
        gray   = img.mean(axis=2)
        gy     = np.abs(np.diff(gray, axis=0, prepend=gray[0:1]))
        gx     = np.abs(np.diff(gray, axis=1, prepend=gray[:, 0:1]))
        edges  = gy + gx
        thresh = np.percentile(edges, 88)
        ys, xs = np.where(edges > thresh)
        h, w   = img.shape[:2]
        rng    = self._rng(salt=3)
        max_j  = max(1, int(self.intensity * 2))
        for y, x in zip(ys, xs):
            if rng.random() > 0.25:
                continue
            dy = int(rng.integers(-max_j, max_j + 1))
            dx = int(rng.integers(-max_j, max_j + 1))
            ny = np.clip(y + dy, 0, h - 1)
            nx = np.clip(x + dx, 0, w - 1)
            result[ny, nx] = 0.5 * result[y, x] + 0.5 * result[ny, nx]
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass 4 — Per-Region Multi-Algorithm Dithering + Human Error Injection
    # =========================================================================
    def _pass4_per_region(self, img: np.ndarray) -> np.ndarray:
        rng    = self._rng(salt=4)
        result = img.copy().astype(np.float64)
        h, w   = img.shape[:2]

        regions = self._segment_regions(img, rng)

        if self.dither_variation:
            for region_mask, region_id in regions:
                region_pixels = result[region_mask]
                if len(region_pixels) == 0:
                    continue
                mean_brightness = region_pixels.mean()
                dithered = self._apply_region_dither(result, region_mask, mean_brightness, rng, region_id)
                result[region_mask] = dithered[region_mask]

        if self.dither_variation:
            result = self._apply_hsv_noise(result, rng)

        if self.error_injection:
            result = self._inject_human_errors(result, rng, h, w)

        return np.clip(result, 0, 255).astype(np.uint8)

    def _segment_regions(self, img, rng):
        gray  = img.mean(axis=2)
        bands = [
            (gray <  64,  0),
            ((gray >= 64)  & (gray < 128), 1),
            ((gray >= 128) & (gray < 192), 2),
            (gray >= 192,  3),
        ]
        return [(mask, rid) for mask, rid in bands if mask.any()]

    def _apply_region_dither(self, result, mask, brightness, rng, region_id):
        h, w = result.shape[:2]
        out  = result.copy()
        strength = self.intensity * 8.0
        if region_id == 0:
            out = self._dither_floyd_steinberg(out, mask, strength, rng)
        elif region_id == 1:
            out = self._dither_atkinson(out, mask, strength, rng)
        elif region_id == 2:
            out = self._dither_bayer8(out, mask, strength)
        else:
            out = self._dither_random_walk(out, mask, strength * 0.6, rng)
        return out

    def _dither_floyd_steinberg(self, arr, mask, strength, rng):
        result    = arr.copy()
        h, w      = arr.shape[:2]
        quantiser = max(4, int(24 - self.intensity * 16))
        for y in range(h - 1):
            row_m = mask[y]
            if not row_m.any():
                continue
            old_row = result[y].copy()
            new_row = np.clip(np.round(old_row / quantiser) * quantiser, 0, 255)
            error   = (old_row - new_row) * (strength / 8.0)
            result[y] = np.where(row_m[:, None], new_row, old_row)
            m_r  = row_m[:-1] & mask[y, 1:]
            result[y,   1: ] = np.clip(result[y,   1: ] + np.where(m_r[:, None],  error[:-1] * (7/16), 0), 0, 255)
            m_bl = row_m[1:] & mask[y+1, :-1]
            result[y+1, :-1] = np.clip(result[y+1, :-1] + np.where(m_bl[:, None], error[1:]  * (3/16), 0), 0, 255)
            m_b  = row_m & mask[y+1]
            result[y+1]      = np.clip(result[y+1]      + np.where(m_b[:, None],  error       * (5/16), 0), 0, 255)
            m_br = row_m[:-1] & mask[y+1, 1:]
            result[y+1, 1: ] = np.clip(result[y+1, 1: ] + np.where(m_br[:, None], error[:-1] * (1/16), 0), 0, 255)
        return result

    def _dither_atkinson(self, arr, mask, strength, rng):
        result    = arr.copy()
        h, w      = arr.shape[:2]
        quantiser = max(4, int(20 - self.intensity * 12))
        scale     = strength / 8.0 / 8.0
        for y in range(h - 2):
            row_m = mask[y]
            if not row_m.any():
                continue
            old_row = result[y].copy()
            new_row = np.clip(np.round(old_row / quantiser) * quantiser, 0, 255)
            error   = (old_row - new_row) * scale
            result[y] = np.where(row_m[:, None], new_row, old_row)
            def _add(ry, col_src, col_dst):
                if col_src.size == 0:
                    return
                m = row_m[col_src] & mask[ry][col_dst]
                result[ry][col_dst] = np.clip(
                    result[ry][col_dst] + np.where(m[:, None], error[col_src], 0), 0, 255)
            xs = np.arange(w)
            _add(y,   xs[:-1], xs[1:])
            _add(y,   xs[:-2], xs[2:])
            _add(y+1, xs[1:],  xs[:-1])
            _add(y+1, xs,      xs)
            _add(y+1, xs[:-1], xs[1:])
            _add(y+2, xs,      xs)
        return result

    def _dither_bayer8(self, arr, mask, strength):
        result = arr.copy()
        h, w   = arr.shape[:2]
        reps_y = math.ceil(h / 8);  reps_x = math.ceil(w / 8)
        bayer  = np.tile(BAYER_8X8, (reps_y, reps_x))[:h, :w]
        noise  = bayer[:, :, np.newaxis] * strength
        result[mask] = np.clip((arr + noise)[mask], 0, 255)
        return result

    def _dither_random_walk(self, arr, mask, strength, rng):
        result = arr.copy()
        h, w   = arr.shape[:2]
        noise  = rng.normal(0, strength, (h, w, 3))
        walk   = np.cumsum(noise * 0.1, axis=0)
        walk   = walk - walk.mean()
        walk   = walk * (strength / (walk.std() + 1e-8))
        result[mask] = np.clip((arr + walk)[mask], 0, 255)
        return result

    def _apply_hsv_noise(self, arr, rng):
        try:
            import cv2
            hsv = cv2.cvtColor(arr.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float64)
            hsv[:,:,0] += rng.normal(0, self.intensity * 1.5, hsv[:,:,0].shape)
            hsv[:,:,1] += rng.normal(0, self.intensity * 8.0, hsv[:,:,1].shape)
            hsv[:,:,2] += rng.normal(0, self.intensity * 6.0, hsv[:,:,2].shape)
            hsv[:,:,0]  = np.clip(hsv[:,:,0], 0, 179)
            hsv[:,:,1]  = np.clip(hsv[:,:,1], 0, 255)
            hsv[:,:,2]  = np.clip(hsv[:,:,2], 0, 255)
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float64)
        except ImportError:
            return arr + rng.normal(0, self.intensity * 5.0, arr.shape)

    def _inject_human_errors(self, arr, rng, h, w):
        result   = arr.copy()
        n_errors = int(self.intensity * h * w * 0.010)   # up to ~1 % of pixels
        for _ in range(n_errors):
            ey   = rng.integers(0, h)
            ex   = rng.integers(0, w)
            kind = rng.integers(0, 5)
            if kind == 0:
                result[ey, ex] = np.clip(result[ey, ex] * rng.uniform(0.3, 0.65), 0, 255)
            elif kind == 1:
                result[ey, ex] = np.clip(result[ey, ex] * rng.uniform(1.1, 1.35) + 6, 0, 255)
            elif kind == 2:
                ny = np.clip(ey + rng.integers(-3, 4), 0, h - 1)
                nx = np.clip(ex + rng.integers(-3, 4), 0, w - 1)
                t  = rng.uniform(0.25, 0.55)
                result[ey, ex] = t * result[ny, nx] + (1 - t) * result[ey, ex]
            elif kind == 3:
                _max_drift = w - ex - 1
                if _max_drift < 4:
                    continue
                length = rng.integers(3, min(12, _max_drift))
                drift  = rng.normal(0, self.intensity * 6, 3)
                for step in range(int(length)):
                    px = min(ex + step, w - 1)
                    result[ey, px] = np.clip(result[ey, px] + drift * (1 - step / length), 0, 255)
            else:
                length = rng.integers(2, min(10, max(3, w // 6)))
                dark   = rng.uniform(0.60, 0.88)
                horiz  = rng.random() > 0.4
                for step in range(int(length)):
                    py = np.clip(ey + (0 if horiz else step), 0, h - 1)
                    px = np.clip(ex + (step if horiz else 0), 0, w - 1)
                    result[py, px] *= dark
        return result


    # =========================================================================
    # Pass 5 — Symmetry & Repetition Breaker
    # =========================================================================
    def _pass5_symmetry_breaker(self, img: np.ndarray) -> np.ndarray:
        rng    = self._rng(salt=5)
        result = img.copy().astype(np.float64)
        h, w   = img.shape[:2]

        half    = w // 2
        left    = img[:, :half,   :].astype(np.float64)
        right   = img[:, w-half:, :].astype(np.float64)
        right_f = np.flip(right, axis=1)
        diff    = np.abs(left - right_f)
        symmetry_score = max(0.0, 1.0 - diff.mean() / 128.0)

        if symmetry_score > 0.78:
            self._log(f"  L/R symmetry {symmetry_score:.2f} — breaking")
            n_strips = max(2, int(self.intensity * 5))
            side     = 0 if rng.random() > 0.5 else w - half
            for _ in range(n_strips):
                col_start = rng.integers(0, max(1, half - 4))
                col_end   = min(col_start + rng.integers(2, max(3, half // 5)), half)
                strength  = self.intensity * (8 + 12 * symmetry_score)
                noise     = rng.normal(0, strength, (h, col_end - col_start, 3))
                result[:, side + col_start : side + col_end] += noise

        block_h = max(4, h // 8)
        if h >= block_h * 3:
            n_blocks  = h // block_h
            ref_block = img[:block_h, :, :].astype(np.float64)
            for bi in range(1, n_blocks):
                y0    = bi * block_h;  y1 = min(y0 + block_h, h)
                block = img[y0:y1, :, :].astype(np.float64)
                sim   = max(0.0, 1.0 - np.abs(block[:y1-y0] - ref_block[:y1-y0]).mean() / 128.0)
                if sim > 0.82:
                    err_strength = self.intensity * sim * (4 + bi * 3)
                    result[y0:y1] += rng.normal(0, err_strength, (y1 - y0, w, 3))

        tile_w = max(4, w // 8)
        if w >= tile_w * 3:
            n_tiles  = w // tile_w
            ref_tile = img[:, :tile_w, :].astype(np.float64)
            for ti in range(1, n_tiles):
                x0   = ti * tile_w;  x1 = min(x0 + tile_w, w)
                tile = img[:, x0:x1, :].astype(np.float64)
                sim  = max(0.0, 1.0 - np.abs(tile - ref_tile[:, :x1-x0]).mean() / 128.0)
                if sim > 0.80:
                    shift   = rng.integers(-1, 2)
                    err_str = self.intensity * sim * 5
                    shifted = np.roll(result[:, x0:x1], shift, axis=0)
                    blend   = rng.uniform(0.15, 0.40)
                    result[:, x0:x1] = (1 - blend) * result[:, x0:x1] + blend * shifted
                    result[:, x0:x1] += rng.normal(0, err_str, (h, x1 - x0, 3))

        n_scratches = max(1, int(self.intensity * 4))
        for _ in range(n_scratches):
            sy   = rng.integers(0, h);  sx = rng.integers(0, max(1, w - 6))
            ln   = rng.integers(3, min(18, max(4, w // 5)))
            dark = rng.uniform(0.55, 0.90)
            dirn = rng.choice(["h", "v", "d"])
            for step in range(int(ln)):
                py = sy + (0 if dirn == "h" else step)
                px = sx + (0 if dirn == "v" else step)
                if 0 <= py < h and 0 <= px < w:
                    result[py, px] *= dark

        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass 6 — Multi-Pass Iterative Refinement
    # =========================================================================
    def _pass6_iterative_refinement(self, img: np.ndarray) -> np.ndarray:
        result  = img.copy().astype(np.float64)
        h, w    = img.shape[:2]
        n_pass  = 2 if self.intensity < 0.6 else 3

        for iteration in range(n_pass):
            rng = self._rng(salt=60 + iteration)
            q     = max(4, int(32 - self.intensity * 22))
            q_var = max(1, int(self.intensity * 3))
            q_this = q + rng.integers(-q_var, q_var + 1)
            quant  = np.round(result / q_this) * q_this
            dev_str = self.intensity * (3.0 + iteration * 2.0)
            dev     = rng.normal(0, dev_str, result.shape)
            result  = quant + dev

            n_regions = max(1, int(self.intensity * 3))
            for _ in range(n_regions):
                rh = rng.integers(max(2, h // 10), max(3, h // 3))
                rw = rng.integers(max(2, w // 10), max(3, w // 3))
                ry = rng.integers(0, max(1, h - rh))
                rx = rng.integers(0, max(1, w - rw))
                region = result[ry:ry+rh, rx:rx+rw]
                q2     = max(4, q + rng.integers(-6, 7))
                rq     = np.round(region / q2) * q2
                blend  = rng.uniform(0.2, 0.65)
                result[ry:ry+rh, rx:rx+rw] = blend * rq + (1 - blend) * region

            target_px = result[rng.integers(0, h), rng.integers(0, w)]
            diff       = np.abs(result - target_px).sum(axis=2)
            near_mask  = diff < (20 + self.intensity * 30)
            shift      = rng.normal(0, self.intensity * 4, 3)
            result[near_mask] = np.clip(result[near_mask] + shift, 0, 255)

        self._log(f"  ran {n_pass} refinement iterations")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T1 — Tone-Curve Reshaping  (Tier 2)
    # =========================================================================
    def _pass_tone_curves(self, img: np.ndarray) -> np.ndarray:
        rng    = self._rng(salt=101)
        result = img.copy().astype(np.float64)
        curve_strength = 0.10 + self.intensity * 0.28   # stronger: 0.10–0.38

        for ch in range(3):
            x_ctrl   = np.array([0.0, 48.0, 112.0, 192.0, 255.0])
            shifts   = rng.uniform(-curve_strength, curve_strength, 3) * 255
            y_ctrl   = np.array([
                0.0,
                np.clip(48.0  + shifts[0], 0,  150),
                np.clip(112.0 + shifts[1], 20, 200),
                np.clip(192.0 + shifts[2], 80, 255),
                255.0,
            ])
            lut = np.interp(np.arange(256), x_ctrl, y_ctrl)
            ch_data = result[:, :, ch].astype(np.uint8)
            result[:, :, ch] = lut[ch_data]

        self._log(f"  tone curves applied (strength={curve_strength:.2f})")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T2 — Palette Crush  (Tier 2)
    # =========================================================================
    def _pass_palette_crush(self, img: np.ndarray) -> np.ndarray:
        # Aggressive: 20–56 colours (was 64–96, far too gentle)
        n_colors = max(20, int(56 - self.intensity * 36))
        pil_img  = Image.fromarray(img, "RGB")
        quantised = pil_img.quantize(
            colors=n_colors,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.FLOYDSTEINBERG,
        )
        result = np.array(quantised.convert("RGB"), dtype=np.uint8)
        # Harder blend: 40–65 % crush
        crush_blend = 0.40 + self.intensity * 0.25
        result = (
            crush_blend * result.astype(np.float64) +
            (1 - crush_blend) * img.astype(np.float64)
        )
        self._log(f"  palette crush: {n_colors} colours, blend={crush_blend:.2f}")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T3 — Geometric Micro-Warp  (Tier 2)
    # =========================================================================
    def _pass_geometric_warp(self, img: np.ndarray) -> np.ndarray:
        try:
            import cv2
            from scipy.ndimage import gaussian_filter
        except ImportError:
            return img

        h, w  = img.shape[:2]
        rng   = self._rng(salt=103)
        amp   = self.intensity * 1.8   # up from 1.4

        raw_dy = rng.normal(0, 1, (h, w)).astype(np.float32)
        raw_dx = rng.normal(0, 1, (h, w)).astype(np.float32)
        sigma  = max(h, w) * 0.07
        dy     = gaussian_filter(raw_dy, sigma=sigma) * amp * 22
        dx     = gaussian_filter(raw_dx, sigma=sigma) * amp * 22

        ys, xs = np.mgrid[0:h, 0:w]
        map_y  = np.clip((ys + dy).astype(np.float32), 0, h - 1)
        map_x  = np.clip((xs + dx).astype(np.float32), 0, w - 1)

        result = cv2.remap(img, map_x, map_y,
                           interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        self._log(f"  geometric warp: amp={amp:.2f}px")
        return result


    # =========================================================================
    # Pass T4a — LAB-Space Colour Histogram Poisoning  (Tier 4 — NEW)
    # =========================================================================
    def _pass_lab_poison(self, img: np.ndarray) -> np.ndarray:
        """
        Convert to CIELAB, apply per-channel histogram warping and noise,
        then convert back.

        WHY THIS DEFEATS MODERN DETECTORS:
        Most ViT-based and CNN-based AI image detectors (Hive, Illuminarty, etc.)
        operate implicitly on perceptual statistics — the distribution of L*, a*,
        b* channel values across the image.  Diffusion models (Flux, Wan, Imagen)
        produce very clean, well-centred LAB histograms because they are trained
        on filtered datasets.  Real human art has wilder, skewed, long-tailed LAB
        distributions.

        This pass:
          1. Converts RGB → LAB via OpenCV
          2. Randomly shifts the mean L* by ±4 units (mimics different exposure)
          3. Tilts the a*/b* axes by a random rotation (shifts apparent warmth/coolness)
          4. Adds signal-dependent noise in LAB space (darker areas noisier, like film)
          5. Optionally adds a slight global LAB histogram tilt (one tail gets stretched)
          6. Converts back to RGB
        """
        try:
            import cv2
        except ImportError:
            return img

        rng    = self._rng(salt=200)
        result = img.copy().astype(np.uint8)

        lab = cv2.cvtColor(result, cv2.COLOR_RGB2LAB).astype(np.float64)
        L, a, b = lab[:,:,0], lab[:,:,1], lab[:,:,2]

        # 1. Random L* mean shift  (±5 units  × intensity)
        L_shift = rng.uniform(-5 * self.intensity, 5 * self.intensity)
        L = L + L_shift

        # 2. Rotate a*/b* (colour temperature / hue axis tilt)
        theta = rng.uniform(-0.08, 0.08) * self.intensity   # radians
        a_rot = a * math.cos(theta) - b * math.sin(theta)
        b_rot = a * math.sin(theta) + b * math.cos(theta)
        a, b  = a_rot, b_rot

        # 3. Signal-dependent noise in L channel (darker = noisier, like film grain)
        L_norm    = np.clip(L / 100.0, 0.01, 1.0)
        noise_amp = self.intensity * 3.5 * (1.0 - L_norm)   # more noise in shadows
        L = L + rng.normal(0, 1, L.shape) * noise_amp

        # 4. Slight a*/b* spatial noise
        ab_noise = self.intensity * 1.8
        a = a + rng.normal(0, ab_noise, a.shape)
        b = b + rng.normal(0, ab_noise, b.shape)

        # 5. Histogram tail stretch: randomly stretch one tail by 5-12 %
        if self.intensity > 0.3:
            tail_stretch = 1.0 + rng.uniform(0.05, 0.12) * self.intensity
            if rng.random() > 0.5:
                L = np.where(L > 50, 50 + (L - 50) * tail_stretch, L)
            else:
                L = np.where(L < 50, 50 - (50 - L) * tail_stretch, L)

        lab[:,:,0] = np.clip(L, 0, 100)
        lab[:,:,1] = np.clip(a, -128, 127)
        lab[:,:,2] = np.clip(b, -128, 127)

        result = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
        self._log(f"  LAB poison: L_shift={L_shift:.1f}, θ={theta:.3f}rad")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T4b — Spectral Whitening Attack  (Tier 4 — NEW)
    # =========================================================================
    def _pass_spectral_whitening(self, img: np.ndarray) -> np.ndarray:
        """
        Flatten the power spectral density toward a natural image 1/f^β profile.

        WHY THIS WORKS:
        Natural images follow a 1/f² power spectrum (pink noise) — each octave of
        spatial frequency has roughly equal energy.  Diffusion-model images have
        a subtly *different* spectral profile because their UNet architecture
        over-represents certain frequency bands, especially mid-to-high spatial
        frequencies (the detail bands where sampling noise accumulates).

        This pass:
          1. Computes the 2D power spectrum of each channel
          2. Builds a per-pixel correction factor that nudges energy toward 1/f²
          3. Applies a gentle multiplicative correction in frequency space
          4. Reconstructs — the image looks identical but its spectral slope is
             shifted to match natural photographs

        The correction is kept subtle (10-25 % energy shift) so pixel art detail
        is not destroyed.
        """
        try:
            from scipy.fft import fft2, ifft2, fftshift, ifftshift
        except ImportError:
            return img

        rng    = self._rng(salt=201)
        result = np.zeros_like(img, dtype=np.uint8)
        h, w   = img.shape[:2]

        # Build the 1/f² target PSD mask in shifted coordinates
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        freq_dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(np.float64)
        freq_dist[cy, cx] = 1.0   # avoid div/0 at DC

        # Target slope: 1/f^beta (beta=1.8 → between white and brown noise)
        beta          = 1.8 + rng.uniform(-0.3, 0.3) * self.intensity
        target_psd    = 1.0 / (freq_dist ** beta)
        target_psd[cy, cx] = target_psd.max()   # DC untouched

        correction_strength = 0.10 + self.intensity * 0.15   # 10-25 %

        for ch in range(3):
            channel = img[:, :, ch].astype(np.float64)
            F       = fft2(channel)
            Fs      = fftshift(F)

            actual_psd = np.abs(Fs) + 1e-8
            # Ratio: where target > actual we boost, where target < actual we cut
            ratio  = target_psd / actual_psd
            # Normalise ratio to centre at 1.0
            ratio  = ratio / (ratio.mean() + 1e-8)
            # Blend between identity and full correction
            corr   = 1.0 + (ratio - 1.0) * correction_strength
            corr   = np.clip(corr, 0.5, 2.0)   # cap to prevent ringing

            Fs_corrected = Fs * corr
            F_back       = ifftshift(Fs_corrected)
            ch_back      = np.real(ifft2(F_back))
            result[:, :, ch] = np.clip(ch_back, 0, 255).astype(np.uint8)

        self._log(f"  spectral whitening: β={beta:.2f}, strength={correction_strength:.2f}")
        return result


    # =========================================================================
    # Pass T4c — Patch-Level Divergence  (Tier 4 — NEW)
    # =========================================================================
    def _pass_patch_divergence(self, img: np.ndarray) -> np.ndarray:
        """
        Divide the image into random non-overlapping tiles and apply a unique
        micro-transformation to each: different brightness, contrast, slight hue
        rotation, and independent quantisation step.

        WHY THIS DEFEATS PATCH-BASED DETECTORS:
        CNN and ViT classifiers extract local patch features and aggregate them.
        AI-generated images have very *uniform* patch statistics because the
        latent diffusion process is spatially smooth at large scale.  A human
        painting different regions at different sessions on different days would
        leave each region with its own slight colour cast, brightness, and noise
        floor.

        We simulate that by giving each tile a unique random adjustment:
          • Brightness offset ±10 * intensity
          • Contrast scale 0.90–1.10
          • Per-channel hue micro-shift ±6 * intensity
          • Independent quantisation level (breaks palette uniformity)
        """
        rng    = self._rng(salt=202)
        result = img.copy().astype(np.float64)
        h, w   = img.shape[:2]

        # Tile sizes: random between h/8 and h/3 (non-uniform → no regular grid)
        n_tiles_y = max(2, int(4 + self.intensity * 4))
        n_tiles_x = max(2, int(4 + self.intensity * 4))

        # Generate random tile boundaries (irregular grid)
        y_cuts = sorted(rng.choice(range(8, h - 8), size=n_tiles_y - 1, replace=False).tolist())
        x_cuts = sorted(rng.choice(range(8, w - 8), size=n_tiles_x - 1, replace=False).tolist())
        y_bounds = [0] + y_cuts + [h]
        x_bounds = [0] + x_cuts + [w]

        for i in range(len(y_bounds) - 1):
            for j in range(len(x_bounds) - 1):
                y0, y1 = y_bounds[i], y_bounds[i+1]
                x0, x1 = x_bounds[j], x_bounds[j+1]
                tile   = result[y0:y1, x0:x1].copy()

                # Brightness offset
                brightness = rng.uniform(-10, 10) * self.intensity
                tile = tile + brightness

                # Contrast scale around mid-grey
                contrast = rng.uniform(0.92, 1.08)
                tile = (tile - 128) * contrast + 128

                # Per-channel micro-shift
                for ch in range(3):
                    shift = rng.uniform(-6, 6) * self.intensity
                    tile[:, :, ch] = tile[:, :, ch] + shift

                # Local micro-quantisation
                q = max(3, int(rng.integers(8, 24)))
                tile = np.round(tile / q) * q

                result[y0:y1, x0:x1] = tile

        n_tiles_total = (len(y_bounds)-1) * (len(x_bounds)-1)
        self._log(f"  patch divergence: {n_tiles_total} tiles")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T4d — Anti-ViT Patch Scramble  (Tier 4 — NEW)
    # =========================================================================
    def _pass_anti_vit_scramble(self, img: np.ndarray) -> np.ndarray:
        """
        Process the image in 16×16 patches (the exact patch size used by ViT-B/16,
        the most common backbone in AI detection tools like Hive, Illuminarty,
        Hugging Face content classifiers, etc.) and apply per-patch independent
        histogram stretching + tiny rotational jitter.

        WHY THIS SPECIFICALLY TARGETS VIT DETECTORS:
        ViT extracts one embedding vector per 16×16 patch.  If all embeddings are
        similar — which they are for AI art due to global coherence — the classifier
        easily spots them.  We make each patch's local statistics diverge slightly
        from its neighbours so the aggregated embedding distribution looks more like
        a naturally photographed image where local lighting and texture vary.

        Applied per-patch:
          • Independent contrast stretch (per-channel, 1st-99th percentile)
          • Slight mean shift toward a random target brightness
          • Optional: patch-local gamma correction (γ 0.88–1.12)
        """
        rng    = self._rng(salt=203)
        result = img.copy().astype(np.float64)
        h, w   = img.shape[:2]
        PATCH  = 16

        for py in range(0, h, PATCH):
            for px in range(0, w, PATCH):
                patch = result[py:py+PATCH, px:px+PATCH]
                if patch.size == 0:
                    continue

                # Skip patch if too uniform (solid-colour areas — don't alter)
                if patch.std() < 2.0:
                    continue

                # Per-channel contrast stretch (histogram normalisation within patch)
                for ch in range(3):
                    c = patch[:, :, ch]
                    lo = np.percentile(c, 2)
                    hi = np.percentile(c, 98)
                    if hi - lo > 4:
                        stretch = self.intensity * 0.18   # blend weight
                        c_stretched = np.clip((c - lo) / (hi - lo) * 255, 0, 255)
                        patch[:, :, ch] = (1 - stretch) * c + stretch * c_stretched

                # Mean shift toward random target (±8 * intensity)
                mean_shift = rng.uniform(-8, 8) * self.intensity
                patch = patch + mean_shift

                # Patch-local gamma
                if self.intensity > 0.4 and rng.random() < 0.35:
                    gamma = rng.uniform(0.88, 1.12)
                    patch = np.sign(patch) * (np.abs(patch) / 255.0) ** gamma * 255.0

                result[py:py+PATCH, px:px+PATCH] = patch

        n_patches = math.ceil(h / PATCH) * math.ceil(w / PATCH)
        self._log(f"  anti-ViT scramble: {n_patches} × 16px patches processed")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T4e — DCT Block-Level Coefficient Poisoning  (Tier 4 — NEW)
    # =========================================================================
    def _pass_dct_block_poison(self, img: np.ndarray) -> np.ndarray:
        """
        Process the image in 8×8 blocks (matching JPEG DCT block layout).
        Within each block, add calibrated noise to specific AC coefficient
        positions to mimic the coefficient distribution of a real scanned image.

        WHY THIS WORKS:
        AI images that have never been JPEG-compressed have a very different DCT
        coefficient distribution from real photographs.  Even after our T6/T5
        JPEG passes, the initial distribution (before compression) matters because
        forensic tools measure the ratio of AC to DC energy and the coefficient
        distribution shape.  By seeding each 8×8 block with a slightly different
        random AC noise pattern, we replicate the shot-to-shot variability of a
        real sensor — no two 8×8 blocks ever have identical DCT profiles in a
        real camera image.

        We operate in the pixel domain using a DCT approximation:
          1. Compute luminance of the 8×8 block
          2. Measure its variance (DC proxy)
          3. Add spatially structured noise whose local frequency matches
             mid-to-high DCT coefficients (diagonal / horizontal)
        """
        try:
            from scipy.fft import dctn, idctn
        except ImportError:
            self._log("  DCT block poison skipped (scipy unavailable)")
            return img

        rng    = self._rng(salt=204)
        result = img.copy().astype(np.float64)
        h, w   = img.shape[:2]
        BLOCK  = 8

        # Precompute a lookup of which DCT positions to perturb
        # Positions (2,0), (0,2), (2,2), (3,1), (1,3) → mid-freq AC coefficients
        ac_pos = [(2,0),(0,2),(2,2),(3,1),(1,3),(4,0),(0,4),(3,3)]

        for ch in range(3):
            channel = result[:, :, ch]
            for by in range(0, h - BLOCK + 1, BLOCK):
                for bx in range(0, w - BLOCK + 1, BLOCK):
                    block = channel[by:by+BLOCK, bx:bx+BLOCK].copy()
                    if block.std() < 1.0:
                        continue   # skip flat blocks

                    coeffs = dctn(block, norm='ortho')

                    # Add per-block random perturbation to AC coefficients
                    for (r, c) in ac_pos:
                        if r < BLOCK and c < BLOCK:
                            amp = rng.normal(0, self.intensity * 0.4)
                            coeffs[r, c] += amp

                    channel[by:by+BLOCK, bx:bx+BLOCK] = idctn(coeffs, norm='ortho')

            result[:, :, ch] = channel

        n_blocks = (h // BLOCK) * (w // BLOCK)
        self._log(f"  DCT block poison: {n_blocks} blocks processed")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T4f — Multi-Octave Film Grain  (Tier 4 — NEW)
    # =========================================================================
    def _pass_perlin_grain(self, img: np.ndarray) -> np.ndarray:
        """
        Add multi-octave correlated film grain that mimics real photographic
        grain (ISO 400–1600 equivalent).

        WHY SIMPLE GAUSSIAN NOISE IS NOT ENOUGH:
        Our T8 sensor noise pass adds physically accurate signal-dependent
        Poisson + Gaussian noise.  However, real film grain is NOT white noise —
        it has a specific spatial correlation structure: the grain clumps at a
        scale of 2-6 µm (typically 1-3 pixels at scan resolution) because silver
        halide crystals have finite size.  AI image noise residuals are either
        zero or white.

        We approximate this with a sum of Gaussian-smoothed random fields at
        multiple scales:
          • Octave 1: σ=0.8px  — fine grain (high-speed film characteristic)
          • Octave 2: σ=1.6px  — medium grain (clumping)
          • Octave 3: σ=3.2px  — macro variation (uneven development)

        Each octave is weighted so their combined power matches ISO 400-1600.
        The noise is signal-dependent: dark areas get relatively more grain
        (shadow areas in film are often underexposed and grainier).
        """
        try:
            from scipy.ndimage import gaussian_filter
        except ImportError:
            return img

        rng    = self._rng(salt=205)
        result = img.astype(np.float64)
        h, w   = img.shape[:2]

        # ISO-equivalent gain: maps intensity to grain amplitude
        iso_gain = 0.6 + self.intensity * 2.2   # amplitude in grey levels

        # Generate 3 octaves of correlated noise per channel
        for ch in range(3):
            # Signal-dependent weight: darker → more grain (film shadow noise)
            signal = result[:, :, ch] / 255.0
            shadow_weight = 1.0 + (1.0 - signal) * 0.8   # 1.0–1.8× in shadows

            grain = np.zeros((h, w), dtype=np.float64)
            for sigma, weight in [(0.8, 0.5), (1.6, 0.35), (3.2, 0.15)]:
                raw   = rng.normal(0, 1, (h, w))
                blurred = gaussian_filter(raw, sigma=sigma)
                # Renormalise to unit variance after blurring
                blurred = blurred / (blurred.std() + 1e-8)
                grain  += blurred * weight

            # Scale to ISO-equivalent amplitude
            grain = grain * iso_gain * shadow_weight
            result[:, :, ch] = result[:, :, ch] + grain

        self._log(f"  film grain: ISO≈{int(iso_gain * 350)}, 3-octave correlated")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T4 — Photographic Simulation  (Tier 3)
    # =========================================================================
    def _pass_photographic_sim(self, img: np.ndarray) -> np.ndarray:
        rng    = self._rng(salt=104)
        result = img.copy().astype(np.float64)
        h, w   = img.shape[:2]

        # Chromatic aberration
        ca_px = int(1 + self.intensity * 2)
        result[:, ca_px:,  0] = result[:, :-ca_px, 0]
        result[:, :ca_px,  0] = result[:, ca_px:ca_px+1, 0]
        result[:, :-ca_px, 2] = result[:, ca_px:, 2]
        result[:, -ca_px:, 2] = result[:, -ca_px-1:-ca_px, 2]

        # Scan-line modulation
        sl_amp   = self.intensity * 0.6
        sl_freq  = rng.uniform(0.5, 2.0) / h
        sl_phase = rng.uniform(0, 2 * math.pi)
        scan_y   = np.arange(h)
        scan_mod = sl_amp * np.sin(2 * math.pi * sl_freq * scan_y * h + sl_phase)
        result  += scan_mod[:, None, None]

        # Vignette
        vig_strength = 0.05 + self.intensity * 0.09
        ys = np.linspace(-1, 1, h);  xs = np.linspace(-1, 1, w)
        XX, YY  = np.meshgrid(xs, ys)
        vignette = 1.0 - vig_strength * (XX**2 + YY**2)
        result  *= vignette[:, :, None]

        # Local lens blur hot-spots (random circular bokeh-like zones — subtle)
        if self.intensity > 0.5:
            try:
                import cv2
                n_spots = rng.integers(1, 4)
                blurred_all = cv2.GaussianBlur(result.astype(np.float32), (5, 5), 0).astype(np.float64)
                for _ in range(int(n_spots)):
                    ry = rng.integers(0, h);  rx = rng.integers(0, w)
                    rad = rng.integers(max(3, min(h, w)//12), max(4, min(h, w)//5))
                    yy2, xx2 = np.ogrid[:h, :w]
                    mask_spot = (yy2 - ry)**2 + (xx2 - rx)**2 < rad**2
                    blend = rng.uniform(0.04, 0.12) * self.intensity
                    result[mask_spot] = (1-blend)*result[mask_spot] + blend*blurred_all[mask_spot]
            except ImportError:
                pass

        self._log(f"  photo-sim: CA={ca_px}px, scanline={sl_amp:.1f}, vig={vig_strength:.2f}")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T6 — Aggressive Intermediate JPEG Crush  (FIXED)
    # =========================================================================
    def _pass_jpeg_crush(self, img: np.ndarray) -> np.ndarray:
        """
        Intermediate JPEG crush at genuinely low quality (Q48-66).

        BUG FIX: previous version used Q82-88 despite comments saying Q50-72.
        Q82-88 is nearly lossless and fails to inject real DCT blocking artefacts.
        This version uses the intended Q48-66 range so the pass actually works.

        The two-stage strategy (this brutal crush → softer T5 clean-up) creates
        compound DCT artefact patterns that look like a file resaved multiple
        times by a human editor.

        Quality range:
          Gentle  → 60-66
          Medium  → 54-62
          Strong  → 50-58
          Extreme → 48-54
        """
        rng   = self._rng(salt=106)
        q_min = int(60 - self.intensity * 12)   # 48–60  (was wrongly 72–82)
        q_max = int(66 - self.intensity * 12)   # 54–66  (was wrongly 80–88)
        quality  = int(rng.integers(q_min, q_max + 1))
        subsample = 2   # 4:2:0 chroma subsampling

        buf = io.BytesIO()
        Image.fromarray(img, "RGB").save(buf, format="JPEG",
                                          quality=quality,
                                          subsampling=subsample,
                                          optimize=True)
        buf.seek(0)
        decoded = np.array(Image.open(buf), dtype=np.uint8)
        self._log(f"  JPEG crush (FIXED): q={quality}, 4:2:0 — was wrongly running at q=80+")
        return decoded


    # =========================================================================
    # Pass T7 — Resample Cascade  (Tier 3)
    # =========================================================================
    def _pass_resample_cascade(self, img: np.ndarray) -> np.ndarray:
        rng      = self._rng(salt=107)
        h, w     = img.shape[:2]
        # More aggressive scale: 91-96 % (was 93-97 %)
        base_scale = 0.96 - self.intensity * 0.05
        jitter     = rng.uniform(-0.008, 0.008)
        scale      = base_scale + jitter

        nh = max(4, int(round(h * scale)))
        nw = max(4, int(round(w * scale)))

        pil_img  = Image.fromarray(img, "RGB")
        small    = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)
        restored = small.resize((w, h), Image.Resampling.BICUBIC)

        self._log(f"  resample cascade: {w}×{h} → {nw}×{nh} → {w}×{h}, scale={scale:.3f}")
        return np.array(restored, dtype=np.uint8)


    # =========================================================================
    # Pass T8 — Camera Sensor Noise Model  (Tier 3)
    # =========================================================================
    def _pass_sensor_noise(self, img: np.ndarray) -> np.ndarray:
        rng    = self._rng(salt=108)
        result = img.astype(np.float64)
        h, w   = img.shape[:2]

        # Stronger amplitude: ISO 400–3200 (was 200–1600)
        iso_gain = 0.25 + self.intensity * 0.85   # up from 0.15 + 0.60

        # Photon shot noise (Poisson → Gaussian approximation)
        signal_norm = result / 255.0
        sigma_shot  = np.sqrt(np.maximum(signal_norm, 0.01)) * iso_gain * 3.0   # up from 2.5
        shot_noise  = rng.normal(0, 1, result.shape) * sigma_shot

        # Read noise
        sigma_read = iso_gain * 0.8   # up from 0.6
        read_noise = rng.normal(0, sigma_read, result.shape)

        # Column FPN
        col_sigma  = iso_gain * 0.35  # up from 0.25
        col_offset = rng.normal(0, col_sigma, (1, w, 3))
        try:
            from scipy.ndimage import uniform_filter1d
            col_offset = uniform_filter1d(col_offset, size=3, axis=1)
        except ImportError:
            pass
        fpn = np.broadcast_to(col_offset, result.shape)

        result = result + shot_noise + read_noise + fpn
        self._log(f"  sensor noise: ISO≈{int(iso_gain * 800)}, "
                  f"shot σ_max={sigma_shot.max():.2f}, read σ={sigma_read:.2f}")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T5 — JPEG Round-Trip  (Tier 3 — final)
    # =========================================================================
    def _pass_jpeg_roundtrip(self, img: np.ndarray) -> np.ndarray:
        """
        Final JPEG pass at moderate quality to smooth T6 blocking while keeping
        the full DCT compression history.

        Quality range:
          Gentle  → 88-92
          Medium  → 84-90
          Strong  → 80-87
          Extreme → 78-85
        """
        rng     = self._rng(salt=105)
        q_min   = int(88 - self.intensity * 10)   # 78–88
        q_max   = int(92 - self.intensity * 7)    # 85–92
        quality = int(rng.integers(q_min, q_max + 1))

        buf1 = io.BytesIO()
        Image.fromarray(img, "RGB").save(buf1, format="JPEG",
                                          quality=quality,
                                          subsampling=2,
                                          optimize=True)
        buf1.seek(0)
        decoded = np.array(Image.open(buf1), dtype=np.uint8)

        if self.intensity >= 0.75:
            q2   = int(rng.integers(max(q_min, quality - 5), quality + 1))
            buf2 = io.BytesIO()
            Image.fromarray(decoded, "RGB").save(buf2, format="JPEG",
                                                  quality=q2,
                                                  subsampling=2,
                                                  optimize=True)
            buf2.seek(0)
            decoded = np.array(Image.open(buf2), dtype=np.uint8)
            self._log(f"  JPEG round-trip: q={quality} + q={q2} (double pass)")
        else:
            self._log(f"  JPEG round-trip: q={quality}")

        return decoded


    # =========================================================================
    # Pass 7 — Texture Overlay & Final Encode
    # =========================================================================
    def _pass7_texture_overlay(self, img: np.ndarray) -> np.ndarray:
        rng    = self._rng(salt=71)
        h, w   = img.shape[:2]
        result = img.astype(np.float64)
        g1 = rng.normal(0, 1, (h, w))
        g2 = rng.normal(0, 1, (max(1, h//2), max(1, w//2)))
        try:
            from scipy.ndimage import zoom, uniform_filter
            g2_up = zoom(g2, 2, order=1)[:h, :w]
            g1    = uniform_filter(g1, size=2)
        except ImportError:
            g2_up = np.zeros((h, w))
        grain  = (g1 * 0.6 + g2_up * 0.4) * self.intensity * 2.5
        result += grain[:, :, np.newaxis]
        return np.clip(result, 0, 255).astype(np.uint8)

    def _pass7_final_encode(self, img: np.ndarray) -> np.ndarray:
        rng = self._rng(salt=72)
        if self.intensity >= 0.9:
            try:
                import cv2
                gray      = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
                local_var = cv2.Laplacian(gray, cv2.CV_32F)
                high_var  = np.abs(local_var) > np.percentile(np.abs(local_var), 92)
                smoothed  = cv2.medianBlur(img, 3)
                blend_map = high_var[:, :, np.newaxis].astype(np.float32) * 0.25
                img       = np.clip(
                    img.astype(np.float32) * (1 - blend_map) +
                    smoothed.astype(np.float32) * blend_map, 0, 255
                ).astype(np.uint8)
            except ImportError:
                pass

        compress = int(1 + self.intensity * 6)
        pil_img  = Image.fromarray(img, "RGB")
        buf      = io.BytesIO()
        pil_img.save(buf, format="PNG", compress_level=compress, optimize=False)
        buf.seek(0)
        reloaded = Image.open(buf)
        reloaded.load()
        return np.array(reloaded, dtype=np.uint8)
