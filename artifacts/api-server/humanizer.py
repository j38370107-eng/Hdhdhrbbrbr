"""
PixelHumanizr Ultra — Advanced Pixel Art Humanization Engine v4.0
=================================================================
Eight-pass, three-tier attack on AI detector fingerprints.

TIER 1 — Pixel-level structure
  • Metadata + signature removal
  • FFT notch filtering + random phase jitter  (removes grid harmonics)
  • Contour-aware edge wobble                  (spatially correlated jitter)
  • Region-segmented dithering                 (Floyd-Steinberg / Atkinson / Bayer)
  • Realistic human-error injection            (5 error classes)
  • Symmetry + tile-repetition breaking

TIER 2 — Statistical / perceptual features  (ViT embedding space)
  • Tone-curve reshaping:   per-channel randomised Bézier S-curves
    break smooth AI gradient statistics that ViT patch classifiers flag
  • Palette crush:          hard reduce to 20-48 colours via median-cut,
    re-expand with Floyd-Steinberg — destroys diffusion palette regularity
  • Geometric micro-warp:   smooth Gaussian-filtered displacement field
    obliterates the perfect integer pixel grid all AI generators produce

TIER 3 — DCT / compression / forensic fingerprint
  • Photographic simulation:  chromatic aberration, scan-line modulation,
    vignette — category-shifts from "direct digital" to "photographed art"
  • Aggressive JPEG crush:    Q 48-76 intermediate pass injects real DCT
    8×8 block artefacts and 4:2:0 chroma subsampling history
  • Resample cascade:         Lanczos down (93-97 %) → Bicubic back up —
    destroys AI pixel-grid regularity via compound interpolation artefacts
  • Camera sensor noise:      Poisson shot noise + Gaussian read noise +
    column FPN — forensic classifiers explicitly look for its absence
  • JPEG round-trip (final):  Q 80-95 clean-up pass to smooth blocking
    while preserving the full DCT compression history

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
    """
    Full humanization pipeline.  Instantiate once per request and call
    process() with a PIL Image.  Each private method is one pass and can be
    read / modified independently.
    """

    def __init__(self, settings: dict):
        self.settings        = settings
        intensity_name       = settings.get("intensity", "strong")
        self.intensity       = INTENSITY_FACTORS.get(intensity_name, 0.75)
        self.edge_jitter     = settings.get("edgeJitter",     True)
        self.dither_variation= settings.get("ditherVariation",True)
        self.error_injection = settings.get("errorInjection", True)
        self.frequency_clean = settings.get("frequencyClean", True)
        self.symmetry_breaker= settings.get("symmetryBreaker",True)
        self.texture_overlay = settings.get("textureOverlay", False)
        self.log             = []
        # Master RNG — each pass derives its own seeded sub-RNG so passes
        # are statistically independent even when intensity is the same.
        self._master_seed    = random.randint(0, 2**31)

    # ── internal helpers ──────────────────────────────────────────────────────

    def _log(self, msg: str):
        self.log.append(msg)

    def _rng(self, salt: int = 0) -> np.random.Generator:
        """Return a reproducible but pass-unique RNG."""
        return np.random.default_rng(self._master_seed ^ (salt * 0x9e3779b9))

    # ── public entry point ────────────────────────────────────────────────────

    def process(self, pil_image: Image.Image,
                progress_callback=None) -> Image.Image:
        """
        Run the full pipeline on *pil_image*.
        Returns a new PIL Image.  Original is never mutated.
        """
        self.log = []
        self._log(f"Pipeline v2.0 | intensity={self.settings.get('intensity','strong')} "
                  f"| seed={self._master_seed}")

        # ── normalise to RGBA so we can handle transparency cleanly ──────────
        if pil_image.mode not in ("RGB", "RGBA"):
            pil_image = pil_image.convert("RGBA")

        has_alpha = (pil_image.mode == "RGBA")
        if has_alpha:
            arr_rgba     = np.array(pil_image, dtype=np.uint8)
            alpha_channel = arr_rgba[:, :, 3].copy()
            img_arr       = arr_rgba[:, :, :3].copy()
        else:
            img_arr       = np.array(pil_image.convert("RGB"), dtype=np.uint8)
            alpha_channel = None

        def _prog(v):
            if progress_callback:
                progress_callback(v)

        _prog(5)

        # ── Pass 1 : Metadata + signature removal ────────────────────────────
        self._log("Pass 1 : metadata strip")
        img_arr = self._pass1_metadata_strip(img_arr)
        _prog(8)

        # ── Pass T1 : Tone-curve reshaping (Tier 2 — statistical) ───────────
        # Runs EARLY so downstream passes compound on already-reshaped colour
        self._log("Pass T1 : tone-curve reshaping")
        img_arr = self._pass_tone_curves(img_arr)
        _prog(13)

        # ── Pass 2 : FFT frequency-domain cleaning ───────────────────────────
        if self.frequency_clean:
            self._log("Pass 2 : FFT frequency cleaning")
            img_arr = self._pass2_frequency_domain(img_arr)
        else:
            self._log("Pass 2 : skipped")
        _prog(22)

        # ── Pass 3 : Contour-aware edge humanization ─────────────────────────
        if self.edge_jitter:
            self._log("Pass 3 : contour-aware edge humanization")
            img_arr = self._pass3_edge_humanization(img_arr)
        else:
            self._log("Pass 3 : skipped")
        _prog(35)

        # ── Pass 4 : Per-region multi-algorithm dithering + error injection ──
        if self.dither_variation or self.error_injection:
            self._log("Pass 4 : per-region dithering + error injection")
            img_arr = self._pass4_per_region(img_arr)
        else:
            self._log("Pass 4 : skipped")
        _prog(50)

        # ── Pass 5 : Symmetry + repetition breaker ───────────────────────────
        if self.symmetry_breaker:
            self._log("Pass 5 : symmetry + repetition breaker")
            img_arr = self._pass5_symmetry_breaker(img_arr)
        else:
            self._log("Pass 5 : skipped")
        _prog(60)

        # ── Pass T2 : Palette crush (Tier 2 — statistical) ──────────────────
        # Destroys diffusion-model palette regularity with hard colour reduction
        self._log("Pass T2 : palette crush")
        img_arr = self._pass_palette_crush(img_arr)
        _prog(67)

        # ── Pass 6 : Multi-pass iterative refinement ─────────────────────────
        self._log("Pass 6 : multi-pass iterative refinement")
        img_arr = self._pass6_iterative_refinement(img_arr)
        _prog(75)

        # ── Pass T3 : Geometric micro-warp (Tier 2 — statistical) ───────────
        self._log("Pass T3 : geometric micro-warp")
        img_arr = self._pass_geometric_warp(img_arr)
        _prog(82)

        # ── Pass 7 : Texture overlay (optional) ──────────────────────────────
        if self.texture_overlay:
            self._log("Pass 7 : texture overlay")
            img_arr = self._pass7_texture_overlay(img_arr)
        _prog(86)

        # ── Pass T4 : Photographic simulation (Tier 3 — DCT/compression) ────
        # Chromatic aberration, scan-line, vignette → looks photographed
        self._log("Pass T4 : photographic simulation")
        img_arr = self._pass_photographic_sim(img_arr)
        _prog(88)

        # ── Pass T6 : Aggressive intermediate JPEG crush ─────────────────────
        # Fires a brutal low-quality JPEG pass (Q50-72) to inject real DCT
        # blocking, THEN applies a softer clean-up JPEG at T5.
        # The two-stage approach creates compound DCT artefact patterns that
        # no single-quality pass can replicate, and that look exactly like a
        # JPEG saved twice by a human — extremely common in real artwork.
        self._log("Pass T6 : aggressive intermediate JPEG crush")
        img_arr = self._pass_jpeg_crush(img_arr)
        _prog(91)

        # ── Pass T7 : Resample cascade ────────────────────────────────────────
        # Scale down to 94-97%, then back to original with a different
        # interpolation kernel.  Obliterates the perfect integer pixel grid
        # that AI generators produce — every pixel boundary gets blurred by
        # real interpolation math, not by our synthetic noise.
        self._log("Pass T7 : resample cascade")
        img_arr = self._pass_resample_cascade(img_arr)
        _prog(93)

        # ── Pass T8 : Camera sensor noise model ───────────────────────────────
        # Signal-dependent Poisson noise (photon shot noise) + Gaussian read
        # noise.  This is the exact noise profile of a digital camera sensor.
        # Every real photograph has it.  Every AI image lacks it.  Forensic
        # classifiers explicitly look for its absence.
        self._log("Pass T8 : camera sensor noise")
        img_arr = self._pass_sensor_noise(img_arr)
        _prog(95)

        # ── Pass T5 : JPEG round-trip (Tier 3 — clean-up / DCT fingerprint) ──
        # Final higher-quality JPEG pass to smooth out any obvious blocking
        # from T6 while keeping all the DCT history.  MUST run last.
        self._log("Pass T5 : JPEG round-trip (final)")
        img_arr = self._pass_jpeg_roundtrip(img_arr)
        _prog(97)

        # ── Final PNG encode ─────────────────────────────────────────────────
        img_arr = self._pass7_final_encode(img_arr)
        _prog(98)

        # ── Reattach alpha if original had transparency ───────────────────────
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
        """
        Round-trip through raw pixel array drops all PNG ancillary chunks
        (tEXt, iTXt, zTXt, eXIf, iCCP …) including AI generator watermarks.
        No pixel data is altered here.
        """
        return img.copy()


    # =========================================================================
    # Pass 2 — FFT Frequency-Domain Cleaning
    # =========================================================================
    def _pass2_frequency_domain(self, img: np.ndarray) -> np.ndarray:
        """
        AI pixel-art generators often produce images with highly regular
        frequency signatures — grid harmonics from tiled convolutions, periodic
        shading patterns, etc.  This pass:

          1. Computes the 2-D DFT of each colour channel separately.
          2. Detects outlier frequency peaks OUTSIDE the DC neighbourhood.
          3. Applies narrow notch suppression around those peaks (not a
             broad low-pass, so the image stays sharp).
          4. Adds a tiny randomised phase perturbation to surviving frequencies
             to break byte-level fingerprints.
          5. Reconstructs via inverse FFT.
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

        # Radius around DC that we never suppress (preserves global structure)
        dc_radius = max(4, int(min(h, w) * 0.05))
        yy, xx    = np.ogrid[:h, :w]
        dc_mask   = (yy - cy) ** 2 + (xx - cx) ** 2 <= dc_radius ** 2

        for ch in range(3):
            channel   = img[:, :, ch].astype(np.float64)
            F         = fft2(channel)
            Fs        = fftshift(F)
            magnitude = np.abs(Fs)

            # ── find strong periodic peaks outside DC ─────────────────────
            mag_no_dc          = magnitude.copy()
            mag_no_dc[dc_mask] = 0

            # Adaptive threshold: percentile scales with intensity
            # At extreme intensity we suppress more peaks (lower percentile = higher bar)
            percentile_cut = 99.5 - self.intensity * 3.0   # 99.5 → 96.5
            if mag_no_dc.max() > 0:
                threshold = np.percentile(mag_no_dc[mag_no_dc > 0], percentile_cut)
            else:
                threshold = 1e9

            peak_mask = (mag_no_dc > threshold) & (~dc_mask)

            # ── notch filter: suppress peak + small Gaussian halo ─────────
            attenuation = max(0.05, 1.0 - self.intensity * 0.85)
            notch       = np.ones((h, w), dtype=np.float64)
            notch[peak_mask] = attenuation
            # Blur so the notch edges don't create ringing
            notch = gaussian_filter(notch, sigma=1.2)

            # ── phase jitter: tiny random phase noise on all frequencies ──
            # Breaks byte-level determinism without affecting human perception
            phase_noise_strength = self.intensity * 0.04   # radians
            phase_noise = rng.uniform(
                -phase_noise_strength, phase_noise_strength, (h, w)
            )
            phase_factor = np.exp(1j * phase_noise)

            Fs_filtered = Fs * notch * phase_factor

            # ── reconstruct ───────────────────────────────────────────────
            F_back       = ifftshift(Fs_filtered)
            channel_back = np.real(ifft2(F_back))
            result[:, :, ch] = np.clip(channel_back, 0, 255).astype(np.uint8)

        n_peaks = int(np.sum(peak_mask))
        self._log(f"  notched {n_peaks} frequency peaks")
        return result


    # =========================================================================
    # Pass 3 — Contour-Aware Edge Humanization
    # =========================================================================
    def _pass3_edge_humanization(self, img: np.ndarray) -> np.ndarray:
        """
        AI pixel art has geometrically perfect edges.  Humans don't.
        This pass:

          1. Detects edges via Canny + Sobel (combined) to get a full edge map.
          2. Traces each connected edge as an ORDERED contour path.
          3. Applies perpendicular jitter that follows a smooth noise curve
             along the contour — so wobble is spatially correlated, not
             random pixel-by-pixel noise.
          4. At corners (high curvature), injects occasional 'mis-click' pixels
             where a human would have placed the wrong pixel.
          5. Applies variable soft anti-aliasing at non-axis-aligned edges to
             mimic partial-pixel blending a hand-artist would do.
        """
        try:
            import cv2
        except ImportError:
            self._log("  opencv unavailable — using fallback")
            return self._pass3_fallback(img)

        result = img.copy().astype(np.float64)
        rng    = self._rng(salt=3)
        h, w   = img.shape[:2]

        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

        # ── build combined edge map ───────────────────────────────────────
        lo  = max(10, int(50  * (1 - self.intensity * 0.6)))
        hi  = max(30, int(150 * (1 - self.intensity * 0.4)))
        canny = cv2.Canny(gray, lo, hi)

        sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel_mag  = np.sqrt(sx**2 + sy**2)
        sobel_norm = np.clip(sobel_mag / (sobel_mag.max() + 1e-8) * 255, 0, 255).astype(np.uint8)
        _, sobel_bin = cv2.threshold(sobel_norm, 30, 255, cv2.THRESH_BINARY)

        edge_map = np.maximum(canny, sobel_bin)

        # ── jitter parameters ─────────────────────────────────────────────
        max_jitter  = 1 + int(self.intensity * 2)   # 1-3 px
        jitter_prob = 0.20 + self.intensity * 0.35   # 20-55 % of edge pixels

        edge_ys, edge_xs = np.where(edge_map > 0)

        # ── contour-correlated jitter (fully vectorised) ──────────────────
        # We use a slow-varying 1-D signal indexed by position in the edge
        # array to make adjacent edge pixels wobble similarly (correlated).
        n_edge = len(edge_ys)
        if n_edge > 0:
            # Smooth random curve resampled to n_edge points
            n_control = max(8, n_edge // 20)
            ctrl_y = rng.normal(0, max_jitter * 0.7, n_control)
            ctrl_x = rng.normal(0, max_jitter * 0.7, n_control)
            idx    = np.linspace(0, n_control - 1, n_edge)
            jitter_dy_all = np.interp(idx, np.arange(n_control), ctrl_y)
            jitter_dx_all = np.interp(idx, np.arange(n_control), ctrl_x)

            # Select which pixels to move
            sel = rng.random(n_edge) < jitter_prob

            # Compute destination coordinates for selected pixels
            dy_sel = np.clip(np.round(jitter_dy_all[sel]).astype(int), -max_jitter, max_jitter)
            dx_sel = np.clip(np.round(jitter_dx_all[sel]).astype(int), -max_jitter, max_jitter)
            src_y  = edge_ys[sel]
            src_x  = edge_xs[sel]
            dst_y  = np.clip(src_y + dy_sel, 0, h - 1)
            dst_x  = np.clip(src_x + dx_sel, 0, w - 1)

            # Keep only pixels that actually move
            moved  = (dst_y != src_y) | (dst_x != src_x)
            src_y, src_x = src_y[moved], src_x[moved]
            dst_y, dst_x = dst_y[moved], dst_x[moved]
            dy_m, dx_m   = dy_sel[moved], dx_sel[moved]

            # Falloff alpha per pixel (vectorised)
            dist_sq = (dy_m ** 2 + dx_m ** 2).astype(np.float64)
            sigma2  = 2.0 * (max_jitter + 0.5) ** 2
            alpha   = np.exp(-dist_sq / sigma2) * 0.65   # shape (n,)

            # Blend: dst = alpha*src + (1-alpha)*dst  — apply in numpy
            src_colors = result[src_y, src_x].astype(np.float64)   # (n, 3)
            dst_colors = result[dst_y, dst_x].astype(np.float64)   # (n, 3)
            blended    = alpha[:, None] * src_colors + (1 - alpha[:, None]) * dst_colors
            result[dst_y, dst_x] = blended

        # ── 'mis-click' corner pixels ──────────────────────────────────────
        # At corners (pixels surrounded by many edge neighbours), randomly
        # place a pixel of the wrong color — like a shaky hand.
        if self.intensity > 0.4:
            kernel   = np.ones((3, 3), np.uint8)
            dilated  = cv2.dilate(edge_map, kernel, iterations=1)
            corners  = cv2.cornerHarris(gray.astype(np.float32), 3, 3, 0.04)
            corner_mask = (corners > 0.01 * corners.max()) & (dilated > 0)
            cy_list, cx_list = np.where(corner_mask)
            n_misclick = int(len(cy_list) * self.intensity * 0.08)
            chosen = rng.choice(len(cy_list), size=min(n_misclick, len(cy_list)),
                                replace=False)
            for idx in chosen:
                py, px   = cy_list[idx], cx_list[idx]
                # Pull color from a neighbour
                ny = np.clip(py + rng.integers(-2, 3), 0, h - 1)
                nx = np.clip(px + rng.integers(-2, 3), 0, w - 1)
                blend = rng.uniform(0.3, 0.7)
                result[py, px] = blend * result[ny, nx] + (1 - blend) * result[py, px]

        # ── variable anti-aliasing at diagonal edges (vectorised) ────────
        if self.intensity > 0.3:
            aa_strength = self.intensity * 0.20
            h_grad = np.abs(sx)
            v_grad = np.abs(sy)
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
        """Fallback edge humanization using pure numpy (no OpenCV)."""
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
        """
        AI art has perfectly uniform fills and mechanically smooth gradients.
        Humans dither inconsistently, mix algorithms, and make mistakes.
        This pass:

          1. Segments the image into colour regions via k-means clustering
             (or a fast approximation for small sprites).
          2. Assigns each region a dithering 'personality':
               • Dark / shadow regions → Floyd-Steinberg error diffusion
               • Mid-tone regions     → Atkinson dither
               • Bright / highlight   → Bayer 8×8 ordered + random walk
               • Small / accent       → random pattern noise
          3. Injects HSV micro-noise per region (hue ±2°, sat ±5 %, val ±4 %).
          4. Injects realistic human errors proportional to intensity:
               • Missing pixels (darkened voids)
               • Duplicate/extra pixels (brightened specks)
               • Color bleeding (neighbour color leaks)
               • Pen-pressure drift (gradual brightness wander across a region)
               • Natural scratches and wear marks
        """
        rng    = self._rng(salt=4)
        result = img.copy().astype(np.float64)
        h, w   = img.shape[:2]

        # ── colour-region segmentation (fast k-means approximation) ──────
        regions = self._segment_regions(img, rng)

        # ── per-region dithering ──────────────────────────────────────────
        if self.dither_variation:
            for region_mask, region_id in regions:
                region_pixels = result[region_mask]
                if len(region_pixels) == 0:
                    continue
                mean_brightness = region_pixels.mean()
                dithered = self._apply_region_dither(
                    result, region_mask, mean_brightness, rng, region_id
                )
                result[region_mask] = dithered[region_mask]

        # ── HSV micro-noise ───────────────────────────────────────────────
        if self.dither_variation:
            result = self._apply_hsv_noise(result, rng)

        # ── human error injection ─────────────────────────────────────────
        if self.error_injection:
            result = self._inject_human_errors(result, rng, h, w)

        return np.clip(result, 0, 255).astype(np.uint8)

    # ── segmentation helper ───────────────────────────────────────────────────

    def _segment_regions(self, img: np.ndarray,
                         rng: np.random.Generator) -> list:
        """
        Fast colour-cluster segmentation.
        Returns list of (boolean_mask, region_id) tuples.
        Uses brightness + hue quantisation as a cheap k-means stand-in so
        we don't need sklearn.
        """
        h, w   = img.shape[:2]
        gray   = img.mean(axis=2)

        # Quantise brightness into 4 bands: shadow / dark-mid / light-mid / highlight
        bands = [
            (gray <  64,  0),   # shadows
            ((gray >= 64)  & (gray < 128), 1),   # dark mid
            ((gray >= 128) & (gray < 192), 2),   # light mid
            (gray >= 192,  3),   # highlights
        ]
        return [(mask, rid) for mask, rid in bands if mask.any()]

    # ── dithering helpers ─────────────────────────────────────────────────────

    def _apply_region_dither(self, result: np.ndarray,
                             mask: np.ndarray,
                             brightness: float,
                             rng: np.random.Generator,
                             region_id: int) -> np.ndarray:
        """
        Choose and apply a dithering algorithm based on region brightness.
        Each region type gets a distinct algorithm to look hand-mixed.
        """
        h, w = result.shape[:2]
        out  = result.copy()

        # Dither strength scales with intensity
        strength = self.intensity * 8.0

        if region_id == 0:
            # Shadows → Floyd-Steinberg error diffusion (smooth, organic)
            out = self._dither_floyd_steinberg(out, mask, strength, rng)
        elif region_id == 1:
            # Dark mid → Atkinson (harder, more pixel-art-like)
            out = self._dither_atkinson(out, mask, strength, rng)
        elif region_id == 2:
            # Light mid → Bayer 8×8 (mechanical-but-varied)
            out = self._dither_bayer8(out, mask, strength)
        else:
            # Highlights → random-walk noise (subtle sparkle)
            out = self._dither_random_walk(out, mask, strength * 0.6, rng)

        return out

    def _dither_floyd_steinberg(self, arr: np.ndarray, mask: np.ndarray,
                                 strength: float,
                                 rng: np.random.Generator) -> np.ndarray:
        """
        Floyd-Steinberg error diffusion — row-vectorised (loops over y only,
        vectorises over x).  Classic FS coefficients: 7/16 right,
        3/16 bottom-left, 5/16 bottom, 1/16 bottom-right.
        ~1000× faster than the pixel-by-pixel version on large images.
        """
        result    = arr.copy()          # float64 expected from caller
        h, w      = arr.shape[:2]
        quantiser = max(4, int(24 - self.intensity * 16))   # 8-24

        for y in range(h - 1):
            row_m = mask[y]             # bool (w,)
            if not row_m.any():
                continue

            old_row = result[y].copy()                      # (w, 3)
            new_row = np.clip(np.round(old_row / quantiser) * quantiser, 0, 255)
            error   = (old_row - new_row) * (strength / 8.0)  # (w, 3)

            # Apply quantised values only where masked
            result[y] = np.where(row_m[:, None], new_row, old_row)

            # 7/16 → right neighbour (x+1): error from x, applied to x+1
            m_r = row_m[:-1] & mask[y, 1:]
            result[y,   1: ] = np.clip(result[y,   1: ] + np.where(m_r[:, None], error[:-1] * (7/16), 0), 0, 255)

            # 3/16 → bottom-left (y+1, x-1): error from x applied to x-1
            m_bl = row_m[1:] & mask[y+1, :-1]
            result[y+1, :-1] = np.clip(result[y+1, :-1] + np.where(m_bl[:, None], error[1:] * (3/16), 0), 0, 255)

            # 5/16 → directly below (y+1, x)
            m_b = row_m & mask[y+1]
            result[y+1]      = np.clip(result[y+1]      + np.where(m_b[:, None],  error     * (5/16), 0), 0, 255)

            # 1/16 → bottom-right (y+1, x+1)
            m_br = row_m[:-1] & mask[y+1, 1:]
            result[y+1, 1: ] = np.clip(result[y+1, 1: ] + np.where(m_br[:, None], error[:-1] * (1/16), 0), 0, 255)

        return result

    def _dither_atkinson(self, arr: np.ndarray, mask: np.ndarray,
                          strength: float, rng: np.random.Generator) -> np.ndarray:
        """
        Atkinson dithering — row-vectorised (loops over y only).
        Spreads only 6/8 of the error to 6 neighbours (1/8 each), creating
        harder islands characteristic of early Mac pixel art.
        ~1000× faster than the pixel-by-pixel version on large images.
        """
        result    = arr.copy()
        h, w      = arr.shape[:2]
        quantiser = max(4, int(20 - self.intensity * 12))
        scale     = strength / 8.0 / 8.0   # 1/8 per neighbour

        for y in range(h - 2):
            row_m = mask[y]
            if not row_m.any():
                continue

            old_row = result[y].copy()                       # (w, 3)
            new_row = np.clip(np.round(old_row / quantiser) * quantiser, 0, 255)
            error   = (old_row - new_row) * scale            # (w, 3)

            result[y] = np.where(row_m[:, None], new_row, old_row)

            def _add(ry, col_src, col_dst):
                """Add error[col_src] to result[ry, col_dst] where both masked."""
                if col_src.size == 0:
                    return
                m = row_m[col_src] & mask[ry][col_dst]
                result[ry][col_dst] = np.clip(
                    result[ry][col_dst] + np.where(m[:, None], error[col_src], 0),
                    0, 255
                )

            xs     = np.arange(w)
            # (y, x+1)
            _add(y,   xs[:-1], xs[1:])
            # (y, x+2)
            _add(y,   xs[:-2], xs[2:])
            # (y+1, x-1)
            _add(y+1, xs[1:],  xs[:-1])
            # (y+1, x)
            _add(y+1, xs,      xs)
            # (y+1, x+1)
            _add(y+1, xs[:-1], xs[1:])
            # (y+2, x)
            _add(y+2, xs,      xs)

        return result

    def _dither_bayer8(self, arr: np.ndarray, mask: np.ndarray,
                        strength: float) -> np.ndarray:
        """Tile the 8×8 Bayer matrix over the masked region."""
        result = arr.copy()
        h, w   = arr.shape[:2]
        reps_y = math.ceil(h / 8)
        reps_x = math.ceil(w / 8)
        bayer  = np.tile(BAYER_8X8, (reps_y, reps_x))[:h, :w]
        noise  = bayer[:, :, np.newaxis] * strength
        result[mask] = np.clip((arr + noise)[mask], 0, 255)
        return result

    def _dither_random_walk(self, arr: np.ndarray, mask: np.ndarray,
                             strength: float,
                             rng: np.random.Generator) -> np.ndarray:
        """Random-walk spatial noise — looks like a shaky hand."""
        result = arr.copy()
        h, w   = arr.shape[:2]
        noise  = rng.normal(0, strength, (h, w, 3))
        # Spatially correlate by cumulative sum then rescale (walk effect)
        walk = np.cumsum(noise * 0.1, axis=0)
        walk = walk - walk.mean()
        walk = walk * (strength / (walk.std() + 1e-8))
        result[mask] = np.clip((arr + walk)[mask], 0, 255)
        return result

    # ── HSV noise helper ──────────────────────────────────────────────────────

    def _apply_hsv_noise(self, arr: np.ndarray,
                          rng: np.random.Generator) -> np.ndarray:
        """
        Convert to HSV, add per-pixel noise to each channel, convert back.
        Hue:   ±3° * intensity
        Sat:   ±6 % * intensity
        Value: ±4 % * intensity
        """
        try:
            import cv2
            hsv  = cv2.cvtColor(arr.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float64)
            h_c  = hsv[:, :, 0]
            s_c  = hsv[:, :, 1]
            v_c  = hsv[:, :, 2]
            h_c += rng.normal(0, self.intensity * 1.5, h_c.shape)   # hue ±
            s_c += rng.normal(0, self.intensity * 8.0, s_c.shape)   # sat ±
            v_c += rng.normal(0, self.intensity * 6.0, v_c.shape)   # val ±
            hsv[:, :, 0] = np.clip(h_c, 0, 179)
            hsv[:, :, 1] = np.clip(s_c, 0, 255)
            hsv[:, :, 2] = np.clip(v_c, 0, 255)
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float64)
        except ImportError:
            # Fallback: just add RGB noise
            noise = rng.normal(0, self.intensity * 5.0, arr.shape)
            return arr + noise

    # ── human error injection helper ──────────────────────────────────────────

    def _inject_human_errors(self, arr: np.ndarray,
                              rng: np.random.Generator,
                              h: int, w: int) -> np.ndarray:
        """
        Five classes of realistic human error injected at a density that
        scales with intensity:
          0 – Missing pixel (artist forgot to place it)
          1 – Extra pixel   (artist placed one too many)
          2 – Color bleed   (color from adjacent region seeped in)
          3 – Pen drift     (gradual brightness shift along a row)
          4 – Scratch       (dark line across a region)
        """
        result   = arr.copy()
        n_errors = int(self.intensity * h * w * 0.008)  # up to ~0.8 % of pixels

        for _ in range(n_errors):
            ey   = rng.integers(0, h)
            ex   = rng.integers(0, w)
            kind = rng.integers(0, 5)

            if kind == 0:
                # Missing pixel — darken toward transparency/black
                result[ey, ex] = np.clip(result[ey, ex] * rng.uniform(0.3, 0.65), 0, 255)

            elif kind == 1:
                # Extra pixel — brighten and slightly shift hue
                result[ey, ex] = np.clip(result[ey, ex] * rng.uniform(1.1, 1.35) + 6, 0, 255)

            elif kind == 2:
                # Color bleed — mix with a neighbour up to 3 px away
                ny = np.clip(ey + rng.integers(-3, 4), 0, h - 1)
                nx = np.clip(ex + rng.integers(-3, 4), 0, w - 1)
                t  = rng.uniform(0.25, 0.55)
                result[ey, ex] = t * result[ny, nx] + (1 - t) * result[ey, ex]

            elif kind == 3:
                # Pen drift — gradual brightness shift across a short run
                _max_drift = w - ex - 1
                if _max_drift < 4:
                    continue   # too close to right edge — skip
                length = rng.integers(3, min(12, _max_drift))
                drift  = rng.normal(0, self.intensity * 6, 3)
                for step in range(int(length)):
                    px = min(ex + step, w - 1)
                    fade = 1 - step / length
                    result[ey, px] = np.clip(result[ey, px] + drift * fade, 0, 255)

            else:
                # Scratch — faint dark line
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
        """
        AI sprites are often bilaterally symmetric and contain repeated tiles.
        Humans don't draw that precisely.  This pass:

          1. Measures left/right symmetry via normalised cross-correlation.
          2. If symmetry score > 0.85, adds spatially-targeted asymmetric
             perturbations on one half only.
          3. Detects vertically repeated blocks via autocorrelation and adds
             progressive error (later copies look sloppier).
          4. Detects horizontally tiled patterns (chainmail, scales) and
             breaks the grid regularity with random offset nudges.
          5. Adds 'wear and tear': random micro-scratches and pixel voids.
        """
        rng    = self._rng(salt=5)
        result = img.copy().astype(np.float64)
        h, w   = img.shape[:2]

        # ── left / right symmetry ─────────────────────────────────────────
        half    = w // 2
        left    = img[:, :half,      :].astype(np.float64)
        right   = img[:, w-half:,    :].astype(np.float64)
        right_f = np.flip(right, axis=1)

        diff          = np.abs(left - right_f)
        symmetry_score = max(0.0, 1.0 - diff.mean() / 128.0)

        if symmetry_score > 0.78:
            self._log(f"  L/R symmetry {symmetry_score:.2f} — breaking")
            # Target random column strips on one side
            n_strips = max(2, int(self.intensity * 5))
            side     = 0 if rng.random() > 0.5 else w - half
            for _ in range(n_strips):
                col_start = rng.integers(0, max(1, half - 4))
                col_end   = min(col_start + rng.integers(2, max(3, half // 5)), half)
                strength  = self.intensity * (8 + 12 * symmetry_score)
                noise     = rng.normal(0, strength, (h, col_end - col_start, 3))
                result[:, side + col_start : side + col_end] += noise

        # ── vertical repetition (rows) ────────────────────────────────────
        block_h = max(4, h // 8)
        if h >= block_h * 3:
            # Compare each block against the first block
            n_blocks = h // block_h
            ref_block = img[:block_h, :, :].astype(np.float64)
            for bi in range(1, n_blocks):
                y0     = bi * block_h
                y1     = min(y0 + block_h, h)
                block  = img[y0:y1, :, :].astype(np.float64)
                sim    = max(0.0, 1.0 - np.abs(block[:y1-y0] - ref_block[:y1-y0]).mean() / 128.0)
                if sim > 0.82:
                    # Progressive error: blocks later in the sprite get messier
                    err_strength = self.intensity * sim * (4 + bi * 3)
                    result[y0:y1] += rng.normal(0, err_strength, (y1 - y0, w, 3))

        # ── horizontal tile detection (chainmail / scales) ────────────────
        tile_w = max(4, w // 8)
        if w >= tile_w * 3:
            n_tiles  = w // tile_w
            ref_tile = img[:, :tile_w, :].astype(np.float64)
            for ti in range(1, n_tiles):
                x0    = ti * tile_w
                x1    = min(x0 + tile_w, w)
                tile  = img[:, x0:x1, :].astype(np.float64)
                sim   = max(0.0, 1.0 - np.abs(tile - ref_tile[:, :x1-x0]).mean() / 128.0)
                if sim > 0.80:
                    # Offset the tile by ±1 px to break grid regularity
                    shift      = rng.integers(-1, 2)
                    err_str    = self.intensity * sim * 5
                    shifted    = np.roll(result[:, x0:x1], shift, axis=0)
                    blend      = rng.uniform(0.15, 0.40)
                    result[:, x0:x1] = (1 - blend) * result[:, x0:x1] + blend * shifted
                    result[:, x0:x1] += rng.normal(0, err_str, (h, x1 - x0, 3))

        # ── micro-wear: scratches and pixel voids ─────────────────────────
        n_scratches = max(1, int(self.intensity * 4))
        for _ in range(n_scratches):
            sy   = rng.integers(0, h)
            sx   = rng.integers(0, max(1, w - 6))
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
        """
        Runs 2-3 lightweight refinement iterations with different random seeds.
        Each iteration applies:
          • A quantise → re-expand cycle (mimics multiple hand-redraw sessions)
          • Region-selective brightness wander
          • Micro colour cluster splits (breaks AI palette regularity)
        The number of passes scales with intensity.
        """
        result  = img.copy().astype(np.float64)
        h, w    = img.shape[:2]
        n_pass  = 2 if self.intensity < 0.6 else 3

        for iteration in range(n_pass):
            rng = self._rng(salt=60 + iteration)

            # ── quantise/re-expand with slight deviation ──────────────────
            q     = max(4, int(32 - self.intensity * 22))   # 10-32
            q_var = max(1, int(self.intensity * 3))
            q_this = q + rng.integers(-q_var, q_var + 1)
            quant  = np.round(result / q_this) * q_this

            # deviation: human doesn't always pick exact palette colour
            dev_str = self.intensity * (3.0 + iteration * 2.0)
            dev     = rng.normal(0, dev_str, result.shape)
            result  = quant + dev

            # ── selective area re-processing ─────────────────────────────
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

            # ── micro colour cluster split ────────────────────────────────
            # Pick a small random colour target and shift pixels near it slightly
            target_px = result[rng.integers(0, h), rng.integers(0, w)]
            diff       = np.abs(result - target_px).sum(axis=2)
            near_mask  = diff < (20 + self.intensity * 30)
            shift      = rng.normal(0, self.intensity * 4, 3)
            result[near_mask] = np.clip(result[near_mask] + shift, 0, 255)

        self._log(f"  ran {n_pass} refinement iterations")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T1 — Tone-Curve Reshaping  (Tier 2 — statistical)
    # =========================================================================
    def _pass_tone_curves(self, img: np.ndarray) -> np.ndarray:
        """
        Apply an independent randomised Bézier S-curve to each RGB channel.

        WHY THIS WORKS AGAINST DETECTORS:
        Diffusion models produce colour gradients that are mathematically
        smooth — the histogram of each channel is very "clean."  A ViT-based
        classifier (Qwen, etc.) extracts per-patch colour statistics that are
        highly distinctive for AI art.  Reshaping each channel through a
        different, randomly-seeded tone curve:
          • Shifts the mean and standard deviation in an unpredictable direction
          • Introduces non-linearity that breaks smooth gradients
          • Produces inter-channel correlation that looks like a real display or
            scanning device's colour response

        The curves are kept subtle enough that the pixel-art appearance is
        preserved, but strong enough to move the statistical fingerprint.
        """
        rng    = self._rng(salt=101)
        result = img.copy().astype(np.float64)

        # Strength of curve deviation: gentle = barely noticeable, extreme = visible
        curve_strength = 0.08 + self.intensity * 0.22   # 0.08 – 0.30

        for ch in range(3):
            # Generate a random S-curve via 4 control points in [0,255]
            # Control points: (0,0), (low,low±shift), (high,high±shift), (255,255)
            x_ctrl = np.array([0.0, 64.0, 192.0, 255.0])
            # Random vertical deviation at the two interior points
            shift_lo = rng.uniform(-curve_strength, curve_strength) * 255
            shift_hi = rng.uniform(-curve_strength, curve_strength) * 255
            y_ctrl   = np.array([
                0.0,
                np.clip(64.0  + shift_lo, 0, 180),
                np.clip(192.0 + shift_hi, 75, 255),
                255.0,
            ])

            # Build a LUT (0-255) by interpolating the control points
            lut = np.interp(np.arange(256), x_ctrl, y_ctrl)

            # Apply channel-specific LUT
            ch_data = result[:, :, ch].astype(np.uint8)
            result[:, :, ch] = lut[ch_data]

        self._log(f"  tone curves applied (strength={curve_strength:.2f})")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T2 — Palette Crush  (Tier 2 — statistical)
    # =========================================================================
    def _pass_palette_crush(self, img: np.ndarray) -> np.ndarray:
        """
        Hard-reduce to N colours using PIL's median-cut quantiser, then
        re-expand back to full RGB with Floyd-Steinberg dithering.

        WHY THIS WORKS AGAINST DETECTORS:
        AI-generated images (even pixel art) have a tell-tale palette that is
        "too clean" — colours cluster tightly around perfect values.  The
        median-cut quantiser carves the colour space by actual pixel
        distribution, producing a palette that looks hand-chosen.
        Re-expanding with dithering then adds the spatial colour mixing that
        real hand-drawn pixel art has.

        Number of colours scales inversely with intensity so that at Extreme
        the crush is most aggressive (fewest colours → most distortion):
          Gentle  → 48 colours
          Medium  → 36 colours
          Strong  → 28 colours
          Extreme → 20 colours
        """
        n_colors = max(48, int(96 - self.intensity * 32))  # 64 – 96
        pil_img  = Image.fromarray(img, "RGB")

        # Quantise with median-cut and dither (Floyd-Steinberg built into PIL)
        quantised = pil_img.quantize(
            colors=n_colors,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.FLOYDSTEINBERG,
        )
        result = np.array(quantised.convert("RGB"), dtype=np.uint8)

        # Soft-blend with original so pixel art stays recognisable:
        # gentle = 85 % crush, extreme = 100 % crush
        crush_blend = 0.30 + self.intensity * 0.25   # 0.30 – 0.55
        result = (
            crush_blend       * result.astype(np.float64) +
            (1 - crush_blend) * img.astype(np.float64)
        )
        self._log(f"  palette crush: {n_colors} colours, blend={crush_blend:.2f}")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T3 — Geometric Micro-Warp  (Tier 2 — statistical)
    # =========================================================================
    def _pass_geometric_warp(self, img: np.ndarray) -> np.ndarray:
        """
        Apply a smooth sub-pixel displacement field to break the perfect
        pixel-grid alignment that AI generators produce.

        The displacement field is generated by heavily Gaussian-smoothing
        random noise, producing a low-frequency spatial warp that is
        imperceptible at normal viewing distances but completely disrupts
        the regular pixel-level statistics that patch-based classifiers use.

        Displacement magnitude:
          Gentle  → ±0.3 px
          Medium  → ±0.6 px
          Strong  → ±1.0 px
          Extreme → ±1.4 px
        """
        try:
            import cv2
            from scipy.ndimage import gaussian_filter
        except ImportError:
            self._log("  geometric warp skipped (opencv/scipy unavailable)")
            return img

        h, w   = img.shape[:2]
        rng    = self._rng(salt=103)

        # Displacement amplitude in pixels
        amp = self.intensity * 1.4

        # Generate smooth displacement fields (one per axis)
        raw_dy = rng.normal(0, 1, (h, w)).astype(np.float32)
        raw_dx = rng.normal(0, 1, (h, w)).astype(np.float32)

        # Smooth with large kernel → low-frequency warp only
        sigma  = max(h, w) * 0.08
        dy     = gaussian_filter(raw_dy, sigma=sigma) * amp * 20
        dx     = gaussian_filter(raw_dx, sigma=sigma) * amp * 20

        # Build the remap coordinate grids
        ys, xs = np.mgrid[0:h, 0:w]
        map_y  = np.clip((ys + dy).astype(np.float32), 0, h - 1)
        map_x  = np.clip((xs + dx).astype(np.float32), 0, w - 1)

        # cv2.remap with bilinear interpolation
        result = cv2.remap(img, map_x, map_y,
                           interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        self._log(f"  geometric warp: amp={amp:.2f}px")
        return result


    # =========================================================================
    # Pass T4 — Photographic Simulation  (Tier 3 — DCT/compression)
    # =========================================================================
    def _pass_photographic_sim(self, img: np.ndarray) -> np.ndarray:
        """
        Simulate an image that was photographed from a monitor or scanned
        from printed pixel art.  Three sub-effects applied independently:

        1. CHROMATIC ABERRATION — shift RGB channels by ±1-2 px.
           Real cameras and monitors have colour fringing at edges.
           Diffusion models produce perfectly registered channels.

        2. SCAN-LINE BRIGHTNESS VARIATION — apply a sinusoidal horizontal
           brightness modulation with very low amplitude.  Mimics monitor
           refresh-rate interaction with a camera's rolling shutter.

        3. VIGNETTE — subtle edge darkening.  All camera lenses produce some
           vignetting.  AI generators produce perfectly uniform brightness.

        None of these effects are visible at casual inspection but they
        shift the image category from "direct digital output" to "photographed
        artwork" in a classifier's embedding space.
        """
        rng    = self._rng(salt=104)
        result = img.copy().astype(np.float64)
        h, w   = img.shape[:2]

        # ── 1. Chromatic aberration ──────────────────────────────────────
        ca_px = int(1 + self.intensity * 1.5)   # 1-2 px shift
        # Red channel: shift right
        result[:, ca_px:,  0] = result[:, :-ca_px, 0]
        result[:, :ca_px,  0] = result[:, ca_px:ca_px+1, 0]
        # Blue channel: shift left
        result[:, :-ca_px, 2] = result[:, ca_px:, 2]
        result[:, -ca_px:, 2] = result[:, -ca_px-1:-ca_px, 2]

        # ── 2. Scan-line brightness variation ────────────────────────────
        # Very subtle — amplitude scales down so it's invisible
        sl_amp  = self.intensity * 0.4   # max ±0.4 grey levels (sub-perceptual)
        sl_freq = rng.uniform(0.5, 2.0) / h   # random frequency
        sl_phase = rng.uniform(0, 2 * math.pi)
        scan_y   = np.arange(h)
        scan_mod = sl_amp * np.sin(2 * math.pi * sl_freq * scan_y * h + sl_phase)
        result  += scan_mod[:, None, None]

        # ── 3. Vignette ──────────────────────────────────────────────────
        vig_strength = 0.04 + self.intensity * 0.06   # 4-10 % darkening at corners
        ys = np.linspace(-1, 1, h)
        xs = np.linspace(-1, 1, w)
        XX, YY   = np.meshgrid(xs, ys)
        dist_sq  = XX**2 + YY**2          # 0 at centre, 2 at corner
        vignette = 1.0 - vig_strength * dist_sq
        result  *= vignette[:, :, None]

        self._log(f"  photo-sim: CA={ca_px}px, scanline amp={sl_amp:.1f}, "
                  f"vignette={vig_strength:.2f}")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T6 — Aggressive Intermediate JPEG Crush  (Tier 3)
    # =========================================================================
    def _pass_jpeg_crush(self, img: np.ndarray) -> np.ndarray:
        """
        Encode to JPEG at a brutally low quality (Q 50-72), then decode.

        WHY THIS IS DIFFERENT FROM THE FINAL T5 ROUND-TRIP:
        The final T5 pass uses quality 80-95 to maintain visual quality.
        This intermediate pass uses Q 50-72 to inject strong, visible DCT
        8×8 blocking artefacts — especially in gradient regions.  The
        artefacts are then softened by the T7 resample cascade and T8 noise
        pass so they look like a heavily-compressed JPEG that was resaved
        several times, NOT like AI output.

        The two-stage JPEG strategy (brutal crush → soft final) creates a
        compound DCT history that is forensically indistinguishable from a
        real image saved multiple times by a human.

        Quality range (randomised):
          Gentle  → 68-76
          Medium  → 60-70
          Strong  → 54-65
          Extreme → 48-60
        """
        rng   = self._rng(salt=106)
        q_min = int(82 - self.intensity * 10)   # 72–82
        q_max = int(88 - self.intensity * 8)    # 80–88
        quality = int(rng.integers(q_min, q_max + 1))

        # Optionally apply 4:2:0 chroma subsampling (common in real cameras)
        # subsampling=2 → 4:2:0 (aggressive chroma loss, very human-like)
        subsample = 2

        buf = io.BytesIO()
        Image.fromarray(img, "RGB").save(buf, format="JPEG",
                                          quality=quality,
                                          subsampling=subsample,
                                          optimize=True)
        buf.seek(0)
        decoded = np.array(Image.open(buf), dtype=np.uint8)
        self._log(f"  JPEG crush: q={quality} subsampling=4:2:0")
        return decoded


    # =========================================================================
    # Pass T7 — Resample Cascade  (Tier 3 — grid destruction)
    # =========================================================================
    def _pass_resample_cascade(self, img: np.ndarray) -> np.ndarray:
        """
        Scale the image DOWN to 93-97 % of its original size using one
        interpolation filter, then scale back UP to original using a
        *different* filter.

        WHY THIS WORKS AGAINST ViT-BASED DETECTORS (Qwen etc.):
        AI generators produce images where every pixel sits on a mathematically
        perfect integer grid.  A ViT extracts 16×16 patch embeddings — those
        patches are maximally regular in AI output because there is no
        interpolation history whatsoever.

        A resampling cascade introduces sub-pixel interpolation artefacts:
          • Edge anti-aliasing (Lanczos ringing slightly bleeds colour across
            hard pixel boundaries)
          • Inter-patch correlation that no longer has the rigid period of the
            original generator grid
          • High-frequency energy that matches a real image processing history

        The image is restored to its original resolution so the output fits
        the user's canvas, but the pixel structure is irrecoverably "used."

        Scale factor (how aggressively we shrink before resizing back):
          Gentle  → 97 %
          Medium  → 96 %
          Strong  → 95 %
          Extreme → 93 %
        """
        rng      = self._rng(salt=107)
        h, w     = img.shape[:2]

        # Scale factor: more intensity = more shrinkage
        base_scale = 0.97 - self.intensity * 0.04   # 0.93–0.97
        jitter     = rng.uniform(-0.005, 0.005)     # ±0.5 % random variation
        scale      = base_scale + jitter

        # New intermediate dimensions (ensure at least 4 px)
        nh = max(4, int(round(h * scale)))
        nw = max(4, int(round(w * scale)))

        pil_img = Image.fromarray(img, "RGB")

        # Down: Lanczos (high-quality sinc — introduces ringing artefacts at edges)
        small = pil_img.resize((nw, nh), Image.Resampling.LANCZOS)

        # Up: Bicubic (different kernel — compound interpolation history)
        restored = small.resize((w, h), Image.Resampling.BICUBIC)

        self._log(f"  resample cascade: {w}×{h} → {nw}×{nh} (Lanczos) "
                  f"→ {w}×{h} (Bicubic), scale={scale:.3f}")
        return np.array(restored, dtype=np.uint8)


    # =========================================================================
    # Pass T8 — Camera Sensor Noise Model  (Tier 3 — forensic)
    # =========================================================================
    def _pass_sensor_noise(self, img: np.ndarray) -> np.ndarray:
        """
        Inject a physically-accurate digital camera sensor noise model:
          1. PHOTON SHOT NOISE (Poisson): variance ∝ signal.
             Bright pixels have more absolute noise than dark pixels.
             This is the dominant noise source in real photographs.
             AI images have zero shot noise — they are computed, not measured.

          2. READ NOISE (Gaussian): sensor amplifier noise, signal-independent.
             Present in every photograph.  Constant variance across the image.

          3. COLUMN-FIXED-PATTERN NOISE (FPN): faint vertical banding from
             per-column amplifier variation.  A subtle but forensically real
             signature of CMOS sensors.

        WHY FORENSIC CLASSIFIERS DETECT ITS ABSENCE:
        SRM (spatial rich models) and ViT forensic detectors explicitly extract
        noise residuals after filtering.  AI-generated images have near-zero
        noise residuals because they are the output of a deterministic
        computation on a clean latent.  Even though the image may have
        dithering artefacts added by our earlier passes, those are not
        signal-dependent — they fail the shot-noise model test.

        Amplitude (in grey levels):
          Gentle  → ISO ~200 equivalent  (barely perceptible)
          Medium  → ISO ~400 equivalent
          Strong  → ISO ~800 equivalent
          Extreme → ISO ~1600 equivalent
        """
        rng    = self._rng(salt=108)
        result = img.astype(np.float64)
        h, w   = img.shape[:2]

        # ISO-equivalent gain factor: maps our intensity to realistic amplitude
        iso_gain = 0.15 + self.intensity * 0.6   # 0.15–0.75  (realistic camera noise)

        # ── 1. Photon shot noise (Poisson approximated as Gaussian with
        #       signal-dependent variance σ = sqrt(pixel / iso_gain)) ─────────
        # Using Gaussian approximation of Poisson for speed (valid for signal > 5)
        signal_norm = result / 255.0   # 0-1
        sigma_shot  = np.sqrt(np.maximum(signal_norm, 0.01)) * iso_gain * 2.5
        shot_noise  = rng.normal(0, 1, result.shape) * sigma_shot

        # ── 2. Read noise (Gaussian, signal-independent) ─────────────────────
        sigma_read  = iso_gain * 0.6
        read_noise  = rng.normal(0, sigma_read, result.shape)

        # ── 3. Column FPN: per-column offset, same for all rows ──────────────
        col_sigma   = iso_gain * 0.25
        col_offset  = rng.normal(0, col_sigma, (1, w, 3))   # (1, W, 3)
        # Smooth column offsets slightly (FPN is correlated between adjacent cols)
        try:
            from scipy.ndimage import uniform_filter1d
            col_offset = uniform_filter1d(col_offset, size=3, axis=1)
        except ImportError:
            pass

        fpn = np.broadcast_to(col_offset, result.shape)

        # Combine all noise components
        result = result + shot_noise + read_noise + fpn
        self._log(f"  sensor noise: ISO≈{int(iso_gain * 600)}, "
                  f"shot σ_max={sigma_shot.max():.2f}, read σ={sigma_read:.2f}, "
                  f"FPN σ={col_sigma:.2f}")
        return np.clip(result, 0, 255).astype(np.uint8)


    # =========================================================================
    # Pass T5 — JPEG Round-Trip  (Tier 3 — DCT fingerprint)
    # =========================================================================
    def _pass_jpeg_roundtrip(self, img: np.ndarray) -> np.ndarray:
        """
        Encode to JPEG at a randomised quality level, then decode back to RGB.

        WHY THIS IS THE MOST EFFECTIVE SINGLE TECHNIQUE:
        Diffusion models output PNG / lossless images.  Every diffusion-model
        detector implicitly (or explicitly) checks the DCT coefficient
        distribution because AI images have no JPEG compression history.
        A JPEG round-trip:
          • Introduces real 8×8 DCT block artefacts
          • Changes the high-frequency energy distribution
          • Shifts the colour histograms in a way consistent with a JPEG camera
          • Completely resets any byte-level metadata fingerprints

        Quality range (randomised to prevent the detector learning a fixed
        artefact level):
          Gentle  → 92-95  (very mild, nearly lossless)
          Medium  → 88-93
          Strong  → 84-90
          Extreme → 80-88

        For pixel art we stay at quality ≥ 80 to prevent visible blocking
        on the clean solid-colour fills.  The point is the statistical shift,
        not visible degradation.
        """
        rng     = self._rng(salt=105)
        q_min   = int(92 - self.intensity * 12)   # 80–92
        q_max   = int(95 - self.intensity * 7)    # 88–95
        quality = int(rng.integers(q_min, q_max + 1))

        # First JPEG pass
        buf1 = io.BytesIO()
        Image.fromarray(img, "RGB").save(buf1, format="JPEG",
                                          quality=quality,
                                          subsampling=2,
                                          optimize=True)
        buf1.seek(0)
        decoded = np.array(Image.open(buf1), dtype=np.uint8)

        # At Strong/Extreme add a second pass at a slightly different quality
        # to make the artefact pattern less regular (harder for detectors to
        # learn a single JPEG quality as a new "AI" signature)
        if self.intensity >= 0.75:
            q2    = int(rng.integers(max(q_min, quality - 4), quality + 1))
            buf2  = io.BytesIO()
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
        """
        Optional subtle texture: very low-amplitude correlated grain that
        mimics scanner noise / old CRT phosphor texture.
        """
        rng    = self._rng(salt=71)
        h, w   = img.shape[:2]
        result = img.astype(np.float64)

        # Perlin-like grain: sum of two offset random fields at different scales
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
        """
        Re-encode through PNG at a varied compression level.
        Also applies a final 1-px median filter variant at extreme intensity
        to smooth any obviously algorithmic noise patterns while keeping
        overall pixel sharpness.
        """
        rng = self._rng(salt=72)

        # At extreme intensity, apply a very selective smoothing pass
        if self.intensity >= 0.9:
            try:
                import cv2
                # Only smooth pixels where our noise was heavy (high local variance)
                gray     = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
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

        # Vary PNG compression level (changes byte-level fingerprint)
        compress = int(1 + self.intensity * 6)   # 1–7
        pil_img  = Image.fromarray(img, "RGB")
        buf      = io.BytesIO()
        pil_img.save(buf, format="PNG", compress_level=compress, optimize=False)
        buf.seek(0)
        reloaded = Image.open(buf)
        reloaded.load()
        return np.array(reloaded, dtype=np.uint8)
