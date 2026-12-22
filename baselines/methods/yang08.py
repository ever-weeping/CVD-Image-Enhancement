"""Yang08 — "Quantification and Standardized Description of Color Vision
Deficiency Caused by Anomalous Trichromats—Part II: Modeling and Color
Compensation" (Yang, Ro, Wong, Lee; EURASIP Journal on Image and Video
Processing 2008, Article ID 246014; DOI 10.1155/2008/246014).

Closed-form, per-pixel, CPU recoloring: pure inverse-simulation-matrix
compensation, the paper's Eq. 2:

    c_a = [T_anomalous_n]^(-1) · [T_normal] · c

i.e. pre-distort the displayed colour so that the anomalous trichromat's
simulated perception of it equals the original colour (paper Fig. 5).
No optimization, no learning, no naturalness constraint — one 3×3 matrix
per (axis, level). Part I (Article ID 487618) supplies the simulation
matrix c_sim = [T_normal]^(-1) · T_anomalous · c (its Eq. 12/13) and the
T_normal/T_anomalous spectral construction (Eq. 3-9) that the embedded
matrices follow.

Matrix VALUES are not embedded here: they live in
``baselines/data/yang08_matrices.json`` and are loaded at first use. That
data file is deliberately kept OUT of this public repository (lab-derived
numerical data, same discipline as baselines/_external/ — it must be
copied onto a machine separately, see docs/BASELINES_zh.md §5).

Provenance of the data-file matrices (lab reproduction lineage, NOT the
paper's own cone data; each deviation is a row in docs/BASELINES_zh.md
§4.4 欠定记录表):
  * Built by the lab MATLAB pipeline `YangModi.m`
    (/Volumes/sea_disk/颜色与视觉实验室/图像增强算法改进方法2/, 2023-06),
    which follows the paper's construction: 3×3 entries = display primary
    emission spectra × cone fundamentals integrated over wavelength
    (trapz, 2 nm grid 400-800 nm), each row normalized to sum 1
    (white → L=M=S=1, paper Part I Eq. 3-4).
  * Normal fundamentals + display spectra: 'data file.xlsx' B5:GT7 /
    B15:GT17. Nmatrix re-verified by independent re-integration
    (max |diff| 5.6e-17, 2026-11-25).
  * Anomalous fundamentals: PAconefunda.mat / DAconefunda.mat, 15 columns;
    column 1 is a wavelength axis (not usable as data), columns 2-15 =
    levels 1-14 here. Per the folder readme they were generated with
    Yaguchi's method (Yaguchi et al., JOSAA 2018), NOT Yang's
    Smith&Pokorny 1975 / DeMarco 1992 shift model. Empirical Δλ peak
    estimates (argmax ±1 nm): protan L′ 588→569 nm (0→19 nm shift),
    deutan M′ 564→586 nm (0→22 nm shift); grid irregular and not strictly
    monotone (protan levels 8-10: 15,13,14 nm).
  * Matrix values transcribed from the .mat files at full double precision
    (the JSON data file is that transcription verbatim) and cross-checked against the three lab copies (Modify matrix/*.xls
    identical to *.mat; the 20-level /Volumes/sea_disk/Yangmatrix .xls set
    is a DIFFERENT, provenance-unknown family — see §4.4 — and
    /Volumes/sea_disk/Yang/data mirrors it with NaN rows in Dmatrix1-3).

Deliberately NOT included: the hue-aware per-pixel blending variant in
/Volumes/sea_disk/Yang/YangImageEnhance.py (2025-11 lab experiment:
full compensation for hues 30-150°, 30% elsewhere, global blend 0.8) and
build_yang_matrices.py (Machado-style (1-s)L+sM matrix interpolation on
standard sRGB; stores the compensation matrix itself, semantically
incompatible with the A=T_anomalous loading convention). Both are lab
improvement experiments, not the paper's method.

Protocol (docs/BASELINES_zh.md §2/§4.4): evaluation-side severity fixed
1.0 (Machado). The paper's own scale is MPEG-21 numerical degree
n∈{0.1..0.9} (Δλ=20n nm) and excludes n=1.0 (dichromacy, inverse does
not exist), so every level UNDER-compensates relative to the s1.0
evaluation endpoint — default level=14 (strongest), declared limitation.
"""
import json
import os

import numpy as np
import torch

from cvd_simulation import linear_to_srgb, srgb_to_linear

# Matrix VALUES live in baselines/data/yang08_matrices.json (NOT in git —
# public-repo data discipline, docs/BASELINES_zh.md §4.4/§5). Paths resolve
# relative to this file so the checkout location doesn't matter.
_DATA_PATH = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'data', 'yang08_matrices.json'))

_AXES = ('protan', 'deutan')
_N_LEVELS = 14

_loaded = None


def _load_matrices():
    """Cache and return {'n': T_normal, 'protan': [...14 3x3...], 'deutan':
    [...14 3x3...]} from the JSON data file. Sanity checks (level count,
    3x3 shape, rows sum to 1) guard against a corrupted/stale transfer."""
    global _loaded
    if _loaded is None:
        if not os.path.isfile(_DATA_PATH):
            raise FileNotFoundError(
                f'yang08: matrix data file not found:\n  {_DATA_PATH}\n'
                'It is deliberately kept out of git (lab-derived numerical '
                'data, public-repo discipline; docs/BASELINES_zh.md §4.4/§5). '
                'Copy it onto this machine first, e.g.\n'
                '  scp <src>:.../CVD-Image-Enhancement/baselines/data/'
                'yang08_matrices.json baselines/data/')
        with open(_DATA_PATH, 'r', encoding='utf-8') as f:
            raw = json.load(f)
        n, p, d = raw['n_matrix'], raw['p_levels'], raw['d_levels']
        if int(raw.get('levels', -1)) != _N_LEVELS or len(p) != _N_LEVELS \
                or len(d) != _N_LEVELS:
            raise ValueError(
                f'yang08: data file levels {raw.get("levels")}/'
                f'{len(p)}/{len(d)}, expected {_N_LEVELS}')
        arr = np.array([n] + list(p) + list(d), dtype=np.float64)
        if arr.shape[1:] != (3, 3):
            raise ValueError(f'yang08: malformed matrices, shape {arr.shape[1:]}')
        worst = float(np.abs(arr.sum(axis=-1) - 1.0).max())
        if worst > 1e-9:
            raise ValueError(
                f'yang08: data file rows not white-normalized '
                f'(max |sum-1| = {worst:.2e}) — file corrupted or wrong '
                f'version, refusing to run')
        _loaded = {'n': n, 'protan': p, 'deutan': d}
    return _loaded


DEFAULTS = {
    'level': 14,
    'lightdomain': 'linearized',
}

PARAM_DOC = {
    'level': '1–14 经验档(Yaguchi 法锥体 fundamental,Δλ 峰值估计 protan 0–19nm / '
             'deutan 0–22nm,网格不均匀、非严格单调);默认 14=最强档。论文原生标尺是 '
             'MPEG-21 数值程度 n∈0.1–0.9(Δλ=20n nm,9 档)且 n=1.0(二色)不适用——'
             '评估端点 s1.0 下本基线所有档系统性欠补偿,已声明(欠定记录表 4.4)。'
             '扫档用 --param level=X 逐档单独跑。level=1 亦非恒等变换(实验室管线的'
             '"正常"与 Yaguchi 零偏移 fundamental 曲线不一致,Pmatrix1≠Nmatrix)。',
    'lightdomain': 'linearized(默认:矩阵由光谱积分导出,物理上应作用在线性光;与我方'
                   '线性化主线一致)| gamma(矩阵直接乘 γ 编码值,忠实实验室 MATLAB 版 '
                   'YangImageEnhance.m 的实际跑法,其线性化代码被注释;论文全文零光域'
                   '语句)。双版并报作敏感性,并入"全社区不指明光域"证据链。',
}

# Pure closed-form matrix multiply; the harness may wrap us in torch.no_grad().
NO_GRAD = True


def _matrices(axis, level, device):
    """Returns (T_anomalous, T_normal, C) as float64 tensors on `device`.
    C = T_anomalous^-1 · T_normal is the paper's Eq. 2 compensation matrix.
    The lab MATLAB form `Amatrix\normatrix` (mldivide) is numerically the
    same solve; selftest checks inv@ vs solve equivalence."""
    data = _load_matrices()
    a = torch.tensor(data[axis][level - 1], dtype=torch.float64, device=device)
    n = torch.tensor(data['n'], dtype=torch.float64, device=device)
    return a, n, torch.linalg.inv(a) @ n


def _recolor_full(inp, axis, level, lightdomain):
    """Returns (out, clip_fraction). out has inp's dtype/device."""
    if axis not in _AXES:
        raise ValueError(f'yang08: axis must be protan/deutan, got {axis!r}')
    if inp.ndim != 4 or inp.shape[1] != 3:
        raise ValueError(f'yang08: expected (B,3,H,W), got {tuple(inp.shape)}')
    level = int(level)
    if not 1 <= level <= _N_LEVELS:
        raise ValueError(f'yang08: level must be 1..{_N_LEVELS}, got {level}')
    if lightdomain not in ('linearized', 'gamma'):
        raise ValueError(f'yang08: bad lightdomain {lightdomain!r}')

    _, _, c = _matrices(axis, level, inp.device)

    if lightdomain == 'linearized':
        rgb = srgb_to_linear(inp).to(torch.float64)
    else:
        rgb = inp.to(torch.float64)
    out = torch.einsum('bchw,dc->bdhw', rgb, c)          # paper Eq. 2

    clip_fraction = float(((out < 0.0) | (out > 1.0)).float().mean())
    if lightdomain == 'linearized':
        out = linear_to_srgb(out, clamp=True).to(inp.dtype)
    else:
        out = out.clamp(0.0, 1.0).to(inp.dtype)
    return out, clip_fraction


def recolor(inp, axis, **params):
    """(B,3,H,W) sRGB [0,1] in -> compensated (B,3,H,W) out, same dtype/device."""
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'yang08: unknown params {sorted(unknown)}')
    merged = {**DEFAULTS, **params}
    out, _ = _recolor_full(inp, axis, merged['level'], merged['lightdomain'])
    return out


# --------------------------------------------------------------------------
# selftest (tier-A invariants + tier-B trend, docs/BASELINES_zh.md §3)
# --------------------------------------------------------------------------

def _colorbar_image():
    colors = torch.tensor([[0.90, 0.10, 0.10],
                           [0.10, 0.70, 0.20],
                           [0.10, 0.15, 0.85],
                           [0.85, 0.80, 0.20],
                           [0.20, 0.80, 0.85],
                           [0.80, 0.20, 0.75],
                           [1.00, 1.00, 1.00],
                           [0.00, 0.00, 0.00]])
    bars = colors.t().repeat_interleave(8, dim=1)
    return bars.unsqueeze(0).unsqueeze(-1).repeat(1, 1, 1, 64)


def selftest() -> None:
    torch.manual_seed(0)
    n = np.array(_load_matrices()['n'])

    # ---- (a) structure: only the deficient cone's row deviates from
    #      T_normal (paper Part I Eq. 8/9 construction) ----
    for axis, var_row, keep_rows in (('protan', 0, (1, 2)),
                                     ('deutan', 1, (0, 2))):
        for k, mat in enumerate(_load_matrices()[axis], 1):
            m = np.array(mat)
            for r in keep_rows:
                assert np.abs(m[r] - n[r]).max() < 1e-15, \
                    f'(a) {axis} level{k} row{r} deviates from T_normal'
            assert np.abs(m[var_row] - n[var_row]).max() > 1e-6, \
                f'(a) {axis} level{k} anomalous row identical to normal'
            assert np.abs(m.sum(axis=1) - 1.0).max() < 1e-9, \
                f'(a) {axis} level{k} rows do not sum to 1 (white normalization)'
    print('(a) structure OK: P varies L row only, D varies M row only, '
          'all rows sum to 1 (white → L=M=S=1)')

    # ---- (b) forward-inverse round trip: C_k · S_k = I where
    #      S_k = T_normal^-1 · T_anomalous is the Part I simulation ----
    worst = 0.0
    for axis in ('protan', 'deutan'):
        for k in (1, 7, 14):
            a, nm, c = _matrices(axis, k, torch.device('cpu'))
            s = torch.linalg.inv(nm) @ a
            worst = max(worst, float((c @ s - torch.eye(3, dtype=torch.float64)).abs().max()))
    assert worst < 1e-12, f'(b) round trip failed: {worst:.3e}'
    print(f'(b) compensation ∘ simulation = identity: max|diff| = {worst:.2e} (< 1e-12)')

    # image-level round trip in linear light, pre-clip (dim image avoids clipping)
    img = torch.rand(1, 3, 8, 8, dtype=torch.float64) * 0.4 + 0.05
    for axis in ('protan', 'deutan'):
        a, nm, c = _matrices(axis, 14, torch.device('cpu'))
        s = torch.linalg.inv(nm) @ a
        sim = torch.einsum('bchw,dc->bdhw', img, s)
        back = torch.einsum('bchw,dc->bdhw', sim, c)
        d = float((back - img).abs().max())
        assert d < 1e-12, f'(b) image round trip failed ({axis}): {d:.3e}'
    print('(b) image-level simulate→compensate round trip exact pre-clip (< 1e-12)')

    # ---- (b2) lab-code equivalence: inv(A)@N (Python lab) vs solve(A,N)
    #      (MATLAB `Amatrix\normatrix`) ----
    a, nm, c = _matrices('deutan', 7, torch.device('cpu'))
    d = float((torch.linalg.solve(a, nm) - c).abs().max())
    assert d < 1e-12, f'(b2) solve vs inv@ mismatch: {d:.3e}'
    print(f'(b2) MATLAB mldivide form ≡ inv@N form: max|diff| = {d:.2e}')

    # ---- (c) tier-B trend: compensation strength grows with level ----
    for axis in ('protan', 'deutan'):
        eye = torch.eye(3, dtype=torch.float64)
        devs = []
        for k in range(1, _N_LEVELS + 1):
            _, _, c = _matrices(axis, k, torch.device('cpu'))
            devs.append(float((c - eye).norm()))
        mono = all(devs[i] < devs[i + 1] for i in range(len(devs) - 1))
        print(f'(c) ||C_k − I||_F [{axis}]: ' +
              ', '.join(f'{v:.3f}' for v in devs))
        assert mono, f'(c) compensation strength not monotone in level ({axis})'

    # ---- (d) range/finiteness/dtype/device across knob combos ----
    inp = torch.rand(2, 3, 32, 32)
    for axis in ('protan', 'deutan'):
        for ld in ('linearized', 'gamma'):
            for lv in (1, 7, 14):
                out, _ = _recolor_full(inp, axis, lv, ld)
                assert out.dtype == inp.dtype and out.device == inp.device
                assert torch.isfinite(out).all(), f'non-finite {axis}/{ld}/{lv}'
                assert out.min() >= 0.0 and out.max() <= 1.0, 'range'
    print('(d) output in [0,1] & finite & dtype/device-preserved for all 12 '
          'knob combos (2 axis x 2 lightdomain x level{1,7,14})')

    # ---- informational: clip fractions + lightdomain sensitivity ----
    bars = _colorbar_image()
    for axis in ('protan', 'deutan'):
        for lv in (1, 7, 14):
            _, frac = _recolor_full(bars, axis, lv, 'linearized')
            print(f'    clip-fraction (bars, {axis}, level={lv}, linearized): {frac:.4f}')
    for axis in ('protan', 'deutan'):
        o_lin = recolor(bars, axis)
        o_gam = recolor(bars, axis, lightdomain='gamma')
        mse = float(((o_lin - o_gam) ** 2).mean())
        print(f'    lightdomain sensitivity ({axis}, level=14): '
              f'MSE(linearized, gamma) = {mse:.6f}')

    print('yang08 selftest: PASS')


if __name__ == '__main__':
    selftest()
