"""並列の 2 群のリザバー（P128。docs/v_structure_extension_plan.md 2.1 節）。行列は学習しない。

    x1[k] = (1 − α1) x1[k−1] + α1 tanh(W1 x1[k−1] + Win1 u[k])
    x2[k] = (1 − α2) x2[k−1] + α2 tanh(W2 x2[k−1] + Win2 u[k])

2 群の間に結合は無い。両群に同じ刺激 u を与える。読み出しの特徴は [x1, x2]（T, 2n）。
各群は single_reservoir と同じ作り方（バイアスなし、x[−1] = 0、W は密度・スペクトル半径をそろえた一様乱数）。
行列 seed を SeedSequence.spawn(2) で 2 つに分け、それぞれの子から作った整数 seed で single_reservoir.make_matrices を使う。
"""
import numpy as np

from awa_vca import data, single_reservoir

N_GROUP = 128                    # 1 群のノード数


def group_seeds(seed: int) -> list:
    """行列 seed → 2 群の整数 seed（SeedSequence(seed).spawn(2) の各子の generate_state(1)[0]）。"""
    return [int(child.generate_state(1)[0]) for child in np.random.SeedSequence(seed).spawn(2)]


def make_matrices(seed: int, n: int, density: float, spectral_radius: float, input_scale_1: float, input_scale_2: float) -> list:
    """2 群の行列 [{W (n, n), Win (n,)}, {…}]。"""
    seed_1, seed_2 = group_seeds(seed)
    return [single_reservoir.make_matrices(seed_1, n, density, spectral_radius, input_scale_1),
            single_reservoir.make_matrices(seed_2, n, density, spectral_radius, input_scale_2)]


def run(matrices: list, u: np.ndarray, alpha_1: float, alpha_2: float) -> np.ndarray:
    """刺激 u (T,) → 特徴 [x1, x2] (T, 2n)。"""
    return np.hstack([single_reservoir.run(matrices[0], u, alpha_1), single_reservoir.run(matrices[1], u, alpha_2)])


def readout_states(params: dict, seed: int, concentrations: list, density: float, spectral_radius: float, n: int = N_GROUP) -> dict:
    """{c: (600, 2n)}。params：alpha_1、alpha_2、input_scale_1、input_scale_2。行列は seed と params だけで決まり、観測を含まない。"""
    matrices = make_matrices(seed, n, density, spectral_radius, params["input_scale_1"], params["input_scale_2"])
    return {c: run(matrices, data.stimulus(c), params["alpha_1"], params["alpha_2"]) for c in concentrations}
