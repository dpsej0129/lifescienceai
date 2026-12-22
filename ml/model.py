"""PyTorch 신경망: 현재 상태를 보고 다음 시간 간격의 반응별 진행량을 예측한다.

다음 물질량 = 현재 물질량 + 반응 계수 행렬 × 반응별 진행량

신경망은 진행량만 예측하고 물질량은 위 식으로 계산한다. 그래서 신경망이 틀리더라도
탄소 총량이나 ATP+ADP의 합은 보존된다.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn

SMALL_AMOUNT = 1e-3  # 로그를 계산할 때 더하는 작은 양(mmol)
TOLERANCE = 1e-5     # 음수를 막을 때 허용하는 오차(mmol)


def limit_extents(amounts: Tensor, extents: Tensor, consumed: Tensor, produced: Tensor,
                  rounds: int = 10) -> Tensor:
    """남은 반응물에 맞추어 진행량을 줄여 물질량이 음수가 되지 않게 한다.

    1) 부족한 물질을 쓰는 반응을 부족한 비율만큼 줄이는 일을 반복한다.
       한 간격 안에서 새로 생긴 물질도 바로 쓰일 수 있으므로 함께 센다.
    2) 그래도 TOLERANCE보다 많이 모자라면 모든 반응을 같은 비율로 줄인다.
       이 단계까지 거치면 어떤 물질도 -TOLERANCE보다 작아지지 않는다.
    소수점 계산 오차만으로 반응이 모두 멈추지 않도록 TOLERANCE만큼은 허용한다.
    """
    # 쓰지 않는 물질에는 큰 값을 더해 최솟값을 고를 때 빠지게 한다.
    unused = (consumed <= 0).to(extents.dtype) * 10.0            # [물질, 반응]
    for _ in range(rounds):
        need = extents @ consumed.T
        have = amounts + extents @ produced.T
        ratio = ((have + TOLERANCE) / (need + TOLERANCE)).clamp(max=1.0)
        # 반응마다 자신이 쓰는 물질 중 가장 부족한 것에 맞춘다.
        extents = extents * (ratio.unsqueeze(-1) + unused).amin(dim=-2).clamp(max=1.0)
    change = extents @ (produced - consumed).T
    share = torch.where(change < 0, (amounts + TOLERANCE) / (-change).clamp_min(TOLERANCE),
                        torch.ones_like(change)).clamp(max=1.0)
    return extents * share.amin(dim=-1, keepdim=True)


class ExtentNet(nn.Module):
    """작은 다층 신경망(MLP)."""

    def __init__(self, consumed: Tensor, produced: Tensor, env_size: int,
                 hidden: Sequence[int] = (128, 128)):
        super().__init__()
        species, reactions = consumed.shape
        self.hidden = tuple(int(h) for h in hidden)
        if not self.hidden or min(self.hidden) < 1:
            raise ValueError("은닉층의 크기는 1 이상이어야 합니다.")

        # 학습하지 않는 값(반응 계수와 정규화 기준). state_dict에 함께 저장된다.
        self.register_buffer("consumed", consumed.float())
        self.register_buffer("produced", produced.float())
        for name, size in (("amount_mean", species), ("log_mean", species),
                           ("env_mean", env_size), ("env_log_mean", env_size)):
            self.register_buffer(name, torch.zeros(size))
        for name, size in (("amount_std", species), ("log_std", species),
                           ("env_std", env_size), ("env_log_std", env_size),
                           ("extent_scale", reactions)):
            self.register_buffer(name, torch.ones(size))

        layers: list[nn.Module] = []
        width = 2 * (species + env_size)
        for size in self.hidden:
            layers += [nn.Linear(width, size), nn.SiLU()]
            width = size
        layers.append(nn.Linear(width, reactions))
        self.layers = nn.Sequential(*layers)

    def set_normalization(self, **values) -> None:
        """학습 데이터로 구한 정규화 기준을 넣는다."""
        for name, value in values.items():
            buffer = getattr(self, name)
            buffer.copy_(torch.as_tensor(value, dtype=buffer.dtype))

    def raw_extents(self, amounts: Tensor, env: Tensor) -> Tensor:
        """제한하기 전의 진행량(mmol, 0 이상)."""
        # 많을 때의 차이는 원래 값으로, 거의 바닥났을 때의 차이는 로그값으로 알아본다.
        # (빛이 전혀 없을 때와 아주 약할 때도 로그값이라야 뚜렷이 구별된다.)
        features = torch.cat([
            (amounts - self.amount_mean) / self.amount_std,
            (torch.log(amounts + SMALL_AMOUNT) - self.log_mean) / self.log_std,
            (env - self.env_mean) / self.env_std,
            (torch.log1p(env) - self.env_log_mean) / self.env_log_std], dim=-1)
        return nn.functional.softplus(self.layers(features)) * self.extent_scale

    def forward(self, amounts: Tensor, env: Tensor) -> tuple[Tensor, Tensor]:
        """(다음 물질량, 진행량)을 돌려준다."""
        extents = limit_extents(amounts, self.raw_extents(amounts, env),
                                self.consumed, self.produced)
        following = amounts + extents @ (self.produced - self.consumed).T
        # 허용한 오차(-TOLERANCE 이내)만 0으로 바꾼다.
        return following.clamp_min(0.0), extents

    def rollout(self, start: Tensor, env: Tensor, setpoint: Tensor,
                is_set: Tensor) -> tuple[Tensor, Tensor]:
        """예측을 다시 입력으로 넣으며 끝까지 이어서 예측한다.

        start   : [B, 물질]       처음 물질량
        env     : [B, T, 조건]    각 간격의 환경 조건
        setpoint: [B, T, 물질]    간격이 끝날 때 사용자가 새로 정한 물질량
        is_set  : [B, T, 물질]    setpoint를 적용할 곳(참/거짓)
        """
        amounts, extents, now = [], [], start
        for t in range(env.shape[1]):
            now, extent = self(now, env[:, t])
            now = torch.where(is_set[:, t], setpoint[:, t], now)
            amounts.append(now)
            extents.append(extent)
        return torch.stack(amounts, dim=1), torch.stack(extents, dim=1)


def reaction_matrices(network) -> tuple[Tensor, Tensor]:
    """반응 계수 행렬을 순소비와 순생성(둘 다 0 이상)으로 나눈다."""
    stoich = torch.tensor(network.stoich, dtype=torch.float32)
    return (-stoich).clamp_min(0), stoich.clamp_min(0)
