# Filler-Gap 의존상태 tracer 탐색: 실험 과정 기록

> 작성일: 2026-11-10  
> 모델: `google/gemma-2-2b` (26층, d_model 2304)  
> SAE: Gemma Scope `google/gemma-scope-2b-pt-res`, width 16k, 층마다 평균 L0가 100에 가장 가까운 것  
> 데이터: Boguraev et al. causal-filler-gap 템플릿 (`external/causal-filler-gap`)  
> 실행 환경: conda env `test` (RTX 5070 12GB, torch cu128, transformers 5.5)

---

## 0. 연구 질문과 전체 흐름

**질문:** 언어모델이 filler(who/what)를 읽은 뒤 gap을 찾을 때까지 "아직 채워지지 않은 의존이 열려 있다"는 상태를 내부에 유지하는가? 유지한다면, 그 상태를 표상하는 SAE feature(= **filler-gap tracer**)를 찾을 수 있는가?

심리언어학의 **active filler strategy**(Stowe, 1986; Frazier & Clifton, 1989)에 대응합니다. 사람은 filler를 들으면 가능한 첫 자리(동사의 목적어 자리)에 gap을 적극적으로 가정합니다.

| 단계 | 내용 | 스크립트 | 주요 산출물 |
|---|---|---|---|
| 1 | 행동: 모델이 filler 문장에서 동사 뒤 gap을 예측하는가 | `src/stage1_behavior.py` | `stage1_summary.json`, `stage1_behavior.png` |
| 2 | 후보 feature 선정 (fg vs. that 차이) | `src/stage2_candidates.py` | `stage2_candidates.json`, `stage2_arrays.npz` |
| 3 | 유형 분류 (tracer / output / other, gap 뒤 꺼짐) | `src/stage3_types.py` | `stage3_types.json`, `stage3_types.png` |
| 4 | 인과 확인: 꺼보기 / 증폭 | `src/stage4_steer.py`, `stage4b_joint.py`, `stage4c_top_token.py` | `stage4_*.json` |
| 5 | (추가) attention head 분석 | `src/stage5_attention.py` | `stage5_attention*.{json,png}` |
| 예시 | 한 문장 / 두 문장에서 tracer 활성값 | `src/example_tracer.py` | `example_tracer*.{json,png}` |

공통 유틸리티는 `src/common.py`에 있습니다. 모델 로딩, 문장 생성, 토큰 위치 계산, 점수 계산, 층별 residual 수집, JumpReLU SAE를 담당합니다.

---

## 1. 자극 (데이터)

### 1.1 구문
Boguraev 데이터의 **내포 wh-의문절(embedded wh-finite)** 구문을 사용했습니다.

- 유정(animate): `single_clause_animate.json`의 `embedded_wh_finite_animate`
- 무정(inanimate): `single_clause_inanimate.json`의 `embedded_wh_finite_inanimate`

템플릿: `"{prefix} {filler} the {np1} {verb}"`

| 조건 | filler | 예 |
|---|---|---|
| fg (filler-gap) | who (유정) / what (무정) | *She knows **who** the client replaced* ___ |
| base (대조) | that | *She knows **that** the client replaced* ... |

두 문장은 filler 한 단어만 다르고 토큰 수가 같습니다. 내포절은 주어-조동사 도치가 없어서(Sag, 2010의 (76c) 참조) 이런 최소쌍이 가능합니다.

### 1.2 규모
- prefix 17 × np1 21 × verb 14 = **유정, 무정 각각 4,998쌍**
- `make_pairs(animacy, n, seed)`로 섞은 뒤 단계별로 필요한 수만큼 사용합니다(단계 1은 전체, 단계 2는 1,000쌍, 단계 3은 300쌍, 단계 4, 5는 200쌍).

### 1.3 다음 단어 그룹 (점수용)
| 그룹 | 토큰 |
|---|---|
| gap 그룹 (동사 뒤에 목적어가 없음을 뜻함) | `" after"`, `" before"`, `" in"`, `" on"`, `"."` |
| 목적어 그룹, 유정 | `" him"`, `" her"`, `" us"`, `" them"` |
| 목적어 그룹, 무정 | 목적어 레이블의 첫 토큰: `" it"`, `" those"`, `" that"`, `" your"`, `" his"`, `" the"`, `" my"`, `" their"` |

여러 단어로 된 레이블은 첫 단어만 썼고, 모두 단일 토큰인지 `group_token_ids`에서 assert로 확인했습니다.

### 1.4 점수 정의
마지막 토큰(동사) 위치에서

```
score = log Σ p(gap 그룹) - log Σ p(목적어 그룹)
Δ     = score(fg) - score(base)
정확도 = Δ > 0 인 쌍의 비율
```

Δ > 0이면 "filler가 있을 때 모델이 동사 뒤 gap을 더 기대한다"는 뜻입니다.

---

## 2. 단계 1: 행동 실험

### 2.1 방법
- 유정, 무정 각 4,998쌍 전체를 사용했습니다.
- **모델 출력**의 점수를 계산하고, **logit lens**로 0~25층의 점수도 계산했습니다.
  - logit lens: 해당 층 residual에 final RMSNorm, lm_head, softcap(30), log_softmax를 차례로 적용
- residual은 각 decoder block의 forward hook으로 받았습니다(블록 L의 raw 출력).

### 2.2 구현 중 확인, 수정한 점
1. **이중 softcap 버그:** HF Gemma2의 출력 logits에는 이미 final softcap이 적용돼 있습니다. 처음에는 한 번 더 적용해서 출력 Δ가 2.56으로 나왔고, lens 25층 Δ 4.79와 맞지 않았습니다. 출력 logits에서 softcap을 빼자 둘이 일치했습니다(lens25 = output = 4.79).
2. **`hidden_states[-1]` 문제:** HF의 마지막 hidden state는 final norm이 적용된 값이라 raw residual이 아닙니다. 그래서 block hook으로 바꿨습니다.
3. `@torch.no_grad()`를 붙여 grad가 필요한 텐서 오류를 해결했습니다.

### 2.3 결과 (모델 출력)
| | 정확도 | 평균 Δ | score(fg) | score(base) |
|---|---|---|---|---|
| 유정 | **0.927** | **+4.79** | +2.03 | -2.76 |
| 무정 | **1.000** | **+4.47** | | |

### 2.4 층별 (logit lens, 정확도 / 평균 Δ)
| 층 | 0 | 2 | 3 | **4** | 6 | 10 | 15 | 18 | 21 | 22 | 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 유정 | .07/-0.69 | .10/-1.34 | .26/-0.65 | **.90/+2.26** | .55/+0.40 | .71/+1.59 | .55/+0.61 | .93/+4.92 | .94/+7.62 | .94/+8.23 | .93/+4.79 |
| 무정 | .24/-0.16 | .81/+0.85 | .61/+0.15 | **.98/+3.81** | .97/+4.27 | .96/+3.96 | .98/+4.63 | 1.00/+6.46 | 1.00/+7.88 | 1.00/+7.30 | 1.00/+4.48 |

- **4층에서 급격히 오릅니다**(유정 0.26에서 0.90으로). 단계 5에서 찾은 핵심 attention head(L4H3, L5H1)와 위치가 맞습니다.
- 유정은 중간층(6~15)에서 정확도가 떨어졌다가 18층 이후 다시 0.9를 넘습니다.
- Δ는 21~22층에서 가장 크고, 마지막 층으로 갈수록 줄어듭니다.

### 2.5 오류 분석
유정에서 Δ < 0인 약 7%는 거의 전부 동사 **succeeded** 때문입니다(이 동사의 쌍 중 97%가 음수). *succeeded in*의 `" in"`이 gap 그룹에 들어 있어서 base 문장에서도 gap 점수가 높게 나오는 **어휘적 인공물**입니다. 결과에 함께 보고했고, 데이터에서 제외하지는 않았습니다.

---

## 3. 단계 2: 후보 feature 선정

### 3.1 SAE
- `src/download_saes.py`: 각 층에서 평균 L0가 100에 가장 가까운 16k SAE를 골랐습니다(`results/sae_choice.json`, 예: L0 105, L4 124, L13 84, L25 116).
- JumpReLU: `pre = x @ W_enc + b_enc`, `act = pre * 1[pre > threshold]`
- 층 L의 SAE는 블록 L의 raw 출력 residual을 입력으로 받습니다.

### 3.2 방법
1. 유정, 무정 각 **1,000쌍**에서 article(`the`), np1, verb 세 위치의 26층 residual을 모았습니다(CPU float16, `[2, P, 3, 26, 2304]`).
2. 층별로 SAE를 하나씩 올려 feature 활성값을 계산했습니다.
3. **위치별 점수** = |mean_fg - mean_base| (쌍 평균 차이의 절댓값). 세 위치(the/np1/verb)에서 평균을 냈습니다.
   - 절댓값을 쓰는 이유: fg에서 꺼지는 feature(base > fg)도 후보에 넣기 위해서입니다.
   - feature 간 표준화는 하지 않았습니다(같은 feature 안에서의 조건 차이만 비교).
4. **항상 켜져 있는 feature 제외:** FineWeb sample-10BT 문서 200개 × 128토큰에서(BOS 제외) 활성 밀도가 10%를 넘는 feature를 뺐습니다. 층마다 18~204개가 빠졌습니다.
5. **유정, 무정 양쪽에서 모두 상위 50위 안**에 드는 feature만 남겼습니다(animacy와 무관하게 작동하는 것).
6. 층마다 상위 **10개**, 총 **260개 후보**.

### 3.3 결과
- 산출물: `stage2_candidates.json`(Neuronpedia 링크 포함), `stage2_arrays.npz`(밀도, 위치별 점수, 조건별 평균 활성), `stage2_candidates.png`
- 깊은 층일수록 점수가 큽니다(residual norm 증가의 영향도 있음).

### 3.4 설계 결정 (planning.md 확정사항)
- filler 위치(who/what vs. that) 자체의 활성화는 점수에서 제외했습니다. filler 단어에 대한 반응을 줄이기 위해서입니다.
- "wh 단어를 보고 반응하는 것 아니냐"는 비판에는 이렇게 답했습니다. FG 구문 자체가 filler를 보고 시작되므로 filler에 반응하는 것은 당연합니다. 대신 **gap 뒤에 꺼지는지**를 단계 3에서 확인하기로 했습니다.

---

## 4. 단계 3: 유형 분류

### 4.1 확장 문장
gap 뒤의 행동을 보려고 문장을 확장했습니다.

- fg: *... who the client replaced **yesterday .***  (동사 뒤에 목적어가 없으므로 gap 확정)
- base: *... that the client replaced **him** yesterday .* (무정은 *it*)

위치는 the / np1 / verb / yesterday / `.` 이고, 300쌍을 썼습니다.

### 4.2 분류 규칙
각 후보 feature에 대해 위치별 diff = mean_fg - mean_base를 계산했습니다.

1. **부호(sign):** gap 전 세 위치 중 |diff|가 가장 큰 위치의 부호(`fg>base` 또는 `base>fg`)
2. **유형:**
   - **tracer**: gap 전 세 위치(the, np1, verb) **모두**에서 diff ≥ 0.3 × 최댓값 (filler 뒤 계속 켜져 있음)
   - **output**: verb 위치에서**만** 기준을 넘음 (다음 단어 예측 직전에만 작동)
   - **other:...**: 나머지(대부분 `other:the`, 즉 filler 바로 다음 토큰에서만 켜지는 국소 feature)
3. **dependency_off**: fg > base이고, fg 문장에서 활성(yesterday) / 활성(verb) ≤ 0.5 (**gap이 확정되면 꺼짐**)

### 4.3 결과
| 유형 | 개수 |
|---|---|
| tracer | 18 |
| output | 69 |
| other | 173 |

**의존상태 tracer** (tracer ∧ fg>base ∧ dependency_off) 10개:

| 층 | feature | 비고 |
|---|---|---|
| 2 | 3417 | |
| 9 | 5960 | 깨끗한 패턴 |
| 10 | 15463 | 깨끗한 패턴 |
| 13 | 10590 | 예시 문장에서는 gap 뒤에도 남음 |
| 13 | 10982 | 깨끗한 패턴 |
| 19 | 4033 | 깨끗한 패턴 |
| 19 | 5758 | 깨끗한 패턴 |
| 23 | 1254 | 깨끗한 패턴 |
| 24 | 6935 | 깨끗한 패턴 |
| 25 | 1115 | 깨끗한 패턴 |

"깨끗한 패턴" = fg에서만 켜지고, the/np1/verb에서 유지되며, yesterday에서 거의 0.

---

## 5. 단계 4: 인과 개입 (꺼보기 / 증폭)

### 5.1 개입 방식
SAE 재구성 오차를 보존하는 방향 편집입니다.

```
h' = h + (a_target - a) * W_dec[f]
```

- **꺼보기(ablate):** fg 문장에서 a_target = 0
- **증폭(amplify):** base 문장에서 a_target = a + k * (fg 평균 활성), k = 1, 4
- filler 이후 모든 위치에 적용하고, 마지막 위치(동사)의 score 변화를 측정했습니다.
- 단계 4는 "확인" 단계라서 엄밀한 통계 검정은 하지 않았습니다(planning.md 결정사항).

### 5.2 단일 feature (`stage4_steer.py`, 200쌍)
- 후보 평균 |꺼보기 Δ| = **0.061**, 무작위 feature(층마다 3개) = **0.000**
- 가장 큰 효과는 모두 **output형**: L16#9616 (-0.63), L18#2471 (-0.58), L15#12510 (-0.55), L17#5115 (-0.54)
- tracer 하나만 꺼서는 효과가 작았습니다.

### 5.3 묶음 개입 (`stage4b_joint.py`)
12GB GPU에 26층 SAE가 다 올라가지 않아서, 필요한 feature 열만 잘라 쓰는 `SlicedSAE`를 만들었습니다.

| 묶음 | feature 수 | 꺼보기 Δ | 증폭 ×1 Δ | 증폭 ×4 Δ |
|---|---|---|---|---|
| dep_tracers | 10 | -0.14 | +0.26 | +1.66 |
| output (fg>base) | 50 | **-2.95** | **+3.69** | **+6.93** |
| all_fg (fg>base 후보 전체) | 181 | -3.42 | +4.20 | +4.65 |
| random_like_dep_tracers | 10 | -0.00 | +0.00 | +0.01 |
| random_like_output | 50 | +0.02 | +0.01 | +0.03 |
| random_like_all_fg | 181 | +0.09 | +0.00 | +0.08 |

무작위 대조군은 같은 층, 같은 개수, 밀도 ≤ 10%, fg 활성 > 0 조건으로 뽑았습니다.

### 5.4 다음 단어 1순위가 실제로 바뀌는가 (`stage4c_top_token.py`, 200쌍)
gap / 목적어 / 기타 비율 (개입 전 / 후), 1순위 변경률:

| 조건 | 묶음 | 변경률 | 전 (gap/obj/other) | 후 (gap/obj/other) |
|---|---|---|---|---|
| 유정 base + 증폭×4 | output | **0.94** | .06/.20/.74 | **.69/.00/.31** |
| 무정 base + 증폭×4 | output | **0.98** | .01/.57/.41 | **.79/.00/.21** |
| 유정 fg + 꺼보기 | output | 0.66 | .43/.07/.49 | .09/.23/.69 |
| 무정 fg + 꺼보기 | output | 0.73 | .27/.21/.52 | .03/.79/.19 |
| 유정 base + 증폭×4 | dep_tracers | 0.15 | .06/.20/.74 | .09/.17/.75 |
| 무정 base + 증폭×4 | dep_tracers | 0.34 | .01/.57/.41 | .03/**.74**/.23 |
| 유정 fg + 꺼보기 | dep_tracers | 0.12 | .43/.07/.49 | .50/.07/.43 |
| 무정 fg + 꺼보기 | dep_tracers | 0.14 | .27/.21/.52 | .24/.28/.48 |

**해석**
- output형 feature는 다음 단어 예측을 **직접** 바꿉니다. that 문장에서 증폭하면 목적어 예측이 사라지고 gap 예측으로 바뀝니다.
- 의존상태 tracer는 1순위를 거의 바꾸지 않습니다. 무정에서 증폭하면 오히려 목적어 비율이 올라갔습니다.
- 즉 **tracer는 "의존이 열려 있다"는 정보를 표상하지만, 출력을 직접 움직이는 경로는 아닙니다.** 이후 구성요소가 읽거나, 다른 경로와 중복된 정보일 수 있습니다.

---

## 6. 단계 5 (추가): Attention 분석

### 6.1 방법 (200쌍, batch 25, eager attention)
1. **패턴:** 모든 층, head(26 × 8)에서 the, np1, verb 위치가 filler 위치에 주는 attention을 fg와 base로 비교했습니다(차이 = verb에서 who/what으로 가는 fg attention - verb에서 that으로 가는 base attention).
2. **gap 이후:** 확장 fg 문장에서 attn(yesterday, filler) / attn(verb, filler) 비율을 구했습니다. 1보다 작으면 gap 뒤에 filler를 덜 봅니다.
3. **인과(activation patching):** fg 문장 마지막 위치에서 head h의 출력(o_proj 입력의 해당 head 구간)을 짝 base 문장의 값으로 바꾸고 score 변화를 측정했습니다. 음수가 클수록 gap 예측에 기여하는 head입니다.

### 6.2 결과
- attention 차이와 patching 효과의 상관: **r = -0.60** (filler를 더 보는 head일수록 gap 예측에 기여)

| head | patch 효과 | attn(verb, filler) fg / base | post/verb 비율 | 비고 |
|---|---|---|---|---|
| L4H3 | **-0.76** | 0.45 / 0.29 | 0.49 | 4층 급등과 일치 |
| L15H4 | **-0.75** | 0.28 / 0.12 | 0.35 | the/client에서 who를 봄 |
| L5H1 | **-0.68** | **0.55 / 0.16** | **0.25** | attention 차이 최대, gap 뒤 감소 |
| L6H7 | -0.30 | 0.19 / 0.13 | 0.78 | attention 차이 작은데 효과 있음 |
| L18H1 | -0.28 | 0.19 / 0.03 | 1.01 | gap 뒤에도 filler를 봄 |
| L20H0 | -0.27 | 0.03 / 0.01 | 0.11 | attention 차이 작은데 효과 있음 |
| L3H4 | -0.08 | 0.26 / 0.01 | 0.19 | attention 차이는 크지만 효과 작음 |

**해석**
- 4~5층의 head(L4H3, L5H1)가 filler 정보를 동사 위치로 옮기는 핵심 경로로 보이며, 단계 1에서 4층에 행동이 급등하는 것과 맞습니다.
- L5H1은 gap 뒤 attention이 1/4로 줄어서, SAE tracer와 비슷하게 "의존 해결 후 꺼짐"을 보입니다.
- attention이 크다고 항상 인과 효과가 큰 것은 아닙니다(L3H4).
- **가설(미검증):** 이 head들이 output형 feature를 거쳐 gap 예측을 만든다. head 출력을 patching했을 때 output feature 활성이 줄어드는지는 아직 확인하지 않았습니다.

---

## 7. 예시 문장 분석 (`example_tracer.py`)

사용법: `python src/example_tracer.py "<fg 문장>" "<base 문장>" [접미사]`  
의존상태 tracer 10개의 토큰별 활성값을 계산합니다(BOS 제외). 그림은 feature마다 fg 문장 최댓값으로 정규화했습니다.

### 7.1 한 문장
- fg: *She knows who the client replaced yesterday .*
- base: *She knows that the client replaced him yesterday .*

fg 문장 활성값 (She, knows는 모두 0이라 생략):

| feature | who | the | client | replaced | yesterday | . |
|---|---|---|---|---|---|---|
| L2#3417 | 0 | 1.6 | 1.6 | 2.3 | 0 | 0 |
| L9#5960 | 0 | 0 | 2.9 | 4.9 | 0 | 0 |
| L10#15463 | 0 | 0 | 0 | 4.3 | 0 | 0 |
| L13#10590 | 0 | 10.6 | 14.1 | 7.9 | 7.3 | 3.8 |
| L13#10982 | 0 | 0 | 8.3 | 0 | 0 | 0 |
| L19#4033 | 7.2 | 15.6 | 19.1 | 19.6 | 6.5 | 0 |
| L19#5758 | 0 | 7.1 | 15.8 | 0 | 0 | 0 |
| L23#1254 | 0 | 11.5 | 19.6 | 0 | 0 | 0 |
| L24#6935 | 31.3 | 23.0 | 35.7 | 16.4 | 0 | 0 |
| L25#1115 | 22.2 | 24.4 | 48.5 | 12.8 | 0 | 0 |

- **gap 확정 지점(yesterday)에서 거의 모두 0이 됩니다.**
- that 문장에서는 모두 0입니다. L13#10590만 client에서 5.4입니다.
- 평균 패턴과 다른 개별 사례: L19#5758, L23#1254, L13#10982는 replaced에서 이미 꺼지고, L13#10590은 gap 뒤에도 남습니다.

### 7.2 다음 문장까지 (`example_tracer_next`)
*She knows who the client replaced yesterday . **Then the manager left the office .***

- tracer 10개 모두 두 번째 문장 내내 **0으로 유지**됩니다. 의존이 해결된 뒤에는 다시 켜지지 않습니다.

### 7.3 새 filler (`example_tracer_refill`)
*... replaced yesterday . **He asked what the chef built .*** vs. *... **He asked that the chef built it .***

- 새 filler **what** 뒤에서 tracer가 **다시 켜집니다**(예: built에서 L9 9.8, L10 9.1, what에서 L23#1254 16.0).
- 마지막 `.`(gap 확정)에서 다시 0이 됩니다.
- that 대조 문장에서는 끝까지 0입니다.

**해석:** 이 feature들은 앞에 wh 단어가 있었다는 어휘적 기억이 아니라, **현재 열려 있는 의존 상태**를 추적합니다. 의존이 열리고, 유지되고, 해결되면 꺼졌다가, 새 filler에서 다시 열립니다. 단, 이 부분은 예문 2개에 근거한 결과라서 여러 쌍 평균으로 확인할 필요가 있습니다.

---

## 8. "활성값이 켜진다"의 의미 (정리)

- **수학적으로:** 그 토큰의 residual 벡터 안에 해당 feature 방향(W_dec[f], 단위 벡터)이 활성값만큼 들어 있다는 뜻입니다. JumpReLU 임계값 아래면 0입니다.
- **이 실험에서는:** 그 단어까지 읽은 시점에 "앞의 filler가 아직 자리를 찾지 못했다"는 정보가 모델 내부에 실려 있다는 뜻입니다.
- **주의할 점:**
  - 표상이 있다는 것이지, 출력의 원인이라는 뜻은 아닙니다(단계 4 참고).
  - feature끼리 값의 크기를 비교할 수 없습니다(층, feature마다 척도가 다름). 같은 feature 안에서 위치끼리만 비교합니다.
  - "의존상태"라는 이름은 활성 패턴을 보고 우리가 붙인 해석입니다.

---

## 9. 종합

1. **행동:** gemma-2-2b는 filler가 있으면 동사 뒤 gap을 강하게 기대합니다(유정 93%, 무정 100%). 이 행동은 4층에서 처음 나타납니다.
2. **표상:** filler 뒤에 켜져서 gap 전까지 유지되고, gap이 확정되면 꺼지는 SAE feature 10개(의존상태 tracer)를 찾았습니다. 이 feature들은 다음 문장에서는 꺼져 있다가 새 filler가 나오면 다시 켜집니다.
3. **인과:** gap 예측을 직접 만드는 것은 동사 위치의 output형 feature 묶음입니다. 꺼보기 -2.95, 증폭×4 +6.93이고, 1순위 예측이 94~98% 바뀝니다. tracer 묶음의 직접 효과는 작습니다.
4. **경로:** L4H3, L5H1, L15H4 같은 attention head가 filler 정보를 동사로 옮기며 gap 예측에 기여합니다.

## 10. 한계와 남은 작업

- 두 문장(next / refill) 테스트는 예문 2개뿐입니다. 여러 쌍 평균으로 확인해야 합니다.
- head에서 output feature로 이어지는 경로는 가설 단계입니다.
- tracer의 의미를 Neuronpedia 상위 활성 예시로 교차 확인해야 합니다.
- 구문을 일반화해야 합니다: 화제화(*Bagels, I like ___*)처럼 wh 단어가 없는 FG 구문, 관계절, 감탄절(Sag, 2010의 FG 구문 가족)에서도 tracer가 켜지는지.
- *succeeded in* 같은 어휘적 인공물은 보고만 했고 제외하지 않았습니다.
- 단계 4에는 통계 검정이 없습니다(확인 목적).

## 참고문헌

- Frazier, L., & Clifton, C., Jr. (1989). Successive cyclicity in the grammar and the parser. *Language and Cognitive Processes, 4*(2), 93-126.
- Sag, I. A. (2010). English filler-gap constructions. *Language, 86*(3), 486-545.
- Stowe, L. A. (1986). Parsing WH-constructions: Evidence for on-line gap location. *Language and Cognitive Processes, 1*(3), 227-245.
- Boguraev 등의 causal-filler-gap 데이터, Gemma Scope SAE, 기타 선행연구는 `planning.md`의 참고문헌을 따릅니다.
