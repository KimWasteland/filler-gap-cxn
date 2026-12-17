# Filler-Gap Tracer in Gemma 2

gemma-2-2b가 filler-gap 의존(*She knows **who** the client replaced ___*)을 처리할 때, "아직 채워지지 않은 의존이 열려 있다"는 상태를 내부에 유지하는지 Sparse Autoencoder(SAE)로 찾아본 프로젝트입니다.

심리언어학의 active filler strategy(Stowe, 1986; Frazier & Clifton, 1989)에서 출발했습니다. 사람은 who 같은 filler를 들으면 gap 자리를 적극적으로 찾기 시작합니다. 언어모델 안에도 filler를 읽은 순간 켜져서 gap을 만날 때까지 유지되고, gap이 확정되면 꺼지는 특징(feature)이 있는지 확인하는 것이 목표입니다. 이런 특징을 이 프로젝트에서는 **filler-gap tracer**라고 부릅니다.

자세한 실험 과정과 수치는 [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md), 처음 세운 계획은 [planning.md](planning.md)에 있습니다.

## 설정

| 항목 | 내용 |
|---|---|
| 모델 | `google/gemma-2-2b` (사전학습 모델, 26층) |
| SAE | Gemma Scope `google/gemma-scope-2b-pt-res`, residual stream, width 16k, JumpReLU. 층마다 평균 L0가 100에 가장 가까운 SAE 사용 ([sae_choice.json](results/sae_choice.json)) |
| 데이터 | Boguraev et al. (2025) causal-filler-gap 템플릿 중 내포 wh 의문절(`embedded_wh_finite`), 유정 4,998쌍, 무정 4,998쌍 |

### 최소쌍

| 조건 | 예문 |
|---|---|
| filler-gap (fg) | She knows **who** the client replaced |
| 대조 (base) | She knows **that** the client replaced |

두 문장은 filler 한 단어만 다르고 토큰 수가 같습니다.

### 점수

동사(마지막 토큰) 위치에서 다음 단어 확률을 두 묶음으로 나눠 비교합니다.

```
score = log Σ p(gap 그룹) - log Σ p(목적어 그룹)
Δ     = score(fg) - score(base)
```

- gap 그룹: `after`, `before`, `in`, `on`, `.` (동사 뒤에 목적어가 없다는 신호)
- 목적어 그룹: 유정 `him`, `her`, `us`, `them` / 무정 `it`, `those`, `that`, `your`, `his`, `the`, `my`, `their`
- Δ > 0이면 filler가 있을 때 모델이 gap을 더 기대한다는 뜻입니다.

## 실험 단계

| 단계 | 질문 | 스크립트 |
|---|---|---|
| 1. Probing | 모델이 filler-gap 문장에서 gap을 예측하는가? 몇 층부터인가? | `src/stage1_behavior.py` |
| 2. Discovery | 어떤 SAE 노드가 fg와 base에서 다르게 켜지는가? | `src/stage2_candidates.py` |
| 3. Typing | 그 노드는 어느 위치에서 켜지고, gap 뒤에 꺼지는가? | `src/stage3_types.py` |
| 4. Intervention | 노드를 끄거나 키우면 예측이 바뀌는가? | `src/stage4_steer.py`, `src/stage4b_joint.py`, `src/stage4c_top_token.py` |
| 5. Attention | filler 정보를 옮기는 attention head는 무엇인가? | `src/stage5_attention.py` |

공통 함수(모델과 SAE 로딩, 문장 생성, 토큰 위치, 점수 계산)는 `src/common.py`에 있습니다.

### 1. Probing
유정, 무정 각 4,998쌍 전체와 logit lens(0~25층)를 사용했습니다.

| | 정확도 (Δ > 0) | 평균 Δ |
|---|---|---|
| 유정 | 0.927 | +4.79 |
| 무정 | 1.000 | +4.48 |

이 행동은 **4층**에서 갑자기 나타나고, Δ는 21~22층에서 가장 큽니다. 유정에서 Δ < 0인 약 7%는 대부분 *succeeded in* 때문에 생긴 어휘적 인공물입니다.

### 2. Discovery
1,000쌍에서 the, np1, verb 세 위치의 SAE 활성을 fg와 base로 비교했습니다.

- 위치별 점수 = |fg 평균 활성 - base 평균 활성|, 노드 점수 = 세 위치의 평균
- FineWeb 텍스트에서 10% 넘게 켜지는 노드는 제외
- 유정과 무정 양쪽에서 모두 상위 50위 안에 드는 노드만 남김
- 층마다 상위 10개, 총 260개 후보

### 3. Typing
gap 뒤까지 늘린 문장(*... who the client replaced **yesterday .*** / *... that the client replaced **him** yesterday .*) 300쌍에서 위치별 활성 패턴을 봤습니다.

| 유형 | 기준 | 개수 |
|---|---|---|
| tracer | the, np1, verb 세 위치 모두에서 켜짐 | 18 |
| output | verb 위치에서만 켜짐 | 69 |
| other | 그 외 | 173 |

tracer 중 fg에서 더 켜지고 gap(yesterday)에서 꺼지는 **의존상태 tracer 10개**를 찾았습니다: L2#3417, L9#5960, L10#15463, L13#10590, L13#10982, L19#4033, L19#5758, L23#1254, L24#6935, L25#1115.

### 4. Intervention
SAE 복원 오차는 그대로 두고 고른 노드 성분만 바꿉니다.

```
h' = h + (a_target - a) * W_dec[f]
```

- 꺼보기: fg 문장에서 a_target = 0
- 증폭: base 문장에서 a_target = a + k * (fg 평균 활성), k = 1, 4

| 묶음 | 노드 수 | 꺼보기 | 증폭 k=1 | 증폭 k=4 |
|---|---|---|---|---|
| 의존상태 tracer | 10 | -0.14 | +0.26 | +1.66 |
| output | 50 | **-2.95** | **+3.69** | **+6.93** |
| fg>base 후보 전체 | 181 | -3.42 | +4.20 | +4.65 |
| 같은 층, 같은 개수의 무작위 노드 | 10 / 50 / 181 | 0.00 ~ +0.09 | 0.00 ~ +0.01 | +0.01 ~ +0.08 |

output 묶음을 증폭하면 that 문장에서도 다음 단어 1순위가 94~98% 바뀌어 gap 쪽으로 넘어갑니다. tracer 묶음은 1순위를 거의 바꾸지 못합니다.

### 5. Attention
208개 head(26층, 층마다 8개)에서 verb 위치가 filler를 보는 정도와, head 출력을 base 문장 값으로 바꿨을 때(activation patching)의 score 변화를 측정했습니다. 두 값의 상관은 r = -0.60입니다. 효과가 가장 큰 head는 L4H3, L15H4, L5H1이며, L4H3와 L5H1은 행동이 나타나는 4층과 위치가 겹칩니다.

## 결론

1. gemma-2-2b는 filler가 있으면 동사 뒤 gap을 강하게 기대하고, 이 행동은 4층에서 처음 나타납니다.
2. filler 뒤에 켜져 gap 전까지 유지되다가 gap이 확정되면 꺼지는 SAE 노드(의존상태 tracer)가 있습니다. 새 filler가 나오면 다시 켜집니다.
3. 다음 단어 예측을 직접 바꾸는 것은 동사 위치의 output 노드 묶음입니다. tracer는 상태를 담고 있지만 직접 효과는 작습니다.
4. 앞쪽 층의 attention head가 filler 정보를 동사 위치로 옮깁니다. head에서 output 노드로 이어지는 경로는 아직 가설입니다.

## 한계

- 내포 wh 의문절 한 구문만 분석했습니다. 다른 filler-gap 구문(관계절, 화제화 등)에서도 같은 노드가 작동하는지는 확인하지 않았습니다.
- 다음 문장, 새 filler 실험은 예문 2개에 근거합니다.
- 단계 4에는 통계 검정이 없습니다.
- 노드 이름("의존상태 tracer")은 활성 패턴을 보고 붙인 해석입니다.

## 그림

| 파일 | 내용 |
|---|---|
| `results/stage1_behavior.png` | 층별 정확도와 Δ |
| `results/stage3_types.png` | 층별 노드 유형 |
| `results/stage4_interventions.png` | 노드 하나씩 개입한 효과 |
| `results/stage4b_joint.png` | 묶음 개입 효과와 무작위 대조 |
| `results/stage4c_top_token.png` | 개입 전후 1순위 예측 비율 |
| `results/stage5_attention_heads.png`, `results/stage5_head_scatter.png` | head별 attention 차이와 patching 효과 |
| `results/depth_summary.png` | 행동, 노드, head를 층 기준으로 한눈에 비교 |
| `results/example_tracer*.png` | 예문에서 토큰별 tracer 활성 |

`trees/`에는 filler-gap 구문 유형별 통사 트리(LaTeX)가 있습니다.

## 실행

Python 3.11, CUDA GPU(12GB에서 확인)가 필요합니다. gemma-2-2b는 Hugging Face에서 사용 승인을 받아야 내려받을 수 있습니다.

```bash
pip install torch transformers huggingface_hub numpy pandas matplotlib
huggingface-cli login
```

```bash
cd src
python download_saes.py
python stage1_behavior.py
python stage2_candidates.py
python stage3_types.py
python stage4_steer.py
python stage4b_joint.py
python stage4c_top_token.py
python stage5_attention.py
python example_tracer.py
python plot_stage4c.py
python plot_extra.py
```

결과는 `results/`에 저장됩니다. 단계 2의 활성 밀도 계산에는 `results/reference_text.json`(FineWeb sample-10BT 문서 200개)을 사용합니다.

## 폴더 구조

```
EXPERIMENT_LOG.md   실험 과정 상세 기록
planning.md         연구 계획
src/                실험 스크립트
results/            결과 JSON, NPZ, 그림
trees/              통사 트리 (LaTeX)
external/           Boguraev et al. 데이터 템플릿
```

`external/causal-filler-gap/data/templates/`의 JSON 파일은 Boguraev et al.의 [causal-filler-gap](https://github.com/SashaBoguraev/causal-filler-gap) 저장소에서 가져왔습니다([Hugging Face 데이터셋](https://huggingface.co/datasets/sashaboguraev/causal-filler-gaps), MIT).

## 참고문헌

- Boguraev, S., Potts, C., & Mahowald, K. (2025). Causal interventions reveal shared structure across English filler-gap constructions. *EMNLP 2025*. 데이터: https://github.com/SashaBoguraev/causal-filler-gap
- Lieberum, T., et al. (2024). Gemma Scope: Open sparse autoencoders everywhere all at once on Gemma 2. *BlackboxNLP 2024*.
- Gemma Team (2024). Gemma 2: Improving open language models at a practical size. arXiv:2408.00118.
- Arora, A., Jurafsky, D., & Potts, C. (2024). CausalGym: Benchmarking causal interpretability methods on linguistic tasks. *ACL 2024*.
- Wilcox, E., Levy, R., Morita, T., & Futrell, R. (2018). What do RNN language models learn about filler-gap dependencies? *BlackboxNLP 2018*.
- Stowe, L. A. (1986). Parsing WH-constructions: Evidence for on-line gap location. *Language and Cognitive Processes, 1*(3), 227-245.
- Frazier, L., & Clifton, C., Jr. (1989). Successive cyclicity in the grammar and the parser. *Language and Cognitive Processes, 4*(2), 93-126.
- Sag, I. A. (2010). English filler-gap constructions. *Language, 86*(3), 486-545.
