# 프로젝트 계획
# filler-gap 현상이란?
'''She knows who the client replaced ____.'''
- 어떤 성분이 원래 나타나야 할 자리는 비어있고 다른 자리에 나타나는 현상을 의미한다 [필요].
- 빈 공간으로 나타난 원래 나타나야 할 자리를 gap, 다른 곳에 나타난 성분을 filler라고 지칭한다.

# 프로젝트의 목적
- Active gap filling: 언어심리학 연구[필요]에 따르면, 화자는 filler을 인식하는 순간 의존 관계를 열어두고 gap을 찾는다. 이 현상을 열린 의존 상태라고도 일컫는다.
- 이 프로젝트의 목적은 언어 모델 내부에서 Active gap filling 현상을 담당하는 feature을 SAE 수준에서 찾는 것이다.
- 편의 상 이러한 feature를 'filler-gap tracer'라고 통칭한다.

# 선행 연구
- filler-gap effect(filler를 인식한 순간 gap을 찾는다): Stowe, L. A. (1986). Parsing WH-constructions: Evidence for on-line gap location. Language and Cognitive Processes, 1(3), 227-245.
- Active gap filling : Frazier, L., & Clifton, C., Jr. (1989). Successive cyclicity in the grammar and the parser. Language and Cognitive Processes, 4(2), 93-126.
- 언어모델과 Filler-gap, DAS 방법론 적용: Boguraev, S., Potts, C., & Mahowald, K. (2025). Causal interventions reveal shared structure across English filler-gap constructions. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (pp. 25021-25042). Association for Computational Linguistics.
- RNN의 Filler-gap: Wilcox, E., Levy, R., Morita, T., & Futrell, R. (2018). What do RNN language models learn about filler-gap dependencies? In Proceedings of the 2018 EMNLP Workshop BlackboxNLP (pp. 211-221). Association for Computational Linguistics.
- Arora, A., Jurafsky, D., & Potts, C. (2024). CausalGym: Benchmarking causal interpretability methods on linguistic tasks. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers) (pp. 14638-14663). Association for Computational Linguistics.
- Desai, A., & Nair, S. (2026). Filling in the mechanisms: How do LMs learn filler-gap dependencies under developmental constraints? In Findings of the Association for Computational Linguistics: ACL 2026 (pp. 34799-34815). Association for Computational Linguistics.
- Gemma SAE: Lieberum, T., Rajamanoharan, S., Conmy, A., Smith, L., Sonnerat, N., Varma, V., Kramár, J., Dragan, A., Shah, R., & Nanda, N. (2024). Gemma Scope: Open sparse autoencoders everywhere all at once on Gemma 2. In Proceedings of the 7th BlackboxNLP Workshop: Analyzing and Interpreting Neural Networks for NLP (pp. 278-300). Association for Computational Linguistics.
- Cunningham, H., Ewart, A., Riggs, L., Huben, R., & Sharkey, L. (2024). Sparse autoencoders find highly interpretable features in language models. In The Twelfth International Conference on Learning Representations.
- SAE: Marks, S., Rager, C., Michaud, E. J., Belinkov, Y., Bau, D., & Mueller, A. (2025). Sparse feature circuits: Discovering and editing interpretable causal graphs in language models. In The Thirteenth International Conference on Learning Representations.

# 실험 설정
- 모델: google/gemma-2-2b (26 layers)
- SAE: Gemma Scope residual stream SAE (16k)
- 데이터: gihub.com/SashaBoguraev/causal-filler-gap

# 과제
- 데이터는 다음과 같이 filler-gap 문장과 non-filler-gap 문장으로 구분되어 있다.
'''She knows who the client replaced / She knows that the client replaced'''
'''She knows what the client built / Shw knows that the client built'''
'''목적어 그룹 = {him, her, us, them} / 갭 그룹 = {after, before, in, on, .}
- score(문장) = log(sum(p(갭그룹))) - log(sum(p(목적어그룹)))
- 변화량 = score(filler-gap) - score(non-filler-gap)
- filler-gap 현상을 나타내는 문장의 경우 뒷 단어로 갭 그룹을 예측할 가능성이 높을 것이다. 이를 이용한다.
- 두 그룹 간 확률를 더한 후 로그 오즈를 취하여 뒷 토큰을 갭그룹으로 예측할 확률이 목적어그룹으로 예측할 확률의 몇 배인지 계산한다.
- 변화량 = score(filler-gap) - score(non-filler-gap)은 filler의 위치에 해당하는 토큰을 바꾸었을 때 gap의 기대치가 얼마나 바뀌었는가에 대한 지표이다.
- 정확도 = 전체 데이터 중 변화량이 0이상인 것의 비율이다.
- 평균 변화량 = 전체 데이터에 대한 변화량의 평균이다.
- 각 그룹별 토큰은 Boguraev 데이터에서, 로그오즈에 의한 스코어화는 Arora et al., Desai & Neir, Boguraev에서, 변화량은 Wilcox et al에서 참고하였다.
- 영어의 경우 관계사에서 유정성과 무정성의 구분이 뚜렷하고, 선행연구에 따르면 유정성 효과가 나타나있기 때문에 데이터와 그룹 또한 유무정성에 의해 나눈다. 무정성 그룹의 경우 갭 그룹은 동일하나 목적어 그룹이 {it, those, that, your, his, the, my, their}로 나뉠 것이다.

# 단계1 : 행동 확인
- 모델이 실제로 filler-gap 문장과 non-filler-gap(that) 문장을 구분하는지 확인한다.
- 정확도와 변화량 분포를 통해 층 별로 filler-gap 현상을 구분할 수 있는지 확인한다.

# 단계2 : 후보 노드 찾기
- '''She knows who the client replaced / She knows that the client replaced''' 을 예시로 들자
- who/what - the - client - replaced 에 대해 filler문장과 that문장 간 활성화 차이를 얻는다.
- 이후 아래와 같이 위치 별로 쌍에 대한 점수 평균(절댓값)을 낸다.
- 해당 노드의 최종 점수는 위치 별 평균의 평균이다.
node: #1303
    위치1(the)  위치2(client)   위치3(replaced)
쌍1   1.5           1.7             2.0
쌍2   1.4           1.6             1.6
평균  1.45          1.65            1.67        
점수 = (1.45 + 1.65 + 1.67)/3
- 점수 순으로 레이어마다 5~10개의 상위 노드를 추출하는데, 이는 일반 텍스트에서 항상 켜지는 feature는 제외하고 유무정 데이터 양쪽에서 모두 상위에 나타나는 노드여야 한다.

# 단계3 : 노드의 유형 판정하기
- tracer형은 filler 뒤 모든 토큰에서 활성화되어야 하는 노드이다.
- output형은 마지막 토큰에서만 활성화되는 노드이다.
- 이외에 나타나는 패턴들에 대해 살펴본다.
- '의존상태 노드'인지는 gap 뒤의 문장에 활성화가 꺼지는지를 확인하여 판정한다.

# 단계4 : 증폭하기
- 추출된 노드를 증폭하고 꺼보면서 출력에 어떤 결과가 나타나는지 확인한다. 

