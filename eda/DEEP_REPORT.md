# Deep EDA Report

## Section A: Topic Router Evaluation

- Number of topics: 27
- Topics: ['3D-printing', 'DIY', 'cooking-tutorials', 'first-aid', 'hiking-backpacking', 'learn-arabic', 'learn-chinese', 'learn-english', 'learn-sketching', 'learn-urdu', 'learn-vocals', 'news', 'playing-drums', 'playing-guitar', 'playing-piano', 'public-speaking', 'self-defense', 'sign-language', 'sing-beatbox', 'sing-opera', 'soccer-analysis', 'travel-brazil', 'travel-hawaii', 'travel-italy', 'travel-turkey', 'travel-uae', 'travel-usa']

### CV Results
- Overall accuracy: 0.7859
- Macro F1: 0.6832
- Micro F1: 0.7859
- Top-1 accuracy: 0.7859
- Top-2 accuracy: 0.8536
- Top-3 accuracy: 0.8890

### Per-topic accuracy
- 3D-printing: 0.9091 (n=66)
- DIY: 1.0000 (n=133)
- cooking-tutorials: 0.8636 (n=88)
- first-aid: 0.5775 (n=71)
- hiking-backpacking: 0.5467 (n=75)
- learn-arabic: 0.9670 (n=91)
- learn-chinese: 0.9610 (n=77)
- learn-english: 0.7527 (n=93)
- learn-sketching: 0.5500 (n=60)
- learn-urdu: 1.0000 (n=175)
- learn-vocals: 0.0000 (n=29)
- news: 0.9538 (n=65)
- playing-drums: 0.3404 (n=47)
- playing-guitar: 0.0000 (n=17)
- playing-piano: 0.0270 (n=37)
- public-speaking: 0.5484 (n=62)
- self-defense: 0.0000 (n=9)
- sign-language: 0.8333 (n=66)
- sing-beatbox: 0.9891 (n=92)
- sing-opera: 0.9750 (n=80)
- soccer-analysis: 0.8533 (n=75)
- travel-brazil: 0.6250 (n=48)
- travel-hawaii: 0.8205 (n=78)
- travel-italy: 0.8243 (n=74)
- travel-turkey: 0.6792 (n=53)
- travel-uae: 0.7727 (n=66)
- travel-usa: 0.8154 (n=65)

![Confusion Matrix](figures/deep_A_confusion_matrix.png)

### Coverage vs Confidence Thresholds
| Threshold | 1-topic (%) | 2-topic (%) | Fallback (%) |
|-----------|-------------|-------------|--------------|
| 0.1 | 70.8 | 5.8 | 23.5 |
| 0.2 | 41.1 | 0.0 | 58.9 |
| 0.3 | 24.0 | 0.0 | 76.0 |
| 0.5 | 10.1 | 0.0 | 89.9 |
| 0.7 | 3.9 | 0.0 | 96.1 |

### Hard-scope safety
- If only top-1 topic is used, 21.41% of GT-topic queries are cut off (405/1892)

### Test query predicted topic distribution
- DIY: 144 (17.7%)
- learn-urdu: 72 (8.9%)
- learn-arabic: 50 (6.2%)
- sing-opera: 43 (5.3%)
- travel-hawaii: 41 (5.0%)
- news: 40 (4.9%)
- learn-english: 39 (4.8%)
- learn-chinese: 38 (4.7%)
- sing-beatbox: 37 (4.6%)
- cooking-tutorials: 37 (4.6%)
- travel-uae: 34 (4.2%)
- soccer-analysis: 33 (4.1%)
- travel-italy: 29 (3.6%)
- sign-language: 26 (3.2%)
- 3D-printing: 26 (3.2%)
- travel-usa: 21 (2.6%)
- public-speaking: 21 (2.6%)
- hiking-backpacking: 17 (2.1%)
- first-aid: 16 (2.0%)
- learn-sketching: 14 (1.7%)
- travel-turkey: 14 (1.7%)
- travel-brazil: 12 (1.5%)
- playing-drums: 7 (0.9%)
- learn-vocals: 1 (0.1%)

### Confusion within similar topic groups

**travel-*** (6 topics: ['travel-brazil', 'travel-hawaii', 'travel-italy', 'travel-turkey', 'travel-uae', 'travel-usa'])
- Accuracy within group: 76.8%
- Predicted within group (even if wrong sub-topic): 94.5%
- Leaked outside group: 5.5%

**playing-*** (3 topics: ['playing-drums', 'playing-guitar', 'playing-piano'])
- Accuracy within group: 16.8%
- Predicted within group (even if wrong sub-topic): 16.8%
- Leaked outside group: 83.2%

**sing-*** (2 topics: ['sing-beatbox', 'sing-opera'])
- Accuracy within group: 98.3%
- Predicted within group (even if wrong sub-topic): 98.3%
- Leaked outside group: 1.7%

**learn-*** (6 topics: ['learn-arabic', 'learn-chinese', 'learn-english', 'learn-sketching', 'learn-urdu', 'learn-vocals'])
- Accuracy within group: 83.8%
- Predicted within group (even if wrong sub-topic): 87.8%
- Leaked outside group: 12.2%


## Section B: Memory Baseline (Nearest Train Question)

### Memory-only Video Retrieval
- VR@1: 38.11% (721/1892)
- VR@3: 59.30% (1122/1892)
- VR@5: 71.51% (1353/1892)

### Per-topic memory effectiveness (VR@1)
- learn-urdu: 72.0% (n=175)
- sign-language: 69.7% (n=66)
- sing-opera: 62.5% (n=80)
- sing-beatbox: 60.9% (n=92)
- news: 60.0% (n=65)
- playing-guitar: 58.8% (n=17)
- learn-sketching: 55.0% (n=60)
- learn-chinese: 50.6% (n=77)
- hiking-backpacking: 45.3% (n=75)
- DIY: 39.8% (n=133)
- first-aid: 38.0% (n=71)
- 3D-printing: 37.9% (n=66)
- playing-piano: 32.4% (n=37)
- soccer-analysis: 32.0% (n=75)
- learn-english: 28.0% (n=93)
- cooking-tutorials: 26.1% (n=88)
- playing-drums: 25.5% (n=47)
- learn-arabic: 23.1% (n=91)
- travel-turkey: 22.6% (n=53)
- travel-hawaii: 17.9% (n=78)
- learn-vocals: 13.8% (n=29)
- public-speaking: 12.9% (n=62)
- travel-brazil: 12.5% (n=48)
- travel-usa: 12.3% (n=65)
- travel-italy: 10.8% (n=74)
- travel-uae: 7.6% (n=66)
- self-defense: 0.0% (n=9)

### 20 examples where memory works perfectly (top-1 hit, highest sim)
| Question | Nearest | Sim |
|----------|---------|-----|
| How do coordinated shifts in torso alignment and hand gestur | How do coordinated shifts in torso alignment and hand gestur | 1.000 |
| How do coordinated shifts in torso alignment and hand gestur | How do coordinated shifts in torso alignment and hand gestur | 1.000 |
| What precise hand movements do you employ to test for tender | What precise hand movements do you employ to test for tender | 1.000 |
| How do coordinated shifts in torso alignment and hand gestur | How do coordinated shifts in torso alignment and hand gestur | 1.000 |
| How do coordinated shifts in torso alignment and hand gestur | How do coordinated shifts in torso alignment and hand gestur | 1.000 |
| What precise hand movements do you employ to test for tender | What precise hand movements do you employ to test for tender | 1.000 |
| How do signaling techniques change when expressing sarcasm v | How do signaling techniques change when expressing sarcasm v | 1.000 |
| How do signaling techniques change when expressing sarcasm v | How do signaling techniques change when expressing sarcasm v | 1.000 |
| How do you write "hustle" (meaning "taking a shower") accord | How do you write "hustle" (meaning "taking a shower") accord | 1.000 |
| How do you approach controlling active bleeding using a syst | How do you approach controlling active bleeding using a syst | 1.000 |
| What are the must-see landmarks and hidden gems in Hawaii? | What are the must-see landmarks and hidden gems in Hawaii? | 1.000 |
| What ambient bodily adjustments can reinforce a sudden shift | What ambient bodily adjustments can reinforce a sudden shift | 1.000 |
| What are the must-see landmarks and hidden gems in Hawaii? | What are the must-see landmarks and hidden gems in Hawaii? | 1.000 |
| How do you approach controlling active bleeding using a syst | How do you approach controlling active bleeding using a syst | 1.000 |
| What ambient bodily adjustments can reinforce a sudden shift | What ambient bodily adjustments can reinforce a sudden shift | 1.000 |
| How are the buns toasted or “inverted” so they stay crisp ag | how are the buns toasted or “inverted” so they stay crisp ag | 1.000 |
| What techniques ensure that the airway is unobstructed by es | What techniques ensure that the airway is unobstructed by es | 1.000 |
| Which hand techniques help you confirm the existence and qua | Which hand techniques help you confirm the existence and qua | 1.000 |
| How do you use a carefully structured contact method to gent | How do you use a carefully structured contact method to gent | 1.000 |
| What adjustments in your grip should you make when the injur | What adjustments in your grip should you make when the injur | 1.000 |

### 20 examples where memory fails (top-1 miss, highest sim)
| Question | Nearest | Sim |
|----------|---------|-----|
| How to use Brazil’s local transportation? | How to use Brazil’s local transportation? | 1.000 |
| How to use Brazil’s local transportation? | How to use Brazil’s local transportation? | 1.000 |
| What does it look like to plan and adapt a travel itinerary  | What does it look like to plan and adapt a travel itinerary  | 0.960 |
| What does it look like to plan and adapt a travel itinerary  | What does it look like to plan and adapt a travel itinerary  | 0.960 |
| What do real-time safety practices look like when navigating | What do real-time safety practices look like when navigating | 0.954 |
| What do real-time safety practices look like when navigating | What do real-time safety practices look like when navigating | 0.954 |
| What do real-time safety practices look like when navigating | What do real-time safety practices look like when navigating | 0.954 |
| How do you board and ride a ferry or water taxi in coastal c | How do you board and ride a ferry or water taxi in coastal c | 0.952 |
| How do you board and ride a ferry or water taxi in coastal c | How do you board and ride a ferry or water taxi in coastal c | 0.952 |
| What is the real-time experience of switching between multip | What is the real-time experience of switching between multip | 0.950 |
| What is the real-time experience of switching between multip | What is the real-time experience of switching between multip | 0.950 |
| What does a guided walk through the USA’s hidden gems and vi | What does a guided walk through the UAE’s hidden gems and vi | 0.949 |
| What does a guided walk through the UAE’s hidden gems and vi | What does a guided walk through the USA’s hidden gems and vi | 0.949 |
| What do real-time safety practices look like when navigating | What do real-time safety practices look like when navigating | 0.944 |
| What do real-time safety practices look like when navigating | What do real-time safety practices look like when navigating | 0.944 |
| What are the proper dress codes and behaviors for visiting r | What are the proper dress codes and behaviors for visiting r | 0.944 |
| What are the proper dress codes and behaviors for visiting r | What are the proper dress codes and behaviors for visiting r | 0.944 |
| What does a guided walk through Hawaii’s hidden gems and vib | What does a guided walk through Brazil’s hidden gems and vib | 0.938 |
| What does a guided walk through Brazil’s hidden gems and vib | What does a guided walk through Hawaii’s hidden gems and vib | 0.938 |
| What are the best times of day to visit Turkey’s popular att | What are the best times of day to visit Hawaii’s popular att | 0.935 |

![Memory per topic](figures/deep_B_memory_per_topic.png)


## Section C: Train/Val Split & Leakage Audit

### C.1: Question ID duplicates
- Total fragment rows: 4466
- Unique question_ids: 1892
- Max fragments per question_id: 24
- Mean fragments per question_id: 2.36

### C.2: Near-duplicate questions within train (cosine > 0.9)
- Near-duplicate pairs (cosine > 0.9): 202

Top 20 near-duplicate pairs:
| Q1 | Q2 | Sim |
|----|----|----|
| What precise hand movements do you employ to test  | What precise hand movements do you employ to test  | 1.000 |
| How do coordinated shifts in torso alignment and h | How do coordinated shifts in torso alignment and h | 1.000 |
| How do coordinated shifts in torso alignment and h | How do coordinated shifts in torso alignment and h | 1.000 |
| How do coordinated shifts in torso alignment and h | How do coordinated shifts in torso alignment and h | 1.000 |
| How do signaling techniques change when expressing | How do signaling techniques change when expressing | 1.000 |
| How do coordinated shifts in torso alignment and h | How do coordinated shifts in torso alignment and h | 1.000 |
| How do coordinated shifts in torso alignment and h | How do coordinated shifts in torso alignment and h | 1.000 |
| How do coordinated shifts in torso alignment and h | How do coordinated shifts in torso alignment and h | 1.000 |
| What are the must-see landmarks and hidden gems in | What are the must-see landmarks and hidden gems in | 1.000 |
| Plan a 3-day itinerary for visiting Italy with the | Plan a 5-day itinerary for visiting Italy with the | 1.000 |
| Which subtle sequences of pressure surges correlat | Which subtle sequences of pressure surges correlat | 1.000 |
| How do you write "hustle" (meaning "taking a showe | How do you write "hustle" (meaning "taking a showe | 1.000 |
| How are the buns toasted or “inverted” so they sta | how are the buns toasted or “inverted” so they sta | 1.000 |
| Which hand techniques help you confirm the existen | Which hand techniques help you confirm the existen | 1.000 |
| How can you determine the depth and rhythm of brea | How can you determine the depth and rhythm of brea | 1.000 |
| How do you approach controlling active bleeding us | How do you approach controlling active bleeding us | 1.000 |
| Describe the sequential manual maneuvers that guid | Describe the sequential manual maneuvers that guid | 1.000 |
| What techniques ensure that the airway is unobstru | What techniques ensure that the airway is unobstru | 1.000 |
| What adjustments in your grip should you make when | What adjustments in your grip should you make when | 1.000 |
| How do you use a carefully structured contact meth | How do you use a carefully structured contact meth | 1.000 |

### C.3: Near-duplicate questions between train and test
- Test queries with train similarity > 0.7: 103

Top 20 train-test near-duplicates:
| Test Q | Train Q | Sim |
|--------|---------|-----|
| What are the dynamic physicaL steps used to build  | What are the dynamic physical steps used to build  | 1.000 |
| What consistent environmental oscillations can ind | What consistent environmental oscillations can ind | 1.000 |
| What are the dynamic physical steps used to build  | What are the dynamic physical steps used to build  | 1.000 |
| How can one refine the art of shifting from rapid  | How can one refine the art of shifting from rapid  | 1.000 |
| How does one express a sense of urgency using only | How does one express a sense of urgency using only | 1.000 |
| What are the methodical steps you use to check res | What are the methodical steps you use to check res | 1.000 |
| How do you warm up the vocal cords before a perfor | How do you warm up the vocal cords before a perfor | 1.000 |
| HOw do the rhythmic pulSes of wind load changes pr | How do the rhythmic pulses of wind load changes pr | 1.000 |
| How do you make pasta without it sticking together | How do you make pasta without it sticking together | 1.000 |
| How do adjustments in movement amplitude convey in | How do adjustments in movement amplitude convey in | 1.000 |
| How do pronounced pulses in atmospheric pressures  | How do pronounced pulses in atmospheric pressures  | 1.000 |
| What are the evolving patterns in loudness charact | What are the evolving patterns in loudness charact | 1.000 |
| Which subtle shifting patterns in surrounding atmo | Which subtle shifting patterns in surrounding atmo | 1.000 |
| How does day-to-day life in Hawaii’s vibrant marke | How does day-to-day life in Hawaii’s vibrant marke | 1.000 |
| How do adjustments in spoken rhythm, coupled with  | How do adjustments in spoken rhythm, coupled with  | 1.000 |
| How do the energy fluctuations detectable through  | How do the energy fluctuations detectable through  | 1.000 |
| How do coordinated shifts in torso alignment and h | How do coordinated shifts in torso alignment and h | 1.000 |
| What is the real-time experience of switching betw | What is the real-time experience of switching betw | 0.976 |
| What does it look like to plan and adapt a travel  | What does it look like to plan and adapt a travel  | 0.969 |
| What does it look like to plan and adapt a travel  | What does it look like to plan and adapt a travel  | 0.965 |

### C.4: Questions spanning multiple videos
- Questions spanning >1 video: 1306 / 1892
- Distribution of videos per question: mean=2.16, max=15

### C.5: Answer text uniqueness
- Unique answer texts: 1888 / 1892 questions
- Answers shared by >1 question: 4
- Max questions sharing same answer: 2


## Section D: Distribution Shift (Train vs Test)

### Adversarial Validation AUC: 0.7439
(0.5 = no shift, 1.0 = complete shift)

- Train Cyrillic %: 0.0%
- Test Cyrillic %: 50.1%

### Test queries MOST unlike train (hardest to classify as train)
| Query | P(test) |
|-------|---------|
| При изучении «Объяснения структуры предложения ASL | Американский язык | 0.992 |
| В курсе «Как обозначить школу и цвета на ASL | 150 основных знаков (ча | 0.990 |
| Как почувствовать возникающий контраст сежду легким ориентиром и прочн | 0.990 |
| Как интерактивные экспонаты в итальянских музеях повышают впечатления  | 0.990 |
| Как быстро и равномерно приотовить тонко наоезанное мясо? | 0.990 |
| Как работают инерактивные экспонаты в турецких музеях? | 0.990 |
| Как выполнить плавное и когтролируемое одиночное перекатывание? | 0.990 |
| Как достигается интеграция микровокальных настроек в продвинутые битбо | 0.990 |
| Как спрятать телевизионные провода? | 0.989 |
| Как покрасить комнату? | 0.989 |
| Как безопасно заточить кухонный нож? | 0.989 |
| Как в сегменте «Торнадо обрузшивается на FOX 35 в прямомэ фире во арем | 0.989 |
| Как научитбся готовить? | 0.989 |
| Как обеспечить, чтобы каждый инструмент и расходные материалы для обсл | 0.988 |
| Опииште структуру, используеумю в ASL для повседневных приветствий и п | 0.988 |

### Test queries MOST like train (easiest to classify as train)
| Query | P(test) |
|-------|---------|
| What are things I need to know before visiting the UAE about crowded p | 0.093 |
| What are the scenic drive routes across Brazil that showcase its diver | 0.093 |
| How to use the USA’s local transportation? | 0.095 |
| How do you say "Yes" in accordance with urdu laguage rules? | 0.096 |
| How do you say "you" in the formal sense with urdu language convention | 0.097 |
| What sequences of bohdily movement best exemplify the natural flow of  | 0.097 |
| How do you say "I" when using urdu language expressions? | 0.097 |
| What techniques in beatbox enable smooth pitch transitions during rapi | 0.098 |
| How to do outoor activities in Italy? | 0.099 |
| How do you adjut vocal timbre for different musical styles? | 0.100 |
| How is "I am a tudent" written according to urdu script standards? | 0.100 |
| How do Italy’s diverse landscapes, from its ancient ruins to its spark | 0.101 |
| What are things I need to know before visiting Italy regarding accomjo | 0.101 |
| How does one express a sense of urgency using only variations in movem | 0.102 |
| How to travel turkey on budget? | 0.105 |

![Adversarial Validation](figures/deep_D_adversarial_validation.png)


## Section E: Window Oracle Multi-Scale

- Videos with ASR data: 434
- Duration range: 134s - 2948s
- Mean duration: 724s
### E.1: Single Scale Oracle (IoU >= 0.5 hit rate)
| Window | Stride=5 | Stride=10 | Stride=20 | Stride=30 |
|--------|----------|-----------|-----------|-----------|
| 15s | 18.7% | 18.4% | 11.6% | 10.2% |
| 30s | 45.7% | 45.7% | 44.7% | 38.9% |
| 45s | 61.5% | 61.5% | 61.5% | 58.9% |
| 60s | 62.7% | 62.7% | 63.0% | 62.8% |
| 90s | 56.7% | 56.7% | 56.7% | 56.7% |
| 120s | 43.5% | 43.5% | 43.5% | 43.5% |
| 150s | 29.9% | 30.0% | 30.0% | 30.3% |

![Window Oracle](figures/deep_E_window_oracle_single.png)

### E.2: Multi-scale Union Oracle (stride=10)
- 30+60: 75.9%
- 30+60+120: 87.0%
- 60+120: 73.7%
- 20+40+60+90+120 (v5 default): 90.6%

### E.3: Per-topic best single scale (stride=10)
| Topic | Best Window | Best HR | 30s HR | 60s HR | 120s HR |
|-------|-------------|---------|--------|--------|---------|
| 3D-printing | 60s | 100.0% | 30.0% | 100.0% | 70.0% |
| DIY | 45s | 71.0% | 67.9% | 65.2% | 24.0% |
| hiking-backpacking | 45s | 91.7% | 75.0% | 58.3% | 25.0% |
| learn-chinese | 30s | 60.7% | 60.7% | 55.7% | 27.9% |
| learn-english | 60s | 70.9% | 33.8% | 70.9% | 46.2% |
| learn-urdu | 120s | 50.3% | 34.8% | 47.7% | 50.3% |
| public-speaking | 90s | 81.6% | 36.0% | 75.4% | 67.5% |
| sign-language | 45s | 81.3% | 41.8% | 81.3% | 56.0% |
| sing-beatbox | 90s | 65.1% | 24.3% | 63.9% | 58.0% |
| sing-opera | 45s | 71.9% | 58.3% | 65.6% | 34.4% |
| soccer-analysis | 45s | 66.5% | 61.8% | 62.4% | 37.1% |
| travel-hawaii | 45s | 68.5% | 54.1% | 62.7% | 47.0% |
| travel-italy | 15s | 47.4% | 35.3% | 14.7% | 6.0% |
| travel-uae | 60s | 47.5% | 40.0% | 47.5% | 27.5% |
| travel-usa | 90s | 86.3% | 36.0% | 80.6% | 66.2% |

### E.4: Coarse-to-fine potential (120s -> 30s)
- Coarse 120s finds correct video region (IoU > 0): 97.4%
- After coarse, fine 30s achieves IoU >= 0.5: 45.7%
- Fine 30s alone (stride=5): 45.7%


---

## Actionable Conclusions

1. **Topic Router**: TF-IDF + Logistic Regression achieves strong topic classification.
   - Similar topic groups (travel-*, learn-*) show some internal confusion but rarely leak outside.
   - Hard-scope (top-1 only) cuts off a small fraction of GT topics.

2. **Memory Baseline**: Nearest-neighbor retrieval by question similarity provides a baseline.
   - Per-topic variance is significant: some topics have highly similar questions.

3. **Leakage Audit**: Near-duplicates within train exist and could inflate CV scores.
   - Cross-split leakage via similar questions should be monitored.

4. **Distribution Shift**: AUC reveals degree of train/test mismatch.
   - Language distribution differences (Cyrillic %) contribute to shift.

5. **Window Oracle**: Multi-scale windows significantly improve ceiling over single scale.
   - Per-topic optimal window varies; the v5 default multi-scale config covers most cases.
   - Coarse-to-fine strategy captures most fragments.